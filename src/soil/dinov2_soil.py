"""Soil v4: one DINOv2-Base model with 4 heads (EXPERIMENT_LOG §6y/§6z, plan agreed 2026-12-30).

Heads and data (each photo trains only the heads it has labels for):

* ``soil_type``  7 classes, Phantom-fs (clean split from scripts/soil_dedup.py)
* ``moisture``   dry / moist / wet, FRDR (dry, moist) + Sirajganj (all three, clean split)
* ``texture``    light / medium / heavy = FRDR fines (passing 0.08 mm) < 12 / 12-35 / >= 35 %
* ``stoniness``  low / medium / high   = FRDR gravel (> 2 mm) < 5 / 5-30 / >= 30 %

FRDR is split by SOIL SAMPLE (all photos of one soil in one split), stratified by texture.
Class names are saved with the weights (``classes.json``) and the engine reads them from
there: the old model's app-side name list drifted from the training order (§6y).
"""

from __future__ import annotations

import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HEADS: dict[str, list[str]] = {
    "soil_type": ["Alluvial", "Arid", "Black", "Laterite", "Mountain", "Red", "Yellow"],
    "moisture": ["dry", "moist", "wet"],
    "texture": ["light", "medium", "heavy"],
    "stoniness": ["low", "medium", "high"],
}
HEAD_ORDER = list(HEADS)
FINES_EDGES = (12.0, 35.0)
GRAVEL_EDGES = (5.0, 30.0)
BACKBONE = "facebook/dinov2-base"
IMAGE_SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
FRDR_VIEWS = ("full", "c2")          # whole tray + centre crop (2 of the 4 stored views)


def _bin(value: float, edges: tuple[float, float]) -> int:
    return 0 if value < edges[0] else (1 if value < edges[1] else 2)


def texture_class(fines_pct: float) -> int:
    return _bin(float(fines_pct), FINES_EDGES)


def stoniness_class(gravel_pct: float) -> int:
    return _bin(float(gravel_pct), GRAVEL_EDGES)


# ------------------------------------------------------------------ records


def split_samples(texture_by_sample: dict[int, int], seed: int = 0,
                  frac: tuple[float, float] = (0.70, 0.15)) -> dict[int, str]:
    """Soil sample -> train/val/test, stratified by texture class."""
    by_cls: dict[int, list[int]] = defaultdict(list)
    for s, c in sorted(texture_by_sample.items()):
        by_cls[c].append(s)
    rng = random.Random(seed)
    out: dict[int, str] = {}
    for c in sorted(by_cls):
        ids = by_cls[c]
        rng.shuffle(ids)
        n_tr, n_va = round(len(ids) * frac[0]), round(len(ids) * frac[1])
        for i, s in enumerate(ids):
            out[s] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    return out


def frdr_records(labels_csv: str | Path, root: str | Path, seed: int = 0) -> list[dict]:
    """One record per FRDR photo whose views exist under ``root``; rows with a missing view are skipped."""
    import pandas as pd

    root = Path(root)
    df = pd.read_csv(labels_csv)
    per_sample = df.groupby("sample").first()
    tex = {int(s): texture_class(r["%_0.08mm"]) for s, r in per_sample.iterrows()}
    split = split_samples(tex, seed=seed)
    recs = []
    for _, r in df.iterrows():
        views = {"full": r["out_full"], "c2": r["out_c2"]}
        if not all((root / views[v]).is_file() for v in FRDR_VIEWS):
            continue
        s = int(r["sample"])
        recs.append({
            "source": "frdr", "sample": s, "split": split[s],
            "views": {v: str(root / views[v]) for v in FRDR_VIEWS},
            "labels": {"moisture": HEADS["moisture"].index(r["state"]),
                       "texture": tex[s],
                       "stoniness": stoniness_class(100.0 - float(r["%_2mm"]))},
        })
    return recs


def old_records(name: str, head: str, dedup_json: str | Path, parquets: dict[str, str]) -> list[dict]:
    """Phantom-fs / Sirajganj rows kept by the clean split (dedup ``use`` != drop_*).

    Labels come from ``class_name`` (never ``label_idx``: the HF parquet index order is not
    the model's order, §6y).
    """
    import pyarrow.parquet as pq

    use = {(r["split"], r["idx"]): r["use"] for r in json.loads(
        Path(dedup_json).read_text(encoding="utf-8"))["records"]}
    recs = []
    for split, path in parquets.items():
        for i, row in enumerate(pq.read_table(path).to_pylist()):
            u = use[(split, i)]
            if u.startswith("drop"):
                continue
            recs.append({"source": name, "split": u, "image_bytes": row["image"]["bytes"],
                         "labels": {head: HEADS[head].index(row["class_name"])}})
    return recs


def label_vector(rec: dict) -> list[int]:
    return [rec["labels"].get(h, -1) for h in HEAD_ORDER]


# ------------------------------------------------------------------ download


def download_frdr(dst: str | Path, repo: str = "ankit-iiitdmj/iks-soil-frdr-small",
                  views: tuple[str, ...] = FRDR_VIEWS, per_sec: float = 15.0, workers: int = 16,
                  get=None, log_every: int = 500) -> dict[str, int]:
    """Download labels.csv + the chosen views, one plain GET per file, paced.

    ``snapshot_download`` spends Hub API calls per file (xet token, revision) and the free
    quota is 1,000 API calls per 5 minutes, so 25k files stall (§6aa, first Colab try). Plain
    ``resolve`` links count against the much larger file-download quota. Files already on
    disk are skipped, so a re-run carries on; on HTTP 429 every thread pauses.
    """
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    dst = Path(dst)
    base = f"https://huggingface.co/datasets/{repo}/resolve/main/"
    if get is None:
        import requests
        from huggingface_hub import get_token

        headers = {"Authorization": f"Bearer {get_token()}"}
        local = threading.local()

        def get(url):
            if not hasattr(local, "s"):
                local.s = requests.Session()
            return local.s.get(url, headers=headers, timeout=120)

    lock = threading.Lock()
    state = {"next": 0.0}

    def wait_turn() -> None:
        with lock:
            now = time.monotonic()
            t = max(now, state["next"])
            state["next"] = t + 1.0 / per_sec
        time.sleep(max(0.0, t - now))

    def fetch(rel: str) -> str:
        out = dst / rel
        if out.is_file() and out.stat().st_size > 0:
            return "skip"
        for _ in range(40):
            wait_turn()
            try:
                r = get(base + rel)
            except Exception:
                time.sleep(10)
                continue
            if r.status_code == 200:
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_name(out.name + ".part")
                tmp.write_bytes(r.content)
                tmp.replace(out)
                return "ok"
            if r.status_code == 404:
                return "missing"
            pause = float(r.headers.get("Retry-After", 60)) if r.status_code == 429 else 5.0
            with lock:
                state["next"] = max(state["next"], time.monotonic() + pause)
        return "failed"

    if fetch("labels.csv") not in ("ok", "skip"):
        raise RuntimeError("could not download labels.csv")
    import pandas as pd

    df = pd.read_csv(dst / "labels.csv")
    files = [f for v in views for f in df[f"out_{v}"]]
    counts: dict[str, int] = Counter()
    t0 = time.time()
    with ThreadPoolExecutor(workers) as pool:
        for n, res in enumerate(pool.map(fetch, files), 1):
            counts[res] += 1
            if n % log_every == 0 or n == len(files):
                el = time.time() - t0
                print(f"  {n}/{len(files)} files  {dict(counts)}  {el / 60:.1f} min, "
                      f"eta {el / n * (len(files) - n) / 60:.0f} min", flush=True)
    return dict(counts)


# ------------------------------------------------------------------ data


def _load_rgb(rec: dict, view: str | None):
    from PIL import Image

    if "image_bytes" in rec:
        return Image.open(io.BytesIO(rec["image_bytes"])).convert("RGB")
    return Image.open(rec["views"][view or "full"]).convert("RGB")


def train_transform():
    from torchvision import transforms as T

    return T.Compose([
        T.RandomResizedCrop(IMAGE_SIZE, scale=(0.35, 1.0), ratio=(0.75, 1.333)),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomApply([T.RandomRotation((90, 90))], p=0.5),
        # small: colour and darkness carry soil type and moisture
        T.ColorJitter(brightness=0.08, contrast=0.08),
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])


class _Views:
    """5 deterministic views, as in the old model's reported numbers: original, hflip, vflip, rot90, rot270."""

    def __init__(self) -> None:
        from torchvision import transforms as T

        self.base = T.Compose([T.Resize(IMAGE_SIZE), T.CenterCrop(IMAGE_SIZE), T.ToTensor(), T.Normalize(MEAN, STD)])

    def __call__(self, img):
        import torch
        from torchvision.transforms import functional as F

        x = self.base(img)
        return torch.stack([x, F.hflip(x), F.vflip(x), torch.rot90(x, 1, (1, 2)), torch.rot90(x, 3, (1, 2))])


def eval_views():
    return _Views()


class _EvalSet:
    def __init__(self, records: list[dict], view: str | None, tta: bool) -> None:
        self.records, self.view, self.k, self.views = records, view, (5 if tta else 1), _Views()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int):
        return self.views(_load_rgb(self.records[i], self.view))[: self.k]


class SoilDataset:
    """torch-style dataset; ``view=None`` in training picks a random FRDR view per item."""

    def __init__(self, records: list[dict], transform, view: str | None = None) -> None:
        self.records, self.transform, self.view = records, transform, view

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int):
        import torch

        rec = self.records[i]
        view = self.view or random.choice(FRDR_VIEWS)
        return self.transform(_load_rgb(rec, view)), torch.tensor(label_vector(rec))


def balanced_sampler(records: list[dict], num_samples: int, seed: int = 0):
    """Each source (frdr / phantomfs / sirajganj) gets an equal share of every epoch."""
    import torch

    n = Counter(r["source"] for r in records)
    w = torch.tensor([1.0 / n[r["source"]] for r in records], dtype=torch.double)
    return torch.utils.data.WeightedRandomSampler(w, num_samples, replacement=True,
                                                  generator=torch.Generator().manual_seed(seed))


# ------------------------------------------------------------------ model


def build_model(pretrained: bool = True):
    import torch
    from transformers import AutoConfig, AutoModel

    class SoilDinoV2(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.b = (AutoModel.from_pretrained(BACKBONE) if pretrained
                      else AutoModel.from_config(AutoConfig.from_pretrained(BACKBONE)))
            d = self.b.config.hidden_size
            self.drop = torch.nn.Dropout(0.1)
            self.heads = torch.nn.ModuleDict({h: torch.nn.Linear(2 * d, len(c)) for h, c in HEADS.items()})

        def features(self, x):
            t = self.b(pixel_values=x).last_hidden_state
            return torch.cat([t[:, 0], t[:, 1:].mean(1)], dim=1)

        def forward(self, x):
            f = self.drop(self.features(x))
            return {h: m(f) for h, m in self.heads.items()}

    return SoilDinoV2()


def masked_loss(logits: dict, y) -> Any:
    """Sum over heads of the mean cross-entropy on the rows that carry that head's label."""
    import torch.nn.functional as F

    total = 0.0
    for j, h in enumerate(HEAD_ORDER):
        m = y[:, j] >= 0
        if m.any():
            total = total + F.cross_entropy(logits[h][m].float(), y[m, j], label_smoothing=0.05)
    return total


# ------------------------------------------------------------------ evaluation


def predict_probs(model, records: list[dict], view: str | None, device: str, tta: bool = True,
                  batch: int = 32, workers: int = 0) -> dict[str, Any]:
    """Softmax per head for each record (mean over the 5 TTA views when ``tta``)."""
    import torch

    out: dict[str, list] = {h: [] for h in HEAD_ORDER}
    loader = torch.utils.data.DataLoader(_EvalSet(records, view, tta), batch_size=batch, num_workers=workers)
    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
        for x in loader:
            n, k = x.shape[:2]
            logits = model(x.flatten(0, 1).to(device))
            for h in HEAD_ORDER:
                out[h].append(logits[h].float().softmax(-1).view(n, k, -1).mean(1).cpu())
    return {h: torch.cat(v) for h, v in out.items()}


def score(probs, records: list[dict], head: str, gates=(0.5, 0.6, 0.7, 0.8)) -> dict:
    """Accuracy, macro F1, confusion matrix and confidence-gate coverage for one head."""
    import numpy as np
    from sklearn.metrics import confusion_matrix, f1_score

    j = HEAD_ORDER.index(head)
    keep = [i for i, r in enumerate(records) if label_vector(r)[j] >= 0]
    if not keep:
        return {"n": 0}
    p = probs[head][keep].numpy()
    y = np.array([label_vector(records[i])[j] for i in keep])
    pred, conf = p.argmax(1), p.max(1)
    labels = sorted(set(y) | set(pred))
    res = {"n": len(y), "acc": round(float((pred == y).mean()), 4),
           "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
           "classes": [HEADS[head][c] for c in labels],
           "confusion": confusion_matrix(y, pred, labels=labels).tolist(), "gates": {}}
    for g in gates:
        m = conf >= g
        res["gates"][str(g)] = {"coverage": round(float(m.mean()), 3),
                                "acc_kept": round(float((pred[m] == y[m]).mean()), 4) if m.any() else None}
    return res


# ------------------------------------------------------------------ app inference


_ATTN_RENAMES = (
    ("attention.q_proj.", "attention.attention.query."),
    ("attention.k_proj.", "attention.attention.key."),
    ("attention.v_proj.", "attention.attention.value."),
    ("attention.o_proj.", "attention.output.dense."),
)


def _match_attention_names(state: dict, model_keys: set) -> dict:
    """Rename checkpoint keys to whichever DINOv2 attention layout the installed transformers builds."""
    if set(state) == model_keys:
        return state
    for a, b in _ATTN_RENAMES:
        for src, dst in ((a, b), (b, a)):
            if any(src in k for k in state) and any(dst in k for k in model_keys):
                state = {k.replace(src, dst): v for k, v in state.items()}
    return state


class SoilV4Engine:
    """Load the v4 soil model from an HF repo (``model.pt`` + ``classes.json``) and read one photo."""

    def __init__(self, repo: str, device: str = "cpu", tta: bool = True, cache_dir: str | None = None) -> None:
        import torch
        from huggingface_hub import hf_hub_download

        self.device, self.tta = device, tta
        def fetch(name: str) -> str:   # a local folder (tests) or an HF model repo
            local = Path(repo) / name
            return str(local) if local.is_file() else hf_hub_download(repo, name, cache_dir=cache_dir)

        self.classes = json.loads(Path(fetch("classes.json")).read_text())
        if self.classes != HEADS:
            raise ValueError(f"classes.json {self.classes} != code HEADS {HEADS}")
        state = torch.load(fetch("model.pt"), map_location="cpu", weights_only=True)
        self.model = build_model(pretrained=False)
        self.model.load_state_dict(_match_attention_names(state, set(self.model.state_dict())), strict=True)
        self.model.to(device).eval()

    def predict(self, image) -> dict[str, tuple[str, float]]:
        """{head: (class name, confidence)} for a PIL image."""
        rec = {"image_bytes": None}
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        rec["image_bytes"] = buf.getvalue()
        probs = predict_probs(self.model, [rec], None, self.device, tta=self.tta, batch=1)
        return {h: (self.classes[h][int(p[0].argmax())], float(p[0].max())) for h, p in probs.items()}

    def gradcam(self, image, head: str):
        """Token Grad-CAM (same method as the P2 leaf model) for the class this head predicts.

        Returns (overlay uint8 HxWx3 on the 224 view the model sees, heat HxW in [0, 1], label, conf).
        """
        import math

        import numpy as np
        import torch
        from torch.nn import functional as F

        label, conf = self.predict(image)[head]
        views = _Views()
        crop = views.base.transforms[1](views.base.transforms[0](image.convert("RGB")))
        x = views.base(image.convert("RGB"))[None].to(self.device)
        store: dict[str, Any] = {}

        def pre(_mod, args, kwargs):
            store["a"] = args[0] if args else kwargs["hidden_states"]

        hnd = self.model.b.encoder.layer[-1].register_forward_pre_hook(pre, with_kwargs=True)
        try:
            with torch.enable_grad():
                logits = self.model(x)[head]
                g = torch.autograd.grad(logits[0, self.classes[head].index(label)], store["a"])[0]
        finally:
            hnd.remove()
        a, g = store["a"][0, 1:].detach().float(), g[0, 1:].detach().float()
        n = int(round(math.sqrt(a.shape[0])))
        cam = torch.relu(a @ g.mean(0)).reshape(n, n)
        cam = cam / (cam.max() + 1e-8)
        heat = F.interpolate(cam[None, None], size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                             align_corners=False)[0, 0].cpu().numpy().astype(np.float32)
        from pytorch_grad_cam.utils.image import show_cam_on_image

        rgb = np.asarray(crop, dtype=np.float32) / 255.0
        overlay = show_cam_on_image(rgb, heat, use_rgb=True)
        return overlay, heat, label, conf


__all__ = [
    "BACKBONE", "FINES_EDGES", "FRDR_VIEWS", "GRAVEL_EDGES", "HEADS", "HEAD_ORDER", "IMAGE_SIZE",
    "SoilDataset", "SoilV4Engine", "balanced_sampler", "build_model", "download_frdr", "eval_views",
    "frdr_records",
    "label_vector", "masked_loss", "old_records", "predict_probs", "score", "split_samples",
    "stoniness_class", "texture_class", "train_transform",
]
