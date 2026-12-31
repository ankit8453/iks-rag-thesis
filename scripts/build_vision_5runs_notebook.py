"""Generate notebooks/vision_v2_5runs.ipynb: the P2 disease model trained with 4 more seeds -> 5-run mean ± std.

Why (EXPERIMENT_LOG §6s, decided by Ankit 2026-12-31): our 79.66 % on the official PlantDoc test is one run;
the closest published result is 76.97 ± 1.48 over 5 runs. Same protocol = 5 runs.
Run 1 = the existing P2 run (seed 42, `iks-disease-v2-phase2`, same code). Runs 2-5 = seeds 1-4 here.
The code below is copied from notebooks/vision_v2_phase2.ipynb (Cells 3-6 and Part B) with only these changes:
the seed is a parameter of the training function, Parts A/C/D (old model, heatmaps, BioCLIP) are left out,
Grad-CAM is skipped, and each seed's result is pushed to a NEW private repo the moment it exists (resume-safe).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "vision_v2_5runs.ipynb"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source.splitlines(True)}


CELLS = [
    md("""\
# Disease model: 5 training runs (P2 recipe) -> mean ± spread

Our 79.66 % (official PlantDoc test, 236 images) is **one** training run. The closest published result reports
**76.97 ± 1.48 over 5 runs**. This notebook trains the **same P2 model with 4 more seeds** (1, 2, 3, 4); run 1 is
the existing P2 run (seed 42, same code, results read from `iks-disease-v2-phase2`). Last cell: 5-run mean ± std.

**Runtime: L4 GPU.** Run Cell 0 (paste token), then Cells 1-7 in order. About **1.5 h per seed, ~6 h in total**: keep the tab open.
Each finished seed is saved to the private repo `ankit-iiitdmj/iks-disease-v2-5runs` at once. **If Colab
disconnects:** reconnect, run all cells again; finished seeds are skipped (only the setup, ~15 min, repeats).
The deployed P2 model and all other repos are only read, never changed.
Cell 7 downloads `vision_5runs.zip`: put it in the repo root.
"""),

    md("## Cell 0: HF login (paste a WRITE token in the box, then run Cell 1)"),
    code("""\
from huggingface_hub import login
login()"""),

    md("## Cell 1: environment + settings (stops here if the token cannot read or write)"),
    code("""\
!pip -q install ultralytics
import torch, os, json, time, traceback, gc, random, math
from huggingface_hub import HfApi, get_token, hf_hub_download, list_repo_files
HF_TOKEN = get_token()
assert HF_TOKEN, "No HF token: run login() again and paste a WRITE token"
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print("GPU:", torch.cuda.get_device_name(0) if GPU_GB else "none", f"{GPU_GB:.0f} GB | bf16:", BF16)
assert GPU_GB >= 22 and BF16, "Needs an L4 (or A100): Runtime > Change runtime type"

SEEDS       = [1, 2, 3, 4]         # runs 2-5; run 1 = existing P2 (seed 42)
SEED        = 42                   # only for the bootstrap CI, as in Phase 2
DEDUP_COS   = 0.95                 # same as Phase 1/2
YOLO_CONF   = 0.10
BOX_PAD     = 0.05
GREY        = (124, 116, 104)
FT_RES      = 448
FT_EPOCHS   = 25
LP_EPOCHS   = 5
P_CROP      = 0.30                 # the P2 recipe
P_BGFILL    = 0.30
MAXSIDE     = 1024
NUM_WORKERS = min(8, os.cpu_count() or 2)
NEARDUP_ID  = "facebook/dinov2-large"
DINO_ID     = "facebook/dinov2-large"
P1_REPO     = "ankit-iiitdmj/iks-disease-v2-dinov2l"     # read only (class list + counts check)
P2_REPO     = "ankit-iiitdmj/iks-disease-v2-phase2"      # read only (run 1 = seed 42)
OUT_REPO    = "ankit-iiitdmj/iks-disease-v2-5runs"       # NEW private repo
WORK        = "/content/v2runs"; os.makedirs(WORK, exist_ok=True)

api = HfApi(token=HF_TOKEN)
print("HF user:", api.whoami()["name"])
api.model_info(P1_REPO); api.model_info(P2_REPO); print("OK  read access")
api.create_repo(OUT_REPO, private=True, exist_ok=True)
api.upload_file(path_or_fileobj=b"5-run job started", path_in_repo="started.txt", repo_id=OUT_REPO)
print("OK  write access to", OUT_REPO)
DONE = {f for f in list_repo_files(OUT_REPO, token=HF_TOKEN) if f.startswith("seed_") and f.endswith(".json")}
print("seeds already finished:", sorted(DONE) or "none")
T_START = time.time()

INFO = {}
def check(name, got, exp, strict=True):
    ok = exp is None or float(got) == float(exp)
    print(f"  {'MATCH   ' if ok else 'MISMATCH'} {name}: got {got}, run 1 (P2) had {exp}")
    INFO.setdefault("checks", {})[name] = {"got": got, "phase1": exp, "match": ok}
    if not ok and strict:
        raise RuntimeError(f"STOP: {name} differs from Phase 1, so the runs would not be comparable")"""),

    md("## Cell 2: official PlantDoc split (identical to Phase 1/2), checked against Phase 1"),
    code("""\
import zipfile, glob, urllib.request, hashlib
from pathlib import Path
from PIL import Image, ImageFile, ImageFilter
import numpy as np
ImageFile.LOAD_TRUNCATED_IMAGES = True

ZIP = f"{WORK}/plantdoc.zip"
if not os.path.exists(ZIP):
    urllib.request.urlretrieve("https://codeload.github.com/pratikkayal/PlantDoc-Dataset/zip/refs/heads/master", ZIP)
ROOT_DIR = f"{WORK}/plantdoc"
if not os.path.exists(ROOT_DIR):
    with zipfile.ZipFile(ZIP) as z: z.extractall(ROOT_DIR)
train_dir = glob.glob(f"{ROOT_DIR}/*/train")[0]
test_dir  = glob.glob(f"{ROOT_DIR}/*/test")[0]

def index(split_dir):
    out = []
    for cdir in sorted(Path(split_dir).iterdir()):
        if cdir.is_dir():
            for p in sorted(cdir.iterdir()):
                if p.is_file(): out.append((str(p), cdir.name.strip()))
    return out

def loadable(items):
    ok = []
    for p, c in items:
        try:
            with Image.open(p) as im: im.convert("RGB").load()
            ok.append((p, c))
        except Exception:
            pass
    return ok

tr_items = loadable(index(train_dir)); te_items = loadable(index(test_dir))
CLASSES = sorted({c for _, c in tr_items} & {c for _, c in te_items})
cid = {c: i for i, c in enumerate(CLASSES)}
tr_items = [(p, c) for p, c in tr_items if c in cid]; te_items = [(p, c) for p, c in te_items if c in cid]
y_tr = np.array([cid[c] for _, c in tr_items]); y_te = np.array([cid[c] for _, c in te_items])
tr_paths = [p for p, _ in tr_items]; te_paths = [p for p, _ in te_items]
print(f"USED: train {len(y_tr)} | test {len(y_te)} | classes {len(CLASSES)}")

def md5(p):
    with open(p, "rb") as f: return hashlib.md5(f.read()).hexdigest()
tr_md5 = {md5(p) for p in tr_paths}
exact_dup = [i for i, p in enumerate(te_paths) if md5(p) in tr_md5]
DISEASE_KW = ("scab", "rust", "spot", "blight", "mildew", "rot", "mold", "virus",
              "mite", "bacterial", "septoria", "mosaic", "yellow")
HEALTHY = np.array([c.lower().endswith("leaf") and not any(k in c.lower() for k in DISEASE_KW) for c in CLASSES])

P1_CLASSES = json.load(open(hf_hub_download(P1_REPO, "classes.json", token=HF_TOKEN)))
REF = json.load(open(hf_hub_download(P2_REPO, "v2p2_results.json", token=HF_TOKEN)))   # run 1's counts
if P1_CLASSES != CLASSES:
    raise RuntimeError("STOP: class list differs from Phase 1:\\n" + str(set(P1_CLASSES) ^ set(CLASSES)))
print("MATCH    class list = Phase 1 (27 classes, same order)")
check("train images", len(y_tr), REF["n_train"])        # 2340
check("test images", len(y_te), REF["n_test"])           # 236
check("exact duplicates", len(exact_dup), REF["exact_dup"])   # 11"""),

    md("## Cell 3: common code (copied from Phase 2: model, test conditions, prediction, scoring)"),
    code("""\
import torch.nn.functional as F
from torchvision import transforms as T
from sklearn.metrics import accuracy_score, f1_score
dev = "cuda"
def AC(): return torch.autocast("cuda", dtype=torch.bfloat16)
IMNET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
BIC = T.InterpolationMode.BICUBIC
def eval_tf(res, norm):
    return T.Compose([T.Resize((res, res), interpolation=BIC), T.ToTensor(), T.Normalize(*norm)])
def boot_ci(y, p, n=1000):
    rng = np.random.default_rng(SEED); s = []
    for _ in range(n):
        b = rng.integers(0, len(y), len(y)); s.append((y[b] == p[b]).mean())
    return [round(float(v) * 100, 1) for v in np.percentile(s, [2.5, 97.5])]
def acc(y, p): return round(accuracy_score(y, p) * 100, 2)

class DinoNet(torch.nn.Module):            # identical to Phase 1/2 (same weight names)
    def __init__(s, drop_path=0.2):
        super().__init__()
        from transformers import AutoModel
        s.b = AutoModel.from_pretrained(DINO_ID, drop_path_rate=drop_path)
        s.h = torch.nn.Linear(2 * s.b.config.hidden_size, len(CLASSES))
    def forward(s, x):
        h = s.b(pixel_values=x).last_hidden_state
        return s.h(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))

def make_variant(im, info, kind):
    if kind == "full": return im
    if kind == "crop": return im.crop(tuple(info["top"])) if info["top"] else im
    im2 = im.copy()
    if kind == "hide_all":
        for b in info["boxes"]: im2.paste(GREY, tuple(b[:4]))
        return im2
    if kind == "bg_only":
        canvas = Image.new("RGB", im.size, GREY)
        for b in info["boxes"]: canvas.paste(im.crop(tuple(b[:4])), tuple(b[:2]))
        return canvas
    raise ValueError(kind)

class VarDS(torch.utils.data.Dataset):
    def __init__(s, paths, ys, boxes, idx, kind, tf):
        s.paths, s.ys, s.boxes, s.idx, s.kind, s.tf = paths, ys, boxes, list(idx), kind, tf
    def __len__(s): return len(s.idx)
    def __getitem__(s, k):
        i = s.idx[k]; im = Image.open(s.paths[i]).convert("RGB")
        info = s.boxes[i] if s.boxes is not None else {"top": None, "boxes": []}
        return s.tf(make_variant(im, info, s.kind)), int(s.ys[i])

@torch.no_grad()
def predict(net, ds, tta=True):
    net.eval(); P = []
    for x, _ in torch.utils.data.DataLoader(ds, batch_size=16, num_workers=NUM_WORKERS):
        x = x.to(dev)
        with AC():
            pr = net(x).float().softmax(1)
            if tta: pr = (pr + net(torch.flip(x, dims=[3])).float().softmax(1)) / 2
        P.append(pr.float().cpu())
    return torch.cat(P).numpy()

def full_eval(net, tag, extra):
    tf = eval_tf(FT_RES, IMNET); r = {"variant": tag}; out = {}
    all_idx = np.arange(len(te_paths))
    out["full"] = predict(net, VarDS(te_paths, y_te, BOX_TE, all_idx, "full", tf)); p = out["full"].argmax(1)
    r.update({"top1_full": acc(y_te, p), "ci95_full": boot_ci(y_te, p),
              "macro_f1_full": round(f1_score(y_te, p, average="macro") * 100, 2),
              "healthy_vs_diseased_full": round(float((HEALTHY[y_te] == HEALTHY[p]).mean() * 100), 2),
              "top1_full_dedup": acc(y_te[keep_mask], p[keep_mask]), "n_dedup": int(keep_mask.sum())})
    out["crop"] = predict(net, VarDS(te_paths, y_te, BOX_TE, all_idx, "crop", tf))
    r["top1_crop"] = acc(y_te, out["crop"].argmax(1))
    yb = y_te[BOX_IDX]; r["n_box_imgs"] = len(BOX_IDX)
    for kind in ("hide_all", "bg_only"):
        out[kind] = predict(net, VarDS(te_paths, y_te, BOX_TE, BOX_IDX, kind, tf))
        r[f"top1_{kind}"] = acc(yb, out[kind].argmax(1))
    r.update(extra)
    np.savez_compressed(f"{WORK}/probs_{tag}.npz", **out)
    return r"""),

    md("## Cell 4: near-duplicate check (identical to Phase 1/2; must give 28)"),
    code("""\
from transformers import AutoModel
keep_mask = np.ones(len(te_paths), bool)
m = AutoModel.from_pretrained(NEARDUP_ID).to(dev, torch.float16).eval(); tf = eval_tf(224, IMNET); feats = {}
with torch.no_grad():
    for split, paths in (("train", tr_paths), ("test", te_paths)):
        fs = []
        for i in range(0, len(paths), 32):
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + 32]]).to(dev, torch.float16)
            fs.append(((m(pixel_values=x).last_hidden_state[:, 0] +
                        m(pixel_values=torch.flip(x, dims=[3])).last_hidden_state[:, 0]) / 2).float().cpu().numpy())
        feats[split] = np.concatenate(fs)
del m; gc.collect(); torch.cuda.empty_cache()
a = feats["train"] / np.linalg.norm(feats["train"], axis=1, keepdims=True)
b = feats["test"] / np.linalg.norm(feats["test"], axis=1, keepdims=True)
near_dup = sorted(set(np.where((b @ a.T).max(1) > DEDUP_COS)[0].tolist()) | set(exact_dup))
keep_mask[near_dup] = False
# fp16 features: +-1 by rounding is possible, so warn, do not stop (only the "without near-copies" number uses it)
check("near-duplicate test images", len(near_dup), REF["near_dup"], strict=False)   # 28"""),

    md("## Cell 5: YOLO leaf boxes for all images (identical to Phase 2; needed by the P2 recipe and the tests)"),
    code("""\
from ultralytics import YOLO
repo = "foduucom/plant-leaf-detection-and-classification"
w = [f for f in list_repo_files(repo) if f.endswith(".pt")]
yolo = YOLO(hf_hub_download(repo, "best.pt" if "best.pt" in w else w[0]))
BOXES = {}
for split, paths in (("train", tr_paths), ("test", te_paths)):
    res = []
    for p in paths:
        im = Image.open(p).convert("RGB"); W, H = im.size
        r = yolo.predict(im, verbose=False, conf=YOLO_CONF)[0]
        info = {"size": [W, H], "top": None, "boxes": []}
        if r.boxes is not None and len(r.boxes):
            def pad(xyxy):
                x1, y1, x2, y2 = (int(v) for v in xyxy)
                px, py = int((x2 - x1) * BOX_PAD), int((y2 - y1) * BOX_PAD)
                bx = [max(0, x1 - px), max(0, y1 - py), min(W, x2 + px), min(H, y2 + py)]
                return bx if (bx[2] > bx[0] and bx[3] > bx[1]) else None
            info["top"] = pad(r.boxes.xyxy[int(r.boxes.conf.argmax())].tolist())
            for xyxy, c in sorted(zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()), key=lambda t: -t[1]):
                bx = pad(xyxy)
                if bx: info["boxes"].append(bx + [round(float(c), 4)])
        res.append(info)
    BOXES[split] = res
    print(f"{split}: leaf found in {sum(bool(i['boxes']) for i in res)}/{len(res)}")
del yolo; gc.collect(); torch.cuda.empty_cache()
BOX_TR, BOX_TE = BOXES["train"], BOXES["test"]
BOX_IDX = [i for i, b in enumerate(BOX_TE) if b["top"] and b["boxes"]]
print("test images with a leaf box:", len(BOX_IDX), f"| setup took {(time.time() - T_START) / 60:.0f} min")"""),

    md("## Cell 6: train + test each seed (P2 recipe, unchanged; ~1.5 h per seed on L4)\n\n"
       "Each seed's results go to HF as soon as they exist; finished seeds are skipped on a re-run."),
    code("""\
from sklearn.model_selection import train_test_split

class TrainDS(torch.utils.data.Dataset):
    \"\"\"P2: 40% full image | 30% one leaf crop | 30% leaves kept, background replaced.\"\"\"
    def __init__(s, ids, tf): s.ids, s.tf = list(ids), tf
    def __len__(s): return len(s.ids)
    def __getitem__(s, k):
        i = s.ids[k]; im = Image.open(tr_paths[i]); W, H = im.size
        im.draft("RGB", (MAXSIDE, MAXSIDE)); im = im.convert("RGB")
        if max(im.size) > MAXSIDE: im.thumbnail((MAXSIDE, MAXSIDE), Image.BICUBIC)
        sx, sy = im.size[0] / W, im.size[1] / H
        bxs = [(int(b[0] * sx), int(b[1] * sy), int(b[2] * sx), int(b[3] * sy)) for b in BOX_TR[i]["boxes"]]
        bxs = [b for b in bxs if b[2] - b[0] >= 8 and b[3] - b[1] >= 8]
        r = random.random()
        if bxs and r < P_CROP:
            x1, y1, x2, y2 = random.choice(bxs); w, h = x2 - x1, y2 - y1; mg = random.uniform(0.0, 0.15)
            im = im.crop((max(0, int(x1 - mg * w)), max(0, int(y1 - mg * h)),
                          min(im.size[0], int(x2 + mg * w)), min(im.size[1], int(y2 + mg * h))))
        elif bxs and r < P_CROP + P_BGFILL:
            if random.random() < 0.5:
                bg = Image.new("RGB", im.size, tuple(random.randint(0, 255) for _ in range(3)))
            else:
                bg = im.filter(ImageFilter.GaussianBlur(radius=max(im.size) / 30))
            for b in bxs: bg.paste(im.crop(b), b[:2])
            im = bg
        return s.tf(im), int(y_tr[i])

def llrd_groups(net, layer_of, L, base=2e-5, decay=0.75):
    buckets = {}
    for n, p in net.named_parameters(): buckets.setdefault(layer_of(n), []).append(p)
    return [{"params": buckets[l], "lr": (base * 10 if l == L + 1 else base * decay ** (L + 1 - l))}
            for l in sorted(buckets)]

def train_one(seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    net = DinoNet(); net.b.gradient_checkpointing_enable()
    L = len(net.b.encoder.layer)
    def layer_of(n):
        if n.startswith("b.embeddings."): return 0
        if n.startswith("b.encoder.layer."): return int(n.split(".")[3]) + 1
        return L + 1
    idx_tr, idx_va = train_test_split(np.arange(len(y_tr)), test_size=0.1, stratify=y_tr, random_state=seed)
    tf_train = T.Compose([T.RandomResizedCrop(FT_RES, scale=(0.5, 1.0), interpolation=BIC),
                          T.RandomHorizontalFlip(), T.RandomVerticalFlip(0.2),
                          T.ColorJitter(0.3, 0.3, 0.2, 0.02), T.ToTensor(), T.Normalize(*IMNET)])
    dl_tr = torch.utils.data.DataLoader(TrainDS(idx_tr, tf_train), batch_size=16, shuffle=True,
                                        num_workers=NUM_WORKERS, drop_last=True)
    ds_va = VarDS(tr_paths, y_tr, None, idx_va, "full", eval_tf(FT_RES, IMNET))
    net.to(dev)
    for p in net.parameters(): p.requires_grad = False
    for p in net.h.parameters(): p.requires_grad = True
    opt = torch.optim.AdamW(net.h.parameters(), lr=1e-3)
    for ep in range(LP_EPOCHS):
        net.train()
        for x, y in dl_tr:
            with AC(): loss = F.cross_entropy(net(x.to(dev)), y.to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
    for p in net.parameters(): p.requires_grad = True
    opt = torch.optim.AdamW(llrd_groups(net, layer_of, L), weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups],
                                                total_steps=FT_EPOCHS * len(dl_tr), pct_start=0.1,
                                                anneal_strategy="cos")
    best, best_state, hist = -1, None, []
    for ep in range(FT_EPOCHS):
        net.train(); t = time.time()
        for x, y in dl_tr:
            with AC(): loss = F.cross_entropy(net(x.to(dev)), y.to(dev), label_smoothing=0.1)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        va = accuracy_score(y_tr[idx_va], predict(net, ds_va, tta=False).argmax(1)) * 100
        hist.append(round(va, 2))
        print(f"  seed {seed} epoch {ep + 1}/{FT_EPOCHS} val {va:.1f}% ({time.time() - t:.0f}s)", flush=True)
        if va > best:
            best = va; best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    r = full_eval(net, f"seed_{seed}", {"seed": seed, "best_val": round(best, 2), "val_curve": hist})
    del net, opt, best_state; gc.collect(); torch.cuda.empty_cache()
    return r

for seed in SEEDS:
    if f"seed_{seed}.json" in DONE:
        print(f"seed {seed}: already on HF, skipped"); continue
    t0 = time.time(); print(f"=== seed {seed} ===", flush=True)
    r = train_one(seed); r["minutes"] = round((time.time() - t0) / 60, 1)
    with open(f"{WORK}/seed_{seed}.json", "w") as f: json.dump(r, f, indent=1)
    for fn in (f"seed_{seed}.json", f"probs_seed_{seed}.npz"):
        api.upload_file(path_or_fileobj=f"{WORK}/{fn}", path_in_repo=fn, repo_id=OUT_REPO)
    DONE.add(f"seed_{seed}.json")
    print({k: r[k] for k in ("top1_full", "top1_full_dedup", "macro_f1_full", "top1_crop", "minutes")}, flush=True)"""),

    md("## Cell 7: 5-run summary (run 1 = existing P2, seed 42) + download"),
    code("""\
import pandas as pd
p2 = json.load(open(hf_hub_download(P2_REPO, "v2p2_results.json", token=HF_TOKEN)))
run1 = [r for r in p2["results"] if r.get("variant") == "p2_dinov2l_bgaug"][0]
run1 = {**run1, "seed": 42}
runs = [run1] + [json.load(open(hf_hub_download(OUT_REPO, f"seed_{s}.json", token=HF_TOKEN))) for s in SEEDS]
KEYS = ["top1_full", "top1_full_dedup", "macro_f1_full", "healthy_vs_diseased_full", "top1_crop",
        "top1_hide_all", "top1_bg_only", "best_val"]
df = pd.DataFrame([{"seed": r["seed"], **{k: r.get(k) for k in KEYS}} for r in runs])
print(df.to_string(index=False))
summary = {"n_runs": len(runs), "seeds": [r["seed"] for r in runs],
           **{k: {"mean": round(float(df[k].mean()), 2), "std": round(float(df[k].std(ddof=1)), 2),
                  "min": float(df[k].min()), "max": float(df[k].max())} for k in KEYS}}
print(f"\\nofficial PlantDoc test, {len(runs)} runs: top-1 {summary['top1_full']['mean']} ± "
      f"{summary['top1_full']['std']} (min {summary['top1_full']['min']}, max {summary['top1_full']['max']})")
print("published, frozen DINOv2-L + CLIP-L, 5 runs (their test = 268 images): 76.97 ± 1.48")
with open(f"{WORK}/five_runs_summary.json", "w") as f:
    json.dump({"summary": summary, "runs": runs}, f, indent=1)
api.upload_file(path_or_fileobj=f"{WORK}/five_runs_summary.json", path_in_repo="five_runs_summary.json",
                repo_id=OUT_REPO)
import zipfile
with zipfile.ZipFile("/content/vision_5runs.zip", "w") as z:
    for fn in ["five_runs_summary.json"] + [f"seed_{s}.json" for s in SEEDS]:
        if os.path.exists(f"{WORK}/{fn}"): z.write(f"{WORK}/{fn}", fn)
        else: z.write(hf_hub_download(OUT_REPO, fn, token=HF_TOKEN), fn)
from google.colab import files
files.download("/content/vision_5runs.zip")
print(f"total {(time.time() - T_START) / 60:.0f} min")"""),
]


def main() -> None:
    nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4"},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
