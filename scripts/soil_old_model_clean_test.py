"""Re-test the production soil model (iks-soil-multitask-v2) on the de-duplicated test sets.

Same protocol as the reported numbers (5-view TTA, logits averaged), on (a) the old test
split and (b) the clean test from scripts/soil_dedup.py (test images with a copy in
train/val removed). The gap = how much copies inflated the reported accuracy.

    python scripts/soil_old_model_clean_test.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SETS = {  # dedup name -> (HF repo, model head)
    "phantomfs": ("ankit-iiitdmj/iks-soil-phantomfs", "soil_type"),
    "sirajganj": ("ankit-iiitdmj/iks-soil-sirajganj-moisture", "moisture"),
}


def main() -> None:
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from sklearn.metrics import f1_score

    from src.soil.infer import SoilInferenceEngine
    from src.soil.transforms_v2 import build_tta_views

    model = SoilInferenceEngine(device="cpu").model.eval()
    views = build_tta_views(224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    out = {}
    for name, (repo, head) in SETS.items():
        rec = {r["idx"]: r for r in json.loads(
            (ROOT / "data" / "soil_v4" / f"dedup_{name}.json").read_text(encoding="utf-8"))["records"]
            if r["split"] == "test"}
        t = pq.read_table(hf_hub_download(repo, "data/test-00000-of-00001.parquet", repo_type="dataset"))
        y, p, clean = [], [], []
        with torch.no_grad():
            for i, r in enumerate(t.to_pylist()):
                img = np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"))
                x = torch.stack([v(image=img)["image"] for v in views])
                logits = model(x)[head].mean(0)
                y.append(int(r["label_idx"])); p.append(int(logits.argmax()))
                clean.append(rec[i]["use"] == "test")
        y, p, clean = map(np.array, (y, p, clean))
        res = {}
        for subset, m in (("old_test", np.ones_like(clean, bool)), ("clean_test", clean),
                          ("removed_copies", ~clean)):
            if m.sum():
                res[subset] = {"n": int(m.sum()), "acc": round(float((y[m] == p[m]).mean()), 4),
                               "macro_f1": round(float(f1_score(y[m], p[m], average="macro")), 4)}
        out[f"{name}/{head}"] = res
        print(name, head, res, flush=True)
    path = ROOT / "results" / "soil_old_model_clean_test.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
