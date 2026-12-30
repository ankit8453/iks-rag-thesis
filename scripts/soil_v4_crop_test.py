"""Shortcut check: does soil v4 still get it right when only the CENTRE of the photo is kept?

If the model used background / edges (sky, plants, white backdrop, tray), accuracy would fall on the
centre crop. Test photos only (clean split), 5-view TTA as in the main numbers. Laptop CPU, free.

    python -u scripts/soil_v4_crop_test.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.soil import dinov2_soil as S  # noqa: E402

OUT = ROOT / "results" / "soil_v4_crop_test.json"


def centre(img, frac):
    w, h = img.size
    cw, ch = int(w * frac), int(h * frac)
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


def main() -> int:
    from huggingface_hub import hf_hub_download
    from PIL import Image

    eng = S.SoilV4Engine("ankit-iiitdmj/iks-soil-v4-dinov2b", device="cpu")
    res = {}
    for name, repo, head in (("phantomfs", "ankit-iiitdmj/iks-soil-phantomfs", "soil_type"),
                             ("sirajganj", "ankit-iiitdmj/iks-soil-sirajganj-moisture", "moisture")):
        pq = {s: hf_hub_download(repo, f"data/{s}-00000-of-00001.parquet", repo_type="dataset")
              for s in ("train", "val", "test")}
        test = [r for r in S.old_records(name, head, ROOT / "data" / "soil_v4" / f"dedup_{name}.json", pq)
                if r["split"] == "test"]
        res[name] = {}
        for frac in (1.0, 0.6, 0.4):
            recs = []
            for r in test:
                img = centre(Image.open(io.BytesIO(r["image_bytes"])).convert("RGB"), frac)
                buf = io.BytesIO(); img.save(buf, format="PNG")
                recs.append({"image_bytes": buf.getvalue(), "labels": r["labels"]})
            p = S.predict_probs(eng.model, recs, None, "cpu", tta=True, batch=16)
            sc = S.score(p, recs, head, gates=())
            res[name][f"centre_{int(frac * 100)}pct"] = {"acc": sc["acc"], "macro_f1": sc["macro_f1"], "n": sc["n"]}
            print(name, f"centre {int(frac * 100)}%:", res[name][f"centre_{int(frac * 100)}pct"], flush=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
