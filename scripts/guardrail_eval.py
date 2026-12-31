"""Leaf guardrail: how many real leaves does it refuse, and how many wrong uploads does it stop?

Found 2026-12-31 (EXPERIMENT_LOG §6ab, full app check): the rembg foreground check (8-92 %) refused 2 of 3
official PlantDoc test leaves. This measures candidate checks on
  * leaves   = all 236 official PlantDoc test photos (must PASS)
  * not leaf = clean-test soil photos: Phantom-fs 96 (soil, fields, mountains) + Sirajganj 112 (must be REFUSED;
               a soil photo in the leaf slot is the most likely wrong upload)
Candidates: old rembg check; YOLO leaf detector (the app's own LeafCropper weights) at several confidences;
YOLO OR rembg; green-pixel fraction (app.guardrail.green_fraction), alone and OR rembg. Chosen: green >= 5 %
(EXPERIMENT_LOG §6ad). Laptop CPU, free (~14 min, mostly rembg). Writes results/guardrail_eval.json.

    python -u scripts/guardrail_eval.py <scratch dir for downloaded photos>
"""

from __future__ import annotations

import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TREE_URL = "https://api.github.com/repos/pratikkayal/PlantDoc-Dataset/git/trees/master?recursive=1"
RAW = "https://raw.githubusercontent.com/pratikkayal/PlantDoc-Dataset/master/"
THRESHOLDS = (0.10, 0.25, 0.40, 0.55)
GREEN_THRESHOLDS = (0.02, 0.05, 0.10, 0.15, 0.20)
OLD_FG_BAND = (0.08, 0.92)              # the app's guardrail before §6ad (rembg 'field' style)
OUT = ROOT / "results" / "guardrail_eval.json"


def plantdoc_test(cache: Path):
    from PIL import Image

    tree_file = cache / "pd_tree.json"
    if not tree_file.exists():
        tree_file.write_bytes(urllib.request.urlopen(TREE_URL, timeout=60).read())
    files = sorted(t["path"] for t in json.loads(tree_file.read_text())["tree"]
                   if t["type"] == "blob" and t["path"].startswith("test/"))
    out = []
    for rel in files:
        local = cache / "plantdoc" / "".join("_" if c in '?*:"<>|' else c for c in rel)
        if not local.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(urllib.request.urlopen(RAW + urllib.parse.quote(rel), timeout=60).read())
        try:
            img = Image.open(local).convert("RGB")
        except Exception:
            continue                       # unreadable files are dropped, as in the official split loader
        out.append((rel, img))
    return out


def soil_negatives():
    from huggingface_hub import hf_hub_download
    from PIL import Image

    from src.soil import dinov2_soil as S

    out = []
    for name, repo, head in (("phantomfs", "ankit-iiitdmj/iks-soil-phantomfs", "soil_type"),
                             ("sirajganj", "ankit-iiitdmj/iks-soil-sirajganj-moisture", "moisture")):
        pq = {s: hf_hub_download(repo, f"data/{s}-00000-of-00001.parquet", repo_type="dataset")
              for s in ("train", "val", "test")}
        for k, r in enumerate(x for x in S.old_records(name, head, ROOT / "data" / "soil_v4" / f"dedup_{name}.json", pq)
                              if x["split"] == "test"):
            out.append((f"{name}/{k}", Image.open(io.BytesIO(r["image_bytes"])).convert("RGB")))
    return out


def main() -> int:
    from app import config as C
    from app.guardrail import green_fraction
    from src.disease.leaf_detect import LeafCropper
    from src.disease.segment import segment

    cache = Path(sys.argv[1]); cache.mkdir(parents=True, exist_ok=True)
    yolo = LeafCropper(repo=C.YOLO_LEAF_REPO, conf=C.YOLO_CONF)._ensure_model()
    sets = {"leaf": plantdoc_test(cache), "not_leaf": soil_negatives()}
    print({k: len(v) for k, v in sets.items()}, flush=True)

    rows, t0, n = [], time.time(), sum(len(v) for v in sets.values())
    for kind, items in sets.items():
        for name, img in items:
            res = yolo.predict(img, verbose=False, conf=0.01)[0]
            yconf = float(res.boxes.conf.max()) if res.boxes is not None and len(res.boxes) else 0.0
            frac = float(segment(img, style="field").foreground_fraction)
            rows.append({"kind": kind, "name": name, "yolo_conf": round(yconf, 4), "rembg_fg": round(frac, 4),
                         "green": round(green_fraction(img), 4)})
            if len(rows) % 25 == 0:
                el = time.time() - t0
                print(f"  {len(rows)}/{n}  {el / 60:.1f} min, eta {el / len(rows) * (n - len(rows)) / 60:.0f} min",
                      flush=True)

    def rembg_ok(r):
        return OLD_FG_BAND[0] <= r["rembg_fg"] <= OLD_FG_BAND[1]

    rules = {"old (rembg 8-92 %)": rembg_ok}
    for t in THRESHOLDS:
        rules[f"YOLO conf >= {t:.2f}"] = (lambda r, t=t: r["yolo_conf"] >= t)
        rules[f"YOLO >= {t:.2f} OR rembg"] = (lambda r, t=t: r["yolo_conf"] >= t or rembg_ok(r))
    for t in GREEN_THRESHOLDS:
        rules[f"green >= {t:.2f}"] = (lambda r, t=t: r["green"] >= t)
        rules[f"green >= {t:.2f} OR rembg"] = (lambda r, t=t: r["green"] >= t or rembg_ok(r))
    summary = {}
    for name, ok in rules.items():
        leaf = [ok(r) for r in rows if r["kind"] == "leaf"]
        neg = [not ok(r) for r in rows if r["kind"] == "not_leaf"]
        summary[name] = {"leaves_passed": f"{sum(leaf)}/{len(leaf)}", "leaf_pass_rate": round(sum(leaf) / len(leaf), 4),
                         "wrong_uploads_refused": f"{sum(neg)}/{len(neg)}",
                         "refuse_rate": round(sum(neg) / len(neg), 4)}
        print(f"{name:28} leaves passed {summary[name]['leaves_passed']:>8} ({summary[name]['leaf_pass_rate']:.1%})   "
              f"soil photos refused {summary[name]['wrong_uploads_refused']:>8} ({summary[name]['refuse_rate']:.1%})")
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT), f"in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
