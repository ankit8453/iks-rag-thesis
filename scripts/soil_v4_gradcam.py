"""Where does soil v4 look? Token Grad-CAM on test photos the model never trained on (laptop CPU, free).

Good = heat on the soil. Bad = heat on tray edges, labels, rulers, hands or background (a shortcut).
Writes results/soil_v4_gradcam/{phantomfs,sirajganj,frdr}.png + summary.json.

    python scripts/soil_v4_gradcam.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.soil import dinov2_soil as S  # noqa: E402

REPO = "ankit-iiitdmj/iks-soil-v4-dinov2b"
OUT = ROOT / "results" / "soil_v4_gradcam"


def grid(tiles, path, cols):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = -(-len(tiles) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.9))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (img, title, ok) in zip(axes.flat, tiles):
        ax.imshow(img)
        ax.set_title(title, fontsize=7, color="black" if ok is None else ("green" if ok else "red"))
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> int:
    import numpy as np
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from PIL import Image

    OUT.mkdir(parents=True, exist_ok=True)
    eng = S.SoilV4Engine(REPO, device="cpu")
    summary = {}

    def tile_pair(img, head, true):
        ov, heat, label, conf = eng.gradcam(img, head)
        crop = S._Views().base.transforms[1](S._Views().base.transforms[0](img.convert("RGB")))
        # share of heat in the outer 15 % border of the view (tray edges / background live there)
        b = int(0.15 * S.IMAGE_SIZE)
        m = np.ones_like(heat, bool); m[b:-b, b:-b] = False
        return [(np.asarray(crop), f"true {true}", None),
                (ov, f"{head}: {label} {conf:.0%}", label == true)], float(heat[m].sum() / heat.sum()), label == true

    for name, repo, head, per in (("phantomfs", "ankit-iiitdmj/iks-soil-phantomfs", "soil_type", 2),
                                  ("sirajganj", "ankit-iiitdmj/iks-soil-sirajganj-moisture", "moisture", 3)):
        pq = {s: hf_hub_download(repo, f"data/{s}-00000-of-00001.parquet", repo_type="dataset")
              for s in ("train", "val", "test")}
        recs = [r for r in S.old_records(name, head, ROOT / "data" / "soil_v4" / f"dedup_{name}.json", pq)
                if r["split"] == "test"]
        pick, seen = [], {}
        for r in recs:
            c = r["labels"][head]
            if seen.get(c, 0) < per:
                pick.append(r); seen[c] = seen.get(c, 0) + 1
        tiles, border, right = [], [], 0
        for r in pick:
            img = Image.open(io.BytesIO(r["image_bytes"])).convert("RGB")
            t, bf, ok = tile_pair(img, head, S.HEADS[head][r["labels"][head]])
            tiles += t; border.append(bf); right += ok
        grid(tiles, OUT / f"{name}.png", cols=6)
        summary[name] = {"n": len(pick), "correct": right, "mean_border_heat": round(float(np.mean(border)), 3)}
        print(name, summary[name], flush=True)

    # FRDR: 2 unseen test soils per stoniness class, one dry + one moist photo each
    labels = pd.read_csv(hf_hub_download("ankit-iiitdmj/iks-soil-frdr-small", "labels.csv", repo_type="dataset"))
    split = json.loads(Path(hf_hub_download(REPO, "frdr_split.json")).read_text())
    test = labels[labels["sample"].astype(str).map(split) == "test"].copy()
    test["stony"] = (100 - test["%_2mm"]).map(S.stoniness_class)
    tiles, border, right, n = [], [], 0, 0
    for c in range(3):
        both = test.groupby("sample")["state"].nunique()
        for s in sorted(x for x in test[test["stony"] == c]["sample"].unique() if both[x] == 2)[:2]:
            for state in ("dry", "moist"):
                row = test[(test["sample"] == s) & (test["state"] == state)].iloc[0]
                img = Image.open(hf_hub_download("ankit-iiitdmj/iks-soil-frdr-small", row["out_full"],
                                                 repo_type="dataset")).convert("RGB")
                truth = {"moisture": state, "texture": S.HEADS["texture"][S.texture_class(row["%_0.08mm"])],
                         "stoniness": S.HEADS["stoniness"][c]}
                crop = S._Views().base.transforms[1](S._Views().base.transforms[0](img))
                tiles.append((np.asarray(crop), f"soil {s} {state}", None))
                for head in ("moisture", "texture", "stoniness"):
                    t, bf, ok = tile_pair(img, head, truth[head])
                    tiles.append(t[1]); border.append(bf); right += ok; n += 1
    grid(tiles, OUT / "frdr.png", cols=4)
    summary["frdr"] = {"n_head_checks": n, "correct": right, "mean_border_heat": round(float(np.mean(border)), 3)}
    summary["note"] = ("border = outer 15 % of the 224 view = 51 % of its area; uniform heat would give 0.51. "
                       "Lower = heat concentrated in the middle of the view.")
    print("frdr", summary["frdr"], flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
