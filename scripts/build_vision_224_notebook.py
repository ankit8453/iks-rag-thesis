"""Generate notebooks/vision_v2_224.ipynb: the P2 disease model trained at 224 px instead of 448 px (one run).

Why (EXPERIMENT_LOG §6ac, decided by Ankit 2026-12-31): at 448 px our model costs 724 GFLOPs per photo; at 224 px
it would cost 162 GFLOPs, the same as TGDA-CLIP (77.71) and 9-12x less than the fusion papers. Run this one
seed FIRST; its accuracy decides at which size the 5-run check is done.
Built from scripts/build_vision_5runs_notebook.py so the recipe is identical; the only changes are listed in
REPLACE below: FT_RES 448 -> 224, one seed (42 = run 1's seed, so the train/val split is the same as the 448 px
run), a NEW output repo, and a last cell that compares with run 1 (448 px) on the same 236 test photos
(McNemar) and times both sizes on the GPU.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_vision_5runs_notebook as B  # noqa: E402

OUT = ROOT / "notebooks" / "vision_v2_224.ipynb"

# (cell index, old text, new text): each old text must occur exactly once in that cell.
REPLACE = [
    (4, 'SEEDS       = [1, 2, 3, 4]         # runs 2-5; run 1 = existing P2 (seed 42)',
        'SEEDS       = [42]                 # same seed as run 1 (448 px) -> same train/val split'),
    (4, 'FT_RES      = 448', 'FT_RES      = 224                # the ONLY recipe change (run 1 = 448)'),
    (4, 'OUT_REPO    = "ankit-iiitdmj/iks-disease-v2-5runs"       # NEW private repo',
        'OUT_REPO    = "ankit-iiitdmj/iks-disease-v2-224"         # NEW private repo'),
    (4, 'WORK        = "/content/v2runs"', 'WORK        = "/content/v2_224"'),
    (4, 'b"5-run job started"', 'b"224 px job started"'),
    (13, "## Cell 6: train + test each seed (P2 recipe, unchanged; ~1.5 h per seed on L4)",
         "## Cell 6: train + test at 224 px (P2 recipe, only the size changed; ~30-40 min on L4)"),
]

INTRO = """\
# Disease model at 224 px (one run): does the small size keep the accuracy?

At 448 px our model costs **724 GFLOPs** per photo; at **224 px** it costs **162 GFLOPs**, the same as the
cheapest recent paper (TGDA-CLIP, 77.71 %) and 9-12x less than the multi-model papers (El Karch ~1,900, Göz
1,518). This notebook trains the **same P2 recipe at 224 px** (same seed 42 as the 448 px run, so the same
train/val split) and compares it with the 448 px run on the **same 236 test photos**.
**Decision after this run:** which size the 5-run check uses.

**Runtime: L4 GPU.** Run Cell 0 (paste a WRITE token), then Cells 1-7 in order. About **15 min setup + 30-40 min
training**. Results go to the NEW private repo `ankit-iiitdmj/iks-disease-v2-224` at once; if Colab disconnects,
run all cells again (a finished run is skipped). All other repos are only read, never changed.
Cell 7 downloads `vision_224.zip`: put it in the repo root.
"""

CELL7_MD = "## Cell 7: 224 px vs 448 px (run 1) on the same test photos + GPU time per photo + download"
CELL7 = """\
from scipy.stats import binomtest
p2 = json.load(open(hf_hub_download(P2_REPO, "v2p2_results.json", token=HF_TOKEN)))
r448 = [r for r in p2["results"] if r.get("variant") == "p2_dinov2l_bgaug"][0]
r224 = json.load(open(f"{WORK}/seed_42.json") if os.path.exists(f"{WORK}/seed_42.json")
                 else open(hf_hub_download(OUT_REPO, "seed_42.json", token=HF_TOKEN)))
KEYS = ["top1_full", "top1_full_dedup", "macro_f1_full", "healthy_vs_diseased_full", "top1_crop",
        "top1_hide_all", "top1_bg_only", "best_val"]
print(f"{'':28}{'448 px (run 1)':>16}{'224 px':>10}")
for k in KEYS: print(f"{k:28}{r448.get(k)!s:>16}{r224.get(k)!s:>10}")

# same 236 photos, same order (Cell 2 checks) -> paired McNemar test on right/wrong
p448 = np.load(hf_hub_download(P2_REPO, "probs_p2_dinov2l_bgaug.npz", token=HF_TOKEN))["full"].argmax(1)
p224 = np.load(f"{WORK}/probs_seed_42.npz" if os.path.exists(f"{WORK}/probs_seed_42.npz")
               else hf_hub_download(OUT_REPO, "probs_seed_42.npz", token=HF_TOKEN))["full"].argmax(1)
assert len(p448) == len(p224) == len(y_te)
assert abs((p448 == y_te).mean() * 100 - r448["top1_full"]) < 0.01, "448 px answers do not match run 1"
only448 = int(((p448 == y_te) & (p224 != y_te)).sum()); only224 = int(((p224 == y_te) & (p448 != y_te)).sum())
mc_p = binomtest(only224, only224 + only448, 0.5).pvalue if only224 + only448 else 1.0
print(f"\\nright only at 448: {only448} | right only at 224: {only224} | McNemar p = {mc_p:.3f}")

# GPU time per photo (batch 1, bf16, after warm-up): same network, both input sizes
net = DinoNet().to(dev).eval(); TIME = {}
with torch.no_grad():
    for res in (224, 448):
        x = torch.randn(1, 3, res, res, device=dev)
        for _ in range(10):
            with AC(): net(x)
        torch.cuda.synchronize(); ts = []
        for _ in range(50):
            t = time.perf_counter()
            with AC(): net(x)
            torch.cuda.synchronize(); ts.append((time.perf_counter() - t) * 1000)
        TIME[res] = round(float(np.median(ts)), 2)
print("GPU ms per photo (L4, batch 1, no flip-TTA):", TIME)
del net; gc.collect(); torch.cuda.empty_cache()

out = {"r224": r224, "r448_run1": {k: r448.get(k) for k in KEYS + ["minutes"]},
       "mcnemar": {"right_only_448": only448, "right_only_224": only224, "p": round(float(mc_p), 4)},
       "gpu_ms_per_photo_L4": TIME, "gflops_per_photo": {"224": 162.0, "448": 723.6}}
with open(f"{WORK}/v224_summary.json", "w") as f: json.dump(out, f, indent=1)
api.upload_file(path_or_fileobj=f"{WORK}/v224_summary.json", path_in_repo="v224_summary.json", repo_id=OUT_REPO)
import zipfile
with zipfile.ZipFile("/content/vision_224.zip", "w") as z:
    z.write(f"{WORK}/v224_summary.json", "v224_summary.json")
from google.colab import files
files.download("/content/vision_224.zip")
print(f"total {(time.time() - T_START) / 60:.0f} min")"""


def build() -> list[dict]:
    cells = json.loads(json.dumps(B.CELLS))          # deep copy; the 5-run notebook is not touched
    cells[0] = B.md(INTRO)
    for i, old, new in REPLACE:
        src = "".join(cells[i]["source"])
        assert src.count(old) == 1, (i, old)
        cells[i]["source"] = src.replace(old, new).splitlines(True)
    assert "Cell 7" in "".join(cells[15]["source"]), "cell layout changed"
    cells[15] = B.md(CELL7_MD)
    cells[16] = B.code(CELL7)
    return cells


def main() -> None:
    nb = {"cells": build(), "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4"},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
