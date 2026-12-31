"""Generate notebooks/vision_v2_5runs_224.ipynb: the 5-run check at 224 px (decided by Ankit 2026-12-31, §6ae).

Run 1 = the 224 px run already done (seed 42, `iks-disease-v2-224`: seed_42.json + probs), so it is skipped
automatically; runs 2-5 = seeds 1-4, same code. Built from scripts/build_vision_5runs_notebook.py so the recipe
is identical; the only changes are in REPLACE / the extra code below:
  * FT_RES 448 -> 224, SEEDS [42, 1, 2, 3, 4], output repo `iks-disease-v2-224`;
  * seed CAM_SEED (=1) saves its model to HF and gets the Grad-CAM leaf check, with gradcam_dino + leaf_mask
    copied unchanged from notebooks/vision_v2_phase2.ipynb (448 px run 1: 89.3 % of the heat on leaf boxes);
  * the summary cell reads all 5 runs from `iks-disease-v2-224` and shows the 448 px run 1 for comparison.
The 448 px 5-run notebook (vision_v2_5runs.ipynb) is not changed; it stays as the fallback.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_vision_5runs_notebook as B  # noqa: E402

OUT = ROOT / "notebooks" / "vision_v2_5runs_224.ipynb"

INTRO = """\
# Disease model at 224 px: 5 training runs -> mean ± spread (+ Grad-CAM leaf check)

The 224 px run (seed 42) gave **78.81 %** on the official PlantDoc test vs 79.66 % at 448 px (McNemar p = 0.86,
no real difference) at **4.5x less compute** (162 vs 724 GFLOPs per photo). This notebook trains the **same
recipe with 4 more seeds** (1, 2, 3, 4); run 1 = the seed-42 run already on HF, so it is skipped. Seed 1 also
saves its model and gets the **Grad-CAM check** (how much of the heat falls on the leaves).

**Runtime: L4 GPU.** Run Cell 0 (paste a WRITE token), then Cells 1-7 in order. About **15 min setup + ~35 min
per seed = ~2.5 h**: keep the tab open. Each finished seed is saved to the private repo
`ankit-iiitdmj/iks-disease-v2-224` at once. **If Colab disconnects:** reconnect, run all cells again; finished
seeds are skipped. All other repos are only read, never changed.
Cell 7 downloads `vision_224_5runs.zip`: put it in the repo root.
"""

GRADCAM = '''

def leaf_mask(info, W, H, R):                 # copied unchanged from vision_v2_phase2.ipynb
    m = np.zeros((R, R), np.float32)
    for b in info["boxes"]:
        x1, y1, x2, y2 = b[:4]
        m[int(y1 * R / H):max(int(y1 * R / H) + 1, int(math.ceil(y2 * R / H))),
          int(x1 * R / W):max(int(x1 * R / W) + 1, int(math.ceil(x2 * R / W)))] = 1
    return m

def gradcam_dino(net, idx, tf, R):            # copied unchanged from vision_v2_phase2.ipynb
    """Grad-CAM on the tokens entering the last DINOv2 block, for the predicted class.
    energy = share of the heatmap inside the YOLO leaf boxes; area = share of the image that is leaf box."""
    store = {}
    def pre(mod, args, kwargs):
        store["a"] = args[0] if args else kwargs["hidden_states"]
    hnd = net.b.encoder.layer[-1].register_forward_pre_hook(pre, with_kwargs=True)
    net.eval(); cams, energy, area, pred = [], [], [], []
    try:
        for i in idx:
            im = Image.open(te_paths[i]).convert("RGB"); W, H = im.size
            x = tf(im).unsqueeze(0).to(dev)
            with torch.enable_grad(), AC():
                lo = net(x)
            c = int(lo.float().argmax(1)); a = store["a"]
            g = torch.autograd.grad(lo[0, c].float(), a)[0]
            A, G = a[0, 1:].detach().float(), g[0, 1:].detach().float()
            n = int(round(math.sqrt(A.shape[0])))
            cam = torch.relu(A @ G.mean(0)).reshape(n, n)
            cam = cam / (cam.max() + 1e-8)
            up = F.interpolate(cam[None, None], size=(R, R), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            m = leaf_mask(BOX_TE[i], W, H, R)
            energy.append(float((up * m).sum() / (up.sum() + 1e-8))); area.append(float(m.mean()))
            cams.append(cam.cpu().numpy().astype(np.float16)); pred.append(c)
    finally:
        hnd.remove()
    return {"idx": np.array(idx), "cams": np.stack(cams), "energy": np.array(energy),
            "area": np.array(area), "pred": np.array(pred)}'''

CAM_STEP = '''    r = full_eval(net, f"seed_{seed}", {"seed": seed, "best_val": round(best, 2), "val_curve": hist})
    if seed == CAM_SEED:                      # model saved to HF first, then the Grad-CAM leaf check
        torch.save(best_state, f"{WORK}/model_seed_{seed}.pt")
        api.upload_file(path_or_fileobj=f"{WORK}/model_seed_{seed}.pt", path_in_repo=f"model_seed_{seed}.pt",
                        repo_id=OUT_REPO)
        cam = gradcam_dino(net, BOX_IDX, eval_tf(FT_RES, IMNET), FT_RES)
        r["cam_energy_in_leaf"] = round(float(cam["energy"].mean()) * 100, 1)
        r["leaf_box_area"] = round(float(cam["area"].mean()) * 100, 1)
        np.savez_compressed(f"{WORK}/cams_seed_{seed}.npz", **cam)
        api.upload_file(path_or_fileobj=f"{WORK}/cams_seed_{seed}.npz", path_in_repo=f"cams_seed_{seed}.npz",
                        repo_id=OUT_REPO)
        print(f"Grad-CAM: {r['cam_energy_in_leaf']} % of the heat on leaf boxes "
              f"(leaf boxes = {r['leaf_box_area']} % of the image; 448 px run 1: 89.3 % vs 69.3 %)", flush=True)'''

SUMMARY_MD = "## Cell 7: 5-run summary at 224 px (+ 448 px run 1 for comparison) + download"
SUMMARY = """\
import pandas as pd
runs = [json.load(open(f"{WORK}/seed_{s}.json") if os.path.exists(f"{WORK}/seed_{s}.json")
                  else open(hf_hub_download(OUT_REPO, f"seed_{s}.json", token=HF_TOKEN))) for s in SEEDS]
KEYS = ["top1_full", "top1_full_dedup", "macro_f1_full", "healthy_vs_diseased_full", "top1_crop",
        "top1_hide_all", "top1_bg_only", "best_val"]
df = pd.DataFrame([{"seed": r["seed"], **{k: r.get(k) for k in KEYS}} for r in runs])
print(df.to_string(index=False))
summary = {"res": FT_RES, "n_runs": len(runs), "seeds": [r["seed"] for r in runs],
           **{k: {"mean": round(float(df[k].mean()), 2), "std": round(float(df[k].std(ddof=1)), 2),
                  "min": float(df[k].min()), "max": float(df[k].max())} for k in KEYS}}
cam_run = [r for r in runs if "cam_energy_in_leaf" in r]
if cam_run:
    summary["gradcam_seed"] = cam_run[0]["seed"]
    summary["cam_energy_in_leaf"] = cam_run[0]["cam_energy_in_leaf"]
    summary["leaf_box_area"] = cam_run[0]["leaf_box_area"]
p2 = json.load(open(hf_hub_download(P2_REPO, "v2p2_results.json", token=HF_TOKEN)))
r448 = [r for r in p2["results"] if r.get("variant") == "p2_dinov2l_bgaug"][0]
summary["r448_run1"] = {k: r448.get(k) for k in KEYS + ["cam_energy_in_leaf", "leaf_box_area"]}
print(f"\\n224 px, official PlantDoc test, {len(runs)} runs:")
for k in KEYS:
    print(f"  {k:26} {summary[k]['mean']:6.2f} ± {summary[k]['std']:.2f}   (448 px run 1: {r448.get(k)})")
if cam_run:
    print(f"  Grad-CAM heat on leaf boxes (seed {summary['gradcam_seed']}): {summary['cam_energy_in_leaf']} % "
          f"(boxes = {summary['leaf_box_area']} % of the image) | 448 px run 1: {r448.get('cam_energy_in_leaf')} %")
print("published (official split): TGDA-CLIP 77.71 ± 0.99 (5 runs) | Göz 78.9 (same 236 photos) | "
      "El Karch 76.97 ± 1.48 (5 runs, 268 photos)")
with open(f"{WORK}/five_runs_224_summary.json", "w") as f:
    json.dump({"summary": summary, "runs": runs}, f, indent=1)
api.upload_file(path_or_fileobj=f"{WORK}/five_runs_224_summary.json", path_in_repo="five_runs_224_summary.json",
                repo_id=OUT_REPO)
import zipfile
with zipfile.ZipFile("/content/vision_224_5runs.zip", "w") as z:
    z.write(f"{WORK}/five_runs_224_summary.json", "five_runs_224_summary.json")
    for s in SEEDS:
        fn = f"seed_{s}.json"
        z.write(f"{WORK}/{fn}" if os.path.exists(f"{WORK}/{fn}") else hf_hub_download(OUT_REPO, fn, token=HF_TOKEN), fn)
from google.colab import files
files.download("/content/vision_224_5runs.zip")
print(f"total {(time.time() - T_START) / 60:.0f} min")"""

# (cell index, old text, new text): each old text must occur exactly once in that cell.
REPLACE = [
    (4, 'SEEDS       = [1, 2, 3, 4]         # runs 2-5; run 1 = existing P2 (seed 42)',
        'SEEDS       = [42, 1, 2, 3, 4]     # run 1 = seed 42 (already on HF -> skipped); runs 2-5 = seeds 1-4\n'
        'CAM_SEED    = 1                    # this seed saves its model + gets the Grad-CAM leaf check'),
    (4, 'FT_RES      = 448', 'FT_RES      = 224                # 224 px (the 448 px notebook is the fallback)'),
    (4, 'OUT_REPO    = "ankit-iiitdmj/iks-disease-v2-5runs"       # NEW private repo',
        'OUT_REPO    = "ankit-iiitdmj/iks-disease-v2-224"         # holds the seed-42 run already'),
    (4, 'WORK        = "/content/v2runs"', 'WORK        = "/content/v2_224_5runs"'),
    (4, 'b"5-run job started"', 'b"224 px 5-run job started"'),
    (7, "## Cell 3: common code (copied from Phase 2: model, test conditions, prediction, scoring)",
        "## Cell 3: common code (copied from Phase 2: model, test conditions, prediction, scoring, Grad-CAM)"),
    (8, '    np.savez_compressed(f"{WORK}/probs_{tag}.npz", **out)\n    return r',
        '    np.savez_compressed(f"{WORK}/probs_{tag}.npz", **out)\n    return r' + GRADCAM),
    (13, "## Cell 6: train + test each seed (P2 recipe, unchanged; ~1.5 h per seed on L4)",
         "## Cell 6: train + test each seed at 224 px (~35 min per seed on L4; seed 1 also saves the model + Grad-CAM)"),
    (14, '    r = full_eval(net, f"seed_{seed}", {"seed": seed, "best_val": round(best, 2), "val_curve": hist})',
         CAM_STEP),
]


def build() -> list[dict]:
    cells = json.loads(json.dumps(B.CELLS))          # deep copy; the 448 px notebook is not touched
    cells[0] = B.md(INTRO)
    for i, old, new in REPLACE:
        src = "".join(cells[i]["source"])
        assert src.count(old) == 1, (i, old)
        cells[i]["source"] = src.replace(old, new).splitlines(True)
    assert "Cell 7" in "".join(cells[15]["source"]), "cell layout changed"
    cells[15] = B.md(SUMMARY_MD)
    cells[16] = B.code(SUMMARY)
    return cells


def main() -> None:
    nb = {"cells": build(), "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4"},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
