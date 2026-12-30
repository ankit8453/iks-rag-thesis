"""Final end-to-end check: leaf + soil photo through the app's real path, without the web UI.

Uses ``app.loaders.load_all`` (the app's own loaders) and the same steps as app/streamlit_app.py:
guardrail -> YOLO leaf crop -> P2 disease model -> calibrated confidence gate -> Strategy S query ->
grounded answer -> disease Grad-CAM; soil v4 -> confidence gates -> book-cited soil note -> crop-soil
suitability. Writes results/app_full_check.json, results/app_full_check.md (what the screen would
show) and results/app_full_check_gradcam_*.png. Needs a GPU (Llama).

    python -u scripts/app_full_check.py
"""

from __future__ import annotations

import io
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LEAF_BASE = "https://raw.githubusercontent.com/pratikkayal/PlantDoc-Dataset/master/test/"
#: official PlantDoc test photos (P2 classified all three correctly in §6v)
LEAVES = {
    "Tomato Early blight leaf": "Tomato%20Early%20blight%20leaf/dscn3175.jpg",
    "Corn rust leaf": "Corn%20rust%20leaf/2256-body-1501555581-1.jpg",
    "Squash Powdery mildew leaf": "Squash%20Powdery%20mildew%20leaf/powdery-mildew-on-pumpkin-leaves-close-up-2.jpg",
}


def soil_photos(engine=None):
    """Held-out soil photos: Sirajganj clean-test wet + dry, and one unseen FRDR stony soil.

    The wet photo is the first wet test photo the model reads as wet above the gate (with ``engine``),
    so the run also exercises the wet -> cause-line path; the output says so.
    """
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from PIL import Image

    from src.soil import dinov2_soil as S

    repo = "ankit-iiitdmj/iks-soil-sirajganj-moisture"
    pq = {s: hf_hub_download(repo, f"data/{s}-00000-of-00001.parquet", repo_type="dataset")
          for s in ("train", "val", "test")}
    test = [r for r in S.old_records("sirajganj", "moisture", ROOT / "data" / "soil_v4" / "dedup_sirajganj.json", pq)
            if r["split"] == "test"]
    from src.soil.soil_note import GATES

    pick = {}
    for want in ("wet", "dry"):
        skipped = 0
        for r in (r for r in test if S.HEADS["moisture"][r["labels"]["moisture"]] == want):
            img = Image.open(io.BytesIO(r["image_bytes"])).convert("RGB")
            if want != "wet" or engine is None:
                break
            label, conf = engine.predict(img)["moisture"]
            if label == "wet" and conf >= GATES["moisture"]:
                break
            skipped += 1
        note = f" (first wet test photo read confidently; {skipped} earlier wet photo(s) skipped)" if skipped else ""
        pick[want] = (img, f"Sirajganj test photo, true moisture {want}{note}")
    frdr = "ankit-iiitdmj/iks-soil-frdr-small"
    labels = pd.read_csv(hf_hub_download(frdr, "labels.csv", repo_type="dataset"))
    split = json.loads(Path(hf_hub_download("ankit-iiitdmj/iks-soil-v4-dinov2b", "frdr_split.json")).read_text())
    t = labels[(labels["sample"].astype(str).map(split) == "test") & (labels["state"] == "dry")]
    row = t[(100 - t["%_2mm"]).map(S.stoniness_class) == 2].iloc[0]
    truth = (f"FRDR unseen soil {row['sample']}: dry, gravel {100 - row['%_2mm']:.0f} % (high), "
             f"fines {row['%_0.08mm']:.0f} % ({S.HEADS['texture'][S.texture_class(row['%_0.08mm'])]})")
    pick["stony"] = (Image.open(hf_hub_download(frdr, row["out_full"], repo_type="dataset")).convert("RGB"), truth)
    return pick


def main() -> int:
    import torch
    from PIL import Image

    from app import config as C
    from app import crop_soil
    from app.guardrail import is_leaf
    from app.loaders import load_all
    from src.disease import calibration as cal
    from src.explain.gradcam import disease_gradcam_eigen
    from src.soil import soil_note as N

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = load_all(device=dev, work_dir=Path("/content/_inference") if Path("/content").exists() else None)
    table = {r["class"]: r["query"] for r in json.loads((ROOT / C.SYMPTOM_TABLE_PATH).read_text(encoding="utf-8"))["classes"]
             if r.get("query")}
    soils = soil_photos(bundle.soil_engine)
    pairs = [("Tomato Early blight leaf", "wet"), ("Corn rust leaf", "stony"), ("Squash Powdery mildew leaf", "dry")]

    out, md = [], ["# Full app check (leaf + soil photo)\n"]
    for true_leaf, soil_key in pairs:
        leaf = Image.open(io.BytesIO(urllib.request.urlopen(LEAF_BASE + LEAVES[true_leaf]).read())).convert("RGB")
        soil_img, soil_truth = soils[soil_key]
        row = {"true_leaf": true_leaf, "soil_truth": soil_truth}
        md.append(f"## {true_leaf} + {soil_truth}\n")

        ok, reason = is_leaf(leaf, has_no_leaf_class=C.HAS_NO_LEAF_CLASS, disease_engine=bundle.disease_engine,
                             foreground_min=C.LEAF_FOREGROUND_MIN, foreground_max=C.LEAF_FOREGROUND_MAX,
                             segment_style=C.GUARDRAIL_SEGMENT_STYLE)
        row["guardrail_ok"] = bool(ok)
        if not ok:
            row["stopped"] = f"guardrail: {reason}"
            md.append(f"STOPPED at guardrail: {reason}\n"); out.append(row); continue
        crop, found = bundle.cropper.crop(leaf)
        x = crop if C.DISEASE_CLASSIFY_CROP else leaf
        pred = bundle.disease_engine.predict(x).prediction
        conf = cal.top_confidence(pred.logits, C.DISEASE_TEMPERATURE)
        healthy = C.is_healthy(pred.class_name)
        row.update({"leaf_found": bool(found), "pred": pred.class_name, "confidence": round(conf, 3),
                    "correct": pred.class_name == true_leaf})
        md.append(f"**Disease:** {pred.class_name} ({conf:.0%}) {'✓' if row['correct'] else '✗ (true: ' + true_leaf + ')'}\n")
        if conf < C.CONFIDENCE_ADVISE_MIN:
            row["stopped"] = "low confidence"; md.append("STOPPED: low confidence\n"); out.append(row); continue

        if not healthy:
            query = table[pred.class_name]
            rag = bundle.rag_pipeline.answer(query, k=C.DEFAULT_TOP_K)
            row.update({"query": query, "answer": rag.answer, "citations": list(rag.citations or [])})
            md += [f"**Query (Strategy S):** {query}\n", "**Grounded recommendation:**\n", rag.answer + "\n",
                   "Cited: " + " · ".join(row["citations"]) + "\n"]
            cam = disease_gradcam_eigen(x, bundle.disease_engine)
            png = ROOT / "results" / f"app_full_check_gradcam_{true_leaf.replace(' ', '_')}.png"
            Image.fromarray(cam.overlay_rgb).save(png)
            row["gradcam_png"] = png.name

        readings = bundle.soil_engine.predict(soil_img)
        note = N.build_soil_note(readings, diseased=not healthy)
        legacy = N.to_legacy(readings)
        row["soil_readings"] = {h: [l, round(c, 3)] for h, (l, c) in readings.items()}
        row["soil_note"] = [{"head": ln.head, "shown": ln.shown, "confidence": round(ln.confidence, 3),
                             "cites": [p["cite"] for p in ln.book_phrases]} for ln in note.lines]
        row["cause_link"] = note.disease_link
        md.append("**Soil:** " + "; ".join(f"{N.HEAD_NAMES[ln.head]} {ln.shown} ({ln.confidence:.0%})" for ln in note.lines) + "\n")
        if note.disease_link:
            md.append(f"**Possible cause:** \"{note.disease_link['phrase']}\" [{note.disease_link['cite']}]\n")
        for ln in (x for x in note.lines if x.book_phrases):
            md.append(f"*{N.HEAD_NAMES[ln.head]}: {ln.shown}*\n" + "".join(
                f"- \"{p['phrase']}\" [{p['cite']}]\n" for p in ln.book_phrases))
        cs = crop_soil.find(C.crop_from_disease(pred.class_name))
        if cs is not None:
            v = crop_soil.check_suitability(cs, **legacy)
            row["suitability"] = {"crop": cs.crop, "ok": v["ok"], "messages": v["messages"]}
            md.append(f"**Crop-soil suitability ({cs.crop}):** " + ("suitable" if v["ok"] else " / ".join(v["messages"])) + "\n")
        out.append(row)
        print(json.dumps({k: row[k] for k in row if k not in ("answer",)}, ensure_ascii=False)[:1500], flush=True)

    (ROOT / "results" / "app_full_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (ROOT / "results" / "app_full_check.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote results/app_full_check.json + .md + gradcam PNGs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
