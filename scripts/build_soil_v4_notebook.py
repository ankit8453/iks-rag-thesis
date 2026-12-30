"""Generate notebooks/soil_v4_training.ipynb (soil v4 model + soil-in-advice answers).

Same generator pattern as the other phase notebooks: the notebook is reviewable as plain Python.
Design: EXPERIMENT_LOG §6y (model), §6z + option D (advice with soil passages).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "soil_v4_training.ipynb"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source.splitlines(True)}


CELLS = [
    md("""\
# Soil v4: one DINOv2-Base model with 4 heads, then advice with soil passages

**Part A (Cells 2-6): train and test the new soil model.**
Heads: soil type (Phantom-fs), moisture (FRDR + Sirajganj), texture and stoniness (FRDR sieve data).
FRDR is split by soil sample, so no soil appears in both train and test. The old sets use the
clean split from `scripts/soil_dedup.py` (copies and test leaks removed, §6y).
The model goes to a NEW private repo `ankit-iiitdmj/iks-soil-v4-dinov2b`. The current soil model is not touched.

**Part B (Cells 7-8): advice with and without the soil reading (option D).**
17 disease queries x (no soil + 4 soil readings) = 85 answers. Every answer is saved to disk the moment
it exists. Scoring is done later on the laptop (free).
Part B needs only Cell 1, so after a disconnect you can run Cell 1 and then go straight to Cell 7.

**Runtime: L4 GPU** (Runtime > Change runtime type). Run Cells 1-9 in order.
Rough time: download 25-40 min, training 20-30 min, test 5 min, 85 answers about 1.5 h.
**Cell 9 downloads `soil_v4_results.zip`. Put it in the repo root.**
"""),

    md("## Cell 1: clone + dependencies"),
    code("""\
import os, shutil, subprocess, sys

REPO_PATH = "/content/iks-rag-thesis"
REPO_URL = "https://github.com/ankit8453/iks-rag-thesis.git"
BRANCH = "main"

os.chdir("/content")
shutil.rmtree(REPO_PATH, ignore_errors=True)
env = os.environ.copy()
env["GIT_LFS_SKIP_SMUDGE"] = "1"
r = subprocess.run(["git", "clone", "--branch", BRANCH, REPO_URL, REPO_PATH], env=env,
                   capture_output=True, text=True)
if r.returncode != 0:
    print(r.stdout); print(r.stderr)
    raise RuntimeError(f"git clone failed (exit {r.returncode})")
os.chdir(REPO_PATH); sys.path.insert(0, REPO_PATH)

DEPS = [
    "transformers>=4.44,<4.50", "accelerate>=0.34", "bitsandbytes>=0.44",
    "sentence-transformers>=3.0", "chromadb>=0.5", "rank_bm25>=0.2.2",
    "datasets>=2.20", "huggingface_hub>=0.24", "pyyaml>=6.0", "pydantic>=2.7", "timm",
]
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *DEPS], capture_output=True, text=True)
if r.returncode != 0:
    print("\\n".join(r.stdout.splitlines()[-30:]))
    raise RuntimeError("pip install failed")

from huggingface_hub import login
login()

import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), \\
    "Use an L4 runtime (Runtime > Change runtime type)"
RES = "/content/soil_v4_results"; os.makedirs(RES, exist_ok=True)
HF_REPO = "ankit-iiitdmj/iks-soil-v4-dinov2b"     # NEW repo; the current soil model is not touched"""),

    md("## Cell 2: download the data\n\n"
       "FRDR: only the whole-tray photo and the centre crop of each photo (about 25k files). "
       "If the Hub slows the download down, the cell waits 2 minutes and carries on from where it stopped."),
    code("""\
import time
from huggingface_hub import hf_hub_download, snapshot_download

FRDR_DIR = "/content/frdr"
for attempt in range(1, 21):
    try:
        snapshot_download("ankit-iiitdmj/iks-soil-frdr-small", repo_type="dataset", local_dir=FRDR_DIR,
                          allow_patterns=["labels.csv", "*__full.jpg", "*__c2.jpg"], max_workers=8)
        break
    except Exception as e:
        print(f"attempt {attempt} stopped ({type(e).__name__}: {str(e)[:150]}); waiting 2 min", flush=True)
        time.sleep(120)
else:
    raise RuntimeError("FRDR download kept failing")

OLD = {"phantomfs": ("ankit-iiitdmj/iks-soil-phantomfs", "soil_type"),
       "sirajganj": ("ankit-iiitdmj/iks-soil-sirajganj-moisture", "moisture")}
OLD_PARQUETS = {name: {s: hf_hub_download(repo, f"data/{s}-00000-of-00001.parquet", repo_type="dataset")
                       for s in ("train", "val", "test")} for name, (repo, _) in OLD.items()}
print("data ready")"""),

    md("## Cell 3: build the train / val / test lists\n\n"
       "Expected: FRDR 218 / 47 / 46 soils; Phantom-fs 881 / 105 / 96; Sirajganj 914 / 112 / 112."),
    code("""\
import json
from collections import Counter
from src.soil import dinov2_soil as S

frdr = S.frdr_records(f"{FRDR_DIR}/labels.csv", FRDR_DIR, seed=0)
old = []
for name, (_, head) in OLD.items():
    old += S.old_records(name, head, f"data/soil_v4/dedup_{name}.json", OLD_PARQUETS[name])
records = frdr + old

def subset(source, split):
    return [r for r in records if r["source"] == source and r["split"] == split]

print("photos:", dict(sorted(Counter((r["source"], r["split"]) for r in records).items())))
print("FRDR soils:", dict(Counter(sp for sp in {r["sample"]: r["split"] for r in frdr}.values())))
for h in ("moisture", "texture", "stoniness"):
    print(f"FRDR train {h}:", dict(Counter(S.HEADS[h][r["labels"][h]] for r in subset("frdr", "train"))))
COUNTS = {f"{s}/{sp}": len(subset(s, sp)) for s in ("frdr", "phantomfs", "sirajganj")
          for sp in ("train", "val", "test")}"""),

    md("## Cell 4: train\n\n"
       "12 rounds of 6,000 photos (each data set gets an equal third). After each round the model is checked on "
       "the val photos; the best round (mean of 5 val accuracies) is kept."),
    code("""\
import random, time
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

random.seed(0); np.random.seed(0); torch.manual_seed(0)
EPOCHS, PER_EPOCH, BATCH = 12, 6000, 64
STEPS_PER_EPOCH = PER_EPOCH // BATCH
STEPS = EPOCHS * STEPS_PER_EPOCH
OUT = "/content/soil_v4_model"; os.makedirs(OUT, exist_ok=True)

train = [r for r in records if r["split"] == "train"]
dl = DataLoader(S.SoilDataset(train, S.train_transform()), batch_size=BATCH,
                sampler=S.balanced_sampler(train, STEPS * BATCH, seed=0),
                num_workers=os.cpu_count(), pin_memory=True, drop_last=True)

model = S.build_model().cuda()
opt = torch.optim.AdamW([{"params": model.b.parameters(), "lr": 2e-5},
                         {"params": model.heads.parameters(), "lr": 1e-3}], weight_decay=0.05)
sched = get_cosine_schedule_with_warmup(opt, int(0.05 * STEPS), STEPS)

VAL = {"phantomfs/soil_type": ("phantomfs", "soil_type"), "sirajganj/moisture": ("sirajganj", "moisture"),
       "frdr/moisture": ("frdr", "moisture"), "frdr/texture": ("frdr", "texture"),
       "frdr/stoniness": ("frdr", "stoniness")}
W = os.cpu_count()
val_recs = {s: subset(s, "val") for s in ("frdr", "phantomfs", "sirajganj")}

def validate():
    probs = {s: S.predict_probs(model, recs, "full", "cuda", tta=False, batch=64, workers=W) for s, recs in val_recs.items()}
    return {name: S.score(probs[s], val_recs[s], h, gates=())["acc"] for name, (s, h) in VAL.items()}

best, history, step, t0 = -1.0, [], 0, time.time()
model.train()
for x, y in dl:
    x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x)
    loss = S.masked_loss(out, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step(); step += 1
    if step % 25 == 0:
        print(f"step {step}/{STEPS}  loss {loss.item():.3f}  {(time.time() - t0) / 60:.1f} min", flush=True)
    if step % STEPS_PER_EPOCH == 0:
        accs = validate()
        mean = sum(accs.values()) / len(accs)
        history.append({"epoch": step // STEPS_PER_EPOCH, **accs, "mean": round(mean, 4)})
        print(history[-1], flush=True)
        if mean > best:
            best = mean
            torch.save(model.state_dict(), f"{OUT}/model.pt")
            print("  -> best so far, saved", flush=True)
        model.train()

with open(f"{OUT}/classes.json", "w") as f:
    json.dump(S.HEADS, f)
with open(f"{OUT}/frdr_split.json", "w") as f:
    json.dump({str(k): v for k, v in sorted({r["sample"]: r["split"] for r in frdr}.items())}, f)
print(f"training done in {(time.time() - t0) / 60:.1f} min; best val mean {best:.4f}")"""),

    md("## Cell 5: test (5-view TTA, as in the old model's numbers)\n\n"
       "Compared with the old model on the same clean test photos (§6y): soil type 88.54 %, moisture 86.61 %. "
       "On FRDR the old model is checked for dry vs not-dry (it has no texture/stoniness heads)."),
    code("""\
from pathlib import Path
from PIL import Image
from src.soil.infer import SoilInferenceEngine

model.load_state_dict(torch.load(f"{OUT}/model.pt", map_location="cuda", weights_only=True))
model.eval()
test = {s: subset(s, "test") for s in ("frdr", "phantomfs", "sirajganj")}
R = {"counts": COUNTS, "history": history, "best_val_mean": round(best, 4),
     "old_model_clean_test": {"phantomfs_soil_type": 0.8854, "sirajganj_moisture": 0.8661}}

R["phantomfs_test_soil_type"] = S.score(S.predict_probs(model, test["phantomfs"], None, "cuda", workers=W),
                                        test["phantomfs"], "soil_type")
R["sirajganj_test_moisture"] = S.score(S.predict_probs(model, test["sirajganj"], None, "cuda", workers=W),
                                       test["sirajganj"], "moisture")
for view in ("full", "c2"):
    p = S.predict_probs(model, test["frdr"], view, "cuda", workers=W)
    R[f"frdr_test_{view}"] = {h: S.score(p, test["frdr"], h) for h in ("moisture", "texture", "stoniness")}
    pred_dry = (p["moisture"].argmax(1) == S.HEADS["moisture"].index("dry")).tolist()
    true_dry = [r["labels"]["moisture"] == S.HEADS["moisture"].index("dry") for r in test["frdr"]]
    R[f"frdr_test_{view}"]["dry_vs_not_dry"] = round(sum(a == b for a, b in zip(pred_dry, true_dry)) / len(true_dry), 4)

# majority-class floor: what "always say the most common train class" would score on FRDR test
R["frdr_test_majority"] = {}
for h in ("moisture", "texture", "stoniness"):
    top = Counter(r["labels"][h] for r in subset("frdr", "train")).most_common(1)[0][0]
    R["frdr_test_majority"][h] = round(sum(r["labels"][h] == top for r in test["frdr"]) / len(test["frdr"]), 4)

old_eng = SoilInferenceEngine(device="cuda", work_dir=Path("/content/_old_soil"))
old_dry = [old_eng.predict(Image.open(r["views"]["full"]).convert("RGB")).prediction.moisture_appearance == "dry"
           for r in test["frdr"]]
R["old_model_frdr_test_dry_vs_not_dry"] = round(sum(a == b for a, b in zip(old_dry, true_dry)) / len(true_dry), 4)

with open(f"{RES}/soil_v4_test.json", "w") as f:
    json.dump(R, f, indent=1)
print("Phantom-fs soil type:", R["phantomfs_test_soil_type"]["acc"], "(old 0.8854)")
print("Sirajganj moisture:  ", R["sirajganj_test_moisture"]["acc"], "(old 0.8661)")
for view in ("full", "c2"):
    print(f"FRDR {view}:", {h: R[f'frdr_test_{view}'][h]["acc"] for h in ("moisture", "texture", "stoniness")},
          "dry/not-dry", R[f"frdr_test_{view}"]["dry_vs_not_dry"])
print("FRDR majority floor:", R["frdr_test_majority"])
print("old model FRDR dry/not-dry:", R["old_model_frdr_test_dry_vs_not_dry"])"""),

    md("## Cell 6: save the model to the NEW private repo, free the GPU"),
    code("""\
import gc
from huggingface_hub import HfApi

shutil.copy(f"{RES}/soil_v4_test.json", f"{OUT}/soil_v4_test.json")
api = HfApi()
api.create_repo(HF_REPO, private=True, exist_ok=True)
api.upload_folder(folder_path=OUT, repo_id=HF_REPO, commit_message="Soil v4: DINOv2-Base, 4 heads")
print("uploaded to", HF_REPO)
del model, opt, dl, old_eng
gc.collect(); torch.cuda.empty_cache()"""),

    md("## Cell 7: load the advice system (same retrieval as the final evaluation)"),
    code("""\
import gc, json, os, time, torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.cross_encoder import CrossEncoder
from src.rag.corpus_loader import build_chroma, load_chunks_from_hf
from src.rag.generator import GroundedGenerator
from src.rag.pipeline import RAGPipeline
from src.rag.retriever import HybridRetriever

collection = build_chroma(load_chunks_from_hf(), persist_dir="/content/soil_vecdb")
gc.collect(); torch.cuda.empty_cache()
cpu_embedder = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cpu")
cpu_reranker = CrossEncoder("BAAI/bge-reranker-base", device="cpu")
retriever = HybridRetriever(collection, embedder=cpu_embedder, reranker=cpu_reranker)
generator = GroundedGenerator(model_name="meta-llama/Llama-3.1-8B-Instruct")      # 4-bit
pipeline = RAGPipeline(collection=collection, retriever=retriever, generator=generator, default_k=5)
print("advice system ready")"""),

    md("## Cell 8: 85 answers (17 diseases x no soil + 4 soil readings)\n\n"
       "Safe to re-run after a disconnect (run Cell 1, Cell 7, then this): answers already saved are skipped."),
    code("""\
from collections import Counter
from huggingface_hub import HfApi
from src.eval.baselines import classify_answer

diseases = [r for r in json.load(open("data/disease_symptom_table.json", encoding="utf-8"))["classes"]
            if not r["healthy"] and r.get("query")]
soils = [r for r in json.load(open("data/soil_verse_table.json", encoding="utf-8"))["readings"] if r["clause"]]
assert len(diseases) == 17 and len(soils) == 4, (len(diseases), len(soils))
GEN = f"{RES}/soil_generation_answers.jsonl"
done = set()
if os.path.exists(GEN):
    done = {(r["disease"], r["soil"]) for r in map(json.loads, open(GEN, encoding="utf-8"))}
jobs = [(d, None) for d in diseases] + [(d, s) for d in diseases for s in soils]

t0, n_new = time.time(), 0
todo = [(d, s) for d, s in jobs if (d["class"], s["value"] if s else "none") not in done]
for d, s in todo:
    res = pipeline.answer(d["query"], k=5, soil_query=s["clause"] if s else None,
                          soil_observation=s["observation"] if s else None)
    row = {"disease": d["class"], "soil": s["value"] if s else "none", "query": d["query"],
           "soil_query": s["clause"] if s else None, "answer": res.answer,
           "citations": list(res.citations), "used_chunk_ids": list(res.used_chunk_ids),
           "retrieved": [{"chunk_id": c.chunk_id, "book_id": c.metadata.get("book_id"),
                          "chapter": c.metadata.get("chapter"), "verse": c.metadata.get("verse_or_section"),
                          "soil_extra": i >= 5} for i, c in enumerate(res.retrieved)],
           "outcome": classify_answer(res.answer, len(res.used_chunk_ids))}
    with open(GEN, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\\n")
    n_new += 1
    el = time.time() - t0
    print(f"[{len(done) + n_new}/{len(jobs)}] {row['disease'][:30]:30} soil={row['soil']:5} {row['outcome']:8} "
          f"cites {len(row['citations'])}  {el / 60:.1f} min, eta {el / n_new * (len(todo) - n_new) / 60:.0f} min",
          flush=True)

rows = list(map(json.loads, open(GEN, encoding="utf-8")))
for soil in ["none"] + [s["value"] for s in soils]:
    sub = [r for r in rows if r["soil"] == soil]
    cites_soil = sum(any(u in {c["chunk_id"] for c in r["retrieved"] if c["soil_extra"]} for u in r["used_chunk_ids"])
                     for r in sub)
    print(soil, dict(Counter(r["outcome"] for r in sub)), "answers citing a soil passage:", cites_soil, "/", len(sub))
HfApi().create_repo(HF_REPO, private=True, exist_ok=True)
HfApi().upload_file(path_or_fileobj=GEN, path_in_repo="results/soil_generation_answers.jsonl",
                    repo_id=HF_REPO, commit_message="Soil-in-advice answers (option D)")"""),

    md("## Cell 9: download the results"),
    code("""\
from google.colab import files
shutil.make_archive("/content/soil_v4_results", "zip", RES)
files.download("/content/soil_v4_results.zip")"""),
]


def main() -> None:
    nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4"},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
