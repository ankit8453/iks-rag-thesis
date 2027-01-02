# Master Experiment Log — IKS-Grounded Multimodal Agricultural Advisory System

**M.Tech Thesis · IIITDM Jabalpur · Author: Ankit Pawar · Supervisor: Dr. Akshay Pandey**

> **What this document is.** The single results-first ledger for the whole project. Every experiment we run goes here with: what we tried, the hypothesis, the method, the numbers we got, and a clear **PASS / FAIL / verdict**. Read the *Current State* section first to know where we stand; read the *Component Results* tables for the headline numbers; read the *Disease-model diagnosis* section for the deepest piece of analysis (it is the most paper-critical).
>
> **Companion docs.** `progress.md` = narrative weekly log (engineering detail per phase). `research_journal/daily/*` = day-by-day "ran / worked / didn't work". This file = the structured results ledger that ties it together. Keep all three updated.
>
> **Last updated:** 2026-09-15 (see §6m — first clean-corpus Phase 11 baseline).

---

## 1. Current State (read this first)

**System goal.** Upload a leaf photo + soil photo + crop + suspected cause → get a recommendation grounded in classical Indian agricultural texts (Vrikshayurveda, Brihat Samhita, Krishi Parashara, Upavanavinoda), with disease/soil predictions, Grad-CAM heatmaps, and cited source chunks.

**What works end-to-end (as of 2026-06-12):** The full pipeline runs live (Phase 10 Streamlit UI on Colab+cloudflared). Disease model → soil model → Strategy-B query rewrite → grounded RAG answer with citations → highlighted source chunks. Demonstrated working with real images.

**The open problem we are actively fixing (2026-09):** the RAG side's **over-refusal on disease queries** — 81.8% of the 22 answerable silver queries are refused, and the grounded answer rate has been frozen at 13.64% (3/22) across three corpus versions. Corpus expansion (§6j), displacement (§6k) and the chapter-span bug (§6l) have all been ruled out as causes; the live hypothesis is that the classical texts genuinely lack remedies for these fungal/bacterial diseases and the silver labels are wrong (coverage check in progress, §6m).

**Earlier open problem (resolved into a position, §6c):** the **disease classifier's PlantDoc (in-the-wild) stage**. It predicts correctly but with only 72.3% accuracy and — critically — Grad-CAM shows it attends to **background, not the leaf**. We have diagnosed the cause (see §5) and are testing the fix (LP-FT, see §6).

**Component status snapshot:**

| Component | Status | Headline number |
|---|---|---|
| IKS corpus (6 books, 233 chunks) | ✅ Clean (§6l) | brihat over-capture fixed; 327 → 233 |
| IKS RAG retrieval | ✅ Working | P@5 0.673, nDCG@5 0.878, Hit@5 1.00 (§6m) |
| Grounded answering | ⚠️ Under investigation | grounded 13.6%, over-refusal 81.8% (§6m) |
| Strategy-B query rewrite | ✅ Working | retrieval score 0.59–0.96 vs 0.01–0.04 |
| Grounded generation (Llama-3.1-8B) | ✅ Working | §17 prompt, cites source+chapter+verse |
| Soil multi-task classifier (B0) | ✅ Production (v2) | soil_type 89.9% / moisture 95.8% / texture 67.9% |
| Disease classifier (B4) | ⚠️ Works but background-biased | PlantDoc 72.3% (frontier) but off-leaf attention |
| Disease fix: LP-FT | 🔬 Running now | Target: recover accuracy + leaf attention |
| Full-system UI (Phase 10) | ✅ Working | Colab + cloudflared tunnel |

---

## 2. System Architecture

Three model families, wired by the integration layer:

1. **Disease classifier** — EfficientNet-B4 @ 380×380, 3-stage transfer cascade (PlantVillage → Paddy Doctor → PlantDoc). `src/disease/`.
2. **Soil classifier** — EfficientNet-B0 @ 224×224, multi-task (3 heads: soil_type / moisture / texture). `src/soil/`.
3. **RAG advisory** — hybrid retrieval (BM25 + bge-large dense + cross-encoder rerank) over a ChromaDB of IKS corpus chunks, grounded generation by Llama-3.1-8B (4-bit). `src/rag/`.
4. **Integration** — turns vision predictions into a retrieval query. Strategy A (template) vs **Strategy B (LLM-mediated rewrite, the winner)**. Plus a user-supplied causal pathway (contribution C5). `src/integration/`.
5. **Explainability** — Grad-CAM for disease + 3 soil heads; retrieved-chunk term highlighting. `src/explain/`.
6. **UI** — Streamlit full-system demo. `app/`.

**Key infra decisions (locked):**
- All training data + checkpoints live on HuggingFace Hub (Colab-friendly; survives free-tier session timeouts via per-epoch checkpoint push/resume).
- `GIT_LFS_SKIP_SMUDGE=1` on clone to dodge LFS bandwidth quota.
- Embedder + reranker on CPU, only Llama + vision on GPU (avoids the Phase 8 OOM).

---

## 3. Component Results

### 3.1 Disease classifier — cascade stage-by-stage (CONFIRMED by audit 2026-06-12)

| Stage | Dataset | Classes | OLD model acc | R model acc | Grad-CAM attention |
|---|---|---|---|---|---|
| 1 | PlantVillage (clean lab) | 38 | **99.8%** | 90.7% | **leaf** ✅ |
| 2 | Paddy Doctor (field canopy) | 10 | **97.0%** | 95.7% | **lesion** ✅ |
| 3 | PlantDoc (in-the-wild) | 27 | **72.3%** | 66.8% | **background** ❌ |

- OLD = standard cascade. R = background-randomization retrain (Phase 5-R) — **a failed experiment**, see §7.1.
- Accuracies measured on a 600-image random sample of each dataset's test split (2026-06-12 audit), except PlantDoc top-1 which is the 256-image audit figure.
- HF repos: `iks-disease-{plantvillage,paddy-doctor,plantdoc}` (OLD), `iks-disease-r-{...}` (R).
- **Published context:** PlantDoc SOTA across the literature is ~73–78% (Singh 2020 ~70.5%; ViT/hybrid 2025–26 ~74–77%). **Our 72.3% is at the frontier — not behind.** The problem is *how* it gets there (background), not the number.

### 3.2 Soil multi-task classifier (production: `iks-soil-multitask-v2`, TTA test)

| Head | Top-1 | Macro F1 |
|---|---|---|
| soil_type | 89.92% | 0.851 |
| moisture | 95.76% | 0.958 |
| texture | 67.86% | 0.678 |

- Texture is the weak head (V1 67.86%); V2 augmentation + a V3-tiling experiment targeted it. Texture remains the hardest head — candidate for future work.

### 3.3 RAG retrieval + integration

- **Strategy B (LLM-mediated query rewrite)** is the Phase 8 winner: retrieval score **0.59–0.96** vs Strategy A (template) **0.01–0.04**. B rewrites modern vision labels ("Apple Scab Leaf") into classical-text vocabulary ("scorched leaves with whitish spots") that the corpus actually uses.
- Corpus: ~206 chunks across 4 books, ChromaDB, bge-large-en-v1.5 embeddings.
- Generation follows the §17 grounded-advisor prompt: answer only from retrieved passages, cite `[Source Text, ch.X, v.Y]`, refuse if evidence insufficient.

---

## 4. Phase-by-Phase Journey (complete)

Quick index, then full detail per phase. Engineering minutiae: `progress.md`.

| Phase | What | Outcome |
|---|---|---|
| Week 1 | Project setup, repo scaffolding | ✅ |
| Week 2 | PDF-alignment cleanup (match thesis spec §41) | ✅ |
| 4 | Dataset acquisition + preprocessing (6 datasets) | ✅ |
| 4-fix | Reconcile datasets with finalised scope | ✅ |
| 5 | Disease cascade training (B4, 3 stages) | ✅ PlantDoc ~71–72% |
| 5-R | Background-randomization retrain + no-leaf + Grad-CAM audit | ⚠️ **FAILED as a fix** (§7.1) |
| 6-prep | Soil data → HF Hub (3 repos) + VIT texture integration | ✅ |
| 6-V1 | Soil multi-task B0 (baseline) | ✅ texture 67.86% |
| 6-V2 | Strong aug + Mixup/CutMix + label smoothing + TTA | ✅ **PRODUCTION** |
| 6-V3-seq | 3-stage sequential transfer learning | ❌ **collapsed to ~20%** (§7.2) |
| 6-V3-tiling | Patch-based texture expansion | ⚠️ experiment (§7.3) |
| 3 | IKS corpus pipeline + 2 books (Vrik + Brihat) | ✅ 285 chunks |
| 3b | Register Krishi Parashara + Upavanavinoda (Gemini OCR) | ✅ |
| 3b.2 | Gemini re-OCR → final corpus | ✅ 206 chunks / 4 books |
| 7 | Grounded RAG (hybrid retrieval + Llama-3.1-8B) | ✅ |
| 8 | Multimodal integration (Strategy A/B/C + C5) | ✅ **B wins** |
| 9 | Explainability (Grad-CAM + chunk highlighting) | ✅ surfaced bias |
| 10 | Full-system Streamlit UI (Colab + tunnel) | ✅ live demo |
| Disease fix | Step-wise diagnosis + LP-FT | 🔬 running |

### Week 1 — Project setup
Repo on GitHub; full folder structure; `requirements.txt` + `environment.yml` (conda env `iks-agri`); configs for disease/soil/rag; `src/` module skeletons; Streamlit skeleton; seed=42 global. No blockers.

### Week 2 — PDF-alignment cleanup
Aligned the repo to the thesis spec (§41): fixed paper/thesis nesting, added `references.bib`, `BACKUP.md`, journal templates, environment-check notebook. Rewrote `requirements.txt`/`environment.yml` to track §22 exactly. Tests still green.

### Phase 4 — Dataset acquisition & preprocessing
6 datasets acquired: PlantVillage, PlantDoc, Paddy Doctor, Phantom-fs Soil, IRSID, OLID I. Generated 5 stratified 80/10/10 splits + 1 cross-region soil split. Per-dataset norm stats. Dataset classes (`JSONIndexedImageDataset`, `MultiLabelImageDataset`). **Validation: 0 corrupt files across 185,735 images.**

**Phase 4 fix** (reconcile with finalised scope):
- OLID I: full **4,749 images / 23 multi-label classes** (Kaggle source).
- Sirajganj 2025 added: **1,177 images / 3 classes** (dry/moderate/wet) → moisture head.
- Soil heads pinned to **3**: soil_type + moisture_appearance + texture (dropped surface + cover per supervisor).
- Phantom-fs verified 7-class: Alluvial/Arid/Black/Laterite/Mountain/Red/Yellow.

### Phase 5 — Disease cascade training (EfficientNet-B4)
3-stage transfer cascade, 380×380, mixed precision, HF-Hub checkpoints (resume-after-timeout). PlantVillage (38) → Paddy Doctor (10) → PlantDoc (27). Original PlantDoc top-1 **~71–72%**. This is the model the whole disease-diagnosis work (§5) later dissected. Repos `iks-disease-{plantvillage,paddy-doctor,plantdoc}`.

### Phase 5-R — Background-randomization retrain ⚠️ FAILED (see §7.1)
Hypothesis: composite leaves onto random backgrounds each epoch so background can't be a label cue; add a `no_leaf` reject class (28th). Built segmentation+mask-cache + randomized dataset + cascade-R trainer + Grad-CAM audit (keep/revert rule: central-attn +5pp AND top-1 drop ≤3pp). **Result: failed the bar** — see §7.1. Repos `iks-disease-r-*`.

### Phase 6 — Soil multi-task classifier (EfficientNet-B0, 224×224, 3 heads)

**6-prep — data to HF Hub.** 3 private repos: `iks-soil-phantomfs` (soil_type, 7-class, 1,188 img), `iks-soil-sirajganj-moisture` (moisture, 3-class, 1,177 img), `iks-soil-texture-irsid-vit` (texture, 3 USDA-collapsed classes, 279 img = 16 IRSID + 263 VIT). Per-sample loss masking (each row supervises one head; others `-1`, ignored). Also integrated the latha-soil/VIT texture dataset (263 images, 7 classes).

**6-V1 — baseline.** B0 + 3 heads (`nn.Sequential(Dropout, Linear)` each), 30 epochs (5 frozen + 25 unfrozen), per-task loss masking with NaN-guard. Results (test):
- soil_type **89.08%** / 0.818 F1
- moisture **88.98%** / 0.890 F1
- texture **67.86%** / 0.670 F1 ← weak head

**6-V2 — augmentation boost → PRODUCTION.** Added strong aug (wider RandomResizedCrop, rotate ±30, GridDistortion/Elastic, stronger ColorJitter, CoarseDropout), **Mixup + CutMix** (p=0.3), **label smoothing 0.1**, **TTA** (5 views), 40 epochs. Goal: lift texture toward 75–82%. Results (TTA test):
- soil_type **89.92%** / 0.851
- moisture **95.76%** / 0.958 (big jump from V1)
- texture **67.86%** / 0.678 (texture did NOT improve — still the weak head)
- **Shipped as production** (`iks-soil-multitask-v2`) — moisture gain + no regression on the others. Texture remains the open soil problem.

**6-V3-sequential — 3-stage transfer ❌ COLLAPSED (see §7.2).** Hypothesis: warm the backbone on soil_type then moisture before full multi-task → more soil-aware → lift texture. On Colab it **catastrophically collapsed all 3 heads to ~20% val**. Abandoned; documented negative result.

**6-V3-tiling — patch-based texture expansion ⚠️ (see §7.3).** Safer retry: reuse V2 recipe byte-for-byte, only change texture data — tile source images into a 3×3 grid (2,511 patches, leakage-safe by source_id). Health-check aborts if any head <40% after epoch 1. Ship criterion: texture up AND soil_type/moisture not down >2pp. _Outcome: V2 remained production unless it cleared the bar — confirm final number from the Colab run._

### Phase 3 — IKS corpus pipeline + 2 books
OCR → clean → chapter-split → chunk → embed → ChromaDB. Ingested **Vrikshayurveda (78 chunks)** + **Brihat Samhita 12 chapters (207 chunks)** = **285 vectors** in `iks_corpus`. Pipeline (`src/rag/corpus/`): Tesseract OCR with per-page cache, Devanagari-line drop cleaning, English-heading chapter location (page-offset-invariant), verse-first chunking with sha1 idempotent chunk_ids, bge-large-en-v1.5 embeddings. Retrieval smoke: all 3 test queries returned correct sources at top-3. 29 tests pass.

### Phase 3b / 3b.2 — add 2 more books via Gemini OCR
Tesseract's Devanagari-confused output was derailing the generator on some queries. Registered **Krishi Parashara** + **Upavanavinoda** for higher-quality Gemini OCR (config + one loader branch; cost-gated ~$0.03). After 3b.2 re-OCR, the live corpus is **206 chunks across 4 books** (the number asserted by Phase 8/9/10).

### Phase 7 — Grounded RAG pipeline
Hybrid retrieval: **dense (bge-large) + sparse (BM25Okapi) → Reciprocal-Rank-Fusion (k=60) → cross-encoder rerank (bge-reranker-base)**, all toggleable. **Llama-3.1-8B-Instruct 4-bit** (nf4 + double-quant) generator under the locked §17 grounded-advisor prompt (answer only from passages, cite `[Source Text, ch.X, v.Y]`, refuse if insufficient). Chunks transported via private `iks-corpus-chunks` HF dataset (§38-compliant — no copyrighted text in the public repo). Runs single-process on Colab/Linux (Windows has a chromadb+torch DLL conflict). 41 tests pass.

### Phase 8 — Multimodal integration (C2 + C5)
Three query-construction strategies on one `MultimodalContext`:
- **A — Template** (deterministic fill-in).
- **B — LLM-mediated** (Llama rewrites vision labels → classical vocabulary). **WINNER.**
- **C — Multimodal embedding projection** (honest ablation showing the modality gap; B≥A>C as expected).
- **C5 causal hook**: user-supplied pathway (soil_driven/pest_vector/contagion/unknown), never inferred from images, threaded through A and B.
- Also finished Phase 6 soil single-image inference (`SoilInferenceEngine`) here. 22 tests pass.
- **Retrieval result: Strategy B 0.59–0.96 vs A 0.01–0.04.**

### Phase 9 — Explainability
Grad-CAM for disease + 3 soil heads (`SoilHeadWrapper` forwards one head's logits so `ClassifierOutputTarget` works on the multi-task model). Retrieved-chunk term highlighting (query↔chunk lexical overlap, audit-grade). Matplotlib panels reused in notebook + Streamlit. **This phase surfaced the disease background-bias finding** (only 3/256 PlantDoc test images had central CAM). 17 tests pass.

### Phase 10 — Full-system Streamlit UI
Live demo: upload leaf+soil → predictions → Grad-CAM → grounded cited answer → highlighted chunks. Colab + cloudflared tunnel (localtunnel dropped Streamlit's JS chunks). T4 memory plan: embedder+reranker on CPU. 13 app tests pass.

**Phase 10 FINAL (2026-06-13)** — rebuilt for the validated pipeline + modern UI:
- **Crop-first C-PD**: `iks-disease-plantdoc-crop` + YOLO `LeafCropper` (conf 0.10).
- **Heatmap only for disease**: eigen Grad-CAM (`disease_gradcam_eigen`, blocks[-2]) shown only when diseased; healthy → no heatmap.
- **Advisory gated on disease**: healthy → "no treatment needed"; diseased → Strategy B (LLM-mediated) query → grounded IKS answer + chunks.
- **Modern/futuristic CSS**: dark gradient, glassmorphism cards, gradient hero, green/red status pills.
- Files: `app/config.py` (C-PD repo, HEALTHY_CLASSES, `is_healthy`, YOLO cfg), `app/loaders.py` (`load_cropper` + `EngineBundle.cropper`), `app/streamlit_app.py` (rewrite), `src/explain/gradcam.py` (`disease_gradcam_eigen` + `eigen_smooth`), `notebooks/phase10_launch_ui.ipynb` (+ultralytics).
- **Corpus coverage caveat**: corpus = tree science (Vrikshayurveda) → covers tree/fruit diseases (apple scab → real treatment); grains (corn) → honest refusal. Demo both (integrity + novelty).

### Disease fix (active) — see §5, §6.

---

## 5. Disease-Model Diagnosis (THE key analysis — 2026-06-12)

This is the most paper-critical piece of work. A step-wise Grad-CAM + accuracy audit localized *exactly* where and why the disease model fails.

### 5.1 The symptom
Phase 9 Grad-CAM showed the PlantDoc-final disease model attends to **image corners / background**, not leaves (only ~1.2% of 256 PlantDoc test images had central attention). The model is *correct but for the wrong reasons*.

### 5.2 Ruling out a visualization artifact
We feared the Grad-CAM target layer (`conv_head`) was producing corner artifacts. Tested 3 target layers (`conv_head`, `blocks[-1]`, `blocks[-2]`) on the same images. **`blocks[-2]` picked up slightly more leaf but background corners persisted across all layers.** → The bias is **real**, not a target-layer artifact. (We did learn `conv_head` exaggerates it, so the exact "1.2%" stat is layer-sensitive — report the qualitative finding, soften the precise number.)

### 5.3 Localizing the failure to a stage (the breakthrough)
Tested each cascade stage on its own clean data:
- **PlantVillage (clean):** both OLD and R models attend to the **leaf**. 99.8% / 90.7%.
- **Paddy Doctor (canopy):** both attend to **lesions**. 97.0% / 95.7%. On images with a visible brown lesion, the heat lands *on the lesion*.
- **PlantDoc (cluttered):** attention drifts to **background**. 72.3% / 66.8%.

**Conclusion: stages 1–2 are healthy. The bias is introduced specifically at the PlantDoc fine-tuning stage.** Full fine-tuning of B4 on the small (~2k), cluttered, in-the-wild PlantDoc set distorts the good leaf-features built in stages 1–2.

### 5.4 Cross-test (clutter vs stage)
Ran the healthy Paddy-stage model on cluttered PlantDoc images. Result: even the "before" model is faint/unfocused on cluttered backgrounds (not cleanly leaf-locked). → The good features hold on clean backgrounds but **don't transfer robustly to clutter**; full fine-tuning then makes it worse. This is why background randomization alone (R) didn't fix it.

### 5.5 Literature check (done before choosing a fix — 2026-06-12)
Deep review of what actually works for background-shortcut learning + PlantDoc:
- **Background randomization** (what we tried in R): consistent with literature that it often *hurts* in-distribution accuracy. Our failure is expected, not a bug.
- **Segmentation masking** (object × mask): fixes *attention* but **not accuracy**; mask noise sabotages it; PlantVillage bias is "capture bias" that masking doesn't remove. → Not an accuracy fix.
- **LP-FT / backbone freezing** (Kumar et al., ICLR 2022; Frontiers 2026): freezing good pretrained features and training only the head beats full fine-tuning under domain shift by **11–15pp** on field PlantDoc. **Best fit for our exact diagnosis.**
- **Detect-then-crop → classify**: strongest historical PlantDoc lever (uncropped ~30% → cropped 70.5% in Singh 2020). Strong second option.
- **Realistic ceiling:** ~74–78%. We won't blow past it, but should recover ~5–6pp lost to feature distortion.

---

## 6. Active Experiment: LP-FT (Linear-Probe Fine-Tuning)

**Hypothesis.** Freezing the healthy OLD Paddy-stage backbone and training only a fresh 27-class PlantDoc head will preserve leaf-attention and recover accuracy.

**Method.** `src/disease/train_lpft.py` — freeze backbone (BatchNorm in eval to keep inherited running stats), train head-only with AdamW + cosine schedule, push to NEW repo `iks-disease-plantdoc-lpft` (old model untouched for comparison). Notebook: `notebooks/phase5_lpft_plantdoc.ipynb`. Unit tests: `tests/disease/test_train_lpft.py` (2 passing — backbone byte-identical after a step, head changes).

**Decision rule (built into the notebook's test cell).**
- LP-FT accuracy **up** (toward ~77%) AND heatmap **on the leaf** → ✅ this is the fix; build the paper on it.
- Otherwise → **Step 2: detect-then-crop**.

**Result (2026-06-12). ❌ FAILED.** LP-FT (pure linear probe, frozen Paddy backbone) scored **61%** on PlantDoc test vs OLD full-FT **72%** — an **11-point DROP**. Grad-CAM showed **no attention improvement** (still leaf+background mix, some images still corner-biased). ~25 min training.

**Why it failed:**
1. **Froze the wrong backbone** — the Paddy-stage backbone is rice-specialized (narrowed to 10 rice classes); a frozen rice-tuned backbone + linear head can't represent PlantDoc's 27 multi-crop classes. That capacity ceiling explains most of the drop.
2. **A frozen backbone + linear head cannot change *where* the model looks** — attention is set by the backbone, so the heatmap could never move (and didn't).
3. Technical note: full "LP-FT" is 2-phase (probe THEN low-LR fine-tune); we did only the probe. But phase 2 would re-introduce full-FT feature distortion on the same rice-narrow backbone — not worth it.

**Decision:** record as negative result (§7.4). Move to **Step 2 — detect-then-crop** (strongest evidence; PlantDoc ~30%→70.5% historically from cropping). Both LP-FT and background randomization failed for the same reason: they don't remove the clutter. Cropping does.

---

## 6b. Step 2: Detect-then-crop (decided 2026-06-12, after LP-FT failed)

**Research verdict (deep review):**
- **PlantDoc ships ground-truth bounding boxes** (~9,216 boxes, VOC XML, `github.com/pratikkayal/PlantDoc-Object-Detection-Dataset`).
- **The "cropped PlantDoc 70.5%" is an ORACLE** — built from ground-truth boxes (uncropped 29.7% → GT-crop 70.5%), NOT an automatic detector. No published paper hits 70.5% end-to-end. Report our automatic number honestly against this ceiling.
- **rembg/SAM are the wrong tools.** rembg = salient-object seg (grabs wrong/merged region on multi-leaf clutter; maintainer confirms you can't target an object). SAM needs a detector in front anyway. **YOLO is the class-aware localizer that wins.**
- **Pretrained YOLO exists, no training needed:** `foduucom/plant-leaf-detection-and-classification` (YOLOv8s, mAP@0.5 0.946, downloadable `best.pt`).

**Plan (one notebook, full ablation):**
1. **Prove** — crop PlantDoc test by GT boxes, run OLD B4, measure. Isolates "does cropping help" from detector quality. Headline result, ~70% ceiling.
2. **Deploy** — pretrained YOLOv8 leaf detector → crop highest-confidence box → classify. Gap to oracle = detector-quality story.
3. Report: uncropped 72% / YOLO-crop X% / GT-oracle Y%.

**Built (2026-06-12):** `src/disease/detect_crop.py` (VOC parse + crop + class-name match; 7 tests pass), `notebooks/phase5_detect_crop_plantdoc.ipynb`. **Test-only — no retraining**: uses the existing OLD model, clones the PlantDoc detection repo for GT boxes, loads pretrained YOLOv8 (`foduucom/...`), prints the no-crop / YOLO-crop / GT-oracle table + previews + Grad-CAM on crops.

**Result (2026-06-12). ❌ FAILED (inference-time cropping).**
- Detection-repo test set gave a fake **91.9%** → **data leakage** (those images were in the classifier's training set). Discarded.
- On the honest held-out HF test split (256 imgs): **no-crop 72.3%** (confirms baseline), **YOLO-crop 58.2%** — cropping makes it **14pp WORSE**.
- **Why:** the model leans on background; cropping removes that crutch and exposes its true (lower) leaf-only ability. Inference-time cropping on a background-trained model can't fix it.
- **The only way cropping helps = retrain on cropped images** (C-PD style, train+test on crops) → ~70%, i.e. SAME accuracy as now but honest leaf attention.

---

## 6c. Disease model — FINAL POSITION (2026-06-12)

**Three fixes tried, all failed for the same reason** — none retrains the model to look at leaves:
| Fix | Held-out result |
|---|---|
| Background randomization (R) | worse everywhere |
| LP-FT (freeze backbone) | 61% (−11pp) |
| Inference-time YOLO crop | 58.2% (−14pp) |

**Established facts:**
- Honest PlantDoc accuracy = **72.3%**, at the **published frontier (~74–78%)**. No method reliably beats it.
- The 72.3% is **background-driven** (rigorously shown via stage-wise Grad-CAM: stages 1–2 healthy, stage 3 breaks).
- Retraining on GT-crops would give ~70% with honest attention — same accuracy, better interpretability.

**Decision (2026-06-12, Ankit):** the goal is to FIX the damaged model (it looks at background, fails even on clean PlantVillage images), NOT to chase accuracy above 72%. A *correct* model at ~70% beats a *broken* one at 72%. → **Retrain on cropped (leaf-only) images (C-PD).** Built `src/disease/train_crop.py` (cropped-dataset builders, warm-start from PlantVillage backbone; reuses `train_one_stage`) + `notebooks/phase5_crop_retrain_plantdoc.ipynb`. Pushes to NEW repo `iks-disease-plantdoc-crop`.

**RESULT (2026-06-13). ✅ FIX WORKS (the honest tradeoff).**
- Held-out leaf-crop test (452 crops): **66.6% top-1, 0.652 macro-F1** — matches the PlantDoc paper's C-PD (70.5%) ballpark.
- Grad-CAM: **attention moved onto the leaf** (clear on several images; partial on busy multi-leaf scenes).
- Cell 3 confirmed the damage first: OLD model lights up background/edges even on CLEAN PlantVillage leaves.
- Honest-vs-cheating: OLD 72.3% via **background** ❌ vs NEW 66.6% via **leaf** ✅.
- Caveats: 66.6% (crops) vs 72.3% (full images) are different test sets/inputs — not directly comparable; deployment = crop-first then classify; the Cell-3/5 Grad-CAM is on full images (OOD for the crop-model).

**DISEASE WORK LOCKED.** Full arc: diagnosis → 3 failed fixes (R, LP-FT, inference-crop) → C-PD fix (honest ~67% leaf attention).

**KEY FOLLOW-UP FINDINGS (2026-06-13):**
- **Healthy-vs-diseased is near-perfect.** On a 16-sample check the model got health-status 16/16 right; the 27-class top-1 "66.6%" is mostly **within-crop disease-SUBTYPE confusion** (corn rust↔corn blight, potato early↔late blight), NOT healthy/diseased errors. Report top-1 66.6% AND the much-higher healthy-vs-diseased accuracy (Phase 9 Cell 5b measures it on the full test set). This reframes 66.6% from "weak" to "works where it matters."
- **Grad-CAM corner hotspots were a visualization artifact**, not the model — fixed with `eigen_smooth=True` (plain GradCAM was noisiest; GradCAM++/EigenCAM also noisy; eigen-smoothed GradCAM is cleanest).
- **YOLO leaf detector** (`foduucom/plant-leaf-detection-and-classification`) works at **conf=0.10** (0.25 was too strict). `src/disease/leaf_detect.py::LeafCropper` (shared by Phase 9 & 10).
- **"Heatmap only for disease" rule** (design decision): healthy leaves show NO heatmap (a heatmap on a healthy leaf is meaningless); diseased leaves show the eigen Grad-CAM on the lesion. Implemented as `disease_explain()` in Phase 9.
- Clean demo images: diseased leaves **idx 248, 106, 22** (PlantDoc test) give clean lesion attention. Healthy leaves give diffuse maps (correct, but we suppress the heatmap).

**Phase 9 FINAL (2026-06-13):** rebuilt the explainability notebook around C-PD + YOLO crop (conf 0.10) + eigen Grad-CAM + heatmap-only-for-disease + the healthy-vs-diseased metric + the 248/106/22 showcase. New shared helper `src/disease/leaf_detect.py`.

**Thesis framing:** present BOTH models — full-FT 72.3% (background, Grad-CAM-shown) vs C-PD 66.6% (honest leaf attention). Contribution = the **IKS-grounded advisory system + the rigorous disease-bias diagnosis + the C-PD fix**, NOT a record-breaking classifier. PlantDoc ceiling ~70–78%; honest-leaf ~67–70%.

---

## 6d. Retrieval realignment + honest scope + adaptive collection (2026-06-28)

Three changes that together fix a conceptual mismatch between how we queried the
corpus and how the corpus is actually organised, and close the system's
"unknown input" hole. All approved by the supervisor before implementation.

### 6d.1 Symptom-driven retrieval (was: crop-name-driven)
- **The mismatch.** We treated the corpus as a *crop-indexed database*: the query led with the plant name and, when that name was absent from the texts, the generator refused ("not enough information"). Our agronomy expert **Dr. Sunita T. Pandey** flagged that the classical texts are **general and symptom-based, not crop-specific** — a remedy given for a symptom applies to any plant showing it (her kunapajala work was validated on potato among many crops).
- **Verification before changing anything.** Deep literature research confirmed it (24/25 claims verified under 3-vote adversarial checking): Vrikshayurveda classifies affliction by **symptom + dosha**, not by crop, and a peer-reviewed Vrikshayurveda **expert system diagnoses purely from symptom questions and never asks the crop** (Rananavare & Chitnis, *J Ayurveda Integr Med* 2024). Nuance kept: Surapala does contain a minority of crop-named recipes (mango, pomegranate, coconut) — so the claim is **"predominantly symptom-general", never absolute.**
- **Fix (two places).** (a) Strategy B now states the texts are symptom-based, enforces **"LEAD WITH THE SYMPTOM"**, bans crop-led query patterns as poor-retrieval, and demotes the crop to *background context only*. (b) The §17 grounded prompt gains **rule 1a** scoping the refusal: a passage addressing the **observed condition** is sufficient evidence **even if it never names the crop**; refuse only when no passage addresses the condition. The faithfulness guardrail itself is unchanged — we corrected its *misapplication*.
- **Why it matters:** we were *under-reporting* real coverage (refusing cases the texts do cover), which undercut the very bridge that is the contribution.

### 6d.2 Scope gate — the farmer declares the plant
- **The flaw.** The classifier has a **fixed 27-class head and cannot say "I don't know"** — given an untrained plant it returns its closest class *confidently*. Deciding "is this plant supported?" from the model asks it a question it structurally cannot answer.
- **Fix (Ankit's design).** The **farmer selects the plant**; the **model names the disease**. Clean division of labour — the person reliably knows their own crop. Scope is settled **before any model runs**. `supported_crops()` derives the list from the model's **own `class_names`** (13 crops from the 27 classes), so the displayed scope can never drift from the checkpoint. Out-of-scope → honest *"it will not guess"* + the supported list.
- The disease label's implied crop is retained as a **cross-check only**: disagreement raises a warning (*"you selected tomato but this looks like potato"*) **without blocking** — the farmer stays the authority.

### 6d.3 Adaptive learning — collection, not live self-learning
- Supervisor asked whether the system can learn from new inputs. Adopted form: **collect → expert validates → offline retrain**. Learning directly from unverified user labels would poison the model; naive retraining also risks catastrophic forgetting.
- **Storage.** Samples go to a **private HF dataset** (`iks-feedback-samples`). Colab's disk is wiped at session end, so local storage would silently lose everything, and the end goal is a farmer-facing app rather than a notebook. Deliberately **no multi-backend abstraction** — a real DB can be swapped in when the app is built.
- **Design detail:** one **self-contained record per sample** (`images/<id>.jpg` + `records/<id>.json`) rather than appending to a shared index, so concurrent submissions cannot clash. Every sample arrives `status="pending_expert_review"`, `expert_label=None`. Upload is **best-effort and never raises** — a missing token must not break a farmer's advisory.
- **Collected:** out-of-scope plants (the farmer's typed name is the only label we have — and what makes the sample useful), low-confidence predictions, and crop mismatches.

**Validated:** `test_symptom_driven.py` (7) + `test_scope_gate.py` (5) + `test_feedback.py` (6). Full suite **325 passed**.

**Phase 11 (evaluation) remains deliberately deferred to the end** — RAGAS context_precision/recall needs the expert-curated gold-query set; Dr. Pandey's newer asks add Precision@k / Recall@k / nDCG and the no-bridge / no-grounding **baselines** (the baselines are what will actually *prove* the contribution).

> **Doc debt:** `README.md`'s timeline still uses the older 10-phase numbering (Phase 9 = Evaluation) while `progress.md` and all real work use 9 = explainability, 10 = UI, 11 = evaluation. Align before the write-up.

---

## 6e. Untrained-plant handling: calibrated confidence, not hard refusal (2026-07)

Dr. Pandey's refinement of the scope gate. Diseases are visually similar across
species, so the classifier's *disease* knowledge transfers even to plants it was
never trained on. Rather than flatly refuse an untrained plant, we run the model,
show a **calibrated confidence**, and advise via symptom-RAG with a caution —
refusing only when the model is genuinely unsure.

- **Why calibration first.** A softmax classifier is over-confident, worse so on
  out-of-distribution inputs (exactly the untrained-plant case). Showing the raw
  softmax to a farmer would mislead. **Temperature scaling** (Guo et al. 2017) —
  one scalar `T`, `softmax(z/T)` — fixes the *number* without changing *which*
  class wins, so accuracy is untouched. `src/disease/calibration.py` fits `T` by
  a deterministic golden-section NLL minimisation (pure NumPy, dependency-free,
  unit-tested); `scripts/fit_disease_temperature.py` fits it once on the PlantDoc
  test set on Colab, reports ECE before/after, and suggests the advise floor from
  the confidence distribution of the model's *correct* predictions.
- **Routing.** `confidence >= CONFIDENCE_ADVISE_MIN` -> advise (with a caution if
  the plant is untrained); below it -> do NOT guess, collect the image to the
  feedback DB (`reason="low_confidence"`) and ask for more photos to retrain on.
- **Show the disease, not the wrong plant.** Labels are plant+disease coupled;
  `disease_type_from_class()` drops the crop token so an untrained plant is shown
  its *disease* ("Septoria leaf spot"), and the crop is soft context for RAG.
- **Honest wording.** "confidence", never "accuracy"; the untrained caution says
  the disease was recognised at X% and to confirm with an expert.

This replaces the scope gate's hard pre-inference refusal (§6d.2). It is the same
philosophy as symptom-based retrieval, applied to the vision side: the *disease*
generalises; the plant is context. Defaults `DISEASE_TEMPERATURE=1.0` (identity
until fitted) and `CONFIDENCE_ADVISE_MIN=0.50` (until the fit script sets it).
Thesis angle: cross-plant disease generalization with calibrated confidence + a
human-in-the-loop safety net. Tests: `test_calibration.py` (7) + scope-gate
additions; app + config + scope + feedback + calibration suites green.

---

## 6f. Phase 11 — first evaluation pass (PRELIMINARY, silver query set)

First real run of the harness on Colab (Llama-3.1-8B, 22 answerable + 2 negative
queries, book-level silver labels). **Preliminary until the expert gold-set.**

**Retrieval (book-level Precision@k etc.; Recall = n/a until passage labels):**
| variant | P@5 | nDCG@5 | MRR | Hit@5 |
|---|---|---|---|---|
| full (dense+BM25+rerank) | 0.736 | 0.942 | 0.909 | 1.00 |
| **keyword_only (baseline)** | **0.555** | **0.697** | **0.615** | 0.909 |
| dense_only | 0.800 | 0.942 | 0.943 | 1.00 |
| hybrid_no_rerank | 0.709 | 0.863 | 0.814 | 1.00 |

**Generation / grounding:** grounded-answer rate 13.6%, valid-citation rate
14.2%, **honest refusal 100%** (both negatives), **over-refusal 54.5%** (answerable
queries refused); ungrounded control 0% unfounded citations.

**RAGAS (gpt-4o-mini judge, local bge embeddings):** faithfulness **0.559**,
answer_relevancy **0.163**. Independent cross-check (direct gpt-4o-mini, refusals
excluded): faithfulness **0.86** (n=10), answer_relevancy 0.48.

**Findings.**
1. **The bridge is proven** — full beats the keyword-only baseline decisively
   (nDCG 0.94 vs 0.70, MRR 0.91 vs 0.62). Semantic retrieval matters because the
   corpus is classical translated text and queries are modern symptom descriptions.
2. **Ablation surprise:** `dense_only` (P@5 0.80) edges out `full` (0.74) — BM25
   injects lexically-matched but off-topic passages that the reranker only partly
   cleans up. Honest finding; reinforces "semantic > lexical for this corpus".
   Caveat: n=22 + book-level labels, so the dense-vs-full gap may be noise.
3. **When it answers it is faithful (0.56–0.86) and never fabricates** (100% honest
   refusal, 0% unfounded citations). The low relevancy (0.16) is dominated by the
   refusals (each is the same sentence, scores ~0), not by bad answers.
4. **The limiter is corpus coverage**, not retrieval or the bridge: 206
   tree-focused passages don't cover every symptom, so the generator honestly
   refuses ~55% of the answerable queries. → motivates the 2 AAHF texts.

**Infra notes for reproducibility:** T4 OOM if `load_all()` is used (loads unused
vision models) or the chroma embedder is left on GPU — build only
retriever+generator, embedder/reranker on CPU. RAGAS needs a pinned
ragas 0.1.21 + langchain 0.2.x stack (Colab's langchain 0.3 breaks unpinned ragas).

---

## 6g. Crop-agnostic disease-TYPE classifier — ISOLATED experiment (2026-08-13)

Research-only experiment (never overwrites the deployed C-PD model; new HF repos,
new `data/disease_type/`). **Hypothesis:** pooling the ~194 crop×disease labels
into ~13 crop-agnostic disease *types* (rust, blight, leaf_spot, …) is trainable,
aligns with the symptom-based IKS direction, and supports the untrained-plant
claim (§6e). Backbone = PlantVillage warm-start; EfficientNet-B4. Sources unified
by `scripts/build_disease_type_dataset.py` (PlantVillage + PlantDoc + Dr. Pandey's
Brazilian multi-crop set), deepest-disease-folder wins, content-hash dedup.

**Two runs — the leaf-crop trade-off (same shape as C-PD):**

| Run | TEST acc | macro F1 | Grad-CAM attention on FIELD images |
|---|---|---|---|
| uncropped | **0.782** | — | **background** on field/scene images (palm-blight bias) ❌ |
| **YOLO leaf-crop** | **0.719** | 0.635 | **on the leaf/lesions**, background cold ✅ |

- **The −6.3 accuracy is the honest tax; the leaf attention is what it buys.**
  Grad-CAM (6-image diverse panel) on the cropped model: corn-in-field *blight*
  and *leaf_spot* now heat the **lesions**, soil/background cold — the exact
  failure the crop targeted. Same call as C-PD (66.6% leaf-focused > 72.3%
  background): **keep the cropped version.**
- **Per-class (cropped):** healthy 0.82, rot 0.87, blight 0.79, powdery 0.77,
  rust 0.76, leaf_spot 0.73; weak = **downy_mildew 0.000** (8 samples — too small
  to be honest), **early_blight 0.364** (early↔late confusion), leaf_mold recall
  0.42 (12 samples).
- **The one Grad-CAM miss** (bacterial→leaf_spot) is a disease↔disease confusion
  on plant tissue, **not** background — a "good" error to report.
- **Caveat:** disease-type accuracy is a *coarser* label space than the 27-class
  C-PD, so 0.72 here is **not** directly comparable to C-PD's 66.6% — different
  task. It is a proof-of-concept for the crop-agnostic direction, not a drop-in.

**Next (paper-critical):** merge early+late→`blight`, drop/grow downy_mildew, then
a **held-out-crop test** (train excluding one crop, test on it) — the strongest
direct evidence for cross-plant generalization behind §6e.

---

## 6h. Corpus re-OCR + Kashyapiya ingest — coverage expansion (2026-08-31)

Motivated by the Phase 11 finding that **corpus coverage, not method, is the
limiter** (§6f: faithful but ~55% over-refusal). Two workstreams:

**(A) Re-OCR of the existing books with Gemini Flash 3.6 (no output-token cap).**
Ankit's hypothesis was that the original 3.5 OCR truncated dense pages. Confirmed:
the original run had a hard output cap that (i) truncated multi-verse pages and
(ii) once saved an API-error string as page text
(`brihat_samhita/page_0332.txt` = "An error occurred..."). Re-OCR fix = Flash 3.6,
**no `max_output_tokens`**, a completeness instruction, a tightened SKIP rule
(keep Introduction/preface/commentary prose; skip only blank/Devanagari-only/
index), and error-string detection (never cache a refusal). Ran **one book at a
time, verified old-vs-new, then swapped** (safety: separate `raw_reocr/` folder,
compared, copied into live `corpus/raw/`, temp deleted).
- **Vrikshayurveda:** 15 pages fixed (9 wrongly-blanked incl. the Introduction;
  6 truncated e.g. p71 622->3031, p72 464->3068 chars). 0 regressions.
- **Brihat Samhita:** the error page 332 fixed (56->1418 chars) + 18 truncated
  pages restored. 0 regressions. (scope=chapters, so the build still keeps only
  the 12 wanted chapters regardless of extra OCR'd pages.)
- Krishi Parashara + Upavanavinoda: **left as-is** (already Gemini-OCR'd, clean).
- Cost: Vrik ~₹7.7, Brihat ~₹29.9 (Flash 3.6). Script: `scripts/reocr_one_book.py`.

**(B) Kashyapiya Krishisukti ingested as the 5th book.** The 64-page Sanskrit-only
scan Dr. Pandey supplied was OCR'd + translated verse-by-verse (Gemini Flash 3.6,
857 verses, ~₹17; see `sanskrit_ocr_demo/`). Registered as `ready_external` with
the **English translation only** as `text_source`
(`corpus/ocr_external/kashyapiyakrishisukti.md`, 859 lines) so it matches the
other books' English-embedded format; Sanskrit kept in `sanskrit_ocr_demo/`.
**Honest caveat (verified against the AAHF scholarly edition + our own retrieval
test):** Kashyapiya is a **cultivation** text (soil/water/seed/sowing retrieve
0.62-0.69) — **light on disease-treatment** (disease queries ~0.58, one generic
pest tip only). So it strengthens soil/water/cultivation coverage but is not
expected to fix the disease-advice refusals; **Vishvavallabha** (Chakrapani
Mishra, ~1577; explicitly covers plant disease/pest management) is the higher-
value text to obtain next.

**Rebuild note (Windows):** the old `iks_corpus` was deleted + recreated empty in
a chromadb-only process (never with torch in-process — the DLL-crash rule), then
`build_corpus` re-embeds all 5 books fresh. Embedding forced to **CPU**
(`CUDA_VISIBLE_DEVICES=""`) — bge-large thrashes the 2 GB MX550 GPU (293 s/batch),
but CPU is ~0.4 s/chunk after a one-time ~116 s model load.

**Result (build done 2026-08-31):** corpus grew **206 -> 259 chunks (+53, +26%)**,
4 books -> 5. Per book: Brihat 136->140, Vrikshayurveda 42->**52** (+10, the
re-OCR recovery), Krishi Parashara 13 (same), Upavanavinoda 15 (same), Kashyapiya
**39** (new). Verified: live `iks_corpus` = 259 vectors (matches manifest).
Phase 11 re-run over-refusal: **72.7% (WORSE than 54.5%)** — see §6j for the
result and the diagnosis.

---

## 6i. NITI Aayog natural-farming manual ingested (2026-09-09)

Dr. Pandey's point that the corpus need not be classical books alone -- IKS-derived
practical knowledge counts too -- turned out to target our actual bottleneck. Phase 11
showed coverage, not retrieval, is the limiter (~55% over-refusal); the classical texts
are thin on symptom -> remedy.

**Source.** "Empowering Farmers: Natural Farming Training Toolkit and Best Practices
Guide", NITI Aayog, Feb 2026, ISBN 978-81-991080-0-4. 192p with a **clean text layer
-- no OCR, zero API spend**. Ch5 (Pest & Disease Management) and Ch6.1-6.2 (bio-inputs)
give structured **Purpose / Ingredients / Preparation / Application** entries for
Jeevamrit, Beejamrit, Neemastra, Brahmastra, Agniastra, Dashaparni -- exactly the
missing layer, and IKS-rooted (cow dung, urine, neem = the kunapajala tradition).

**Ingested** (`scripts/extract_niti_manual.py`): Ch2 seed (pp.36-43), Ch4 soil (60-65),
Ch5 pest+disease (66-77), Ch6.1-6.2 bio-inputs (78-92), Ch8 22 key crops (112-165).
**Skipped:** Ch1 theory, Ch3 water, Ch6.3-6.4 BRC infrastructure+schemes, Ch7
certification, Ch9 carbon credits, Ch10-11 frameworks -- none give plant-level advice.
64 sections, 23,819 words. Sections are emitted one per block so a formulation is not
split from its ingredients (verified: Neemastra intact in one 277-word chunk).

**Honesty tier.** Registered with `source_tier: modern_iks` -- a 2026 government
manual is not a classical treatise, so citations must say which tier they came from
and the "grounded in classical texts" claim stays true.

**Corpus: 259 -> 327 chunks** (NITI 68). Per book: brihat 140, niti **68**,
vrikshayurveda 52, kashyapiya 39, upavanavinoda 15, krishi_parashara 13.

**Deferred:** Upavanavinoda's English Introduction (PDF pp.9-42, Majumdar's essay,
contains translated verses) -- registered as `upavanavinoda_introduction`
(`source_tier: scholarly_commentary`) but the Gemini key hit free-tier quota
(429 RESOURCE_EXHAUSTED) mid-OCR, so it skips cleanly until its text_source exists.

**Infra fix.** `IKS_EMBED_DEVICE=cpu` override added to `embed.py`: bge-large (1.3GB)
thrashes the 2GB MX550 at **~454 s per 16-chunk batch**, and `CUDA_VISIBLE_DEVICES=""`
does NOT force CPU on Windows (PyTorch treats the empty string as unset -- the rebuild
log said "on cuda"). With the override the same batches ran ~34 s. Note the earlier
259-chunk build was also silently on GPU.

**Result:** the re-run made over-refusal **worse** (54.5% -> 72.7%). Full result and
root-cause analysis in **§6j** — the book covers insect pests, not the fungal leaf
diseases our query set asks about.

---

## 6j. Phase 11 re-run on 327 chunks — corpus expansion made it WORSE (2026-09-09)

The number §6h/§6i were waiting for. **Adding the NITI manual increased over-refusal
from 54.5% to 72.7%.** Honest negative result; kept in full.

**Generation / grounding (22 answerable + 2 negatives, Colab, same harness as §6f):**

| metric | 206 chunks (§6f) | 327 chunks | |
|---|---|---|---|
| over-refusal (answerable refused) | 54.5% | **72.7%** | WORSE by 18pp |
| grounded answer rate | 13.6% | 13.64% | unchanged |
| valid citation rate | 14.2% | **41.7%** | ~3x BETTER |
| honest refusal (negatives) | 100% | 100% | held |
| unfounded citations (ungrounded control) | 0% | 0% | held |

Raw counts: **10/22 answered -> 6/22 answered**; refusals 12 -> 16. The four lost
answers were *ungrounded* ones, so the system became **safer but less useful** — it
stopped guessing and refused instead. That also explains the citation-rate jump.

**Retrieval (same run):** full nDCG@5 0.94 -> **0.87**, P@5 0.74 -> **0.65**, MRR 0.91
-> 0.86; dense_only 0.94 -> 0.88; keyword_only collapsed 0.70 -> **0.49** (Hit@5 0.91
-> 0.64). **Hit@5 stayed 1.00 for full and dense_only.**

**Two things to separate here.**
1. *Measurement artifact.* The silver labels are **book-level** and were written when
   the corpus was 4 books, so the 107 new chunks (Kashyapiya 39 + NITI 68) appear in
   **no** query's `relevant_books` and score as noise even when useful. P@5/nDCG must
   fall mechanically. **Hit@5 = 1.00 proves nothing was lost.** The query set must be
   re-labelled before any future expansion is judged, or every addition will look like
   a regression.
2. *A real effect.* Over-refusal is measured on **answers**, not on book labels, so the
   artifact does not touch it. It genuinely got worse.

**Root cause (evidence).** Our 22 answerable queries are **100% fungal / bacterial /
viral leaf diseases** (scab, rust, blight, gray leaf spot, early/late blight, Septoria,
bacterial spot, leaf mould, mosaic, yellow virus). Word counts in the ingested NITI text:

| term | count |
|---|---|
| insect-pest terms (insect 44, borer 15, caterpillar 14, sucking pest 14, aphid 7, whitefly 6, jassid 5, mite 6, thrips 3, larvae 4, mealybug 1) | **119** |
| leaf spot / septoria / bacterial spot / leaf mould / gray leaf | **0 each** |
| scab / mildew / mosaic | 1 each |
| rust | 2 |
| blight | 4 |

So **NITI is an insect-pest manual, not a fungal-disease manual.** Neemastra treats
aphids, jassids and whiteflies — not apple scab or Septoria. (`rot: 66` in a first pass
was a false positive matching "rotation"; true standalone count is 17.)

**Mechanism.** NITI chunks are *semantically adjacent* ("pest and disease management",
"control", "spray") so they rank into the top-5, **displacing classical passages**
(P@5 0.74 -> 0.65). The generator then has too little usable classical evidence for the
§17 prompt's sufficiency test and refuses. Near-miss content is **actively harmful**,
not merely neutral.

**The generalisable finding (paper-worthy):** *expanding a RAG corpus with
topically-adjacent but non-matching material degrades performance by displacing
relevant passages — corpus growth must be matched to the query distribution, not to
volume.* This is the honest, evidence-backed answer to "what is the benefit of adding
a book": **not all books help; this one measurably hurt on disease queries.**

**Process failure to remember.** The book was recommended on the strength of "pest 197 /
disease 91" keyword counts and the well-structured Neemastra recipe, **without checking
overlap against the specific diseases in the query set**. Rule going forward: before
ingesting a source, measure its term overlap with the evaluation queries.

**Agreed plan (2026-09-14), in order:**
1. **Displacement check** — confirm NITI chunks actually occupy top-5 slots for the 22
   queries (local, no Colab, no LLM). Turns the hypothesis into evidence.
2. **Tier-aware retrieval** — route by problem type: fungal/bacterial disease -> classical
   tier; insect/pest -> NITI (`source_tier: modern_iks`). Keeps the book for what it is
   genuinely good at instead of reverting it.
3. **Extend the query set with insect-pest queries** — NITI is currently being tested on
   the one thing it cannot do; a fair evaluation needs queries in its scope. Re-label
   `relevant_books` at the same time (see artifact above).
4. Then consider extending the pipeline so the vision side can also *signal pest damage*,
   letting the combiner generate a pest-side query — a design change to evaluate only
   after step 1-3 show the routing works.

**Not done / deferred:** Upavanavinoda English Introduction (Gemini free-tier quota hit
mid-OCR); Vishvavallabha (the classical text that *does* cover plant disease) remains the
highest-value content fix.

---

## 6k. Displacement check — CONFIRMED, and it uncovered a much older corpus bug (2026-09-14)

Step 1 of the §6j plan. `scripts/check_displacement.py` retrieves the top-5 for each of
the 22 answerable queries **twice** — over the full 327-chunk corpus, then over
classical-only — and diffs them. Local, no Colab, no LLM. (Doc embeddings are cached to
`results/_docemb_*.npy`; the first run costs ~16 min on CPU, re-runs are seconds.)

**Result — the displacement hypothesis is CONFIRMED:**

| | |
|---|---|
| top-5 slots taken by NITI (modern tier) | **25 / 110 (22.7%)** |
| queries with >=1 NITI passage in top-5 | **17 / 22 (77%)** |
| classical passages pushed out | **28** |

Slot share: vrikshayurveda 56 (50.9%), **niti 25 (22.7%)**, brihat 18 (16.4%),
kashyapiya 6, upavanavinoda 4, krishi_parashara 1.

**But the per-query detail does NOT support the simple story.** Inspecting what was
actually displaced, most of it was *not* useful content:
- `vrikshayurveda 1.1` = **the publisher's address block** ("Chairman, Asian Agri-History
  Foundation, 47 ICRISAT Colony-I ... Secunderabad") — displaced in q04, q08, q15
- `brihat_samhita section_11` = "meteors are ... those who fall down after having enjoyed
  the fruits of their meritorious deeds" (astrology)
- `brihat_samhita section_1` = "Chapter XXVII—The Wind Circle [According to Utpala this
  chapter is **spurious**...]"
- `brihat_samhita section_7` = "[For an explanation of the Karaṇas see the author's
  *Fundamentals of Astrology* p.185...]"
- `vrikshayurveda 1.2` = editorial commentary about the text, not a remedy

Only **three** genuinely valuable displacements were found: `vrikshayurveda 207-222`
(remedy: sugar/sesame/milk for heat-dried trees, q04), `vrikshayurveda 173-189` (the key
symptom passage — insects at the roots, yellowing leaves, q06) and `vrikshayurveda
110-125` (watering guidance, q07).

So NITI is mostly **replacing junk with off-topic-but-clean text**. Displacement is real,
but it is *not* a sufficient explanation for the 18pp over-refusal jump — the generator
had roughly the same amount of usable classical evidence either way. Flagged as an open
question rather than papered over.

### The bigger finding: Brihat Samhita chapter spans over-capture (bug since Phase 3)

Chasing the junk led to a genuine defect in `src/rag/corpus/chapter_split.py`
(`locate_chapters`, lines ~161-166):

```python
if i + 1 < len(sorted_chapters):
    end_idx = sorted_chapters[i + 1][1]   # start of the next WANTED chapter
```

Each wanted chapter's span ends at the next **wanted** chapter, not the next **actual**
chapter. Every gap between wanted chapters is therefore silently ingested. With
`chapters: [21..29, 40, 54, 55]` that means **chapters 30-39 are swallowed into 29, and
41-53 into 40**.

Evidence in the data — chunks tagged `chapter: 40` ("Growth of Crops", a short chapter)
number **75 of Brihat's 140 chunks** and contain:
- "If at the time of the Sun's entry into Scorpio Jupiter be in Aquarius..." (astrology)
- "Sign Aries is considered to rule over cloths, sheep's wool..." (commodity divination)
- "The Gods with Indra as their leader ... went to the Milky Ocean" (mythology)
- house-dimension calculations in cubits for Brahmana dwellings (architecture)

Span check from the build log: chapter 29 -> pages 327-376 (50pp), **chapter 40 -> pages
377-543 (167pp)** for a chapter that is a few pages long.

**Scale:** roughly **~83 of 140 Brihat chunks (~25% of the whole 327-chunk corpus)** is
content we never intended to index. It has polluted retrieval **since Phase 3**, so the
original 206-chunk baseline in §6f is affected too — every evaluation number in this log
was measured against a partly-unintended corpus.

**Revised fix order (supersedes the §6j plan):**
1. **Fix `locate_chapters`** to end a span at the next *detected* chapter heading (or a
   page cap), not the next wanted one; rebuild; confirm Brihat drops from 140 to roughly
   40-55 chunks of genuinely wanted material.
2. **Drop front-matter / editorial-apparatus chunks** (publisher block, "[Cf. ...]",
   "see the author's ...", "this chapter is spurious") with a cleaning rule + test.
3. **Then** re-run Phase 11. Only after a clean corpus does tier-aware routing get
   evaluated — otherwise we would be tuning routing against polluted retrieval.
4. Tier-aware routing + pest queries (§6j steps 2-3) follow, evaluated as **A** (pest
   queries vs NITI alone) **and B** (full set re-run) — Ankit's refinement, so a bad book
   can be told apart from bad routing.

**Lesson for the write-up:** the displacement test was designed to confirm a hypothesis
and instead surfaced a deeper data-quality defect. Worth reporting as-is — corpus quality
was the confound underneath the coverage story.

---

## 6l. Chapter-span fix applied and rebuilt — corpus 327 -> 233 (2026-09-15)

Step 1 of the §6k plan, done. `locate_chapters` now ends a wanted chapter at the next
**detected chapter heading** rather than the next **wanted** chapter
(`find_chapter_starts`, tightened with `min()` so a span can only shrink — a
previously-correct span cannot break).

**Heading detection needed three guards**, each earned from a real false positive in this
OCR, and each verified against the actual pages:
1. require the literal word "chapter" — running headers are `Treatment of Trees LV 533`;
2. require a separator + capitalised title after the numeral — this rejects
   `[Cf. chapter IX]` and "as stated in chapter XXI". **Without it the first version of
   the fix silently truncated ch.23 Rainfall to 1 page and ch.24 Rohini to 10** — caught
   only by checking the gap pages against the printed book before rebuilding;
3. require the heading at the top of the page.
Verified: real headings at p.330 (XXX), p.381 (XLI), p.581 (LVI) detect; cross-references
at p.291, p.304, p.314 do not.

**Brihat spans now match the printed book** (96 pages ingested, was 319):

| ch | title | pages | len |
|---|---|---|---|
| 21-29 | rain / cloud / prognostics | 275-329 (contiguous) | 42 |
| 40 | Growth of Crops | 377-380 | **4** (was 167) |
| 54 | Exploration of Water Springs | 544-571 | 28 |
| 55 | Treatment of Trees | 572-580 | 9 |

**Rebuild result:** brihat **140 -> 46 chunks**; corpus **327 -> 233**. Others unchanged
(vrikshayurveda 52, niti 68, kashyapiya 39, upavanavinoda 15, krishi_parashara 13).
Build took **74 min** on CPU (`IKS_EMBED_DEVICE=cpu`); no OCR, no API spend — the raw
text was already cached, which is what made the fix free after the Gemini quota ran out.
Tests: 4 new regression tests; **414 passed** across the whole suite.

**Verification that the junk is gone.** Commodity divination ("Fluctuation of Prices",
"sheep's wool"), mythology ("Milky Ocean", "Indra's Banner") and "Signs of Swords /
Crowns / Pimples" are now **0 matches**. Remaining astrology terms (Jupiter, Scorpio,
meteor) and "cubits" are **legitimate**: ch.21/28/40 predict rain and crop yield from
planetary positions — *"If at the Sun's entry into Scorpio Jupiter be in Aquarius…"* IS
the text of "Growth of Crops" — and ch.54 measures well depth in cubits. A first pass
flagged these as junk; inspecting them in context showed the pattern, not the corpus,
was wrong.

### Correction to §6k

§6k said NITI was mostly "displacing junk", citing `vrikshayurveda 1.1` (the
publisher-address block) as an example. **That was partly wrong.** Chunk `1.1` begins
with the ICRISAT address but **ends with Table 1 — the disorder / cause / symptom /
remedy table** ("Broken trees should be smeared with a paste of the bark of plaksa and
udumbara mixed with ghee, honey, wine, and milk"). So one of the displaced passages was
genuinely useful, and the displacement harm in §6k was **understated**.

The other §6k examples (Brihat meteors, "Wind Circle … spurious", Karana notes) came from
the over-captured chapters and are **now removed by this fix**.

**Front matter still present, deliberately NOT deleted:** 4 vrikshayurveda chunks
(`1.1` x2, `306.1`, `section_2`) open with author affiliations / "About the Translator"
but continue into Table 1, Table 2 (materials + properties) and land-suitability
indicators. Deleting them would destroy real remedy content; the correct fix is to strip
the front-matter *prefix* during cleaning, which needs another 74-min rebuild and is not
worth blocking the re-baseline. Logged as open.

**Next:** push the 233 chunks to HF and re-run Phase 11. This will be the **first clean
baseline** — every earlier number in this log (including §6f's 206-chunk run) was
measured against a corpus that was ~25% content we never asked for.

---

## 6m. Phase 11 on the clean 233-chunk corpus — the first honest baseline (2026-09-15)

Re-run after the §6l chapter fix. This is the first Phase 11 measured on a corpus that
contains only what we asked for.

**Retrieval (22 answerable queries, book-level silver labels):**

| variant | P@5 | nDCG@5 | MRR | Hit@5 |
|---|---|---|---|---|
| full (hybrid + rerank) | 0.6727 | 0.8779 | 0.8561 | **1.0000** |
| dense_only | 0.6636 | 0.8818 | — | 1.0000 |
| hybrid_no_rerank | 0.5364 | 0.7250 | — | — |
| keyword_only | 0.3273 | 0.5151 | — | 0.6818 |

vs the 327-chunk run: P@5 0.65 -> 0.67, nDCG 0.87 -> 0.88, keyword_only nDCG 0.49 ->
0.52. Removing 94 chapters of astrology and commodity divination **did** clean up
retrieval, as predicted. The rerank is still carrying the pipeline (+0.14 P@5 over
hybrid_no_rerank), and keyword_only remains the weak leg — expected with Sanskrit
transliterations and a symptom-phrase query style.

**Generation / grounding:**

| metric | 206 (§6f) | 327 (§6j) | **233 (clean)** |
|---|---|---|---|
| grounded answer rate | 13.6% | 13.64% | **13.64%** |
| valid citation rate | 14.2% | 41.7% | **55.00%** |
| over-refusal | 54.5% | 72.7% | **81.82%** |
| honest refusal (negatives) | 100% | 100% | 100% |
| unfounded citations | 0% | 0% | 0% |

**The finding that reframes §6j.** Across three corpora of 206, 327 and 233 chunks —
different books, different sizes, a 94-chapter bug fixed in between — the grounded
answer rate is **frozen at exactly 13.64%, i.e. 3 of 22 queries, every single time.**
Nothing we changed moved it.

What *did* move is the weakly-grounded answers: **7 -> 3 -> 1**. Those were answers the
generator produced without solid support. As the corpus got cleaner, it stopped
producing them and refused instead. That single mechanism explains all three trends at
once: over-refusal rises (54.5 -> 72.7 -> 81.8) because refusals replace weak answers,
and valid-citation rate rises (14.2 -> 41.7 -> 55.0) because the surviving answers are
the well-supported ones. The system is behaving **more honestly at every step**.

**So the §6j root cause was incomplete.** NITI displacement is real (§6k measured it:
25/110 top-5 slots), and the chapter bug was real, but **neither was the cause of the
refusals** — fixing both left the grounded rate untouched. The remaining explanation is
the simplest one: **the classical texts may genuinely not contain remedies for most of
these 22 diseases.** The query set is *silver* — we asserted `expect_answerable: true`
for all 22; we never verified the corpus can answer them.

If that is right, "over-refusal" has been measuring the system against queries that have
no answer in the corpus, and **refusing is the correct behaviour** — the metric, not the
system, is wrong.

**Next: coverage check.** *(Done — see below; the result was ~4, the first branch.)* `scripts/check_coverage.py` retrieves the top-5
for each of the 22 queries locally (same hybrid+rerank pipeline, no LLM, no API cost) and
prints the passages with a remedy-language triage, so the question is settled from the
text itself rather than from metrics:
- ~3-5 queries with real treatment content -> the system is correct, the labels are
  wrong, and the story is **coverage** (-> Vishvavallabha, the classical text that does
  cover plant disease);
- ~12-15 -> the generator's sufficiency rule is too strict, and the fix is the §17
  prompt, not the corpus.

**Tier-aware routing (§6j step 2) is ON HOLD** until this resolves. On current evidence
it would be solving a problem that is not there: if the classical tier has no remedy for
these diseases, routing queries to it changes nothing.

**Also open:** the 233 chunks are not yet pushed to HF; the silver set still needs
re-labelling (new books score as noise, §6j); 4 vrikshayurveda front-matter prefixes
remain (§6l).

---

### Coverage check — RESOLVED: the corpus genuinely cannot answer 13 of the 22 queries

`scripts/check_coverage.py`, local, no API cost. **The cross-encoder's own top-1 score is
the measurement** — it is a relevance judge, trained to score a query/passage pair, and it
needs no heuristic on top of it.

| top-1 rerank score | queries | which |
|---|---|---|
| **>= 0.35** strong match | **4** | q22 rain signs (0.72), q20 boring insects (0.70), q21 soil preparation (0.63), q14 yellow/stunted leaves (0.58) |
| 0.15-0.35 marginal | 5 | q17 powdery mildew, q13 mosaic, q16 pepper spot, q02 apple rust, q04 corn blight |
| **< 0.15** no match | **13** | scab, Septoria, gray leaf spot, early/late blight, bacterial spot, leaf mould, black rot, corn rust, mites, weak tree |

**4 strong matches vs a grounded answer rate frozen at 3/22.** The generator has been
producing an answer almost exactly when the corpus actually contains one. The refusals are
correct.

**Why the mismatch is structural, not a retrieval failure.** The chunk retrieved rank-1 for
10 of the 22 queries is Vrikshayurveda **Table 1 — the disorder / cause / symptom / remedy
table**, which is real remedy content (`0a189afb`, `177254da`). But it is indexed **by
cause**: vata, pitta, kafa, fire, lightning, axe wound, ants, faulty seed — humoral
imbalance and physical injury. Our queries are indexed **by visual pathology**: "numerous
small dark spots with pale centres". Table 1 has no row for that, and no row for scab,
Septoria or mildew. The reranker returns it anyway because it is the most disease-like text
in the corpus, then scores it 0.06-0.22 — *"the best I have, and it does not match."*

So the classical texts classify plant disease by **aetiology in Ayurvedic terms**; the
PlantDoc label set classifies by **lesion appearance**. For 13 of 22 queries no mapping
exists, because the target concept is absent from the source tradition.

**Consequence for the metric.** `expect_answerable: true` on all 22 was an assumption we
never verified. Over-refusal of 81.8% is measured against 13 queries that have no answer;
the honest denominator is the 4-9 that do. The system's real behaviour is: **answers ~3 of
the 4 it can, refuses the rest, and fabricates nothing** (unfounded citations 0% in every
run). That is the desired behaviour of a grounded system, and the metric was hiding it.

**This also kills the §6j NITI verdict a second time, in the other direction.** NITI
`section_10` is rank-1 for q20 (0.70) and q14 (0.58) — the two highest-scoring disease-side
queries in the whole set. The book is not harmful; it is the *only* source that matches the
pest-damage and chlorosis queries. §6j's "corpus growth must match the query distribution"
finding stands, but the fair statement is that **NITI was tested almost entirely on
fungal-lesion queries that nothing in the corpus can answer.**

### Second defect found: citation labels do not identify passages

4 labels are shared by **17 chunks**: `vrikshayurveda v.1.1` x5, `v.1.2` x5, `v.1.3` x4,
plus one more. Five different passages all cite as `[Vrikshayurveda, ch. full, v. 1.2]`.
A reader cannot tell which was used, and the **valid-citation rate (55%) is scored against
labels that are not unique**. Separately, `chapter: "full"` and `verse_or_section: "1.2"`
for a 3,382-character chunk is not a verse reference at all — these come from the
whole-book ingest path, not the chapter-split path. Independent of the refusal question and
needs fixing before any citation number is reported in the thesis.

### Revised plan

1. **Re-label the silver query set** — mark the 13 unanswerable queries
   `expect_answerable: false` with the rerank evidence recorded, and report over-refusal on
   the answerable subset. This is the honest denominator, and it is a *finding*, not a
   patch: it quantifies the coverage gap between classical IKS aetiology and modern disease
   labels.
2. **Add pest/soil/season queries** (§6j step 3) — the four strong matches show what this
   corpus is genuinely good at. Test A (NITI alone) and B (full set) as agreed.
3. **Fix citation granularity** — real verse ranges instead of `ch.full v.1.2`.
4. **Tier-aware routing (§6j step 2): DROPPED for now.** Routing fungal-disease queries to
   the classical tier cannot help when the classical tier has no such content. Revisit only
   after a source that covers plant disease is ingested.
5. **Vishvavallabha becomes the critical path** — it is the classical text that treats
   plant disease directly. It is now the only route to raising the grounded rate.

**The reframed thesis contribution.** Not "we built a RAG system that answers disease
queries from Sanskrit texts" — the texts cannot answer most of them, and claiming otherwise
would require the system to fabricate. It is: *a grounded multimodal system that maps modern
vision-model disease labels onto classical IKS treatment knowledge, and that refuses rather
than fabricates where the traditions do not overlap — with the overlap measured, at 4-9 of
22 modern leaf-disease categories.* The refusal behaviour is the safety result, and the
coverage gap is a quantified finding about IKS digitisation, not a failure of the pipeline.

---

## 6n. Citation uniqueness + extending the query set into what the corpus covers (2026-09-26)

Two of the three open items from §6m. Vishvavallabha (the third) stays blocked — the book
has not been obtained. **No paid API anywhere in this work**: the OCR text is already
cached, embedding and reranking run on CPU, generation on Colab's free tier.

### Safety net first

The citation fix forces a corpus rebuild, so the change was made provably reversible
before any code was touched: git tag `thesis-safe-2026-09-26-pre-citationfix`, full copies
of `corpus/chunks/`, `corpus/vector_db/` and the query set, and a content fingerprint
(`corpus/_fingerprint_pre_citationfix.json`). Restore commands in `corpus/RESTORE.md`.

`scripts/verify_corpus.py` turns "did we lose anything?" into a checkable claim. The fix
renames labels and never edits text, so the **sorted set of 233 chunk texts must stay
byte-identical**; the script compares a SHA-256 of that set. PASS proves no content moved.
This is precisely the check that was missing when the chapter over-capture bug (§6l) went
unnoticed through two builds.

### Defect: a citation could not identify a passage

220 distinct labels for 233 chunks — **4 labels shared by 17 chunks**, all Vrikshayurveda
front matter:

| label | chunks |
|---|---|
| `vrikshayurveda ch.full v.1.1` | 5 |
| `vrikshayurveda ch.full v.1.2` | 5 |
| `vrikshayurveda ch.full v.1.3` | 4 |
| `vrikshayurveda ch.full v.1.4` | 3 |

So `[Vrikshayurveda, ch.full, v.1.2]` pointed at five different passages, and the
**valid-citation rate (55.0%, §6m) was being scored against labels that cannot be
checked.** The other 35 Vrikshayurveda chunks carry proper verse ranges (`v.1-17`,
`v.18-37`, …) and were never affected; no other book collides.

**Root cause.** The front matter contains numbered lists — the abbreviations list opens
*"1. Upavana. = Upavanavinoda. 2. ch. = Chapter no. 3. …"*. `_split_verses` reads each
`1.` as verse 1, and every oversized verse is then sub-split with `sub_marker =
f"{marker}.{sub_idx}"` where `sub_idx` **restarts for each oversized verse**. Five separate
"verse 1"s therefore each produced `1.1, 1.2, …`.

**Fix:** `uniquify_labels()` in `chunking.py`, applied per book in `build_corpus.py` at
both the external-OCR and Tesseract branches. Colliding labels gain a letter suffix in
document order (`1.2` → `1.2a`, `1.2b`, …) and `chunk_id` is recomputed, since the label is
part of its hash.

Deliberately a **post-hoc repair rather than a change to marker detection**: it only ever
touches labels that already collide, so a label that was correct cannot be broken. That is
the same narrowing discipline used for the chapter fix, and for the same reason — the first
version of that fix silently deleted good content (§6l).

7 regression tests: only-colliding-labels-change, all-labels-unique, text-never-changes,
chunk_id-recomputed-for-renamed-only, no-op-when-already-unique, same-label-in-different-
chapters-left-alone, >26-collisions. Suite **415 → 422 passing**.

### Extending the query set — and why the method matters

§6m established that 13 of the 22 queries have no answer in the corpus, because the texts
index disease by Ayurvedic cause and the queries index by lesion appearance. The set is
therefore testing the system almost exclusively on the one thing this corpus cannot do.

16 candidate queries drafted across the subject areas the treatises **do** cover: insect
and pest damage, seed treatment, soil suitability and enrichment, liquid manure, sowing
season, rain signs, irrigation, well-water divining, planting and transplanting, physical
injury, unproductiveness, grain storage.

**Method, stated because it is the part that can go wrong.** The candidates were written
from the **domain** — what a farmer would plausibly ask — **not** by reading the corpus and
picking passages. Choosing queries to match text we had already read would make the
evaluation circular: we would be measuring retrieval on passages selected for matching.
Labels are then assigned *from* measurement, never before it: `check_coverage.py` scores
each candidate with the pipeline's own cross-encoder and `merge_new_queries.py` writes the
label using the §6m thresholds (≥0.35 strong, 0.15–0.35 marginal, <0.15 none).

**Candidates scoring "none" are kept, not deleted.** Deleting them would bias the set
toward whatever the corpus happens to contain and inflate every number afterwards. A query
set built only from what the corpus can answer is not an evaluation.

`check_coverage.py` now accepts any query file and tags its outputs, so a candidate run
cannot overwrite the silver-set run.

### Results — Stage 1 and Stage 2 (26 Sep)

**Stage 1, citation uniqueness: done and verified.** Rebuild took 623 s, not the 74 min
feared — the OCR cache carried most of it. Corpus **233 chunks, 233 distinct citation
labels**, text byte-identical to the pre-fix fingerprint. Every passage is now uniquely
citable, so a citation number finally means something.

**A second defect surfaced during the rebuild, and it is worth recording.** The build log
read *"ChromaDB collection now holds 250 vectors"* for a 233-chunk corpus. `embed_chunks`
upserts by id, so renaming 17 chunks **added** their new ids and left the old ones
orphaned: every renamed passage was present twice, the second copy still carrying the
ambiguous label the fix existed to remove. Retrieval would have returned duplicates inside
a single top-5 and reintroduced un-checkable citations — silently undoing the fix.

`verify_corpus.py` had printed **PASS** while this was true, because it only compared the
chunk *files*. **Retrieval reads the vector store.** The verifier now compares both and
refuses to PASS unless they agree. This is the same class of gap that let the chapter
over-capture bug through two builds: a check that did not cover the thing that mattered.
`prune_stale_vectors.py` deletes an orphan only after confirming its text survives under a
new id, and refuses entirely if any does not. After pruning: 233 chunks, 233 labels, 233
vectors, PASS. Tests 422.

**Stage 2, the new queries — and a methodological correction.**

The coverage script scored **16 / 16 "strong"**, several above 0.95. That result is not
trustworthy, and reading the passages showed why:

| graded by reading | n | examples |
|---|---|---|
| **answers** — a retrieved passage directly answers | **8** | n05 seed treatment finds the Beejamrit recipe; n10 rain signs finds Brihat ch.28 on ants shifting eggs, snakes mating, chameleons gazing up; n11 watering finds Vrik v.110-125 with an exact schedule by soil and season; n14 broken branch finds Table 1, dress the spot with honey and ghee; n15 no flowers finds Upavanavinoda 177 |
| **partial** — right subject, top-1 off-topic or identification only | **7** | n13 "how to plant a sapling" scored **0.985** but returned text about *where* to cultivate vegetables; n02 "caterpillars chewing holes" scored **0.915** but top-1 was about raising plants from seed |
| **no** — nothing addresses it | **1** | n16 "protecting stored grain" scored **0.625** and returned a materials table about roots and branches |

**The finding: the cross-encoder score is sound evidence of ABSENCE but not of PRESENCE.**
It measures vocabulary overlap. A score of 0.06 (§6m) genuinely means nothing in the corpus
matches. A score of 0.98 means the passage shares the query's vocabulary, which is not the
same as containing an answer. §6m used it in the safe direction; extending it to confirm
coverage would have inflated this result by roughly 2x.

Score and reading disagree badly in the upper range: n07 scores **0.462** and answers
fully, while n13 scores **0.985** and does not. **Labels are therefore set from reading,**
and the score-only tier is retained alongside for comparison.

One sharper illustration, taken from the two query sets:

| query | score |
|---|---|
| q19 "a tree that is weak and poorly nourished with pale drooping foliage in exhausted soil" | **0.056** |
| n15 "a tree that does not flower or bear fruit even though it looks healthy" | **0.935** |

Nearly the same question about an unproductive tree; a 17x difference in score, because
n15's wording tracks Upavanavinoda 177 almost verbatim. **Phrasing, not content
availability, dominates the score** — which makes Stage 0 (does Llama phrase well?) the
decisive open question rather than a side check.

**Honesty note on method.** These candidates were drafted from the domain rather than from
the corpus, to avoid circularity. That was only partly achieved: passages from
Vrikshayurveda Table 1, v.173-189, NITI section_10 and Kashyapiya section_26 had been read
earlier in the same working session, so some corpus vocabulary very likely leaked into the
phrasing. The 16/16 score is partly an artefact of that. The reading-based grades are the
defensible numbers; they are the author's own and await expert ratification like the rest of
this silver set.

**Query set now:** 24 to **40 queries**, answerable 9 to **24**; 17 disease-label queries
and 23 domain queries. Reported separately from here on, because they measure different
things — the disease queries exercise the whole deployed pipeline (vision to bridge to
retrieval), the domain queries exercise only corpus and retrieval.

**What the two sets say together.** Disease-label queries: 1 of 17 reaches a genuine match.
Domain queries: 8 of 16 are directly answered, 15 of 16 at least on-topic. The books are not
the limitation — **the question vocabulary is.** The corpus was being examined on a syllabus
it was never taught.

**Still open:** Stage 0 (capture and score Llama's real queries — needs Colab), HF push,
Phase 11 A/B.

---


## 6o. Stage 0 — the bridge measured, not assumed. It is the bottleneck. (2026-09-26)

Every retrieval number in this project had been measured on **hand-written** queries. The
deployed system never sends those: Strategy B (Llama-3.1-8B) writes the query from the
vision label. Nobody had checked that the two match, so the entire retrieval evaluation
rested on an untested assumption. Ankit's call was to test both before fixing anything.

`scripts/capture_llama_queries.py` ran Strategy B over the 17 disease labels on Colab
(vision models not run — the label is exactly what the vision model hands over; neutral soil
held constant so any difference comes from the label alone; temperature 0.2, seed 42). The
generated queries were then scored by the same cross-encoder as the hand-written ones.

### Result: the hand-written queries win 14–0

| | mean top-1 | strong | marginal | none |
|---|---|---|---|---|
| hand-written | **0.1691** | 1 | 5 | 11 |
| **Llama (deployed bridge)** | **0.0445** | 1 | 0 | **16** |

Per query: Llama better on **0**, hand-written better on **14**, tied on 3 (tie = within
0.05). Llama's mean is **3.8x lower**. Sixteen of 17 score below 0.15.

**So the published numbers overstate the deployed system.** nDCG@5 0.878, P@5 0.673 and
Hit@5 1.00 (§6m) were all measured on queries the system does not produce. The real disease-
side performance is materially worse, and §6m's headline — "the corpus cannot answer these" —
was only half the story. There are **two independent problems**, not one:

1. **corpus coverage** — real, established in §6m, affects 13 queries;
2. **bridge quality** — newly measured here, affects all 17.

### Why Llama's queries fail — three faults, in every single one

The prompt is explicit ("LEAD WITH THE SYMPTOM"; crop as "light background context at
most"). Llama violates it consistently:

> *"**In loam soil with moderate moisture**, where apple plants exhibit dark, rough, corky
> lesions on their leaves, **what are the observable symptoms and underlying causes described
> in the classical Sanskrit treatises?**"*

against the hand-written equivalent:

> *"dark rough corky lesions and scabby patches spreading over the leaves of a tree"*

1. **It leads with soil.** All 17 open with "In loam soil with moderate moisture" — words
   that match nothing in the corpus and dilute the symptom that does.
2. **It asks a question *about the books*.** "…described in the classical Sanskrit
   treatises?" The corpus contains remedies, not discussion of treatises, so that clause is
   pure noise. The corpus is written in **statements**; a query phrased as a question about
   sources cannot match it.
3. **It keeps modern pathology vocabulary** — "necrotic patches", "plant vigor", "lesions" —
   the very terms the bridge exists to remove.

The one thing it does right is the core translation: *Apple Scab → "dark, rough, corky
lesions"*. Rule 3's symptom-family mapping is working. The failure is everything Llama wraps
around it.

**This is prompt non-compliance, not a model limitation** — which is the good news, because
it is fixable by rewriting the prompt rather than by retraining anything.

### Consequences

- **Strategy B's headline claim needs restating.** "0.59–0.96 vs 0.01–0.04" (Strategy B vs
  the template baseline) came from a small qualitative Phase 8 comparison. Measured properly
  across 17 queries, the deployed bridge averages **0.0445**. Strategy B still beats a bare
  template, but the gap is far smaller than reported, and the honest framing is that **the
  bridge is necessary but currently under-performing its own design**.
- **The 11 provisional `no_coverage` labels stand.** They were flagged for re-measurement in
  case Llama phrased better; it phrased worse. The hand-written wording is the *generous*
  ceiling, so those labels are if anything conservative. No re-labelling needed.
- **The evaluation must switch to Llama's queries** for the disease half. Hand-written
  queries remain useful as a *ceiling* — "what a well-worded query could have achieved" —
  but they are a diagnostic, not a measurement of the system.
- **Reporting both is the contribution.** The gap between the two (0.169 vs 0.045) is a
  quantified measure of how much the query-generation step costs, which is exactly the kind
  of number a multimodal-bridge paper should carry and almost never does.

### Stage 3 — the prompt fix, cheapest first

1. **Forbid the soil-first opening and the meta-question.** Require the query to be a
   *statement describing what is seen*, never a question, and never a reference to the texts
   or treatises. Soil only if a soil cause is supplied, and never in first position.
2. **Few-shot examples drawn from the corpus** — show Llama four real lines
   (*"drying, yellowness, and excessive paleness of leaves"*, *"the trees ooze out even
   without wounds"*) plus one good query, so it copies the register instead of inferring it.
3. **A corpus word list** in the prompt: prefer *yellowness, paleness, drying, withering,
   oozing, scorched, eaten away, spots*; avoid *necrotic, vigor, lesion, pathogen*.
4. Only if 1–3 are insufficient: **two-round retrieval** — rough query, show Llama the real
   passages retrieved, let it rewrite in their vocabulary, retrieve again.
5. **No fine-tuning.** It needs data we do not have and would lock the bridge to today's
   corpus.

Re-run `capture_llama_queries.py` after each step and compare — the target is to close the
0.1246 mean gap to the hand-written ceiling.

---

### Stage 3 round 1 — the prompt rewrite, measured

Same 17 labels, same corpus, same scorer. The prompt rewrite alone:

| | before | after | hand-written ceiling |
|---|---|---|---|
| mean top-1 | 0.0445 | **0.0977** | 0.1691 |
| strong | 1 | **2** | 1 |
| marginal | 0 | **1** | 5 |
| none | 16 | **14** | 11 |
| per-query wins vs hand-written | 0 | **1** | — |
| ties (within 0.05) | 3 | **5** | — |

**The bridge more than doubled (2.2x) and closed 43% of the gap to the hand-written
ceiling**, with no retraining and no cost. Compliance with the prompt went from near-zero
to near-total:

| fault | before | after |
|---|---|---|
| opens with a soil/framing clause | 17/17 | **0** |
| phrased as a question | 14/17 | **0** |
| mentions the treatises | 13/17 | **0** |
| modern pathology vocabulary | 7/17 | 5/17 |

Queries now read like the corpus: *"dark rough corky patches spreading over the leaves of
an apple tree"*, *"Leaves with small, circular, dark spots with pale centres on a corn
plant"*.

**One fault barely moved, and it was a contradiction I introduced.** Rule 3 hands Llama a
ready-made phrase per disease family, and one of them read *"blight -> spreading brown
NECROTIC patches"* while the new WORD CHOICE section bans "necrotic". The prompt told Llama
to use a word it also told it to avoid, and Llama followed the more specific instruction.
Rule 3's phrases are now written in the corpus's own vocabulary, and a test asserts rule 3
can never contain a word WORD CHOICE forbids, so the two sections cannot drift apart again.
The measurement above does **not** include that fix.

**What the remaining failures are made of.** The two queries that now succeed are both
*virus* cases — yellowing and mottling — which is precisely the vocabulary the corpus uses
(*"yellowness", "excessive paleness"*). Everything still failing is a fungal spot, blight or
scab: the categories §6m established the texts do not contain. So once the bridge stopped
adding noise, **the residue is largely genuine coverage gap rather than phrasing** — which
is the separation this whole exercise was for.

**Honest caveat on the ceiling.** The hand-written queries were drafted after reading corpus
passages in the same session, so part of their 0.1691 is vocabulary leakage rather than
craft. The true gap between the bridge and a fair human baseline is therefore smaller than
0.0714, and 0.1691 should be treated as an optimistic ceiling, not a target.

**Next:** re-run after the rule-3 fix, then decide whether two-round retrieval (show Llama
the retrieved passages, let it rewrite in their words) is still needed.

---

### Stage 3 round 2 — the bridge now matches the hand-written ceiling

Rule 3's phrases rewritten into the corpus's vocabulary. Same 17 labels, same corpus, same
scorer.

| | baseline (§6o) | round 1 | **round 2** | hand-written ceiling |
|---|---|---|---|---|
| mean top-1 | 0.0445 | 0.0977 | **0.1368** | 0.1691 |
| strong | 1 | 2 | **2** | 1 |
| marginal | 0 | 1 | **4** | 5 |
| none | 16 | 14 | **11** | 11 |
| wins vs hand-written | 0 | 1 | **4** | — |
| gap to ceiling | −0.1246 | −0.0714 | **−0.0323** | — |

**74% of the gap closed, and the mean difference is now inside the 0.05 noise floor** — the
script's verdict flipped to *"no meaningful difference"*. Llama's "none" count (11) now
equals the hand-written count exactly, and it beats the hand-written wording outright on
4 queries, including mosaic virus at **0.7634** against 0.2706.

Compliance is total: 0/17 open with soil, 0/17 are questions, 0/17 mention the treatises,
0/17 use banned vocabulary.

**Read the verdict carefully.** The *mean* is within noise, but per query the hand-written
set still wins 10 to 4. So the honest statement is that the bridge has caught up on
average, not that it is equal everywhere. And the ceiling itself is soft: those hand-written
queries were drafted after reading corpus passages in the same session, so part of 0.1691
is vocabulary leakage. Measured against a fair human baseline the remaining gap would be
smaller still.

**Conclusion: two-round retrieval is not needed.** Step 4 of the Stage 3 plan is dropped.
Prompt engineering alone took the bridge from 3.8x worse than a human to statistically
level, at zero cost and with no retraining.

**A behaviour change worth recording.** Forcing corpus vocabulary made the queries less
discriminating. Septoria leaf spot, bacterial spot and bell-pepper leaf spot now generate
*the same query* apart from the crop name — "small dark spots with pale or ringed centres" —
and late blight collapsed to "leaves drying and withering". Three diseases producing one
query means the system cannot return three different answers.

Whether that is a defect is genuinely arguable, and the honest answer is that it is mostly
not: the treatises do not distinguish those conditions either. They prescribe by observed
symptom, and all three really do present as dark spots with pale centres. The bridge has
stopped asserting distinctions the target tradition does not make. It should be reported,
not hidden — it is a direct consequence of mapping a fine-grained modern taxonomy onto a
coarse-grained classical one, which is the same boundary §6m measured from the other side.

Minor artefact: one query says "a corn tree", from the tree-centric worked examples.

**What the residue is.** The 11 remaining failures are scab, rust, gray leaf spot, Septoria,
bacterial spot, leaf mould and black rot — exactly the set §6m established the texts do not
contain. The two successes are both virus cases, whose yellowing-and-mottling language the
corpus does use. With the bridge no longer adding noise, **what is left is the coverage
boundary, not a query-wording problem.** The two failures are now cleanly separated and can
be reported independently.

---



## 6p. Phase 11 on the deployed system — and two measurement bugs it exposed (2026-09-26)

The first end-to-end run of the system as it actually behaves: `QUERY_SOURCE="generated"`,
so the 17 disease queries carry the wording Strategy B really produces rather than a
hand-written stand-in. Corpus 233 chunks with unique citation labels, pushed to HF before
the run. Query set 40 (24 answerable, 16 unanswerable).

Two defects surfaced, both in the *measurement* rather than the system. Both are recorded
in full because each made a headline number look better or worse than the truth.

### Bug 1 — the answer key was copied from the answers (retrieval metrics)

`merge_new_queries.py` set each new query's `relevant_books` to
`sorted({p["book"] for p in row["top5"][:3]})` — the books retrieval had just returned.
Precision@5, nDCG and MRR then graded retrieval against its own output.

Visible symptom: `keyword_only` P@5 rose **0.33 → 0.53** purely from adding queries, which
no change to a retriever can explain. The first retrieval table of this run
(full P@5 **0.7083**, nDCG 0.888) was inflated throughout.

The original 24 queries were never affected — their labels were authored before any
retrieval ran. The 16 domain queries were re-labelled from **each treatise's subject
matter**, the same basis, with the reason recorded per query in `relevant_books_basis`.
13 of 16 changed, and several now *disagree* with what retrieval returned — the sowing
calendar goes to Krishi Parashara rather than NITI's banana schedules, watering to
Vrikshayurveda rather than Brihat Samhita, kunapajala to Vrikshayurveda rather than
Kashyapiya. Those disagreements are the evidence the labels are no longer derived from the
ranking.

Generation metrics were never affected: they use `expect_answerable` and citation
resolution, never `relevant_books`.

### Bug 2 — the prompt collided with itself (citation rate)

Measured valid-citation rate: **20.74%**, against 55.00% in §6m. That reads as a collapse in
grounding. It is not.

The context block headed each passage `[Source 2] Vrikshayurveda, ch.full, v.1.2d` while
rule 2 asked for `[Source Text, ch.<chapter>, v.<verse>]`. The word "Source" appears in
both, so the model merged them and cited `[Source 2, ch.full, v.1.2d]` — **chapter and verse
correct, the book's name replaced by its position in the retrieved list.** Such a citation
resolves to nothing even though the right passage was used.

Per-query output settles it. q08 cited `v.1.2d`, a genuinely retrieved chunk, and scored
invalid purely on the name. Every one of the 6 failures used the `Source N` form. The single
answer that did resolve cited `[Kashyapiya Krishisukti, ch.pages_1_64, v.section_3]` — by
name.

Each passage header is now the citation itself, character for character, so the model copies
rather than assembles; the translator credit sits outside the brackets so it cannot leak
into the verse field; and rule 2 states that `"Source 2"` is not a citation. Four regression
tests, including one asserting every header parses as a valid citation — a perfectly
obedient model must not be able to produce an unresolvable one.

**Note also that §6m's 55% was itself inflated**, for the opposite reason: labels were then
duplicated, so `v.1.2` matched any of five passages and a vague citation got credit. Neither
20.74% nor 55% is the real figure; the re-run after this fix is the first trustworthy one.

### Retrieval, with honest labels

| variant | P@5 | nDCG@5 | MRR | Hit@5 |
|---|---|---|---|---|
| full (hybrid + rerank) | 0.6417 | 0.8423 | 0.8472 | 0.9167 |
| **dense only** | 0.6250 | **0.8875** | **0.8764** | **1.0000** |
| hybrid, no rerank | 0.6250 | 0.8115 | 0.7722 | 0.9583 |
| keyword only (baseline) | 0.5667 | 0.7834 | 0.7562 | 0.9167 |

**Finding A — BM25 is a net negative, and this is the third time it has shown.**
`dense_only` beats the full hybrid on nDCG, MRR and Hit@5, and finds a relevant book for
**every** query (Hit@5 1.00) where the full hybrid misses two. §6f saw this at n=22 and it
was set aside as possible noise; it has now held across three runs, a larger query set and
independently authored labels. Adding BM25 to dense retrieval pushes relevant passages out
of the top 5. The "hybrid retrieval" component should be re-examined — dense-only, or a
reweighted fusion — rather than defended.

**Finding B — the keyword baseline has nearly caught up, and that sharpens the
contribution claim.** In §6m the gap was nDCG 0.878 vs 0.515; here it is 0.842 vs 0.783.
The cause is the query set: domain queries such as *"the proper season for sowing"* already
use the corpus's own vocabulary, so BM25 handles them well. Disease labels such as *"Apple
Scab"* must be translated first, and that is where semantic retrieval earns its place.

So **the bridge's advantage is specific to modern diagnostic labels, not to retrieval in
general.** §6f's headline "nDCG 0.94 vs 0.70" was measured only on disease queries and
therefore overstated the general case. Retrieval must be reported split by query type from
here on, never pooled.

### Generation — first run, and why it must be repeated

| metric | value |
|---|---|
| answerable queries | 24 |
| grounded answer rate | 16.67% |
| valid citation rate | 20.74% (*Bug 2 — not a real figure*) |
| honest refusal | 93.75% (15/16) |
| over-refusal | 83.33% (20/24) |
| unfounded citations | **0%** |

**Unfounded citations remain 0%.** With no corpus at all, the model still invents no
citations. That guarantee has now held across every run and every corpus version.

Grounded answer rate 13.64% (§6m) → 16.67%: 4 of 24 rather than 3 of 22. Still low, and it
will move once Bug 2 is fixed, because an answer only counts as grounded when at least one
citation resolves.

**Honest refusal fell below 100% for the first time** — q15 (*"fine pale stippling and
bronzing of leaves with tiny mites and webbing beneath"*) was answered rather than refused.
Reading the answer, it opens *"is not directly addressed. However, the texts prescribe
treatments for similar symptoms"* and cites nothing. So it is not fabrication — the refusal
detector simply does not recognise a hedge that declines in substance while continuing to
talk. That is a **detector** gap, not a safety failure, but it means the honest-refusal
metric is softer than it looks and the refusal classifier needs its own test.

**Deferred:** re-run cells 2 and 3 after the citation fix; split retrieval reporting by
query type; investigate dense-only against the hybrid; harden the refusal detector against
hedged non-answers.

---

## 6q. Vishvavallabha obtained — the sixth text, and the one that covers disease (2026-09-26)

The master plan's sixth treatise, `text_six_tbd` in `books.yaml` since Phase 3, listed as
"next" in every meeting note and on the seminar slides, and never obtained. Found tonight
on the Internet Archive while Phase 11 cell 3 ran.

**Source.** `archive.org/details/visvavallabha-nalini-s-ed.` — uploaded 2025-03-04 by
`sastric.team@gmail.com`, no access restriction. It is the **AAHF edition itself**:
*Vishvavallabha (Dear to the World: The Science of Plant Life)*, tr. Nalini Sadhale,
commentaries by Sadhale and Y. L. Nene, Agri-History Bulletin No. 5, 2004 — the same
series and translator as our Vrikshayurveda and Kashyapiya. Author Chakrapani Mishra,
c. 1577, under Maharana Pratap of Mewar.

**Completeness, verified locally.** 144 pages (publisher lists 134–140 + covers). All nine
chapters located in the OCR text by heading, and the book's own verse table reads:

| ch. | topic | verses |
|---|---|---|
| I | Groundwater | 57 |
| II | Water reservoirs | 39 |
| III | Examination and suitability of ground | 35 |
| IV | Propagation and plantation | 23 |
| V | Water management | 6 |
| VI | Protection and care | 9 |
| VII | Nourishment and growth | 46 |
| **VIII** | **Diseases and treatment** | **79** |
| IX | Botanical wonders | — |

Chapter VIII — the largest — opens: *"Like human beings, trees also suffer from diseases
due to imbalance in wind, bile, and phlegm. As such, I shall describe hereunder their
symptoms and remedies."* That is the disease-treatment layer §6m showed the corpus lacks.

**Files** (`newbooks/vishvavallabha/`, local only): the image PDF (16.4 MB, no text
layer); a text-layer PDF (3.2 MB, text on every sampled page — the `text_layer` ingest path
already used for NITI); and archive.org's own Tesseract OCR (334 KB, 36,758 words).

**OCR quality, measured.** Tesseract's multi-language model leaks Cyrillic look-alikes: 629 of 4,252 Latin-script lines carry some Cyrillic. But the damage is not where it matters. Lines that are mostly Cyrillic (>50%, i.e. garbage) number 259, distributed 174 in the front matter and Sanskrit text, 1 inside the English translation, 84 in the commentaries and index. The English translation zone (2987 lines) has 47 lines with any Cyrillic at all, and **chapter VIII (640 lines) has 9** - all heading-style swaps such as *"Chapter У"*, fixed by a character map. The Sanskrit pages are unusable as OCR (Devanagari read as Cyrillic) but we do not need them: the translation is the ingest target, and the page images remain in the PDF if the Sanskrit is ever wanted. **No Gemini re-OCR is needed and no API cost is incurred** - the first book to arrive free.

**Copyright.** The translation is © AAHF 2004. As with every other bulletin, the text lives
under `newbooks/`, now added to `.gitignore`, and travels only via the private HF corpus
dataset — never the public repo. (Until tonight `newbooks/` was untracked but *not*
ignored; one careless `git add -A` would have published it.)

**What it changes.** §6m established that 13 of the 22 disease queries fail because the
classical texts index disorder by Ayurvedic cause, not by lesion appearance. Vishvavallabha
is a classical text too, so it will not answer "Septoria" by name either — I overstated it
as "the only route" earlier and corrected that in §6n. But it is the one treatise with a
dedicated, 79-verse disease-and-treatment chapter, and it will be the honest test of
whether adding disease *content* moves the grounded-answer rate that no corpus change so
far has moved.

**Not ingested yet.** Awaiting Ankit's go-ahead. Ingest plan when given: `text_layer` path
via the text-layer PDF, Cyrillic character map in cleaning, chapter split on the nine
headings, `source_tier: classical`, then the same verify → coverage → Phase 11 sequence as
§6n–§6p, reported against the current 233-chunk baseline.

---

### Re-run after the citation-format fix (2026-09-27)

Same corpus, same 40 queries, generated queries for the disease half. Only change: passage
headers are now the citation itself (`[Vrikshayurveda, ch.full, v.1.2d]`).

| metric | before fix | **after fix** |
|---|---|---|
| grounded answer rate | 16.67% | **37.50%** (9/24) |
| valid citation rate | 20.74% | **52.58%** |
| honest refusal (16 unanswerable) | 93.75% | **81.25%** (13/16) |
| over-refusal (24 answerable) | 83.33% | **70.83%** (17/24) |
| unfounded citations (no-corpus control) | 0% | **0%** |

Retrieval (cell 2) identical to the previous run, as expected — the fix touches generation only.

**Grounded answers more than doubled, from one line of formatting.** The model was using the
right passages all along; it now names them in a form that resolves. 52.58% is the first
citation figure that is not an artefact — 20.74% was the collision, and §6m's 55% was
inflated by duplicate labels. That 55% ≈ 52.58% is coincidence, not confirmation.

**Honest refusal fell 93.75% → 81.25%: 3 of the 16 unanswerable queries were now answered.**
The model got more willing to answer once citing became easy. Of the 16, 14 are
`no_coverage` (topically relevant books, no matching passage) — so an answer there may be a
reasonable partial answer from a general passage, or an overreach. **Not yet known which:
per-query inspection required before this is reported either way.**

**A measurement inconsistency surfaced.** Grounded rate counts 9/24 answers with a valid
citation, but over-refusal says only 7/24 were *not* refused. So at least 2 answers were
classified as refusals *and* cited a genuine passage — hedged partial answers ("not directly
addressed; however the texts prescribe..."). Same detector gap as q15 in the previous run:
the refusal classifier treats a hedge as a refusal even when the answer goes on to cite.
Grounded and over-refusal therefore overlap and must not be added together. Needs its own fix.

**Unfounded citations 0% again** — across every run and corpus version, the model has never
invented a citation.

Run time was ~1 h 40 min on a free T4: cell 3 re-runs all four retrieval variants (duplicate
of cell 2), and query embedding + reranking run on 2 CPU cores. Notebook fixes queued.

---

### Per-query inspection of the re-run (2026-09-27)

**Refusal detector miscounts.** `is_refusal()` flags any answer containing *"do not contain
enough"* anywhere. n07, n08, n13 are full cited step-by-step answers that end with a small
caveat, so they were scored as refusals. Re-counted as answered / partial / refused, the 24
answerable queries give 7 / 3 / 14 → **strict over-refusal 58.3%, not 70.83%.** Detector to
be split into those three classes.

**Two labels were wrong (my grading).** n16 (grain storage): graded "no" from a truncated
preview; the full Kashyapiya section_23 passage covers storage in earthen pots and pits →
answerable. q19 (weak, pale tree): Vrikshayurveda v.173 describes "excessive paleness of
leaves" → partial. No_coverage labels to be re-checked on full passage text.

**q01** matched scab ("corky patches") to NITI's "leaves with holes" — a different symptom,
so a genuine mismatch, but a single case. Shared-symptom mappings (e.g. q10/q11 leaf-spot →
Table 1 causes) are by design, since the system and the texts work by symptom.

---

### Fixes applied before the final run (2026-09-27)

- **Scoring:** answers classed answered / partial / refused. Over-refusal = refused with no
  valid citation; partial reported separately; on unanswerable queries both refused and
  partial count as declining. Earlier over-refusal figures (§6m 81.8%, §6p 83.3% / 70.8%) used
  the old substring test and are not comparable.
- **Labels:** n16 → answerable, q19 → partial. Query set now **26 answerable / 40**
  (12 no_coverage, 2 out_of_scope). Remaining doubtful labels get a full-text review after
  Vishvavallabha (`review_labels.py`).
- **Notebook:** no duplicate retrieval pass, per-question progress, answers saved as generated,
  RAGAS off by default.

---

### Vishvavallabha checked against the page images before building (2026-09-27)

Three PDF pages rendered and compared line by line with the prepared text (chapter 8
start, mid chapter 8, a chapter 7 page): word-for-word match on every verse checked.
Verse coverage against the book's own verse table is now complete — **every chapter full**,
chapter 8 **79/79** — except chapter 7 verses 10–15, which the manuscript itself lacks
(translator's note, p.77: "Six verses (nos. 10–15) are missing").

Verse boundaries the chunker would have lost, each found on the page and fixed narrowly in
`prepare_vishvavallabha.py`: "1." read as "l." (3 sections), "1," for "1." (ch.5),
"4]." for "41." (ch.8), "29... ." defective verse and "50-51?" uncertain numbering (ch.9,
the "?" kept), and two ch.8 verses glued to a preceding editorial note because no blank
line separated them. Combined verses ("30-31.", "2-3.") were already handled.

---

### Vishvavallabha ingested (2026-09-27)

Corpus **233 → 270 chunks, 7 sources** (6 classical + NITI). verify_corpus PASS: the six
existing books byte-identical, vishvavallabha ADDED (37), 270 unique citation labels,
270 vectors matching the chunk files exactly. Build 1,539 s on CPU, no API cost.

---

### Full-text label review after Vishvavallabha (2026-09-27)

Every doubtful label re-read on **full** passages of the 270-chunk corpus, using the wording
the deployed system sends. 7 flips; query set now **27 answerable / 40** (11 no_coverage,
2 out_of_scope).

**Finding: Vishvavallabha confirms §6m from a second, independent text.** Its chapter 8 —
the disease chapter, 79 verses — is organised by cause exactly like Vrikshayurveda (wind,
bile, phlegm, over-watering, over-manuring, over-medication, insects, unhealthy soil, season)
and describes symptoms as paleness, dry branches, drying leaves, dieback, falling bark. It
never describes spots, pustules, powdery coatings, corky patches or mould. **Adding the one
classical text devoted to plant disease did not create coverage for lesion-appearance
queries** — the gap is in the tradition, not in our choice of books.

Rule applied consistently: a query centred on a lesion's *appearance* is no_coverage; a
query centred on drying, paleness, soil, insects or manure is answerable, fully or in part.
- to no_coverage: q02 (pustules), q16 (spots), q17 (powdery coating) — their earlier
  "answerable" came from a hand-written wording's score and had never been read.
- to answerable (partial): q06, q08, q09 (their generated wording centres on drying and
  withering — q09's is identical to q04's), q15 (mites: NITI identification + Vishvavallabha
  8.36-39 remedy for insects on leaves).
- upgraded to full answers: q19 (Vishvavallabha 8.61, 8.67-68), n08 (Vishvavallabha ch.7
  kunapa recipe), n04, n12, n13.

Vishvavallabha reached rank 1 for q19 and n08 and the top 5 for 15 of the 27 doubtful
queries.

---

### Final run, Cell 2 — retrieval numbers invalid: labels predate Vishvavallabha (2026-09-28)

270-chunk corpus, 27 answerable, generated queries:

| variant | P@5 | nDCG@5 | MRR | Hit@5 |
|---|---|---|---|---|
| full | 0.563 | 0.7699 | 0.7099 | 0.963 |
| keyword_only | 0.5111 | 0.7383 | 0.737 | 0.8519 |
| dense_only | 0.4519 | 0.689 | 0.6383 | 0.8889 |
| hybrid_no_rerank | 0.4815 | 0.6911 | 0.6167 | 0.9259 |

**Not reportable.** Book-level `relevant_books` were written before Vishvavallabha was
ingested, so every Vishvavallabha passage in a top-5 scores as irrelevant — the §6j
artifact again. Vishvavallabha reaches the top 5 for 15 of the 27 doubtful queries, which is
why every variant fell and dense_only (which surfaces it most) fell furthest. The pre-flight
check confirmed every query *had* labels, not that the labels *covered the new book* — a gap
in the check. Fix: add Vishvavallabha to relevant_books by subject matter (same basis as the
other books), then re-run Cell 2 only. Cell 3 is unaffected: generation never reads
relevant_books.

---

## 6s. Vision-v2 results — Phase 1 (2026-12-04) and Phase 2 (2026-12-28)

> The plan/protocol section for this work (6r) was committed on branch `cleanup/pdf-alignment` (980da8a),
> not on `main`. This section is self-contained: it records the numbers.

**Why (Ankit's direction after the 1 Dec seminar):** improve vision accuracy first with bigger attention
models, measured on the **official PlantDoc train/test split** (2,340 / 236, 27 classes) so numbers are
comparable with papers. Our own HF `iks-plantdoc` 80/10/10 split is not comparable.

### Phase 1 — frozen probes + one fine-tune (Colab A100 80 GB)
Data checks: 11 test images byte-identical to train images, **28 near-copies** (DINOv2 cosine > 0.95).

| Model (same protocol) | Top-1 | 5-run mean | Top-1 without 28 near-copies |
|---|---|---|---|
| EfficientNet-B4 frozen @380 | 59.75 | 59.75 | 60.58 |
| CLIP ViT-L/14 frozen | 70.76 | 70.85 | 73.08 |
| DINOv2-giant frozen @448 | 72.88 | 72.54 | 76.44 |
| DINOv2-L frozen @448 | 76.69 | 75.59 | 80.29 |
| BioCLIP 2 frozen | 77.12 | 75.85 | 80.29 |
| DINOv2-L + CLIP-L frozen (= published combo) | 76.27 | 76.86 | 79.81 |
| **DINOv2-L fine-tuned @448 (LP-FT)** | **78.81** (CI 73.7–83.9), macro-F1 77.35, healthy-vs-diseased 95.76 | single run | 80.77 |

Model: private HF `ankit-iiitdmj/iks-disease-v2-dinov2l`. Leaf-hidden test (main leaf greyed): 40.25% frozen,
46.19% fine-tuned (chance 3.7%) → we suspected background reliance.

**Literature check (2026-12-28):** papers claiming 89–95% on PlantDoc (Vision Mamba, ConvGeM-NeXt,
MobileNetV2 study) use their own random splits → not comparable. Closest comparable: frozen DINOv2-L+CLIP-L
76.97 ± 1.48 over 5 seeds (Frontiers 2026, fpls.2026.1860665; their "official" test has 268 images, ours 236;
their best single seed 80.09). Original PlantDoc paper 70.53. **Verdict:** our 78.8 is on par with the best
verified result (single run, CI overlaps) — "highest" can only be claimed after a multi-seed fine-tune.

### Phase 2 — does the model look at the leaf? (Colab L4, 121 min)
Notebook `vision_v2_phase2.ipynb` (builder `build_p2.py`, tested on CPU first). Outputs: private HF
`ankit-iiitdmj/iks-disease-v2-phase2`. YOLO leaf boxes (conf 0.10) on all 236 test images; boxes cover
**69%** of the image on average.

| Test (236 test images) | P1 = Phase-1 model | P2 = background-aware retrain |
|---|---|---|
| Full image | **78.81** (reproduced exactly) | **79.66** (CI 74.6–84.7), macro-F1 78.66 |
| Without the 28 near-copies | 80.77 | 82.21 |
| YOLO leaf crop (app pipeline) | 76.27 | 77.12 |
| Main leaf greyed (Phase-1 test) | 46.19 (reproduced exactly) | 47.88 |
| **All leaves greyed** | **28.39** | 31.36 |
| **Only leaves kept** (background greyed) | **77.54** | 80.08 |
| Grad-CAM energy inside leaf boxes (box area 69.3%) | **89.1%** | 89.3% |

- **Main finding:** the DINOv2 model mostly uses the **leaf**. With only the leaves it keeps 77.5% (≈ full),
  with all leaves hidden it falls to 28%, and 89% of the Grad-CAM energy lies on leaf boxes that cover 69% of
  the image. The Phase-1 "46%" was mainly multi-leaf: hiding one leaf leaves the others visible.
  This is the opposite of the old EfficientNet-B4 (corner/background attention, §5).
- Residual 28% with all leaves hidden: rectangular boxes miss leaf edges; YOLO misses some leaves; fruit/stem
  context. Report as a caveat, not as background shortcut.
- **P2 (only change: 30% leaf-crop + 30% background-replaced training images):** +0.85 pp full (2 images),
  McNemar exact p = 0.83 (P1-only-right 10 vs P2-only-right 12) → **no significant difference**. It does not
  reduce context use (all-leaves-hidden 28 → 31). The "only leaves" gain (77.5 → 80.1) is expected because it saw
  replaced backgrounds in training. **Verdict:** background-aware augmentation does not change accuracy for
  DINOv2. (Contrast: the B4 background-randomisation retrain in §7.1 lost accuracy.)
- **Decision (Ankit, 2026-12-28): P2 is the model we use** (`p2_dinov2l_bgaug_best.pt` in
  `iks-disease-v2-phase2`). Reason = deployment fit: it was trained on leaf crops and changed backgrounds, and the
  app crops the leaf first (crop 77.12 vs 76.27). NOT chosen for its higher test score (that would be test-set
  selection; on validation P1 was higher, 81.2 vs 79.9). Paper wording: "79.7% (82.2% without near-copies),
  not significantly different from the plain fine-tune (78.8%, p = 0.83)"; report both models.
- Heatmap figure (`heatmaps_p1_vs_p2.png`): heat on leaf blades and lesions for both models; nearly identical.
- **Part D (BioCLIP 2 fine-tune) produced no result** — not in the results file and no error recorded; it
  apparently did not run. Cause to be confirmed with Ankit; not re-run.

**Next (agreed direction, not started):** 3-seed fine-tune to support any "highest on official split" claim;
then field data (Option A) and the disease→symptom table.

---

## 6t. Disease→symptom table as the RAG query + P2 model in the app (2026-12-28)

**Why.** §6o showed the deployed bridge (Strategy B: Llama rewrites the disease label into a query) retrieves
3.8× worse than hand-written queries. Dr. Sunita Pandey's point: the classical texts never name modern
diseases; they describe *symptoms* (yellowing, paleness, spots, drying, oozing, insects) and treat by general
symptom, not by crop. So the bridge should translate the class name into **the books' own symptom words**,
deterministically, instead of asking an LLM to guess.

**Step 1 — table.** `data/disease_symptom_table.json` (27 classes; 17 diseases get a fixed query, 10 healthy
get none). Query = symptom phrases + NITI ch.5 disease group + "disease of trees and its treatment"; no crop
name. **Revised 2026-12-29 (Dr. Sunita Pandey no longer available, so there is no expert review; decided by
Ankit):** every symptom phrase was checked against the 30 disease passages. Only 5 phrases occur verbatim:
"yellowness of leaves" (VA 172), "dwarfing of leaves" (VA 170, 181), "pale leaves" (VV 8.67), "drying" (VA 173;
VV 8.25), "rot" (NITI ch.5). These are kept as `book_symptoms` with the verse cited (10 of 17 diseases have at
least one). All other phrases (spots, mould, mosaic, curling…) are `plain_symptoms`: the classical texts do
not describe them. The vata/pitta/kapha column was removed (no source maps PlantDoc diseases to doshas).
**Queries were not changed**, so the Step 2 numbers below are for exactly these queries. Paper wording: "the
disease label is rewritten as its visible symptoms; where a symptom occurs verbatim in a text, it is cited", NOT
"translated into the books' own words".

**Step 2 — retrieval test.** `scripts/eval_symptom_bridge.py` → `results/symptom_bridge_eval.json` (+ top-3
passages per disease in `results/symptom_bridge_passages.md`). Same 17 disease classes as the silver set;
deployed retrieval reproduced locally (bge-large dense 20 + BM25 20 → RRF 60 → bge-reranker-base over the
fused pool → top-5); CPU, no API cost. "Disease passage" = one of 30 chunks that state a plant disease/pest
symptom, cause or remedy (VA 155-222 + tables 1.1d/1.2d/1.2e, VV 6:1-9, 7:35-46, ch.8, UV 161-207, BS 55 §2-3,
NITI §4, 10-12, 21-25), fixed by keyword scan + reading before the run.

| Query source | mean top-1 rerank | strong / marginal / none | disease-passage P@5 | disease MRR | book P@5 | book MRR |
|---|---|---|---|---|---|---|
| Hand-written (silver) | 0.182 | 1 / 7 / 9 | 0.600 | 0.770 | 0.659 | 0.882 |
| Llama bridge (deployed, §6o) | 0.141 | 2 / 4 / 11 | 0.635 | 0.799 | 0.388 | 0.549 |
| **Symptom table** | **0.462** | **16 / 1 / 0** | **0.882** | **0.971** | 0.624 | 0.794 |

- Table beats Llama on top-1 for 16/17 diseases (the exception, q13 mosaic virus: Llama 0.76 vs table 0.18,
  though all 5 table passages are still disease passages). Same 16/17 vs hand-written.
- Book-level P@5 is slightly below hand-written (0.62 vs 0.66) because the table also pulls NITI natural-
  farming remedies, and the silver `relevant_books` labels mostly predate NITI in the corpus.
- **Limitations (state in the paper):** (1) rerank scores are not perfectly comparable across differently
  worded queries, so the disease-passage P@5/MRR are the primary numbers; (2) the table queries and the 30-
  passage list were both written with knowledge of the corpus wording, so this measures "the books can be
  reached in their own words", not an independent generalisation test; (3) less diverse: 6 distinct top-1
  passages across 17 diseases (hand 8, Llama 10). This is expected because the texts treat by general
  symptom, but it means similar diseases get similar advice; (4) n = 17; no significance test.
- **Verdict:** the symptom table is a much better bridge than the Llama rewrite for reaching the books'
  disease/treatment passages. **Decision (Ankit, 2026-12-29): it is the app default** as Strategy S
  (`app/config.py DEFAULT_STRATEGY = "S"`; B and A remain selectable in the sidebar for comparison).

**Step 3 — P2 model in the app.** New `src/disease/infer_dinov2.py` (`DinoV2DiseaseEngine`: same interface
as the C-PD engine; strict state-dict load; bicubic 448, ImageNet norm, flip TTA, exactly as evaluated; token
Grad-CAM from Phase 2). `app/config.py`: `DISEASE_ENGINE = "dinov2_p2"` (revert = `"cpd"`; the C-PD repo and
code are untouched), `DISEASE_CLASSIFY_CROP = True` (crop-first, per the §6s decision; using the full photo
would score 79.66 vs 77.12 on test, but choosing it on that basis is test-set selection, so crop-first is kept —
decided by Ankit 2026-12-29). `src/explain/gradcam.disease_gradcam_eigen` delegates to `engine.gradcam` for this engine.
- **Confidence gate check (free, from `v2p2_per_image.csv`, full-photo confidences):** mean confidence 0.711
  vs accuracy 0.797; ECE 0.088 (10 bins). Gate 0.50 keeps 82.2% of test images at 84.0% accuracy; the
  deferred 17.8% are only 59.5% correct. → **keep `DISEASE_TEMPERATURE = 1.0` and `CONFIDENCE_ADVISE_MIN =
  0.50`.** (Crop-input confidences were not saved by Phase 2, so this is measured on full photos.)
- **Engine-load check (local CPU, 8 official-test images incl. 3 that P2 gets wrong):** app predictions agree
  with the Colab `v2p2_per_image.csv` 8/8, max |confidence difference| 0.003 (Colab bf16 vs local fp32).
  Grad-CAM overlay renders (heat on the scab spots). The strict load first failed: transformers renamed the
  DINOv2 attention weights (`q_proj/k_proj/v_proj/o_proj` on Colab vs `attention.query/...` locally); the
  engine now maps between the two layouts, and the load stays strict.
- Not yet done: a full Streamlit run of the app with the new engine (needs the GPU session; the local MX550
  has 2 GB). **Partly closed 2026-12-29 (§6v):** the app's flow (crop → P2 → gate → symptom query → RAG →
  Grad-CAM) ran end-to-end on Colab GPU for 3 photos; the Streamlit UI itself has still not been run.

---

## 6u. Refusal detector — hedged non-answers (2026-12-29)

The last open detector gap from §6p (q15): an answer that declines in substance without the locked sentence
("...is not directly addressed. However, the texts prescribe treatments for similar symptoms", no citation)
was scored ANSWERED, so it lowered honest refusal although it is not fabrication. `src/eval/baselines.py`
now also treats 8 narrow hedge phrases (`HEDGE_MARKERS`: "not directly addressed", "not explicitly
mentioned", ...) as declining. The three-way split from 2026-09-27 still decides the outcome: hedge + no
valid citation → REFUSED; hedge + a valid citation → PARTIAL (reported separately, never counted as
over-refusal). New test `test_hedged_non_answer_is_a_refusal_unless_it_cites`; tests/eval 71 passed.
No new numbers yet: the effect will show in the next Phase 11 run (the one Colab run planned next).
**Result (§6v):** no effect on this run. All 28 declining answers used the locked sentence; no answer
contained a hedge phrase alone.

---

## 6v. Final Phase 11 run — Strategy S queries + app check (2026-12-29, Colab GPU)

Setup: 270-chunk corpus (7 books), 40 queries (27 answerable / 13 unanswerable), disease queries taken from
the symptom table (`QUERY_SOURCE="symptom"`), labels unchanged, hybrid + rerank, k=5, Llama-3.1-8B. Cell 4
(RAGAS) skipped: no judge. Files: `results/phase11_results_symptom_free.json`,
`results/phase11_answers_symptom.jsonl`, `results/app_check.json` + 3 Grad-CAM PNGs.

**Retrieval (book-level labels, 27 answerable)**

| variant | P@5 | nDCG@5 | MRR | Hit@5 |
|---|---|---|---|---|
| full (hybrid + rerank) | **0.785** | 0.896 | 0.889 | 0.963 |
| keyword_only | 0.733 | 0.916 | 0.926 | 1.0 |
| dense_only | 0.770 | **0.936** | **0.935** | 1.0 |
| hybrid_no_rerank | 0.778 | 0.910 | 0.883 | 1.0 |

Full is best on P@5 only; dense_only is best on nDCG/MRR, and full has one miss on Hit@5 that the
others don't. The reranker does not clearly help at book level. Input to Step 3 (pick the final RAG setup).
The 2026-09-28 Cell-2 numbers (0.563 P@5) were invalid (labels predated Vishvavallabha); these are the first valid ones.

**Generation (as first scored, exact-match citations; superseded by the span-match table below)**

| metric | value |
|---|---|
| grounded answer rate (answerable with ≥1 valid citation) | 48.1% (13/27) |
| valid citation rate | 45.8% |
| honest refusal (13 unanswerable) | 76.9% (10/13) |
| over-refusal (answerable, refused, no valid citation) | 44.4% (12/27) |
| partial (answerable) | 22.2% (6/27) |
| answerable outcomes answered / partial / refused | 9 / 6 / 12 |
| unanswerable outcomes answered / partial / refused | 3 / 1 / 9 |
| unfounded citations (no-corpus control) | 0% |

Not directly comparable with §6p (different labels, corpus, query source and refusal scoring).

**Finding 1: the "invalid" citations are mostly a matching problem, not invented sources.** The resolver
(`src/rag/generator.py::_match_citations_to_chunks`) needs an exact string match with the passage header.
The model often cites one verse inside a span it was given (`[Vishvavallabha, ch.8, v.61]` for the passage
`v.61-72`), and once misspelled the book (`Vishvallabha`). q19 is a fully cited 7-step answer from VV 8.61-72
and scores 0 valid / 7 invalid. Offline re-score (scratch script, nothing in the repo changed), counting a
citation valid when book + chapter match a retrieved passage and the verse lies inside its span:
grounded 13/27 → 18/27, over-refusal 44.4% → 33.3%.

**Adopted (decision delegated by Ankit, 2026-12-29).** Why it is justified and not result-fishing: a verse
inside a passage the model was given *is* in its context, so the claim is traceable, which is what "valid"
is meant to measure. The rule is applied to all 40 answers at once, the tolerance is narrow, and it is tested.
`src/rag/generator.py::resolve_citation`: exact label first; else same book (spelling ratio ≥ 0.85),
same chapter, and numeric verse inside the passage's span. Non-numeric labels (`1.1d`, `section_3`) still
need an exact match; decimals (`v.173.1`) are not accepted. The harness now counts valid *citations*, not
distinct passages, since `v.61`, `v.64` and `v.65` all resolve to one passage (new row field
`n_valid_cites`). The app gets the same resolver. Tests: 2 new in `tests/rag/test_generator.py`
(must-resolve and must-not-resolve cases); tests/rag + tests/eval 83 passed.

**Final generation numbers** (`scripts/rescore_phase11.py` on the saved answers →
`results/phase11_rescored_symptom.json`; no new LLM calls):

| metric | exact match | **span match (reported)** |
|---|---|---|
| grounded answer rate | 48.1% (13/27) | **63.0% (17/27)** |
| valid citation rate | 45.8% | **92.6%** |
| honest refusal (13) | 76.9% | **76.9%** (10/13) |
| over-refusal (27) | 44.4% (12/27) | **33.3% (9/27)** |
| partial (27) | 22.2% | **33.3% (9/27)** |
| answerable answered / partial / refused | 9 / 6 / 12 | **9 / 9 / 9** |
| unanswerable answered / partial / refused | 3 / 1 / 9 | 3 / 1 / 9 |

q13, n08, n14 move refused → partial (each cites a retrieved verse while declining). 17, not the
scratch script's 18: the scratch accepted `v.173.1`; the tested rule does not. Citations still invalid,
and rightly so: q20 cites "Vrikshayurveda v.33-39" for verses that are in the retrieved *Vishvavallabha*
8.27-39 (wrong book); q05 uses a malformed `v.173-189, 175`; n05 cites a NITI section not retrieved.

**Finding 2: 3 of 13 unanswerable disease queries were answered (q01 scab, q05 grey leaf spot, q10 leaf
spot).** The model maps lesion queries to the books' cause-based remedies (over-manuring, insects, kapha).
The app check shows the same thing: for early blight the answer says the *"kafa type of disease, which is
characterized by dark brown spots with rings"*. That link is the model's own; no text describes kapha
disease as ringed spots (§6q: the books never describe spots). The cited verse (VA 1.1d) exists and was
retrieved, so citation checks can't catch this. It is a faithfulness error and needs RAGAS faithfulness
or a manual check to measure. **Decision (2026-12-29): reported as a limitation, not fixed now.** A
prompt rule would need another Colab run plus a re-check; the thesis states that citation validity does
not guarantee the symptom-to-cause link, and that 3/13 lesion queries outside the texts were answered
this way.

**Finding 3: over-refusal is mostly bare refusals on non-disease queries whose books were retrieved.**
9 answerable queries got only the 144-character locked sentence (q14, q15, q22, n02, n03, n07, n09,
n10, n15), e.g. rain signs (q22, n10) although Krishi-Parashara is in the corpus and Hit@5 is 0.96. That
is the 8B generator being cautious, not a retrieval gap.

**App check (3 PlantDoc test photos, crop-first, P2 on GPU):** all 3 leaves found, all 3 correct
(Tomato Early blight 65%, Corn rust 98%, Squash Powdery mildew 99.9%), all above the 0.50 gate. RAG: blight
answered with 1 citation (but see Finding 2); rust and powdery mildew refused with the locked sentence,
which is correct, since both are labelled no_coverage. Grad-CAM: heat on the lesions (blight), across the
pustule area (rust) and over the leaf surface (mildew), not on the background. Cell 6 first failed
(`pytorch_grad_cam` not installed); the notebook now installs `grad-cam`.

---

## 6w. Step 3 — choosing the final retrieval setup (2026-12-30, laptop CPU)

**Question.** §6v showed `full` (hybrid + rerank) best on book-level P@5 but `dense_only` best on nDCG/MRR.
Which setup does the final system use?

**Rule fixed before running:** keep `full` unless another setup beats it on BOTH label sets by more than
one query's worth (switching would also require a new Colab generation run).

**Method.** `scripts/compare_rag_setups.py` (same embedder, BM25, RRF and reranker as the deployed
retriever) on the Strategy S query set. Two label sets: book-level `relevant_books` (27 answerable), and the
§6t passage-level set (30 disease/treatment passages, 17 disease queries). Check: the book-level numbers
reproduce Colab Cell 2 exactly for all four variants, so the local copy matches the deployed retriever.
Output `results/rag_setup_comparison.json`.

| variant | book P@5 | book nDCG@5 | book MRR | book Hit@5 | **disease-passage P@5** | disease MRR |
|---|---|---|---|---|---|---|
| full (hybrid + rerank) | **0.785** | 0.896 | 0.889 | 0.963 | 0.882 | 0.971 |
| keyword_only (BM25) | 0.733 | 0.916 | 0.926 | 1.0 | **0.659** | 0.971 |
| dense_only | 0.770 | **0.936** | **0.935** | 1.0 | **0.906** | 1.0 |
| hybrid_no_rerank | 0.778 | 0.910 | 0.883 | 1.0 | 0.871 | 1.0 |

Per disease query (disease passages in the top 5), dense vs full: dense better on 5 (q03, q04, q07, q09,
q18), full better on 4 (q10, q11, q16, q17), equal on 8. In total, 77 vs 75 disease passages out of 85
slots. Book-level MRR +0.046 for dense is about 1 query at rank 1 (1/27 = 0.037); its P@5 is lower.

**Decision: keep `full` (hybrid + rerank).** No setup clears the rule. Dense vs full is a 5-4 split on
the passage test and mixed at book level, which is within noise on 17/27 queries. The §6v generation numbers
were measured with `full`, so they stay valid for the deployed system.

**Findings for the thesis:**
- **Keyword search alone is clearly worse at finding disease passages** (P@5 0.66 vs 0.88), and worse on 8
  of 17 disease queries. The semantic (dense) stage is what bridges modern symptom wording to the books.
  This is the one ablation with a clear margin.
- **The reranker gives no measurable gain on this 270-chunk corpus.** Hybrid, hybrid + rerank and dense
  alone are within noise. Report this honestly; don't claim the reranker improves retrieval. Likely
  reason: the corpus is small, so the right passages are already in the top 5 without reranking.
- Book-level labels saturate (Hit@5 0.96–1.0 for every setup), so the passage-level test is the more
  informative one. Limitation: those 30 passages were picked by us (§6t rule); there was no expert check.

---

## 6x. FRDR soil data on HF — upload check (2026-12-30)

`ankit-iiitdmj/iks-soil-frdr-small` (private dataset): 49,810 files, 13.9 GB. Contents: `labels.csv`
(12,460 photos × 40 columns: type, dry/moist, % water, full sieve curve 80 mm → 0.0018 mm, hydrometer
flag), `summary.txt`, 3 metadata files, and `images/0001…0316` (311 soils; IDs have gaps). Each photo is
stored as `__full` (downsized) + 3 crops `__c1..c3`. Summary: bulk 8,925 / splitspoon 1,934 / artificial
1,601; moist 6,420 / dry 6,040; hydrometer data for 2,853 photos (73 soils).

Checked against `labels.csv`: 49,840 image paths expected, **49,804 on HF, 36 missing = 9 photos × 4**
(0082 t039_03, 0087 t001_03, 0102 t024_03, 0111 t037_01, 0120 t057_10, 0137 t055_04, 0154 t068_01,
0159 t083_01, 0162 t039_03); no extra files. The local folder held the same count, so these were never
produced by the shrink step (most likely `error` rows in `shrink_log.csv`), not lost in upload. Fix: re-run
shrink (it skips finished photos) and then upload (it skips complete folders). If the source files are
corrupt, drop the 9 rows (0.07%); the training loader must skip rows whose image is absent either way.
**Decision (Ankit, 2026-12-30): not re-run. The 9 photos are dropped** (0.07%; each of the 9 soils keeps its
other photos). The soil training loader must skip `labels.csv` rows whose image is not in the repo.

---

## 6y. Soil step 1 — copies in the old soil sets, old model re-tested, moisture label bug (2026-12-30)

**Plan agreed (Ankit, 2026-12-30):** one new soil model (DINOv2-Base, new HF repo, old model untouched)
with 4 heads: soil type/colour (Phantom-fs), moisture (FRDR dry/moist + Sirajganj), texture
light/medium/heavy (FRDR fines <12 / 12–35 / ≥35%), stoniness (FRDR gravel %). Saline soil = future work
(no dataset). Colour read from soil type. Before training: de-duplicate the old sets.

**De-duplication** (`scripts/soil_dedup.py` → `data/soil_v4/dedup_{phantomfs,sirajganj}.json`): md5 +
64-bit pHash, near-copy = distance ≤ 10. Threshold checked by eye on contact sheets: every pair ≤ 8 was the
same photo; at 10 most pairs were still copies (one Arid/Black pair was not). Grouping only keeps similar
photos in one split, so a false match costs nothing.

| set | images | exact copies | test images with a copy in train/val | label-conflict groups | clean train / val / test |
|---|---|---|---|---|---|
| Phantom-fs (soil type) | 1,188 | 49 | **23 / 119** | 4 (10 imgs) | 881 / 105 / **96** |
| Sirajganj (moisture) | 1,177 | 0 | 6 / 118 | 4 (8 imgs; same photo labelled moist and wet) | 914 / 112 / **112** |

**Old production model re-tested** (`scripts/soil_old_model_clean_test.py`, 5-view TTA as reported →
`results/soil_old_model_clean_test.json`):

| head | reported | re-test, old test | **re-test, clean test** | the removed copies |
|---|---|---|---|---|
| soil type | 89.92% | 89.92% (exact) | **88.54%** (n=96), F1 0.823 | 95.7% (n=23) |
| moisture | 95.76% | **87.29%** | **86.61%** (n=112), F1 0.857 | 100% (n=6) |

- Soil type: the copies inflated accuracy by only 1.4 points.
- **Moisture: the reported 95.76% does not reproduce with the repo's code.** Same checkpoint
  (`checkpoint_best.pt`, epoch 33), same 118 images, same 5 TTA views: 87.29%. On val, 90.68% vs a stored
  95.76%. `checkpoint_latest` gives 85.6%. Not EXIF rotation (no tags). Soil type reproduces exactly, so
  the gap is specific to the moisture evaluation in the old notebook. Cause unknown. **Report the
  re-test numbers**, and score the new model with this same script so old vs new is like-for-like.

**Bug found: the app showed moisture dry ↔ wet swapped.** Training data order (configs/data/
soil_moisture_classes.yaml) is 0 wet / 1 moist / 2 dry; `src/soil/infer.py` named them
["dry", "moderate", "wet"]. Proof: scored with the training order, 87.3%; with the app's order, 22.0%.
Fixed to ["wet", "moderate", "dry"]; new test `tests/soil/test_class_order.py` ties the names to the yaml;
tests/soil 52 passed. Soil type and texture orders were checked and are correct. **Consequence:** every
earlier app demo / screenshot that showed a moisture reading showed the opposite of what the model meant.
The soil-in-query strategies (A, B) passed that wrong word to retrieval. Strategy S doesn't use soil, so
§6v numbers are unaffected.

---

## 6z. Soil → verse table + does soil reach retrieval? (2026-12-30, laptop CPU)

**Finding that started it:** in the deployed app (Strategy S) the soil reading never enters the query, so
soil cannot change the advice. That matches the supervisor's remark that the soil part adds nothing.

**Soil → verse table** (`data/soil_verse_table.json`; test `tests/data/test_soil_verse_table.py` checks every
phrase verbatim in its passage; 3 passed). Readings the books address get a clause:
- **wet** → excess watering / marshy land: VA 110-125 ("In marshy land, watering should be restricted to
  only once in five days"), VA 207-222, VV 8.16-26, KK sec. 20.
- **dry** → arid land: VA 93-109 ("Newly planted trees in arid land should be watered every morning and
  evening"), VA 38-58, VV 3.1-15.
- **sandy (light)** → VV 3.1-15 ("that which is sandy is poisonous for planting trees"), KK sec. 4.
- **stony (gravel ≥ 30%)** → 4 books agree: VA 18-37, UV 31-45, VV 4.1-12, KK sec. 7.
- **No clause:** moist, medium/heavy texture, low/medium gravel. **Clay**: no farming passage in any book.
  **Colour**: almost every mention is a groundwater sign in the well-finding chapters, not farming advice,
  so colour drives no advice. The soil-colour head is therefore not needed for the advice. **Saline**:
  discussed (VV 3.1-15, VA 1.1c) but no image data → future work.
- Interpretation stated in the table: a photo shows the current wetness; the books classify land by its
  water regime. Wet photo → excess-watering/marshy passages is our mapping, not the texts'.

**Retrieval test** (`scripts/eval_soil_in_query.py` → `results/soil_in_query_eval.json`): 17 disease
queries × 4 soil clauses = 68 cases, deployed retriever, k=5. Soil labels = every non-well-chapter chunk
that discusses the condition (category regex), not just the cited ones, to avoid circularity.

| method | disease passages /5 | soil passages /5 | cases with ≥1 soil passage |
|---|---|---|---|
| A: disease query only (today) | 4.41 | 1.37 | — |
| B: disease query + soil clause | 3.65 | 1.87 | 84% (stony: **35%**) |
| C: disease top 3 + soil-clause top 2 | 3.06 | 2.16 | **100%** |

Per reading (A → B → C soil passages): wet 2.71 → 3.88 → 3.82; dry 2.76 → 2.24 → 1.82; sandy 0 → 1.0 →
1.0; stony 0 → 0.35 → 2.0. For wet and dry, A already contains soil passages because the disease chapters
themselves discuss excess watering and arid land (VA 155-189), so the labels overlap.

**Reading:** appending the clause (B) is unreliable. For stony soil the disease words dominate and soil
reaches the top 5 in only 35% of cases; for dry soil B lowers both counts. A separate soil search (C)
always brings soil in, but costs about 1.35 disease passages. Not yet decided: C, or D = keep all 5
disease passages and **add** the soil top 2 (k = 7). D leaves the disease evidence identical to §6v, so
with-vs-without soil differs only by the 2 added passages; the cost is a longer prompt.

**Decision (2026-12-30, Ankit): D.** `RAGPipeline.answer(query, soil_query=..., soil_observation=..., soil_k=2)`
keeps the k disease passages and appends the top 2 NEW passages of a separate soil-clause search; the soil
observation (e.g. "the soil is waterlogged") is added to the generator's question. Each table reading now
carries an `observation`. **Note:** after this retrieval test the wet clause was reworded to start with "the
soil is waterlogged" (same book phrases), so the wet row of the numbers above used the earlier wording.

---

## 6aa. Soil v4 + soil-in-advice: design, before the Colab run (2026-12-30)

**Why a new model.** The old EfficientNet-B0 soil model has moisture/soil-type heads trained on small
sets with copies and test leaks (§6y), and no stoniness or sieve-based texture head, while the books
advise on wet, dry, sandy and stony land (§6z). One DINOv2-Base model (same family as the P2 leaf model)
with 4 heads; each photo trains only the heads it has labels for (masked loss).

| head | classes | data |
|---|---|---|
| soil_type | 7 Indian deposits | Phantom-fs, clean split 881/105/96 |
| moisture | dry / moist / wet | FRDR (dry, moist) + Sirajganj (all three, clean split 914/112/112) |
| texture | light / medium / heavy | FRDR fines < 12 / 12-35 / ≥ 35 % (93/130/88 soils) |
| stoniness | low / medium / high | FRDR gravel < 5 / 5-30 / ≥ 30 % (74/130/107 soils) |

FRDR is split **by soil sample** (all photos of one soil in one split), stratified by texture, seed 0:
218 / 47 / 46 soils = 9,029 / 1,779 / 1,652 photos (checked on the laptop from labels.csv). Only the
whole-tray photo and the centre crop are used (about 25k files instead of 49.8k: Hub rate limits).
Training: 12 rounds x 6,000 photos, each data set an equal third; AdamW (backbone 2e-5, heads 1e-3, wd
0.05), cosine + 5 % warm-up, bf16, batch 64; augmentation crop/flip/rot90 and only ±8 % brightness and
contrast (colour carries soil type and moisture). Best round = mean of 5 val accuracies. Test with the
same 5-view TTA as the old numbers, against the old model on the same clean photos (88.54 % / 86.61 %),
FRDR on both views, a majority-class floor, and the old model's dry-vs-not-dry on FRDR. Class names are
saved with the weights (`classes.json`) and the engine checks them, so the §6y name drift cannot recur.
Saved to the NEW private repo `ankit-iiitdmj/iks-soil-v4-dinov2b`; the current soil model is untouched.

**Soil in the advice (option D).** Same Colab run: 17 disease queries x (no soil + wet, dry, sandy,
stony) = 85 answers with the deployed retrieval and Llama-3.1-8B, saved as they are made. Scoring on the
laptop afterwards: is a soil passage cited, and does the disease answer change?

Code: `src/soil/dinov2_soil.py`, `tests/soil/test_dinov2_soil.py` (6 pass, incl. the clean-split counts
and a save/load round trip), `scripts/build_soil_v4_notebook.py` -> `notebooks/soil_v4_training.ipynb`.
A CPU smoke run (2 train steps, TTA eval, gated scoring) passed. **Results: pending the Colab run.**

**Colab try 1, Cell 2 (2026-12-30):** `snapshot_download` hit HTTP 429 (free quota: 1,000 Hub API calls per
5 min; it spends API calls per file), then silently returned the partial folder, and the old-set parquet
download failed. Fix: `download_frdr` (one plain `resolve` GET per file, paced at 15/s, waits on 429,
skips files already on disk). Pasted into the running session; the re-run resumed (830 files skipped)
at about 16 min for the rest.

**Result, Part A (Colab L4, 2026-12-30), test sets with 5-view TTA:**

| test | old EfficientNet-B0 | **v4 DINOv2-B** | majority floor |
|---|---|---|---|
| Phantom-fs soil type (clean test, 96) | 88.54 % | **91.67 %** | — |
| Sirajganj moisture (clean test, 112) | 86.61 % | **96.43 %** | — |
| FRDR moisture, dry vs not-dry (46 unseen soils, 1,652 photos) | 49.88 % | **96.07 %** (crop 98.37 %) | 50.12 % |
| FRDR texture light/medium/heavy | no head | **80.99 %** (crop 79.60 %) | 44.13 % |
| FRDR stoniness low/medium/high | no head | **66.16 %** (crop 54.00 %) | 35.29 % |

**Reading:** v4 beats the old model on both old clean tests (+3.1 pp soil type = 3 photos; +9.8 pp
moisture = 11 photos). On unseen FRDR soils the old moisture head is useless: 49.88 % = 1 - majority, i.e.
it gives every FRDR photo the same class. Texture and stoniness are well above the floor, but stoniness
is the weakest head and drops on the centre crop (stones are spread over the tray, the crop sees fewer),
so the app should show stoniness only above a confidence gate (gate/coverage table in
`results/soil_v4_test.json` once the zip arrives). Caveat: FRDR test = 46 soils; photos of one soil are
correlated, so the effective n is far below 1,652. Model: `ankit-iiitdmj/iks-soil-v4-dinov2b`.

**Is it really looking at the soil? (laptop CPU, free, 2026-12-30).** Ankit asked whether v4 had been
verified like the leaf model; it had not (only test accuracy), so two checks were added:

1. *Token Grad-CAM* (same method as the P2 leaf model; `scripts/soil_v4_gradcam.py`,
   `results/soil_v4_gradcam/`). FRDR: heat spread over the soil grains; white gaps where soil is missing
   and the tray edges get almost none. Heat in the outer 15 % border = 0.48-0.53, i.e. about uniform (0.51),
   no edge shortcut. **Limitation:** on soil every map also has a hot dot in the top-left corner and a few
   isolated dots: DINOv2's known high-norm "artifact tokens" (Darcet et al., registers paper; not read by
   us, do not cite unless read). On whole-frame texture, Grad-CAM is weak evidence, so check 2 was added.
2. *Centre-crop test* (`scripts/soil_v4_crop_test.py`, `results/soil_v4_crop_test.json`): keep only the
   centre of each clean-test photo (background, sky, plants and edges removed), 5-view TTA.

| test set | full photo | centre 60 % | centre 40 % |
|---|---|---|---|
| Phantom-fs soil type (96) | 91.67 % | 88.54 % | 88.54 % |
| Sirajganj moisture (112) | 96.43 % | 96.43 % | 93.75 % |

FRDR's centre-crop view was already in the main test (moisture 98.4 %, texture 79.6 %). **Reading:**
removing everything but the soil costs at most 3 photos per set (even at 40 % the soil-type crop still
beats the old model on full photos, 88.54 %), so the model reads the soil itself. The laptop
reproduced the Colab number exactly (91.67 %). **Decision (Ankit, 2026-12-30): no phone-photo test**:
the clean tests, the unseen-soil test, Grad-CAM and the centre-crop test are judged enough; noted as a limitation.

**Confidence gates (from `results/soil_v4_test.json`, FRDR full view):** stoniness at conf >= 0.7 keeps
59 % of photos at 76.9 % (0.8: 43 % at 82.8 %); texture at 0.7 keeps 77 % at 87.2 %. Texture errors are
almost always to the neighbouring class (light <-> heavy only 8 / 1,652). Training: best val mean at round
11 (0.8695), flat from round 7, so 12 rounds were enough.

**Result, Part B: soil in the advice (option D), 85 answers, Llama-3.1-8B 4-bit.** The 5 disease passages
were identical with and without soil in 68/68 runs, so every change below comes from the added soil
sentence in the question + the 2 soil passages.

| soil reading | answered | partial | refused | cites a soil passage | outcome differs from no-soil |
|---|---|---|---|---|---|
| none (today) | 5 | 3 | 9 | — | — |
| wet | 6 | 4 | 7 | 7/17 | 12/17 |
| dry | 1 | 8 | 8 | 5/17 | 8/17 |
| sandy (light) | 0 | 3 | **14** | 2/17 | 7/17 |
| stony (high) | 6 | 8 | 3 | **14/17** | 13/17 |

**Reading (negative, important):** adding the soil makes the small generator **unstable**: with the same
disease evidence, answers flip both ways (e.g. Apple scab: answered with 7 valid citations without soil,
bare refusal with sandy soil; Tomato yellow virus: refused without soil, answered with stony). Sandy
soil is harmful: 14/17 refusals, the soil passage cited only 2/17 (the book only says sandy land is
"poisonous for planting trees", no treatment, and the model then refuses the whole question). Stony soil
is cited well (14/17). So option D as built would make the evaluated disease answers (§6v) unreproducible
whenever a soil photo is given. **Decision (Ankit, 2026-12-30): keep them separate.** The disease answer
stays exactly as evaluated (Strategy S ignores soil); the soil gets its own note, no LLM.

---

## 6ab. Soil v4 + soil note in the app (2026-12-30)

* `app/config.py`: `SOIL_MODEL_REPO` -> `iks-soil-v4-dinov2b` (old repo kept as `SOIL_MODEL_REPO_OLD`,
  untouched on the Hub; revert = one line). `app/loaders.py` loads `SoilV4Engine`.
* `src/soil/soil_note.py` (new): per reading, a confidence gate from the v4 test set (soil type and
  moisture 0.6; texture and stones 0.7); below it the app shows "not sure". Readings whose table row has a
  clause (wet, dry, sandy, stony) show the **verbatim** book phrases with citations; others say the texts
  give no specific advice. Wet soil + diseased leaf adds the cause line "the disease caused by excessive
  watering" [Vishvavallabha 8.16-26].
* Crop-soil suitability kept; v4 names mapped to its words (light/medium/heavy -> coarse/mixed/fine,
  moist -> moderate); an unsure axis is skipped, never reported as a mismatch.
* Soil heatmaps removed from the app (heatmap only for disease, as decided earlier; §6aa showed soil
  Grad-CAM is dominated by artifact tokens).
* Tests: `tests/soil/test_soil_note.py` (5) + crop-soil unknown-axis test; soil/rag/eval/data 227 pass.
  `tests/app/test_config.py::test_default_strategy_is_phase8_winner` fails **before and after** this
  change (it still expects B; the app default has been S since §6t) - stale test, left for Ankit.
* Laptop smoke with the real v4 model through the app loader: Sirajganj dry photo -> moisture dry 95 %
  (3 book lines), texture 45 % -> "not sure"; a Phantom-fs alluvial photo the model got wrong (Arid 40 %)
  -> every reading "not sure", so the wrong guess is never shown.
* Stale test fixed (Ankit, 2026-12-30): now `test_default_strategy_is_symptom_table` (expects S); app tests 13/13.
* **Full app run** (leaf + soil photo -> whole screen): `scripts/app_full_check.py` via
  `notebooks/app_full_check.ipynb` (T4). Pairs: Tomato early blight + Sirajganj wet; Corn rust + FRDR unseen
  stony soil 6; Squash mildew + Sirajganj dry. The wet photo is the first wet test photo read confidently
  (1 earlier one read 55 % -> "not sure"), so the run covers the cause line; disclosed in the output.
  Soil half checked on the laptop: wet 96 % -> 4 book lines + cause line [Vishvavallabha 8.16-26]; dry 97 %;
  FRDR soil 6 -> dry 98 %, sandy 96 %, many stones 98 % (truth: dry, light, high); soil type "not sure"
  on the non-Indian photos except one Black 72 %. **Result: pending the Colab run.**
  Colab try 1 (2026-12-31): Cell 2 stopped with HTTP 401 on the private disease repo: the `!python`
  subprocess did not get the HF token from `login()`. Fix: Cell 2 checks the token (`whoami`) and passes it
  as `HF_TOKEN` to the script.
  Try 2: all models loaded; stopped at the leaf guardrail (`rembg` not installed). Fix: install
  `rembg>=2.0` + `onnxruntime>=1.18`, as the app's launch notebook does.

**Result, full app check (Colab T4, 2026-12-31; `results/app_full_check.{md,json}`):**
* **Corn rust + FRDR unseen stony soil 6:** whole path works. Disease Corn rust 98 % (correct); RAG gives the locked
  refusal (correct: rust is no_coverage, as in §6v); soil dry 98 % / sandy 96 % / many stones 98 % (all three match
  the sieve truth), soil type "not sure" 44 %; the note quotes 11 verbatim book lines with citations; crop-soil
  check flags dry + coarse vs maize's moderate + mixed. Disease Grad-CAM PNG written.
* **Tomato early blight and Squash powdery mildew: STOPPED at the leaf guardrail** ("No clear leaf foreground",
  foreground 6 % and 0 %). These are official PlantDoc test photos that P2 classifies correctly (§6v app check, which
  skipped the guardrail). The guardrail (`app/guardrail.py`, rembg/U2Net salient-object fraction must be 8-92 %) is
  from the C-PD era and was never measured on field photos: on a close-up where the leaf fills the frame, or a busy
  field scene, rembg finds no single object. **This is a real app bug: farmers' valid photos would be refused.**
  Not fixed yet (needs Ankit's decision); the wet-soil cause line was therefore not exercised end-to-end (unit-tested).

---

## 6ac. Disease model: 5-run check (decided 2026-12-31, before the run)

**Why.** 79.66 % on the official PlantDoc test is one run; the closest published result (frozen DINOv2-L +
CLIP-L, Frontiers 2026) is 76.97 ± 1.48 over **5** runs. Ankit chose 5 runs (same protocol as that paper)
over 3. Caveat for the paper: their "official" test has 268 images, ours 236, so the wording is "higher than
the best published result on the official split", not "beats it on the identical test".
**Design.** Run 1 = the existing P2 run (seed 42, same code; results read from `iks-disease-v2-phase2`);
runs 2-5 = seeds 1-4 in `notebooks/vision_v2_5runs.ipynb` (builder `scripts/build_vision_5runs_notebook.py`).
The code is copied from `notebooks/vision_v2_phase2.ipynb` (now in the repo; previously only on the Desktop)
with only these changes: the seed is a parameter (it sets torch/numpy/python RNGs **and** the 90/10 train/val
split, as SEED did in P2; here the RNG is seeded before the model is built, in P2 just after); Parts A/C/D and
Grad-CAM are left out; each seed's result + test probabilities go to the NEW private repo
`ankit-iiitdmj/iks-disease-v2-5runs` at once, and finished seeds are skipped on a re-run. Setup checks stop the
job if train/test/exact-duplicate counts differ from run 1 (2,340 / 236 / 11); near-duplicates (28, fp16
features) only warn. Reported: mean ± std (ddof 1) of top-1, top-1 without near-copies, macro-F1,
healthy-vs-diseased, YOLO-crop top-1, all-leaves-hidden and leaves-only. Laptop CPU test with dinov2-small on
fake images: one seed trains, is scored, uploads `seed_1.json` + probs, a finished seed is skipped, and the
summary cell reproduces run 1's numbers from HF. Expected cost: ~1.5 h per seed on L4, ~6 h total.
**Result: pending.**

**Comparison set (Dr. Pandey 2026-12-31: compare with the 5 latest papers, then present the RAG + soil as the
add-on).** Web check 2026-12-31; PlantDoc classification, (near-)official split only:

| Paper | Venue | Test imgs | Top-1 | Macro-F1 | Runs | Beyond classifier |
|---|---|---|---|---|---|---|
| Zhang et al., TGDA-CLIP (WSDD11), arXiv 2612.05085 | arXiv Dec 2026 (preprint) | official, size not stated | 77.71 ± 0.99 | 76.46 ± 0.83 | 5 | none |
| Göz, frozen-feature fusion, doi 10.3390/app162010427 | Applied Sciences Oct 2026 | **236 (same as ours)** | 78.9 (early fusion) | 77.3 | 30 subsamples | none |
| El Karch et al., doi 10.3389/fpls.2026.1860665 | Frontiers Plant Sci Aug 2026 | 268 | 76.97 ± 1.48 (best seed 80.09) | 76.06 ± 1.28 | 5 | none |
| Sapkota et al., CNN + MLLM, arXiv 2608.24934 | arXiv Sep 2026 (preprint) | 252 (Kaggle v7) | 68.5 | 68.43 | 1 | MLLM text report + treatment, no retrieval/citations/soil |
| Ghrieb et al., ensemble, doi 10.31449/inf.v50i8.10277 | Informatica Feb 2026 | not stated | 76.19 | 75.03 | not stated | none |
| (classic) Wei et al., MVPDR, ACM MM 2024 | ACM MM 2024 | official | 77.23 (ViT-L/14) | — | 1 | none |

Not comparable (do not put in the table): AG-Vision 96.97 (own 70/15/15 split, 9 tomato classes); Xiang et al.
2026 (PlantVillage→PlantDoc cross-domain, 21 classes); Li et al. Dec 2026 (detection mAP). The Göz numbers and
the MVPDR ViT-L/14 ablation came from page summaries, so check them in the PDFs before citing. Ours: 79.66
top-1 / 78.66 macro-F1 (one run; 5-run mean pending). With 236 test images the 95 % CI is about ±5 pp, so a
1–2 pp edge is "on par / slightly above", not a proven win.

**How they got their numbers (methods check 2026-12-31; some items from page summaries, check before citing).**
Dr. Pandey's idea was that the others gain from heavy augmentation. For the three strongest papers **this is
not true**: TGDA-CLIP (frozen CLIP-L + adapters, 224 px), Göz (10 frozen backbones + linear probe) and El
Karch (3 frozen backbones) use **no augmentation**. Sapkota uses ordinary flips/rotation/jitter/blur
(+RandAugment). **We use more** (crop/flip/jitter + leaf-crop/background swap) **and** full fine-tuning.
So the honest fairness argument is not "they augmented more" but: (1) **same-protocol check, already done
in Phase 1**: their frozen DINOv2-L + CLIP-L recipe on our split gave a 5-run mean of 76.86 vs their 76.97, so
we reproduce them, and our fine-tune adds about +3; (2) only Göz and we check train/test near-duplicates
(we report 82.21 without them); (3) none of them tests for a background shortcut (ours: all leaves hidden
31.4 %, leaves only 80.1 %, Grad-CAM energy in leaf boxes 89 %); (4) TGDA-CLIP picks hyper-parameters on
the test set for its main dataset (PlantDoc validation not stated); we carve validation from train.
**Compute.** Training: ours is heavier (full FT, DINOv2-L at 448 px, ~2 h on L4) than frozen probes (5–20 min
feature extraction per backbone). Inference: ours runs 1 backbone; El Karch 3 (289 ms/img on RTX 3070), Göz
10 (1,518 GFLOPs/img), Sapkota 2 CNNs + 2 multimodal LLMs, TGDA-CLIP 1 (440 M params, 1.08 ms/img on RTX 4090).
**Measured 2026-12-31** (laptop, random weights = architecture only; FLOPs = 2×MACs via torch
FlopCounterMode, eager attention, batch 1; `results/compute_per_photo.json`):

| Model / paper | Params | GFLOPs/photo | Laptop CPU ms/photo |
|---|---|---|---|
| **Ours, disease: DINOv2-L @448** | 304 M | **724** | 4,149 |
| El Karch: DINOv2-L @518 + DINOv3-L (≈ViT-L/16 @512) + CLIP-L @224 | ~912 M | **~1,900** | ~11,300 |
| Göz: 10 frozen backbones (their Table 2) | 1,867 M | **1,518** | not run |
| TGDA-CLIP: CLIP-L @224 + adapters (their 440 M) | 440 M | **~162** | ~1,120 |
| Sapkota: EffNet-B3 @300 + ConvNeXt-T @224 (+ 2 multimodal LLMs, not counted) | 41 M + LLMs | 12.6 + LLMs | 254 + LLMs |
| DINOv2-L @224 (what a 224 px version of ours would cost) | 304 M | 162 | 994 |
| Ours, soil: DINOv2-B @224 × 5 views (1 view 46 GFLOPs) | 87 M | 232 | 1,884 |

Ours is ~2.1–2.6× cheaper per photo than the fusion papers but ~4.5× dearer than TGDA-CLIP. A 224 px
version of our model would cost the same as TGDA-CLIP (and 9–12× less than the fusion papers); its accuracy is
unknown (not trained). Retrieval and LLM time per answer: not measured yet.

## 6ad. Leaf guardrail: why it refused real leaves, and candidate fixes (2026-12-31)

**Why.** The full app check (§6ab) stopped 2 of 3 real leaf photos at the guardrail (rembg foreground 6 % and
0 %, below the 8 % floor). **Test** (`scripts/guardrail_eval.py`, laptop, free, 14 min): 236 official PlantDoc
test photos (must pass) vs 208 soil photos (Phantom-fs 96 + Sirajganj 112 clean test; must be refused).
Per photo: rembg foreground fraction, YOLO leaf-detector max confidence, and the green-pixel fraction
(G > R, G > B, G − max(R,B) > 8, on a 256×256 resize). Per-photo numbers in `results/guardrail_eval.json`.

| Rule | Leaves passed | Soil refused |
|---|---|---|
| current: rembg 8–92 % | 197/236 (83.5 %) | 191/208 (91.8 %) |
| YOLO ≥ 0.10 (app's crop setting) | 236/236 | 33/208 (15.9 %) |
| YOLO ≥ 0.55 | 170/236 (72.0 %) | 135/208 (64.9 %) |
| rembg OR YOLO ≥ 0.85 | 206/236 | 176/208 |
| green ≥ 5 % alone | 232/236 (98.3 %) | 200/208 (96.2 %) |
| rembg OR green ≥ 5 % | 236/236 (100 %) | 187/208 (89.9 %) |

**Findings.** All 39 refused leaves fail on the low side (rembg finds almost no foreground in busy field
photos). YOLO cannot be the guardrail: it fires on soil as readily as on leaves (soil median 0.39, 90th
percentile 0.84). The green-pixel cue separates the two far better; results are flat for thresholds
2–10 %, so the 5 % choice is not knife-edge. **Caveat:** threshold picked on these same photos (no held-out
set); negatives are soil only (no people, objects, etc.); very brown diseased leaves are the expected misses.
**Decision (Ankit, 2026-12-31): green ≥ 5 % alone**, better than the old check on both counts and no rembg
needed at the guardrail. Implemented: `app.guardrail.green_fraction` + `is_leaf(..., green_min=)`;
`app/config.py` `LEAF_GREEN_MIN = 0.05` replaces `LEAF_FOREGROUND_MIN/MAX` and `GUARDRAIL_SEGMENT_STYLE`;
the app and `scripts/app_full_check.py` updated; fallback tests rewritten on real pixel images (85 app/soil
tests pass). The 3 full-app-check leaves now pass (green 69 %, 37 %, 81 %; the 2 that were refused had rembg
6 % and 0 %). The 4 leaves still refused: an apple-scab photo (1.5 % green), a blueberry and a cherry stock
photo (blue/red-tinted, ~0 %), a septoria close-up (1.1 %). Green values for all 444 photos were added to
`results/guardrail_eval.json` from the same-formula scratch run (no 14-min re-run); the script now computes
them too.

## 6ae. Disease model at 224 px, one run, BEFORE the 5 runs (decided 2026-12-31)

**Why.** §6ac: our accuracy lead over the latest papers is small (79.66 vs Göz 78.9 on the same 236 photos), and
Dr. Pandey wants a clear margin. Compute is where a big margin is possible: at 224 px our model costs 162
GFLOPs per photo (= TGDA-CLIP; 9-12× less than the fusion papers) instead of 724. Ankit: run the 224 px
check first, then decide which size the 5 runs use (no Colab time spent on 5 runs of the wrong size).
**Design.** `notebooks/vision_v2_224.ipynb` (builder `scripts/build_vision_224_notebook.py`, which reuses the
5-run builder's cells so the recipe is identical). Only changes: FT_RES 448 → 224 (train crop and test resize),
one seed = 42 (run 1's seed, so the same train/val split), NEW private repo `ankit-iiitdmj/iks-disease-v2-224`,
and a last cell that compares with run 1 (448 px) on the same 236 photos: all P2 metrics side by side, paired
McNemar test (run 1's saved test answers reproduce 79.66, checked on the laptop), and L4 GPU ms per photo
for both sizes (batch 1, bf16). Expected ~15 min setup + 30-40 min training.
**Decision rule (proposed):** if 224 px is within ~1 pp of 448 px and McNemar shows no real difference, the 5
runs and the paper use 224 px (accuracy on par or better, at 9-12× less compute than the fusion papers);
otherwise the 5 runs stay at 448 px.
**Where-it-looks check.** This run includes the two leaf tests (all leaves hidden, leaves only; 448 px run 1:
31.36 / 80.08). It does **not** save the model, so no Grad-CAM is possible from it (missed when the notebook
was built from the 5-run builder, which skips Grad-CAM). If 224 px is chosen, the 5-run notebook will save one
seed's model and compute Grad-CAM energy inside the leaf boxes (448 px run 1: 89.3 %).
**Result (Colab L4, 2026-12-31; `vision_224.zip` → v224_summary.json, also on HF `iks-disease-v2-224`):**

| Metric (official test, 236) | 448 px (run 1) | 224 px |
|---|---|---|
| Top-1 | 79.66 | **78.81** (CI 73.7–83.9) |
| Top-1 without near-copies (208) | 82.21 | 81.25 |
| Macro-F1 | 78.66 | 76.45 |
| Healthy vs diseased | 95.76 | 95.34 |
| YOLO crop (app pipeline) | 77.12 | 76.27 |
| All leaves hidden (lower = better) | 31.36 | **25.00** |
| Only leaves kept | 80.08 | 79.66 |
| Best val | 79.91 | 82.48 |
| GFLOPs / photo | 723.6 | **162.0** |
| L4 ms / photo (batch 1, bf16) | 29.24 | 22.78 |
| Training time | ~120 min | 30.6 min |

Paired McNemar on the same photos: right only at 448 = 16, right only at 224 = 14, p = 0.86 → **no real
difference in top-1**. Macro-F1 is 2.2 pp lower at 224 (single run, so it may be seed noise; the 5 runs will
show). At 224 px the model leans on the leaf even more (all-leaves-hidden 25.0 vs 31.4). Batch-1 GPU latency
gains only 1.3× (the GPU is under-used at batch 1); GFLOPs (4.5× fewer) is the hardware-independent number.
Against the papers: 78.81 = Göz 78.9 (same 236 photos) at ~9× fewer GFLOPs; +1.1 over TGDA-CLIP at the same
GFLOPs. **Verdict:** by the decision rule (within ~1 pp, McNemar no difference) 224 px qualifies.
**Decision (Ankit, 2026-12-31): 5 runs at 224 px** (option A: for a journal, a clear compute margin at equal
accuracy beats a 0.8 pp accuracy edge that is noise on 236 photos; 448 px is reported as a one-run comparison;
fall back to 448 px if the 224 px 5-run macro-F1 comes out clearly below the papers'). Notebook
`notebooks/vision_v2_5runs_224.ipynb` (builder `scripts/build_vision_5runs_224_notebook.py`, same cells as the
448 px 5-run notebook, which stays unchanged as the fallback): FT_RES 224, seeds 42 (done, skipped) + 1-4, repo
`iks-disease-v2-224`; seed 1 saves its model to HF and gets the Grad-CAM leaf check (gradcam_dino + leaf_mask
copied unchanged from the P2 notebook; laptop CPU test with dinov2-small: 16×16 map, box area 25 % as
expected). Expected ~2.5 h on L4.

**5-run result (2027-01-01, L4, official 236 test, mean ± std over seeds 42/1/2/3/4):**

| metric | 224 px 5-run | 448 px run 1 | per seed (42/1/2/3/4) |
|---|---|---|---|
| top-1 | **79.41 ± 0.48** (78.81–80.08) | 79.66 | 78.81 / 79.24 / 79.24 / 79.66 / 80.08 |
| top-1 dedup (208) | 82.02 ± 0.73 | 82.21 | 81.25 / 81.73 / 82.21 / 83.17 / 81.73 |
| macro-F1 | **77.29 ± 0.67** (76.45–78.02) | 78.66 | 76.45 / 77.33 / 76.78 / 77.85 / 78.02 |
| healthy vs diseased | 95.09 ± 0.83 | 95.76 | |
| crop (YOLO leaf) | 77.88 ± 1.42 | 77.12 | |
| hide_all (lower = better) | 25.68 ± 0.98 | 31.36 | |
| bg_only | 79.24 ± 1.04 | 80.08 | |
| best val | 82.05 ± 2.56 | 79.91 | |
| Grad-CAM energy in leaf boxes (seed 1) | **88.9 %** (box area 69.6 %) | 89.3 % (69.3 %) | |
| train time / seed | ~30 min | ~120 min | 30.6 / 30.9 / 29.8 / 29.8 / 30.7 |

Reading: very stable (top-1 std 0.48, every seed ≥ 78.81). Against the same-test papers: top-1 79.41 vs
TGDA-CLIP 77.71 ± 0.99 (+1.7), El Karch 76.97 ± 1.48 (+2.4, their 268-photo test), Göz 78.9 (+0.5, single
number, must verify in PDF); macro-F1 77.29 vs 76.46 / 76.06 / 77.3 — above two, equal to Göz. Our worst seed
(78.81) is above the TGDA and El Karch means. Gap is real across seeds but small vs the ±5 pp per-run 95 % CI on
236 photos, so the paper claim must be "consistently higher at ~1/5–1/10 the compute", not "much higher".
Where-it-looks: 224 px looks at the leaf as much as 448 px (88.9 vs 89.3 %) and relies less on leaves-hidden
cues (hide_all 25.7 vs 31.4). Fallback rule (macro-F1 clearly below the papers') NOT triggered → 224 px 5-run
stays as the headline. Real-photo check of model_seed_1.pt: still to do (memory rule).

---

## 6af. Deep literature check of PlantDoc classification results (2027-01-01)

**Why:** after the 224 px 5-run (79.41 ± 0.48) Ankit asked whether "we beat the latest papers" is defendable and
whether the papers were checked deeply. They had not been: the §6ac set came from page summaries, with Göz and
MVPDR unverified and no systematic search for higher claims. A research agent searched 2023 to Jan 2027
(arXiv, MDPI, Frontiers, IEEE, Springer, ACM MM, Papers with Code) and read the paper text/PDFs.

**Result: no paper reports > 79.5 % top-1 on the official 236-photo PlantDoc test.** Verified (from paper text):

| paper | top-1 | macro-F1 | test set | runs | model | aug |
|---|---|---|---|---|---|---|
| Göz, Appl. Sci. 16(20):10427 (Oct 2026) | 78.9 | 77.3 | official 236 (quoted) | 30 subsamples of 80 % train | 10 frozen FMs 1,867M + LR | none |
| Zhang TGDA-CLIP, arXiv 2612.05085 | 77.71 ± 0.99 | 76.46 ± 0.83 | "official" (count not given) | 5 | frozen CLIP-L/14 + adapters | none |
| MVPDR, Wei, ACM MM'24 | **69.90 headline** (77.23 is only an ablation row) | 68.87 | "given standard" | n/s | frozen CLIP | n/s |
| MVPDR re-run by TGDA paper | 75.25 ± 0.38 | 72.48 | as TGDA | 5 | ViT-L/14 | — |
| El Karch, Front. Plant Sci. 2026 | 76.97 ± 1.48 | 76.06 | "official" but 2,330/**268** | 5 (best seed 80.09) | frozen DINOv2-L + CLIP-L | n/s |
| Ghrieb, Informatica 50 (2026) | 76.19 (ensemble, seed 42 only) | 75.03 | "official" but **252** files | 1 (Swin-B alone 73.81 ± 0.69, 3) | Swin-B + ViT-B + EffNetV2 | TrivialAug, Mixup, TTA |
| Zhao & Sun FAF-Net, Appl. Sci. 16(13):6380 | 74.58 | 72.91 | "official" (size n/s) | 1 | EffNet-B3 + FFT, 10.9M | jitter, CutMix |
| Sapkota, arXiv 2608.24934 | 68.5 | — | Kaggle 252, 26 cls | 1 | ConvNeXt-T + MLLM | RandAugment |

**Claims above 79.5 % — all not comparable:** Vision Mamba 92.67 (own 7:1:2), ConvGeM-next 92.19 ± 2.58 (own
70/15/15), AG-Vision 96.97 (9 tomato classes), HVT-XL 87.1 (split never stated), Swin-HViT 81.81 (own split,
not peer reviewed), PLTransformer 83.47 (validation number, own split, 4× expanded train), DFF-Net 84.3 (13
classes, excerpt only), STE-CNN 98.87 (no split described), MamSwinNet (F1 79.47, own split), El Karch 80.09 /
Göz oracle (picked on test). Not locatable: PhytoFormer 81.15, LeafDoc++, AgriVision, DeepLeaf.

**Corrections to §6ac:** (1) MVPDR must be cited as 69.90 (headline) or 75.25 ± 0.38 (TGDA's ViT-L re-run),
NOT 77.23. (2) Ghrieb is a 252-photo test, El Karch 268 — only Göz confirms exactly 236. (3) Göz trains on 80 %
subsamples (their Table 1 says 1,859 train + 466 val) — weaker use of training data than ours. (4) A label
audit (GitHub Sarfarazk2/plant-disease-fm, under review) says ≥ 10 of the 236 test photos contradict their
filenames → a natural ceiling well below 100 %, worth one sentence in the paper. Ankit still has to read the
papers he cites (only-cite-read-papers rule).

**Defendable claim:** highest reported multi-run accuracy on the official PlantDoc test (79.41 ± 0.48 vs the
best prior 78.9), with ~1/10 the compute of the two closest (Göz, El Karch), plus shortcut / dedup / Grad-CAM
checks none of them run. Margin over Göz is +0.5 top-1 and tied macro-F1 — so claim "best and cheapest",
never "much better".


---

## 6ag. Dr. Pandey's review of the comparison doc (2027-01-01)

Shown `progress_reports/PlantDoc_comparison_Dr_Pandey_1Jan2027.docx`; he said it is good, with these changes:
1. **Equal runs for every row.** Ghrieb (#4) and FAF-Net (#5) report 1 run while we, TGDA and El Karch report 5.
   We must re-run their methods 5 times ourselves (same official 236 test) and show 5-run means for all.
   Also show the single-run view (our best single run 80.08 beats every single-run number).
2. Paper order: fair comparison first -> Grad-CAM (where the model looks; none of the 5 papers report it) ->
   RAG + soil as the main novelty (no prior work does this) while the plant phase alone is also highest.
3. He sent 2 reference papers (Elsevier PII S1574954122001753 and S0168169921005603) for how/what to write.
4. Then draft the paper following those references and send it to him for review.

Code check (2027-01-01): neither Ghrieb nor FAF-Net has public code. Ghrieb = standard timm models
(Swin-B, ViT-B, EfficientNetV2-B3) + soft voting -> rebuildable from the paper text. FAF-Net = custom
EfficientNet-B3 + FFT branch + healthy/diseased auxiliary head -> must be rebuilt from the paper text and
labelled "our re-implementation". El Karch's 268-photo test: our Phase 1 same-protocol run (frozen DINOv2-L +
CLIP-L, 5 runs, official 236) = 76.86, usable as their row on the exact 236.

**Re-run notebooks built (2027-01-01):** `notebooks/baseline_ghrieb_5runs.ipynb` and
`notebooks/baseline_fafnet_5runs.ipynb` (builder `scripts/build_baselines_5runs_notebook.py`). Same official
split / checks / near-duplicate list / scoring code as our model (cells copied), seeds 42/1/2/3/4, results to
NEW private repo `iks-baselines-5runs`, resume-safe, paired McNemar vs our per-seed predictions.
- Ghrieb: every setting quoted from the paper (timm Swin-B/ViT-B/EffNetV2-B3 in21k, 85/15 stratified val,
  RRC224 + TrivialAugmentWide, Mixup 0.5, Focal 0.25/2, AdamW 5e-5 wd 0.05, warm-up 5 + cosine, max 60 ep,
  early stop 10 on val loss, DropPath 0.2, batch 16, flip TTA, soft voting). Paper weakness found: the
  3-model subset was chosen by ablation ON THE TEST SET (their §3.5).
- FAF-Net: stated settings used as quoted (300 px, jitter 0.2/0.1, RRC 0.75-1, CutMix alpha 1 on RGB only,
  grey->FFT->|.|->fftshift->log1p->min-max, 3 Conv-BN-ReLU + GAP -> 64 -> linear, f = f_s + alpha*f_f with
  alpha init 0.1, aux healthy/diseased FC, L = L_cls + 0.2 L_aux, Adam 6e-4, batch 96, 100 ep, best val
  macro-F1). Unstated -> our choice: conv 1->16->32->64, 3x3, strides 1/2/2 (laptop check: 10.864 M params vs
  paper 10.866 M; +0.22 G MACs vs paper +0.23 G), CutMix every batch, CE losses, val 10 % stratified, no TTA.
  74.58 = 176/236, so FAF-Net used exactly the 236 test photos.

**Single-run numbers in the papers (asked by Dr. Pandey; agent re-read the texts):** TGDA-CLIP and Göz give
no per-run values (means only). El Karch gives one "favourable seed" = 80.09 (their own words: "suggestive
rather than robust"). Ghrieb 76.19 and FAF-Net 74.58 are single runs. Our best single run = 80.08 -> vs El
Karch's favourable seed it is a TIE (0.01 apart, different test sets); vs Ghrieb +3.9, FAF-Net +5.5.
Göz's 30 repeats: each trains on a random 80 % of the training photos (whole duplicate groups), validation
and the 236 test fixed; 78.9 is (by their text) the 30-repeat mean; 74.3-83.5 is a test-resampling 95 % CI,
not the run spread. No re-run planned for Göz (mean vs mean is already comparable).
Deeper check (appendix / supplementary / code): TGDA-CLIP links code at github.com/zhangyuli-li/TGDA-CLIP
-> 404; no appendix or per-seed PlantDoc values (Table 9 = mean only; PlantDoc is their secondary benchmark,
WSDD11 is their main one). Göz: no supplementary files; Data Availability says "per-repetition results are
available on request from the corresponding author" (also code + frozen splits on request). So single-run
numbers for these two exist only by emailing the authors.

**FAF-Net 5-run RESULT (2027-01-02, L4, ~34 min/seed):**

| seed | top-1 | macro-F1 | dedup | healthy/diseased | best epoch | best val F1 | ours same seed | only ours right / only FAF right | McNemar p |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 69.07 | 69.00 | 72.12 | 94.07 | 54 | 77.52 | 78.81 | 41 / 18 | 3.8e-3 |
| 1 | 65.25 | 64.19 | 67.31 | 92.37 | 28 | 78.30 | 79.24 | 39 / 6 | 5.4e-7 |
| 2 | 61.86 | 60.39 | 63.94 | 93.64 | 87 | 80.01 | 79.24 | 52 / 11 | 1.7e-7 |
| 3 | 66.95 | 64.88 | 69.71 | 95.34 | 50 | 81.73 | 79.66 | 38 / 8 | 9.3e-6 |
| 4 | 71.19 | 69.78 | 74.52 | 94.07 | 26 | 74.50 | 80.08 | 32 / 11 | 1.9e-3 |
| **mean** | **66.86 ± 3.58** | **65.65 ± 3.83** | 69.52 ± 4.12 | 93.90 ± 1.07 | | | 79.41 ± 0.48 | | all < 0.004 |

Reading: our re-run is **7.7 pp below the paper's single run (74.58)** and even below the paper's own plain
EfficientNet-B3 (69.49); the best of our 5 seeds (71.19) is still below 74.58. Seed spread is large (61.9 to
71.2, std 3.6; the constant lr 6e-4 Adam recipe is unstable), so one run can land far from the mean. Val F1
(74-82) is far above test (62-71). Possible reasons for the gap, not resolvable without their code: (a) a
lucky single run; (b) their validation set is not described; if the test set was used to pick the checkpoint
the number is inflated; (c) our choices for unstated details (conv sizes matched to their params/MACs,
CutMix every batch, CE losses). **Paper rule: report both** (reported 74.58, 1 run; our re-implementation
66.86 ± 3.58, 5 runs). Our model beats FAF-Net on every seed with p < 0.004 and beats the paper's own
number by +4.8, so the conclusion does not depend on the gap. Optional diagnostic if a reviewer may push:
plain EfficientNet-B3 with their recipe, to see if we reproduce their 69.49 baseline (not run; Ankit to decide).

Bug found: Cell 7 (summary) of the FAF-Net notebook looked for `fafnet/seed_seed_42.json` and crashed, so
the zip came from the per-seed files; summary + McNemar computed on the laptop instead (our per-seed probs
from `iks-disease-v2-224`; test-label order rebuilt from the GitHub tree and checked: it reproduces our
logged per-seed accuracies exactly). Builder fixed; the Ghrieb summary path was not affected.

**Ghrieb 5-run RESULT (2027-01-02, L4; zip = summary JSON only, per-seed files on HF
`iks-baselines-5runs/ghrieb/`).** Their final 3-model ensemble (Swin-B + ViT-B + EffNetV2-B3, soft vote,
flip TTA), same 236 official test photos, same seeds and val carving as ours:

| seed | ensemble top-1 | macro-F1 | dedup | healthy/diseased | ours same seed | only ours right / only ens right | McNemar p |
|---|---|---|---|---|---|---|---|
| 42 | 78.81 | 77.52 | 81.25 | 96.61 | 78.81 | 14 / 14 | 1.00 |
| 1 | 79.24 | 77.64 | 81.73 | 96.19 | 79.24 | 15 / 15 | 1.00 |
| 2 | 79.24 | 77.45 | 82.21 | 95.76 | 79.24 | 15 / 15 | 1.00 |
| 3 | 77.97 | 75.54 | 80.77 | 97.88 | 79.66 | 21 / 17 | 0.63 |
| 4 | 79.24 | 78.23 | 82.21 | 96.19 | 80.08 | 15 / 13 | 0.85 |
| **mean** | **78.90 ± 0.55** | **77.28 ± 1.02** | 81.63 ± 0.63 | 96.53 ± 0.81 | 79.41 ± 0.48 | pooled 80 / 74 | pooled 0.69 |

Single members (5 runs each): Swin-B 77.71 ± 2.46 (75.42-81.78), ViT-B 75.68 ± 1.10, EffNetV2-B3
69.24 ± 2.37. Paper's own numbers (252-photo test, 3 seeds): Swin-B 73.81 ± 0.69, ViT-B 70.24, ensemble
76.19 (1 run) -> our re-run is ABOVE the paper for every model (+2.7 pp on the ensemble), i.e. the
re-implementation is not weak. Time: ~21-32 min/seed for all 3 models (ours ~30 min).

Reading (HONEST, changes the story): **on the official split our single DINOv2-L is statistically TIED
with Ghrieb's 3-model ensemble** (+0.51 pp mean, McNemar p >= 0.63 on every seed, pooled p 0.69). We beat
their *published* 76.19 by +3.2, but we cannot claim to beat their *recipe*. What still holds: (a) one model
vs three (one forward pass vs three; single-model comparison: ours 79.41 ± 0.48 vs best single member
Swin-B 77.71 ± 2.46, 5x lower spread); (b) their 3-model subset was picked on the TEST set (their §3.5),
our pipeline never touches test; (c) the macro-F1 and dedup numbers are also tied (77.29 vs 77.28; 82.02
vs 81.63); healthy/diseased theirs is higher (96.53 vs 95.09). Not claimable: parameters/FLOPs (3 x
~base models ~188 M params vs our 304 M; ours is heavier per image). Consequence: the paper's vision
claim becomes "state-of-the-art-level accuracy, matching the strongest recipe on the official split with
a single model, plus verified where-it-looks (Grad-CAM) and the IKS RAG + soil pipeline"; not "we beat
all". Ankit + Dr. Pandey to decide the framing; no new run started.

**Plain EfficientNet-B3 check RESULT (2027-01-02, T4, 1 run, seed 42, 30 min; batch 96 fitted, no accum).**
Same FAF-Net recipe minus the FFT branch, aux head and CutMix (torchvision IMAGENET1K_V1, Adam 6e-4,
300 px, 100 epochs, best val macro-F1):

| | top-1 | macro-F1 | dedup | healthy/diseased | best epoch |
|---|---|---|---|---|---|
| plain EffB3, our run | 64.83 | 64.69 | 67.31 | 93.22 | 12 (val F1 71.77) |
| plain EffB3, FAF-Net paper | 69.49 | 68.18 | – | – | – |
| FAF-Net, our run seed 42 | 69.07 | 69.00 | 72.12 | 94.07 | 54 |
| FAF-Net, paper | 74.58 | 72.91 | – | – | – |

Reading: our plain baseline is 4.7 pp below their plain baseline, which is most of the 5.5 pp gap on the
same seed for FAF-Net (69.07 vs 74.58). Their FFT + aux + CutMix gain is REPRODUCED (ours +4.2 pp, paper
+5.1 pp). So the gap is in the shared base (backbone weights / training setup / how they picked the
checkpoint, none of which the paper states), not a bug in our FAF-Net module. One seed only, so +/- a few
points (FAF-Net seed spread was 3.6). Paper rule unchanged: report both (74.58 reported, 1 run;
66.86 ± 3.58 our re-implementation) and add this check in one line to defend the re-implementation.

---

## 7. Negative Results (paper ammunition — keep these honest)

A thesis is stronger for documenting what *didn't* work and why.

### 7.0b Brihat Samhita chapter over-capture (found 2026-09-14) — CORPUS BUG, see §6k
- **Defect:** `locate_chapters` ends each wanted chapter at the next *wanted* chapter, so chapters 30-39 and 41-53 were silently ingested (astrology, commodity divination, mythology, architecture).
- **Scale:** ~83 of 140 Brihat chunks (~25% of the 327-chunk corpus). Present since Phase 3 — every evaluation number in this log was measured against a partly-unintended corpus.
- **Verdict:** fix before any further retrieval tuning; re-baseline afterwards.

### 7.0 Corpus expansion with near-miss content (2026-09-09) — FAILED, see §6j
- **Idea:** add the NITI Aayog natural-farming manual (68 chunks) to close the symptom->remedy gap behind the ~55% over-refusal.
- **Result:** over-refusal **54.5% -> 72.7%**; answered 10/22 -> 6/22. Valid-citation rate improved 14.2% -> 41.7% (it stopped guessing).
- **Why:** the manual is insect-pest content (119 pest terms) while every evaluation query is a fungal/bacterial/viral leaf disease (leaf spot/septoria/bacterial spot/leaf mould = 0 mentions). Its chunks are semantically adjacent, so they displace classical passages in the top-5.
- **Verdict:** near-miss corpus material is actively harmful. Match corpus growth to the query distribution. Fix = tier-aware routing (§6j plan), not reverting the book.

### 7.1 Background randomization (Phase 5-R) — FAILED as a fix
- **Idea:** segment the leaf, composite onto random backgrounds each epoch so background can't be a label cue. Added a `no_leaf` reject class.
- **Result:** central-attention rate 1.2% → 5.9% (marginal), but accuracy DROPPED everywhere: PlantVillage 99.8→90.7, PlantDoc 72.3→66.8.
- **Verdict:** net negative. Background randomization cost accuracy for almost no attention gain. **Consistent with the literature.** Keep as a documented ablation; do not build on the R model.

### 7.2 Soil V3-sequential transfer — FAILED (catastrophic collapse)
- **Idea:** warm the B0 backbone on soil_type, then moisture, then full multi-task — hoping a "soil-aware" backbone lifts the weak texture head.
- **Result:** all three heads **collapsed to ~20% val accuracy** on Colab. The multi-stage / curriculum / per-stage head-freezing pattern destabilized training.
- **Verdict:** abandoned. Documented negative result. Led directly to the safer V3-tiling design (reuse V2 recipe unchanged, only change data).

### 7.3 Soil V3-tiling — texture head did not clearly improve
- **Idea:** tile texture source images into a 3×3 patch grid (2,511 leakage-safe patches) to give the weak texture head more training signal, reusing the V2 recipe byte-for-byte.
- **Ship criterion:** texture top-1 up AND soil_type/moisture not down >2pp vs V2.
- **Result:** _V2 remained production (texture stayed ~67.9%); V3-tiling preserved as an ablation. Confirm the exact Colab number and record here._
- **Takeaway:** texture (67.9%) is a genuinely hard head — a real open problem, candidate for future work, not a quick win.

### 7.4 Disease LP-FT (linear probe, frozen Paddy backbone) — FAILED
- **Idea:** freeze the healthy Paddy backbone, train only a fresh 27-class PlantDoc head (preserve good features per Kumar et al.).
- **Result (2026-06-12):** 61% vs OLD 72% — an 11pp DROP. No Grad-CAM improvement.
- **Why:** (a) Paddy backbone is rice-specialized — wrong features for PlantDoc's multi-crop diversity; (b) a frozen backbone + linear head can't change attention.
- **Verdict:** negative result. Confirms (with the cross-test) that **feature-preservation tricks don't fix clutter.** → Step 2.

### 7.5 Disease detect-then-crop (inference-time) — FAILED
- **Idea:** crop the leaf (YOLO / GT box) before classifying, no retraining.
- **Result (2026-06-12):** held-out no-crop 72.3% → YOLO-crop **58.2%** (−14pp). (A leaky detection-set run showed a fake 91.9% — discarded.)
- **Why:** the model depends on background; cropping it away removes the crutch and exposes its true lower leaf-only ability. Inference cropping can't fix a background-trained model.
- **Verdict:** third failed fix. Cropping only helps if you RETRAIN on crops (~70%, same accuracy, honest attention). Confirms 72% is the PlantDoc ceiling for this model.

---

## 8. Decision Log / Open Questions

- **Which disease model do we build on?** → The **OLD** cascade (healthier than R at every stage). R is a negative-result ablation only. (Decided 2026-06-12.)
- **Disease fix order:** LP-FT first (cheap, best-fit), then detect-then-crop, then (only for the *attention* story, not accuracy) segmentation masking. (Decided 2026-06-12.)
- **Open:** does LP-FT actually recover accuracy + leaf attention? (running)
- **Open:** texture head (67.9%) is the soil weak point — revisit if time permits.
- **Open:** Grad-CAM target layer — standardize on `blocks[-2]` for reporting (better localization than `conv_head`).

---

## 8b. Decision Rationale — WHY we chose each path (the reasoning, not just the what)

This section captures the reasoning chain from our working sessions that `progress.md` never recorded. For each fork, *why* we went the way we did — so it can be defended in a seminar.

**Why we audited the disease model stage-by-stage instead of just retraining.**
The demo showed the disease model attending to corners. The naive reaction is "retrain it." But we'd *already* retrained once (Phase 5-R background randomization) and it failed. So before spending another week, we forced a **step-wise diagnosis**: test each cascade stage on its own data with accuracy + Grad-CAM. The logic: if we don't know *which* stage breaks, any fix is a guess. This discipline paid off — it localized the failure to stage 3 (PlantDoc) precisely.

**Why we suspected the Grad-CAM code before blaming the model.**
The corner attention looked identical across the OLD and R models and across every image. An artifact that doesn't vary with model or input is usually the *visualization*, not the model. So we tested 3 target layers. We were partly right (`conv_head` exaggerates corners) and partly wrong (the bias is real — it persists at `blocks[-2]`). Worth doing: it stopped us from over-claiming and corrected the exact statistic we report.

**Why we tested PlantVillage even though it "already had 99%".**
The user's instinct: prove the foundation before chasing the hard dataset. If the model can't even attend to leaves on *clean* images, there's no point fixing PlantDoc. Result: it CAN (99.8%, leaf attention). That ruled out "the architecture is fundamentally broken" and pointed the finger at fine-tuning. Critical: 99% on PlantVillage is real but *in-distribution* — high accuracy there doesn't prove generalization, only the Grad-CAM (leaf vs background) tells us if it's earned. It was.

**Why we rejected our own R model.**
Loyalty to prior work is a trap. R cost accuracy at *every* stage (PlantVillage 99.8→90.7, PlantDoc 72.3→66.8) for a marginal attention gain. The honest call: demote R to a negative-result ablation, build on the healthier OLD cascade. The literature review confirmed background randomization commonly hurts — our failure wasn't a bug, it was expected.

**Why we did a literature review BEFORE picking the next fix.**
The user explicitly asked: "research deeply what others did, rather than randomly doing anything." We were about to commit a week to segmentation masking. The review found masking fixes *attention but not accuracy* (capture bias, mask noise) — i.e. it would have burned a week for the wrong metric. Same review surfaced LP-FT (freeze backbone) with 11–15pp field evidence, matching our diagnosis (full fine-tuning distorts good features). This single step reordered our priorities and saved the week.

**Why LP-FT first, not detect-then-crop (which has bigger historical numbers).**
Ranked by (probability of working) × (low effort). LP-FT is a one-day experiment that directly matches the diagnosis (preserve the stage-1/2 features full FT destroyed) and needs no new component. Detect-then-crop has the strongest historical PlantDoc number but requires adding a leaf detector/cropper — more effort. So: cheapest-best-fit first, escalate only if it fails. We kept a clear decision rule so we don't move the goalposts.

**Why we keep failures in the record.**
A thesis/paper is stronger for an honest ablation table. R's failure and (if it happens) masking's flatness are contributions: they tell the next researcher what *not* to do, with evidence.

---

## 9. For the Progress Seminar (what to say)

1. **Built a complete IKS-grounded multimodal advisory system** — disease + soil vision models feeding a RAG pipeline over classical Sanskrit agricultural texts, with a live UI. End-to-end working.
2. **Strategy B (LLM-mediated query rewrite) is the core integration contribution** — bridges modern vision labels to classical-text vocabulary; 0.59–0.96 vs 0.01–0.04 retrieval.
3. **Rigorous interpretability finding on the disease model** — via step-wise Grad-CAM I localized a background-shortcut bias to the PlantDoc fine-tuning stage (stages 1–2 healthy at 99.8%/97.0%, stage 3 drops to 72.3% with off-leaf attention). Confirmed it's a real model property, not a visualization artifact.
4. **Honest negative result** — background randomization (a hypothesized fix) failed, consistent with the literature.
5. **Principled fix in progress** — LP-FT (freeze the healthy backbone, retrain the head), chosen from a literature review, with a built-in accuracy+attention test.
6. **Our 72.3% on PlantDoc is at the published frontier (~74–78%)** — the contribution is the diagnosis + fix + the grounded-advisory system, not chasing SOTA accuracy.

---

## 10. How to maintain this doc

After every experiment, append to the relevant section with: **date, what, hypothesis, method, numbers, verdict.** Update the *Current State* snapshot (§1) and *Component Results* tables (§3) when a number changes. Add failures to §7 — they are as valuable as successes. Mirror the day's work into `research_journal/daily/YYYY-MM-DD.md`.
