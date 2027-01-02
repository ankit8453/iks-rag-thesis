"""Generate notebooks/baseline_ghrieb_5runs.ipynb and notebooks/baseline_fafnet_5runs.ipynb.

Why (EXPERIMENT_LOG §6ag, Dr. Pandey 2027-01-01): two of the 5 comparison papers report ONE run
(Ghrieb et al., Informatica 2026: 76.19; Zhao & Sun FAF-Net, Appl. Sci. 2026: 74.58). Every row of the
comparison must be a 5-run mean, so we re-run both methods 5 times ourselves on the same official PlantDoc
split and the same 5 seeds as our model (42, 1, 2, 3, 4). Neither paper released code, so both are rebuilt
from the paper text; every setting below is quoted from the paper or, where the paper is silent, marked
"not stated -> our choice" in the notebook header.

Shared cells (HF login, official split with checks, near-duplicate list) are copied unchanged from
scripts/build_vision_5runs_notebook.py, so the test photos and the "without near-copies" subset are
exactly the ones our model was scored on.
"""

from __future__ import annotations

import json
from pathlib import Path

import build_vision_5runs_notebook as B

ROOT = Path(__file__).resolve().parent.parent
md, code = B.md, B.code

LOGIN, SPLIT, NEARDUP = B.CELLS[2], B.CELLS[6], B.CELLS[10]
assert "login()" in "".join(LOGIN["source"])
assert "USED: train" in "".join(SPLIT["source"])
assert "near_dup" in "".join(NEARDUP["source"])

HEADER = {
    "ghrieb": """\
# Baseline re-run 1: Ghrieb et al. (Informatica 50, 2026), 5 runs on the official PlantDoc test

Paper: *Optimizing Deep Learning Model Ensembles for Plant Disease Detection through Ablation and Correlation
Analysis*. Reported: **76.19 % / macro-F1 75.03**, one ensemble (seed 42 models), test = 252 files.
Here: their exact recipe, **5 seeds (42, 1, 2, 3, 4)**, official **236**-photo test (same as our model).

| Setting | Paper (quoted) | Here |
|---|---|---|
| Models | Swin-B `swin_base_patch4_window7_224.ms_in22k`, ViT-B `vit_base_patch16_224.augreg_in21k`, EfficientNetV2-B3 `tf_efficientnetv2_b3.in21k` (final 3-model subset) | same timm weights |
| Validation | 85 % / 15 % of the official train set, stratified | same, re-drawn per seed |
| Train aug | RandomResizedCrop 224 + TrivialAugmentWide, Mixup alpha 0.5 | same |
| Test pre-processing | resize 224 (keep aspect) + CenterCrop 224, ImageNet mean/std, flip TTA | same |
| Optimiser | AdamW, lr 5e-5, weight decay 0.05, batch 16 | same |
| Loss | Focal, alpha 0.25, gamma 2.0 | same |
| Schedule | linear warm-up 5 epochs, then cosine; max 60 epochs | same (cosine to 0 at epoch 60) |
| Regularisation | DropPath 0.2 | same |
| Stopping / checkpoint | early stop after 10 epochs without lower val loss; keep lowest val loss | same |
| Ensemble | soft voting (mean of softmax) of the 3 models | same, per seed |
| Precision | not stated | bf16 autocast (speed only) |

Note for the paper: they chose the 3-model subset by leave-one-out ablation **on the test set** (their §3.5);
we simply use the subset they published.
""",
    "fafnet": """\
# Baseline re-run 2: Zhao & Sun, FAF-Net (Applied Sciences 16(13):6380, 2026), 5 runs on the official PlantDoc test

Paper: *FAF-Net, frequency-aware fusion network with auxiliary supervision*. Reported: **74.58 % / macro-F1 72.91**,
one run, official test (74.58 % = 176 / 236, so the same 236 photos). Here: their recipe, **5 seeds (42, 1, 2, 3, 4)**.

| Setting | Paper (quoted) | Here |
|---|---|---|
| Backbone | EfficientNet-B3, ImageNet-pretrained (10.739 M params with head) | torchvision `efficientnet_b3` IMAGENET1K_V1 (10.738 M, checked in Cell 6) |
| Input / aug | resize 300x300; colour jitter 0.2/0.2/0.2, hue 0.1; horizontal flip; random resized crop scale 0.75-1.0 | same |
| CutMix | alpha 1, RGB branch only; FFT branch sees the un-mixed image | same; probability not stated -> every batch (CutMix paper's ImageNet setting) |
| FFT branch | grey image -> 2D FFT -> magnitude -> fftshift -> log(1+x) -> min-max [0,1] -> 3 x (Conv-BN-ReLU) -> GAP -> 64-d -> linear to backbone size | same; grey = 0.299R+0.587G+0.114B; min-max per image |
| FFT conv sizes | not stated | 1->16->32->64, 3x3, strides 1/2/2: gives +0.127 M params and +0.23 G MACs, exactly the paper's 10.866 M / 2.161 G (checked in Cell 6) |
| Fusion | f = f_spatial + alpha_f * f_freq, alpha_f learnable, init 0.1 | same |
| Auxiliary head | FC on f, healthy vs diseased, L = L_cls + 0.2 L_aux | same; both cross-entropy; aux label mixed with the same CutMix ratio |
| Optimiser | Adam, lr 6e-4, batch 96, 100 epochs | same; no weight decay / scheduler (none stated) |
| Checkpoint | highest validation macro-F1, tie -> higher val accuracy | same |
| Validation set | not stated | 10 % of the official train set, stratified, per seed (same as our model) |
| Test-time aug | not stated | none |
| Precision | not stated (A100) | bf16 autocast (speed only); FFT in float32 |
""",
}

HEADER["effb3"] = """\
# Check: plain EfficientNet-B3 with the FAF-Net paper's recipe (1 run, T4)

Why: our 5-run re-run of FAF-Net gave **66.86 ± 3.58**, far below the paper's single run (**74.58**). The paper
also reports its plain **EfficientNet-B3 baseline: 69.49 % / macro-F1 68.18** (their Table 2, "Baseline":
no CutMix, no FFT, no auxiliary head). If this notebook gets about 69.5 with the same recipe, our data
pipeline and training code are right, and the FAF-Net gap comes from their run, not from our code.

| Setting | Paper (quoted) | Here |
|---|---|---|
| Model | EfficientNet-B3, ImageNet-pretrained, 10.739 M params | torchvision `efficientnet_b3` IMAGENET1K_V1, head -> 27 classes (10.738 M, checked) |
| Input / aug | resize 300x300; colour jitter 0.2/0.2/0.2, hue 0.1; horizontal flip; random resized crop 0.75-1.0 | same (identical code to the FAF-Net re-run) |
| CutMix / FFT / aux | not used in the baseline row | not used |
| Optimiser | Adam, lr 6e-4, batch 96, 100 epochs | same; if batch 96 does not fit on the T4, 2 x 48 with gradient accumulation (recorded in the result) |
| Checkpoint | highest validation macro-F1, tie -> higher val accuracy | same |
| Validation | not stated | 10 % of the official train set, stratified, seed 42 (same as the FAF-Net re-run) |
| Precision | not stated | fp16 autocast + gradient scaler on T4 |
"""

RUNTIME = {
    "ghrieb": "About **25-35 min per seed** (3 models) on an L4, **~2.5-3 h** in total.",
    "fafnet": "About **30-35 min per seed** on an L4, **~3 h** in total.",
    "effb3": "About **1.5 h** on a T4 (one run; ~15 min setup, then 100 epochs).",
}


def settings(method: str) -> str:
    t4 = method == "effb3"
    gpu_assert = ('assert GPU_GB >= 15, "Needs a T4 or better: Runtime > Change runtime type"' if t4 else
                  'assert GPU_GB >= 22 and BF16, "Needs an L4 (or A100): Runtime > Change runtime type"')
    seeds = "[42]                # one run, seed 42 (the FAF-Net re-run's seed 42 gave 69.07)" if t4 else \
            "[42, 1, 2, 3, 4]     # the same 5 seeds as our 224 px model"
    cache = 512 if t4 else 1024
    return f'''\
!pip -q install timm
import torch, os, json, time, gc, random, math
import numpy as np
from huggingface_hub import HfApi, get_token, hf_hub_download, list_repo_files
HF_TOKEN = get_token()
assert HF_TOKEN, "No HF token: run login() again and paste a WRITE token"
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print("GPU:", torch.cuda.get_device_name(0) if GPU_GB else "none", f"{{GPU_GB:.0f}} GB | bf16:", BF16)
{gpu_assert}
AMP_DTYPE = torch.bfloat16 if BF16 else torch.float16   # T4 has no bf16 -> fp16 + gradient scaler

METHOD      = "{method}"
SEEDS       = {seeds}
SEED        = 42                   # only for the bootstrap CI (same as our model)
DEDUP_COS   = 0.95                 # same as our model
NEARDUP_ID  = "facebook/dinov2-large"
CACHE_SIDE  = {cache}                 # images kept in RAM, longest side capped (saves RAM; all models resize smaller)
NUM_WORKERS = min(8, os.cpu_count() or 2)
P1_REPO     = "ankit-iiitdmj/iks-disease-v2-dinov2l"     # read only (class list check)
P2_REPO     = "ankit-iiitdmj/iks-disease-v2-phase2"      # read only (split counts check)
OURS_REPO   = "ankit-iiitdmj/iks-disease-v2-224"         # read only (our 5 runs, for the paired test)
OUT_REPO    = "ankit-iiitdmj/iks-baselines-5runs"        # NEW private repo
WORK        = f"/content/baseline_{{METHOD}}"; os.makedirs(WORK, exist_ok=True)

api = HfApi(token=HF_TOKEN)
print("HF user:", api.whoami()["name"])
api.model_info(P1_REPO); api.model_info(P2_REPO); api.model_info(OURS_REPO); print("OK  read access")
api.create_repo(OUT_REPO, private=True, exist_ok=True)
api.upload_file(path_or_fileobj=b"started", path_in_repo=f"{{METHOD}}/started.txt", repo_id=OUT_REPO)
print("OK  write access to", OUT_REPO)
DONE = {{f for f in list_repo_files(OUT_REPO, token=HF_TOKEN) if f.startswith(METHOD + "/")}}
print("already finished:", sorted(f for f in DONE if f.endswith(".json")) or "none")
T_START = time.time()

INFO = {{}}
def check(name, got, exp, strict=True):
    ok = exp is None or float(got) == float(exp)
    print(f"  {{'MATCH   ' if ok else 'MISMATCH'}} {{name}}: got {{got}}, our model's run had {{exp}}")
    INFO.setdefault("checks", {{}})[name] = {{"got": got, "ours": exp, "match": ok}}
    if not ok and strict:
        raise RuntimeError(f"STOP: {{name}} differs from our model's data, so the comparison would not be fair")
def push(local, remote):
    api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=OUT_REPO); DONE.add(remote)'''


COMMON = '''\
import torch.nn as nn, torch.nn.functional as F
from torchvision import transforms as T
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from concurrent.futures import ThreadPoolExecutor
dev = "cuda"
def AC(): return torch.autocast("cuda", dtype=AMP_DTYPE)
IMNET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
BIC = T.InterpolationMode.BICUBIC
def eval_tf(res, norm):            # used only by the near-duplicate check (same as our model)
    return T.Compose([T.Resize((res, res), interpolation=BIC), T.ToTensor(), T.Normalize(*norm)])
def boot_ci(y, p, n=1000):
    rng = np.random.default_rng(SEED); s = []
    for _ in range(n):
        b = rng.integers(0, len(y), len(y)); s.append((y[b] == p[b]).mean())
    return [round(float(v) * 100, 1) for v in np.percentile(s, [2.5, 97.5])]
def acc(y, p): return round(accuracy_score(y, p) * 100, 2)
C = len(CLASSES)

class ImgDS(torch.utils.data.Dataset):
    def __init__(s, imgs, ys, idx, tf): s.imgs, s.ys, s.idx, s.tf = imgs, ys, list(idx), tf
    def __len__(s): return len(s.idx)
    def __getitem__(s, k): i = s.idx[k]; return s.tf(s.imgs[i]), int(s.ys[i])

@torch.no_grad()
def predict_probs(fwd, ds, tta):
    P = []
    for x, _ in torch.utils.data.DataLoader(ds, batch_size=32, num_workers=NUM_WORKERS):
        x = x.to(dev)
        pr = fwd(x).float().softmax(1)
        if tta: pr = (pr + fwd(torch.flip(x, dims=[3])).float().softmax(1)) / 2
        P.append(pr.cpu())
    return torch.cat(P).numpy()

def score(prob, extra):
    p = prob.argmax(1)
    return {"top1_full": acc(y_te, p), "ci95_full": boot_ci(y_te, p),
            "macro_f1_full": round(f1_score(y_te, p, average="macro") * 100, 2),
            "healthy_vs_diseased_full": round(float((HEALTHY[y_te] == HEALTHY[p]).mean() * 100), 2),
            "top1_full_dedup": acc(y_te[keep_mask], p[keep_mask]), "n_dedup": int(keep_mask.sum()), **extra}'''


CACHE = '''\
def load_small(p):
    im = Image.open(p); im.draft("RGB", (CACHE_SIDE, CACHE_SIDE)); im = im.convert("RGB")
    if max(im.size) > CACHE_SIDE: im.thumbnail((CACHE_SIDE, CACHE_SIDE), Image.BICUBIC)
    return im
t = time.time()
with ThreadPoolExecutor(8) as ex:
    TR_IMG = list(ex.map(load_small, tr_paths)); TE_IMG = list(ex.map(load_small, te_paths))
ALL_TE = np.arange(len(te_paths))
print(f"cached {len(TR_IMG)} train + {len(TE_IMG)} test images in RAM ({time.time() - t:.0f}s)")'''


GHRIEB = '''\
import timm
GH_MODELS = {"swin":  "swin_base_patch4_window7_224.ms_in22k",
             "vit":   "vit_base_patch16_224.augreg_in21k",
             "effv2": "tf_efficientnetv2_b3.in21k"}
GH_EPOCHS, GH_WARM, GH_PATIENCE, GH_BS, GH_LR, GH_WD = 60, 5, 10, 16, 5e-5, 0.05
tf_gh_train = T.Compose([T.RandomResizedCrop(224), T.TrivialAugmentWide(), T.ToTensor(), T.Normalize(*IMNET)])
tf_gh_eval  = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), T.Normalize(*IMNET)])

def focal(logits, t, alpha=0.25, gamma=2.0):        # t = (mixed) one-hot targets
    logp = F.log_softmax(logits.float(), 1)
    return (-(alpha * (1 - logp.exp()) ** gamma * logp) * t).sum(1).mean()

def train_ghrieb(name, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    idx_tr, idx_va = train_test_split(np.arange(len(y_tr)), test_size=0.15, stratify=y_tr, random_state=seed)
    net = timm.create_model(GH_MODELS[name], pretrained=True, num_classes=C, drop_path_rate=0.2).to(dev)
    dl = torch.utils.data.DataLoader(ImgDS(TR_IMG, y_tr, idx_tr, tf_gh_train), batch_size=GH_BS, shuffle=True,
                                     num_workers=NUM_WORKERS, drop_last=True, persistent_workers=True)
    dl_va = torch.utils.data.DataLoader(ImgDS(TR_IMG, y_tr, idx_va, tf_gh_eval), batch_size=32,
                                        num_workers=NUM_WORKERS)
    opt = torch.optim.AdamW(net.parameters(), lr=GH_LR, weight_decay=GH_WD)
    warm, total = GH_WARM * len(dl), GH_EPOCHS * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
                                              else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
    best, best_ep, best_state, bad, hist = float("inf"), 0, None, 0, []
    for ep in range(GH_EPOCHS):
        net.train(); t = time.time()
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            lam = float(np.random.beta(0.5, 0.5)); perm = torch.randperm(x.size(0), device=dev)
            x = lam * x + (1 - lam) * x[perm]
            yt = F.one_hot(y, C).float(); yt = lam * yt + (1 - lam) * yt[perm]
            with AC(): out = net(x)
            loss = focal(out, yt)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval(); vl, vc, n = 0.0, 0, 0
        with torch.no_grad():
            for x, y in dl_va:
                x, y = x.to(dev), y.to(dev)
                with AC(): out = net(x)
                vl += focal(out, F.one_hot(y, C).float()).item() * len(y); vc += (out.argmax(1) == y).sum().item(); n += len(y)
        vl /= n; va = vc / n * 100; hist.append([round(vl, 5), round(va, 2)])
        print(f"  {name} seed {seed} epoch {ep + 1}/{GH_EPOCHS} val_loss {vl:.4f} val_acc {va:.1f}% "
              f"({time.time() - t:.0f}s)", flush=True)
        if vl < best:
            best, best_ep, bad = vl, ep + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= GH_PATIENCE: print(f"  early stop at epoch {ep + 1} (best epoch {best_ep})", flush=True); break
    net.load_state_dict(best_state); net.eval()
    def fwd(x):
        with AC(): return net(x)
    prob = predict_probs(fwd, ImgDS(TE_IMG, y_te, ALL_TE, tf_gh_eval), tta=True)
    info = {"model": name, "seed": seed, "best_epoch": best_ep, "epochs_run": len(hist),
            "best_val_loss": round(best, 5), "val_curve": hist}
    del net, opt, best_state, dl; gc.collect(); torch.cuda.empty_cache()
    return prob, info

for seed in SEEDS:
    if f"ghrieb/ensemble_seed_{seed}.json" in DONE:
        print(f"seed {seed}: already on HF, skipped"); continue
    probs = {}
    for name in GH_MODELS:
        key = f"ghrieb/{name}_seed_{seed}"
        if f"{key}.json" in DONE:
            probs[name] = np.load(hf_hub_download(OUT_REPO, f"{key}.npz", token=HF_TOKEN))["prob"]
            print(f"seed {seed} {name}: already on HF, loaded"); continue
        t0 = time.time(); print(f"=== seed {seed} / {name} ===", flush=True)
        prob, info = train_ghrieb(name, seed)
        r = score(prob, {**info, "minutes": round((time.time() - t0) / 60, 1)})
        np.savez_compressed(f"{WORK}/{name}_seed_{seed}.npz", prob=prob)
        with open(f"{WORK}/{name}_seed_{seed}.json", "w") as f: json.dump(r, f, indent=1)
        push(f"{WORK}/{name}_seed_{seed}.npz", f"{key}.npz"); push(f"{WORK}/{name}_seed_{seed}.json", f"{key}.json")
        probs[name] = prob
        print({k: r[k] for k in ("top1_full", "macro_f1_full", "best_epoch", "minutes")}, flush=True)
    ens = np.mean([probs[n] for n in GH_MODELS], axis=0)          # soft voting
    r = score(ens, {"model": "ensemble(swin+vit+effv2)", "seed": seed})
    np.savez_compressed(f"{WORK}/ensemble_seed_{seed}.npz", prob=ens)
    with open(f"{WORK}/ensemble_seed_{seed}.json", "w") as f: json.dump(r, f, indent=1)
    push(f"{WORK}/ensemble_seed_{seed}.npz", f"ghrieb/ensemble_seed_{seed}.npz")
    push(f"{WORK}/ensemble_seed_{seed}.json", f"ghrieb/ensemble_seed_{seed}.json")
    print(f"*** seed {seed} ENSEMBLE: top-1 {r['top1_full']} | macro-F1 {r['macro_f1_full']} ***", flush=True)'''


FAFNET = '''\
import torchvision
FAF_EPOCHS, FAF_BS, FAF_LR, FAF_AUX, FAF_RES = 100, 96, 6e-4, 0.2, 300
MEAN = torch.tensor(IMNET[0], device=dev).view(1, 3, 1, 1); STD = torch.tensor(IMNET[1], device=dev).view(1, 3, 1, 1)
tf_faf_train = T.Compose([T.Resize((FAF_RES, FAF_RES)), T.RandomResizedCrop(FAF_RES, scale=(0.75, 1.0)),
                          T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2, 0.1), T.ToTensor()])
tf_faf_eval  = T.Compose([T.Resize((FAF_RES, FAF_RES)), T.ToTensor()])      # [0,1]; normalised on the GPU
AUX_Y = torch.tensor((~HEALTHY).astype(np.int64), device=dev)              # 1 = diseased class

class FAFNet(nn.Module):
    def __init__(s):
        super().__init__()
        m = torchvision.models.efficientnet_b3(weights="IMAGENET1K_V1")
        s.features, s.pool = m.features, m.avgpool                          # 1536-d spatial feature
        def blk(i, o, st): return nn.Sequential(nn.Conv2d(i, o, 3, st, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        s.freq = nn.Sequential(blk(1, 16, 1), blk(16, 32, 2), blk(32, 64, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        s.proj = nn.Linear(64, 1536)
        s.alpha = nn.Parameter(torch.tensor(0.1))
        s.drop = nn.Dropout(0.3)                                             # EfficientNet-B3's own head dropout
        s.cls = nn.Linear(1536, C); s.aux = nn.Linear(1536, 2)
    def forward(s, x_rgb, x_fft):
        f = torch.flatten(s.pool(s.features(x_rgb)), 1) + s.alpha * s.proj(s.freq(x_fft))
        return s.cls(s.drop(f)), s.aux(f)

def fft_input(x01):                          # grey -> |FFT| -> fftshift -> log(1+x) -> min-max per image
    g = 0.299 * x01[:, 0] + 0.587 * x01[:, 1] + 0.114 * x01[:, 2]
    a = torch.log1p(torch.fft.fftshift(torch.fft.fft2(g.float()).abs(), dim=(-2, -1)))
    mn = a.amin((-2, -1), keepdim=True); mx = a.amax((-2, -1), keepdim=True)
    return ((a - mn) / (mx - mn + 1e-8)).unsqueeze(1)

def cutmix(x, t1, t2):                       # Yun et al. 2019, alpha 1
    lam = float(np.random.beta(1.0, 1.0)); perm = torch.randperm(x.size(0), device=x.device)
    H, W = x.shape[2:]; rh, rw = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
    cy, cx = np.random.randint(H), np.random.randint(W)
    y1, y2 = max(cy - rh // 2, 0), min(cy + rh // 2, H); x1, x2 = max(cx - rw // 2, 0), min(cx + rw // 2, W)
    x = x.clone(); x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
    lam_adj = 1 - (y2 - y1) * (x2 - x1) / (H * W)
    return x, lam_adj * t1 + (1 - lam_adj) * t1[perm], lam_adj * t2 + (1 - lam_adj) * t2[perm]

def soft_ce(logits, t): return (-(F.log_softmax(logits.float(), 1) * t).sum(1)).mean()

_chk = FAFNet(); n_par = sum(p.numel() for p in _chk.parameters()) / 1e6
print(f"FAF-Net params: {n_par:.3f} M (paper: 10.866 M)"); assert abs(n_par - 10.866) < 0.01, "architecture differs from the paper"
del _chk

def train_fafnet(seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    idx_tr, idx_va = train_test_split(np.arange(len(y_tr)), test_size=0.1, stratify=y_tr, random_state=seed)
    net = FAFNet().to(dev)
    dl = torch.utils.data.DataLoader(ImgDS(TR_IMG, y_tr, idx_tr, tf_faf_train), batch_size=FAF_BS, shuffle=True,
                                     num_workers=NUM_WORKERS, drop_last=True, persistent_workers=True)
    ds_va = ImgDS(TR_IMG, y_tr, idx_va, tf_faf_eval)
    opt = torch.optim.Adam(net.parameters(), lr=FAF_LR)
    def fwd(x01):
        xf = fft_input(x01)
        with AC(): return net((x01 - MEAN) / STD, xf)[0]
    best, best_ep, best_state, hist = (-1, -1), 0, None, []
    for ep in range(FAF_EPOCHS):
        net.train(); t = time.time()
        for x01, y in dl:
            x01, y = x01.to(dev), y.to(dev)
            xf = fft_input(x01)                                          # FFT branch: un-mixed image
            xr, t_cls, t_aux = cutmix((x01 - MEAN) / STD, F.one_hot(y, C).float(), F.one_hot(AUX_Y[y], 2).float())
            with AC(): out, aux = net(xr, xf)
            loss = soft_ce(out, t_cls) + FAF_AUX * soft_ce(aux, t_aux)
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        pv = predict_probs(fwd, ds_va, tta=False).argmax(1); yv = y_tr[idx_va]
        vf1 = f1_score(yv, pv, average="macro") * 100; va = accuracy_score(yv, pv) * 100
        hist.append([round(vf1, 2), round(va, 2)])
        print(f"  fafnet seed {seed} epoch {ep + 1}/{FAF_EPOCHS} val_macroF1 {vf1:.1f} val_acc {va:.1f}% "
              f"alpha {net.alpha.item():.3f} ({time.time() - t:.0f}s)", flush=True)
        if (vf1, va) > best:
            best, best_ep = (vf1, va), ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state); net.eval()
    prob = predict_probs(fwd, ImgDS(TE_IMG, y_te, ALL_TE, tf_faf_eval), tta=False)
    info = {"model": "fafnet", "seed": seed, "best_epoch": best_ep, "best_val_macro_f1": round(best[0], 2),
            "best_val_acc": round(best[1], 2), "val_curve": hist}
    del net, opt, best_state, dl; gc.collect(); torch.cuda.empty_cache()
    return prob, info

for seed in SEEDS:
    key = f"fafnet/seed_{seed}"
    if f"{key}.json" in DONE:
        print(f"seed {seed}: already on HF, skipped"); continue
    t0 = time.time(); print(f"=== seed {seed} ===", flush=True)
    prob, info = train_fafnet(seed)
    r = score(prob, {**info, "minutes": round((time.time() - t0) / 60, 1)})
    np.savez_compressed(f"{WORK}/seed_{seed}.npz", prob=prob)
    with open(f"{WORK}/seed_{seed}.json", "w") as f: json.dump(r, f, indent=1)
    push(f"{WORK}/seed_{seed}.npz", f"{key}.npz"); push(f"{WORK}/seed_{seed}.json", f"{key}.json")
    print(f"*** seed {seed}: top-1 {r['top1_full']} | macro-F1 {r['macro_f1_full']} | best epoch {r['best_epoch']} "
          f"| {r['minutes']} min ***", flush=True)'''


EFFB3 = """\
import torchvision
EB_EPOCHS, EB_BS, EB_LR, EB_RES = 100, 96, 6e-4, 300
MEAN = torch.tensor(IMNET[0], device=dev).view(1, 3, 1, 1); STD = torch.tensor(IMNET[1], device=dev).view(1, 3, 1, 1)
tf_eb_train = T.Compose([T.Resize((EB_RES, EB_RES)), T.RandomResizedCrop(EB_RES, scale=(0.75, 1.0)),
                         T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2, 0.1), T.ToTensor()])
tf_eb_eval  = T.Compose([T.Resize((EB_RES, EB_RES)), T.ToTensor()])

def make_net():
    m = torchvision.models.efficientnet_b3(weights="IMAGENET1K_V1")
    m.classifier[1] = nn.Linear(1536, C); return m
_n = sum(p.numel() for p in make_net().parameters()) / 1e6
print(f"EfficientNet-B3 params: {_n:.3f} M (paper: 10.739 M)"); assert abs(_n - 10.739) < 0.01

def train_effb3(seed, micro):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    idx_tr, idx_va = train_test_split(np.arange(len(y_tr)), test_size=0.1, stratify=y_tr, random_state=seed)
    net = make_net().to(dev); accum = EB_BS // micro
    dl = torch.utils.data.DataLoader(ImgDS(TR_IMG, y_tr, idx_tr, tf_eb_train), batch_size=micro, shuffle=True,
                                     num_workers=NUM_WORKERS, drop_last=True, persistent_workers=True)
    ds_va = ImgDS(TR_IMG, y_tr, idx_va, tf_eb_eval)
    opt = torch.optim.Adam(net.parameters(), lr=EB_LR)
    scaler = torch.cuda.amp.GradScaler(enabled=(AMP_DTYPE == torch.float16))
    def fwd(x01):
        with AC(): return net((x01 - MEAN) / STD)
    best, best_ep, best_state, hist = (-1, -1), 0, None, []
    for ep in range(EB_EPOCHS):
        net.train(); t = time.time(); opt.zero_grad()
        for i, (x01, y) in enumerate(dl):
            x01, y = x01.to(dev), y.to(dev)
            with AC(): out = net((x01 - MEAN) / STD)
            scaler.scale(F.cross_entropy(out.float(), y) / accum).backward()
            if (i + 1) % accum == 0: scaler.step(opt); scaler.update(); opt.zero_grad()
        net.eval()
        pv = predict_probs(fwd, ds_va, tta=False).argmax(1); yv = y_tr[idx_va]
        vf1 = f1_score(yv, pv, average="macro") * 100; va = accuracy_score(yv, pv) * 100
        hist.append([round(vf1, 2), round(va, 2)])
        print(f"  effb3 seed {seed} epoch {ep + 1}/{EB_EPOCHS} val_macroF1 {vf1:.1f} val_acc {va:.1f}% "
              f"({time.time() - t:.0f}s)", flush=True)
        if (vf1, va) > best:
            best, best_ep = (vf1, va), ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state); net.eval()
    prob = predict_probs(fwd, ImgDS(TE_IMG, y_te, ALL_TE, tf_eb_eval), tta=False)
    info = {"model": "effb3_baseline", "seed": seed, "micro_batch": micro, "accum": accum, "best_epoch": best_ep,
            "best_val_macro_f1": round(best[0], 2), "best_val_acc": round(best[1], 2), "val_curve": hist}
    del net, opt, best_state, dl; gc.collect(); torch.cuda.empty_cache()
    return prob, info

for seed in SEEDS:
    key = f"effb3/seed_{seed}"
    if f"{key}.json" in DONE:
        print(f"seed {seed}: already on HF, skipped"); continue
    t0 = time.time(); print(f"=== seed {seed} ===", flush=True)
    try:
        prob, info = train_effb3(seed, 96)
    except torch.cuda.OutOfMemoryError:
        gc.collect(); torch.cuda.empty_cache()
        print("batch 96 does not fit on this GPU -> 2 x 48 with gradient accumulation", flush=True)
        prob, info = train_effb3(seed, 48)
    r = score(prob, {**info, "minutes": round((time.time() - t0) / 60, 1)})
    np.savez_compressed(f"{WORK}/seed_{seed}.npz", prob=prob)
    with open(f"{WORK}/seed_{seed}.json", "w") as f: json.dump(r, f, indent=1)
    push(f"{WORK}/seed_{seed}.npz", f"{key}.npz"); push(f"{WORK}/seed_{seed}.json", f"{key}.json")
    print(f"*** seed {seed}: top-1 {r['top1_full']} | macro-F1 {r['macro_f1_full']} | best epoch {r['best_epoch']} "
          f"| {r['minutes']} min ***", flush=True)
"""

EFFB3_SUMMARY = """\
import zipfile
r = json.load(open(hf_hub_download(OUT_REPO, "effb3/seed_42.json", token=HF_TOKEN)))
print(f"plain EfficientNet-B3, FAF-Net recipe, seed 42: top-1 {r['top1_full']} | macro-F1 {r['macro_f1_full']} "
      f"| best epoch {r['best_epoch']} | micro-batch {r['micro_batch']} x {r['accum']}")
print("paper's EfficientNet-B3 baseline (Table 2): 69.49 / macro-F1 68.18")
print("our FAF-Net re-run, seed 42: 69.07 / 69.00 (5-run mean 66.86 ± 3.58)")
with zipfile.ZipFile("/content/baseline_effb3_check.zip", "w") as z:
    z.write(f"{WORK}/seed_42.json" if os.path.exists(f"{WORK}/seed_42.json")
            else hf_hub_download(OUT_REPO, "effb3/seed_42.json", token=HF_TOKEN), "effb3_seed_42.json")
from google.colab import files
files.download("/content/baseline_effb3_check.zip")
print(f"total {(time.time() - T_START) / 60:.0f} min")"""


def summary(method: str) -> str:
    rows = ('[("ensemble", "ensemble")] + [(n, n) for n in ("swin", "vit", "effv2")]' if method == "ghrieb"
            else '[("fafnet", None)]')
    paper = ('"Ghrieb et al. 2026 (paper): 76.19 / macro-F1 75.03, one ensemble, 252-file test"' if method == "ghrieb"
             else '"Zhao & Sun FAF-Net 2026 (paper): 74.58 / macro-F1 72.91, one run, 236 test"')
    return f'''\
import pandas as pd, zipfile
from scipy.stats import binomtest
KEYS = ["top1_full", "top1_full_dedup", "macro_f1_full", "healthy_vs_diseased_full"]
def fname(prefix, s): return f"{{METHOD}}/seed_{{s}}" if prefix is None else f"{{METHOD}}/{{prefix}}_seed_{{s}}"
def get(path): return hf_hub_download(OUT_REPO, path, token=HF_TOKEN)
out = {{"method": METHOD, "seeds": SEEDS, "rows": {{}}}}
for label, prefix in {rows}:
    runs = [json.load(open(get(fname(prefix, s) + ".json"))) for s in SEEDS]
    df = pd.DataFrame([{{"seed": r["seed"], **{{k: r[k] for k in KEYS}}}} for r in runs])
    print(f"\\n--- {{label}} ---"); print(df.to_string(index=False))
    out["rows"][label] = {{"runs": runs, **{{k: {{"mean": round(float(df[k].mean()), 2), "std": round(float(df[k].std(ddof=1)), 2),
                                           "min": float(df[k].min()), "max": float(df[k].max())}} for k in KEYS}}}}
main = "ensemble" if METHOD == "ghrieb" else "fafnet"
m = out["rows"][main]
print(f"\\nRE-RUN, 5 seeds, official 236 test: top-1 {{m['top1_full']['mean']}} ± {{m['top1_full']['std']}} "
      f"(best single run {{m['top1_full']['max']}}) | macro-F1 {{m['macro_f1_full']['mean']}} ± {{m['macro_f1_full']['std']}}")
print({paper})
ours = json.load(open(hf_hub_download(OURS_REPO, "five_runs_224_summary.json", token=HF_TOKEN)))["summary"]
print(f"OURS (DINOv2-L 224 px, 5 seeds): top-1 {{ours['top1_full']['mean']}} ± {{ours['top1_full']['std']}} "
      f"(best single run {{ours['top1_full']['max']}}) | macro-F1 {{ours['macro_f1_full']['mean']}} ± {{ours['macro_f1_full']['std']}}")
out["ours"] = {{k: ours[k] for k in KEYS}}
# paired McNemar per seed (same seed, same 236 photos), where our per-seed test probabilities are on HF
out["mcnemar"] = {{}}
for s in SEEDS:
    try: po = np.load(hf_hub_download(OURS_REPO, f"probs_seed_{{s}}.npz", token=HF_TOKEN))["full"].argmax(1)
    except Exception as e: print(f"seed {{s}}: our probs not found ({{type(e).__name__}}), paired test skipped"); continue
    pb = np.load(get(fname("ensemble" if METHOD == "ghrieb" else None, s) + ".npz"))["prob"].argmax(1)
    a, b = int(((po == y_te) & (pb != y_te)).sum()), int(((po != y_te) & (pb == y_te)).sum())
    pv = binomtest(a, a + b, 0.5).pvalue if a + b else 1.0
    out["mcnemar"][s] = {{"only_ours_right": a, "only_baseline_right": b, "p": round(float(pv), 4)}}
    print(f"seed {{s}}: only ours right {{a}} | only baseline right {{b}} | McNemar p = {{pv:.4f}}")
with open(f"{{WORK}}/{{METHOD}}_5runs_summary.json", "w") as f: json.dump(out, f, indent=1)
push(f"{{WORK}}/{{METHOD}}_5runs_summary.json", f"{{METHOD}}/{{METHOD}}_5runs_summary.json")
with zipfile.ZipFile(f"/content/baseline_{{METHOD}}_5runs.zip", "w") as z:
    z.write(f"{{WORK}}/{{METHOD}}_5runs_summary.json", f"{{METHOD}}_5runs_summary.json")
from google.colab import files
files.download(f"/content/baseline_{{METHOD}}_5runs.zip")
print(f"total {{(time.time() - T_START) / 60:.0f}} min")'''


def cells(method: str) -> list[dict]:
    zipname = "baseline_effb3_check.zip" if method == "effb3" else f"baseline_{method}_5runs.zip"
    gpu = "T4 GPU (or better)" if method == "effb3" else "L4 GPU"
    return [
        md(HEADER[method] + f"""
**Runtime: {gpu}.** Run Cell 0 (paste a WRITE token), then Cells 1-7 in order. {RUNTIME[method]}
Keep the tab open. Each finished seed goes to the private repo `ankit-iiitdmj/iks-baselines-5runs` at once;
**if Colab disconnects**, reconnect and run all cells again: finished seeds are skipped. No existing model or
repo is changed. Cell 7 downloads `{zipname}`: put it in the repo root.
"""),
        md("## Cell 0: HF login (paste a WRITE token in the box, then run Cell 1)"),
        LOGIN,
        md("## Cell 1: environment + settings"),
        code(settings(method)),
        md("## Cell 2: official PlantDoc split (identical code to our model's notebook, checked against it)"),
        SPLIT,
        md("## Cell 3: common code (scoring identical to our model's notebook)"),
        code(COMMON),
        md("## Cell 4: near-duplicate list (identical to our model; used only for the 'without near-copies' score)"),
        NEARDUP,
        md("## Cell 5: load all images into RAM once (faster epochs; longest side capped at 1024 px)"),
        code(CACHE),
        md("## Cell 6: train + test each seed (the paper's recipe; one line per epoch)"),
        code({"ghrieb": GHRIEB, "fafnet": FAFNET, "effb3": EFFB3}[method]),
        md("## Cell 7: 5-run summary vs the paper and vs our model + download"),
        code(EFFB3_SUMMARY if method == "effb3" else summary(method)),
    ]


def main() -> None:
    for method, name in (("ghrieb", "baseline_ghrieb_5runs.ipynb"), ("fafnet", "baseline_fafnet_5runs.ipynb"),
                         ("effb3", "baseline_effb3_check.ipynb")):
        nb = {"cells": cells(method), "metadata": {"accelerator": "GPU",
                                                  "colab": {"gpuType": "T4" if method == "effb3" else "L4"},
                                                  "kernelspec": {"display_name": "Python 3", "name": "python3"}},
              "nbformat": 4, "nbformat_minor": 5}
        out = ROOT / "notebooks" / name
        out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
