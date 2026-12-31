"""Generate notebooks/app_full_check.ipynb: leaf + soil photo through the whole app path (EXPERIMENT_LOG §6ab)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "app_full_check.ipynb"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source.splitlines(True)}


CELLS = [
    md("""\
# Final app check: leaf + soil photo -> the whole screen

Runs `scripts/app_full_check.py`: the app's own loaders and the same steps as the app (guardrail,
leaf crop, disease model, confidence gate, book answer, disease heatmap, soil v4, soil note,
crop-soil suitability) on 3 leaf + soil pairs. No web UI, no training.

**Runtime: T4 GPU is enough.** Run Cells 1-3 in order (about 20-25 min, mostly model downloads).
Cell 3 downloads `app_full_check.zip`: put it in the repo root.
"""),
    md("## Cell 1: clone + dependencies"),
    code("""\
import os, shutil, subprocess, sys

REPO_PATH = "/content/iks-rag-thesis"
os.chdir("/content")
shutil.rmtree(REPO_PATH, ignore_errors=True)
env = os.environ.copy(); env["GIT_LFS_SKIP_SMUDGE"] = "1"
r = subprocess.run(["git", "clone", "--branch", "main", "https://github.com/ankit8453/iks-rag-thesis.git", REPO_PATH],
                   env=env, capture_output=True, text=True)
if r.returncode != 0:
    print(r.stdout); print(r.stderr); raise RuntimeError("git clone failed")
os.chdir(REPO_PATH); sys.path.insert(0, REPO_PATH)
DEPS = ["transformers>=4.44,<4.50", "accelerate>=0.34", "bitsandbytes>=0.44", "sentence-transformers>=3.0",
        "chromadb>=0.5", "rank_bm25>=0.2.2", "datasets>=2.20", "huggingface_hub>=0.24", "pyyaml>=6.0",
        "pydantic>=2.7", "timm", "ultralytics", "grad-cam", "streamlit",
        "rembg>=2.0", "onnxruntime>=1.18"]   # leaf guardrail, same as phase10_launch_ui
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *DEPS], capture_output=True, text=True)
if r.returncode != 0:
    print("\\n".join(r.stdout.splitlines()[-30:])); raise RuntimeError("pip install failed")
from huggingface_hub import login
login()
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
assert torch.cuda.is_available(), "Use a GPU runtime (T4 is enough)\""""),
    md("## Cell 2: run the check (progress is printed per pair)"),
    code("""\
import os
from huggingface_hub import HfApi, get_token
tok = get_token()
assert tok, "No HF token: re-run login() from Cell 1 and paste your token"
print("HF user:", HfApi().whoami(token=tok)["name"])   # fails here if the token is wrong
os.environ["HF_TOKEN"] = tok    # the script runs as a separate process; hand it the token (401 otherwise)
!python -u scripts/app_full_check.py"""),
    md("## Cell 3: download the results"),
    code("""\
import glob, zipfile
from google.colab import files
with zipfile.ZipFile("/content/app_full_check.zip", "w") as z:
    for f in glob.glob("results/app_full_check*"):
        z.write(f, os.path.basename(f))
files.download("/content/app_full_check.zip")"""),
]


def main() -> None:
    nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
