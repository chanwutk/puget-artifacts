"""Download the LongVideoBench dataset from HuggingFace.

This is a GATED repo — you must first:
1. Accept terms at https://huggingface.co/datasets/longvideobench/LongVideoBench
2. Log in: huggingface-cli login

Run from the HPC login pod; ``srun`` gets a compute node because the login-node
proxy blocks HuggingFace:

  srun --partition=h200 --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=4:00:00 \
    bash -lc 'conda activate stove && python datasets/longvideobench/download.py'

Downloads to: /datasets/chanwutk/longvideobench/
Resumable — safe to re-run if interrupted.

Dataset page: https://huggingface.co/datasets/longvideobench/LongVideoBench
Paper: https://arxiv.org/abs/2407.15754
"""

import os
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "longvideobench/LongVideoBench"
LOCAL_DIR = "/datasets/chanwutk/longvideobench"
# Pin to exact commit for reproducibility.
REVISION = "60d1c89c1919a198b73be39c2babb213b29d6a5c"

# HF_HOME on compute nodes points to /checkpoints/.../hf_cache (Lustre), but the
# token from `hf auth login` is saved to ~/.cache/huggingface/token (FSx home).
# Read the token explicitly so it works regardless of HF_HOME setting.
TOKEN_PATH = Path.home() / ".cache" / "huggingface" / "token"
token = TOKEN_PATH.read_text().strip() if TOKEN_PATH.exists() else None

os.makedirs(LOCAL_DIR, exist_ok=True)

print(f"Downloading {REPO_ID} (revision {REVISION[:12]}...) to {LOCAL_DIR}")
print("This dataset is gated — make sure you've accepted terms and logged in.")
print("This may take a while (videos are ~100GB+ in split tar parts)...")

path = snapshot_download(
    repo_id=REPO_ID,
    repo_type="dataset",
    local_dir=LOCAL_DIR,
    revision=REVISION,
    token=token,
)

print(f"Download complete: {path}")
print(
    "Next step: run datasets/longvideobench/extract.py to extract videos from tar"
    " parts."
)
