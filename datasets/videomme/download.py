# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Download the full Video-MME dataset from HuggingFace.

Run on a machine that can reach huggingface.co, for example a SLURM compute
node:

  srun --partition=h200 --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=4:00:00 \
    bash -lc 'conda activate stove && git lfs install && python datasets/videomme/download.py'

Downloads to: /path/to/datasets/videomme/
Resumable — safe to re-run if interrupted (snapshot_download skips already-downloaded files).

Dataset page: https://huggingface.co/datasets/lmms-lab/Video-MME
"""

import os

# snapshot_download downloads an entire HuggingFace repo (all files including
# git-lfs large files) into a local directory. It handles resuming, parallel
# downloads, and caching automatically.
# https://huggingface.co/docs/huggingface_hub/main/en/guides/download#download-an-entire-repository
from huggingface_hub import snapshot_download

REPO_ID = "lmms-lab/Video-MME"
LOCAL_DIR = "/path/to/datasets/videomme"
# Pin to a specific commit for reproducibility. This hash was captured from the
# download metadata of our initial download.
REVISION = "ead1408f75b618502df9a1d8e0950166bf0a2a0b"

os.makedirs(LOCAL_DIR, exist_ok=True)

print(f"Downloading {REPO_ID} to {LOCAL_DIR}")
print("This may take a while depending on dataset size...")

path = snapshot_download(
    repo_id=REPO_ID,
    repo_type="dataset",  # "dataset" for datasets/ repos, "model" for models/
    local_dir=LOCAL_DIR,  # download directly here (not into the HF cache)
    revision=REVISION,  # pin to exact commit for reproducibility
)

print(f"Download complete: {path}")
