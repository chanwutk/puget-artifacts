# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Extract Video-MME zip files (videos + subtitles).

Run via SLURM or on the login node:

  python datasets/videomme/extract.py

The downloaded dataset contains 20 chunked video zips + 1 subtitle zip.
This script extracts them all into /path/to/datasets/videomme/:
  - data/        → 900 .mp4 video files
  - subtitle/    → 744 .srt subtitle files

Skips zips that have already been extracted (tracked via .extracted marker files).
Safe to re-run if interrupted.
"""

import glob
import os
import zipfile

DATA_DIR = "/path/to/datasets/videomme"

# Find all chunked video zips (videos_chunked_01.zip through videos_chunked_20.zip).
video_zips = sorted(glob.glob(os.path.join(DATA_DIR, "videos_chunked_*.zip")))
subtitle_zip = os.path.join(DATA_DIR, "subtitle.zip")

all_zips = video_zips
if os.path.exists(subtitle_zip):
    all_zips = all_zips + [subtitle_zip]

for zpath in all_zips:
    name = os.path.basename(zpath)
    # Use a .extracted marker file to track which zips have been extracted.
    # This avoids re-extracting on re-run (extraction is slow for ~95GB of video).
    marker = zpath + ".extracted"
    if os.path.exists(marker):
        print(f"Skipping {name} (already extracted)")
        continue

    print(f"Extracting {name}...")
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(DATA_DIR)

    open(marker, "w").close()
    print(f"  Done: {name}")

print("All extractions complete.")
