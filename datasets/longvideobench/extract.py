# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Extract LongVideoBench videos from split tar parts.

The dataset ships videos as split tar archives (videos.tar.part.aa through .aw).
This script concatenates them and extracts to a videos/ directory.

Run after ``download.py`` completes:

  srun --partition=h200 --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=2:00:00 \
    bash -lc 'conda activate stove && python datasets/longvideobench/extract.py'

Also extracts subtitles.tar if present.
"""

from __future__ import annotations

import os
import subprocess

DATA_DIR: str = "/path/to/datasets/longvideobench"

# --- Extract videos from split tar parts ---
# The videos are stored as videos.tar.part.{aa..aw} (23 parts).
# Must cat all parts together and pipe to tar.
marker: str = os.path.join(DATA_DIR, ".videos_extracted")
if os.path.exists(marker):
    print("Videos already extracted (marker file exists). Skipping.")
else:
    parts: list[str] = sorted(
        name for name in os.listdir(DATA_DIR) if name.startswith("videos.tar.part.")
    )
    if not parts:
        print("ERROR: No videos.tar.part.* files found. Run download.py first.")
        exit(1)

    print(f"Found {len(parts)} tar parts. Extracting videos...")
    # cat videos.tar.part.* | tar xf - -C DATA_DIR
    cat_cmd: list[str] = ["cat"] + [os.path.join(DATA_DIR, part) for part in parts]
    tar_cmd: list[str] = ["tar", "xf", "-", "-C", DATA_DIR]

    cat_proc: subprocess.Popen[bytes] = subprocess.Popen(
        cat_cmd,
        stdout=subprocess.PIPE,
    )
    if cat_proc.stdout is None:
        raise RuntimeError("cat subprocess did not expose stdout")
    tar_proc: subprocess.Popen[bytes] = subprocess.Popen(
        tar_cmd,
        stdin=cat_proc.stdout,
    )
    cat_proc.stdout.close()
    tar_proc.communicate()

    cat_proc.wait()
    if cat_proc.returncode != 0:
        print(f"ERROR: cat failed with code {cat_proc.returncode}")
        exit(1)
    if tar_proc.returncode != 0:
        print(f"ERROR: tar extraction failed with code {tar_proc.returncode}")
        exit(1)

    open(marker, "w").close()
    print("Videos extracted successfully.")

# --- Extract subtitles ---
subtitle_tar: str = os.path.join(DATA_DIR, "subtitles.tar")
subtitle_marker: str = os.path.join(DATA_DIR, ".subtitles_extracted")
if os.path.exists(subtitle_marker):
    print("Subtitles already extracted. Skipping.")
elif os.path.exists(subtitle_tar):
    print("Extracting subtitles...")
    subprocess.run(["tar", "xf", subtitle_tar, "-C", DATA_DIR], check=True)
    open(subtitle_marker, "w").close()
    print("Subtitles extracted.")
else:
    print("No subtitles.tar found. Skipping.")

print("Done.")
