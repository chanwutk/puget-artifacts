# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Download pinned MVBench annotations and, with --full, all 20 video subsets.

Accept the terms at https://huggingface.co/datasets/OpenGVLab/MVBench and
log in with ``hf auth login`` before downloading.

Usage:
    python datasets/mvbench/download.py         # Annotations only (default).
    python datasets/mvbench/download.py --full  # All videos, including NTU RGB+D.

Run on a compute node with the ``stove`` environment. Downloads go to
``$STOVE_DATASETS/mvbench/``; NTU videos land in ``video/nturgbd/`` alongside
the other subsets. ``python -m eval --tasks mvbench`` includes all 20 subsets,
including the 200 fine-grained-pose questions using these NTU videos.

The original dataset revision is unchanged. Its missing NTU archive is fetched
from the newer pinned revision supplied for this subset. HuggingFace resumes
downloads, and extraction markers make successful extractions cheap to repeat.
"""

from __future__ import annotations

import argparse
import logging
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

# Direct script execution must resolve the shared repository helpers.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from stove.logging import setup_logger
from stove.paths import datasets_root, logs_dir
from stove.progress import report

# Keep the annotations and existing video archives at their original revision.
REPO_ID: str = "OpenGVLab/MVBench"
REVISION: str = "230a2d4fac8900333c61754641c7a13e069ac9c6"
# This revision adds the public archive used by fine_grained_pose.
NTU_REVISION: str = "f6b751d0a8af80ea42331abacde0a481813eb5f1"
NTU_ARCHIVE: str = "video/nturgbd.zip"


def main(argv: Sequence[str] | None = None) -> int:
    """Download the requested dataset files and extract videos after --full.

    Args:
        argv (Sequence[str] | None): Explicit CLI arguments or process argv.

    Returns:
        int: Zero after every requested download and extraction completes.

    Raises:
        RuntimeError: Required dataset or artifact environment variables are unset.
        OSError: Download or destination files are inaccessible.
        zipfile.BadZipFile: A video archive is corrupt; no extraction marker is written.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="Download all videos, including NTU RGB+D."
    )
    args: argparse.Namespace = parser.parse_args(argv)
    local_dir: Path = datasets_root() / "mvbench"
    local_dir.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = setup_logger(
        "mvbench.download", logs_dir("mvbench") / "download.log", mode="a"
    )
    # `hf auth login` historically saved our token here even when HF_HOME points
    # at the compute-node cache. None lets HF use its normal token lookup.
    token_path: Path = Path.home() / ".cache/huggingface/token"
    token: str | None = token_path.read_text().strip() if token_path.exists() else None
    report(0.0)
    logger.info("Downloading %s revision=%s full=%s", REPO_ID, REVISION, args.full)
    # HF handles cached files, parallel downloads and interrupted transfers.
    # https://huggingface.co/docs/huggingface_hub/guides/download
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=local_dir,
        revision=REVISION,
        token=token,
        allow_patterns=None if args.full else ["json/*", "README.md", ".gitattributes"],
    )
    if args.full:
        # Download only this new archive; do not change the original snapshot.
        hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=NTU_ARCHIVE,
            revision=NTU_REVISION,
            local_dir=local_dir,
            token=token,
        )
        video_dir: Path = local_dir / "video"
        archives: list[Path] = sorted(video_dir.glob("*.zip"))
        report(50.0)
        for index, archive in enumerate(archives):
            marker: Path = archive.with_name(archive.name + ".extracted")
            if not marker.exists():
                logger.info("Extracting %s", archive.name)
                with zipfile.ZipFile(archive) as videos:
                    videos.extractall(video_dir)
                marker.touch()
            report(50.0 + 50.0 * (index + 1) / len(archives))
    report(100.0)
    logger.info("Download complete: %s", local_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
