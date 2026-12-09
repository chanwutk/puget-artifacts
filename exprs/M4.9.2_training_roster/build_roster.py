#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build the immutable M4.9.2 corpus-v5 native two-view roster."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
for import_root in (REPO_ROOT, EXPERIMENT_DIR):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m492 import build_roster, TrainingRoster  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.paths import logs_dir  # noqa: E402
from stove.progress import job_ref, report  # noqa: E402

EXPERIMENT: str = "M4.9.2_training_roster"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse roster publication arguments.

    Args:
        argv (Sequence[str] | None): Optional explicit argument vector.

    Returns:
        argparse.Namespace: Parsed paths.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Publish or authenticate the requested roster.

    Args:
        argv (Sequence[str] | None): Optional explicit argument vector.

    Returns:
        int: Zero after success.
    """
    args: argparse.Namespace = _parse_args(argv)
    ref: str = job_ref()
    logger: logging.Logger = setup_logger(
        f"m492.build.{ref}", logs_dir(EXPERIMENT) / f"build_{ref}.log", mode="a"
    )
    report(0.0, progress_total=(0, 1))
    logger.info(
        "building roster corpus_root=%s output_root=%s",
        args.corpus_root,
        args.output_root,
    )
    roster: TrainingRoster = build_roster(args.corpus_root, args.output_root)
    logger.info("roster complete sha256=%s", roster.semantic_sha256)
    report(100.0, progress_total=(1, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
