#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Create M7.2.2 artifact roots inside a tiny CPU SLURM job.

Login hosts may be able to read the shared artifact mount but not create
directories there.  The launcher therefore gates all useful work on this deliberately
small, idempotent compute-side bootstrap.  Keeping the operation in a normal
Python entrypoint also gives it the same progress and logging contracts as the
GPU and pair-materialization jobs that follow it.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stove.progress import report  # noqa: E402

LOGGER: logging.Logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    """Build the strict artifact-bootstrap argument parser.

    Returns:
        argparse.ArgumentParser: Parser requiring one or more absolute roots.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory",
        action="append",
        required=True,
        type=Path,
        dest="directories",
        help="absolute external artifact directory; repeat for every root",
    )
    return parser


def normalize_directories(directories: Sequence[Path]) -> tuple[Path, ...]:
    """Validate and deterministically deduplicate requested directories.

    Refusing relative paths and filesystem roots keeps a malformed launcher
    argument from creating data in an allocation-dependent working directory
    or targeting an excessively broad location.

    Args:
        directories (Sequence[Path]): Candidate external directories.

    Returns:
        tuple[Path, ...]: Sorted, absolute, deduplicated directories.

    Raises:
        ValueError: No directory is supplied, a path is relative or a root, or
            an existing destination is not a real directory.
    """
    if not directories:
        raise ValueError("at least one artifact directory is required")
    resolved: list[Path] = []
    for directory in directories:
        if not directory.is_absolute():
            raise ValueError(f"artifact directory must be absolute: {directory}")
        if directory.is_symlink():
            raise ValueError(f"artifact directory cannot be a symlink: {directory}")
        candidate: Path = directory.resolve(strict=False)
        if candidate == Path(candidate.anchor):
            raise ValueError(
                f"artifact directory cannot be a filesystem root: {candidate}"
            )
        if candidate.exists() and not candidate.is_dir():
            raise ValueError(f"artifact directory is not a directory: {candidate}")
        resolved.append(candidate)
    return tuple(sorted(set(resolved)))


def create_artifact_directories(directories: Sequence[Path]) -> tuple[Path, ...]:
    """Create all validated directories and report exact job progress.

    Args:
        directories (Sequence[Path]): Absolute external directories to create.

    Returns:
        tuple[Path, ...]: The normalized directories that now exist.

    Raises:
        OSError: A directory cannot be created.
        RuntimeError: Progress telemetry cannot be written.
        ValueError: A requested path violates the bootstrap contract.
    """
    normalized: tuple[Path, ...] = normalize_directories(directories)
    total: int = len(normalized)
    report(0.0, progress_total=(0, total))
    for index, directory in enumerate(normalized, start=1):
        directory.mkdir(parents=True, exist_ok=True)
        if not directory.is_dir() or directory.is_symlink():
            raise OSError(f"artifact directory was not published safely: {directory}")
        LOGGER.info("artifact directory ready: %s", directory)
        report(100.0 * index / total, progress_total=(index, total))
    return normalized


def main(argv: Sequence[str] | None = None) -> int:
    """Create the requested roots for a dependent SLURM graph.

    Args:
        argv (Sequence[str] | None): Explicit arguments for tests, or ``None``
            to parse the process command line.

    Returns:
        int: Zero after every root is ready.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    directories: list[Path] = list(args.directories)
    created: tuple[Path, ...] = create_artifact_directories(directories)
    LOGGER.info("prepared %d external artifact directories", len(created))
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    raise SystemExit(main())
