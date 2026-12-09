# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Group the sixteen hard-dev slices sequentially on one GPU."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

from stove.logging import setup_logger
from stove.progress import report_safe

from .deployment import NUM_SLICES

# Match M4.9.6's measured one-GPU grouping and backfill walltime policy.
ARRAY_SIZING: dict[str, tuple[int, str]] = {
    "mvbench": (16, "00:45:00"),
    "videomme": (8, "00:55:00"),
    "longvideobench": (4, "00:40:00"),
    "hlvid": (2, "00:45:00"),
}


# At least 130% of (4 x per-slice p95), rounded up to a five-minute grid, for
# the uniform four-task hard-dev split. Basis: sacct over the M6.3.6 ws16 top-k
# campaign at k=0.2/0.3 with coarse_m=2, on the same gpu:1 / 16 CPU / 128 G
# shape (n=128 slices per dataset per k):
#   dataset         p95/slice   4 x p95   130%     tabled
#   mvbench            3:07      12:28    16:12 -> 00:20:00
#   videomme           6:41      26:44    34:45 -> 00:40:00
#   longvideobench     7:43      30:52    40:08 -> 00:45:00
#   hlvid             15:11      60:44    78:58 -> 01:30:00
# run_slice_group re-execs a fresh worker per slice, so a group is 4x a slice
# with no model-load amortisation (confirmed by real group-of-4 longvideobench
# jobs at 28-29 min). The tabled values sit ABOVE the 130% column on purpose:
# every measurement here is the M4.1-sourced M6.3 pruner, while the M6.4 V3
# checkpoint adds a wider m49 text tower and two trainable vision blocks that
# no prior run measured. Do not "correct" the table down to the 130% column.
GROUP4_WALLTIME: dict[str, str] = {
    "mvbench": "00:20:00",
    "videomme": "00:40:00",
    "longvideobench": "00:45:00",
    "hlvid": "01:30:00",
}


def array_sizing(
    dataset: str,
    keep_ratio: float | None = None,
    *,
    group_size: int | None = None,
) -> tuple[int, str]:
    """Return the sequential group size and walltime for one matrix cell.

    Args:
        dataset (str): One of the four native hard-dev datasets.
        keep_ratio (float | None): Fixed-k ratio, or None for adaptive inference.
        group_size (int | None): Uniform override pinning every dataset to the
            same number of array tasks; None keeps the measured per-dataset
            M4.9.6 policy. Only 4 (the M6.4 four-task split) has measured
            walltimes.

    Returns:
        tuple[int, str]: Logical slices per one-GPU task and its walltime.

    Raises:
        ValueError: The dataset is unsupported, or the override is not 4.
    """
    if group_size is not None:
        if group_size != 4:
            raise ValueError(f"unsupported uniform group size: {group_size}")
        try:
            return 4, GROUP4_WALLTIME[dataset]
        except KeyError as error:
            raise ValueError(f"unsupported hard-dev dataset: {dataset}") from error
    if dataset == "hlvid" and keep_ratio in (0.1, 0.2):
        return 4, "01:00:00"
    try:
        return ARRAY_SIZING[dataset]
    except KeyError as error:
        raise ValueError(f"unsupported hard-dev dataset: {dataset}") from error


def run_slice_group(
    command: list[str], *, first_slice: int, group_size: int, output_dir: Path
) -> int:
    """Run an aligned group through the existing idempotent slice worker.

    Args:
        command (list[str]): Single-worker command without --slice-id or
            --slices-per-job; the slice index is appended for each invocation.
        first_slice (int): First of the sixteen frozen logical slice indices.
        group_size (int): Contiguous logical slices in this one-GPU allocation.
        output_dir (Path): Absolute result root containing append-only logs.

    Returns:
        int: Zero after every worker executes or authenticates its skip.

    Raises:
        ValueError: The group is unaligned, out of bounds, or the root is relative.
        subprocess.CalledProcessError: A worker fails; later slices are not run.
    """
    if (
        group_size < 1
        or NUM_SLICES % group_size != 0
        or first_slice < 0
        or first_slice % group_size != 0
        or first_slice + group_size > NUM_SLICES
    ):
        raise ValueError("slice group must be an aligned subset of 16 frozen slices")
    if not output_dir.is_absolute():
        raise ValueError("slice group output_dir must be absolute")
    logger: logging.Logger = setup_logger(
        "m636.slice_group",
        output_dir
        / "logs"
        / f"group_{first_slice:02d}_{first_slice + group_size - 1:02d}.log",
        mode="a",
    )
    environment: dict[str, str] = dict(os.environ)
    parent_suffix: str = environment.get("STOVE_PROGRESS_SUFFIX", "")
    report_safe(0.0, progress_total=(0, group_size))
    # Note: reload per slice to preserve the worker's authenticated skip;
    # share a model only if measured loading overhead warrants lifecycle changes.
    for slice_id in range(first_slice, first_slice + group_size):
        environment["STOVE_PROGRESS_SUFFIX"] = (
            f"{parent_suffix}.{slice_id}" if parent_suffix else str(slice_id)
        )
        logger.info("start logical slice %d of %d", slice_id, NUM_SLICES)
        subprocess.run(
            [*command, "--slice-id", str(slice_id)], check=True, env=environment
        )
        completed: int = slice_id - first_slice + 1
        report_safe(
            100.0 * completed / group_size, progress_total=(completed, group_size)
        )
        logger.info("completed %d/%d logical slices", completed, group_size)
    return 0
