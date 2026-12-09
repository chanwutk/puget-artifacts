#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run M4.9 hard-dev slices sequentially through the shared M4.8 harness."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
M48_ROOT: Path = REPO_ROOT / "exprs/M4.8_best_ap_hard_dev"
for module_root in (REPO_ROOT, EXPERIMENT_DIR, M48_ROOT):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from harddev_run_slice import run_slice  # noqa: E402
from m496.deployment import MODEL_NAME, NUM_SLICES, SLICE_SCHEMA  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report_safe  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    """Build the slice parser.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--slice-id", type=int, required=True)
    parser.add_argument("--num-slices", type=int, required=True)
    parser.add_argument("--slices-per-job", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-args", required=True)
    parser.add_argument("--marker-contract", required=True)
    return parser


def _run_group(args: argparse.Namespace) -> int:
    """Run separate evaluator processes, retaining per-slice resume guards.

    Args:
        args (argparse.Namespace): Validated contiguous group arguments.

    Returns:
        int: Zero after every slice executes or authenticates its skip.

    Raises:
        subprocess.CalledProcessError: A slice fails; later slices are not run.
    """
    output_dir: Path = cast(Path, args.output_dir)
    first_slice: int = int(args.slice_id)
    group_size: int = int(args.slices_per_job)
    logger: logging.Logger = setup_logger(
        "m496.slice_group",
        output_dir
        / "logs"
        / f"group_{first_slice:02d}_{first_slice + group_size - 1:02d}.log",
        mode="a",
    )
    environment: dict[str, str] = dict(os.environ)
    parent_suffix: str = environment.get("STOVE_PROGRESS_SUFFIX", "")
    report_safe(0.0, progress_total=(0, group_size))
    # Note: reload per slice to reuse the exact worker; share a model only
    # if measured loading overhead warrants changing the evaluator lifecycle.
    for slice_id in range(first_slice, first_slice + group_size):
        command: list[str] = [
            sys.executable,
            str(EXPERIMENT_DIR / "run_slice.py"),
            "--dataset",
            str(args.dataset),
            "--task",
            str(args.task),
            "--slice-id",
            str(slice_id),
            "--num-slices",
            str(args.num_slices),
            "--output-dir",
            str(output_dir),
            "--model-args",
            str(args.model_args),
            "--marker-contract",
            str(args.marker_contract),
        ]
        # Child telemetry must not reset the parent group's progress to zero.
        environment["STOVE_PROGRESS_SUFFIX"] = (
            f"{parent_suffix}.{slice_id}" if parent_suffix else str(slice_id)
        )
        logger.info("start logical slice %d of %d", slice_id, NUM_SLICES)
        subprocess.run(command, check=True, env=environment)
        completed: int = slice_id - first_slice + 1
        report_safe(
            100.0 * completed / group_size, progress_total=(completed, group_size)
        )
        logger.info("completed %d/%d logical slices", completed, group_size)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Delegate one slice or an aligned group to the idempotent harness.

    Args:
        argv (Sequence[str] | None): Optional explicit arguments.

    Returns:
        int: Zero after execution or authenticated skips.

    Raises:
        ValueError: Group bounds or marker-contract JSON are invalid.
        subprocess.CalledProcessError: An evaluator process fails.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    output_dir: Path = cast(Path, args.output_dir)
    first_slice: int = int(args.slice_id)
    num_slices: int = int(args.num_slices)
    group_size: int = int(args.slices_per_job)
    if (
        num_slices != NUM_SLICES
        or group_size < 1
        or num_slices % group_size != 0
        or first_slice < 0
        or first_slice % group_size != 0
        or first_slice + group_size > num_slices
    ):
        raise ValueError("slice group must be an aligned subset of 16 frozen slices")
    marker_value: object = json.loads(str(args.marker_contract))
    if not isinstance(marker_value, dict) or any(
        not isinstance(key, str) for key in marker_value
    ):
        raise ValueError("marker contract must be a JSON object")
    if group_size > 1:
        return _run_group(args)
    # Configure the exact logger used by the shared M4.8 harness. Append mode
    # preserves the earlier incarnation when SLURM requeues a slice.
    setup_logger(
        "m48.harddev_run_slice",
        output_dir
        / "logs"
        / f"slice_{int(args.slice_id):02d}_of_{int(args.num_slices)}.log",
        mode="a",
    )
    run_slice(
        dataset=str(args.dataset),
        task=str(args.task),
        slice_id=int(args.slice_id),
        num_slices=int(args.num_slices),
        output_dir=output_dir,
        model_args=str(args.model_args),
        marker_contract=cast(dict[str, object], marker_value),
        model_name=MODEL_NAME,
        marker_schema=SLICE_SCHEMA,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
