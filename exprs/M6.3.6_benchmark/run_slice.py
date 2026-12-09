#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run idempotent M6.3 hard-dev slices sequentially through the M4.8 harness."""

from __future__ import annotations

import argparse
import json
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
from m636.deployment import MODEL_NAME, NUM_SLICES, SLICE_SCHEMA_VERSION  # noqa: E402
from m636.grouping import run_slice_group  # noqa: E402
from stove.logging import setup_logger  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    """Build the focused slice parser.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--slice-id", type=int, required=True)
    parser.add_argument("--num-slices", type=int, required=True)
    parser.add_argument(
        "--slices-per-job", type=int, choices=(1, 2, 4, 8, 16), default=1
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-args", required=True)
    parser.add_argument("--marker-contract", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Delegate one slice or an aligned group to the idempotent harness.

    Args:
        argv (Sequence[str] | None): Optional explicit arguments.

    Returns:
        int: Zero after execution or an authenticated skip.

    Raises:
        ValueError: Group bounds or marker JSON are invalid.
        subprocess.CalledProcessError: A grouped evaluator process fails.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    output_dir: Path = cast(Path, args.output_dir)
    group_size: int = int(args.slices_per_job)
    if int(args.num_slices) != NUM_SLICES or group_size < 1:
        raise ValueError("slice group must be an aligned subset of 16 frozen slices")
    marker_value: object = json.loads(str(args.marker_contract))
    if not isinstance(marker_value, dict) or any(
        not isinstance(key, str) for key in marker_value
    ):
        raise ValueError("marker contract must be a JSON object")
    if group_size > 1:
        # Omit the group flag so each child enters the original single-slice path.
        command: list[str] = [
            sys.executable,
            str(EXPERIMENT_DIR / "run_slice.py"),
            "--dataset",
            str(args.dataset),
            "--task",
            str(args.task),
            "--num-slices",
            str(args.num_slices),
            "--output-dir",
            str(output_dir),
            "--model-args",
            str(args.model_args),
            "--marker-contract",
            str(args.marker_contract),
        ]
        return run_slice_group(
            command,
            first_slice=int(args.slice_id),
            group_size=group_size,
            output_dir=output_dir,
        )
    # Configure the logger actually used by the shared harness. Append mode
    # preserves the earlier incarnation when a group is requeued.
    setup_logger(
        "m48.harddev_run_slice",
        output_dir / "logs" / f"slice_{int(args.slice_id):02d}_of_{NUM_SLICES}.log",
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
        marker_schema=SLICE_SCHEMA_VERSION,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
