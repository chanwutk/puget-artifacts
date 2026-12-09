#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run, validate, and atomically complete one M4.8 hard-dev-v2 slice."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

SCRIPT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = SCRIPT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harddev_artifact import (  # noqa: E402
    expected_result_files,
    MARKER_SCHEMA,
    publish_completion,
    validate_completion,
)
from stove.progress import report_safe  # noqa: E402

LOGGER: logging.Logger = logging.getLogger("m48.harddev_run_slice")
# The campaign accepts exactly the four native hard-dev-v2 roots.
DATASET_TASKS: dict[str, str] = {
    "videomme": "videomme",
    "longvideobench": "longvideobench_val_v",
    "hlvid": "hlvid",
    "mvbench": "mvbench",
}


def _flatten_outputs(output_dir: Path, expected: dict[str, Path]) -> None:
    """Move uniquely nested evaluator results into the flat slice root.

    Args:
        output_dir (Path): Root passed to lmms-eval.
        expected (dict[str, Path]): Leaf tasks to flat destinations.

    Returns:
        None.

    Raises:
        ValueError: A leaf output is absent or ambiguous.
    """
    for destination in expected.values():
        candidates: list[Path] = [
            path
            for path in output_dir.rglob(destination.name)
            if path != destination and path.is_file() and not path.is_symlink()
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"expected one evaluator result {destination.name}, "
                f"found {len(candidates)}"
            )
        os.replace(candidates[0], destination)


def run_slice(
    *,
    dataset: str,
    task: str,
    slice_id: int,
    num_slices: int,
    output_dir: Path,
    model_args: str,
    marker_contract: dict[str, object],
    model_name: str = "qwen35_multires_m331",
    marker_schema: str = MARKER_SCHEMA,
) -> None:
    """Run or authenticate-skip one exact M4.8 hard-dev slice.

    Args:
        dataset (str): Result namespace.
        task (str): Native root task or task group.
        slice_id (int): Zero-based frozen slice index.
        num_slices (int): Frozen slice count, exactly 16.
        output_dir (Path): Absolute flat result directory.
        model_args (str): Exact qwen35_multires_m331 deployment arguments.
        marker_contract (dict[str, object]): Source and checkpoint identity.
        model_name (str): Registered evaluator model name.
        marker_schema (str): Exact slice-marker schema.

    Returns:
        None.

    Raises:
        ValueError: Runtime inputs or produced results differ.
        subprocess.CalledProcessError: lmms-eval exits unsuccessfully.
    """
    if DATASET_TASKS.get(dataset) != task:
        raise ValueError("hard-dev dataset/task pair is unsupported")
    if num_slices != 16 or not 0 <= slice_id < num_slices:
        raise ValueError("M4.8 hard-dev requires one of 16 frozen slices")
    if not output_dir.is_absolute():
        raise ValueError("hard-dev output_dir must be absolute")
    expected_digest: object = marker_contract.get("model_args_sha256")
    observed_digest: str = hashlib.sha256(model_args.encode("utf-8")).hexdigest()
    if expected_digest != observed_digest:
        raise ValueError("model_args changed after graph generation")
    if (
        marker_contract.get("dataset") != dataset
        or marker_contract.get("task") != task
        or marker_contract.get("num_slices") != num_slices
    ):
        raise ValueError("marker contract differs from requested slice")
    output_dir.mkdir(parents=True, exist_ok=True)
    marker_path: Path = (
        output_dir / "_success" / f"slice_{slice_id}_of_{num_slices}.json"
    )
    if marker_path.exists() or marker_path.is_symlink():
        validate_completion(
            output_dir,
            contract=marker_contract,
            task=task,
            slice_id=slice_id,
            num_slices=num_slices,
            expected_model=model_name,
        )
        LOGGER.info("skip authenticated dataset=%s slice=%d", dataset, slice_id)
        report_safe(100.0, progress_total=(1, 1))
        return
    report_safe(0.0, progress_total=(0, 1))
    timings_dir: Path = output_dir / "timings"
    timings_dir.mkdir(exist_ok=True)
    environment: dict[str, str] = dict(os.environ)
    environment["STOVE_TIMINGS_LOG"] = str(
        timings_dir / f"slice_{slice_id}_of_{num_slices}.jsonl"
    )
    command: list[str] = [
        sys.executable,
        "-m",
        "eval",
        "--model",
        model_name,
        "--model_args",
        model_args,
        "--tasks",
        task,
        "--batch_size",
        "1",
        "--hard_dev",
        "v2-900",
        "--slice_id",
        str(slice_id),
        "--num_slices",
        str(num_slices),
        "--output_path",
        str(output_dir),
    ]
    subprocess.run(command, check=True, env=environment)
    expected: dict[str, Path] = expected_result_files(
        output_dir, task=task, slice_id=slice_id, num_slices=num_slices
    )
    _flatten_outputs(output_dir, expected)
    publish_completion(
        output_dir,
        contract=marker_contract,
        task=task,
        slice_id=slice_id,
        num_slices=num_slices,
        expected_model=model_name,
        marker_schema=marker_schema,
    )
    validate_completion(
        output_dir,
        contract=marker_contract,
        task=task,
        slice_id=slice_id,
        num_slices=num_slices,
        expected_model=model_name,
    )
    report_safe(100.0, progress_total=(1, 1))


def _parser() -> argparse.ArgumentParser:
    """Build the focused worker parser.

    Returns:
        argparse.ArgumentParser: Configured command-line parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--slice-id", type=int, required=True)
    parser.add_argument("--num-slices", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-args", required=True)
    parser.add_argument("--marker-contract", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse and execute one requested hard-dev slice.

    Args:
        argv (Sequence[str] | None): Optional explicit arguments.

    Returns:
        int: Zero after validated success or authenticated skip.

    Raises:
        ValueError: Marker-contract JSON is malformed.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args: argparse.Namespace = _parser().parse_args(argv)
    value: object = json.loads(str(args.marker_contract))
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("marker contract must be a JSON object")
    run_slice(
        dataset=str(args.dataset),
        task=str(args.task),
        slice_id=int(args.slice_id),
        num_slices=int(args.num_slices),
        output_dir=Path(args.output_dir),
        model_args=str(args.model_args),
        marker_contract=cast(dict[str, object], value),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
