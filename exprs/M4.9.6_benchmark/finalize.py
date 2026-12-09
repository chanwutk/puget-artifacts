#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticate every M4.9.6 slice and publish aggregate completion."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
M48_ROOT: Path = REPO_ROOT / "exprs" / "M4.8_best_ap_hard_dev"
M491_ROOT: Path = REPO_ROOT / "exprs" / "M4.9.1_model_designs"
for module_root in (REPO_ROOT, EXPERIMENT_DIR, M48_ROOT, M491_ROOT):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from harddev_artifact import file_sha256, validate_completion  # noqa: E402
from m491.artifact import json_sha256, publish_json  # noqa: E402
from m496 import (  # noqa: E402
    DATASETS,
    NUM_SLICES,
    operating_points,
    SelectedModel,
    slice_contract,
)
from m496.completion import COMPLETION_SCHEMA, load_completion  # noqa: E402
from m496.plan import BenchmarkPlan, load_plan  # noqa: E402
from stove.progress import report_safe  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    """Build the finalizer parser.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Authenticate every planned slice and publish immutable completion.

    Args:
        argv (Sequence[str] | None): Optional explicit arguments.

    Returns:
        int: Zero after authenticated completion.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    plan: BenchmarkPlan = load_plan(args.plan, args.plan_sha256)
    completion_path: Path = plan.output_root / "completion.json"
    if completion_path.is_file() and not completion_path.is_symlink():
        # Authenticate the aggregate before revalidating every bound result below.
        load_completion(completion_path, plan=plan)
    marker_inventory: dict[str, str] = {}
    completed: int = 0
    total: int = (
        len(plan.selections) * len(operating_points()) * len(DATASETS) * NUM_SLICES
    )
    for binding in plan.selections:
        selected: SelectedModel = binding.selected_model()
        for point in operating_points():
            for spec in DATASETS:
                contract: dict[str, object] = slice_contract(
                    selected,
                    spec,
                    point,
                    benchmark_plan_sha256=plan.sha256,
                    benchmark_source_sha256=plan.source_manifest_sha256,
                )
                output_dir: Path = (
                    plan.output_root / binding.design_name / point.tag / spec.dataset
                )
                for slice_id in range(NUM_SLICES):
                    validate_completion(
                        output_dir,
                        contract=contract,
                        task=spec.task,
                        slice_id=slice_id,
                        num_slices=NUM_SLICES,
                        expected_model="qwen35_multires_m49",
                    )
                    marker: Path = (
                        output_dir
                        / "_success"
                        / f"slice_{slice_id}_of_{NUM_SLICES}.json"
                    )
                    relative: str = marker.relative_to(plan.output_root).as_posix()
                    marker_inventory[relative] = file_sha256(marker)
                    completed += 1
                    report_safe(
                        100.0 * completed / total,
                        progress_total=(completed, total),
                    )
    payload: dict[str, object] = {
        "schema_version": COMPLETION_SCHEMA,
        "benchmark_plan_sha256": plan.sha256,
        "source_manifest_sha256": plan.source_manifest_sha256,
        "hard_dev_manifest_sha256": plan.hard_dev_manifest_sha256,
        "slice_count": completed,
        "selection_sha256s": {
            binding.design_name: binding.selection_sha256 for binding in plan.selections
        },
        "marker_inventory_sha256": json_sha256(marker_inventory),
    }
    publish_json(completion_path, payload)
    load_completion(completion_path, plan=plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
