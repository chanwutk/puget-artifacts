#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Generate or finalize Qwen-verified M6.5 masks using cached teacher prefixes."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "M6.5"))
import _bootstrap  # noqa: E402,F401 -- shared experiment bootstrap.
import torch
from m6331 import PlanRow
from m634.features import FrozenFeatureStore
from m634.spatial_only import SpatialOnlyPruner
from m65.artifact import finalize, load_feature_store, load_plan, load_result, SweepPlan
from m65.training import load_spatial_teacher
from m65.worker import execute_worker, legacy_runtime_module
from stove.logging import setup_logger
from stove.paths import logs_dir
from stove.progress import job_ref, report
from stove.slurm import verify_source_snapshot


def main(argv: Sequence[str] | None = None) -> int:
    """Run one independent worker or publish thin completion metadata.

    Args:
        argv (Sequence[str] | None): Explicit arguments, otherwise process argv.

    Returns:
        int: Zero after completed or matching previously published work.

    Raises:
        RuntimeError: Authentication fails or worker staging/CUDA is unavailable.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("worker", "finalize"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--part-id", type=int)
    parser.add_argument("--staging-root", type=Path)
    parser.add_argument("--log-file", type=Path)
    args: argparse.Namespace = parser.parse_args(argv)
    log_file: Path = args.log_file or logs_dir("M6.5.3_verified_masks") / (
        f"{args.command}_{job_ref()}.log"
    )
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = setup_logger("m65_masks", log_file, mode="a")
    plan: SweepPlan = load_plan(args.root, expected_manifest_sha256=args.plan_sha256)
    verify_source_snapshot(
        Path(__file__).resolve().parents[2],
        expected_manifest_sha256=cast(str, plan.payload["source_manifest_sha256"]),
        verify_contents=False,
    )
    if args.command == "finalize":
        report(0.0)
        destination: Path = finalize(plan)
        logger.info("completion=%s", destination)
        report(100.0)
        return 0
    if args.part_id is None or not 0 <= args.part_id < plan.worker_count:
        parser.error("worker requires --part-id within the plan worker count")
    rows: tuple[PlanRow, ...] = plan.worker_rows(args.part_id)
    if all(load_result(plan, row) is not None for row in rows):
        report(100.0, progress_total=(len(rows), len(rows)))
        return 0
    staging_value: str | None = os.environ.get("SLURM_TMPDIR")
    staging_root: Path = args.staging_root or Path(staging_value or "")
    if not staging_root.is_absolute() or staging_root.is_symlink():
        raise RuntimeError("worker needs an absolute --staging-root or SLURM_TMPDIR")
    device: torch.device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    checkpoint: dict[str, object] = cast(dict[str, object], plan.payload["checkpoint"])
    source: dict[str, object] = cast(dict[str, object], plan.payload["source_export"])

    def get_teacher() -> (
        tuple[SpatialOnlyPruner, FrozenFeatureStore, FrozenFeatureStore]
    ):
        """Load teacher and prefix caches only when no saved logits are available.

        Returns:
            tuple[SpatialOnlyPruner, FrozenFeatureStore, FrozenFeatureStore]:
                Eval-mode teacher and original authenticated prefix caches.
        """
        model: SpatialOnlyPruner = load_spatial_teacher(
            Path(cast(str, checkpoint["path"])),
            expected_run_plan_sha256=cast(str, checkpoint["run_plan_sha256"]),
            expected_model_sha256=cast(str, checkpoint["model_sha256"]),
            m41_export_dir=Path(cast(str, source["path"])),
            expected_contract_sha256=cast(str, source["contract_sha256"]),
            device=device,
        )
        model.eval()
        return (
            model,
            load_feature_store(plan.payload, "vision"),
            load_feature_store(plan.payload, "text"),
        )

    def get_runtime() -> Any:
        """Load the dynamic Qwen runtime only for an untested exact mask.

        Returns:
            Any: Neighboring standalone Qwen runtime, with no teacher attached.
        """
        return legacy_runtime_module().load_runtime(device)

    execute_worker(
        plan,
        part_id=args.part_id,
        device=device,
        staging_root=staging_root,
        logger=logger,
        get_runtime=get_runtime,
        get_teacher=get_teacher,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
