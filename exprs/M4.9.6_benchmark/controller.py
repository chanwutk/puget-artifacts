#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Launch one authenticated M4.9 stage/model benchmark and exit."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

# Resolve imports from the source snapshot, never the mutable submission checkout.
EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
for module_root in (
    REPO_ROOT,
    EXPERIMENT_DIR,
    REPO_ROOT / "exprs/M4.9.1_model_designs",
    REPO_ROOT / "exprs/M4.9.4_pretraining",
    REPO_ROOT / "exprs/M4.9.5_validation",
    REPO_ROOT / "exprs/M4.1_pruner_pretrain",
):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from m494 import load_training_plan, TrainingPlan  # noqa: E402
from m496 import load_selected_model, SelectedModel  # noqa: E402
from m496.completion import load_completion  # noqa: E402
from m496.graph import submit_graph  # noqa: E402
from m496.plan import BenchmarkPlan, publish_plan  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report  # noqa: E402
from stove.slurm import (  # noqa: E402
    SourceSnapshot,
    submission_bookkeeping_lock,
    verify_source_snapshot,
)

# Frozen M4.8 hard-dev-v2 population; the child graph verifies the actual file.
HARD_DEV_MANIFEST_SHA256: str = (
    "133065249648b17400065d942c64576c928322550751a70277e76a66c3d1eedb"
)


def launch_once(
    *,
    training_plan_path: Path,
    training_plan_sha256: str,
    selection_path: Path,
    stage: int,
    source: SourceSnapshot,
    output_root: Path,
    control_root: Path,
    logger: logging.Logger,
) -> tuple[tuple[str, ...], str] | None:
    """Authenticate one terminal AP selection and submit or reuse its children.

    Args:
        training_plan_path (Path): Immutable all-stage plan.
        training_plan_sha256 (str): Expected semantic plan identity.
        selection_path (Path): Terminal ``stageN/selection.json``.
        stage (int): One-based stage.
        source (SourceSnapshot): Authenticated benchmark execution source.
        output_root (Path): Unique external stage/model result root.
        control_root (Path): Unique durable plan/script/receipt root.
        logger (logging.Logger): File-backed launcher logger.

    Returns:
        tuple[tuple[str, ...], str] | None: Accepted arrays/finalizer, or completed run.

    Raises:
        ValueError: The stage, plan, selection, or existing run identity differs.
        RuntimeError: Child submission intent or receipt is incomplete.
    """
    if isinstance(stage, bool) or stage not in {1, 2, 3}:
        raise ValueError("benchmark stage must be one, two, or three")
    training: TrainingPlan = load_training_plan(
        training_plan_path, training_plan_sha256
    )
    selected: SelectedModel = load_selected_model(
        selection_path,
        expected_training_plan_sha256=training.sha256,
        design_name=training.design_name,
        base_revision=training.base_revision,
        so400m_revision=training.so400m_revision,
        expected_stage=stage,
    )
    # One lock covers the plan and entire graph; child manifest locks alone do
    # not serialize two launchers that both observe an absent array manifest.
    with submission_bookkeeping_lock(control_root / "launcher.transaction"):
        plan: BenchmarkPlan = publish_plan(
            control_root / "benchmark_plan.json",
            source_manifest_sha256=source.manifest_sha256,
            hard_dev_manifest_sha256=HARD_DEV_MANIFEST_SHA256,
            output_root=output_root.resolve(),
            selections=(selected,),
            selection_paths=(selection_path,),
        )
        completion: Path = output_root / "completion.json"
        if completion.is_file() and not completion.is_symlink():
            load_completion(completion, plan=plan)
            logger.info(
                "stage=%d design=%s benchmark already complete",
                stage,
                training.design_name,
            )
            return None
        children: tuple[tuple[str, ...], str] = submit_graph(
            plan, source=source, control_root=control_root / "children"
        )
        logger.info(
            "stage=%d design=%s arrays=%s finalizer=%s accepted; launcher complete",
            stage,
            training.design_name,
            ",".join(children[0]),
            children[1],
        )
        return children


def _parser() -> argparse.ArgumentParser:
    """Build the one-shot launcher parser.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-plan", type=Path, required=True)
    parser.add_argument("--training-plan-sha256", required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--source-snapshot", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--log-file", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Submit one stage/model graph without waiting for child completion.

    Args:
        argv (Sequence[str] | None): Optional explicit arguments.

    Returns:
        int: Zero once children are accepted or a completed run authenticates.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    paths: tuple[Path, ...] = (
        args.training_plan,
        args.selection,
        args.output_root,
        args.control_root,
        args.log_file,
    )
    if any(not path.is_absolute() for path in paths):
        raise ValueError("launcher artifact paths must be absolute")
    source: SourceSnapshot = verify_source_snapshot(
        args.source_snapshot,
        expected_manifest_sha256=args.source_manifest_sha256,
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.control_root.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = setup_logger("m496.launcher", args.log_file, mode="a")
    report(0.0)
    launch_once(
        training_plan_path=args.training_plan,
        training_plan_sha256=args.training_plan_sha256,
        selection_path=args.selection,
        stage=args.stage,
        source=source,
        output_root=args.output_root,
        control_root=args.control_root,
        logger=logger,
    )
    report(100.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
