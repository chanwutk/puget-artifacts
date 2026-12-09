#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""CPU-only exact reducer for one M4.9 validation epoch."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
for root in (
    REPO_ROOT,
    EXPERIMENT_DIR,
    REPO_ROOT / "exprs/M4.1_pruner_pretrain",
    REPO_ROOT / "exprs/M4.9.2_training_roster",
    REPO_ROOT / "exprs/M4.9.4_pretraining",
):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from m41.data import ArrowRouteDataset  # noqa: E402
from m492 import load_roster, open_dataset, TrainingRoster  # noqa: E402
from m494 import load_training_plan, TrainingPlan  # noqa: E402
from m495 import finalize_shards, ValidationResult  # noqa: E402
from m495.plan import load_plan, ValidationPlan  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    """Build the exact reduction CLI.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-plan", type=Path, required=True)
    parser.add_argument("--validation-plan-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--shard-manifest", type=Path, action="append", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Authenticate the validation roster and reduce every shard.

    Args:
        argv (Sequence[str] | None): Optional explicit arguments.

    Returns:
        int: Zero after immutable result publication.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    validation_plan: ValidationPlan = load_plan(
        args.validation_plan, args.validation_plan_sha256
    )
    plan: TrainingPlan = load_training_plan(
        validation_plan.training_plan.authenticate()
    )
    manifest: Path = plan.roster_manifest.authenticate()
    roster: TrainingRoster = load_roster(
        manifest.parent,
        expected_manifest_file_sha256=plan.roster_manifest.sha256,
    )
    dataset: ArrowRouteDataset = open_dataset(roster, "val")
    sample_ids: frozenset[str] = frozenset(
        dataset[index].sample_id for index in range(len(dataset))
    )
    if len(sample_ids) != len(dataset):
        raise RuntimeError("validation roster repeats sample IDs")
    result: ValidationResult = finalize_shards(
        tuple(args.shard_manifest),
        expected_sample_ids=sample_ids,
        output=args.output,
    )
    if (
        result.stage != args.stage
        or result.epoch != args.epoch
        or result.validation_plan_sha256 != validation_plan.sha256
        or result.training_plan_sha256 != plan.plan_sha256
    ):
        raise RuntimeError("finalized validation result identity differs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
