#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Freeze one immutable all-stage M4.9.4 supervised training plan."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
M491_DIR: Path = REPO_ROOT / "exprs/M4.9.1_model_designs"
for import_root in (EXPERIMENT_DIR, M491_DIR, REPO_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m491.design import BASE_REVISION  # noqa: E402
from m494.plan import (  # noqa: E402
    build_training_plan,
    TrainingPlan,
    write_training_plan,
)

# Exact cached SO400M source selected for both its vision and text/tokenizer.
SO400M_REVISION: str = "cc24074f717b612951c2dead130904ab9b65a81e"


def _parser() -> argparse.ArgumentParser:
    """Build the narrow plan-construction parser.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--design-name",
        choices=("base", "text_so400m", "both_so400m", "wide_so400m"),
        required=True,
    )
    parser.add_argument("--base-revision", default=BASE_REVISION)
    parser.add_argument("--so400m-revision", default=SO400M_REVISION)
    parser.add_argument("--world-size", type=int, default=16)
    parser.add_argument("--roster-manifest", type=Path, required=True)
    parser.add_argument("--train-vision-cache-completion", type=Path, required=True)
    parser.add_argument("--train-text-cache-completion", type=Path, required=True)
    parser.add_argument("--stage1-microbatch-contract", type=Path, required=True)
    parser.add_argument("--stage2-microbatch-contract", type=Path, required=True)
    parser.add_argument("--stage3-microbatch-contract", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse inputs and publish the authenticated plan.

    Args:
        argv (list[str] | None): Optional explicit arguments.

    Returns:
        int: Zero after successful publication.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    plan: TrainingPlan = build_training_plan(
        design_name=args.design_name,
        base_revision=args.base_revision,
        so400m_revision=args.so400m_revision,
        world_size=args.world_size,
        roster_manifest=args.roster_manifest,
        train_vision_cache_completion=args.train_vision_cache_completion,
        train_text_cache_completion=args.train_text_cache_completion,
        stage1_microbatch_contract=args.stage1_microbatch_contract,
        stage2_microbatch_contract=args.stage2_microbatch_contract,
        stage3_microbatch_contract=args.stage3_microbatch_contract,
    )
    write_training_plan(plan, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
