#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Prepare a finalized summary-cache run, smoke it, then train without swapping.

The allocation controller retains the allocation; this process only owns the
authenticated training sequence. V1 and V2 use the same verified frame labels.
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from collections.abc import Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stove.slurm import verify_source_snapshot  # noqa: E402


def main(argv: Sequence[str] | None = None) -> int:
    """Build a source-bound plan from finished caches and resume HF training.

    Args:
        argv (Sequence[str] | None): Explicit CLI arguments or process arguments.
    Returns:
        int: First child failure, or zero after training completes.
    Raises:
        RuntimeError: Finalized caches, source or existing run identity differs.
        OSError: Plan publication or a child process cannot start.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-cache-plan", type=Path, required=True)
    parser.add_argument("--train-cache-plan-sha256", required=True)
    parser.add_argument("--validation-cache-plan", type=Path, required=True)
    parser.add_argument("--validation-cache-plan-sha256", required=True)
    parser.add_argument("--training-plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    args: argparse.Namespace = parser.parse_args(argv)
    snapshot = verify_source_snapshot(
        ROOT, expected_manifest_sha256=args.source_manifest_sha256
    )
    spec: ModuleSpec | None = importlib.util.spec_from_file_location(
        "m611_summary_sequence_preparation", Path(__file__).with_name("prepare_v2.py")
    )
    assert spec is not None and spec.loader is not None
    preparation: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = preparation
    spec.loader.exec_module(preparation)
    train: dict[str, object] = preparation.read_bound_json(
        args.train_cache_plan, args.train_cache_plan_sha256
    )
    validation: dict[str, object] = preparation.read_bound_json(
        args.validation_cache_plan, args.validation_cache_plan_sha256
    )
    # A cache workflow invokes this only after its bound peer queues complete.
    # Reuse V2's finalized labels; do not scan/rebuild Qwen evidence for V1.
    for control in (train, validation):
        manifest: Path = Path(str(control["output_dir"])) / "manifest.json"
        if not manifest.exists():
            padding: dict[str, object] = preparation.binding(control, "padding_plan")
            original: dict[str, object] = preparation.read_bound_json(
                Path(str(padding["path"])), str(padding["sha256"])
            )
            labels: Path = Path(str(original["output_dir"])).parent / "labels.json"
            preparation.sibling("cache_v2").finalize(
                control,
                labels_path=labels,
                labels_sha256=preparation.file_sha256(labels),
            )
    plan: dict[str, object] = preparation.training_plan(
        train,
        validation,
        output_dir=args.output_dir,
        source=snapshot,
        verify_cache_records=False,
    )
    preparation.publish_create_only_json(
        args.training_plan, plan, label="M6.11 verified summary training plan"
    )
    digest: str = preparation.file_sha256(args.training_plan)
    # run.py isolates smoke checkpoints and automatically resumes full training.
    for steps in (2, 0):
        result: subprocess.CompletedProcess[bytes] = subprocess.run(
            [
                sys.executable,
                "exprs/M6.11/run.py",
                "--distributed",
                "--plan",
                str(args.training_plan),
                "--plan-sha256",
                digest,
                "--smoke-steps",
                str(steps),
            ],
            cwd=ROOT,
            check=False,
        )
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
