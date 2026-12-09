#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticate 64 M6.3 hard-dev slices and publish one epoch completion."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
M48_ROOT: Path = REPO_ROOT / "exprs/M4.8_best_ap_hard_dev"
for module_root in (REPO_ROOT, EXPERIMENT_DIR, M48_ROOT):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from eval.consolidate.__main__ import consolidate  # noqa: E402
from eval.hard_dev import load_hard_dev_plan as load_dataset_plan  # noqa: E402
from harddev_artifact import validate_completion as validate_slice  # noqa: E402
from m636 import load_completion, load_hard_dev_plan  # noqa: E402
from m636.contract import file_sha256, SCHEMA_VERSION  # noqa: E402
from m636.deployment import (  # noqa: E402
    canonical_json,
    DATASETS,
    load_deployment_input,
    MODEL_NAME,
    NUM_SLICES,
    slice_contract,
)
from stove.progress import report_safe  # noqa: E402
from stove.slurm import atomic_write_text  # noqa: E402

LOGGER: logging.Logger = logging.getLogger("m636.finalize")


def _mapping(value: object, field: str) -> Mapping[str, object]:
    """Narrow one decoded JSON value to a mapping.

    Args:
        value (object): Candidate value.
        field (str): Diagnostic field name.

    Returns:
        Mapping[str, object]: Validated mapping.

    Raises:
        ValueError: Value is not a string-keyed mapping.
    """
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{field} must be a JSON object")
    return cast(Mapping[str, object], value)


def _validate_consolidated(path: Path, *, dataset: str, task: str) -> None:
    """Require one consolidated result to cover its exact hard-dev membership.

    Args:
        path (Path): Consolidated ``results.json``.
        dataset (str): Dataset namespace.
        task (str): Native root task.

    Returns:
        None.

    Raises:
        ValueError: Consolidated metadata differs from hard-dev-v2.
    """
    try:
        payload: Mapping[str, object] = _mapping(
            json.loads(path.read_text(encoding="utf-8")), str(path)
        )
        config: Mapping[str, object] = _mapping(payload.get("config"), "config")
        hard_dev: Mapping[str, object] = _mapping(
            config.get("hard_dev"), "config.hard_dev"
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read consolidated result: {path}") from error
    plan = load_dataset_plan("v2-900", task, NUM_SLICES)
    expected: dict[str, object] = {
        "mode": "v2-900",
        "dataset": dataset,
        "num_slices": NUM_SLICES,
        "slice_id": None,
        "rows": plan.row_count,
        "visual_tokens": plan.visual_tokens,
        "plan_sha256": plan.artifact_sha256,
        "development_only": True,
    }
    if hard_dev != expected:
        raise ValueError(f"consolidated hard-dev identity differs: {path}")


def _parser() -> argparse.ArgumentParser:
    """Build the epoch-finalizer parser.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-model-sha256", required=True)
    parser.add_argument("--validation-result", type=Path, required=True)
    parser.add_argument("--validation-result-sha256", required=True)
    parser.add_argument("--benchmark-source-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Validate every slice, consolidate four datasets, and publish completion.

    Args:
        argv (Sequence[str] | None): Optional explicit arguments.

    Returns:
        int: Zero after publication or authenticated skip.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args: argparse.Namespace = _parser().parse_args(argv)
    plan = load_hard_dev_plan(args.plan, expected_sha256=args.plan_sha256)
    deployment = load_deployment_input(
        args.validation_result,
        expected_validation_sha256=args.validation_result_sha256,
        checkpoint=args.checkpoint,
        expected_checkpoint_sha256=args.checkpoint_model_sha256,
    )
    completion: Path = args.output_dir / "completion.json"
    if completion.is_file() and not completion.is_symlink():
        existing = load_completion(completion)
        expected: tuple[object, ...] = (
            deployment.epoch,
            deployment.run_plan_sha256,
            deployment.validation_result_sha256,
            deployment.checkpoint_model_sha256,
            plan.plan_sha256,
            args.benchmark_source_sha256,
            "v2-900",
        )
        observed: tuple[object, ...] = (
            existing.epoch,
            existing.run_plan_sha256,
            existing.validation_result_sha256,
            existing.checkpoint_model_sha256,
            existing.benchmark_plan_sha256,
            existing.benchmark_source_manifest_sha256,
            existing.hard_dev,
        )
        if observed != expected:
            raise RuntimeError("existing M6.3.6 completion belongs to another run")
        report_safe(100.0, progress_total=(4, 4))
        return 0
    if completion.exists() or completion.is_symlink():
        raise RuntimeError("M6.3.6 completion path is unsafe")

    results: list[dict[str, str]] = []
    for dataset_index, spec in enumerate(DATASETS, start=1):
        dataset_root: Path = args.output_dir / spec.dataset
        contract: dict[str, object] = slice_contract(
            deployment,
            spec,
            benchmark_plan=plan,
            benchmark_source_sha256=args.benchmark_source_sha256,
        )
        for slice_id in range(NUM_SLICES):
            validate_slice(
                dataset_root,
                contract=contract,
                task=spec.task,
                slice_id=slice_id,
                num_slices=NUM_SLICES,
                expected_model=MODEL_NAME,
            )
        consolidate(
            argparse.Namespace(results_dir=str(dataset_root), include_path=None)
        )
        result: Path = dataset_root / "results.json"
        _validate_consolidated(result, dataset=spec.dataset, task=spec.task)
        results.append(
            {
                "path": result.relative_to(args.output_dir).as_posix(),
                "sha256": file_sha256(result),
            }
        )
        report_safe(
            100.0 * dataset_index / len(DATASETS),
            progress_total=(dataset_index, len(DATASETS)),
        )

    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "epoch": deployment.epoch,
        "run_plan_sha256": deployment.run_plan_sha256,
        "validation_result_sha256": deployment.validation_result_sha256,
        "checkpoint_model_sha256": deployment.checkpoint_model_sha256,
        "benchmark_plan_sha256": plan.plan_sha256,
        "benchmark_source_manifest_sha256": args.benchmark_source_sha256,
        "hard_dev": "v2-900",
        "results": results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(completion, canonical_json(payload) + "\n")
    load_completion(completion)
    LOGGER.info("published M6.3.6 epoch=%d completion=%s", deployment.epoch, completion)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
