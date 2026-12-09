#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Bind complete preference labels to fresh M6.13 training and validation plans.

Restore all M6.11 E4 model weights, never its optimizer. Both tower tails stay
frozen; spatial and temporal components receive their separate confirmed LRs.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exprs/M6.5"))
import duckdb  # noqa: E402
import m65  # noqa: E402,F401 -- shared binding/publication bootstrap.
from m634.hash_utils import file_sha256  # noqa: E402
from m634.publication import publish_create_only_json  # noqa: E402
from m65.artifact import binding, read_bound_json  # noqa: E402
from stove.logging import setup_logger  # noqa: E402

# Read only preparation metadata from large selected-label objects.
LABEL_COLUMNS: dict[str, str] = {
    "schema_version": "VARCHAR",
    "split": "VARCHAR",
    "sample_count": "BIGINT",
    "class_masses": "JSON",
    "source_export": "JSON",
    "inventory": "JSON",
}


def label_metadata(path: Path, sha256: str) -> dict[str, object]:
    """Authenticate labels and project scalar metadata without loading targets.

    Args:
        path (Path): Final train or validation label JSON.
        sha256 (str): Externally pinned bytes.
    Returns:
        dict[str, object]: Schema, split, count, weights and original source binding.
    Raises:
        RuntimeError: Label bytes/schema differ or the population is empty.
    """
    if file_sha256(path) != sha256:
        raise RuntimeError(f"final labels differ: {path}")
    with duckdb.connect(config={"threads": 1, "memory_limit": "8GB"}) as connection:
        result: duckdb.DuckDBPyConnection = connection.execute(
            "SELECT to_json(x) FROM read_json(?,columns=?,maximum_object_size=?) x",
            [str(path), LABEL_COLUMNS, max(1048576, path.stat().st_size)],
        )
        row: tuple[str] | None = result.fetchone()
    assert row is not None
    metadata: dict[str, object] = json.loads(row[0])
    if (
        metadata.get("schema_version")
        not in (
            "m613-independent-preference-labels-v1",
            "m613-joint-preference-labels-v2",
        )
        or cast(int, metadata["sample_count"]) < 1
    ):
        raise RuntimeError(
            "training preparation requires nonempty final preference labels"
        )
    return metadata


def build_plan(
    labels: Mapping[str, Mapping[str, object]],
    initial_source_plan: Path,
    initial_source_plan_sha256: str,
    initial_checkpoint: Path,
    initial_model_sha256: str,
    output_dir: Path,
    source_snapshot: Path,
    source_manifest_sha256: str,
    *,
    nodes: int = 3,
    joint: bool = False,
) -> dict[str, object]:
    """Bind the confirmed five-epoch independent or joint continuation as a new run.

    Args:
        labels (Mapping): Train/validation final-label path/SHA bindings.
        initial_source_plan (Path): Original M6.11 V1 Muse mean 5E plan.
        initial_source_plan_sha256 (str): Selected original plan bytes.
        initial_checkpoint (Path): Complete E4/checkpoint-6236 directory.
        initial_model_sha256 (str): Externally authenticated full-model weights.
        output_dir (Path): New M6.13 Trainer checkpoint output.
        source_snapshot (Path): Authenticated worker source root.
        source_manifest_sha256 (str): Manifest pinned by GPU entrypoints.
        nodes (int): Three eight-GPU nodes; preserves effective batch48.
        joint (bool): Build V2's sole joint-mask objective.
    Returns:
        dict[str, object]: GPU-ready training plan; no scheduler changes.
    Raises:
        RuntimeError: Source/epoch, label split or inherited teacher differs.
        ValueError: Topology/output overlaps the previous training.
    """
    source_plan: dict[str, object] = read_bound_json(
        initial_source_plan, initial_source_plan_sha256
    )
    metadata_path: Path = initial_checkpoint / "m634_checkpoint.json"
    checkpoint: dict[str, object] = read_bound_json(
        metadata_path, file_sha256(metadata_path)
    )
    if (
        source_plan.get("model_version") != "V1"
        or source_plan.get("pooling") != "mean"
        or source_plan.get("objective") != "original_muse_frame_bce"
        or checkpoint.get("epoch") != 4
        or checkpoint.get("step") != 6236
        or checkpoint.get("run_plan_sha256") != initial_source_plan_sha256
    ):
        raise RuntimeError("M6.13 requires the full M6.11 V1 Muse mean E4 checkpoint")
    if file_sha256(initial_checkpoint / "model.safetensors") != initial_model_sha256:
        raise RuntimeError("full M6.11 E4 model bytes differ from the initial binding")
    if (
        nodes != 3
        or output_dir.resolve() == Path(cast(str, source_plan["output_dir"])).resolve()
    ):
        raise ValueError("M6.13 requires independent output and three eight-GPU nodes")
    train: dict[str, object] = label_metadata(
        Path(cast(str, labels["train"]["path"])), cast(str, labels["train"]["sha256"])
    )
    validation: dict[str, object] = label_metadata(
        Path(cast(str, labels["validation"]["path"])),
        cast(str, labels["validation"]["sha256"]),
    )
    if (
        train["split"] != "train"
        or validation["split"] != "validation"
        or train["source_export"] != validation["source_export"]
        or train["source_export"] != source_plan["source_export"]
    ):
        raise RuntimeError(
            "M6.13 final splits or inherited original spatial teacher differ"
        )
    expected_label_schema: str = (
        "m613-joint-preference-labels-v2"
        if joint
        else "m613-independent-preference-labels-v1"
    )
    if (
        train["schema_version"] != expected_label_schema
        or validation["schema_version"] != expected_label_schema
    ):
        raise RuntimeError("M6.13 label objective differs from the requested run")
    return {
        "schema_version": "m613-training-plan-v2" if joint else "m613-training-plan-v1",
        "experiment": "M6.13",
        "objective": (
            "joint_preference_bce" if joint else "independent_spatial_temporal_bce"
        ),
        "pooling": "mean",
        "data": dict(labels["train"]),
        "validation_data": dict(labels["validation"]),
        "sample_count": train["sample_count"],
        "validation_sample_count": validation["sample_count"],
        "class_masses": train["class_masses"],
        "source_export": train["source_export"],
        "initial_checkpoint": {
            "path": str(initial_checkpoint),
            "run_plan_sha256": initial_source_plan_sha256,
            "model_sha256": initial_model_sha256,
            "source_plan": {
                "path": str(initial_source_plan),
                "sha256": initial_source_plan_sha256,
            },
        },
        "training": {
            "spatial_learning_rate": 1e-6,
            "temporal_learning_rate": 1e-5,
            "epochs": 5.0,
            "warmup_ratio": 0.1,
            "effective_batch": 48,
        },
        "frozen_vision": True,
        "frozen_text": True,
        "detach_temporal_inputs": True,
        "geometry": {
            "nodes": nodes,
            "gpus_per_node": 8,
            "world_size": nodes * 8,
            "microbatch_per_rank": 1,
            "gradient_accumulation": 48 // (nodes * 8),
            "effective_batch": 48,
        },
        "output_dir": str(output_dir),
        "source_manifest_sha256": source_manifest_sha256,
        "execution_source": {
            "path": str(source_snapshot),
            "sha256": source_manifest_sha256,
        },
        "seed": 0,
    }


def publish_plans(
    plan: Mapping[str, object], output_root: Path
) -> dict[str, dict[str, str]]:
    """Create separate training/validation bindings from the identical label setup.

    Args:
        plan (Mapping): Confirmed full-model continuation plan.
        output_root (Path): Configured login-writable work-input directory.
    Returns:
        dict[str, dict[str, str]]: Create-only training/validation path/SHA bindings.
    """
    training_path: Path = output_root / "training.plan.json"
    publish_create_only_json(training_path, plan, label="M6.13 training plan")
    training: dict[str, str] = {
        "path": str(training_path),
        "sha256": file_sha256(training_path),
    }
    validation_path: Path = output_root / "validation.plan.json"
    validation: dict[str, object] = {
        **plan,
        "schema_version": "m613-validation-plan-v1",
        "training_plan": training,
        "validation_result_dir": str(
            Path(cast(str, plan["output_dir"])) / "validation_results"
        ),
    }
    publish_create_only_json(validation_path, validation, label="M6.13 validation plan")
    return {
        "training": training,
        "validation": {
            "path": str(validation_path),
            "sha256": file_sha256(validation_path),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Publish bound plans without submitting or swapping any allocation workload.

    Args:
        argv (Sequence[str] | None): Explicit CLI arguments or process arguments.
    Returns:
        int: Zero after create-only publication.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-root", type=Path, required=True)
    parser.add_argument("--initial-source-plan", type=Path, required=True)
    parser.add_argument("--initial-source-plan-sha256", required=True)
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument("--initial-model-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-snapshot", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--nodes", type=int, choices=(3,), default=3)
    parser.add_argument("--joint", action="store_true")
    args: argparse.Namespace = parser.parse_args(argv)
    labels: dict[str, dict[str, object]] = {
        split: {
            "path": str(args.labels_root / f"{split}.labels.json"),
            "sha256": file_sha256(args.labels_root / f"{split}.labels.json"),
        }
        for split in ("train", "validation")
    }
    plan: dict[str, object] = build_plan(
        labels,
        args.initial_source_plan,
        args.initial_source_plan_sha256,
        args.initial_checkpoint,
        args.initial_model_sha256,
        args.output_dir,
        args.source_snapshot,
        args.source_manifest_sha256,
        nodes=args.nodes,
        joint=args.joint,
    )
    receipts: dict[str, dict[str, str]] = publish_plans(plan, args.output_root)
    log: logging.Logger = setup_logger(
        "m613.prepare_training", args.output_root / "prepare_training.log"
    )
    log.info("Prepared M6.13 training and validation: %s", receipts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
