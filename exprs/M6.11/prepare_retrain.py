# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Prepare fresh, lower-LR cached M6.11 runs without changing previous runs."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
from collections.abc import Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import cast

# Reuse the experiment's source/bootstrap and plan verifier without generic imports.
SPEC: ModuleSpec | None = importlib.util.spec_from_file_location(
    "m611_retrain_prepare", Path(__file__).with_name("prepare.py")
)
assert SPEC is not None and SPEC.loader is not None
preparation: ModuleType = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = preparation
SPEC.loader.exec_module(preparation)

from m634.publication import publish_create_only_json  # noqa: E402
from m65.artifact import read_bound_json  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.slurm import SourceSnapshot, verify_source_snapshot  # noqa: E402


def build_training_plan(
    parent_path: Path,
    parent_sha256: str,
    output_dir: Path,
    *,
    nodes: int,
    source: SourceSnapshot | None = None,
) -> dict[str, object]:
    """Keep frozen inputs/labels and restart temporal weights from the same seed.

    Args:
        parent_path (Path): Bound cached original-Muse, V1q or V2 training plan.
        parent_sha256 (str): Expected parent plan digest.
        output_dir (Path): New, empty Trainer checkpoint directory.
        nodes (int): Two or three nodes with eight GPUs each; effective batch48.
        source (SourceSnapshot | None): Verified new source, or prepare-only preview.
    Returns:
        dict[str, object]: Fresh LR1e-6, ten-epoch, five-percent-warmup run plan.
    Raises:
        RuntimeError: Parent is not a bound mean-cache plan.
        ValueError: Output is not independent/empty or topology is unsupported.
    """
    parent: dict[str, object] = read_bound_json(parent_path, parent_sha256)
    preparation.verify_training_plan(parent)
    if parent.get("pooling") != "mean" or any(
        name not in parent for name in ("summary_cache", "validation_summary_cache")
    ):
        raise RuntimeError("fresh M6.11 retraining requires both mean-summary caches")
    if (
        nodes not in (2, 3)
        or not output_dir.is_absolute()
        or output_dir.is_symlink()
        or output_dir.resolve() == Path(cast(str, parent["output_dir"])).resolve()
        or (output_dir.exists() and not output_dir.is_dir())
        or (output_dir.exists() and any(output_dir.iterdir()))
    ):
        raise ValueError(
            "fresh retraining requires two/three nodes and empty new output"
        )
    result: dict[str, object] = {
        **parent,
        "training": {
            "learning_rate": 1e-6,
            "epochs": 10.0,
            "warmup_ratio": 0.05,
            "effective_batch": 48,
        },
        "geometry": {
            "nodes": nodes,
            "gpus_per_node": 8,
            "world_size": nodes * 8,
            "microbatch_per_rank": 1,
            "gradient_accumulation": 48 // (nodes * 8),
            "effective_batch": 48,
        },
        # This pins data/recipe provenance, never the old trained temporal checkpoint.
        "parent_training_plan": {"path": str(parent_path), "sha256": parent_sha256},
        "output_dir": str(output_dir),
        "execution_source": {
            "path": str(source.path if source else preparation.ROOT),
            "sha256": source.manifest_sha256 if source else "UNBOUND",
        },
    }
    if source is not None:
        preparation.verify_training_plan(result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Publish one create-only retraining plan, without submitting or swapping work.

    Args:
        argv (Sequence[str] | None): Explicit options, otherwise process arguments.
    Returns:
        int: Zero after plan publication.
    Raises:
        RuntimeError: Source/input authentication or create-only publication fails.
        ValueError: The requested output or node count is invalid.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-plan", type=Path, required=True)
    parser.add_argument("--parent-plan-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--nodes", type=int, choices=(2, 3), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-snapshot", type=Path)
    parser.add_argument("--source-manifest-sha256")
    args: argparse.Namespace = parser.parse_args(argv)
    source: SourceSnapshot | None = (
        verify_source_snapshot(
            args.source_snapshot, expected_manifest_sha256=args.source_manifest_sha256
        )
        if args.source_snapshot is not None
        else None
    )
    plan: dict[str, object] = build_training_plan(
        args.parent_plan,
        args.parent_plan_sha256,
        args.output_dir,
        nodes=args.nodes,
        source=source,
    )
    publish_create_only_json(args.out, plan, label="M6.11 fresh cached retraining plan")
    log: logging.Logger = setup_logger(
        "m611.retrain.prepare", args.out.with_suffix(".log")
    )
    log.info(
        "prepared %s %s: LR1e-6 epochs10 warmup0.05 batch48; no jobs changed",
        plan["model_version"],
        plan.get("data_variant", "qwen_correct"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
