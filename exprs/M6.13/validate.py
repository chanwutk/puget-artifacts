#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Validate independent or joint M6.13 objectives with per-example resume."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import logging
import math
import os
import sys
from collections.abc import Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import cast, TYPE_CHECKING

# Standalone experiments are not installed packages in authenticated snapshots.
EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "exprs/M6.5"))
import m65  # noqa: E402,F401 -- bootstrap existing cache/checkpoint packages.
import torch  # noqa: E402
from m634.hash_utils import file_sha256  # noqa: E402
from m634.publication import publish_create_only_json  # noqa: E402
from m634.runtime import collate_relevance, require_checkpoint_model_state  # noqa: E402
from m65.artifact import binding, read_bound_json  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report  # noqa: E402
from stove.slurm import verify_source_snapshot  # noqa: E402

if TYPE_CHECKING:
    from data import JointPreferenceDataset, PreferenceDataset

# Distinguish the new two-head objective from old one/three-head validation.
RESULT_SCHEMA: str = "m613-validation-result-v1"
# Joint validation reports exactly the V2 training objective.
JOINT_RESULT_SCHEMA: str = "m613-joint-validation-result-v1"
# The three scalar keys come directly from the training objective, not rescoring.
LOSS_NAMES: tuple[str, ...] = ("loss", "spatial_loss", "temporal_loss")


def _entrypoint(name: str, path: Path) -> ModuleType:
    """Import a standalone experiment without generic module-name collisions.

    Args:
        name (str): Unique module registry key.
        path (Path): Existing Python entrypoint.
    Returns:
        ModuleType: Imported module.
    """
    spec: ModuleSpec | None = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


training: ModuleType = _entrypoint("m613_validator_train", EXPERIMENT_DIR / "train.py")
# Reuse the existing E0/completed-epoch HF checkpoint authenticator.
sys.path.insert(0, str(REPO_ROOT / "exprs/M6.3.5_validation"))
legacy: ModuleType = _entrypoint(
    "m613_validator_ready", REPO_ROOT / "exprs/M6.3.5_validation/validate.py"
)


def parser() -> argparse.ArgumentParser:
    """Build the direct one-epoch validation CLI.

    Returns:
        argparse.ArgumentParser: Source-bound validation arguments.
    """
    result: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    for name in ("training-plan", "marker", "output", "log-file"):
        result.add_argument(f"--{name}", type=Path, required=True)
    for name in ("training-plan-sha256", "source-manifest-sha256"):
        result.add_argument(f"--{name}", required=True)
    result.add_argument("--epoch", type=int, required=True)
    return result


def restore_module(plan: dict[str, object], checkpoint: Path) -> torch.nn.Module:
    """Restore the full trained model with its TRAIN positive weights.

    Args:
        plan (dict[str, object]): Authenticated M6.13 training plan.
        checkpoint (Path): Authenticated ready HF checkpoint.
    Returns:
        torch.nn.Module: Strictly restored, frozen evaluation wrapper.
    Raises:
        RuntimeError: Checkpoint key inventory or tensor shape differs.
    """
    masses: dict[str, dict[str, float]] = cast(
        dict[str, dict[str, float]], plan["class_masses"]
    )
    module: torch.nn.Module = (
        training.JointTrainingModule(
            training.restore_model(plan),
            pos_weight=masses["joint"]["pos_weight"],
            activation_checkpointing=False,
        )
        if plan.get("schema_version") == "m613-training-plan-v2"
        else training.TrainingModule(
            training.restore_model(plan),
            pos_weights={
                name: masses[name]["pos_weight"] for name in ("spatial", "temporal")
            },
            activation_checkpointing=False,
        )
    )
    require_checkpoint_model_state(checkpoint, module)
    state: dict[str, torch.Tensor] = load_file(  # Each tensor has its saved shape.
        checkpoint / "model.safetensors", device="cpu"
    )
    module.load_state_dict(state, strict=True)
    return module.requires_grad_(False).eval()


def validate_dataset(
    module: torch.nn.Module,
    dataset: PreferenceDataset,
    output: Path,
    metadata: dict[str, str],
    *,
    device: torch.device,
) -> dict[str, object]:
    """Resume before feature loading; average per-example training objectives.

    Args:
        module (torch.nn.Module): Restored wrapper on the requested device.
        dataset (PreferenceDataset): Authenticated targets and frozen tower caches.
        output (Path): Epoch JSON; adjacent .samples directory stores row results.
        metadata (dict[str, str]): Exact checkpoint, plan, labels and source IDs.
        device (torch.device): CUDA in the entrypoint, CPU in focused tests.
    Returns:
        dict[str, object]: Combined and component losses, split by question type.
    Raises:
        RuntimeError: Saved evidence differs or any objective is invalid.
    """
    root: Path = output.with_suffix(".samples")
    rows: list[dict[str, object]] = []
    stride: int = max(1, math.ceil(len(dataset) / 100))
    with torch.inference_mode():
        for index, example_id in enumerate(dataset.example_ids):
            spatial: torch.Tensor = dataset.spatial_targets[index]  # (C,P).
            temporal: torch.Tensor = dataset.temporal_targets[index]  # (F,).
            expected: dict[str, object] = {
                "metadata": {**metadata, "example_id": example_id},
                "localized": dataset.is_temporal[index],
                "frame_count": temporal.numel(),
                "positive_frames": int(temporal.sum()),
                "patch_count": spatial.numel(),
                "positive_patches": int(spatial.sum()),
            }
            path: Path = root / (
                hashlib.sha256(example_id.encode()).hexdigest() + ".json"
            )
            if path.exists() or path.is_symlink():
                row: dict[str, object] = read_bound_json(path, file_sha256(path))
                if any(row.get(key) != value for key, value in expected.items()):
                    raise RuntimeError(
                        "saved M6.13 validation belongs to another input"
                    )
            else:
                batch: dict[str, torch.Tensor] = {  # Each tensor has leading B=1.
                    name: tensor.to(device)
                    for name, tensor in collate_relevance(
                        [dataset[index]], assume_no_patch_padding=True
                    ).items()
                }
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    losses: dict[str, torch.Tensor] = module(**batch)  # Scalars ().
                row = {
                    **expected,
                    "loss": float(losses["loss"]),
                    "spatial_loss": float(losses["loss_spatial"]),
                    "temporal_loss": float(losses["loss_temporal"]),
                }
            for name in LOSS_NAMES:
                value: object = row.get(name)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (float, int))
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise RuntimeError(f"M6.13 validation {name} is invalid")
            publish_create_only_json(path, row, label="M6.13 sample validation")
            rows.append(row)
            count: int = index + 1
            if count % stride == 0 or count == len(dataset):
                report(100 * count / len(dataset), progress_total=(count, len(dataset)))
    views: dict[str, object] = {}
    for name, selected in (
        ("all", rows),
        ("temporal", [row for row in rows if row["localized"]]),
        ("replay", [row for row in rows if not row["localized"]]),
    ):
        if selected:
            views[name] = {
                "sample_count": len(selected),
                **{
                    key: sum(cast(float, row[key]) for row in selected) / len(selected)
                    for key in LOSS_NAMES
                },
                **{
                    key: sum(cast(int, row[key]) for row in selected)
                    for key in (
                        "frame_count",
                        "positive_frames",
                        "patch_count",
                        "positive_patches",
                    )
                },
            }
    result: dict[str, object] = {
        "schema_version": RESULT_SCHEMA,
        "metadata": metadata,
        "views": views,
    }
    publish_create_only_json(output, result, label="M6.13 epoch validation")
    return result


def validate_joint_dataset(
    module: torch.nn.Module,
    dataset: JointPreferenceDataset,
    output: Path,
    metadata: dict[str, str],
    *,
    device: torch.device,
) -> dict[str, object]:
    """Resume V2 validation and average the sole joint training objective.

    Args:
        module (torch.nn.Module): Restored joint wrapper on the requested device.
        dataset (JointPreferenceDataset): Authenticated joint targets and caches.
        output (Path): Epoch JSON; adjacent .samples stores row results.
        metadata (dict[str, str]): Exact checkpoint, plan, labels and source IDs.
        device (torch.device): CUDA in jobs, CPU in focused tests.
    Returns:
        dict[str, object]: Sample-mean joint validation loss.
    Raises:
        RuntimeError: Saved evidence differs or a loss is invalid.
    """
    root: Path = output.with_suffix(".samples")
    rows: list[dict[str, object]] = []
    stride: int = max(1, math.ceil(len(dataset) / 100))
    with torch.inference_mode():
        for index, example_id in enumerate(dataset.example_ids):
            target: torch.Tensor = dataset.targets[index]  # (C,P).
            expected: dict[str, object] = {
                "metadata": {**metadata, "example_id": example_id},
                "patch_count": target.numel(),
                "positive_patches": int(target.sum()),
            }
            path: Path = root / (
                hashlib.sha256(example_id.encode()).hexdigest() + ".json"
            )
            if path.exists() or path.is_symlink():
                row: dict[str, object] = read_bound_json(path, file_sha256(path))
                if any(row.get(key) != value for key, value in expected.items()):
                    raise RuntimeError(
                        "saved M6.13 joint validation belongs to another input"
                    )
            else:
                batch: dict[str, torch.Tensor] = {  # Each tensor has leading B=1.
                    name: tensor.to(device)
                    for name, tensor in collate_relevance(
                        [dataset[index]], assume_no_patch_padding=True
                    ).items()
                }
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    losses: dict[str, torch.Tensor] = module(**batch)  # Scalars ().
                row = {
                    **expected,
                    "loss": float(losses["loss"]),
                    "joint_loss": float(losses["loss_joint"]),
                }
            for name in ("loss", "joint_loss"):
                value: object = row.get(name)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (float, int))
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise RuntimeError(f"M6.13 joint validation {name} is invalid")
            publish_create_only_json(path, row, label="M6.13 joint sample validation")
            rows.append(row)
            count: int = index + 1
            if count % stride == 0 or count == len(dataset):
                report(100 * count / len(dataset), progress_total=(count, len(dataset)))
    result: dict[str, object] = {
        "schema_version": JOINT_RESULT_SCHEMA,
        "metadata": metadata,
        "views": {
            "all": {
                "sample_count": len(rows),
                "loss": sum(cast(float, row["loss"]) for row in rows) / len(rows),
                "joint_loss": sum(cast(float, row["joint_loss"]) for row in rows)
                / len(rows),
                "patch_count": sum(cast(int, row["patch_count"]) for row in rows),
                "positive_patches": sum(
                    cast(int, row["positive_patches"]) for row in rows
                ),
            }
        },
    }
    publish_create_only_json(output, result, label="M6.13 joint epoch validation")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Validate a ready epoch; re-running resumes published examples unchanged.

    Args:
        argv (Sequence[str] | None): Explicit arguments or process CLI.
    Returns:
        int: Zero after completing or finding matching validation.
    Raises:
        RuntimeError: CUDA/Flash, source, plan or checkpoint identity differs.
    """
    args: argparse.Namespace = parser().parse_args(argv)
    if os.environ.get("STOVE_ENFORCE_FA", "1") != "1" or not torch.cuda.is_available():
        raise RuntimeError("M6.13 validation requires CUDA and STOVE_ENFORCE_FA=1")
    logger: logging.Logger = setup_logger("m613.validate", args.log_file)
    verify_source_snapshot(
        REPO_ROOT, expected_manifest_sha256=args.source_manifest_sha256
    )
    plan: dict[str, object] = read_bound_json(
        args.training_plan, args.training_plan_sha256
    )
    training.verify_training_plan(plan)
    epoch, step, checkpoint = legacy._ready_marker(
        args.marker, args.training_plan_sha256
    )
    if (
        epoch != args.epoch
        or checkpoint.resolve().parent != Path(cast(str, plan["output_dir"])).resolve()
    ):
        raise RuntimeError("ready checkpoint differs from requested M6.13 epoch/run")
    validation: dict[str, object] = binding(plan, "validation_data")
    metadata: dict[str, str] = {
        "epoch": str(epoch),
        "step": str(step),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_model_sha256": file_sha256(checkpoint / "model.safetensors"),
        "run_plan_sha256": args.training_plan_sha256,
        "validation_inventory_sha256": cast(str, validation["sha256"]),
        "validation_source_manifest_sha256": args.source_manifest_sha256,
    }
    joint: bool = plan["schema_version"] == "m613-training-plan-v2"
    result_schema: str = JOINT_RESULT_SCHEMA if joint else RESULT_SCHEMA
    if args.output.exists() or args.output.is_symlink():
        result: dict[str, object] = read_bound_json(
            args.output, file_sha256(args.output)
        )
        if (
            result.get("schema_version") != result_schema
            or result.get("metadata") != metadata
        ):
            raise RuntimeError("completed validation belongs to another run/checkpoint")
        report(100.0)
        logger.info("already validated epoch=%d: %s", epoch, args.output)
        return 0
    data: ModuleType = _entrypoint("m613_validator_data", EXPERIMENT_DIR / "data.py")
    device: torch.device = torch.device("cuda")
    module: torch.nn.Module = restore_module(plan, checkpoint).to(device)
    if joint:
        joint_dataset: JointPreferenceDataset = data.load_joint_dataset(
            plan, "validation"
        )
        validate_joint_dataset(
            module, joint_dataset, args.output, metadata, device=device
        )
    else:
        dataset: PreferenceDataset = data.load_dataset(plan, "validation")
        validate_dataset(module, dataset, args.output, metadata, device=device)
    logger.info("validated epoch=%d: %s", epoch, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
