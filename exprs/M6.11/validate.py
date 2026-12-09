#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Validate one M6.11 epoch with its selected frame labels and resumable rows.

Training owns model/data identity and the positive weight. This entrypoint only
reads its ready checkpoint and publishes validation; it never changes SLURM.
"""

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
from typing import cast, Literal, TYPE_CHECKING

# Existing experiments are uninstalled modules, including in source snapshots.
EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "exprs/M6.5"))
import m65  # noqa: E402,F401 -- shared checkpoint and cache packages.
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
    from data import TemporalDataset
    from v2_data import SummaryDataset


def _entrypoint(name: str, path: Path) -> ModuleType:
    """Import an existing standalone module without generic-name collisions.

    Args:
        name (str): Unique registry name.
        path (Path): Existing entrypoint path.
    Returns:
        ModuleType: Imported shared functions.
    """
    spec: ModuleSpec | None = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


training: ModuleType = _entrypoint("m611_validator_train", EXPERIMENT_DIR / "train.py")
# The existing validator already authenticates E0 and normal HF ready markers.
sys.path.insert(0, str(REPO_ROOT / "exprs/M6.3.5_validation"))
legacy: ModuleType = _entrypoint(
    "m611_validator_ready", REPO_ROOT / "exprs/M6.3.5_validation/validate.py"
)

# Separate one-head results cannot masquerade as historical three-head results.
RESULT_SCHEMA: str = "m611-validation-result-v1"


def parser() -> argparse.ArgumentParser:
    """Build the one-epoch validator interface for a future existing watcher.

    Returns:
        argparse.ArgumentParser: No submission or watcher options.
    """
    result: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    for name in ("training-plan", "marker", "output", "log-file"):
        result.add_argument(f"--{name}", type=Path, required=True)
    for name in ("training-plan-sha256", "source-manifest-sha256"):
        result.add_argument(f"--{name}", required=True)
    result.add_argument("--epoch", type=int, required=True)
    return result


def restore_module(plan: dict[str, object], checkpoint: Path) -> torch.nn.Module:
    """Strictly restore the entire frozen/temporal model saved by HF Trainer.

    Args:
        plan (dict[str, object]): Authenticated M6.11 V1 training plan.
        checkpoint (Path): Already authenticated ready checkpoint directory.
    Returns:
        torch.nn.Module: Fully frozen eval wrapper with the TRAIN positive weight.
    Raises:
        RuntimeError: Checkpoint keys or tensor shapes differ from the variant.
    """
    source: dict[str, object] = binding(plan, "source_export")
    masses: dict[str, dict[str, float]] = cast(
        dict[str, dict[str, float]], plan["class_masses"]
    )
    model: torch.nn.Module = training.build_model(
        Path(cast(str, source["path"])),
        expected_contract_sha256=cast(str, source["contract_sha256"]),
        pooling=cast(Literal["mean", "attention"], plan["pooling"]),
        seed=cast(int, plan["seed"]),
        checkpoint=(binding(plan, "checkpoint") if "checkpoint" in plan else None),
    )
    module_type: type[torch.nn.Module] = (
        training.CachedTemporalTrainingModule
        if "summary_cache" in plan
        else training.TemporalTrainingModule
    )
    module: torch.nn.Module = module_type(
        model,
        pos_weight=masses["temporal"]["pos_weight"],
        activation_checkpointing=False,
    )
    require_checkpoint_model_state(checkpoint, module)
    state: dict[str, torch.Tensor] = load_file(  # Each tensor has checkpoint shape.
        checkpoint / "model.safetensors", device="cpu"
    )
    module.load_state_dict(state, strict=True)
    module.requires_grad_(False)
    module.eval()
    return module


def validate_dataset(
    module: torch.nn.Module,
    dataset: TemporalDataset | SummaryDataset,
    output: Path,
    metadata: dict[str, str],
    *,
    device: torch.device,
) -> dict[str, object]:
    """Resume completed examples before loading features; reduce exact sample sums.

    Args:
        module (torch.nn.Module): Restored frozen one-head wrapper, on device.
        dataset (TemporalDataset | SummaryDataset): The variant's targets/caches.
        output (Path): Epoch result path; rows live in its adjacent .samples folder.
        metadata (dict[str, str]): Exact checkpoint, plan, inventory and source IDs.
        device (torch.device): CUDA in the entrypoint; CPU for focused tests.
    Returns:
        dict[str, object]: Complete sample-mean temporal BCE and per-view diagnostics.
    Raises:
        RuntimeError: Existing evidence differs or a model loss is non-finite.
    """
    root: Path = output.with_suffix(".samples")
    ids: tuple[str, ...] = dataset.example_ids
    localized: tuple[bool, ...] = dataset.is_temporal
    rows: list[dict[str, object]] = []
    stride: int = max(1, math.ceil(len(dataset) / 100))
    with torch.inference_mode():
        for index, target in enumerate(dataset.targets):
            path: Path = root / (
                hashlib.sha256(ids[index].encode()).hexdigest() + ".json"
            )
            expected: dict[str, object] = {
                "metadata": {**metadata, "example_id": ids[index]},
                "frame_count": target.numel(),
                "positive_frames": int(target.sum()),
                "localized": localized[index],
            }
            if path.exists() or path.is_symlink():
                row: dict[str, object] = read_bound_json(path, file_sha256(path))
                if any(row.get(key) != value for key, value in expected.items()):
                    raise RuntimeError(
                        "saved temporal validation belongs to another input"
                    )
            else:
                batch: dict[str, torch.Tensor] = {  # Each tensor has leading B=1.
                    name: tensor.to(device)
                    for name, tensor in (
                        training.collate_summaries([dataset[index]])
                        if isinstance(module, training.CachedTemporalTrainingModule)
                        else collate_relevance(
                            [dataset[index]], assume_no_patch_padding=True
                        )
                    ).items()
                }
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    loss: torch.Tensor = module(**batch)["loss"]  # ()
                row = {**expected, "temporal_loss": float(loss)}
            value: object = row.get("temporal_loss")
            if (
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not math.isfinite(value)
                or value < 0
            ):
                raise RuntimeError("temporal validation loss is invalid")
            publish_create_only_json(path, row, label="M6.11 sample validation")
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
                "temporal_loss": sum(
                    cast(float, row["temporal_loss"]) for row in selected
                )
                / len(selected),
                "frame_count": sum(cast(int, row["frame_count"]) for row in selected),
                "positive_frames": sum(
                    cast(int, row["positive_frames"]) for row in selected
                ),
            }
    result: dict[str, object] = {
        "schema_version": RESULT_SCHEMA,
        "metadata": metadata,
        "views": views,
    }
    publish_create_only_json(output, result, label="M6.11 epoch validation")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Validate E0 or a completed epoch without running the spatial patch MLP.

    Args:
        argv (Sequence[str] | None): Optional explicit command arguments.
    Returns:
        int: Zero after completion; re-runs skip every published sample.
    Raises:
        RuntimeError: CUDA/Flash enforcement or run/source/checkpoint differs.
    """
    args: argparse.Namespace = parser().parse_args(argv)
    if os.environ.get("STOVE_ENFORCE_FA", "1") != "1" or not torch.cuda.is_available():
        raise RuntimeError("M6.11 validation requires CUDA and STOVE_ENFORCE_FA=1")
    logger: logging.Logger = setup_logger("m611.validate", args.log_file)
    verify_source_snapshot(
        REPO_ROOT, expected_manifest_sha256=args.source_manifest_sha256
    )
    preparation: ModuleType = _entrypoint(
        "m611_validator_prepare", EXPERIMENT_DIR / "prepare.py"
    )
    plan: dict[str, object] = read_bound_json(
        args.training_plan, args.training_plan_sha256
    )
    preparation.verify_training_plan(plan)
    epoch, step, checkpoint = legacy._ready_marker(
        args.marker, args.training_plan_sha256
    )
    if (
        epoch != args.epoch
        or checkpoint.resolve().parent != Path(cast(str, plan["output_dir"])).resolve()
    ):
        raise RuntimeError("ready checkpoint differs from requested M6.11 epoch/run")
    validation: dict[str, object] = binding(plan, "validation_data")
    metadata: dict[str, str] = {
        "epoch": str(epoch),
        "step": str(step),
        "pooling": cast(str, plan["pooling"]),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_model_sha256": file_sha256(checkpoint / "model.safetensors"),
        "run_plan_sha256": args.training_plan_sha256,
        "validation_inventory_sha256": cast(str, validation["sha256"]),
        "validation_source_manifest_sha256": args.source_manifest_sha256,
    }
    if args.output.exists() or args.output.is_symlink():
        result: dict[str, object] = read_bound_json(
            args.output, file_sha256(args.output)
        )
        if (
            result.get("schema_version") != RESULT_SCHEMA
            or result.get("metadata") != metadata
        ):
            raise RuntimeError("completed validation belongs to another run/checkpoint")
        report(100.0)
        logger.info("already validated epoch=%d: %s", epoch, args.output)
        return 0
    dataset: TemporalDataset | SummaryDataset = preparation.load_temporal_dataset(
        plan, "validation"
    )
    device: torch.device = torch.device("cuda")
    module: torch.nn.Module = restore_module(plan, checkpoint).to(device)
    validate_dataset(module, dataset, args.output, metadata, device=device)
    logger.info("validated epoch=%d: %s", epoch, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
