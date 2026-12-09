#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Validate one ready M6.3.4 checkpoint over cached ``val_s`` features."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import cast

import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

# Resolve this uninstalled validation experiment for its local imports.
EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
# Derive repository ownership from this entrypoint, including source snapshots.
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
# Share the authenticated training dataset, cache, and checkpoint helpers.
M634_ROOT: Path = REPO_ROOT / "exprs/M6.3.4_relevance_training"
for module_root in (REPO_ROOT, EXPERIMENT_DIR, M634_ROOT):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from m634.cache import CacheKind  # noqa: E402
from m634.candidate import load_initialized_candidate  # noqa: E402
from m634.features import FrozenFeatureStore  # noqa: E402
from m634.json_utils import canonical_json  # noqa: E402
from m634.labels import LabelView, load_label_view  # noqa: E402
from m634.loss import sample_normalized_weighted_bce  # noqa: E402
from m634.plan import (  # noqa: E402
    load_run_plan_payload,
    source_kind_from_plan,
    vision_prefix_depth_from_plan,
)
from m634.runtime import (  # noqa: E402
    authenticated_checkpoint_identity,
    collate_relevance,
    RelevanceDataset,
    RelevanceTrainingModule,
)
from m634.schema import Architecture, HEAD_NAMES, HeadName, SourceKind  # noqa: E402
from m634.spatial_only import (  # noqa: E402
    load_spatial_only_pruner,
    SpatialOnlyOutput,
    SpatialOnlyPruner,
    SpatialOnlyTrainingModule,
)
from m635 import (  # noqa: E402
    load_plan,
    load_result,
    publish_result,
    ValidationPlan,
    ValidationResult,
    ViewLosses,
)
from m635.contract import (  # noqa: E402
    file_sha256,
    load_spatial_result,
    SpatialValidationResult,
    SpatialViewLosses,
)
from m635.population import view_population, ViewPopulation  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report  # noqa: E402
from stove.slurm import atomic_write_text  # noqa: E402
from stove.temporal_pruner import (  # noqa: E402
    EveryLayerAddbackTrainingPruner,
    JointPrunerOutput,
    OneTimeAddbackTrainingPruner,
    TemporalPrunerBatch,
    TrainingPrunerOutput,
)

# Keep progress observable without turning every validation batch into a Lustre write.
MAX_PROGRESS_UPDATES: int = 100


def _parser() -> argparse.ArgumentParser:
    """Build the one-checkpoint validation parser.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--marker", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--validation-source-sha256", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    return parser


def _object(value: object, field: str) -> dict[str, object]:
    """Narrow a JSON value to an object.

    Args:
        value (object): Candidate value.
        field (str): Diagnostic field name.

    Returns:
        dict[str, object]: Narrowed mapping.

    Raises:
        RuntimeError: Value is not an object.
    """
    if not isinstance(value, dict):
        raise RuntimeError(f"{field} must be an object")
    return cast(dict[str, object], value)


def _ready_marker(path: Path, run_plan_sha256: str) -> tuple[int, int, Path]:
    """Read the tiny checkpoint marker consumed by the watcher.

    Args:
        path (Path): M6.3.4 epoch-ready marker.
        run_plan_sha256 (str): Expected training-run identity.

    Returns:
        tuple[int, int, Path]: Epoch, optimizer step, and checkpoint directory.

    Raises:
        RuntimeError: Marker identity or checkpoint layout differs.
    """
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    marker: dict[str, object] = _object(raw, "epoch-ready marker")
    schema: object = marker.get("schema_version")
    if schema not in {"m634-epoch-ready-v1", "m634-epoch-ready-v2"}:
        raise RuntimeError("unsupported M6.3.4 epoch-ready marker")
    epoch: object = marker.get("epoch")
    step: object = marker.get("step")
    checkpoint_raw: object = marker.get("checkpoint")
    if (
        marker.get("run_plan_sha256") != run_plan_sha256
        or isinstance(epoch, bool)
        or not isinstance(epoch, int)
        or epoch < 0
        or isinstance(step, bool)
        or not isinstance(step, int)
        or step < 0
        or (epoch == 0) != (step == 0)
        or not isinstance(checkpoint_raw, str)
    ):
        raise RuntimeError("M6.3.4 epoch-ready marker fields differ")
    checkpoint: Path = Path(checkpoint_raw)
    if (
        not checkpoint.is_absolute()
        or checkpoint.is_symlink()
        or not checkpoint.is_dir()
    ):
        raise RuntimeError("M6.3.4 checkpoint path is unavailable")
    identity: dict[str, object] | None = authenticated_checkpoint_identity(
        checkpoint,
        run_plan_sha256=run_plan_sha256,
    )
    if (
        identity is None
        or identity.get("epoch") != epoch
        or identity.get("step") != step
        or not (checkpoint / "model.safetensors").is_file()
    ):
        raise RuntimeError("M6.3.4 checkpoint identity differs from its marker")
    return epoch, step, checkpoint


def _plan_values(
    payload: dict[str, object],
) -> tuple[Architecture, dict[HeadName, float]]:
    """Extract the architecture and frozen training class weights.

    Args:
        payload (dict[str, object]): Authenticated M6.3.4 run plan.

    Returns:
        tuple[Architecture, dict[HeadName, float]]: Model type and objective weights.

    Raises:
        RuntimeError: Required scientific fields are absent.
    """
    request: dict[str, object] = _object(payload.get("request"), "run-plan request")
    architecture_raw: object = request.get("architecture")
    if architecture_raw not in {"one_time_addback", "every_layer_addback"}:
        raise RuntimeError("run-plan architecture is unsupported")
    architecture: Architecture = cast(Architecture, architecture_raw)
    masses: dict[str, object] = _object(
        payload.get("class_masses"), "run-plan class masses"
    )
    pos_weights: dict[HeadName, float] = {}
    for head in HEAD_NAMES:
        mass: dict[str, object] = _object(masses.get(head), f"{head} class mass")
        value: object = mass.get("pos_weight")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RuntimeError(f"{head} positive weight is absent")
        pos_weights[head] = float(value)
    return architecture, pos_weights


def _feature_store(
    root: Path,
    *,
    manifest_sha256: str,
    kind: CacheKind,
    labels: LabelView,
    m41_contract_sha256: str,
    vision_prefix_depth: int = 8,
) -> FrozenFeatureStore:
    """Open one validation cache against the exact label population.

    Args:
        root (Path): Vision or text cache root.
        manifest_sha256 (str): Exact cache manifest digest.
        kind (str): ``vision`` or ``text``.
        labels (LabelView): Primary all-category validation view.
        m41_contract_sha256 (str): Frozen spatial-pruner contract identity.
        vision_prefix_depth (int): Frozen vision cut; six for a live suffix.

    Returns:
        FrozenFeatureStore: Authenticated lazy cache reader.
    """
    population_sha256: str = hashlib.sha256(
        canonical_json(list(labels.example_ids)).encode("utf-8")
    ).hexdigest()
    return FrozenFeatureStore(
        root,
        expected_manifest_sha256=manifest_sha256,
        expected_dataset_snapshot_sha256=population_sha256,
        expected_roster_manifest_sha256=labels.roster_manifest_sha256,
        expected_labels_manifest_sha256=labels.manifest_sha256,
        expected_m41_contract_sha256=m41_contract_sha256,
        kind=kind,
        expected_vision_prefix_depth=vision_prefix_depth if kind == "vision" else None,
    )


def _spatial_plan_values(payload: dict[str, object]) -> dict[HeadName, float]:
    """Require an explicit original-M4.9 spatial-only training objective.

    Args:
        payload (dict[str, object]): Authenticated ablation run plan.

    Returns:
        dict[HeadName, float]: Only the frozen spatial positive-class weight.

    Raises:
        RuntimeError: The architecture, ablation, source, or weight differs.
    """
    request: dict[str, object] = _object(payload.get("request"), "run-plan request")
    ablation: dict[str, object] = _object(payload.get("ablation"), "run-plan ablation")
    if (
        request.get("architecture") != "m49_spatial"
        or ablation.get("version") not in {"V2s_no_temp", "V2_no_temp"}
        or ablation.get("objective") != "spatial_only"
        or source_kind_from_plan(payload) != "m49_text_so400m"
    ):
        raise RuntimeError("spatial-only validation requires a V2 no-temp model")
    masses: dict[str, object] = _object(payload.get("class_masses"), "class masses")
    spatial_mass: dict[str, object] = _object(masses.get("spatial"), "spatial mass")
    weight: object = spatial_mass.get("pos_weight")
    if (
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not math.isfinite(weight)
        or weight <= 0.0
    ):
        raise RuntimeError("spatial positive weight is invalid")
    return {"spatial": float(weight)}


def _spatial_sample_losses(
    module: SpatialOnlyTrainingModule,
    batch: Mapping[str, torch.Tensor],
    pos_weights: Mapping[HeadName, float],
) -> tuple[dict[HeadName, torch.Tensor], SpatialOnlyOutput]:
    """Compute only the original spatial objective from one model pass.

    Args:
        module (SpatialOnlyTrainingModule): Strictly restored spatial wrapper.
        batch (Mapping[str, torch.Tensor]): Padded cached-feature batch.
        pos_weights (Mapping[HeadName, float]): Frozen spatial class weight.

    Returns:
        tuple[dict[HeadName, torch.Tensor], SpatialOnlyOutput]: Spatial sample
            loss vector ``(B,)`` and the same forward's original predictions.
    """
    output: SpatialOnlyOutput = module.model(
        TemporalPrunerBatch(
            vision_inputs=batch["vision"],
            text_inputs=batch["text"],
            patch_mask=batch["patch_mask"],
            frame_timestamps=batch["timestamps"],
            text_attention_mask=batch["text_mask"],
        )
    )
    patch_valid: torch.Tensor = batch["valid_patches"] & output.patch_mask  # (B,C,P)
    losses: dict[HeadName, torch.Tensor] = {
        "spatial": sample_normalized_weighted_bce(
            output.spatial_logits,
            batch["target_spatial"],
            patch_valid,
            pos_weight=pos_weights["spatial"],
        )
    }
    return losses, output


def _sample_losses(
    module: RelevanceTrainingModule,
    batch: Mapping[str, torch.Tensor],
    pos_weights: Mapping[HeadName, float],
) -> tuple[dict[HeadName, torch.Tensor], TrainingPrunerOutput]:
    """Run one batch once, retaining predictions alongside per-sample losses.

    Args:
        module (RelevanceTrainingModule): Strictly loaded checkpoint wrapper.
        batch (Mapping[str, torch.Tensor]): Padded cached-feature batch.
        pos_weights (Mapping[HeadName, float]): Frozen training objective weights.

    Returns:
        tuple[dict[HeadName, torch.Tensor], TrainingPrunerOutput]: Three FP32
            loss vectors ``(B,)`` and the same forward's raw predictions.
    """
    output: TrainingPrunerOutput = module.model(
        TemporalPrunerBatch(
            vision_inputs=batch["vision"],
            text_inputs=batch["text"],
            patch_mask=batch["patch_mask"],
            frame_timestamps=batch["timestamps"],
            text_attention_mask=batch["text_mask"],
        )
    )
    patch_valid: torch.Tensor = batch["valid_patches"] & output.patch_mask  # (B,C,P)
    losses: dict[HeadName, torch.Tensor] = {
        "spatial": sample_normalized_weighted_bce(
            output.spatial_logits,
            batch["target_spatial"],
            patch_valid,
            pos_weight=pos_weights["spatial"],
        ),
        "temporal": sample_normalized_weighted_bce(
            output.temporal_logits,
            batch["target_temporal"],
            output.valid_cube_mask,
            pos_weight=pos_weights["temporal"],
        ),
        "joint": sample_normalized_weighted_bce(
            output.joint_logits,
            batch["target_joint"],
            patch_valid,
            pos_weight=pos_weights["joint"],
        ),
    }
    return losses, output


def _save_predictions(
    root: Path,
    example_ids: tuple[str, ...],
    output: JointPrunerOutput | SpatialOnlyOutput,
    metadata: dict[str, str],
) -> None:
    """Atomically save each example's raw logits without another model pass.

    Coordinate extents are retained, including any padding; the Boolean masks
    distinguish valid entries without losing interior mask holes. C is the
    batch's cube count and P its patches per cube. Join example_id to the frozen
    labels for spatial-view geometry and physical frame timestamps.

    Args:
        root (Path): Epoch-specific prediction directory, already created.
        example_ids (tuple[str, ...]): Ordered batch/cache join keys.
        output (JointPrunerOutput | SpatialOnlyOutput): Existing one/three-head predictions.
        metadata (dict[str, str]): Checkpoint, plan, epoch and source identities.

    Returns:
        None.
    """
    for index, example_id in enumerate(example_ids):
        logits: dict[str, torch.Tensor] = {}
        if isinstance(output, (SpatialOnlyOutput, TrainingPrunerOutput)):
            logits["spatial_logits"] = cast(
                SpatialOnlyOutput | TrainingPrunerOutput, output
            ).spatial_logits[
                index
            ]  # (C,P)
        if isinstance(output, JointPrunerOutput):
            logits["joint_logits"] = output.joint_logits[index]  # (C,P)
        if isinstance(output, TrainingPrunerOutput):
            logits["temporal_logits"] = output.temporal_logits[index]  # (C,)
        tensors: dict[str, torch.Tensor] = {
            name: tensor.detach().cpu().float().contiguous()
            for name, tensor in logits.items()
        }
        tensors["patch_mask"] = (
            output.patch_mask[index].detach().cpu().contiguous()
        )  # (C,P)
        tensors["valid_cube_mask"] = (
            output.valid_cube_mask[index].detach().cpu().contiguous()
        )  # (C,)
        path: Path = (
            root / f"{hashlib.sha256(example_id.encode()).hexdigest()}.safetensors"
        )
        temporary: Path = path.with_suffix(".tmp")
        save_file(
            tensors, str(temporary), metadata={**metadata, "example_id": example_id}
        )
        os.replace(temporary, path)


def _finish(count: int, sums: Mapping[HeadName, float]) -> ViewLosses:
    """Convert exact sample sums into one view result.

    Args:
        count (int): Number of accumulated samples.
        sums (Mapping[HeadName, float]): Per-head loss sums.

    Returns:
        ViewLosses: Sample-mean losses.
    """
    return ViewLosses(
        count,
        sums["spatial"] / count,
        sums["temporal"] / count,
        sums["joint"] / count,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Validate one ready checkpoint and publish one atomic result.

    Args:
        argv (Sequence[str] | None): Optional explicit arguments.

    Returns:
        int: Zero after an idempotent completion.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    log: logging.Logger = setup_logger("m635.validate", args.log_file)
    validation_plan: ValidationPlan = load_plan(
        args.plan, expected_sha256=args.plan_sha256
    )
    run_plan: dict[str, object] = load_run_plan_payload(
        validation_plan.run_plan,
        expected_sha256=validation_plan.run_plan_sha256,
    )
    spatial_only: bool = validation_plan.objective == "spatial_only"
    architecture: Architecture | None = None
    pos_weights: dict[HeadName, float]
    if spatial_only:
        pos_weights = _spatial_plan_values(run_plan)
    else:
        architecture, pos_weights = _plan_values(run_plan)
    heads: tuple[HeadName, ...] = ("spatial",) if spatial_only else HEAD_NAMES
    source_kind: SourceKind = source_kind_from_plan(run_plan)
    vision_prefix_depth: int = vision_prefix_depth_from_plan(run_plan)
    assume_no_patch_padding: bool = source_kind == "m49_text_so400m"
    epoch: int
    step: int
    checkpoint: Path
    epoch, step, checkpoint = _ready_marker(
        args.marker, validation_plan.run_plan_sha256
    )
    if epoch != args.epoch:
        raise RuntimeError("M6.3.4 marker epoch differs from the requested epoch")
    model_path: Path = checkpoint / "model.safetensors"
    model_sha256: str = file_sha256(model_path)
    predictions_root: Path = args.output.with_suffix(".logits")
    prediction_metadata: dict[str, str] = {
        "epoch": str(epoch),
        "step": str(step),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_model_sha256": model_sha256,
        "run_plan_sha256": validation_plan.run_plan_sha256,
        "validation_plan_sha256": validation_plan.plan_sha256,
        "validation_source_manifest_sha256": args.validation_source_sha256,
    }
    if spatial_only:
        prediction_metadata["objective"] = "spatial_only"
    if args.output.exists():
        existing: ValidationResult | SpatialValidationResult = (
            load_spatial_result(args.output)
            if spatial_only
            else load_result(args.output)
        )
        if (
            existing.epoch != epoch
            or existing.run_plan_sha256 != validation_plan.run_plan_sha256
            or existing.checkpoint_model_sha256 != model_sha256
            or existing.validation_plan_sha256 != validation_plan.plan_sha256
            or existing.validation_source_manifest_sha256
            != args.validation_source_sha256
        ):
            raise RuntimeError(
                "existing validation result belongs to another checkpoint"
            )
        if epoch > 0:
            prediction_manifest: dict[str, object] = json.loads(
                (predictions_root / "manifest.json").read_text()
            )
            if (
                prediction_manifest["metadata"] != prediction_metadata
                or prediction_manifest["sample_count"] != existing.all_view.sample_count
            ):
                raise RuntimeError("saved logits belong to another validation")
        log.info("validation already complete: %s", args.output)
        report(100.0)
        return 0

    all_labels: LabelView = load_label_view(
        validation_plan.labels_dir,
        expected_manifest_sha256=validation_plan.labels_sha256,
        view="all_s",
    )
    temporal_labels: LabelView = load_label_view(
        validation_plan.labels_dir,
        expected_manifest_sha256=validation_plan.labels_sha256,
        view="temporal_s",
    )
    all_population: ViewPopulation = view_population(all_labels)
    temporal_population: ViewPopulation = view_population(temporal_labels)
    temporal_ids: frozenset[str] = frozenset(temporal_population.base_context_ids)
    if not frozenset(temporal_population.example_ids) < frozenset(
        all_population.example_ids
    ) or not temporal_ids < frozenset(all_population.base_context_ids):
        raise RuntimeError("temporal_s must be a proper subset of all_s")
    all_examples_sha256: str = hashlib.sha256(
        canonical_json(list(all_population.example_ids)).encode("utf-8")
    ).hexdigest()
    temporal_contexts_sha256: str = hashlib.sha256(
        canonical_json(list(temporal_population.base_context_ids)).encode("utf-8")
    ).hexdigest()
    if (
        all_examples_sha256 != validation_plan.all_examples_sha256
        or temporal_contexts_sha256 != validation_plan.temporal_contexts_sha256
    ):
        raise RuntimeError("validation population differs from its frozen plan")

    vision: FrozenFeatureStore = _feature_store(
        validation_plan.vision_cache,
        manifest_sha256=validation_plan.vision_cache_sha256,
        kind="vision",
        labels=all_labels,
        m41_contract_sha256=validation_plan.m41_contract_sha256,
        vision_prefix_depth=vision_prefix_depth,
    )
    text: FrozenFeatureStore = _feature_store(
        validation_plan.text_cache,
        manifest_sha256=validation_plan.text_cache_sha256,
        kind="text",
        labels=all_labels,
        m41_contract_sha256=validation_plan.m41_contract_sha256,
    )
    dataset: RelevanceDataset = RelevanceDataset(all_labels, vision, text)
    if epoch > 0:
        predictions_root.mkdir(parents=True, exist_ok=True)
    loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=partial(
            collate_relevance, assume_no_patch_padding=assume_no_patch_padding
        ),
    )

    device: torch.device = torch.device("cuda")
    module: RelevanceTrainingModule | SpatialOnlyTrainingModule
    if spatial_only:
        spatial_candidate: SpatialOnlyPruner = load_spatial_only_pruner(
            validation_plan.m41_export_dir,
            expected_contract_sha256=validation_plan.m41_contract_sha256,
            device=device,
            vision_prefix_depth=vision_prefix_depth,
            assume_no_patch_padding=assume_no_patch_padding,
        )
        module = SpatialOnlyTrainingModule(
            spatial_candidate,
            pos_weight=pos_weights["spatial"],
            activation_checkpointing=False,
        )
    else:
        assert architecture is not None
        candidate: OneTimeAddbackTrainingPruner | EveryLayerAddbackTrainingPruner = (
            load_initialized_candidate(
                validation_plan.candidate_dir,
                expected_directory_sha256=validation_plan.candidate_sha256,
                m41_export_dir=validation_plan.m41_export_dir,
                expected_m41_contract_sha256=validation_plan.m41_contract_sha256,
                architecture=architecture,
                device=device,
                source_kind=source_kind,
                assume_no_patch_padding=assume_no_patch_padding,
                vision_prefix_depth=vision_prefix_depth,
            )
        )
        module = RelevanceTrainingModule(
            candidate, pos_weights=pos_weights, activation_checkpointing=False
        )
    state: dict[str, torch.Tensor] = load_file(model_path, device="cpu")
    module.load_state_dict(state, strict=True)
    module.requires_grad_(False)
    module.eval()

    # Rows are all/temporal; columns are count followed by actual trained heads. Keeping
    # every reduction here avoids six scalar device synchronizations per batch.
    totals: torch.Tensor = torch.zeros(  # (2,1+H), H = number of trained heads
        (2, 1 + len(heads)), device=device, dtype=torch.float64
    )
    progress_stride: int = max(
        1, (len(loader) + MAX_PROGRESS_UPDATES - 1) // MAX_PROGRESS_UPDATES
    )
    offset: int = 0
    with torch.inference_mode():
        for batch_index, cpu_batch in enumerate(loader, start=1):
            batch: dict[str, torch.Tensor] = {
                name: tensor.to(device, non_blocking=True)
                for name, tensor in cpu_batch.items()
            }
            size: int = batch["vision"].shape[0]
            batch_ids: tuple[str, ...] = all_population.context_ids[
                offset : offset + size
            ]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses: dict[HeadName, torch.Tensor]
                predictions: TrainingPrunerOutput | SpatialOnlyOutput
                if spatial_only:
                    losses, predictions = _spatial_sample_losses(
                        cast(SpatialOnlyTrainingModule, module), batch, pos_weights
                    )
                else:
                    losses, predictions = _sample_losses(
                        cast(RelevanceTrainingModule, module), batch, pos_weights
                    )
            if epoch > 0:
                _save_predictions(
                    predictions_root,
                    all_population.example_ids[offset : offset + size],
                    predictions,
                    prediction_metadata,
                )
            temporal_mask: torch.Tensor = torch.tensor(
                [context_id in temporal_ids for context_id in batch_ids],
                device=device,
                dtype=torch.bool,
            )  # (B,)
            totals[0, 0] += size
            totals[1, 0] += temporal_mask.sum()
            for head_index, head in enumerate(heads, start=1):
                totals[0, head_index] += losses[head].sum()
                totals[1, head_index] += losses[head][temporal_mask].sum()
            offset += size
            if batch_index % progress_stride == 0 or offset == len(dataset):
                report(
                    100.0 * offset / len(dataset),
                    progress_total=(offset, len(dataset)),
                )

    # Loss accumulators synchronize once; raw-logit exports copy each batch.
    host_totals: list[list[float]] = totals.cpu().tolist()

    def view_losses(view_index: int) -> ViewLosses | SpatialViewLosses:
        """Convert one synchronized accumulator row to sample means.

        Args:
            view_index (int): Zero for all samples, one for temporal samples.

        Returns:
            ViewLosses | SpatialViewLosses: Actual trained-head sample-mean losses.
        """
        values: list[float] = host_totals[view_index]
        if spatial_only:
            return SpatialViewLosses(int(values[0]), values[1] / values[0])
        sums: dict[HeadName, float] = {
            head: values[index] for index, head in enumerate(HEAD_NAMES, start=1)
        }
        return _finish(int(values[0]), sums)

    result: ValidationResult | SpatialValidationResult
    if spatial_only:
        result = SpatialValidationResult(
            epoch=epoch,
            step=step,
            run_plan_sha256=validation_plan.run_plan_sha256,
            checkpoint=str(checkpoint.resolve()),
            checkpoint_model_sha256=model_sha256,
            validation_plan=str(args.plan.resolve()),
            validation_plan_sha256=validation_plan.plan_sha256,
            validation_source_manifest_sha256=args.validation_source_sha256,
            all_view=cast(SpatialViewLosses, view_losses(0)),
            temporal_view=cast(SpatialViewLosses, view_losses(1)),
        )
    else:
        result = ValidationResult(
            epoch=epoch,
            step=step,
            run_plan_sha256=validation_plan.run_plan_sha256,
            checkpoint=str(checkpoint.resolve()),
            checkpoint_model_sha256=model_sha256,
            validation_plan=str(args.plan.resolve()),
            validation_plan_sha256=validation_plan.plan_sha256,
            validation_source_manifest_sha256=args.validation_source_sha256,
            all_view=cast(ViewLosses, view_losses(0)),
            temporal_view=cast(ViewLosses, view_losses(1)),
        )
    if epoch > 0:
        atomic_write_text(
            predictions_root / "manifest.json",
            canonical_json(
                {
                    "schema_version": (
                        "m635-spatial-pruner-logits-v1"
                        if spatial_only
                        else "m635-pruner-logits-v1"
                    ),
                    "metadata": prediction_metadata,
                    "example_ids": list(all_population.example_ids),
                    "sample_count": len(dataset),
                    "logits_dtype": "float32",
                }
            )
            + "\n",
        )
    publish_result(args.output, result)
    log.info("published epoch=%d validation=%s", epoch, args.output)
    report(100.0, progress_total=(len(dataset), len(dataset)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
