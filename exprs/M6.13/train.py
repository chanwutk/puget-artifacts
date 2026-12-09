# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""M6.13's independent or joint BCE with native HF training/checkpoint machinery."""

from __future__ import annotations

import importlib.util
import math
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import Callable, cast, Mapping, TypeAlias

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exprs/M6.5"))
import m65  # noqa: E402,F401 -- native experiment dependency bootstrap.
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from m634.hash_utils import file_sha256  # noqa: E402
from m634.loss import sample_normalized_weighted_bce  # noqa: E402
from m634.optimizer import (  # noqa: E402
    AdamWParameterGroup,
    build_parameter_groups,
    create_adamw,
    OptimizerPeaks,
)
from m634.runtime import (  # noqa: E402
    authenticated_checkpoint_identity,
    AuthenticatedCheckpointCallback,
    collate_relevance,
    ProgressCallback,
    RelevanceTrainer,
    WallclockCheckpointCallback,
)
from m65.artifact import binding, read_bound_json  # noqa: E402
from stove.temporal_pruner import JointPrunerOutput, TemporalPrunerBatch  # noqa: E402
from stove.temporal_pruner._temporal_only import TemporalOnlyPruner  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402
from transformers import TrainingArguments  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import SpatialTemporalOutput, SpatialTemporalPruner  # noqa: E402

# The original run is initialization only: never restore its optimizer/scheduler.
INITIAL_PLAN_SHA256: str = (
    "28801d75f98e6bfb668d1e97734ea84bd9ccb4d88f3b088fa2698cb5813ef1a6"
)
# Both readouts average cells within each sample, giving equal sample/head weight.
HEADS: tuple[str, str] = ("spatial", "temporal")


def _shared(name: str) -> ModuleType:
    """Load an existing M6.11 sibling without generic Python module collisions.

    Args:
        name (str): Existing M6.11 filename without extension.
    Returns:
        ModuleType: Loaded native helper module.
    """
    path: Path = ROOT / "exprs/M6.11" / f"{name}.py"
    spec: ModuleSpec | None = importlib.util.spec_from_file_location(
        f"m613_m611_{name}", path
    )
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


legacy: ModuleType = _shared("train")


def verify_training_plan(plan: Mapping[str, object]) -> None:
    """Validate the confirmed scientific recipe and resume/source boundaries once.

    Args:
        plan (Mapping[str, object]): Digest-authenticated M6.13 run plan.
    Returns:
        None.
    Raises:
        RuntimeError: Recipe, initial model, source or class weights differ.
    """
    recipe: dict[str, float] = cast(dict[str, float], plan["training"])
    geometry: dict[str, int] = cast(dict[str, int], plan["geometry"])
    low_rate: bool = plan.get("learning_rate_variant") == "low"
    long_run: bool = plan.get("model_version") == "V3L"
    expected: dict[str, float] = {
        "spatial_learning_rate": 5e-7 if low_rate else 1e-6,
        "temporal_learning_rate": 1e-6 if low_rate else 1e-5,
        "epochs": 10 if long_run else 5,
        "warmup_ratio": 0.05 if long_run else 0.1,
        "effective_batch": 48,
    }
    initial: dict[str, object] = binding(plan, "initial_checkpoint")
    initial_plan: dict[str, object] = cast(dict[str, object], initial["source_plan"])
    masses: dict[str, dict[str, float]] = cast(
        dict[str, dict[str, float]], plan["class_masses"]
    )
    schema: object = plan.get("schema_version")
    required_heads: tuple[str, ...] = (
        ("joint",) if schema == "m613-training-plan-v2" else HEADS
    )
    if (
        schema not in ("m613-training-plan-v1", "m613-training-plan-v2")
        or (
            schema == "m613-training-plan-v2"
            and plan.get("objective") != "joint_preference_bce"
        )
        or plan.get("pooling") != "mean"
        or (long_run and not low_rate)
        or any(recipe.get(name) != value for name, value in expected.items())
        or geometry
        != {
            "nodes": 3,
            "gpus_per_node": 8,
            "world_size": 24,
            "microbatch_per_rank": 1,
            "gradient_accumulation": 2,
            "effective_batch": 48,
        }
        or initial_plan.get("sha256") != INITIAL_PLAN_SHA256
        or initial.get("run_plan_sha256") != INITIAL_PLAN_SHA256
        or any(
            not math.isfinite(masses[name]["pos_weight"])
            or masses[name]["pos_weight"] <= 0
            for name in required_heads
        )
    ):
        raise RuntimeError("M6.13 scientific recipe/initialization differs")
    for name in ("execution_source", "source_export", "data", "validation_data"):
        binding(plan, name)


def restore_model(plan: Mapping[str, object]) -> SpatialTemporalPruner:
    """Strictly inherit all trained temporal and frozen spatial E4 weights.

    Args:
        plan (Mapping[str, object]): Bound initial checkpoint and original 5E plan.
    Returns:
        SpatialTemporalPruner: Restored CPU model with the intended trainable paths.
    Raises:
        RuntimeError: Initial checkpoint/run/model identity differs.
    """
    initial: dict[str, object] = binding(plan, "initial_checkpoint")
    source_plan: dict[str, object] = cast(dict[str, object], initial["source_plan"])
    original: dict[str, object] = read_bound_json(
        Path(cast(str, source_plan["path"])), cast(str, source_plan["sha256"])
    )
    checkpoint: Path = Path(cast(str, initial["path"]))
    identity: dict[str, object] | None = authenticated_checkpoint_identity(
        checkpoint, run_plan_sha256=cast(str, initial["run_plan_sha256"])
    )
    if (
        identity is None
        or identity.get("epoch") != 4
        or identity.get("step") != 6236
        or file_sha256(checkpoint / "model.safetensors") != initial["model_sha256"]
        or original["source_export"] != plan["source_export"]
    ):
        raise RuntimeError("M6.13 requires original-Muse mean5E E4/checkpoint-6236")
    # The native validator restores the entire model.source.* state, rather
    # than the spatial-only builder option that would initialize temporal anew.
    validator: ModuleType = _shared("validate")
    restored: nn.Module = validator.restore_module(original, checkpoint)
    temporal: TemporalOnlyPruner = cast(
        TemporalOnlyPruner, restored.get_submodule("model")
    )
    return SpatialTemporalPruner(temporal.source)


class TrainingModule(nn.Module):
    """Average independently supervised spatial-cube and temporal-frame BCE.

    Attributes:
        model (SpatialTemporalPruner): Independent readout model.
        pos_weights (dict[str, float]): Fixed training-derived head class weights.
        _metrics (list[torch.Tensor]): Detached component losses until HF logs.
    """

    def __init__(
        self,
        model: SpatialTemporalPruner,
        *,
        pos_weights: Mapping[str, float],
        activation_checkpointing: bool = True,
    ) -> None:
        """Bind fixed targets/weights and the native non-reentrant checkpoint policy.

        Args:
            model (SpatialTemporalPruner): Fully restored independent-path model.
            pos_weights (Mapping[str, float]): Spatial and temporal train weights.
            activation_checkpointing (bool): Recompute expensive trainable blocks.
        Returns:
            None.
        Raises:
            ValueError: A positive class weight is invalid.
        """
        super().__init__()
        if any(not math.isfinite(pos_weights[h]) or pos_weights[h] <= 0 for h in HEADS):
            raise ValueError("positive class weights must be finite and positive")
        self.model: SpatialTemporalPruner = model
        self.pos_weights: dict[str, float] = dict(pos_weights)
        self._metrics: list[torch.Tensor] = []  # Each: (2,)
        if activation_checkpointing:
            model.enable_activation_checkpointing()

    def forward(self, **inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Calculate two sample-normalized BCEs, with no joint/fusion objective.

        Args:
            **inputs (torch.Tensor): Native prefix inputs and the two target grids.
        Returns:
            dict[str, torch.Tensor]: Scalar total and component losses for HF.
        Requirements:
            Spatial labels are ``(B,C,P)`` and temporal labels ``(B,F)``. The
            collator guarantees unpadded frames/patches and matching native clocks.
        """
        output: SpatialTemporalOutput = self.model(
            TemporalPrunerBatch(
                vision_inputs=inputs["vision"],
                text_inputs=inputs["text"],
                patch_mask=inputs["patch_mask"],
                frame_timestamps=inputs["timestamps"],
                text_attention_mask=inputs["text_mask"],
            )
        )
        spatial: torch.Tensor = sample_normalized_weighted_bce(  # ()
            output.spatial_logits,
            inputs["target_spatial"],
            output.patch_mask,
            pos_weight=self.pos_weights["spatial"],
        ).mean()
        temporal: torch.Tensor = sample_normalized_weighted_bce(  # ()
            output.temporal_logits,
            inputs["target_frame_temporal"],
            output.valid_frame_mask,
            pos_weight=self.pos_weights["temporal"],
        ).mean()
        if self.training:
            self._metrics.append(torch.stack((spatial, temporal)).detach())
        return {
            "loss": (spatial + temporal) / 2,
            "loss_spatial": spatial,
            "loss_temporal": temporal,
        }

    def step_metrics(self) -> dict[str, float]:
        """Reduce pending losses only at HF's logging boundary, then clear them.

        Returns:
            dict[str, float]: Sample/microbatch-mean component losses.
        """
        if not self._metrics:
            return {}
        means: torch.Tensor = torch.stack(self._metrics).mean(0)  # (2,)
        # HF logs on every rank; reduce here, once per window, like total loss.
        if dist.is_initialized():
            dist.all_reduce(means, op=dist.ReduceOp.SUM)
            means /= dist.get_world_size()
        values: list[float] = means.cpu().tolist()
        self._metrics.clear()
        return dict(zip((f"loss_{h}" for h in HEADS), values, strict=True))


class JointTrainingModule(nn.Module):
    """Train both independent branches through one selected joint-mask BCE.

    Attributes:
        model (SpatialTemporalPruner): Restored independent-path model.
        pos_weight (float): Fixed sample-normalized joint class weight.
        _metrics (list[torch.Tensor]): Detached joint losses until HF logs.
    """

    def __init__(
        self,
        model: SpatialTemporalPruner,
        *,
        pos_weight: float,
        activation_checkpointing: bool = True,
    ) -> None:
        """Bind the joint target weight and native checkpointing policy.

        Args:
            model (SpatialTemporalPruner): Fully restored independent-path model.
            pos_weight (float): Joint BCE positive-class weight.
            activation_checkpointing (bool): Recompute trainable blocks in backward.
        Returns:
            None.
        Raises:
            ValueError: The positive-class weight is invalid.
        """
        super().__init__()
        if not math.isfinite(pos_weight) or pos_weight <= 0:
            raise ValueError("positive class weight must be finite and positive")
        self.model: SpatialTemporalPruner = model
        self.pos_weight: float = pos_weight
        self._metrics: list[torch.Tensor] = []  # Each scalar.
        if activation_checkpointing:
            model.enable_activation_checkpointing()

    def forward(self, **inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Calculate the sole sample-normalized joint BCE objective.

        Args:
            **inputs (torch.Tensor): Native prefix inputs and joint target grid.
        Returns:
            dict[str, torch.Tensor]: Scalar loss for HF Trainer.
        """
        output: JointPrunerOutput = self.model.joint_scores(
            TemporalPrunerBatch(
                vision_inputs=inputs["vision"],
                text_inputs=inputs["text"],
                patch_mask=inputs["patch_mask"],
                frame_timestamps=inputs["timestamps"],
                text_attention_mask=inputs["text_mask"],
            )
        )
        valid: torch.Tensor = output.patch_mask & output.valid_cube_mask.unsqueeze(
            -1
        )  # (B,C,P)
        loss: torch.Tensor = sample_normalized_weighted_bce(  # ()
            output.joint_logits,
            inputs["target_joint"],
            valid,
            pos_weight=self.pos_weight,
        ).mean()
        if self.training:
            self._metrics.append(loss.detach())
        return {"loss": loss, "loss_joint": loss}

    def step_metrics(self) -> dict[str, float]:
        """Reduce pending joint losses at HF's logging boundary.

        Returns:
            dict[str, float]: Distributed microbatch-mean joint loss.
        """
        if not self._metrics:
            return {}
        mean: torch.Tensor = torch.stack(self._metrics).mean()  # ()
        if dist.is_initialized():
            dist.all_reduce(mean, op=dist.ReduceOp.SUM)
            mean /= dist.get_world_size()
        self._metrics.clear()
        return {"loss_joint": float(mean.cpu())}


# Both objectives share the inherited checkpoint and optimizer parameter names.
TrainModule: TypeAlias = TrainingModule | JointTrainingModule


class PreferenceTrainer(RelevanceTrainer):
    """Reuse native HF execution with logging for the two-head research wrapper."""

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """Persist both component losses beside HF's combined training loss.

        Args:
            logs (dict[str, float]): Native HF event metrics.
            start_time (float | None): Native HF start-time argument.
        Returns:
            None.
        """
        if "loss" in logs:
            logs = {**logs, **cast(TrainModule, self.model).step_metrics()}
        super().log(logs, start_time)


def parameter_groups(
    module: TrainModule, peaks: OptimizerPeaks
) -> list[AdamWParameterGroup]:
    """Reuse inherited/new-path LR roles and HF query/norm/bias decay exclusions.

    Args:
        module (TrainModule): Restored independent spatial/temporal model.
        peaks (OptimizerPeaks): Authenticated spatial and temporal peak rates.
    Returns:
        list[AdamWParameterGroup]: Trainable pruner groups without tower tensors.
    """
    groups: list[AdamWParameterGroup] = build_parameter_groups(
        module.model.source, peaks
    )
    for group in groups:
        group["param_names"] = tuple(f"model.source.{n}" for n in group["param_names"])
    return groups


def build_trainer(
    module: TrainModule,
    dataset: Dataset[dict[str, torch.Tensor]],
    args: TrainingArguments,
    *,
    peaks: OptimizerPeaks,
    run_plan_sha256: str,
) -> tuple[PreferenceTrainer, AuthenticatedCheckpointCallback]:
    """Use HF DDP/AdamW/resume and existing epoch/15-minute checkpoint callbacks.

    Args:
        module (TrainModule): Both supervised paths and fixed class weights.
        dataset (Dataset[dict[str, torch.Tensor]]): Authenticated native cache rows.
        args (TrainingArguments): Existing BF16/no-compile/microbatch-one recipe.
        peaks (OptimizerPeaks): Authenticated spatial and temporal peak rates.
        run_plan_sha256 (str): New experiment's data/model/recipe identity.
    Returns:
        tuple[PreferenceTrainer, AuthenticatedCheckpointCallback]: Configured trainer.
    """
    from functools import partial

    callback: AuthenticatedCheckpointCallback = AuthenticatedCheckpointCallback(
        Path(cast(str, args.output_dir)),
        run_plan_sha256=run_plan_sha256,
        validation_ready=True,
    )
    trainer: PreferenceTrainer = PreferenceTrainer(
        model=module,
        args=args,
        train_dataset=dataset,
        data_collator=partial(collate_relevance, assume_no_patch_padding=True),
        callbacks=[ProgressCallback(), callback, WallclockCheckpointCallback()],
        optimizers=(create_adamw(parameter_groups(module, peaks)), None),
    )
    return trainer, callback


# Keep native HF scheduling and complete-state auto-resume instead of another loop.
training_arguments: Callable[..., TrainingArguments] = legacy.training_arguments
run_training: Callable[[RelevanceTrainer, AuthenticatedCheckpointCallback], None] = (
    legacy.run_training
)
