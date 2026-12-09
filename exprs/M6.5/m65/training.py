# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""M6.3 model reuse with Qwen-verified, branch-dependent supervision."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast, Literal

import torch
from m634.candidate import prepare_candidate_for_training
from m634.hash_utils import file_sha256
from m634.loss import sample_normalized_weighted_bce
from m634.runtime import (
    authenticated_checkpoint_identity,
    collate_relevance,
    RelevanceDataset,
    RelevanceTrainingModule,
    require_checkpoint_model_state,
)
from m634.schema import HEAD_NAMES, HeadName
from m634.spatial_only import (
    load_spatial_only_pruner,
    SpatialOnlyPruner,
    SpatialOnlyTrainingModule,
)
from safetensors.torch import load_file
from stove.temporal_pruner import (
    EveryLayerAddbackPruner,
    EveryLayerAddbackTrainingPruner,
    JointPrunerOutput,
    TemporalPrunerBatch,
)
from stove.temporal_pruner._m41 import M41TemporalPromptEncoder

from .labels import VerifiedLabelView


def load_spatial_teacher(
    checkpoint_dir: Path,
    *,
    expected_run_plan_sha256: str,
    expected_model_sha256: str,
    m41_export_dir: Path,
    expected_contract_sha256: str,
    device: torch.device,
) -> SpatialOnlyPruner:
    """Restore only trained V2s-no-temp weights, never its optimizer or RNG.

    Args:
        checkpoint_dir (Path): Explicitly selected completed parent checkpoint.
        expected_run_plan_sha256 (str): Pinned parent training-plan identity.
        expected_model_sha256 (str): Pinned checkpoint model bytes.
        m41_export_dir (Path): Original M4.9 Text S1 source wrapper.
        expected_contract_sha256 (str): Pinned original source contract.
        device (torch.device): Caller-owned execution device.

    Returns:
        SpatialOnlyPruner: Trained adapter, vision/text suffixes and spatial MLP.

    Raises:
        RuntimeError: Parent completion, model bytes or tensor inventory differs.
    """
    identity: dict[str, object] | None = authenticated_checkpoint_identity(
        checkpoint_dir, run_plan_sha256=expected_run_plan_sha256
    )
    model_path: Path = checkpoint_dir / "model.safetensors"
    if (
        identity is None
        or model_path.is_symlink()
        or not model_path.is_file()
        or file_sha256(model_path) != expected_model_sha256
    ):
        raise RuntimeError("M6.5 parent checkpoint identity or model digest differs")
    model: SpatialOnlyPruner = load_spatial_only_pruner(
        m41_export_dir,
        expected_contract_sha256=expected_contract_sha256,
        device=torch.device("cpu"),
        vision_prefix_depth=6,
        assume_no_patch_padding=True,
    )
    # HF saves the complete training wrapper under model.*, including both live
    # tower suffixes. Strict restoration prevents accidentally using S1 tails.
    wrapper: SpatialOnlyTrainingModule = SpatialOnlyTrainingModule(
        model, pos_weight=1.0, activation_checkpointing=False
    )
    require_checkpoint_model_state(checkpoint_dir, wrapper)
    state: dict[str, torch.Tensor] = load_file(model_path, device="cpu")
    wrapper.load_state_dict(state, strict=True)
    del state, wrapper
    prepare_candidate_for_training(model, device=device)
    return model


def extend_spatial_teacher(
    teacher: SpatialOnlyPruner,
    *,
    num_heads: int = 12,
    frame_summary: Literal["mean", "attention"] = "mean",
) -> EveryLayerAddbackTrainingPruner:
    """Add M6.3 temporal modules while preserving initial spatial/joint logits.

    Args:
        teacher (SpatialOnlyPruner): Restored parent weights; ownership transfers.
        num_heads (int): Temporal attention heads, twelve in the real model.
        frame_summary (Literal["mean", "attention"]): Per-frame pooler; the
            default mean preserves existing models and checkpoint keys.

    Returns:
        EveryLayerAddbackTrainingPruner: Independent copied prompt/head weights,
            random new temporal modules and exactly zero residual gates.
    """
    return EveryLayerAddbackTrainingPruner(
        adapter=teacher.adapter,
        text_tail=teacher.text_tail,
        spatial_head=copy.deepcopy(teacher.spatial_head),
        joint_head=copy.deepcopy(teacher.spatial_head),
        temporal_prompt=M41TemporalPromptEncoder(teacher.adapter.head),
        hidden_size=teacher.adapter.hidden_size,
        depth=teacher.adapter.depth,
        temporal_query_count=16,
        num_heads=num_heads,
        frame_summary=frame_summary,
    )


def extend_joint_teacher(
    teacher: SpatialOnlyPruner, *, num_heads: int = 12
) -> EveryLayerAddbackPruner:
    """Add temporal conditioning without allocating auxiliary score heads.

    Args:
        teacher (SpatialOnlyPruner): Original spatial weights; ownership transfers.
        num_heads (int): Temporal attention heads, twelve for the real model.

    Returns:
        EveryLayerAddbackPruner: One joint score head, fresh temporal modules and
            zero gates; initial joint logits equal the spatial teacher.
    """
    return EveryLayerAddbackPruner(
        adapter=teacher.adapter,
        text_tail=teacher.text_tail,
        joint_head=teacher.spatial_head,
        temporal_prompt=M41TemporalPromptEncoder(teacher.adapter.head),
        hidden_size=teacher.adapter.hidden_size,
        depth=teacher.adapter.depth,
        temporal_query_count=16,
        num_heads=num_heads,
    )


def verified_loss(
    logits: Mapping[HeadName, torch.Tensor],
    targets: Mapping[HeadName, torch.Tensor],
    valid_masks: Mapping[HeadName, torch.Tensor],
    pos_weights: Mapping[HeadName, float],
    supervise_temporal: torch.Tensor,
    *,
    sum_heads: bool = False,
) -> tuple[torch.Tensor, dict[HeadName, torch.Tensor]]:
    """Use V2's conditional BCE mean or V3's unconditional three-head sum.

    Args:
        logits (Mapping[HeadName, torch.Tensor]): Spatial/joint ``(B,C,P)`` and
            temporal ``(B,C)`` raw logits.
        targets (Mapping[HeadName, torch.Tensor]): Matching binary targets.
        valid_masks (Mapping[HeadName, torch.Tensor]): Matching real-cell masks.
        pos_weights (Mapping[HeadName, float]): Frozen selected-view class weights.
        supervise_temporal (torch.Tensor): Active time rows ``(B,)``; V2 temporal
            winners, or all V3 rows. Ignored when ``sum_heads=True``.
        sum_heads (bool): V3 sums all three losses for every sample, ignoring
            branch flags; defaults to the unchanged conditional mean.

    Returns:
        tuple[torch.Tensor, dict[HeadName, torch.Tensor]]: Batch-mean combined
            loss and batch-mean head diagnostics; V2 inactive time rows are zero.

    Requirements:
        Spatial/joint heads have real cells in every row. Temporal cube validity
        also has real cells per row. Only V2's inactive time targets may be NaN;
        V3 requires finite binary temporal targets for every row.
        Caller authenticates shapes, binary valid targets and positive weights.
    """
    per_sample: dict[HeadName, torch.Tensor] = {}
    for head in HEAD_NAMES:
        active: torch.Tensor = valid_masks[head]  # (B,C,P) or (B,C)
        if head == "temporal" and not sum_heads:
            active = active & supervise_temporal[:, None]  # (B,C)
        # Mask BEFORE BCE, not by multiplying NaN losses afterward. Keep the
        # original cube validity as denominator so inactive rows do not divide0.
        safe_logits: torch.Tensor = torch.where(active, logits[head], 0.0)  # (B,...)
        safe_target: torch.Tensor = torch.where(active, targets[head], 0.0)  # (B,...)
        values: torch.Tensor = sample_normalized_weighted_bce(  # (B,)
            safe_logits,
            safe_target,
            valid_masks[head],
            pos_weight=pos_weights[head],
        )
        if head == "temporal" and not sum_heads:
            values = values.masked_fill(~supervise_temporal, 0.0)  # (B,)
        per_sample[head] = values
    combined: torch.Tensor = (  # (B,)
        per_sample["spatial"] + per_sample["joint"] + per_sample["temporal"]
    )
    if not sum_heads:
        combined = combined / (2.0 + supervise_temporal.float())  # (B,)
    return combined.mean(), {head: value.mean() for head, value in per_sample.items()}


class VerifiedTrainingModule(RelevanceTrainingModule):
    """Reuse M6.3's model/checkpoint policy with verified per-row losses.

    Attributes:
        model (EveryLayerAddbackPruner): Single-head model or legacy three-head subclass.
        pos_weights (dict[HeadName, float]): Verified selected-view class weights.
        joint_only (bool): Skip clean spatial replay and both auxiliary heads.
        sum_heads (bool): Use V3's unconditional three-head sum.
    """

    model: EveryLayerAddbackPruner

    def __init__(
        self,
        model: EveryLayerAddbackPruner,
        *,
        pos_weights: Mapping[HeadName, float],
        activation_checkpointing: bool = True,
        joint_only: bool = False,
        sum_heads: bool = False,
    ) -> None:
        """Bind the objective without changing full-model checkpoint ownership.

        Args:
            model (EveryLayerAddbackPruner): Temporal candidate with one or three heads.
            pos_weights (Mapping[HeadName, float]): Frozen training class weights.
            activation_checkpointing (bool): Recompute aligned layers in backward.
            joint_only (bool): Train only the deployment path; defaults to false.
            sum_heads (bool): Sum all three head losses; defaults to false.

        Returns:
            None.

        Raises:
            ValueError: The single-head inference model requests auxiliary losses.
        """
        super().__init__(
            model,
            pos_weights=pos_weights,
            activation_checkpointing=activation_checkpointing,
        )
        self.joint_only: bool = joint_only
        self.sum_heads: bool = sum_heads
        if joint_only and sum_heads:
            raise ValueError("joint-only and three-head sum are different objectives")
        if type(model) is EveryLayerAddbackPruner and not joint_only:
            raise ValueError("single-head temporal model requires joint-only training")
        if joint_only and isinstance(model, EveryLayerAddbackTrainingPruner):
            # Retain auxiliary tensors for future extensions, but exclude them
            # from AdamW and never execute their heads or gate-off replay.
            model.spatial_head.requires_grad_(False)
            model.temporal_head.requires_grad_(False)

    def forward(self, **inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute joint-only, conditional mean, or V3's unconditional head sum.

        Args:
            **inputs (torch.Tensor): M6.3 cached input/target tensors plus the
                boolean ``supervise_temporal`` vector ``(B,)``.

        Returns:
            dict[str, torch.Tensor]: HF Trainer's scalar loss output.
        """
        if self.joint_only:
            # Calling the inherited inference implementation keeps the same
            # conditioned layers/checkpointing without the training replay pass.
            output: JointPrunerOutput = EveryLayerAddbackPruner.forward(
                self.model,
                TemporalPrunerBatch(
                    vision_inputs=inputs["vision"],
                    text_inputs=inputs["text"],
                    patch_mask=inputs["patch_mask"],
                    frame_timestamps=inputs["timestamps"],
                    text_attention_mask=inputs["text_mask"],
                ),
            )
            valid: torch.Tensor = inputs["valid_patches"] & output.patch_mask  # (B,C,P)
            loss: torch.Tensor = sample_normalized_weighted_bce(  # ()
                output.joint_logits,
                inputs["target_joint"],
                valid,
                pos_weight=self.pos_weights["joint"],
            ).mean()
            value: float = float(loss.detach().cpu())
            self._metric_steps += 1
            self._metric_loss += value
            self._metric_heads["joint"] += value
            return {"loss": loss}
        spatial, temporal, joint, cube_mask, cube_patch_mask = self._candidate_forward(
            inputs["vision"],
            inputs["text"],
            inputs["patch_mask"],
            inputs["timestamps"],
            inputs["text_mask"],
        )
        patch_valid: torch.Tensor = inputs["valid_patches"] & cube_patch_mask  # (B,C,P)
        total: torch.Tensor  # ()
        heads: dict[HeadName, torch.Tensor]
        total, heads = verified_loss(
            {"spatial": spatial, "temporal": temporal, "joint": joint},
            {head: inputs[f"target_{head}"] for head in HEAD_NAMES},
            {"spatial": patch_valid, "temporal": cube_mask, "joint": patch_valid},
            self.pos_weights,
            inputs["supervise_temporal"],
            sum_heads=self.sum_heads,
        )
        self._record_metrics(total, heads)
        return {"loss": total}

    def step_metrics(self, *, reset: bool = False) -> dict[str, float]:
        """Report only active losses, preserving the combined metric name.

        Args:
            reset (bool): Clear the logging window after reading it.

        Returns:
            dict[str, float]: Combined and active-head diagnostics.
        """
        metrics: dict[str, float] = super().step_metrics(reset=reset)
        if "loss_three_head" in metrics:
            metrics["loss_combined"] = metrics.pop("loss_three_head")
        if self.joint_only:
            metrics.pop("loss_spatial", None)
            metrics.pop("loss_temporal", None)
        return metrics


def collate_verified(
    samples: Sequence[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Reuse the no-padding V2s collator and preserve branch flags.

    Args:
        samples (Sequence[dict[str, torch.Tensor]]): Nonempty verified rows.

    Returns:
        dict[str, torch.Tensor]: Existing input tensors plus branch flags ``(B,)``.

    Requirements:
        V2s uses exactly one video per local forward; the training-plan topology
        check rejects larger microbatches before any model setup.
    """
    return collate_relevance(samples, assume_no_patch_padding=True)


class VerifiedDataset(RelevanceDataset):
    """Join verified labels to unchanged V2s caches with one extra branch flag.

    Attributes:
        labels (VerifiedLabelView): Original cache identities, updated targets.
    """

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Append the selected branch without loading any reference model.

        Args:
            index (int): Verified selected row index.

        Returns:
            dict[str, torch.Tensor]: Cached inputs, verified targets and scalar flag.
        """
        output: dict[str, torch.Tensor] = super().__getitem__(index)
        labels: VerifiedLabelView = cast(VerifiedLabelView, self.labels)
        output["supervise_temporal"] = torch.tensor(  # ()
            labels.supervise_temporal[index], dtype=torch.bool
        )
        return output
