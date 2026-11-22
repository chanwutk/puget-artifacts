"""The paper’s three training objectives on prepared batches."""

from __future__ import annotations

import math
from typing import Mapping, cast

import torch
import torch.distributed as dist
from torch import nn

from ._preference import SpatialTemporalOutput, SpatialTemporalPruner
from puget.model.spatial._layers import PrunerHead
from puget.model.common._types import QueryStates, TextFeatures, VisionFeatures
from puget.model.temporal._only import TemporalFrameOutput, TemporalOnlyPruner
from puget.model.common._video import EncodedText, SpatialEncoding, TemporalPrunerBatch

from ._checkpointing import _checkpoint_bound_method, _checkpoint_module
from .spatial_loss import masked_bce_per_sample
from .video_loss import sample_normalized_weighted_bce

HEADS = ("spatial", "temporal")


class HeadStage(nn.Module):
    """Stage-1 composition containing only the trainable pruner head.

    Attributes:
        head (PrunerHead): Adapter, queries, prompt/patch blocks, and score MLP.
    """

    def __init__(self, head: PrunerHead) -> None:
        """Attach the head without either frozen pretrained tower.

        Args:
            head (PrunerHead): Newly initialized or promoted head.
        """
        super().__init__()
        self.head: PrunerHead = head

    def forward(
        self,
        vision_features: VisionFeatures,
        text_features: TextFeatures,
    ) -> torch.Tensor:
        """Score cached vision features using cached text features.

        Args:
            vision_features (VisionFeatures): Cached image-tower output.
            text_features (TextFeatures): Cached text-tower output.

        Returns:
            torch.Tensor: Raw patch logits of shape ``(B, P)``.
        """
        queries: QueryStates = self.head.encode_query(text_features)
        return self.head.score_from_query(vision_features, queries)


class SpatialTrainingModule(nn.Module):
    """Train the spatial head from frozen SigLIP2 features and patch labels."""

    def __init__(self, model: HeadStage, *, pos_weight: float):
        super().__init__()
        self.model = model
        self.pos_weight = pos_weight

    def forward(self, vision_features, text_features, target_spatial):
        logits = self.model(vision_features, text_features)
        loss = masked_bce_per_sample(logits, target_spatial, vision_features.attention_mask,
                                     pos_weight=self.pos_weight)
        return {"loss": loss.mean()}


class TemporalTrainingModule(nn.Module):
    """Apply one sample-normalized frame BCE without any patch scorer execution.

    Attributes:
        model (TemporalOnlyPruner): Frozen spatial backbone plus temporal predictor.
        pos_weight (float): Training-derived, sample-normalized class weight.
    """

    def __init__(
        self,
        model: TemporalOnlyPruner,
        *,
        pos_weight: float,
        activation_checkpointing: bool = True,
    ) -> None:
        """Bind frame supervision and optionally checkpoint active temporal work.

        Args:
            model (TemporalOnlyPruner): Newly initialized temporal-only model.
            pos_weight (float): Positive finite BCE weight from the training set.
            activation_checkpointing (bool): Recompute only trainable components.
        Returns:
            None.
        Raises:
            ValueError: The positive class weight is invalid.
        """
        super().__init__()
        if not math.isfinite(pos_weight) or pos_weight <= 0:
            raise ValueError("pos_weight must be positive and finite")
        self.model: TemporalOnlyPruner = model
        self.pos_weight: float = pos_weight
        if activation_checkpointing:
            _checkpoint_module(model.source.temporal_prompt)
            for block in model.source.temporal_blocks:
                _checkpoint_module(block)

    def forward(self, **inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        batch = TemporalPrunerBatch(
            vision_inputs=inputs["vision"],
            text_inputs=inputs["text"],
            patch_mask=inputs["patch_mask"],
            frame_timestamps=inputs["timestamps"],
            spatial_shapes=inputs.get("spatial_shapes"),
            text_attention_mask=inputs["text_mask"],
            all_patches_valid=True,
        )
        return self._loss(self.model(batch), inputs["target_frame_muse"])

    def _loss(self, output, targets):
        loss = sample_normalized_weighted_bce(
            output.temporal_logits, targets, output.valid_frame_mask,
            pos_weight=self.pos_weight,
        ).mean()
        return {"loss": loss}


class TowerCachedTemporalTrainingModule(TemporalTrainingModule):
    """Reuse complete vision and text features and compute the spatial taps live."""

    def forward(self, **inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        vision, text = inputs["vision"], inputs["text"]
        batch = TemporalPrunerBatch(
            vision, text, inputs["patch_mask"], inputs["timestamps"],
            text_attention_mask=inputs["text_mask"], all_patches_valid=True,
        )
        _, summaries, _ = self.model.source.summarize_tower_outputs(
            batch, SpatialEncoding(vision, vision), EncodedText(text, inputs["text_mask"]),
            finish_spatial=False,
        )
        output = self.model.forward_summaries(
            torch.stack(summaries, dim=1), text, inputs["timestamps"],
            inputs["valid_frame_mask"], inputs["text_mask"],
        )
        return self._loss(output, inputs["target_frame_muse"])


class CachedTemporalTrainingModule(TemporalTrainingModule):
    """Reuse the full state dict/optimizer while bypassing frozen spatial execution.

    Attributes:
        model (TemporalOnlyPruner): Frozen E10 state and active temporal predictor.
        pos_weight (float): Training weight from selected V2 frame targets.
    """

    def forward(self, **inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Calculate frame BCE from frozen means and verified frame labels.

        Args:
            **inputs (torch.Tensor): Unpadded summary/text tensors and frame target.
        Returns:
            dict[str, torch.Tensor]: Scalar frame BCE for HF Trainer.
        Requirements:
            Producers authenticate E10, question/choices, geometry, timestamps
            and native dtypes. Targets are requested frames, not tested cube ORs.
        """
        output: TemporalFrameOutput = self.model.forward_summaries(
            inputs["summaries"],
            inputs["text"],
            inputs["timestamps"],
            inputs["valid_frame_mask"],
            inputs["text_mask"],
        )
        return self._loss(output, inputs["target_frame_muse"])


def collate_summaries(
    samples: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Add a batch dimension as views, never allocate a padded summary canvas.

    Args:
        samples (list[dict[str, torch.Tensor]]): One unpadded cached example.
    Returns:
        dict[str, torch.Tensor]: Batch-first cache tensors and frame targets.
    Raises:
        ValueError: Microbatch differs from the fixed one-video contract.
    """
    if len(samples) != 1:
        raise ValueError("Temporal pretraining on cached summaries requires microbatch size one")
    return {name: tensor.unsqueeze(0) for name, tensor in samples[0].items()}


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
            for block in model.source.adapter.head.prompt_blocks:
                _checkpoint_module(block)
            _checkpoint_bound_method(model, "_spatial_layer")
            _checkpoint_module(model.source.spatial_head)
            _checkpoint_module(model.source.temporal_prompt)
            for block in model.source.temporal_blocks:
                _checkpoint_module(block)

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



def _no_decay_parameter_ids(module: nn.Module) -> set[int]:
    """Collect bias and normalization parameter identities.

    Args:
        module (nn.Module): Stage composition.

    Returns:
        set[int]: Object identities that receive zero AdamW decay.
    """
    result: set[int] = set()
    normalization_types: tuple[type[nn.Module], ...] = (
        nn.LayerNorm,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.GroupNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
    )
    for submodule in module.modules():
        if isinstance(submodule, normalization_types):
            for parameter in submodule.parameters(recurse=False):
                result.add(id(parameter))
        bias: torch.Tensor | None = cast(
            torch.Tensor | None, getattr(submodule, "bias", None)
        )
        if isinstance(bias, torch.Tensor):
            result.add(id(bias))
    # MultiheadAttention stores packed/learned biases directly as
    # ``in_proj_bias`` and optional ``bias_k``/``bias_v`` parameters rather
    # than as child Linear modules' ``bias`` attributes.
    for name, parameter in module.named_parameters():
        leaf_name: str = name.rsplit(".", maxsplit=1)[-1]
        if "bias" in leaf_name:
            result.add(id(parameter))
    return result
