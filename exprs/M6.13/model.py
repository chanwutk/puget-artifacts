# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Independent M6.13 spatial/temporal heads with detached per-layer frame taps.

Shapes use B videos, F frames, P patches, H channels and C=F/2 cubes. The
inherited towers are frozen; only spatial BCE updates the spatial Q-Former.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from stove.temporal_pruner._activation_checkpointing import (
    _checkpoint_bound_method,
    _checkpoint_module,
)
from stove.temporal_pruner._m41 import M41SpatialCore
from stove.temporal_pruner._model import (
    _compact_text,
    _TemporalPrunerBase,
    _Timing,
    EncodedText,
    JointPrunerOutput,
    SpatialEncoding,
    TemporalPrunerBatch,
)
from stove.temporal_pruner._scorer_fusion import ScorerFusionTrainingPruner
from stove.temporal_pruner._separate_product import probability_product_logits
from torch import nn


@dataclass(frozen=True)
class SpatialTemporalOutput:
    """Separate logits on their supervised spatial-cube and temporal-frame grids.

    Attributes:
        spatial_logits (torch.Tensor): Spatial cube-patch logits ``(B,C,P)``.
        temporal_logits (torch.Tensor): Temporal frame logits ``(B,F)``.
        patch_mask (torch.Tensor): Real cube-patch cells ``(B,C,P)``.
        valid_frame_mask (torch.Tensor): Real frame cells ``(B,F)``.
    """

    spatial_logits: torch.Tensor  # (B,C,P)
    temporal_logits: torch.Tensor  # (B,F)
    patch_mask: torch.Tensor  # (B,C,P)
    valid_frame_mask: torch.Tensor  # (B,F)


class SpatialTemporalPruner(nn.Module):
    """Continue both trained readouts without temporal gradients into spatial work.

    Attributes:
        source (ScorerFusionTrainingPruner): Fully restored M6.11 E4 components.
    """

    def __init__(self, source: ScorerFusionTrainingPruner) -> None:
        """Retain all restored values and enable only the two supervised paths.

        Args:
            source (ScorerFusionTrainingPruner): Full original-Muse mean5E E4 state.
        Returns:
            None.
        Requirements:
            Restore the complete source before construction. No new temporal
            module or scorer is initialized; the unused M6.9 fusion stays frozen.
        """
        super().__init__()
        self.source: ScorerFusionTrainingPruner = source.requires_grad_(False)
        core: M41SpatialCore = cast(
            M41SpatialCore, source.adapter.get_submodule("head")
        )
        core.requires_grad_(True)
        source.spatial_head.requires_grad_(True)
        for module in (
            source.temporal_prompt,
            source.position,
            source.temporal_blocks,
            source.temporal_head,
        ):
            module.requires_grad_(True)
        source.temporal_queries.requires_grad_(True)
        # Neither path consumes the last prompt block's updated text. Avoid
        # registering unused trainable parameters with DDP's fixed graph.
        for last in (core.prompt_blocks[-1], source.temporal_prompt.prompt_blocks[-1]):
            last.get_submodule("text_ffn").requires_grad_(False)
            last.get_submodule("text_ffn_layernorm").requires_grad_(False)
        self.train()

    def train(self, mode: bool = True) -> SpatialTemporalPruner:
        """Train the two Q-Former/readout paths while keeping both towers in eval.

        Args:
            mode (bool): Requested training mode.
        Returns:
            SpatialTemporalPruner: This model in the requested mode.
        """
        super().train(mode)
        # The inherited M6.9 train() deliberately forces spatial modules to
        # eval. Re-enable only M6.13's supervised spatial core and score head.
        self.source.adapter.get_submodule("head").train(mode)
        self.source.spatial_head.train(mode)
        self.source.adapter.get_submodule("vision_encoder").eval()
        self.source.adapter.get_submodule("text_encoder").eval()
        self.source.text_tail.eval()
        return self

    def _spatial_layer(
        self,
        layer_index: int,
        patches: torch.Tensor,
        query: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one completed spatial layer and its detached mean summary.

        Args:
            layer_index (int): Aligned spatial layer index.
            patches (torch.Tensor): Incoming patch states ``(B,F,P,H)``.
            query (torch.Tensor): This layer's spatial queries ``(B,K,H)``.
            patch_mask (torch.Tensor): All-real patch cells ``(B,F,P)``.
        Returns:
            tuple[torch.Tensor, torch.Tensor]: Completed patches ``(B,F,P,H)``
                and detached per-frame summary ``(B,F,H)``.
        """
        crossed: torch.Tensor = (
            self.source.adapter.spatial_cross_attention(  # (B,F,P,H)
                layer_index, patches, query, patch_mask
            )
        )
        # Detach BEFORE pooling: even a future trainable pooler must not send
        # temporal gradients into the shared spatial cross-attention.
        summary: torch.Tensor = self.source.summary_poolers[layer_index](  # (B,F,H)
            crossed.detach()
        )
        refined: torch.Tensor = self.source.adapter.spatial_remainder(  # (B,F,P,H)
            layer_index, crossed, patch_mask
        )
        return refined, summary

    def enable_activation_checkpointing(self) -> None:
        """Reuse non-reentrant checkpointing only for active trainable operations.

        Returns:
            None.
        """
        core: M41SpatialCore = cast(
            M41SpatialCore, self.source.adapter.get_submodule("head")
        )
        for block in core.prompt_blocks:
            _checkpoint_module(block)
        _checkpoint_bound_method(self, "_spatial_layer")
        _checkpoint_module(self.source.spatial_head)
        _checkpoint_module(self.source.temporal_prompt)
        for block in self.source.temporal_blocks:
            _checkpoint_module(block)

    def forward(self, batch: TemporalPrunerBatch) -> SpatialTemporalOutput:
        """Run towers once, then independent spatial and temporal scoring.

        Args:
            batch (TemporalPrunerBatch): Authenticated no-padding tower-prefix inputs.
        Returns:
            SpatialTemporalOutput: Spatial cube logits and temporal frame logits.
        Requirements:
            Inputs use exact sampled frame timestamps and original half-resolution
            geometry. Complete frame pairs and all-real patches are guaranteed by
            the CPU data boundary; module placement/autocast belongs to callers.
        """
        timing: _Timing = _TemporalPrunerBase._frame_timing(batch)
        with torch.no_grad():
            encoding: SpatialEncoding = self.source.adapter.encode_vision(batch)
            prefix: EncodedText = self.source.adapter.encode_text(batch)
            text: EncodedText = EncodedText(
                self.source.text_tail(prefix.hidden, prefix.attention_mask).detach(),
                prefix.attention_mask,
            )
            text = EncodedText(text.hidden, text.attention_mask, _compact_text(text))
        queries: torch.Tensor = self.source.adapter.spatial_query_embeddings(  # (B,K,H)
            batch.patch_mask.shape[0]
        ).to(dtype=text.hidden.dtype)
        query_states: tuple[torch.Tensor, ...] = self.source.adapter.prompt_forward(
            text, queries
        )
        patches: torch.Tensor = encoding.refined_patches  # (B,F,P,H)
        summaries: list[torch.Tensor] = []  # Each: (B,F,H)
        for index in range(self.source.depth):
            patches, summary = self._spatial_layer(
                index,
                patches,
                query_states[index].to(dtype=patches.dtype),
                batch.patch_mask,
            )
            summaries.append(summary)
        spatial: torch.Tensor  # (B,C,P)
        valid_patches: torch.Tensor  # (B,C,P)
        spatial, valid_patches = _TemporalPrunerBase._pool_patch_logits(
            self.source.spatial_head(encoding.original_patches, patches),
            batch.patch_mask,
        )
        temporal: torch.Tensor = self.source._temporal_from_summaries(  # (B,F,H)
            timing, tuple(summaries), text
        )
        return SpatialTemporalOutput(
            spatial,
            self.source.temporal_head(temporal),
            valid_patches,
            timing.valid_frame_mask,
        )

    def joint_scores(self, batch: TemporalPrunerBatch) -> JointPrunerOutput:
        """Multiply independently pair-averaged spatial and temporal probabilities.

        Args:
            batch (TemporalPrunerBatch): Original half-resolution cached inputs.
        Returns:
            JointPrunerOutput: Product logits ``(B,C,P)`` and validity masks.
        Requirements:
            Inference callers use eval mode and no_grad/inference_mode.
        """
        output: SpatialTemporalOutput = self(batch)
        temporal: torch.Tensor = output.temporal_logits.reshape(  # (B,C)
            output.temporal_logits.shape[0], -1, 2
        ).mean(-1)
        joint: torch.Tensor = probability_product_logits(  # (B,C,P)
            output.spatial_logits, temporal.unsqueeze(-1)
        )
        cubes: torch.Tensor = output.valid_frame_mask.reshape(  # (B,C)
            output.valid_frame_mask.shape[0], -1, 2
        ).all(-1)
        return JointPrunerOutput(joint, cubes, output.patch_mask)
