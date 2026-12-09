# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""M6.9 temporal reasoning beside a wholly frozen spatial pruner.

Only per-layer frame summaries cross the frozen/trainable boundary. Temporal
features enter the original scorer immediately before GELU, through a zero
projection, so initialization reproduces the inherited spatial model. Shapes
use B batches, F frames, P patches, H spatial width, and C = F / 2 cubes.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from ._activation_checkpointing import _checkpoint_bound_method, _checkpoint_module
from ._blocks import TemporalBlock
from ._heads import TemporalRelevanceHead
from ._m41 import M41PatchScoreHead, M41TemporalPromptEncoder
from ._model import (
    _compact_text,
    _TemporalPrunerBase,
    _Timing,
    EncodedText,
    JointPrunerOutput,
    SpatialEncoding,
    SpatialPrunerAdapter,
    TemporalPrunerBatch,
    TrainingPrunerOutput,
)

# Preserve the existing M6.9 imports while M6.6 shares the implementation.
from ._pooling import AttentionFrameSummary, MeanFrameSummary
from ._position import LearnedNormalizedPosition1D


class ScorerFusionPruner(nn.Module):
    """Run the frozen spatial path, then temporal reasoning and scorer fusion.

    Attributes:
        adapter (SpatialPrunerAdapter): Frozen vision and spatial Q-Former paths.
        text_tail (nn.Module): Frozen inherited text suffix.
        spatial_head (M41PatchScoreHead): Frozen inherited scorer, registered once.
        temporal_prompt (M41TemporalPromptEncoder): Independent trainable prompt copy.
        temporal_queries (nn.Parameter): New temporal queries ``(16,H)``.
        position (LearnedNormalizedPosition1D): Learned per-frame positions.
        temporal_blocks (nn.ModuleList): Trainable frame-reasoning layers.
        temporal_norm (nn.LayerNorm): Normalization before scorer fusion.
        temporal_projection (nn.Linear): Bias-free zero-initialized fusion map.
        summary_poolers (nn.ModuleList): One independent summary operator per layer.
        depth (int): Number of spatial/temporal layer pairs.
        hidden_size (int): Patch and temporal feature width.
        num_heads (int): Temporal and summary attention head count.
    """

    def __init__(
        self,
        *,
        adapter: SpatialPrunerAdapter,
        temporal_prompt: M41TemporalPromptEncoder,
        spatial_head: M41PatchScoreHead,
        text_tail: nn.Module,
        hidden_size: int = 768,
        depth: int = 8,
        temporal_query_count: int = 16,
        num_heads: int = 12,
    ) -> None:
        """Take ownership of inherited modules and an independent prompt copy.

        Args:
            adapter (SpatialPrunerAdapter): Loaded spatial checkpoint's adapter.
            temporal_prompt (M41TemporalPromptEncoder): Independently copied prompt.
            spatial_head (M41PatchScoreHead): Loaded original score MLP.
            text_tail (nn.Module): Loaded inherited text suffix.
            hidden_size (int): Spatial and temporal width; defaults to 768.
            depth (int): Aligned layer count; defaults to eight.
            temporal_query_count (int): Temporal query count; defaults to 16.
            num_heads (int): Temporal attention heads; defaults to 12.

        Returns:
            None.

        Raises:
            ValueError: A dimension is invalid or prompt parameters alias spatial.

        Requirements:
            All inherited weights are loaded before construction. The temporal
            prompt must be an independent copy, not the spatial prompt itself.
            The adapter and prompt expose exactly ``depth`` aligned layers.
            Device placement belongs to the caller, never the forward path.
        """
        super().__init__()
        if min(hidden_size, depth, temporal_query_count) <= 0:
            raise ValueError("model dimensions must be positive")
        if not adapter.assume_no_patch_padding:
            raise ValueError("M6.9 requires the existing no-padding cache contract")
        frozen_parameter_ids: set[int] = {
            id(parameter)
            for module in (adapter, text_tail, spatial_head)
            for parameter in module.parameters()
        }
        if any(
            id(parameter) in frozen_parameter_ids
            for parameter in temporal_prompt.parameters()
        ):
            raise ValueError("temporal prompt must not share inherited parameters")
        self.adapter: SpatialPrunerAdapter = adapter.requires_grad_(False)
        self.text_tail: nn.Module = text_tail.requires_grad_(False)
        self.spatial_head: M41PatchScoreHead = spatial_head.requires_grad_(False)
        self.temporal_prompt: M41TemporalPromptEncoder = temporal_prompt.requires_grad_(
            True
        )
        # The final query is saved before the last text update, and no later
        # layer consumes that text. These weights cannot learn from either head.
        # Freeze them instead of scanning for unused DDP parameters each step;
        # the inherited prompt forward remains unchanged.
        last_prompt: nn.Module = temporal_prompt.prompt_blocks[-1]
        last_prompt.get_submodule("text_ffn").requires_grad_(False)
        last_prompt.get_submodule("text_ffn_layernorm").requires_grad_(False)
        self.depth: int = depth
        self.hidden_size: int = hidden_size
        self.num_heads: int = num_heads
        self.summary_poolers: nn.ModuleList = nn.ModuleList(
            MeanFrameSummary() for _ in range(depth)
        )
        self.temporal_queries: nn.Parameter = nn.Parameter(  # (K_t,H)
            torch.empty(temporal_query_count, hidden_size)
        )
        nn.init.normal_(self.temporal_queries, mean=0.0, std=0.02)
        self.position: LearnedNormalizedPosition1D = LearnedNormalizedPosition1D(
            hidden_size
        )
        self.temporal_blocks: nn.ModuleList = nn.ModuleList(
            TemporalBlock(hidden_size, num_heads) for _ in range(depth)
        )
        self.temporal_norm: nn.LayerNorm = nn.LayerNorm(hidden_size)
        self.temporal_projection: nn.Linear = nn.Linear(
            hidden_size, spatial_head.hidden_projection.out_features, bias=False
        )
        # A second zero gate would also zero this projection's gradient.
        nn.init.zeros_(self.temporal_projection.weight)
        self.train()

    def enable_attention_summaries(self) -> None:
        """Replace mean summaries with V5q's independent learned attention probes.

        Returns:
            None.

        Requirements:
            Call once after constructing the complete inference/training model,
            before device placement, optimizer/DDP creation or activation
            checkpointing. Constructing the auxiliary temporal head first keeps
            all shared M6.9 initial weights and RNG ordering unchanged.
        """
        self.summary_poolers = nn.ModuleList(
            AttentionFrameSummary(self.hidden_size, self.num_heads)
            for _ in range(self.depth)
        ).train(self.training)

    def train(self, mode: bool = True) -> ScorerFusionPruner:
        """Toggle new temporal modules while keeping inherited dropout disabled.

        Args:
            mode (bool): Whether the temporal path enters training mode.

        Returns:
            ScorerFusionPruner: This instance with inherited modules in eval mode.
        """
        super().train(mode)
        self.adapter.eval()
        self.text_tail.eval()
        self.spatial_head.eval()
        return self

    def _spatial_features_with_summaries(
        self, batch: TemporalPrunerBatch, *, finish_spatial: bool = True
    ) -> tuple[SpatialEncoding, tuple[torch.Tensor, ...], EncodedText]:
        """Complete frozen spatial work with trainable summary taps outside no_grad.

        Args:
            batch (TemporalPrunerBatch): Existing tower-prefix caches and geometry.
            finish_spatial (bool): False only for mean-cache generation, which
                stops after the final summary tap without its unused PSA/FFN.

        Returns:
            tuple[SpatialEncoding, tuple[torch.Tensor, ...], EncodedText]: Original
                and final refined patches ``(B,F,P,H)``, per-layer summaries
                ``(B,F,H)``, and shared frozen text states ``(B,T,H_text)``.
                No part of the patch scorer runs at this boundary.

        Requirements:
            Existing cache dtype, device, masks, and complete two-frame cube
            contracts hold. Pooling taps are post-cross-attention, before PSA.
            No spatial autograd graph is retained. Mean pooling keeps only its
            small summaries; attention-pooling backward retains frozen patch
            inputs. An outer no_grad/inference caller remains gradient-disabled.
            With finish_spatial=False, returned refined patches are the final
            cross-attention states, not scorer-ready spatial states.
        """
        with torch.no_grad():
            encoding: SpatialEncoding = self.adapter.encode_vision(batch)
            prefix: EncodedText = self.adapter.encode_text(batch)
            text: EncodedText = EncodedText(
                self.text_tail(prefix.hidden, prefix.attention_mask).detach(),
                prefix.attention_mask,
            )
            # The two independently weighted prompt stacks share valid text,
            # not adapters. Boolean indexing otherwise repeats a CUDA sync/copy.
            text = EncodedText(
                text.hidden, text.attention_mask, compact_hidden=_compact_text(text)
            )
            queries: torch.Tensor = self.adapter.spatial_query_embeddings(  # (B,K_s,H)
                batch.patch_mask.shape[0]
            ).to(dtype=text.hidden.dtype)
            spatial_queries: tuple[torch.Tensor, ...] = self.adapter.prompt_forward(
                text, queries
            )
            patches: torch.Tensor = encoding.refined_patches  # (B,F,P,H)
        summaries: list[torch.Tensor] = []
        for layer_index in range(self.depth):
            with torch.no_grad():
                patches = self.adapter.spatial_cross_attention(
                    layer_index,
                    patches,
                    spatial_queries[layer_index].to(dtype=patches.dtype),
                    batch.patch_mask,
                )
            summaries.append(self.summary_poolers[layer_index](patches))
            if not finish_spatial and layer_index == self.depth - 1:
                break
            with torch.no_grad():
                patches = self.adapter.spatial_remainder(
                    layer_index, patches, batch.patch_mask
                )
        return (
            SpatialEncoding(encoding.original_patches, patches),
            tuple(summaries),
            text,
        )

    def _spatial_with_summaries(
        self, batch: TemporalPrunerBatch
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], EncodedText]:
        """Extend shared spatial features with M6.9's frozen scorer preactivation.

        Args:
            batch (TemporalPrunerBatch): Existing cache/raw inputs and geometry.

        Returns:
            tuple[torch.Tensor, tuple[torch.Tensor, ...], EncodedText]: Frozen
                pre-GELU states ``(B,F,P,H_score)``, per-layer summaries ``(B,F,H)``,
                and shared text ``(B,T,H_text)``.
        """
        encoding: SpatialEncoding
        summaries: tuple[torch.Tensor, ...]  # Each: (B,F,H)
        text: EncodedText
        encoding, summaries, text = self._spatial_features_with_summaries(batch)
        with torch.no_grad():
            joined: torch.Tensor = torch.cat(  # (B,F,P,2H)
                (encoding.original_patches, encoding.refined_patches), dim=-1
            )
            hidden: torch.Tensor = (
                self.spatial_head.hidden_projection(  # (B,F,P,H_score)
                    self.spatial_head.input_dropout(
                        self.spatial_head.input_layernorm(joined)
                    )
                )
            )
        return hidden, summaries, text

    def _forward_states(
        self, batch: TemporalPrunerBatch
    ) -> tuple[_Timing, torch.Tensor, torch.Tensor]:
        """Run all frozen spatial work before starting temporal reasoning.

        Args:
            batch (TemporalPrunerBatch): Frame inputs and exact physical timestamps.

        Returns:
            tuple[_Timing, torch.Tensor, torch.Tensor]: Frame/cube timing,
                frozen scorer states ``(B,F,P,H_score)``, temporal states ``(B,F,H)``.
        """
        timing: _Timing = _TemporalPrunerBase._frame_timing(batch)
        hidden: torch.Tensor  # (B,F,P,H_score)
        summaries: tuple[torch.Tensor, ...]  # Each: (B,F,H)
        text: EncodedText
        hidden, summaries, text = self._spatial_with_summaries(batch)
        state: torch.Tensor = self._temporal_from_summaries(  # (B,F,H)
            timing, summaries, text
        )
        return timing, hidden, state

    def _temporal_from_summaries(
        self,
        timing: _Timing,
        summaries: tuple[torch.Tensor, ...],
        text: EncodedText,
    ) -> torch.Tensor:
        """Run M6.9's temporal path independently of its patch scorer.

        Args:
            timing (_Timing): Exact frame timestamps and valid frame/cube masks.
            summaries (tuple[torch.Tensor, ...]): One ``(B,F,H)`` summary per layer.
            text (EncodedText): Shared frozen text states ``(B,T,H_text)``.

        Returns:
            torch.Tensor: Final temporal frame states ``(B,F,H)``.
        """
        queries: torch.Tensor = (
            self.temporal_queries.unsqueeze(0)
            .expand(timing.timestamps.shape[0], -1, -1)  # (B,K_t,H)
            .to(dtype=text.hidden.dtype)
        )
        temporal_queries: tuple[torch.Tensor, ...] = self.temporal_prompt(text, queries)
        state: torch.Tensor = self.position(  # (B,F,H)
            timing.valid_frame_mask,
            assume_no_frame_padding=True,
        ).to(dtype=summaries[0].dtype)
        # Every temporal layer uses the same timestamp/frequency schedule.
        # Reuse FP32 factors within this forward, never across different samples.
        first_block: TemporalBlock = cast(TemporalBlock, self.temporal_blocks[0])
        rope_factors: tuple[torch.Tensor, torch.Tensor] = (  # Each: (B,1,F,D/2)
            first_block.self_attention.rope.position_factors(timing.timestamps)
        )
        for layer_index in range(self.depth):
            state = self.temporal_blocks[layer_index](
                state + summaries[layer_index],
                temporal_queries[layer_index].to(dtype=state.dtype),
                timing.timestamps,
                timing.valid_frame_mask,
                assume_no_frame_padding=True,
                rope_factors=rope_factors,
            )
        return state

    def _score_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply the inherited scorer's nonlinear and output layers.

        Args:
            hidden (torch.Tensor): Scorer preactivations ``(B,F,P,H_score)``.

        Returns:
            torch.Tensor: Raw frame-patch logits ``(B,F,P)``.
        """
        activated: torch.Tensor = self.spatial_head.activation(
            hidden
        )  # (B,F,P,H_score)
        return self.spatial_head.output_projection(
            self.spatial_head.hidden_dropout(activated)
        ).squeeze(-1)

    def _conditioned_frame_logits(
        self, hidden: torch.Tensor, temporal: torch.Tensor
    ) -> torch.Tensor:
        """Fuse one temporal projection per frame before the frozen scorer's GELU.

        Args:
            hidden (torch.Tensor): Frozen scorer input ``(B,F,P,H_score)``.
            temporal (torch.Tensor): Trainable final frame states ``(B,F,H)``.

        Returns:
            torch.Tensor: Conditioned raw frame-patch logits ``(B,F,P)``.

        Requirements:
            This method runs with gradients enabled during training. Frozen
            scorer weights still transmit input gradients to the temporal map.
        """
        delta: torch.Tensor = self.temporal_projection(  # (B,F,H_score)
            self.temporal_norm(temporal)
        )
        return self._score_hidden(hidden + delta.unsqueeze(2))

    def enable_activation_checkpointing(self) -> None:
        """Recompute trainable summary/temporal work, never frozen spatial layers.

        Returns:
            None.
        """
        for pooler in self.summary_poolers:
            if isinstance(pooler, AttentionFrameSummary):
                _checkpoint_module(pooler)
        _checkpoint_module(self.temporal_prompt)
        for block in self.temporal_blocks:
            _checkpoint_module(block)
        _checkpoint_bound_method(self, "_conditioned_frame_logits")

    def forward(self, batch: TemporalPrunerBatch) -> JointPrunerOutput:
        """Return only deployed joint scores, mean-pooled from frames to cubes.

        Args:
            batch (TemporalPrunerBatch): Existing cache inputs and frame metadata.

        Returns:
            JointPrunerOutput: Joint cube logits and existing validity masks.
        """
        timing, hidden, temporal = self._forward_states(batch)
        logits: torch.Tensor  # (B,C,P)
        patch_mask: torch.Tensor  # (B,C,P)
        logits, patch_mask = _TemporalPrunerBase._pool_patch_logits(
            self._conditioned_frame_logits(hidden, temporal), batch.patch_mask
        )
        return JointPrunerOutput(logits, timing.valid_cube_mask, patch_mask)


class ScorerFusionTrainingPruner(ScorerFusionPruner):
    """Add the random temporal readout and frozen spatial monitoring output.

    Attributes:
        temporal_head (TemporalRelevanceHead): New per-frame relevance readout.
    """

    def __init__(
        self,
        *,
        adapter: SpatialPrunerAdapter,
        temporal_prompt: M41TemporalPromptEncoder,
        spatial_head: M41PatchScoreHead,
        text_tail: nn.Module,
        hidden_size: int = 768,
        depth: int = 8,
        temporal_query_count: int = 16,
        num_heads: int = 12,
    ) -> None:
        """Construct the same inference model plus its auxiliary temporal head.

        Args:
            adapter (SpatialPrunerAdapter): Loaded spatial adapter.
            temporal_prompt (M41TemporalPromptEncoder): Independent temporal prompt.
            spatial_head (M41PatchScoreHead): Frozen original scorer.
            text_tail (nn.Module): Frozen inherited text suffix.
            hidden_size (int): Shared residual width; defaults to 768.
            depth (int): Aligned layer count; defaults to eight.
            temporal_query_count (int): Temporal query count; defaults to 16.
            num_heads (int): Attention head count; defaults to 12.

        Returns:
            None.
        """
        super().__init__(
            adapter=adapter,
            temporal_prompt=temporal_prompt,
            spatial_head=spatial_head,
            text_tail=text_tail,
            hidden_size=hidden_size,
            depth=depth,
            temporal_query_count=temporal_query_count,
            num_heads=num_heads,
        )
        self.temporal_head: TemporalRelevanceHead = TemporalRelevanceHead(hidden_size)

    def forward(self, batch: TemporalPrunerBatch) -> TrainingPrunerOutput:
        """Return joint, temporal, and constant clean-spatial cube predictions.

        Args:
            batch (TemporalPrunerBatch): Existing caches, masks, and timestamps.

        Returns:
            TrainingPrunerOutput: Three raw-logit outputs on the existing cube grid.
        """
        timing, hidden, temporal = self._forward_states(batch)
        joint_logits: torch.Tensor  # (B,C,P)
        patch_mask: torch.Tensor  # (B,C,P)
        joint_logits, patch_mask = _TemporalPrunerBase._pool_patch_logits(
            self._conditioned_frame_logits(hidden, temporal), batch.patch_mask
        )
        with torch.no_grad():
            spatial_logits: torch.Tensor  # (B,C,P)
            spatial_logits, _ = _TemporalPrunerBase._pool_patch_logits(
                self._score_hidden(hidden), batch.patch_mask
            )
        frame_logits: torch.Tensor = self.temporal_head(temporal)  # (B,F)
        temporal_logits: torch.Tensor = (
            frame_logits.reshape(frame_logits.shape[0], -1, 2)  # (B,C)
            .mean(dim=-1)
            .masked_fill(~timing.valid_cube_mask, 0.0)
        )
        return TrainingPrunerOutput(
            joint_logits=joint_logits,
            valid_cube_mask=timing.valid_cube_mask,
            patch_mask=patch_mask,
            spatial_logits=spatial_logits,
            temporal_logits=temporal_logits,
        )
