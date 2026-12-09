# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Assembled M6.3 temporal pruners with explicit M4.1 adapter boundaries."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import cast, Literal

import torch
from torch import nn

from ._blocks import TemporalBlock
from ._gate import ChannelResidualGate
from ._heads import TemporalRelevanceHead
from ._pooling import AttentionFrameSummary, masked_frame_mean_pool
from ._position import LearnedNormalizedPosition1D


class AddbackCadence(str, Enum):
    """Supported temporal-to-spatial residual schedules."""

    ONE_TIME = "one_time_addback"
    EVERY_LAYER = "every_layer_addback"


@dataclass(frozen=True)
class TemporalPrunerBatch:
    """One padded video/question batch plus its physical-time metadata.

    Attributes:
        vision_inputs (torch.Tensor): Adapter-owned video inputs whose leading
            dimension is batch.
        text_inputs (torch.Tensor): Adapter-owned text inputs whose leading
            dimension is batch.
        patch_mask (torch.Tensor): Real-patch mask shaped ``(B, F, P)``.
        frame_timestamps (torch.Tensor): Decoder-clock seconds shaped ``(B, F)``.
        spatial_shapes (torch.Tensor | None): Optional native patch-grid shapes
            ``(B,F,2)`` required by the production NaFlex adapter.
        text_attention_mask (torch.Tensor | None): Optional token mask matching
            ``text_inputs`` required by the production text adapter.
    """

    vision_inputs: torch.Tensor
    text_inputs: torch.Tensor
    patch_mask: torch.Tensor
    frame_timestamps: torch.Tensor
    spatial_shapes: torch.Tensor | None = None
    text_attention_mask: torch.Tensor | None = None


@dataclass(frozen=True)
class SpatialEncoding:
    """Frozen vision output split into original and refined patch streams.

    Attributes:
        original_patches (torch.Tensor): Frozen SigLIP residuals ``(B,F,P,H)``.
        refined_patches (torch.Tensor): Initial Q-Former states ``(B,F,P,H)``.
    """

    original_patches: torch.Tensor
    refined_patches: torch.Tensor


@dataclass(frozen=True)
class EncodedText:
    """Pair encoded text states with their real-token mask.

    Attributes:
        hidden (torch.Tensor): Encoded text states ``(B,T,H)``.
        attention_mask (torch.Tensor): Boolean real-token mask ``(B,T)``.
        compact_hidden (tuple[torch.Tensor, ...] | None): Optional shared
            per-row valid-token views/copies, each ``(T_valid,H)``. The spatial
            and temporal prompt paths reuse these without repeating selection.
    """

    hidden: torch.Tensor
    attention_mask: torch.Tensor
    compact_hidden: tuple[torch.Tensor, ...] | None = None


def _compact_text(encoded_text: EncodedText) -> tuple[torch.Tensor, ...]:
    """Remove tower padding once before the independent prompt paths.

    Args:
        encoded_text (EncodedText): Tower states ``(B,T,H_text)`` and real mask.

    Returns:
        tuple[torch.Tensor, ...]: One compact ``(T_valid,H_text)`` row per video.
    """
    text: torch.Tensor = encoded_text.hidden  # (B,T,H_text)
    mask: torch.Tensor = encoded_text.attention_mask  # (B,T)
    return tuple(text[row, mask[row]] for row in range(text.shape[0]))


@dataclass(frozen=True)
class JointPrunerOutput:
    """Joint-only output returned by concrete inference pruners.

    Attributes:
        joint_logits (torch.Tensor): Conditioned cube-patch logits ``(B,C,P)``.
        valid_cube_mask (torch.Tensor): Boolean cube mask ``(B,C)``.
        patch_mask (torch.Tensor): Boolean cube-patch mask ``(B,C,P)``.
    """

    joint_logits: torch.Tensor
    valid_cube_mask: torch.Tensor
    patch_mask: torch.Tensor


@dataclass(frozen=True)
class TrainingPrunerOutput(JointPrunerOutput):
    """Three-head output returned by concrete training pruners.

    Attributes:
        spatial_logits (torch.Tensor): Clean replay logits ``(B,C,P)``.
        temporal_logits (torch.Tensor): Cube relevance logits ``(B,C)``.
        joint_logits (torch.Tensor): Conditioned cube-patch logits ``(B,C,P)``.
        valid_cube_mask (torch.Tensor): Boolean cube mask ``(B,C)``.
        patch_mask (torch.Tensor): Boolean cube-patch mask ``(B,C,P)``.
    """

    spatial_logits: torch.Tensor
    temporal_logits: torch.Tensor


class SpatialPrunerAdapter(nn.Module, ABC):
    """Typed boundary around the inherited M4.1 spatial implementation.

    A production adapter owns the frozen vision tower and text prefix,
    inherited spatial query embeddings, spatial prompt blocks, and eight
    spatial patch blocks. The assembled pruner separately owns the shared
    trainable text tail.
    Splitting a patch block at the cross-attention/pool hook is intentional: it
    exposes exactly the architectural boundary frozen by M6.3.0 without
    copying or approximating any inherited operation.

    Attributes:
        assume_no_patch_padding (bool): Runtime-only all-real frame/patch
            contract for Flash attention and shape-only vision/position paths.
            The CPU input boundary establishes it; text padding is independent.
            Default preserves masking.
    """

    assume_no_patch_padding: bool = False

    @abstractmethod
    def encode_vision(self, batch: TemporalPrunerBatch) -> SpatialEncoding:
        """Run the frozen vision path once.

        Args:
            batch (TemporalPrunerBatch): Adapter-specific video inputs and geometry.

        Returns:
            SpatialEncoding: Original and initial refined patch states.
        """

    @abstractmethod
    def encode_text(self, batch: TemporalPrunerBatch) -> EncodedText:
        """Run the frozen text prefix once.

        Args:
            batch (TemporalPrunerBatch): Adapter-specific text inputs and mask.

        Returns:
            EncodedText: Prefix states and real-token mask.
        """

    @abstractmethod
    def spatial_query_embeddings(self, batch_size: int) -> torch.Tensor:
        """Return inherited spatial queries expanded over a batch.

        Args:
            batch_size (int): Positive batch size.

        Returns:
            torch.Tensor: Spatial queries shaped ``(B, K_s, H)``.
        """

    @abstractmethod
    def prompt_forward(
        self,
        encoded_text: EncodedText,
        query_embeddings: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Run the spatial prompt blocks and expose every aligned query state.

        Args:
            encoded_text (EncodedText): Output of :meth:`encode_text`.
            query_embeddings (torch.Tensor): Spatial queries shaped
                ``(B, K_s, H)``.

        Returns:
            tuple[torch.Tensor, ...]: One ``(B, K, H)`` state per spatial layer.
        """

    @abstractmethod
    def spatial_cross_attention(
        self,
        layer_index: int,
        patch_states: torch.Tensor,
        spatial_query_states: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run one inherited patch block through its pooling hook.

        Args:
            layer_index (int): Zero-based spatial layer index.
            patch_states (torch.Tensor): Refined patches ``(B,F,P,H)``.
            spatial_query_states (torch.Tensor): Aligned queries ``(B,K_s,H)``.
            patch_mask (torch.Tensor): Boolean real-patch mask ``(B,F,P)``.

        Returns:
            torch.Tensor: Cross-attended patches ``(B,F,P,H)``.
        """

    @abstractmethod
    def spatial_remainder(
        self,
        layer_index: int,
        crossed_patches: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run every inherited operation after the pooling hook.

        Args:
            layer_index (int): Zero-based spatial layer index.
            crossed_patches (torch.Tensor): Hook states ``(B,F,P,H)``.
            patch_mask (torch.Tensor): Boolean real-patch mask ``(B,F,P)``.

        Returns:
            torch.Tensor: Completed layer states ``(B,F,P,H)``.
        """


class TemporalPromptEncoder(nn.Module, ABC):
    """Independent question-conditioning stack for temporal queries."""

    @abstractmethod
    def forward(
        self,
        encoded_text: EncodedText,
        query_embeddings: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Expose one temporal-query state for every temporal layer.

        Args:
            encoded_text (EncodedText): Shared final text-tower output.
            query_embeddings (torch.Tensor): Temporal queries shaped
                ``(B, K_t, H)``.

        Returns:
            tuple[torch.Tensor, ...]: One ``(B, K_t, H)`` state per layer.
        """


class PatchScoreHead(nn.Module, ABC):
    """Interface for a spatial or joint M4.1-compatible patch score head."""

    @abstractmethod
    def forward(
        self,
        original_patches: torch.Tensor,
        refined_patches: torch.Tensor,
    ) -> torch.Tensor:
        """Produce raw per-frame patch logits, before cube reduction.

        Args:
            original_patches (torch.Tensor): Frozen residuals ``(B,F,P,H)``.
            refined_patches (torch.Tensor): Refined states ``(B,F,P,H)``.

        Returns:
            torch.Tensor: Raw logits shaped ``(B,F,P)``.
        """


class IdentityTextTail(nn.Module):
    """Explicitly mark an adapter input as already fully text-encoded."""

    def forward(
        self,
        hidden: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return final text states unchanged.

        Args:
            hidden (torch.Tensor): Final text states shaped ``(B,T,H)``.
            attention_mask (torch.Tensor): Valid-token mask shaped ``(B,T)``.

        Returns:
            torch.Tensor: The input hidden states.
        """
        del attention_mask
        return hidden


@dataclass(frozen=True)
class _Timing:
    """Frame timing for attention and cube validity for public predictions.

    Attributes:
        timestamps (torch.Tensor): Exact sampled-frame seconds ``(B,F)``.
        valid_frame_mask (torch.Tensor): Real-frame mask ``(B,F)``.
        valid_cube_mask (torch.Tensor): Complete two-frame cube mask ``(B,C)``.
    """

    timestamps: torch.Tensor
    valid_frame_mask: torch.Tensor
    valid_cube_mask: torch.Tensor


class _TemporalPrunerBase(nn.Module):
    """Share recurrence, pooling, and scoring across public models.

    Attributes:
        adapter (SpatialPrunerAdapter): Inherited spatial computation boundary.
        temporal_prompt (TemporalPromptEncoder): Independently owned temporal
            question-conditioning stack initialized from M4.1.
        text_tail (nn.Module): Shared trainable SigLIP2 blocks eight through
            eleven plus final normalization.
        joint_head (PatchScoreHead): Copied conditioned patch head.
        hidden_size (int): Shared feature width ``H``.
        depth (int): Number of aligned spatial and temporal layers.
        temporal_queries (nn.Parameter): New query bank shaped ``(16,H)``.
        temporal_blocks (nn.ModuleList): Recurrent temporal stack.
        residual_gates (nn.ModuleList): One gate or one gate per layer.
    """

    cadence: AddbackCadence

    def __init__(
        self,
        *,
        adapter: SpatialPrunerAdapter,
        temporal_prompt: TemporalPromptEncoder,
        joint_head: PatchScoreHead,
        text_tail: nn.Module,
        hidden_size: int = 768,
        depth: int = 8,
        temporal_query_count: int = 16,
        num_heads: int = 12,
        residual_gate_count: int,
    ) -> None:
        """Build one candidate while sharing all cadence-independent modules.

        Args:
            adapter (SpatialPrunerAdapter): Inherited M4.1 computation boundary.
            temporal_prompt (TemporalPromptEncoder): Independent temporal
                question-conditioning stack.
            joint_head (PatchScoreHead): Separately owned conditioned score head.
            text_tail (nn.Module): Shared text suffix.
            hidden_size (int): Positive hidden width; 768 in production.
            depth (int): Positive aligned depth; eight in production.
            temporal_query_count (int): Temporal query count; exactly 16 in
                production.
            num_heads (int): Temporal attention head count; 12 in production.
            residual_gate_count (int): Candidate-owned residual gate count.

        Requirements:
            A concrete subclass must define ``cadence`` as an
            :class:`AddbackCadence` member.

        Returns:
            None.

        Raises:
            ValueError: If a model dimension or gate count is nonpositive.
        """
        super().__init__()
        if min(hidden_size, depth, temporal_query_count, residual_gate_count) <= 0:
            raise ValueError(
                "model dimensions and residual gate count must be positive"
            )
        self.adapter: SpatialPrunerAdapter = adapter
        self.temporal_prompt: TemporalPromptEncoder = temporal_prompt
        self.text_tail: nn.Module = text_tail
        self.joint_head: PatchScoreHead = joint_head
        self.hidden_size: int = hidden_size
        self.depth: int = depth
        self.temporal_query_count: int = temporal_query_count
        self.temporal_queries: nn.Parameter = nn.Parameter(  # (K_t, H)
            torch.empty(temporal_query_count, hidden_size)
        )
        nn.init.normal_(self.temporal_queries, mean=0.0, std=0.02)
        self.position: LearnedNormalizedPosition1D = LearnedNormalizedPosition1D(
            hidden_size
        )
        self.temporal_blocks: nn.ModuleList = nn.ModuleList(
            TemporalBlock(hidden_size, num_heads) for _ in range(depth)
        )
        self.residual_gates: nn.ModuleList = nn.ModuleList(
            ChannelResidualGate(hidden_size) for _ in range(residual_gate_count)
        )

    @staticmethod
    def _frame_timing(batch: TemporalPrunerBatch) -> _Timing:
        """Keep decoder-clock frame timestamps and derive final cube validity.

        Args:
            batch (TemporalPrunerBatch): Exact M6.3 batch.

        Requirements:
            ``patch_mask`` must be a ``torch.bool`` tensor shaped ``(B, F, P)``
            with positive ``B`` and ``P`` and positive, even ``F <= 512``.
            ``frame_timestamps`` must be floating-point with shape ``(B, F)``.
            Vision and text inputs must have leading dimension ``B``;
            ``spatial_shapes``, when present, must be int64 with shape
            ``(B, F, 2)``. ``text_attention_mask``, when present, must be bool
            or int64 and match token-ID input shape, or ``(B, T)`` for cached
            floating text features shaped ``(B, T, H)``. All required and
            optional batch tensors must share a device.

            Every row must contain a positive even count of valid frames as one
            contiguous leading prefix, with padding preserving complete
            two-frame cubes. Upstream authenticated provenance must establish a
            finite positive source-video duration. Valid timestamps must be
            finite, nonnegative, nondecreasing, and no greater than that
            provenance-owned duration; duration is intentionally not a model
            input.

        Returns:
            _Timing: Exact frame timestamps plus frame and cube masks.
        """
        batch_size: int = batch.patch_mask.shape[0]
        frame_mask: torch.Tensor = batch.patch_mask.any(dim=-1)  # (B, F)
        pair_mask: torch.Tensor = frame_mask.reshape(batch_size, -1, 2)  # (B,C,2)
        timestamps: torch.Tensor = batch.frame_timestamps.masked_fill(  # (B,F)
            ~frame_mask, 0.0
        )
        valid_cube_mask: torch.Tensor = pair_mask.all(dim=-1)  # (B, C)
        return _Timing(timestamps, frame_mask, valid_cube_mask)

    def _prepare_shared_states(
        self,
        batch: TemporalPrunerBatch,
    ) -> tuple[SpatialEncoding, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Run prefixes and the text tail once, sharing compact prompt inputs.

        Args:
            batch (TemporalPrunerBatch): Valid public input batch.

        Requirements:
            ``adapter.encode_vision`` must return original and refined patches
            shaped ``(B, F, P, H)`` from ``batch.patch_mask`` and
            ``self.hidden_size``. Both streams must be floating-point, share a
            dtype, and reside on the mask device. ``adapter.encode_text`` must
            return floating hidden states.

            The spatial and temporal prompt results must each contain exactly
            ``depth`` floating-point states on the batch device. Spatial states
            must have shape ``(B, K_s, H)`` for the inherited spatial-query
            count; temporal states must have shape ``(B, temporal_query_count,
            H)``. After dtype alignment, every state must use the refined-patch
            activation dtype.

        Returns:
            tuple[SpatialEncoding, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
            Patch encodings plus spatial and temporal per-layer query states.

        """
        batch_size: int = batch.patch_mask.shape[0]
        encoding: SpatialEncoding = self.adapter.encode_vision(batch)
        prefix_text: EncodedText = self.adapter.encode_text(batch)
        encoded_text: EncodedText = EncodedText(
            self.text_tail(prefix_text.hidden, prefix_text.attention_mask),
            prefix_text.attention_mask,
        )
        # Both independent prompt stacks consume the same valid text rows;
        # selecting them twice repeats a CUDA synchronization and tensor copy.
        encoded_text = EncodedText(
            encoded_text.hidden,
            encoded_text.attention_mask,
            compact_hidden=_compact_text(encoded_text),
        )
        # Keep optimizer-owned query leaves in FP32 while presenting the prompt
        # blocks with dtype-compatible activation views.  ``Tensor.to`` remains
        # differentiable, so gradients accumulate back into the FP32 Parameters.
        prompt_dtype: torch.dtype = encoded_text.hidden.dtype
        spatial_queries: torch.Tensor = self.adapter.spatial_query_embeddings(
            batch_size
        ).to(
            dtype=prompt_dtype
        )  # (B, K_s, H)
        temporal_queries: torch.Tensor = (
            self.temporal_queries.unsqueeze(0)
            .expand(batch_size, -1, -1)
            .to(dtype=prompt_dtype)
        )  # (B, K_t, H)
        raw_spatial_states: tuple[torch.Tensor, ...] = self.adapter.prompt_forward(
            encoded_text, spatial_queries
        )
        raw_temporal_states: tuple[torch.Tensor, ...] = self.temporal_prompt(
            encoded_text, temporal_queries
        )
        # Residual implementations may return FP32 even under autocast.  The
        # patch and temporal paths consume one shared activation dtype, so cast
        # these non-leaf views at the boundary rather than demoting Parameters.
        patch_dtype: torch.dtype = encoding.refined_patches.dtype
        spatial_states: tuple[torch.Tensor, ...] = tuple(
            state.to(dtype=patch_dtype) for state in raw_spatial_states
        )
        temporal_states: tuple[torch.Tensor, ...] = tuple(
            state.to(dtype=patch_dtype) for state in raw_temporal_states
        )
        return encoding, spatial_states, temporal_states

    @staticmethod
    def _pool_patch_logits(
        logits: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean adjacent frame logits onto M7.2.1's cube-patch grid.

        Args:
            logits (torch.Tensor): Candidate frame logits ``(B,F,P)``.
            patch_mask (torch.Tensor): Frame-patch validity ``(B,F,P)``.

        Requirements:
            ``logits`` and ``patch_mask`` must have identical ``(B, F, P)``
            shapes.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Mean raw logits and intersection
            validity, each shaped ``(B,C,P)``.

        """
        batch_size: int = patch_mask.shape[0]
        cube_count: int = patch_mask.shape[1] // 2
        patch_count: int = patch_mask.shape[2]
        paired_logits: torch.Tensor = logits.reshape(  # (B,C,2,P)
            batch_size, cube_count, 2, patch_count
        )
        paired_mask: torch.Tensor = patch_mask.reshape(  # (B,C,2,P)
            batch_size, cube_count, 2, patch_count
        )
        cube_mask: torch.Tensor = paired_mask.all(dim=2)  # (B,C,P)
        pooled: torch.Tensor = paired_logits.mean(dim=2)  # (B,C,P)
        return pooled.masked_fill(~cube_mask, 0.0), cube_mask

    def _joint_output(
        self,
        encoding: SpatialEncoding,
        conditioned: torch.Tensor,
        batch: TemporalPrunerBatch,
        timing: _Timing,
    ) -> JointPrunerOutput:
        """Score conditioned patches for deployment.

        Args:
            encoding (SpatialEncoding): Original frozen patch states.
            conditioned (torch.Tensor): Conditioned refined patches ``(B,F,P,H)``.
            batch (TemporalPrunerBatch): Video/question batch and physical time.
            timing (_Timing): Frame timestamps and frame/cube validity.

        Returns:
            JointPrunerOutput: Joint logits and matching cube masks.
        """
        joint_logits: torch.Tensor
        cube_patch_mask: torch.Tensor
        joint_logits, cube_patch_mask = self._pool_patch_logits(
            self.joint_head(encoding.original_patches, conditioned),
            batch.patch_mask,
        )
        return JointPrunerOutput(
            joint_logits,
            timing.valid_cube_mask,
            cube_patch_mask,
        )

    def _training_output(
        self,
        encoding: SpatialEncoding,
        spatial: torch.Tensor,
        temporal: torch.Tensor,
        conditioned: torch.Tensor,
        batch: TemporalPrunerBatch,
        timing: _Timing,
        *,
        spatial_head: PatchScoreHead,
        temporal_head: TemporalRelevanceHead,
    ) -> TrainingPrunerOutput:
        """Score already-computed spatial, temporal, and joint states.

        Args:
            encoding (SpatialEncoding): Original frozen patch states.
            spatial (torch.Tensor): Clean refined patches ``(B,F,P,H)``.
            temporal (torch.Tensor): Final frame states ``(B,F,H)``.
            conditioned (torch.Tensor): Conditioned refined patches ``(B,F,P,H)``.
            batch (TemporalPrunerBatch): Video/question batch and physical time.
            timing (_Timing): Frame timestamps and frame/cube validity.
            spatial_head (PatchScoreHead): Copied clean replay head.
            temporal_head (TemporalRelevanceHead): New per-frame relevance head.

        Returns:
            TrainingPrunerOutput: Required spatial, temporal, and joint outputs.
        """
        spatial_logits: torch.Tensor
        cube_patch_mask: torch.Tensor
        spatial_logits, cube_patch_mask = self._pool_patch_logits(
            spatial_head(encoding.original_patches, spatial), batch.patch_mask
        )
        # Match the spatial heads: pool raw predictions, not states or sigmoid
        # probabilities. Cube-label gradients reach both member frame logits.
        frame_logits: torch.Tensor = temporal_head(temporal)  # (B,F)
        temporal_logits: torch.Tensor = frame_logits.reshape(  # (B,C)
            frame_logits.shape[0], -1, 2
        ).mean(dim=-1)
        temporal_logits = temporal_logits.masked_fill(~timing.valid_cube_mask, 0.0)
        joint_logits: torch.Tensor
        joint_logits, _ = self._pool_patch_logits(
            self.joint_head(encoding.original_patches, conditioned),
            batch.patch_mask,
        )
        return TrainingPrunerOutput(
            joint_logits=joint_logits,
            valid_cube_mask=timing.valid_cube_mask,
            patch_mask=cube_patch_mask,
            spatial_logits=spatial_logits,
            temporal_logits=temporal_logits,
        )


class OneTimeAddbackPruner(_TemporalPrunerBase):
    """Joint-only inference module with one final temporal add-back.

    Attributes:
        cadence (AddbackCadence): Fixed one-time add-back identity.
    """

    cadence: AddbackCadence = AddbackCadence.ONE_TIME

    def __init__(
        self,
        *,
        adapter: SpatialPrunerAdapter,
        temporal_prompt: TemporalPromptEncoder,
        joint_head: PatchScoreHead,
        text_tail: nn.Module,
        hidden_size: int = 768,
        depth: int = 8,
        temporal_query_count: int = 16,
        num_heads: int = 12,
    ) -> None:
        """Build the single-gate inference candidate.

        Args:
            adapter (SpatialPrunerAdapter): Inherited M4.1 computation boundary.
            temporal_prompt (TemporalPromptEncoder): Independent temporal
                question-conditioning stack.
            joint_head (PatchScoreHead): Conditioned deployment score head.
            text_tail (nn.Module): Shared trainable text suffix.
            hidden_size (int): Shared hidden width.
            depth (int): Aligned spatial/temporal depth.
            temporal_query_count (int): Temporal query count.
            num_heads (int): Temporal attention head count.

        Returns:
            None.
        """
        super().__init__(
            adapter=adapter,
            temporal_prompt=temporal_prompt,
            joint_head=joint_head,
            text_tail=text_tail,
            hidden_size=hidden_size,
            depth=depth,
            temporal_query_count=temporal_query_count,
            num_heads=num_heads,
            residual_gate_count=1,
        )

    def _one_time_layer(
        self,
        layer_index: int,
        patches: torch.Tensor,
        temporal: torch.Tensor,
        spatial_query_state: torch.Tensor,
        temporal_query_state: torch.Tensor,
        patch_mask: torch.Tensor,
        frame_timestamps: torch.Tensor,
        valid_frame_mask: torch.Tensor,
        *,
        rope_factors: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one complete aligned spatial/temporal layer.

        This boundary keeps the cross-attention pooling tap inside the same
        activation-checkpoint unit as its spatial remainder and temporal update.
        Checkpointing still retains every layer-boundary patch tensor, but it
        prevents retention of internal activations across the full depth.

        Args:
            layer_index (int): Zero-based aligned layer index.
            patches (torch.Tensor): Incoming refined patches ``(B,F,P,H)``.
            temporal (torch.Tensor): Incoming recurrent frame states ``(B,F,H)``.
            spatial_query_state (torch.Tensor): This layer's spatial queries
                ``(B,K_s,H)``.
            temporal_query_state (torch.Tensor): This layer's temporal queries
                ``(B,K_t,H)``.
            patch_mask (torch.Tensor): Real-patch mask ``(B,F,P)``.
            frame_timestamps (torch.Tensor): Exact frame seconds ``(B,F)``.
            valid_frame_mask (torch.Tensor): Real-frame mask ``(B,F)``.
            rope_factors (tuple[torch.Tensor, torch.Tensor]): Shared FP32
                timestamp cosine/sine factors, each ``(B,1,F,D/2)``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Completed spatial patches and
            recurrent temporal states for the next aligned layer.
        """
        crossed: torch.Tensor = self.adapter.spatial_cross_attention(
            layer_index,
            patches,
            spatial_query_state,
            patch_mask,
        )
        summary: torch.Tensor = masked_frame_mean_pool(  # (B,F,H)
            crossed,
            patch_mask,
            assume_no_patch_padding=self.adapter.assume_no_patch_padding,
        )
        updated_temporal: torch.Tensor = self.temporal_blocks[layer_index](
            temporal + summary,
            temporal_query_state,
            frame_timestamps,
            valid_frame_mask,
            assume_no_frame_padding=self.adapter.assume_no_patch_padding,
            rope_factors=rope_factors,
        )
        updated_patches: torch.Tensor = self.adapter.spatial_remainder(
            layer_index,
            crossed,
            patch_mask,
        )
        return updated_patches, updated_temporal

    def _one_time_pass(
        self,
        encoding: SpatialEncoding,
        spatial_states: tuple[torch.Tensor, ...],
        temporal_states: tuple[torch.Tensor, ...],
        batch: TemporalPrunerBatch,
        timing: _Timing,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one clean patch pass with recurrent temporal side computation.

        Args:
            encoding (SpatialEncoding): Shared initial patch encodings.
            spatial_states (tuple[torch.Tensor, ...]): Spatial query states.
            temporal_states (tuple[torch.Tensor, ...]): Temporal query states.
            batch (TemporalPrunerBatch): Masks and geometry.
            timing (_Timing): Frame timestamps and frame/cube validity.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Clean final patches and final
            recurrent frame states.
        """
        patches: torch.Tensor = encoding.refined_patches
        temporal: torch.Tensor = self.position(  # (B,F,H)
            timing.valid_frame_mask,
            assume_no_frame_padding=self.adapter.assume_no_patch_padding,
        ).to(dtype=patches.dtype)
        # Every layer uses the same frame timestamps and RoPE frequency schedule.
        first_block: TemporalBlock = cast(TemporalBlock, self.temporal_blocks[0])
        rope_factors: tuple[torch.Tensor, torch.Tensor] = (  # Each: (B,1,F,D/2)
            first_block.self_attention.rope.position_factors(timing.timestamps)
        )
        layer_index: int
        for layer_index in range(self.depth):
            patches, temporal = self._one_time_layer(
                layer_index,
                patches,
                temporal,
                spatial_states[layer_index],
                temporal_states[layer_index],
                batch.patch_mask,
                timing.timestamps,
                timing.valid_frame_mask,
                rope_factors=rope_factors,
            )
        return patches, temporal

    def _forward_states(
        self,
        batch: TemporalPrunerBatch,
    ) -> tuple[_Timing, SpatialEncoding, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute clean patches, temporal states, and final conditioned patches.

        Args:
            batch (TemporalPrunerBatch): Exact M6.3 batch.

        Returns:
            tuple[_Timing, SpatialEncoding, torch.Tensor, torch.Tensor,
            torch.Tensor]: Timing, original encoding, conditioned patches,
            temporal states, and clean patches.
        """
        timing: _Timing = self._frame_timing(batch)
        encoding, spatial_states, temporal_states = self._prepare_shared_states(batch)
        spatial, temporal = self._one_time_pass(
            encoding, spatial_states, temporal_states, batch, timing
        )
        conditioned: torch.Tensor = self.residual_gates[0](  # (B,F,P,H)
            spatial, temporal.unsqueeze(2)
        )
        return timing, encoding, conditioned, temporal, spatial

    def forward(self, batch: TemporalPrunerBatch) -> JointPrunerOutput:
        """Return joint inference logits for one batch.

        Args:
            batch (TemporalPrunerBatch): Video/question batch and physical time.

        Returns:
            JointPrunerOutput: Joint logits and matching cube masks.
        """
        timing, encoding, conditioned, _, _ = self._forward_states(batch)
        return self._joint_output(encoding, conditioned, batch, timing)


class EveryLayerAddbackPruner(_TemporalPrunerBase):
    """Joint-only inference module with one temporal add-back per layer.

    Attributes:
        cadence (AddbackCadence): Fixed every-layer add-back identity.
        frame_summary (Literal["mean", "attention"]): Per-frame summary method.
        summary_poolers (nn.ModuleList): Independent attention pooler per layer;
            empty for mean pooling so existing checkpoints have identical keys.
    """

    cadence: AddbackCadence = AddbackCadence.EVERY_LAYER

    def __init__(
        self,
        *,
        adapter: SpatialPrunerAdapter,
        temporal_prompt: TemporalPromptEncoder,
        joint_head: PatchScoreHead,
        text_tail: nn.Module,
        hidden_size: int = 768,
        depth: int = 8,
        temporal_query_count: int = 16,
        num_heads: int = 12,
        frame_summary: Literal["mean", "attention"] = "mean",
    ) -> None:
        """Build the depth-gated inference candidate.

        Args:
            adapter (SpatialPrunerAdapter): Inherited M4.1 computation boundary.
            temporal_prompt (TemporalPromptEncoder): Independent temporal
                question-conditioning stack.
            joint_head (PatchScoreHead): Conditioned deployment score head.
            text_tail (nn.Module): Shared trainable text suffix.
            hidden_size (int): Shared hidden width.
            depth (int): Aligned spatial/temporal depth.
            temporal_query_count (int): Temporal query count.
            num_heads (int): Temporal attention head count.
            frame_summary (Literal["mean", "attention"]): Existing mean or
                learned per-layer attention summaries; defaults to mean.

        Returns:
            None.

        Raises:
            ValueError: The summary method is unknown or attention pooling is
                requested without the no-padding cache contract.
        """
        super().__init__(
            adapter=adapter,
            temporal_prompt=temporal_prompt,
            joint_head=joint_head,
            text_tail=text_tail,
            hidden_size=hidden_size,
            depth=depth,
            temporal_query_count=temporal_query_count,
            num_heads=num_heads,
            residual_gate_count=depth,
        )
        self._configure_frame_summary(frame_summary, num_heads)

    def _configure_frame_summary(
        self,
        frame_summary: Literal["mean", "attention"],
        num_heads: int,
    ) -> None:
        """Configure pooling after the existing model's random initialization.

        Args:
            frame_summary (Literal["mean", "attention"]): Summary method.
            num_heads (int): Attention pooler head count.

        Returns:
            None.

        Raises:
            ValueError: The summary method is unknown or attention requires
                an all-valid cache contract that the adapter has not enabled.
        """
        if frame_summary not in ("mean", "attention"):
            raise ValueError(f"unknown frame_summary: {frame_summary}")
        if frame_summary == "attention" and not self.adapter.assume_no_patch_padding:
            raise ValueError(
                "attention frame summaries require the no-padding cache contract"
            )
        self.frame_summary: Literal["mean", "attention"] = frame_summary
        self.summary_poolers: nn.ModuleList = (
            nn.ModuleList(
                AttentionFrameSummary(self.hidden_size, num_heads)
                for _ in range(self.depth)
            )
            if frame_summary == "attention"
            else nn.ModuleList()
        )

    def enable_attention_summaries(self) -> None:
        """Enable V5q poolers before restoring an attention-summary checkpoint.

        Returns:
            None.

        Raises:
            ValueError: The adapter has not enabled its no-padding contract.

        Requirements:
            Call once before device placement, optimizer/DDP creation, checkpoint
            loading, or activation checkpointing. Training constructors initialize
            the auxiliary temporal head first to preserve shared initial weights.
        """
        first_block: TemporalBlock = cast(TemporalBlock, self.temporal_blocks[0])
        self._configure_frame_summary("attention", first_block.num_heads)

    def _conditioned_layer(
        self,
        layer_index: int,
        patches: torch.Tensor,
        temporal: torch.Tensor,
        spatial_query_state: torch.Tensor,
        temporal_query_state: torch.Tensor,
        patch_mask: torch.Tensor,
        frame_timestamps: torch.Tensor,
        valid_frame_mask: torch.Tensor,
        *,
        rope_factors: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one complete temporal-conditioned aligned layer.

        Args:
            layer_index (int): Zero-based aligned layer index.
            patches (torch.Tensor): Incoming refined patches ``(B,F,P,H)``.
            temporal (torch.Tensor): Incoming recurrent frame states ``(B,F,H)``.
            spatial_query_state (torch.Tensor): This layer's spatial queries
                ``(B,K_s,H)``.
            temporal_query_state (torch.Tensor): This layer's temporal queries
                ``(B,K_t,H)``.
            patch_mask (torch.Tensor): Real-patch mask ``(B,F,P)``.
            frame_timestamps (torch.Tensor): Exact frame seconds ``(B,F)``.
            valid_frame_mask (torch.Tensor): Real-frame mask ``(B,F)``.
            rope_factors (tuple[torch.Tensor, torch.Tensor]): Shared FP32
                timestamp cosine/sine factors, each ``(B,1,F,D/2)``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Conditioned spatial patches and
            recurrent temporal states for the next aligned layer.
        """
        crossed: torch.Tensor = self.adapter.spatial_cross_attention(
            layer_index,
            patches,
            spatial_query_state,
            patch_mask,
        )
        summary: torch.Tensor = (  # (B,F,H)
            self.summary_poolers[layer_index](crossed)
            if self.frame_summary == "attention"
            else masked_frame_mean_pool(
                crossed,
                patch_mask,
                assume_no_patch_padding=self.adapter.assume_no_patch_padding,
            )
        )
        updated_temporal: torch.Tensor = self.temporal_blocks[layer_index](
            temporal + summary,
            temporal_query_state,
            frame_timestamps,
            valid_frame_mask,
            assume_no_frame_padding=self.adapter.assume_no_patch_padding,
            rope_factors=rope_factors,
        )
        conditioned: torch.Tensor = self.residual_gates[layer_index](
            crossed,
            updated_temporal.unsqueeze(2),
        )
        updated_patches: torch.Tensor = self.adapter.spatial_remainder(
            layer_index,
            conditioned,
            patch_mask,
        )
        return updated_patches, updated_temporal

    def _conditioned_pass(
        self,
        encoding: SpatialEncoding,
        spatial_states: tuple[torch.Tensor, ...],
        temporal_states: tuple[torch.Tensor, ...],
        batch: TemporalPrunerBatch,
        timing: _Timing,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the every-layer conditioned patch stack.

        Args:
            encoding (SpatialEncoding): Shared initial patch encodings.
            spatial_states (tuple[torch.Tensor, ...]): Spatial query states.
            temporal_states (tuple[torch.Tensor, ...]): Temporal query states.
            batch (TemporalPrunerBatch): Masks and geometry.
            timing (_Timing): Frame timestamps and frame/cube validity.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Conditioned final patches and
            final recurrent frame states.
        """
        patches: torch.Tensor = encoding.refined_patches
        temporal: torch.Tensor = self.position(  # (B,F,H)
            timing.valid_frame_mask,
            assume_no_frame_padding=self.adapter.assume_no_patch_padding,
        ).to(dtype=patches.dtype)
        # Reuse factors within this pass, never across different input videos.
        first_block: TemporalBlock = cast(TemporalBlock, self.temporal_blocks[0])
        rope_factors: tuple[torch.Tensor, torch.Tensor] = (  # Each: (B,1,F,D/2)
            first_block.self_attention.rope.position_factors(timing.timestamps)
        )
        layer_index: int
        for layer_index in range(self.depth):
            patches, temporal = self._conditioned_layer(
                layer_index,
                patches,
                temporal,
                spatial_states[layer_index],
                temporal_states[layer_index],
                batch.patch_mask,
                timing.timestamps,
                timing.valid_frame_mask,
                rope_factors=rope_factors,
            )
        return patches, temporal

    def _forward_states(
        self,
        batch: TemporalPrunerBatch,
    ) -> tuple[
        _Timing,
        SpatialEncoding,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Compute conditioned patches and temporal states.

        Args:
            batch (TemporalPrunerBatch): Exact M6.3 batch.

        Returns:
            tuple[_Timing, SpatialEncoding, torch.Tensor, torch.Tensor]: Timing,
            original encoding, conditioned patches, and temporal states.
        """
        timing: _Timing = self._frame_timing(batch)
        encoding, spatial_states, temporal_states = self._prepare_shared_states(batch)
        conditioned, temporal = self._conditioned_pass(
            encoding, spatial_states, temporal_states, batch, timing
        )
        return timing, encoding, conditioned, temporal

    def forward(self, batch: TemporalPrunerBatch) -> JointPrunerOutput:
        """Return joint inference logits for one batch.

        Args:
            batch (TemporalPrunerBatch): Video/question batch and physical time.

        Returns:
            JointPrunerOutput: Joint logits and matching cube masks.
        """
        timing, encoding, conditioned, _ = self._forward_states(batch)
        return self._joint_output(encoding, conditioned, batch, timing)


class OneTimeAddbackTrainingPruner(OneTimeAddbackPruner):
    """Three-head training model with one final temporal add-back.

    Attributes:
        cadence (AddbackCadence): Fixed one-time add-back identity.
    """

    def __init__(
        self,
        *,
        adapter: SpatialPrunerAdapter,
        temporal_prompt: TemporalPromptEncoder,
        spatial_head: PatchScoreHead,
        joint_head: PatchScoreHead,
        text_tail: nn.Module,
        hidden_size: int = 768,
        depth: int = 8,
        temporal_query_count: int = 16,
        num_heads: int = 12,
    ) -> None:
        """Build the three-head single-gate training candidate.

        Args:
            adapter (SpatialPrunerAdapter): Inherited M4.1 computation boundary.
            temporal_prompt (TemporalPromptEncoder): Independent temporal
                question-conditioning stack.
            spatial_head (PatchScoreHead): Clean replay score head.
            joint_head (PatchScoreHead): Conditioned deployment score head.
            text_tail (nn.Module): Shared trainable text suffix.
            hidden_size (int): Shared hidden width.
            depth (int): Aligned spatial/temporal depth.
            temporal_query_count (int): Temporal query count.
            num_heads (int): Temporal attention head count.

        Returns:
            None.
        """
        super().__init__(
            adapter=adapter,
            temporal_prompt=temporal_prompt,
            joint_head=joint_head,
            text_tail=text_tail,
            hidden_size=hidden_size,
            depth=depth,
            temporal_query_count=temporal_query_count,
            num_heads=num_heads,
        )
        self.spatial_head: PatchScoreHead = spatial_head
        self.temporal_head: TemporalRelevanceHead = TemporalRelevanceHead(hidden_size)

    def forward(self, batch: TemporalPrunerBatch) -> TrainingPrunerOutput:
        """Return the three supervised outputs for one batch.

        Args:
            batch (TemporalPrunerBatch): Exact M6.3 batch.

        Returns:
            TrainingPrunerOutput: Spatial, temporal, and joint logits plus masks.
        """
        timing, encoding, conditioned, temporal, spatial = self._forward_states(batch)
        return self._training_output(
            encoding,
            spatial,
            temporal,
            conditioned,
            batch,
            timing,
            spatial_head=self.spatial_head,
            temporal_head=self.temporal_head,
        )


class EveryLayerAddbackTrainingPruner(EveryLayerAddbackPruner):
    """Three-head training model with one temporal add-back per layer.

    Attributes:
        cadence (AddbackCadence): Fixed every-layer add-back identity.
    """

    def __init__(
        self,
        *,
        adapter: SpatialPrunerAdapter,
        temporal_prompt: TemporalPromptEncoder,
        spatial_head: PatchScoreHead,
        joint_head: PatchScoreHead,
        text_tail: nn.Module,
        hidden_size: int = 768,
        depth: int = 8,
        temporal_query_count: int = 16,
        num_heads: int = 12,
        frame_summary: Literal["mean", "attention"] = "mean",
    ) -> None:
        """Build the three-head depth-gated training candidate.

        Args:
            adapter (SpatialPrunerAdapter): Inherited M4.1 computation boundary.
            temporal_prompt (TemporalPromptEncoder): Independent temporal
                question-conditioning stack.
            spatial_head (PatchScoreHead): Clean replay score head.
            joint_head (PatchScoreHead): Conditioned deployment score head.
            text_tail (nn.Module): Shared trainable text suffix.
            hidden_size (int): Shared hidden width.
            depth (int): Aligned spatial/temporal depth.
            temporal_query_count (int): Temporal query count.
            num_heads (int): Temporal attention head count.
            frame_summary (Literal["mean", "attention"]): Existing mean or
                learned per-layer attention summaries; defaults to mean.

        Returns:
            None.

        Raises:
            ValueError: The summary method is unknown or attention pooling is
                requested without the no-padding cache contract.
        """
        super().__init__(
            adapter=adapter,
            temporal_prompt=temporal_prompt,
            joint_head=joint_head,
            text_tail=text_tail,
            hidden_size=hidden_size,
            depth=depth,
            temporal_query_count=temporal_query_count,
            num_heads=num_heads,
        )
        self.spatial_head: PatchScoreHead = spatial_head
        self.temporal_head: TemporalRelevanceHead = TemporalRelevanceHead(hidden_size)
        # Initialize new pooling weights after the auxiliary head so all
        # previously shared weights retain their mean-mode initialization.
        if frame_summary != "mean":
            self._configure_frame_summary(frame_summary, num_heads)

    def _clean_patch_layer(
        self,
        layer_index: int,
        patches: torch.Tensor,
        spatial_query_state: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run one complete gate-disabled spatial layer.

        Args:
            layer_index (int): Zero-based spatial layer index.
            patches (torch.Tensor): Incoming refined patches ``(B,F,P,H)``.
            spatial_query_state (torch.Tensor): This layer's spatial queries
                ``(B,K_s,H)``.
            patch_mask (torch.Tensor): Real-patch mask ``(B,F,P)``.

        Returns:
            torch.Tensor: Completed clean patches for the next spatial layer.
        """
        crossed: torch.Tensor = self.adapter.spatial_cross_attention(
            layer_index,
            patches,
            spatial_query_state,
            patch_mask,
        )
        return self.adapter.spatial_remainder(layer_index, crossed, patch_mask)

    def _clean_patch_pass(
        self,
        initial_patches: torch.Tensor,
        spatial_states: tuple[torch.Tensor, ...],
        patch_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run a gate-disabled patch-stack pass with no temporal work.

        Args:
            initial_patches (torch.Tensor): Initial refined patches ``(B,F,P,H)``.
            spatial_states (tuple[torch.Tensor, ...]): Per-layer spatial queries.
            patch_mask (torch.Tensor): Boolean real-patch mask ``(B,F,P)``.

        Returns:
            torch.Tensor: Clean final refined patches ``(B,F,P,H)``.
        """
        patches: torch.Tensor = initial_patches
        layer_index: int
        for layer_index in range(self.depth):
            patches = self._clean_patch_layer(
                layer_index,
                patches,
                spatial_states[layer_index],
                patch_mask,
            )
        return patches

    def forward(self, batch: TemporalPrunerBatch) -> TrainingPrunerOutput:
        """Return the three supervised outputs for one batch.

        Args:
            batch (TemporalPrunerBatch): Exact M6.3 batch.

        Returns:
            TrainingPrunerOutput: Spatial, temporal, and joint logits plus masks.
        """
        timing: _Timing = self._frame_timing(batch)
        encoding, spatial_states, temporal_states = self._prepare_shared_states(batch)
        spatial: torch.Tensor = self._clean_patch_pass(
            encoding.refined_patches,
            spatial_states,
            batch.patch_mask,
        )
        conditioned: torch.Tensor
        temporal: torch.Tensor
        conditioned, temporal = self._conditioned_pass(
            encoding,
            spatial_states,
            temporal_states,
            batch,
            timing,
        )
        return self._training_output(
            encoding,
            spatial,
            temporal,
            conditioned,
            batch,
            timing,
            spatial_head=self.spatial_head,
            temporal_head=self.temporal_head,
        )
