"""Shared batch types and frame-pair pooling for Puget."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import nn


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
            contract for unmasked attention and shape-only vision/position paths.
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


class _TemporalPrunerBase:
    """Compute timestamps and pool scores on adjacent frame pairs."""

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
