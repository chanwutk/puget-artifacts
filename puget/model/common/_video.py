"""Shared batch types and frame-pair pooling for Puget."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch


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
        all_patches_valid (bool | None): CPU-checked padding status for the
            unmodified mask. Leave unset when constructing a batch directly.
    """

    vision_inputs: torch.Tensor
    text_inputs: torch.Tensor
    patch_mask: torch.Tensor
    frame_timestamps: torch.Tensor
    spatial_shapes: torch.Tensor | None = None
    text_attention_mask: torch.Tensor | None = None
    all_patches_valid: bool | None = None

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> TemporalPrunerBatch:
        """Move tensors and check for padding on CPU before transferring."""
        batch = self
        if self.patch_mask.device.type == "cpu":
            batch = self.check_patch_mask()
        return replace(
            batch,
            **{name: tensor.to(device, non_blocking=non_blocking)
               for name, tensor in vars(batch).items() if isinstance(tensor, torch.Tensor)},
        )

    def check_patch_mask(self) -> TemporalPrunerBatch:
        """Record whether the patch mask is entirely real."""
        if self.all_patches_valid is not None:
            return self
        return replace(self, all_patches_valid=bool(self.patch_mask.all()))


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


def frame_timing(batch: TemporalPrunerBatch) -> _Timing:
    """Keep decoder-clock frame timestamps and derive final cube validity.

    Args:
        batch (TemporalPrunerBatch): Video patch inputs and frame timestamps.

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


def pool_patch_logits(
    logits: torch.Tensor,
    patch_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Average adjacent frame logits onto the cube-patch grid.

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
