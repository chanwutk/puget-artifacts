# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Mask-aware spatial pooling from patch states to frame summaries."""

from __future__ import annotations

import torch
from torch import nn

from stove.pruner._flash import required_flash_cross_attention


class MeanFrameSummary(nn.Module):
    """Preserve the parameter-free FP32 per-frame mean without RNG draws."""

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Summarize each unpadded frame independently.

        Args:
            patches (torch.Tensor): Post-cross-attention patches ``(B,F,P,H)``.

        Returns:
            torch.Tensor: Frame summaries ``(B,F,H)`` in the input dtype.
        """
        return (patches.sum(dim=-2, dtype=torch.float32) / patches.shape[-2]).to(
            dtype=patches.dtype
        )


class AttentionFrameSummary(nn.Module):
    """Summarize each frame with one learned probe and Flash attention.

    Attributes:
        probe (nn.Parameter): Initial query ``(1,1,H)``, shared across frames.
        attention (nn.MultiheadAttention): Trainable Q/K/V and output projections.
    """

    def __init__(self, hidden_size: int, num_heads: int) -> None:
        """Create one layer's summary query and standard attention projections.

        Args:
            hidden_size (int): Patch and summary feature width.
            num_heads (int): Attention head count.

        Returns:
            None.
        """
        super().__init__()
        self.probe: nn.Parameter = nn.Parameter(  # (1,1,H)
            torch.empty(1, 1, hidden_size)
        )
        nn.init.normal_(self.probe, mean=0.0, std=0.02)
        self.attention: nn.MultiheadAttention = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=0.0, batch_first=True
        )

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Attend to patches independently in every frame, without a residual.

        Args:
            patches (torch.Tensor): Post-cross-attention patches ``(B,F,P,H)``.

        Returns:
            torch.Tensor: Learned summaries ``(B,F,H)``.

        Requirements:
            All frames and patches are valid. Module/input devices match; dtype
            placement or autocast belongs to the caller. Each layer owns its
            pooler; no query state carries between frames or layers.
        """
        batch_size, frame_count, patch_count, hidden_size = patches.shape
        tokens: torch.Tensor = patches.reshape(  # (B*F,P,H)
            batch_size * frame_count, patch_count, hidden_size
        )
        query: torch.Tensor = self.probe.expand(  # (B*F,1,H)
            batch_size * frame_count, -1, -1
        ).to(dtype=tokens.dtype)
        summary: torch.Tensor = required_flash_cross_attention(  # (B*F,1,H)
            self.attention, query, tokens, tokens
        )
        return summary.reshape(batch_size, frame_count, hidden_size)


def masked_frame_mean_pool(
    patch_states: torch.Tensor,
    patch_mask: torch.Tensor,
    *,
    assume_no_patch_padding: bool = False,
) -> torch.Tensor:
    """Mean-pool only real patches within every frame.

    A frame with no real patches is treated as padding and its summary is exactly
    zero. Masked patch values never contribute, including when callers leave
    arbitrary finite padding values in ``patch_states``.
    The no-padding fast path trusts the caller's all-valid cache contract and
    computes the same FP32 mean without reading ``patch_mask``.

    Args:
        patch_states (torch.Tensor): Floating states with shape ``(B, F, P, H)``.
        patch_mask (torch.Tensor): Boolean real-patch mask with shape ``(B, F, P)``.
        assume_no_patch_padding (bool): Keyword-only all-valid contract; defaults
            to False. When True, every frame and patch must be real.

    Requirements:
        ``patch_states`` must have exactly four positive dimensions and use a
        floating-point dtype. ``patch_mask`` must have ``torch.bool`` dtype,
        match the first three state dimensions exactly, and share the state
        device. With ``assume_no_patch_padding=True``, the caller guarantees
        every mask entry is True; this is not checked in the hot path.

    Returns:
        torch.Tensor: Pooled states shaped ``(B, F, H)``. Empty padded frames
        are exactly zero.
    """
    if assume_no_patch_padding:
        return (
            patch_states.sum(dim=-2, dtype=torch.float32) / patch_states.shape[-2]
        ).to(
            dtype=patch_states.dtype
        )  # (B, F, H)
    masked_states: torch.Tensor = patch_states.masked_fill(  # (B, F, P, H)
        ~patch_mask.unsqueeze(-1), 0.0
    )
    valid_counts: torch.Tensor = patch_mask.sum(dim=-1)  # (B, F)
    valid_mask: torch.Tensor = valid_counts > 0  # (B, F)
    # Accumulate and divide in FP32. Large NaFlex patch counts such as 943 are
    # not exactly representable in BF16, so a BF16 denominator silently changes
    # the arithmetic mean (943 rounds to 944).
    denominator: torch.Tensor = (
        valid_counts.clamp_min(1).to(dtype=torch.float32).unsqueeze(-1)  # (B, F, 1)
    )
    # ``dtype=`` selects an FP32 accumulator without first materializing a full
    # FP32 copy of the large ``(B,F,P,H)`` NaFlex state tensor.
    hidden_fp32: torch.Tensor = (  # (B, F, H)
        masked_states.sum(dim=-2, dtype=torch.float32) / denominator
    )
    hidden: torch.Tensor = hidden_fp32.to(dtype=patch_states.dtype)  # (B, F, H)
    return hidden.masked_fill(~valid_mask.unsqueeze(-1), 0.0)  # (B, F, H)
