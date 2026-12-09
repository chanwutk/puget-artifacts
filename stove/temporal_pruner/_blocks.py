# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pre-normalized recurrent blocks for temporal frame reasoning."""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from stove.pruner._flash import (
    required_flash_attention_backend,
    required_flash_cross_attention,
)
from ._rope import ContinuousTimeRoPE

# Match every dropout site in the canonical M4.1 pruner blocks.
_DROPOUT_PROBABILITY: float = 0.1

# Match M4.1's BERT/InstructBLIP-style scratch initialization.
_INITIALIZER_STD: float = 0.02


def _zero_padding(hidden: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Force padded frame rows to exact zero after a residual sublayer.

    Args:
        hidden (torch.Tensor): Frame states with shape ``(B, F, H)``.
        valid_mask (torch.Tensor): Valid-frame mask with shape ``(B, F)``.

    Returns:
        torch.Tensor: States with invalid frame rows set to exact zero.
    """
    return hidden.masked_fill(~valid_mask.unsqueeze(-1), 0.0)


class RotarySelfAttention(nn.Module):
    """Apply bidirectional multi-head self-attention with timestamp RoPE.

    RoPE is applied to projected Q/K independently within every head, which
    preserves the conventional attention geometry while allowing continuous
    physical timestamps instead of integer token positions.

    Attributes:
        hidden_size (int): Residual feature width ``H``.
        num_heads (int): Number of attention heads.
        head_size (int): Per-head feature width ``D = H / num_heads``.
        query_projection (nn.Linear): Learned Q projection.
        key_projection (nn.Linear): Learned K projection.
        value_projection (nn.Linear): Learned V projection.
        rope (ContinuousTimeRoPE): Per-head continuous timestamp rotation.
        attention_dropout (nn.Dropout): Attention-probability dropout.
        output_projection (nn.Linear): Concatenated-head output projection.
    """

    def __init__(self, hidden_size: int, num_heads: int) -> None:
        """Build timestamp-aware self-attention.

        Args:
            hidden_size (int): Positive residual feature width ``H``.
            num_heads (int): Positive head count dividing ``hidden_size``.

        Returns:
            None.

        Raises:
            ValueError: If dimensions cannot define even-width attention heads.

        """
        super().__init__()
        if hidden_size <= 0 or num_heads <= 0:
            raise ValueError("hidden_size and num_heads must be positive")
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        head_size: int = hidden_size // num_heads
        if head_size % 2 != 0:
            raise ValueError("per-head width must be even for timestamp RoPE")

        self.hidden_size: int = hidden_size
        self.num_heads: int = num_heads
        self.head_size: int = head_size
        self.query_projection: nn.Linear = nn.Linear(hidden_size, hidden_size)
        self.key_projection: nn.Linear = nn.Linear(hidden_size, hidden_size)
        self.value_projection: nn.Linear = nn.Linear(hidden_size, hidden_size)
        self.rope: ContinuousTimeRoPE = ContinuousTimeRoPE(head_size)
        self.attention_dropout: nn.Dropout = nn.Dropout(_DROPOUT_PROBABILITY)
        self.output_projection: nn.Linear = nn.Linear(hidden_size, hidden_size)

    def _split_heads(self, hidden: torch.Tensor) -> torch.Tensor:
        """Split a hidden-width projection into attention heads.

        Args:
            hidden (torch.Tensor): Projected states with shape ``(B, F, H)``.

        Returns:
            torch.Tensor: Head-major states with shape ``(B, heads, F, D)``.
        """
        batch_size: int = hidden.shape[0]
        frame_count: int = hidden.shape[1]
        split: torch.Tensor = hidden.reshape(  # (B, F, heads, D)
            batch_size,
            frame_count,
            self.num_heads,
            self.head_size,
        )
        return split.transpose(1, 2)  # (B, heads, F, D)

    def forward(
        self,
        hidden: torch.Tensor,
        frame_timestamps: torch.Tensor,
        valid_frame_mask: torch.Tensor | None,
        *,
        rope_factors: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Attend bidirectionally across valid frames using rotated Q/K.

        Args:
            hidden (torch.Tensor): Normalized frame states ``(B, F, H)``.
            frame_timestamps (torch.Tensor): Physical seconds ``(B, F)``.
            valid_frame_mask (torch.Tensor | None): Boolean valid-frame mask
                ``(B, F)``, or ``None`` for unpadded, Flash-enforced attention.
            rope_factors (tuple[torch.Tensor, torch.Tensor] | None): Optional
                shared FP32 cosine/sine factors shaped ``(B, 1, F, D/2)``.

        Returns:
            torch.Tensor: Attention output with shape ``(B, F, H)``.
        """
        batch_size: int = hidden.shape[0]
        frame_count: int = hidden.shape[1]
        query: torch.Tensor = self._split_heads(  # (B, heads, F, D)
            self.query_projection(hidden)
        )
        key: torch.Tensor = self._split_heads(  # (B, heads, F, D)
            self.key_projection(hidden)
        )
        value: torch.Tensor = self._split_heads(  # (B, heads, F, D)
            self.value_projection(hidden)
        )
        query, key = self.rope(  # Each: (B, heads, F, D)
            query,
            key,
            frame_timestamps,
            rope_factors=rope_factors,
        )

        # SDPA's boolean mask keeps True keys, unlike MHA's padding mask.
        attention_mask: torch.Tensor | None = (  # (B,1,1,F), or None
            None if valid_frame_mask is None else valid_frame_mask[:, None, None, :]
        )
        with (
            required_flash_attention_backend()
            if attention_mask is None
            else nullcontext()
        ):
            attended: torch.Tensor = F.scaled_dot_product_attention(  # (B,h,F,D)
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=self.attention_dropout.p if self.training else 0.0,
            )
        merged: torch.Tensor = attended.transpose(1, 2).reshape(  # (B,F,H)
            batch_size,
            frame_count,
            self.hidden_size,
        )
        return self.output_projection(merged)  # (B, F, H)


class TemporalFeedForward(nn.Module):
    """Implement the temporal ``H -> 4H -> H`` GELU branch with dropout.

    Attributes:
        input_projection (nn.Linear): Hidden-to-fourfold expansion.
        activation (nn.GELU): Fixed GELU nonlinearity.
        hidden_dropout (nn.Dropout): Dropout after the hidden activation.
        output_projection (nn.Linear): Fourfold-to-hidden projection.
    """

    def __init__(self, hidden_size: int) -> None:
        """Build the fourfold feed-forward transformation.

        Args:
            hidden_size (int): Positive residual feature width ``H``.

        Returns:
            None.
        """
        super().__init__()
        intermediate_size: int = 4 * hidden_size
        self.input_projection: nn.Linear = nn.Linear(hidden_size, intermediate_size)
        self.activation: nn.GELU = nn.GELU()
        self.hidden_dropout: nn.Dropout = nn.Dropout(_DROPOUT_PROBABILITY)
        self.output_projection: nn.Linear = nn.Linear(intermediate_size, hidden_size)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Transform normalized frame states without applying a residual.

        Args:
            hidden (torch.Tensor): States with shape ``(B, F, H)``.

        Returns:
            torch.Tensor: Transformed states with shape ``(B, F, H)``.
        """
        expanded: torch.Tensor = self.input_projection(hidden)  # (B, F, 4H)
        activated: torch.Tensor = self.activation(expanded)  # (B, F, 4H)
        dropped: torch.Tensor = self.hidden_dropout(activated)  # (B, F, 4H)
        return self.output_projection(dropped)  # (B, F, H)


class TemporalBlock(nn.Module):
    """Apply query cross-attention, timestamp self-attention, and an FFN.

    Every sublayer is pre-normalized and residual. Invalid frame rows are reset
    to zero after every residual so padding cannot recur into later layers.

    Attributes:
        hidden_size (int): Residual feature width ``H``.
        num_heads (int): Number of attention heads.
        cross_layernorm (nn.LayerNorm): Frame pre-norm for cross-attention.
        cross_attention (nn.MultiheadAttention): Frame-to-query attention;
            FlashAttention is mandatory on CUDA.
        cross_output_dropout (nn.Dropout): Cross-attention residual dropout.
        self_layernorm (nn.LayerNorm): Frame pre-norm for temporal attention.
        self_attention (RotarySelfAttention): Timestamp-aware frame attention.
        self_output_dropout (nn.Dropout): Self-attention residual dropout.
        ffn_layernorm (nn.LayerNorm): Frame pre-norm for the terminal FFN.
        ffn (TemporalFeedForward): Fourfold GELU feed-forward branch.
        ffn_output_dropout (nn.Dropout): FFN residual-output dropout.
    """

    def __init__(self, hidden_size: int = 768, num_heads: int = 12) -> None:
        """Build a full M4.1-style temporal block.

        Args:
            hidden_size (int): Positive residual width; defaults to 768.
            num_heads (int): Positive attention-head count; defaults to 12.

        Returns:
            None.

        Raises:
            ValueError: If dimensions cannot define even-width attention heads.

        """
        super().__init__()
        if hidden_size <= 0 or num_heads <= 0:
            raise ValueError("hidden_size and num_heads must be positive")
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if (hidden_size // num_heads) % 2 != 0:
            raise ValueError("per-head width must be even for timestamp RoPE")
        self.hidden_size: int = hidden_size
        self.num_heads: int = num_heads
        self.cross_layernorm: nn.LayerNorm = nn.LayerNorm(hidden_size)
        self.cross_attention: nn.MultiheadAttention = nn.MultiheadAttention(
            hidden_size,
            num_heads,
            dropout=_DROPOUT_PROBABILITY,
            batch_first=True,
        )
        self.cross_output_dropout: nn.Dropout = nn.Dropout(_DROPOUT_PROBABILITY)
        self.self_layernorm: nn.LayerNorm = nn.LayerNorm(hidden_size)
        self.self_attention: RotarySelfAttention = RotarySelfAttention(
            hidden_size,
            num_heads,
        )
        self.self_output_dropout: nn.Dropout = nn.Dropout(_DROPOUT_PROBABILITY)
        self.ffn_layernorm: nn.LayerNorm = nn.LayerNorm(hidden_size)
        self.ffn: TemporalFeedForward = TemporalFeedForward(hidden_size)
        self.ffn_output_dropout: nn.Dropout = nn.Dropout(_DROPOUT_PROBABILITY)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Apply M4.1's BERT/InstructBLIP-style initialization in place.

        Returns:
            None.
        """
        child: nn.Module
        for child in self.modules():
            if isinstance(child, nn.Linear):
                nn.init.normal_(child.weight, mean=0.0, std=_INITIALIZER_STD)
                if child.bias is not None:
                    nn.init.zeros_(child.bias)
            elif isinstance(child, nn.MultiheadAttention):
                if child.in_proj_weight is not None:
                    nn.init.normal_(
                        child.in_proj_weight,
                        mean=0.0,
                        std=_INITIALIZER_STD,
                    )
                if child.in_proj_bias is not None:
                    nn.init.zeros_(child.in_proj_bias)
            elif isinstance(child, nn.LayerNorm) and child.elementwise_affine:
                nn.init.ones_(child.weight)
                nn.init.zeros_(child.bias)

    def forward(
        self,
        frame_states: torch.Tensor,
        temporal_query_states: torch.Tensor,
        frame_timestamps: torch.Tensor,
        valid_frame_mask: torch.Tensor,
        *,
        assume_no_frame_padding: bool = False,
        rope_factors: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run the frozen full temporal-block residual equations.

        Args:
            frame_states (torch.Tensor): Recurrent frame states ``(B, F, H)``.
            temporal_query_states (torch.Tensor): This layer's prompt-derived
                temporal query states ``(B, K, H)`` used as cross-attention K/V.
            frame_timestamps (torch.Tensor): Continuous physical seconds ``(B, F)``.
            valid_frame_mask (torch.Tensor): Boolean real-frame mask ``(B, F)``.
            assume_no_frame_padding (bool): Omit the attention mask and enforce
                Flash when the caller guarantees every frame is real; skip
                residual padding writes too. Defaults to ``False``.
            rope_factors (tuple[torch.Tensor, torch.Tensor] | None): Optional
                shared FP32 cosine/sine factors shaped ``(B, 1, F, D/2)``.

        Requirements:
            ``frame_states`` must have shape ``(B, F, H)`` with positive ``B``
            and ``F`` and ``H == hidden_size``. ``temporal_query_states`` must
            have shape ``(B, K, H)`` with positive ``K``. Both state tensors
            must be floating-point and share a dtype; outside autocast, that
            dtype must also match the block parameters. ``frame_timestamps``
            and the boolean ``valid_frame_mask`` must both have shape ``(B, F)``,
            every mask row must contain a valid frame, and all inputs and block
            parameters must share a device.

        Returns:
            torch.Tensor: Updated recurrent frame states ``(B, F, H)`` with
            invalid rows exactly zero.

        """
        normalized_frame: torch.Tensor = self.cross_layernorm(frame_states)  # (B,F,H)
        cross_output: torch.Tensor = required_flash_cross_attention(  # (B, F, H)
            self.cross_attention,
            normalized_frame,
            temporal_query_states,
            temporal_query_states,
        )
        frame_states = frame_states + self.cross_output_dropout(cross_output)  # (B,F,H)
        if not assume_no_frame_padding:
            frame_states = _zero_padding(frame_states, valid_frame_mask)  # (B, F, H)

        self_input: torch.Tensor = self.self_layernorm(frame_states)  # (B, F, H)
        self_output: torch.Tensor = self.self_attention(  # (B, F, H)
            self_input,
            frame_timestamps,
            None if assume_no_frame_padding else valid_frame_mask,
            rope_factors=rope_factors,
        )
        frame_states = frame_states + self.self_output_dropout(self_output)  # (B,F,H)
        if not assume_no_frame_padding:
            frame_states = _zero_padding(frame_states, valid_frame_mask)  # (B, F, H)

        ffn_delta: torch.Tensor = self.ffn(
            self.ffn_layernorm(frame_states)
        )  # (B, F, H)
        frame_states = frame_states + self.ffn_output_dropout(ffn_delta)  # (B,F,H)
        if not assume_no_frame_padding:
            frame_states = _zero_padding(frame_states, valid_frame_mask)  # (B, F, H)
        return frame_states
