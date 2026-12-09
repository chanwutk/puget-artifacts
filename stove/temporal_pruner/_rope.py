# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Continuous-time adjacent-pair rotary position encoding."""

from __future__ import annotations

import math

import torch
from torch import nn


class ContinuousTimeRoPE(nn.Module):
    """Rotate query and key heads from fractional physical timestamps.

    One FP32 phase tensor is computed from ``(B, F)`` timestamps, broadcast
    across heads, and reused for query and key. The persistent integer buffer
    preserves the initialized-candidate state contract while remaining exact
    under parent-module dtype conversions.

    Attributes:
        rotary_dim (int): Positive even channel width per attention head.
        base (float): Geometric inverse-frequency base.
        frequency_indices (torch.Tensor): Even channel indices shaped ``(D/2,)``.
    """

    def __init__(self, rotary_dim: int, *, base: float = 10_000.0) -> None:
        """Construct the fixed adjacent-pair frequency schedule.

        Args:
            rotary_dim (int): Positive even feature width ``D``.
            base (float): Positive finite geometric frequency base.

        Returns:
            None.

        Raises:
            ValueError: If the width or base cannot define RoPE.

        """
        super().__init__()
        if rotary_dim <= 0 or rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim must be positive and even; got {rotary_dim}")
        if not math.isfinite(base) or base <= 0.0:
            raise ValueError(f"base must be positive and finite; got {base}")
        self.rotary_dim: int = rotary_dim
        self.base: float = base
        frequency_indices: torch.Tensor = torch.arange(  # (D/2,)
            0, rotary_dim, 2, dtype=torch.long
        )
        self.frequency_indices: torch.Tensor
        self.register_buffer("frequency_indices", frequency_indices, persistent=True)

    @staticmethod
    def _rotate(
        values: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one FP32 adjacent-pair rotation and restore the input dtype.

        Args:
            values (torch.Tensor): Query or key heads shaped ``(B, heads, F, D)``.
            cosine (torch.Tensor): Broadcast factors shaped ``(B, 1, F, D/2)``.
            sine (torch.Tensor): Broadcast factors shaped ``(B, 1, F, D/2)``.

        Returns:
            torch.Tensor: Rotated heads with the input shape and dtype.
        """
        paired: torch.Tensor = values.float().reshape(  # (B,h,F,D/2,2)
            *values.shape[:-1], values.shape[-1] // 2, 2
        )
        even: torch.Tensor = paired[..., 0]  # (B, heads, F, D/2)
        odd: torch.Tensor = paired[..., 1]  # (B, heads, F, D/2)
        rotated: torch.Tensor = torch.stack(  # (B, heads, F, D/2, 2)
            (even * cosine - odd * sine, even * sine + odd * cosine), dim=-1
        )
        return rotated.flatten(start_dim=-2).to(dtype=values.dtype)  # (B,h,F,D)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        timestamps: torch.Tensor,
        *,
        rope_factors: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate query and key once from frame timestamps in seconds.

        Args:
            query (torch.Tensor): Floating query heads shaped ``(B, heads, F, D)``.
            key (torch.Tensor): Floating key heads with the same shape and dtype.
            timestamps (torch.Tensor): Real numeric physical seconds shaped
                ``(B, F)``; converted to FP32 without integer quantization.
            rope_factors (tuple[torch.Tensor, torch.Tensor] | None): Optional
                FP32 cosine/sine shaped ``(B, 1, F, D/2)`` from
                ``position_factors``; reuse across layers with this schedule.

        Requirements:
            ``query`` must have exactly four dimensions with
            ``D == rotary_dim``. ``key`` must match its shape and dtype exactly,
            and both tensors must be floating-point. ``timestamps`` must have
            shape ``(B, F)`` and a real, non-boolean numeric dtype. Query, key,
            timestamps, factors, and the RoPE buffers must share a device.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Rotated query and key tensors.

        """
        cosine: torch.Tensor  # (B, 1, F, D/2)
        sine: torch.Tensor  # (B, 1, F, D/2)
        cosine, sine = (
            self.position_factors(timestamps) if rope_factors is None else rope_factors
        )
        return self._rotate(query, cosine, sine), self._rotate(key, cosine, sine)

    def position_factors(
        self, timestamps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare FP32 timestamp rotations once for a shared layer schedule.

        Args:
            timestamps (torch.Tensor): Physical seconds shaped ``(B, F)`` on
                the buffer device; fractional positions remain differentiable.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: FP32 cosine/sine factors, each
            shaped ``(B, 1, F, D/2)``, without changing persistent state.
        """
        # Derive rather than store floating frequencies so ``module.to(dtype=...)``
        # can never quantize the FP32 physical-time phase schedule.
        frequency_indices_fp32: torch.Tensor = self.frequency_indices.to(  # (D/2,)
            dtype=torch.float32
        )
        base: torch.Tensor = torch.tensor(  # ()
            self.base, dtype=torch.float32, device=self.frequency_indices.device
        )
        inverse_frequency: torch.Tensor = torch.pow(  # (D/2,)
            base, -frequency_indices_fp32 / self.rotary_dim
        )
        phase: torch.Tensor = (  # (B, F, D/2)
            timestamps.to(dtype=torch.float32).unsqueeze(-1) * inverse_frequency
        )
        cosine: torch.Tensor = torch.cos(phase).unsqueeze(1)  # (B,1,F,D/2)
        sine: torch.Tensor = torch.sin(phase).unsqueeze(1)  # (B,1,F,D/2)
        return cosine, sine
