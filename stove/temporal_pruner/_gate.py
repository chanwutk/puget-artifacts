# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Identity-initialized channel-wise residual gating."""

from __future__ import annotations

import torch
from torch import nn


class ChannelResidualGate(nn.Module):
    """Add a residual through a zero-initialized unconstrained channel gate.

    This is a LayerScale/ReZero-style ``base + gate * residual`` primitive. The
    gate has no sigmoid or other constraint, so zero initialization makes the
    operation an exact identity while allowing positive or negative learned
    residual scaling later.

    Attributes:
        hidden_size (int): Size of the gated final channel axis.
        gate (nn.Parameter): Unconstrained zero-initialized vector ``(H,)``.
    """

    def __init__(self, hidden_size: int) -> None:
        """Create a zero-initialized channel gate.

        Args:
            hidden_size (int): Positive final-axis width ``H``.

        Returns:
            None.

        Raises:
            ValueError: If ``hidden_size`` is not positive.

        """
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive; got {hidden_size}")
        self.hidden_size: int = hidden_size
        self.gate: nn.Parameter = nn.Parameter(torch.zeros(hidden_size))  # (H,)

    def forward(
        self,
        base: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``base + gate * residual`` with broadcasting over outer axes.

        Args:
            base (torch.Tensor): Floating base states with shape ``(..., H)``.
            residual (torch.Tensor): Floating residual broadcastable to the base,
                e.g. frame summaries ``(B,F,1,H)`` for patches ``(B,F,P,H)``.

        Requirements:
            ``base`` and ``residual`` must have compatible non-scalar shapes
            ending in ``H == hidden_size``. Both must be floating-point, share a
            dtype and device, and reside on the gate parameter's device.

        Returns:
            torch.Tensor: Gated states with shape ``(..., H)``.

        """
        gate: torch.Tensor = self.gate.to(dtype=base.dtype)  # (H,)
        return base + gate * residual  # (..., H)
