# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Ordered trainable fusion for the two frames in one temporal cube."""

from __future__ import annotations

import torch
from torch import nn


class TwoFrameLinearFusion(nn.Module):
    """Fuse ordered frame states with ``Linear([frame0; frame1])``.

    The projection is initialized as ``[0.5 I | 0.5 I]`` with zero bias, so it
    starts as the arithmetic mean while retaining separate trainable column
    blocks for frame 0 and frame 1.

    Attributes:
        hidden_size (int): Feature width of each input and output frame state.
        projection (nn.Linear): Ordered ``2H -> H`` trainable projection.
    """

    def __init__(self, hidden_size: int, *, bias: bool = True) -> None:
        """Build a two-frame fusion initialized to the exact mean map.

        Args:
            hidden_size (int): Positive feature width ``H``.
            bias (bool): Whether to include a bias, initialized to zero.

        Returns:
            None.

        Raises:
            ValueError: If ``hidden_size`` is not positive.

        """
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive; got {hidden_size}")
        self.hidden_size: int = hidden_size
        self.projection: nn.Linear = nn.Linear(2 * hidden_size, hidden_size, bias=bias)
        self.reset_to_mean()

    @torch.no_grad()
    def reset_to_mean(self) -> None:
        """Reset the projection to ``[0.5 I | 0.5 I]`` and zero bias.

        Returns:
            None.
        """
        identity: torch.Tensor = torch.eye(  # (H, H)
            self.hidden_size,
            dtype=self.projection.weight.dtype,
            device=self.projection.weight.device,
        )
        mean_weight: torch.Tensor = torch.cat(  # (H, 2H)
            (0.5 * identity, 0.5 * identity), dim=1
        )
        self.projection.weight.copy_(mean_weight)
        if self.projection.bias is not None:
            self.projection.bias.zero_()

    def forward(self, frame_states: torch.Tensor) -> torch.Tensor:
        """Fuse an ordered pair of frame states.

        Args:
            frame_states (torch.Tensor): Floating states with shape
                ``(..., 2, H)`` in ``[frame0, frame1]`` order.

        Requirements:
            ``frame_states`` must have at least two dimensions, contain exactly
            two ordered frames on its penultimate axis, end in
            ``H == hidden_size``, use a floating-point dtype, and share a device
            with the projection parameters.

        Returns:
            torch.Tensor: Cube states with shape ``(..., H)``.

        """
        concatenated_shape: tuple[int, ...] = (
            *frame_states.shape[:-2],
            2 * self.hidden_size,
        )
        concatenated: torch.Tensor = frame_states.reshape(  # (..., 2H)
            concatenated_shape
        )
        return self.projection(concatenated)  # (..., H)
