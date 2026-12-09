# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Learned one-dimensional position interpolation over valid video frames."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class LearnedNormalizedPosition1D(nn.Module):
    """Resize a learned position table across each valid frame sequence.

    This is the one-dimensional analogue of SigLIP2's learned spatial-position
    resize: bilinear interpolation with center-aligned pixels and antialiasing.
    Invalid trailing frames stay exactly zero. Physical timestamps do not enter
    this module; continuous-time RoPE owns that separate signal.

    Attributes:
        hidden_size (int): Positional embedding width ``H``.
        num_knots (int): Number of uniformly spaced learned positions.
        knots (nn.Parameter): Learned table with shape ``(num_knots, H)``.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        num_knots: int = 128,
        init_std: float = 0.02,
    ) -> None:
        """Create and normally initialize a learned position table.

        Initialization follows the run's ambient PyTorch RNG; the experiment
        seed therefore controls it without installing a constructor-local RNG.

        Args:
            hidden_size (int): Positive embedding width ``H``.
            num_knots (int): Number of uniformly spaced knots; at least two.
            init_std (float): Positive finite normal-initialization standard deviation.

        Returns:
            None.

        Raises:
            ValueError: If a dimension or initialization scale is invalid.

        """
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive; got {hidden_size}")
        if num_knots < 2:
            raise ValueError(f"num_knots must be at least 2; got {num_knots}")
        if not math.isfinite(init_std) or init_std <= 0.0:
            raise ValueError(f"init_std must be positive and finite; got {init_std}")
        self.hidden_size: int = hidden_size
        self.num_knots: int = num_knots
        self.knots: nn.Parameter = nn.Parameter(  # (K, H)
            torch.empty(num_knots, hidden_size)
        )
        nn.init.normal_(self.knots, mean=0.0, std=init_std)

    def forward(
        self, valid_mask: torch.Tensor, *, assume_no_frame_padding: bool = False
    ) -> torch.Tensor:
        """Interpolate the table to each row's valid frame count.

        Args:
            valid_mask (torch.Tensor): Boolean leading-prefix mask shaped
                ``(B, F_max)``.
            assume_no_frame_padding (bool): Reuse the caller's all-valid input
                guarantee to interpolate once and broadcast across the batch,
                without reading mask counts on the CPU. Defaults to ``False``.

        Requirements:
            ``valid_mask`` must be a two-dimensional ``torch.bool`` tensor with
            positive dimensions on the knot parameter's device. Every row must
            contain at least one valid frame, and valid frames must form one
            contiguous leading prefix. When ``assume_no_frame_padding`` is
            true, every mask entry must be valid; the input boundary, not this
            tensor calculation, establishes that guarantee.

        Returns:
            torch.Tensor: Position embeddings shaped ``(B, F_max, H)``;
            padded frame rows are exactly zero.

        """
        batch_size: int
        max_frames: int
        batch_size, max_frames = valid_mask.shape

        # Match SigLIP2's public learned-position resize convention exactly:
        # a 4-D image-like tensor, bilinear interpolation, center alignment,
        # and antialiasing. Height is the inert spatial axis; width is time.
        source: torch.Tensor = self.knots.transpose(0, 1)[None, :, None, :]  # (1,H,1,K)
        if assume_no_frame_padding:
            resized: torch.Tensor = F.interpolate(  # (1,H,1,F_max)
                source,
                size=(1, max_frames),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            # Every row uses the same positions. Preserve the original output
            # layout; expand's backward combines gradients into the one table.
            return (
                resized.squeeze(2)
                .transpose(1, 2)
                .expand(batch_size, -1, -1)
                .contiguous()
            )  # (B,F_max,H)
        counts: list[int] = valid_mask.sum(dim=1).tolist()
        output: torch.Tensor = self.knots.new_zeros(  # (B, F_max, H)
            (batch_size, max_frames, self.hidden_size)
        )
        for row_index, valid_count in enumerate(counts):
            resized = F.interpolate(  # (1, H, 1, F_valid)
                source,
                size=(1, valid_count),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            sequence: torch.Tensor = resized[0, :, 0, :].transpose(0, 1)  # (F_valid,H)
            output[row_index, :valid_count] = sequence
        return output
