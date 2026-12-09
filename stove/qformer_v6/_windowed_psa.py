# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shifted-window patch self-attention on an 8x8 group grid.

Replaces v2/v3's full ``PatchSelfAttn`` with a Swin-style windowed
variant: 4x4 non-overlapping windows, wrap-around shift on odd
layers (no pad / no mask).

Layout assumption: ``groups`` is shape ``(1, 64, D)`` with the 64
tokens laid out row-major on an 8x8 spatial grid. v3+ uses
SigLIP2-base-patch32-256 which produces exactly this geometry
natively (no 2x2 pool, the patch grid IS the group grid).

For ``shift=True`` (odd layers), we ``torch.roll(shifts=(-2,-2))``
the 8x8 grid before partitioning. This wraps tokens around the grid
edges so the partition boundary moves diagonally by half a window.
Wrap-around (rather than Swin's pad-and-mask) is correct here because:

  * The grid is small (8x8). Any token sees at least one wrapped
    neighbor across the layer alternation.
  * There is no notion of "image padding" on a SigLIP2 feature
    grid -- it's a learned encoding over the full image, so a
    "wrap" is no worse than the standard pad-and-mask boundary
    handling and avoids the masking machinery.

After attention, the inverse roll restores the original layout so
downstream layers (and the residual stream) see tokens in their
original order.
"""

import torch
import torch.nn as nn

# Geometry constants. v3+ pins the group grid to 8x8 via SigLIP2-base-
# patch32-256 (no 2x2 pool). Keeping these as named constants instead
# of magic numbers makes the windowed reshape readable.
GRID_SIDE = 8  # 8x8 group grid
WINDOW_SIDE = 4  # 4x4 windows
NUM_WINDOWS_PER_SIDE = GRID_SIDE // WINDOW_SIDE  # = 2 -> 4 windows total
WINDOW_AREA = WINDOW_SIDE * WINDOW_SIDE  # = 16 tokens per window
SHIFT = WINDOW_SIDE // 2  # = 2; shift by half-window on odd layers


def _window_partition(grid: torch.Tensor) -> torch.Tensor:
    """Reshape ``(B, GRID_SIDE, GRID_SIDE, D)`` -> ``(B * num_windows, WINDOW_AREA, D)``.

    Each window is a contiguous WINDOW_SIDE x WINDOW_SIDE tile of the
    grid, flattened to ``WINDOW_AREA`` tokens. Windows from the same
    batch element are stacked along dim 0 so a single attention call
    handles all windows in parallel.
    """
    b, h, w, d = grid.shape
    # (B, n_h, win, n_w, win, D)
    x = grid.view(
        b, NUM_WINDOWS_PER_SIDE, WINDOW_SIDE, NUM_WINDOWS_PER_SIDE, WINDOW_SIDE, d
    )
    # (B, n_h, n_w, win, win, D)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    # (B * n_h * n_w, win*win, D)
    return x.view(b * NUM_WINDOWS_PER_SIDE * NUM_WINDOWS_PER_SIDE, WINDOW_AREA, d)


def _window_unpartition(windows: torch.Tensor, batch: int) -> torch.Tensor:
    """Inverse of ``_window_partition``: ``(B * nw, WA, D)`` -> ``(B, H, W, D)``."""
    d = windows.shape[-1]
    # (B, n_h, n_w, win, win, D)
    x = windows.view(
        batch, NUM_WINDOWS_PER_SIDE, NUM_WINDOWS_PER_SIDE, WINDOW_SIDE, WINDOW_SIDE, d
    )
    # (B, n_h, win, n_w, win, D)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(batch, GRID_SIDE, GRID_SIDE, d)


class PatchSelfAttnWindowed4x4Shifted(nn.Module):
    """Pre-LN windowed self-attention with wrap-around shift, residual.

    ``shift=False``: standard 4x4 window partition.
    ``shift=True``:  ``torch.roll(shifts=(-SHIFT,-SHIFT))`` before
                     partition, inverse roll after.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_heads: int = 12,
        *,
        shift: bool,
    ) -> None:
        super().__init__()
        self.shift = shift
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(
            hidden_size,
            num_heads,
            batch_first=True,
        )

    def forward(self, groups: torch.Tensor) -> torch.Tensor:
        """Return ``groups + windowed_attn(LN(groups))``.

        ``groups`` shape: ``(B, GRID_SIDE * GRID_SIDE, D)`` i.e. ``(B, 64, D)``.
        """
        b, n, d = groups.shape
        assert n == GRID_SIDE * GRID_SIDE, (
            f"PatchSelfAttnWindowed4x4Shifted expects {GRID_SIDE*GRID_SIDE} "
            f"tokens per sample (an {GRID_SIDE}x{GRID_SIDE} grid); got n={n}"
        )

        g_norm = self.layer_norm(groups)
        grid = g_norm.view(b, GRID_SIDE, GRID_SIDE, d)

        if self.shift:
            # Wrap-around shift: tokens that were at the partition
            # boundary now meet at the window center. dims (1,2) are
            # the spatial dims.
            grid = torch.roll(grid, shifts=(-SHIFT, -SHIFT), dims=(1, 2))

        windows = _window_partition(grid)  # (B*nw, WA, D)
        # need_weights=False -> fused SDPA (flash/mem-efficient); weights
        # discarded anyway, so output-equivalent.
        attended, _ = self.attn(windows, windows, windows, need_weights=False)
        out_grid = _window_unpartition(attended, b)  # (B, H, W, D)

        if self.shift:
            # Inverse roll -- restore original spatial layout so the
            # residual add (and downstream layers) see tokens in
            # their original order.
            out_grid = torch.roll(out_grid, shifts=(SHIFT, SHIFT), dims=(1, 2))

        out = out_grid.view(b, n, d)
        return groups + out
