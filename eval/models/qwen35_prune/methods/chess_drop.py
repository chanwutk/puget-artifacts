# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""3D checkerboard drop on 2x2x2 groups.

Keeps groups where ``(t_pair + gi + gj) % 2 == 0`` -- a 3D extension
of a 2D checkerboard, alternating along both spatial axes AND across
cube pairs.  Retention rate is fixed at ~50% (exactly half when each
group axis is even).  No randomness, no seed; the keep mask is fully
determined by ``grid_thw``.

Geometry helper + group-aligned merger live in
``eval/models/qwen35_prune/_group_keep.py``.
"""

import torch

from eval.models.qwen35_prune._group_keep import (
    group_aligned_merge,
    keep_per_patch_from_2x2x2_groups,
)


class ChessDrop:
    """Deterministic 3D-checkerboard drop on 2x2x2 groups."""

    name = "chess_drop"

    def __init__(self, *, device: torch.device) -> None:
        self._device = device

    # ------------------------------------------------------------------
    # Phase 1: prune
    # ------------------------------------------------------------------

    def prune(
        self,
        *,
        pil_frames,
        prompt: str,
        grid_thw: torch.Tensor,
        pixel_values: torch.Tensor,
        device: torch.device,
        timer,
    ) -> torch.BoolTensor:
        """Build the 3D-checker keep mask and broadcast to per-patch."""
        del pil_frames, prompt, pixel_values  # not used; protocol-required
        del timer  # no internal sub-buckets worth surfacing

        grid_t = int(grid_thw[0, 0].item())
        grid_h = int(grid_thw[0, 1].item())
        grid_w = int(grid_thw[0, 2].item())
        T_pair = grid_t // 2
        gh = grid_h // 2
        gw = grid_w // 2

        t_idx = torch.arange(T_pair, device=device)[:, None, None]
        i_idx = torch.arange(gh, device=device)[None, :, None]
        j_idx = torch.arange(gw, device=device)[None, None, :]
        group_keep = (t_idx + i_idx + j_idx) % 2 == 0
        return keep_per_patch_from_2x2x2_groups(group_keep, grid_thw, device)

    # ------------------------------------------------------------------
    # Phase 2: merge
    # ------------------------------------------------------------------

    def merge(
        self,
        *,
        kept_hidden: torch.Tensor,
        keep_per_patch: torch.BoolTensor,
        grid_thw: torch.Tensor,
        visual_module: torch.nn.Module,
        timer,
    ) -> tuple:
        """Shared group-aligned merge (mean-pad is a no-op here)."""
        del timer  # no sub-buckets in merge for this method
        return group_aligned_merge(kept_hidden, keep_per_patch, grid_thw, visual_module)
