# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""FastSAM + open-vocab CLIP fallback + per-group keep + group-aligned
spatial merger.

The original (pre-framework) pruning approach in this repo, refactored
into the ``PrunerMerger`` shape and updated to decide at the merged-group
level (32x32 px = 2x2 raw patches per group) so the keep mask is
2x2-aligned by construction. prune() runs FastSAM on cube-leader frames
using the question as a text prompt, then maps masks onto the Qwen
group grid (``gh``, ``gw``) and broadcasts to per-patch resolution;
merge() delegates to the shared ``group_aligned_merge`` helper (in
``_group_keep.py``). Because every alive group is fully kept, the
helper's mean-pad branch is a no-op for this method (same convention
as AutoGaze / random_drop / chess_drop).
"""

from typing import Union

import numpy as np
import torch
from PIL import Image as _PILImage

from eval.models.qwen35_prune._group_keep import (
    group_aligned_merge,
    keep_per_patch_from_group_mask,
)
from eval.models.qwen35_prune._mask_select import (
    _clip_group_fallback,
    _select_groups_from_mask,
)
from eval.models.qwen35_prune._segmenter import _FastSAMSegmenter

# Qwen3.5 spatial-merge: every 2 raw patches per axis fold into one
# merged group, so a group is 32x32 px (= 2 * 16-px patches).
_GROUP_PX = 32
_MERGE_SIZE = 2


class FastSamMeanPad:
    """FastSAM/CLIP per-group pruner + group-aligned merger.

    Name retained for sweep compatibility; "mean-pad" is now a no-op
    because the per-group keep mask is already 2x2-aligned when
    broadcast to per-patch.
    """

    name = "fastsam_meanpad"

    def __init__(
        self,
        *,
        device: torch.device,
        weights: str = "FastSAM-s.pt",
        batch_size: Union[int, str] = 32,
        coverage_thresh: float = 0.25,
        fallback_top_frac: float = 0.25,
    ) -> None:
        self._device = device
        self._segmenter = _FastSAMSegmenter(
            device, weights=weights, batch_size=int(batch_size)
        )
        self.coverage_thresh = float(coverage_thresh)
        self.fallback_top_frac = float(fallback_top_frac)

    # ------------------------------------------------------------------
    # Phase 1: prune
    # ------------------------------------------------------------------

    def prune(
        self,
        *,
        pil_frames,
        prompt: str,
        grid_thw: torch.Tensor,
        pixel_values: torch.Tensor,  # unused; here for protocol consistency
        device: torch.device,
        timer,
    ) -> torch.BoolTensor:
        """FastSAM on cube-leader frames; CLIP fallback per empty mask.

        Qwen pairs ``(f0, f1), (f2, f3), ...`` into cubes; we segment
        the cube-leader (even-indexed) frame and apply that mask to
        BOTH patch positions of the cube.
        """
        del pixel_values  # FastSAM operates on PIL frames directly

        patches_h = int(grid_thw[0, 1].item())
        patches_w = int(grid_thw[0, 2].item())
        # Merged-group grid: each group is 2x2 raw patches.
        groups_h = patches_h // _MERGE_SIZE
        groups_w = patches_w // _MERGE_SIZE

        leaders = pil_frames[::2]
        with timer("fastsam_ms"):
            masks = self._segmenter.segment_frames(leaders, prompt)

        # Mask pixel grid the GROUP grid is aligned to (32 px per group).
        target_h = groups_h * _GROUP_PX
        target_w = groups_w * _GROUP_PX

        with timer("clip_score_ms"):
            self._segmenter._ensure_clip()
            cube_keep_groups: list[np.ndarray] = (
                []
            )  # per leader: (groups_h, groups_w) bool
            for frame, mask in zip(leaders, masks):
                if mask is not None and mask.shape != (target_h, target_w):
                    m_img = _PILImage.fromarray(mask.astype(np.uint8) * 255).resize(
                        (target_w, target_h), resample=_PILImage.NEAREST
                    )
                    mask_resized = np.asarray(m_img) > 127
                else:
                    mask_resized = mask
                keep_g = _select_groups_from_mask(
                    mask_resized, groups_h, groups_w, self.coverage_thresh
                )
                if not keep_g.any():
                    frame_resized = frame.resize((target_w, target_h))
                    keep_g = _clip_group_fallback(
                        frame_resized,
                        prompt,
                        groups_h,
                        groups_w,
                        self.fallback_top_frac,
                        self._segmenter._clip_model,
                        self._segmenter._clip_preprocess,
                        device,
                    )
                cube_keep_groups.append(keep_g)

        keep_groups = np.stack(cube_keep_groups, axis=0)  # (T, gh, gw) bool
        assert keep_groups.shape == (len(leaders), groups_h, groups_w), (
            f"keep_groups {keep_groups.shape} != "
            f"({len(leaders)}, {groups_h}, {groups_w})"
        )
        # keep_groups is (T=grid_t, groups_h, groups_w), one keep bit per
        # merge group. Flatten merge-group-contiguous (NOT a 2D raster
        # upsample) so encode_kept_patches selects the right patches; see
        # keep_per_patch_from_group_mask / group_aligned_merge.
        keep_groups_t = torch.from_numpy(keep_groups)
        return keep_per_patch_from_group_mask(keep_groups_t).to(device)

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
        """Delegate to the shared ``group_aligned_merge`` helper.

        Mean-pad partial-groups is a no-op here because the prune mask
        is 2x2-aligned by construction (group-level decisions broadcast
        to per-patch).
        """
        del timer  # no sub-buckets in merge for this method
        return group_aligned_merge(kept_hidden, keep_per_patch, grid_thw, visual_module)
