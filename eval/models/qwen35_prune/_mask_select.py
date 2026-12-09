# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Group-grid selection utilities.

``_select_groups_from_mask`` maps a binary segmentation mask onto a
``(groups_h, groups_w)`` keep-grid at the Qwen merged-group resolution
(32x32 px per group = 2x2 raw patches). ``_clip_group_fallback`` is the
empty-mask fallback that ranks groups by CLIP similarity to the
question. Deciding at the group level makes the resulting per-patch
keep mask 2x2-aligned by construction, so ``group_aligned_merge``'s
mean-pad branch is a no-op (matches the AutoGaze / random_drop /
chess_drop convention).
"""

from typing import Optional

import numpy as np
import torch


def _select_groups_from_mask(
    mask: Optional[np.ndarray],
    groups_h: int,
    groups_w: int,
    coverage_thresh: float = 0.25,
) -> np.ndarray:
    """Map an ``(H, W)`` bool mask to a ``(groups_h, groups_w)`` keep-grid.

    A 32x32 group is kept if at least ``coverage_thresh`` fraction of
    its pixels lie in ``mask``. If ``mask`` is ``None``, returns
    all-False so the caller's fallback path fires. The integral-image
    trick gives O(groups) coverage queries.
    """
    keep = np.zeros((groups_h, groups_w), dtype=bool)
    if mask is None:
        return keep
    H, W = mask.shape
    gh_px, gw_px = H // groups_h, W // groups_w
    if gh_px == 0 or gw_px == 0:
        return keep
    integ = np.cumsum(np.cumsum(mask.astype(np.int32), axis=0), axis=1)
    integ = np.pad(integ, ((1, 0), (1, 0)))  # integ[r, c] = sum over [0:r, 0:c]
    for i in range(groups_h):
        r0, r1 = i * gh_px, (i + 1) * gh_px
        for j in range(groups_w):
            c0, c1 = j * gw_px, (j + 1) * gw_px
            covered = integ[r1, c1] - integ[r0, c1] - integ[r1, c0] + integ[r0, c0]
            frac = covered / float(gh_px * gw_px)
            if frac >= coverage_thresh:
                keep[i, j] = True
    return keep


def _center_k_keep(groups_h: int, groups_w: int, num_keep: int) -> np.ndarray:
    """Fallback-of-the-fallback: pick the ``num_keep`` groups nearest
    the grid centre. Used when CLIP is unavailable or tokenization
    fails.
    """
    keep = np.zeros((groups_h, groups_w), dtype=bool)
    ys = np.arange(groups_h)
    xs = np.arange(groups_w)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    cy, cx = (groups_h - 1) / 2, (groups_w - 1) / 2
    d2 = (yy - cy) ** 2 + (xx - cx) ** 2
    order = np.argsort(d2.flatten())[:num_keep]
    keep.flat[order] = True
    return keep


def _clip_group_fallback(
    pil_frame,
    question: str,
    groups_h: int,
    groups_w: int,
    target_frac: float,
    clip_model,
    clip_preprocess,
    device: torch.device,
) -> np.ndarray:
    """Empty-mask fallback: rank each 32x32 group crop by CLIP similarity
    to the question, keep the top ``target_frac`` fraction.

    If CLIP is unavailable (``clip_model`` is None), keep the centre
    ``target_frac * groups_h * groups_w`` groups.
    """
    num_keep = max(1, int(round(target_frac * groups_h * groups_w)))

    if clip_model is None:
        return _center_k_keep(groups_h, groups_w, num_keep)

    import clip

    W, H = pil_frame.size
    gh_px, gw_px = H // groups_h, W // groups_w
    if gh_px == 0 or gw_px == 0:
        return np.zeros((groups_h, groups_w), dtype=bool)
    try:
        text_tok = clip.tokenize([question], truncate=True).to(device)
    except RuntimeError:
        return _center_k_keep(groups_h, groups_w, num_keep)

    keep = np.zeros((groups_h, groups_w), dtype=bool)
    with torch.inference_mode():
        text_feat = clip_model.encode_text(text_tok)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
        crops: list[torch.Tensor] = []
        for i in range(groups_h):
            for j in range(groups_w):
                box = (j * gw_px, i * gh_px, (j + 1) * gw_px, (i + 1) * gh_px)
                crops.append(clip_preprocess(pil_frame.crop(box)))
        batch = torch.stack(crops).to(device)
        img_feat = clip_model.encode_image(batch)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        scores = (img_feat @ text_feat.T).squeeze(-1).cpu().numpy()
    order = np.argsort(-scores)[:num_keep]
    keep.flat[order] = True
    return keep
