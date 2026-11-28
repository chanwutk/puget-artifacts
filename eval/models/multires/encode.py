"""Encode the thumbnail densely and the retained patches sparsely."""

import numpy as np
import torch

from ._group_keep import merge_alive_groups, merge_all_groups
from ._vision_encoder import encode_all_patches, encode_kept_patches
from .geom import ScaleBundle
from .patchify import build_pixels_gpu_chunked


@torch.no_grad()
def encode_scales(frames, specs, base_pixels, base_grid, *, visual,
                  video_processor, device, llm_hidden, dtype, timer):
    merged_list = []
    alive_list = []
    grids = np.empty((len(specs), 2), dtype=np.int64)
    finest = np.empty_like(grids)
    base_pixels = base_pixels.to(device)
    with timer("encode_video_ms"):
        for i, spec in enumerate(specs):
            h, w = spec.scale_grid
            if spec.resize_ops is None:
                pixels, grid = base_pixels, base_grid
            else:
                with timer("buildinputs_ms"):
                    pixels, grid = build_pixels_gpu_chunked(
                        frames, spec.resize_ops, video_processor, device, timer=timer,
                    )
                if (int(grid[0, 1]), int(grid[0, 2])) != (2 * h, 2 * w):
                    raise ValueError("Thumbnail patch grid differs from the planned scale")

            if spec.all_kept:
                with timer("vit_ms"):
                    hidden = encode_all_patches(visual, pixels.type(visual.dtype), grid)
                with timer("merge_ms"):
                    merged = merge_all_groups(hidden, grid, visual)
                alive = np.ones((int(grid[0, 0]), h, w), dtype=bool)
            else:
                keep = spec.keep
                if bool(keep.any()):
                    # Qwen patchify puts the four patches in each merge group consecutively.
                    patch_keep = keep.reshape(-1).repeat_interleave(4)
                    with timer("vit_ms"):
                        hidden = encode_kept_patches(
                            visual, pixels.type(visual.dtype), grid, patch_keep,
                        )
                    with timer("merge_ms"):
                        merged, _ = merge_alive_groups(hidden, keep, visual)
                else:
                    merged = torch.zeros((0, llm_hidden), device=device, dtype=dtype)
                alive = keep.cpu().numpy()

            merged_list.append(merged)
            alive_list.append(alive)
            grids[i] = spec.scale_grid
            finest[i] = spec.finest

    return ScaleBundle(
        scale_grids=grids, merged_list=merged_list, alive_list=alive_list,
        finest_list=finest,
    )
