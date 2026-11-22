"""Encode Qwen vision patches before merging the kept groups."""

from typing import Any

import torch


def _run_vit_blocks(
    visual_module: "Any",
    hidden: "torch.Tensor",  # (K, vit_hidden)
    cu_seqlens: "torch.Tensor",  # (grid_t+1,)
    position_embeddings: "tuple[torch.Tensor, torch.Tensor]",
) -> torch.Tensor:
    for block in visual_module.blocks:
        hidden = block(hidden, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings)
    return hidden


def encode_kept_patches(
    visual_module: "Any",
    pixel_values: "torch.Tensor",  # (P_full, 1536)
    grid_thw: "torch.Tensor",  # (1, 3) = (num_cubes, patches_h, patches_w)
    keep_per_patch: "torch.BoolTensor",  # (P_full,) bool
) -> "torch.Tensor":  # (K, vit_hidden)
    """Run Qwen3.5 vision encoder; only kept patches are embedded + attended."""
    from transformers.vision_utils import (
        get_vision_bilinear_indices_and_weights,
        get_vision_position_ids,
    )

    # 1. Prune to kept patches FIRST, then patch-embed -- the Conv3d runs
    #    over K rows, not P_full.  patch_embed is per-patch, so this equals
    #    ``patch_embed(pixel_values)[keep]``, just cheaper.
    kept_pixels: "torch.Tensor" = pixel_values[keep_per_patch]  # (K, 1536)
    hidden: "torch.Tensor" = visual_module.patch_embed(kept_pixels)  # (K, vit_hidden)

    # 2. Bilinear absolute pos_embed: subset the 4 corner indices/weights
    #    to the kept patches before the table lookup + interpolation.
    bilinear_idx, bilinear_w = get_vision_bilinear_indices_and_weights(
        grid_thw,
        num_grid_per_side=visual_module.num_grid_per_side,
        spatial_merge_size=visual_module.config.spatial_merge_size,
    )  # each (4, P_full)
    kept_idx: "torch.Tensor" = bilinear_idx[:, keep_per_patch]  # (4, K)
    kept_w: "torch.Tensor" = bilinear_w[:, keep_per_patch]  # (4, K)
    pos_embeds: "torch.Tensor" = (  # (K, vit_hidden)
        visual_module.pos_embed(kept_idx) * kept_w[:, :, None]
    ).sum(0)
    hidden = hidden + pos_embeds.to(hidden.dtype)

    # 3. Rotary pos emb: subset the (row, col) position ids to kept patches.
    position_ids: "torch.Tensor" = get_vision_position_ids(  # (P_full, 2)
        grid_thw, visual_module.config.spatial_merge_size
    )
    rotary_pos_emb: "torch.Tensor" = visual_module.rotary_pos_emb(  # (K, rot_dim)
        position_ids[keep_per_patch]
    )

    seq_len, _ = hidden.size()  # K
    rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)  # (K, rot_dim)
    emb: "torch.Tensor" = torch.cat(  # (K, 2*rot_dim)
        (rotary_pos_emb, rotary_pos_emb), dim=-1
    )
    position_embeddings: "tuple[torch.Tensor, torch.Tensor]" = (emb.cos(), emb.sin())

    # 4. cu_seqlens per cube over kept tokens -- ViT blocks expect
    #    cu_seqlens that bound each "image" (each cube here).
    grid_t: "int" = int(grid_thw[0, 0].item())
    grid_h: "int" = int(grid_thw[0, 1].item())
    grid_w: "int" = int(grid_thw[0, 2].item())
    patches_per_cube: "int" = grid_h * grid_w
    keep_2d: "torch.Tensor" = keep_per_patch.view(  # (grid_t, patches_per_cube) bool
        grid_t, patches_per_cube
    )
    per_cube_count: "torch.Tensor" = keep_2d.sum(dim=1).to(torch.int32)  # (grid_t,)
    cu_seqlens: "torch.Tensor" = torch.cat(  # (grid_t+1,)
        [
            torch.zeros(1, dtype=torch.int32, device=hidden.device),
            per_cube_count.cumsum(0).to(torch.int32),
        ]
    )

    # Each cube attends within its surviving patch sequence.
    return _run_vit_blocks(
        visual_module, hidden, cu_seqlens, position_embeddings
    )


def encode_all_patches(
    visual_module: "Any",
    pixel_values: "torch.Tensor",  # (P_full, 1536)
    grid_thw: "torch.Tensor",  # (1, 3) = (num_cubes, patches_h, patches_w)
) -> torch.Tensor:
    """Encode all patches on the coarse tier."""
    from transformers.vision_utils import (
        get_vision_bilinear_indices_and_weights,
        get_vision_position_ids,
    )

    hidden: "torch.Tensor" = visual_module.patch_embed(
        pixel_values
    )  # (P_full, vit_hidden)

    bilinear_idx, bilinear_w = get_vision_bilinear_indices_and_weights(
        grid_thw,
        num_grid_per_side=visual_module.num_grid_per_side,
        spatial_merge_size=visual_module.config.spatial_merge_size,
    )  # each (4, P_full)
    pos_embeds: "torch.Tensor" = (  # (P_full, vit_hidden)
        visual_module.pos_embed(bilinear_idx) * bilinear_w[:, :, None]
    ).sum(0)
    hidden = hidden + pos_embeds.to(hidden.dtype)

    position_ids: "torch.Tensor" = get_vision_position_ids(  # (P_full, 2)
        grid_thw, visual_module.config.spatial_merge_size
    )
    rotary_pos_emb: "torch.Tensor" = visual_module.rotary_pos_emb(  # (P_full, rot_dim)
        position_ids
    )
    seq_len: "int" = hidden.shape[0]  # P_full
    rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)  # (P_full, rot_dim)
    emb: "torch.Tensor" = torch.cat(  # (P_full, 2*rot_dim)
        (rotary_pos_emb, rotary_pos_emb), dim=-1
    )
    position_embeddings: "tuple[torch.Tensor, torch.Tensor]" = (emb.cos(), emb.sin())

    # cu_seqlens: every cube keeps all grid_h*grid_w patches.
    grid_t: "int" = int(grid_thw[0, 0].item())
    grid_h: "int" = int(grid_thw[0, 1].item())
    grid_w: "int" = int(grid_thw[0, 2].item())
    patches_per_cube: "int" = grid_h * grid_w
    cu_seqlens: "torch.Tensor" = (  # (grid_t+1,)
        torch.arange(grid_t + 1, dtype=torch.int32, device=hidden.device)
        * patches_per_cube
    )

    return _run_vit_blocks(
        visual_module, hidden, cu_seqlens, position_embeddings
    )
