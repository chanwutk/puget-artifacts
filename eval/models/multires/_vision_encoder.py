"""Fixed sparse Qwen3.5 vision encoder.

``encode_kept_patches``: prunes ``pixel_values`` down to the kept patches
*before* the (expensive) ``patch_embed`` Conv3d, and indexes every other
per-patch quantity -- the bilinear absolute position-embedding corners and
the rotary position ids -- to the same kept rows, so no per-patch work is
spent on patches that get thrown away.  It then runs the ViT blocks with
per-cube ``cu_seqlens`` computed over the kept tokens.

``encode_all_patches``: the all-selected fast path -- same encode with no
keep mask at all (dense patch_embed / pos_embed / rotary, full-cube
cu_seqlens).  Numerically identical to ``encode_kept_patches`` with an
all-True mask, minus the boolean indexing.

``patch_embed``, ``pos_embed``, and ``rotary_pos_emb`` are all strictly
per-patch (row-independent), so pruning up front is numerically identical
to embedding the full grid and subsetting afterward -- it just skips the
Conv3d / table lookups for the dropped patches.  The Conv3d in particular
is not cheap (cuDNN can't always take it), and it dominated the per-patch
pre-block cost when run over the full grid.

This is the lifted "stages 1-6" of the pre-framework
``_sparse_vision_forward``.  The merger (stage 7) is the
``PrunerMerger.merge`` phase and lives in
``eval/models/qwen35_prune/methods/<name>.py``.

Shape legend: P_full = total raw patches (grid_t*grid_h*grid_w);
K = kept patches; vit_hidden = ViT hidden dim; 1536 = raw patch feat dim.
"""

from typing import Any, cast

import torch
import torch.utils.checkpoint  # per-ViT-block checkpointing for trainable ViTs


def _run_vit_blocks(
    visual_module: "Any",
    hidden: "torch.Tensor",  # (K, vit_hidden)
    cu_seqlens: "torch.Tensor",  # (grid_t+1,)
    position_embeddings: "tuple[torch.Tensor, torch.Tensor]",
    grad_checkpoint: "bool",
) -> "torch.Tensor":  # (K, vit_hidden)
    """Run the ViT blocks over ``hidden`` (optionally activation-checkpointed).

    The block loop bypasses ``visual_module.forward``, so HF's
    ``gradient_checkpointing_enable`` never reaches these blocks. When
    ``grad_checkpoint`` is set (joint training, where the ViT is
    TRAINABLE), each block is checkpointed explicitly so only one block's
    activations are live at a time -- else the 512-frame ViT backward graph
    OOMs. It is a no-op when grad is disabled (inference / a frozen ViT under
    ``no_grad``), so callers with a frozen ViT stay byte-identical.

    Args:
        visual_module (Any): ``model.model.visual`` -- provides ``.blocks``.
        hidden (torch.Tensor): ``(K, vit_hidden)`` post-embed patch features.
        cu_seqlens (torch.Tensor): ``(grid_t+1,)`` per-cube attention boundaries.
        position_embeddings (tuple[torch.Tensor, torch.Tensor]): ViT rotary
            ``(cos, sin)`` embeddings.
        grad_checkpoint (bool): checkpoint each block when True and grad is on.

    Returns:
        torch.Tensor: ``(K, vit_hidden)`` after all ViT blocks.
    """
    use_ckpt: "bool" = grad_checkpoint and torch.is_grad_enabled()
    for blk in visual_module.blocks:
        if use_ckpt:
            # use_reentrant=False: the non-reentrant checkpoint path threads
            # grad to inputs_embeds correctly and supports kwargs. checkpoint()
            # is typed Any|None; the callee (a block) always returns a Tensor.
            hidden = cast(
                "torch.Tensor",
                torch.utils.checkpoint.checkpoint(
                    blk,
                    hidden,
                    cu_seqlens=cu_seqlens,
                    position_embeddings=position_embeddings,
                    use_reentrant=False,
                ),
            )
        else:
            hidden = blk(
                hidden,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
            )
    return hidden


def encode_kept_patches(
    visual_module: "Any",
    pixel_values: "torch.Tensor",  # (P_full, 1536)
    grid_thw: "torch.Tensor",  # (1, 3) = (num_cubes, patches_h, patches_w)
    keep_per_patch: "torch.BoolTensor",  # (P_full,) bool
    grad_checkpoint: "bool" = False,
) -> "torch.Tensor":  # (K, vit_hidden)
    """Run Qwen3.5 vision encoder; only kept patches are embedded + attended.

    Args:
        visual_module: ``model.model.visual`` (``Qwen3_5VisionModel``).
            Pre-cast to bf16 by the caller; ``pixel_values`` must also
            already be on the model's dtype.
        pixel_values: ``(P_full, 1536)`` -- processor output, ready for
            ``patch_embed``.
        grid_thw: ``(1, 3) = (num_cubes, patches_h, patches_w)``.
        keep_per_patch: ``(P_full,)`` bool on the model device.
        grad_checkpoint: activation-checkpoint each ViT block (joint
            training with a trainable ViT). Default False = no checkpointing,
            byte-identical when disabled; a no-op under ``no_grad``.

    Returns:
        ``kept_hidden``: ``(K, vit_hidden)`` after the ViT blocks.  Caller
        (the ``PrunerMerger.merge`` phase) is responsible for densifying +
        spatial-merging.
    """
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

    # 5. ViT blocks -- packed self-attn with cu_seqlens (per-block checkpointed
    #    when grad_checkpoint is set on the trainable-ViT path).
    return _run_vit_blocks(
        visual_module, hidden, cu_seqlens, position_embeddings, grad_checkpoint
    )


def encode_all_patches(
    visual_module: "Any",
    pixel_values: "torch.Tensor",  # (P_full, 1536)
    grid_thw: "torch.Tensor",  # (1, 3) = (num_cubes, patches_h, patches_w)
    grad_checkpoint: "bool" = False,
) -> "torch.Tensor":  # (P_full, vit_hidden)
    """Encode the complete thumbnail grid using Qwen vision attention."""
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
        visual_module, hidden, cu_seqlens, position_embeddings, grad_checkpoint
    )
