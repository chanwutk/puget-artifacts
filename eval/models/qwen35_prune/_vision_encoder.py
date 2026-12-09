# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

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


def black_patch_embedding(
    visual_module: "Any",
    image_mean: "list[float]",  # (3,) per-channel normalize mean
    image_std: "list[float]",  # (3,) per-channel normalize std
) -> "torch.Tensor":  # (vit_hidden,)
    """Embed a single TRUE-RGB-black patch through the ViT ``patch_embed``.

    The M1.4.4 *dim-3* arm blends each dropped patch's embedding toward the
    embedding of a real black pixel (RGB 0), rather than toward the zero vector
    (dim-2). "True black" in the processor's NORMALIZED pixel space is
    ``(0 - mean_c) / std_c`` per channel -- NOT 0 (which is mean-gray). We build a
    single raw patch whose every entry in channel ``c``'s contiguous feature block
    is that constant and run it through ``patch_embed`` (affine ``Conv3d``), giving
    one fixed ``(vit_hidden,)`` "black-patch embedding".

    The raw patch feature width is ``in_channels * temporal_patch_size *
    patch_size**2`` (1536 for Qwen3.5-VL), and ``patch_embed`` reshapes it as
    ``view(-1, in_channels, temporal_patch_size, patch_size, patch_size)`` -- so
    channel is the OUTERMOST axis, i.e. channel ``c`` owns the contiguous block
    ``[c*block : (c+1)*block]`` with ``block = temporal_patch_size * patch_size**2``.
    Because every entry in a channel's block is the same constant, the within-block
    (t, h, w) order is irrelevant -- only the channel-block boundaries matter, so
    this is robust to the exact flatten order.

    Args:
        visual_module (Any): ``model.model.visual`` -- provides ``.patch_embed``
            (with ``in_channels`` / ``temporal_patch_size`` / ``patch_size``) and
            ``.dtype`` / device.
        image_mean (list[float]): ``(3,)`` per-channel normalize mean from the
            processor.
        image_std (list[float]): ``(3,)`` per-channel normalize std.

    Returns:
        torch.Tensor: ``(vit_hidden,)`` the black-patch embedding, on the ViT's
        dtype/device.
    """
    pe: "Any" = visual_module.patch_embed
    n_ch: "int" = int(pe.in_channels)
    block: "int" = int(pe.temporal_patch_size) * int(pe.patch_size) ** 2
    feat: "int" = n_ch * block  # 1536 for Qwen3.5-VL
    weight: "torch.Tensor" = (
        pe.proj.weight
    )  # (embed_dim, in_ch, t, p, p) -- for dtype/device
    vec: "torch.Tensor" = torch.empty(  # (feat,) normalized true-black patch
        feat, dtype=torch.float32, device=weight.device
    )
    for c in range(n_ch):
        vec[c * block : (c + 1) * block] = (0.0 - float(image_mean[c])) / float(
            image_std[c]
        )
    emb: "torch.Tensor" = visual_module.patch_embed(  # (1, vit_hidden)
        vec.unsqueeze(0).to(dtype=weight.dtype)
    )
    return emb.squeeze(0)  # (vit_hidden,)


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
    embed_keep: "torch.Tensor | None" = None,  # (P_full,) bool, True = keep
    embed_factor: "float" = 0.0,  # non-kept patch_embed rows *= this (0=blackout-2)
    embed_black: "torch.Tensor | None" = None,  # (vit_hidden,) dim-3 blend target
    embed_gate: "torch.Tensor | None" = None,  # (P_full,) grad per-patch gate (pre-ViT)
) -> "torch.Tensor":  # (P_full, vit_hidden)
    """Dense vision encode -- every patch kept (no pruning).

    All-selected fast path: identical to :func:`encode_kept_patches` with
    an all-True keep mask, but with no boolean indexing at all. patch_embed
    + bilinear pos_embed + rotary run over the full grid; ``cu_seqlens``
    bound each cube at its full ``grid_h*grid_w`` patch count; then the ViT
    blocks run.

    ``embed_keep`` is the M1.4.4 *blackout-2 / dim-2* hook: when supplied, the
    non-kept rows of the ``patch_embed`` OUTPUT are scaled by ``embed_factor``
    *before* the additive ``pos_embed`` -- i.e. occlude at the patch-embedding
    level rather than at the pixels. ``embed_factor=0.0`` (blackout-2, v0) sends
    an exact ``0``; ``embed_factor=0.1`` (dim-2) attenuates to 10%. Because
    ``patch_embed`` is affine (``Conv3d(bias=True)``), a *pixel* occlusion leaves
    the conv bias ``b = patch_embed(0)`` unscaled in each dropped patch, whereas
    scaling the embedding output scales ``b`` too (blackout-2 differs from pixel
    blackout by ``b``; dim-2 from pixel dim by ``0.9*b``). Every caller that omits
    ``embed_keep`` is byte-identical to before. ``pos_embed`` is still added
    afterward, so dropped patches keep their positional signature into the blocks
    (matching the pixel-occlusion arms).

    Args:
        visual_module: ``model.model.visual`` (``Qwen3_5VisionModel``);
            ``pixel_values`` must already be on the model's dtype.
        pixel_values: ``(P_full, 1536)`` processor output.
        grid_thw: ``(1, 3) = (num_cubes, patches_h, patches_w)``.
        grad_checkpoint: activation-checkpoint each ViT block (joint
            training with a trainable ViT). Default False = byte-identical to
            the disabled behavior; a no-op under ``no_grad``.
        embed_keep: ``(P_full,)`` bool, True = keep. When given, scale the ViT
            patch_embed output rows where it is False by ``embed_factor``
            (blackout-2 / dim-2). None (default) = no masking, byte-identical to
            before.
        embed_factor: multiplier applied to the non-kept patch_embed output rows
            when ``embed_keep`` is given. 0.0 (default) = blackout-2 (zero); 0.1 =
            dim-2 (attenuate to 10%). Ignored when ``embed_keep`` is None.
        embed_black: ``(vit_hidden,)`` the black-patch embedding (dim-3). When given
            (with ``embed_keep``), the dropped rows are blended
            ``embed_factor*row + (1-embed_factor)*embed_black`` -- i.e. pulled toward
            the true-black-patch embedding instead of toward the zero vector (dim-2).
            None (default) = dim-2 / blackout-2 behavior. See
            :func:`black_patch_embedding`.
        embed_gate: ``(P_full,)`` grad-capable per-patch gate. When given, the
            patch_embed OUTPUT is multiplied row-wise by it BEFORE ``pos_embed``
            (the differentiable pre-ViT / "differentiable-blackout" gate: kept ~1,
            dropped ~alpha*score; gradient flows back through the ViT to the gate,
            so the ViT must run WITH grad). Mutually exclusive with ``embed_keep``.
            None (default) = no pre-ViT gate, byte-identical to before.

    Returns:
        ``(P_full, vit_hidden)`` after the ViT blocks.
    """
    from transformers.vision_utils import (
        get_vision_bilinear_indices_and_weights,
        get_vision_position_ids,
    )

    hidden: "torch.Tensor" = visual_module.patch_embed(
        pixel_values
    )  # (P_full, vit_hidden)

    # Differentiable pre-ViT gate (behind patch_embed): multiply each patch's
    # embedding by its grad-capable gate BEFORE pos_embed, so the ViT self-attn
    # runs over suppressed dropped patches (no info leak into kept tokens) and the
    # gate's gradient flows back through the ViT to the pruner scores. The
    # grad-carrying generalization of the static embed_keep blackout-2 hook below;
    # mutually exclusive with it (* creates a fresh grad tensor -- no in-place).
    if embed_gate is not None:
        assert embed_keep is None, "embed_gate and embed_keep are mutually exclusive"
        assert embed_gate.shape[0] == hidden.shape[0], (
            f"embed_gate has {embed_gate.shape[0]} rows, patch_embed output has "
            f"{hidden.shape[0]} (grid / gate-grid mismatch)"
        )
        hidden = hidden * embed_gate[:, None].to(hidden.dtype)  # (P_full, vit_hidden)

    # blackout-2 / dim-2: scale the non-selected patches' embeddings at the
    # patch_embed OUTPUT (before pos_embed is added below) by embed_factor
    # (0=blackout-2 -> exact 0; 0.1=dim-2 -> attenuate to 10%). Clone first so we
    # never mutate patch_embed's returned tensor in place.
    if embed_keep is not None:
        assert embed_keep.shape[0] == hidden.shape[0], (
            f"embed_keep has {embed_keep.shape[0]} rows, patch_embed output has "
            f"{hidden.shape[0]} (grid / keep-grid mismatch)"
        )
        hidden = hidden.clone()  # (P_full, vit_hidden)
        drop: "torch.Tensor" = ~embed_keep.to(hidden.device)  # (P_full,) True = drop
        if embed_black is not None:
            # dim-3: blend the dropped rows toward the true-black-patch embedding
            # (embed_factor*row + (1-embed_factor)*black) instead of toward zero.
            eb: "torch.Tensor" = embed_black.to(hidden.dtype)  # (vit_hidden,)
            hidden[drop] = embed_factor * hidden[drop] + (1.0 - embed_factor) * eb
        elif embed_factor == 0.0:
            # exact zero (blackout-2) -- keep byte-identical to the fired bo2 sweep.
            hidden[drop] = 0
        else:
            hidden[drop] = hidden[drop] * embed_factor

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
