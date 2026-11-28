"""Merge contiguous Qwen patch groups."""

from typing import Any, cast

import torch


def merge_alive_groups(
    kept_hidden: "torch.Tensor",  # (K, hidden), merge-group-contiguous kept order
    alive_t: "torch.Tensor",  # (grid_t, gh, gw) bool, merged-group keep
    visual_module: "Any",
) -> "tuple[torch.Tensor, torch.Tensor]":
    """Merge kept patches given the group mask directly (no keep derivation).

    Simpler sibling of :func:`group_aligned_merge`: the caller already
    holds the 2x2-group keep mask ``alive_t`` (it broadcast that to make
    the per-patch keep fed to ``encode_kept_patches``), so we take it as-is
    instead of re-deriving it from a flat per-patch mask. Assumes
    2x2-uniform keep by construction -- every alive group has all 4 raw
    patches -- so ``group_alive`` (== ``alive_t``) and ``n_groups`` are
    free and there is no partial-group case.

    Qwen's own patchify already emits raw patches in merge-group-contiguous
    flat order -- each 2x2 group's 4 sub-patches are 4 CONSECUTIVE rows
    (see ``merge_all_groups``) -- so as long as the caller's raw-patch keep
    mask was built as a flat per-group repeat (``alive_t.reshape(-1)
    .repeat_interleave(4)``, NOT a 2D raster upsample), ``kept_hidden``
    already arrives in exactly the order the merger wants: no reorder
    needed at all (an earlier version here did an extra view/permute that
    assumed flat raster (t, full_h, full_w) order -- WRONG, it silently
    mis-grouped patches; see test_group_keep_equivalence.py). This mirrors
    the ``merge_all_groups`` fix exactly.

    Returns ``(merged_tokens, alive_t)``: merged ``(n_groups, out_hidden)``
    in row-major ``(t, gi, gj)`` group order; ``alive_t`` echoed back as
    ``group_alive`` for the shared merge contract.

    Shape legend: P_full = grid_t*grid_h*grid_w raw patches; K = kept
    patches (== ms2 * n_groups); n_groups = alive groups; hidden = ViT
    hidden dim.
    """
    ms2: "int" = visual_module.config.spatial_merge_size**2
    n_groups: "int" = int(alive_t.sum().item())
    assert kept_hidden.shape[0] == n_groups * ms2, (
        f"kept_hidden has {kept_hidden.shape[0]} rows, expected "
        f"{n_groups} alive groups * {ms2} = {n_groups * ms2}"
    )
    merged: "torch.Tensor" = visual_module.merger(kept_hidden)  # (n_groups, out_hidden)
    return merged, alive_t


def merge_all_groups(
    hidden: "torch.Tensor",  # (P_full, hidden), merge-group-contiguous flat order
    grid_thw: "torch.Tensor",  # (1, 3)
    visual_module: "Any",
) -> "torch.Tensor":  # (n_groups, out_hidden), n_groups == grid_t*gh*gw
    """Merge when every patch is kept -- pure passthrough to the merger.

    All-selected fast path: identical to :func:`merge_alive_groups` with an
    all-True group mask, but with no keep mask, cumsum, or gather. Qwen's
    own patchify (``video_processing_qwen3_vl.py``'s
    ``.view(...).permute(0,1,4,7,5,8,3,2,6,9)``) already emits raw patches
    in merge-group-contiguous flat order -- each 2x2 spatial group's 4
    sub-patches arrive as 4 CONSECUTIVE rows, in ``(t, gh, gw, hs, ws)``
    order -- so ``visual_module.merger`` (a bare
    ``x.view(-1, ms*ms*hidden_size)`` + MLP, see
    ``Qwen3_5VisionPatchMerger.forward``) needs **no** grid-aware reshape
    at all. An earlier version here inserted a ``view/permute`` assuming
    flat raster ``(t, full_h, full_w)`` order, which Qwen's processor does
    not use -- it silently mis-grouped patches (verified against native
    ``self.visual(...)``: cosine ≈0.48 with the permute, bit-exact without
    it; see test_group_keep_equivalence.py). Every group is alive, so
    ``n_groups == grid_t*gh*gw`` and there is no ``group_alive`` to return
    (it is all-True by definition).

    Shape legend: P_full = grid_t*grid_h*grid_w raw patches; n_groups =
    grid_t*gh*gw groups; hidden = ViT hidden dim.
    """
    grid_t: "int" = int(grid_thw[0, 0].item())
    grid_h: "int" = int(grid_thw[0, 1].item())
    grid_w: "int" = int(grid_thw[0, 2].item())
    assert hidden.shape[0] == grid_t * grid_h * grid_w, (
        f"hidden has {hidden.shape[0]} rows, expected "
        f"{grid_t * grid_h * grid_w} from grid_thw={grid_thw.tolist()}"
    )
    return visual_module.merger(hidden)  # (n_groups, out_hidden)
