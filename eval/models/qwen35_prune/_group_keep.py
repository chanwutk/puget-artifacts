# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared helpers for 2x2x2 group-aligned pruning methods.

Provides:
  * ``keep_per_patch_from_2x2x2_groups`` -- broadcast a
    ``(T_pair, gh, gw)`` group decision back to the flat per-patch
    keep mask the wrapper expects.  A 2x2x2 group covers 2 cubes,
    2 spatial rows, 2 spatial cols (= 8 patches).
  * ``group_aligned_merge`` -- the merger half of a PrunerMerger.
    Assumes 2x2-uniform keep (each spatial 2x2 merge group is fully
    kept or fully dropped), which holds for the 2x2x2 group-aligned
    pruners (random_drop, chess_drop), every M1.3/M1.5 pruning method,
    and the multi-res path.  Because Qwen patchifies
    merge-group-contiguous, kept whole groups already arrive as ms*ms
    consecutive rows in the merger's expected row order, so this is a
    straight passthrough to the trained merger -- no densify, scatter,
    or reshape (fixed 2026-07-07; see below).  (Per-patch pruning with
    partial groups, e.g. the old fastsam_meanpad, is no longer
    supported; it trips an assertion.)
  * ``merge_alive_groups`` -- same result as ``group_aligned_merge`` but
    takes the grid-shaped group mask ``alive_t`` directly instead of a
    flat per-patch mask.  The caller already holds ``alive_t`` (it
    broadcast it to build the per-patch keep), so this skips re-deriving
    ``group_alive``, the uniform-keep assert, and even ``grid_thw`` --
    shape comes from ``alive_t``.  Preferred when the caller has the
    group mask (the multi-res path).
  * ``merge_all_groups`` -- the all-selected fast path: every patch kept,
    so no mask/cumsum/scatter, and (fixed 2026-07-05) no reshape either --
    Qwen's own patchify already emits merge-group-contiguous flat order,
    so this is a direct passthrough to the merger. Numerically identical
    to ``merge_alive_groups`` with an all-True mask.
  * ``keep_per_patch_from_group_mask`` -- flatten a per-merge-group keep
    grid ``(grid_t, gh, gw)`` to the merge-group-contiguous per-patch keep
    mask (flat per-group repeat, NOT a 2D raster upsample). The shared
    builder every pruning method uses to feed ``encode_kept_patches``.

FIXED 2026-07-05, extended 2026-07-07 (see
tests/eval/models/qwen35_prune/test_group_keep_equivalence.py): Qwen's
patchify emits raw patches in merge-group-contiguous ``(t, gh, gw, ms_h,
ms_w)`` order -- each 2x2 merge group's ms*ms patches are ms*ms CONSECUTIVE
rows -- NOT flat raster ``(t, full_h, full_w)`` order. Any function that
reshaped/broadcast the keep mask or kept patches as raster silently
mis-grouped them (cosine ~0.5 vs native ``self.visual(...)``, should be
1.0). 2026-07-05 fixed ``merge_all_groups`` / ``merge_alive_groups`` (the
multi-res path). 2026-07-07 extended the fix to ``group_aligned_merge`` and
``keep_per_patch_from_2x2x2_groups`` (the ``random_drop`` / ``chess_drop`` /
``qformer`` / ``autogaze`` / ``fastsam_meanpad`` / ``trim_clip`` /
``siglip2_tile`` path) -- verified bit-exact vs native in
``test_group_aligned_merge_matches_native``. All callers now build the keep
mask via ``keep_per_patch_from_group_mask``
(``alive.reshape(-1).repeat_interleave(ms*ms)``); the old raster
``repeat_interleave(2,-1).repeat_interleave(2,-2).reshape(-1)`` broadcast and
the ``group_aligned_merge_old`` densify reference were removed.

Notes on the 2x2x2 group axis (see DESIGN.md / plan):

  ``grid_thw[0] = (grid_t, grid_h, grid_w)`` where:
    grid_t = num cubes (each cube = 2 source frames temporally)
    grid_h, grid_w = patch grid per cube (with spatial_merge_size=2)

  A 2x2x2 group is indexed by ``(t_pair, gi, gj)`` with:
    T_pair = grid_t // 2
    gh     = grid_h // 2
    gw     = grid_w // 2

  and covers cubes ``[2*t_pair, 2*t_pair+1]``, rows
  ``[2*gi, 2*gi+1]``, cols ``[2*gj, 2*gj+1]``.

  If ``grid_t`` is odd we drop the trailing cube (set its patches
  to dropped) so the pair indexing stays clean.  ``grid_h`` /
  ``grid_w`` are already even because Qwen's processor enforces
  spatial_merge_size=2.
"""

from typing import Any, cast

import torch

# Fixed RNG seed for the deterministic noise fill (see noise_pixels). Mirrors
# random_drop.py's seed=42 so the noise vector is reproducible run-to-run and
# identical across every cell of the sweep.
_NOISE_SEED: "int" = 42

# Multiplier for the "dim" arm (see dim_pixels): scale the non-selected patches'
# NORMALIZED pixels by this, attenuating their content toward the dataset mean
# (a soft occlusion that retains 10% of the signal, between keep=1.0 and
# blackout=0.0).
_DIM_FACTOR: "float" = 0.1


def keep_per_patch_from_group_mask(
    alive_t: "torch.Tensor",  # (grid_t, gh, gw) bool, per-merge-group keep
    merge_size: "int" = 2,
) -> "torch.BoolTensor":
    """Flatten a per-merge-group keep grid to Qwen's merge-group-contiguous
    per-patch keep mask.

    Qwen's patchify emits each 2x2 merge group's ``ms*ms`` raw patches as
    ``ms*ms`` CONSECUTIVE flat entries (``(t, gh, gw, hs, ws)`` order), so
    the per-patch keep is a flat per-group repeat -- NOT a 2D raster upsample
    (``repeat_interleave(2,-1).repeat_interleave(2,-2).reshape(-1)``, which
    mis-orders patches vs the pixel stream; see :func:`group_aligned_merge`
    and ``test_group_keep_equivalence.py``). Every pruning method that
    broadcasts a merged-group keep decision to per-patch MUST go through
    this so ``encode_kept_patches`` selects the right patches.

    Args:
        alive_t: ``(grid_t, gh, gw)`` bool, one keep bit per 2x2 merge group.
        merge_size: spatial merge size (2 for Qwen3.5-VL).

    Returns:
        ``(grid_t * gh * gw * merge_size**2,)`` bool, merge-group-contiguous.
    """
    ms2: "int" = merge_size * merge_size
    return cast("torch.BoolTensor", alive_t.reshape(-1).repeat_interleave(ms2))


def gate_per_patch_from_group_gate(
    gate_groups: "torch.Tensor",  # (N,) grad, per-merge-group gate, (t,gi,gj) order
    merge_size: "int" = 2,
) -> "torch.Tensor":  # (P_full,) grad, per-patch
    """Broadcast a grad-capable per-merge-group gate to Qwen's per-patch order.

    The differentiable float counterpart of :func:`keep_per_patch_from_group_mask`:
    each merge group's scalar gate is repeated to its ``ms*ms`` CONSECUTIVE raw
    patches (merge-group-contiguous -- the SAME order ``patch_embed`` emits rows
    and ``keep_per_patch_from_group_mask`` uses, NOT a 2D raster upsample). Used to
    apply a dense estimator's ``(N,)`` gate BEHIND ``patch_embed`` (the pre-ViT /
    differentiable-blackout path) instead of post-merge. ``repeat_interleave``
    preserves the autograd graph, so gradient flows back through the ViT to the
    per-group gate (and thence the pruner scores).

    Args:
        gate_groups: ``(N,)`` = ``(grid_t*gh*gw,)`` grad-capable gate in
            ``(t, gi, gj)`` group-raster order (``merge_all_groups`` output order).
        merge_size: spatial merge size (2 for Qwen3.5-VL).

    Returns:
        ``(grid_t*gh*gw*merge_size**2,)`` grad-capable per-patch gate,
        merge-group-contiguous (grad-preserving).
    """
    ms2: "int" = merge_size * merge_size
    return gate_groups.reshape(-1).repeat_interleave(ms2)  # (P_full,)


def _nonselected_mask(
    pixel_values: "torch.Tensor",  # (P_full, feat) raw patch features
    alive_t: "torch.Tensor",  # (grid_t, gh, gw) bool per-merge-group keep
    merge_size: "int" = 2,
) -> "torch.Tensor":  # (P_full,) bool on pixel_values.device, True = KEEP
    """Broadcast the merge-group keep grid to a per-patch KEEP mask on-device.

    Shared by the three pixel-modifying occlusion arms (:func:`blackout_pixels`,
    :func:`noise_pixels`, :func:`dim_pixels`): each clones ``pixel_values`` and
    edits the ``~mask`` (non-selected) rows. Uses
    :func:`keep_per_patch_from_group_mask` so the merge-group-contiguous patch
    order (NOT raster) is respected, and moves the mask to the pixel tensor's
    device so the boolean index assignment lines up.

    Args:
        pixel_values: ``(P_full, feat)`` raw patch features (``pixel_values_videos``).
        alive_t: ``(grid_t, gh, gw)`` bool per-merge-group keep grid.
        merge_size: spatial merge size (2 for Qwen3.5-VL).

    Returns:
        ``(P_full,)`` bool on ``pixel_values.device``; True = keep that patch row.

    Raises:
        AssertionError: if ``pixel_values``' patch count doesn't match the keep
            grid broadcast to per-patch.
    """
    keep_rp: "torch.Tensor" = keep_per_patch_from_group_mask(  # (P_full,) bool
        alive_t.to(torch.bool), merge_size
    )
    assert pixel_values.shape[0] == keep_rp.shape[0], (
        f"pixel_values has {pixel_values.shape[0]} patches, keep mask has "
        f"{keep_rp.shape[0]} (grid / keep-grid mismatch)"
    )
    return keep_rp.to(pixel_values.device)


def _fill_nonselected_pixels(
    pixel_values: "torch.Tensor",  # (P_full, feat) raw patch features
    alive_t: "torch.Tensor",  # (grid_t, gh, gw) bool per-merge-group keep
    fill: "float | torch.Tensor",  # scalar, or a (feat,) row broadcast into every dropped patch
    merge_size: "int" = 2,
) -> (
    "torch.Tensor"
):  # (P_full, feat), non-selected patch rows overwritten with ``fill``
    """Overwrite the non-selected merge groups' raw pixel patches with ``fill``.

    The shared core behind :func:`blackout_pixels` (``fill=0``) and
    :func:`noise_pixels` (``fill`` = a fixed noise vector). Broadcasts the
    merged-group keep grid to Qwen's merge-group-contiguous per-patch mask (via
    :func:`_nonselected_mask` -- the SAME order the processor emits
    ``pixel_values_videos`` rows in) and writes ``fill`` into every non-kept patch
    row. A dense ViT encode over the result then turns each non-selected group into
    a content-free token while its native slot / MRoPE position survives.

    ``fill`` is either a Python scalar (blackout's 0) or a ``(feat,)`` tensor, which
    broadcasts across the ``(num_dropped, feat)`` slice so **every** dropped patch
    becomes the identical row -- the "all dropped patches look the same" property a
    ``(feat,)`` noise vector relies on. A tensor ``fill`` must already match
    ``pixel_values``' dtype/device (indexed assignment does not move it).

    Args:
        pixel_values: ``(P_full, feat)`` raw patch features (``pixel_values_videos``),
            merge-group-contiguous.
        alive_t: ``(grid_t, gh, gw)`` bool per-merge-group keep grid.
        fill: scalar or ``(feat,)`` tensor written into the non-selected rows.
        merge_size: spatial merge size (2 for Qwen3.5-VL).

    Returns:
        A fresh ``(P_full, feat)`` tensor (input NOT mutated) with the
        non-selected patches' rows overwritten by ``fill``.

    Raises:
        AssertionError: if ``pixel_values``' patch count doesn't match the keep
            grid broadcast to per-patch.
    """
    keep_rp: "torch.Tensor" = _nonselected_mask(pixel_values, alive_t, merge_size)
    out: "torch.Tensor" = pixel_values.clone()  # (P_full, feat)
    out[~keep_rp] = fill
    return out


def blackout_pixels(
    pixel_values: "torch.Tensor",  # (P_full, feat) raw patch features
    alive_t: "torch.Tensor",  # (grid_t, gh, gw) bool per-merge-group keep
    merge_size: "int" = 2,
) -> "torch.Tensor":  # (P_full, feat), non-selected patch rows zeroed
    """Zero (black out) the raw pixel patches of the non-selected merge groups.

    The pixel-level counterpart of dropping / attention-masking the non-selected
    tokens: instead it deletes their CONTENT at the source (thin wrapper over
    :func:`_fill_nonselected_pixels` with ``fill=0``).

    Used by the ``blackout`` path in ``qwen35_multires._encode_specs`` (M1.4.4's
    ``mask_pixels``). Zeroing is in the processor's NORMALIZED pixel space, so a
    blacked patch is a single constant (≈ dataset-mean gray, not literal
    RGB-black) -- but a constant carries no discriminative information, which is
    the point. See :func:`noise_pixels` for the noise-fill sibling arm.

    Args:
        pixel_values: ``(P_full, feat)`` raw patch features (``pixel_values_videos``),
            merge-group-contiguous.
        alive_t: ``(grid_t, gh, gw)`` bool per-merge-group keep grid.
        merge_size: spatial merge size (2 for Qwen3.5-VL).

    Returns:
        A fresh ``(P_full, feat)`` tensor (input NOT mutated) with the
        non-selected patches' rows set to 0.

    Raises:
        AssertionError: if ``pixel_values``' patch count doesn't match the keep
            grid broadcast to per-patch.
    """
    return _fill_nonselected_pixels(pixel_values, alive_t, 0, merge_size)


def noise_pixels(
    pixel_values: "torch.Tensor",  # (P_full, feat) raw patch features
    alive_t: "torch.Tensor",  # (grid_t, gh, gw) bool per-merge-group keep
    image_mean: "list[float]",  # (3,) per-channel normalize mean (rescaled [0,1] space)
    image_std: "list[float]",  # (3,) per-channel normalize std
    merge_size: "int" = 2,
    *,
    seed: "int" = _NOISE_SEED,
) -> (
    "torch.Tensor"
):  # (P_full, feat), non-selected patch rows set to a fixed noise vector
    """Fill the non-selected merge groups' raw pixel patches with DETERMINISTIC noise.

    The noise sibling of :func:`blackout_pixels`: instead of zeroing the
    non-selected patches, overwrite them with a single fixed noise vector so that
    (like blackout) they carry no discriminative information -- but with a random
    texture rather than flat mean-gray. ``Noise - Black-out`` then isolates whether
    the model cares *what* the occluded regions are filled with.

    Design (M1.4.4 noise arm):
      * ONE ``(feat,)`` vector is drawn and broadcast into every dropped patch, so
        **all dropped patches look identical** -- within a frame, across frames,
        across samples, and across runs (the vector is a constant, not per-patch).
      * Deterministic & input-independent: drawn from a seeded CPU
        ``torch.Generator`` (never the global RNG; CPU randn is bit-stable across
        GPU archs), so the fill is identical on every cell of the sweep.
      * In-gamut cap: the raw vector is a standard normal (std=1) in the processor's
        NORMALIZED pixel space, then CLAMPED to the valid pixel range so every value
        de-normalizes to a real [0, 255] colour (blackout's 0 == mean-gray is itself
        in-gamut, so this keeps the comparison fair and avoids OOD normalized
        values). The clamp uses the INTERSECTION of the three channels' valid ranges
        -- ``lo = max_c (0-mean_c)/std_c``, ``hi = min_c (1-mean_c)/std_c`` -- a
        single scalar range that is valid for every channel regardless of the (feat)
        flatten order, so no fragile 1536->RGB layout assumption is needed.

    Args:
        pixel_values: ``(P_full, feat)`` raw patch features (``pixel_values_videos``),
            merge-group-contiguous.
        alive_t: ``(grid_t, gh, gw)`` bool per-merge-group keep grid.
        image_mean: ``(3,)`` per-channel normalize mean (the processor's, in the
            rescaled [0,1] domain).
        image_std: ``(3,)`` per-channel normalize std.
        merge_size: spatial merge size (2 for Qwen3.5-VL).
        seed: RNG seed for the fixed noise vector (keyword-only; default
            :data:`_NOISE_SEED`).

    Returns:
        A fresh ``(P_full, feat)`` tensor (input NOT mutated) with every
        non-selected patch row set to the same clamped noise vector.

    Raises:
        AssertionError: if ``pixel_values``' patch count doesn't match the keep
            grid broadcast to per-patch.
    """
    feat: "int" = pixel_values.shape[1]
    # Seeded CPU generator -> bit-stable across machines/GPU archs (unlike a CUDA
    # generator), so every sweep cell sees the identical noise. randn in float32.
    gen: "torch.Generator" = torch.Generator().manual_seed(seed)
    vec: "torch.Tensor" = torch.randn(
        feat, generator=gen, dtype=torch.float32
    )  # (feat,)
    # In-gamut cap: clamp to the intersection of the 3 channels' valid normalized
    # ranges so every value de-normalizes to a real [0,255] colour, whatever channel
    # each feat index belongs to. mean/std are in the rescaled [0,1] domain, so a
    # raw pixel p in [0,255] normalizes to (p/255 - mean)/std; pixel 0 -> -mean/std,
    # pixel 255 (==1.0) -> (1-mean)/std.
    mean: "torch.Tensor" = torch.tensor(image_mean, dtype=torch.float32)  # (3,)
    std: "torch.Tensor" = torch.tensor(image_std, dtype=torch.float32)  # (3,)
    lo: "float" = float(((0.0 - mean) / std).max())  # tightest per-channel lower bound
    hi: "float" = float(((1.0 - mean) / std).min())  # tightest per-channel upper bound
    vec = vec.clamp(lo, hi)
    vec = vec.to(dtype=pixel_values.dtype, device=pixel_values.device)
    return _fill_nonselected_pixels(pixel_values, alive_t, vec, merge_size)


def dim_pixels(
    pixel_values: "torch.Tensor",  # (P_full, feat) raw patch features
    alive_t: "torch.Tensor",  # (grid_t, gh, gw) bool per-merge-group keep
    merge_size: "int" = 2,
    factor: "float" = _DIM_FACTOR,
) -> "torch.Tensor":  # (P_full, feat), non-selected patch rows scaled by ``factor``
    """Dim (attenuate) the raw pixel patches of the non-selected merge groups.

    The soft-occlusion sibling of :func:`blackout_pixels`: instead of overwriting
    the non-selected patches with a constant, it MULTIPLIES their pixels by
    ``factor`` (default :data:`_DIM_FACTOR` = 0.1), keeping the token slots and
    dense-encoding as usual.

    Scaling is in the processor's NORMALIZED pixel space (where 0 == the dataset
    mean), so multiplying by 0.1 pulls each patch 90% of the way toward mean-gray
    while retaining 10% of its content -- a continuous interpolation between
    ``keep`` (factor 1.0) and :func:`blackout_pixels` (factor 0.0). It is NOT a
    photometric darken-toward-black (that would be an affine transform in this
    space); it is a partial, information-attenuating occlusion.

    Args:
        pixel_values: ``(P_full, feat)`` raw patch features (``pixel_values_videos``),
            merge-group-contiguous.
        alive_t: ``(grid_t, gh, gw)`` bool per-merge-group keep grid.
        merge_size: spatial merge size (2 for Qwen3.5-VL).
        factor: multiplier applied to the non-selected patches' pixels.

    Returns:
        A fresh ``(P_full, feat)`` tensor (input NOT mutated) with the
        non-selected patches' rows multiplied by ``factor``.

    Raises:
        AssertionError: if ``pixel_values``' patch count doesn't match the keep
            grid broadcast to per-patch.
    """
    keep_rp: "torch.Tensor" = _nonselected_mask(pixel_values, alive_t, merge_size)
    out: "torch.Tensor" = pixel_values.clone()  # (P_full, feat)
    out[~keep_rp] = out[~keep_rp] * factor
    return out


def keep_per_patch_from_2x2x2_groups(
    group_keep: torch.BoolTensor,
    grid_thw: torch.Tensor,
    device: torch.device,
) -> torch.BoolTensor:
    """Broadcast a 2x2x2-group keep decision to a flat per-patch mask.

    Args:
        group_keep: ``(T_pair, gh, gw)`` bool tensor.  True = keep
            every patch in the 2x2x2 group; False = drop them all.
        grid_thw: ``(1, 3)`` int tensor with ``(grid_t, grid_h, grid_w)``.
        device: target device.

    Returns:
        ``(grid_t * grid_h * grid_w,)`` bool tensor on ``device``, in Qwen's
        merge-group-contiguous patch order (each 2x2 merge group's ms*ms
        patches are consecutive) that ``encode_kept_patches`` consumes --
        see :func:`keep_per_patch_from_group_mask`.
    """
    grid_t = int(grid_thw[0, 0].item())
    grid_h = int(grid_thw[0, 1].item())
    grid_w = int(grid_thw[0, 2].item())
    T_pair = grid_t // 2
    gh = grid_h // 2
    gw = grid_w // 2

    assert group_keep.shape == (T_pair, gh, gw), (
        f"group_keep shape {tuple(group_keep.shape)} does not match "
        f"(T_pair={T_pair}, gh={gh}, gw={gw}) derived from grid_thw."
    )

    # Per-merge-group keep grid (grid_t, gh, gw). A 2x2x2 group's temporal
    # pair covers two consecutive cubes (repeat_interleave dim 0); a trailing
    # odd cube (grid_t odd) stays dropped. The 2x2x2 spatial (gh, gw) already
    # equals Qwen's merge-group grid (grid_h//2, grid_w//2), so no spatial
    # broadcast is needed here.
    g = group_keep.to(device=device, dtype=torch.bool)
    alive_t: "torch.Tensor" = torch.zeros(  # (grid_t, gh, gw) bool
        (grid_t, gh, gw), dtype=torch.bool, device=device
    )
    alive_t[: 2 * T_pair] = g.repeat_interleave(2, dim=0)
    # Flatten merge-group-contiguous (NOT raster): Qwen patchify emits each
    # merge group's patches as consecutive rows.
    return keep_per_patch_from_group_mask(alive_t, merge_size=2)


def group_aligned_merge(
    kept_hidden: "torch.Tensor",  # (K, hidden)
    keep_per_patch: "torch.BoolTensor",  # (P_full,) bool
    grid_thw: "torch.Tensor",  # (1, 3)
    visual_module: "Any",
) -> "tuple[torch.Tensor, torch.Tensor]":
    """Merge kept patches given a merge-group-contiguous keep mask.

    Assumes **2x2-uniform** keep: each spatial 2x2 merge group is either
    fully kept (all ms2 patches) or fully dropped -- true for the 2x2x2
    group-aligned pruners (random_drop / chess_drop) and every M1.3/M1.5
    method (whose keep is broadcast to whole 2x2 groups).

    ``keep_per_patch`` (and therefore ``kept_hidden``) MUST be in Qwen's
    **merge-group-contiguous** flat order: each 2x2 group's ms2 raw
    patches are ms2 CONSECUTIVE entries (``alive.reshape(-1)
    .repeat_interleave(ms2)``), NOT a 2D raster upsample. Under that order
    the kept rows (whole groups only) already arrive in exactly the
    merger's expected ``(t, gi, gj, slot)`` row order, so the merge is a
    straight passthrough -- no densify / scatter / reshape (mirrors
    :func:`merge_alive_groups` / :func:`merge_all_groups`).

    FIXED 2026-07-07: an earlier version decoded the flat keep index as
    raster ``(t, h, w)`` and scattered accordingly; Qwen patchifies
    merge-group-contiguous, so that mis-grouped patches (cosine ~0.52 vs
    native ``self.visual()`` -- see
    ``tests/eval/models/qwen35_prune/test_group_keep_equivalence.py::
    test_group_aligned_merge_matches_native``). Callers must now build the
    keep mask merge-group-contiguous (see
    :func:`keep_per_patch_from_2x2x2_groups`).

    Returns ``(merged_tokens, group_alive)``:
      merged_tokens: ``(n_groups, out_hidden)``
      group_alive:   ``(grid_t, gh, gw)`` bool, row-major group order.

    Shape legend: P_full = grid_t*grid_h*grid_w raw patches; K = kept
    patches (== ms2 * n_groups); n_groups = alive 2x2 groups; hidden =
    ViT hidden dim.
    """
    grid_t: "int" = int(grid_thw[0, 0].item())
    grid_h: "int" = int(grid_thw[0, 1].item())
    grid_w: "int" = int(grid_thw[0, 2].item())
    merge_size: "int" = visual_module.config.spatial_merge_size
    gh: "int" = grid_h // merge_size
    gw: "int" = grid_w // merge_size
    ms2: "int" = merge_size * merge_size  # patches per merge group (== 4)

    # Merge-group-contiguous keep: ms2 consecutive entries per dense group.
    # Reshape to (n_dense_groups, ms2); 2x2-uniform => each group's ms2 bits
    # are all-True or all-False.
    keep_grp: "torch.Tensor" = keep_per_patch.reshape(-1, ms2)  # (grid_t*gh*gw, ms2)
    n_kept_blk: "torch.Tensor" = keep_grp.sum(dim=-1)  # (grid_t*gh*gw,)
    assert bool(((n_kept_blk == 0) | (n_kept_blk == ms2)).all()), (
        "group_aligned_merge assumes 2x2-uniform keep (each merge group "
        "fully kept or fully dropped); got a partial group -- is the keep "
        "mask merge-group-contiguous (alive.reshape(-1).repeat_interleave"
        "(ms2)) and not raster?"
    )
    group_alive: "torch.Tensor" = (n_kept_blk > 0).reshape(grid_t, gh, gw)
    n_groups: "int" = int(group_alive.sum().item())
    assert kept_hidden.shape[0] == n_groups * ms2, (
        f"kept_hidden has {kept_hidden.shape[0]} rows, expected "
        f"{n_groups} alive groups * {ms2} = {n_groups * ms2}"
    )

    # Kept whole groups already sit as ms2 consecutive rows in the merger's
    # expected order -> straight passthrough (Qwen's merger is a bare
    # ``view(-1, ms2*hidden)`` + MLP).
    merged: "torch.Tensor" = visual_module.merger(kept_hidden)  # (n_groups, out_hidden)
    return merged, group_alive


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
