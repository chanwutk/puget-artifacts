"""Geometry for the whole-frame thumbnail."""

import math

TILE_PX = 256
QWEN_GROUP_PX = 32
PATCHES_PER_TILE_SIDE = 16


def coarse_grid_for(
    proc_h: int,
    proc_w: int,
    m: int,
    tile_px: int = TILE_PX,
) -> tuple[int, int]:
    """Merged-group grid for the tile-proportional coarse ("low-res") scale.

    The qformer backend pairs its pruned finest scale with an always-kept COARSE
    whole-frame scale. Historically that coarse scale was a **fixed 4x4** merged
    grid (a square 128x128 resize), which has two defects: it does not scale with
    input resolution (16 tokens is 1.67% of the finest grid at 1280x768 but only
    0.42% at 2560x1536) and it destroys aspect (a 5:3 frame becomes 1:1).

    This helper instead ties the coarse grid to the **SigLIP2 tile grid** the
    scorer already works on. ``m`` is the number of coarse raw patches per tile
    side, against :data:`PATCHES_PER_TILE_SIDE` (16) at the finest scale -- so
    ``m=2`` yields exactly ONE coarse token per 256-px tile and ``m=4`` yields a
    2x2 block per tile. Because both the coarse and the finest grid scale with
    the tile count, the coarse share of the finest grid is a resolution-invariant
    ``m**2 / 256`` (1.5625% at ``m=2``, 6.25% at ``m=4``) whenever both frame
    sides are exact multiples of ``tile_px``. When a side is not, ``ceil``
    overshoots the frame and the share drifts UPWARD (e.g. 1.705% at 1280x704,
    2.041% at 224x224) -- accepted deliberately, because keeping the grid tied to
    the tiler is what makes ``m=2`` mean "one token per scored tile" and what
    guarantees the resize target below is always a legal multiple of
    ``QWEN_GROUP_PX``. (The alternative "scale the frame by ``m``/16"
    formulation is ill-formed: 224 * 2/16 = 28 px, not a multiple of 32.)

    ``m`` must be EVEN so ``m * n_tiles / 2`` merged groups is an integer -- Qwen
    merges patches in 2x2 blocks, so a half group cannot be encoded.

    Args:
        proc_h (int): Frame height in pixels at the base processor grid (a
            multiple of :data:`QWEN_GROUP_PX`).
        proc_w (int): Frame width in pixels, same convention.
        m (int): Coarse raw patches per tile side; even, in
            ``[2, PATCHES_PER_TILE_SIDE]``. ``m == PATCHES_PER_TILE_SIDE``
            degenerates to the finest grid itself.
        tile_px (int): SigLIP2 tile side. Defaults to :data:`TILE_PX` (256).

    Returns:
        tuple[int, int]: ``(coarse_gh, coarse_gw)`` merged-group (LLM token) rows
        and columns -- the same ``(rows, cols)`` convention as
        ``ScaleSpec.scale_grid``. Feed the matching pixel target to
        ``resize_ops`` via :func:`coarse_resize_op`.

    Raises:
        ValueError: If ``m`` is odd, ``< 2``, or ``> PATCHES_PER_TILE_SIDE``, or
            if either frame side is non-positive.
    """
    if proc_h <= 0 or proc_w <= 0:
        raise ValueError(f"proc_h/proc_w must be positive, got {proc_h}x{proc_w}")
    if m % 2 or m < 2 or m > PATCHES_PER_TILE_SIDE:
        raise ValueError(
            f"coarse m={m} must be EVEN and in [2, {PATCHES_PER_TILE_SIDE}] "
            "(m = coarse raw patches per 256-px tile side; odd m would need "
            "half a Qwen merged group)"
        )
    # Tile counts match the scorer's own tiler exactly (see :func:`tile_offsets`,
    # which ceil()s and then overlap-crops the last tile onto real pixels).
    n_th: int = max(1, math.ceil(proc_h / tile_px))
    n_tw: int = max(1, math.ceil(proc_w / tile_px))
    # m patches per tile side -> m//2 merged groups per tile side.
    groups_per_tile_side: int = m // 2
    return groups_per_tile_side * n_th, groups_per_tile_side * n_tw


def coarse_resize_op(
    coarse_gh: int,
    coarse_gw: int,
) -> tuple[str, tuple[int, int]]:
    """The ``ScaleSpec.resize_ops`` entry realizing a coarse merged grid.

    Exists so no caller has to hand-swap ``(gh, gw)`` into the ``(w, h)`` order
    ``apply_resize_ops`` wants -- the axis flip is the obvious footgun here, and
    a silent transpose would produce a plausible-looking but wrong grid on any
    non-square frame.

    Args:
        coarse_gh (int): Coarse merged-group rows (from :func:`coarse_grid_for`).
        coarse_gw (int): Coarse merged-group columns.

    Returns:
        tuple[str, tuple[int, int]]: ``("resize", (width_px, height_px))``, both
        exact multiples of :data:`QWEN_GROUP_PX` by construction.
    """
    return ("resize", (coarse_gw * QWEN_GROUP_PX, coarse_gh * QWEN_GROUP_PX))
