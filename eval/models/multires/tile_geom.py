# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pure SigLIP2 256px tile geometry for the qformer pruner (M1.4.0).

Split out of ``eval/models/qwen35_prune/methods/siglip2_tile.py`` so the tiling
geometry -- 256px tile placement, per-tile-output stitching, and cube-pair
pooling -- is unit-testable on CPU WITHOUT importing ``M18Scorer`` (which lives
under a cluster-only experiment path and pulls torch+transformers eagerly).
Mirrors how ``multires/geom.py`` was split from the wrapper for CPU testing.
Depends only on math / numpy / torch / PIL.

Overlap-crop (M1.4.0 axis 2) -- the padding strategy for frames whose side is
not a whole number of 256px tiles. Instead of black-padding the right/bottom,
the LAST tile per axis is shifted so its far edge aligns to the frame edge, so
it sees only real pixels. Where the shifted tile overlaps its neighbour, the
stitch **averages** the overlapping tiles' logits (2 tiles in a row/col overlap
band, 4 in the bottom-right corner). It is a **no-op** when a side is a multiple
of 256 (the shift is zero, there is no overlap, and every group has coverage 1),
so existing 256-divisible runs are byte-identical.

Geometry legend:
  tile_px  : SigLIP2 tile side (256).
  QWEN_GROUP_PX : one Qwen merged-group side in px (patch 16 * merge 2 = 32).
  gps      : merged-groups per tile side = tile_px // 32 = 8.
  side_px  : a frame side length in px (always a multiple of QWEN_GROUP_PX).
  n_tiles  : ceil(side_px / tile_px).
  n_groups : side_px // QWEN_GROUP_PX  (valid merged-groups along the axis).
"""

# pyrefly: ignore-errors[unnecessary-type-conversion]

from __future__ import annotations

import math
from contextlib import AbstractContextManager, nullcontext
from functools import lru_cache
from typing import Callable, Literal, Optional, TypeAlias

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image as _PILImage
from stove.pruner import GlobalTileGeometry

# ---- geometry constants (see module docstring) ----
TILE_PX: "int" = 256  # SigLIP2-base-patch32-256 native input side
QWEN_GROUP_PX: "int" = 32  # 1 Qwen merged-group side = patch(16) * merge(2)
QWEN_PATCH_PX: "int" = QWEN_GROUP_PX // 2  # 16; one raw ViT patch = half a group
GROUPS_PER_TILE_SIDE: "int" = TILE_PX // QWEN_GROUP_PX  # 8
GROUPS_PER_TILE: "int" = GROUPS_PER_TILE_SIDE**2  # 64
# Raw patches along one tile side at the FINEST scale -- the denominator the
# coarse-scale knob ``m`` is expressed against (see :func:`coarse_grid_for`).
PATCHES_PER_TILE_SIDE: "int" = TILE_PX // QWEN_PATCH_PX  # 16

# Supported reductions for the two raw-logit frames that form one Qwen cube.
FramePool: TypeAlias = Literal["max", "mean", "max_mean"]

# How the scorer covers a frame whose side is not a whole number of tiles.
#   "overlap" -- shift the last tile onto real pixels and average the overlap
#                (the shipped behaviour; see the module docstring).
#   "stretch" -- resize the frame UP to a whole number of tiles so the tiling is
#                exact, then map the logits back with an area-overlap resample.
#   "pad"     -- the pre-M1.4.0 black-pad strategy. Reserved, not implemented:
#                stitch_tile_logits' kh/bh/overlap arithmetic assumes the
#                shifted placement and would need a pad-aware branch.
TileFit: TypeAlias = Literal["overlap", "stretch", "pad"]


def tile_offsets(side_px: "int", tile_px: "int" = TILE_PX) -> "list[int]":
    """Per-tile pixel start offsets covering ``side_px`` with ``tile_px`` tiles.

    Tiles ``0 .. n-2`` sit on the plain ``tile_px`` stride; the LAST tile is
    shifted left/up so its far edge lands exactly on the frame edge
    (``side_px - tile_px``) -- the overlap-crop placement. Divisible sides give
    the plain contiguous stride (last offset == ``(n-1)*tile_px``), so the shift
    is a no-op. A side ``<= tile_px`` is a single tile at 0 (the caller pads the
    frame up to ``tile_px``; the valid head is cropped later in the stitch).

    ``side_px`` is a multiple of ``QWEN_GROUP_PX`` and ``tile_px`` is too, so
    every offset is group-aligned -- the shifted tile's crop lands on merged
    -group boundaries.
    """
    n: "int" = max(1, math.ceil(side_px / tile_px))
    if n == 1:
        return [0]
    return [i * tile_px for i in range(n - 1)] + [side_px - tile_px]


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


def tile_fit_target(
    proc_h: int, proc_w: int, tile_fit: TileFit = "overlap", tile_px: int = TILE_PX
) -> tuple[int, int]:
    """The (H, W) the SCORER should see, given a tiling policy.

    ``"overlap"`` returns the frame unchanged and lets :func:`tile_offsets` shift
    the last tile onto real pixels. ``"stretch"`` rounds each side UP to a whole
    number of tiles, so the tiling is exact -- no shifted tile, no overlap band
    to average, and no padding. The cost is that the scorer's logit grid is then
    coarser-aligned than Qwen's, which :func:`resample_score_plane` undoes.

    Rounding UP rather than down is deliberate: upsampling resamples the frame
    but discards nothing, whereas flooring 704 -> 512 would throw away 27% of the
    vertical field before the scorer ever sees it, confounding the resolution
    axis. It also leaves the tile COUNT identical to ``"overlap"`` (both use
    ``ceil``), so the scorer's cost is unchanged -- only the last tile stops
    overlapping.

    Args:
        proc_h (int): Frame height in pixels at the Qwen processor grid.
        proc_w (int): Frame width in pixels, same convention.
        tile_fit (TileFit): Tiling policy. Defaults to ``"overlap"``.
        tile_px (int): Tile side. Defaults to :data:`TILE_PX` (256).

    Returns:
        tuple[int, int]: ``(H, W)`` for the scorer's resize. Equals
        ``(proc_h, proc_w)`` under ``"overlap"``, and under ``"stretch"`` when
        both sides are already tile-aligned -- which is what makes the
        256-aligned resolutions a provable no-op.

    Raises:
        ValueError: If a dimension is non-positive, or ``tile_fit`` is unknown.
        NotImplementedError: For ``"pad"`` (reserved; see :data:`TileFit`).
    """
    if proc_h <= 0 or proc_w <= 0:
        raise ValueError(f"proc_h/proc_w must be positive, got {proc_h}x{proc_w}")
    if tile_fit == "overlap":
        return proc_h, proc_w
    if tile_fit == "stretch":
        return (
            max(1, math.ceil(proc_h / tile_px)) * tile_px,
            max(1, math.ceil(proc_w / tile_px)) * tile_px,
        )
    if tile_fit == "pad":
        raise NotImplementedError(
            "tile_fit='pad' is reserved: the pre-M1.4.0 black-pad strategy would "
            "need a pad-aware branch in stitch_tile_logits, whose kh/bh/overlap "
            "arithmetic assumes the shifted (overlap-crop) placement"
        )
    raise ValueError(f"unknown tile_fit={tile_fit!r}; want overlap | stretch | pad")


@lru_cache(maxsize=None)
def area_resample_matrix(
    src: int,
    dst: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact area-overlap resampling weights ``W[j, i]`` for one axis.

    Maps a score axis of ``src`` cells onto ``dst`` cells where BOTH partition
    the same extent -- the situation created by scoring a frame that was resized
    up to a whole number of tiles while Qwen still consumes the original grid.
    ``W[j, i]`` is the fraction of output cell ``j``'s width that input cell
    ``i`` covers, so rows sum to 1.

    Built in INTEGER arithmetic: in units of ``1/(src*dst)`` input cell ``i``
    spans ``[i*dst, (i+1)*dst]`` and output cell ``j`` spans
    ``[j*src, (j+1)*src]``, so every edge and overlap is a whole number and each
    row sums to exactly ``src`` before the divide. The obvious float form --
    computing edges as ``j*src/dst`` and normalising by a rounded row sum --
    lands **one ulp** off the correctly-rounded double (measured: ``W[0,0]`` for
    24->22 comes out ``0.91666666666666674`` instead of the exact
    ``0.91666666666666663``). That is harmless numerically but it makes two
    implementations of the same operator disagree, which is not worth debugging
    twice. See ``legacy/exprs/M1.4.6_lowres_scale/RESAMPLE.md``.

    ``device`` is part of the cache key deliberately. Caching a CPU tensor and
    doing ``.to(device)`` at the call site looks equivalent but pays a
    host->device copy on every call, which at these sizes costs more than the
    matmul it feeds.

    Args:
        src (int): Input cell count along the axis.
        dst (int): Output cell count along the axis.
        device (torch.device | str): Device to build on. Defaults to ``"cpu"``.
        dtype (torch.dtype): Result dtype. Defaults to ``torch.float32``.

    Returns:
        torch.Tensor: ``(dst, src)`` weights whose rows sum to exactly 1.

    Raises:
        ValueError: If either count is non-positive.
    """
    if src <= 0 or dst <= 0:
        raise ValueError(f"src/dst must be positive, got {src}/{dst}")
    i = torch.arange(src, device=device, dtype=torch.int64)
    j = torch.arange(dst, device=device, dtype=torch.int64)
    lo = torch.maximum(j[:, None] * src, i[None, :] * dst)
    hi = torch.minimum((j[:, None] + 1) * src, (i[None, :] + 1) * dst)
    return (hi - lo).clamp_min(0).to(dtype) / float(src)


def resample_score_plane(plane: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    """Resample a pruner score plane onto Qwen's merged-group grid.

    Area-overlap rather than bilinear, chosen on gradient behaviour: the scoring
    path is trained (``plan_scales`` runs the scorer outside ``no_grad``), and
    area-overlap hands every input logit exactly ``dst/src`` of the gradient
    whereas bilinear's varies ~5% and drops inputs entirely once the ratio
    exceeds 2. It is also ~4x FASTER at the large shapes (28.9 us vs 123.6 us on
    an H200) and conserves total saliency mass exactly. Full comparison, with
    measurements: ``legacy/exprs/M1.4.6_lowres_scale/RESAMPLE.md``.

    Accumulates in **at least** fp32 -- a 2-tap weighted sum in bf16 throws away
    precision for no measurable saving, but an unconditional ``.float()`` would
    silently DOWNCAST an fp64 caller (an equivalence gate, say) and lose more
    than it gained. ``promote_types`` widens bf16/fp16 to fp32 and leaves fp32
    and fp64 alone. Per-axis short-circuits mean
    a 256-aligned grid returns the input tensor untouched (byte-identical to not
    calling this at all), and on the M1.4.6 grids only the height ever moves.

    Args:
        plane (torch.Tensor): ``(L, src_h, src_w)`` scorer logits; L = cubes (or
            frames, if called before cube pooling).
        gh (int): Target merged-group rows (Qwen's ``grid_h // 2``).
        gw (int): Target merged-group columns (Qwen's ``grid_w // 2``).

    Returns:
        torch.Tensor: ``(L, gh, gw)`` logits in the input's dtype. The input
        tensor itself when the grids already match.

    Raises:
        ValueError: If ``plane`` is not 3-D.
    """
    if plane.ndim != 3:
        raise ValueError(f"expected (L, src_h, src_w), got {tuple(plane.shape)}")
    n, src_h, src_w = plane.shape
    if (src_h, src_w) == (gh, gw):
        return plane  # 256-aligned: exactly free, and provably a no-op
    acc: torch.dtype = torch.promote_types(plane.dtype, torch.float32)
    out: torch.Tensor = plane.to(acc)  # (n, src_h, src_w)
    if src_h != gh:
        w_h: torch.Tensor = area_resample_matrix(  # (gh, src_h)
            src_h, gh, out.device, out.dtype
        )
        # Fold the batch into ONE 2-D matmul: measured faster than einsum and
        # than a minimal-FLOP 2-tap gather, because everything here is
        # launch-bound rather than compute-bound.
        out = (
            (w_h @ out.permute(1, 0, 2).reshape(src_h, n * src_w))
            .reshape(gh, n, src_w)
            .permute(1, 0, 2)
        )  # (n, gh, src_w)
    if src_w != gw:
        w_w: torch.Tensor = area_resample_matrix(  # (gw, src_w)
            src_w, gw, out.device, out.dtype
        )
        out = (out.reshape(n * gh, src_w) @ w_w.T).reshape(n, gh, gw)
    return out.to(plane.dtype)


def batched_resize_and_tile(
    pil_imgs: "list[_PILImage.Image]",
    target_hw: "tuple[int, int]",
    *,
    device: "torch.device",
    dtype: "torch.dtype",
    tile_px: "int" = TILE_PX,
    chunk: "int" = 32,
    timer: "Optional[Callable[[str], AbstractContextManager[None]]]" = None,
) -> "tuple[torch.Tensor, int, int]":
    """Batched GPU resize -> overlap-tile of all cube-leader (or all-frame) imgs.

    All frames share the same source resolution and ``target_hw`` (within a
    video), so they stack into one batch, upload once, and get one GPU bicubic
    resize per ``chunk`` (``F.interpolate`` with ``antialias=True`` to track
    PIL's resize closest -- unchanged from the pre-overlap path). Tiles are then
    gathered at the :func:`tile_offsets` positions (overlapping the last tile
    onto real edge pixels instead of black-padding). Padding is applied ONLY for
    the degenerate case of a side smaller than one tile.

    NOT byte-identical to a PIL path (torch bicubic differs), but IS byte
    -identical to the previous zero-pad tiler on 256-divisible sides (offsets
    are the plain stride there, no pad). Chunked to bound the 4K intermediate.

    Args:
        pil_imgs: frames, all the same source size.
        target_hw: (H, W) to resize to before tiling (Qwen's smart-resized dims,
            so the merged-group grid aligns 1:1).
        tile_px: tile side (256, SigLIP2 native).
        device, dtype: placement/precision of the returned tile batch.
        chunk: frames resized per GPU call (memory ladder for 4K).
        timer: optional ``key -> context manager`` factory (the wrapper's
            ``EvalModel.timer``). When given, getting the frames onto the GPU
            is attributed to ``siglip2_tile_upload_ms`` -- both the PIL->numpy
            ``np.stack`` staging AND the host->device copy, since both exist
            only because frames arrive on the host and both disappear if
            decode ever lands them on the device.

            **This band is NESTED inside ``siglip2_tile_prep_ms``**, which is
            the timer the caller already wraps this whole call in -- it is a
            breakdown OF that band, not an addition to it. Summing both
            double-counts the upload.

            It is reported separately so the frame upload can be excluded
            consistently across methods when comparing time-to-first-token
            (Vista reports the same copy as a separate ``scout_upload_ms``).

    Returns:
        tiles: ``(N * n_th * n_tw, 3, tile_px, tile_px)`` ordered frame-major
            then row-major (ti) then col-major (tj) within each frame -- the
            order the downstream stitch (:func:`stitch_tile_logits`) expects.
        n_th, n_tw: tile counts along H and W.
    """
    H_tgt, W_tgt = target_hw
    n_th: "int" = max(1, math.ceil(H_tgt / tile_px))
    n_tw: "int" = max(1, math.ceil(W_tgt / tile_px))
    # Pad ONLY when a side is smaller than a single tile (n clamped to 1, y1/x1 = 0);
    # for every real sweep resolution (>= 448px) this never triggers.
    H_pad: "int" = max(H_tgt, tile_px)
    W_pad: "int" = max(W_tgt, tile_px)
    mh: "int" = (n_th - 1) * tile_px  # main-rows height (end of regular rows)
    mw: "int" = (n_tw - 1) * tile_px  # main-cols width
    y1: "int" = 0 if n_th == 1 else H_tgt - tile_px  # shifted last-row pixel start
    x1: "int" = 0 if n_tw == 1 else W_tgt - tile_px  # shifted last-col pixel start

    out: "list[torch.Tensor]" = []
    for start in range(0, len(pil_imgs), chunk):
        batch: "list[_PILImage.Image]" = pil_imgs[start : start + chunk]
        # Host staging + H2D, timed TOGETHER as one "get the frames onto the
        # GPU" band. The np.stack is inside deliberately: it exists ONLY
        # because frames arrive as host-side PIL objects. In the pipeline this
        # band is meant to price -- one where decode already lands frames on
        # the device -- the PIL->numpy materialization disappears along with
        # the copy, so charging one and not the other would understate what is
        # excludable.
        #
        # non_blocking only overlaps when the source is PINNED; `arr` is a
        # fresh np.stack (pageable), so CUDA stages it through its own pinned
        # buffer and the call blocks. The flag is inert here, not wrong.
        #
        # The band is correct either way, because EvalModel.timer synchronizes
        # on BOTH entry and exit (_base.py:524,530): even if `arr` were pinned
        # and the copy really did return early, the exit sync would wait for
        # it. The entry sync also drains the PREVIOUS chunk's resize/canvas
        # kernels before the clock starts, so no queued GPU compute is
        # misattributed here -- at the cost of the CPU/GPU overlap those
        # kernels used to get against this chunk's staging (see the caller).
        with timer("siglip2_tile_upload_ms") if timer is not None else nullcontext():
            # (b, H, W, 3) uint8; np.stack asserts uniform frame size.
            arr: "np.ndarray" = np.stack(
                [np.asarray(im, dtype=np.uint8) for im in batch]
            )
            t: "torch.Tensor" = (
                torch.from_numpy(arr).to(device, non_blocking=True).permute(0, 3, 1, 2)
            )
        t = t.float() / 255.0  # (b, 3, H, W)
        if (t.shape[-2], t.shape[-1]) != (H_tgt, W_tgt):
            t = F.interpolate(t, size=(H_tgt, W_tgt), mode="bicubic", antialias=True)
            t = t.clamp_(0.0, 1.0)  # bicubic can overshoot [0, 1]
        if H_pad != H_tgt or W_pad != W_tgt:
            t = F.pad(t, (0, W_pad - W_tgt, 0, H_pad - H_tgt), value=0.0)
        # Scatter the frame's four regions straight into ONE tile-grid canvas,
        # then tile with a single view-permute-view (no per-tile loop). Only the
        # last row/col are shifted, so four slice-assigns place every region on
        # its overlap tile:
        #   main   canvas[:mh, :mw] <- t[:mh, :mw]            (regular block)
        #   bottom canvas[mh:, :mw] <- t[y1:, :mw]            (shifted last row)
        #   right  canvas[:mh, mw:] <- t[:mh, x1:]            (shifted last col)
        #   BR     canvas[mh:, mw:] <- t[y1:, x1:]            (bottom-right)
        # Cheaper than concatenating a full-width row-fixed intermediate (skips
        # ~one frame-sized copy). Divisible sides -> canvas == t (byte-identical
        # tiling). Degenerate n_th/n_tw == 1 -> mh/mw == 0, so the empty slices
        # no-op and the shifted crops (y1/x1 == 0) fill the whole canvas.
        # The canvas is allocated in the TARGET dtype (not t's fp32), so the
        # resize's fp32 -> dtype cast folds into these four copies (no separate
        # cast pass) and the grid buffer is half-size for bf16. Casting commutes
        # with the permute/reshape below, so this is bit-identical.
        b: "int" = t.shape[0]
        canvas: "torch.Tensor" = t.new_empty(  # (b, 3, n_th*T, n_tw*T) in dtype
            (b, 3, n_th * tile_px, n_tw * tile_px), dtype=dtype
        )
        canvas[:, :, :mh, :mw] = t[:, :, :mh, :mw]
        canvas[:, :, mh:, :mw] = t[:, :, y1 : y1 + tile_px, :mw]
        canvas[:, :, :mh, mw:] = t[:, :, :mh, x1 : x1 + tile_px]
        canvas[:, :, mh:, mw:] = t[:, :, y1 : y1 + tile_px, x1 : x1 + tile_px]
        # (b,3,n_th,T,n_tw,T) -> (b,n_th,n_tw,3,T,T) -> (b*n_th*n_tw,3,T,T).
        out.append(
            canvas.view(b, 3, n_th, tile_px, n_tw, tile_px)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(b * n_th * n_tw, 3, tile_px, tile_px)
        )
    tiles: "torch.Tensor" = torch.cat(out, dim=0)  # (N*n_th*n_tw, 3, T, T)
    return tiles, n_th, n_tw


def stitch_tile_logits(
    per_tile_logits: "torch.Tensor",  # (*batch, n_th*n_tw, GROUPS_PER_TILE)
    n_th: "int",
    n_tw: "int",
    valid_h_px: "int",
    valid_w_px: "int",
    tile_px: "int" = TILE_PX,
) -> "torch.Tensor":
    """Assemble per-tile ``(64,)`` group logits into the frame's merged-group
    plane, **averaging** the logits of every tile that covers a group.
    Batched over any leading dims, so a whole stack of frames stitches in one
    call (no per-frame loop).

    Each tile's ``gps x gps`` block is scattered back to its
    :func:`tile_offsets` position -- the geometric inverse of
    :func:`batched_resize_and_tile` -- and accumulated into a running sum, with
    a parallel per-group coverage count. Dividing the sum by the count means a
    group seen by one tile is passed through unchanged, a group inside a single
    row- or col-overlap band is the mean of 2 tiles, and a group inside the
    bottom-right 4-way overlap is the mean of 4 tiles.

    This averaging replaces the earlier drop-the-overlap stitch (which kept the
    non-shifted tile and discarded the shifted tile's overlap). It stays a no-op
    on 256-divisible sides: with the plain stride there is no overlap, every
    group has coverage 1, so the mean equals the plain contiguous head stitch
    (bit-identical -- ``x / 1`` is exact for finite floats). A frame side
    smaller than one tile is a single padded tile whose pad tail falls outside
    ``[0, gh) x [0, gw)`` and is dropped by the per-tile clip below.

    Args:
        per_tile_logits: ``(*batch, n_th * n_tw, GROUPS_PER_TILE)`` per-tile
            group logits (each 64 = ``gps x gps`` in row-major order within the
            tile), tiles in row-major (ti, tj) order (as emitted by
            :func:`batched_resize_and_tile`). ``*batch`` may be empty (a single
            frame) or e.g. ``(n_frames,)``.
        n_th, n_tw: tile-grid dims.
        valid_h_px, valid_w_px: the real (resized, pre-tiling) frame dims.
        tile_px: tile side (256, SigLIP2 native).

    Returns:
        ``(*batch, gh, gw)`` merged-group logits, ``gh = valid_h_px //
        QWEN_GROUP_PX``, ``gw = valid_w_px // QWEN_GROUP_PX``. Overlap groups are
        the arithmetic mean of the covering tiles' logits; on 256-divisible sides
        this equals the plain contiguous head stitch (overlap is a no-op).
    """
    gps: "int" = tile_px // QWEN_GROUP_PX  # 8
    gh: "int" = valid_h_px // QWEN_GROUP_PX
    gw: "int" = valid_w_px // QWEN_GROUP_PX
    lead: "tuple[int, ...]" = tuple(per_tile_logits.shape[:-2])  # frame batch dims
    k: "int" = len(lead)
    # Undo the tiler's view-permute -> the full (n_th*gps, n_tw*gps) group grid.
    full_grid: "torch.Tensor" = (  # (*lead, n_th*gps, n_tw*gps)
        per_tile_logits.reshape(*lead, n_th, n_tw, gps, gps)
        .permute(*range(k), k, k + 2, k + 1, k + 3)
        .reshape(*lead, n_th * gps, n_tw * gps)
    )
    # Copy the four regions into the plane -- the reverse of the tiler's canvas
    # scatter. Only the last row/col are shifted: the main block is the identity
    # head, and the last row / col / corner contribute their non-overlapping
    # tail. Divisible sides -> tails are full tiles (identity crop [0:gh,0:gw]).
    # Single tile per axis -> mh/mw == 0 and the kept span is the head (bh/bw==0).
    mh: "int" = (n_th - 1) * gps  # main-rows height (groups)
    mw: "int" = (n_tw - 1) * gps  # main-cols width (groups)
    kh: "int" = gh - mh  # non-overlap rows the last row-tile adds
    kw: "int" = gw - mw  # non-overlap cols the last col-tile adds
    assert (
        1 <= kh <= gps and 1 <= kw <= gps
    ), f"stitch tail out of range: kh={kh}, kw={kw} (gps={gps}, gh={gh}, gw={gw})"
    bh: "int" = 0 if n_th == 1 else n_th * gps - kh  # last row-tile kept-span start
    bw: "int" = 0 if n_tw == 1 else n_tw * gps - kw  # last col-tile kept-span start
    plane: "torch.Tensor" = full_grid.new_empty((*lead, gh, gw))  # (*lead, gh, gw)
    plane[..., :mh, :mw] = full_grid[..., :mh, :mw]  # main
    plane[..., mh:, :mw] = full_grid[..., bh : bh + kh, :mw]  # bottom
    plane[..., :mh, mw:] = full_grid[..., :mh, bw : bw + kw]  # right
    plane[..., mh:, mw:] = full_grid[..., bh : bh + kh, bw : bw + kw]  # corner
    # Overlap averaging: for non-divisible sides the last tile is shifted and
    # overlaps its neighbour. Add the overlap contributions (all before dividing),
    # then divide each strip by 2. The [h_ov:mh, w_ov:mw] corner falls inside BOTH
    # strips so its /2 applies twice = /4 (correct for a 4-tile average). All
    # slices are empty on divisible sides (ov_h/ov_w == 0), making this a no-op.
    #
    # The H-band [h_ov:mh] spans the full output width [:gw], so it requires
    # additions in both the main cols [:mw] AND the right-tail cols [mw:].
    # Similarly the W-band [w_ov:mw] spans all rows [:gh] (main [:mh] + bottom [mh:]).
    # A single tile on an axis never overlaps a neighbour (there is none), so its
    # overlap depth is 0 -- mirror the n_th==1 / n_tw==1 guards on bh/bw above.
    # Without this guard a *padded* single tile (valid side < one tile, so
    # kh=gh<gps) would compute ov_h = gps - gh > 0 and h_ov = mh - ov_h < 0,
    # making the LHS overlap slice empty while the RHS is non-empty -> a shape
    # -mismatch crash on extreme-aspect frames (one axis smart-resized < 256px).
    ov_h: "int" = 0 if n_th == 1 else gps - kh  # H-overlap depth (0 on div/single)
    ov_w: "int" = 0 if n_tw == 1 else gps - kw  # W-overlap depth (0 on div/single)
    h_ov: "int" = mh - ov_h  # output row where H-overlap band starts
    w_ov: "int" = mw - ov_w  # output col where W-overlap band starts
    if ov_h > 0:
        # H-overlap band: add the last-row-tile's overlap rows across the full width.
        plane[..., h_ov:mh, :mw] += full_grid[..., mh : mh + ov_h, :mw]
        plane[..., h_ov:mh, mw:] += full_grid[..., mh : mh + ov_h, bw : bw + kw]
    if ov_w > 0:
        # W-overlap band: add the last-col-tile's overlap cols across the full height.
        plane[..., :mh, w_ov:mw] += full_grid[..., :mh, mw : mw + ov_w]
        plane[..., mh:, w_ov:mw] += full_grid[..., bh : bh + kh, mw : mw + ov_w]
    if ov_w > 0 and ov_h > 0:
        # 4-way corner: add the corner tile's overlap block.
        plane[..., h_ov:mh, w_ov:mw] += full_grid[..., mh : mh + ov_h, mw : mw + ov_w]

    # Divide each strip by 2 (corner is divided by both, giving /4 total).
    if ov_h > 0:
        plane[..., h_ov:mh, :] *= 0.5
    if ov_w > 0:
        plane[..., :, w_ov:mw] *= 0.5
    return plane


def build_global_tile_geometry(
    frame_count: int,
    tile_rows: int,
    tile_columns: int,
    *,
    device: torch.device,
) -> GlobalTileGeometry:
    """Build frame-major metadata for global positions on tiled images.

    Each tile is encoded as an independent model image, but global-position
    backbones need its row and column inside the complete stretched frame.
    This helper is shared by deployment and M2.4 training so both paths attach
    byte-identical metadata to their frame-major, row-major tile tensors.

    Args:
        frame_count (int): Number of complete source frames.
        tile_rows (int): Number of 256-pixel tile rows per frame.
        tile_columns (int): Number of 256-pixel tile columns per frame.
        device (torch.device): Device shared by the tiles and metadata.

    Returns:
        GlobalTileGeometry: Canvas shapes and tile indices, each with leading
            size ``frame_count * tile_rows * tile_columns``.

    Raises:
        ValueError: A frame or tile-grid dimension is not positive.
    """
    if frame_count <= 0 or tile_rows <= 0 or tile_columns <= 0:
        raise ValueError(
            "global tile geometry dimensions must be positive; "
            f"got frames={frame_count}, rows={tile_rows}, columns={tile_columns}"
        )
    tiles_per_frame: int = tile_rows * tile_columns
    one_frame_indices: torch.Tensor = torch.cartesian_prod(  # (Nt, 2)
        torch.arange(tile_rows, dtype=torch.long, device=device),
        torch.arange(tile_columns, dtype=torch.long, device=device),
    )
    tile_indices: torch.Tensor = one_frame_indices.repeat(  # (F*Nt, 2)
        frame_count,
        1,
    )
    tile_grid_shapes: torch.Tensor = torch.tensor(  # (F*Nt, 2)
        (tile_rows, tile_columns),
        dtype=torch.long,
        device=device,
    ).expand(frame_count * tiles_per_frame, 2)
    return GlobalTileGeometry(
        tile_grid_shapes=tile_grid_shapes,
        tile_indices=tile_indices,
    )


def map_stretched_tile_logits_to_qwen_grid(
    per_frame_tiles: torch.Tensor,
    *,
    tile_rows: int,
    tile_columns: int,
    score_h: int,
    score_w: int,
    gh: int,
    gw: int,
) -> torch.Tensor:
    """Stitch a stretched tile canvas and map it onto Qwen's group grid.

    Args:
        per_frame_tiles (torch.Tensor): Raw logits shaped ``(F,Nt,64)``.
        tile_rows (int): Tile rows in the stretched scorer canvas.
        tile_columns (int): Tile columns in the stretched scorer canvas.
        score_h (int): Stretched scorer height in pixels.
        score_w (int): Stretched scorer width in pixels.
        gh (int): Qwen merged-group rows.
        gw (int): Qwen merged-group columns.

    Returns:
        torch.Tensor: Score planes shaped ``(F,gh,gw)``.

    Raises:
        RuntimeError: Tile counts or stretched dimensions disagree.
    """
    expected_tiles: int = tile_rows * tile_columns
    if tuple(per_frame_tiles.shape[1:]) != (expected_tiles, GROUPS_PER_TILE):
        raise RuntimeError(
            "M4.1 tile logits disagree with the tile grid: "
            f"got {tuple(per_frame_tiles.shape)}, expected (*,{expected_tiles},64)"
        )
    if score_h != tile_rows * TILE_PX or score_w != tile_columns * TILE_PX:
        raise RuntimeError(
            "M4.1 stretch geometry must be an exact non-overlapping tile grid: "
            f"score={score_h}x{score_w}, tiles={tile_rows}x{tile_columns}"
        )
    stretched_plane: torch.Tensor = stitch_tile_logits(  # (F, Hs/32, Ws/32)
        per_frame_tiles,
        tile_rows,
        tile_columns,
        score_h,
        score_w,
        tile_px=TILE_PX,
    )
    return resample_score_plane(stretched_plane, gh, gw)  # (F, gh, gw)


def pool_frame_pairs(
    per_frame_logits: torch.Tensor,
    frame_pool: FramePool = "max",
) -> torch.Tensor:
    """Pool raw per-frame logits over the two frames in each Qwen cube.

    Pooling happens before sigmoid/top-k so every mode operates in the scorer's
    raw-logit space. ``max_mean`` averages the pairwise maximum and arithmetic
    mean. It uses :func:`torch.amax`, whose backward splits a tied maximum
    evenly, making the hybrid's tie gradient symmetric as well.

    Args:
        per_frame_logits (torch.Tensor): Raw logits shaped ``(2L, ...)`` with
            consecutive rows belonging to the same cube.
        frame_pool (FramePool): Pair reduction: ``"max"``, ``"mean"``, or an
            equal-weight ``"max_mean"`` hybrid. Defaults to ``"max"``.

    Returns:
        torch.Tensor: Pooled raw logits shaped ``(L, ...)``.

    Raises:
        ValueError: If the leading frame count is odd or ``frame_pool`` is not
            a supported reduction.
    """
    n: int = int(per_frame_logits.shape[0])
    if n % 2 != 0:
        raise ValueError(f"expected even frame count (2 per cube), got {n}")
    n_cubes: int = n // 2
    paired: torch.Tensor = per_frame_logits.reshape(  # (L, 2, ...)
        n_cubes, 2, *per_frame_logits.shape[1:]
    )
    if frame_pool == "max":
        return paired.amax(dim=1)
    if frame_pool == "mean":
        return paired.mean(dim=1)
    if frame_pool == "max_mean":
        maximum: torch.Tensor = paired.amax(dim=1)  # (L, ...)
        mean: torch.Tensor = paired.mean(dim=1)  # (L, ...)
        return (maximum + mean) * 0.5
    raise ValueError(
        f"unsupported frame_pool={frame_pool!r}; expected max, mean, or max_mean"
    )


def pair_cube_frames(
    group_feats: torch.Tensor,
    n_cubes: int,
    tiles_per_frame: int,
) -> torch.Tensor:
    """Regroup frame-major per-tile features into per-cube 2-frame stacks.

    :func:`batched_resize_and_tile` emits tiles frame-major:
    ``[f0_t0..f0_t(T-1), f1_t0.., f2_t0.., ...]``. The v11/v12 cube scorer needs,
    per cube ``c`` (frames ``2c`` and ``2c+1``) and tile ``t``, the two frames
    stacked on a frame axis. ``view(n_cubes, 2, T, ...)`` groups the flat rows as
    ``[cube][frame-in-cube][tile]`` (row ``(2c+fi)*T + t``); permute moves the
    tile axis before the frame axis; reshape folds ``(cube, tile)`` into the batch
    -> ``(n_cubes*T, 2, ...)`` where row ``c*T + t`` holds ``(f=2c tile t,
    f=2c+1 tile t)``. This is the early-fusion counterpart to
    :func:`pool_frame_pairs` (which late-pools per-frame logits instead).

    Args:
        group_feats (torch.Tensor): Frame-major per-tile features shaped
            ``(2*n_cubes*T, N, D)`` where ``T == tiles_per_frame``.
        n_cubes (int): Number of Qwen temporal cubes (``grid_t``).
        tiles_per_frame (int): Tiles per frame (``n_th * n_tw``).

    Returns:
        torch.Tensor: ``(n_cubes*T, 2, N, D)`` -- one row per cube-tile, holding
        that cube's two frames on the frame axis.

    Raises:
        ValueError: If the leading dim isn't ``2 * n_cubes * tiles_per_frame``.
    """
    expected: int = 2 * n_cubes * tiles_per_frame
    if int(group_feats.shape[0]) != expected:
        raise ValueError(
            f"pair_cube_frames expected leading dim {expected} "
            f"(2*n_cubes*tiles_per_frame); got {int(group_feats.shape[0])}"
        )
    n: int = int(group_feats.shape[-2])
    d: int = int(group_feats.shape[-1])
    return (
        group_feats.view(n_cubes, 2, tiles_per_frame, n, d)
        .permute(0, 2, 1, 3, 4)
        .reshape(n_cubes * tiles_per_frame, 2, n, d)
    )  # (n_cubes*T, 2, N, D)


def maxpool_frame_pairs(per_frame_logits: torch.Tensor) -> torch.Tensor:
    """Max-pool raw frame-pair logits using the legacy helper API.

    Args:
        per_frame_logits (torch.Tensor): Raw logits shaped ``(2L, ...)`` with
            consecutive rows belonging to the same cube.

    Returns:
        torch.Tensor: Pairwise maximum logits shaped ``(L, ...)``.

    Raises:
        ValueError: If the leading frame count is odd.
    """
    return pool_frame_pairs(per_frame_logits, frame_pool="max")
