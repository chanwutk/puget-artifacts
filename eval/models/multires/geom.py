# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pure geometry / packing helpers for the multi-res adapter (M1.4.0 (B)).

Split out of ``qwen35_multires.py`` so the coverage-center + packing +
MRoPE-position logic can be unit-tested on CPU without importing the
lmms-eval stack (which shadows ``datasets`` from the repo root). Depends
only on numpy / torch / math.

This module is the **pure-Python reference** implementation. A compiled
Cython twin with the same argument API lives in ``c/geom.pyx`` (built to
``c/geom``); the wrapper (``qwen35_multires``) selects between the two
**explicitly** via its ``cython`` flag -- there is no automatic fallback
here, so a missing build is a loud error at the wrapper, not a silent
slowdown. All the packing helpers take/return **numpy int arrays** (not
lists of tuples) so the twin can operate on typed memoryviews; the wrapper
wraps the plan tuple back into ``MultiResPlan`` at the boundary (zero-copy).
Only the functions named in :class:`GeomModule` have a twin -- helpers added
here outside that Protocol (``rebuild_row``, :func:`coarse_scale_spec`) are
pure-Python-only and are imported from this module directly.

See ``qwen35_multires.py`` for how these compose into the full pipeline,
and ``transformers/models/qwen3_5/modeling_qwen3_5.py``
(``get_rope_index`` / ``get_vision_position_ids``) for the MRoPE
conventions these mirror.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Optional, Protocol

import numpy as np
import torch
from stove.video_geometry import fit_spatial_grid_under_budget

# The coarse-tier grid math lives with the SigLIP2 tiler it is derived from
# (``tile_geom``), which imports nothing from here -- so this direction is
# cycle-free. Only the two pure geometry helpers are pulled in; the heavy
# GPU-side pieces of that module are not touched at import time.
from eval.models.multires.tile_geom import coarse_grid_for, coarse_resize_op

# AutoGaze finest grid per 448-px tile == Qwen merged-groups per tile.
FINEST_GRID: "int" = 14
AUTOGAZE_INPUT_PX: "int" = 224
QWEN_GROUP_PX: "int" = 32  # 1 merged group = spatial_merge_size(2) * patch(16)
TILE_PX: "int" = FINEST_GRID * QWEN_GROUP_PX  # 448

# LEGACY coarse whole-frame grid for the qformer backend: a fixed 4x4 merged
# grid (16 always-kept tokens/cube), i.e. a square 128x128 resize. Used ONLY
# when ``coarse_m`` is 0/unset -- see ``tile_geom.coarse_grid_for`` for the
# M1.4.6 tile-proportional replacement and why the fixed grid is a problem (16
# tokens is 1.67% of the finest grid at 1280x768 but 0.42% at 2560x1536, and it
# squashes a 5:3 frame to 1:1). Lives here rather than in ``backends`` so
# :func:`coarse_scale_spec` -- the single implementation of the coarse tier,
# shared by the eval wrapper and the M2.4 v6 training packer -- owns the legacy
# sentinel too; ``backends`` re-exports it for its existing importers.
COARSE_GRID: "int" = 4


class DenseVisualGeometry(NamedTuple):
    """Largest nearest-32 dense fine-plus-coarse geometry under one cap.

    Attributes:
        height (int): Selected frame height in pixels.
        width (int): Selected frame width in pixels.
        fine_tokens (int): Dense fine tokens over every frame pair.
        coarse_tokens (int): Always-kept coarse tokens over every frame pair.
        total_tokens (int): Sum of dense fine and coarse tokens.
    """

    height: int
    width: int
    fine_tokens: int
    coarse_tokens: int
    total_tokens: int


def fit_dense_visual_token_cap(
    frame_count: int,
    native_height: int,
    native_width: int,
    *,
    coarse_m: int,
    max_visual_tokens: int,
    max_height: int,
    max_width: int,
) -> DenseVisualGeometry:
    """Fit a nearest-32 frame grid to a dense multires token ceiling.

    The frame count is already chosen by the caller's decode policy. This
    function changes only spatial resolution, preserving source aspect ratio
    until nearest-32 rounding, and charges both dense fine and always-kept
    coarse tokens.

    Args:
        frame_count (int): Positive even selected-frame count.
        native_height (int): Positive source height.
        native_width (int): Positive source width.
        coarse_m (int): Explicit tile-relative coarse grid parameter.
        max_visual_tokens (int): Positive dense fine-plus-coarse ceiling.
        max_height (int): Positive source-height cap.
        max_width (int): Positive source-width cap.

    Returns:
        DenseVisualGeometry: Largest searched geometry within the ceiling.

    Raises:
        ValueError: If inputs are invalid or even 32x32 cannot fit.
    """
    if frame_count <= 0 or frame_count % 2:
        raise ValueError("frame_count must be positive and even")
    if max_visual_tokens <= 0:
        raise ValueError("max_visual_tokens must be positive")

    def geometry(height: int, width: int) -> DenseVisualGeometry:
        """Count dense tokens at one valid spatial grid.

        Args:
            height (int): Multiple-of-32 frame height.
            width (int): Multiple-of-32 frame width.

        Returns:
            DenseVisualGeometry: Grid and its exact token bill.
        """
        cubes: int = frame_count // 2
        fine: int = cubes * (height // QWEN_GROUP_PX) * (width // QWEN_GROUP_PX)
        coarse_height: int
        coarse_width: int
        coarse_height, coarse_width = coarse_grid_for(height, width, coarse_m)
        coarse: int = cubes * coarse_height * coarse_width
        return DenseVisualGeometry(height, width, fine, coarse, fine + coarse)

    selected_height: int
    selected_width: int
    selected_height, selected_width = fit_spatial_grid_under_budget(
        native_height,
        native_width,
        max_h=max_height,
        max_w=max_width,
        quantum=QWEN_GROUP_PX,
        budget=max_visual_tokens,
        cost_fn=lambda height, width: geometry(height, width).total_tokens,
    )
    return geometry(selected_height, selected_width)


class MultiResPlan(NamedTuple):
    """Output of ``plan_multires_tokens`` -- token gather order + positions.

    All fields are numpy int arrays (fixed shape) so the compiled ``geom.pyx``
    twin can fill typed buffers instead of Python lists. N = total kept tokens;
    L = cubes.
    """

    order: "np.ndarray"  # (N, 2) int; per token (scale_idx, row_in_scale) -- gather order == final token order
    cube_counts: "np.ndarray"  # (L,) int; kept tokens per cube
    hw: "np.ndarray"  # (N, 2) int; coverage-center (h, w) per token, grouped by cube
    scale_ids: "np.ndarray"  # (N,) int; scale index per token


class ScaleBundle(NamedTuple):
    """A pruner backend's per-scale output, consumed by the shared packer.

    All fields are parallel, one entry per scale, coarse->fine. The
    backend has already run the (frozen) vision encode + merge, so the
    adapter only gathers + positions + splices.

    ``scale_grids``/``finest_list`` are real ``np.ndarray``s (not lists of
    tuples) so they can be passed straight to ``plan_multires_tokens`` with no
    conversion at the call site -- ``qwen35_multires._encode_specs`` builds
    them directly as arrays. ``alive_list`` stays a plain ``list`` because
    it's ragged: each scale's alive array has a different ``(Rk, Ck)`` shape,
    so it can't be one array.

    Shape legend: S = number of scales; L = cubes; Rk/Ck = scale k's
    whole-frame merged-group grid; Kg = kept merged tokens at scale k;
    llm_hidden = LLM/merger hidden dim; fR/fC = the finest whole-frame
    grid that scale k's coverage-center maps into.
    """

    scale_grids: "np.ndarray"  # (S, 2) int; per scale (Rk, Ck) whole-frame merged dims
    merged_list: (
        "list[torch.Tensor]"  # per scale: (Kg, llm_hidden) encoded+merged tokens
    )
    alive_list: "list[np.ndarray]"  # per scale: (L, Rk, Ck) bool keep
    finest_list: "np.ndarray"  # (S, 2) int; per scale (fR, fC) coverage-center target
    scores_list: "list[Optional[torch.Tensor]]"  # per scale: (Kg,) STE gate scores (fine) or None


class ScaleSpec(NamedTuple):
    """A pruner backend's per-scale *decision*: what the wrapper needs to encode
    this scale, WITHOUT any encoding done yet. The backend (pruner) emits a list
    of these; the wrapper owns the shared resize -> build_inputs -> encode ->
    merge loop, so the only backend-specific thing is the pruner decision.

    Shape legend: L = cubes; Rk/Ck = this scale's whole-frame merged grid;
    Kg = kept merged tokens; fR/fC = finest grid the coverage-center maps into.
    """

    # Per-frame resize recipe, applied in order (see apply_resize_ops):
    #   ("resize", (w, h)) = bilinear resize;  ("pad", (w, h)) = black top-left pad.
    # None = reuse the base processor pixels (no resize / no rebuild).
    resize_ops: "Optional[list[tuple[str, tuple[int, int]]]]"
    # (L, Rk, Ck) bool group-alive; None iff all_kept. numpy (AutoGaze's
    # out-of-process daemon) OR a GPU bool tensor (qformer keeps it on-device to
    # skip a round-trip); the wrapper's ``torch.as_tensor`` accepts either.
    keep: "Optional[np.ndarray | torch.Tensor]"
    all_kept: "bool"  # True -> dense fast path (no selection)
    scale_grid: "tuple[int, int]"  # (Rk, Ck) whole-frame merged grid
    finest: "tuple[int, int]"  # (fR, fC) coverage-center target
    scores: "Optional[torch.Tensor]"  # (Kg,) per-kept-token STE gate score, or None
    # M1.4.4: when True, the wrapper realizes this (keep-masked) scale by
    # BLACKING OUT the non-selected patches' pixels (zeroed pre-ViT) + dense
    # encode, keeping ALL native tokens with NO attention mask -- instead of
    # pruning them. The leak-free "remove information, keep positions" probe.
    # Trailing default so every existing ScaleSpec construction is unaffected
    # (the geom packer / Cython twin never see this field -- wrapper-only).
    blackout: "bool" = False
    # M1.4.4 noise arm: sibling of ``blackout`` -- same realization (fill the
    # non-selected patches' pixels pre-ViT, dense encode, keep ALL tokens with no
    # attention mask) but with a fixed deterministic NOISE vector instead of zero.
    # Mutually exclusive with ``blackout``. Trailing default + wrapper-only, same
    # as ``blackout`` (the geom packer / Cython twin never read it).
    noise: "bool" = False
    # M1.4.4 dim arm: same keep-all realization, but MULTIPLY the non-selected
    # patches' pixels by 0.1 (soft occlusion, retains 10% of the content) instead
    # of overwriting them. Mutually exclusive with blackout/noise. Trailing default
    # + wrapper-only.
    dim: "bool" = False
    # M1.4.4 blackout-2 arm (v0): same keep-all realization, but occlude at the
    # PATCH-EMBEDDING level -- run patch_embed on the full grid, then ZERO the
    # non-selected patches' OUTPUT embeddings (vs blackout, which zeros the input
    # pixels and so leaves the conv bias `b` = patch_embed(0)). Mutually exclusive
    # with blackout/noise/dim. Trailing default + wrapper-only.
    blackout_embed: "bool" = False
    # M1.4.4 dim-2 arm: sibling of blackout_embed -- same patch-embedding-level
    # occlusion, but MULTIPLY the non-selected patches' patch_embed output by 0.1
    # (soft occlusion) instead of zeroing it. Because patch_embed is affine, this
    # scales the conv bias too (dim-2 differs from pixel dim by 0.9*b). Mutually
    # exclusive with the other occlusion arms. Trailing default + wrapper-only.
    dim_embed: "bool" = False
    # M1.4.4 dim-3 arm: sibling of dim_embed -- same patch-embedding-level soft
    # occlusion, but BLEND each dropped patch's embedding toward the TRUE-BLACK-patch
    # embedding (0.1*row + 0.9*patch_embed(true_black)) instead of toward the zero
    # vector. Mutually exclusive with the other occlusion arms. Trailing default +
    # wrapper-only.
    dim_embed_black: "bool" = False


def coarse_scale_spec(
    proc_h: "int",
    proc_w: "int",
    coarse_m: "int",
    gh: "int",
    gw: "int",
) -> "ScaleSpec":
    """Build the always-kept COARSE whole-frame :class:`ScaleSpec` for a video.

    The qformer stream is coarse+fine: a pruned finest ``(gh, gw)`` scale paired
    with a whole-frame low-resolution tier that is **never scored and never
    gated** (``all_kept=True``, ``keep=None``, ``scores=None``) -- see
    ``exprs/M2.4_rl_budget_accuracy/PLAN_v6.md`` §3.4. This is the ONE
    implementation of that tier: the eval wrapper reaches it through
    ``backends.QformerBackend.plan_scales`` and the M2.4 v6 training packer calls
    it directly, so the two cannot drift apart the way a copied construction
    would.

    The legacy ``coarse_m == 0`` sentinel is handled **here**, not in the caller,
    deliberately: "what grid does this video's coarse tier use" is a single
    question with a single answer, and splitting the sentinel out would leave a
    second place that has to know the fixed 4x4 fallback (and a second place to
    forget the feasibility check below).

    **Feasibility is a CONFIG error, and this is where to catch it.** The packer
    (:func:`plan_multires_tokens`) drops any token whose coverage centre lands at
    ``h >= gh`` or ``w >= gw``, so a coarse grid finer than the finest one would
    silently delete coarse tokens and break the budget-matched token count.
    Because ``eval/models/_base.py`` catches per-sample exceptions and writes
    ``response = ""``, a raise from the per-sample path is **invisible**: the cell
    exits ``0:0``, writes every slice JSON, and blanks thousands of questions.
    This function is pure, so a sweep generator
    can call it at generation time with the corpus's worst-case geometry and
    refuse the cell up front. ``ValueError`` (not ``assert``) so the gate cannot
    be stripped by ``python -O`` and so a generator can catch it idiomatically.

    Args:
        proc_h (int): Frame height in px at the base processor grid
            (``gh * QWEN_GROUP_PX``).
        proc_w (int): Frame width in px at the base processor grid.
        coarse_m (int): Coarse raw patches per 256-px SigLIP2 tile side -- even,
            in ``[2, 16]``. ``0`` is the LEGACY sentinel for the fixed
            :data:`COARSE_GRID` (4x4) grid.
        gh (int): Finest merged-group rows (``grid_h // 2``).
        gw (int): Finest merged-group columns (``grid_w // 2``).

    Returns:
        ScaleSpec: The coarse scale -- ``resize_ops`` holding the single
        ``("resize", (w_px, h_px))`` recipe that realizes the grid,
        ``keep=None``/``all_kept=True`` (dense encode, every token kept),
        ``scale_grid=(coarse_gh, coarse_gw)``, ``finest=(gh, gw)`` and
        ``scores=None``.

    Raises:
        ValueError: If ``coarse_m`` is odd, ``< 2`` (other than the ``0``
            sentinel, which short-circuits), or ``> 16`` -- propagated from
            ``coarse_grid_for``, which also rejects a non-positive frame size.
            Or if the resulting coarse grid is finer than the finest grid on
            EITHER axis.
    """
    # Legacy fixed 4x4 when unset; otherwise the tile-proportional
    # (m//2 * ceil(side/256)) grid that scales with input resolution.
    coarse_gh, coarse_gw = (
        coarse_grid_for(proc_h, proc_w, coarse_m)
        if coarse_m
        else (COARSE_GRID, COARSE_GRID)
    )
    if coarse_gh > gh or coarse_gw > gw:
        raise ValueError(
            f"coarse grid {coarse_gh}x{coarse_gw} (coarse_m={coarse_m}) is "
            f"finer than the finest grid {gh}x{gw} at {proc_h}x{proc_w}; the "
            "coverage-centre crop would drop coarse tokens. Refuse this cell at "
            "config time -- a raise on the per-sample path is swallowed by "
            "eval/models/_base.py and written as an empty response."
        )
    # ``finest`` MUST stay the real (gh, gw): the packer maps each coarse cell's
    # coverage centre into that grid and crops anything past it, so passing a
    # padded/tile grid here would silently delete coarse tokens.
    #
    # ``coarse_resize_op`` owns the (rows, cols) -> (width, height) flip so no
    # caller can transpose it; a transpose is otherwise only caught by the
    # GPU-side grid assert in the wrapper's ``_encode_specs``.
    return ScaleSpec(
        resize_ops=[coarse_resize_op(coarse_gh, coarse_gw)],
        keep=None,
        all_kept=True,
        scale_grid=(coarse_gh, coarse_gw),
        finest=(gh, gw),
        scores=None,
    )


class GeomModule(Protocol):
    """Structural type for a multi-res geom packing implementation -- either
    this module (the pure-Python reference) or the compiled Cython twin
    (``c.geom``). ``multires.loader.load_geom`` returns one or the other
    picked by ``qwen35_multires``'s ``cython`` flag; this Protocol lets that
    return type be ``GeomModule`` instead of ``Any``, and pyright checks a
    *module* against a Protocol structurally (matching each function's
    signature), so both ``geom`` and ``c.geom`` satisfy it with no
    inheritance/registration on either side.

    ``plan_multires_tokens`` is declared returning the bare 4-tuple (what the
    twin returns) rather than ``MultiResPlan`` -- ``MultiResPlan`` is a
    ``NamedTuple`` subtype of that same 4-tuple shape, so this module's actual
    (richer) return type is still assignable here; callers needing named
    access rebuild ``MultiResPlan(*result)`` (see ``qwen35_multires._pack``).
    """

    def plan_multires_tokens(
        self,
        scale_grids: "np.ndarray",
        group_alive_list: "list[np.ndarray]",
        finest_list: "np.ndarray",
        gh: "int",
        gw: "int",
    ) -> "tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]": ...

    def rebuild_input_ids(
        self,
        base_ids_row: "np.ndarray",
        video_token_id: "int",
        cube_counts: "np.ndarray",
        base_run_lens: "np.ndarray",
    ) -> "np.ndarray": ...

    def build_position_ids(
        self,
        new_ids_row: "np.ndarray",
        video_token_id: "int",
        hw: "np.ndarray",
        cube_counts: "np.ndarray",
        cube_advance: "np.ndarray",
        *,
        base_ids_row: "np.ndarray | None" = None,
        base_run_lens: "np.ndarray | None" = None,
    ) -> "torch.Tensor": ...


def coverage_center(
    R: "int",
    C: "int",
    scale_r: "int",
    scale_c: "int",
    finest_r: "int",
    finest_c: "int",
) -> "tuple[int, int]":
    """Finest-grid cell containing the center of a scale cell ``(R, C)``.

    A cell of a ``scale_r x scale_c`` (whole-frame) grid covers a
    ``(finest_r/scale_r) x (finest_c/scale_c)`` block of the finest
    ``finest_r x finest_c`` grid. Its center in continuous finest
    coordinates is ``((R+0.5)*finest_r/scale_r, (C+0.5)*finest_c/scale_c)``;
    we take the integer cell containing that point, clamped in range.

    Per-axis ratios (``finest_r/scale_r`` may differ from
    ``finest_c/scale_c``) so non-square scale/finest grids work. When
    ``scale == finest`` this is the identity ``(R, C)``. Subsumes the old
    per-tile ``finest=14`` form: AutoGaze passes ``scale=(nth*d, ntw*d)``,
    ``finest=(nth*14, ntw*14)`` -> ratio ``14/d`` on both axes.
    """
    h: "int" = min(finest_r - 1, int(math.floor((R + 0.5) * finest_r / scale_r)))
    w: "int" = min(finest_c - 1, int(math.floor((C + 0.5) * finest_c / scale_c)))
    return h, w


def plan_multires_tokens(
    scale_grids: "np.ndarray",
    group_alive_list: "list[np.ndarray]",
    finest_list: "np.ndarray",
    gh: "int",
    gw: "int",
) -> "MultiResPlan":
    """Order kept tokens coarse->fine per cube + compute their positions.

    Args:
        scale_grids: ``(S, 2)`` int array of per-scale whole-frame
            merged-group grids ``(Rk, Ck)``, coarse->fine (e.g.
            ``[[4, 4], [gh, gw]]`` for qformer, ``[[nth*d, ntw*d], ...]`` for
            AutoGaze). Must already be an ``np.ndarray`` (dtype/contiguity are
            still normalized internally via ``np.ascontiguousarray``, but
            callers own producing a real array -- see ``ScaleBundle``).
        group_alive_list: per-scale bool array ``(L, Rk, Ck)`` where ``True``
            marks a kept merged-group. **A list, not one array** -- the
            ``(Rk, Ck)`` grid differs per scale (ragged). Row-major ``(t, R, C)``
            iteration matches the backend's merged-row order.
        finest_list: ``(S, 2)`` int array of per-scale finest whole-frame grids
            ``(fR, fC)`` the coverage-center maps into (AutoGaze:
            ``(nth*14, ntw*14)``; qformer: ``(gh, gw)``).
        gh, gw: real finest merged dims ``(grid_h//2, grid_w//2)`` -- crop
            bounds. Tokens whose coverage center lands past the real grid
            (``h >= gh`` or ``w >= gw``, i.e. in black tile-padding) drop.

    Returns a ``MultiResPlan`` (all int arrays):
        order: ``(N, 2)`` -- per token ``(scale_idx, row_in_scale)``; the
            gather order for the per-scale merged embeds == the final token order.
        cube_counts: ``(L,)`` -- kept tokens per cube.
        hw: ``(N, 2)`` -- coverage-center ``(h, w)`` per token, grouped by cube
            (same order as ``order``).
        scale_ids: ``(N,)`` -- scale index per token.
    """
    sg: "np.ndarray" = np.asarray(scale_grids, dtype=np.int64)  # (S, 2)
    fl: "np.ndarray" = np.asarray(finest_list, dtype=np.int64)  # (S, 2)
    L: "int" = int(np.asarray(group_alive_list[0]).shape[0])
    # Per cube: list of (scale_idx, row_in_scale, h, w), filled coarse->fine.
    cubes: "list[list[tuple[int, int, int, int]]]" = [[] for _ in range(L)]
    for s in range(len(group_alive_list)):
        scale_r, scale_c = int(sg[s, 0]), int(sg[s, 1])
        finest_r, finest_c = int(fl[s, 0]), int(fl[s, 1])
        # np.argwhere yields indices in row-major (C) order, matching the
        # order torch boolean-indexing (``dense[group_alive]``) produced
        # the merged rows in.
        idx: "np.ndarray" = np.argwhere(np.asarray(group_alive_list[s]))
        # idx: (K, 3) K = kept cells at this scale; columns = (t, R, C)
        for row_in_scale, (t, R, C) in enumerate(idx):
            h, w = coverage_center(int(R), int(C), scale_r, scale_c, finest_r, finest_c)
            if h < gh and w < gw:
                cubes[int(t)].append((s, row_in_scale, h, w))

    order: "list[tuple[int, int]]" = []
    hw: "list[tuple[int, int]]" = []
    scale_ids: "list[int]" = []
    cube_counts: "list[int]" = []
    for t in range(L):
        recs: "list[tuple[int, int, int, int]]" = cubes[t]
        cube_counts.append(len(recs))
        for s, row, h, w in recs:
            order.append((s, row))
            hw.append((h, w))
            scale_ids.append(s)
    # int arrays out; reshape preserves the (0, 2) / (0,) shapes when N == 0.
    return MultiResPlan(
        order=np.asarray(order, dtype=np.int64).reshape(-1, 2),  # (N, 2)
        cube_counts=np.asarray(cube_counts, dtype=np.int64),  # (L,)
        hw=np.asarray(hw, dtype=np.int64).reshape(-1, 2),  # (N, 2)
        scale_ids=np.asarray(scale_ids, dtype=np.int64).reshape(-1),  # (N,)
    )


def rebuild_row(
    base_row: "np.ndarray",
    base_ids_row: "np.ndarray",
    video_token_id: "int",
    cube_counts: "np.ndarray",
    base_run_lens: "np.ndarray",
    *,
    fill: "int",
) -> "np.ndarray":
    """Reshape any per-token int row to the re-expanded (multi-scale) layout.

    The generalisation of :func:`rebuild_input_ids`: ``base_ids_row`` locates the
    per-cube ``<|video_pad|>`` runs, and each run is replaced by
    ``cube_counts[ci]`` copies of ``fill`` in ``base_row``. Every non-video
    position of ``base_row`` is copied verbatim, so the result is index-aligned
    with the rebuilt ids.

    **Why this exists.** ``labels`` and ``attention_mask`` run parallel to
    ``input_ids`` and need the SAME reshaping. Today
    ``training/forward/sparse_forward.py`` boolean-indexes them with the fine
    keep mask (``attention_mask[keep]``), which is only correct while there is
    exactly ONE scale: the keep mask has one entry per finest merged group, so
    the moment a second (coarse) scale adds tokens the row comes out the wrong
    length -- silently, because nothing downstream cross-checks it against
    ``cube_counts``. Routing labels/attention_mask through this function instead
    makes them structurally agree with the ids for any number of scales.

    At a single scale with ``base_row`` holding ``fill`` at every video position
    (an all-ones ``attention_mask`` with ``fill=1``; ``labels`` masked to
    ``-100`` with ``fill=-100``) this is **exactly** ``base_row[keep]``, which is
    the byte-identity guard on the existing training path.

    Args:
        base_row (np.ndarray): ``(S_base,)`` int row to reshape (labels,
            attention_mask, ...), parallel to ``base_ids_row``.
        base_ids_row (np.ndarray): ``(S_base,)`` the standard processor's
            ``input_ids``; read ONLY to locate the video-pad runs.
        video_token_id (int): The ``<|video_pad|>`` id marking those runs.
        cube_counts (np.ndarray): ``(L,)`` kept tokens per cube (the
            :class:`MultiResPlan` output) -- the new per-cube run length.
        base_run_lens (np.ndarray): ``(L,)`` per-cube ORIGINAL (pre-prune)
            video-pad run length in ``base_ids_row``. In this codebase every
            cube's run is ``gh * gw`` (decode resolution is fixed for the whole
            video, so spatial dims never vary across cubes) -- but this stays
            general and takes it per-cube, since the fuzz/unit tests exercise
            genuinely non-uniform runs. Callers with a uniform run just pass
            ``np.full(L, gh * gw)``. Known a priori either way, so each run's end
            is a direct jump instead of an element-by-element scan for the
            sentinel token (mirrors the Cython twin's optimization,
            ``c/geom.pyx``).
        fill (int): Keyword-only. Value written for every rebuilt video slot --
            ``video_token_id`` for ids, ``-100`` for labels, ``1`` for an
            attention mask. Keyword-only on purpose: it is the one argument whose
            wrong value produces a plausible-looking row rather than a crash.

    Returns:
        np.ndarray: The rebuilt ``(S',)`` int64 row.

    Raises:
        AssertionError: If ``base_row`` and ``base_ids_row`` differ in length, if
            a ``base_run_lens[ci]`` doesn't match the actual video-pad run (which
            would silently desync ``ci`` / ``cube_counts``), or if the number of
            video runs found differs from ``len(cube_counts)``.
    """
    row: "np.ndarray" = np.asarray(base_row, dtype=np.int64)  # (S_base,)
    base: "np.ndarray" = np.asarray(base_ids_row, dtype=np.int64)  # (S_base,)
    counts: "np.ndarray" = np.asarray(cube_counts, dtype=np.int64)  # (L,)
    run_lens: "np.ndarray" = np.asarray(base_run_lens, dtype=np.int64)  # (L,)
    assert row.shape == base.shape, (
        f"base_row {row.shape} must be parallel to base_ids_row {base.shape} "
        "-- the run positions are read off the ids row"
    )
    n_base: "int" = int(base.shape[0])
    n_cubes: "int" = int(counts.shape[0])
    out: "list[int]" = []
    i: "int" = 0
    ci: "int" = 0
    while i < n_base:
        if int(base[i]) == video_token_id:
            assert ci < n_cubes, (
                f"found a video run past the {n_cubes} cubes planned "
                f"(at base_ids_row[{i}:])"
            )
            j: "int" = i + int(run_lens[ci])
            assert (
                j <= n_base
                and int(base[j - 1]) == video_token_id
                and (j == n_base or int(base[j]) != video_token_id)
            ), (
                f"cube {ci}: base_run_lens[{ci}]={int(run_lens[ci])} doesn't "
                f"match the actual video-pad run at base_ids_row[{i}:] -- "
                "fixed-run-length assumption violated"
            )
            out.extend([fill] * int(counts[ci]))
            ci += 1
            i = j
        else:
            out.append(int(row[i]))
            i += 1
    assert ci == n_cubes, f"found {ci} video runs but {n_cubes} cubes planned"
    return np.asarray(out, dtype=np.int64)  # (S',)


def rebuild_input_ids(
    base_ids_row: "np.ndarray",
    video_token_id: "int",
    cube_counts: "np.ndarray",
    base_run_lens: "np.ndarray",
) -> "np.ndarray":
    """Replace each per-cube ``<|video_pad|>`` run with ``cube_counts[ci]``.

    ``base_ids_row`` is the standard processor's 1-D ``input_ids`` ``(S_base,)``
    (one maximal video-pad run per cube, in cube order); ``cube_counts`` is the
    ``(L,)`` plan output. Everything else (timestamps,
    ``<|vision_start|>``/``<|vision_end|>``, text) is preserved verbatim.
    Returns the rebuilt 1-D ids as an ``(S',)`` int array.

    This is :func:`rebuild_row` applied to the ids row itself with
    ``fill=video_token_id`` -- one implementation, so the ids row and the
    labels/attention_mask rows rebuilt alongside it cannot drift. The signature
    is unchanged (it is part of the :class:`GeomModule` Protocol the Cython twin
    also satisfies).

    Args:
        base_ids_row (np.ndarray): ``(S_base,)`` processor ``input_ids``.
        video_token_id (int): The ``<|video_pad|>`` id.
        cube_counts (np.ndarray): ``(L,)`` kept tokens per cube.
        base_run_lens (np.ndarray): ``(L,)`` per-cube pre-prune video-pad run
            length -- see :func:`rebuild_row` for why it is per-cube.

    Returns:
        np.ndarray: The rebuilt ``(S',)`` int64 ids row.

    Raises:
        AssertionError: Propagated from :func:`rebuild_row` -- a mismatched
            ``base_run_lens`` or cube count.
    """
    return rebuild_row(
        base_ids_row,
        base_ids_row,
        video_token_id,
        cube_counts,
        base_run_lens,
        fill=video_token_id,
    )  # (S',)


def build_position_ids(
    new_ids_row: "np.ndarray",
    video_token_id: "int",
    hw: "np.ndarray",
    cube_counts: "np.ndarray",
    cube_advance: "np.ndarray",
    *,
    base_ids_row: "np.ndarray | None" = None,
    base_run_lens: "np.ndarray | None" = None,
) -> "torch.Tensor":
    """MRoPE ``(3, 1, S')`` for the rebuilt sequence (coverage-center).

    Mirrors ``Qwen3_5Model.get_rope_index``: text tokens get a scalar
    position shared across (t, h, w) and advance ``cur`` by 1; each cube's
    video run gets ``t = cur``, ``h = cur + h_center``, ``w = cur + w_center``
    per token, then ``cur += cube_advance[ci]`` (``max(gh, gw)``) so the
    next text token sits strictly past the block.

    ``new_ids_row`` alone loses the location of a cube whose retained count is
    zero: rebuilding removes that cube's complete video-token run, while the
    timestamp/text tokens on either side survive.  Supplying ``base_ids_row``
    and ``base_run_lens`` makes those original boundaries explicit, so an
    empty cube advances MRoPE before the following text token just as a
    nonempty cube does. The optional pair preserves the legacy API for callers
    whose cubes are all nonempty and for the training verifier's intentional
    all-empty/video-free special case; the shared eval packer always supplies
    it.

    Args:
        new_ids_row (np.ndarray): Rebuilt one-dimensional input IDs with shape
            ``(S',)`` from :func:`rebuild_input_ids`.
        video_token_id (int): ID marking every visual placeholder.
        hw (np.ndarray): ``(N, 2)`` coverage-center coordinates for all kept
            tokens, cube-grouped
            (the ``MultiResPlan.hw`` output -- flat, consumed with ``cube_counts``
            instead of the old per-cube ``cube_hw`` list-of-lists).
        cube_counts (np.ndarray): ``(L,)`` kept tokens per cube (equal to each
            rebuilt video-run length).
        cube_advance (np.ndarray): ``(L,)`` position advance per cube, normally
            ``max(gh, gw)``.
        base_ids_row (np.ndarray | None): Original pre-prune input IDs with
            shape ``(S_base,)``. Must be supplied together with
            ``base_run_lens`` to preserve empty-cube boundaries.
        base_run_lens (np.ndarray | None): ``(L,)`` original video-run lengths.
            Must be supplied together with ``base_ids_row``.

    Returns:
        torch.Tensor: CPU long tensor shaped ``(3, 1, S')``.

    Raises:
        ValueError: If exactly one boundary array is supplied.
        AssertionError: If array lengths, counts, or original video-run
            boundaries are inconsistent.
    """
    new: "np.ndarray" = np.asarray(new_ids_row, dtype=np.int64)  # (S',)
    hw_a: "np.ndarray" = np.asarray(hw, dtype=np.int64).reshape(-1, 2)  # (N, 2)
    counts: "np.ndarray" = np.asarray(cube_counts, dtype=np.int64)  # (L,)
    adv: "np.ndarray" = np.asarray(cube_advance, dtype=np.int64)  # (L,)
    assert new.ndim == 1, "new_ids_row must be one-dimensional"
    assert (
        counts.ndim == 1 and adv.shape == counts.shape
    ), "cube_counts and cube_advance must be parallel 1-D arrays"
    assert bool(np.all(counts >= 0)), "cube_counts must be nonnegative"
    assert int(counts.sum()) == int(
        hw_a.shape[0]
    ), "sum(cube_counts) must equal the number of coverage-center rows"
    if (base_ids_row is None) != (base_run_lens is None):
        raise ValueError("base_ids_row and base_run_lens must be supplied together")

    L_seq: "int" = int(new.shape[0])
    # pos: (3, L_seq) 3 = MRoPE (t, h, w) axes; L_seq = rebuilt sequence length
    pos: "np.ndarray" = np.zeros((3, L_seq), dtype=np.int64)
    cur: "int" = 0
    ci: "int" = 0
    i: "int" = 0
    oi: "int" = 0
    k: "int" = 0  # running index into hw_a (cube-grouped)

    if base_ids_row is None:
        # Compatibility path for callers predating boundary-aware packing. It
        # is semantically sufficient when every cube retains at least one token,
        # because every rebuilt run still marks its own temporal boundary. The
        # one other supported case is the training verifier's deliberate
        # video-free rollout, whose historical contract is a plain scalar ramp.
        all_empty: "bool" = bool(np.all(counts == 0))
        assert bool(np.all(counts > 0)) or all_empty, (
            "zero-count cubes require base_ids_row and base_run_lens so their "
            "removed video-run boundaries remain observable"
        )
        if all_empty:
            assert not bool(
                np.any(new == video_token_id)
            ), "all-empty cube_counts must produce a video-free rebuilt row"
            ramp: "np.ndarray" = np.arange(L_seq, dtype=np.int64)  # (S',)
            pos[:, :] = ramp[None, :]
            return torch.from_numpy(pos).view(3, 1, L_seq)  # (3, 1, S')
        while i < L_seq:
            if int(new[i]) == video_token_id:
                assert ci < int(
                    counts.shape[0]
                ), "found more rebuilt video runs than cubes planned"
                n: "int" = int(counts[ci])
                for kk in range(n):
                    pos[0, i + kk] = cur
                    pos[1, i + kk] = cur + int(hw_a[k + kk, 0])
                    pos[2, i + kk] = cur + int(hw_a[k + kk, 1])
                cur += int(adv[ci])
                i += n
                k += n
                ci += 1
            else:
                pos[0, i] = cur
                pos[1, i] = cur
                pos[2, i] = cur
                cur += 1
                i += 1
        assert ci == int(
            counts.shape[0]
        ), f"found {ci} rebuilt video runs but {int(counts.shape[0])} cubes planned"
        assert k == int(hw_a.shape[0]), "coverage-center rows were not fully consumed"
        return torch.from_numpy(pos).view(3, 1, L_seq)  # (3, 1, S')

    base: "np.ndarray" = np.asarray(base_ids_row, dtype=np.int64)  # (S_base,)
    run_lens: "np.ndarray" = np.asarray(base_run_lens, dtype=np.int64)  # (L,)
    assert base.ndim == 1, "base_ids_row must be one-dimensional"
    assert (
        run_lens.shape == counts.shape
    ), "base_run_lens and cube_counts must be parallel 1-D arrays"
    assert bool(np.all(run_lens > 0)), "base_run_lens must be positive"

    base_length: "int" = int(base.shape[0])
    while i < base_length:
        if int(base[i]) == video_token_id:
            assert ci < int(
                counts.shape[0]
            ), "found more original video runs than cubes planned"
            run_length: "int" = int(run_lens[ci])
            run_end: "int" = i + run_length
            assert (
                run_end <= base_length
                and int(base[run_end - 1]) == video_token_id
                and (run_end == base_length or int(base[run_end]) != video_token_id)
            ), (
                f"cube {ci}: base_run_lens[{ci}]={run_length} doesn't match "
                f"the actual video-pad run at base_ids_row[{i}:]"
            )
            n: "int" = int(counts[ci])  # this cube's video run length
            assert oi + n <= L_seq and bool(
                np.all(new[oi : oi + n] == video_token_id)
            ), f"cube {ci}: rebuilt video run does not match cube_counts[{ci}]={n}"
            for kk in range(n):
                pos[0, oi + kk] = cur
                pos[1, oi + kk] = cur + int(hw_a[k + kk, 0])
                pos[2, oi + kk] = cur + int(hw_a[k + kk, 1])
            cur += int(adv[ci])
            i = run_end
            oi += n
            k += n
            ci += 1
        else:
            assert oi < L_seq, "rebuilt input IDs are shorter than original text"
            assert int(new[oi]) == int(
                base[i]
            ), "rebuilt input IDs do not preserve original non-video tokens"
            pos[0, oi] = cur
            pos[1, oi] = cur
            pos[2, oi] = cur
            cur += 1
            i += 1
            oi += 1
    assert ci == int(
        counts.shape[0]
    ), f"found {ci} original video runs but {int(counts.shape[0])} cubes planned"
    assert (
        oi == L_seq
    ), f"boundary-aware position builder produced {oi} slots for {L_seq} rebuilt IDs"
    assert k == int(hw_a.shape[0]), "coverage-center rows were not fully consumed"
    # from_numpy shares the buffer; .view adds the batch dim for the LLM.
    return torch.from_numpy(pos).view(3, 1, L_seq)  # (3, 1, S')
