# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Cython twin of ``eval/models/multires/geom.py`` packing helpers.

Mirrors the numpy-array API of the pure-Python reference (the oracle in
``geom.py``): ``plan_multires_tokens`` / ``rebuild_input_ids`` /
``build_position_ids``, with typed memoryviews and ``nogil`` inner loops
instead of Python lists of tuples.

Every array-shaped parameter is typed directly as a C ``long`` memoryview
(``long[::1]`` / ``long[:, ::1]``) -- this is a **stricter** contract than the
pure-Python reference's ``npt.ArrayLike`` (which coerces lists / wrong dtypes
via ``np.ascontiguousarray``): callers here MUST pass an actual C-contiguous
``dtype=np.int64`` numpy array (or another buffer-protocol object of matching
dtype/layout) for those parameters, or the call fails at the boundary with a
buffer-type error. Typed memoryview params give Cython the same compile-time
type info as the boxed ``cnp.ndarray[...]`` buffer syntax WITHOUT needing
``cimport numpy`` / numpy's C headers -- so the extension keeps depending on
only Cython + a C compiler. ``group_alive_list`` stays a plain ``list``
(typed as such, for fast ``len()``/indexing) because it is ragged -- each
scale's alive array has a different ``(Rk, Ck)`` shape, so it can't be one
memoryview; its elements are still converted internally per-scale.

This module is self-contained -- it does NOT import ``geom.py`` (no shared
types, no cycle): ``plan_multires_tokens`` returns the 4 arrays as a plain
tuple and the wrapper (``qwen35_multires``) wraps them in ``MultiResPlan``.
The wrapper chooses this twin vs the pure-Python ``geom.py`` **explicitly**
(its ``cython`` flag); there is no silent fallback. Build in place with
``python setup.py build_ext --inplace`` (see ``c/setup.py``); the ``.so`` is
gitignored + ABI-specific, and the wrapper auto-builds it on demand.

Behaviour must stay bit-identical to the pure-Python reference -- guarded by
``tests/eval/models/multires/test_geom.py`` (equivalence) and
``tests/eval/models/multires/test_geom_bench.py`` (speedup floor).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch

def plan_multires_tokens(
    scale_grids: npt.NDArray[np.int64],  # (S, 2)  per-scale (Rk, Ck), coarse→fine
    group_alive_list: list[npt.NDArray[np.bool_]],  # S × (L, Rk, Ck) bool, ragged
    finest_list: npt.NDArray[np.int64],  # (S, 2)  per-scale (fR, fC)
    gh: int,
    gw: int,
) -> tuple[
    npt.NDArray[np.int64],  # order       (N, 2)  [scale_idx, row_in_scale]
    npt.NDArray[np.int64],  # cube_counts (L,)    kept tokens per cube
    npt.NDArray[np.int64],  # hw          (N, 2)  coverage-center [h, w] per token
    npt.NDArray[np.int64],  # scale_ids   (N,)    scale index per token
]:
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
    ...

def rebuild_input_ids(
    base_ids_row: npt.NDArray[np.int64],  # (S,)  original input-id row
    video_token_id: int,
    cube_counts: npt.NDArray[np.int64],  # (L,)  kept tokens per cube
    base_run_lens: npt.NDArray[
        np.int64
    ],  # (L,)  original video-pad run length per cube
) -> npt.NDArray[np.int64]:  # (S',) rebuilt input-id row
    """Replace each per-cube ``<|video_pad|>`` run with ``cube_counts[ci]``.

    ``base_ids_row`` is the standard processor's 1-D ``input_ids`` ``(S_base,)``
    (one maximal video-pad run per cube, in cube order); ``cube_counts`` is the
    ``(L,)`` plan output. Everything else (timestamps,
    ``<|vision_start|>``/``<|vision_end|>``, text) is preserved verbatim.
    Returns the rebuilt 1-D ids as an ``(S',)`` int array.

    ``base_run_lens`` is the ``(L,)`` per-cube ORIGINAL (pre-prune) video-pad
    run length in ``base_ids_row``. In this codebase every cube's run is
    ``gh * gw`` (decode resolution is fixed for the whole video, so spatial
    dims never vary across cubes) -- but this function stays general and
    takes it per-cube rather than hard-coding that, since the fuzz/unit
    tests exercise genuinely non-uniform runs. Callers with a uniform run
    just pass ``np.full(L, gh * gw)``. Known a priori either way, so each
    run's end is a direct jump instead of an element-by-element scan for the
    sentinel token (mirrors the Cython twin's optimization, ``c/geom.pyx``).
    A ``base_run_lens[ci]`` that doesn't match the actual layout fails loudly
    via the assert below rather than silently desyncing ``ci``/``cube_counts``.
    """
    ...

def build_position_ids(
    new_ids_row: npt.NDArray[np.int64],  # (S',)  rebuilt input-id row
    video_token_id: int,
    hw: npt.NDArray[np.int64],  # (N, 2) coverage-center [h, w] per token
    cube_counts: npt.NDArray[np.int64],  # (L,)   kept tokens per cube
    cube_advance: npt.NDArray[np.int64],  # (L,)   position advance per cube
    *,
    base_ids_row: npt.NDArray[np.int64] | None = None,  # (S_base,) original ids
    base_run_lens: npt.NDArray[np.int64] | None = None,  # (L,) original run lens
) -> torch.Tensor:  # (3, 1, S') long — [t/h/w] MRoPE position ids
    """MRoPE ``(3, 1, S')`` for the rebuilt sequence (coverage-center).

    Mirrors ``Qwen3_5Model.get_rope_index``: text tokens get a scalar
    position shared across (t, h, w) and advance ``cur`` by 1; each cube's
    video run gets ``t = cur``, ``h = cur + h_center``, ``w = cur + w_center``
    per token, then ``cur += cube_advance[ci]`` (``max(gh, gw)``) so the
    next text token sits strictly past the block.

    Args:
        new_ids_row (npt.NDArray[np.int64]): Rebuilt one-dimensional input IDs
            with shape ``(S',)`` from ``rebuild_input_ids``.
        video_token_id (int): ID marking every visual placeholder.
        hw (npt.NDArray[np.int64]): ``(N, 2)`` coverage-center coordinates for
            all kept tokens, cube-grouped
            (the ``MultiResPlan.hw`` output -- flat, consumed with ``cube_counts``
            instead of the old per-cube ``cube_hw`` list-of-lists).
        cube_counts (npt.NDArray[np.int64]): ``(L,)`` kept tokens per cube.
        cube_advance (npt.NDArray[np.int64]): ``(L,)`` position advance per
            cube, normally ``max(gh, gw)``.
        base_ids_row (npt.NDArray[np.int64] | None): Original pre-prune IDs
            with shape ``(S_base,)``. Supply with ``base_run_lens`` to retain
            boundaries of empty rebuilt runs.
        base_run_lens (npt.NDArray[np.int64] | None): ``(L,)`` original visual
            run lengths. Supply with ``base_ids_row``.

    Returns:
        torch.Tensor: CPU long tensor shaped ``(3, 1, S')``.

    Raises:
        ValueError: If exactly one boundary array is supplied.
        AssertionError: If the arrays describe inconsistent sequence layouts.
    """
    ...
