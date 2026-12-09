# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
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
import numpy as np
import torch


cdef inline long _cc_axis(long idx, long scale, long finest) nogil:
    """Coverage-center on one axis: ``floor((idx+0.5)*finest/scale)`` clamped to
    ``finest-1``. C truncation of a positive double == floor, matching the
    reference ``int(math.floor(...))``."""
    cdef long v = <long>((<double>idx + 0.5) * finest / scale)
    if v > finest - 1:
        v = finest - 1
    return v


def plan_multires_tokens(long[:, ::1] scale_grids, list group_alive_list,
                         long[:, ::1] finest_list, long gh, long gw) -> tuple:
    """See ``geom.plan_multires_tokens``. Returns the 4 int arrays as a
    tuple ``(order (N,2), cube_counts (L,), hw (N,2), scale_ids (N,))``;
    ``geom.py`` wraps them in ``MultiResPlan``.

    ``scale_grids``/``finest_list`` are ``(S, 2)`` C-contiguous int64
    memoryviews (per-scale ``(Rk, Ck)`` / ``(fR, fC)``, coarse->fine);
    ``group_alive_list`` is a Python list of ``S`` per-scale bool arrays
    ``(L, Rk, Ck)`` (ragged, so it stays a generic list -- each element is
    still converted to a typed buffer inside the loop below).

    Two passes over the (ragged) per-scale alive arrays: pass A counts the
    in-bounds kept tokens per cube (-> cube_counts, N, and an exclusive prefix
    sum for the per-cube output offsets); pass B fills the outputs at
    ``offset[t] + fill[t]`` so tokens land grouped by cube, coarse->fine within
    a cube, argwhere-order within a scale -- identical to the reference's
    ``cubes[t]`` bucketing. ``row_in_scale`` counts EVERY alive cell (the
    argwhere index into that scale's merged rows), incremented even for tokens
    the gh/gw crop drops.
    """
    cdef Py_ssize_t S = len(group_alive_list)
    cdef Py_ssize_t L = np.asarray(group_alive_list[0]).shape[0]

    cc_np = np.zeros(L, dtype=np.int64)
    cdef long[:] cube_counts = cc_np

    cdef Py_ssize_t s, t, R, C, Rk, Ck, N = 0
    cdef long scale_r, scale_c, finest_r, finest_c, h, w
    cdef unsigned char[:, :, ::1] alive

    # PASS A: count in-bounds kept tokens per cube + total N.
    for s in range(S):
        alive = np.ascontiguousarray(group_alive_list[s], dtype=np.uint8)
        scale_r = scale_grids[s, 0]; scale_c = scale_grids[s, 1]
        finest_r = finest_list[s, 0]; finest_c = finest_list[s, 1]
        Rk = alive.shape[1]; Ck = alive.shape[2]
        with nogil:
            for t in range(alive.shape[0]):
                for R in range(Rk):
                    for C in range(Ck):
                        if alive[t, R, C] != 0:
                            h = _cc_axis(R, scale_r, finest_r)
                            w = _cc_axis(C, scale_c, finest_c)
                            if h < gh and w < gw:
                                cube_counts[t] += 1
                                N += 1

    # Exclusive prefix sum -> per-cube output offset.
    off_np = np.empty(L, dtype=np.int64)
    cdef long[:] off = off_np
    cdef long acc = 0
    for t in range(L):
        off[t] = acc
        acc += cube_counts[t]

    order_np = np.empty((N, 2), dtype=np.int64)
    hw_np = np.empty((N, 2), dtype=np.int64)
    sid_np = np.empty(N, dtype=np.int64)
    cdef long[:, ::1] order = order_np
    cdef long[:, ::1] hw_v = hw_np
    cdef long[:] sid = sid_np
    fill_np = np.zeros(L, dtype=np.int64)
    cdef long[:] fill = fill_np
    cdef Py_ssize_t row_in_scale, pos

    # PASS B: fill outputs in per-cube bucket order (stable within a cube).
    for s in range(S):
        alive = np.ascontiguousarray(group_alive_list[s], dtype=np.uint8)
        scale_r = scale_grids[s, 0]; scale_c = scale_grids[s, 1]
        finest_r = finest_list[s, 0]; finest_c = finest_list[s, 1]
        Rk = alive.shape[1]; Ck = alive.shape[2]
        row_in_scale = 0
        with nogil:
            for t in range(alive.shape[0]):
                for R in range(Rk):
                    for C in range(Ck):
                        if alive[t, R, C] != 0:
                            h = _cc_axis(R, scale_r, finest_r)
                            w = _cc_axis(C, scale_c, finest_c)
                            if h < gh and w < gw:
                                pos = off[t] + fill[t]
                                order[pos, 0] = s
                                order[pos, 1] = row_in_scale
                                hw_v[pos, 0] = h
                                hw_v[pos, 1] = w
                                sid[pos] = s
                                fill[t] += 1
                            row_in_scale += 1

    return order_np, cc_np, hw_np, sid_np


def rebuild_input_ids(long[::1] base_ids_row, long video_token_id,
                      long[::1] cube_counts, long[::1] base_run_lens):
    """See ``geom.rebuild_input_ids``. Returns the rebuilt ``(S',)`` int
    array. Two passes (count output length, then fill) so the buffer is sized
    exactly.

    ``base_run_lens`` is the ``(L,)`` per-cube ORIGINAL (pre-prune) video-pad
    run length in ``base_ids_row``. In this codebase every cube's run is
    ``gh * gw`` (decode resolution is fixed for the whole video, so spatial
    dims never vary across cubes) -- but this function stays general and
    takes it per-cube rather than hard-coding that, since the fuzz/unit
    tests exercise genuinely non-uniform runs. Callers with a uniform run
    just pass ``np.full(L, gh * gw)``. Known a priori either way, so each
    run's end is a direct jump instead of an element-by-element scan for the
    sentinel token -- collapses the per-cube cost from O(run length) to O(1),
    which matters at the ~1M-token cells this sweep hits.

    PASS 1 validates the jump (a ``bint`` flag set inside ``nogil`` and
    raised after -- ``nogil`` blocks can't touch the Python C-API, so the
    ``raise`` itself must happen outside): the jump must land exactly on the
    end of the video-pad run (last skipped token is the sentinel, the next
    token isn't), or ``base_run_lens[ci]`` doesn't match the actual layout --
    fail loudly rather than silently desync ``ci``/``cube_counts``. PASS 2
    trusts PASS 1's validation and just jumps.
    """
    cdef Py_ssize_t n_base = base_ids_row.shape[0]
    cdef Py_ssize_t n_cubes = cube_counts.shape[0]
    cdef Py_ssize_t i = 0, ci = 0, out_len = 0, j, kk, oi
    cdef long cnt, run_len
    cdef bint bad = False

    # PASS 1: output length + video-run count (+ validate the jump).
    with nogil:
        while i < n_base:
            if base_ids_row[i] == video_token_id:
                run_len = base_run_lens[ci] if ci < n_cubes else -1
                j = i + run_len
                if (ci >= n_cubes or j > n_base
                        or base_ids_row[j - 1] != video_token_id
                        or (j < n_base and base_ids_row[j] == video_token_id)):
                    bad = True
                    break
                out_len += cube_counts[ci]
                ci += 1
                i = j
            else:
                out_len += 1
                i += 1
    if bad:
        raise AssertionError(
            f"cube {ci}: base_run_lens[{ci}] doesn't match the actual "
            f"video-pad run at base_ids_row[{i}:] -- fixed-run-length "
            "assumption violated, or more video runs than cubes planned"
        )
    if ci != n_cubes:
        raise AssertionError(
            f"found {ci} video runs but {n_cubes} cubes planned"
        )

    out_np = np.empty(out_len, dtype=np.int64)
    cdef long[:] out = out_np
    i = 0; ci = 0; oi = 0
    with nogil:
        while i < n_base:
            if base_ids_row[i] == video_token_id:
                cnt = cube_counts[ci]
                for kk in range(cnt):
                    out[oi] = video_token_id
                    oi += 1
                i += base_run_lens[ci]  # jump -- already validated in PASS 1
                ci += 1
            else:
                out[oi] = base_ids_row[i]
                oi += 1
                i += 1
    return out_np


def build_position_ids(long[::1] new_ids_row, long video_token_id,
                       long[:, ::1] hw, long[::1] cube_counts,
                       long[::1] cube_advance, *, base_ids_row=None,
                       base_run_lens=None):
    """See ``geom.build_position_ids``; preserve removed cube boundaries.

    ``base_ids_row`` and ``base_run_lens`` identify every original visual run,
    including one whose retained count is zero and therefore has no marker in
    ``new_ids_row``. Both optional arguments must be supplied together for
    boundary-aware packing. Omitting both retains the pure-Python reference's
    compatibility behavior for all-nonempty cubes and the verifier's
    intentional all-empty/video-free scalar ramp.
    """
    cdef Py_ssize_t L_seq = new_ids_row.shape[0]
    cdef Py_ssize_t n_cubes = cube_counts.shape[0]
    cdef Py_ssize_t i = 0, ci = 0, k = 0, kk, oi = 0
    cdef Py_ssize_t n_base = 0, run_end = 0
    cdef long cur = 0, n = 0, sum_counts = 0
    cdef bint all_empty = True, all_nonempty = True, bad = False
    cdef object base_np = None, run_lens_np = None
    cdef long[::1] base
    cdef long[::1] run_lens

    if cube_advance.shape[0] != n_cubes:
        raise AssertionError(
            "cube_counts and cube_advance must be parallel 1-D arrays"
        )
    for ci in range(n_cubes):
        n = cube_counts[ci]
        if n < 0:
            raise AssertionError("cube_counts must be nonnegative")
        sum_counts += n
        if n != 0:
            all_empty = False
        if n <= 0:
            all_nonempty = False
    if sum_counts != hw.shape[0]:
        raise AssertionError(
            "sum(cube_counts) must equal the number of coverage-center rows"
        )
    if (base_ids_row is None) != (base_run_lens is None):
        raise ValueError(
            "base_ids_row and base_run_lens must be supplied together"
        )

    pos_np = np.zeros((3, L_seq), dtype=np.int64)
    cdef long[:, ::1] pos = pos_np
    ci = 0
    if base_ids_row is None:
        if not all_nonempty and not all_empty:
            raise AssertionError(
                "zero-count cubes require base_ids_row and base_run_lens so "
                "their removed video-run boundaries remain observable"
            )
        if all_empty:
            with nogil:
                for i in range(L_seq):
                    if new_ids_row[i] == video_token_id:
                        bad = True
                        break
                    pos[0, i] = i
                    pos[1, i] = i
                    pos[2, i] = i
            if bad:
                raise AssertionError(
                    "all-empty cube_counts must produce a video-free rebuilt row"
                )
            return torch.from_numpy(pos_np).view(3, 1, L_seq)

        i = 0
        with nogil:
            while i < L_seq:
                if new_ids_row[i] == video_token_id:
                    if ci >= n_cubes:
                        bad = True
                        break
                    n = cube_counts[ci]
                    for kk in range(n):
                        pos[0, i + kk] = cur
                        pos[1, i + kk] = cur + hw[k + kk, 0]
                        pos[2, i + kk] = cur + hw[k + kk, 1]
                    cur += cube_advance[ci]
                    i += n
                    k += n
                    ci += 1
                else:
                    pos[0, i] = cur
                    pos[1, i] = cur
                    pos[2, i] = cur
                    cur += 1
                    i += 1
        if bad or ci != n_cubes:
            raise AssertionError(
                f"found {ci} rebuilt video runs but {n_cubes} cubes planned"
            )
        return torch.from_numpy(pos_np).view(3, 1, L_seq)

    base_np = np.ascontiguousarray(base_ids_row, dtype=np.int64)
    run_lens_np = np.ascontiguousarray(base_run_lens, dtype=np.int64)
    if base_np.ndim != 1:
        raise AssertionError("base_ids_row must be one-dimensional")
    if run_lens_np.ndim != 1 or run_lens_np.shape[0] != n_cubes:
        raise AssertionError(
            "base_run_lens and cube_counts must be parallel 1-D arrays"
        )
    base = base_np
    run_lens = run_lens_np
    n_base = base.shape[0]

    # Validate the original/rebuilt alignment before entering the fill pass.
    # Bounds checks are disabled for speed, so every index bound is explicit.
    i = 0; ci = 0; oi = 0
    with nogil:
        while i < n_base:
            if base[i] == video_token_id:
                if ci >= n_cubes or run_lens[ci] <= 0:
                    bad = True
                    break
                run_end = i + run_lens[ci]
                if (run_end > n_base
                        or base[run_end - 1] != video_token_id
                        or (run_end < n_base and base[run_end] == video_token_id)):
                    bad = True
                    break
                n = cube_counts[ci]
                if oi + n > L_seq:
                    bad = True
                    break
                for kk in range(n):
                    if new_ids_row[oi + kk] != video_token_id:
                        bad = True
                        break
                if bad:
                    break
                i = run_end
                oi += n
                ci += 1
            else:
                if oi >= L_seq or new_ids_row[oi] != base[i]:
                    bad = True
                    break
                i += 1
                oi += 1
    if bad:
        raise AssertionError(
            "base_ids_row/base_run_lens and rebuilt input IDs are inconsistent"
        )
    if ci != n_cubes:
        raise AssertionError(
            f"found {ci} original video runs but {n_cubes} cubes planned"
        )
    if oi != L_seq:
        raise AssertionError(
            f"boundary-aware position builder produced {oi} slots for "
            f"{L_seq} rebuilt IDs"
        )

    # Fill positions while traversing original boundaries. Even n == 0 still
    # advances ``cur``, preserving the temporal gap before later text/tokens.
    i = 0; ci = 0; oi = 0; k = 0; cur = 0
    with nogil:
        while i < n_base:
            if base[i] == video_token_id:
                n = cube_counts[ci]
                for kk in range(n):
                    pos[0, oi + kk] = cur
                    pos[1, oi + kk] = cur + hw[k + kk, 0]
                    pos[2, oi + kk] = cur + hw[k + kk, 1]
                cur += cube_advance[ci]
                i += run_lens[ci]
                oi += n
                k += n
                ci += 1
            else:
                pos[0, oi] = cur
                pos[1, oi] = cur
                pos[2, oi] = cur
                cur += 1
                i += 1
                oi += 1
    return torch.from_numpy(pos_np).view(3, 1, L_seq)
