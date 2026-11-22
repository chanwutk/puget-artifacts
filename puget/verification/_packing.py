"""Plan two-resolution tokens and construct the matching Qwen position IDs."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch

class MultiResPlan(NamedTuple):
    """Output of ``plan_multires_tokens`` -- token gather order + positions."""

    order: "np.ndarray"  # (N, 2) int; per token (scale_idx, row_in_scale) -- gather order == final token order
    cube_counts: "np.ndarray"  # (L,) int; kept tokens per cube
    hw: "np.ndarray"  # (N, 2) int; coverage-center (h, w) per token, grouped by cube
    scale_ids: "np.ndarray"  # (N,) int; scale index per token


def coverage_center(
    R: "int",
    C: "int",
    scale_r: "int",
    scale_c: "int",
    finest_r: "int",
    finest_c: "int",
) -> "tuple[int, int]":
    """Finest-grid cell containing the center of a scale cell ``(R, C)``."""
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
    """Order kept tokens coarse->fine per cube + compute their positions."""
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
    """Reshape any per-token int row to the re-expanded (multi-scale) layout."""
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
    """Replace each per-cube ``<|video_pad|>`` run with ``cube_counts[ci]``."""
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
    """MRoPE ``(3, 1, S')`` for the rebuilt sequence (coverage-center)."""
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


def gather_merged_by_order(
    merged_list: list[torch.Tensor],  # per-scale (n_groups_s, llm_hidden)
    order: np.ndarray,  # (N, 2) int; columns (scale_idx, row_in_scale)
    llm_hidden: int,
) -> torch.Tensor:  # (N, llm_hidden)
    """Gather per-scale merged token embeddings into final packed order."""
    device: torch.device = merged_list[0].device
    dtype: torch.dtype = merged_list[0].dtype
    order_t: torch.Tensor = torch.from_numpy(  # (N, 2)
        np.ascontiguousarray(order, dtype=np.int64)
    ).to(device)
    n: int = order_t.shape[0]
    gathered: torch.Tensor = torch.empty(  # (N, llm_hidden)
        (n, llm_hidden), device=device, dtype=dtype
    )
    for s, merged_s in enumerate(merged_list):
        mask: torch.Tensor = order_t[:, 0] == s  # (N,) bool
        if mask.any():
            gathered[mask] = merged_s[order_t[mask, 1]]
    return gathered
