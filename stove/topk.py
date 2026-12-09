# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Frame-global top-K keep selection (dependency-free).

Relocated 2026-07-08 out of ``methods/siglip2_tile.py`` so the hard
top-K primitive can be reused by the M2.1 differentiable-top-K estimators
(``legacy/exprs/M2.1_diff_topk/selection.py``) *without* dragging in the M18Scorer
/ transformers import chain that ``siglip2_tile`` pulls at module load.
``siglip2_tile`` re-imports it under its old private name
(``_frame_global_topk``) so every existing caller (that module + the
multi-res backend) is unchanged.

This is pure ``torch`` + ``math`` -- no model, no CUDA requirement -- so it
is importable and unit-testable on the login node / a CPU box.
"""

from __future__ import annotations

import math

import torch


def budget_from_ratio(total: int, keep_ratio: float) -> int:
    """The exact K that :func:`frame_global_topk` keeps for ``keep_ratio``.

    Exported so a caller that needs to SPLIT that budget (M1.4.6's coarse/fine
    allocation) derives it from the same expression the selector uses, instead
    of re-deriving it and hoping the two agree. They do not agree if you get it
    even slightly wrong: float multiplication is not associative, so
    ``ceil(0.1 * L * gh * gw)`` (left-to-right) and ``ceil(0.1 * (L*gh*gw))``
    differ by one on 27 of the M1.4.6 sweep's cells -- e.g. ``0.1 * 64 * 960``
    evaluates to ``6144.000000000001`` and ceils to 6145, while
    ``0.1 * 61440`` is exactly ``6144.0``. One token is enough to break a
    token-matched comparison, so there is exactly one implementation.

    Args:
        total (int): Number of candidate elements (``numel``).
        keep_ratio (float): Fraction to keep.

    Returns:
        int: The kept count, clamped into ``[1, total]``.
    """
    return max(1, min(int(math.ceil(keep_ratio * total)), total))


def _resolve_k(total: int, keep_ratio: float | None, k: int | None) -> int:
    """Resolve a budget expressed as either a ratio or an absolute count.

    Exactly one of the two must be given. The two paths deliberately differ on
    out-of-range handling: the RATIO path clamps into ``[1, total]`` (its
    historical, documented behaviour -- a caller passing 0.0 still gets one
    token), while the ABSOLUTE path RAISES. An absolute ``k`` is only ever
    supplied by budget arithmetic (e.g. M1.4.6's ``fine_k = total_k -
    coarse_k``), so a non-positive or oversized value is a bug in that
    arithmetic; silently clamping it to 1 would turn a broken token budget into
    a plausible-looking run.

    Args:
        total (int): Number of candidate elements (``numel``).
        keep_ratio (float | None): Fraction to keep, or None.
        k (int | None): Absolute count to keep, or None.

    Returns:
        int: The resolved K, in ``[1, total]``.

    Raises:
        ValueError: If both or neither budget is given, or if an absolute ``k``
            falls outside ``[1, total]``.
    """
    if (keep_ratio is None) == (k is None):
        raise ValueError(
            "pass exactly one of keep_ratio= or k= "
            f"(got keep_ratio={keep_ratio!r}, k={k!r})"
        )
    if k is not None:
        if k < 1 or k > total:
            raise ValueError(f"absolute k={k} out of range [1, {total}]")
        return int(k)
    assert keep_ratio is not None  # narrowed by the xor check above
    return budget_from_ratio(total, keep_ratio)


def frame_global_topk(
    leader_logits: "torch.Tensor",  # (L, gh, gw) or any shape
    keep_ratio: "float | None" = None,
    *,
    k: "int | None" = None,
) -> "torch.Tensor":
    """Frame-global top-K across ALL leaders' merged-group logits.

    "Frame-global" = a single top-K over the whole flattened video (all
    leaders x all groups), NOT per-tile / per-frame -- so an
    information-dense frame can claim more of the budget than a uniformly
    low-score one.

    Args:
        leader_logits: ``(L, gh, gw)`` logits for the whole video, where
            ``L = grid_t`` (one leader per cube). Any shape works; the
            keep mask is returned with the same shape.
        keep_ratio: fraction of merged-groups to keep (e.g. 0.20 keeps
            20% of the total). Mutually exclusive with ``k``.
        k: keyword-only ABSOLUTE number of merged-groups to keep. Use this
            when the budget was computed exactly by the caller -- re-expressing
            it as ``k / numel`` and letting the ratio path ``ceil`` it back can
            land one token off, which is enough to break a token-matched
            comparison (M1.4.6's coarse/fine split). Mutually exclusive with
            ``keep_ratio``.

    Returns:
        A bool keep tensor shaped like ``leader_logits`` with exactly
        ``ceil(keep_ratio * numel)`` (ratio path, clamped to ``[1, numel]``)
        or exactly ``k`` (absolute path) True entries.

    Raises:
        ValueError: If both or neither budget is given, or ``k`` is out of range.
    """
    flat: "torch.Tensor" = leader_logits.reshape(-1)
    total: "int" = flat.numel()
    n_keep: "int" = _resolve_k(total, keep_ratio, k)
    # Top-K indices (largest logits). torch.topk is stable on CUDA for
    # tie-breaking via index order -- fine for our purposes.
    _, top_idx = torch.topk(flat, n_keep, sorted=False)
    keep_flat: "torch.Tensor" = torch.zeros(total, dtype=torch.bool, device=flat.device)
    keep_flat[top_idx] = True
    return keep_flat.view_as(leader_logits)


def stable_frame_global_topk(
    leader_logits: torch.Tensor,
    keep_ratio: float | None = None,
    *,
    k: int | None = None,
) -> torch.Tensor:
    """Select frame-global top-K with row-major tie breaking.

    This is the M4.1 fixed-control contract. Unlike the historical
    :func:`frame_global_topk`, it does not rely on ``torch.topk``'s unspecified
    tie ordering: equal BF16 logits keep the lowest flattened indices first.

    Args:
        leader_logits (torch.Tensor): Logits of arbitrary shape.
        keep_ratio (float | None): Fraction retained, mutually exclusive with
            ``k``.
        k (int | None): Absolute retained count, mutually exclusive with
            ``keep_ratio``.

    Returns:
        torch.Tensor: Boolean mask with the input shape and exact budget.

    Raises:
        ValueError: If the budget arguments are inconsistent or out of range.
    """
    flat: torch.Tensor = leader_logits.reshape(-1)
    n_keep: int = _resolve_k(int(flat.numel()), keep_ratio, k)
    order: torch.Tensor = torch.argsort(flat, descending=True, stable=True)
    keep_flat: torch.Tensor = torch.zeros_like(flat, dtype=torch.bool)
    keep_flat[order[:n_keep]] = True
    return keep_flat.view_as(leader_logits)


def stable_grouped_topk(
    leader_logits: torch.Tensor,
    keep_ratio: float,
    window: int = 0,
) -> torch.Tensor:
    """Apply stable row-major top-K globally or per temporal window.

    Args:
        leader_logits (torch.Tensor): Cube logits shaped ``(L, gh, gw)``.
        keep_ratio (float): Fraction retained independently per window.
        window (int): Cubes per window; non-positive or at least ``L`` selects
            once over the complete flattened video.

    Returns:
        torch.Tensor: Boolean keep mask shaped like ``leader_logits``.
    """
    cube_count: int = int(leader_logits.shape[0])
    if window <= 0 or window >= cube_count:
        return stable_frame_global_topk(leader_logits, keep_ratio)
    keep: torch.Tensor = torch.zeros_like(leader_logits, dtype=torch.bool)
    for start in range(0, cube_count, window):
        stop: int = min(start + window, cube_count)
        keep[start:stop] = stable_frame_global_topk(
            leader_logits[start:stop], keep_ratio
        )
    return keep


def _apportion(k: int, sizes: "list[int]") -> "list[int]":
    """Split an absolute budget ``k`` across windows in proportion to ``sizes``.

    Largest-remainder (Hamilton) apportionment, so the parts sum to EXACTLY
    ``k`` instead of drifting by up to one per window. Ties in the remainder
    break by window index, making the split deterministic.

    Note this is strictly tighter than the ratio path's per-window ``ceil``,
    which over-allocates (each window rounds up independently, so the windows
    sum to more than ``ceil(ratio * total)``). That asymmetry is intended: the
    ratio path's behaviour is frozen for back-compat, the absolute path is new
    and exact.

    Args:
        k (int): Total budget to distribute.
        sizes (list[int]): Per-window candidate counts; all positive.

    Returns:
        list[int]: Per-window budgets, each in ``[1, sizes[i]]``, summing to
        ``k`` unless a clamp fires (only possible when ``k`` is smaller than the
        window count or a window is tiny).
    """
    total: int = sum(sizes)
    # Integer floor share, then hand out the leftover to the largest remainders.
    base: "list[int]" = [k * s // total for s in sizes]
    remainders: "list[int]" = [(k * s) % total for s in sizes]
    leftover: int = k - sum(base)
    order: "list[int]" = sorted(range(len(sizes)), key=lambda i: (-remainders[i], i))
    for i in order[:leftover]:
        base[i] += 1
    return [max(1, min(b, sizes[i])) for i, b in enumerate(base)]


def grouped_topk(
    leader_logits: torch.Tensor,  # (L, gh, gw); L = num cubes (dim 0)
    keep_ratio: float | None = None,
    window: int = 0,
    *,
    k: int | None = None,
) -> torch.Tensor:
    """Per-window (temporal) top-K keep over the cube axis (dim 0).

    Partitions the ``L`` cubes into contiguous windows of ``window`` cubes and
    runs an independent :func:`frame_global_topk` within each, so every window
    keeps its own ``ceil(keep_ratio * window * gh * gw)`` fine groups (a shorter
    tail window, when ``L`` is not a multiple of ``window``, scales
    proportionally to its own cube count). This forces the fine-token budget to
    spread across the temporal axis instead of pooling globally -- the M1.4.0
    per-16-cube ablation. A cube = 1 frame pair (Qwen ``temporal_patch_size=2``),
    so ``window=16`` is a 32-frame budget window.

    ``window <= 0`` (or ``window >= L``) degenerates to a single whole-video
    top-K -- byte-identical to :func:`frame_global_topk`, the current/default
    behavior -- so callers that don't set ``window`` are unaffected.

    Args:
        leader_logits: ``(L, gh, gw)`` logits for the whole video, ``L = grid_t``
            (one leader per cube); the cube axis is dim 0.
        keep_ratio: fraction of merged-groups to keep within each window.
            Mutually exclusive with ``k``.
        window: number of contiguous cubes per budget window. ``<= 0`` (or
            ``>= L``) means a single whole-video window.
        k: keyword-only ABSOLUTE WHOLE-VIDEO budget, apportioned across the
            windows by :func:`_apportion` so the parts sum to exactly ``k``.
            (Whole-video, not per-window, to mirror ``keep_ratio``'s
            scale-free meaning and to match how the caller computes the
            budget.) Mutually exclusive with ``keep_ratio``.

    Returns:
        A bool keep tensor shaped like ``leader_logits``.

    Raises:
        ValueError: If both or neither budget is given, or ``k`` is out of range.
    """
    n_cubes: int = leader_logits.shape[0]
    # Validate the budget xor HERE, not only inside frame_global_topk: the
    # windowed branch below never reaches that check on the absolute path, so
    # without this an (illegal) keep_ratio= + k= call would silently honour k.
    if (keep_ratio is None) == (k is None):
        raise ValueError(
            "pass exactly one of keep_ratio= or k= "
            f"(got keep_ratio={keep_ratio!r}, k={k!r})"
        )
    # Whole-video window: defer to the shared primitive (identical result).
    if window <= 0 or window >= n_cubes:
        return frame_global_topk(leader_logits, keep_ratio, k=k)
    keep: torch.Tensor = torch.zeros_like(  # (L, gh, gw) bool
        leader_logits, dtype=torch.bool
    )
    bounds: "list[tuple[int, int]]" = [
        (s, min(s + window, n_cubes)) for s in range(0, n_cubes, window)
    ]
    if k is not None:
        # Validate against the whole video first (so an oversized k raises here
        # rather than inside one window with a confusing per-window bound), then
        # apportion.
        _resolve_k(int(leader_logits.numel()), None, k)
        per_cube: int = int(leader_logits[0].numel())
        window_ks: "list[int]" = _apportion(k, [(e - s) * per_cube for s, e in bounds])
        for (start, end), wk in zip(bounds, window_ks):
            keep[start:end] = frame_global_topk(leader_logits[start:end], k=wk)
        return keep
    # Each contiguous [start:end) cube window gets its own frame-global top-K, so
    # its budget = ceil(keep_ratio * (end-start) * gh * gw). Slicing dim 0 keeps
    # the (n, gh, gw) shape frame_global_topk expects.
    for start, end in bounds:
        keep[start:end] = frame_global_topk(leader_logits[start:end], keep_ratio)
    return keep


def frame_global_threshold(
    scores: "torch.Tensor",  # (L, gh, gw) or any shape
    keep_ratio: "float",
) -> "torch.Tensor":
    """The scalar K-th-largest value that :func:`frame_global_topk` cuts at.

    Returned as a 0-dim tensor (detach at the call site if it must not
    carry gradient). ``score >= threshold`` reproduces the same keep set
    as :func:`frame_global_topk` up to ties. Used by the M2.1 sigmoid
    soft-gate estimator (C) to center its relaxation on the exact keep
    boundary the hard top-K uses at inference.
    """
    flat: "torch.Tensor" = scores.reshape(-1)
    total: "int" = flat.numel()
    k: "int" = int(math.ceil(keep_ratio * total))
    k = max(1, min(k, total))
    topk_vals: "torch.Tensor" = torch.topk(flat, k, sorted=True).values  # (k,)
    return topk_vals[-1]  # 0-dim: the K-th largest (the cut value)
