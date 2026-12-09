# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared same-position temporal-window gather for cross-cube attention.

Both the v15 (C2 redundancy) and v16 (temporal-context) pruners cross-attend each
patch to its history at the **same spatial position** across temporal cubes. This
module provides the windowed gather they share: given cube features ``(C, M, D)``
(``C`` cubes, ``M`` independent (tile, group-position) sequences, ``D`` width), it
returns each cube's sliding-window neighbours ``[c - w_past, c + w_future] \\ {c}``
(self **excluded**) as a ``(C, M, W, D)`` key/value tensor plus a ``(C, W)``
validity mask marking in-range offsets (``W = w_past + w_future``).

This is the **ungated** twin of
:meth:`stove.qformer._temporal_redundancy.TemporalRedundancyAttn._gather_window`
(v14): v14 additionally gathers a per-key keep-probability to gate the history;
v15/v16 do not gate (C2 resolves the cascade via its ``K`` inner iterations, v16 is
plain enrichment), so this returns only ``keys`` and ``valid``. Extracted as one
shared function so the two new pruners don't each re-derive the pad/slice/stack
indexing.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, cast

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

# Positions processed per chunk by :func:`run_chunked_over_positions`. The window
# gather materializes ``(C, M, W, D)`` -- a W-fold blow-up of the cube tensor --
# and at native resolution that is ~0.9 GiB per materialization, which OOMs an
# H200 once a training stage unfreezes the Q-Former. 256 keeps a chunk's gather
# in the low hundreds of MiB while staying large enough not to launch-bound.
DEFAULT_POSITION_CHUNK: int = 256


def run_chunked_over_positions(
    body: Callable[..., torch.Tensor],
    *sliced: torch.Tensor,
    n_positions: int,
    chunk: int = DEFAULT_POSITION_CHUNK,
    checkpoint: bool = False,
    **static: Any,
) -> torch.Tensor:
    """Run ``body`` over slices of the position axis and concatenate the results.

    The position axis ``M`` carries no interaction: every operation in the
    cross-cube temporal modules is a linear over ``D``, an einsum that contracts
    only ``d``/``w``, a softmax over ``W``, or a mask broadcast over ``M``. So
    splitting ``M`` and concatenating is **exact**, not an approximation -- unlike
    splitting the cube axis ``C``, which would need a ``w_past`` halo.

    Chunking alone bounds only the TRANSIENT peak; autograd still retains every
    chunk's ``(C, m, W, D)`` intermediates. ``checkpoint=True`` additionally
    recomputes each chunk in backward, so only its input and output survive --
    both are needed to actually cut the memory.

    A single chunk (``n_positions <= chunk``) short-circuits to a direct call, so
    inference and small inputs keep the original code path at zero overhead.

    Args:
        body (Callable[..., torch.Tensor]): Computes one chunk. Receives the
            sliced tensors positionally followed by ``static`` as keywords, and
            returns a tensor whose dim 1 is the chunk's positions.
        *sliced (torch.Tensor): ``(C, M, ...)`` tensors sliced on dim 1.
        n_positions (int): Total positions ``M``.
        chunk (int): Positions per chunk; must be positive.
        checkpoint (bool): Gradient-checkpoint each chunk.
        **static (Any): Passed to every chunk unsliced (masks, flags). Bound
            onto ``body`` before checkpointing so they cannot collide with
            ``torch.utils.checkpoint``'s own keyword arguments.

    Returns:
        torch.Tensor: ``body``'s outputs concatenated on dim 1 -- identical to
        calling ``body`` once over all positions.

    Raises:
        ValueError: If ``chunk`` is not positive.
    """
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    bound: Callable[..., torch.Tensor] = partial(body, **static) if static else body
    if n_positions <= chunk:
        return bound(*sliced)
    parts: list[torch.Tensor] = []
    for start in range(0, n_positions, chunk):
        stop: int = min(start + chunk, n_positions)
        args: tuple[torch.Tensor, ...] = tuple(t[:, start:stop] for t in sliced)
        if checkpoint:
            # checkpoint() is typed as returning Any/None; the body always
            # returns a Tensor, so narrow it for the concat below.
            out: torch.Tensor = cast(
                torch.Tensor,
                torch.utils.checkpoint.checkpoint(bound, *args, use_reentrant=False),
            )
            parts.append(out)
        else:
            parts.append(bound(*args))
    return torch.cat(parts, dim=1)


def gather_temporal_window(
    x: torch.Tensor,  # (C, M, D)
    w_past: int,
    w_future: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather each cube's same-position window along the cube axis (self excluded).

    Pads the cube axis (dim 0) by ``w_past`` in front and ``w_future`` behind, then
    slices one shifted copy per window offset ``o != 0``. For query cube ``c`` and
    offset ``o`` the key is cube ``c + o`` (valid iff ``0 <= c + o < C``); padded
    ends are marked invalid so the caller can mask them before softmax.

    Callers must guard the degenerate cases (``w_past + w_future == 0`` or ``C == 1``
    → no neighbours) *before* calling this: with ``W == 0`` there are no offsets to
    stack and ``torch.stack([])`` would raise. The v15/v16 modules short-circuit to
    identity in those cases, so this function is only reached with ``W >= 1``.

    Args:
        x (torch.Tensor): Cube features shaped ``(C, M, D)``.
        w_past (int): Number of history cubes backward in the window.
        w_future (int): Number of cubes forward in the window (0 = causal).

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``keys`` ``(C, M, W, D)`` (the window
        cubes' features, also usable as values) and ``valid`` ``(C, W)`` (True where
        the window cube is in range ``[0, C)``). ``W = w_past + w_future``.
    """
    c: int = x.shape[0]
    w_total: int = w_past + w_future
    # F.pad's tuple runs last-dim-first: (0,0, 0,0, w_past,w_future) pads only dim 0.
    xpad: torch.Tensor = F.pad(x, (0, 0, 0, 0, w_past, w_future))  # (C+W, M, D)
    c_idx: torch.Tensor = torch.arange(c, device=x.device)  # (C,)
    key_slices: list[torch.Tensor] = []
    valid_cols: list[torch.Tensor] = []
    for w in range(w_total + 1):
        if w == w_past:
            continue  # window center == self; excluded
        o: int = w - w_past
        key_slices.append(xpad[w : w + c])  # (C, M, D): key cube c+o for query c
        valid_cols.append((c_idx + o >= 0) & (c_idx + o < c))  # (C,)
    keys: torch.Tensor = torch.stack(key_slices, dim=2)  # (C, M, W, D)
    valid: torch.Tensor = torch.stack(valid_cols, dim=1)  # (C, W)
    return keys, valid
