# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Temporal-context pre-layer for relevance-aware pruning (M2.2 v16).

The v16 pruner's temporal module: **one** same-position cross-cube attention that
*enriches* each patch with its temporal context, inserted **after the v13 merge and
before the Q-Former** so the whole relevance backbone scores on temporally-aware
features. Unlike v14/v15 (which use temporal attention for *redundancy* -- a
novelty-residual ``f - pred`` to down-score repeats), v16 uses the *same primitive
with the opposite sign* for *relevance*: it **adds** the attended context ``f +
gate*out_proj(ctx)``, so the score reflects motion / temporal salience that a
single-frame scorer cannot see. See
``legacy/exprs/M2.2_temporal_redundancy/REPORT.md`` (v16 section).

This is a standard windowed attention (query/key/value/output projections) over each
patch's same-position history ``[c - w_past, c + w_future] \\ {c}`` (self excluded);
the mixing is **query-agnostic** (it runs before any text conditioning -- the query
is applied downstream by the backbone on the enriched features). Because it enriches,
it uses a real ``v_proj`` (unlike C2's raw-value residual).

Warm-start / equivalence contract: ``gate`` is a **zero-init** LayerScale
``D``-vector, so ``f + gate*(...) == f`` at init -> the enrichment is identity -> v16
== v13 == v8 (spatial-only, the task's ``alpha=1`` baseline). The inner params
(q/k/v/out projections) are normal-init, so gradient reaches the gate on step 1 and
the module unlocks immediately (ReZero / LayerScale pattern; never zero-init BOTH the
gate and the inner module). M2.2 training turns the gate on.

Single-head attention over a small window; memory scales ``O(C * M * W * D)`` (the
gathered history), the same profile as the v14/v15 temporal modules.

**Dropout.** Sites are created only when ``enable_dropout`` is set, and they are real
``nn.Dropout`` modules initialized at ``p=0.0`` -- exactly the :class:`ScoreHead`
pattern, so the live rate is set post-build by
:func:`stove.qformer.set_qformer_dropout` from the shared ``pruner_dropout`` knob.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from stove.qformer._temporal_window import (
    DEFAULT_POSITION_CHUNK,
    gather_temporal_window,
    run_chunked_over_positions,
)


class TemporalContextAttn(nn.Module):
    """Same-position cross-cube context enrichment (M2.2 v16).

    Operates on cube features laid out as ``(C, M, D)`` where ``C`` is the temporal
    cube axis, ``M`` indexes independent (tile, group-position) sequences, and ``D``
    is the feature width. Returns the enriched features ``f + gate*out_proj(ctx)``;
    at init (zero gate) it returns ``f`` unchanged.

    Attributes:
        hidden_size (int): Feature width ``D``.
        w_past (int): History cubes backward in the window.
        w_future (int): Cubes forward in the window (0 = causal).
        q_proj (nn.Linear): Query projection (``D -> D``).
        k_proj (nn.Linear): Key projection (``D -> D``).
        v_proj (nn.Linear): Value projection (``D -> D``) -- v16 enriches, so unlike
            C2 it projects the values.
        out_proj (nn.Linear): Output projection (``D -> D``) on the attended context.
        gate (nn.Parameter): LayerScale ``D``-vector on the enrichment residual,
            zero-init (identity at init).
        position_chunk (int): Positions per chunk in the gather+attend's
            position-axis chunking (memory knob; exact either way, modulo the
            per-chunk ``attn_drop`` RNG draw).
        attn_drop (nn.Dropout): Dropout on the attention weights; rate set by
            ``set_qformer_dropout``.
        out_drop (nn.Dropout): Dropout on the enrichment output; same.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        w_past: int = 8,
        w_future: int = 0,
        position_chunk: int = DEFAULT_POSITION_CHUNK,
    ) -> None:
        """Initialize the temporal-context pre-layer.

        Args:
            hidden_size (int): Feature width ``D``.
            w_past (int): History cubes backward in the sliding window.
            w_future (int): Cubes forward in the window (0 = causal).
            position_chunk (int): Positions per chunk for the gather+attend.
                Larger is fewer launches, smaller is a lower memory peak;
                exact either way. ``>= M`` disables chunking.

        Returns:
            None.
        """
        super().__init__()
        if w_past < 0 or w_future < 0:
            raise ValueError(
                f"w_past/w_future must be non-negative; got {w_past}, {w_future}"
            )
        self.hidden_size: int = hidden_size
        self.w_past: int = w_past
        self.w_future: int = w_future
        self.position_chunk: int = position_chunk
        # nn.Dropout at p=0.0 (the ScoreHead pattern): set_qformer_dropout sets the
        # live rate. nn.Identity when disabled -> nothing for that walk to find.
        self.attn_drop: nn.Dropout = nn.Dropout(0.0)
        self.out_drop: nn.Dropout = nn.Dropout(0.0)

        self.q_proj: nn.Linear = nn.Linear(hidden_size, hidden_size)
        self.k_proj: nn.Linear = nn.Linear(hidden_size, hidden_size)
        self.v_proj: nn.Linear = nn.Linear(hidden_size, hidden_size)
        # No bias on out_proj: a no-history cube (e.g. cube 0 under a causal window)
        # has ctx == 0, so out_proj(0) == 0 -> genuinely no enrichment there once the
        # gate trains. A bias would inject a learned constant despite the absence of
        # any temporal context, breaking the "no history -> no change" contract.
        self.out_proj: nn.Linear = nn.Linear(hidden_size, hidden_size, bias=False)
        # Zero-init LayerScale gate -> identity at init; inner projections stay
        # normal-init so the gate receives gradient on step 1 (see module docstring).
        self.gate: nn.Parameter = nn.Parameter(torch.zeros(hidden_size))  # (D,)

    def forward(
        self,
        groups: torch.Tensor,  # (C, M, D) -- merged per-cube features (pre-backbone)
    ) -> torch.Tensor:
        """Return the temporally-enriched features ``f + gate*out_proj(ctx)``.

        Args:
            groups (torch.Tensor): Merged cube features ``(C, M, D)``.

        Returns:
            torch.Tensor: Enriched features ``(C, M, D)``; unchanged at init (zero
            gate) or when the window/cube axis is degenerate.
        """
        if self.w_past + self.w_future == 0 or groups.shape[0] == 1:
            # No temporal neighbours -> identity (no context to add).
            return groups

        _, valid = gather_temporal_window(groups, self.w_past, self.w_future)
        valid_b: torch.Tensor = valid.unsqueeze(1)  # (C, 1, W) -> broadcast over M
        # Cubes with no in-range history (e.g. cube 0 causal): avoid an all -inf
        # softmax (NaN), then zero their attention -> ctx 0 -> no enrichment there.
        no_valid: torch.Tensor = ~valid.any(dim=1)  # (C,)

        # Chunk the gather+attend over the POSITION axis. M carries no interaction
        # inside this sublayer, so slicing it is exact. NOTE the chunk must stay
        # INSIDE this module: v17 interleaves it per Q-Former layer, and that
        # layer's ``patch_self_attn`` DOES mix across positions -- so a chunk may
        # never span a whole layer, only this sublayer, which reassembles the full
        # tensor before returning.
        ctx: torch.Tensor = run_chunked_over_positions(
            self._attend,
            groups,
            n_positions=int(groups.shape[1]),
            chunk=self.position_chunk,
            checkpoint=torch.is_grad_enabled() and self._trainable(),
            valid_b=valid_b,
            no_valid=no_valid,
        )  # (C, M, D)
        enrich: torch.Tensor = self.out_proj(ctx)  # (C, M, D)
        enrich = self.out_drop(enrich)
        return groups + self.gate * enrich  # (C, M, D)

    def _trainable(self) -> bool:
        """Whether any parameter of this sublayer currently requires grad.

        Gates per-chunk gradient checkpointing: frozen (Stage-1 ``temporal_only``
        elsewhere, or inference) means no retained graph, so recompute would be
        pure overhead.

        Returns:
            bool: True when at least one parameter requires grad.
        """
        return any(p.requires_grad for p in self.parameters())

    def _attend(
        self,
        groups: torch.Tensor,
        *,
        valid_b: torch.Tensor,
        no_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-cube attend for one slice of positions.

        Args:
            groups (torch.Tensor): ``(C, m, D)`` cube features for the slice.
            valid_b (torch.Tensor): ``(C, 1, W)`` in-range window mask, shared
                across chunks (position-independent).
            no_valid (torch.Tensor): ``(C,)`` cubes with no in-range history.

        Returns:
            torch.Tensor: ``(C, m, D)`` attended context, pre-``out_proj``.
        """
        q: torch.Tensor = self.q_proj(groups)  # (C, m, D)
        keys, _valid = gather_temporal_window(groups, self.w_past, self.w_future)
        #   keys: (C, m, W, D)
        k: torch.Tensor = self.k_proj(keys)  # (C, m, W, D)
        v: torch.Tensor = self.v_proj(keys)  # (C, m, W, D)
        scale: float = self.hidden_size**-0.5
        logits: torch.Tensor = torch.einsum("cmd,cmwd->cmw", q, k) * scale  # (C, m, W)
        logits = logits.masked_fill(~valid_b, float("-inf"))
        logits = logits.masked_fill(no_valid[:, None, None], 0.0)
        attn: torch.Tensor = torch.softmax(logits, dim=-1)  # (C, m, W)
        attn = attn.masked_fill(no_valid[:, None, None], 0.0)
        # Standard attention-weight dropout (this block runs once, so unlike the
        # iterated redundancy heads there is no convergence to disturb).
        attn = self.attn_drop(attn)
        return torch.einsum("cmw,cmwd->cmd", attn, v)  # (C, m, D)
