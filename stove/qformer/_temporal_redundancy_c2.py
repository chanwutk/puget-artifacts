# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""C2 lean cross-cube temporal-redundancy head (M2.2 v15).

The v15 pruner's temporal module: a **post-backbone**, iterated **vector-residual**
redundancy head that runs on the *final* Q-Former features and subtracts each patch's
redundant content **before** the (reused v8) score head. It is the lean endpoint of
the v15 design family (see ``legacy/exprs/M2.2_temporal_redundancy/REPORT.md`` -- Variant
C2): it operates entirely in the relevance feature space (no dedicated redundancy
space ``Dr``), reuses v13's ``ScoreHead`` (no separate scoring head), and leaves the
relevance features pure v13.

Mechanism (predictive-coding / Gram-Schmidt-style residual accumulation), ``K``
inner iterations on the FIXED final features ``f`` (a cube's post-backbone groups),
same-position history window (self excluded)::

    r = 0
    repeat K:
        sel  = f - r                                   # de-redundified history source
        pred = attn(q = q_proj(f), k = k_proj(gather(sel)), values = gather(sel))
        r    = pred                                    # the explainable / redundant part
    f_adj = f - gate * r                                # gate = zero-init LayerScale

The scorer then scores ``ScoreHead(f_adj, residual)``. Because the backbone runs
first, ``f`` is a *fixed* snapshot -- there is no cross-layer feature drift, so the
``f - r`` subtraction is always well-defined (the reason C2 is post-backbone rather
than interleaved). The ``K`` inner iterations play the role per-layer iteration
would: on a gradual drift ``f0~=f1~=f2`` (but ``f0!=f2``) the redundant part of f1 is
subtracted out of the history so f2's residual re-rises and it is kept.

Warm-start / equivalence contract: ``gate`` is a **zero-init** LayerScale
``D``-vector, so ``f - gate*r == f`` at init and the whole head is identity -> v15 ==
v13 == v8 (spatial-only, the task's ``alpha=1`` baseline). The inner params
(``q_proj``, ``k_proj``) are normal-init, so ``d loss / d gate = d loss / d out *
(-r) != 0`` on step 1 and the head unlocks immediately (ReZero / LayerScale pattern;
never zero-init BOTH the gate and the inner module). ``values = sel`` (raw
de-redundified history, no ``v_proj``) keeps ``r`` a true reconstruction of ``f``
from its history, so ``f - r`` is a meaningful novelty residual.

Single-head attention over a small window; memory scales ``O(C * M * W * D)`` (the
gathered history), the same profile as the v14 sublayer. The M2.2 training turns the
gate on (differentiable top-K + STE); no per-patch redundancy label is needed.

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


class TemporalRedundancyC2(nn.Module):
    """Post-backbone iterated vector-residual redundancy head (M2.2 v15 / C2).

    Operates on cube features laid out as ``(C, M, D)`` where ``C`` is the temporal
    cube axis, ``M`` indexes independent (tile, group-position) sequences, and ``D``
    is the feature width. Returns the redundancy-adjusted features ``f - gate*r`` for
    the score head; at init (zero gate) it returns ``f`` unchanged.

    Attributes:
        hidden_size (int): Feature width ``D``.
        w_past (int): History cubes backward in the window.
        w_future (int): Cubes forward in the window (0 = causal).
        num_iters (int): Number of inner residual iterations ``K``.
        position_chunk (int): Positions per chunk in the cascade's
            position-axis chunking (memory knob; exact either way).
        q_proj (nn.Linear): Query projection (``D -> D``), applied once to ``f``.
        k_proj (nn.Linear): Key projection (``D -> D``); values are the raw
            de-redundified history (no ``v_proj``).
        gate (nn.Parameter): LayerScale ``D``-vector on the subtracted redundancy,
            zero-init (identity at init).
        out_drop (nn.Dropout): Dropout on the final redundancy vector; rate set by
            ``set_qformer_dropout`` from the shared ``pruner_dropout``.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        w_past: int = 8,
        w_future: int = 0,
        num_iters: int = 8,
        position_chunk: int = DEFAULT_POSITION_CHUNK,
    ) -> None:
        """Initialize the C2 redundancy head.

        Args:
            hidden_size (int): Feature width ``D``.
            w_past (int): History cubes backward in the sliding window.
            w_future (int): Cubes forward in the window (0 = causal).
            num_iters (int): Inner residual iterations ``K`` (>= 0; 0 or a degenerate
                window/cube axis makes the head an exact no-op).
            position_chunk (int): Positions per chunk for the cascade. Larger is
                fewer kernel launches, smaller is a lower memory peak; exact
                either way. ``>= M`` disables chunking (one direct call).

        Returns:
            None.
        """
        super().__init__()
        if w_past < 0 or w_future < 0 or num_iters < 0:
            raise ValueError(
                "w_past/w_future/num_iters must be non-negative; got "
                f"{w_past}, {w_future}, {num_iters}"
            )
        self.hidden_size: int = hidden_size
        self.w_past: int = w_past
        self.w_future: int = w_future
        self.num_iters: int = num_iters
        self.position_chunk: int = position_chunk
        # nn.Dropout at p=0.0 (the ScoreHead pattern): set_qformer_dropout sets the
        # live rate. nn.Identity when disabled -> nothing for that walk to find.
        self.out_drop: nn.Dropout = nn.Dropout(0.0)

        self.q_proj: nn.Linear = nn.Linear(hidden_size, hidden_size)
        self.k_proj: nn.Linear = nn.Linear(hidden_size, hidden_size)
        # Zero-init LayerScale gate -> identity at init; inner projections stay
        # normal-init so the gate receives gradient on step 1 (see module docstring).
        self.gate: nn.Parameter = nn.Parameter(torch.zeros(hidden_size))  # (D,)

    def forward(
        self,
        groups: torch.Tensor,  # (C, M, D) -- final per-cube features
    ) -> torch.Tensor:
        """Return the redundancy-adjusted features ``f - gate*r``.

        Args:
            groups (torch.Tensor): Final Q-Former cube features ``(C, M, D)``.

        Returns:
            torch.Tensor: Adjusted features ``(C, M, D)``; unchanged at init (zero
            gate) or when the window/cube axis is degenerate.
        """
        if (
            self.w_past + self.w_future == 0
            or groups.shape[0] == 1
            or self.num_iters == 0
        ):
            # No temporal neighbours (or no iterations) -> identity.
            return groups

        f: torch.Tensor = groups  # (C, M, D) -- fixed relevance snapshot
        q: torch.Tensor = self.q_proj(f)  # (C, M, D) -- query computed once
        # Precompute the no-history mask once (window validity is r-independent).
        _, valid = gather_temporal_window(f, self.w_past, self.w_future)  # (C, W)
        valid_b: torch.Tensor = valid.unsqueeze(1)  # (C, 1, W) -> broadcast over M
        no_valid: torch.Tensor = ~valid.any(dim=1)  # (C,) cubes with no in-range hist

        # Chunk the whole K-iteration cascade over the POSITION axis. M carries no
        # interaction (see the module docstring's shape legend and
        # ``run_chunked_over_positions``), and because this head is post-backbone
        # the cascade is self-contained -- nothing re-couples positions between
        # iterations -- so one chunk can run all K iterations to completion. That
        # keeps the ``(C, m, W, D)`` gather bounded and, with per-chunk
        # checkpointing, retains only each chunk's input/output instead of the
        # 2*K gathers. Exact, not an approximation.
        r: torch.Tensor = run_chunked_over_positions(
            self._cascade,
            f,
            q,
            n_positions=int(f.shape[1]),
            chunk=self.position_chunk,
            checkpoint=torch.is_grad_enabled() and self._trainable(),
            valid_b=valid_b,
            no_valid=no_valid,
        )  # (C, M, D)

        # Dropout on the FINAL r only. Inside the loop it would resample every
        # iteration, breaking C3's monotone residual contraction (and C2's fixed
        # point), so the iteration would no longer converge to anything.
        # It is applied AFTER the chunk concat so the mask is drawn once over the
        # full ``r`` -- chunk-local draws would change the RNG stream and make the
        # chunked path differ from the unchunked one.
        r = self.out_drop(r)
        return f - self.gate * r  # (C, M, D)

    def _trainable(self) -> bool:
        """Whether any parameter of this head currently requires grad.

        Gates per-chunk gradient checkpointing: with the head frozen (Stage-1
        ``temporal_only`` freezes the rest; inference freezes everything) no graph
        is retained, so recomputing would be pure overhead.

        Returns:
            bool: True when at least one parameter requires grad.
        """
        return any(p.requires_grad for p in self.parameters())

    def _cascade(
        self,
        f: torch.Tensor,
        q: torch.Tensor,
        *,
        valid_b: torch.Tensor,
        no_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Run the K-iteration redundancy cascade for one slice of positions.

        Args:
            f (torch.Tensor): ``(C, m, D)`` fixed relevance snapshot for the slice.
            q (torch.Tensor): ``(C, m, D)`` precomputed queries for the slice.
            valid_b (torch.Tensor): ``(C, 1, W)`` in-range window mask (position
                -independent, so shared across chunks unsliced).
            no_valid (torch.Tensor): ``(C,)`` cubes with no in-range history.

        Returns:
            torch.Tensor: ``(C, m, D)`` redundant part ``r``, pre-dropout.
        """
        scale: float = self.hidden_size**-0.5
        r: torch.Tensor = torch.zeros_like(f)  # (C, m, D) -- iterated
        for _ in range(self.num_iters):
            sel: torch.Tensor = f - r  # (C, m, D) -- de-redundified history source
            keys, _v = gather_temporal_window(sel, self.w_past, self.w_future)
            #   keys: (C, m, W, D) -- values are these raw gathered `sel` (no v_proj)
            k: torch.Tensor = self.k_proj(keys)  # (C, m, W, D)
            logits: torch.Tensor = (
                torch.einsum("cmd,cmwd->cmw", q, k) * scale
            )  # (C,m,W)
            logits = logits.masked_fill(~valid_b, float("-inf"))
            # Cubes with no in-range history (e.g. cube 0 causal): avoid an all -inf
            # softmax (NaN), then zero their attention -> pred 0 -> r stays 0 there.
            logits = logits.masked_fill(no_valid[:, None, None], 0.0)
            attn: torch.Tensor = torch.softmax(logits, dim=-1)  # (C, m, W)
            attn = attn.masked_fill(no_valid[:, None, None], 0.0)
            r = torch.einsum("cmw,cmwd->cmd", attn, keys)  # (C, m, D) -- pred == r
        return r
