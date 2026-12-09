# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""C3 cross-cube temporal-redundancy head (M2.2 v15).

The v15 pruner's temporal module: a **post-backbone**, iterated redundancy head that
runs on the *final* Q-Former features and subtracts each patch's redundant content
**before** the (reused v8) score head. It operates entirely in the relevance feature
space (no dedicated redundancy space), reuses v13's ``ScoreHead``, and leaves the
relevance features pure v13. See ``legacy/exprs/M2.2_temporal_redundancy/REPORT.md`` --
Variant C3.

**What "redundancy" means here.** Each cube's *novelty* is the part of its feature no
earlier cube already provided. The redundancy of cube ``c`` is then the part of ``f``
that can be rebuilt out of the **novelty of prior cubes** -- attention reassembles
history content in the proportions present in ``f``, and whatever can be reassembled
was, by definition, already seen.

**Mechanism -- direction from attention, magnitude from projection.** The attention
output's *direction* says which history content matches; its *magnitude* is not
trustworthy (softmax forces the weights to sum to 1, so the output is a blend rather
than "how much is actually present"). So C3 keeps standard attention for the direction
and recovers the magnitude with one honest projection, then iterates
(matching-pursuit style) so successive steps peel off successive directions::

    r = 0
    repeat K:
        resid = f - r                              # what is still unexplained
        keys  = gather(resid)                      # prior cubes' novelty (self excluded)
        attn  = softmax(q_proj(resid) . k_proj(keys) / sqrt(D))
        p     = sum(attn * keys)                   # matched-history DIRECTION only
        p_hat = normalize(p)                       # magnitude discarded
        r    += (resid . p_hat) * p_hat            # project the residual onto it
    f_adj = f - gate * r                           # gate = zero-init LayerScale

``resid`` does double duty: it is both this cube's remaining novelty and (via
``gather``) the history other cubes compare against, so the redundancy cascade
propagates -- on a gradual drift ``f0~=f1~=f2`` (but ``f0!=f2``) cube 1's novelty
collapses, stops being usable history, and cube 2's residual survives.

**Why no regularizer is needed.** ``r`` is a sum of projections of the residual onto
*unit* directions, so ``||r|| <= ||f||`` by construction -- it cannot blow up however
collapsed the history is, and there is no small denominator anywhere. (A least-squares
variant that divides by ``||k||^2`` needs a ridge ``lambda`` to stay finite; this one
does not, which keeps ``lambda`` out of the hyperparameter sweep.) If every history
key has collapsed, ``p == 0``, ``normalize`` returns ``0``, and ``r`` stays ``0`` --
the correct answer, NaN-free.

Warm-start / equivalence contract: ``gate`` is a **zero-init** LayerScale
``D``-vector, so ``f - gate*r == f`` at init and the whole head is an identity ->
v15 == v13 == v8 (spatial-only, the task's ``alpha=1`` baseline). The inner params
(``q_proj``, ``k_proj``) are normal-init, so ``d loss / d gate = d loss / d out *
(-r) != 0`` on step 1 and the head unlocks immediately (ReZero / LayerScale pattern;
never zero-init BOTH a gate and its inner module). Values are the **raw** gathered
novelty (no ``v_proj``), so every quantity stays a linear combination of ``f``-space
vectors and the subtraction ``f - gate*r`` is always well defined.

Single-head attention over a small window; memory scales ``O(C * M * W * D)`` (the
gathered history), the same profile as the v14 sublayer. M2.2 training turns the gate
on (differentiable top-K + STE); no per-patch redundancy label is needed.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from stove.qformer._temporal_window import gather_temporal_window


class TemporalRedundancyC3(nn.Module):
    """Post-backbone iterated matching-pursuit redundancy head (M2.2 v15 / C3).

    Operates on cube features laid out as ``(C, M, D)`` where ``C`` is the temporal
    cube axis, ``M`` indexes independent (tile, group-position) sequences, and ``D``
    is the feature width. Returns the redundancy-adjusted features ``f - gate*r`` for
    the score head; at init (zero gate) it returns ``f`` unchanged.

    Attributes:
        hidden_size (int): Feature width ``D``.
        w_past (int): History cubes backward in the window.
        w_future (int): Cubes forward in the window (0 = causal).
        num_iters (int): Number of matching-pursuit iterations ``K``.
        q_proj (nn.Linear): Query projection (``D -> D``) for the attention direction.
        k_proj (nn.Linear): Key projection (``D -> D``); values are the raw gathered
            novelty (no ``v_proj``).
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
    ) -> None:
        """Initialize the C3 redundancy head.

        Args:
            hidden_size (int): Feature width ``D``.
            w_past (int): History cubes backward in the sliding window.
            w_future (int): Cubes forward in the window (0 = causal).
            num_iters (int): Matching-pursuit iterations ``K`` (>= 0; 0 or a degenerate
                window/cube axis makes the head an exact no-op).

        Returns:
            None.

        Raises:
            ValueError: If any of ``w_past`` / ``w_future`` / ``num_iters`` is negative.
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
            gate) or when the window / cube axis / iteration count is degenerate.
        """
        if (
            self.w_past + self.w_future == 0
            or groups.shape[0] == 1
            or self.num_iters == 0
        ):
            # No temporal neighbours (or no iterations) -> identity.
            return groups

        f: torch.Tensor = groups  # (C, M, D) -- fixed relevance snapshot
        scale: float = self.hidden_size**-0.5
        r: torch.Tensor = torch.zeros_like(f)  # (C, M, D) -- accumulated redundancy
        # Window validity is position-based, so it is residual-independent: compute once.
        _, valid = gather_temporal_window(f, self.w_past, self.w_future)  # (C, W)
        valid_b: torch.Tensor = valid.unsqueeze(1)  # (C, 1, W) -> broadcast over M
        no_valid: torch.Tensor = ~valid.any(dim=1)  # (C,) cubes with no in-range hist

        for _ in range(self.num_iters):
            # The residual is BOTH this cube's remaining novelty and (via the gather)
            # the history other cubes are compared against -- that coupling is what
            # propagates the redundancy cascade across cubes.
            resid: torch.Tensor = f - r  # (C, M, D)
            keys, _v = gather_temporal_window(resid, self.w_past, self.w_future)
            #   keys: (C, M, W, D) -- prior cubes' novelty; also the attention values

            # --- 1. Standard attention -> the matched-history DIRECTION. ---
            q: torch.Tensor = self.q_proj(resid)  # (C, M, D)
            k: torch.Tensor = self.k_proj(keys)  # (C, M, W, D)
            logits: torch.Tensor = (
                torch.einsum("cmd,cmwd->cmw", q, k) * scale
            )  # (C,M,W)
            logits = logits.masked_fill(~valid_b, float("-inf"))
            # Cubes with no in-range history (e.g. cube 0 under a causal window): avoid
            # an all -inf softmax (NaN), then zero their attention so p == 0 below.
            logits = logits.masked_fill(no_valid[:, None, None], 0.0)
            attn: torch.Tensor = torch.softmax(logits, dim=-1)  # (C, M, W)
            attn = attn.masked_fill(no_valid[:, None, None], 0.0)
            p: torch.Tensor = torch.einsum("cmw,cmwd->cmd", attn, keys)  # (C, M, D)

            # --- 2. Discard the (softmax-distorted) magnitude; keep the direction. ---
            # normalize(0) == 0, so a no-history / fully-collapsed cube contributes
            # nothing and stays NaN-free without a special case.
            p_hat: torch.Tensor = F.normalize(p, dim=-1)  # (C, M, D), unit or zero

            # --- 3. Recover the magnitude honestly: project the residual onto it. ---
            # ||delta|| <= ||resid||, so r can never blow up -> no ridge / eps needed.
            delta: torch.Tensor = (resid * p_hat).sum(
                dim=-1, keepdim=True
            ) * p_hat  # (C, M, D)
            r = r + delta

        # Dropout on the FINAL r only. Inside the loop it would resample every
        # iteration, breaking C3's monotone residual contraction (and C2's fixed
        # point), so the iteration would no longer converge to anything.
        r = self.out_drop(r)
        return f - self.gate * r  # (C, M, D)
