# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scorer v19: training-free temporal-redundancy penalty on the v13/v8 score.

v19 is the M2.2 **training-free** redundancy arm. It is v13 *exactly* -- the same
``LinearFrameMerge``, the same plain v7 backbone, the same v8 ``ScoreHead``, and the
**same ``state_dict``** (it adds no parameters at all) -- plus a parameter-free
novelty measurement that penalizes the relevance logit::

    merged   = LinearFrameMerge(cube)                       # (B, N, D)  (v13)
    groups, residual = QFormerBackboneV7(merged, ...)       # plain v7 backbone
    relevance = ScoreHead(groups, residual)                 # v8 head, REUSED, unchanged
    frac      = TemporalNoveltyGram(groups)                 # in [0,1]; no parameters
    logit     = relevance + beta * log(frac)                # the whole of v19

The novelty fraction comes from an iterated Gram projection onto the span of the
prior cubes' novelty (see :mod:`stove.qformer._temporal_novelty_gram`) -- exact
least-squares coefficients, so **no attention, no learned projections, nothing to
train**.

**Why additive rather than subtractive.** v15/v18 feed ``ScoreHead(f - gate*r)``,
which is fine when the head is *trained* to expect the subtraction. v19 uses a frozen
v8 head, so feeding it an emptied feature would be out-of-distribution. Adding a
scalar penalty instead leaves the head's input untouched and keeps the temporal term
interpretable: in log-odds terms it multiplies the keep-odds by
``novelty_fraction ** beta``, so ``beta = 1`` is the canonical setting and
**``beta = 0`` recovers v13 == v8 exactly**.

**Everything here is inference policy, not architecture.** ``beta``, ``ridge``, the
iteration count and the window can all be swept by re-running eval -- there is no
training run to redo -- so they are deliberately NOT part of the checkpoint
architecture contract. The only thing that identifies v19 is its ``qformer_version``,
which keeps it from being confused with the learned arms.

Because it adds no parameters, a v13 checkpoint is bit-identical to a v19 one apart
from the version tag; the convert script only re-stamps that tag so
``M18Scorer._check_arch_compatible`` keeps the arms distinguishable.

The batched forward needs the cube-axis factorization ``(n_cubes, tiles_per_frame)``
(``B == n_cubes * tiles_per_frame``, cube-major / tile-minor) so novelty is measured
over the cube axis; the eval adapter and trainer pass it. v19 requires exactly 2
frames per cube (like v11/v12/v13/v14/v15/v16/v17/v18).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from stove.qformer._frame_merge import LinearFrameMerge
from stove.qformer._score_head import ScoreHead
from stove.qformer._temporal_novelty_gram import TemporalNoveltyGram
from stove.qformer_v7._backbone import QFormerBackboneV7

# Frames per Qwen temporal cube (``temporal_patch_size=2``); fixes the merge width.
FRAMES_PER_CUBE = 2
# Default Gram-projection iterations (cascade depth) and ridge. Inference knobs.
NUM_ITERS = 8
NOVELTY_RIDGE = 1e-2
# Default penalty strength. 1.0 == "multiply the keep-odds by the novelty fraction";
# 0.0 recovers v13 == v8 exactly.
NOVELTY_BETA = 1.0
# Floor for log(frac) if the ridge's own floor is ever bypassed (frac == 0 only when
# the feature itself is all-zero).
_LOG_FLOOR = 1e-6


class QFormerScorerV19(nn.Module):
    """v13 (verbatim) + a parameter-free temporal-novelty penalty on the logit.

    Attributes:
        hidden_size (int): Feature width.
        num_layers (int): Number of Q-Former layers.
        num_heads (int): Number of attention heads.
        num_learned_queries (int): Number of learned instruction queries.
        enable_patch_self_attn (bool): Whether group self-attention is enabled.
        w_past (int): Temporal-window cubes backward.
        w_future (int): Temporal-window cubes forward (0 = causal).
        beta (float): Penalty strength; ``0.0`` reproduces v13 == v8 exactly.
        merge (LinearFrameMerge): v13 per-cube 2-frame linear merge.
        backbone (QFormerBackboneV7): Plain v7 Q-Former backbone (reused).
        score_head (ScoreHead): v8 single-frame per-group score head (reused).
        novelty (TemporalNoveltyGram): Parameter-free novelty estimator.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_layers: int = 2,
        num_heads: int = 12,
        num_learned_queries: int = 32,
        enable_patch_self_attn: bool = False,
        w_past: int = 8,
        w_future: int = 0,
        num_iters: int = NUM_ITERS,
        beta: float = NOVELTY_BETA,
        ridge: float = NOVELTY_RIDGE,
    ) -> None:
        """Initialize the v19 scorer.

        Args:
            hidden_size (int): Feature width.
            num_layers (int): Number of Q-Former layers.
            num_heads (int): Number of attention heads.
            num_learned_queries (int): Number of learned instruction queries.
            enable_patch_self_attn (bool): Whether to enable group attention.
            w_past (int): Temporal-window cubes backward.
            w_future (int): Temporal-window cubes forward (0 = causal).
            num_iters (int): Gram-projection iterations (cascade depth).
            beta (float): Penalty strength; ``0.0`` == v13 == v8.
            ridge (float): Ridge on the normalized Gram diagonal.

        Returns:
            None.

        Raises:
            ValueError: If ``beta`` is negative (the term is a penalty, not a bonus).
        """
        super().__init__()
        if beta < 0.0:
            raise ValueError(f"beta must be non-negative (it is a penalty); got {beta}")
        self.hidden_size: int = hidden_size
        self.num_layers: int = num_layers
        self.num_heads: int = num_heads
        self.num_learned_queries: int = num_learned_queries
        self.enable_patch_self_attn: bool = enable_patch_self_attn
        self.w_past: int = w_past
        self.w_future: int = w_future
        self.beta: float = beta

        self.merge: LinearFrameMerge = LinearFrameMerge(
            hidden_size,
            num_frames=FRAMES_PER_CUBE,
        )
        self.backbone: QFormerBackboneV7 = QFormerBackboneV7(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            num_learned_queries=num_learned_queries,
            enable_patch_self_attn=enable_patch_self_attn,
        )
        self.score_head: ScoreHead = ScoreHead(hidden_size)
        # Parameter-free: registers nothing, so state_dict stays identical to v13's.
        self.novelty: TemporalNoveltyGram = TemporalNoveltyGram(
            w_past=w_past,
            w_future=w_future,
            num_iters=num_iters,
            ridge=ridge,
        )

    def forward_logits_batched(
        self,
        group_feats: torch.Tensor,  # (B, F=2, N, D)  B = n_cubes * tiles_per_frame
        text_feats: torch.Tensor,  # (B, L, D)
        text_attention_mask: torch.Tensor | None = None,  # (B, L)
        *,
        n_cubes: int,
        tiles_per_frame: int,
    ) -> torch.Tensor:
        """Return ``(B, N)`` per-cube pre-sigmoid logits (batched).

        Runs v13 unchanged, then subtracts ``beta * -log(novelty_fraction)`` from each
        patch's relevance logit.

        Args:
            group_feats (torch.Tensor): Per-frame visual groups ``(B, F=2, N, D)``.
            text_feats (torch.Tensor): Text features ``(B, L, D)``.
            text_attention_mask (torch.Tensor | None): Optional ``(B, L)`` mask.
            n_cubes (int): Number of temporal cubes (keyword-only).
            tiles_per_frame (int): Tiles per frame (keyword-only); ``B==n_cubes*T``.

        Returns:
            torch.Tensor: Per-cube logits ``(B, N)``.

        Raises:
            ValueError: If the input is not 4-D, or ``B != n_cubes*tiles_per_frame``.
        """
        if group_feats.dim() != 4:
            raise ValueError(
                "QFormerScorerV19.forward_logits_batched expects (B, F, N, D); "
                f"got shape {tuple(group_feats.shape)}"
            )
        b: int = group_feats.shape[0]
        if b != n_cubes * tiles_per_frame:
            raise ValueError(
                f"batch {b} != n_cubes*tiles_per_frame "
                f"({n_cubes}*{tiles_per_frame}={n_cubes * tiles_per_frame})"
            )
        merged: torch.Tensor = self.merge(group_feats)  # (B, N, D)
        groups_out, residual_groups = self.backbone(
            merged,
            text_feats,
            text_attention_mask,
        )  # each (B, N, D)
        relevance: torch.Tensor = self.score_head.forward_logits_batched(  # (B, N)
            groups_out,
            residual_groups,
        )
        if self.beta == 0.0:
            # Exactly v13 == v8: skip the novelty pass entirely (also saves its cost).
            return relevance

        # (B, N, D) -> (C, M=T*N, D) with C=n_cubes, T=tiles_per_frame (cube-major /
        # tile-minor); measure novelty over the cube axis, then reshape back.
        n: int = groups_out.shape[1]
        d: int = groups_out.shape[2]
        g_cmd: torch.Tensor = groups_out.view(n_cubes, tiles_per_frame * n, d)
        frac: torch.Tensor = self.novelty(g_cmd)  # (C, M) in [0, 1]
        frac_bn: torch.Tensor = frac.reshape(b, n)  # (B, N)
        # log-odds form: keep_odds *= frac ** beta. frac == 1 (wholly novel) adds 0.
        penalty: torch.Tensor = self.beta * torch.log(frac_bn.clamp_min(_LOG_FLOOR))
        return relevance + penalty  # (B, N)

    def forward_logits(
        self,
        group_feats: torch.Tensor,  # (F=2, N, D)
        text_feats: torch.Tensor,  # (L, D)
        text_attention_mask: torch.Tensor | None = None,  # (L,)
    ) -> torch.Tensor:
        """Return ``(N,)`` logits for one cube (novelty short-circuits at ``C=1``).

        A single sample has no cube neighbours, so nothing can be redundant
        (``frac == 1`` -> zero penalty); this exists for API parity with v13..v18.

        Args:
            group_feats (torch.Tensor): Per-frame groups ``(F=2, N, D)``.
            text_feats (torch.Tensor): Text features ``(L, D)``.
            text_attention_mask (torch.Tensor | None): Optional ``(L,)`` mask.

        Returns:
            torch.Tensor: Per-cube logits ``(N,)``.
        """
        gb: torch.Tensor = group_feats.unsqueeze(0)  # (1, F, N, D)
        tb: torch.Tensor = text_feats.unsqueeze(0)  # (1, L, D)
        mb: torch.Tensor | None = (
            None if text_attention_mask is None else text_attention_mask.unsqueeze(0)
        )
        out: torch.Tensor = self.forward_logits_batched(
            gb,
            tb,
            mb,
            n_cubes=1,
            tiles_per_frame=1,
        )  # (1, N)
        return out.squeeze(0)  # (N,)

    def forward(
        self,
        group_feats: torch.Tensor,  # (F=2, N, D)
        text_feats: torch.Tensor,  # (L, D)
        text_attention_mask: torch.Tensor | None = None,  # (L,)
    ) -> torch.Tensor:
        """Return ``(N,)`` per-cube sigmoid scores for one cube."""
        return torch.sigmoid(
            self.forward_logits(group_feats, text_feats, text_attention_mask)
        )
