# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scorer v18: C3 cross-cube temporal-redundancy (post-backbone, no ridge).

v18 is the M2.2 redundancy pruner in its **C3** form. It is architecturally identical
to :mod:`stove.qformer_v15` (v13's ``LinearFrameMerge`` -> plain v7 backbone -> v8
``ScoreHead``, plus one post-backbone redundancy head with the SAME parameter set
``redundancy.{q_proj, k_proj, gate}``) and differs ONLY in how that head turns
attention into the redundancy vector::

    v15 / C2:  r  = sum(softmax(q.k) * keys)                 # convex average
    v18 / C3:  p  = sum(softmax(q.k) * keys)                 # DIRECTION only
               r += (resid . normalize(p)) * normalize(p)    # magnitude by projection

C3 exists because a softmax confines ``r`` to the convex hull of the history, so it
cannot scale, cannot sum several prior novelties, and can never reach ``0`` (it is
structurally unable to say "nothing here is redundant"). Taking only the direction
fixes all three, and ``||r|| <= ||f||`` by construction so no ridge/eps
hyperparameter is needed. See ``legacy/exprs/M2.2_temporal_redundancy/REPORT.md`` --
Variant C3 -- and :mod:`stove.qformer._temporal_redundancy_c3`.

**Why a separate version rather than changing v15 in place.** The two rules share a
parameter set, so a v15 checkpoint would load into a C3 model silently and be
*evaluated as a different model than it was trained as*. Giving C3 its own
``qformer_version`` makes ``M18Scorer._check_arch_compatible`` reject that
cross-load loudly, and keeps the two training arms separable in a sweep.

Warm-start / equivalence: the C3 head's ``gate`` is zero-init, so ``f_adj == f`` and
**v18 == v13 == v8 (spatial-only) at init** -- the task's ``alpha=1`` baseline. M2.2
trains the head (differentiable top-K + STE); no per-patch redundancy label is
needed.

The batched forward needs the cube-axis factorization ``(n_cubes, tiles_per_frame)``
(``B == n_cubes * tiles_per_frame``, cube-major / tile-minor) so the C3 head can run
over the cube axis; the eval adapter and trainer pass it. v18 requires exactly 2
frames per cube (like v11/v12/v13/v14/v15).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from stove.qformer._frame_merge import LinearFrameMerge
from stove.qformer._score_head import ScoreHead
from stove.qformer._temporal_redundancy_c3 import TemporalRedundancyC3
from stove.qformer_v7._backbone import QFormerBackboneV7

# Frames per Qwen temporal cube (``temporal_patch_size=2``); fixes the merge width.
FRAMES_PER_CUBE = 2
# Default number of C3 matching-pursuit iterations (K). Each peels off one more
# redundancy direction (8 windowed attentions post-backbone, ~v14's temporal cost);
# lower it to trade refinement for speed.
NUM_ITERS = 8


class QFormerScorerV18(nn.Module):
    """v13 merge + plain v7 backbone + v8 ``ScoreHead`` + a post-backbone C3 head.

    Attributes:
        hidden_size (int): Feature width.
        num_layers (int): Number of Q-Former layers.
        num_heads (int): Number of attention heads.
        num_learned_queries (int): Number of learned instruction queries.
        enable_patch_self_attn (bool): Whether group self-attention is enabled.
        w_past (int): C3 temporal-window cubes backward.
        w_future (int): C3 temporal-window cubes forward (0 = causal).
        num_iters (int): C3 inner residual iterations ``K``.
        merge (LinearFrameMerge): v13 per-cube 2-frame linear merge.
        backbone (QFormerBackboneV7): Plain v7 Q-Former backbone (reused).
        score_head (ScoreHead): v8 single-frame per-group score head (reused).
        redundancy (TemporalRedundancyC3): Post-backbone C3 redundancy head.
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
    ) -> None:
        """Initialize the v18 (C3) scorer.

        Args:
            hidden_size (int): Feature width.
            num_layers (int): Number of Q-Former layers.
            num_heads (int): Number of attention heads.
            num_learned_queries (int): Number of learned instruction queries.
            enable_patch_self_attn (bool): Whether to enable group attention.
            w_past (int): C3 temporal-window cubes backward.
            w_future (int): C3 temporal-window cubes forward (0 = causal).
            num_iters (int): C3 inner residual iterations ``K``.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_size: int = hidden_size
        self.num_layers: int = num_layers
        self.num_heads: int = num_heads
        self.num_learned_queries: int = num_learned_queries
        self.enable_patch_self_attn: bool = enable_patch_self_attn
        self.w_past: int = w_past
        self.w_future: int = w_future
        self.num_iters: int = num_iters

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
        self.redundancy: TemporalRedundancyC3 = TemporalRedundancyC3(
            hidden_size,
            w_past=w_past,
            w_future=w_future,
            num_iters=num_iters,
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

        Merges each cube's 2 frames, runs the plain v7 backbone, then subtracts the
        C3 redundancy residual from the final features (over the cube axis) before the
        score head.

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
                "QFormerScorerV18.forward_logits_batched expects (B, F, N, D); "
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
        # (B, N, D) -> (C, M=T*N, D) with C=n_cubes, T=tiles_per_frame (cube-major /
        # tile-minor). Run the C3 head over the cube axis, then reshape back.
        _b, n, d = groups_out.shape
        g_cmd: torch.Tensor = groups_out.view(
            n_cubes, tiles_per_frame * n, d
        )  # (C,M,D)
        g_cmd = self.redundancy(g_cmd)  # (C, M, D) = f - gate*r
        groups_adj: torch.Tensor = g_cmd.reshape(_b, n, d)  # (B, N, D)
        return self.score_head.forward_logits_batched(  # (B, N)
            groups_adj,
            residual_groups,
        )

    def forward_logits(
        self,
        group_feats: torch.Tensor,  # (F=2, N, D)
        text_feats: torch.Tensor,  # (L, D)
        text_attention_mask: torch.Tensor | None = None,  # (L,)
    ) -> torch.Tensor:
        """Return ``(N,)`` logits for one cube (C3 short-circuits at ``n_cubes=1``).

        A single sample has no cube neighbours, so the C3 head is a no-op
        (``n_cubes=1`` -> ``C==1``); this exists for API parity with v11/v13/v14.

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
