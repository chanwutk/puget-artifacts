# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scorer v16: temporal-context pre-layer (relevance) + the verbatim v13/v8 core.

v16 is the M2.2 *relevance* temporal pruner. Where v14/v15 use cross-cube attention
for *redundancy* (novelty-residual, down-score repeats), v16 uses the same primitive
with the opposite sign for *relevance*: a single
:class:`~stove.qformer._temporal_context.TemporalContextAttn` layer, inserted **after
the v13 ``LinearFrameMerge`` and before the plain v7 backbone**, enriches each patch
with its same-position temporal context so the whole relevance backbone + score head
see temporally-aware features::

    merged   = LinearFrameMerge(cube)                  # (B, N, D)  (v13)
    enriched = merged + gate * out_proj(temporal_ctx)  # v16 pre-layer
    groups_out, residual = QFormerBackboneV7(enriched, ...)  # plain v7, on enriched
    logit    = ScoreHead(groups_out, residual)         # v8 head, REUSED

The enrichment is query-agnostic (it runs before text conditioning; the query is
applied downstream by the backbone). Because it enriches the pre-backbone features,
the score head's residual is the *enriched* input (== ``merged`` at init).

Warm-start / equivalence: the pre-layer's ``gate`` is zero-init, so ``enriched ==
merged`` and **v16 == v13 == v8 (spatial-only) at init** -- the task's ``alpha=1``
baseline. M2.2 trains the pre-layer (differentiable top-K + STE); no temporal label
is needed.

The batched forward needs the cube-axis factorization ``(n_cubes, tiles_per_frame)``
(``B == n_cubes * tiles_per_frame``, cube-major / tile-minor) so the temporal
pre-layer can run over the cube axis; the eval adapter and trainer pass it. v16
requires exactly 2 frames per cube (like v11/v12/v13/v14/v15).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from stove.qformer._frame_merge import LinearFrameMerge
from stove.qformer._score_head import ScoreHead
from stove.qformer._temporal_context import TemporalContextAttn
from stove.qformer_v7._backbone import QFormerBackboneV7

# Frames per Qwen temporal cube (``temporal_patch_size=2``); fixes the merge width.
FRAMES_PER_CUBE = 2


class QFormerScorerV16(nn.Module):
    """v13 merge + a temporal-context pre-layer + plain v7 backbone + v8 ``ScoreHead``.

    Attributes:
        hidden_size (int): Feature width.
        num_layers (int): Number of Q-Former layers.
        num_heads (int): Number of attention heads.
        num_learned_queries (int): Number of learned instruction queries.
        enable_patch_self_attn (bool): Whether group self-attention is enabled.
        w_past (int): Temporal-window cubes backward.
        w_future (int): Temporal-window cubes forward (0 = causal).
        merge (LinearFrameMerge): v13 per-cube 2-frame linear merge.
        temporal (TemporalContextAttn): Pre-backbone temporal-context enrichment.
        backbone (QFormerBackboneV7): Plain v7 Q-Former backbone (reused).
        score_head (ScoreHead): v8 single-frame per-group score head (reused).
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
    ) -> None:
        """Initialize the v16 scorer.

        Args:
            hidden_size (int): Feature width.
            num_layers (int): Number of Q-Former layers.
            num_heads (int): Number of attention heads.
            num_learned_queries (int): Number of learned instruction queries.
            enable_patch_self_attn (bool): Whether to enable group attention.
            w_past (int): Temporal-window cubes backward.
            w_future (int): Temporal-window cubes forward (0 = causal).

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

        self.merge: LinearFrameMerge = LinearFrameMerge(
            hidden_size,
            num_frames=FRAMES_PER_CUBE,
        )
        self.temporal: TemporalContextAttn = TemporalContextAttn(
            hidden_size,
            w_past=w_past,
            w_future=w_future,
        )
        self.backbone: QFormerBackboneV7 = QFormerBackboneV7(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            num_learned_queries=num_learned_queries,
            enable_patch_self_attn=enable_patch_self_attn,
        )
        self.score_head: ScoreHead = ScoreHead(hidden_size)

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

        Merges each cube's 2 frames, enriches the merged features with temporal
        context over the cube axis, then runs the plain v7 backbone + v8 head.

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
                "QFormerScorerV16.forward_logits_batched expects (B, F, N, D); "
                f"got shape {tuple(group_feats.shape)}"
            )
        b: int = group_feats.shape[0]
        if b != n_cubes * tiles_per_frame:
            raise ValueError(
                f"batch {b} != n_cubes*tiles_per_frame "
                f"({n_cubes}*{tiles_per_frame}={n_cubes * tiles_per_frame})"
            )
        merged: torch.Tensor = self.merge(group_feats)  # (B, N, D)
        # (B, N, D) -> (C, M=T*N, D); enrich over the cube axis, then reshape back.
        n: int = merged.shape[1]
        d: int = merged.shape[2]
        m_cmd: torch.Tensor = merged.view(n_cubes, tiles_per_frame * n, d)  # (C, M, D)
        m_cmd = self.temporal(m_cmd)  # (C, M, D) = merged + gate*enrich
        enriched: torch.Tensor = m_cmd.reshape(b, n, d)  # (B, N, D)
        groups_out, residual_groups = self.backbone(
            enriched,
            text_feats,
            text_attention_mask,
        )  # each (B, N, D); residual == enriched
        return self.score_head.forward_logits_batched(  # (B, N)
            groups_out,
            residual_groups,
        )

    def forward_logits(
        self,
        group_feats: torch.Tensor,  # (F=2, N, D)
        text_feats: torch.Tensor,  # (L, D)
        text_attention_mask: torch.Tensor | None = None,  # (L,)
    ) -> torch.Tensor:
        """Return ``(N,)`` logits for one cube (temporal short-circuits at ``C=1``).

        A single sample has no cube neighbours, so the pre-layer is a no-op
        (``n_cubes=1`` -> ``C==1``); this exists for API parity with v13/v14/v15.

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
