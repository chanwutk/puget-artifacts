# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scorer v17: v13 spatial base + per-layer temporal-context backbone (relevance).

v17 is the **interleaved** relevance temporal pruner. It reuses **v13's** per-cube
encoding (``LinearFrameMerge`` fuses each Qwen temporal cube's 2 frames into one
``(N, D)``) and **v8's** ``ScoreHead``, but swaps the plain v7 backbone for
:class:`~stove.qformer_v17._backbone.QFormerBackboneV17`, which inserts a
same-position cross-cube :class:`~stove.qformer._temporal_context.TemporalContextAttn`
sublayer **before every layer's patch->query cross-attention**::

    merged      = LinearFrameMerge(cube)                     # (B, N, D)  (v13)
    groups_out, residual = QFormerBackboneV17(merged, ...)   # per-layer temporal ctx
    logit       = ScoreHead(groups_out, residual)            # v8 head, REUSED

Contrast with v16 (a *single* temporal enrichment between the vision tower and the
Q-Former): v17 refreshes the temporal context at every depth, on the increasingly
query-conditioned features, so the query attends to temporally-enriched patches at
each layer -- richer but ~L windowed attentions (vs v16's one). It is the relevance
analogue of v14's per-layer redundancy sublayer; there is no redundancy accumulator,
so the score is the plain v8 ``ScoreHead`` on the enriched final features (residual =
the pre-backbone merged input, pure v13).

With every temporal gate zero-initialized the sublayers are identities, so
**v17 == v13 == v8 (spatial-only) at init** -- the task's ``alpha=1`` baseline. M2.2
trains the temporal module (differentiable top-K + STE); no temporal label is needed.

The batched forward needs the cube-axis factorization ``(n_cubes, tiles_per_frame)``
(``B == n_cubes * tiles_per_frame``, cube-major / tile-minor) so the temporal
sublayers can run over the cube axis; the eval adapter and trainer pass it. v17
requires exactly 2 frames per cube (like v11/v12/v13/v14/v15/v16).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from stove.qformer._frame_merge import LinearFrameMerge
from stove.qformer._score_head import ScoreHead
from stove.qformer_v17._backbone import QFormerBackboneV17

# Frames per Qwen temporal cube (``temporal_patch_size=2``); fixes the merge width.
FRAMES_PER_CUBE = 2


class QFormerScorerV17(nn.Module):
    """v13 merge + per-layer temporal-context backbone + v8 ``ScoreHead``.

    Attributes:
        hidden_size (int): Feature width.
        num_layers (int): Number of Q-Former layers.
        num_heads (int): Number of attention heads.
        num_learned_queries (int): Number of learned instruction queries.
        enable_patch_self_attn (bool): Whether group self-attention is enabled.
        w_past (int): Temporal-window cubes backward.
        w_future (int): Temporal-window cubes forward (0 = causal).
        merge (LinearFrameMerge): v13 per-cube 2-frame linear merge.
        backbone (QFormerBackboneV17): v7 backbone + per-layer temporal-context sublayer.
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
        """Initialize the v17 scorer.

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
        self.backbone: QFormerBackboneV17 = QFormerBackboneV17(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            num_learned_queries=num_learned_queries,
            enable_patch_self_attn=enable_patch_self_attn,
            w_past=w_past,
            w_future=w_future,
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

        Merges each cube's 2 frames, runs the per-layer temporal-context backbone over
        the cube axis, then scores with the reused v8 head.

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
                "QFormerScorerV17.forward_logits_batched expects (B, F, N, D); "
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
            n_cubes=n_cubes,
            tiles_per_frame=tiles_per_frame,
        )  # each (B, N, D); residual == merged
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

        A single sample has no cube neighbours, so the temporal sublayers are no-ops
        (``n_cubes=1`` -> ``C==1``); this exists for API parity with v13/v14/v15/v16.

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
