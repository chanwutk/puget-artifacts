# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scorer v14: v13 spatial base + cross-cube temporal-redundancy backbone.

v14 is the M2.2 temporal-redundancy pruner. It reuses **v13's** per-cube encoding
(``LinearFrameMerge`` fuses each Qwen temporal cube's 2 frames into one ``(N, D)``)
and **v8's** ``ScoreHead``, but swaps the plain v7 backbone for
:class:`~stove.qformer_v14._backbone.QFormerBackboneV14`, which inserts a
cross-cube temporal-redundancy sublayer after every PSA. The temporal sublayers
accumulate a per-patch ``redundancy`` logit that is added to the spatial score:

    logit = ScoreHead(groups_out, residual) + redundancy

With the temporal gates zero-initialized, ``redundancy == 0`` and the wired feature
delta is 0, so **v14 == v13 == v8 (spatial-only) at init** -- the M2.2 task's
``alpha=1`` baseline. M2.2 then trains the temporal module (differentiable top-K +
STE); no per-patch redundancy label is needed. See
``legacy/exprs/M2.2_temporal_redundancy/NOTES.md``.

The batched forward needs the cube-axis factorization ``(n_cubes,
tiles_per_frame)`` (``B == n_cubes * tiles_per_frame``, cube-major / tile-minor) so
the temporal attention can run over the cube axis; the eval adapter and the trainer
pass it. v14 requires exactly 2 frames per cube (like v11/v12/v13).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from stove.qformer._frame_merge import LinearFrameMerge
from stove.qformer._score_head import ScoreHead
from stove.qformer_v14._backbone import QFormerBackboneV14

# Frames per Qwen temporal cube (``temporal_patch_size=2``); fixes the merge width.
FRAMES_PER_CUBE = 2


class QFormerScorerV14(nn.Module):
    """v13 merge + v14 temporal backbone + v8 ``ScoreHead`` (redundancy-augmented).

    Attributes:
        hidden_size (int): Feature width.
        num_layers (int): Number of Q-Former layers.
        num_heads (int): Number of attention heads.
        num_learned_queries (int): Number of learned instruction queries.
        enable_patch_self_attn (bool): Whether group self-attention is enabled.
        w_past (int): Temporal-window cubes backward.
        w_future (int): Temporal-window cubes forward (0 = causal).
        merge (LinearFrameMerge): v13 per-cube 2-frame linear merge.
        backbone (QFormerBackboneV14): v7 backbone + per-layer temporal sublayer.
        score_head (ScoreHead): v8 single-frame per-group score head.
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
        fast: bool = False,
    ) -> None:
        """Initialize the v14 scorer.

        Args:
            hidden_size (int): Feature width.
            num_layers (int): Number of Q-Former layers.
            num_heads (int): Number of attention heads.
            num_learned_queries (int): Number of learned instruction queries.
            enable_patch_self_attn (bool): Whether to enable group attention.
            w_past (int): Temporal-window cubes backward.
            w_future (int): Temporal-window cubes forward (0 = causal).
            fast (bool): Use the optimized temporal forward (v15). Same params /
                math as v14 -- checkpoints are interchangeable; only compute differs.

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
        self.fast: bool = fast

        self.merge: LinearFrameMerge = LinearFrameMerge(
            hidden_size,
            num_frames=FRAMES_PER_CUBE,
        )
        self.backbone: QFormerBackboneV14 = QFormerBackboneV14(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            num_learned_queries=num_learned_queries,
            enable_patch_self_attn=enable_patch_self_attn,
            w_past=w_past,
            w_future=w_future,
            fast=fast,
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

        Merges each cube's 2 frames, runs the temporal backbone over the cube axis,
        and adds the accumulated redundancy logit to the spatial score.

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
                "QFormerScorerV14.forward_logits_batched expects (B, F, N, D); "
                f"got shape {tuple(group_feats.shape)}"
            )
        b: int = group_feats.shape[0]
        if b != n_cubes * tiles_per_frame:
            raise ValueError(
                f"batch {b} != n_cubes*tiles_per_frame "
                f"({n_cubes}*{tiles_per_frame}={n_cubes * tiles_per_frame})"
            )
        merged: torch.Tensor = self.merge(group_feats)  # (B, N, D)
        groups_out, residual_groups, redundancy = self.backbone(
            merged,
            text_feats,
            text_attention_mask,
            n_cubes=n_cubes,
            tiles_per_frame=tiles_per_frame,
        )
        spatial: torch.Tensor = self.score_head.forward_logits_batched(  # (B, N)
            groups_out,
            residual_groups,
        )
        return spatial + redundancy  # (B, N)

    def forward_logits(
        self,
        group_feats: torch.Tensor,  # (F=2, N, D)
        text_feats: torch.Tensor,  # (L, D)
        text_attention_mask: torch.Tensor | None = None,  # (L,)
    ) -> torch.Tensor:
        """Return ``(N,)`` logits for one cube (temporal short-circuits, C=1).

        A single sample has no cube neighbours, so the temporal sublayer is a no-op
        (``n_cubes=1``); this exists for API parity with v11/v13.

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
