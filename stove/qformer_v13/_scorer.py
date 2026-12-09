# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scorer v13: linear temporal merge (early fusion) + the verbatim v8 core.

v13 scores a **Qwen temporal cube** (2 consecutive frames, ``temporal_patch_size=2``)
and emits ONE score per patch cube -- like v11/v12, but with the opposite fusion
locus. Where v11 fuses **late** (each frame gets its own full Q-Former pass, folded
into the batch so the frames never attend to each other, and they meet only in the
final :class:`ScoreHead2` MLP), v13 fuses **early**::

    frames: (B, F=2, N, D)                       # two frames of each cube, post-SigLIP
      -> LinearFrameMerge  ->  m: (B, N, D)       # linear temporal merge (mirrors Qwen)
      -> QFormerBackboneV7(m, text, mask)         # v7 backbone, VERBATIM, runs ONCE
      -> (groups_out, residual_groups)            # each (B, N, D); residual == m
      -> ScoreHead (v8's 2D->D->1)  ->  (B, N)    # v8 head, VERBATIM

So the expensive core (v7 backbone + v8 :class:`ScoreHead`) is **frame-agnostic**
-- it always sees ``N`` tokens and is byte-identical to v8 -- and the whole
temporal structure lives in the one thin :class:`LinearFrameMerge`. This is the
"factorized" spatiotemporal design (merge over time, then the backbone's patch
self-attention over space) and it is ~half of v11's Q-Former compute (1x vs
per-frame).

The merge copies Qwen's own temporal patch-merge (a single linear ``Conv3d`` over
the two frames); see :class:`~stove.qformer._frame_merge.LinearFrameMerge`. With
its tied-identity init the merge is the per-frame mean, so v13 reproduces v8 on
identical frames (the warm-start / equivalence contract at init) and blends to the
mean on differing frames; M2.4 then fine-tunes the merge on real frames.

Unlike v11/v12 there is no ``ScoreHead2`` and no per-frame backbone pass -- v13
reuses v8's single-frame :class:`ScoreHead` verbatim, because after the early merge
there is exactly one group / residual pair per cube.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from stove.qformer._frame_merge import LinearFrameMerge
from stove.qformer._score_head import ScoreHead
from stove.qformer_v7._backbone import QFormerBackboneV7

# Number of frames per Qwen temporal cube (``temporal_patch_size=2``). v13's merge
# is Linear(F*D -> D), so this fixes the merge's input width.
FRAMES_PER_CUBE = 2


class QFormerScorerV13(nn.Module):
    """Linear temporal merge + v7 Q-Former backbone + v8 :class:`ScoreHead`.

    Attributes:
        hidden_size (int): Feature width for text and visual groups.
        num_layers (int): Number of Q-Former layers.
        num_heads (int): Number of attention heads.
        num_learned_queries (int): Number of learned instruction queries.
        enable_patch_self_attn (bool): Whether group self-attention is enabled.
        merge (LinearFrameMerge): Early linear temporal-cube frame merge.
        backbone (QFormerBackboneV7): Head-free v7 Q-Former backbone (reused).
        score_head (ScoreHead): v8's single-frame per-group score head (reused).
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_layers: int = 2,
        num_heads: int = 12,
        num_learned_queries: int = 32,
        enable_patch_self_attn: bool = False,
    ) -> None:
        """Initialize the v13 scorer.

        Args:
            hidden_size (int): Feature width for text and visual groups.
            num_layers (int): Number of Q-Former layers.
            num_heads (int): Number of attention heads.
            num_learned_queries (int): Number of learned instruction queries.
            enable_patch_self_attn (bool): Whether to enable group attention.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_size: int = hidden_size
        self.num_layers: int = num_layers
        self.num_heads: int = num_heads
        self.num_learned_queries: int = num_learned_queries
        self.enable_patch_self_attn: bool = enable_patch_self_attn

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

    def forward_logits(
        self,
        group_feats: torch.Tensor,  # (F=2, N, D) -- one frame per row
        text_feats: torch.Tensor,  # (L, D)
        text_attention_mask: torch.Tensor | None = None,  # (L,), valid=True/1
    ) -> torch.Tensor:
        """Return ``(N,)`` per-cube pre-sigmoid logits for one sample.

        Args:
            group_feats (torch.Tensor): Per-frame visual groups shaped
                ``(F=2, N, D)``.
            text_feats (torch.Tensor): Text features shaped ``(L, D)``, shared
                across the cube's two frames.
            text_attention_mask (torch.Tensor | None): Optional ``(L,)`` mask;
                true/nonzero entries are valid tokens.

        Returns:
            torch.Tensor: Per-cube logits shaped ``(N,)``.
        """
        merged: torch.Tensor = self.merge(group_feats)  # (N, D)
        groups_out, residual_groups = self.backbone(
            merged,
            text_feats,
            text_attention_mask,
        )
        return self.score_head.forward_logits(groups_out, residual_groups)  # (N,)

    def forward_logits_batched(
        self,
        group_feats: torch.Tensor,  # (B, F=2, N, D)
        text_feats: torch.Tensor,  # (B, L, D)
        text_attention_mask: torch.Tensor | None = None,  # (B, L), valid=True/1
    ) -> torch.Tensor:
        """Return ``(B, N)`` per-cube pre-sigmoid logits (batched).

        Merges the two frames of each cube, then runs the whole batch through one
        backbone + head forward (attentions are ``batch_first`` and independent per
        sample, so this equals looping :meth:`forward_logits` over the batch).

        Args:
            group_feats (torch.Tensor): Per-frame visual groups shaped
                ``(B, F=2, N, D)``.
            text_feats (torch.Tensor): Text features shaped ``(B, L, D)``, shared
                across each cube's two frames.
            text_attention_mask (torch.Tensor | None): Optional ``(B, L)`` mask;
                true/nonzero entries are valid tokens.

        Returns:
            torch.Tensor: Per-cube logits shaped ``(B, N)``.

        Raises:
            ValueError: If the input is not 4-D ``(B, F, N, D)``. (The frame-count
                check lives in :class:`LinearFrameMerge`.)
        """
        if group_feats.dim() != 4:
            raise ValueError(
                "QFormerScorerV13.forward_logits_batched expects (B, F, N, D); "
                f"got shape {tuple(group_feats.shape)}"
            )
        merged: torch.Tensor = self.merge(group_feats)  # (B, N, D)
        groups_out, residual_groups = self.backbone(
            merged,
            text_feats,
            text_attention_mask,
        )
        return self.score_head.forward_logits_batched(  # (B, N)
            groups_out,
            residual_groups,
        )

    def forward(
        self,
        group_feats: torch.Tensor,  # (F=2, N, D)
        text_feats: torch.Tensor,  # (L, D)
        text_attention_mask: torch.Tensor | None = None,  # (L,), valid=True/1
    ) -> torch.Tensor:
        """Return ``(N,)`` per-cube sigmoid scores for one sample."""
        return torch.sigmoid(
            self.forward_logits(group_feats, text_feats, text_attention_mask)
        )
