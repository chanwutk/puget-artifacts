# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scorer v7: ``QFormerBackboneV7`` + v1's ``ScoreHead``."""

from __future__ import annotations

import torch
import torch.nn as nn

from stove.qformer._score_head import ScoreHead
from stove.qformer_v7._backbone import QFormerBackboneV7


class QFormerScorerV7(nn.Module):
    """v7 Q-Former backbone plus a per-group score head.

    Attributes:
        hidden_size (int): Feature width for text and visual groups.
        num_layers (int): Number of Q-Former layers.
        num_heads (int): Number of attention heads.
        num_learned_queries (int): Number of learned instruction queries.
        enable_patch_self_attn (bool): Whether group self-attention is enabled.
        backbone (QFormerBackboneV7): Head-free v7 Q-Former backbone.
        score_head (ScoreHead): Per-group sigmoid score head.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_layers: int = 2,
        num_heads: int = 12,
        num_learned_queries: int = 32,
        enable_patch_self_attn: bool = False,
    ) -> None:
        """Initialize the v7 scorer.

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
        group_feats: torch.Tensor,  # (N, D)
        text_feats: torch.Tensor,  # (L, D)
        text_attention_mask: torch.Tensor | None = None,  # (L,), valid=True/1
    ) -> torch.Tensor:
        """Return per-group pre-sigmoid logits for one sample.

        Args:
            group_feats (torch.Tensor): Visual groups shaped ``(N, D)``.
            text_feats (torch.Tensor): Text features shaped ``(L, D)``.
            text_attention_mask (torch.Tensor | None): Optional text-validity
                mask shaped ``(L,)``. True/nonzero entries are valid tokens.

        Returns:
            torch.Tensor: Per-group logits shaped ``(N,)``.
        """
        groups_out, residual_groups = self.backbone(
            group_feats,
            text_feats,
            text_attention_mask,
        )
        return self.score_head.forward_logits(groups_out, residual_groups)

    def forward_logits_batched(
        self,
        group_feats: torch.Tensor,  # (B, N, D)
        text_feats: torch.Tensor,  # (B, L, D)
        text_attention_mask: torch.Tensor | None = None,  # (B, L), valid=True/1
    ) -> torch.Tensor:
        """Return per-group pre-sigmoid logits ``(B, N)`` (batched).

        Equivalent to stacking :meth:`forward_logits` over the batch,
        but runs the whole batch through one backbone + head forward
        (attentions are ``batch_first`` and independent per sample).

        Args:
            group_feats (torch.Tensor): Visual groups shaped ``(B, N, D)``.
            text_feats (torch.Tensor): Text features shaped ``(B, L, D)``.
            text_attention_mask (torch.Tensor | None): Optional text-validity
                mask shaped ``(B, L)``. True/nonzero entries are valid tokens.

        Returns:
            torch.Tensor: Per-group logits shaped ``(B, N)``.
        """
        groups_out, residual_groups = self.backbone(
            group_feats,
            text_feats,
            text_attention_mask,
        )
        return self.score_head.forward_logits_batched(groups_out, residual_groups)

    def forward(
        self,
        group_feats: torch.Tensor,
        text_feats: torch.Tensor,
        text_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return per-group sigmoid scores for one sample.

        Args:
            group_feats (torch.Tensor): Visual groups shaped ``(N, D)``.
            text_feats (torch.Tensor): Text features shaped ``(L, D)``.
            text_attention_mask (torch.Tensor | None): Optional text-validity
                mask shaped ``(L,)``. True/nonzero entries are valid tokens.

        Returns:
            torch.Tensor: Per-group sigmoid scores shaped ``(N,)``.
        """
        groups_out, residual_groups = self.backbone(
            group_feats,
            text_feats,
            text_attention_mask,
        )
        return self.score_head(groups_out, residual_groups)
