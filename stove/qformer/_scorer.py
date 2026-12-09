# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scorer: thin wrapper around ``QFormerBackbone`` + ``ScoreHead``.

The backbone (head-free Q-Former) and score head are separate modules
so future use cases can swap one without touching the other:

  * ``QFormerScorer`` (this file) -- pruning use case; produces per-group
    sigmoid scores for top-K selection.
  * Future heads might consume the same backbone output for relevance
    classification, multi-label tagging, or projection into an LLM's
    embedding space.

If you only need the backbone, import it directly:

    from stove.qformer import QFormerBackbone

If you need the full pruning-ready scorer (backbone + score head):

    from stove.qformer import QFormerScorer

The scorer forwards all backbone kwargs to ``QFormerBackbone`` so
existing callsites (``QFormerPruner._build``) don't need to change.
"""

import torch
import torch.nn as nn

from stove.qformer._backbone import QFormerBackbone
from stove.qformer._score_head import ScoreHead


class QFormerScorer(nn.Module):
    """Q-Former backbone + per-group ``ScoreHead``."""

    def __init__(
        self,
        hidden_size: int = 768,
        num_layers: int = 2,
        num_heads: int = 12,
        num_learned_queries: int = 32,
        enable_patch_self_attn: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_learned_queries = num_learned_queries
        self.enable_patch_self_attn = enable_patch_self_attn

        self.backbone = QFormerBackbone(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            num_learned_queries=num_learned_queries,
            enable_patch_self_attn=enable_patch_self_attn,
        )
        self.score_head = ScoreHead(hidden_size)

    def forward_logits(
        self,
        group_feats: torch.Tensor,  # (N, D)
        text_feats: torch.Tensor,  # (L, D)
    ) -> torch.Tensor:
        """Return per-group pre-sigmoid logits ``(N,)``.

        Training entry point (paired with ``BCEWithLogitsLoss``).
        Inference uses :meth:`forward`.
        """
        groups_out, residual_groups = self.backbone(group_feats, text_feats)
        return self.score_head.forward_logits(groups_out, residual_groups)

    def forward_logits_batched(
        self,
        group_feats: torch.Tensor,  # (B, N, D)
        text_feats: torch.Tensor,  # (B, L, D)
    ) -> torch.Tensor:
        """Return per-group pre-sigmoid logits ``(B, N)`` (batched).

        Equivalent to stacking :meth:`forward_logits` over the batch,
        but runs the whole batch through one backbone + head forward
        (the attentions are ``batch_first`` and independent per sample).
        Used by the multi-res qformer path, which scores many tiles per
        frame -- one batched call replaces a Python per-tile loop.
        """
        groups_out, residual_groups = self.backbone(group_feats, text_feats)
        return self.score_head.forward_logits_batched(groups_out, residual_groups)

    def forward(
        self,
        group_feats: torch.Tensor,  # (N, D)
        text_feats: torch.Tensor,  # (L, D)
    ) -> torch.Tensor:
        """Return per-group sigmoid scores ``(N,)``."""
        groups_out, residual_groups = self.backbone(group_feats, text_feats)
        return self.score_head(groups_out, residual_groups)
