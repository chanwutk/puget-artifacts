# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former backbone: stacks N_q layers; returns enriched + residual groups.

Decoupled from any specific output head so future use cases can
consume the per-group features differently (score head for pruning,
classification head for relevance labeling, projection head for
multi-modal fusion, etc.).  See ``_scorer.py`` for the pruning-specific
wrapper that adds ``ScoreHead`` on top.

Forward returns ``(groups_out, residual_groups)`` -- both ``(1, N, D)``:

  * ``groups_out``    -- per-group features AFTER all N_q layers.
  * ``residual_groups`` -- per-group features BEFORE the backbone
                          (i.e. the raw input).  DESIGN's ``z_i``;
                          included so downstream heads that want the
                          pre-Q-Former visual signal (like ``ScoreHead``)
                          don't have to re-thread it.

Per-layer block (see ``_QFormerLayer``):
  ``InstructionSelfAttn`` (Step 1)
    -> ``GroupCrossAttn`` (Step 2)
    -> ``PatchSelfAttn`` (Step 3, optional)
    -> ``GroupFFN`` (FFN tail)

The ``LearnedQueries`` parameter is owned by the backbone and shared
across all layers -- each layer reads the previous layer's
``Q_learn'`` and updates it, threading it through the stack.
"""

from typing import Optional

import torch
import torch.nn as nn

from stove.qformer._group_cross_attn import GroupCrossAttn
from stove.qformer._group_ffn import GroupFFN
from stove.qformer._instruction_self_attn import InstructionSelfAttn
from stove.qformer._patch_self_attn import PatchSelfAttn
from stove.qformer._queries import LearnedQueries


class _QFormerLayer(nn.Module):
    """One layer: instruction self-attn -> cross-attn -> [patch self-attn] -> FFN."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        enable_patch_self_attn: bool,
    ) -> None:
        super().__init__()
        self.instruction_self_attn = InstructionSelfAttn(hidden_size, num_heads)
        self.group_cross_attn = GroupCrossAttn(hidden_size, num_heads)
        # Build patch_self_attn only when enabled, so a disabled-Step-3
        # Q-Former truly has zero parameters for that branch.
        self.patch_self_attn: Optional[PatchSelfAttn] = (
            PatchSelfAttn(hidden_size, num_heads) if enable_patch_self_attn else None
        )
        self.group_ffn = GroupFFN(hidden_size)

    def forward(
        self,
        q_learn: torch.Tensor,  # (1, K, D)
        text: torch.Tensor,  # (1, L, D)
        groups: torch.Tensor,  # (1, N, D)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return updated ``(q_learn, text, groups)`` after one layer."""
        q_learn, text = self.instruction_self_attn(q_learn, text)
        groups = self.group_cross_attn(groups, q_learn)
        if self.patch_self_attn is not None:
            groups = self.patch_self_attn(groups)
        groups = self.group_ffn(groups)
        return q_learn, text, groups


class QFormerBackbone(nn.Module):
    """Head-free Q-Former: K learned queries + N_q layers of cross-conditioning.

    Output is the per-group features after the stack, paired with the
    pre-stack residual so downstream heads can build score / class /
    projection logits without re-plumbing the raw groups.
    """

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

        self.queries = LearnedQueries(num_learned_queries, hidden_size)
        self.layers = nn.ModuleList(
            _QFormerLayer(hidden_size, num_heads, enable_patch_self_attn)
            for _ in range(num_layers)
        )

    def forward(
        self,
        group_feats: torch.Tensor,  # (N, D) or (B, N, D)
        text_feats: torch.Tensor,  # (L, D) or (B, L, D)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(groups_out, residual_groups)``.

        Accepts either the per-sample ``(N, D)`` / ``(L, D)`` contract
        (output ``(1, N, D)``, byte-identical to the original) or a
        batched ``(B, N, D)`` / ``(B, L, D)`` (output ``(B, N, D)``).
        The learned queries broadcast to the batch; every attention is
        ``batch_first`` and never mixes across the batch dim, so the
        batched forward equals looping the per-sample forward.
        """
        if group_feats.dim() == 2:
            groups = group_feats.unsqueeze(0)  # (1, N, D)
            text = text_feats.unsqueeze(0)  # (1, L, D)
        else:
            groups = group_feats  # (B, N, D)
            text = text_feats  # (B, L, D)
        q_learn = self.queries(groups.size(0))  # (B, K, D)

        # Residual stash -- the PRE-Q-Former group features.  We return
        # this alongside the enriched groups so any downstream head that
        # wants raw visual signal in its concat (like ``ScoreHead``) can
        # take it without re-running the visual encoder.
        residual_groups = groups

        for layer in self.layers:
            q_learn, text, groups = layer(q_learn, text, groups)

        return groups, residual_groups
