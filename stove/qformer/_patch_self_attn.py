# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Step 3 (optional): group self-attention for cross-group context sharing.

DESIGN (``stove/DESIGN.md`` Section 2.4, Step 3 -- marked optional):

  Input : ``ẑ_i`` -- each group's relevance-aware feature from Step 2.
  Op    : pre-LN, full self-attention across all N groups, residual.
  Output: ``ẑ_i'`` -- groups now also know each other's relevance.

DESIGN flags this as the dominant FLOPs cost when enabled
(O(N^2 * d_v) per layer).  v1 leaves it OFF; the
``enable_patch_self_attn`` switch in ``QFormerScorer`` decides whether
this module is constructed and called.

We keep it as its own module (rather than inlining a flag) so the
``self.parameters()`` count of a "without patch self-attn" Q-Former
truly omits the projection weights.  No silent zero-param branch.
"""

import torch
import torch.nn as nn


class PatchSelfAttn(nn.Module):
    """Pre-LN self-attention across groups, with residual."""

    def __init__(
        self, hidden_size: int = 768, num_heads: int = 12, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(hidden_size)
        # attention-weight dropout (float attr on MHA) + a key-safe residual
        # dropout on the self-attn output; both default 0.0 (byte-identical,
        # strict-load-safe) and are set live by set_qformer_dropout. See
        # InstructionSelfAttn for the full rationale.
        self.attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, groups: torch.Tensor) -> torch.Tensor:
        """Return ``groups`` after one residual full self-attn block."""
        g_norm = self.layer_norm(groups)
        # need_weights=False -> fused SDPA (flash/mem-efficient); weights
        # discarded anyway, so output-equivalent.
        g_self, _ = self.attn(g_norm, g_norm, g_norm, need_weights=False)
        return groups + self.dropout(g_self)
