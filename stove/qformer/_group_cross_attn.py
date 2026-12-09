# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Step 2: groups cross-attend to instruction-aware learned queries.

DESIGN (``stove/DESIGN.md`` Section 2.4, Step 2):

  Query: each group feature z_i in R^D
  Key/Value: Q_learn' in R^(K x D)   (output of Step 1)
  Op   : pre-LN on groups; cross-attention with K=V=Q_learn'; residual.
  Output: z_hat_i in R^D -- each group's "how well do I match each
          instruction-aware slot?" projection.

The query direction is intentional: we need ONE score per group, so
groups must be the query side.  If queries attended to groups instead
(as in InstructBLIP's Q-Former), we'd get K compressed output vectors
-- great for handing summary tokens to an LLM, but not for per-patch
keep/drop.
"""

import torch
import torch.nn as nn


class GroupCrossAttn(nn.Module):
    """Pre-LN cross-attention: groups attend to instruction-aware queries."""

    def __init__(
        self, hidden_size: int = 768, num_heads: int = 12, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(hidden_size)
        # attention-weight dropout (float attr on MHA) + a key-safe residual
        # dropout on the cross-attn output; both default 0.0 (byte-identical,
        # strict-load-safe) and are set live by set_qformer_dropout. See
        # InstructionSelfAttn for the full rationale.
        self.attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        groups: torch.Tensor,  # (1, N, D)
        q_learn: torch.Tensor,  # (1, K, D) -- already post-Step-1 residual
    ) -> torch.Tensor:
        """Return ``groups`` with one residual cross-attn update applied."""
        g_norm = self.layer_norm(groups)
        # q_learn comes out of Step 1's residual, so it already has an
        # implicit LN applied to its self-attn input. We don't re-LN it
        # for the cross-attn k/v -- mirrors typical Transformer
        # decoder-cross-attn convention (only query side LN'd).
        # need_weights=False lets nn.MultiheadAttention dispatch to the
        # fused scaled_dot_product_attention kernel (flash / mem-efficient)
        # instead of the math path that materializes the attention matrix.
        # We discard the weights anyway, so this is output-equivalent.
        g_attn, _ = self.attn(g_norm, q_learn, q_learn, need_weights=False)
        return groups + self.dropout(g_attn)
