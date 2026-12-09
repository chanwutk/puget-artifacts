# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Step 1: self-attention over ``concat([Q_learn ; q_text])``.

DESIGN (``stove/DESIGN.md`` Section 2.4, Step 1):

  Input : concat([Q_learn, q_text]) in R^((K+L) x D)
  Op    : pre-LN, full self-attention among all K+L tokens, residual.
  Output: Q_learn' in R^(K x D) -- instruction-aware learned queries.
          q_text' is discarded (only used to condition Q_learn).

The "K learned queries absorb what the instruction is asking about"
intuition lives here.  We return only the Q_learn' slice; q_text' is
recomputed on each layer anyway (the text features the next layer
sees are the original q_text + this layer's update, returned alongside
Q_learn' so the orchestrator can re-concat).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class InstructionSelfAttn(nn.Module):
    """Pre-LN self-attention over ``[Q_learn ; q_text]`` with residual.

    Attributes:
        layer_norm (nn.LayerNorm): Pre-attention normalization.
        attn (nn.MultiheadAttention): Joint learned-query/text attention.
        dropout (nn.Dropout): Residual-branch dropout.
    """

    def __init__(
        self, hidden_size: int = 768, num_heads: int = 12, dropout: float = 0.0
    ) -> None:
        """Initialize the instruction self-attention block.

        Args:
            hidden_size (int): Feature width shared by queries and text.
            num_heads (int): Number of self-attention heads.
            dropout (float): Attention-weight and residual dropout probability.

        Returns:
            None.
        """
        super().__init__()
        self.layer_norm: nn.LayerNorm = nn.LayerNorm(hidden_size)
        # ``dropout`` drives two regularizers, both train-mode-only and both
        # key-safe (no new state_dict entry, so a strict warm-start load of an
        # older checkpoint still matches): the attention-weight dropout inside
        # ``nn.MultiheadAttention`` (a float attr, applied in the fused SDPA
        # path), and a residual/hidden dropout on the sub-layer output before
        # the residual add (an ``nn.Dropout`` registers no params/buffers).
        # Default 0.0 => byte-identical to the pre-dropout module. The live
        # probability is set post-build by ``stove.qformer.set_qformer_dropout``
        # (the version-agnostic seam), so callers need not thread it down.
        self.attn: nn.MultiheadAttention = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout: nn.Dropout = nn.Dropout(dropout)

    def forward(
        self,
        q_learn: torch.Tensor,  # (B, K, D)
        text: torch.Tensor,  # (B, L, D)
        text_attention_mask: torch.Tensor | None = None,  # (B, L), valid=True/1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return updated queries and text after one residual attention block.

        Args:
            q_learn (torch.Tensor): Learned queries with shape ``(B, K, D)``.
            text (torch.Tensor): Text features with shape ``(B, L, D)``.
            text_attention_mask (torch.Tensor | None): Optional ``(B, L)`` mask
                whose true/nonzero entries denote valid text tokens. Learned
                queries are always valid. ``None`` runs the unmasked attention
                path. An **all-valid** mask (no padding) is treated as ``None``
                (byte-exact, keeps the flash fast path). A mask that actually
                pads is unsupported under the flash-only scorer engine and raises.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Updated learned queries with
            shape ``(B, K, D)`` and text features with shape ``(B, L, D)``.

        Raises:
            ValueError: If ``text_attention_mask`` does not match ``(B, L)``.
            NotImplementedError: If ``text_attention_mask`` marks any padded
                (invalid) key -- the batched cross-prompt dummy-window path is
                intentionally unsupported under the flash-only scorer engine.
        """
        num_queries: int = q_learn.size(1)
        key_padding_mask: torch.Tensor | None = None  # (B, K + L)
        if text_attention_mask is not None:
            expected_shape: tuple[int, int] = (text.size(0), text.size(1))
            if tuple(text_attention_mask.shape) != expected_shape:
                raise ValueError(
                    "text_attention_mask must match the batched text shape "
                    f"(B, L)={expected_shape}; got "
                    f"{tuple(text_attention_mask.shape)}"
                )
            text_valid: torch.Tensor = text_attention_mask.to(
                device=text.device,
                dtype=torch.bool,
            )  # (B, L)
            query_valid: torch.Tensor = torch.ones(
                (text.size(0), num_queries),
                device=text.device,
                dtype=torch.bool,
            )  # (B, K)
            all_valid: torch.Tensor = torch.cat(
                [query_valid, text_valid],
                dim=1,
            )  # (B, K + L)
            # MultiheadAttention uses the inverse convention: True means that
            # a key is padding and must not participate in attention.
            key_padding_mask = ~all_valid
            # Uniform flash engine contract. The scorer runs this attention under
            # a flash-only SDPA context (see siglip2_tile), and flash rejects any
            # explicit mask. Every production caller scores a single prompt
            # (batch 1: M2.4, M2.1.2 v21d), so the mask is all-valid -- a no-op
            # that is mathematically identical to no mask -- which we drop to None
            # to keep the flash fast path (byte-exact, and identical to truncate).
            # A mask that actually pads (batched cross-prompt dummy windows) is
            # intentionally unsupported here: raise loudly so a future batched
            # caller resolves it deliberately (widen the SDPA backends or mask
            # explicitly) instead of hitting an opaque flash "No available kernel".
            if bool(key_padding_mask.any()):
                raise NotImplementedError(
                    "InstructionSelfAttn received a padded text mask (batched "
                    "cross-prompt dummy windows). The flash-only scorer engine "
                    "supports only single-prompt (batch-1) scoring, whose mask is "
                    "all-valid; the padded-mask path is unsupported. Widen the "
                    "SDPA backend allowlist in siglip2_tile (or mask explicitly) "
                    "before enabling batched multi-prompt scoring."
                )
            key_padding_mask = None

        # Concatenate -> pre-LN -> attention -> residual on the concat;
        # then split back into the two named slices.  Doing the residual
        # on the joined tensor keeps Q_learn' and text' aligned with the
        # un-normalised inputs.
        qt: torch.Tensor = torch.cat([q_learn, text], dim=1)  # (B, K + L, D)
        qt_norm: torch.Tensor = self.layer_norm(qt)  # (B, K + L, D)
        # need_weights=False -> fused SDPA (flash/mem-efficient); weights
        # discarded anyway, so output-equivalent.
        qt_out, _ = self.attn(
            qt_norm,
            qt_norm,
            qt_norm,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        qt = qt + self.dropout(qt_out)
        return qt[:, :num_queries], qt[:, num_queries:]
