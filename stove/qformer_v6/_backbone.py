# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former backbone v6: v2-style layout with shifted windowed PSA.

v6 is structurally identical to v2 except for the PSA module:

  * v2: full ``PatchSelfAttn`` (global O(N^2) attention over 64 groups).
  * v6: ``PatchSelfAttnWindowed4x4Shifted`` (4x4 windows; alternate
        layers shift the partition by half-window with wrap-around).

Everything else -- InstructionSelfAttn, InstructionFFN, TextFFN,
GroupCrossAttn, PostCrossFFN, GroupFFN, the ``is_last`` text_ffn skip --
is inherited verbatim from v2.

Like v3+, v6 pairs with SigLIP2-base-patch32-256 vision (64 patch
tokens, no 2x2 pool). The windowed PSA assumes the 64 groups are
laid out row-major on an 8x8 spatial grid, which is the native
SigLIP2-patch32 geometry.
"""

from typing import Optional

import torch
import torch.nn as nn

from stove.qformer._group_cross_attn import GroupCrossAttn
from stove.qformer._group_ffn import GroupFFN
from stove.qformer._instruction_self_attn import InstructionSelfAttn
from stove.qformer._queries import LearnedQueries
from stove.qformer_v2._ffn import InstructionFFN, PostCrossFFN, TextFFN
from stove.qformer_v6._windowed_psa import PatchSelfAttnWindowed4x4Shifted


class _QFormerLayerV6(nn.Module):
    """One v6 layer. Same as ``_QFormerLayerV2`` but PSA is windowed+shifted.

    ``layer_idx`` decides the shift: even-index layers use the
    unshifted partition, odd-index layers use the wrap-around shifted
    partition. With the default 2 qformer layers, this means layer 0
    is unshifted, layer 1 is shifted -- exactly one alternation,
    which is the minimum needed for cross-window information flow.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        enable_patch_self_attn: bool,
        *,
        is_last: bool,
        layer_idx: int,
    ) -> None:
        super().__init__()
        self.is_last = is_last
        self.layer_idx = layer_idx
        self.instruction_self_attn = InstructionSelfAttn(hidden_size, num_heads)
        self.instruction_ffn = InstructionFFN(hidden_size)
        self.text_ffn: Optional[TextFFN] = None if is_last else TextFFN(hidden_size)
        self.group_cross_attn = GroupCrossAttn(hidden_size, num_heads)
        if enable_patch_self_attn:
            self.post_cross_ffn: Optional[PostCrossFFN] = PostCrossFFN(hidden_size)
            self.patch_self_attn: Optional[PatchSelfAttnWindowed4x4Shifted] = (
                PatchSelfAttnWindowed4x4Shifted(
                    hidden_size,
                    num_heads,
                    shift=(layer_idx % 2 == 1),
                )
            )
        else:
            self.post_cross_ffn = None
            self.patch_self_attn = None
        self.group_ffn = GroupFFN(hidden_size)

    def forward(
        self,
        q_learn: torch.Tensor,  # (1, K, D)
        text: torch.Tensor,  # (1, L, D)
        groups: torch.Tensor,  # (1, N, D) -- N=64, 8x8 spatial
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return updated ``(q_learn, text, groups)`` after one v6 layer."""
        q_learn, text = self.instruction_self_attn(q_learn, text)
        q_learn = self.instruction_ffn(q_learn)
        if self.text_ffn is not None:
            text = self.text_ffn(text)
        groups = self.group_cross_attn(groups, q_learn)
        if self.patch_self_attn is not None:
            assert self.post_cross_ffn is not None
            groups = self.post_cross_ffn(groups)
            groups = self.patch_self_attn(groups)
        groups = self.group_ffn(groups)
        return q_learn, text, groups


class QFormerBackboneV6(nn.Module):
    """Head-free Q-Former v6: queries + N_q v6 layers.

    Signature matches ``QFormerBackboneV2`` (and ``QFormerBackbone``)
    so ``M18Scorer`` can swap it in via its three-way dispatch.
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
            _QFormerLayerV6(
                hidden_size,
                num_heads,
                enable_patch_self_attn,
                is_last=(i == num_layers - 1),
                layer_idx=i,
            )
            for i in range(num_layers)
        )

    def forward(
        self,
        group_feats: torch.Tensor,  # (N, D) or (B, N, D)
        text_feats: torch.Tensor,  # (L, D) or (B, L, D)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(groups_out, residual_groups)``.

        Accepts either ``(N, D)`` / ``(L, D)`` (per-sample, output
        ``(1, N, D)`` byte-identical to the original) or ``(B, N, D)``
        / ``(B, L, D)`` (batched, output ``(B, N, D)``). Attentions are
        ``batch_first`` and never mix across the batch dim; the windowed
        PSA reshapes the spatial dim per sample independently so the
        batched forward equals looping the per-sample forward.
        """
        if group_feats.dim() == 2:
            groups = group_feats.unsqueeze(0)  # (1, N, D)
            text = text_feats.unsqueeze(0)  # (1, L, D)
        else:
            groups = group_feats  # (B, N, D)
            text = text_feats  # (B, L, D)
        q_learn = self.queries(groups.size(0))  # (B, K, D)

        residual_groups = groups

        for layer in self.layers:
            q_learn, text, groups = layer(q_learn, text, groups)

        return groups, residual_groups
