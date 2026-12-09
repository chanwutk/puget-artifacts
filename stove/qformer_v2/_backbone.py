# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former backbone v2: every attention is followed by a residual FFN.

v1 (``stove.qformer._backbone``) layered as

    InstructionSelfAttn -> GroupCrossAttn -> [PatchSelfAttn?] -> GroupFFN

which leaves the q_learn / text path with self-attention but **no FFN**
between layers. Stacking N copies of attention-without-FFN is mostly
linear (softmax + LN are nonlinear but the value-token combination is
still convex), capping the per-channel mixing capacity of the query
update (the "missing FFN after ``instruction_self_attn``" M1.10
follow-up).

v2 follows the standard BLIP-2 / BERT convention -- every attention
output gets a position-wise FFN with pre-LN and residual:

    InstructionSelfAttn -> InstructionFFN(q_learn) + TextFFN(text)
        -> GroupCrossAttn -> [PostCrossFFN -> PatchSelfAttn]?
        -> GroupFFN

The PostCrossFFN only fires when ``enable_patch_self_attn`` is true
(otherwise the terminal ``GroupFFN`` already follows the cross-attn
directly, and adding a redundant FFN would just be extra params and
identical math).

Modules NOT touched by v2 -- ``LearnedQueries``, ``InstructionSelfAttn``,
``GroupCrossAttn``, ``PatchSelfAttn``, ``GroupFFN``, ``ScoreHead`` --
are imported directly from ``stove.qformer`` (the v1 package) rather
than duplicated. This keeps v2 to just the deltas: the new FFN
classes in ``_ffn.py`` and the new layer/backbone in this file.

Backbone output is unchanged: ``(groups_out, residual_groups)``.
Downstream heads (``ScoreHead``) work without modification.
"""

from typing import Optional

import torch
import torch.nn as nn

from stove.qformer._group_cross_attn import GroupCrossAttn
from stove.qformer._group_ffn import GroupFFN
from stove.qformer._instruction_self_attn import InstructionSelfAttn
from stove.qformer._patch_self_attn import PatchSelfAttn
from stove.qformer._queries import LearnedQueries
from stove.qformer_v2._ffn import InstructionFFN, PostCrossFFN, TextFFN


class _QFormerLayerV2(nn.Module):
    """One v2 layer.

    Layout (last-layer text_ffn omitted -- see ``is_last`` below)::

        q', t'  = instruction_self_attn(q, t)
        q'      = instruction_ffn(q')
        if not is_last:
            t' = text_ffn(t')
        groups  = group_cross_attn(groups, q')
        if patch_self_attn is not None:
            groups = post_cross_ffn(groups)
            groups = patch_self_attn(groups)
        groups  = group_ffn(groups)

    Why ``is_last``: the per-layer ``text`` output is consumed only by
    the NEXT layer's ``instruction_self_attn``. At the LAST layer,
    ``text`` is discarded -- so the last layer's ``text_ffn`` produces
    a tensor that never reaches the loss, leaving its parameters
    without gradients. DDP refuses to reduce unused params and crashes
    with "Expected to have finished reduction in the prior iteration
    before starting a new one". We skip constructing ``text_ffn``
    entirely at the last layer so the state_dict is also clean.

    The last layer's ``instruction_ffn`` IS still needed -- its output
    feeds ``group_cross_attn(groups, q_learn)`` in the same layer.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        enable_patch_self_attn: bool,
        *,
        is_last: bool,
    ) -> None:
        super().__init__()
        self.is_last = is_last
        self.instruction_self_attn = InstructionSelfAttn(hidden_size, num_heads)
        self.instruction_ffn = InstructionFFN(hidden_size)
        # text_ffn omitted at the last layer -- see class docstring.
        self.text_ffn: Optional[TextFFN] = None if is_last else TextFFN(hidden_size)
        self.group_cross_attn = GroupCrossAttn(hidden_size, num_heads)
        # post_cross_ffn + patch_self_attn either both exist or both
        # don't -- keeping them coupled so the state_dict structure
        # matches whichever ``enable_patch_self_attn`` was set at build.
        if enable_patch_self_attn:
            self.post_cross_ffn: Optional[PostCrossFFN] = PostCrossFFN(hidden_size)
            self.patch_self_attn: Optional[PatchSelfAttn] = PatchSelfAttn(
                hidden_size,
                num_heads,
            )
        else:
            self.post_cross_ffn = None
            self.patch_self_attn = None
        self.group_ffn = GroupFFN(hidden_size)

    def forward(
        self,
        q_learn: torch.Tensor,  # (1, K, D)
        text: torch.Tensor,  # (1, L, D)
        groups: torch.Tensor,  # (1, N, D)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return updated ``(q_learn, text, groups)`` after one v2 layer."""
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


class QFormerBackboneV2(nn.Module):
    """Head-free Q-Former v2: ``LearnedQueries`` + N_q v2 layers.

    Signature matches ``stove.qformer.QFormerBackbone`` so callers
    (``QFormerScorerV2`` in this same package, ``M18Scorer`` in
    ``exprs/M1.8_pruner_train/model.py``) only need to swap the import.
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
            _QFormerLayerV2(
                hidden_size,
                num_heads,
                enable_patch_self_attn,
                is_last=(i == num_layers - 1),
            )
            for i in range(num_layers)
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

        residual_groups = groups

        for layer in self.layers:
            q_learn, text, groups = layer(q_learn, text, groups)

        return groups, residual_groups
