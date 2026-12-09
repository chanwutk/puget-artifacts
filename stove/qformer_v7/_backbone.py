# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former backbone v7: v2-style layer minus ``PostCrossFFN``.

Layout per layer (last-layer text_ffn omitted, same ``is_last`` skip
as v2)::

    q', t'  = instruction_self_attn(q, t)
    q'      = instruction_ffn(q')
    if not is_last:
        t' = text_ffn(t')
    groups  = group_cross_attn(groups, q')
    if patch_self_attn is not None:
        groups = patch_self_attn(groups)        # NO post_cross_ffn
    groups  = group_ffn(groups)

Compared to v2/v3/v4: the ``PostCrossFFN`` (the FFN that v2 added
between ``GroupCrossAttn`` and ``PatchSelfAttn``) is removed. v7 is
the experiment that asks: "does that single mid-layer FFN earn its
keep?" -- with PSA-on we'd previously add the FFN to enrich the
groups before the cross-group attention pass; v7 drops it and lets
the terminal ``GroupFFN`` do the per-group nonlinearity.

Everything else -- the instruction/text FFNs, the cross-attn, the
PSA module itself, the terminal GroupFFN, the ``is_last`` text_ffn
skip for DDP -- matches v2 verbatim. Imports are factored from v1
(non-FFN modules) and v2 (the FFN modules) so v7 carries no
duplicated implementation.

Pairs with SigLIP2-base-patch32-256 vision via
``qformer_version="v7"`` in ``M18ScorerConfig``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from stove.qformer._group_cross_attn import GroupCrossAttn
from stove.qformer._group_ffn import GroupFFN
from stove.qformer._instruction_self_attn import InstructionSelfAttn
from stove.qformer._patch_self_attn import PatchSelfAttn
from stove.qformer._queries import LearnedQueries
from stove.qformer_v2._ffn import InstructionFFN, TextFFN


class _QFormerLayerV7(nn.Module):
    """One v7 layer with the v2 ``post_cross_ffn`` removed.

    Attributes:
        is_last (bool): Whether this is the terminal Q-Former layer.
        instruction_self_attn (InstructionSelfAttn): Joint query/text attention.
        instruction_ffn (InstructionFFN): Learned-query feed-forward block.
        text_ffn (TextFFN | None): Text feed-forward block, absent on the last
            layer because its text output is discarded.
        group_cross_attn (GroupCrossAttn): Group-to-query cross-attention.
        patch_self_attn (PatchSelfAttn | None): Optional spatial group attention.
        group_ffn (GroupFFN): Terminal per-group feed-forward block.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        enable_patch_self_attn: bool,
        *,
        is_last: bool,
    ) -> None:
        """Initialize one v7 Q-Former layer.

        Args:
            hidden_size (int): Feature width for all layer inputs.
            num_heads (int): Number of attention heads.
            enable_patch_self_attn (bool): Whether to enable group self-attention.
            is_last (bool): Whether this is the final layer.

        Returns:
            None.
        """
        super().__init__()
        self.is_last: bool = is_last
        self.instruction_self_attn: InstructionSelfAttn = InstructionSelfAttn(
            hidden_size,
            num_heads,
        )
        self.instruction_ffn: InstructionFFN = InstructionFFN(hidden_size)
        # Same ``is_last`` reasoning as v2: last layer's text output is
        # discarded, so skip its text_ffn to keep DDP happy and the
        # state_dict clean.
        self.text_ffn: TextFFN | None = None if is_last else TextFFN(hidden_size)
        self.group_cross_attn: GroupCrossAttn = GroupCrossAttn(
            hidden_size,
            num_heads,
        )
        # NOTE: no PostCrossFFN here -- that's the v7 vs v2/v3/v4 delta.
        if enable_patch_self_attn:
            self.patch_self_attn: PatchSelfAttn | None = PatchSelfAttn(
                hidden_size,
                num_heads,
            )
        else:
            self.patch_self_attn = None
        self.group_ffn: GroupFFN = GroupFFN(hidden_size)

    def forward(
        self,
        q_learn: torch.Tensor,  # (B, K, D)
        text: torch.Tensor,  # (B, L, D)
        groups: torch.Tensor,  # (B, N, D)
        text_attention_mask: torch.Tensor | None = None,  # (B, L), valid=True/1
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return updated queries, text, and groups after one v7 layer.

        Args:
            q_learn (torch.Tensor): Learned queries shaped ``(B, K, D)``.
            text (torch.Tensor): Text features shaped ``(B, L, D)``.
            groups (torch.Tensor): Visual group features shaped ``(B, N, D)``.
            text_attention_mask (torch.Tensor | None): Optional ``(B, L)`` mask
                whose true/nonzero entries identify valid text tokens.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Updated learned
            queries, text features, and visual group features.
        """
        q_learn, text = self.instruction_self_attn(
            q_learn,
            text,
            text_attention_mask,
        )
        q_learn = self.instruction_ffn(q_learn)
        if self.text_ffn is not None:
            text = self.text_ffn(text)
        groups = self.group_cross_attn(groups, q_learn)
        if self.patch_self_attn is not None:
            groups = self.patch_self_attn(groups)
        groups = self.group_ffn(groups)
        return q_learn, text, groups


class QFormerBackboneV7(nn.Module):
    """Head-free v7 Q-Former: ``LearnedQueries`` + N_q v7 layers.

    Signature matches ``QFormerBackboneV2`` (and ``QFormerBackbone``)
    so ``M18Scorer`` can swap it in via its qformer_version dispatch.
    Attributes:
        hidden_size (int): Feature width for all inputs.
        num_layers (int): Number of Q-Former layers.
        num_heads (int): Number of attention heads.
        num_learned_queries (int): Number of learned instruction queries.
        enable_patch_self_attn (bool): Whether group self-attention is enabled.
        queries (LearnedQueries): Learned instruction-query parameters.
        layers (nn.ModuleList): Ordered v7 Q-Former layers.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_layers: int = 2,
        num_heads: int = 12,
        num_learned_queries: int = 32,
        enable_patch_self_attn: bool = False,
    ) -> None:
        """Initialize the v7 Q-Former backbone.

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

        self.queries: LearnedQueries = LearnedQueries(
            num_learned_queries,
            hidden_size,
        )
        self.layers: nn.ModuleList = nn.ModuleList(
            _QFormerLayerV7(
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
        text_attention_mask: torch.Tensor | None = None,  # (L,) or (B, L)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(groups_out, residual_groups)``.

        Accepts either ``(N, D)`` / ``(L, D)`` (per-sample, output
        ``(1, N, D)`` byte-identical to the original) or ``(B, N, D)``
        / ``(B, L, D)`` (batched, output ``(B, N, D)``). Attentions are
        ``batch_first`` and never mix across the batch dim, so the batched
        forward equals looping the per-sample forward.

        Args:
            group_feats (torch.Tensor): Visual groups shaped ``(N, D)`` or
                ``(B, N, D)``.
            text_feats (torch.Tensor): Text features shaped ``(L, D)`` or
                ``(B, L, D)``.
            text_attention_mask (torch.Tensor | None): Optional text-validity
                mask shaped ``(L,)`` for single-sample inputs or ``(B, L)`` for
                batched inputs. True/nonzero entries identify valid tokens.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Updated and residual visual
            groups, each shaped ``(B, N, D)``.

        Raises:
            ValueError: If single-sample features receive a non-vector mask.
        """
        groups: torch.Tensor
        text: torch.Tensor
        normalized_text_mask: torch.Tensor | None = text_attention_mask
        if group_feats.dim() == 2:
            groups = group_feats.unsqueeze(0)  # (1, N, D)
            text = text_feats.unsqueeze(0)  # (1, L, D)
            if normalized_text_mask is not None:
                if normalized_text_mask.dim() != 1:
                    raise ValueError(
                        "single-sample text_attention_mask must have shape "
                        f"(L,); got {tuple(normalized_text_mask.shape)}"
                    )
                normalized_text_mask = normalized_text_mask.unsqueeze(0)  # (1, L)
        else:
            groups = group_feats  # (B, N, D)
            text = text_feats  # (B, L, D)
        q_learn: torch.Tensor = self.queries(groups.size(0))  # (B, K, D)

        residual_groups: torch.Tensor = groups  # (B, N, D)

        for layer in self.layers:
            q_learn, text, groups = layer(
                q_learn,
                text,
                groups,
                normalized_text_mask,
            )

        return groups, residual_groups
