# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former backbone v14: v7 layers + a post-PSA cross-cube temporal sublayer.

v14 keeps every v7 layer sub-module **verbatim and identically named**
(``instruction_self_attn``, ``instruction_ffn``, ``text_ffn``, ``group_cross_attn``,
``patch_self_attn``, ``group_ffn``) so a v13 checkpoint's backbone loads into v14's
backbone unchanged; the ONLY new state is ``layers.{i}.temporal.*`` (the
:class:`~stove.qformer._temporal_redundancy.TemporalRedundancyAttn` sublayer, applied
right after PSA per the M2.2 design). At init the temporal gates are zero, so the
backbone is exactly v7/v13.

The temporal sublayer needs the cube-axis factorization of the batch: the scorer is
fed the whole video as ``(B = n_cubes * tiles_per_frame, N, D)`` (cube-major,
tile-minor), which reshapes to ``(n_cubes, tiles_per_frame*N, D) = (C, M, D)`` --
the axis the temporal attention runs over. A running ``redundancy`` accumulator
``(B, N)`` is threaded through the layers (each temporal sublayer refines it and it
gates the next layer's history); the scorer adds the final ``redundancy`` to the
score. See ``stove/qformer_v14/_scorer.py`` and
``legacy/exprs/M2.2_temporal_redundancy/NOTES.md``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from stove.qformer._group_cross_attn import GroupCrossAttn
from stove.qformer._group_ffn import GroupFFN
from stove.qformer._instruction_self_attn import InstructionSelfAttn
from stove.qformer._patch_self_attn import PatchSelfAttn
from stove.qformer._queries import LearnedQueries
from stove.qformer._temporal_redundancy import TemporalRedundancyAttn
from stove.qformer_v2._ffn import InstructionFFN, TextFFN


class _QFormerLayerV14(nn.Module):
    """One v7 layer with a cross-cube temporal sublayer inserted after PSA.

    Sub-module names match ``_QFormerLayerV7`` exactly (so a v13 checkpoint loads
    verbatim); ``temporal`` is the only addition.

    Attributes:
        is_last (bool): Whether this is the terminal Q-Former layer.
        instruction_self_attn (InstructionSelfAttn): Joint query/text attention.
        instruction_ffn (InstructionFFN): Learned-query feed-forward block.
        text_ffn (TextFFN | None): Text feed-forward block (absent on the last layer).
        group_cross_attn (GroupCrossAttn): Group-to-query cross-attention.
        patch_self_attn (PatchSelfAttn | None): Optional spatial group self-attention.
        group_ffn (GroupFFN): Terminal per-group feed-forward block.
        temporal (TemporalRedundancyAttn): Post-PSA cross-cube redundancy sublayer.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        enable_patch_self_attn: bool,
        *,
        is_last: bool,
        w_past: int,
        w_future: int,
        fast: bool = False,
    ) -> None:
        """Initialize one v14 layer.

        Args:
            hidden_size (int): Feature width for all layer inputs.
            num_heads (int): Number of attention heads.
            enable_patch_self_attn (bool): Whether to enable group self-attention.
            is_last (bool): Whether this is the final layer.
            w_past (int): Temporal-window cubes backward.
            w_future (int): Temporal-window cubes forward (0 = causal).
            fast (bool): Use the optimized temporal forward (v15). Same params /
                math as v14; cheaper compute.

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
        self.text_ffn: TextFFN | None = None if is_last else TextFFN(hidden_size)
        self.group_cross_attn: GroupCrossAttn = GroupCrossAttn(hidden_size, num_heads)
        if enable_patch_self_attn:
            self.patch_self_attn: PatchSelfAttn | None = PatchSelfAttn(
                hidden_size,
                num_heads,
            )
        else:
            self.patch_self_attn = None
        self.group_ffn: GroupFFN = GroupFFN(hidden_size)
        self.temporal: TemporalRedundancyAttn = TemporalRedundancyAttn(
            hidden_size,
            w_past=w_past,
            w_future=w_future,
            fast=fast,
        )

    def forward(
        self,
        q_learn: torch.Tensor,  # (B, K, D)
        text: torch.Tensor,  # (B, L, D)
        groups: torch.Tensor,  # (B, N, D)  B = n_cubes * tiles_per_frame
        redundancy: torch.Tensor,  # (B, N)  running redundancy accumulator
        text_attention_mask: torch.Tensor | None,  # (B, L)
        *,
        n_cubes: int,
        tiles_per_frame: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return updated ``(q_learn, text, groups, redundancy)`` after one v14 layer.

        Mirrors ``_QFormerLayerV7.forward`` but, right after PSA and before
        ``group_ffn``, runs the cross-cube temporal sublayer over the cube axis.

        Args:
            q_learn (torch.Tensor): Learned queries ``(B, K, D)``.
            text (torch.Tensor): Text features ``(B, L, D)``.
            groups (torch.Tensor): Visual group features ``(B, N, D)``.
            redundancy (torch.Tensor): Running redundancy logit ``(B, N)``.
            text_attention_mask (torch.Tensor | None): Optional ``(B, L)`` text mask.
            n_cubes (int): Number of temporal cubes ``C`` (keyword-only).
            tiles_per_frame (int): Tiles per frame ``T`` (keyword-only); ``B==C*T``.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: Updated
            learned queries, text, visual groups, and redundancy.
        """
        q_learn, text = self.instruction_self_attn(q_learn, text, text_attention_mask)
        q_learn = self.instruction_ffn(q_learn)
        if self.text_ffn is not None:
            text = self.text_ffn(text)
        groups = self.group_cross_attn(groups, q_learn)
        if self.patch_self_attn is not None:
            groups = self.patch_self_attn(groups)
        # --- v14 cross-cube temporal sublayer (after PSA) ---
        # (B, N, D) -> (C, M=T*N, D) with C=n_cubes, T=tiles_per_frame (B = C*T,
        # cube-major/tile-minor). Redundancy likewise (B, N) -> (C, M).
        b, n, d = groups.shape
        g_cmd: torch.Tensor = groups.view(n_cubes, tiles_per_frame * n, d)  # (C, M, D)
        r_cm: torch.Tensor = redundancy.view(n_cubes, tiles_per_frame * n)  # (C, M)
        g_cmd, r_cm = self.temporal(g_cmd, r_cm)
        groups = g_cmd.reshape(b, n, d)  # (B, N, D)
        redundancy = r_cm.reshape(b, n)  # (B, N)
        # ----------------------------------------------------
        groups = self.group_ffn(groups)
        return q_learn, text, groups, redundancy


class QFormerBackboneV14(nn.Module):
    """v7 Q-Former backbone plus a per-layer post-PSA temporal sublayer.

    Signature extends ``QFormerBackboneV7`` with the cube-axis factorization
    (``n_cubes``, ``tiles_per_frame``) and returns a running ``redundancy`` term.

    Attributes:
        hidden_size (int): Feature width.
        num_layers (int): Number of Q-Former layers.
        num_heads (int): Number of attention heads.
        num_learned_queries (int): Number of learned instruction queries.
        enable_patch_self_attn (bool): Whether group self-attention is enabled.
        w_past (int): Temporal-window cubes backward.
        w_future (int): Temporal-window cubes forward.
        queries (LearnedQueries): Learned instruction-query parameters.
        layers (nn.ModuleList): Ordered v14 Q-Former layers.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_layers: int = 2,
        num_heads: int = 12,
        num_learned_queries: int = 32,
        enable_patch_self_attn: bool = False,
        w_past: int = 8,
        w_future: int = 0,
        fast: bool = False,
    ) -> None:
        """Initialize the v14 backbone.

        Args:
            hidden_size (int): Feature width.
            num_layers (int): Number of Q-Former layers.
            num_heads (int): Number of attention heads.
            num_learned_queries (int): Number of learned instruction queries.
            enable_patch_self_attn (bool): Whether to enable group attention.
            w_past (int): Temporal-window cubes backward.
            w_future (int): Temporal-window cubes forward (0 = causal).
            fast (bool): Use the optimized temporal forward (v15) in every layer.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_size: int = hidden_size
        self.num_layers: int = num_layers
        self.num_heads: int = num_heads
        self.num_learned_queries: int = num_learned_queries
        self.enable_patch_self_attn: bool = enable_patch_self_attn
        self.w_past: int = w_past
        self.w_future: int = w_future
        self.fast: bool = fast

        self.queries: LearnedQueries = LearnedQueries(num_learned_queries, hidden_size)
        self.layers: nn.ModuleList = nn.ModuleList(
            _QFormerLayerV14(
                hidden_size,
                num_heads,
                enable_patch_self_attn,
                is_last=(i == num_layers - 1),
                w_past=w_past,
                w_future=w_future,
                fast=fast,
            )
            for i in range(num_layers)
        )

    def forward(
        self,
        group_feats: torch.Tensor,  # (B, N, D)
        text_feats: torch.Tensor,  # (B, L, D)
        text_attention_mask: torch.Tensor | None = None,  # (B, L)
        *,
        n_cubes: int,
        tiles_per_frame: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(groups_out, residual_groups, redundancy)``.

        Only the batched ``(B, N, D)`` path is supported (the pruner always scores a
        whole video's cubes in one call).

        Args:
            group_feats (torch.Tensor): Visual groups ``(B, N, D)``, ``B``=cube-major
                / tile-minor.
            text_feats (torch.Tensor): Text features ``(B, L, D)``.
            text_attention_mask (torch.Tensor | None): Optional ``(B, L)`` mask.
            n_cubes (int): Number of temporal cubes (keyword-only).
            tiles_per_frame (int): Tiles per frame (keyword-only); ``B==n_cubes*T``.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Updated groups
            ``(B, N, D)``, residual (pre-backbone) groups ``(B, N, D)``, and the
            final redundancy logit ``(B, N)``.
        """
        groups: torch.Tensor = group_feats  # (B, N, D)
        text: torch.Tensor = text_feats  # (B, L, D)
        q_learn: torch.Tensor = self.queries(groups.size(0))  # (B, K, D)
        residual_groups: torch.Tensor = groups  # (B, N, D)
        redundancy: torch.Tensor = groups.new_zeros(groups.shape[:2])  # (B, N)
        for layer in self.layers:
            q_learn, text, groups, redundancy = layer(
                q_learn,
                text,
                groups,
                redundancy,
                text_attention_mask,
                n_cubes=n_cubes,
                tiles_per_frame=tiles_per_frame,
            )
        return groups, residual_groups, redundancy
