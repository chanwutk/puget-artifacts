# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former backbone v17: v7 layers + a per-layer temporal-context cross-attn.

v17 is the M2.2 *relevance* temporal pruner in its **interleaved** form. Where v16
enriches once (a single :class:`~stove.qformer._temporal_context.TemporalContextAttn`
between the vision tower and the Q-Former), v17 inserts one such sublayer **inside
every Q-Former layer, right before that layer's patch->query cross-attention**
(``group_cross_attn``). So at each depth the patches first gather same-position
temporal context from their history window, then attend to the (text-conditioned)
learned queries -- the query sees temporally-enriched patches at *every* layer, on
the increasingly query-conditioned features.

This is the relevance analogue of v14 (which put a *redundancy* sublayer after PSA):
same per-layer cube-axis wiring, but the sublayer is a context enrichment placed
before the cross-attention, and there is **no** redundancy accumulator -- v17 only
reshapes the feature stream, it emits no extra scalar.

Every v7 layer sub-module keeps its verbatim name (``instruction_self_attn``,
``instruction_ffn``, ``text_ffn``, ``group_cross_attn``, ``patch_self_attn``,
``group_ffn``) so a v13 checkpoint's backbone loads into v17's backbone unchanged; the
ONLY new state is ``layers.{i}.temporal.*``. At init each temporal gate is zero, so
the backbone is exactly v7/v13.

The temporal sublayer needs the cube-axis factorization of the batch: the scorer is
fed the whole video as ``(B = n_cubes * tiles_per_frame, N, D)`` (cube-major,
tile-minor), which reshapes to ``(n_cubes, tiles_per_frame*N, D) = (C, M, D)`` -- the
axis the temporal attention runs over. See ``stove/qformer_v17/_scorer.py`` and
``legacy/exprs/M2.2_temporal_redundancy/REPORT.md`` (v16/v17 section).
"""

from __future__ import annotations

from functools import partial
from typing import cast

import torch
import torch.nn as nn
import torch.utils.checkpoint  # per-layer checkpointing (hi-res training)

from stove.qformer._group_cross_attn import GroupCrossAttn
from stove.qformer._group_ffn import GroupFFN
from stove.qformer._instruction_self_attn import InstructionSelfAttn
from stove.qformer._patch_self_attn import PatchSelfAttn
from stove.qformer._queries import LearnedQueries
from stove.qformer._temporal_context import TemporalContextAttn
from stove.qformer_v2._ffn import InstructionFFN, TextFFN


class _QFormerLayerV17(nn.Module):
    """One v7 layer with a temporal-context sublayer inserted before cross-attention.

    Sub-module names match ``_QFormerLayerV7`` exactly (so a v13 checkpoint loads
    verbatim); ``temporal`` is the only addition, and it runs on the groups *before*
    ``group_cross_attn``.

    Attributes:
        is_last (bool): Whether this is the terminal Q-Former layer.
        instruction_self_attn (InstructionSelfAttn): Joint query/text attention.
        instruction_ffn (InstructionFFN): Learned-query feed-forward block.
        text_ffn (TextFFN | None): Text feed-forward block (absent on the last layer).
        temporal (TemporalContextAttn): Pre-cross-attn cross-cube context sublayer.
        group_cross_attn (GroupCrossAttn): Group-to-query cross-attention.
        patch_self_attn (PatchSelfAttn | None): Optional spatial group self-attention.
        group_ffn (GroupFFN): Terminal per-group feed-forward block.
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
    ) -> None:
        """Initialize one v17 layer.

        Args:
            hidden_size (int): Feature width for all layer inputs.
            num_heads (int): Number of attention heads.
            enable_patch_self_attn (bool): Whether to enable group self-attention.
            is_last (bool): Whether this is the final layer.
            w_past (int): Temporal-window cubes backward.
            w_future (int): Temporal-window cubes forward (0 = causal).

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
        # Temporal-context enrichment, applied to the groups BEFORE group_cross_attn.
        self.temporal: TemporalContextAttn = TemporalContextAttn(
            hidden_size,
            w_past=w_past,
            w_future=w_future,
        )
        self.group_cross_attn: GroupCrossAttn = GroupCrossAttn(hidden_size, num_heads)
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
        groups: torch.Tensor,  # (B, N, D)  B = n_cubes * tiles_per_frame
        text_attention_mask: torch.Tensor | None,  # (B, L)
        *,
        n_cubes: int,
        tiles_per_frame: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return updated ``(q_learn, text, groups)`` after one v17 layer.

        Mirrors ``_QFormerLayerV7.forward`` but, right before ``group_cross_attn``,
        runs the cross-cube temporal-context sublayer over the cube axis so the
        patches are temporally enriched before they attend to the queries.

        Args:
            q_learn (torch.Tensor): Learned queries ``(B, K, D)``.
            text (torch.Tensor): Text features ``(B, L, D)``.
            groups (torch.Tensor): Visual group features ``(B, N, D)``.
            text_attention_mask (torch.Tensor | None): Optional ``(B, L)`` text mask.
            n_cubes (int): Number of temporal cubes ``C`` (keyword-only).
            tiles_per_frame (int): Tiles per frame ``T`` (keyword-only); ``B==C*T``.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Updated learned queries,
            text, and visual groups.
        """
        q_learn, text = self.instruction_self_attn(q_learn, text, text_attention_mask)
        q_learn = self.instruction_ffn(q_learn)
        if self.text_ffn is not None:
            text = self.text_ffn(text)
        # --- v17 cross-cube temporal-context sublayer (BEFORE the query cross-attn) ---
        # (B, N, D) -> (C, M=T*N, D) with C=n_cubes, T=tiles_per_frame (B = C*T,
        # cube-major/tile-minor); enrich over the cube axis, then reshape back.
        b, n, d = groups.shape
        g_cmd: torch.Tensor = groups.view(n_cubes, tiles_per_frame * n, d)  # (C, M, D)
        g_cmd = self.temporal(g_cmd)
        groups = g_cmd.reshape(b, n, d)  # (B, N, D)
        # ----------------------------------------------------------------------------
        groups = self.group_cross_attn(groups, q_learn)
        if self.patch_self_attn is not None:
            groups = self.patch_self_attn(groups)
        groups = self.group_ffn(groups)
        return q_learn, text, groups


class QFormerBackboneV17(nn.Module):
    """v7 Q-Former backbone plus a per-layer pre-cross-attn temporal-context sublayer.

    Signature extends ``QFormerBackboneV7`` with the cube-axis factorization
    (``n_cubes``, ``tiles_per_frame``). Unlike v14 it returns no redundancy term --
    v17 only enriches the feature stream.

    Attributes:
        hidden_size (int): Feature width.
        num_layers (int): Number of Q-Former layers.
        num_heads (int): Number of attention heads.
        num_learned_queries (int): Number of learned instruction queries.
        enable_patch_self_attn (bool): Whether group self-attention is enabled.
        w_past (int): Temporal-window cubes backward.
        w_future (int): Temporal-window cubes forward.
        queries (LearnedQueries): Learned instruction-query parameters.
        layers (nn.ModuleList): Ordered v17 Q-Former layers.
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
    ) -> None:
        """Initialize the v17 backbone.

        Args:
            hidden_size (int): Feature width.
            num_layers (int): Number of Q-Former layers.
            num_heads (int): Number of attention heads.
            num_learned_queries (int): Number of learned instruction queries.
            enable_patch_self_attn (bool): Whether to enable group attention.
            w_past (int): Temporal-window cubes backward.
            w_future (int): Temporal-window cubes forward (0 = causal).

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

        self.queries: LearnedQueries = LearnedQueries(num_learned_queries, hidden_size)
        self.layers: nn.ModuleList = nn.ModuleList(
            _QFormerLayerV17(
                hidden_size,
                num_heads,
                enable_patch_self_attn,
                is_last=(i == num_layers - 1),
                w_past=w_past,
                w_future=w_future,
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(groups_out, residual_groups)``.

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
            tuple[torch.Tensor, torch.Tensor]: Updated groups ``(B, N, D)`` and the
            residual (pre-backbone) groups ``(B, N, D)``.
        """
        groups: torch.Tensor = group_feats  # (B, N, D)
        text: torch.Tensor = text_feats  # (B, L, D)
        q_learn: torch.Tensor = self.queries(groups.size(0))  # (B, K, D)
        residual_groups: torch.Tensor = groups  # (B, N, D)
        # Gradient-checkpoint EACH layer when training. v17 cannot be tile-chunked
        # the way v13/v15 are -- its temporal sublayer is interleaved per layer, so
        # every layer needs the whole cube axis and a chunk may not span one. The
        # available lever is therefore depth, not batch: checkpointing per layer
        # retains only the layer boundaries instead of every sublayer activation,
        # which is what makes the trainable backbone fit at v5 native geometry
        # (unchunked it holds ~137 GiB and OOMs in the group FFN). Numerically
        # neutral -- identical math, recomputed in backward -- and skipped entirely
        # when frozen (Stage-1 / inference), where there is no graph to trade away.
        use_ckpt: bool = torch.is_grad_enabled() and any(
            p.requires_grad for p in self.parameters()
        )
        for layer in self.layers:
            if use_ckpt:
                q_learn, text, groups = cast(
                    "tuple[torch.Tensor, torch.Tensor, torch.Tensor]",
                    torch.utils.checkpoint.checkpoint(
                        partial(
                            layer,
                            n_cubes=n_cubes,
                            tiles_per_frame=tiles_per_frame,
                        ),
                        q_learn,
                        text,
                        groups,
                        text_attention_mask,
                        use_reentrant=False,
                    ),
                )
            else:
                q_learn, text, groups = layer(
                    q_learn,
                    text,
                    groups,
                    text_attention_mask,
                    n_cubes=n_cubes,
                    tiles_per_frame=tiles_per_frame,
                )
        return groups, residual_groups
