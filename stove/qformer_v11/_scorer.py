# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scorer v11: ``QFormerBackboneV7`` (per-frame) + two-frame ``ScoreHead2``.

v11 is the first M1.8 scorer that ingests a **Qwen temporal cube** -- both
frames of a ``temporal_patch_size=2`` pair -- and emits ONE score per patch
cube, matching how the pruner is actually attached to Qwen3.5-VL (where every
merged visual token spans 2 frames). v8 (and every earlier version) scores a
single frame; the eval adapter then scores both frames separately and late-pools
the logits (score_every_frame=True, the correct project-wide setting for v8), or
optionally the cube leader only (partner inherits) -- a legacy leader-only
ablation, not the default. v11 instead fuses the two frames *inside the head*.

Architecture (backbone REUSED verbatim from v7 -- only the head is new)::

    frames: (B, F=2, N, D)                      # two frames of each cube
      -> flatten frames into the batch dim -> (B*F, N, D)
      -> QFormerBackboneV7(., text_repeated, mask_repeated)   # per-frame
      -> (groups_out, residual_groups) each (B*F, N, D)
      -> reshape back to (B, F, N, D)
      -> ScoreHead2 concat([g0, r0, g1, r1]) -> MLP(4D->D->1)
      -> (B, N) per-cube logits

The backbone runs **per frame** (F is folded into the batch), so v11 reuses
v7's ``QFormerBackboneV7`` with no change; the only new module is
:class:`~stove.qformer._score_head.ScoreHead2`. See
``ScoreHead2.init_from_v8`` for the tied-half warm-start that makes v11
reproduce v8 on identical frames (the v11 pre-training / equivalence contract);
M2.4 later fine-tunes on real differing frames.

v12 is a thin alias of this class (see ``stove/qformer_v12``); it shares the
architecture and differs only in the training recipe (fresh vs warm-started).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from stove.qformer._score_head import ScoreHead2
from stove.qformer_v7._backbone import QFormerBackboneV7

# Number of frames per Qwen temporal cube (``temporal_patch_size=2``). v11's
# head is concat-over-frames, so this is fixed at 2.
FRAMES_PER_CUBE = 2


class QFormerScorerV11(nn.Module):
    """v7 Q-Former backbone (per-frame) plus a two-frame :class:`ScoreHead2`.

    Attributes:
        hidden_size (int): Feature width for text and visual groups.
        num_layers (int): Number of Q-Former layers.
        num_heads (int): Number of attention heads.
        num_learned_queries (int): Number of learned instruction queries.
        enable_patch_self_attn (bool): Whether group self-attention is enabled.
        backbone (QFormerBackboneV7): Head-free v7 Q-Former backbone (reused).
        score_head (ScoreHead2): Two-frame per-cube score head.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_layers: int = 2,
        num_heads: int = 12,
        num_learned_queries: int = 32,
        enable_patch_self_attn: bool = False,
    ) -> None:
        """Initialize the v11 two-frame scorer.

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

        self.backbone: QFormerBackboneV7 = QFormerBackboneV7(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            num_learned_queries=num_learned_queries,
            enable_patch_self_attn=enable_patch_self_attn,
        )
        self.score_head: ScoreHead2 = ScoreHead2(hidden_size)

    def forward_logits(
        self,
        group_feats: torch.Tensor,  # (F=2, N, D) -- one frame per row
        text_feats: torch.Tensor,  # (L, D)
        text_attention_mask: torch.Tensor | None = None,  # (L,), valid=True/1
    ) -> torch.Tensor:
        """Return ``(N,)`` per-cube pre-sigmoid logits for one sample.

        The frame axis ``F`` is folded into the backbone's batch dim, so the
        (shared) text features are broadcast to every frame.

        Args:
            group_feats (torch.Tensor): Per-frame visual groups shaped
                ``(F=2, N, D)``.
            text_feats (torch.Tensor): Text features shaped ``(L, D)``, shared
                across the cube's two frames.
            text_attention_mask (torch.Tensor | None): Optional ``(L,)`` mask;
                true/nonzero entries are valid tokens.

        Returns:
            torch.Tensor: Per-cube logits shaped ``(N,)``.
        """
        f: int = group_feats.shape[0]
        # Broadcast the single prompt to every frame (F becomes the batch dim).
        txt: torch.Tensor = text_feats.unsqueeze(0).expand(f, -1, -1)  # (F, L, D)
        mask: torch.Tensor | None = None
        if text_attention_mask is not None:
            mask = text_attention_mask.unsqueeze(0).expand(f, -1)  # (F, L)
        groups_out, residual_groups = self.backbone(group_feats, txt, mask)
        # (F, N, D) each -> ScoreHead2 treats dim 0 as the frame axis.
        return self.score_head.forward_logits(groups_out, residual_groups)  # (N,)

    def forward_logits_batched(
        self,
        group_feats: torch.Tensor,  # (B, F=2, N, D)
        text_feats: torch.Tensor,  # (B, L, D)
        text_attention_mask: torch.Tensor | None = None,  # (B, L), valid=True/1
    ) -> torch.Tensor:
        """Return ``(B, N)`` per-cube pre-sigmoid logits (batched).

        Folds the frame axis ``F`` into the batch so the backbone scores every
        frame independently in one forward, then :class:`ScoreHead2` fuses the
        two frames of each cube. Equivalent to looping :meth:`forward_logits`
        over the batch (the attentions are ``batch_first`` and never mix across
        the batch dim).

        Args:
            group_feats (torch.Tensor): Per-frame visual groups shaped
                ``(B, F=2, N, D)``.
            text_feats (torch.Tensor): Text features shaped ``(B, L, D)``, shared
                across each cube's two frames.
            text_attention_mask (torch.Tensor | None): Optional ``(B, L)`` mask;
                true/nonzero entries are valid tokens.

        Returns:
            torch.Tensor: Per-cube logits shaped ``(B, N)``.

        Raises:
            ValueError: If the frame axis is not exactly 2.
        """
        if group_feats.dim() != 4:
            raise ValueError(
                "QFormerScorerV11.forward_logits_batched expects (B, F, N, D); "
                f"got shape {tuple(group_feats.shape)}"
            )
        b, f, n, d = group_feats.shape
        if f != FRAMES_PER_CUBE:
            raise ValueError(
                f"v11 expects exactly {FRAMES_PER_CUBE} frames per cube; got F={f}"
            )
        # Fold frames into the batch: (B, F, N, D) -> (B*F, N, D). Text (and the
        # optional mask) are repeated PER FRAME so index alignment is
        # [b0f0, b0f1, b1f0, b1f1, ...] -- matching group_feats.reshape order.
        flat: torch.Tensor = group_feats.reshape(b * f, n, d)  # (B*F, N, D)
        txt: torch.Tensor = text_feats.repeat_interleave(f, dim=0)  # (B*F, L, D)
        mask: torch.Tensor | None = None
        if text_attention_mask is not None:
            mask = text_attention_mask.repeat_interleave(f, dim=0)  # (B*F, L)
        groups_out, residual_groups = self.backbone(flat, txt, mask)
        # (B*F, N, D) -> (B, F, N, D) so ScoreHead2 can pair the two frames.
        groups_out = groups_out.reshape(b, f, n, d)
        residual_groups = residual_groups.reshape(b, f, n, d)
        return self.score_head.forward_logits_batched(  # (B, N)
            groups_out,
            residual_groups,
        )

    def forward(
        self,
        group_feats: torch.Tensor,  # (F=2, N, D)
        text_feats: torch.Tensor,  # (L, D)
        text_attention_mask: torch.Tensor | None = None,  # (L,), valid=True/1
    ) -> torch.Tensor:
        """Return ``(N,)`` per-cube sigmoid scores for one sample."""
        return torch.sigmoid(
            self.forward_logits(group_feats, text_feats, text_attention_mask)
        )
