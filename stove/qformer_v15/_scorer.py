# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scorer v15: C2 lean cross-cube temporal-redundancy (post-backbone).

v15 is the M2.2 lean redundancy pruner (design family "C2"; see
``legacy/exprs/M2.2_temporal_redundancy/REPORT.md``). It reuses **v13's** per-cube
encoding (``LinearFrameMerge`` fuses each Qwen temporal cube's 2 frames into one
``(N, D)``),
the **plain v7 backbone**, and **v8's** ``ScoreHead`` -- then, on the *final*
Q-Former features, runs a single post-backbone
:class:`~stove.qformer._temporal_redundancy_c2.TemporalRedundancyC2` head that
subtracts each patch's redundant content before the (reused) score head::

    merged      = LinearFrameMerge(cube)                 # (B, N, D)  (v13)
    groups_out, residual = QFormerBackboneV7(merged, ...) # plain v7 backbone
    f_adj       = groups_out - gate * r                  # C2: iterated vector residual
    logit       = ScoreHead(f_adj, residual)             # v8 head, REUSED

C2 runs **after** the backbone, so ``f`` is a fixed snapshot with no cross-layer
drift -- the ``f - r`` subtraction is always well-defined (this is why C2 is
post-backbone rather than interleaved; the REPORT's "interleaving trade-off" and
"7+1" notes cover why the interleaved variants collapse back to this). The ``K``
inner iterations resolve the redundancy cascade on that snapshot.

Warm-start / equivalence: the C2 head's ``gate`` is zero-init, so ``f_adj == f`` and
**v15 == v13 == v8 (spatial-only) at init** -- the task's ``alpha=1`` baseline. M2.2
trains the head (differentiable top-K + STE); no per-patch redundancy label is
needed.

**Note:** v15 previously meant "v14 with the optimized (fast) forward". That
architecture-identical speed variant was a measured wash and has been retired; v15 is
now the distinct C2 design above (different parameters -- ``redundancy.{q_proj,
k_proj, gate}`` -- so v15 checkpoints are NOT interchangeable with v14).

The batched forward needs the cube-axis factorization ``(n_cubes, tiles_per_frame)``
(``B == n_cubes * tiles_per_frame``, cube-major / tile-minor) so the C2 head can run
over the cube axis; the eval adapter and trainer pass it. v15 requires exactly 2
frames per cube (like v11/v12/v13/v14).
"""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn
import torch.utils.checkpoint  # per-chunk backbone checkpointing (hi-res training)

from stove.qformer._frame_merge import LinearFrameMerge
from stove.qformer._score_head import ScoreHead
from stove.qformer._temporal_redundancy_c2 import TemporalRedundancyC2
from stove.qformer_v7._backbone import QFormerBackboneV7

# Frames per Qwen temporal cube (``temporal_patch_size=2``); fixes the merge width.
FRAMES_PER_CUBE = 2
# Default number of C2 inner residual iterations (K). K=8 gives strong cascade
# refinement (8 windowed attentions post-backbone, ~v14's temporal cost); lower it
# to trade refinement for speed.
NUM_ITERS = 8


class QFormerScorerV15(nn.Module):
    """v13 merge + plain v7 backbone + v8 ``ScoreHead`` + a post-backbone C2 head.

    Attributes:
        hidden_size (int): Feature width.
        num_layers (int): Number of Q-Former layers.
        num_heads (int): Number of attention heads.
        num_learned_queries (int): Number of learned instruction queries.
        enable_patch_self_attn (bool): Whether group self-attention is enabled.
        w_past (int): C2 temporal-window cubes backward.
        w_future (int): C2 temporal-window cubes forward (0 = causal).
        num_iters (int): C2 inner residual iterations ``K``.
        merge (LinearFrameMerge): v13 per-cube 2-frame linear merge.
        backbone (QFormerBackboneV7): Plain v7 Q-Former backbone (reused).
        score_head (ScoreHead): v8 single-frame per-group score head (reused).
        redundancy (TemporalRedundancyC2): Post-backbone C2 redundancy head.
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
        num_iters: int = NUM_ITERS,
    ) -> None:
        """Initialize the v15 (C2) scorer.

        Args:
            hidden_size (int): Feature width.
            num_layers (int): Number of Q-Former layers.
            num_heads (int): Number of attention heads.
            num_learned_queries (int): Number of learned instruction queries.
            enable_patch_self_attn (bool): Whether to enable group attention.
            w_past (int): C2 temporal-window cubes backward.
            w_future (int): C2 temporal-window cubes forward (0 = causal).
            num_iters (int): C2 inner residual iterations ``K``.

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
        self.num_iters: int = num_iters

        self.merge: LinearFrameMerge = LinearFrameMerge(
            hidden_size,
            num_frames=FRAMES_PER_CUBE,
        )
        self.backbone: QFormerBackboneV7 = QFormerBackboneV7(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            num_learned_queries=num_learned_queries,
            enable_patch_self_attn=enable_patch_self_attn,
        )
        self.score_head: ScoreHead = ScoreHead(hidden_size)
        self.redundancy: TemporalRedundancyC2 = TemporalRedundancyC2(
            hidden_size,
            w_past=w_past,
            w_future=w_future,
            num_iters=num_iters,
        )

    def forward_logits_batched(
        self,
        group_feats: torch.Tensor,  # (B, F=2, N, D)  B = n_cubes * tiles_per_frame
        text_feats: torch.Tensor,  # (B, L, D)
        text_attention_mask: torch.Tensor | None = None,  # (B, L)
        *,
        n_cubes: int,
        tiles_per_frame: int,
        tile_chunk: int | None = None,
    ) -> torch.Tensor:
        """Return ``(B, N)`` per-cube pre-sigmoid logits (batched).

        Merges each cube's 2 frames, runs the plain v7 backbone, then subtracts the
        C2 redundancy residual from the final features (over the cube axis) before the
        score head.

        Args:
            group_feats (torch.Tensor): Per-frame visual groups ``(B, F=2, N, D)``.
            text_feats (torch.Tensor): Text features ``(B, L, D)``.
            text_attention_mask (torch.Tensor | None): Optional ``(B, L)`` mask.
            n_cubes (int): Number of temporal cubes (keyword-only).
            tiles_per_frame (int): Tiles per frame (keyword-only); ``B==n_cubes*T``.
            tile_chunk (int | None): Tiles per chunk for the merge+backbone pass
                (keyword-only). ``None`` / ``>= B`` runs the whole batch at once,
                byte-identical to the pre-chunking path. See
                :meth:`_encode_tiles` for why chunking here is exact even though
                the C2 head needs the whole cube axis.

        Returns:
            torch.Tensor: Per-cube logits ``(B, N)``.

        Raises:
            ValueError: If the input is not 4-D, or ``B != n_cubes*tiles_per_frame``.
        """
        if group_feats.dim() != 4:
            raise ValueError(
                "QFormerScorerV15.forward_logits_batched expects (B, F, N, D); "
                f"got shape {tuple(group_feats.shape)}"
            )
        b: int = group_feats.shape[0]
        if b != n_cubes * tiles_per_frame:
            raise ValueError(
                f"batch {b} != n_cubes*tiles_per_frame "
                f"({n_cubes}*{tiles_per_frame}={n_cubes * tiles_per_frame})"
            )
        groups_out, residual_groups = self._encode_tiles(
            group_feats,
            text_feats,
            text_attention_mask,
            tile_chunk,
        )  # each (B, N, D)
        # (B, N, D) -> (C, M=T*N, D) with C=n_cubes, T=tiles_per_frame (cube-major /
        # tile-minor). Run the C2 head over the cube axis, then reshape back.
        _b, n, d = groups_out.shape
        g_cmd: torch.Tensor = groups_out.view(
            n_cubes, tiles_per_frame * n, d
        )  # (C,M,D)
        g_cmd = self.redundancy(g_cmd)  # (C, M, D) = f - gate*r
        groups_adj: torch.Tensor = g_cmd.reshape(_b, n, d)  # (B, N, D)
        return self.score_head.forward_logits_batched(  # (B, N)
            groups_adj,
            residual_groups,
        )

    def _trainable(self) -> bool:
        """Whether any parameter of this scorer currently requires grad.

        Gates per-chunk gradient checkpointing: with the Q-Former frozen
        (Stage-1, or any inference path) there is no graph to trade away, so
        recomputing would be pure overhead.

        Returns:
            bool: True when at least one parameter requires grad.
        """
        return any(p.requires_grad for p in self.parameters())

    def _encode_tiles(
        self,
        group_feats: torch.Tensor,  # (B, F=2, N, D)
        text_feats: torch.Tensor,  # (B, L, D)
        text_attention_mask: torch.Tensor | None,  # (B, L)
        tile_chunk: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run frame-merge + the v7 backbone, optionally chunked over tiles.

        This is the memory fix for v15 Stage-2 at native resolution. The whole
        scorer cannot be tile-chunked by the caller -- ``siglip2_tile._score_all``
        forces one batch for every cross-cube head, because the C2 head's sliding
        window spans the cube axis. But that exclusion is coarser than it needs to
        be: only :attr:`redundancy` needs all cubes present. ``merge`` and the v7
        backbone are **per-tile independent** -- no v7 sublayer mixes across the
        batch axis (``instruction_self_attn`` / ``group_cross_attn`` are
        per-sample, ``patch_self_attn`` mixes across ``N`` within a sample, and
        ``group_ffn`` is pointwise) -- so slicing ``B`` here and concatenating is
        exact.

        Without this, the trainable backbone retains its activation graph over all
        ``B`` tiles at once (~137 GiB at v5 native geometry, versus the ~91 GiB
        already measured at 512f/1080p), which OOMs a single H200 before the C2
        head ever runs. Chunking with per-chunk gradient checkpointing retains
        only each chunk's inputs/outputs, matching what v13 -- the same backbone,
        chunked by the caller -- already does successfully.

        Args:
            group_feats (torch.Tensor): Per-frame visual groups ``(B, F=2, N, D)``.
            text_feats (torch.Tensor): Text features ``(B, L, D)``.
            text_attention_mask (torch.Tensor | None): Optional ``(B, L)`` mask.
            tile_chunk (int | None): Tiles per chunk; ``None``, non-positive, or
                ``>= B`` runs one whole-batch pass (byte-identical to the
                unchunked path).

        Returns:
            tuple[torch.Tensor, torch.Tensor]: ``groups_out`` and
            ``residual_groups``, each ``(B, N, D)``.
        """

        def body(
            gf: torch.Tensor, tf: torch.Tensor, tm: torch.Tensor | None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Merge one tile slice and run it through the backbone."""
            return self.backbone(self.merge(gf), tf, tm)

        b: int = group_feats.shape[0]
        if tile_chunk is None or tile_chunk <= 0 or tile_chunk >= b:
            return body(group_feats, text_feats, text_attention_mask)

        # Checkpoint only when there is actually a graph to discard.
        use_ckpt: bool = torch.is_grad_enabled() and self._trainable()
        outs: list[torch.Tensor] = []
        resids: list[torch.Tensor] = []
        for lo in range(0, b, tile_chunk):
            hi: int = min(lo + tile_chunk, b)
            gf_c: torch.Tensor = group_feats[lo:hi]  # (c, F, N, D)
            tf_c: torch.Tensor = text_feats[lo:hi]  # (c, L, D)
            tm_c: torch.Tensor | None = (
                None if text_attention_mask is None else text_attention_mask[lo:hi]
            )
            if use_ckpt:
                go_c, rg_c = cast(
                    "tuple[torch.Tensor, torch.Tensor]",
                    torch.utils.checkpoint.checkpoint(
                        body, gf_c, tf_c, tm_c, use_reentrant=False
                    ),
                )
            else:
                go_c, rg_c = body(gf_c, tf_c, tm_c)
            outs.append(go_c)
            resids.append(rg_c)
        return torch.cat(outs, dim=0), torch.cat(resids, dim=0)

    def forward_logits(
        self,
        group_feats: torch.Tensor,  # (F=2, N, D)
        text_feats: torch.Tensor,  # (L, D)
        text_attention_mask: torch.Tensor | None = None,  # (L,)
    ) -> torch.Tensor:
        """Return ``(N,)`` logits for one cube (C2 short-circuits at ``n_cubes=1``).

        A single sample has no cube neighbours, so the C2 head is a no-op
        (``n_cubes=1`` -> ``C==1``); this exists for API parity with v11/v13/v14.

        Args:
            group_feats (torch.Tensor): Per-frame groups ``(F=2, N, D)``.
            text_feats (torch.Tensor): Text features ``(L, D)``.
            text_attention_mask (torch.Tensor | None): Optional ``(L,)`` mask.

        Returns:
            torch.Tensor: Per-cube logits ``(N,)``.
        """
        gb: torch.Tensor = group_feats.unsqueeze(0)  # (1, F, N, D)
        tb: torch.Tensor = text_feats.unsqueeze(0)  # (1, L, D)
        mb: torch.Tensor | None = (
            None if text_attention_mask is None else text_attention_mask.unsqueeze(0)
        )
        out: torch.Tensor = self.forward_logits_batched(
            gb,
            tb,
            mb,
            n_cubes=1,
            tiles_per_frame=1,
        )  # (1, N)
        return out.squeeze(0)  # (N,)

    def forward(
        self,
        group_feats: torch.Tensor,  # (F=2, N, D)
        text_feats: torch.Tensor,  # (L, D)
        text_attention_mask: torch.Tensor | None = None,  # (L,)
    ) -> torch.Tensor:
        """Return ``(N,)`` per-cube sigmoid scores for one cube."""
        return torch.sigmoid(
            self.forward_logits(group_feats, text_feats, text_attention_mask)
        )
