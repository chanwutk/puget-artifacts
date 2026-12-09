# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Step 4: per-group scalar score via MLP over ``concat([z_hat ; z_residual])``.

DESIGN (``stove/DESIGN.md`` Section 2.4, Step 4):

  Input : concat([ẑ_i ; z_i]) in R^(2D), where
            ẑ_i is the group feature after all Q-Former layers,
            z_i is the original residual group feature (pre-Q-Former).
  Op    : MLP(2D -> D -> 1), ReLU activation, sigmoid on output.
  Output: s_i in [0, 1] -- "is patch i relevant?"

The residual z_i in the concat is the load-bearing design choice:
even if the cross-attention is uninformative (e.g. group is clearly
blank background regardless of query), the raw visual feature still
reaches the score head.  Without it, an under-trained Q-Former could
silently drop all patches.

Only relative ranking matters for top-K, so sigmoid is mostly a
convenience -- it bounds outputs to a stable range and works with
existing ``BCEWithLogitsLoss``-style training objectives we may add
later.  For training Stage 1 (oracle), we'd want raw logits returned
here; that's a one-line change.
"""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn


class ScoreHead(nn.Module):
    """MLP(2D -> D -> 1) + sigmoid; returns one score per group."""

    def __init__(self, hidden_size: int = 768, dropout: float = 0.0) -> None:
        super().__init__()
        # Head regularization = dropout on the concatenated input features
        # (post-Q-Former || residual) BEFORE the MLP. It is placed on the INPUT
        # rather than between the two Linears on purpose: inserting inside the
        # Sequential would shift ``mlp.2`` -> ``mlp.3`` and break a strict
        # warm-start load of best.pt. An nn.Dropout registers no params, so this
        # adds no state_dict key and is byte-identical at p=0. The live value is
        # set post-build by ``stove.qformer.set_qformer_dropout``.
        self.dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward_logits(
        self,
        groups: torch.Tensor,  # (1, N, D) -- post-Q-Former
        residual_groups: torch.Tensor,  # (1, N, D) -- pre-Q-Former
    ) -> torch.Tensor:
        """Return ``(N,)`` per-group pre-sigmoid logits.

        Used by M1.8 training so the loss is ``BCEWithLogitsLoss`` on
        raw logits instead of ``BCELoss(sigmoid(x))`` (the latter is
        numerically unstable in mixed precision -- bf16 sigmoid
        saturates well before the cross-entropy gradient does).
        Inference path still uses :meth:`forward`.
        """
        concat = torch.cat([groups, residual_groups], dim=-1)  # (1, N, 2D)
        return self.mlp(self.dropout(concat)).squeeze(-1).squeeze(0)  # (N,)

    def forward_logits_batched(
        self,
        groups: torch.Tensor,  # (B, N, D) -- post-Q-Former
        residual_groups: torch.Tensor,  # (B, N, D) -- pre-Q-Former
    ) -> torch.Tensor:
        """Return ``(B, N)`` per-group pre-sigmoid logits (batched).

        Same math as :meth:`forward_logits`, but keeps the leading batch
        dim instead of squeezing it -- used by the batched Q-Former path
        (many tiles scored in one forward). Byte-identical to looping
        :meth:`forward_logits` over the batch, since the MLP is applied
        position-wise.
        """
        concat = torch.cat([groups, residual_groups], dim=-1)  # (B, N, 2D)
        return self.mlp(self.dropout(concat)).squeeze(-1)  # (B, N)

    def forward(
        self,
        groups: torch.Tensor,  # (1, N, D) -- post-Q-Former
        residual_groups: torch.Tensor,  # (1, N, D) -- pre-Q-Former
    ) -> torch.Tensor:
        """Return ``(N,)`` per-group sigmoid scores."""
        return torch.sigmoid(self.forward_logits(groups, residual_groups))


class ScoreHead2(nn.Module):
    """Two-frame score head: ``MLP(4D -> D -> 1)`` over ``concat`` of a cube's
    two frames; one score per patch cube (M1.8 v11 / v12).

    This is the temporal-pair analogue of :class:`ScoreHead`. Where
    :class:`ScoreHead` scores ONE frame from ``concat([z_hat ; z_residual])``
    in R^(2D), ``ScoreHead2`` scores a **Qwen temporal cube** (2 consecutive
    frames, ``temporal_patch_size=2``) from the two frames' features stacked
    on a frame axis ``F == 2``::

        Input : groups/residual shaped (B, F=2, N, D)
                (post-Q-Former group feature g_i + pre-Q-Former residual r_i,
                 one pair per frame i in {0, 1})
        Concat: [g0 ; r0 ; g1 ; r1] in R^(4D)  (frame-0 block then frame-1 block)
        Op    : MLP(4D -> D -> 1), ReLU activation
        Output: s in [0, 1] (or logits) -- one score for the whole cube patch.

    **Why concat over a symmetric pool (mean/max)?** Concat keeps a distinct
    learnable weight block per frame, so a later stage (M2.4 fine-tuning on
    REAL differing frames) can untie the two halves and learn per-frame
    temporal weighting. See :meth:`init_from_v8`: at init the two 2D halves
    are tied (each ``0.5 * W_v8``), so on IDENTICAL frames this head is
    algebraically equal to a v8 :class:`ScoreHead`; that is the pre-training /
    equivalence contract for v11.

    The concat column order ``[g0, r0, g1, r1]`` is load-bearing: it makes the
    frame-0 columns ``[0:2D]`` and the frame-1 columns ``[2D:4D]`` each align
    with v8's ``[groups ; residual]`` layout, so :meth:`init_from_v8` is a
    clean block copy.

    Attributes:
        dropout (nn.Dropout): Input dropout on the 4D concat (paramless; adds
            no state_dict key, so warm-start loads stay strict at ``p == 0``).
        mlp (nn.Sequential): ``Linear(4D -> D) -> ReLU -> Linear(D -> 1)``.
    """

    def __init__(self, hidden_size: int = 768, dropout: float = 0.0) -> None:
        """Initialize the two-frame score head.

        Args:
            hidden_size (int): Feature width ``D`` of one frame's group feature.
            dropout (float): Dropout probability on the concatenated 4D input.
                Placed on the INPUT (not between Linears) for the same
                warm-start-safety reason as :class:`ScoreHead` -- an
                ``nn.Dropout`` registers no params, so ``mlp.0`` / ``mlp.2``
                keep their indices and a strict load is byte-identical at
                ``p == 0``. Set live via ``stove.qformer.set_qformer_dropout``.

        Returns:
            None.
        """
        super().__init__()
        self.dropout: nn.Dropout = nn.Dropout(dropout)
        # First Linear is 4D-wide (two frames x [group ; residual]); the rest
        # matches ScoreHead so ``mlp.2`` warm-starts verbatim from v8.
        self.mlp: nn.Sequential = nn.Sequential(
            nn.Linear(hidden_size * 4, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    @staticmethod
    def _concat_frames(
        groups: torch.Tensor,  # (..., F, N, D)
        residual_groups: torch.Tensor,  # (..., F, N, D)
    ) -> torch.Tensor:
        """Concatenate a cube's two frames into ``[g0, r0, g1, r1]``.

        The frame axis is the one immediately before ``(N, D)`` (i.e. ``dim=-3``),
        so this works for both the single-sample ``(F, N, D)`` and batched
        ``(B, F, N, D)`` shapes.

        Args:
            groups (torch.Tensor): Post-Q-Former groups shaped ``(..., F, N, D)``
                with ``F == 2``.
            residual_groups (torch.Tensor): Pre-Q-Former residual groups shaped
                ``(..., F, N, D)`` with ``F == 2``.

        Returns:
            torch.Tensor: Concatenation ``[g0 ; r0 ; g1 ; r1]`` shaped
            ``(..., N, 4D)``.

        Raises:
            ValueError: If the frame axis is not exactly 2.
        """
        f: int = groups.shape[-3]
        if f != 2:
            raise ValueError(
                f"ScoreHead2 expects exactly 2 frames per cube (F==2); got F={f}"
            )
        # Split the frame axis, then concat [g0, r0, g1, r1] on the feature dim.
        g0 = groups[..., 0, :, :]  # (..., N, D)
        g1 = groups[..., 1, :, :]  # (..., N, D)
        r0 = residual_groups[..., 0, :, :]  # (..., N, D)
        r1 = residual_groups[..., 1, :, :]  # (..., N, D)
        return torch.cat([g0, r0, g1, r1], dim=-1)  # (..., N, 4D)

    def forward_logits(
        self,
        groups: torch.Tensor,  # (F=2, N, D) -- post-Q-Former, per frame
        residual_groups: torch.Tensor,  # (F=2, N, D) -- pre-Q-Former, per frame
    ) -> torch.Tensor:
        """Return ``(N,)`` per-cube pre-sigmoid logits for one sample.

        Single-sample twin of :meth:`forward_logits_batched`; see
        :class:`ScoreHead` for why the training loss consumes raw logits.

        Args:
            groups (torch.Tensor): Post-Q-Former groups shaped ``(2, N, D)``.
            residual_groups (torch.Tensor): Pre-Q-Former residual groups shaped
                ``(2, N, D)``.

        Returns:
            torch.Tensor: Per-cube logits shaped ``(N,)``.
        """
        concat = self._concat_frames(groups, residual_groups)  # (N, 4D)
        return self.mlp(self.dropout(concat)).squeeze(-1)  # (N,)

    def forward_logits_batched(
        self,
        groups: torch.Tensor,  # (B, F=2, N, D) -- post-Q-Former, per frame
        residual_groups: torch.Tensor,  # (B, F=2, N, D) -- pre-Q-Former, per frame
    ) -> torch.Tensor:
        """Return ``(B, N)`` per-cube pre-sigmoid logits (batched).

        Same math as :meth:`forward_logits`, keeping the leading batch dim.
        The MLP is applied position-wise, so this is equivalent to looping
        :meth:`forward_logits` over the batch.

        Args:
            groups (torch.Tensor): Post-Q-Former groups shaped ``(B, 2, N, D)``.
            residual_groups (torch.Tensor): Pre-Q-Former residual groups shaped
                ``(B, 2, N, D)``.

        Returns:
            torch.Tensor: Per-cube logits shaped ``(B, N)``.
        """
        concat = self._concat_frames(groups, residual_groups)  # (B, N, 4D)
        return self.mlp(self.dropout(concat)).squeeze(-1)  # (B, N)

    def forward(
        self,
        groups: torch.Tensor,  # (F=2, N, D) -- post-Q-Former
        residual_groups: torch.Tensor,  # (F=2, N, D) -- pre-Q-Former
    ) -> torch.Tensor:
        """Return ``(N,)`` per-cube sigmoid scores for one sample."""
        return torch.sigmoid(self.forward_logits(groups, residual_groups))

    @torch.no_grad()
    def init_from_v8(self, v8_head: ScoreHead) -> None:
        """Warm-start from a v8 :class:`ScoreHead` with tied 0.5/0.5 halves.

        Copies v8's ``MLP(2D -> D -> 1)`` into this head's ``MLP(4D -> D -> 1)``
        so that, on IDENTICAL frames (``g0 == g1``, ``r0 == r1``), the output is
        algebraically equal to v8::

            W_new = [ 0.5 * W_v8 | 0.5 * W_v8 ]     # (D, 4D)
            b_new = b_v8                            # (D,)   first-Linear bias
            mlp.2 = v8's mlp.2 verbatim             # (1, D) + (1,)

        On ``[g, r, g, r]`` the first Linear yields
        ``0.5*W_v8 @ [g,r] + 0.5*W_v8 @ [g,r] == W_v8 @ [g,r]`` (algebraically;
        numerically ``allclose`` within fp tolerance -- matmul rounding / cuBLAS
        K-tiling make it non-byte-exact, especially in bf16). The two halves get
        equal gradients under identical-frame training, so they stay tied
        through v11 pre-training; M2.4 unties them on real differing frames.

        Args:
            v8_head (ScoreHead): A source v8 score head whose ``mlp.0`` is
                ``Linear(2D, D)`` and ``mlp.2`` is ``Linear(D, 1)``.

        Returns:
            None.

        Raises:
            ValueError: If the source head's Linear widths don't match this
                head's ``hidden_size`` (a 2D->D first Linear feeding a 4D->D one).
        """
        # nn.Sequential.__getitem__ is typed as -> Module; cast to the concrete
        # Linear so pyright resolves .weight / .bias / .in_features.
        src0: nn.Linear = cast(nn.Linear, v8_head.mlp[0])  # Linear(2D, D)
        src2: nn.Linear = cast(nn.Linear, v8_head.mlp[2])  # Linear(D, 1)
        dst0: nn.Linear = cast(nn.Linear, self.mlp[0])  # Linear(4D, D)
        dst2: nn.Linear = cast(nn.Linear, self.mlp[2])  # Linear(D, 1)
        two_d: int = src0.in_features  # 2D
        four_d: int = dst0.in_features  # 4D
        if four_d != 2 * two_d:
            raise ValueError(
                "ScoreHead2.init_from_v8 shape mismatch: source first Linear is "
                f"{two_d}-wide (expect 2D) but this head's is {four_d}-wide "
                f"(expect 4D == 2 * 2D)."
            )
        # Tied halves: [0.5*W_v8 | 0.5*W_v8]. dst0.weight is (D, 4D); the two
        # 2D-wide column blocks each receive half of v8's (D, 2D) weight.
        half: torch.Tensor = (0.5 * src0.weight).to(dst0.weight.dtype)  # (D, 2D)
        dst0.weight[:, :two_d].copy_(half)
        dst0.weight[:, two_d:].copy_(half)
        dst0.bias.copy_(src0.bias)  # first-Linear bias unchanged (added once)
        # Second Linear (D -> 1) is identical in both heads -> copy verbatim.
        dst2.weight.copy_(src2.weight)
        dst2.bias.copy_(src2.bias)
