# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Linear temporal-cube frame merge (M1.8 v13): ``Linear(F*D -> D)`` over the
per-position concatenation of a cube's ``F`` frames.

This mirrors how Qwen2/2.5/3-VL fuse a temporal cube. Qwen's vision patch embed is
a single affine ``Conv3d`` whose kernel *equals* its stride
(``[temporal_patch_size, patch_size, patch_size]``), which -- because kernel ==
stride == the full patch block -- is *exactly* a linear map over the two frames'
pixels stacked in time (``W @ flatten([C, 2, P, P]) + b``); there is no attention,
gating, or nonlinearity. v13 does the same one level up in abstraction: it fuses
the two frames of a Qwen temporal cube (``temporal_patch_size=2``) over post-SigLIP
**group** features rather than raw pixels. Each patch position's ``F`` frame
features are concatenated and linearly projected back to ``D``, **before** the
(verbatim v8) Q-Former runs once on the fused result -- so the expensive core stays
frame-agnostic (it always sees ``N`` tokens, byte-identical to v8), and the whole
temporal structure is isolated in this one thin merge (as Qwen isolates it in the
patch embed).

The merge is "factorized" spatiotemporal fusion: it mixes over **time** here, then
the Q-Former's patch self-attention mixes over **space** downstream. Because the
projection is a general linear map (not a convex/softmax pool), after M2.4
fine-tuning it can represent not just averaging but **differencing / motion**
(``f0 - f1``) -- the useful temporal signal -- which a convex pool structurally
cannot.

:meth:`LinearFrameMerge.init_tied_identity` writes ``W = [ (1/F)*I ]xF``, ``b = 0``
so the merge starts as the per-frame **mean**: identical frames collapse to that
frame (reproducing v8, the v13 warm-start / equivalence contract at init) and
differing frames collapse to their mean. M2.4 then trains ``W`` into a real
temporal filter.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LinearFrameMerge(nn.Module):
    """Per-position linear merge of a temporal cube's ``F`` frames.

    Collapses group features shaped ``(..., F, N, D)`` (the frame axis is the one
    immediately before ``(N, D)``, i.e. ``dim=-3``) to ``(..., N, D)`` by, at each
    of the ``N`` patch positions, concatenating the ``F`` frames' ``D``-vectors in
    order ``[f0 ; f1 ; ...]`` and applying a single ``Linear(F*D -> D)``.

    The concat order (frame 0 block, then frame 1 block, ...) is load-bearing: it
    aligns each frame with its own ``D``-wide weight column block, so
    :meth:`init_tied_identity` is a clean per-frame block copy and untying the
    blocks (at M2.4) gives per-frame temporal weighting.

    Attributes:
        hidden_size (int): Feature width ``D`` of one frame's group feature.
        num_frames (int): Number of frames per cube ``F`` (2 for Qwen's
            ``temporal_patch_size=2``); fixes the projection's input width.
        proj (nn.Linear): The ``Linear(F*D -> D)`` merge projection.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_frames: int = 2,
        bias: bool = True,
    ) -> None:
        """Initialize the linear frame merge.

        Args:
            hidden_size (int): Feature width ``D`` of one frame's group feature.
            num_frames (int): Number of frames per cube ``F``; sets the projection
                input width to ``F*D``.
            bias (bool): Whether the merge projection has a bias term. Defaults to
                True to match qwen3-vl's patch-embed ``Conv3d(bias=True)`` (qwen2 /
                qwen2.5 use ``bias=False``).

        Returns:
            None.
        """
        super().__init__()
        self.hidden_size: int = hidden_size
        self.num_frames: int = num_frames
        # Linear over the per-position concatenation of the F frames. Weight shape
        # is (D, F*D); nn.Linear computes  y = x @ Wt + b  with x = [f0 ; f1 ; ...].
        self.proj: nn.Linear = nn.Linear(
            hidden_size * num_frames,
            hidden_size,
            bias=bias,
        )

    def forward(
        self,
        group_feats: torch.Tensor,  # (..., F, N, D)  frame axis at dim=-3
    ) -> torch.Tensor:
        """Merge a cube's frames: ``(..., F, N, D) -> (..., N, D)``.

        Handles both the single-sample ``(F, N, D) -> (N, D)`` and the batched
        ``(B, F, N, D) -> (B, N, D)`` shapes (the frame axis is ``dim=-3`` in both).

        Args:
            group_feats (torch.Tensor): Per-frame visual groups shaped
                ``(..., F, N, D)`` with the frame axis ``F`` immediately before
                ``(N, D)``.

        Returns:
            torch.Tensor: Per-cube merged groups shaped ``(..., N, D)``.

        Raises:
            ValueError: If the input is not 3-D or 4-D, or if the frame axis is not
                exactly ``num_frames``.
        """
        if group_feats.dim() not in (3, 4):
            raise ValueError(
                "LinearFrameMerge expects (F, N, D) or (B, F, N, D); "
                f"got shape {tuple(group_feats.shape)}"
            )
        f: int = group_feats.shape[-3]
        if f != self.num_frames:
            raise ValueError(
                f"LinearFrameMerge configured for {self.num_frames} frames per "
                f"cube; got F={f} (shape {tuple(group_feats.shape)})"
            )
        # (..., F, N, D) -> (..., N, F, D): move the frame axis next to D so the
        # row-major flatten below yields the [f0 ; f1 ; ...] column order.
        moved: torch.Tensor = group_feats.transpose(-3, -2)  # (..., N, F, D)
        # Flatten the trailing (F, D) into F*D. reshape() copies if the transpose
        # left the tensor non-contiguous.
        concat_shape = (*moved.shape[:-2], moved.shape[-2] * moved.shape[-1])
        concat: torch.Tensor = moved.reshape(concat_shape)  # (..., N, F*D)
        return self.proj(concat)  # (..., N, D)

    @torch.no_grad()
    def init_tied_identity(self) -> None:
        """Set the merge to the per-frame **mean** (the v8-reproducing init).

        Writes ``W = [ (1/F)*I | (1/F)*I | ... ]`` (``F`` identity blocks, each
        scaled by ``1/F``) and ``b = 0``. Then for concatenated frames
        ``[f0 ; f1 ; ...]`` the projection yields ``(1/F) * sum_f f_f`` -- the mean
        over frames. So identical frames collapse to that frame (reproducing v8)
        and differing frames collapse to their mean, both at init; M2.4 trains
        ``W`` away from this into a general linear temporal filter.

        Returns:
            None.
        """
        d: int = self.hidden_size
        f: int = self.num_frames
        eye: torch.Tensor = torch.eye(
            d,
            dtype=self.proj.weight.dtype,
            device=self.proj.weight.device,
        )  # (D, D)
        # W = [ (1/F)*I ] repeated F times along the input (column) axis -> (D, F*D).
        w: torch.Tensor = torch.cat([eye / f] * f, dim=1)  # (D, F*D)
        self.proj.weight.copy_(w)
        if self.proj.bias is not None:
            self.proj.bias.zero_()
