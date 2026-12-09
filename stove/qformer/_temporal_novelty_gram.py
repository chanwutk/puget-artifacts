# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Training-free temporal novelty via iterated Gram projection (M2.2 v19).

A **parameter-free** measure of how much of each patch is *not* already provided by
the novelty of its prior cubes. Unlike v14/v15/v18 -- which learn the attention that
decides "how much of this history is in me" -- this module computes that quantity
exactly, in closed form, so it needs **no attention, no projections, and no training
at all**. It runs on a deployed v8/v13 checkpoint as-is.

Definition. With ``n_j`` the novelty of prior cube ``j`` (same tile + position) and
``N = [n_j]`` the window's novelty as a basis, the redundancy of ``f`` is its
orthogonal projection onto that basis' span, and the novelty is what is left::

    r = Proj_span{n_j}(f)      n = f - r      (n is orthogonal to the span)

The projection coefficients are the ridge least-squares solution of the normal
equations, iterated so a collapsed predecessor drops out of the basis (the cascade)::

    n = f
    repeat K:
        N     = gather(n)                    # (C,M,W,D) prior novelty, self excluded
        N_hat = normalize(N)                 # unit directions; a collapsed n_j -> 0
        G     = N_hat^T N_hat                # (C,M,W,W) Gram: how the basis overlaps
        b     = N_hat^T f                    # (C,M,W)   how f aligns with each
        alpha = solve(G + ridge*I, b)        # exact coefficients (an 8x8 solve)
        r     = sum(alpha * N_hat)
        n     = f - r
    novelty_fraction = ||n|| / ||f||         # (C,M) in [0, 1]

**Why the basis is normalized.** Scaling a basis vector does not change the span, so
normalizing changes nothing mathematically -- but it makes ``diag(G) == 1`` for every
live direction, so ``ridge`` becomes a **scale-free absolute number** rather than
something that must track the feature magnitude. A collapsed novelty normalizes to
``0``, giving a zero row/column in ``G`` and a zero entry in ``b``, so the solve
assigns it coefficient ``0`` and it contributes nothing -- exactly the desired "a
frame that added nothing cannot explain anything" behaviour, with no special case.

**Why the ridge is harmless here.** ``G`` is singular precisely when the history is
redundant (collinear or collapsed directions) -- the common case -- so a ridge is
required. In the *learned* heads that would be a hyperparameter on multi-hour training
runs; here everything is training-free, so ``ridge`` is an inference knob that costs
one eval to sweep. It also bounds the output: a perfectly redundant patch bottoms out
at ``novelty_fraction ~ ridge/(1+ridge)`` instead of ``0``, which keeps the caller's
``log`` finite.

``0 <= ||n|| <= ||f||`` always: ``alpha = 0`` is feasible for the ridge objective, so
the fit can never be worse than not subtracting at all. The returned fraction is
therefore in ``[0, 1]`` -- ``1`` = wholly novel (nothing in history explains it),
``~0`` = wholly redundant.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from stove.qformer._temporal_window import gather_temporal_window


class TemporalNoveltyGram(nn.Module):
    """Parameter-free per-patch temporal novelty fraction (M2.2 v19).

    Registers **no parameters and no buffers**, so a scorer using it keeps a
    ``state_dict`` identical to its spatial-only base -- nothing to train, nothing to
    convert beyond the version tag.

    Operates on cube features laid out as ``(C, M, D)``: ``C`` the temporal cube axis,
    ``M`` the independent (tile, group-position) sequences, ``D`` the feature width.

    Attributes:
        w_past (int): History cubes backward in the window.
        w_future (int): Cubes forward in the window (0 = causal).
        num_iters (int): Gram-projection iterations ``K`` (the cascade depth).
        ridge (float): Ridge added to the Gram diagonal; scale-free because the basis
            is normalized. Also floors the novelty fraction at ~``ridge/(1+ridge)``.
        eps (float): Guard for the ``||n|| / ||f||`` division on all-zero features.
    """

    def __init__(
        self,
        w_past: int = 8,
        w_future: int = 0,
        num_iters: int = 8,
        ridge: float = 1e-2,
        eps: float = 1e-6,
    ) -> None:
        """Initialize the training-free novelty estimator.

        Args:
            w_past (int): History cubes backward in the sliding window.
            w_future (int): Cubes forward in the window (0 = causal).
            num_iters (int): Gram-projection iterations ``K``.
            ridge (float): Ridge on the (normalized) Gram diagonal; must be > 0.
            eps (float): Division guard for the novelty fraction.

        Returns:
            None.

        Raises:
            ValueError: If the window or iteration count is negative, or ridge <= 0.
        """
        super().__init__()
        if w_past < 0 or w_future < 0 or num_iters < 0:
            raise ValueError(
                "w_past/w_future/num_iters must be non-negative; got "
                f"{w_past}, {w_future}, {num_iters}"
            )
        if ridge <= 0.0:
            raise ValueError(
                f"ridge must be positive (the Gram is singular); got {ridge}"
            )
        self.w_past: int = w_past
        self.w_future: int = w_future
        self.num_iters: int = num_iters
        self.ridge: float = ridge
        self.eps: float = eps

    def forward(
        self,
        groups: torch.Tensor,  # (C, M, D) -- per-cube features
    ) -> torch.Tensor:
        """Return the per-patch novelty fraction ``||f - r|| / ||f||``.

        Args:
            groups (torch.Tensor): Cube features ``(C, M, D)``.

        Returns:
            torch.Tensor: Novelty fraction ``(C, M)`` in ``[0, 1]``; all-ones when the
            window / cube axis / iteration count is degenerate (nothing can be
            redundant without history).
        """
        c, m, _d = groups.shape
        if self.w_past + self.w_future == 0 or c == 1 or self.num_iters == 0:
            # No temporal neighbours -> nothing can be explained -> wholly novel.
            return groups.new_ones((c, m))

        f: torch.Tensor = groups  # (C, M, D)
        f_norm: torch.Tensor = f.norm(dim=-1)  # (C, M)
        w_total: int = self.w_past + self.w_future
        eye: torch.Tensor = torch.eye(w_total, dtype=f.dtype, device=f.device)
        n: torch.Tensor = f  # novelty estimate; everything is novel before any pass

        for _ in range(self.num_iters):
            keys, valid = gather_temporal_window(n, self.w_past, self.w_future)
            #   keys: (C, M, W, D) prior novelty, valid: (C, W)
            # Out-of-range slots gather zero padding already; mask explicitly so the
            # intent is on the page (a zero column contributes nothing to G or b).
            keys = keys * valid[:, None, :, None].to(keys.dtype)
            # Normalize the basis: the span is unchanged, but diag(G) == 1 for live
            # directions, which makes `ridge` a scale-free absolute number.
            basis: torch.Tensor = F.normalize(keys, dim=-1)  # (C, M, W, D)

            gram: torch.Tensor = torch.einsum(
                "cmwd,cmvd->cmwv", basis, basis
            )  # (C, M, W, W)
            rhs: torch.Tensor = torch.einsum("cmwd,cmd->cmw", basis, f)  # (C, M, W)
            alpha: torch.Tensor = torch.linalg.solve(
                gram + self.ridge * eye, rhs.unsqueeze(-1)
            ).squeeze(
                -1
            )  # (C, M, W)
            r: torch.Tensor = torch.einsum(
                "cmw,cmwd->cmd", alpha, basis
            )  # (C, M, D) -- the projection of f onto span{n_j}
            n = f - r

        return n.norm(dim=-1) / (f_norm + self.eps)  # (C, M) in [0, 1]
