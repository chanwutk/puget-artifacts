# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""SiglipBaseScorer -- pure-cosine pruner baseline.

See ``stove.base_siglip.__init__`` for the design rationale.

This module is intentionally a thin nn.Module: it doesn't own
``build_vision`` / ``build_text`` / ``unfreeze_*`` / caching --
those concerns live in the experiment-level model wrapper
(see ``exprs/M1.8_pruner_train/model.py``'s ``M18Scorer``, which is
where stage-aware unfreeze + warm-start + cache plumbing belong).

What this owns:

  * ``text_proj``: ``Linear(768 -> 768)`` initialised as identity.
    Trainable in every stage.
  * ``forward_logits(group_feats, text_pooled)``: cosine similarity
    per group token against the projected text vector. Returns raw
    cosine (range -1..1) -- the training loop wraps it with
    BCEWithLogitsLoss, matching v1/v2.

Why init text_proj as identity:
  At stage-1 cold-start, identity makes the model literally evaluate
  to "SigLIP zero-shot cosine score on each group token". If the
  training data + objective are well-aligned with what SigLIP already
  encodes, the loss starts low and improves; otherwise the projection
  has clear room to grow. This also makes a stage-1 epoch-0 val
  metric directly interpretable as the zero-shot baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SiglipBaseScorerConfig:
    hidden_size: int = 768  # SigLIP-base visual + text both 768-d.
    init_text_proj_identity: bool = True


class SiglipBaseScorer(nn.Module):
    """Cosine-similarity scorer.

    Input shapes:
      * ``group_feats``: ``(N_groups, D)`` -- per-group visual tokens
        (after 2x2 pool); D = hidden_size.
      * ``text_pooled``: ``(D,)`` -- one text vector per prompt (from
        SigLIP text encoder's pooler output).

    Output: ``(N_groups,)`` raw cosines used as BCE logits.

    Cosine similarity bounded in [-1, 1] is a non-standard "logit"
    range, but BCEWithLogitsLoss handles arbitrary real inputs and
    the resulting loss + gradient still descends. The model can also
    be trained on a temperature-scaled cosine (e.g. ``tau * cosine``
    with tau learnable) for a steeper sigmoid -- omitted here to keep
    "pure cosine" the controlled comparison.
    """

    def __init__(self, config: SiglipBaseScorerConfig | None = None) -> None:
        super().__init__()
        cfg = config or SiglipBaseScorerConfig()
        self.config = cfg

        self.text_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        if cfg.init_text_proj_identity:
            # Identity init: at stage-1 epoch-0 the model evaluates to
            # vanilla SigLIP cosine, giving an interpretable zero-shot
            # starting point.
            nn.init.eye_(self.text_proj.weight)
            nn.init.zeros_(self.text_proj.bias)

    def forward_logits(
        self,
        group_feats: torch.Tensor,  # (N, D)
        text_pooled: torch.Tensor,  # (D,)
    ) -> torch.Tensor:
        """Return ``(N,)`` per-group cosine-similarity logits."""
        # Project text first so the proj's grad doesn't depend on N.
        text_p = self.text_proj(text_pooled)  # (D,)
        # Pre-normalise both sides for cosine; eps guards against any
        # zero-norm group token (shouldn't happen post-LN, but cheap).
        g = F.normalize(group_feats, dim=-1, eps=1e-6)  # (N, D)
        t = F.normalize(text_p, dim=-1, eps=1e-6)  # (D,)
        # (N, D) @ (D,) -> (N,)
        return g @ t

    def forward_logits_batched(
        self,
        group_feats: torch.Tensor,  # (B, N, D)
        text_pooled: torch.Tensor,  # (B, D)
    ) -> torch.Tensor:
        """Return ``(B, N)`` per-group cosine-similarity logits (batched).

        Equivalent to stacking :meth:`forward_logits` over the batch;
        the projection + cosine are position-wise, so one vectorized
        einsum replaces a per-sample Python loop.
        """
        text_p = self.text_proj(text_pooled)  # (B, D)
        g = F.normalize(group_feats, dim=-1, eps=1e-6)  # (B, N, D)
        t = F.normalize(text_p, dim=-1, eps=1e-6)  # (B, D)
        return torch.einsum("bnd,bd->bn", g, t)  # (B, N)

    def forward(
        self,
        group_feats: torch.Tensor,
        text_pooled: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``(N,)`` per-group sigmoid scores in [0, 1]."""
        return torch.sigmoid(self.forward_logits(group_feats, text_pooled))
