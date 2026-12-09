# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""M6.10: independent M6.9 readouts, combined as probability products.

The frozen spatial scorer and saved auxiliary temporal head stay unchanged.
Shapes use B videos, F frames, P patches and C = F / 2 two-frame cubes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from ._model import _TemporalPrunerBase, JointPrunerOutput, TemporalPrunerBatch
from ._scorer_fusion import ScorerFusionTrainingPruner


@dataclass(frozen=True)
class FrameRelevanceOutput:
    """Separate unpooled spatial and temporal readouts.

    Attributes:
        spatial_logits (torch.Tensor): Original spatial logits ``(B,F,P)``.
        temporal_logits (torch.Tensor): Saved temporal-head logits ``(B,F)``.
    """

    spatial_logits: torch.Tensor  # (B,F,P)
    temporal_logits: torch.Tensor  # (B,F)


def probability_product_logits(
    spatial_logits: torch.Tensor,
    temporal_logits: torch.Tensor,
    temporal_floor: float = 0.0,
) -> torch.Tensor:
    """Express ``sigmoid(S) * (floor + (1-floor) * sigmoid(T))`` as raw logits.

    Args:
        spatial_logits (torch.Tensor): Spatial cube-patch logits ``(B,C,P)``.
        temporal_logits (torch.Tensor): Temporal logits ``(B,C,1)`` for broadcast.
        temporal_floor (float): Temporal multiplier floor in [0,1]; zero is V1.

    Returns:
        torch.Tensor: FP32 product logits ``(B,C,P)``, without probability clipping.

    Requirements:
        The caller validates ``temporal_floor`` at initialization.
    """
    spatial: torch.Tensor = spatial_logits.float()  # (B,C,P)
    if temporal_floor == 1.0:
        return spatial
    temporal: torch.Tensor = temporal_logits.float()  # (B,C,1)
    if temporal_floor:
        # logit(f + (1-f)*sigmoid(T)) = log(f + exp(T)) - log(1-f).
        # Keep this in log space: sigmoid/logit would saturate for large logits.
        temporal = torch.logaddexp(
            temporal, torch.full_like(temporal, math.log(temporal_floor))
        ) - math.log1p(-temporal_floor)
    # Product odds = 1 / (exp(-spatial) + exp(-temporal) + exp(-spatial-temporal)).
    return -torch.logaddexp(torch.logaddexp(-spatial, -temporal), -spatial - temporal)


class SeparateProductPruner(nn.Module):
    """Reuse a restored M6.9 model without its scorer-fusion correction.

    Attributes:
        source (ScorerFusionTrainingPruner): Frozen transferred M6.9 model,
            including its trained auxiliary temporal head.
        temporal_floor (float): Minimum temporal probability multiplier.
    """

    def __init__(
        self, source: ScorerFusionTrainingPruner, temporal_floor: float = 0.0
    ) -> None:
        """Take ownership of the fully restored source and freeze all its weights.

        Args:
            source (ScorerFusionTrainingPruner): M6.9 model restored from a full
                training checkpoint, including the trained temporal readout.
            temporal_floor (float): Temporal multiplier floor in [0,1]; zero is V1.

        Returns:
            None.

        Raises:
            ValueError: The temporal floor lies outside [0,1] or is not finite.

        Requirements:
            Restore the source before construction. Its summary operators must
            match its checkpoint (mean for V5/V6, learned attention for V5q).
            The caller owns device placement and the existing no-padding inputs.
        """
        super().__init__()
        if not 0.0 <= temporal_floor <= 1.0:
            raise ValueError("temporal_floor must be in [0,1]")
        self.source: ScorerFusionTrainingPruner = source.requires_grad_(False)
        self.temporal_floor: float = temporal_floor
        self.eval()

    def train(self, mode: bool = True) -> SeparateProductPruner:
        """Keep the transferred source in eval mode even when an outer module trains.

        Args:
            mode (bool): Requested mode for this inference wrapper.

        Returns:
            SeparateProductPruner: This wrapper with source dropout disabled.
        """
        super().train(mode)
        self.source.eval()
        return self

    @torch.no_grad()
    def frame_logits(self, batch: TemporalPrunerBatch) -> FrameRelevanceOutput:
        """Score each patch and frame without using M6.9's fusion projection.

        Args:
            batch (TemporalPrunerBatch): The unchanged M6.9 cached/raw input batch.

        Returns:
            FrameRelevanceOutput: Original spatial and auxiliary temporal logits.

        Requirements:
            The source's complete two-frame cube, dtype, device, no-padding and
            exact frame-timestamp contracts hold. Temporal reasoning still uses
            the spatial path's per-layer summaries; the two paths are not two
            independent tower executions.
        """
        _, hidden, temporal = self.source._forward_states(batch)
        # hidden: (B,F,P,H_score); temporal: (B,F,H)
        return FrameRelevanceOutput(
            spatial_logits=self.source._score_hidden(hidden),
            temporal_logits=self.source.temporal_head(temporal),
        )

    @torch.no_grad()
    def forward(self, batch: TemporalPrunerBatch) -> JointPrunerOutput:
        """Multiply probabilities from independently pair-averaged readout logits.

        Args:
            batch (TemporalPrunerBatch): Existing complete two-frame cube inputs.

        Returns:
            JointPrunerOutput: Product cube logits and unchanged validity masks.
        """
        frames: FrameRelevanceOutput = self.frame_logits(batch)
        spatial: torch.Tensor  # (B,C,P)
        patch_mask: torch.Tensor  # (B,C,P)
        spatial, patch_mask = _TemporalPrunerBase._pool_patch_logits(
            frames.spatial_logits, batch.patch_mask
        )
        temporal: torch.Tensor = frames.temporal_logits.reshape(  # (B,C)
            frames.temporal_logits.shape[0], -1, 2
        ).mean(dim=-1)
        logits: torch.Tensor = probability_product_logits(  # (B,C,P)
            spatial, temporal.unsqueeze(-1), self.temporal_floor
        ).masked_fill(~patch_mask, 0.0)
        valid_cube_mask: torch.Tensor = (
            batch.patch_mask.any(dim=-1)
            .reshape(batch.patch_mask.shape[0], -1, 2)  # (B,C)
            .all(dim=-1)
        )
        return JointPrunerOutput(logits, valid_cube_mask, patch_mask)
