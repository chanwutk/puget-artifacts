"""Puget inference with optional temporal scoring."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .common._video import _TemporalPrunerBase, JointPrunerOutput, TemporalPrunerBatch
from ._branches import PugetBranches


@dataclass(frozen=True)
class FrameRelevanceOutput:
    """Separate unpooled spatial and temporal readouts.

    Attributes:
        spatial_logits (torch.Tensor): Original spatial logits ``(B,F,P)``.
        temporal_logits (torch.Tensor): Saved temporal-head logits ``(B,F)``.
    """

    spatial_logits: torch.Tensor  # (B,F,P)
    temporal_logits: torch.Tensor | None  # (B,F)


def probability_product_logits(
    spatial_logits: torch.Tensor, temporal_logits: torch.Tensor
) -> torch.Tensor:
    """Return logit(sigmoid(spatial) * sigmoid(temporal)) without saturation."""
    spatial, temporal = spatial_logits.float(), temporal_logits.float()
    return -torch.logaddexp(torch.logaddexp(-spatial, -temporal), -spatial - temporal)


class PugetPruner(nn.Module):
    """Run spatial scoring and optionally multiply by temporal probabilities."""

    def __init__(self, source: PugetBranches) -> None:
        super().__init__()
        self.source = source.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def frame_logits(self, batch: TemporalPrunerBatch) -> FrameRelevanceOutput:
        """Score spatial patches and, when enabled, temporal frames."""
        encoding, summaries, text = self.source._spatial_features_with_summaries(batch)
        spatial = self.source.spatial_head(encoding.original_patches, encoding.refined_patches)
        temporal = None
        if self.source.temporal_head is not None:
            timing = _TemporalPrunerBase._frame_timing(batch)
            states = self.source._temporal_from_summaries(timing, summaries, text)
            temporal = self.source.temporal_head(states)
        return FrameRelevanceOutput(spatial, temporal)

    @torch.no_grad()
    def forward(self, batch: TemporalPrunerBatch) -> JointPrunerOutput:
        """Multiply probabilities from independently pair-averaged readout logits.

        Args:
            batch (TemporalPrunerBatch): Existing complete two-frame cube inputs.

        Returns:
            JointPrunerOutput: Product cube logits and unchanged validity masks.
        """
        if batch.patch_mask.shape[1] < 2 or batch.patch_mask.shape[1] % 2:
            raise ValueError("Puget requires complete pairs of sampled frames")
        if self.source.adapter.assume_no_patch_padding and not bool(batch.patch_mask.all()):
            raise ValueError("This checkpoint requires unpadded frame and patch inputs")
        frames: FrameRelevanceOutput = self.frame_logits(batch)
        spatial: torch.Tensor  # (B,C,P)
        patch_mask: torch.Tensor  # (B,C,P)
        frame_scores = frames.spatial_logits
        if frames.temporal_logits is None:
            frame_scores = frame_scores.float()
        spatial, patch_mask = _TemporalPrunerBase._pool_patch_logits(frame_scores, batch.patch_mask)
        logits = spatial.float()
        if frames.temporal_logits is not None:
            temporal = frames.temporal_logits.reshape(
                frames.temporal_logits.shape[0], -1, 2
            ).mean(dim=-1)
            logits = probability_product_logits(
                spatial, temporal.unsqueeze(-1)
            ).masked_fill(~patch_mask, 0.0)
        valid_cube_mask: torch.Tensor = (
            batch.patch_mask.any(dim=-1)
            .reshape(batch.patch_mask.shape[0], -1, 2)  # (B,C)
            .all(dim=-1)
        )
        return JointPrunerOutput(logits, valid_cube_mask, patch_mask)
