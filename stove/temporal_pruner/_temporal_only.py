# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""M6.11 frame-relevance training beside an entirely frozen spatial path.

Reuse M6.9's summary taps and temporal reasoning, but never run the patch
scorer or scorer fusion. Shapes use B videos, F frames, P patches and H width.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ._activation_checkpointing import _checkpoint_module
from ._model import _TemporalPrunerBase, _Timing, EncodedText, TemporalPrunerBatch
from ._pooling import AttentionFrameSummary
from ._scorer_fusion import ScorerFusionTrainingPruner


@dataclass(frozen=True)
class TemporalFrameOutput:
    """Unpooled frame logits and their supervision mask.

    Attributes:
        temporal_logits (torch.Tensor): Raw relevance logits ``(B,F)``.
        valid_frame_mask (torch.Tensor): Real-frame validity ``(B,F)``.
    """

    temporal_logits: torch.Tensor  # (B,F)
    valid_frame_mask: torch.Tensor  # (B,F)


class TemporalOnlyPruner(nn.Module):
    """Train only temporal reasoning and its readout with frozen spatial taps.

    Attributes:
        source (ScorerFusionTrainingPruner): M6.9 components initialized from
            S1 or a trained spatial checkpoint, plus new temporal components.
    """

    def __init__(self, source: ScorerFusionTrainingPruner) -> None:
        """Take ownership of the source and freeze its unused fusion parameters.

        Args:
            source (ScorerFusionTrainingPruner): Fully constructed M6.9 source,
                with the desired mean or attention-summary operators.

        Returns:
            None.

        Requirements:
            Restore the selected spatial weights and tower suffixes before wrapping.
            The source constructor already freezes/evaluates the spatial adapter,
            both towers and spatial scorer. Device placement belongs to callers.
        """
        super().__init__()
        self.source: ScorerFusionTrainingPruner = source
        # These M6.9-only fusion weights are retained for state-dict reuse but
        # must not enter M6.11's optimizer or distributed unused-parameter set.
        self.source.temporal_norm.requires_grad_(False)
        self.source.temporal_projection.requires_grad_(False)
        self.train()

    def enable_activation_checkpointing(self) -> None:
        """Checkpoint only active trainable pooling and temporal operations.

        Returns:
            None.

        Requirements:
            Enable after choosing the poolers and before creating Trainer/DDP.
            Frozen spatial work is never recomputed by backward.
        """
        for pooler in self.source.summary_poolers:
            if isinstance(pooler, AttentionFrameSummary):
                _checkpoint_module(pooler)
        _checkpoint_module(self.source.temporal_prompt)
        for block in self.source.temporal_blocks:
            _checkpoint_module(block)

    def forward(self, batch: TemporalPrunerBatch) -> TemporalFrameOutput:
        """Predict every frame without running any part of the patch-score MLP.

        Args:
            batch (TemporalPrunerBatch): Existing cached tower states, masks and
                exact frame timestamps on the no-padding input contract.

        Returns:
            TemporalFrameOutput: Raw per-frame predictions and validity.

        Requirements:
            Supervise these logits against the Muse frame labels directly;
            do not average logits into cubes before calculating the loss.
            Temporal gradients reach learned summaries, never spatial inputs.
        """
        timing: _Timing = _TemporalPrunerBase._frame_timing(batch)
        summaries: tuple[torch.Tensor, ...]  # Each: (B,F,H)
        text: EncodedText
        # Drop the completed patch states before starting temporal execution.
        summaries, text = self.source._spatial_features_with_summaries(batch)[1:]
        temporal: torch.Tensor = self.source._temporal_from_summaries(  # (B,F,H)
            timing, summaries, text
        )
        logits: torch.Tensor = self.source.temporal_head(temporal)  # (B,F)
        return TemporalFrameOutput(logits, timing.valid_frame_mask)

    def forward_summaries(
        self,
        summaries: torch.Tensor,
        text: torch.Tensor,
        timestamps: torch.Tensor,
        valid_frame_mask: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> TemporalFrameOutput:
        """Run only temporal reasoning from frozen mean-summary cache outputs.

        Args:
            summaries (torch.Tensor): Frozen per-layer means ``(B,L,F,H)``.
            text (torch.Tensor): Complete frozen text-tower output ``(B,T,E)``.
            timestamps (torch.Tensor): Exact sampled seconds ``(B,F)``.
            valid_frame_mask (torch.Tensor): Real frames ``(B,F)``.
            text_mask (torch.Tensor): Real text tokens ``(B,T)``.
        Returns:
            TemporalFrameOutput: Unpooled frame predictions and validity.
        Requirements:
            Mean pooling, microbatch one, no frame/text padding, and authenticated
            caches from this model's frozen spatial checkpoint. Producers compact
            text once, preserving its native dtype. Inputs are detached and
            already on the caller's device. Attention pooling needs live patches.
        """
        timing: _Timing = _Timing(
            timestamps,
            valid_frame_mask,
            valid_frame_mask.reshape(valid_frame_mask.shape[0], -1, 2).all(-1),
        )
        encoded: EncodedText = EncodedText(text, text_mask, tuple(text.unbind(dim=0)))
        temporal: torch.Tensor = self.source._temporal_from_summaries(  # (B,F,H)
            timing, tuple(summaries.unbind(dim=1)), encoded
        )
        logits: torch.Tensor = self.source.temporal_head(temporal)  # (B,F)
        return TemporalFrameOutput(logits, valid_frame_mask)
