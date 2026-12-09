# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reusable temporal-pruner tensor primitives with explicit shape contracts."""

from __future__ import annotations

from ._activation_checkpointing import (
    ACTIVATION_CHECKPOINTING_POLICY,
    enable_temporal_pruner_activation_checkpointing,
)
from ._blocks import TemporalBlock
from ._fusion import TwoFrameLinearFusion
from ._gate import ChannelResidualGate
from ._heads import TemporalRelevanceHead
from ._m41 import (
    build_m41_inference_pruner,
    build_m41_temporal_pruner,
    M41PatchScoreHead,
    M41SpatialPrunerAdapter,
    M41TemporalPromptEncoder,
)
from ._model import (
    AddbackCadence,
    EncodedText,
    EveryLayerAddbackPruner,
    EveryLayerAddbackTrainingPruner,
    IdentityTextTail,
    JointPrunerOutput,
    OneTimeAddbackPruner,
    OneTimeAddbackTrainingPruner,
    PatchScoreHead,
    SpatialEncoding,
    SpatialPrunerAdapter,
    TemporalPromptEncoder,
    TemporalPrunerBatch,
    TrainingPrunerOutput,
)
from ._pooling import masked_frame_mean_pool
from ._position import LearnedNormalizedPosition1D
from ._rope import ContinuousTimeRoPE
from ._separate_product import FrameRelevanceOutput, SeparateProductPruner
from ._temporal_only import TemporalFrameOutput, TemporalOnlyPruner

__all__: list[str] = [
    "ACTIVATION_CHECKPOINTING_POLICY",
    "ChannelResidualGate",
    "ContinuousTimeRoPE",
    "EncodedText",
    "EveryLayerAddbackPruner",
    "EveryLayerAddbackTrainingPruner",
    "FrameRelevanceOutput",
    "IdentityTextTail",
    "JointPrunerOutput",
    "LearnedNormalizedPosition1D",
    "M41PatchScoreHead",
    "M41SpatialPrunerAdapter",
    "M41TemporalPromptEncoder",
    "OneTimeAddbackPruner",
    "OneTimeAddbackTrainingPruner",
    "PatchScoreHead",
    "SpatialEncoding",
    "SpatialPrunerAdapter",
    "SeparateProductPruner",
    "TemporalFrameOutput",
    "TemporalOnlyPruner",
    "TemporalPromptEncoder",
    "TemporalBlock",
    "TemporalRelevanceHead",
    "TemporalPrunerBatch",
    "TrainingPrunerOutput",
    "TwoFrameLinearFusion",
    "AddbackCadence",
    "build_m41_temporal_pruner",
    "build_m41_inference_pruner",
    "enable_temporal_pruner_activation_checkpointing",
    "masked_frame_mean_pool",
]
