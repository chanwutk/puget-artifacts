# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Typed building blocks for M4.1 cache, training, and evaluation jobs."""

from __future__ import annotations

from .config import (
    BackboneRoute,
    CACHE_LOCATION_SCHEMA_VERSION,
    CACHE_SCHEMA_VERSION,
    EXPERIMENT_NAME,
    M40_NATIVE_MULTISCALE_SCHEMA_VERSION,
    NATIVE_DATA_CELLS,
    NativeAblationCell,
    NativeDataMode,
    RUN_SCHEMA_VERSION,
    RunConfig,
    Stage,
    TrainingConfig,
)
from .loss import (
    compute_pos_weight,
    ddp_sample_mean_loss,
    LossMass,
    masked_bce_per_sample,
)
from .metrics import BudgetMetrics, evaluate_sample, SampleMetrics

__all__: list[str] = [
    "CACHE_SCHEMA_VERSION",
    "CACHE_LOCATION_SCHEMA_VERSION",
    "EXPERIMENT_NAME",
    "M40_NATIVE_MULTISCALE_SCHEMA_VERSION",
    "NATIVE_DATA_CELLS",
    "RUN_SCHEMA_VERSION",
    "BackboneRoute",
    "BudgetMetrics",
    "LossMass",
    "NativeAblationCell",
    "NativeDataMode",
    "RunConfig",
    "SampleMetrics",
    "Stage",
    "TrainingConfig",
    "compute_pos_weight",
    "ddp_sample_mean_loss",
    "evaluate_sample",
    "masked_bce_per_sample",
]
