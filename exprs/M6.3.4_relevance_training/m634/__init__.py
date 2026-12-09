# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Minimal auditable M6.3.4 training-only contracts."""

from __future__ import annotations

from .calibration import calibration_grid, select_common_multiplier
from .loss import ClassMass, three_head_loss
from .optimizer import build_parameter_groups, OptimizerPeaks
from .plan import initial_temporal_requests, RunPlan, RunRequest

__all__: list[str] = [
    "ClassMass",
    "OptimizerPeaks",
    "RunPlan",
    "RunRequest",
    "build_parameter_groups",
    "calibration_grid",
    "initial_temporal_requests",
    "select_common_multiplier",
    "three_head_loss",
]
