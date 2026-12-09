# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""M6.3.3 temporal, spatial, and joint label construction."""

from __future__ import annotations

from .artifact import LabelBundle, LabelRows, load_bundle
from .clock import FrameClock, outward_frame_mask, TemporalRange
from .labels import build_targets, LabelTargets
from .mass import compute_view_masses, HeadMass

__all__: list[str] = [
    "FrameClock",
    "HeadMass",
    "LabelBundle",
    "LabelRows",
    "LabelTargets",
    "TemporalRange",
    "build_targets",
    "compute_view_masses",
    "load_bundle",
    "outward_frame_mask",
]
