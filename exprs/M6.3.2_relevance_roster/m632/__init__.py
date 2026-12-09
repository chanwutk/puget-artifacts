# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""M6.3.2 authenticated relevance-roster construction."""

from __future__ import annotations

from .eligibility import build_eligible_rows, m62_tier_is_eligible
from .schema import (
    CanonicalRange,
    M62Evidence,
    M720Context,
    M721DenseEvaluation,
    MuseRoute,
    RosterRow,
)
from .views import assign_views

__all__: list[str] = [
    "CanonicalRange",
    "M62Evidence",
    "M720Context",
    "M721DenseEvaluation",
    "MuseRoute",
    "RosterRow",
    "assign_views",
    "build_eligible_rows",
    "m62_tier_is_eligible",
]
