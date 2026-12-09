# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Immutable corpus-v5 two-view training roster for M4.9."""

from .artifact import (
    build_roster,
    load_roster,
    open_dataset,
    ROSTER_SCHEMA_VERSION,
    TrainingRoster,
)

__all__ = [
    "ROSTER_SCHEMA_VERSION",
    "TrainingRoster",
    "build_roster",
    "load_roster",
    "open_dataset",
]
