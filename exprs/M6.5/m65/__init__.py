# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Verified temporal supervision, reusing M6.3's models and runtime."""

from __future__ import annotations

import sys
from pathlib import Path

# Existing experiments expose standalone packages instead of distributions.
EXPRS_ROOT: Path = Path(__file__).resolve().parents[2]
for experiment in (
    "M6.3.4_relevance_training",
    "M6.3.3.2_spatial_mask_selection",
    "M6.3.3.1_spatial_label_cache",
    "M6.3.2_relevance_roster",
    "M6.3.3_relevance_labels",
    "M7.2.1_dpo_masks",
    "M7.2.2_dpo_pairs",
    "M2.4_rl_budget_accuracy",
):
    import_root: str = str(EXPRS_ROOT / experiment)
    if import_root not in sys.path:
        sys.path.insert(0, import_root)
