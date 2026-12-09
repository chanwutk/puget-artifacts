# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Select Qwen-verified spatial masks from cached M4.1 logits."""

from __future__ import annotations

import sys
from pathlib import Path

# Adjacent experiment packages remain standalone CLI modules in this repo.
EXPRS_ROOT: Path = Path(__file__).resolve().parents[2]
for experiment in (
    "M6.3.3.1_spatial_label_cache",
    "M6.3.2_relevance_roster",
    "M7.2.1_dpo_masks",
    "M7.2.2_dpo_pairs",
):
    import_root: str = str(EXPRS_ROOT / experiment)
    if import_root not in sys.path:
        sys.path.insert(0, import_root)

from .artifact import (  # noqa: E402
    decode_mask,
    finalize,
    load_plan,
    load_result,
    load_selection,
    publish_plan,
    publish_result,
    SelectionCompletion,
    SelectionPlan,
)
from .selection import Attempt, KEEP_FRACTIONS, select_mask, SweepResult  # noqa: E402

__all__: list[str] = [
    "Attempt",
    "KEEP_FRACTIONS",
    "SelectionCompletion",
    "SelectionPlan",
    "SweepResult",
    "decode_mask",
    "finalize",
    "load_plan",
    "load_result",
    "load_selection",
    "publish_plan",
    "publish_result",
    "select_mask",
]
