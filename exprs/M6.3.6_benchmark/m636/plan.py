# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Frozen hard-dev-only benchmark protocol for M6.3.6."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .contract import file_sha256

SCHEMA_VERSION: str = "m636-hard-dev-plan-v1"
HARD_DEV_MODE: str = "v2-900"
HARD_DEV_MANIFEST_SHA256: str = (
    "133065249648b17400065d942c64576c928322550751a70277e76a66c3d1eedb"
)
HARD_DEV_MEMBERSHIP_SHA256: str = (
    "3b2eeaf3218faa65b22dff4ae42cbcf65c666e684495237b208a72928c3c778f"
)
HARD_DEV_PLAN_SHA256: str = (
    "d35cc188ef3575b049c67f35634b6acc64117f8cabae6a66211c5cf1393c7e6b"
)
HARD_DEV_ROWS: dict[str, int] = {
    "videomme": 256,
    "longvideobench": 256,
    "mvbench": 256,
    "hlvid": 132,
}


@dataclass(frozen=True)
class HardDevPlan:
    """The only benchmark population and coarse tier permitted by M6.3.6.

    Attributes:
        coarse_m (int): Fixed NaFlex coarse tier.
        plan_sha256 (str): Exact protocol-file digest.
    """

    coarse_m: int
    plan_sha256: str


def load_hard_dev_plan(path: Path, *, expected_sha256: str) -> HardDevPlan:
    """Authenticate the fixed 900-row hard-dev, ``m=2`` protocol.

    Args:
        path (Path): Compact M6.3.6 benchmark plan.
        expected_sha256 (str): Exact plan-file digest.

    Returns:
        HardDevPlan: Authenticated deployment protocol.

    Raises:
        ValueError: Bytes or any scientific field differ.
    """
    observed_sha256: str = file_sha256(path)
    if observed_sha256 != expected_sha256 or observed_sha256 != HARD_DEV_PLAN_SHA256:
        raise ValueError("M6.3.6 hard-dev plan digest differs")
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    expected: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "hard_dev": HARD_DEV_MODE,
        "development_only": True,
        "row_counts": HARD_DEV_ROWS,
        "hard_dev_manifest_sha256": HARD_DEV_MANIFEST_SHA256,
        "membership_sha256": HARD_DEV_MEMBERSHIP_SHA256,
        "num_slices": 16,
        "coarse_m": 2,
        "coarse_in_budget": False,
    }
    if raw != expected:
        raise ValueError("M6.3.6 benchmark plan is not fixed hard-dev m=2")
    return HardDevPlan(coarse_m=2, plan_sha256=observed_sha256)
