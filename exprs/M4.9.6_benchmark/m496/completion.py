# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticated aggregate completion for the full M4.9.6 matrix."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
M491_ROOT: Path = REPO_ROOT / "exprs" / "M4.9.1_model_designs"
if str(M491_ROOT) not in sys.path:
    sys.path.insert(0, str(M491_ROOT))

from m491.artifact import load_authenticated_json  # noqa: E402

from .deployment import DATASETS, NUM_SLICES, operating_points
from .plan import BenchmarkPlan

COMPLETION_SCHEMA: str = "m496-benchmark-completion-v1"


@dataclass(frozen=True, slots=True)
class BenchmarkCompletion:
    """Terminal benchmark matrix identity.

    Attributes:
        path (Path): Completion artifact.
        sha256 (str): Semantic self-digest.
        benchmark_plan_sha256 (str): Exact M4.9.6 plan.
        source_manifest_sha256 (str): Immutable execution source.
        hard_dev_manifest_sha256 (str): Frozen population identity.
        slice_count (int): Authenticated completed slices.
        marker_inventory_sha256 (str): Digest of all marker identities.
    """

    path: Path
    sha256: str
    benchmark_plan_sha256: str
    source_manifest_sha256: str
    hard_dev_manifest_sha256: str
    slice_count: int
    marker_inventory_sha256: str


def load_completion(path: Path, *, plan: BenchmarkPlan) -> BenchmarkCompletion:
    """Load a completion and bind it to the requested benchmark plan.

    Args:
        path (Path): Completion JSON.
        plan (BenchmarkPlan): Expected plan.

    Returns:
        BenchmarkCompletion: Authenticated completion.

    Raises:
        ValueError: Schema, plan, source, or cardinality differs.
    """
    raw: dict[str, Any] = load_authenticated_json(path)
    expected_slices: int = (
        len(plan.selections) * len(operating_points()) * len(DATASETS) * NUM_SLICES
    )
    if (
        raw.get("schema_version") != COMPLETION_SCHEMA
        or raw.get("benchmark_plan_sha256") != plan.sha256
        or raw.get("source_manifest_sha256") != plan.source_manifest_sha256
        or raw.get("hard_dev_manifest_sha256") != plan.hard_dev_manifest_sha256
        or raw.get("slice_count") != expected_slices
    ):
        raise ValueError("M4.9.6 completion identity differs")
    return BenchmarkCompletion(
        path.resolve(),
        str(raw["sha256"]),
        str(raw["benchmark_plan_sha256"]),
        str(raw["source_manifest_sha256"]),
        str(raw["hard_dev_manifest_sha256"]),
        int(raw["slice_count"]),
        str(raw["marker_inventory_sha256"]),
    )
