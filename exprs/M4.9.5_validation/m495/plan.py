# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Immutable validation-only inputs for M4.9.5."""

from __future__ import annotations

import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
for root in (
    REPO_ROOT / "exprs/M4.9.1_model_designs",
    REPO_ROOT / "exprs/M4.9.4_pretraining",
):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from m491.artifact import load_authenticated_json, publish_json  # noqa: E402
from m494.plan import ArtifactIdentity, load_training_plan  # noqa: E402

SCHEMA_VERSION: str = "m495-validation-plan-v1"


@dataclass(frozen=True, slots=True)
class ValidationPlan:
    """Validation population, caches, and sharding identity.

    Attributes:
        schema_version (str): Wire schema.
        training_plan (ArtifactIdentity): Exact M4.9.4 plan file.
        validation_vision_cache_completion (ArtifactIdentity): Val vision cache.
        validation_text_cache_completion (ArtifactIdentity): Val text cache.
        num_shards (int): One-GPU workers per epoch.
        sha256 (str): Canonical semantic identity.
    """

    schema_version: str
    training_plan: ArtifactIdentity
    validation_vision_cache_completion: ArtifactIdentity
    validation_text_cache_completion: ArtifactIdentity
    num_shards: int
    sha256: str

    def __post_init__(self) -> None:
        """Validate immutable fields.

        Raises:
            ValueError: Schema, count, or digest differs.
        """
        if (
            self.schema_version != SCHEMA_VERSION
            or isinstance(self.num_shards, bool)
            or self.num_shards <= 0
        ):
            raise ValueError("unsupported validation plan")
        if re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            raise ValueError("validation plan digest is malformed")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the plan.

        Returns:
            dict[str, Any]: JSON-compatible plan.
        """
        return cast(dict[str, Any], asdict(self))


def write_plan(
    path: Path,
    *,
    training_plan: Path,
    validation_vision_cache_completion: Path,
    validation_text_cache_completion: Path,
    num_shards: int,
) -> ValidationPlan:
    """Publish one immutable validation plan.

    Args:
        path (Path): Destination JSON.
        training_plan (Path): M4.9.4 plan.
        validation_vision_cache_completion (Path): Completed val vision cache.
        validation_text_cache_completion (Path): Completed val text cache.
        num_shards (int): One-GPU shard count.

    Returns:
        ValidationPlan: Published plan.
    """
    if isinstance(num_shards, bool) or num_shards <= 0:
        raise ValueError("num_shards must be a positive integer")
    load_training_plan(training_plan)
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "training_plan": asdict(ArtifactIdentity.from_path(training_plan)),
        "validation_vision_cache_completion": asdict(
            ArtifactIdentity.from_path(validation_vision_cache_completion)
        ),
        "validation_text_cache_completion": asdict(
            ArtifactIdentity.from_path(validation_text_cache_completion)
        ),
        "num_shards": num_shards,
    }
    publish_json(path, payload)
    return load_plan(path)


def _identity(raw: object) -> ArtifactIdentity:
    """Parse one artifact identity.

    Args:
        raw (object): JSON object.

    Returns:
        ArtifactIdentity: Parsed identity.
    """
    if not isinstance(raw, dict):
        raise ValueError("artifact identity is malformed")
    return ArtifactIdentity(path=str(raw["path"]), sha256=str(raw["sha256"]))


def load_plan(path: Path, expected_sha256: str | None = None) -> ValidationPlan:
    """Load one authenticated validation plan.

    Args:
        path (Path): Plan JSON.
        expected_sha256 (str | None): Optional semantic binding.

    Returns:
        ValidationPlan: Parsed plan.
    """
    raw: dict[str, Any] = load_authenticated_json(path, expected_sha256)
    if set(raw) != {
        "schema_version",
        "training_plan",
        "validation_vision_cache_completion",
        "validation_text_cache_completion",
        "num_shards",
        "sha256",
    }:
        raise ValueError("validation plan fields differ")
    plan: ValidationPlan = ValidationPlan(
        schema_version=str(raw["schema_version"]),
        training_plan=_identity(raw["training_plan"]),
        validation_vision_cache_completion=_identity(
            raw["validation_vision_cache_completion"]
        ),
        validation_text_cache_completion=_identity(
            raw["validation_text_cache_completion"]
        ),
        num_shards=int(raw["num_shards"]),
        sha256=str(raw["sha256"]),
    )
    load_training_plan(plan.training_plan.authenticate())
    return plan
