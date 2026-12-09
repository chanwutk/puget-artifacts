# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticated result boundary for one validated M6.3.4 epoch."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from stove.slurm import atomic_write_text

# Preserve the existing three-head result boundary and serialized payloads.
SCHEMA_VERSION: str = "m635-validation-result-v1"
# Spatial ablations never expose a synthetic three-head objective to M6.3.6.
SPATIAL_SCHEMA_VERSION: str = "m635-spatial-validation-result-v1"


@dataclass(frozen=True)
class ViewLosses:
    """Sample-mean losses for one validation population.

    Attributes:
        sample_count (int): Number of geometry-specific validation examples.
        spatial_loss (float): Spatial replay loss.
        temporal_loss (float): Temporal range loss.
        joint_loss (float): Joint patch loss.
    """

    sample_count: int
    spatial_loss: float
    temporal_loss: float
    joint_loss: float

    @property
    def combined_loss(self) -> float:
        """Return the equal mean of the three head losses.

        Returns:
            float: Equal-weight validation objective.
        """
        return (self.spatial_loss + self.temporal_loss + self.joint_loss) / 3.0


@dataclass(frozen=True)
class ValidationResult:
    """One checkpoint's complete validation result.

    Attributes:
        epoch (int): Completed training epoch; zero is the initial model.
        step (int): Training optimizer step stored by the checkpoint.
        run_plan_sha256 (str): Exact M6.3.4 run identity.
        checkpoint (str): Absolute immutable checkpoint directory.
        checkpoint_model_sha256 (str): Exact model weight bytes.
        validation_plan (str): Absolute frozen M6.3.5 plan path.
        validation_plan_sha256 (str): Plan binding labels, caches, and membership.
        validation_source_manifest_sha256 (str): Source that computed the losses.
        all_view (ViewLosses): Primary all-category validation losses.
        temporal_view (ViewLosses): Temporal-question subset losses.
    """

    epoch: int
    step: int
    run_plan_sha256: str
    checkpoint: str
    checkpoint_model_sha256: str
    validation_plan: str
    validation_plan_sha256: str
    validation_source_manifest_sha256: str
    all_view: ViewLosses
    temporal_view: ViewLosses

    def to_dict(self) -> dict[str, object]:
        """Serialize the result with explicit combined losses.

        Returns:
            dict[str, object]: Compact JSON-compatible payload.
        """
        all_payload: dict[str, object] = asdict(self.all_view)
        temporal_payload: dict[str, object] = asdict(self.temporal_view)
        all_payload["combined_loss"] = self.all_view.combined_loss
        temporal_payload["combined_loss"] = self.temporal_view.combined_loss
        return {
            "schema_version": SCHEMA_VERSION,
            "epoch": self.epoch,
            "step": self.step,
            "run_plan_sha256": self.run_plan_sha256,
            "checkpoint": self.checkpoint,
            "checkpoint_model_sha256": self.checkpoint_model_sha256,
            "validation_plan": self.validation_plan,
            "validation_plan_sha256": self.validation_plan_sha256,
            "validation_source_manifest_sha256": self.validation_source_manifest_sha256,
            "views": {"all": all_payload, "temporal": temporal_payload},
        }


@dataclass(frozen=True)
class SpatialViewLosses:
    """Sample-mean spatial loss for one held-out validation population.

    Attributes:
        sample_count (int): Number of geometry-specific validation examples.
        spatial_loss (float): Spatial replay loss, the only trained objective.
    """

    sample_count: int
    spatial_loss: float


@dataclass(frozen=True)
class SpatialValidationResult:
    """Authenticated validation of the original spatial-only M4.9 model.

    Attributes:
        epoch (int): Completed epoch; zero is the inherited model.
        step (int): Checkpoint optimizer step.
        run_plan_sha256 (str): Exact spatial-only training run identity.
        checkpoint (str): Absolute immutable checkpoint directory.
        checkpoint_model_sha256 (str): Exact model weight bytes.
        validation_plan (str): Absolute frozen validation plan path.
        validation_plan_sha256 (str): Plan binding labels, caches, and membership.
        validation_source_manifest_sha256 (str): Source computing the losses.
        all_view (SpatialViewLosses): Primary all-category spatial loss.
        temporal_view (SpatialViewLosses): Spatial loss on temporal questions.
    """

    epoch: int
    step: int
    run_plan_sha256: str
    checkpoint: str
    checkpoint_model_sha256: str
    validation_plan: str
    validation_plan_sha256: str
    validation_source_manifest_sha256: str
    all_view: SpatialViewLosses
    temporal_view: SpatialViewLosses

    def to_dict(self) -> dict[str, object]:
        """Serialize only spatial losses and explicitly name their objective.

        Returns:
            dict[str, object]: Compact JSON-compatible payload.
        """
        payload: dict[str, object] = asdict(self)
        payload["views"] = {
            "all": payload.pop("all_view"),
            "temporal": payload.pop("temporal_view"),
        }
        payload.update(
            schema_version=SPATIAL_SCHEMA_VERSION,
            objective="spatial_only",
            selection_metric="spatial_loss",
        )
        return payload


def file_sha256(path: Path) -> str:
    """Hash one regular file.

    Args:
        path (Path): File to hash.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    digest: hashlib._Hash = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _view(value: object) -> ViewLosses:
    """Parse one view loss payload.

    Args:
        value (object): Decoded JSON value.

    Returns:
        ViewLosses: Parsed loss record.

    Raises:
        ValueError: Required fields are missing or invalid.
    """
    if not isinstance(value, dict):
        raise ValueError("validation view must be an object")
    try:
        losses: ViewLosses = ViewLosses(
            sample_count=int(value["sample_count"]),
            spatial_loss=float(value["spatial_loss"]),
            temporal_loss=float(value["temporal_loss"]),
            joint_loss=float(value["joint_loss"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("validation view fields are invalid") from error
    if losses.sample_count <= 0 or not all(
        math.isfinite(item) and item >= 0.0
        for item in (losses.spatial_loss, losses.temporal_loss, losses.joint_loss)
    ):
        raise ValueError("validation view counts/losses are invalid")
    combined: object = value.get("combined_loss")
    if not isinstance(combined, (int, float)) or not math.isclose(
        float(combined), losses.combined_loss, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError("validation combined loss differs from its heads")
    return losses


def load_result(path: Path) -> ValidationResult:
    """Load the few identities and losses consumed by M6.3.6.

    Args:
        path (Path): Completed result JSON.

    Returns:
        ValidationResult: Parsed result.

    Raises:
        ValueError: Result structure or identity is invalid.
    """
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported M6.3.5 result")
    views: object = raw.get("views")
    if not isinstance(views, dict):
        raise ValueError("validation views are absent")
    try:
        result: ValidationResult = ValidationResult(
            epoch=int(raw["epoch"]),
            step=int(raw["step"]),
            run_plan_sha256=str(raw["run_plan_sha256"]),
            checkpoint=str(raw["checkpoint"]),
            checkpoint_model_sha256=str(raw["checkpoint_model_sha256"]),
            validation_plan=str(raw["validation_plan"]),
            validation_plan_sha256=str(raw["validation_plan_sha256"]),
            validation_source_manifest_sha256=str(
                raw["validation_source_manifest_sha256"]
            ),
            all_view=_view(views["all"]),
            temporal_view=_view(views["temporal"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("validation result fields are invalid") from error
    _check_identity(result)
    return result


def _check_identity(result: ValidationResult | SpatialValidationResult) -> None:
    """Check identities shared by both scientifically distinct result schemas.

    Args:
        result (ValidationResult | SpatialValidationResult): Parsed result.

    Returns:
        None.

    Raises:
        ValueError: Epoch, path, or digest identities are invalid.
    """
    if (
        result.epoch < 0
        or result.step < 0
        or (result.epoch == 0) != (result.step == 0)
        or not Path(result.checkpoint).is_absolute()
        or not Path(result.validation_plan).is_absolute()
        or any(
            len(digest) != 64 or set(digest) - set("0123456789abcdef")
            for digest in (
                result.run_plan_sha256,
                result.checkpoint_model_sha256,
                result.validation_plan_sha256,
                result.validation_source_manifest_sha256,
            )
        )
    ):
        raise ValueError("validation result identities are invalid")


def _spatial_view(value: object) -> SpatialViewLosses:
    """Read a spatial population without accepting temporal or joint fields.

    Args:
        value (object): Decoded population payload.

    Returns:
        SpatialViewLosses: Positive sample count and finite spatial mean.

    Raises:
        ValueError: View fields, counts, or losses are invalid.
    """
    if not isinstance(value, dict) or set(value) != {"sample_count", "spatial_loss"}:
        raise ValueError("spatial validation view fields are invalid")
    count: object = value["sample_count"]
    loss: object = value["spatial_loss"]
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or count <= 0
        or isinstance(loss, bool)
        or not isinstance(loss, (int, float))
        or not math.isfinite(loss)
        or loss < 0.0
    ):
        raise ValueError("spatial validation view counts/losses are invalid")
    return SpatialViewLosses(count, float(loss))


def load_spatial_result(path: Path) -> SpatialValidationResult:
    """Load spatial-only results while keeping the three-head reader strict.

    Args:
        path (Path): Completed spatial-only result JSON.

    Returns:
        SpatialValidationResult: Parsed result with no fabricated head losses.

    Raises:
        ValueError: Schema, objective, views, or identities are invalid.
    """
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(raw, dict)
        or raw.get("schema_version") != SPATIAL_SCHEMA_VERSION
        or raw.get("objective") != "spatial_only"
        or raw.get("selection_metric") != "spatial_loss"
    ):
        raise ValueError("unsupported M6.3.5 spatial validation result")
    views: object = raw.get("views")
    if not isinstance(views, dict) or set(views) != {"all", "temporal"}:
        raise ValueError("spatial validation views are invalid")
    try:
        result: SpatialValidationResult = SpatialValidationResult(
            epoch=int(raw["epoch"]),
            step=int(raw["step"]),
            run_plan_sha256=str(raw["run_plan_sha256"]),
            checkpoint=str(raw["checkpoint"]),
            checkpoint_model_sha256=str(raw["checkpoint_model_sha256"]),
            validation_plan=str(raw["validation_plan"]),
            validation_plan_sha256=str(raw["validation_plan_sha256"]),
            validation_source_manifest_sha256=str(
                raw["validation_source_manifest_sha256"]
            ),
            all_view=_spatial_view(views["all"]),
            temporal_view=_spatial_view(views["temporal"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("spatial validation result fields are invalid") from error
    _check_identity(result)
    return result


def publish_result(
    path: Path, result: ValidationResult | SpatialValidationResult
) -> None:
    """Atomically publish a result or accept an identical completed retry.

    Args:
        path (Path): Final result path.
        result (ValidationResult | SpatialValidationResult): Complete validation output.

    Returns:
        None.

    Raises:
        RuntimeError: A different result already occupies the path.
    """
    text: str = (
        json.dumps(result.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
    )
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError("validation result already exists with different bytes")
        return
    atomic_write_text(path, text)
