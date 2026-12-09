# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticated M6.3.3 label-bundle loading for one exact training view."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch

from .loss import ClassMass
from .schema import HEAD_NAMES, HeadName, SPATIAL_VIEWS, SpatialView, ViewName

# M6.3.3 is an experiment package rather than an installed distribution.
REPO_ROOT: Path = Path(__file__).resolve().parents[3]
M633_ROOT: Path = REPO_ROOT / "exprs" / "M6.3.3_relevance_labels"
if str(M633_ROOT) not in sys.path:
    sys.path.insert(0, str(M633_ROOT))

from m633 import LabelBundle, load_bundle  # noqa: E402


@dataclass(frozen=True)
class TrainingLabel:
    """One M6.3.3 row projected to model-aligned tensor targets.

    Attributes:
        example_id (str): Exact cache/index join key for one spatial view.
        context_id (str): Base M6.3.2 roster identity.
        spatial_view (SpatialView): Geometry used by labels and vision cache.
        temporal (torch.Tensor): Cube target ``(C,)``.
        spatial (torch.Tensor): Cube patch target ``(C,P)``.
        joint (torch.Tensor): Cube joint target ``(C,P)``.
        valid_patches (torch.Tensor): Cube valid mask ``(C,P)``.
        frame_timestamps (torch.Tensor): Physical sampled clock ``(F,)``.
        video_duration (float): Authenticated M7.2.0 whole-video duration.
    """

    example_id: str
    context_id: str
    spatial_view: SpatialView
    temporal: torch.Tensor
    spatial: torch.Tensor
    joint: torch.Tensor
    valid_patches: torch.Tensor
    frame_timestamps: torch.Tensor
    video_duration: float


@dataclass(frozen=True)
class LabelView:
    """Authenticated ordered rows and frozen class masses for one view.

    Attributes:
        bundle (LabelBundle): Lazy authenticated packed-row owner.
        source_indices (tuple[int, ...]): Selected Parquet row positions.
        example_ids (tuple[str, ...]): Selected ordered training identities.
        view (ViewName): Exact membership used for lazy parsing.
        masses (dict[HeadName, ClassMass]): Exact three manifest masses.
        manifest_sha256 (str): Exact owning M6.3.3 manifest digest.
        roster_manifest_sha256 (str): Bound M6.3.2 roster manifest digest.
    """

    bundle: LabelBundle
    source_indices: tuple[int, ...]
    example_ids: tuple[str, ...]
    view: ViewName
    masses: dict[HeadName, ClassMass]
    manifest_sha256: str
    roster_manifest_sha256: str

    def __len__(self) -> int:
        """Return selected row count without decoding masks.

        Returns:
            int: Selected training examples.
        """
        return len(self.source_indices)

    def __getitem__(self, index: int) -> TrainingLabel:
        """Decode exactly one selected packed label row.

        Args:
            index (int): Selected-view position.

        Returns:
            TrainingLabel: Model-aligned tensors.

        Raises:
            RuntimeError: Indexed row no longer belongs to the view.
        """
        parsed: TrainingLabel | None = _parse_row(
            self.bundle.rows[self.source_indices[index]],
            self.view,
        )
        if parsed is None:
            raise RuntimeError("indexed label row differs from selected view")
        return parsed


def _grid(value: object, *, field: str) -> torch.Tensor:
    """Parse one rectangular strict-boolean ``(C,H,W)`` grid.

    Args:
        value (object): Nested JSON value.
        field (str): Diagnostic name.

    Returns:
        torch.Tensor: Boolean tensor.

    Raises:
        RuntimeError: Value is not a nonempty rectangular Boolean grid.
    """
    try:
        tensor: torch.Tensor = torch.tensor(value, dtype=torch.bool)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"{field} is not a rectangular Boolean grid") from error
    if tensor.ndim != 3 or tensor.numel() == 0:
        raise RuntimeError(f"{field} must have shape (C,H,W)")
    # torch.tensor coerces integers; independently require JSON booleans.
    if not isinstance(value, list) or any(
        type(cell) is not bool
        for cube in value
        if isinstance(cube, list)
        for row in cube
        if isinstance(row, list)
        for cell in row
    ):
        raise RuntimeError(f"{field} must contain strict booleans")
    return tensor


def _parse_row(value: object, view: ViewName) -> TrainingLabel | None:
    """Parse one label row when it belongs to the requested view.

    Args:
        value (object): Parsed JSON row.
        view (ViewName): Exact selected view.

    Returns:
        TrainingLabel | None: Parsed row, or ``None`` outside the view.

    Raises:
        RuntimeError: Required row fields are malformed.
    """
    if not isinstance(value, dict):
        raise RuntimeError("label row must be an object")
    row: dict[str, object] = cast(dict[str, object], value)
    views: object = row.get("views")
    if not isinstance(views, list) or any(not isinstance(item, str) for item in views):
        raise RuntimeError("label row views are malformed")
    if view not in views:
        return None
    example_id: object = row.get("example_id")
    context_id: object = row.get("context_id")
    spatial_view: object = row.get("spatial_view")
    targets_value: object = row.get("targets")
    clock_value: object = row.get("clock_provenance")
    if (
        not isinstance(example_id, str)
        or not example_id
        or not isinstance(context_id, str)
        or not context_id
        or spatial_view not in SPATIAL_VIEWS
        or not isinstance(targets_value, dict)
        or not isinstance(clock_value, dict)
    ):
        raise RuntimeError("label row identity, targets, or clock is malformed")
    targets: dict[str, object] = cast(dict[str, object], targets_value)
    temporal_value: object = targets.get("temporal")
    if (
        not isinstance(temporal_value, list)
        or not temporal_value
        or any(type(item) is not bool for item in temporal_value)
    ):
        raise RuntimeError("temporal target must be a nonempty Boolean list")
    temporal: torch.Tensor = torch.tensor(temporal_value, dtype=torch.bool)  # (C,)
    spatial_cube: torch.Tensor = _grid(targets.get("spatial"), field="spatial")
    joint_cube: torch.Tensor = _grid(targets.get("joint"), field="joint")
    valid_cube: torch.Tensor = _grid(targets.get("valid"), field="valid")
    if (
        spatial_cube.shape != joint_cube.shape
        or spatial_cube.shape != valid_cube.shape
        or spatial_cube.shape[0] != temporal.shape[0]
    ):
        raise RuntimeError("label target shapes differ")
    cube_count: int = temporal.shape[0]
    patches: int = spatial_cube.shape[1] * spatial_cube.shape[2]
    spatial: torch.Tensor = spatial_cube.reshape(cube_count, patches)  # (C,P)
    joint: torch.Tensor = joint_cube.reshape(cube_count, patches)  # (C,P)
    valid: torch.Tensor = valid_cube.reshape(cube_count, patches)  # (C,P)
    clock: dict[str, object] = cast(dict[str, object], clock_value)
    timestamps_value: object = clock.get("timestamps_seconds")
    source_frame_count: object = clock.get("source_frame_count")
    source_fps: object = clock.get("source_fps")
    duration_seconds: object = clock.get("duration_seconds")
    if (
        not isinstance(timestamps_value, list)
        or len(timestamps_value) != 2 * cube_count
        or any(type(item) not in {int, float} for item in timestamps_value)
        or not isinstance(source_frame_count, int)
        or isinstance(source_frame_count, bool)
        or not isinstance(source_fps, (int, float))
        or isinstance(source_fps, bool)
        or source_frame_count <= 0
        or source_fps <= 0.0
        or isinstance(duration_seconds, bool)
        or not isinstance(duration_seconds, (int, float))
        or not math.isfinite(duration_seconds)
        or duration_seconds <= 0.0
    ):
        raise RuntimeError("label clock is malformed")
    timestamps: torch.Tensor = torch.tensor(
        timestamps_value, dtype=torch.float32
    )  # (F,)
    return TrainingLabel(
        example_id=example_id,
        context_id=context_id,
        spatial_view=cast(SpatialView, spatial_view),
        temporal=temporal,
        spatial=spatial,
        joint=joint,
        valid_patches=valid,
        frame_timestamps=timestamps,
        video_duration=float(duration_seconds),
    )


def load_label_view(
    bundle: Path, *, expected_manifest_sha256: str, view: ViewName
) -> LabelView:
    """Authenticate an M6.3.3 bundle and load one exact ordered view.

    Args:
        bundle (Path): Published M6.3.3 bundle.
        expected_manifest_sha256 (str): Exact manifest byte digest.
        view (ViewName): Selected S/L/as-is view.

    Returns:
        LabelView: Authenticated rows and three class masses.

    Raises:
        RuntimeError: Completion, outputs, rows, view, or masses differ.
    """
    loaded: LabelBundle = load_bundle(
        bundle, expected_manifest_sha256=expected_manifest_sha256
    )
    manifest: dict[str, object] = cast(dict[str, object], loaded.manifest)
    upstream_value: object = manifest.get("upstream")
    if not isinstance(upstream_value, dict):
        raise RuntimeError("M6.3.3 upstream provenance is absent")
    upstream: dict[str, object] = cast(dict[str, object], upstream_value)
    roster_value: object = upstream.get("m632_roster")
    if not isinstance(roster_value, dict):
        raise RuntimeError("M6.3.3 roster provenance is absent")
    roster_binding: dict[str, object] = cast(dict[str, object], roster_value)
    roster_manifest_sha256: object = roster_binding.get("sha256")
    if (
        not isinstance(roster_manifest_sha256, str)
        or len(roster_manifest_sha256) != 64
        or any(
            character not in "0123456789abcdef" for character in roster_manifest_sha256
        )
    ):
        raise RuntimeError("M6.3.3 roster provenance digest is malformed")
    views_value: object = manifest.get("views")
    if not isinstance(views_value, list) or view not in views_value:
        raise RuntimeError("M6.3.3 selected view is unavailable")
    source_indices: tuple[int, ...] = tuple(
        index
        for index, memberships in enumerate(loaded.rows.views)
        if view in memberships
    )
    example_ids: tuple[str, ...] = tuple(
        loaded.rows.example_ids[index] for index in source_indices
    )
    if not source_indices or len(set(example_ids)) != len(example_ids):
        raise RuntimeError("selected M6.3.3 view is empty or repeats examples")
    masses_value: object = manifest.get("masses")
    if not isinstance(masses_value, dict) or not isinstance(
        masses_value.get(view), dict
    ):
        raise RuntimeError("M6.3.3 view masses are absent")
    view_masses: dict[str, object] = cast(dict[str, object], masses_value[view])
    masses: dict[HeadName, ClassMass] = {}
    for head in HEAD_NAMES:
        raw_mass: object = view_masses.get(head)
        if not isinstance(raw_mass, dict):
            raise RuntimeError(f"M6.3.3 {head} mass is malformed")
        positive: object = raw_mass.get("positive_mass")
        negative: object = raw_mass.get("negative_mass")
        sample_count: object = raw_mass.get("sample_count")
        if (
            not isinstance(positive, (int, float))
            or isinstance(positive, bool)
            or not isinstance(negative, (int, float))
            or isinstance(negative, bool)
            or sample_count != len(source_indices)
        ):
            raise RuntimeError(f"M6.3.3 {head} mass/count differs")
        masses[head] = ClassMass(float(positive), float(negative))
        if raw_mass.get("pos_weight") != masses[head].pos_weight:
            raise RuntimeError(f"M6.3.3 {head} positive weight differs")
    return LabelView(
        loaded,
        source_indices,
        example_ids,
        view,
        masses,
        expected_manifest_sha256,
        roster_manifest_sha256,
    )
