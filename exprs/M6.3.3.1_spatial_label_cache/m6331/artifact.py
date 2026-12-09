# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Publish and lazily read authenticated M6.3.3.1 spatial-score caches."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast, Literal, TypeAlias

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .geometry import (
    GEOMETRY_SCHEMA_VERSION,
    native_capped_geometry_payload,
    qwen_half_geometry_payload,
)

JsonScalar: TypeAlias = None | bool | int | float | str
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]

PLAN_SCHEMA_VERSION: str = "m6331-spatial-plan-v2"
PART_SCHEMA_VERSION: str = "m6331-spatial-part-v2"
COMPLETION_SCHEMA_VERSION: str = "m6331-spatial-completion-v2"
POOLING_POLICY: str = "adjacent_pair_raw_logit_mean"
SpatialView: TypeAlias = Literal["qwen_nearest32_half", "naflex_native_capped"]
SPATIAL_VIEWS: tuple[SpatialView, ...] = (
    "qwen_nearest32_half",
    "naflex_native_capped",
)


def canonical_json(value: JsonValue) -> str:
    """Encode one JSON value deterministically.

    Args:
        value (JsonValue): JSON-compatible value.

    Returns:
        str: Compact key-sorted JSON without a trailing newline.
    """
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def file_sha256(path: Path) -> str:
    """Hash one regular non-symlink file.

    Args:
        path (Path): File to authenticate.

    Returns:
        str: Lowercase SHA-256 digest.

    Raises:
        RuntimeError: The path is absent, indirect, or not a regular file.
    """
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"artifact is not a regular file: {path}")
    digest: hashlib._Hash = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    """Hash a tensor's dtype, shape, and exact contiguous CPU bytes.

    Args:
        value (torch.Tensor): Tensor to authenticate.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    tensor: torch.Tensor = value.detach().cpu().contiguous()  # Same shape as value.
    digest: hashlib._Hash = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    digest.update(tensor.view(torch.uint8).numpy().tobytes(order="C"))
    return digest.hexdigest()


def _require_sha256(value: object, label: str) -> str:
    """Validate one lowercase SHA-256 string.

    Args:
        value (object): Candidate digest.
        label (str): Diagnostic field name.

    Returns:
        str: Validated digest.

    Raises:
        RuntimeError: The candidate is malformed.
    """
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise RuntimeError(f"{label} is not lowercase SHA-256")
    return value


def spatial_example_id(
    context_id: str,
    spatial_view: SpatialView,
    geometry_sha256: str,
) -> str:
    """Derive one stable example identity from its base context and geometry.

    Args:
        context_id (str): Base M6.3.2 context identity.
        spatial_view (SpatialView): One of the two trained spatial views.
        geometry_sha256 (str): Exact canonical geometry digest.

    Returns:
        str: Deterministic SHA-256 example identity.

    Raises:
        ValueError: The context, view, or geometry digest is malformed.
    """
    if not context_id or spatial_view not in SPATIAL_VIEWS:
        raise ValueError("spatial example requires a context and supported view")
    try:
        geometry_digest: str = _require_sha256(geometry_sha256, "geometry digest")
    except RuntimeError as error:
        raise ValueError(str(error)) from error
    payload: dict[str, JsonValue] = {
        "context_id": context_id,
        "geometry_sha256": geometry_digest,
        "spatial_view": spatial_view,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _json_file(path: Path, *, label: str) -> dict[str, JsonValue]:
    """Read one canonical JSON object.

    Args:
        path (Path): JSON file.
        label (str): Diagnostic artifact name.

    Returns:
        dict[str, JsonValue]: Parsed canonical object.

    Raises:
        RuntimeError: The file is unreadable, noncanonical, or not an object.
    """
    try:
        payload: bytes = path.read_bytes()
        value: object = json.loads(payload.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"{label} is unreadable") from error
    if not isinstance(value, dict):
        raise RuntimeError(f"{label} must be a JSON object")
    result: dict[str, JsonValue] = cast(dict[str, JsonValue], value)
    if payload != (canonical_json(result) + "\n").encode("utf-8"):
        raise RuntimeError(f"{label} is not canonical JSON")
    return result


def _atomic_bytes(path: Path, payload: bytes) -> None:
    """Atomically replace one small file in its destination directory.

    Args:
        path (Path): Destination file.
        payload (bytes): Complete payload.

    Returns:
        None.
    """
    descriptor: int
    temporary_name: str
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary: Path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path: Path, value: Mapping[str, JsonValue]) -> None:
    """Atomically write one canonical JSON mapping.

    Args:
        path (Path): Destination file.
        value (Mapping[str, JsonValue]): JSON mapping.

    Returns:
        None.
    """
    payload: dict[str, JsonValue] = dict(value)
    _atomic_bytes(path, (canonical_json(payload) + "\n").encode("utf-8"))


@dataclass(frozen=True)
class PlanRow:
    """One exact context-view example assigned to one score-cache part.

    Attributes:
        part_id (int): Zero-based worker/part assignment.
        source_group (str): Archive or loose-file staging group.
        example_id (str): Unique base-context/view/geometry identity.
        context_id (str): Base roster context identity shared by both views.
        spatial_view (SpatialView): Spatial preprocessing view.
        geometry_json (str): Canonical complete resize/scoring provenance.
        geometry_sha256 (str): Digest of ``geometry_json``.
        fit_interpolation (str): Pillow resize kernel from source to scorer input.
        question (str): Current-question M4.1 prompt.
        media_locator_json (str): Canonical M7.2 media locator.
        media_sha256 (str): Exact video bytes.
        duration_seconds (float): Source-stream duration.
        native_height (int): Decoded source height.
        native_width (int): Decoded source width.
        source_row_sha256 (str): M7.2 planned-row identity.
        source_frame_count (int): M7.2 source frame count.
        frame_indices (tuple[int, ...]): Exact sampled source indices.
        cube_count (int): Number of adjacent-frame cubes.
        grid_height (int): Spatial cube-grid height.
        grid_width (int): Spatial cube-grid width.
        fit_height (int): M4.1 input frame height.
        fit_width (int): M4.1 input frame width.
    """

    part_id: int
    source_group: str
    example_id: str
    context_id: str
    spatial_view: SpatialView
    geometry_json: str
    geometry_sha256: str
    fit_interpolation: str
    question: str
    media_locator_json: str
    media_sha256: str
    duration_seconds: float
    native_height: int
    native_width: int
    source_row_sha256: str
    source_frame_count: int
    frame_indices: tuple[int, ...]
    cube_count: int
    grid_height: int
    grid_width: int
    fit_height: int
    fit_width: int

    def to_dict(self) -> dict[str, JsonValue]:
        """Return one JSON-compatible plan row.

        Returns:
            dict[str, JsonValue]: Serialized values.
        """
        payload: dict[str, JsonValue] = cast(dict[str, JsonValue], asdict(self))
        payload["frame_indices"] = list(self.frame_indices)
        return payload

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> PlanRow:
        """Parse one serialized plan row.

        Args:
            value (Mapping[str, object]): Decoded JSON row.

        Returns:
            PlanRow: Typed plan row.
        """
        return cls(
            part_id=cast(int, value["part_id"]),
            source_group=cast(str, value["source_group"]),
            example_id=cast(str, value["example_id"]),
            context_id=cast(str, value["context_id"]),
            spatial_view=cast(SpatialView, value["spatial_view"]),
            geometry_json=cast(str, value["geometry_json"]),
            geometry_sha256=cast(str, value["geometry_sha256"]),
            fit_interpolation=cast(str, value["fit_interpolation"]),
            question=cast(str, value["question"]),
            media_locator_json=cast(str, value["media_locator_json"]),
            media_sha256=cast(str, value["media_sha256"]),
            duration_seconds=float(cast(float, value["duration_seconds"])),
            native_height=cast(int, value["native_height"]),
            native_width=cast(int, value["native_width"]),
            source_row_sha256=cast(str, value["source_row_sha256"]),
            source_frame_count=cast(int, value["source_frame_count"]),
            frame_indices=tuple(cast(Sequence[int], value["frame_indices"])),
            cube_count=cast(int, value["cube_count"]),
            grid_height=cast(int, value["grid_height"]),
            grid_width=cast(int, value["grid_width"]),
            fit_height=cast(int, value["fit_height"]),
            fit_width=cast(int, value["fit_width"]),
        )


def _validate_plan_rows(
    rows: Sequence[PlanRow], spatial_views: Sequence[SpatialView] = SPATIAL_VIEWS
) -> None:
    """Require unique examples and the declared context-view product.

    Args:
        rows (Sequence[PlanRow]): Complete plan rows.
        spatial_views (Sequence[SpatialView]): Both v1 views, or Qwen-half only.

    Returns:
        None.

    Raises:
        RuntimeError: An identity, geometry, or two-view coverage differs.
    """
    if tuple(spatial_views) not in (SPATIAL_VIEWS, ("qwen_nearest32_half",)):
        raise RuntimeError("unsupported spatial-cache views")
    example_ids: tuple[str, ...] = tuple(row.example_id for row in rows)
    if len(set(example_ids)) != len(example_ids):
        raise RuntimeError("spatial-cache plan repeats examples")
    by_context: dict[str, set[SpatialView]] = {}
    base_identities: dict[str, tuple[object, ...]] = {}
    for row in rows:
        try:
            geometry_value: object = json.loads(row.geometry_json)
        except json.JSONDecodeError as error:
            raise RuntimeError("plan geometry is not JSON") from error
        if not isinstance(geometry_value, dict):
            raise RuntimeError("plan geometry must be a JSON object")
        geometry_payload: dict[str, JsonValue] = cast(
            dict[str, JsonValue], geometry_value
        )
        geometry_digest: str = hashlib.sha256(
            canonical_json(geometry_payload).encode("utf-8")
        ).hexdigest()
        qwen_geometry_matches: bool = (
            row.spatial_view == "qwen_nearest32_half"
            and row.fit_interpolation == "pil_bicubic"
            and row.fit_height == 32 * row.grid_height
            and row.fit_width == 32 * row.grid_width
        )
        native_geometry_matches: bool = (
            row.spatial_view == "naflex_native_capped"
            and row.fit_interpolation == "pil_bilinear"
            and row.fit_height == 16 * row.grid_height
            and row.fit_width == 16 * row.grid_width
        )
        expected_geometry: dict[str, object]
        try:
            if row.spatial_view == "qwen_nearest32_half":
                expected_geometry = qwen_half_geometry_payload(
                    row.native_height,
                    row.native_width,
                    row.fit_height,
                    row.fit_width,
                    row.grid_height,
                    row.grid_width,
                )
            elif row.spatial_view == "naflex_native_capped":
                _recipe, expected_geometry = native_capped_geometry_payload(
                    row.native_height,
                    row.native_width,
                )
            else:
                expected_geometry = {}
        except ValueError as error:
            raise RuntimeError("plan native geometry is invalid") from error
        provenance_matches: bool = geometry_payload == expected_geometry
        if (
            row.spatial_view not in SPATIAL_VIEWS
            or row.geometry_json != canonical_json(geometry_payload)
            or row.geometry_sha256 != geometry_digest
            or row.example_id
            != spatial_example_id(
                row.context_id,
                row.spatial_view,
                row.geometry_sha256,
            )
            or row.cube_count <= 0
            or row.grid_height <= 0
            or row.grid_width <= 0
            or not (qwen_geometry_matches or native_geometry_matches)
            or not provenance_matches
        ):
            raise RuntimeError("spatial-cache plan geometry identity differs")
        views: set[SpatialView] = by_context.setdefault(row.context_id, set())
        if row.spatial_view in views:
            raise RuntimeError("spatial-cache plan repeats one context view")
        views.add(row.spatial_view)
        base_identity: tuple[object, ...] = (
            row.source_group,
            row.question,
            row.media_locator_json,
            row.media_sha256,
            row.duration_seconds,
            row.native_height,
            row.native_width,
            row.source_row_sha256,
            row.source_frame_count,
            row.frame_indices,
            row.cube_count,
        )
        observed_identity: tuple[object, ...] | None = base_identities.setdefault(
            row.context_id,
            base_identity,
        )
        if observed_identity != base_identity:
            raise RuntimeError("spatial-cache context views differ outside geometry")
    expected_views: set[SpatialView] = set(spatial_views)
    if any(views != expected_views for views in by_context.values()):
        raise RuntimeError("spatial-cache plan lacks exact declared-view coverage")


@dataclass(frozen=True)
class SpatialPlan:
    """Authenticated immutable work plan.

    Attributes:
        root (Path): Plan/cache root.
        manifest (dict[str, JsonValue]): Canonical plan manifest.
        manifest_sha256 (str): Exact manifest-file digest.
        rows (tuple[PlanRow, ...]): Ordered plan rows.
    """

    root: Path
    manifest: dict[str, JsonValue]
    manifest_sha256: str
    rows: tuple[PlanRow, ...]

    @property
    def worker_count(self) -> int:
        """Return the fixed number of score parts.

        Returns:
            int: Worker/part count.
        """
        return cast(int, self.manifest["worker_count"])

    def rows_for_part(self, part_id: int) -> tuple[PlanRow, ...]:
        """Return ordered rows assigned to one part.

        Args:
            part_id (int): Zero-based part identity.

        Returns:
            tuple[PlanRow, ...]: Exact assigned rows.
        """
        return tuple(row for row in self.rows if row.part_id == part_id)


@dataclass(frozen=True)
class ProducedScore:
    """One freshly scored context-view example ready for publication.

    Attributes:
        example_id (str): Exact plan example identity.
        logits (torch.Tensor): Contiguous CPU FP32 logits ``(L,gh,gw)``.
        source_fps (float): Decoder-average frames per second.
        decoder_identity (str): Exact decoder algorithm identity.
        library_identity (str): Decoder package/version identity.
        timestamps_seconds (tuple[float, ...] | None): Physical sampled-frame
            PTS for audited VP9 packet indexing; otherwise retain index/FPS.
    """

    example_id: str
    logits: torch.Tensor
    source_fps: float
    decoder_identity: str
    library_identity: str
    timestamps_seconds: tuple[float, ...] | None = None


@dataclass(frozen=True)
class SpatialScoreRecord:
    """One lazily loaded spatial score and complete provenance.

    Attributes:
        example_id (str): Unique base-context/view/geometry identity.
        context_id (str): Base roster context shared by both views.
        spatial_view (SpatialView): Spatial preprocessing view.
        geometry_json (str): Canonical complete resize/scoring provenance.
        geometry_sha256 (str): Digest of ``geometry_json``.
        question_sha256 (str): Exact current-question digest.
        logits (torch.Tensor): Contiguous CPU FP32 logits ``(L,gh,gw)``.
        score_sha256 (str): Digest of dtype, shape, and tensor bytes.
        part_id (int): Owning score part.
        part_manifest_sha256 (str): Exact owning manifest digest.
        frame_indices (tuple[int, ...]): Sampled source indices.
        timestamps_seconds (tuple[float, ...]): Authenticated sampled-frame clock.
        source_frame_count (int): Decoded source frame count.
        source_fps (float): Decoder-average FPS.
        grid_shape (tuple[int, int, int]): ``(L,gh,gw)`` geometry.
        native_frame_size (tuple[int, int]): Source ``(height,width)``.
        fitted_frame_size (tuple[int, int]): Scorer ``(height,width)``.
        media_sha256 (str): Exact source bytes.
        duration_seconds (float): M6.2-compatible roster duration.
        decoder_identity (str): Decoder algorithm identity.
        library_identity (str): Decoder package/version identity.
        m41_contract_sha256 (str): Legacy field: M4.1 contract or M4.9 selection digest.
        m41_weights_sha256 (str): Legacy field: M4.1 model or M4.9 policy digest.
    """

    example_id: str
    context_id: str
    spatial_view: SpatialView
    geometry_json: str
    geometry_sha256: str
    question_sha256: str
    logits: torch.Tensor
    score_sha256: str
    part_id: int
    part_manifest_sha256: str
    frame_indices: tuple[int, ...]
    timestamps_seconds: tuple[float, ...]
    source_frame_count: int
    source_fps: float
    grid_shape: tuple[int, int, int]
    native_frame_size: tuple[int, int]
    fitted_frame_size: tuple[int, int]
    media_sha256: str
    duration_seconds: float
    decoder_identity: str
    library_identity: str
    m41_contract_sha256: str
    m41_weights_sha256: str


@dataclass(frozen=True)
class _ValidatedPart:
    """Authenticated metadata and payload paths for one score part."""

    part_id: int
    path: Path
    manifest_sha256: str
    rows: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class SpatialCompletion:
    """Authenticated completed score-cache index.

    Attributes:
        path (Path): Exact completion JSON file.
        root (Path): Owning cache root.
        file_sha256 (str): Exact completion-file digest.
        completion_sha256 (str): Semantic completion digest.
        plan (SpatialPlan): Bound immutable plan.
        parts (tuple[_ValidatedPart, ...]): Authenticated score parts.
    """

    path: Path
    root: Path
    file_sha256: str
    completion_sha256: str
    plan: SpatialPlan
    parts: tuple[_ValidatedPart, ...]

    def _input_digest(self, input_name: str, field: str) -> str:
        """Return one SHA-256 from the authenticated plan inputs.

        Args:
            input_name (str): Input mapping name.
            field (str): Digest field within that mapping.

        Returns:
            str: Validated SHA-256.

        Raises:
            RuntimeError: The input or digest is absent/malformed.
        """
        inputs: JsonValue | None = self.plan.manifest.get("inputs")
        value: JsonValue | None = (
            inputs.get(input_name) if isinstance(inputs, dict) else None
        )
        if not isinstance(value, dict):
            raise RuntimeError(f"spatial-cache plan lacks {input_name} identity")
        return _require_sha256(value.get(field), f"{input_name} {field}")

    @property
    def roster_manifest_sha256(self) -> str:
        """Return the globally bound M6.3.2 roster manifest digest.

        Returns:
            str: Exact roster manifest SHA-256.

        Raises:
            RuntimeError: The authenticated plan lacks the roster identity.
        """
        return self._input_digest("roster", "manifest_sha256")

    @property
    def sampling_completion_sha256(self) -> str:
        """Return the bound M7.2.1 sampling-only completion digest.

        Returns:
            str: Semantic sampling completion SHA-256.

        Raises:
            RuntimeError: The authenticated plan lacks the sampling identity.
        """
        return self._input_digest("m721_sampling", "completion_sha256")

    @property
    def teacher_contract_sha256(self) -> str:
        """Return the M4.1 export contract or M4.9 selection identity.

        Returns:
            str: Authenticated teacher contract SHA-256.
        """
        inputs: JsonValue = self.plan.manifest["inputs"]
        if isinstance(inputs, dict) and "m49" in inputs:
            return self._input_digest("m49", "selection_sha256")
        return self._input_digest("m41", "contract_sha256")

    @property
    def teacher_weights_sha256(self) -> str:
        """Return the teacher's M4.1 model or M4.9 policy digest.

        Returns:
            str: Authenticated teacher weight SHA-256.
        """
        inputs: JsonValue = self.plan.manifest["inputs"]
        if isinstance(inputs, dict) and "m49" in inputs:
            return self._input_digest("m49", "policy_sha256")
        return self._input_digest("m41", "weights_sha256")

    @property
    def m41_contract_sha256(self) -> str:
        """Return teacher provenance through the legacy M4.1 accessor.

        Returns:
            str: M4.1 contract or M4.9 selection SHA-256.
        """
        return self.teacher_contract_sha256

    @property
    def m41_weights_sha256(self) -> str:
        """Return teacher weights through the legacy M4.1 accessor.

        Returns:
            str: M4.1 model or M4.9 policy SHA-256.
        """
        return self.teacher_weights_sha256


def publish_plan(
    root: Path,
    *,
    rows: Sequence[PlanRow],
    worker_count: int,
    mode: str,
    inputs: Mapping[str, JsonValue],
    source_snapshot_manifest_sha256: str,
    spatial_views: Sequence[SpatialView] = SPATIAL_VIEWS,
) -> SpatialPlan:
    """Atomically publish or exactly reuse one immutable score plan.

    Args:
        root (Path): New cache root.
        rows (Sequence[PlanRow]): Complete assigned context-view rows.
        worker_count (int): Fixed number of nonempty parts.
        mode (str): ``smoke``, ``pilot``, or ``full``.
        inputs (Mapping[str, JsonValue]): Authenticated upstream identities.
        source_snapshot_manifest_sha256 (str): Executed source snapshot.
        spatial_views (Sequence[SpatialView]): Both v1 views, or Qwen-half only.

    Returns:
        SpatialPlan: Authenticated published plan.

    Raises:
        ValueError: Rows, assignments, or mode are invalid.
        RuntimeError: Existing output differs.
    """
    if mode not in {"smoke", "pilot", "full"}:
        raise ValueError("plan mode must be smoke, pilot, or full")
    if worker_count <= 0 or not rows:
        raise ValueError("plan requires positive workers and nonempty rows")
    try:
        _validate_plan_rows(rows, spatial_views)
    except RuntimeError as error:
        raise ValueError(str(error)) from error
    part_ids: set[int] = {row.part_id for row in rows}
    if part_ids != set(range(worker_count)):
        raise ValueError("every score part must be nonempty and contiguous")
    _require_sha256(source_snapshot_manifest_sha256, "source snapshot digest")

    parent: Path = root.parent
    parent.mkdir(parents=True, exist_ok=True)
    stale_plan: Path
    for stale_plan in parent.glob(f".{root.name}.plan.*"):
        if stale_plan.is_dir() and not stale_plan.is_symlink():
            shutil.rmtree(stale_plan)
    staging: Path = Path(tempfile.mkdtemp(prefix=f".{root.name}.plan.", dir=parent))
    try:
        manifest: dict[str, JsonValue] = {
            "schema_version": PLAN_SCHEMA_VERSION,
            "mode": mode,
            "worker_count": worker_count,
            "source_snapshot_manifest_sha256": source_snapshot_manifest_sha256,
            "inputs": dict(inputs),
            "base_context_count": len({row.context_id for row in rows}),
            "example_count": len(rows),
            "spatial_views": list(spatial_views),
            "scoring": {
                "dtype": "float32",
                "spatial_pooling": "none",
                "temporal_pooling": POOLING_POLICY,
            },
            "rows": [row.to_dict() for row in rows],
        }
        _write_json(staging / "plan.json", manifest)
        if root.exists() or root.is_symlink():
            observed: SpatialPlan = load_plan(root)
            expected_manifest_sha256: str = file_sha256(staging / "plan.json")
            if observed.manifest_sha256 != expected_manifest_sha256:
                raise RuntimeError("existing spatial-cache plan differs")
            return observed
        os.replace(staging, root)
        return load_plan(root)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def load_plan(
    root: Path, *, expected_manifest_sha256: str | None = None
) -> SpatialPlan:
    """Authenticate and load one immutable score plan.

    Args:
        root (Path): Cache root containing plan files.
        expected_manifest_sha256 (str | None): Optional exact manifest pin.

    Returns:
        SpatialPlan: Authenticated plan.

    Raises:
        RuntimeError: Schema, files, rows, or assignments differ.
    """
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError("spatial-cache root is not a real directory")
    manifest_path: Path = root / "plan.json"
    manifest_sha256: str = file_sha256(manifest_path)
    if (
        expected_manifest_sha256 is not None
        and manifest_sha256 != expected_manifest_sha256
    ):
        raise RuntimeError("spatial-cache plan manifest digest differs")
    manifest: dict[str, JsonValue] = _json_file(manifest_path, label="score plan")
    if manifest.get("schema_version") != PLAN_SCHEMA_VERSION:
        raise RuntimeError("unsupported spatial-cache plan schema")
    worker_count: object = manifest.get("worker_count")
    row_values: object = manifest.get("rows")
    if (
        type(worker_count) is not int
        or cast(int, worker_count) <= 0
        or not isinstance(row_values, list)
        or not row_values
    ):
        raise RuntimeError("spatial-cache plan metadata is malformed")
    rows: tuple[PlanRow, ...] = tuple(
        PlanRow.from_dict(cast(Mapping[str, object], row))
        for row in row_values
        if isinstance(row, dict)
    )
    spatial_views: tuple[SpatialView, ...] = tuple(
        cast(Sequence[SpatialView], manifest["spatial_views"])
    )
    _validate_plan_rows(rows, spatial_views)
    base_context_count: int = len({row.context_id for row in rows})
    if (
        manifest.get("base_context_count") != base_context_count
        or manifest.get("example_count") != len(rows)
        or manifest.get("spatial_views") != list(spatial_views)
    ):
        raise RuntimeError("spatial-cache plan two-view inventory differs")
    if {row.part_id for row in rows} != set(range(cast(int, worker_count))):
        raise RuntimeError("spatial-cache plan part coverage differs")
    return SpatialPlan(root.resolve(), manifest, manifest_sha256, rows)


def _score_row(
    plan_row: PlanRow,
    produced: ProducedScore,
    *,
    tensor_key: str,
) -> dict[str, object]:
    """Build one score-index row after validating geometry.

    Args:
        plan_row (PlanRow): Bound work-plan row.
        produced (ProducedScore): Fresh scorer output.
        tensor_key (str): Safetensors key.

    Returns:
        dict[str, object]: JSON-compatible score metadata.

    Raises:
        RuntimeError: Output dtype, placement, shape, or clock differs.
    """
    logits: torch.Tensor = produced.logits  # (L,gh,gw)
    expected_shape: tuple[int, int, int] = (
        plan_row.cube_count,
        plan_row.grid_height,
        plan_row.grid_width,
    )
    if (
        produced.example_id != plan_row.example_id
        or logits.device.type != "cpu"
        or logits.dtype != torch.float32
        or not logits.is_contiguous()
        or tuple(logits.shape) != expected_shape
        or not bool(torch.isfinite(logits).all().item())
        or not math.isfinite(produced.source_fps)
        or produced.source_fps <= 0.0
    ):
        raise RuntimeError("produced spatial score violates its plan")
    timestamps: tuple[float, ...] = (
        produced.timestamps_seconds
        if produced.timestamps_seconds is not None
        else tuple(index / produced.source_fps for index in plan_row.frame_indices)
    )
    if (
        len(timestamps) != len(plan_row.frame_indices)
        or any(not math.isfinite(time) or time < 0.0 for time in timestamps)
        or any(left > right for left, right in zip(timestamps, timestamps[1:]))
        or timestamps[-1] > plan_row.duration_seconds + 1.0 / produced.source_fps + 5e-6
    ):
        raise RuntimeError("produced spatial score has an invalid sampled-frame clock")
    return {
        "example_id": plan_row.example_id,
        "context_id": plan_row.context_id,
        "spatial_view": plan_row.spatial_view,
        "geometry_json": plan_row.geometry_json,
        "geometry_sha256": plan_row.geometry_sha256,
        "question_sha256": hashlib.sha256(
            plan_row.question.encode("utf-8")
        ).hexdigest(),
        "tensor_key": tensor_key,
        "score_sha256": tensor_sha256(logits),
        "cube_count": plan_row.cube_count,
        "grid_height": plan_row.grid_height,
        "grid_width": plan_row.grid_width,
        "frame_indices": list(plan_row.frame_indices),
        "timestamps_seconds": list(timestamps),
        "source_frame_count": plan_row.source_frame_count,
        "source_fps": produced.source_fps,
        "native_height": plan_row.native_height,
        "native_width": plan_row.native_width,
        "fit_height": plan_row.fit_height,
        "fit_width": plan_row.fit_width,
        "media_sha256": plan_row.media_sha256,
        "duration_seconds": plan_row.duration_seconds,
        "decoder_identity": produced.decoder_identity,
        "library_identity": produced.library_identity,
    }


def publish_part(
    plan: SpatialPlan,
    *,
    part_id: int,
    scores: Sequence[ProducedScore],
) -> Path:
    """Atomically publish or exactly reuse one complete score part.

    Args:
        plan (SpatialPlan): Bound immutable plan.
        part_id (int): Zero-based part identity.
        scores (Sequence[ProducedScore]): Complete ordered part outputs.

    Returns:
        Path: Published part directory.

    Raises:
        RuntimeError: Scores, existing output, or payloads differ.
    """
    expected: tuple[PlanRow, ...] = plan.rows_for_part(part_id)
    if tuple(score.example_id for score in scores) != tuple(
        row.example_id for row in expected
    ):
        raise RuntimeError("score part examples differ from the plan")
    parts_root: Path = plan.root / "parts"
    parts_root.mkdir(parents=True, exist_ok=True)
    destination: Path = parts_root / f"part_{part_id:05d}"
    if destination.exists() or destination.is_symlink():
        _load_part(plan, part_id=part_id, expected_path=destination)
        return destination
    stale_part: Path
    for stale_part in parts_root.glob(f".part_{part_id:05d}.*"):
        if stale_part.is_dir() and not stale_part.is_symlink():
            shutil.rmtree(stale_part)
    staging: Path = Path(
        tempfile.mkdtemp(prefix=f".part_{part_id:05d}.", dir=parts_root)
    )
    try:
        tensors: dict[str, torch.Tensor] = {}
        row_payloads: list[dict[str, object]] = []
        for index, (plan_row, produced) in enumerate(
            zip(expected, scores, strict=True)
        ):
            tensor_key: str = (
                f"score_{index:06d}_"
                f"{hashlib.sha256(plan_row.example_id.encode()).hexdigest()[:16]}"
            )
            tensors[tensor_key] = produced.logits.contiguous()  # (L,gh,gw)
            row_payloads.append(_score_row(plan_row, produced, tensor_key=tensor_key))
        logits_path: Path = staging / "logits.safetensors"
        save_file(tensors, logits_path)
        manifest: dict[str, JsonValue] = {
            "schema_version": PART_SCHEMA_VERSION,
            "part_id": part_id,
            "plan_manifest_sha256": plan.manifest_sha256,
            "rows": cast(list[JsonValue], row_payloads),
            "files": {
                "logits.safetensors": file_sha256(logits_path),
            },
        }
        _write_json(staging / "manifest.json", manifest)
        os.replace(staging, destination)
        _load_part(plan, part_id=part_id, expected_path=destination)
        return destination
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _load_part(
    plan: SpatialPlan,
    *,
    part_id: int,
    expected_path: Path | None = None,
    validate_payloads: bool = True,
) -> _ValidatedPart:
    """Authenticate one complete score part.

    Args:
        plan (SpatialPlan): Bound immutable plan.
        part_id (int): Zero-based part identity.
        expected_path (Path | None): Optional exact directory.
        validate_payloads (bool): Hash the whole logits file when true; selected
            tensor digests are always checked by ``iter_scores``.

    Returns:
        _ValidatedPart: Authenticated metadata and paths.

    Raises:
        RuntimeError: Any identity, file, row, or inventory differs.
    """
    path: Path = expected_path or plan.root / "parts" / f"part_{part_id:05d}"
    if path.is_symlink() or not path.is_dir():
        raise RuntimeError(f"score part is absent or indirect: {part_id}")
    manifest_path: Path = path / "manifest.json"
    manifest_sha256: str = file_sha256(manifest_path)
    manifest: dict[str, JsonValue] = _json_file(
        manifest_path, label=f"score part {part_id} manifest"
    )
    expected_rows: tuple[PlanRow, ...] = plan.rows_for_part(part_id)
    if (
        manifest.get("schema_version") != PART_SCHEMA_VERSION
        or manifest.get("part_id") != part_id
        or manifest.get("plan_manifest_sha256") != plan.manifest_sha256
    ):
        raise RuntimeError("score part manifest differs from its plan")
    files: JsonValue | None = manifest.get("files")
    if not isinstance(files, dict) or set(files) != {"logits.safetensors"}:
        raise RuntimeError("score part file inventory is malformed")
    identity: JsonValue = files["logits.safetensors"]
    _require_sha256(identity, "score part logits digest")
    if validate_payloads and identity != file_sha256(path / "logits.safetensors"):
        raise RuntimeError("score part logits differ")
    row_values: JsonValue | None = manifest.get("rows")
    if not isinstance(row_values, list):
        raise RuntimeError("score part rows are malformed")
    rows: tuple[dict[str, object], ...] = tuple(
        cast(dict[str, object], row) for row in row_values if isinstance(row, dict)
    )
    if tuple(cast(str, row["example_id"]) for row in rows) != tuple(
        row.example_id for row in expected_rows
    ):
        raise RuntimeError("score part row examples differ")
    for row, expected_row in zip(rows, expected_rows, strict=True):
        if (
            row.get("context_id") != expected_row.context_id
            or row.get("spatial_view") != expected_row.spatial_view
            or row.get("geometry_json") != expected_row.geometry_json
            or row.get("geometry_sha256") != expected_row.geometry_sha256
            or row.get("cube_count") != expected_row.cube_count
            or row.get("grid_height") != expected_row.grid_height
            or row.get("grid_width") != expected_row.grid_width
            or row.get("frame_indices") != list(expected_row.frame_indices)
            or row.get("fit_height") != expected_row.fit_height
            or row.get("fit_width") != expected_row.fit_width
        ):
            raise RuntimeError("score part row provenance differs from its plan")
    return _ValidatedPart(part_id, path.resolve(), manifest_sha256, rows)


def validate_part(plan: SpatialPlan, part_id: int) -> Path:
    """Authenticate one already-published part for a worker skip guard.

    Args:
        plan (SpatialPlan): Bound immutable plan.
        part_id (int): Zero-based part identity.

    Returns:
        Path: Authenticated part directory.
    """
    return _load_part(plan, part_id=part_id).path


def publish_completion(plan: SpatialPlan) -> tuple[Path, str, str]:
    """Validate every part and atomically publish the completion index.

    Args:
        plan (SpatialPlan): Bound immutable plan.

    Returns:
        tuple[Path, str, str]: Completion path, file digest, and semantic digest.

    Raises:
        RuntimeError: A part is missing, invalid, duplicated, or foreign.
    """
    parts: tuple[_ValidatedPart, ...] = tuple(
        _load_part(plan, part_id=part_id) for part_id in range(plan.worker_count)
    )
    core: dict[str, JsonValue] = {
        "schema_version": COMPLETION_SCHEMA_VERSION,
        "plan_manifest_sha256": plan.manifest_sha256,
        "base_context_count": len({row.context_id for row in plan.rows}),
        "example_count": len(plan.rows),
        "spatial_views": plan.manifest["spatial_views"],
        "parts": [
            {
                "part_id": part.part_id,
                "manifest_sha256": part.manifest_sha256,
            }
            for part in parts
        ],
    }
    semantic_sha256: str = hashlib.sha256(
        canonical_json(core).encode("utf-8")
    ).hexdigest()
    payload: dict[str, JsonValue] = {
        **core,
        "completion_sha256": semantic_sha256,
    }
    path: Path = plan.root / "completion.json"
    encoded: bytes = (canonical_json(payload) + "\n").encode("utf-8")
    if path.exists() or path.is_symlink():
        if path.is_symlink() or path.read_bytes() != encoded:
            raise RuntimeError("existing spatial-cache completion differs")
    else:
        _atomic_bytes(path, encoded)
    return path.resolve(), file_sha256(path), semantic_sha256


def load_completion(
    path: Path,
    expected_file_sha256: str,
    expected_completion_sha256: str,
    *,
    validate_payloads: bool = True,
) -> SpatialCompletion:
    """Authenticate a completed spatial-score cache and every part.

    Args:
        path (Path): Exact ``completion.json`` path.
        expected_file_sha256 (str): Trusted completion-file digest.
        expected_completion_sha256 (str): Trusted semantic completion digest.
        validate_payloads (bool): Hash all payload files when true. False keeps
            metadata authentication and defers individual tensors to iter_scores.

    Returns:
        SpatialCompletion: Authenticated lazy-reader handle.

    Raises:
        RuntimeError: Completion, plan, part, or coverage identity differs.
    """
    if file_sha256(path) != _require_sha256(
        expected_file_sha256, "completion file digest"
    ):
        raise RuntimeError("spatial-cache completion file digest differs")
    expected_semantic: str = _require_sha256(
        expected_completion_sha256, "completion semantic digest"
    )
    payload: dict[str, JsonValue] = _json_file(path, label="spatial-cache completion")
    observed_semantic: JsonValue | None = payload.get("completion_sha256")
    core: dict[str, JsonValue] = {
        key: value for key, value in payload.items() if key != "completion_sha256"
    }
    computed_semantic: str = hashlib.sha256(
        canonical_json(core).encode("utf-8")
    ).hexdigest()
    if (
        payload.get("schema_version") != COMPLETION_SCHEMA_VERSION
        or observed_semantic != expected_semantic
        or computed_semantic != expected_semantic
    ):
        raise RuntimeError("spatial-cache semantic completion differs")
    plan_digest: object = payload.get("plan_manifest_sha256")
    if not isinstance(plan_digest, str):
        raise RuntimeError("spatial-cache completion lacks its plan")
    root: Path = path.parent.resolve()
    plan: SpatialPlan = load_plan(root, expected_manifest_sha256=plan_digest)
    if (
        payload.get("base_context_count") != len({row.context_id for row in plan.rows})
        or payload.get("example_count") != len(plan.rows)
        or payload.get("spatial_views") != plan.manifest["spatial_views"]
    ):
        raise RuntimeError("spatial-cache completion two-view coverage differs")
    raw_parts: JsonValue | None = payload.get("parts")
    if not isinstance(raw_parts, list) or len(raw_parts) != plan.worker_count:
        raise RuntimeError("spatial-cache completion part inventory differs")
    parts: list[_ValidatedPart] = []
    for part_id, raw in enumerate(raw_parts):
        if not isinstance(raw, dict):
            raise RuntimeError("spatial-cache completion part is malformed")
        if raw.get("part_id") != part_id:
            raise RuntimeError("spatial-cache completion part order differs")
        part: _ValidatedPart = _load_part(
            plan, part_id=part_id, validate_payloads=validate_payloads
        )
        if raw.get("manifest_sha256") != part.manifest_sha256:
            raise RuntimeError("spatial-cache completion part identity differs")
        parts.append(part)
    return SpatialCompletion(
        path.resolve(),
        root,
        expected_file_sha256,
        expected_semantic,
        plan,
        tuple(parts),
    )


def iter_scores(
    completion: SpatialCompletion,
    selected_example_ids: Iterable[str],
) -> Iterator[SpatialScoreRecord]:
    """Yield selected FP32 logits lazily, opening each owning part once.

    Args:
        completion (SpatialCompletion): Authenticated completion handle.
        selected_example_ids (Iterable[str]): Exact requested example set.

    Yields:
        SpatialScoreRecord: Scores in immutable plan order.

    Raises:
        RuntimeError: Selection, payload, tensor, or digest differs.
    """
    selected: set[str] = set(selected_example_ids)
    if not selected:
        return
    available: set[str] = {row.example_id for row in completion.plan.rows}
    missing: set[str] = selected - available
    if missing:
        raise RuntimeError(f"spatial-cache examples are absent: {sorted(missing)[:3]}")
    for part in completion.parts:
        chosen: tuple[dict[str, object], ...] = tuple(
            row for row in part.rows if cast(str, row["example_id"]) in selected
        )
        if not chosen:
            continue
        logits_path: Path = part.path / "logits.safetensors"
        with safe_open(logits_path, framework="pt", device="cpu") as file:
            for row in chosen:
                example_id: str = cast(str, row["example_id"])
                logits: torch.Tensor = file.get_tensor(
                    cast(str, row["tensor_key"])
                ).contiguous()  # (L,gh,gw)
                shape: tuple[int, int, int] = (
                    cast(int, row["cube_count"]),
                    cast(int, row["grid_height"]),
                    cast(int, row["grid_width"]),
                )
                score_digest: str = cast(str, row["score_sha256"])
                if (
                    logits.dtype != torch.float32
                    or logits.device.type != "cpu"
                    or tuple(logits.shape) != shape
                    or tensor_sha256(logits) != score_digest
                ):
                    raise RuntimeError("spatial-score tensor differs from its index")
                yield SpatialScoreRecord(
                    example_id=example_id,
                    context_id=cast(str, row["context_id"]),
                    spatial_view=cast(SpatialView, row["spatial_view"]),
                    geometry_json=cast(str, row["geometry_json"]),
                    geometry_sha256=cast(str, row["geometry_sha256"]),
                    question_sha256=cast(str, row["question_sha256"]),
                    logits=logits,
                    score_sha256=score_digest,
                    part_id=part.part_id,
                    part_manifest_sha256=part.manifest_sha256,
                    frame_indices=tuple(cast(Sequence[int], row["frame_indices"])),
                    timestamps_seconds=tuple(
                        float(value)
                        for value in cast(Sequence[float], row["timestamps_seconds"])
                    ),
                    source_frame_count=cast(int, row["source_frame_count"]),
                    source_fps=float(cast(float, row["source_fps"])),
                    grid_shape=shape,
                    native_frame_size=(
                        cast(int, row["native_height"]),
                        cast(int, row["native_width"]),
                    ),
                    fitted_frame_size=(
                        cast(int, row["fit_height"]),
                        cast(int, row["fit_width"]),
                    ),
                    media_sha256=cast(str, row["media_sha256"]),
                    duration_seconds=float(cast(float, row["duration_seconds"])),
                    decoder_identity=cast(str, row["decoder_identity"]),
                    library_identity=cast(str, row["library_identity"]),
                    m41_contract_sha256=completion.m41_contract_sha256,
                    m41_weights_sha256=completion.m41_weights_sha256,
                )


__all__: list[str] = [
    "COMPLETION_SCHEMA_VERSION",
    "GEOMETRY_SCHEMA_VERSION",
    "PART_SCHEMA_VERSION",
    "PLAN_SCHEMA_VERSION",
    "POOLING_POLICY",
    "SPATIAL_VIEWS",
    "PlanRow",
    "ProducedScore",
    "SpatialCompletion",
    "SpatialPlan",
    "SpatialScoreRecord",
    "SpatialView",
    "file_sha256",
    "iter_scores",
    "load_completion",
    "load_plan",
    "publish_completion",
    "publish_part",
    "publish_plan",
    "spatial_example_id",
    "tensor_sha256",
    "validate_part",
]
