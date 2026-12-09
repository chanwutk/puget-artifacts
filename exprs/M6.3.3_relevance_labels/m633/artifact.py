# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Canonical encoding and atomic publication for M6.3.3 label bundles."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import cast, TypeAlias

import pyarrow as pa
import pyarrow.parquet as pq

from .labels import PackedLabelTargets

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]

LABELS_FILENAME: str = "labels.parquet"
LABEL_BUNDLE_SCHEMA_VERSION: str = "m633-label-bundle-v4"
LABEL_COMPLETION_SCHEMA_VERSION: str = "m633-label-completion-v4"
# Selected masks change label semantics, while preserving the packed row layout.
SELECTED_LABEL_BUNDLE_SCHEMA_VERSION: str = "m633-label-bundle-v5"
_COMPLETION_SCHEMAS: dict[str, str] = {
    LABEL_BUNDLE_SCHEMA_VERSION: LABEL_COMPLETION_SCHEMA_VERSION,
    SELECTED_LABEL_BUNDLE_SCHEMA_VERSION: "m633-label-completion-v5",
}
LABEL_SCHEMA: pa.Schema = pa.schema(
    [
        ("example_id", pa.string()),
        ("context_id", pa.string()),
        ("spatial_view", pa.string()),
        ("views_json", pa.string()),
        ("temporal_bits", pa.binary()),
        ("spatial_bits", pa.binary()),
        ("joint_bits", pa.binary()),
        ("valid_bits", pa.binary()),
        ("cube_count", pa.int32()),
        ("grid_height", pa.int32()),
        ("grid_width", pa.int32()),
        ("contingency", pa.list_(pa.int64(), 4)),
        ("temporal_provenance_json", pa.string()),
        ("spatial_provenance_json", pa.string()),
        ("clock_provenance_json", pa.string()),
        ("passthrough_json", pa.string()),
    ]
)


class LabelRows(Sequence[dict[str, JsonValue]]):
    """Lazy deterministic access to authenticated packed Parquet rows.

    Attributes:
        path (Path): Authenticated labels Parquet path.
        example_ids (tuple[str, ...]): Ordered unique training-example identities.
        context_ids (tuple[str, ...]): Ordered base roster identities.
        spatial_views (tuple[str, ...]): Ordered spatial geometry identities.
        views (tuple[tuple[str, ...], ...]): Lightweight view memberships.
    """

    def __init__(
        self,
        path: Path,
        example_ids: tuple[str, ...],
        context_ids: tuple[str, ...],
        spatial_views: tuple[str, ...],
        views: tuple[tuple[str, ...], ...],
    ) -> None:
        """Bind metadata without decoding any packed target mask.

        Args:
            path (Path): Authenticated labels Parquet path.
            example_ids (tuple[str, ...]): Ordered unique example identities.
            context_ids (tuple[str, ...]): Ordered base roster identities.
            spatial_views (tuple[str, ...]): Ordered spatial geometry identities.
            views (tuple[tuple[str, ...], ...]): Ordered view memberships.
        """
        if not (
            len(example_ids) == len(context_ids) == len(spatial_views) == len(views)
        ):
            raise ValueError("label metadata columns have different lengths")
        self.path: Path = path
        self.example_ids: tuple[str, ...] = example_ids
        self.context_ids: tuple[str, ...] = context_ids
        self.spatial_views: tuple[str, ...] = spatial_views
        self.views: tuple[tuple[str, ...], ...] = views
        parquet: pq.ParquetFile = pq.ParquetFile(path)
        cumulative: list[int] = []
        total: int = 0
        for index in range(parquet.num_row_groups):
            total += parquet.metadata.row_group(index).num_rows
            cumulative.append(total)
        if total != len(example_ids):
            raise RuntimeError("label metadata count differs from row groups")
        self._row_group_ends: tuple[int, ...] = tuple(cumulative)
        self._cached_group_index: int | None = None
        self._cached_group: pa.Table | None = None

    def __len__(self) -> int:
        """Return the authenticated row count.

        Returns:
            int: Number of label rows.
        """
        return len(self.example_ids)

    def _row(self, index: int) -> dict[str, JsonValue]:
        """Decode one row from its bounded Parquet row group.

        Args:
            index (int): Normalized nonnegative row index.

        Returns:
            dict[str, JsonValue]: Logical label row.
        """
        group_index: int = bisect_right(self._row_group_ends, index)
        group_start: int = (
            0 if group_index == 0 else self._row_group_ends[group_index - 1]
        )
        if self._cached_group_index != group_index or self._cached_group is None:
            parquet: pq.ParquetFile = pq.ParquetFile(self.path)
            self._cached_group = parquet.read_row_group(group_index)
            self._cached_group_index = group_index
        cached_group: pa.Table | None = self._cached_group
        if cached_group is None:
            raise RuntimeError("label row-group cache was not populated")
        payload: dict[str, object] = cast(
            dict[str, object],
            cached_group.slice(index - group_start, 1).to_pylist()[0],
        )
        return _decode_row(payload)

    def __getitem__(
        self, index: int | slice
    ) -> dict[str, JsonValue] | tuple[dict[str, JsonValue], ...]:
        """Decode one requested row or an explicit slice.

        Args:
            index (int | slice): Positional row selection.

        Returns:
            dict[str, JsonValue] | tuple[dict[str, JsonValue], ...]: Logical rows.

        Raises:
            IndexError: Integer index is outside the bundle.
        """
        if isinstance(index, slice):
            start: int
            stop: int
            step: int
            start, stop, step = index.indices(len(self))
            return tuple(self._row(item) for item in range(start, stop, step))
        normalized: int = index + len(self) if index < 0 else index
        if normalized < 0 or normalized >= len(self):
            raise IndexError("label row index out of range")
        return self._row(normalized)

    def __iter__(self) -> Iterator[dict[str, JsonValue]]:
        """Decode rows in deterministic artifact order.

        Yields:
            dict[str, JsonValue]: One logical label row at a time.
        """
        for index in range(len(self)):
            yield self._row(index)


@dataclass(frozen=True)
class LabelBundle:
    """Authenticated published M6.3.3 labels and manifest.

    Attributes:
        path (Path): Resolved immutable bundle directory.
        manifest (dict[str, JsonValue]): Validated bundle manifest.
        rows (LabelRows): Lazy canonical training-example rows.
        manifest_sha256 (str): Exact manifest-file digest.
        example_index (Mapping[str, int]): Example identity to row index.
    """

    path: Path
    manifest: dict[str, JsonValue]
    rows: LabelRows
    manifest_sha256: str
    example_index: Mapping[str, int]

    def get_row(self, example_id: str) -> dict[str, JsonValue]:
        """Decode one training-example row by exact identity.

        Args:
            example_id (str): Exact example identity.

        Returns:
            dict[str, JsonValue]: Logical label row.

        Raises:
            KeyError: Example identity is absent.
        """
        return cast(dict[str, JsonValue], self.rows[self.example_index[example_id]])


def canonical_json(value: JsonValue) -> str:
    """Encode one JSON value with deterministic keys and no NaN values.

    Args:
        value (JsonValue): JSON-compatible value.

    Returns:
        str: Compact canonical JSON text without a trailing newline.

    Raises:
        ValueError: The value contains NaN or infinity.
        TypeError: The value is not JSON-compatible.
    """
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def file_sha256(path: Path) -> str:
    """Hash a regular non-symlink file.

    Args:
        path (Path): File to authenticate.

    Returns:
        str: Lowercase SHA-256 digest.

    Raises:
        RuntimeError: The path is missing, indirect, or not a regular file.
    """
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"artifact must be a regular non-symlink file: {path}")
    digest: hashlib._Hash = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path: Path, expected_sha256: str, *, label: str) -> Path:
    """Resolve and authenticate an exact input file.

    Args:
        path (Path): Absolute input path.
        expected_sha256 (str): Expected lowercase SHA-256.
        label (str): Diagnostic input name.

    Returns:
        Path: Resolved authenticated path.

    Raises:
        RuntimeError: The path or digest is invalid or differs.
    """
    hexadecimal: set[str] = set("0123456789abcdef")
    if len(expected_sha256) != 64 or set(expected_sha256) - hexadecimal:
        raise RuntimeError(f"{label} SHA-256 is malformed")
    if not path.is_absolute() or path.is_symlink():
        raise RuntimeError(f"{label} path must be absolute and non-symlink")
    try:
        resolved: Path = path.resolve(strict=True)
    except OSError as error:
        raise RuntimeError(f"{label} path is unreadable: {path}") from error
    observed: str = file_sha256(resolved)
    if observed != expected_sha256:
        raise RuntimeError(f"{label} SHA-256 mismatch: {observed} != {expected_sha256}")
    return resolved


def _write_bytes_atomic(path: Path, payload: bytes) -> None:
    """Write one file by same-directory temporary replacement.

    Args:
        path (Path): Destination file.
        payload (bytes): Complete bytes to publish.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor: int
    temporary_name: str
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary: Path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _pack(bits: Sequence[bool]) -> bytes:
    """Pack booleans little-endian within each byte.

    Args:
        bits (Sequence[bool]): Ordered bits.

    Returns:
        bytes: Compact bit payload.
    """
    payload: bytearray = bytearray((len(bits) + 7) // 8)
    for index, value in enumerate(bits):
        if value:
            payload[index // 8] |= 1 << (index % 8)
    return bytes(payload)


def _unpack(payload: bytes, count: int) -> list[bool]:
    """Unpack the first ``count`` little-endian bits.

    Args:
        payload (bytes): Packed bits.
        count (int): Number of logical values.

    Returns:
        list[bool]: Ordered Boolean values.
    """
    return [bool(payload[index // 8] & (1 << (index % 8))) for index in range(count)]


def _encode_row(row: Mapping[str, JsonValue]) -> dict[str, object]:
    """Encode one logical label row into the packed Arrow schema.

    Args:
        row (Mapping[str, JsonValue]): Logical label row.

    Returns:
        dict[str, object]: Packed Arrow row.
    """
    targets: dict[str, JsonValue] = cast(dict[str, JsonValue], row["targets"])
    temporal: list[bool] = cast(list[bool], targets["temporal"])
    spatial: list[list[list[bool]]] = cast(list[list[list[bool]]], targets["spatial"])
    cubes: int = len(spatial)
    height: int = len(spatial[0])
    width: int = len(spatial[0][0])

    def flattened(grid: list[list[list[bool]]]) -> list[bool]:
        """Flatten one cube-major Boolean grid.

        Args:
            grid (list[list[list[bool]]]): Rectangular grid.

        Returns:
            list[bool]: Cube-major values.
        """
        return [bit for cube in grid for line in cube for bit in line]

    return {
        "example_id": row["example_id"],
        "context_id": row["context_id"],
        "spatial_view": row["spatial_view"],
        "views_json": canonical_json(cast(JsonValue, row.get("views", []))),
        "temporal_bits": _pack(temporal),
        "spatial_bits": _pack(flattened(spatial)),
        "joint_bits": _pack(flattened(cast(list[list[list[bool]]], targets["joint"]))),
        "valid_bits": _pack(flattened(cast(list[list[list[bool]]], targets["valid"]))),
        "cube_count": cubes,
        "grid_height": height,
        "grid_width": width,
        "contingency": cast(list[int], row["contingency_00_01_10_11"]),
        "temporal_provenance_json": canonical_json(
            cast(JsonValue, row["temporal_provenance"])
        ),
        "spatial_provenance_json": canonical_json(
            cast(JsonValue, row["spatial_provenance"])
        ),
        "clock_provenance_json": canonical_json(
            cast(JsonValue, row["clock_provenance"])
        ),
        "passthrough_json": "",
    }


def pack_label_row(
    row: Mapping[str, JsonValue],
    *,
    packed_targets: PackedLabelTargets | None = None,
) -> dict[str, object]:
    """Pack one validated logical row for bounded-memory publication.

    Args:
        row (Mapping[str, JsonValue]): Logical label row.
        packed_targets (PackedLabelTargets | None): Optional already-packed targets.

    Returns:
        dict[str, object]: Arrow-ready row containing packed masks.
    """
    if packed_targets is None:
        return _encode_row(row)
    cubes: int
    height: int
    width: int
    cubes, height, width = packed_targets.grid_shape
    return {
        "example_id": row["example_id"],
        "context_id": row["context_id"],
        "spatial_view": row["spatial_view"],
        "views_json": canonical_json(cast(JsonValue, row.get("views", []))),
        "temporal_bits": packed_targets.temporal_bits,
        "spatial_bits": packed_targets.spatial_bits,
        "joint_bits": packed_targets.joint_bits,
        "valid_bits": packed_targets.valid_bits,
        "cube_count": cubes,
        "grid_height": height,
        "grid_width": width,
        "contingency": list(packed_targets.contingency),
        "temporal_provenance_json": canonical_json(
            cast(JsonValue, row["temporal_provenance"])
        ),
        "spatial_provenance_json": canonical_json(
            cast(JsonValue, row["spatial_provenance"])
        ),
        "clock_provenance_json": canonical_json(
            cast(JsonValue, row["clock_provenance"])
        ),
        "passthrough_json": "",
    }


def _decode_row(row: Mapping[str, object]) -> dict[str, JsonValue]:
    """Decode one packed Arrow row to the stable public logical shape.

    Args:
        row (Mapping[str, object]): Packed Arrow row.

    Returns:
        dict[str, JsonValue]: Logical label row.
    """
    cubes: int = cast(int, row["cube_count"])
    height: int = cast(int, row["grid_height"])
    width: int = cast(int, row["grid_width"])
    count: int = cubes * height * width

    def grid(name: str) -> list[JsonValue]:
        """Decode one packed cube-major Boolean target grid.

        Args:
            name (str): Packed Parquet column name.

        Returns:
            list[JsonValue]: Nested cube, row, and column Boolean values.
        """
        values: list[bool] = _unpack(cast(bytes, row[name]), count)
        return cast(
            list[JsonValue],
            [
                [
                    values[(c * height + h) * width : (c * height + h + 1) * width]
                    for h in range(height)
                ]
                for c in range(cubes)
            ],
        )

    return {
        "example_id": cast(str, row["example_id"]),
        "context_id": cast(str, row["context_id"]),
        "spatial_view": cast(str, row["spatial_view"]),
        "views": cast(JsonValue, json.loads(cast(str, row["views_json"]))),
        "targets": {
            "temporal": cast(
                list[JsonValue], _unpack(cast(bytes, row["temporal_bits"]), cubes)
            ),
            "spatial": grid("spatial_bits"),
            "joint": grid("joint_bits"),
            "valid": grid("valid_bits"),
        },
        "contingency_00_01_10_11": cast(list[JsonValue], row["contingency"]),
        "temporal_provenance": cast(
            JsonValue, json.loads(cast(str, row["temporal_provenance_json"]))
        ),
        "spatial_provenance": cast(
            JsonValue, json.loads(cast(str, row["spatial_provenance_json"]))
        ),
        "clock_provenance": cast(
            JsonValue, json.loads(cast(str, row["clock_provenance_json"]))
        ),
    }


def publish_bundle(
    destination: Path,
    *,
    rows: Iterable[Mapping[str, object]],
    manifest_core: Mapping[str, JsonValue],
    schema_version: str = LABEL_BUNDLE_SCHEMA_VERSION,
) -> dict[str, JsonValue]:
    """Atomically publish canonical rows, provenance, manifest, and completion.

    The destination must not already exist. Rows keep temporal, spatial, and
    clock provenance as separate fields; the publisher refuses rows lacking
    any of them.

    Args:
        destination (Path): New bundle directory to publish.
        rows (Iterable[Mapping[str, object]]): Single-pass packed rows.
        manifest_core (Mapping[str, JsonValue]): Authenticated input and policy data.
        schema_version (str): Legacy v4 or Qwen-selected v5 semantics.

    Returns:
        dict[str, JsonValue]: Published manifest including output digests.

    Raises:
        RuntimeError: Destination exists or required provenance is absent.
        ValueError: No rows are supplied.
    """
    if destination.exists() or destination.is_symlink():
        raise RuntimeError(f"refusing to replace existing bundle: {destination}")
    if schema_version not in _COMPLETION_SCHEMAS:
        raise ValueError("unsupported label-bundle schema")
    parent: Path = destination.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging: Path = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.incomplete.", dir=parent)
    )
    try:
        rows_path: Path = staging / LABELS_FILENAME
        writer: pq.ParquetWriter = pq.ParquetWriter(
            rows_path, LABEL_SCHEMA, compression="zstd"
        )
        example_ids: set[str] = set()
        row_count: int = 0
        batch_rows: list[dict[str, object]] = []
        try:
            for row in rows:
                required: tuple[str, ...] = (
                    "temporal_provenance_json",
                    "spatial_provenance_json",
                    "clock_provenance_json",
                )
                for field in required:
                    if not isinstance(row.get(field), str):
                        logical_field: str = field.removesuffix("_json")
                        raise RuntimeError(f"label row lacks separate {logical_field}")
                example_id: object = row.get("example_id")
                context_id: object = row.get("context_id")
                spatial_view: object = row.get("spatial_view")
                if not isinstance(example_id, str) or not example_id:
                    raise RuntimeError("label row example_id must be nonempty")
                if not isinstance(context_id, str) or not context_id:
                    raise RuntimeError("label row context_id must be nonempty")
                if not isinstance(spatial_view, str) or not spatial_view:
                    raise RuntimeError("label row spatial_view must be nonempty")
                if example_id in example_ids:
                    raise RuntimeError("label row example identities must be unique")
                example_ids.add(example_id)
                row_count += 1
                batch_rows.append(dict(row))
                if len(batch_rows) == 128:
                    writer.write_table(
                        pa.Table.from_pylist(batch_rows, schema=LABEL_SCHEMA)
                    )
                    batch_rows.clear()
            if batch_rows:
                writer.write_table(
                    pa.Table.from_pylist(batch_rows, schema=LABEL_SCHEMA)
                )
        finally:
            writer.close()
        if row_count == 0:
            raise ValueError("label bundle must contain at least one row")
        labels_descriptor: int = os.open(rows_path, os.O_RDONLY)
        try:
            os.fsync(labels_descriptor)
        finally:
            os.close(labels_descriptor)
        rows_digest: str = file_sha256(rows_path)
        rows_size: int = rows_path.stat().st_size
        manifest: dict[str, JsonValue] = dict(manifest_core)
        manifest.update(
            {
                "schema_version": schema_version,
                "row_count": row_count,
                "outputs": {
                    LABELS_FILENAME: {
                        "sha256": rows_digest,
                        "bytes": rows_size,
                    }
                },
            }
        )
        manifest_payload: bytes = (canonical_json(manifest) + "\n").encode("utf-8")
        manifest_path: Path = staging / "manifest.json"
        _write_bytes_atomic(manifest_path, manifest_payload)
        completion: dict[str, JsonValue] = {
            "schema_version": _COMPLETION_SCHEMAS[schema_version],
            "manifest_sha256": hashlib.sha256(manifest_payload).hexdigest(),
            "row_count": row_count,
        }
        _write_bytes_atomic(
            staging / "complete.json",
            (canonical_json(completion) + "\n").encode("utf-8"),
        )
        os.replace(staging, destination)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _json_object(payload: bytes, *, label: str) -> dict[str, JsonValue]:
    """Parse one canonical JSON object.

    Args:
        payload (bytes): UTF-8 JSON bytes with optional final newline.
        label (str): Diagnostic artifact name.

    Returns:
        dict[str, JsonValue]: Parsed object.

    Raises:
        RuntimeError: JSON, object shape, or canonical bytes differ.
    """
    try:
        value: object = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"{label} is not readable JSON") from error
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise RuntimeError(f"{label} must be a JSON object")
    result: dict[str, JsonValue] = cast(dict[str, JsonValue], value)
    if payload != (canonical_json(result) + "\n").encode("utf-8"):
        raise RuntimeError(f"{label} is not canonical JSON")
    return result


def load_bundle(
    path: Path, *, expected_manifest_sha256: str | None = None
) -> LabelBundle:
    """Authenticate and load one atomically published M6.3.3 bundle.

    Args:
        path (Path): Complete bundle directory.
        expected_manifest_sha256 (str | None): Optional exact manifest pin.

    Returns:
        LabelBundle: Validated manifest and canonical rows.

    Raises:
        RuntimeError: Membership, schema, digest, count, or JSON differs.
    """
    if path.is_symlink() or not path.is_dir():
        raise RuntimeError("label bundle must be a real directory")
    members: set[str] = {member.name for member in path.iterdir()}
    if members != {LABELS_FILENAME, "manifest.json", "complete.json"}:
        raise RuntimeError("label bundle membership differs")
    if any(member.is_symlink() or not member.is_file() for member in path.iterdir()):
        raise RuntimeError("label bundle contains a non-regular member")
    manifest_path: Path = path / "manifest.json"
    manifest_payload: bytes = manifest_path.read_bytes()
    manifest_digest: str = hashlib.sha256(manifest_payload).hexdigest()
    if (
        expected_manifest_sha256 is not None
        and manifest_digest != expected_manifest_sha256
    ):
        raise RuntimeError("label manifest digest differs from the trusted pin")
    manifest: dict[str, JsonValue] = _json_object(
        manifest_payload, label="label manifest"
    )
    completion: dict[str, JsonValue] = _json_object(
        (path / "complete.json").read_bytes(), label="label completion"
    )
    schema_version: JsonValue | None = manifest.get("schema_version")
    if (
        not isinstance(schema_version, str)
        or schema_version not in _COMPLETION_SCHEMAS
        or completion.get("schema_version") != _COMPLETION_SCHEMAS[schema_version]
        or completion.get("manifest_sha256") != manifest_digest
        or completion.get("row_count") != manifest.get("row_count")
    ):
        raise RuntimeError("label completion and manifest differ")
    labels_path: Path = path / LABELS_FILENAME
    outputs: JsonValue | None = manifest.get("outputs")
    if not isinstance(outputs, dict) or set(outputs) != {LABELS_FILENAME}:
        raise RuntimeError("label manifest output binding is malformed")
    output: JsonValue = outputs[LABELS_FILENAME]
    if not isinstance(output, dict) or output != {
        "sha256": file_sha256(labels_path),
        "bytes": labels_path.stat().st_size,
    }:
        raise RuntimeError("labels payload differs from its manifest")
    parquet: pq.ParquetFile = pq.ParquetFile(labels_path)
    if not parquet.schema_arrow.equals(LABEL_SCHEMA):
        raise RuntimeError("labels Parquet schema differs")
    metadata: pa.Table = pq.read_table(
        labels_path,
        columns=["example_id", "context_id", "spatial_view", "views_json"],
    )
    if metadata.num_rows != manifest.get("row_count"):
        raise RuntimeError("label row count differs from its manifest")
    example_values: list[object] = metadata.column("example_id").to_pylist()
    if any(not isinstance(value, str) or not value for value in example_values):
        raise RuntimeError("label example identities are malformed")
    example_ids: tuple[str, ...] = tuple(cast(str, value) for value in example_values)
    if len(set(example_ids)) != len(example_ids):
        raise RuntimeError("label example identities are malformed or repeated")
    context_values: list[object] = metadata.column("context_id").to_pylist()
    if any(not isinstance(value, str) or not value for value in context_values):
        raise RuntimeError("label context identities are malformed")
    context_ids: tuple[str, ...] = tuple(cast(str, value) for value in context_values)
    spatial_view_values: list[object] = metadata.column("spatial_view").to_pylist()
    if any(not isinstance(value, str) or not value for value in spatial_view_values):
        raise RuntimeError("label spatial views are malformed")
    spatial_views: tuple[str, ...] = tuple(
        cast(str, value) for value in spatial_view_values
    )
    view_values: list[object] = metadata.column("views_json").to_pylist()
    parsed_views: list[tuple[str, ...]] = []
    for value in view_values:
        if not isinstance(value, str):
            raise RuntimeError("label view metadata is malformed")
        raw_views: object = json.loads(value)
        if not isinstance(raw_views, list) or any(
            not isinstance(item, str) for item in raw_views
        ):
            raise RuntimeError("label view metadata is malformed")
        parsed_views.append(tuple(cast(list[str], raw_views)))
    rows: LabelRows = LabelRows(
        labels_path.resolve(),
        example_ids,
        context_ids,
        spatial_views,
        tuple(parsed_views),
    )
    example_index: Mapping[str, int] = MappingProxyType(
        {example_id: index for index, example_id in enumerate(example_ids)}
    )
    return LabelBundle(path.resolve(), manifest, rows, manifest_digest, example_index)
