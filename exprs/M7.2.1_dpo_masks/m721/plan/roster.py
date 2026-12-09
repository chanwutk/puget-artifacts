# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticate the M7.2.0 roster and select deterministic contexts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import cast, Final, TYPE_CHECKING

import pyarrow as pa
from m721.contract import ordered_strings_sha256, sha256_file, sha256_json, TierName
from m721.inference.geometry import fit_geometry, GeometryPlan
from m721.plan.types import (
    as_object,
    CONTEXT_SCHEMA_VERSION,
    ContextRow,
    JsonObject,
    LocatorKind,
    MediaLocator,
    MembershipBand,
    PlannedGeometry,
    require_sha256,
    RosterSelection,
)

if TYPE_CHECKING:
    import duckdb

ROSTER_FILENAME: Final[str] = "roster.parquet"
ROSTER_MANIFEST_FILENAME: Final[str] = "manifest.json"
ROSTER_BUNDLE_SCHEMA_VERSION: Final[str] = "m720-roster-bundle-v2"
ROSTER_SCHEMA_VERSION: Final[str] = "m720-roster-parquet-v2"
_TIER_SQL: Final[dict[TierName, str]] = {
    "train_s": "membership_band = 'train_s'",
    "train_m": "membership_band IN ('train_s', 'train_m_rest')",
    "train_l": "membership_band LIKE 'train_%'",
    "validation_core": "membership_band = 'val_s'",
    "validation_extended": "membership_band IN ('val_s', 'val_rest')",
}
_MEDIA_COLUMNS: Final[tuple[str, ...]] = tuple(
    "file_path file_sha256 file_size_bytes archive_path archive_sha256 "
    "archive_size_bytes archive_index_path archive_index_sha256 member_path "
    "member_size_bytes member_sha256".split()
)
_CONTEXT_COLUMNS: Final[tuple[str, ...]] = tuple(
    "sample_id record_id source_subset source_file source_file_sha256 "
    "source_record_index video_path video_key physical_video_namespace "
    "physical_video_key question choice_labels choice_texts gold membership_band "
    "duration_bucket resolution_bucket duration_seconds native_width native_height".split()
)
_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    _CONTEXT_COLUMNS + ("locator_kind",) + _MEDIA_COLUMNS
)


def _geometry(
    duration: float, native_height: int, native_width: int
) -> PlannedGeometry:
    """Project the shared inference geometry into the planning type.

    Args:
        duration (float): Source duration.
        native_height (int): Source height.
        native_width (int): Source width.

    Returns:
        PlannedGeometry: Shared fitted geometry in planning field names.
    """
    plan: GeometryPlan = fit_geometry(duration, native_height, native_width)
    return PlannedGeometry(
        plan.frame_count,
        plan.frame_height,
        plan.frame_width,
        plan.fine_tokens,
        plan.coarse_tokens,
        plan.total_tokens,
    )


def _authenticate(bundle: Path, expected: str | None) -> tuple[str, str, int, Path]:
    """Authenticate roster manifest and Parquet bytes.

    Args:
        bundle (Path): Bundle directory.
        expected (str | None): Optional pinned manifest digest.

    Returns:
        tuple[str, str, int, Path]: Manifest digest, roster digest/count/path.
    """
    manifest_path: Path = bundle / ROSTER_MANIFEST_FILENAME
    roster_path: Path = bundle / ROSTER_FILENAME
    manifest_sha: str = sha256_file(manifest_path)
    if expected is not None and manifest_sha != expected:
        raise ValueError("roster manifest SHA-256 differs from expected input")
    manifest: JsonObject = as_object(json.loads(manifest_path.read_text()), "manifest")
    semantic: JsonObject = as_object(
        manifest.get("semantic_contract"), "semantic contract"
    )
    output: JsonObject = as_object(manifest.get("output"), "output")
    if (
        manifest.get("schema_version") != ROSTER_BUNDLE_SCHEMA_VERSION
        or manifest.get("roster_schema_version") != ROSTER_SCHEMA_VERSION
        or manifest.get("semantic_sha256") != sha256_json(semantic)
    ):
        raise ValueError("roster schema or semantic hash differs")
    roster_sha: str = require_sha256(output.get("sha256"), "roster sha256")
    count: object = output.get("row_count")
    size: object = output.get("size_bytes")
    if (
        output.get("filename") != ROSTER_FILENAME
        or type(count) is not int
        or type(size) is not int
    ):
        raise ValueError("roster output contract differs")
    if roster_path.stat().st_size != size or sha256_file(roster_path) != roster_sha:
        raise ValueError("roster Parquet bytes differ from manifest")
    return manifest_sha, roster_sha, count, roster_path


def _context(row: JsonObject) -> ContextRow:
    """Project one flat Arrow row into a worker context.

    Args:
        row (JsonObject): Selected roster row.

    Returns:
        ContextRow: Validated context.
    """
    question: str = cast(str, row["question"])
    geometry: PlannedGeometry = _geometry(
        float(row["duration_seconds"]),
        int(row["native_height"]),
        int(row["native_width"]),
    )
    payload: JsonObject = {name: row[name] for name in _CONTEXT_COLUMNS}
    payload.update(
        schema_version=CONTEXT_SCHEMA_VERSION,
        question_sha256=hashlib.sha256(question.encode()).hexdigest(),
        media={
            "kind": row["locator_kind"],
            **{name: row[name] for name in _MEDIA_COLUMNS},
        },
        geometry=asdict(geometry),
    )
    return ContextRow.from_dict(payload)


def _query_selection(
    connection: duckdb.DuckDBPyConnection,
    *,
    tier: TierName,
    seed: int,
    max_videos: int | None,
    max_contexts_per_video: int | None,
    sample_ids: tuple[str, ...],
) -> pa.Table:
    """Apply one tier and deterministic selection through readable views.

    Args:
        connection (duckdb.DuckDBPyConnection): Connection with ``roster_source``.
        tier (TierName): Public nested tier.
        seed (int): Video hash seed.
        max_videos (int | None): Optional video prefix.
        max_contexts_per_video (int | None): Optional question prefix.
        sample_ids (tuple[str, ...]): Optional exact IDs.

    Returns:
        pa.Table: Selected roster projection.
    """
    connection.execute(
        f"CREATE TEMP VIEW tier_rows AS SELECT * FROM roster_source WHERE {_TIER_SQL[tier]}"
    )
    selected: str = ", ".join(_REQUIRED_COLUMNS)
    if sample_ids:
        marks: str = ",".join("?" for _item in sample_ids)
        return connection.execute(
            f"SELECT {selected} FROM tier_rows WHERE sample_id IN ({marks}) "
            "ORDER BY physical_video_namespace, physical_video_key, video_key, sample_id",
            list(sample_ids),
        ).to_arrow_table()
    connection.execute(f"""
        CREATE TEMP VIEW ordered_videos AS
        SELECT *, row_number() OVER (
            ORDER BY video_hash, physical_video_namespace, physical_video_key
        ) video_rank
        FROM (
            SELECT physical_video_namespace, physical_video_key,
                   sha256('{seed}' || chr(0) || physical_video_namespace || chr(0) || physical_video_key) video_hash
            FROM tier_rows GROUP BY ALL
        )
    """)
    limits: list[str] = []
    parameters: list[int] = []
    if max_videos is not None:
        limits.append("v.video_rank <= ?")
        parameters.append(max_videos)
    if max_contexts_per_video is not None:
        limits.append("r.question_rank <= ?")
        parameters.append(max_contexts_per_video)
    where: str = "" if not limits else f"WHERE {' AND '.join(limits)}"
    return connection.execute(
        f"""
        SELECT {", ".join(f"r.{name}" for name in _REQUIRED_COLUMNS)}
        FROM (
            SELECT *, row_number() OVER (
                PARTITION BY physical_video_namespace, physical_video_key ORDER BY sample_id
            ) question_rank
            FROM tier_rows
        ) r JOIN ordered_videos v USING (physical_video_namespace, physical_video_key)
        {where}
        ORDER BY v.video_rank, r.video_key, r.sample_id
    """,
        parameters,
    ).to_arrow_table()


def load_roster_selection(
    roster_dir: Path,
    *,
    tier: TierName,
    expected_manifest_sha256: str | None = None,
    seed: int = 0,
    max_videos: int | None = None,
    max_contexts_per_video: int | None = None,
    sample_ids: tuple[str, ...] = (),
) -> RosterSelection:
    """Authenticate roster v2 and select deterministic whole-video rows.

    Args:
        roster_dir (Path): Published M7.2.0 bundle.
        tier (TierName): Nested train or validation view.
        expected_manifest_sha256 (str | None): Optional manifest digest.
        seed (int): Nonnegative video-order seed.
        max_videos (int | None): Optional video prefix.
        max_contexts_per_video (int | None): Optional question prefix.
        sample_ids (tuple[str, ...]): Optional exact selection.

    Returns:
        RosterSelection: Authenticated rows in plan order.
    """
    limits: tuple[int | None, ...] = (max_videos, max_contexts_per_video)
    if tier not in _TIER_SQL or type(seed) is not int or seed < 0:
        raise ValueError("tier or seed is invalid")
    if any(
        value is not None and (type(value) is not int or value <= 0) for value in limits
    ):
        raise ValueError("selection limits must be positive integers")
    if sample_ids and (
        any(value is not None for value in limits)
        or len(set(sample_ids)) != len(sample_ids)
    ):
        raise ValueError("explicit IDs must be unique and cannot use prefix limits")
    bundle: Path = roster_dir.expanduser().resolve()
    manifest_sha: str
    roster_sha: str
    expected_rows: int
    roster_path: Path
    manifest_sha, roster_sha, expected_rows, roster_path = _authenticate(
        bundle, expected_manifest_sha256
    )
    # DuckDB is controller-only. Keep it out of GPU-worker imports: workers
    # consume the already-frozen JSON plan and the lean GPU env omits DuckDB.
    import duckdb

    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    try:
        connection.from_parquet(str(roster_path)).create_view("roster_source")
        columns: set[str] = {
            str(item[0])
            for item in connection.execute("DESCRIBE roster_source").fetchall()
        }
        counts: tuple[int, int] = cast(
            tuple[int, int],
            connection.execute(
                "SELECT count(*), count(DISTINCT sample_id) FROM roster_source"
            ).fetchone(),
        )
        missing: list[str] = sorted(set(_REQUIRED_COLUMNS) - columns)
        if missing or counts != (expected_rows, expected_rows):
            raise ValueError(f"roster columns/counts differ; missing={missing}")
        result: pa.Table = _query_selection(
            connection,
            tier=tier,
            seed=seed,
            max_videos=max_videos,
            max_contexts_per_video=max_contexts_per_video,
            sample_ids=sample_ids,
        )
        rows: list[JsonObject] = cast(list[JsonObject], result.to_pylist())
    finally:
        connection.close()
    contexts: tuple[ContextRow, ...] = tuple(_context(row) for row in rows)
    if not contexts or (
        sample_ids and {row.sample_id for row in contexts} != set(sample_ids)
    ):
        raise ValueError("selection is empty or misses requested sample IDs")
    selection_sha: str = sha256_json(
        {
            "tier": tier,
            "seed": seed,
            "max_videos": max_videos,
            "max_contexts_per_video": max_contexts_per_video,
            "requested_sample_ids": list(sample_ids),
            "ordered_context_ids_sha256": ordered_strings_sha256(
                [row.sample_id for row in contexts]
            ),
        }
    )
    return RosterSelection(
        bundle,
        manifest_sha,
        roster_sha,
        tier,
        seed,
        max_videos,
        max_contexts_per_video,
        sample_ids,
        contexts,
        selection_sha,
    )


__all__: list[str] = [
    "CONTEXT_SCHEMA_VERSION",
    "ContextRow",
    "JsonObject",
    "LocatorKind",
    "MediaLocator",
    "MembershipBand",
    "PlannedGeometry",
    "ROSTER_BUNDLE_SCHEMA_VERSION",
    "ROSTER_FILENAME",
    "ROSTER_MANIFEST_FILENAME",
    "ROSTER_SCHEMA_VERSION",
    "RosterSelection",
    "load_roster_selection",
]
