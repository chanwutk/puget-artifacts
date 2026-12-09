# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Load and register the immutable inputs for the M7.2.0 roster.

The raw annotation JSON requires Python parsing because its first conversation
turn is a free-form multiple-choice prompt. Routes and media metadata remain
short, named DuckDB views so each input boundary is visible during an audit.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import duckdb
import pyarrow as pa

from m720.source.identity import (
    authenticate_metadata_manifest,
    file_identity,
    HashDigest,
    InputIdentity,
)
from m720.source.records import load_annotation_table, load_exclusion_table

# The older Muse run covered one subset and stored IDs without that prefix.
LEGACY_ROUTE_SUBSET: str = "0_30_s_academic_v0_1"

# HLVid has opaque identifiers, so it cannot participate in the M3.4 ID join.
HLVID_ASSUMPTION: str = (
    "HLVid has no overlapping videos; its released identifiers are opaque, so "
    "M7.2.0 records this as an explicit assumption."
)


@dataclass(frozen=True)
class SourcePaths:
    """Paths consumed by the roster build.

    Attributes:
        llava_root (Path): LLaVA-Video-178K extraction root.
        first_turn_routes (Path): Incremental first-turn Muse JSONL.
        legacy_routes (Path): Earlier mixed-turn Muse JSONL.
        benchmark_exclusion (Path): M3.4 namespace-aware exclusion JSON.
        metadata (Path): Shared metadata Parquet or legacy metadata JSONL.
        metadata_manifest (Path | None): Optional metadata manifest.
    """

    llava_root: Path
    first_turn_routes: Path
    legacy_routes: Path
    benchmark_exclusion: Path
    metadata: Path
    metadata_manifest: Path | None = None


@dataclass(frozen=True)
class RegisteredInputs:
    """Identities and declarations collected while registering raw inputs.

    Attributes:
        annotations (tuple[InputIdentity, ...]): Annotation file identities.
        routes (tuple[InputIdentity, InputIdentity]): Muse route identities.
        exclusion (InputIdentity): Benchmark exclusion artifact identity.
        metadata (InputIdentity): Media metadata table identity.
        metadata_semantic_sha256 (str): Host-neutral metadata row digest.
        metadata_manifest (InputIdentity | None): Optional manifest identity.
        benchmark_namespaces (tuple[str, ...]): Comparable namespaces declared
            by the M3.4 artifact, including declarations with zero identities.
        opaque_benchmarks (tuple[str, ...]): Benchmarks lacking comparable IDs.
    """

    annotations: tuple[InputIdentity, ...]
    routes: tuple[InputIdentity, InputIdentity]
    exclusion: InputIdentity
    metadata: InputIdentity
    metadata_semantic_sha256: str
    metadata_manifest: InputIdentity | None
    benchmark_namespaces: tuple[str, ...]
    opaque_benchmarks: tuple[str, ...]


def scalar_int(connection: duckdb.DuckDBPyConnection, sql: str) -> int:
    """Execute a scalar count query.

    Args:
        connection (duckdb.DuckDBPyConnection): Active database connection.
        sql (str): Trusted internal SQL returning one integer.

    Returns:
        int: Scalar result.

    Raises:
        RuntimeError: If the query returns no row.
    """
    result: tuple[object, ...] | None = connection.execute(sql).fetchone()
    if result is None:
        raise RuntimeError("scalar query returned no row")
    return int(cast(int, result[0]))


def _sql_path(path: Path) -> str:
    """Quote a path for a DuckDB string literal.

    Args:
        path (Path): Absolute or relative filesystem path.

    Returns:
        str: Escaped path text without surrounding quotes.
    """
    return str(path).replace("'", "''")


def _register_json_or_parquet(
    connection: duckdb.DuckDBPyConnection,
    *,
    view_name: str,
    path: Path,
) -> None:
    """Register one immutable JSONL or Parquet file as a DuckDB view.

    Args:
        connection (duckdb.DuckDBPyConnection): Active database connection.
        view_name (str): Trusted internal view name.
        path (Path): Input file.

    Returns:
        None.

    Raises:
        ValueError: If the suffix is unsupported.
    """
    sql_path: str = _sql_path(path)
    if path.suffix == ".parquet":
        reader: str = f"read_parquet('{sql_path}')"
    elif path.suffix in {".jsonl", ".json"}:
        reader = f"read_json_auto('{sql_path}', format='newline_delimited')"
    else:
        raise ValueError(f"unsupported table input: {path}")
    connection.execute(
        f"CREATE OR REPLACE TEMP VIEW {view_name} AS SELECT * FROM {reader}"
    )


def _require_columns(
    connection: duckdb.DuckDBPyConnection,
    view_name: str,
    required: set[str],
) -> None:
    """Require named columns while tolerating forward-compatible extras.

    Args:
        connection (duckdb.DuckDBPyConnection): Active database connection.
        view_name (str): Trusted internal view name.
        required (set[str]): Required column names.

    Returns:
        None.

    Raises:
        ValueError: If any required field is absent.
    """
    described: list[tuple[object, ...]] = connection.execute(
        f"DESCRIBE {view_name}"
    ).fetchall()
    actual: set[str] = {str(row[0]) for row in described}
    missing: list[str] = sorted(required - actual)
    if missing:
        raise ValueError(f"{view_name} is missing columns: {missing}")


def _register_routes(
    connection: duckdb.DuckDBPyConnection,
    first_turn_path: Path,
    legacy_path: Path,
) -> tuple[InputIdentity, InputIdentity]:
    """Register the canonical union of both Muse route files.

    Args:
        connection (duckdb.DuckDBPyConnection): Active database connection.
        first_turn_path (Path): Incremental first-turn stream.
        legacy_path (Path): Earlier mixed-turn stream.

    Returns:
        tuple[InputIdentity, InputIdentity]: Physical input identities.
    """
    _register_json_or_parquet(
        connection, view_name="route_first_raw", path=first_turn_path
    )
    _register_json_or_parquet(
        connection, view_name="route_legacy_raw", path=legacy_path
    )
    required: set[str] = {
        "sample_id",
        "video_key",
        "question",
        "question_sha256",
        "status",
        "category",
        "subtype",
        "evidence_json",
        "timestamp_anchors_json",
        "error",
    }
    _require_columns(connection, "route_first_raw", required)
    _require_columns(connection, "route_legacy_raw", required)
    first_rows: int = scalar_int(connection, "SELECT count(*) FROM route_first_raw")
    legacy_rows: int = scalar_int(connection, "SELECT count(*) FROM route_legacy_raw")
    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW routes AS
        SELECT sample_id::VARCHAR AS sample_id,
               sample_id::VARCHAR AS muse_source_sample_id,
               'first_turn' AS muse_source,
               video_key::VARCHAR AS video_key,
               question::VARCHAR AS route_question,
               question_sha256::VARCHAR AS muse_question_sha256,
               status::VARCHAR AS muse_status,
               CASE WHEN status = 'succeeded' THEN category::VARCHAR ELSE 'unknown' END
                   AS muse_category,
               CASE WHEN status = 'succeeded' THEN subtype::VARCHAR ELSE 'unknown' END
                   AS muse_subtype,
               coalesce(evidence_json::VARCHAR, '[]') AS muse_evidence_json,
               coalesce(timestamp_anchors_json::VARCHAR, '[]')
                   AS muse_timestamp_anchors_json,
               error::VARCHAR AS muse_error
        FROM route_first_raw
        UNION ALL
        SELECT '{LEGACY_ROUTE_SUBSET}-' || sample_id::VARCHAR AS sample_id,
               sample_id::VARCHAR AS muse_source_sample_id,
               'legacy' AS muse_source,
               video_key::VARCHAR AS video_key,
               question::VARCHAR AS route_question,
               question_sha256::VARCHAR AS muse_question_sha256,
               status::VARCHAR AS muse_status,
               CASE WHEN status = 'succeeded' THEN category::VARCHAR ELSE 'unknown' END
                   AS muse_category,
               CASE WHEN status = 'succeeded' THEN subtype::VARCHAR ELSE 'unknown' END
                   AS muse_subtype,
               coalesce(evidence_json::VARCHAR, '[]') AS muse_evidence_json,
               coalesce(timestamp_anchors_json::VARCHAR, '[]')
                   AS muse_timestamp_anchors_json,
               error::VARCHAR AS muse_error
        FROM route_legacy_raw
        WHERE regexp_matches(sample_id, '-00$')
        """)
    return (
        file_identity(first_turn_path, first_turn_path.name, first_rows),
        file_identity(legacy_path, legacy_path.name, legacy_rows),
    )


def _register_metadata(
    connection: duckdb.DuckDBPyConnection, path: Path
) -> InputIdentity:
    """Register media metadata and validate its consumed schema.

    Args:
        connection (duckdb.DuckDBPyConnection): Active database connection.
        path (Path): Shared Parquet or legacy JSONL metadata table.

    Returns:
        InputIdentity: Exact metadata input identity.
    """
    _register_json_or_parquet(connection, view_name="metadata_raw", path=path)
    required: set[str] = {
        "source_subset",
        "record_id",
        "video_key",
        "physical_video_namespace",
        "physical_video_key",
        "locator_kind",
        "file_path",
        "file_sha256",
        "file_size_bytes",
        "archive_path",
        "archive_sha256",
        "archive_size_bytes",
        "archive_index_path",
        "archive_index_sha256",
        "member_path",
        "member_size_bytes",
        "member_sha256",
        "duration_seconds",
        "native_width",
        "native_height",
    }
    _require_columns(connection, "metadata_raw", required)
    connection.execute("""
        CREATE OR REPLACE TEMP VIEW metadata AS
        SELECT source_subset, record_id, video_key,
               physical_video_namespace, physical_video_key,
               locator_kind, file_path, file_sha256, file_size_bytes,
               archive_path, archive_sha256, archive_size_bytes,
               archive_index_path, archive_index_sha256,
               member_path, member_size_bytes, member_sha256,
               duration_seconds::DOUBLE AS duration_seconds,
               native_width::INTEGER AS native_width,
               native_height::INTEGER AS native_height
        FROM metadata_raw
        """)
    row_count: int = scalar_int(connection, "SELECT count(*) FROM metadata")
    return file_identity(path, path.name, row_count)


def _metadata_semantic_sha256(connection: duckdb.DuckDBPyConnection) -> str:
    """Hash metadata content without machine-specific absolute paths.

    Content hashes, sizes, member paths, duration, and geometry still bind the
    exact media. Only the three runtime locator paths are omitted so equivalent
    ``/datasets`` and ``/lustre-storage/datasets`` mounts share an identity.

    Args:
        connection (duckdb.DuckDBPyConnection): Connection with ``metadata``.

    Returns:
        str: Host-neutral semantic digest.
    """
    cursor: duckdb.DuckDBPyConnection = connection.execute("""
        SELECT source_subset, record_id, video_key,
               physical_video_namespace, physical_video_key,
               locator_kind,
               file_sha256, file_size_bytes,
               archive_sha256, archive_size_bytes,
               archive_index_sha256,
               member_path, member_size_bytes, member_sha256,
               duration_seconds, native_width, native_height
        FROM metadata
        ORDER BY source_subset, record_id, video_key
        """)
    digest: HashDigest = hashlib.sha256()
    while True:
        rows: list[tuple[object, ...]] = cursor.fetchmany(10_000)
        if not rows:
            break
        for row in rows:
            encoded: str = json.dumps(
                list(row), ensure_ascii=False, separators=(",", ":")
            )
            digest.update((encoded + "\n").encode("utf-8"))
    return digest.hexdigest()


def register_input_views(
    connection: duckdb.DuckDBPyConnection,
    paths: SourcePaths,
    *,
    assume_hlvid_no_overlap: bool,
    expected_first_turn_routes_sha256: str | None,
    expected_legacy_routes_sha256: str | None,
    expected_metadata_manifest_sha256: str | None,
) -> RegisteredInputs:
    """Register raw annotations, routes, exclusions, and metadata.

    Args:
        connection (duckdb.DuckDBPyConnection): Empty or reusable connection.
        paths (SourcePaths): Immutable input paths.
        assume_hlvid_no_overlap (bool): Explicit acceptance of opaque HLVid IDs.
        expected_first_turn_routes_sha256 (str | None): Optional launch pin.
        expected_legacy_routes_sha256 (str | None): Optional launch pin.
        expected_metadata_manifest_sha256 (str | None): Optional launch pin.

    Returns:
        RegisteredInputs: Exact identities and opaque benchmark declarations.

    Raises:
        FileNotFoundError: If a required input is absent.
        ValueError: If an input fails parsing or authentication.
    """
    annotation_table: pa.Table
    annotation_identities: tuple[InputIdentity, ...]
    annotation_table, annotation_identities = load_annotation_table(paths.llava_root)
    connection.register("annotation_rows", annotation_table)
    connection.execute(
        "CREATE OR REPLACE TEMP VIEW annotations AS SELECT * FROM annotation_rows"
    )

    route_identities: tuple[InputIdentity, InputIdentity] = _register_routes(
        connection, paths.first_turn_routes, paths.legacy_routes
    )
    expected_route_hashes: tuple[str | None, str | None] = (
        expected_first_turn_routes_sha256,
        expected_legacy_routes_sha256,
    )
    for identity, expected_hash in zip(
        route_identities, expected_route_hashes, strict=True
    ):
        if expected_hash is not None and identity.sha256 != expected_hash:
            raise ValueError(f"route SHA-256 mismatch for {identity.logical_name}")

    exclusion_table: pa.Table
    exclusion_identity: InputIdentity
    benchmark_namespaces: tuple[str, ...]
    opaque_benchmarks: tuple[str, ...]
    (
        exclusion_table,
        exclusion_identity,
        benchmark_namespaces,
        opaque_benchmarks,
    ) = load_exclusion_table(paths.benchmark_exclusion)
    if "hlvid" in opaque_benchmarks and not assume_hlvid_no_overlap:
        raise ValueError(
            "HLVid has opaque identifiers; pass --assume-hlvid-no-overlap to "
            "record the experiment assumption"
        )
    connection.register("benchmark_exclusion_rows", exclusion_table)
    connection.execute("""
        CREATE OR REPLACE TEMP VIEW benchmark_exclusions AS
        SELECT namespace, key FROM benchmark_exclusion_rows
        """)
    benchmark_namespace_table: pa.Table = pa.table(
        {"namespace": list(benchmark_namespaces)},
        schema=pa.schema([("namespace", pa.string())]),
    )
    connection.register("benchmark_namespace_rows", benchmark_namespace_table)
    connection.execute("""
        CREATE OR REPLACE TEMP VIEW benchmark_namespaces AS
        SELECT namespace FROM benchmark_namespace_rows
        """)

    metadata_identity: InputIdentity = _register_metadata(connection, paths.metadata)
    metadata_semantic_sha256: str = _metadata_semantic_sha256(connection)
    metadata_manifest_identity: InputIdentity | None = None
    if paths.metadata_manifest is not None:
        metadata_manifest_identity = authenticate_metadata_manifest(
            paths.metadata_manifest,
            metadata_identity,
            metadata_semantic_sha256,
        )
        if (
            expected_metadata_manifest_sha256 is not None
            and metadata_manifest_identity.sha256 != expected_metadata_manifest_sha256
        ):
            raise ValueError("metadata manifest SHA-256 mismatch")

    return RegisteredInputs(
        annotations=annotation_identities,
        routes=route_identities,
        exclusion=exclusion_identity,
        metadata=metadata_identity,
        metadata_semantic_sha256=metadata_semantic_sha256,
        metadata_manifest=metadata_manifest_identity,
        benchmark_namespaces=benchmark_namespaces,
        opaque_benchmarks=opaque_benchmarks,
    )


__all__: list[str] = [
    "HLVID_ASSUMPTION",
    "RegisteredInputs",
    "SourcePaths",
    "register_input_views",
    "scalar_int",
]
