#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Publish the shared LLaVA-Video-178K video-metadata cache.

The expensive archive crawl already completed in M7.2.0.  This module turns
that authenticated JSONL result into a small, reusable Parquet table without
opening an archive or probing a video again.  Re-running the publisher is a
validated no-op; an existing partial, stale, or modified cache is rejected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import cast, NamedTuple, Protocol

import duckdb

# Make the repository's ``stove`` package available when this file is run as a
# script from its nested dataset directory.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stove.paths import artifacts_root  # noqa: E402

# The completed M7.2.0 aggregate is the only legacy input accepted here.
LEGACY_MANIFEST_SCHEMA_VERSION: str = "m720-media-metadata-manifest-v1"
LEGACY_ROW_SCHEMA_VERSION: str = "m720-media-metadata-row-v1"
LEGACY_METADATA_FILENAME: str = "metadata.jsonl"
LEGACY_MANIFEST_FILENAME: str = "manifest.json"

# The shared cache has its own stable, path-independent artifact contract.
CACHE_MANIFEST_SCHEMA_VERSION: str = "llava-video-178k-metadata-manifest-v1"
CACHE_PRODUCER_VERSION: str = "legacy-jsonl-to-parquet-v1"
CACHE_PARQUET_FILENAME: str = "video_metadata.parquet"
CACHE_MANIFEST_FILENAME: str = "manifest.json"

# SHA-256 values in both manifests are lowercase hexadecimal strings.
SHA256_RE: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}$")

# Keep this list explicit: it is both the Parquet column order and its schema
# audit.  Downstream roster code can therefore select only the fields it needs.
CACHE_COLUMNS: tuple[str, ...] = (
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
)

# These columns define the host-neutral metadata identity. Keep their order in
# sync with M7.2.0's ``_metadata_semantic_sha256`` implementation. The three
# absolute runtime locator paths are intentionally absent; hashes, sizes, and
# member identity still bind the exact media bytes.
SEMANTIC_COLUMNS: tuple[str, ...] = (
    "source_subset",
    "record_id",
    "video_key",
    "physical_video_namespace",
    "physical_video_key",
    "locator_kind",
    "file_sha256",
    "file_size_bytes",
    "archive_sha256",
    "archive_size_bytes",
    "archive_index_sha256",
    "member_path",
    "member_size_bytes",
    "member_sha256",
    "duration_seconds",
    "native_width",
    "native_height",
)

JsonObject = dict[str, object]


class MetadataCacheError(ValueError):
    """Report an invalid source artifact or shared metadata cache."""


class _HashDigest(Protocol):
    """Describe the incremental hash operations used by this module."""

    def update(self, data: bytes, /) -> None:
        """Add bytes to the digest.

        Args:
            data (bytes): Next byte block.

        Returns:
            None.
        """
        ...

    def hexdigest(self) -> str:
        """Return the accumulated hexadecimal digest.

        Returns:
            str: Lowercase hexadecimal digest.
        """
        ...


class MediaKey(NamedTuple):
    """Identify one exact annotation media asset.

    Attributes:
        source_subset (str): LLaVA annotation subset.
        record_id (str): Original LLaVA record identifier.
        video_key (str): Annotation video key beginning with ``media/``.
    """

    source_subset: str
    record_id: str
    video_key: str


class LegacyManifest(NamedTuple):
    """Describe the authenticated legacy JSONL input.

    Attributes:
        producer_contract_sha256 (str): Legacy inventory-plan identity.
        source_index_sha256 (str): Legacy source-index identity.
        metadata_sha256 (str): Exact source JSONL digest.
        metadata_size_bytes (int): Exact source JSONL byte count.
        row_count (int): Expected metadata row count.
    """

    producer_contract_sha256: str
    source_index_sha256: str
    metadata_sha256: str
    metadata_size_bytes: int
    row_count: int


class CacheManifest(NamedTuple):
    """Describe one published shared Parquet artifact.

    Attributes:
        source_manifest_sha256 (str): Exact legacy manifest digest.
        source_metadata_sha256 (str): Exact legacy JSONL digest.
        source_producer_contract_sha256 (str): Legacy plan identity.
        source_index_sha256 (str): Legacy source-index identity.
        semantic_sha256 (str): Host-neutral digest of stable metadata content.
        parquet_sha256 (str): Exact Parquet digest.
        parquet_size_bytes (int): Exact Parquet byte count.
        row_count (int): Number of metadata rows.
    """

    source_manifest_sha256: str
    source_metadata_sha256: str
    source_producer_contract_sha256: str
    source_index_sha256: str
    semantic_sha256: str
    parquet_sha256: str
    parquet_size_bytes: int
    row_count: int


class VideoMetadataCache(NamedTuple):
    """Return a validated cache and its artifact identities.

    Attributes:
        directory (Path): Cache bundle directory.
        parquet_path (Path): Validated Parquet table.
        manifest_path (Path): Validated compact manifest.
        manifest_sha256 (str): Exact manifest digest.
        manifest (CacheManifest): Parsed cache contract.
        created (bool): Whether this call published the bundle.
    """

    directory: Path
    parquet_path: Path
    manifest_path: Path
    manifest_sha256: str
    manifest: CacheManifest
    created: bool


class MissingKeyReport(NamedTuple):
    """Summarize a read-only required-key lookup.

    Attributes:
        required_count (int): Input key count, including duplicates.
        unique_required_count (int): Distinct required key count.
        missing_keys (tuple[MediaKey, ...]): Sorted keys absent from the cache.
    """

    required_count: int
    unique_required_count: int
    missing_keys: tuple[MediaKey, ...]

    @property
    def complete(self) -> bool:
        """Return whether every required key exists.

        Returns:
            bool: ``True`` when ``missing_keys`` is empty.
        """
        return not self.missing_keys


class _AuthenticatedLegacy(NamedTuple):
    """Carry validated legacy paths and lineage internally.

    Attributes:
        metadata_path (Path): Authenticated JSONL path.
        manifest_sha256 (str): Exact legacy manifest digest.
        manifest (LegacyManifest): Parsed legacy contract.
    """

    metadata_path: Path
    manifest_sha256: str
    manifest: LegacyManifest


def default_legacy_directory() -> Path:
    """Return the completed M7.2.0 aggregate directory.

    Returns:
        Path: Legacy metadata bundle under ``STOVE_ARTIFACTS``.
    """
    return (
        artifacts_root()
        / "M7.2.0_dpo_roster"
        / "results"
        / "media_inventory"
        / "aggregate"
    )


def default_cache_directory() -> Path:
    """Return the shared LLaVA-Video-178K metadata-cache directory.

    Returns:
        Path: Shared cache path under ``STOVE_ARTIFACTS/_shared``.
    """
    return artifacts_root() / "_shared" / "llava_video_178k" / "video_metadata_v1"


def sha256_file(path: Path) -> str:
    """Hash a regular, non-symlink file in bounded memory.

    Args:
        path (Path): File to authenticate.

    Returns:
        str: Lowercase SHA-256 digest.

    Raises:
        MetadataCacheError: If ``path`` is not a regular file.
        OSError: If the file cannot be read.
    """
    if path.is_symlink() or not path.is_file():
        raise MetadataCacheError(f"artifact must be a regular file: {path}")
    with path.open("rb") as handle:
        digest: str = hashlib.file_digest(handle, "sha256").hexdigest()
    return digest


def _read_json_object(path: Path, context: str) -> JsonObject:
    """Read one JSON object from a regular file.

    Args:
        path (Path): JSON file.
        context (str): Human-readable diagnostic label.

    Returns:
        JsonObject: Decoded object with string keys.

    Raises:
        MetadataCacheError: If the file or JSON object is invalid.
        OSError: If the file cannot be read.
    """
    sha256_file(path)
    try:
        value: object = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise MetadataCacheError(f"{context} is not valid JSON") from error
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise MetadataCacheError(f"{context} must be a JSON object")
    payload: JsonObject = value
    return payload


def _required_string(payload: JsonObject, key: str, context: str) -> str:
    """Read one required nonempty string.

    Args:
        payload (JsonObject): Parsed JSON object.
        key (str): Required field name.
        context (str): Human-readable diagnostic label.

    Returns:
        str: Validated field value.

    Raises:
        MetadataCacheError: If the field is missing or invalid.
    """
    value: object = payload.get(key)
    if not isinstance(value, str) or not value:
        raise MetadataCacheError(f"{context}.{key} must be nonempty text")
    return value


def _required_positive_integer(payload: JsonObject, key: str, context: str) -> int:
    """Read one required positive integer.

    Args:
        payload (JsonObject): Parsed JSON object.
        key (str): Required field name.
        context (str): Human-readable diagnostic label.

    Returns:
        int: Validated field value.

    Raises:
        MetadataCacheError: If the field is missing or invalid.
    """
    value: object = payload.get(key)
    if type(value) is not int or int(value) <= 0:
        raise MetadataCacheError(f"{context}.{key} must be a positive integer")
    return int(value)


def _require_sha256(value: str, context: str) -> str:
    """Validate one lowercase SHA-256 value.

    Args:
        value (str): Candidate digest.
        context (str): Human-readable diagnostic label.

    Returns:
        str: The validated digest.

    Raises:
        MetadataCacheError: If the value is not a SHA-256 digest.
    """
    if SHA256_RE.fullmatch(value) is None:
        raise MetadataCacheError(f"{context} must be a lowercase SHA-256")
    return value


def _parse_legacy_manifest(payload: JsonObject) -> LegacyManifest:
    """Parse the fields needed from the legacy aggregate manifest.

    Args:
        payload (JsonObject): Decoded legacy manifest.

    Returns:
        LegacyManifest: Validated source lineage.

    Raises:
        MetadataCacheError: If schema, names, hashes, or counts are invalid.
    """
    context: str = "legacy manifest"
    if _required_string(payload, "schema_version", context) != (
        LEGACY_MANIFEST_SCHEMA_VERSION
    ):
        raise MetadataCacheError("unsupported legacy manifest schema")
    if _required_string(payload, "row_schema_version", context) != (
        LEGACY_ROW_SCHEMA_VERSION
    ):
        raise MetadataCacheError("unsupported legacy row schema")
    metadata_filename: str = _required_string(payload, "metadata_filename", context)
    if metadata_filename != LEGACY_METADATA_FILENAME:
        raise MetadataCacheError("legacy manifest names an unexpected metadata file")
    return LegacyManifest(
        producer_contract_sha256=_require_sha256(
            _required_string(payload, "producer_contract_sha256", context),
            "legacy producer contract",
        ),
        source_index_sha256=_require_sha256(
            _required_string(payload, "source_index_sha256", context),
            "legacy source index",
        ),
        metadata_sha256=_require_sha256(
            _required_string(payload, "metadata_sha256", context),
            "legacy metadata",
        ),
        metadata_size_bytes=_required_positive_integer(
            payload, "metadata_size_bytes", context
        ),
        row_count=_required_positive_integer(payload, "row_count", context),
    )


def _authenticate_legacy(
    directory: Path,
    *,
    expected_manifest_sha256: str | None,
) -> _AuthenticatedLegacy:
    """Authenticate the completed legacy JSONL bundle.

    Args:
        directory (Path): Legacy aggregate bundle.
        expected_manifest_sha256 (str | None): Optional externally pinned
            legacy-manifest digest.

    Returns:
        _AuthenticatedLegacy: Validated paths and source lineage.

    Raises:
        MetadataCacheError: If paths, hashes, sizes, or manifest fields differ.
        OSError: If an artifact cannot be read.
    """
    if directory.is_symlink() or not directory.is_dir():
        raise MetadataCacheError(f"legacy bundle must be a directory: {directory}")
    manifest_path: Path = directory / LEGACY_MANIFEST_FILENAME
    metadata_path: Path = directory / LEGACY_METADATA_FILENAME
    manifest_sha256: str = sha256_file(manifest_path)
    if expected_manifest_sha256 is not None:
        expected_digest: str = _require_sha256(
            expected_manifest_sha256, "expected legacy manifest"
        )
        if manifest_sha256 != expected_digest:
            raise MetadataCacheError("legacy manifest SHA-256 mismatch")
    payload: JsonObject = _read_json_object(manifest_path, "legacy manifest")
    manifest: LegacyManifest = _parse_legacy_manifest(payload)
    metadata_sha256: str = sha256_file(metadata_path)
    if metadata_sha256 != manifest.metadata_sha256:
        raise MetadataCacheError("legacy metadata SHA-256 mismatch")
    metadata_size_bytes: int = metadata_path.stat().st_size
    if metadata_size_bytes != manifest.metadata_size_bytes:
        raise MetadataCacheError("legacy metadata size mismatch")
    return _AuthenticatedLegacy(metadata_path, manifest_sha256, manifest)


def _sql_literal(value: str) -> str:
    """Quote a string as a DuckDB SQL literal.

    Args:
        value (str): Literal value.

    Returns:
        str: Single-quoted and escaped SQL literal.
    """
    return "'" + value.replace("'", "''") + "'"


def _create_legacy_views(
    connection: duckdb.DuckDBPyConnection, metadata_path: Path
) -> None:
    """Create readable source and normalized metadata views.

    Args:
        connection (duckdb.DuckDBPyConnection): Open in-memory database.
        metadata_path (Path): Authenticated legacy JSONL table.

    Returns:
        None.

    Raises:
        MetadataCacheError: If any row declares another schema version.
        duckdb.Error: If the JSONL schema cannot be read or cast.
    """
    path_literal: str = _sql_literal(str(metadata_path))
    connection.execute(f"""
        CREATE TEMP VIEW legacy_rows AS
        SELECT *
        FROM read_json_auto({path_literal}, format = 'newline_delimited')
        """)
    schema_count_row: tuple[object, ...] | None = connection.execute(
        """
        SELECT count_if(schema_version IS NULL OR schema_version != ?)
        FROM legacy_rows
        """,
        [LEGACY_ROW_SCHEMA_VERSION],
    ).fetchone()
    if schema_count_row is None:
        raise MetadataCacheError("legacy row-schema validation produced no result")
    invalid_schema_count: int = int(cast(int, schema_count_row[0]))
    if invalid_schema_count:
        raise MetadataCacheError(
            f"unsupported legacy row schema: {invalid_schema_count} row(s)"
        )
    connection.execute("""
        CREATE TEMP VIEW normalized_metadata AS
        SELECT
            CAST(source_subset AS VARCHAR) AS source_subset,
            CAST(record_id AS VARCHAR) AS record_id,
            CAST(video_key AS VARCHAR) AS video_key,
            CAST(physical_video_namespace AS VARCHAR) AS physical_video_namespace,
            CAST(physical_video_key AS VARCHAR) AS physical_video_key,
            CAST(locator_kind AS VARCHAR) AS locator_kind,
            CAST(file_path AS VARCHAR) AS file_path,
            CAST(file_sha256 AS VARCHAR) AS file_sha256,
            CAST(file_size_bytes AS BIGINT) AS file_size_bytes,
            CAST(archive_path AS VARCHAR) AS archive_path,
            CAST(archive_sha256 AS VARCHAR) AS archive_sha256,
            CAST(archive_size_bytes AS BIGINT) AS archive_size_bytes,
            CAST(archive_index_path AS VARCHAR) AS archive_index_path,
            CAST(archive_index_sha256 AS VARCHAR) AS archive_index_sha256,
            CAST(member_path AS VARCHAR) AS member_path,
            CAST(member_size_bytes AS BIGINT) AS member_size_bytes,
            CAST(member_sha256 AS VARCHAR) AS member_sha256,
            CAST(duration_seconds AS DOUBLE) AS duration_seconds,
            CAST(native_width AS BIGINT) AS native_width,
            CAST(native_height AS BIGINT) AS native_height
        FROM legacy_rows
        """)


def _create_cache_view(
    connection: duckdb.DuckDBPyConnection, parquet_path: Path
) -> None:
    """Create a named view over one cache Parquet file.

    Args:
        connection (duckdb.DuckDBPyConnection): Open in-memory database.
        parquet_path (Path): Parquet artifact to inspect.

    Returns:
        None.

    Raises:
        duckdb.Error: If the Parquet file cannot be read.
    """
    path_literal: str = _sql_literal(str(parquet_path))
    connection.execute(f"""
        CREATE TEMP VIEW cache_rows AS
        SELECT *
        FROM read_parquet({path_literal})
        """)


def _validate_relation(
    connection: duckdb.DuckDBPyConnection,
    relation_name: str,
    *,
    expected_row_count: int,
) -> None:
    """Validate keys, geometry, durations, and locator provenance.

    Args:
        connection (duckdb.DuckDBPyConnection): Open in-memory database.
        relation_name (str): Trusted internal view name.
        expected_row_count (int): Manifest-declared row count.

    Returns:
        None.

    Raises:
        MetadataCacheError: If the relation violates the cache contract.
    """
    if relation_name not in {"normalized_metadata", "cache_rows"}:
        raise MetadataCacheError("unexpected internal metadata relation")
    description: list[tuple[object, ...]] = connection.execute(
        f"DESCRIBE SELECT * FROM {relation_name}"
    ).fetchall()
    observed_columns: tuple[str, ...] = tuple(str(row[0]) for row in description)
    if observed_columns != CACHE_COLUMNS:
        raise MetadataCacheError(
            "metadata columns differ from the shared cache schema: "
            f"observed={observed_columns}"
        )

    # Keeping the checks in one named view makes the individual rules visible
    # without repeatedly scanning the input relation.
    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW metadata_validation AS
        SELECT
            count(*) AS row_count,
            count(*) - count(DISTINCT (source_subset, record_id, video_key))
                AS duplicate_key_count,
            count_if(
                source_subset IS NULL OR trim(source_subset) = ''
                OR record_id IS NULL OR trim(record_id) = ''
                OR video_key IS NULL OR NOT starts_with(video_key, 'media/')
                OR physical_video_namespace IS NULL
                OR trim(physical_video_namespace) = ''
                OR physical_video_key IS NULL OR trim(physical_video_key) = ''
            ) AS invalid_identity_count,
            count_if(
                duration_seconds IS NULL OR NOT isfinite(duration_seconds)
                OR duration_seconds <= 0
                OR native_width IS NULL OR native_width <= 0
                OR native_height IS NULL OR native_height <= 0
            ) AS invalid_media_value_count,
            count_if(
                locator_kind IS NULL
                OR locator_kind NOT IN ('file', 'tar_member')
                OR (
                    locator_kind = 'file'
                    AND (
                        file_path IS NULL OR trim(file_path) = ''
                        OR file_size_bytes IS NULL OR file_size_bytes <= 0
                        OR file_sha256 IS NULL
                        OR NOT regexp_full_match(file_sha256, '[0-9a-f]{{64}}')
                        OR archive_path IS NOT NULL
                        OR archive_sha256 IS NOT NULL
                        OR archive_size_bytes IS NOT NULL
                        OR archive_index_path IS NOT NULL
                        OR archive_index_sha256 IS NOT NULL
                        OR member_path IS NOT NULL
                        OR member_size_bytes IS NOT NULL
                        OR member_sha256 IS NOT NULL
                    )
                )
                OR (
                    locator_kind = 'tar_member'
                    AND (
                        file_path IS NOT NULL
                        OR file_sha256 IS NOT NULL
                        OR file_size_bytes IS NOT NULL
                        OR archive_path IS NULL OR trim(archive_path) = ''
                        OR archive_size_bytes IS NULL OR archive_size_bytes <= 0
                        OR archive_sha256 IS NULL
                        OR NOT regexp_full_match(archive_sha256, '[0-9a-f]{{64}}')
                        OR archive_index_path IS NULL
                        OR trim(archive_index_path) = ''
                        OR archive_index_sha256 IS NULL
                        OR NOT regexp_full_match(
                            archive_index_sha256, '[0-9a-f]{{64}}'
                        )
                        OR member_path IS NULL OR trim(member_path) = ''
                        OR member_size_bytes IS NULL OR member_size_bytes <= 0
                        OR member_sha256 IS NULL
                        OR NOT regexp_full_match(member_sha256, '[0-9a-f]{{64}}')
                    )
                )
            ) AS invalid_locator_count
        FROM {relation_name}
        """)
    raw_counts: tuple[object, ...] | None = connection.execute(
        "SELECT * FROM metadata_validation"
    ).fetchone()
    if raw_counts is None:
        raise MetadataCacheError("metadata validation produced no result")
    counts: tuple[int, ...] = tuple(int(cast(int, value)) for value in raw_counts)
    row_count: int = counts[0]
    if row_count != expected_row_count:
        raise MetadataCacheError(
            "metadata row count mismatch: "
            f"manifest={expected_row_count}, observed={row_count}"
        )
    labels: tuple[str, ...] = (
        "duplicate metadata key",
        "invalid metadata identity",
        "nonpositive media value",
        "invalid media locator",
    )
    for label, count in zip(labels, counts[1:], strict=True):
        if count:
            raise MetadataCacheError(f"{label}: {count} row(s)")


def _metadata_semantic_sha256(
    connection: duckdb.DuckDBPyConnection,
    relation_name: str,
) -> str:
    """Hash stable metadata content while excluding absolute runtime paths.

    The serialization deliberately matches M7.2.0: rows are sorted by their
    annotation key, encoded as compact JSON lists, and separated by newlines.
    Equivalent caches mounted below different absolute prefixes therefore have
    one semantic identity even though their Parquet bytes differ.

    Args:
        connection (duckdb.DuckDBPyConnection): Open metadata database.
        relation_name (str): Trusted normalized metadata view name.

    Returns:
        str: Host-neutral SHA-256 digest.

    Raises:
        MetadataCacheError: If ``relation_name`` is not an internal view.
        duckdb.Error: If the relation cannot be read.
    """
    if relation_name not in {"normalized_metadata", "cache_rows"}:
        raise MetadataCacheError("unexpected internal metadata relation")
    selected_columns: str = ", ".join(SEMANTIC_COLUMNS)
    cursor: duckdb.DuckDBPyConnection = connection.execute(f"""
        SELECT {selected_columns}
        FROM {relation_name}
        ORDER BY source_subset, record_id, video_key
        """)
    digest: _HashDigest = hashlib.sha256()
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


def _cache_manifest_dict(
    source: _AuthenticatedLegacy,
    *,
    semantic_sha256: str,
    parquet_sha256: str,
    parquet_size_bytes: int,
) -> JsonObject:
    """Build the path-independent cache manifest object.

    Args:
        source (_AuthenticatedLegacy): Validated legacy lineage.
        semantic_sha256 (str): Host-neutral metadata content digest.
        parquet_sha256 (str): Exact output Parquet digest.
        parquet_size_bytes (int): Exact output Parquet size.

    Returns:
        JsonObject: Compact cache manifest payload.
    """
    return {
        "schema_version": CACHE_MANIFEST_SCHEMA_VERSION,
        "producer_version": CACHE_PRODUCER_VERSION,
        "source_manifest_schema_version": LEGACY_MANIFEST_SCHEMA_VERSION,
        "source_row_schema_version": LEGACY_ROW_SCHEMA_VERSION,
        "source_manifest_sha256": source.manifest_sha256,
        "source_metadata_sha256": source.manifest.metadata_sha256,
        "source_producer_contract_sha256": (source.manifest.producer_contract_sha256),
        "source_index_sha256": source.manifest.source_index_sha256,
        "semantic_sha256": semantic_sha256,
        "parquet_filename": CACHE_PARQUET_FILENAME,
        "parquet_sha256": parquet_sha256,
        "parquet_size_bytes": parquet_size_bytes,
        "row_count": source.manifest.row_count,
    }


def _parse_cache_manifest(payload: JsonObject) -> CacheManifest:
    """Parse a cache manifest with an exact compact schema.

    Args:
        payload (JsonObject): Decoded cache manifest.

    Returns:
        CacheManifest: Validated cache contract.

    Raises:
        MetadataCacheError: If keys, versions, hashes, or counts are invalid.
    """
    expected_keys: set[str] = {
        "schema_version",
        "producer_version",
        "source_manifest_schema_version",
        "source_row_schema_version",
        "source_manifest_sha256",
        "source_metadata_sha256",
        "source_producer_contract_sha256",
        "source_index_sha256",
        "semantic_sha256",
        "parquet_filename",
        "parquet_sha256",
        "parquet_size_bytes",
        "row_count",
    }
    if set(payload) != expected_keys:
        raise MetadataCacheError("cache manifest schema mismatch")
    context: str = "cache manifest"
    expected_values: tuple[tuple[str, str], ...] = (
        ("schema_version", CACHE_MANIFEST_SCHEMA_VERSION),
        ("producer_version", CACHE_PRODUCER_VERSION),
        ("source_manifest_schema_version", LEGACY_MANIFEST_SCHEMA_VERSION),
        ("source_row_schema_version", LEGACY_ROW_SCHEMA_VERSION),
        ("parquet_filename", CACHE_PARQUET_FILENAME),
    )
    for key, expected in expected_values:
        if _required_string(payload, key, context) != expected:
            raise MetadataCacheError(f"cache manifest has unsupported {key}")
    return CacheManifest(
        source_manifest_sha256=_require_sha256(
            _required_string(payload, "source_manifest_sha256", context),
            "cache source manifest",
        ),
        source_metadata_sha256=_require_sha256(
            _required_string(payload, "source_metadata_sha256", context),
            "cache source metadata",
        ),
        source_producer_contract_sha256=_require_sha256(
            _required_string(payload, "source_producer_contract_sha256", context),
            "cache source producer contract",
        ),
        source_index_sha256=_require_sha256(
            _required_string(payload, "source_index_sha256", context),
            "cache source index",
        ),
        semantic_sha256=_require_sha256(
            _required_string(payload, "semantic_sha256", context),
            "cache metadata semantic identity",
        ),
        parquet_sha256=_require_sha256(
            _required_string(payload, "parquet_sha256", context),
            "cache parquet",
        ),
        parquet_size_bytes=_required_positive_integer(
            payload, "parquet_size_bytes", context
        ),
        row_count=_required_positive_integer(payload, "row_count", context),
    )


def load_video_metadata_cache(
    directory: Path | None = None,
    *,
    expected_manifest_sha256: str | None = None,
) -> VideoMetadataCache:
    """Load and fully validate an existing shared cache.

    Args:
        directory (Path | None): Cache directory, or the shared default.
        expected_manifest_sha256 (str | None): Optional externally pinned
            cache-manifest digest.

    Returns:
        VideoMetadataCache: Validated artifact bundle.

    Raises:
        MetadataCacheError: If the cache schema, bytes, or rows are invalid.
        OSError: If an artifact cannot be read.
    """
    cache_directory: Path = (directory or default_cache_directory()).resolve()
    if cache_directory.is_symlink() or not cache_directory.is_dir():
        raise MetadataCacheError(
            f"metadata cache must be a directory: {cache_directory}"
        )
    manifest_path: Path = cache_directory / CACHE_MANIFEST_FILENAME
    parquet_path: Path = cache_directory / CACHE_PARQUET_FILENAME
    manifest_sha256: str = sha256_file(manifest_path)
    if expected_manifest_sha256 is not None:
        expected_digest: str = _require_sha256(
            expected_manifest_sha256, "expected cache manifest"
        )
        if manifest_sha256 != expected_digest:
            raise MetadataCacheError("cache manifest SHA-256 mismatch")
    manifest_payload: JsonObject = _read_json_object(manifest_path, "cache manifest")
    manifest: CacheManifest = _parse_cache_manifest(manifest_payload)
    parquet_sha256: str = sha256_file(parquet_path)
    if parquet_sha256 != manifest.parquet_sha256:
        raise MetadataCacheError("cache Parquet SHA-256 mismatch")
    parquet_size_bytes: int = parquet_path.stat().st_size
    if parquet_size_bytes != manifest.parquet_size_bytes:
        raise MetadataCacheError("cache Parquet size mismatch")

    connection: duckdb.DuckDBPyConnection = duckdb.connect(":memory:")
    try:
        _create_cache_view(connection, parquet_path)
        _validate_relation(
            connection, "cache_rows", expected_row_count=manifest.row_count
        )
        observed_semantic_sha256: str = _metadata_semantic_sha256(
            connection, "cache_rows"
        )
        if observed_semantic_sha256 != manifest.semantic_sha256:
            raise MetadataCacheError("cache metadata semantic SHA-256 mismatch")
    except duckdb.Error as error:
        raise MetadataCacheError("cache Parquet cannot be validated") from error
    finally:
        connection.close()
    return VideoMetadataCache(
        cache_directory,
        parquet_path,
        manifest_path,
        manifest_sha256,
        manifest,
        False,
    )


def _require_matching_source(
    cache: VideoMetadataCache, source: _AuthenticatedLegacy
) -> None:
    """Ensure an existing cache came from the requested legacy bundle.

    Args:
        cache (VideoMetadataCache): Existing validated cache.
        source (_AuthenticatedLegacy): Requested authenticated input.

    Returns:
        None.

    Raises:
        MetadataCacheError: If any immutable source identity differs.
    """
    actual: tuple[str, str, str, str] = (
        cache.manifest.source_manifest_sha256,
        cache.manifest.source_metadata_sha256,
        cache.manifest.source_producer_contract_sha256,
        cache.manifest.source_index_sha256,
    )
    expected: tuple[str, str, str, str] = (
        source.manifest_sha256,
        source.manifest.metadata_sha256,
        source.manifest.producer_contract_sha256,
        source.manifest.source_index_sha256,
    )
    if actual != expected:
        raise MetadataCacheError(
            "existing cache belongs to different legacy metadata; refusing overwrite"
        )


def publish_video_metadata_cache(
    legacy_directory: Path | None = None,
    output_directory: Path | None = None,
    *,
    expected_legacy_manifest_sha256: str | None = None,
) -> VideoMetadataCache:
    """Convert authenticated legacy metadata into shared Parquet.

    Existing valid output with identical source lineage is returned unchanged.
    Existing partial, stale, or tampered output is never overwritten.

    Args:
        legacy_directory (Path | None): Legacy aggregate bundle, or its default.
        output_directory (Path | None): Shared cache destination, or its default.
        expected_legacy_manifest_sha256 (str | None): Optional externally pinned
            legacy-manifest digest.

    Returns:
        VideoMetadataCache: Validated cache with ``created`` set appropriately.

    Raises:
        MetadataCacheError: If source or existing output is invalid.
        OSError: If artifacts cannot be read, written, or published.
    """
    source_directory: Path = (legacy_directory or default_legacy_directory()).resolve()
    destination: Path = (output_directory or default_cache_directory()).resolve()
    source: _AuthenticatedLegacy = _authenticate_legacy(
        source_directory,
        expected_manifest_sha256=expected_legacy_manifest_sha256,
    )

    if destination.exists() or destination.is_symlink():
        existing: VideoMetadataCache = load_video_metadata_cache(destination)
        _require_matching_source(existing, source)
        return existing

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging_directory: Path = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.staging.", dir=destination.parent)
    )
    try:
        parquet_path: Path = staging_directory / CACHE_PARQUET_FILENAME
        connection: duckdb.DuckDBPyConnection = duckdb.connect(":memory:")
        semantic_sha256: str
        try:
            _create_legacy_views(connection, source.metadata_path)
            _validate_relation(
                connection,
                "normalized_metadata",
                expected_row_count=source.manifest.row_count,
            )
            semantic_sha256 = _metadata_semantic_sha256(
                connection, "normalized_metadata"
            )
            output_literal: str = _sql_literal(str(parquet_path))
            connection.execute(f"""
                COPY (
                    SELECT *
                    FROM normalized_metadata
                    ORDER BY source_subset, record_id, video_key
                )
                TO {output_literal}
                (FORMAT PARQUET, COMPRESSION ZSTD)
                """)
        except duckdb.Error as error:
            raise MetadataCacheError("legacy metadata cannot be converted") from error
        finally:
            connection.close()

        parquet_sha256: str = sha256_file(parquet_path)
        parquet_size_bytes: int = parquet_path.stat().st_size
        manifest_payload: JsonObject = _cache_manifest_dict(
            source,
            semantic_sha256=semantic_sha256,
            parquet_sha256=parquet_sha256,
            parquet_size_bytes=parquet_size_bytes,
        )
        manifest_path: Path = staging_directory / CACHE_MANIFEST_FILENAME
        manifest_text: str = json.dumps(
            manifest_payload, sort_keys=True, separators=(",", ":")
        )
        manifest_path.write_text(manifest_text + "\n", encoding="utf-8")

        # Validate the staged artifact before its one atomic directory rename.
        staged_cache: VideoMetadataCache = load_video_metadata_cache(staging_directory)
        _require_matching_source(staged_cache, source)
        os.rename(staging_directory, destination)
    finally:
        if staging_directory.exists():
            shutil.rmtree(staging_directory)

    published: VideoMetadataCache = load_video_metadata_cache(destination)
    _require_matching_source(published, source)
    return VideoMetadataCache(
        published.directory,
        published.parquet_path,
        published.manifest_path,
        published.manifest_sha256,
        published.manifest,
        True,
    )


def diagnose_missing_keys(
    required_keys: Sequence[MediaKey],
    directory: Path | None = None,
) -> MissingKeyReport:
    """Report required source keys absent from a validated cache.

    The diagnostic reads the published Parquet file only.  It never traverses
    a dataset directory, opens an archive, or probes media.

    Args:
        required_keys (Sequence[MediaKey]): Keys required by a downstream job.
        directory (Path | None): Cache directory, or the shared default.

    Returns:
        MissingKeyReport: Input counts and sorted missing keys.

    Raises:
        MetadataCacheError: If a key or the cache is invalid.
        OSError: If the cache cannot be read.
    """
    keys: tuple[MediaKey, ...] = tuple(required_keys)
    for key in keys:
        if (
            not key.source_subset
            or not key.record_id
            or not key.video_key.startswith("media/")
        ):
            raise MetadataCacheError(f"invalid required media key: {key}")
    cache: VideoMetadataCache = load_video_metadata_cache(directory)
    if not keys:
        return MissingKeyReport(0, 0, ())

    connection: duckdb.DuckDBPyConnection = duckdb.connect(":memory:")
    try:
        _create_cache_view(connection, cache.parquet_path)
        connection.execute("""
            CREATE TEMP TABLE required_keys (
                source_subset VARCHAR NOT NULL,
                record_id VARCHAR NOT NULL,
                video_key VARCHAR NOT NULL
            )
            """)
        connection.executemany("INSERT INTO required_keys VALUES (?, ?, ?)", list(keys))
        connection.execute("""
            CREATE TEMP VIEW unique_required_keys AS
            SELECT DISTINCT source_subset, record_id, video_key
            FROM required_keys
            """)
        connection.execute("""
            CREATE TEMP VIEW missing_required_keys AS
            SELECT required.source_subset, required.record_id, required.video_key
            FROM unique_required_keys AS required
            WHERE NOT EXISTS (
                SELECT 1
                FROM cache_rows AS cached
                WHERE cached.source_subset = required.source_subset
                  AND cached.record_id = required.record_id
                  AND cached.video_key = required.video_key
            )
            """)
        unique_count_row: tuple[object, ...] | None = connection.execute(
            "SELECT count(*) FROM unique_required_keys"
        ).fetchone()
        if unique_count_row is None:
            raise MetadataCacheError("missing-key diagnostic produced no count")
        unique_count: int = int(cast(int, unique_count_row[0]))
        raw_missing: list[tuple[object, ...]] = connection.execute("""
            SELECT source_subset, record_id, video_key
            FROM missing_required_keys
            ORDER BY source_subset, record_id, video_key
            """).fetchall()
        missing: tuple[MediaKey, ...] = tuple(
            MediaKey(str(row[0]), str(row[1]), str(row[2])) for row in raw_missing
        )
    finally:
        connection.close()
    return MissingKeyReport(len(keys), unique_count, missing)


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser.

    Returns:
        argparse.ArgumentParser: Publisher command-line parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-directory", type=Path)
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--expected-legacy-manifest-sha256")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Publish or verify the shared metadata cache.

    Args:
        argv (Sequence[str] | None): Optional command-line arguments.

    Returns:
        int: Zero after a valid cache is available.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logger: logging.Logger = logging.getLogger("llava_video_178k.video_metadata")
    cache: VideoMetadataCache = publish_video_metadata_cache(
        args.legacy_directory,
        args.output_directory,
        expected_legacy_manifest_sha256=(args.expected_legacy_manifest_sha256),
    )
    logger.info(
        "metadata cache %s path=%s rows=%d manifest_sha256=%s",
        "published" if cache.created else "verified",
        cache.directory,
        cache.manifest.row_count,
        cache.manifest_sha256,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
