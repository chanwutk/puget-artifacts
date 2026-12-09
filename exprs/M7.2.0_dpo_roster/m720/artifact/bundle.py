# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Validate and atomically publish the compact M7.2.0 roster bundle."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

import duckdb

from m720.artifact.manifest import (
    balance_maxima,
    BUNDLE_SCHEMA_VERSION,
    canonical_json,
    JsonObject,
    load_manifest,
    MANIFEST_FILENAME,
    ROSTER_FILENAME,
    ROSTER_SCHEMA_VERSION,
    sha256_json,
    source_contract,
    source_counts,
    source_provenance,
    view_diagnostics,
)
from m720.artifact.validation import (
    assignment_sha256,
    schema_contract,
    validate_roster_relation,
    validate_standalone_roster,
)
from m720.source import SourceSummary
from m720.source.identity import sha256_file
from m720.split import SplitPolicy, SplitResult


@dataclass(frozen=True)
class RosterBundle:
    """Authenticated published roster bundle.

    Attributes:
        path (Path): Bundle directory.
        roster_path (Path): Parquet table.
        manifest_path (Path): Compact JSON manifest.
        manifest (JsonObject): Parsed manifest.
        manifest_sha256 (str): Exact manifest byte digest.
    """

    path: Path
    roster_path: Path
    manifest_path: Path
    manifest: JsonObject
    manifest_sha256: str


def _write_bytes(path: Path, data: bytes) -> None:
    """Write and fsync one new file.

    Args:
        path (Path): New destination.
        data (bytes): Exact bytes.

    Returns:
        None.
    """
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _fsync_file(path: Path) -> None:
    """Fsync bytes written by an external producer such as DuckDB.

    Args:
        path (Path): Existing regular file whose bytes must be durable.

    Returns:
        None.
    """
    descriptor: int = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_directory(path: Path) -> None:
    """Fsync a directory after an atomic publication step.

    Args:
        path (Path): Existing directory.

    Returns:
        None.
    """
    descriptor: int = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_roster(
    connection: duckdb.DuckDBPyConnection,
    *,
    destination: Path,
    source: SourceSummary,
    policy: SplitPolicy,
    split: SplitResult,
    staging_token: str,
) -> RosterBundle:
    """Validate, write, and atomically publish a roster bundle.

    Args:
        connection (duckdb.DuckDBPyConnection): Connection with selected views.
        destination (Path): Final bundle directory.
        source (SourceSummary): Source identities and counts.
        policy (SplitPolicy): Frozen split policy.
        split (SplitResult): Fixed-split diagnostics.
        staging_token (str): Unique restart-safe staging suffix.

    Returns:
        RosterBundle: Authenticated published bundle.

    Raises:
        ValueError: If invariants fail or an existing bundle differs.
        FileExistsError: If a staging directory already exists.
    """
    validate_roster_relation(connection, source.eligible_contexts)
    assignments_sha256: str = assignment_sha256(connection)
    schema: list[JsonObject] = schema_contract(connection, "roster")
    semantic_contract: JsonObject = {
        "bundle_schema_version": BUNDLE_SCHEMA_VERSION,
        "roster_schema_version": ROSTER_SCHEMA_VERSION,
        "inputs": source_contract(source),
        "policy": policy.to_dict(),
        "assignments_sha256": assignments_sha256,
        "schema": schema,
    }
    semantic_sha256: str = sha256_json(semantic_contract)
    if destination.exists():
        existing: RosterBundle = load_roster_bundle(destination)
        existing_semantic: object = existing.manifest.get("semantic_sha256")
        if existing_semantic != semantic_sha256:
            raise ValueError(
                "existing roster bundle has a different semantic identity: "
                f"{existing_semantic} != {semantic_sha256}"
            )
        expected_provenance: JsonObject = source_provenance(source)
        if existing.manifest.get("input_provenance") != expected_provenance:
            raise ValueError(
                "existing roster bundle has different exact input provenance"
            )
        return existing

    destination.parent.mkdir(parents=True, exist_ok=True)
    stage: Path = destination.with_name(
        f".{destination.name}.incomplete.{staging_token}"
    )
    stage.mkdir(parents=False, exist_ok=False)
    roster_path: Path = stage / ROSTER_FILENAME
    roster_sql_path: str = str(roster_path).replace("'", "''")
    connection.execute(f"""
        COPY (SELECT * FROM roster ORDER BY sample_id)
        TO '{roster_sql_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
    # DuckDB closes the Parquet writer before returning, but that alone does not
    # make its bytes durable across a node failure. Flush the externally written
    # file before hashing it and publishing the containing directory.
    _fsync_file(roster_path)
    roster_sha256: str = sha256_file(roster_path)
    roster_size_bytes: int = roster_path.stat().st_size
    diagnostics: list[JsonObject] = view_diagnostics(connection, policy)
    manifest: JsonObject = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "roster_schema_version": ROSTER_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "semantic_contract": semantic_contract,
        "semantic_sha256": semantic_sha256,
        "input_provenance": source_provenance(source),
        "source_counts": source_counts(source),
        "balance_diagnostic": split.diagnostic.to_dict(),
        "balance_maxima": balance_maxima(split),
        "views": diagnostics,
        "output": {
            "filename": ROSTER_FILENAME,
            "row_count": source.eligible_contexts,
            "size_bytes": roster_size_bytes,
            "sha256": roster_sha256,
            "ordering": "sample_id ascending",
        },
    }
    manifest_path: Path = stage / MANIFEST_FILENAME
    _write_bytes(manifest_path, (canonical_json(manifest) + "\n").encode("utf-8"))
    _fsync_directory(stage)
    # Authenticate the complete staged bundle before exposing its directory.
    validated_stage: RosterBundle = load_roster_bundle(stage)
    os.replace(stage, destination)
    _fsync_directory(destination.parent)
    # The rename preserves the exact files just validated. Rebase their paths
    # instead of scanning and counting the complete Parquet relation a second
    # time after publication.
    published_path: Path = destination.resolve()
    return RosterBundle(
        path=published_path,
        roster_path=published_path / ROSTER_FILENAME,
        manifest_path=published_path / MANIFEST_FILENAME,
        manifest=validated_stage.manifest,
        manifest_sha256=validated_stage.manifest_sha256,
    )


def load_roster_bundle(
    path: Path, *, expected_manifest_sha256: str | None = None
) -> RosterBundle:
    """Authenticate an existing v2 roster bundle.

    Args:
        path (Path): Bundle directory.
        expected_manifest_sha256 (str | None): Optional externally pinned
            digest of the compact manifest.

    Returns:
        RosterBundle: Validated paths, manifest, and manifest digest.

    Raises:
        ValueError: If the schema, hashes, counts, or hard invariants differ.
        FileNotFoundError: If either bundle file is absent.
    """
    bundle_path: Path = path.resolve()
    roster_path: Path = bundle_path / ROSTER_FILENAME
    manifest_path: Path = bundle_path / MANIFEST_FILENAME
    if not roster_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"incomplete roster bundle: {bundle_path}")
    manifest_sha256: str = sha256_file(manifest_path)
    if (
        expected_manifest_sha256 is not None
        and manifest_sha256 != expected_manifest_sha256
    ):
        raise ValueError("roster manifest SHA-256 mismatch")
    manifest: JsonObject = load_manifest(manifest_path)
    if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise ValueError("unsupported roster bundle schema")
    semantic_contract_value: object = manifest.get("semantic_contract")
    if not isinstance(semantic_contract_value, dict):
        raise ValueError("roster semantic contract must be an object")
    if manifest.get("semantic_sha256") != sha256_json(semantic_contract_value):
        raise ValueError("roster semantic contract hash mismatch")
    output_value: object = manifest.get("output")
    if not isinstance(output_value, dict):
        raise ValueError("roster output manifest must be an object")
    output: JsonObject = cast(JsonObject, output_value)
    if output.get("filename") != ROSTER_FILENAME:
        raise ValueError("roster filename contract mismatch")
    size_value: object = output.get("size_bytes")
    row_count_value: object = output.get("row_count")
    if type(size_value) is not int or type(row_count_value) is not int:
        raise ValueError("roster output sizes must be integers")
    if int(size_value) != roster_path.stat().st_size:
        raise ValueError("roster byte size mismatch")
    if output.get("sha256") != sha256_file(roster_path):
        raise ValueError("roster SHA-256 mismatch")
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    try:
        roster_sql_path: str = str(roster_path).replace("'", "''")
        connection.execute(
            f"CREATE TEMP VIEW roster AS SELECT * FROM read_parquet('{roster_sql_path}')"
        )
        validate_standalone_roster(connection, int(row_count_value))
        schema: list[JsonObject] = schema_contract(connection, "roster")
        semantic_contract: JsonObject = cast(JsonObject, semantic_contract_value)
        if semantic_contract.get("schema") != schema:
            raise ValueError("roster Parquet schema mismatch")
        expected_assignments: object = semantic_contract.get("assignments_sha256")
        if expected_assignments != assignment_sha256(connection):
            raise ValueError("roster assignment hash mismatch")
    finally:
        connection.close()
    return RosterBundle(
        path=bundle_path,
        roster_path=roster_path,
        manifest_path=manifest_path,
        manifest=manifest,
        manifest_sha256=manifest_sha256,
    )


__all__: list[str] = [
    "BUNDLE_SCHEMA_VERSION",
    "MANIFEST_FILENAME",
    "ROSTER_FILENAME",
    "ROSTER_SCHEMA_VERSION",
    "RosterBundle",
    "canonical_json",
    "load_roster_bundle",
    "publish_roster",
    "sha256_file",
    "sha256_json",
]
