# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Project exact M6.3 all-as-is membership into an authenticated M7.2 roster."""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import duckdb
import pyarrow as pa

# Reuse both roster authenticators; canonical IDs already connect these stages.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
for experiment in ("M6.3.2_relevance_roster", "M7.2.0_dpo_roster"):
    sys.path.insert(0, str(REPO_ROOT / "exprs" / experiment))

from m632.artifact import load_roster  # noqa: E402
from m720.artifact import load_roster_bundle, RosterBundle  # noqa: E402
from m720.artifact.manifest import (  # noqa: E402
    BUNDLE_SCHEMA_VERSION,
    canonical_json,
    ROSTER_SCHEMA_VERSION,
    sha256_json,
)
from m720.artifact.validation import (  # noqa: E402
    assignment_sha256,
    schema_contract,
    validate_standalone_roster,
)
from m720.source.identity import sha256_file  # noqa: E402


def project_roster(
    m63_dir: Path,
    m63_sha256: str,
    m720_dir: Path,
    m720_sha256: str,
    destination: Path,
) -> RosterBundle:
    """Publish the same questions and preserve their existing split assignments.

    Args:
        m63_dir (Path): M6.3 training roster bundle.
        m63_sha256 (str): Trusted M6.3 manifest digest.
        m720_dir (Path): Original M7.2 source roster.
        m720_sha256 (str): Trusted original roster manifest digest.
        destination (Path): Separate output bundle directory.

    Returns:
        RosterBundle: Authenticated M7.2-compatible membership projection.

    Raises:
        ValueError: Inputs, identities, membership, or existing output differ.
    """
    manifest: dict[str, object]
    table: pa.Table
    manifest, table = load_roster(m63_dir, expected_manifest_sha256=m63_sha256)
    source: RosterBundle = load_roster_bundle(
        m720_dir, expected_manifest_sha256=m720_sha256
    )
    provenance: dict[str, object] = {
        "m63_manifest": str((m63_dir / "manifest.json").resolve()),
        "m63_manifest_sha256": m63_sha256,
        "m720_manifest": str(source.manifest_path),
        "m720_manifest_sha256": m720_sha256,
        "view": "all_as_is",
    }
    if destination.exists():
        existing: RosterBundle = load_roster_bundle(destination)
        if existing.manifest.get("input_provenance") != provenance:
            raise ValueError("existing projected roster has different inputs")
        return existing
    with duckdb.connect() as connection:
        connection.register("m63", table)
        connection.from_parquet(str(source.roster_path)).create_view("original")
        row: tuple[object, ...] | None = connection.execute("""
            SELECT count(*), count(DISTINCT context_id),
                   count(*) FILTER (WHERE all_as_is IS NOT TRUE
                       OR m720_membership_band NOT LIKE 'train_%')
            FROM m63
        """).fetchone()
        if row != (table.num_rows, table.num_rows, 0) or not table.num_rows:
            raise ValueError("M6.3 input must be unique all-as-is training rows")
        row = connection.execute("""
            SELECT count(*), count(*) FILTER (WHERE
                a.question IS DISTINCT FROM b.question
                OR a.choice_labels IS DISTINCT FROM b.choice_labels
                OR a.choice_texts IS DISTINCT FROM b.choice_texts
                OR a.gold_label IS DISTINCT FROM b.gold
                OR a.physical_video_namespace IS DISTINCT FROM b.physical_video_namespace
                OR a.physical_video_key IS DISTINCT FROM b.physical_video_key
                OR a.m720_membership_band IS DISTINCT FROM b.membership_band
                OR a.media_sha256 IS DISTINCT FROM coalesce(b.file_sha256, b.member_sha256))
            FROM m63 a JOIN original b ON a.context_id = b.sample_id
        """).fetchone()
        if row != (table.num_rows, 0):
            raise ValueError("M6.3 membership or exact question/media identity differs")
        connection.execute("""
            CREATE TEMP VIEW roster AS SELECT b.* FROM original b
            JOIN m63 a ON a.context_id = b.sample_id
        """)
        validate_standalone_roster(connection, table.num_rows)
        semantic: dict[str, object] = {
            "bundle_schema_version": BUNDLE_SCHEMA_VERSION,
            "roster_schema_version": ROSTER_SCHEMA_VERSION,
            "inputs": provenance,
            "policy": {"version": "m63-all-as-is-projection-v1",
                       "membership_bands": "preserve_original"},
            "schema": schema_contract(connection, "roster"),
            "assignments_sha256": assignment_sha256(connection),
        }
        destination.parent.mkdir(parents=True, exist_ok=True)
        stage: Path = destination.with_name(
            f".{destination.name}.incomplete.{uuid.uuid4().hex}"
        )
        stage.mkdir()
        parquet: Path = stage / "roster.parquet"
        connection.sql("SELECT * FROM roster ORDER BY sample_id").write_parquet(
            str(parquet), compression="zstd"
        )
        output: dict[str, object] = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "roster_schema_version": ROSTER_SCHEMA_VERSION,
            "semantic_contract": semantic,
            "semantic_sha256": sha256_json(semantic),
            "input_provenance": provenance,
            "diagnostic_marginals": manifest["diagnostic_marginals"],
            "output": {"filename": "roster.parquet", "row_count": table.num_rows,
                       "size_bytes": parquet.stat().st_size,
                       "sha256": sha256_file(parquet), "ordering": "sample_id ascending"},
        }
        (stage / "manifest.json").write_text(canonical_json(output) + "\n")
        validated: RosterBundle = load_roster_bundle(stage)
        os.replace(stage, destination)
        # Publication preserves the bytes authenticated in the staging directory.
        return RosterBundle(
            destination.resolve(), destination.resolve() / "roster.parquet",
            destination.resolve() / "manifest.json", validated.manifest,
            validated.manifest_sha256,
        )
