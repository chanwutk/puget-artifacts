# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Assemble and validate the benchmark-disjoint M7.2.0 source population.

Raw-file parsing and authentication live in :mod:`m720.source.inputs`. This module
keeps the experiment-facing operation concise: validate the registered joins,
materialize the auditable joined and eligible views, and summarize their exact
provenance and cardinalities.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import pyarrow as pa

from m720.source.exclusion import (
    benchmark_exclusion_diagnostics,
    BENCHMARK_ZERO_MATCH_OVERRIDES,
    BenchmarkExclusionDiagnostic,
    create_exclusion_diagnostic_views,
)
from m720.source.identity import InputIdentity
from m720.source.inputs import (
    HLVID_ASSUMPTION,
    register_input_views,
    RegisteredInputs,
    scalar_int,
    SourcePaths,
)


@dataclass(frozen=True)
class SourceSummary:
    """Provenance and diagnostic counts for registered source views.

    Attributes:
        annotations (tuple[InputIdentity, ...]): Annotation file identities.
        routes (tuple[InputIdentity, ...]): Muse route file identities.
        exclusion (InputIdentity): M3.4 artifact identity.
        metadata (InputIdentity): Media metadata identity.
        metadata_semantic_sha256 (str): Host-neutral metadata content digest.
        metadata_manifest (InputIdentity | None): Optional cache manifest.
        source_contexts (int): Parsed first-turn MCQA contexts.
        route_contexts (int): Canonical first-turn routes.
        failed_routes (int): Routes whose Muse call failed.
        excluded_contexts (int): Benchmark-overlapping contexts.
        eligible_contexts (int): Published population before splitting.
        eligible_videos (int): Distinct physical-video groups.
        benchmark_exclusion_diagnostics (tuple[BenchmarkExclusionDiagnostic, ...]):
            Per-namespace candidate, match, and excluded-context accounting.
        benchmark_zero_match_overrides (tuple[tuple[str, int, int, str], ...]):
            Reviewed namespace, source-count, candidate-count, and reason tuples
            exempted from the shared-namespace fail-closed rule.
        duckdb_version (str): DuckDB version governing SQL semantics.
        pyarrow_version (str): PyArrow version governing table serialization.
        assumptions (tuple[str, ...]): Explicit unverifiable assumptions.
    """

    annotations: tuple[InputIdentity, ...]
    routes: tuple[InputIdentity, ...]
    exclusion: InputIdentity
    metadata: InputIdentity
    metadata_semantic_sha256: str
    metadata_manifest: InputIdentity | None
    source_contexts: int
    route_contexts: int
    failed_routes: int
    excluded_contexts: int
    eligible_contexts: int
    eligible_videos: int
    benchmark_exclusion_diagnostics: tuple[BenchmarkExclusionDiagnostic, ...]
    benchmark_zero_match_overrides: tuple[tuple[str, int, int, str], ...]
    duckdb_version: str
    pyarrow_version: str
    assumptions: tuple[str, ...]


def _require_zero(
    connection: duckdb.DuckDBPyConnection, sql: str, message: str
) -> None:
    """Require a validation query to return zero violations.

    Args:
        connection (duckdb.DuckDBPyConnection): Active database connection.
        sql (str): Trusted count query.
        message (str): Failure explanation.

    Returns:
        None.

    Raises:
        ValueError: If the query reports one or more violations.
    """
    violations: int = scalar_int(connection, sql)
    if violations:
        raise ValueError(f"{message}: {violations}")


def _validate_source_views(connection: duckdb.DuckDBPyConnection) -> None:
    """Enforce the source, route, and metadata join invariants.

    Args:
        connection (duckdb.DuckDBPyConnection): Populated connection.

    Returns:
        None.

    Raises:
        ValueError: If any cardinality, identity, or value invariant fails.
    """
    _require_zero(
        connection,
        "SELECT count(*) - count(DISTINCT sample_id) FROM annotations",
        "duplicate annotation sample IDs",
    )
    _require_zero(
        connection,
        "SELECT count(*) - count(DISTINCT sample_id) FROM routes",
        "duplicate canonical Muse sample IDs",
    )
    _require_zero(
        connection,
        """
        SELECT count(*) FROM annotations a
        FULL OUTER JOIN routes r USING (sample_id)
        WHERE a.sample_id IS NULL OR r.sample_id IS NULL
        """,
        "annotation and Muse IDs do not join exactly",
    )
    _require_zero(
        connection,
        """
        SELECT count(*) FROM routes
        WHERE muse_status IS NULL
           OR muse_status NOT IN ('succeeded', 'failed')
           OR route_question IS NULL
           OR muse_question_sha256 IS NULL
           OR sha256(route_question) != muse_question_sha256
           OR (muse_status = 'succeeded'
               AND (muse_category IS NULL OR muse_subtype IS NULL))
           OR (muse_status = 'failed' AND muse_error IS NULL)
           OR NOT json_valid(muse_evidence_json)
           OR NOT json_valid(muse_timestamp_anchors_json)
        """,
        "invalid Muse route rows",
    )
    _require_zero(
        connection,
        """
        SELECT count(*) FROM annotations a
        JOIN routes r USING (sample_id)
        WHERE a.video_key != r.video_key OR a.route_question != r.route_question
        """,
        "annotation and Muse content disagree",
    )
    _require_zero(
        connection,
        """
        SELECT count(*) FROM (
            SELECT source_subset, record_id, video_key
            FROM metadata
            GROUP BY ALL HAVING count(*) != 1
        )
        """,
        "duplicate metadata keys",
    )
    _require_zero(
        connection,
        """
        SELECT count(*) FROM metadata
        WHERE duration_seconds IS NULL OR NOT isfinite(duration_seconds)
           OR duration_seconds <= 0
           OR native_width IS NULL OR native_width <= 0
           OR native_height IS NULL OR native_height <= 0
           OR locator_kind IS NULL
           OR locator_kind NOT IN ('file', 'tar_member')
        """,
        "invalid media metadata rows",
    )
    _require_zero(
        connection,
        """
        SELECT count(*) FROM annotations a
        LEFT JOIN metadata m USING (source_subset, record_id, video_key)
        WHERE m.record_id IS NULL
        """,
        "annotation contexts missing metadata",
    )
    _require_zero(
        connection,
        """
        SELECT count(*) FROM annotations a
        JOIN metadata m USING (source_subset, record_id, video_key)
        WHERE a.physical_video_namespace != m.physical_video_namespace
           OR a.physical_video_key != m.physical_video_key
        """,
        "annotation and metadata physical identities disagree",
    )


def _create_joined_views(connection: duckdb.DuckDBPyConnection) -> None:
    """Create readable joined and benchmark-disjoint context views.

    Args:
        connection (duckdb.DuckDBPyConnection): Validated connection.

    Returns:
        None.
    """
    connection.execute("""
        CREATE OR REPLACE TEMP VIEW joined_contexts AS
        SELECT a.*,
               r.muse_source, r.muse_source_sample_id,
               r.muse_question_sha256, r.muse_status,
               r.muse_category, r.muse_subtype,
               r.muse_evidence_json, r.muse_timestamp_anchors_json,
               r.muse_error,
               m.locator_kind, m.file_path, m.file_sha256, m.file_size_bytes,
               m.archive_path, m.archive_sha256, m.archive_size_bytes,
               m.archive_index_path, m.archive_index_sha256,
               m.member_path, m.member_size_bytes, m.member_sha256,
               m.duration_seconds, m.native_width, m.native_height,
               e.namespace IS NOT NULL AS benchmark_excluded
        FROM annotations a
        JOIN routes r USING (sample_id)
        JOIN metadata m
          ON a.source_subset = m.source_subset
         AND a.record_id = m.record_id
         AND a.video_key = m.video_key
        LEFT JOIN benchmark_exclusions e
          ON a.physical_video_namespace = e.namespace
         AND a.physical_video_key = e.key
        """)
    connection.execute("""
        CREATE OR REPLACE TEMP TABLE eligible_contexts AS
        SELECT * EXCLUDE (benchmark_excluded),
               CASE
                   WHEN duration_seconds < 30 THEN 'lt_30s'
                   WHEN duration_seconds < 60 THEN '30_to_lt_60s'
                   WHEN duration_seconds < 120 THEN '60_to_lt_120s'
                   WHEN duration_seconds < 180 THEN '120_to_lt_180s'
                   ELSE 'ge_180s'
               END AS duration_bucket,
               CASE
                   WHEN native_width * native_height <= 640 * 480
                       THEN 'le_480p_area'
                   WHEN native_width * native_height <= 1280 * 720
                       THEN '480p_to_720p_area'
                   WHEN native_width * native_height <= 1920 * 1080
                       THEN '720p_to_1080p_area'
                   WHEN native_width * native_height <= 2560 * 1440
                       THEN '1080p_to_1440p_area'
                   ELSE 'gt_1440p_area'
               END AS resolution_bucket
        FROM joined_contexts
        WHERE NOT benchmark_excluded
        """)
    create_exclusion_diagnostic_views(connection)


def _summarize_source(
    connection: duckdb.DuckDBPyConnection,
    registered: RegisteredInputs,
) -> SourceSummary:
    """Summarize registered input identities and validated relation counts.

    Args:
        connection (duckdb.DuckDBPyConnection): Validated source connection.
        registered (RegisteredInputs): Raw-input identities and declarations.

    Returns:
        SourceSummary: Immutable provenance and cardinality summary.

    Raises:
        AssertionError: If validated partitions no longer reconcile.
    """
    source_contexts: int = scalar_int(connection, "SELECT count(*) FROM annotations")
    route_contexts: int = scalar_int(connection, "SELECT count(*) FROM routes")
    failed_routes: int = scalar_int(
        connection, "SELECT count(*) FROM routes WHERE muse_status = 'failed'"
    )
    excluded_contexts: int = scalar_int(
        connection,
        "SELECT count(*) FROM joined_contexts WHERE benchmark_excluded",
    )
    eligible_contexts: int = scalar_int(
        connection, "SELECT count(*) FROM eligible_contexts"
    )
    eligible_videos: int = scalar_int(
        connection,
        """
        SELECT count(*) FROM (
            SELECT DISTINCT physical_video_namespace, physical_video_key
            FROM eligible_contexts
        )
        """,
    )
    if source_contexts != route_contexts:
        raise AssertionError("validated route cardinality changed unexpectedly")
    if source_contexts != excluded_contexts + eligible_contexts:
        raise AssertionError("eligible and excluded counts do not reconcile")
    benchmark_diagnostics: tuple[BenchmarkExclusionDiagnostic, ...] = (
        benchmark_exclusion_diagnostics(connection, BENCHMARK_ZERO_MATCH_OVERRIDES)
    )
    diagnostic_excluded_contexts: int = sum(
        diagnostic.excluded_contexts for diagnostic in benchmark_diagnostics
    )
    if excluded_contexts != diagnostic_excluded_contexts:
        raise AssertionError("namespace exclusion diagnostics do not reconcile")
    assumptions: tuple[str, ...] = (
        (HLVID_ASSUMPTION,) if "hlvid" in registered.opaque_benchmarks else ()
    )
    return SourceSummary(
        annotations=registered.annotations,
        routes=registered.routes,
        exclusion=registered.exclusion,
        metadata=registered.metadata,
        metadata_semantic_sha256=registered.metadata_semantic_sha256,
        metadata_manifest=registered.metadata_manifest,
        source_contexts=source_contexts,
        route_contexts=route_contexts,
        failed_routes=failed_routes,
        excluded_contexts=excluded_contexts,
        eligible_contexts=eligible_contexts,
        eligible_videos=eligible_videos,
        benchmark_exclusion_diagnostics=benchmark_diagnostics,
        benchmark_zero_match_overrides=BENCHMARK_ZERO_MATCH_OVERRIDES,
        duckdb_version=str(duckdb.__version__),
        pyarrow_version=str(pa.__version__),
        assumptions=assumptions,
    )


def register_source_views(
    connection: duckdb.DuckDBPyConnection,
    paths: SourcePaths,
    *,
    assume_hlvid_no_overlap: bool,
    expected_first_turn_routes_sha256: str | None = None,
    expected_legacy_routes_sha256: str | None = None,
    expected_metadata_manifest_sha256: str | None = None,
) -> SourceSummary:
    """Register and validate all M7.2.0 input relations.

    Args:
        connection (duckdb.DuckDBPyConnection): Empty or reusable connection.
        paths (SourcePaths): Immutable input paths.
        assume_hlvid_no_overlap (bool): Explicit acceptance of opaque HLVid IDs.
        expected_first_turn_routes_sha256 (str | None): Optional launch pin.
        expected_legacy_routes_sha256 (str | None): Optional launch pin.
        expected_metadata_manifest_sha256 (str | None): Optional launch pin.

    Returns:
        SourceSummary: Input identities and observed source counts.

    Raises:
        ValueError: If an input or join violates the roster contract.
        FileNotFoundError: If a required input is absent.
    """
    registered: RegisteredInputs = register_input_views(
        connection,
        paths,
        assume_hlvid_no_overlap=assume_hlvid_no_overlap,
        expected_first_turn_routes_sha256=expected_first_turn_routes_sha256,
        expected_legacy_routes_sha256=expected_legacy_routes_sha256,
        expected_metadata_manifest_sha256=expected_metadata_manifest_sha256,
    )
    _validate_source_views(connection)
    _create_joined_views(connection)
    return _summarize_source(connection, registered)


__all__: list[str] = [
    "BenchmarkExclusionDiagnostic",
    "SourceSummary",
    "register_source_views",
]
