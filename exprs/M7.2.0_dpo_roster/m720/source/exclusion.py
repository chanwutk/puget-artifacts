# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Audit benchmark-exclusion joins and enforce reviewed zero-match policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import duckdb

# Reviewed exceptions to the fail-closed shared-namespace zero-match rule.
BENCHMARK_ZERO_MATCH_OVERRIDES: tuple[tuple[str, int, int, str], ...] = (
    (
        "perception_test",
        1_955,
        792,
        "The M3.4-normalized LLaVA Perception Test training subset and MVBench "
        "Perception Test benchmark set have compatible integer keys but a "
        "verified empty intersection.",
    ),
)


@dataclass(frozen=True)
class BenchmarkExclusionDiagnostic:
    """One namespace's benchmark-exclusion join accounting.

    Attributes:
        namespace (str): M3.4 normalized physical-video namespace.
        source_contexts (int): Annotation contexts in the namespace.
        source_identities (int): Distinct source videos in the namespace.
        benchmark_namespace_declared (bool): Whether M3.4 declares it.
        candidate_identities (int): Distinct benchmark video IDs considered.
        matched_identities (int): Distinct source videos excluded by exact ID.
        excluded_contexts (int): Contexts removed through those matches.
        status (str): Auditable disposition of the namespace join.
        note (str | None): Recorded reason for an explicit exception.
    """

    namespace: str
    source_contexts: int
    source_identities: int
    benchmark_namespace_declared: bool
    candidate_identities: int
    matched_identities: int
    excluded_contexts: int
    status: str
    note: str | None

    def to_dict(self) -> dict[str, object]:
        """Return the durable manifest representation.

        Returns:
            dict[str, object]: JSON-compatible diagnostic fields.
        """
        return {
            "namespace": self.namespace,
            "source_contexts": self.source_contexts,
            "source_identities": self.source_identities,
            "benchmark_namespace_declared": self.benchmark_namespace_declared,
            "candidate_identities": self.candidate_identities,
            "matched_identities": self.matched_identities,
            "excluded_contexts": self.excluded_contexts,
            "status": self.status,
            "note": self.note,
        }


def create_exclusion_diagnostic_views(
    connection: duckdb.DuckDBPyConnection,
) -> None:
    """Create small, named relations that audit the exclusion join.

    Args:
        connection (duckdb.DuckDBPyConnection): Connection with source views.

    Returns:
        None.
    """
    connection.execute("""
        CREATE OR REPLACE TEMP VIEW source_namespace_counts AS
        SELECT physical_video_namespace AS namespace,
               count(*) AS source_contexts,
               count(DISTINCT physical_video_key) AS source_identities
        FROM annotations
        GROUP BY physical_video_namespace
        """)
    connection.execute("""
        CREATE OR REPLACE TEMP VIEW benchmark_namespace_counts AS
        SELECT declared.namespace,
               count(candidate.key) AS candidate_identities
        FROM benchmark_namespaces declared
        LEFT JOIN benchmark_exclusions candidate USING (namespace)
        GROUP BY declared.namespace
        """)
    connection.execute("""
        CREATE OR REPLACE TEMP VIEW matched_namespace_counts AS
        SELECT physical_video_namespace AS namespace,
               count(DISTINCT physical_video_key)
                   FILTER (WHERE benchmark_excluded) AS matched_identities,
               count(*) FILTER (WHERE benchmark_excluded) AS excluded_contexts
        FROM joined_contexts
        GROUP BY physical_video_namespace
        """)
    connection.execute("""
        CREATE OR REPLACE TEMP VIEW benchmark_exclusion_diagnostics AS
        SELECT coalesce(source.namespace, benchmark.namespace) AS namespace,
               coalesce(source.source_contexts, 0) AS source_contexts,
               coalesce(source.source_identities, 0) AS source_identities,
               benchmark.namespace IS NOT NULL AS benchmark_namespace_declared,
               coalesce(benchmark.candidate_identities, 0) AS candidate_identities,
               coalesce(matched.matched_identities, 0) AS matched_identities,
               coalesce(matched.excluded_contexts, 0) AS excluded_contexts
        FROM source_namespace_counts source
        FULL OUTER JOIN benchmark_namespace_counts benchmark USING (namespace)
        LEFT JOIN matched_namespace_counts matched
          ON coalesce(source.namespace, benchmark.namespace) = matched.namespace
        """)


def benchmark_exclusion_diagnostics(
    connection: duckdb.DuckDBPyConnection,
    zero_match_overrides: tuple[tuple[str, int, int, str], ...],
) -> tuple[BenchmarkExclusionDiagnostic, ...]:
    """Classify namespace joins and reject unexplained zero-match joins.

    Args:
        connection (duckdb.DuckDBPyConnection): Connection with diagnostic views.
        zero_match_overrides (tuple[tuple[str, int, int, str], ...]): Reviewed
            namespace, source-count, candidate-count, and reason tuples.

    Returns:
        tuple[BenchmarkExclusionDiagnostic, ...]: Ordered namespace diagnostics.

    Raises:
        ValueError: If a shared namespace matches nothing without a reviewed,
            count-pinned exception.
    """
    rows: list[tuple[object, ...]] = connection.execute("""
        SELECT namespace, source_contexts, source_identities,
               benchmark_namespace_declared, candidate_identities,
               matched_identities, excluded_contexts
        FROM benchmark_exclusion_diagnostics
        ORDER BY namespace
        """).fetchall()
    override_by_namespace: dict[str, tuple[int, int, str]] = {
        namespace: (expected_source, expected_candidates, reason)
        for namespace, expected_source, expected_candidates, reason in (
            zero_match_overrides
        )
    }
    diagnostics: list[BenchmarkExclusionDiagnostic] = []
    for row in rows:
        namespace: str = str(row[0])
        source_contexts: int = int(cast(int, row[1]))
        source_identities: int = int(cast(int, row[2]))
        benchmark_namespace_declared: bool = bool(row[3])
        candidate_identities: int = int(cast(int, row[4]))
        matched_identities: int = int(cast(int, row[5]))
        excluded_contexts: int = int(cast(int, row[6]))
        shared_namespace: bool = source_identities > 0 and benchmark_namespace_declared
        note: str | None = None
        if shared_namespace and matched_identities == 0:
            override: tuple[int, int, str] | None = override_by_namespace.get(namespace)
            if override is None:
                raise ValueError(
                    f"shared benchmark namespace {namespace!r} has zero matching "
                    f"identities (source_identities={source_identities}, "
                    f"candidate_identities={candidate_identities}); a reviewed "
                    "explicit override is required"
                )
            expected_source: int
            expected_candidates: int
            expected_source, expected_candidates, note = override
            if (
                source_identities != expected_source
                or candidate_identities != expected_candidates
            ):
                raise ValueError(
                    f"shared benchmark namespace {namespace!r} has zero matching "
                    "identities but does not satisfy its reviewed override: "
                    f"observed source/candidate identities={source_identities}/"
                    f"{candidate_identities}, expected={expected_source}/"
                    f"{expected_candidates}"
                )
            status: str = "explicit_zero_match"
        elif shared_namespace:
            status = "matched"
        elif source_identities > 0:
            status = "source_only"
        else:
            status = "benchmark_only"
        diagnostics.append(
            BenchmarkExclusionDiagnostic(
                namespace=namespace,
                source_contexts=source_contexts,
                source_identities=source_identities,
                benchmark_namespace_declared=benchmark_namespace_declared,
                candidate_identities=candidate_identities,
                matched_identities=matched_identities,
                excluded_contexts=excluded_contexts,
                status=status,
                note=note,
            )
        )
    return tuple(diagnostics)


__all__: list[str] = [
    "BENCHMARK_ZERO_MATCH_OVERRIDES",
    "BenchmarkExclusionDiagnostic",
    "benchmark_exclusion_diagnostics",
    "create_exclusion_diagnostic_views",
]
