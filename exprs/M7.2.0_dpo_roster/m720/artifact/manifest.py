# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build and authenticate the compact M7.2.0 roster manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast, TYPE_CHECKING

import duckdb

if TYPE_CHECKING:
    from m720.source import SourceSummary
    from m720.split import SplitPolicy, SplitResult

ROSTER_FILENAME: str = "roster.parquet"
MANIFEST_FILENAME: str = "manifest.json"
BUNDLE_SCHEMA_VERSION: str = "m720-roster-bundle-v2"
ROSTER_SCHEMA_VERSION: str = "m720-roster-parquet-v2"

JsonObject = dict[str, object]


def canonical_json(value: object) -> str:
    """Serialize JSON deterministically and compactly.

    Args:
        value (object): JSON-compatible value.

    Returns:
        str: Canonical JSON text.
    """
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def sha256_json(value: object) -> str:
    """Hash a canonical JSON value.

    Args:
        value (object): JSON-compatible value.

    Returns:
        str: Lowercase SHA-256.
    """
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _engine_versions(summary: SourceSummary) -> JsonObject:
    """Return the data-engine versions that affect roster construction.

    Args:
        summary (SourceSummary): Registered source provenance.

    Returns:
        JsonObject: DuckDB and PyArrow versions.
    """
    return {
        "duckdb": summary.duckdb_version,
        "pyarrow": summary.pyarrow_version,
    }


def source_contract(summary: SourceSummary) -> JsonObject:
    """Build the host-neutral source portion of the manifest.

    Args:
        summary (SourceSummary): Registered source provenance.

    Returns:
        JsonObject: Stable semantic source contract.
    """
    return {
        "annotations": [item.to_dict() for item in summary.annotations],
        "routes": [item.to_dict() for item in summary.routes],
        "benchmark_exclusion": summary.exclusion.to_dict(),
        "metadata": {
            "logical_name": summary.metadata.logical_name,
            "semantic_sha256": summary.metadata_semantic_sha256,
            "row_count": summary.metadata.row_count,
        },
        "engine": _engine_versions(summary),
        "benchmark_exclusion_policy": {
            "shared_namespace_zero_match": "fail_unless_explicitly_allowed",
            "overrides": [
                {
                    "namespace": namespace,
                    "expected_source_identities": expected_source,
                    "expected_candidate_identities": expected_candidates,
                    "reason": reason,
                }
                for namespace, expected_source, expected_candidates, reason in (
                    summary.benchmark_zero_match_overrides
                )
            ],
        },
        "assumptions": list(summary.assumptions),
    }


def source_provenance(summary: SourceSummary) -> JsonObject:
    """Return exact byte provenance, including path-dependent metadata bytes.

    Args:
        summary (SourceSummary): Registered source provenance.

    Returns:
        JsonObject: Exact input identities kept outside the semantic hash.
    """
    metadata_manifest: JsonObject | None = (
        None
        if summary.metadata_manifest is None
        else summary.metadata_manifest.to_dict()
    )
    return {
        "annotations": [item.to_dict() for item in summary.annotations],
        "routes": [item.to_dict() for item in summary.routes],
        "benchmark_exclusion": summary.exclusion.to_dict(),
        "metadata": summary.metadata.to_dict(),
        "metadata_semantic_sha256": summary.metadata_semantic_sha256,
        "metadata_manifest": metadata_manifest,
        "engine": _engine_versions(summary),
    }


def source_counts(summary: SourceSummary) -> JsonObject:
    """Return observed source diagnostics.

    Args:
        summary (SourceSummary): Registered source summary.

    Returns:
        JsonObject: Count diagnostics.
    """
    return {
        "annotation_files": len(summary.annotations),
        "source_contexts": summary.source_contexts,
        "route_contexts": summary.route_contexts,
        "failed_routes": summary.failed_routes,
        "excluded_contexts": summary.excluded_contexts,
        "eligible_contexts": summary.eligible_contexts,
        "eligible_videos": summary.eligible_videos,
        "benchmark_exclusion_by_namespace": [
            diagnostic.to_dict()
            for diagnostic in summary.benchmark_exclusion_diagnostics
        ],
    }


def view_diagnostics(
    connection: duckdb.DuckDBPyConnection, policy: SplitPolicy
) -> list[JsonObject]:
    """Compute context/video counts and target residuals for public views.

    Args:
        connection (duckdb.DuckDBPyConnection): Selected split connection.
        policy (SplitPolicy): Target policy.

    Returns:
        list[JsonObject]: Ordered per-view diagnostics.
    """
    target_by_view: dict[str, int | None] = {
        "val_s": policy.targets.validation_s,
        "val_all": policy.targets.validation_all,
        "train_s": policy.targets.train_s,
        "train_m": policy.targets.train_m,
        "train_l": None,
    }
    rows: list[tuple[object, ...]] = connection.execute("""
        SELECT selected.public_view, count(*) AS contexts,
               count(DISTINCT (
                   roster_rows.physical_video_namespace,
                   roster_rows.physical_video_key
               )) AS videos
        FROM public_rows selected
        JOIN roster roster_rows USING (sample_id)
        GROUP BY selected.public_view
        ORDER BY selected.public_view
        """).fetchall()
    observed: dict[str, tuple[int, int]] = {
        str(row[0]): (int(cast(int, row[1])), int(cast(int, row[2]))) for row in rows
    }
    diagnostics: list[JsonObject] = []
    for view_name in ("val_s", "val_all", "train_s", "train_m", "train_l"):
        contexts: int
        videos: int
        contexts, videos = observed.get(view_name, (0, 0))
        target: int | None = target_by_view[view_name]
        diagnostics.append(
            {
                "view": view_name,
                "contexts": contexts,
                "videos": videos,
                "target": target,
                "target_residual": None if target is None else contexts - target,
            }
        )
    return diagnostics


def balance_maxima(result: SplitResult) -> list[JsonObject]:
    """Reduce detailed residuals to one value per public view and axis.

    Args:
        result (SplitResult): Fixed-split diagnostics.

    Returns:
        list[JsonObject]: Compact maximum deviations.
    """
    maxima: dict[tuple[str, str], float] = {}
    for residual in result.residuals:
        key: tuple[str, str] = (residual.public_view, residual.axis)
        maxima[key] = max(maxima.get(key, 0.0), residual.abs_deviation)
    return [
        {"view": view, "axis": axis, "max_abs_deviation": maximum}
        for (view, axis), maximum in sorted(maxima.items())
    ]


def load_manifest(path: Path) -> JsonObject:
    """Load a manifest JSON object.

    Args:
        path (Path): Manifest path.

    Returns:
        JsonObject: Parsed object.

    Raises:
        ValueError: If the file does not contain an object.
    """
    value: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError("roster manifest must be a JSON object")
    return value


__all__: list[str] = [
    "BUNDLE_SCHEMA_VERSION",
    "MANIFEST_FILENAME",
    "ROSTER_FILENAME",
    "ROSTER_SCHEMA_VERSION",
    "JsonObject",
    "balance_maxima",
    "canonical_json",
    "load_manifest",
    "sha256_json",
    "source_contract",
    "source_counts",
    "source_provenance",
    "view_diagnostics",
]
