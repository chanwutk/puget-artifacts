# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Digest-bound posthoc audits for an immutable M4.0 corpus.

The canonical corpus is already an input to M4.1, so missing reporting must be
added beside it rather than by rewriting its manifest.  This module verifies
the original file inventory, derives all tables with DuckDB, regenerates a
small explicitly covered overlay set from source masks, and publishes a
separate atomically completed sidecar.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast, NamedTuple, TypeAlias
from uuid import uuid4

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from .mask_identity import mask_source_identity
from .overlays import write_selected_overlays
from .publish import file_sha256, verify_manifest
from .records import (
    CanonicalImage,
    NegativeKind,
    PromptFamily,
    PromptRecord,
    Split,
    ViewRecord,
)
from .templates import TEMPLATE_SET_VERSION

# Version of the digest-neutral reporting artifact.
POSTHOC_SCHEMA_VERSION: str = "m4.0-posthoc-audit-v2"

# Version of the separately published human decision.
SIGNOFF_SCHEMA_VERSION: str = "m4.0-posthoc-signoff-v2"

# Version and filename of the selected-overlay native-mask identity snapshot.
MASK_SOURCE_SNAPSHOT_SCHEMA_VERSION: str = "m4.0-mask-source-snapshot-v1"
MASK_SOURCE_SNAPSHOT_PATH: str = "mask_source_snapshot.json"

# Exact disclosure required because the already-published v1 corpus cannot be
# retroactively bound to native BDD100K/Cityscapes mask bytes.
LEGACY_MASK_DIGEST_DISCLOSURE: str = (
    "legacy_m4.0_corpus_has_no_historical_native_mask_byte_digests"
)
CURRENT_MASK_BINDING_DISCLOSURE: str = (
    "current_native_mask_bytes_and_reference_semantics_are_snapshot_bound"
)
TOKEN_LABEL_BINDING_DISCLOSURE: str = (
    "every_selected_overlay_exactly_reproduces_stored_token_labels"
)
RGB_BINDING_DISCLOSURE: str = (
    "every_selected_decoded_rgb_sha256_equals_its_corpus_physical_id"
)

# Required visual cases.  One selected sample may satisfy several cases.
REQUIRED_OVERLAY_CASES: tuple[str, ...] = (
    "source_coco",
    "source_lvis",
    "source_bdd100k",
    "source_cityscapes",
    "patch32_global",
    "patch32_tile",
    "naflex_smallest",
    "naflex_native_mid",
    "naflex_near_cap",
    "target_positive",
    "target_negative",
    "target_two_category",
)

# Corpus v4 replaces the two historical Patch32 view kinds with two complete
# aligned tile canvases; every other visual-audit requirement is unchanged.
V4_REQUIRED_OVERLAY_CASES: tuple[str, ...] = (
    "source_coco",
    "source_lvis",
    "source_bdd100k",
    "source_cityscapes",
    "patch32_ceil_tile",
    "patch32_floor_crop_tile",
    "naflex_smallest",
    "naflex_native_mid",
    "naflex_near_cap",
    "target_positive",
    "target_negative",
    "target_two_category",
)

OverlayCase: TypeAlias = tuple[str, str, tuple[object, ...], str]


def _patch_overlay_policy(
    view_kinds: set[str],
) -> tuple[tuple[str, ...], tuple[OverlayCase, ...]]:
    """Choose schema-appropriate Patch32 overlay cases.

    A valid v4 corpus always has a ceil branch, while its floor branch is
    optional under the original-square/aligned skip and exact-dedup rules.

    Args:
        view_kinds (set[str]): Distinct published Patch32 view kinds.

    Returns:
        tuple[tuple[str, ...], tuple[OverlayCase, ...]]: Required coverage tags
            and their deterministic selection queries.

    Raises:
        ValueError: V4 and historical view kinds are mixed or a v4 floor branch
            appears without its mandatory ceil branch.
    """
    v4_kinds: frozenset[str] = frozenset(
        {"patch32_ceil_tile", "patch32_floor_crop_tile"}
    )
    historical_kinds: frozenset[str] = frozenset({"patch32_global", "patch32_tile"})
    if view_kinds & v4_kinds:
        if "patch32_ceil_tile" not in view_kinds:
            raise ValueError("corpus v4 lacks its mandatory Patch32 ceil branch")
        if view_kinds & historical_kinds:
            raise ValueError("corpus mixes historical and v4 Patch32 view kinds")
        selected_kinds: tuple[str, ...] = (
            ("patch32_ceil_tile", "patch32_floor_crop_tile")
            if "patch32_floor_crop_tile" in view_kinds
            else ("patch32_ceil_tile",)
        )
        required_cases: tuple[str, ...] = tuple(
            case
            for case in V4_REQUIRED_OVERLAY_CASES
            if case != "patch32_floor_crop_tile"
            or "patch32_floor_crop_tile" in view_kinds
        )
    else:
        selected_kinds = ("patch32_global", "patch32_tile")
        required_cases = REQUIRED_OVERLAY_CASES
    patch_cases: tuple[OverlayCase, ...] = tuple(
        (
            kind,
            "v.view_kind = ? AND p.target_present",
            (kind,),
            "v.sample_id",
        )
        for kind in selected_kinds
    )
    return required_cases, patch_cases


class AuditTables(NamedTuple):
    """Tables derived without reading source pixels.

    Attributes:
        view_composition (pa.Table): Joint source/view counts.
        crop_all_negative (pa.Table): Patch32 tile all-negative rates.
        naflex_geometry (pa.Table): Exact NaFlex geometry distribution.
        ignore_disagreement (pa.Table): Alternative-denominator disagreement.
        high_resolution_diversity (pa.Table): Per-image prompt diversity.
    """

    view_composition: pa.Table
    crop_all_negative: pa.Table
    naflex_geometry: pa.Table
    ignore_disagreement: pa.Table
    high_resolution_diversity: pa.Table


class OverlaySelection(NamedTuple):
    """Exact records and coverage tags selected for rendering.

    Attributes:
        prompts (tuple[PromptRecord, ...]): Unique referenced prompts.
        views (tuple[ViewRecord, ...]): Unique selected views.
        tags_by_sample (dict[str, tuple[str, ...]]): Required cases per sample.
        source_names_by_sample (dict[str, tuple[str, ...]]): Native sources per
            selected sample.
        required_cases (tuple[str, ...]): Schema-specific visual cases.
    """

    prompts: tuple[PromptRecord, ...]
    views: tuple[ViewRecord, ...]
    tags_by_sample: dict[str, tuple[str, ...]]
    source_names_by_sample: dict[str, tuple[str, ...]]
    required_cases: tuple[str, ...]


# Exact schema for the joint final-view composition.
VIEW_COMPOSITION_SCHEMA: pa.Schema = pa.schema(
    [
        ("split", pa.string()),
        ("source_aggregate", pa.string()),
        ("provenance_stratum", pa.string()),
        ("route", pa.string()),
        ("view_kind", pa.string()),
        ("row_count", pa.int64()),
        ("effective_count", pa.int64()),
    ]
)

# Exact schema for crop-only all-negative rates.
CROP_ALL_NEGATIVE_SCHEMA: pa.Schema = pa.schema(
    [
        ("split", pa.string()),
        ("source_aggregate", pa.string()),
        ("provenance_stratum", pa.string()),
        ("target_present", pa.bool_()),
        ("row_count", pa.int64()),
        ("all_negative_count", pa.int64()),
        ("all_negative_fraction", pa.float64()),
        ("effective_count", pa.int64()),
        ("effective_all_negative_count", pa.int64()),
        ("effective_all_negative_fraction", pa.float64()),
    ]
)

# Exact dimensions preserve a lossless NaFlex aspect/patch distribution.
NAFLEX_GEOMETRY_SCHEMA: pa.Schema = pa.schema(
    [
        ("split", pa.string()),
        ("source_aggregate", pa.string()),
        ("provenance_stratum", pa.string()),
        ("resolution_bucket", pa.string()),
        ("source_height", pa.int32()),
        ("source_width", pa.int32()),
        ("grid_height", pa.int32()),
        ("grid_width", pa.int32()),
        ("patch_count", pa.int32()),
        ("source_aspect_ratio", pa.float64()),
        ("final_aspect_ratio", pa.float64()),
        ("row_count", pa.int64()),
        ("effective_count", pa.int64()),
    ]
)

# Exact schema for unique and repeat-weighted ignore-denominator diagnostics.
IGNORE_DISAGREEMENT_SCHEMA: pa.Schema = pa.schema(
    [
        ("split", pa.string()),
        ("source_aggregate", pa.string()),
        ("provenance_stratum", pa.string()),
        ("route", pa.string()),
        ("view_kind", pa.string()),
        ("view_count", pa.int64()),
        ("affected_view_count", pa.int64()),
        ("token_count", pa.int64()),
        ("changed_token_count", pa.int64()),
        ("token_disagreement_fraction", pa.float64()),
        ("effective_token_count", pa.int64()),
        ("effective_changed_token_count", pa.int64()),
        ("effective_token_disagreement_fraction", pa.float64()),
    ]
)

# Per-image rows expose whether high-resolution growth was semantic or wording-only.
HIGH_RESOLUTION_DIVERSITY_SCHEMA: pa.Schema = pa.schema(
    [
        ("split", pa.string()),
        ("provenance_stratum", pa.string()),
        ("physical_id", pa.string()),
        ("prompt_count", pa.int64()),
        ("unique_target_set_count", pa.int64()),
        ("unique_semantic_signature_count", pa.int64()),
        ("unique_prompt_text_count", pa.int64()),
        ("unique_family_count", pa.int64()),
        ("unique_template_count", pa.int64()),
        ("duplicate_base_example_count", pa.int64()),
    ]
)

# Overlay metadata binds each PNG to exact immutable corpus rows.
OVERLAY_MANIFEST_SCHEMA: pa.Schema = pa.schema(
    [
        ("sample_id", pa.string()),
        ("base_example_id", pa.string()),
        ("physical_id", pa.string()),
        ("split", pa.string()),
        ("provenance_stratum", pa.string()),
        ("route", pa.string()),
        ("view_kind", pa.string()),
        ("target_present", pa.bool_()),
        ("prompt_text", pa.string()),
        ("target_category_ids", pa.list_(pa.string())),
        ("target_width", pa.int32()),
        ("source_names", pa.list_(pa.string())),
        ("resolution_bucket", pa.string()),
        ("patch_count", pa.int32()),
        ("coverage_tags", pa.list_(pa.string())),
        ("path", pa.string()),
        ("sha256", pa.string()),
    ]
)

# Exact fixed files and table schemas required by every completed v2 sidecar.
AUDIT_TABLE_SCHEMAS: dict[str, pa.Schema] = {
    "view_composition.parquet": VIEW_COMPOSITION_SCHEMA,
    "crop_all_negative.parquet": CROP_ALL_NEGATIVE_SCHEMA,
    "naflex_geometry.parquet": NAFLEX_GEOMETRY_SCHEMA,
    "ignore_disagreement.parquet": IGNORE_DISAGREEMENT_SCHEMA,
    "high_resolution_diversity.parquet": HIGH_RESOLUTION_DIVERSITY_SCHEMA,
    "overlay_manifest.parquet": OVERLAY_MANIFEST_SCHEMA,
}
REQUIRED_SIDECAR_FILES: frozenset[str] = frozenset(
    (*AUDIT_TABLE_SCHEMAS, "portable_inventory.json", MASK_SOURCE_SNAPSHOT_PATH)
)


def _compact_json(value: object) -> str:
    """Serialize machine-only JSON deterministically on one line.

    Args:
        value (object): JSON-compatible value.

    Returns:
        str: Compact sorted JSON text.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _write_json_atomic(path: Path, value: object) -> None:
    """Write compact JSON through a sibling rename.

    Args:
        path (Path): Final JSON path.
        value (object): JSON-compatible value.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(f"{_compact_json(value)}\n", encoding="utf-8")
    os.replace(temporary, path)


def _write_json_atomic_no_clobber(path: Path, value: object) -> None:
    """Atomically publish compact JSON only when the destination is absent.

    A hard link provides an atomic no-replace operation on the same filesystem:
    every reader sees complete bytes, and concurrent writers cannot overwrite a
    previously published human decision.

    Args:
        path (Path): Fresh final JSON path.
        value (object): JSON-compatible value.

    Returns:
        None.

    Raises:
        FileExistsError: Another writer already published ``path``.
        OSError: The temporary write or hard-link publication fails.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid4().hex}")
    try:
        temporary.write_text(f"{_compact_json(value)}\n", encoding="utf-8")
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_table_atomic(table: pa.Table, path: Path) -> None:
    """Write one compressed Parquet table atomically.

    Args:
        table (pa.Table): Typed table.
        path (Path): Final output path.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    pq.write_table(
        table,
        temporary,
        compression="zstd",
        use_dictionary=True,
        write_statistics=True,
    )
    os.replace(temporary, path)


def _is_within(path: Path, parent: Path) -> bool:
    """Return whether a path is equal to or below a parent.

    Args:
        path (Path): Candidate path.
        parent (Path): Prohibited parent.

    Returns:
        bool: Whether ``path`` lies within ``parent``.
    """
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _manifest_files(
    corpus_dir: Path,
    manifest: Mapping[str, object],
    prefix: str,
) -> tuple[Path, ...]:
    """Resolve safe manifest-listed files under one logical prefix.

    Args:
        corpus_dir (Path): Canonical corpus root.
        manifest (Mapping[str, object]): Verified corpus manifest.
        prefix (str): Relative table prefix such as ``prompts/``.

    Returns:
        tuple[Path, ...]: Stable listed files.

    Raises:
        ValueError: The inventory is malformed, unsafe, or has no matches.
    """
    raw_files: object = manifest.get("files")
    if not isinstance(raw_files, list):
        raise ValueError("M4.0 manifest files inventory is malformed")
    selected: list[Path] = []
    for raw_entry in raw_files:
        if not isinstance(raw_entry, dict):
            raise ValueError("M4.0 manifest file entry is malformed")
        raw_path: object = raw_entry.get("path")
        if not isinstance(raw_path, str):
            raise ValueError("M4.0 manifest file path is malformed")
        relative: Path = Path(raw_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe M4.0 manifest path: {raw_path}")
        if raw_path.startswith(prefix) and relative.suffix == ".parquet":
            selected.append(corpus_dir / relative)
    if not selected:
        raise ValueError(f"M4.0 manifest contains no files under {prefix}")
    return tuple(sorted(selected))


def _open_corpus_relations(
    corpus_dir: Path,
    manifest: Mapping[str, object],
) -> duckdb.DuckDBPyConnection:
    """Open in-memory DuckDB views over manifest-authenticated shards.

    Args:
        corpus_dir (Path): Canonical corpus root.
        manifest (Mapping[str, object]): Verified corpus manifest.

    Returns:
        duckdb.DuckDBPyConnection: Connection owning ``prompts`` and ``views``.
    """
    prompt_paths: tuple[Path, ...] = _manifest_files(corpus_dir, manifest, "prompts/")
    view_paths: tuple[Path, ...] = _manifest_files(corpus_dir, manifest, "views/")
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    connection.read_parquet(
        [str(path) for path in prompt_paths], union_by_name=True
    ).create_view("prompts")
    connection.read_parquet(
        [str(path) for path in view_paths], union_by_name=True
    ).create_view("views")
    return connection


def _typed_query(
    connection: duckdb.DuckDBPyConnection,
    query: str,
    schema: pa.Schema,
) -> pa.Table:
    """Execute a deterministic query and enforce its public Arrow schema.

    Args:
        connection (duckdb.DuckDBPyConnection): Audit database.
        query (str): SQL query.
        schema (pa.Schema): Required output schema.

    Returns:
        pa.Table: Materialized typed result.
    """
    table: pa.Table = connection.sql(query).to_arrow_table()
    return table.cast(schema)


def build_audit_tables(connection: duckdb.DuckDBPyConnection) -> AuditTables:
    """Derive every missing distribution audit from immutable Parquet.

    Args:
        connection (duckdb.DuckDBPyConnection): Connection with ``prompts`` and
            ``views`` relations.

    Returns:
        AuditTables: Five exact, queryable audit tables.
    """
    view_composition: pa.Table = _typed_query(
        connection,
        """
        SELECT v.split, p.source_aggregate, p.provenance_stratum,
               v.route, v.view_kind,
               count(*)::BIGINT AS row_count,
               sum(v.repeat_count)::BIGINT AS effective_count
        FROM views AS v
        JOIN prompts AS p USING (base_example_id)
        GROUP BY ALL
        ORDER BY ALL
        """,
        VIEW_COMPOSITION_SCHEMA,
    )
    crop_all_negative: pa.Table = _typed_query(
        connection,
        """
        SELECT v.split, p.source_aggregate, p.provenance_stratum,
               p.target_present,
               count(*)::BIGINT AS row_count,
               count_if(v.positive_cells = 0)::BIGINT AS all_negative_count,
               (count_if(v.positive_cells = 0)::DOUBLE / count(*))::DOUBLE
                   AS all_negative_fraction,
               sum(v.repeat_count)::BIGINT AS effective_count,
               sum(CASE WHEN v.positive_cells = 0
                        THEN v.repeat_count ELSE 0 END)::BIGINT
                   AS effective_all_negative_count,
               (sum(CASE WHEN v.positive_cells = 0
                         THEN v.repeat_count ELSE 0 END)::DOUBLE
                / sum(v.repeat_count))::DOUBLE
                   AS effective_all_negative_fraction
        FROM views AS v
        JOIN prompts AS p USING (base_example_id)
        WHERE v.route = 'patch32' AND v.view_kind <> 'patch32_global'
        GROUP BY ALL
        ORDER BY ALL
        """,
        CROP_ALL_NEGATIVE_SCHEMA,
    )
    naflex_geometry: pa.Table = _typed_query(
        connection,
        """
        SELECT v.split, p.source_aggregate, p.provenance_stratum,
               v.resolution_bucket,
               p.source_height, p.source_width,
               v.grid_height, v.grid_width,
               (v.grid_height * v.grid_width)::INTEGER AS patch_count,
               (p.source_width::DOUBLE / p.source_height)::DOUBLE
                   AS source_aspect_ratio,
               (v.grid_width::DOUBLE / v.grid_height)::DOUBLE
                   AS final_aspect_ratio,
               count(*)::BIGINT AS row_count,
               sum(v.repeat_count)::BIGINT AS effective_count
        FROM views AS v
        JOIN prompts AS p USING (base_example_id)
        WHERE v.route = 'naflex'
        GROUP BY ALL
        ORDER BY ALL
        """,
        NAFLEX_GEOMETRY_SCHEMA,
    )
    ignore_disagreement: pa.Table = _typed_query(
        connection,
        """
        SELECT v.split, p.source_aggregate, p.provenance_stratum,
               v.route, v.view_kind,
               count(*)::BIGINT AS view_count,
               count_if(v.ignore_disagreement_cells > 0)::BIGINT
                   AS affected_view_count,
               sum(v.grid_height::BIGINT * v.grid_width)::BIGINT AS token_count,
               sum(v.ignore_disagreement_cells)::BIGINT AS changed_token_count,
               (sum(v.ignore_disagreement_cells)::DOUBLE
                / sum(v.grid_height::BIGINT * v.grid_width))::DOUBLE
                   AS token_disagreement_fraction,
               sum(v.repeat_count::BIGINT * v.grid_height * v.grid_width)::BIGINT
                   AS effective_token_count,
               sum(v.repeat_count::BIGINT * v.ignore_disagreement_cells)::BIGINT
                   AS effective_changed_token_count,
               (sum(v.repeat_count::BIGINT * v.ignore_disagreement_cells)::DOUBLE
                / sum(v.repeat_count::BIGINT * v.grid_height * v.grid_width))::DOUBLE
                   AS effective_token_disagreement_fraction
        FROM views AS v
        JOIN prompts AS p USING (base_example_id)
        GROUP BY ALL
        ORDER BY ALL
        """,
        IGNORE_DISAGREEMENT_SCHEMA,
    )
    high_resolution_diversity: pa.Table = _typed_query(
        connection,
        """
        SELECT split, provenance_stratum, physical_id,
               count(*)::BIGINT AS prompt_count,
               count(DISTINCT target_category_ids)::BIGINT
                   AS unique_target_set_count,
               count(DISTINCT struct_pack(
                   target_category_ids := target_category_ids,
                   target_present := target_present,
                   negative_kind := negative_kind
               ))::BIGINT AS unique_semantic_signature_count,
               count(DISTINCT prompt_text)::BIGINT AS unique_prompt_text_count,
               count(DISTINCT family)::BIGINT AS unique_family_count,
               count(DISTINCT template_id)::BIGINT AS unique_template_count,
               (count(*) - count(DISTINCT base_example_id))::BIGINT
                   AS duplicate_base_example_count
        FROM prompts
        WHERE source_aggregate = 'high_resolution'
        GROUP BY ALL
        ORDER BY ALL
        """,
        HIGH_RESOLUTION_DIVERSITY_SCHEMA,
    )
    return AuditTables(
        view_composition,
        crop_all_negative,
        naflex_geometry,
        ignore_disagreement,
        high_resolution_diversity,
    )


def _candidate_sample(
    connection: duckdb.DuckDBPyConnection,
    where_sql: str,
    parameters: Sequence[object],
    order_sql: str = "v.sample_id",
) -> str:
    """Return the stable-first sample satisfying one fixed audit predicate.

    Args:
        connection (duckdb.DuckDBPyConnection): Audit database.
        where_sql (str): Trusted internal SQL predicate with placeholders.
        parameters (Sequence[object]): Predicate parameters.
        order_sql (str): Trusted internal deterministic ordering expression.

    Returns:
        str: Selected sample ID.

    Raises:
        ValueError: The corpus cannot satisfy the required predicate.
    """
    query: str = f"""
        SELECT v.sample_id
        FROM views AS v
        JOIN prompts AS p USING (base_example_id)
        WHERE {where_sql}
        ORDER BY {order_sql}
        LIMIT 1
    """
    row: tuple[object, ...] | None = connection.execute(
        query, list(parameters)
    ).fetchone()
    if row is None or not isinstance(row[0], str):
        raise ValueError(f"corpus lacks required overlay predicate: {where_sql}")
    return row[0]


def _row_mapping(
    connection: duckdb.DuckDBPyConnection,
    sample_id: str,
) -> dict[str, Any]:
    """Load one selected joined row as a validated dynamic mapping boundary.

    Args:
        connection (duckdb.DuckDBPyConnection): Audit database.
        sample_id (str): Exact sample ID.

    Returns:
        dict[str, Any]: Joined prompt/view row.

    Raises:
        ValueError: The sample is absent or duplicated.
    """
    prompt_columns: set[str] = {
        str(column[0]) for column in connection.execute("DESCRIBE prompts").fetchall()
    }
    view_columns: set[str] = {
        str(column[0]) for column in connection.execute("DESCRIBE views").fetchall()
    }
    template_version_expression: str = (
        "p.template_set_version"
        if "template_set_version" in prompt_columns
        else f"'{TEMPLATE_SET_VERSION}' AS template_set_version"
    )
    requested_presence_expression: str = (
        "v.requested_category_present"
        if "requested_category_present" in view_columns
        else "(v.positive_cells > 0) AS requested_category_present"
    )
    canvas_expressions: str = ", ".join(
        (f"v.{field}" if field in view_columns else f"NULL::INTEGER AS {field}")
        for field in (
            "canvas_top",
            "canvas_left",
            "canvas_bottom",
            "canvas_right",
        )
    )
    query: str = f"""
        SELECT v.sample_id, v.vision_view_id, v.base_example_id, v.physical_id,
               v.split, v.route, v.view_kind, v.resize_height, v.resize_width,
               v.crop_top, v.crop_left, v.crop_bottom, v.crop_right,
               {canvas_expressions},
               v.grid_height, v.grid_width, v.labels,
               {requested_presence_expression}, v.positive_cells,
               v.repeat_count, v.resolution_bucket, v.requested_patch_cap,
               v.selected_patch_cap, v.native_patch_area, v.applied_scale,
               v.ignore_disagreement_cells,
               p.prompt_text, p.family, {template_version_expression}, p.template_id,
               p.target_category_ids,
               p.target_present, p.negative_kind, p.source_aggregate,
               p.provenance_stratum, p.source_refs_json
        FROM views AS v
        JOIN prompts AS p USING (base_example_id)
        WHERE v.sample_id = ?
    """
    cursor: duckdb.DuckDBPyConnection = connection.execute(query, [sample_id])
    rows: list[tuple[object, ...]] = cursor.fetchall()
    if len(rows) != 1:
        raise ValueError(f"selected sample must resolve exactly once: {sample_id}")
    names: tuple[str, ...] = tuple(str(item[0]) for item in cursor.description)
    return dict(zip(names, rows[0], strict=True))


def _prompt_from_row(row: Mapping[str, Any]) -> PromptRecord:
    """Convert a selected DuckDB row into a typed prompt record.

    Args:
        row (Mapping[str, Any]): Joined dynamic row.

    Returns:
        PromptRecord: Exact prompt record.
    """
    return PromptRecord(
        base_example_id=str(row["base_example_id"]),
        physical_id=str(row["physical_id"]),
        split=Split(str(row["split"])),
        prompt_text=str(row["prompt_text"]),
        family=PromptFamily(str(row["family"])),
        template_set_version=str(row["template_set_version"]),
        template_id=str(row["template_id"]),
        target_category_ids=tuple(str(value) for value in row["target_category_ids"]),
        target_present=bool(row["target_present"]),
        negative_kind=NegativeKind(str(row["negative_kind"])),
        source_aggregate=str(row["source_aggregate"]),
        provenance_stratum=str(row["provenance_stratum"]),
    )


def _source_names_from_row(row: Mapping[str, Any]) -> tuple[str, ...]:
    """Parse native source names from one canonical prompt provenance field.

    Args:
        row (Mapping[str, Any]): Joined row containing compact source-reference JSON.

    Returns:
        tuple[str, ...]: Sorted unique native source names.

    Raises:
        ValueError: Source provenance JSON is malformed or empty.
    """
    raw_json: object = row.get("source_refs_json")
    if not isinstance(raw_json, str):
        raise ValueError("selected prompt source_refs_json is malformed")
    try:
        raw_refs: object = json.loads(raw_json)
    except json.JSONDecodeError as error:
        raise ValueError("selected prompt source_refs_json is invalid") from error
    if not isinstance(raw_refs, list):
        raise ValueError("selected prompt source_refs_json must be a list")
    names: set[str] = set()
    for raw_ref in raw_refs:
        if not isinstance(raw_ref, dict):
            raise ValueError("selected prompt source reference is malformed")
        source: object = raw_ref.get("source")
        if not isinstance(source, str) or not source:
            raise ValueError("selected prompt source name is malformed")
        names.add(source)
    if not names:
        raise ValueError("selected prompt has no native source names")
    return tuple(sorted(names))


def _optional_int(value: object) -> int | None:
    """Convert one nullable numeric database value to an integer.

    Args:
        value (object): Dynamic database value.

    Returns:
        int | None: Converted value.
    """
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"expected a nullable integer, got {type(value).__name__}")
    return value


def _required_float(value: object) -> float:
    """Convert one required numeric database value to a float.

    Args:
        value (object): Dynamic database value.

    Returns:
        float: Converted numeric value.

    Raises:
        ValueError: The value is not numeric.
    """
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"expected a number, got {type(value).__name__}")
    return float(value)


def _view_from_row(row: Mapping[str, Any]) -> ViewRecord:
    """Convert a selected DuckDB row into a typed view record.

    Args:
        row (Mapping[str, Any]): Joined dynamic row.

    Returns:
        ViewRecord: Exact route view.
    """
    native_patch_area: object = row["native_patch_area"]
    resolution_bucket: object = row["resolution_bucket"]
    return ViewRecord(
        sample_id=str(row["sample_id"]),
        vision_view_id=str(row["vision_view_id"]),
        base_example_id=str(row["base_example_id"]),
        physical_id=str(row["physical_id"]),
        split=Split(str(row["split"])),
        route=str(row["route"]),
        view_kind=str(row["view_kind"]),
        resize_height=int(row["resize_height"]),
        resize_width=int(row["resize_width"]),
        crop_top=_optional_int(row["crop_top"]),
        crop_left=_optional_int(row["crop_left"]),
        crop_bottom=_optional_int(row["crop_bottom"]),
        crop_right=_optional_int(row["crop_right"]),
        grid_height=int(row["grid_height"]),
        grid_width=int(row["grid_width"]),
        labels=tuple(bool(value) for value in row["labels"]),
        requested_category_present=bool(row["requested_category_present"]),
        positive_cells=int(row["positive_cells"]),
        repeat_count=int(row["repeat_count"]),
        resolution_bucket=(
            None if resolution_bucket is None else str(resolution_bucket)
        ),
        requested_patch_cap=_optional_int(row["requested_patch_cap"]),
        selected_patch_cap=_optional_int(row["selected_patch_cap"]),
        native_patch_area=(
            None if native_patch_area is None else _required_float(native_patch_area)
        ),
        applied_scale=_required_float(row["applied_scale"]),
        ignore_disagreement_cells=int(row["ignore_disagreement_cells"]),
        canvas_top=_optional_int(row["canvas_top"]),
        canvas_left=_optional_int(row["canvas_left"]),
        canvas_bottom=_optional_int(row["canvas_bottom"]),
        canvas_right=_optional_int(row["canvas_right"]),
    )


def select_overlay_records(
    connection: duckdb.DuckDBPyConnection,
) -> OverlaySelection:
    """Select stable samples that explicitly cover every planned visual case.

    Args:
        connection (duckdb.DuckDBPyConnection): Audit database.

    Returns:
        OverlaySelection: Deduplicated records and case tags.

    Raises:
        ValueError: Any required source, view, resolution, or target case is absent.
    """
    median_row: tuple[object, ...] | None = connection.execute("""
        SELECT median(v.grid_height * v.grid_width)
        FROM views AS v
        WHERE v.route = 'naflex'
          AND v.resolution_bucket = 'native_below_1600'
        """).fetchone()
    if median_row is None or median_row[0] is None:
        raise ValueError("corpus lacks native-resolution NaFlex overlay candidates")
    native_median: float = _required_float(median_row[0])
    view_kind_rows: list[tuple[object, ...]] = connection.execute(
        "SELECT DISTINCT view_kind FROM views WHERE route = 'patch32'"
    ).fetchall()
    view_kinds: set[str] = {
        str(row[0]) for row in view_kind_rows if isinstance(row[0], str)
    }
    required_cases: tuple[str, ...]
    patch_cases: tuple[OverlayCase, ...]
    required_cases, patch_cases = _patch_overlay_policy(view_kinds)
    cases: tuple[tuple[str, str, tuple[object, ...], str], ...] = (
        (
            "source_coco",
            "contains(p.source_refs_json, ?) AND p.target_present",
            ('"source":"coco"',),
            "v.sample_id",
        ),
        (
            "source_lvis",
            "contains(p.source_refs_json, ?) AND p.target_present",
            ('"source":"lvis"',),
            "v.sample_id",
        ),
        (
            "source_bdd100k",
            "contains(p.source_refs_json, ?) AND p.target_present",
            ('"source":"bdd100k"',),
            "v.sample_id",
        ),
        (
            "source_cityscapes",
            "contains(p.source_refs_json, ?) AND p.target_present",
            ('"source":"cityscapes"',),
            "v.sample_id",
        ),
        *patch_cases,
        (
            "naflex_smallest",
            (
                "v.route = ? AND p.target_present "
                "AND v.grid_height * v.grid_width = "
                "(SELECT min(grid_height * grid_width) "
                " FROM views WHERE route = 'naflex')"
            ),
            ("naflex",),
            "v.sample_id",
        ),
        (
            "naflex_native_mid",
            "v.route = ? AND v.resolution_bucket = ? AND p.target_present",
            ("naflex", "native_below_1600"),
            (
                "abs(v.applied_scale - 1.0), "
                f"abs(v.grid_height * v.grid_width - {native_median}), "
                "v.sample_id"
            ),
        ),
        (
            "naflex_near_cap",
            (
                "v.route = ? AND p.target_present "
                "AND v.selected_patch_cap IS NOT NULL "
                "AND v.grid_height * v.grid_width >= "
                "0.9 * v.selected_patch_cap"
            ),
            ("naflex",),
            "v.grid_height * v.grid_width DESC, v.sample_id",
        ),
        (
            "target_positive",
            "p.target_present",
            (),
            "v.sample_id",
        ),
        (
            "target_negative",
            "NOT p.target_present",
            (),
            "v.sample_id",
        ),
        (
            "target_two_category",
            "p.target_present AND len(p.target_category_ids) = 2",
            (),
            "v.sample_id",
        ),
    )
    mutable_tags: dict[str, list[str]] = {}
    for case_id, predicate, parameters, order_sql in cases:
        sample_id: str = _candidate_sample(
            connection,
            predicate,
            parameters,
            order_sql,
        )
        mutable_tags.setdefault(sample_id, []).append(case_id)
    tags_by_sample: dict[str, tuple[str, ...]] = {
        sample_id: tuple(sorted(tags))
        for sample_id, tags in sorted(mutable_tags.items())
    }
    prompt_by_id: dict[str, PromptRecord] = {}
    source_names_by_sample: dict[str, tuple[str, ...]] = {}
    views: list[ViewRecord] = []
    for sample_id in tags_by_sample:
        row: dict[str, Any] = _row_mapping(connection, sample_id)
        prompt: PromptRecord = _prompt_from_row(row)
        previous: PromptRecord | None = prompt_by_id.get(prompt.base_example_id)
        if previous is not None and previous != prompt:
            raise ValueError(f"selected prompt identity is inconsistent: {sample_id}")
        prompt_by_id[prompt.base_example_id] = prompt
        source_names_by_sample[sample_id] = _source_names_from_row(row)
        views.append(_view_from_row(row))
    realized_cases: set[str] = {tag for tags in tags_by_sample.values() for tag in tags}
    missing_cases: set[str] = set(required_cases) - realized_cases
    if missing_cases:
        raise ValueError(f"overlay selection missed cases: {sorted(missing_cases)}")
    return OverlaySelection(
        tuple(sorted(prompt_by_id.values(), key=lambda item: item.base_example_id)),
        tuple(sorted(views, key=lambda item: item.sample_id)),
        tags_by_sample,
        source_names_by_sample,
        required_cases,
    )


def _without_source_roots(value: object) -> object:
    """Recursively remove host roots from a JSON-compatible inventory.

    Args:
        value (object): Inventory fragment.

    Returns:
        object: Deep root-independent copy.
    """
    if isinstance(value, dict):
        return {
            str(key): _without_source_roots(child)
            for key, child in value.items()
            if key != "root"
        }
    if isinstance(value, list):
        return [_without_source_roots(child) for child in value]
    return value


def portable_inventory(manifest: Mapping[str, object]) -> dict[str, object]:
    """Return the root-independent source inventory from a corpus manifest.

    Args:
        manifest (Mapping[str, object]): Verified canonical manifest.

    Returns:
        dict[str, object]: Sanitized inventory with logical root keys.

    Raises:
        ValueError: Required source metadata is malformed.
    """
    sources: object = manifest.get("sources")
    if not isinstance(sources, dict):
        raise ValueError("M4.0 manifest sources are malformed")
    inventory: object = sources.get("inventory")
    if not isinstance(inventory, dict):
        raise ValueError("M4.0 manifest source inventory is malformed")
    sanitized: object = _without_source_roots(inventory)
    if not isinstance(sanitized, dict):
        raise AssertionError("sanitized inventory must remain an object")
    source_rows: object = sanitized.get("sources")
    if not isinstance(source_rows, dict):
        raise ValueError("M4.0 source rows are malformed")
    for source_key, raw_row in source_rows.items():
        if not isinstance(source_key, str) or not isinstance(raw_row, dict):
            raise ValueError("M4.0 source row is malformed")
        raw_row["root_key"] = source_key
    return cast(dict[str, object], sanitized)


def validate_reconstructed_sources(
    manifest: Mapping[str, object],
    current_inventory: Mapping[str, object],
    current_source_audit: Mapping[str, object],
) -> None:
    """Authenticate a read-only source reload without comparing host roots.

    Args:
        manifest (Mapping[str, object]): Verified canonical manifest.
        current_inventory (Mapping[str, object]): Newly discovered source inventory.
        current_source_audit (Mapping[str, object]): Newly reconstructed source audit.

    Returns:
        None.

    Raises:
        ValueError: Release content or canonical-source identity differs.
    """
    current_wrapper: dict[str, object] = {
        "sources": {"inventory": dict(current_inventory)}
    }
    if portable_inventory(manifest) != portable_inventory(current_wrapper):
        raise ValueError("reconstructed source inventory differs from M4.0")
    sources: object = manifest.get("sources")
    if not isinstance(sources, dict):
        raise ValueError("M4.0 manifest sources are malformed")
    published_audit: object = sources.get("source_audit")
    if not isinstance(published_audit, dict):
        raise ValueError("M4.0 manifest source audit is malformed")
    if published_audit != dict(current_source_audit):
        raise ValueError("reconstructed canonical-source audit differs from M4.0")


def _absolute_string_fields(value: object, prefix: str = "") -> tuple[str, ...]:
    """Locate absolute path strings without copying their values.

    Args:
        value (object): JSON-compatible object.
        prefix (str): Recursive dotted field prefix.

    Returns:
        tuple[str, ...]: Sorted field names containing absolute strings.
    """
    found: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix: str = f"{prefix}.{key}" if prefix else str(key)
            found.extend(_absolute_string_fields(child, child_prefix))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_absolute_string_fields(child, f"{prefix}[{index}]"))
    elif isinstance(value, str) and Path(value).is_absolute():
        found.append(prefix)
    return tuple(sorted(found))


def _file_entry(path: Path, root: Path, rows: int) -> dict[str, object]:
    """Create one relative digest inventory entry.

    Args:
        path (Path): Existing output file.
        root (Path): Sidecar staging root.
        rows (int): Logical record count.

    Returns:
        dict[str, object]: Compact manifest entry.
    """
    return {
        "path": str(path.relative_to(root)),
        "rows": rows,
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


def _read_json_object(path: Path, description: str) -> dict[str, object]:
    """Read one required JSON object with a contextual validation error.

    Args:
        path (Path): JSON file to read.
        description (str): Human-readable artifact name for diagnostics.

    Returns:
        dict[str, object]: Parsed string-keyed object.

    Raises:
        ValueError: The file is unreadable, invalid JSON, or not an object.
    """
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {description}: {path}") from error
    if not isinstance(raw, dict) or any(not isinstance(key, str) for key in raw):
        raise ValueError(f"{description} must be a string-keyed object")
    return cast(dict[str, object], raw)


def _required_int(value: object, field: str, *, minimum: int = 0) -> int:
    """Validate one manifest integer without accepting booleans.

    Args:
        value (object): Candidate dynamic value.
        field (str): Field name for diagnostics.
        minimum (int): Inclusive minimum.

    Returns:
        int: Validated integer.

    Raises:
        ValueError: The value is not an integer in range.
    """
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _required_sha256(value: object, field: str) -> str:
    """Validate one canonical lower-case SHA-256 string.

    Args:
        value (object): Candidate dynamic value.
        field (str): Field name for diagnostics.

    Returns:
        str: Validated digest.

    Raises:
        ValueError: The value is not a canonical SHA-256 hexadecimal string.
    """
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} must be a lower-case SHA-256 digest")
    return value


def _safe_audit_path(audit_dir: Path, relative_value: object) -> tuple[str, Path]:
    """Resolve one canonical relative path without permitting link escapes.

    Args:
        audit_dir (Path): Completed audit root.
        relative_value (object): Candidate manifest path.

    Returns:
        tuple[str, Path]: Canonical POSIX path and resolved artifact path.

    Raises:
        ValueError: The path is malformed, unsafe, missing, or a symlink.
    """
    if not isinstance(relative_value, str) or not relative_value:
        raise ValueError("posthoc audit file path is malformed")
    relative: Path = Path(relative_value)
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or relative.as_posix() != relative_value
        or relative == Path(".")
    ):
        raise ValueError(
            f"unsafe or non-canonical posthoc audit path: {relative_value}"
        )
    artifact: Path = audit_dir / relative
    if not artifact.is_file() or artifact.is_symlink():
        raise ValueError(f"posthoc audit file is missing or unsafe: {relative_value}")
    try:
        artifact.resolve(strict=True).relative_to(audit_dir.resolve(strict=True))
    except (OSError, ValueError) as error:
        raise ValueError(
            f"posthoc audit path escapes its root: {relative_value}"
        ) from error
    return relative_value, artifact


def _verify_file_inventory(
    audit_dir: Path,
    raw_files: object,
) -> dict[str, dict[str, object]]:
    """Verify the exact sidecar file set and every declared file property.

    Args:
        audit_dir (Path): Completed audit root.
        raw_files (object): Dynamic manifest ``files`` value.

    Returns:
        dict[str, dict[str, object]]: Path-indexed validated entries.

    Raises:
        ValueError: Inventory shape, completeness, safety, or metadata differs.
    """
    if not audit_dir.is_dir() or audit_dir.is_symlink():
        raise ValueError(f"posthoc audit root is missing or unsafe: {audit_dir}")
    if not isinstance(raw_files, list) or not raw_files:
        raise ValueError("posthoc audit file inventory must be a non-empty list")
    entries: dict[str, dict[str, object]] = {}
    ordered_paths: list[str] = []
    for raw_entry in raw_files:
        if not isinstance(raw_entry, dict) or set(raw_entry) != {
            "path",
            "rows",
            "bytes",
            "sha256",
        }:
            raise ValueError("posthoc audit file entry is malformed")
        entry: dict[str, object] = cast(dict[str, object], raw_entry)
        relative_value: str
        artifact: Path
        relative_value, artifact = _safe_audit_path(audit_dir, entry.get("path"))
        if relative_value in entries:
            raise ValueError(f"duplicate posthoc audit path: {relative_value}")
        expected_bytes: int = _required_int(
            entry.get("bytes"), f"files[{relative_value}].bytes", minimum=1
        )
        expected_rows: int = _required_int(
            entry.get("rows"), f"files[{relative_value}].rows", minimum=1
        )
        expected_digest: str = _required_sha256(
            entry.get("sha256"), f"files[{relative_value}].sha256"
        )
        if file_sha256(artifact) != expected_digest:
            raise ValueError(f"posthoc audit digest mismatch: {relative_value}")
        if artifact.stat().st_size != expected_bytes:
            raise ValueError(f"posthoc audit byte count mismatch: {relative_value}")
        actual_rows: int = (
            pq.ParquetFile(artifact).metadata.num_rows
            if artifact.suffix == ".parquet"
            else 1
        )
        if actual_rows != expected_rows:
            raise ValueError(f"posthoc audit row count mismatch: {relative_value}")
        entries[relative_value] = entry
        ordered_paths.append(relative_value)
    if ordered_paths != sorted(ordered_paths):
        raise ValueError(
            "posthoc audit file inventory is not deterministically ordered"
        )

    declared_paths: set[str] = set(entries)
    missing_required: set[str] = set(REQUIRED_SIDECAR_FILES) - declared_paths
    if missing_required:
        raise ValueError(
            f"posthoc audit inventory lacks required files: {sorted(missing_required)}"
        )
    overlay_paths: set[str] = {
        path
        for path in declared_paths
        if Path(path).parent == Path("overlays") and Path(path).suffix == ".png"
    }
    if not overlay_paths:
        raise ValueError("posthoc audit inventory contains no overlay PNGs")
    unexpected_declared: set[str] = (
        declared_paths - set(REQUIRED_SIDECAR_FILES) - overlay_paths
    )
    if unexpected_declared:
        raise ValueError(
            "posthoc audit inventory contains unexpected files: "
            f"{sorted(unexpected_declared)}"
        )

    actual_paths: set[str] = set()
    for artifact in audit_dir.rglob("*"):
        if artifact.is_symlink():
            raise ValueError(f"posthoc audit contains a symbolic link: {artifact}")
        if artifact.is_file():
            actual_paths.add(artifact.relative_to(audit_dir).as_posix())
    expected_paths: set[str] = declared_paths | {"audit_manifest.json"}
    if actual_paths != expected_paths:
        raise ValueError(
            "posthoc audit on-disk inventory differs from its manifest: "
            f"missing={sorted(expected_paths - actual_paths)} "
            f"untracked={sorted(actual_paths - expected_paths)}"
        )
    return entries


def _verify_table_schemas(audit_dir: Path) -> None:
    """Require every fixed Parquet output to retain its exact v2 schema.

    Args:
        audit_dir (Path): Completed audit root.

    Returns:
        None.

    Raises:
        ValueError: A table cannot be read or has a different schema.
    """
    for relative_path, expected_schema in AUDIT_TABLE_SCHEMAS.items():
        try:
            actual_schema: pa.Schema = pq.read_schema(audit_dir / relative_path)
        except (OSError, pa.ArrowException) as error:
            raise ValueError(
                f"cannot read posthoc audit table: {relative_path}"
            ) from error
        if not actual_schema.equals(expected_schema):
            raise ValueError(f"posthoc audit table schema mismatch: {relative_path}")


def _verify_portability(
    corpus_manifest: Mapping[str, object],
    audit_dir: Path,
    audit_manifest: Mapping[str, object],
) -> None:
    """Verify the portable source inventory and its manifest-level metadata.

    Args:
        corpus_manifest (Mapping[str, object]): Verified canonical manifest.
        audit_dir (Path): Completed audit root.
        audit_manifest (Mapping[str, object]): Parsed v2 audit manifest.

    Returns:
        None.

    Raises:
        ValueError: Portable content, digest, or disclosure metadata differs.
    """
    expected_inventory: dict[str, object] = portable_inventory(corpus_manifest)
    portable_path: Path = audit_dir / "portable_inventory.json"
    actual_inventory: dict[str, object] = _read_json_object(
        portable_path, "portable inventory"
    )
    if actual_inventory != expected_inventory:
        raise ValueError("posthoc portable inventory differs from canonical corpus")
    raw_portability: object = audit_manifest.get("portability")
    if not isinstance(raw_portability, dict) or set(raw_portability) != {
        "status",
        "absolute_path_count",
        "absolute_path_fields",
        "portable_inventory_sha256",
    }:
        raise ValueError("posthoc portability metadata is malformed")
    portability: dict[str, object] = cast(dict[str, object], raw_portability)
    absolute_fields: tuple[str, ...] = _absolute_string_fields(corpus_manifest)
    expected_status: str = (
        "legacy_absolute_paths_present" if absolute_fields else "portable"
    )
    if portability.get("status") != expected_status:
        raise ValueError("posthoc portability status differs from canonical corpus")
    if portability.get("absolute_path_count") != len(absolute_fields):
        raise ValueError("posthoc portability path count differs from canonical corpus")
    if portability.get("absolute_path_fields") != list(absolute_fields):
        raise ValueError("posthoc portability path fields differ from canonical corpus")
    expected_digest: str = file_sha256(portable_path)
    if portability.get("portable_inventory_sha256") != expected_digest:
        raise ValueError("posthoc portable inventory digest mismatch")


def _verify_mask_snapshot(
    audit_dir: Path,
    audit_manifest: Mapping[str, object],
    expected_physical_ids: set[str],
) -> None:
    """Validate the selected-overlay current-source mask identity snapshot.

    Args:
        audit_dir (Path): Completed audit root.
        audit_manifest (Mapping[str, object]): Parsed v2 audit manifest.
        expected_physical_ids (set[str]): Physical IDs selected for overlays.

    Returns:
        None.

    Raises:
        ValueError: Snapshot schema, scope, hashes, or disclosure differs.
    """
    raw_reconstruction: object = audit_manifest.get("source_reconstruction")
    if not isinstance(raw_reconstruction, dict) or set(raw_reconstruction) != {
        "mask_snapshot_path",
        "mask_snapshot_sha256",
        "legacy_mask_digest_disclosure",
        "current_mask_binding",
        "stored_token_label_binding",
        "decoded_rgb_binding",
    }:
        raise ValueError("posthoc source-reconstruction metadata is malformed")
    reconstruction: dict[str, object] = cast(dict[str, object], raw_reconstruction)
    expected_reconstruction: dict[str, object] = {
        "mask_snapshot_path": MASK_SOURCE_SNAPSHOT_PATH,
        "mask_snapshot_sha256": file_sha256(audit_dir / MASK_SOURCE_SNAPSHOT_PATH),
        "legacy_mask_digest_disclosure": LEGACY_MASK_DIGEST_DISCLOSURE,
        "current_mask_binding": CURRENT_MASK_BINDING_DISCLOSURE,
        "stored_token_label_binding": TOKEN_LABEL_BINDING_DISCLOSURE,
        "decoded_rgb_binding": RGB_BINDING_DISCLOSURE,
    }
    if reconstruction != expected_reconstruction:
        raise ValueError("posthoc source-reconstruction metadata differs")

    snapshot: dict[str, object] = _read_json_object(
        audit_dir / MASK_SOURCE_SNAPSHOT_PATH, "mask source snapshot"
    )
    if set(snapshot) != {
        "schema_version",
        "scope",
        "selected_physical_ids",
        "identity",
    }:
        raise ValueError("mask source snapshot fields are malformed")
    if snapshot.get("schema_version") != MASK_SOURCE_SNAPSHOT_SCHEMA_VERSION:
        raise ValueError("unknown mask source snapshot schema")
    if snapshot.get("scope") != "selected_posthoc_overlay_physical_ids":
        raise ValueError("mask source snapshot scope is malformed")
    if snapshot.get("selected_physical_ids") != sorted(expected_physical_ids):
        raise ValueError("mask source snapshot physical-image roster differs")
    raw_identity: object = snapshot.get("identity")
    if not isinstance(raw_identity, dict) or set(raw_identity) != {
        "physical_image_count",
        "mask_reference_count",
        "mask_file_count",
        "mask_file_content_sha256",
        "mask_reference_sha256",
    }:
        raise ValueError("mask source identity is malformed")
    identity: dict[str, object] = cast(dict[str, object], raw_identity)
    if _required_int(
        identity.get("physical_image_count"),
        "mask identity physical_image_count",
        minimum=1,
    ) != len(expected_physical_ids):
        raise ValueError("mask source identity physical-image count differs")
    _required_int(
        identity.get("mask_reference_count"),
        "mask identity mask_reference_count",
        minimum=1,
    )
    _required_int(
        identity.get("mask_file_count"),
        "mask identity mask_file_count",
    )
    _required_sha256(
        identity.get("mask_file_content_sha256"),
        "mask identity mask_file_content_sha256",
    )
    _required_sha256(
        identity.get("mask_reference_sha256"),
        "mask identity mask_reference_sha256",
    )


def _verify_overlay_correspondence(
    corpus_dir: Path,
    corpus_manifest: Mapping[str, object],
    audit_dir: Path,
    audit_manifest: Mapping[str, object],
    file_entries: Mapping[str, Mapping[str, object]],
) -> set[str]:
    """Bind overlay rows, PNGs, tags, and selected canonical corpus samples.

    Args:
        corpus_dir (Path): Canonical corpus root.
        corpus_manifest (Mapping[str, object]): Verified canonical manifest.
        audit_dir (Path): Completed audit root.
        audit_manifest (Mapping[str, object]): Parsed v2 audit manifest.
        file_entries (Mapping[str, Mapping[str, object]]): Verified file inventory.

    Returns:
        set[str]: Physical IDs whose native mask inputs must be snapshot-bound.

    Raises:
        ValueError: Overlay rows, files, coverage, or corpus provenance differs.
    """
    connection: duckdb.DuckDBPyConnection = _open_corpus_relations(
        corpus_dir, corpus_manifest
    )
    try:
        selection: OverlaySelection = select_overlay_records(connection)
    finally:
        connection.close()
    overlay_table: pa.Table = pq.read_table(audit_dir / "overlay_manifest.parquet")
    rows: list[dict[str, object]] = cast(
        list[dict[str, object]], overlay_table.to_pylist()
    )
    expected_views: dict[str, ViewRecord] = {
        view.sample_id: view for view in selection.views
    }
    prompt_by_id: dict[str, PromptRecord] = {
        prompt.base_example_id: prompt for prompt in selection.prompts
    }
    sample_ids: list[str] = []
    realized_tags: set[str] = set()
    overlay_paths: set[str] = set()
    for row in rows:
        sample_id_value: object = row.get("sample_id")
        if not isinstance(sample_id_value, str):
            raise ValueError("posthoc overlay sample ID is malformed")
        sample_id: str = sample_id_value
        if sample_id in sample_ids:
            raise ValueError(f"duplicate posthoc overlay sample: {sample_id}")
        try:
            view: ViewRecord = expected_views[sample_id]
            prompt: PromptRecord = prompt_by_id[view.base_example_id]
        except KeyError as error:
            raise ValueError(
                f"posthoc overlay sample is not the deterministic selection: {sample_id}"
            ) from error
        raw_tags: object = row.get("coverage_tags")
        if not isinstance(raw_tags, list) or any(
            not isinstance(tag, str) for tag in raw_tags
        ):
            raise ValueError(f"posthoc overlay tags are malformed: {sample_id}")
        tags: list[str] = cast(list[str], raw_tags)
        expected_tags: list[str] = list(selection.tags_by_sample[sample_id])
        if tags != expected_tags or len(tags) != len(set(tags)):
            raise ValueError(f"posthoc overlay coverage differs: {sample_id}")
        realized_tags.update(tags)
        expected_path: str = f"overlays/{sample_id}.png"
        expected_entry: Mapping[str, object] | None = file_entries.get(expected_path)
        if expected_entry is None:
            raise ValueError(f"posthoc overlay PNG is undeclared: {sample_id}")
        expected_row: dict[str, object] = {
            "sample_id": sample_id,
            "base_example_id": view.base_example_id,
            "physical_id": view.physical_id,
            "split": view.split.value,
            "provenance_stratum": prompt.provenance_stratum,
            "route": view.route,
            "view_kind": view.view_kind,
            "target_present": prompt.target_present,
            "prompt_text": prompt.prompt_text,
            "target_category_ids": list(prompt.target_category_ids),
            "target_width": len(prompt.target_category_ids),
            "source_names": list(selection.source_names_by_sample[sample_id]),
            "resolution_bucket": view.resolution_bucket,
            "patch_count": view.grid_height * view.grid_width,
            "coverage_tags": expected_tags,
            "path": expected_path,
            "sha256": expected_entry["sha256"],
        }
        if row != expected_row:
            raise ValueError(f"posthoc overlay manifest row differs: {sample_id}")
        sample_ids.append(sample_id)
        overlay_paths.add(expected_path)
    if sample_ids != sorted(expected_views):
        raise ValueError("posthoc overlay sample roster or ordering differs")
    declared_overlay_paths: set[str] = {
        path
        for path in file_entries
        if Path(path).parent == Path("overlays") and Path(path).suffix == ".png"
    }
    if overlay_paths != declared_overlay_paths:
        raise ValueError("posthoc overlay manifest/PNG roster differs")

    raw_coverage: object = audit_manifest.get("overlay_coverage")
    if not isinstance(raw_coverage, dict) or set(raw_coverage) != {
        "required",
        "realized",
        "selected_samples",
        "human_signoff",
    }:
        raise ValueError("posthoc overlay coverage metadata is malformed")
    coverage: dict[str, object] = cast(dict[str, object], raw_coverage)
    if coverage.get("required") != list(selection.required_cases):
        raise ValueError("posthoc required overlay coverage differs")
    if coverage.get("realized") != sorted(realized_tags):
        raise ValueError("posthoc realized overlay coverage differs")
    if realized_tags != set(selection.required_cases):
        raise ValueError("posthoc overlay coverage is incomplete")
    if coverage.get("selected_samples") != len(rows):
        raise ValueError("posthoc selected overlay count differs")
    if coverage.get("human_signoff") != "pending":
        raise ValueError("posthoc embedded signoff state must remain pending")
    return {view.physical_id for view in selection.views}


def _overlay_manifest(
    stage: Path,
    selection: OverlaySelection,
    overlay_paths: tuple[Path, ...],
) -> pa.Table:
    """Build provenance rows for exact selected overlay PNGs.

    Args:
        stage (Path): Sidecar staging root.
        selection (OverlaySelection): Selected prompt/view records and tags.
        overlay_paths (tuple[Path, ...]): Rendered PNG paths.

    Returns:
        pa.Table: Typed overlay manifest.

    Raises:
        ValueError: A selected view lacks its rendered file.
    """
    prompt_map: dict[str, PromptRecord] = {
        prompt.base_example_id: prompt for prompt in selection.prompts
    }
    paths_by_sample: dict[str, Path] = {path.stem: path for path in overlay_paths}
    rows: list[dict[str, object]] = []
    for view in selection.views:
        path: Path | None = paths_by_sample.get(view.sample_id)
        if path is None:
            raise ValueError(f"selected overlay was not rendered: {view.sample_id}")
        prompt: PromptRecord = prompt_map[view.base_example_id]
        rows.append(
            {
                "sample_id": view.sample_id,
                "base_example_id": view.base_example_id,
                "physical_id": view.physical_id,
                "split": view.split.value,
                "provenance_stratum": prompt.provenance_stratum,
                "route": view.route,
                "view_kind": view.view_kind,
                "target_present": prompt.target_present,
                "prompt_text": prompt.prompt_text,
                "target_category_ids": list(prompt.target_category_ids),
                "target_width": len(prompt.target_category_ids),
                "source_names": list(selection.source_names_by_sample[view.sample_id]),
                "resolution_bucket": view.resolution_bucket,
                "patch_count": view.grid_height * view.grid_width,
                "coverage_tags": list(selection.tags_by_sample[view.sample_id]),
                "path": str(path.relative_to(stage)),
                "sha256": file_sha256(path),
            }
        )
    return pa.Table.from_pylist(rows, schema=OVERLAY_MANIFEST_SCHEMA)


def publish_posthoc_audit(
    corpus_dir: Path,
    output_dir: Path,
    images: tuple[CanonicalImage, ...],
) -> Path:
    """Publish a digest-bound audit beside an immutable canonical corpus.

    Args:
        corpus_dir (Path): Existing completed canonical corpus directory.
        output_dir (Path): Fresh sibling sidecar directory.
        images (tuple[CanonicalImage, ...]): Authenticated read-only source reload.

    Returns:
        Path: Published ``audit_manifest.json`` path.

    Raises:
        FileExistsError: An unrelated output already occupies ``output_dir``.
        RuntimeError: A selected native mask source is missing or unsafe.
        ValueError: Paths, corpus rows, overlay coverage, or labels are invalid.
    """
    if _is_within(output_dir, corpus_dir):
        raise ValueError("posthoc audit output must not be inside the corpus")
    manifest: dict[str, object] = verify_manifest(corpus_dir)
    corpus_manifest_path: Path = corpus_dir / "manifest.json"
    corpus_digest: str = file_sha256(corpus_manifest_path)
    if output_dir.exists():
        verify_posthoc_audit(corpus_dir, output_dir)
        return output_dir / "audit_manifest.json"
    restart_count: str = os.environ.get("SLURM_RESTART_COUNT", "0")
    stage: Path = output_dir.with_name(
        f".{output_dir.name}.incomplete.r{restart_count}.p{os.getpid()}"
    )
    stage.mkdir(parents=True, exist_ok=False)
    connection: duckdb.DuckDBPyConnection = _open_corpus_relations(corpus_dir, manifest)
    try:
        tables: AuditTables = build_audit_tables(connection)
        selection: OverlaySelection = select_overlay_records(connection)
    finally:
        connection.close()
    selected_physical_ids: set[str] = {view.physical_id for view in selection.views}
    mask_identity_before: dict[str, object] = mask_source_identity(
        images, selected_physical_ids
    )
    table_outputs: tuple[tuple[str, pa.Table], ...] = (
        ("view_composition.parquet", tables.view_composition),
        ("crop_all_negative.parquet", tables.crop_all_negative),
        ("naflex_geometry.parquet", tables.naflex_geometry),
        ("ignore_disagreement.parquet", tables.ignore_disagreement),
        ("high_resolution_diversity.parquet", tables.high_resolution_diversity),
    )
    files: list[dict[str, object]] = []
    for filename, table in table_outputs:
        path: Path = stage / filename
        _write_table_atomic(table, path)
        files.append(_file_entry(path, stage, table.num_rows))
    portable_path: Path = stage / "portable_inventory.json"
    _write_json_atomic(portable_path, portable_inventory(manifest))
    files.append(_file_entry(portable_path, stage, 1))
    overlay_paths: tuple[Path, ...] = write_selected_overlays(
        stage / "overlays",
        images,
        selection.prompts,
        selection.views,
    )
    mask_identity_after: dict[str, object] = mask_source_identity(
        images, selected_physical_ids
    )
    if mask_identity_after != mask_identity_before:
        raise ValueError("native mask sources changed during posthoc audit rendering")
    for overlay_path in overlay_paths:
        files.append(_file_entry(overlay_path, stage, 1))
    overlay_table: pa.Table = _overlay_manifest(stage, selection, overlay_paths)
    overlay_manifest_path: Path = stage / "overlay_manifest.parquet"
    _write_table_atomic(overlay_table, overlay_manifest_path)
    files.append(_file_entry(overlay_manifest_path, stage, overlay_table.num_rows))
    mask_snapshot: dict[str, object] = {
        "schema_version": MASK_SOURCE_SNAPSHOT_SCHEMA_VERSION,
        "scope": "selected_posthoc_overlay_physical_ids",
        "selected_physical_ids": sorted(selected_physical_ids),
        "identity": mask_identity_after,
    }
    mask_snapshot_path: Path = stage / MASK_SOURCE_SNAPSHOT_PATH
    _write_json_atomic(mask_snapshot_path, mask_snapshot)
    files.append(_file_entry(mask_snapshot_path, stage, 1))
    files.sort(key=lambda entry: str(entry["path"]))
    absolute_fields: tuple[str, ...] = _absolute_string_fields(manifest)
    audit_manifest: dict[str, object] = {
        "schema_version": POSTHOC_SCHEMA_VERSION,
        "corpus_manifest_sha256": corpus_digest,
        "corpus_schema_version": manifest.get("schema_version"),
        "portability": {
            "status": (
                "legacy_absolute_paths_present" if absolute_fields else "portable"
            ),
            "absolute_path_count": len(absolute_fields),
            "absolute_path_fields": list(absolute_fields),
            "portable_inventory_sha256": file_sha256(portable_path),
        },
        "source_reconstruction": {
            "mask_snapshot_path": MASK_SOURCE_SNAPSHOT_PATH,
            "mask_snapshot_sha256": file_sha256(mask_snapshot_path),
            "legacy_mask_digest_disclosure": LEGACY_MASK_DIGEST_DISCLOSURE,
            "current_mask_binding": CURRENT_MASK_BINDING_DISCLOSURE,
            "stored_token_label_binding": TOKEN_LABEL_BINDING_DISCLOSURE,
            "decoded_rgb_binding": RGB_BINDING_DISCLOSURE,
        },
        "overlay_coverage": {
            "required": list(selection.required_cases),
            "realized": sorted(
                tag for tags in selection.tags_by_sample.values() for tag in tags
            ),
            "selected_samples": len(selection.views),
            "human_signoff": "pending",
        },
        "files": files,
    }
    _write_json_atomic(stage / "audit_manifest.json", audit_manifest)
    stage.rename(output_dir)
    return output_dir / "audit_manifest.json"


def verify_posthoc_audit(
    corpus_dir: Path,
    audit_dir: Path,
) -> dict[str, object]:
    """Verify the sidecar schema, upstream identity, and every file digest.

    Args:
        corpus_dir (Path): Canonical corpus root.
        audit_dir (Path): Completed sibling audit root.

    Returns:
        dict[str, object]: Parsed audit manifest.

    Raises:
        FileNotFoundError: A canonical corpus file is missing.
        ValueError: Schema, upstream digest, path safety, or file digest fails.
    """
    if _is_within(audit_dir, corpus_dir):
        raise ValueError("posthoc audit must remain outside the corpus")
    corpus_manifest: dict[str, object] = verify_manifest(corpus_dir)
    manifest_path: Path = audit_dir / "audit_manifest.json"
    if manifest_path.is_symlink():
        raise ValueError("posthoc audit manifest must not be a symbolic link")
    manifest: dict[str, object] = _read_json_object(
        manifest_path, "posthoc audit manifest"
    )
    if set(manifest) != {
        "schema_version",
        "corpus_manifest_sha256",
        "corpus_schema_version",
        "portability",
        "source_reconstruction",
        "overlay_coverage",
        "files",
    }:
        raise ValueError("posthoc audit manifest fields are malformed")
    if manifest.get("schema_version") != POSTHOC_SCHEMA_VERSION:
        raise ValueError("unknown M4.0 posthoc audit schema")
    expected_corpus_digest: str = file_sha256(corpus_dir / "manifest.json")
    if manifest.get("corpus_manifest_sha256") != expected_corpus_digest:
        raise ValueError("posthoc audit belongs to a different M4.0 corpus")
    if manifest.get("corpus_schema_version") != corpus_manifest.get("schema_version"):
        raise ValueError("posthoc audit corpus schema differs from canonical corpus")
    file_entries: dict[str, dict[str, object]] = _verify_file_inventory(
        audit_dir, manifest.get("files")
    )
    _verify_table_schemas(audit_dir)
    _verify_portability(corpus_manifest, audit_dir, manifest)
    selected_physical_ids: set[str] = _verify_overlay_correspondence(
        corpus_dir,
        corpus_manifest,
        audit_dir,
        manifest,
        file_entries,
    )
    _verify_mask_snapshot(audit_dir, manifest, selected_physical_ids)
    return manifest


def write_signoff(
    corpus_dir: Path,
    audit_dir: Path,
    output_path: Path,
    *,
    decision: str,
    reviewer: str,
    notes: str,
    reviewed_at: str | None = None,
) -> Path:
    """Write a separate immutable human attestation for one exact audit.

    Args:
        corpus_dir (Path): Canonical corpus root.
        audit_dir (Path): Verified posthoc audit root.
        output_path (Path): Fresh attestation path outside the corpus.
        decision (str): ``approved`` or ``rejected``.
        reviewer (str): Human reviewer identity.
        notes (str): Review notes, possibly empty.
        reviewed_at (str | None): Optional ISO timestamp override for tests.

    Returns:
        Path: Written attestation path.

    Raises:
        FileExistsError: The attestation already exists.
        OSError: Atomic publication fails for another filesystem reason.
        ValueError: Decision/reviewer/path or either bound artifact is invalid.
    """
    if decision not in {"approved", "rejected"}:
        raise ValueError("signoff decision must be approved or rejected")
    if not reviewer.strip():
        raise ValueError("signoff reviewer must be non-empty")
    if _is_within(output_path, corpus_dir):
        raise ValueError("signoff must not mutate the corpus")
    if _is_within(output_path, audit_dir):
        raise ValueError("signoff must remain separate from the immutable audit")
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite signoff: {output_path}")
    verify_posthoc_audit(corpus_dir, audit_dir)
    timestamp: str = reviewed_at or datetime.now(timezone.utc).isoformat()
    attestation: dict[str, object] = {
        "schema_version": SIGNOFF_SCHEMA_VERSION,
        "corpus_manifest_sha256": file_sha256(corpus_dir / "manifest.json"),
        "audit_manifest_sha256": file_sha256(audit_dir / "audit_manifest.json"),
        "decision": decision,
        "reviewer": reviewer.strip(),
        "reviewed_at": timestamp,
        "notes": notes,
    }
    try:
        _write_json_atomic_no_clobber(output_path, attestation)
    except FileExistsError as error:
        raise FileExistsError(
            f"refusing to overwrite signoff: {output_path}"
        ) from error
    return output_path
