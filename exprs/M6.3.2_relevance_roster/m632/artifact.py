# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Canonical and atomic publication of the M6.3.2 roster bundle."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pyarrow as pa
import pyarrow.parquet as pq

from .schema import (
    ContextIdentity,
    HISTORICAL_POLICY_VERSION,
    MANIFEST_SCHEMA_VERSION,
    POLICY_VERSION,
    ROSTER_SCHEMA_VERSION,
    RosterRow,
    TRAINING_BANDS,
    VALIDATION_CORE_BANDS,
    VALIDATION_POLICY_VERSION,
)
from .views import compute_validation_view_diagnostics, compute_view_diagnostics

ROSTER_FILENAME: str = "roster.parquet"
MANIFEST_FILENAME: str = "manifest.json"

ROSTER_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        ("schema_version", pa.string()),
        ("context_id", pa.string()),
        ("question", pa.string()),
        ("choice_labels", pa.list_(pa.string())),
        ("choice_texts", pa.list_(pa.string())),
        ("gold_label", pa.string()),
        ("physical_video_namespace", pa.string()),
        ("physical_video_key", pa.string()),
        ("media_path", pa.string()),
        ("media_sha256", pa.string()),
        ("media_locator_json", pa.string()),
        ("m720_membership_band", pa.string()),
        ("source_dataset", pa.string()),
        ("m721_source_row_sha256", pa.string()),
        ("duration_seconds", pa.float64()),
        ("frame_width", pa.int64()),
        ("frame_height", pa.int64()),
        ("m721_evaluation_id", pa.string()),
        ("m721_dense_mask_sha256", pa.string()),
        ("m721_option_logits", pa.list_(pa.float64())),
        ("muse_source", pa.string()),
        ("muse_source_sample_id", pa.string()),
        ("muse_question_sha256", pa.string()),
        ("muse_category", pa.string()),
        ("muse_subtype", pa.string()),
        ("temporal_target_policy", pa.string()),
        ("m62_label_tier", pa.string()),
        ("m62_proposal_id", pa.string()),
        (
            "canonical_ranges",
            pa.list_(
                pa.struct(
                    [
                        ("start_seconds", pa.float64()),
                        ("end_seconds", pa.float64()),
                        ("range_id", pa.string()),
                    ]
                )
            ),
        ),
        ("question_only_answerable", pa.bool_()),
        ("selected_footage_sufficient", pa.bool_()),
        ("complement_passed_necessity", pa.bool_()),
        ("temporal_s", pa.bool_()),
        ("temporal_l", pa.bool_()),
        ("all_s", pa.bool_()),
        ("all_l", pa.bool_()),
        ("temporal_as_is", pa.bool_()),
        ("all_as_is", pa.bool_()),
    ]
)


@dataclass(frozen=True)
class InputBinding:
    """One exact authenticated source artifact.

    Attributes:
        logical_name (str): Stable source role.
        schema_version (str): Exact source wire schema.
        path (str): Absolute source path for provenance.
        sha256 (str): Exact artifact digest.
        row_count (int): Authenticated source row count.
        semantic_sha256 (str | None): Optional producer-level semantic digest
            not implied by the artifact-file bytes.
    """

    logical_name: str
    schema_version: str
    path: str
    sha256: str
    row_count: int
    semantic_sha256: str | None = None

    def payload(self) -> dict[str, object]:
        """Return the canonical JSON representation.

        Returns:
            dict[str, object]: Serializable source binding.
        """
        return {
            "logical_name": self.logical_name,
            "schema_version": self.schema_version,
            "path": self.path,
            "sha256": self.sha256,
            "row_count": self.row_count,
            "semantic_sha256": self.semantic_sha256,
        }


def canonical_json(value: object) -> str:
    """Serialize JSON deterministically and compactly.

    Args:
        value (object): JSON-compatible value.

    Returns:
        str: Canonical JSON text.
    """
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def file_sha256(path: Path) -> str:
    """Hash a regular file in bounded chunks.

    Args:
        path (Path): Input file.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _arrow_table(rows: Sequence[RosterRow]) -> pa.Table:
    """Flatten typed roster rows into the versioned Parquet schema.

    Args:
        rows (Sequence[RosterRow]): Fully assigned roster rows.

    Returns:
        pa.Table: Deterministically ordered Arrow table.
    """
    payloads: list[dict[str, object]] = []
    for row in sorted(rows, key=lambda item: item.m720.identity.context_id):
        identity: ContextIdentity = row.m720.identity
        payloads.append(
            {
                "schema_version": ROSTER_SCHEMA_VERSION,
                "context_id": identity.context_id,
                "question": identity.question,
                "choice_labels": list(identity.choice_labels),
                "choice_texts": list(identity.choice_texts),
                "gold_label": identity.gold_label,
                "physical_video_namespace": identity.physical_video_namespace,
                "physical_video_key": identity.physical_video_key,
                "media_path": identity.media_path,
                "media_sha256": identity.media_sha256,
                "media_locator_json": identity.media_locator_json,
                "m720_membership_band": row.m720.membership_band,
                "source_dataset": row.m720.source_dataset,
                "m721_source_row_sha256": row.m720.source_row_sha256,
                # The M6.2 compact export defines ranges on the video-stream
                # clock. Prefer its duration for the same timestamp-validation
                # boundary; legacy v3 rows retain the M7.2 value.
                "duration_seconds": (
                    row.m62.duration_seconds
                    if row.m62 is not None and row.m62.duration_seconds is not None
                    else row.m720.duration_seconds
                ),
                "frame_width": row.m720.frame_width,
                "frame_height": row.m720.frame_height,
                "m721_evaluation_id": row.m721.evaluation_id,
                "m721_dense_mask_sha256": row.m721.mask_sha256,
                "m721_option_logits": list(row.m721.option_logits),
                "muse_source": row.route.source,
                "muse_source_sample_id": row.route.source_sample_id,
                "muse_question_sha256": row.route.question_sha256,
                "muse_category": row.route.category,
                "muse_subtype": row.route.subtype,
                "temporal_target_policy": row.temporal_target_policy,
                "m62_label_tier": (row.m62.label_tier if row.m62 is not None else None),
                "m62_proposal_id": (
                    row.m62.proposal_id if row.m62 is not None else None
                ),
                "canonical_ranges": [
                    {
                        "start_seconds": temporal_range.start_seconds,
                        "end_seconds": temporal_range.end_seconds,
                        "range_id": temporal_range.range_id,
                    }
                    for temporal_range in (
                        row.m62.canonical_ranges if row.m62 is not None else ()
                    )
                ],
                "question_only_answerable": (
                    row.m62.question_only_answerable if row.m62 is not None else None
                ),
                "selected_footage_sufficient": (
                    row.m62.selected_footage_sufficient if row.m62 is not None else None
                ),
                "complement_passed_necessity": (
                    row.m62.complement_passed_necessity if row.m62 is not None else None
                ),
                "temporal_s": row.temporal_s,
                "temporal_l": row.temporal_l,
                "all_s": row.all_s,
                "all_l": row.all_l,
                "temporal_as_is": row.temporal_as_is,
                "all_as_is": row.all_as_is,
            }
        )
    return pa.Table.from_pylist(payloads, schema=ROSTER_ARROW_SCHEMA)


def publish_roster(
    destination: Path,
    rows: Sequence[RosterRow],
    *,
    policy_version: str,
    inputs: Sequence[InputBinding],
    view_diagnostics: Mapping[str, Mapping[str, int]],
    exclusion_counts: Mapping[str, int],
    staging_token: str,
    reviewed_decoder_exclusions: Sequence[Mapping[str, str]] = (),
    incremental_replay: Mapping[str, object] | None = None,
) -> Path:
    """Atomically publish canonical Parquet and manifest files.

    Args:
        destination (Path): Final bundle directory.
        rows (Sequence[RosterRow]): Assigned eligible rows.
        policy_version (str): Explicit training or validation policy.
        inputs (Sequence[InputBinding]): Exact authenticated inputs.
        view_diagnostics (Mapping[str, Mapping[str, int]]): Prefix cutoffs.
        exclusion_counts (Mapping[str, int]): Eligibility exclusion counts.
        staging_token (str): Restart-scoped safe staging suffix.
        reviewed_decoder_exclusions (Sequence[Mapping[str, str]]): Exact
            context/media pairs removed after decoder-contract review.
        incremental_replay (Mapping[str, object] | None): Optional authenticated
            previous-roster identity and replay retention/exclusion diagnostics.

    Returns:
        Path: Published bundle directory.

    Raises:
        FileExistsError: Destination or staging path already exists.
        ValueError: Rows, inputs, or staging token are invalid.
    """
    if destination.exists():
        raise FileExistsError(f"roster destination already exists: {destination}")
    if not staging_token or "/" in staging_token or staging_token in {".", ".."}:
        raise ValueError("staging_token must be one safe path component")
    context_ids: list[str] = [row.m720.identity.context_id for row in rows]
    if len(set(context_ids)) != len(context_ids):
        raise ValueError("published roster repeats a context")
    if len(inputs) != 4 or {item.logical_name for item in inputs} != {
        "m62",
        "muse_routes",
        "m720",
        "m721",
    }:
        raise ValueError(
            "publication requires m62, Muse routes, m720, and m721 bindings"
        )
    try:
        no_temporal_available: object = view_diagnostics["all"]["no_temporal_available"]
    except KeyError as error:
        raise ValueError("view diagnostics are incomplete") from error
    if type(no_temporal_available) is not int:
        raise ValueError("view diagnostics no_temporal inventory is invalid")
    if policy_version not in {POLICY_VERSION, VALIDATION_POLICY_VERSION}:
        raise ValueError("roster publication policy is unsupported")
    validation_core: bool = policy_version == VALIDATION_POLICY_VERSION
    membership_bands: set[str] = {row.m720.membership_band for row in rows}
    if (
        not membership_bands
        or (validation_core and membership_bands != set(VALIDATION_CORE_BANDS))
        or (not validation_core and not membership_bands <= set(TRAINING_BANDS))
    ):
        raise ValueError("published roster bands differ from its policy")
    canonical_view_diagnostics: dict[str, dict[str, int]] = (
        compute_validation_view_diagnostics(
            rows,
            no_temporal_available=cast(int, no_temporal_available),
        )
        if validation_core
        else compute_view_diagnostics(
            rows,
            no_temporal_available=cast(int, no_temporal_available),
        )
    )
    if view_diagnostics != canonical_view_diagnostics:
        raise ValueError("view diagnostics differ from published rows")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage: Path = destination.with_name(
        f".{destination.name}.incomplete.{staging_token}"
    )
    stage.mkdir(parents=False, exist_ok=False)
    roster_path: Path = stage / ROSTER_FILENAME
    manifest_path: Path = stage / MANIFEST_FILENAME
    try:
        table: pa.Table = _arrow_table(rows)
        pq.write_table(table, roster_path, compression="zstd")
        roster_digest: str = file_sha256(roster_path)
        category_counts: Counter[str] = Counter(row.route.category for row in rows)
        tier_counts: Counter[str] = Counter(
            row.m62.label_tier if row.m62 is not None else "not_applicable"
            for row in rows
        )
        band_counts: Counter[str] = Counter(row.m720.membership_band for row in rows)
        manifest: dict[str, object] = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "roster_schema_version": ROSTER_SCHEMA_VERSION,
            "policy_version": policy_version,
            "m62_snapshot_complete": False,
            "inputs": [
                item.payload() for item in sorted(inputs, key=lambda x: x.logical_name)
            ],
            "eligibility": {
                "retained": len(rows),
                "exclusions": dict(sorted(exclusion_counts.items())),
            },
            "reviewed_decoder_exclusions": [
                dict(sorted(item.items())) for item in reviewed_decoder_exclusions
            ],
            "view_cutoffs": {
                key: dict(sorted(value.items()))
                for key, value in sorted(canonical_view_diagnostics.items())
            },
            "diagnostic_marginals": {
                "category": dict(sorted(category_counts.items())),
                "label_tier": dict(sorted(tier_counts.items())),
                "m720_band": dict(sorted(band_counts.items())),
            },
            "output": {
                "filename": ROSTER_FILENAME,
                "row_count": len(rows),
                "size_bytes": roster_path.stat().st_size,
                "sha256": roster_digest,
                "ordering": "context_id ascending",
            },
        }
        if incremental_replay is not None:
            manifest["incremental_replay"] = dict(incremental_replay)
        manifest_path.write_bytes((canonical_json(manifest) + "\n").encode("utf-8"))
        os.replace(stage, destination)
    except BaseException:
        # Preserve the incomplete directory as explicit crash evidence. A retry
        # with the same restart token fails instead of mutating partial bytes.
        raise
    return destination.resolve()


def load_roster(
    path: Path, *, expected_manifest_sha256: str | None = None
) -> tuple[dict[str, object], pa.Table]:
    """Authenticate and load one published roster bundle.

    Args:
        path (Path): Bundle directory.
        expected_manifest_sha256 (str | None): Optional externally trusted
            digest of the exact manifest bytes.

    Returns:
        tuple[dict[str, object], pa.Table]: Manifest and roster table.

    Raises:
        FileNotFoundError: Required files are absent.
        ValueError: Canonical bytes, schemas, digest, size, or counts differ.
    """
    if path.is_symlink() or not path.is_dir():
        raise ValueError("roster bundle must be a real directory")
    members: set[str] = {member.name for member in path.iterdir()}
    if members != {MANIFEST_FILENAME, ROSTER_FILENAME}:
        raise ValueError("roster bundle membership differs")
    if any(member.is_symlink() or not member.is_file() for member in path.iterdir()):
        raise ValueError("roster bundle contains a non-regular member")
    manifest_path: Path = path / MANIFEST_FILENAME
    roster_path: Path = path / ROSTER_FILENAME
    if not manifest_path.is_file() or not roster_path.is_file():
        raise FileNotFoundError(f"incomplete M6.3.2 roster bundle: {path}")
    raw: bytes = manifest_path.read_bytes()
    manifest_digest: str = hashlib.sha256(raw).hexdigest()
    if (
        expected_manifest_sha256 is not None
        and manifest_digest != expected_manifest_sha256
    ):
        raise ValueError("roster manifest digest differs from the trusted digest")
    value: object = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("roster manifest must be an object")
    manifest: dict[str, object] = cast(dict[str, object], value)
    if raw != (canonical_json(manifest) + "\n").encode("utf-8"):
        raise ValueError("roster manifest is not canonical JSON")
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("unsupported M6.3.2 bundle schema")
    if manifest.get("roster_schema_version") != ROSTER_SCHEMA_VERSION:
        raise ValueError("unsupported M6.3.2 roster schema")
    if manifest.get("policy_version") not in {
        POLICY_VERSION,
        HISTORICAL_POLICY_VERSION,
        VALIDATION_POLICY_VERSION,
    }:
        raise ValueError("unsupported M6.3.2 roster policy")
    if manifest.get("m62_snapshot_complete") is not False:
        raise ValueError("M6.3.2 roster must remain as-is only")
    inputs_value: object = manifest.get("inputs")
    if not isinstance(inputs_value, list) or len(inputs_value) != 4:
        raise ValueError("roster input bindings are malformed")
    input_roles: set[object] = {
        item.get("logical_name") for item in inputs_value if isinstance(item, dict)
    }
    if input_roles != {"m62", "muse_routes", "m720", "m721"}:
        raise ValueError("roster input roles differ")
    output_value: object = manifest.get("output")
    if not isinstance(output_value, dict):
        raise ValueError("roster output identity is malformed")
    output: dict[str, object] = cast(dict[str, object], output_value)
    if output.get("filename") != ROSTER_FILENAME:
        raise ValueError("roster filename differs")
    if output.get("size_bytes") != roster_path.stat().st_size:
        raise ValueError("roster size differs")
    if output.get("sha256") != file_sha256(roster_path):
        raise ValueError("roster digest differs")
    table: pa.Table = pq.read_table(roster_path)
    if output.get("row_count") != table.num_rows:
        raise ValueError("roster row count differs")
    if table.schema != ROSTER_ARROW_SCHEMA:
        raise ValueError("roster Arrow schema differs")
    versions: set[object] = set(table.column("schema_version").to_pylist())
    if versions != {ROSTER_SCHEMA_VERSION} and not (
        table.num_rows == 0 and not versions
    ):
        raise ValueError("roster rows have an unsupported schema")
    return manifest, table
