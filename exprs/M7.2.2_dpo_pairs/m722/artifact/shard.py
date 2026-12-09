# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Write and validate one atomic thin-pair shard.

Workers are the only stage that parse pair rows. The finalizer later reads the
small manifest and hashes ``pairs.parquet`` without scanning its rows.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast, Final, TypeAlias

import pyarrow as pa
import pyarrow.parquet as pq
from m721.artifact.completion import CompletionIndex, CompletionRecord  # noqa: E402
from m721.artifact.rows import canonical_json  # noqa: E402
from m722.selector import (  # noqa: E402
    LabelSource,
    PAIR_EDGE_SCHEMA_VERSION,
    PairEdge,
    PairQuota,
    PairTier,
    PairTolerances,
)

PAIR_SHARD_SCHEMA_VERSION: Final[str] = "m7.2.2-thin-pair-shard-v2"
PAIR_SHARD_MANIFEST_FILENAME: Final[str] = "manifest.json"
PAIRS_FILENAME: Final[str] = "pairs.parquet"
LABEL_SOURCES: Final[tuple[LabelSource, ...]] = (
    "ground_truth",
    "qwen9b_teacher",
)
LOGICAL_VIEWS: Final[tuple[str, ...]] = (
    "ground_truth__all",
    "ground_truth__dense_correct",
    "qwen9b_teacher__all",
    "qwen9b_teacher__dense_correct",
)
PAIR_SORT_ORDER: Final[tuple[str, ...]] = (
    "context_id",
    "label_source",
    "pair_rank",
    "pair_id",
)
PAIR_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("context_id", pa.string(), nullable=False),
        pa.field("label_source", pa.string(), nullable=False),
        pa.field("pair_rank", pa.int16(), nullable=False),
        pa.field("pair_id", pa.string(), nullable=False),
        pa.field("chosen_evaluation_id", pa.string(), nullable=False),
        pa.field("rejected_evaluation_id", pa.string(), nullable=False),
        pa.field("pair_bucket", pa.string(), nullable=False),
        pa.field("dense_answer_correct", pa.bool_(), nullable=False),
    ]
)

_PAIR_BUCKETS: Final[frozenset[str]] = frozenset(
    {"near_cost_identity", "local_pareto", "wide_dominance"}
)
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")

JsonObject: TypeAlias = dict[str, object]


def writer_settings() -> JsonObject:
    """Return every setting that can affect Parquet bytes.

    Returns:
        JsonObject: Frozen writer settings.
    """
    return {
        "compression": "zstd",
        "compression_level": 3,
        "data_page_version": "1.0",
        "parquet_version": "2.6",
        "row_group_size": 65536,
        "sort_order": list(PAIR_SORT_ORDER),
        "store_schema": True,
        "use_dictionary": False,
        "write_statistics": False,
    }


def _writer_contract(pyarrow_version: str) -> JsonObject:
    """Return the runtime version plus fixed writer settings.

    Args:
        pyarrow_version (str): Writer library version to record.

    Returns:
        JsonObject: Exact writer contract recorded in manifests.
    """
    return {"pyarrow_version": pyarrow_version, "settings": writer_settings()}


def selector_config(quota: PairQuota, tolerances: PairTolerances) -> JsonObject:
    """Serialize every selector knob that can change pair output.

    Args:
        quota (PairQuota): Per-context bucket caps.
        tolerances (PairTolerances): Pair eligibility boundaries.

    Returns:
        JsonObject: Canonical selector lineage.
    """
    return {
        "pair_edge_schema_version": PAIR_EDGE_SCHEMA_VERSION,
        "quota": {
            "near_cost_identity": quota.near_cost_identity,
            "local_pareto": quota.local_pareto,
            "wide_dominance": quota.wide_dominance,
        },
        "tolerances": {
            # PairTolerances intentionally accepts ordinary numeric inputs.  Cast
            # here so an integer-valued configuration still has one canonical
            # JSON representation that the strict parser can round-trip.
            "near_cost_fraction": float(tolerances.near_cost_fraction),
            "local_cost_fraction": float(tolerances.local_cost_fraction),
            "wide_cost_fraction": float(tolerances.wide_cost_fraction),
            "wide_quality_gap": float(tolerances.wide_quality_gap),
            "quality_epsilon": float(tolerances.quality_epsilon),
        },
    }


def sha256_file(path: Path) -> str:
    """Hash one regular file in bounded chunks.

    Args:
        path (Path): File to hash.

    Returns:
        str: Lowercase SHA-256 digest.

    Raises:
        ValueError: If ``path`` is not a regular non-symlink file.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file: {path}")
    digest: hashlib._Hash = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
    """Hash bytes.

    Args:
        value (bytes): Bytes to hash.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    return hashlib.sha256(value).hexdigest()


def _ordered_ids_sha256(values: Sequence[str]) -> str:
    """Hash ordered IDs with explicit length framing.

    Args:
        values (Sequence[str]): IDs in durable row order.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    digest: hashlib._Hash = hashlib.sha256()
    digest.update(len(values).to_bytes(8, "big"))
    for value in values:
        encoded: bytes = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _require_sha256(value: object, field: str) -> str:
    """Parse one lowercase SHA-256.

    Args:
        value (object): Untrusted scalar.
        field (str): Diagnostic name.

    Returns:
        str: Validated digest.

    Raises:
        ValueError: If the digest is malformed.
    """
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256")
    return value


def _require_text(value: object, field: str) -> str:
    """Parse nonempty text.

    Args:
        value (object): Untrusted scalar.
        field (str): Diagnostic name.

    Returns:
        str: Validated text.

    Raises:
        ValueError: If the value is not nonempty text.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be nonempty text")
    return value


def _require_int(value: object, field: str, *, positive: bool = False) -> int:
    """Parse a nonnegative or positive integer excluding Boolean.

    Args:
        value (object): Untrusted scalar.
        field (str): Diagnostic name.
        positive (bool): Require a value greater than zero.

    Returns:
        int: Validated integer.

    Raises:
        ValueError: If the value violates the requested range.
    """
    minimum: int = 1 if positive else 0
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be {'positive' if positive else 'nonnegative'}")
    return value


def _exact_object(value: object, fields: set[str], name: str) -> JsonObject:
    """Require one JSON object with exact keys.

    Args:
        value (object): Untrusted decoded value.
        fields (set[str]): Required keys.
        name (str): Diagnostic name.

    Returns:
        JsonObject: Narrowed object.

    Raises:
        ValueError: If object shape differs.
    """
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{name} fields differ from schema")
    return cast(JsonObject, value)


def _count_mapping(value: object, keys: Sequence[str], name: str) -> dict[str, int]:
    """Parse an exact nonnegative count mapping.

    Args:
        value (object): Untrusted decoded value.
        keys (Sequence[str]): Required keys.
        name (str): Diagnostic name.

    Returns:
        dict[str, int]: Validated counts.

    Raises:
        ValueError: If keys or values differ.
    """
    payload: JsonObject = _exact_object(value, set(keys), name)
    return {key: _require_int(payload[key], f"{name}.{key}") for key in keys}


def _validate_selector_config(value: object) -> JsonObject:
    """Validate and return canonical selector lineage.

    Args:
        value (object): Untrusted decoded configuration.

    Returns:
        JsonObject: Canonical configuration.

    Raises:
        ValueError: If fields, types, schema, or ranges differ.
    """
    config: JsonObject = _exact_object(
        value,
        {"pair_edge_schema_version", "quota", "tolerances"},
        "selector config",
    )
    quota_raw: JsonObject = _exact_object(
        config["quota"],
        {"near_cost_identity", "local_pareto", "wide_dominance"},
        "selector quota",
    )
    tolerance_raw: JsonObject = _exact_object(
        config["tolerances"],
        {
            "near_cost_fraction",
            "local_cost_fraction",
            "wide_cost_fraction",
            "wide_quality_gap",
            "quality_epsilon",
        },
        "selector tolerances",
    )
    if config["pair_edge_schema_version"] != PAIR_EDGE_SCHEMA_VERSION:
        raise ValueError("selector pair-edge schema differs")
    quota: PairQuota = PairQuota(
        *(
            _require_int(quota_raw[key], key)
            for key in (
                "near_cost_identity",
                "local_pareto",
                "wide_dominance",
            )
        )
    )
    tolerance_values: list[float] = []
    for key in (
        "near_cost_fraction",
        "local_cost_fraction",
        "wide_cost_fraction",
        "wide_quality_gap",
        "quality_epsilon",
    ):
        item: object = tolerance_raw[key]
        if type(item) is not float:
            raise ValueError(f"{key} must be a JSON float")
        tolerance_values.append(item)
    tolerances: PairTolerances = PairTolerances(*tolerance_values)
    expected: JsonObject = selector_config(quota, tolerances)
    if canonical_json(config) != canonical_json(expected):
        raise ValueError("selector config is noncanonical")
    return expected


@dataclass(frozen=True)
class PairShardManifest:
    """Small authenticated index beside one Parquet payload.

    Attributes:
        source_completion_sha256 (str): Semantic M7.2.1 completion identity.
        source_completion_file_sha256 (str): Exact M7.2.1 completion bytes.
        source_shard_index (int): Source completion position.
        source_shard_id (str): Source shard identity.
        source_manifest_sha256 (str): Exact source manifest bytes.
        source_content_sha256 (str): Canonical source payload identity.
        selector (JsonObject): Exact selector configuration.
        pyarrow_version (str): PyArrow version used to write the payload.
        payload_sha256 (str): Exact Parquet digest.
        payload_size_bytes (int): Exact Parquet size.
        pair_count (int): Number of stored edges.
        ordered_pair_ids_sha256 (str): Ordered semantic pair-ID digest.
        label_pair_counts (Mapping[str, int]): Counts for two label sources.
        logical_view_pair_counts (Mapping[str, int]): Counts for four views.
    """

    source_completion_sha256: str
    source_completion_file_sha256: str
    source_shard_index: int
    source_shard_id: str
    source_manifest_sha256: str
    source_content_sha256: str
    selector: JsonObject
    pyarrow_version: str
    payload_sha256: str
    payload_size_bytes: int
    pair_count: int
    ordered_pair_ids_sha256: str
    label_pair_counts: Mapping[str, int]
    logical_view_pair_counts: Mapping[str, int]

    def to_dict(self) -> JsonObject:
        """Serialize the manifest.

        Returns:
            JsonObject: Canonical JSON-compatible fields.
        """
        return {
            "schema_version": PAIR_SHARD_SCHEMA_VERSION,
            "source": {
                "completion_sha256": self.source_completion_sha256,
                "completion_file_sha256": self.source_completion_file_sha256,
                "shard_index": self.source_shard_index,
                "shard_id": self.source_shard_id,
                "manifest_sha256": self.source_manifest_sha256,
                "content_sha256": self.source_content_sha256,
            },
            "selector": self.selector,
            "payload": {
                "filename": PAIRS_FILENAME,
                "sha256": self.payload_sha256,
                "size_bytes": self.payload_size_bytes,
                "pair_count": self.pair_count,
                "ordered_pair_ids_sha256": self.ordered_pair_ids_sha256,
                "writer": _writer_contract(self.pyarrow_version),
            },
            "counts": {
                "by_label_source": dict(self.label_pair_counts),
                "by_logical_view": dict(self.logical_view_pair_counts),
            },
        }

    @classmethod
    def from_dict(cls, value: object) -> PairShardManifest:
        """Parse one exact manifest.

        Args:
            value (object): Untrusted decoded JSON.

        Returns:
            PairShardManifest: Validated manifest.

        Raises:
            ValueError: If schema, lineage, writer, digests, or counts differ.
        """
        root: JsonObject = _exact_object(
            value,
            {"schema_version", "source", "selector", "payload", "counts"},
            "manifest",
        )
        if root["schema_version"] != PAIR_SHARD_SCHEMA_VERSION:
            raise ValueError("pair shard schema version is unsupported")
        source: JsonObject = _exact_object(
            root["source"],
            {
                "completion_sha256",
                "completion_file_sha256",
                "shard_index",
                "shard_id",
                "manifest_sha256",
                "content_sha256",
            },
            "manifest source",
        )
        payload: JsonObject = _exact_object(
            root["payload"],
            {
                "filename",
                "sha256",
                "size_bytes",
                "pair_count",
                "ordered_pair_ids_sha256",
                "writer",
            },
            "manifest payload",
        )
        counts: JsonObject = _exact_object(
            root["counts"],
            {"by_label_source", "by_logical_view"},
            "manifest counts",
        )
        writer: JsonObject = _exact_object(
            payload["writer"], {"pyarrow_version", "settings"}, "payload writer"
        )
        if (
            payload["filename"] != PAIRS_FILENAME
            or writer["settings"] != writer_settings()
        ):
            raise ValueError("pair payload writer contract differs")
        labels: dict[str, int] = _count_mapping(
            counts["by_label_source"], LABEL_SOURCES, "label counts"
        )
        views: dict[str, int] = _count_mapping(
            counts["by_logical_view"], LOGICAL_VIEWS, "logical view counts"
        )
        pair_count: int = _require_int(payload["pair_count"], "pair_count")
        if (
            sum(labels.values()) != pair_count
            or views["ground_truth__all"] != labels["ground_truth"]
            or views["qwen9b_teacher__all"] != labels["qwen9b_teacher"]
            or views["ground_truth__dense_correct"] > labels["ground_truth"]
            or views["qwen9b_teacher__dense_correct"] > labels["qwen9b_teacher"]
        ):
            raise ValueError("pair counts are internally inconsistent")
        return cls(
            source_completion_sha256=_require_sha256(
                source["completion_sha256"], "source completion"
            ),
            source_completion_file_sha256=_require_sha256(
                source["completion_file_sha256"], "source completion file"
            ),
            source_shard_index=_require_int(
                source["shard_index"], "source shard index"
            ),
            source_shard_id=_require_text(source["shard_id"], "source shard ID"),
            source_manifest_sha256=_require_sha256(
                source["manifest_sha256"], "source manifest"
            ),
            source_content_sha256=_require_sha256(
                source["content_sha256"], "source content"
            ),
            selector=_validate_selector_config(root["selector"]),
            pyarrow_version=_require_text(
                writer["pyarrow_version"], "writer PyArrow version"
            ),
            payload_sha256=_require_sha256(payload["sha256"], "payload"),
            payload_size_bytes=_require_int(
                payload["size_bytes"], "payload size", positive=True
            ),
            pair_count=pair_count,
            ordered_pair_ids_sha256=_require_sha256(
                payload["ordered_pair_ids_sha256"], "ordered pair IDs"
            ),
            label_pair_counts=labels,
            logical_view_pair_counts=views,
        )


@dataclass(frozen=True)
class ValidatedPairShard:
    """Validated bundle metadata and optional parsed rows.

    Attributes:
        path (Path): Bundle directory.
        manifest (PairShardManifest): Strict manifest.
        manifest_sha256 (str): Exact manifest bytes.
        edges (tuple[PairEdge, ...] | None): Rows for deep worker validation.
    """

    path: Path
    manifest: PairShardManifest
    manifest_sha256: str
    edges: tuple[PairEdge, ...] | None


def _source_lineage(
    completion: CompletionIndex, record: CompletionRecord
) -> tuple[object, ...]:
    """Return and validate expected source lineage.

    Args:
        completion (CompletionIndex): Parsed M7.2.1 completion.
        record (CompletionRecord): One owned source record.

    Returns:
        tuple[object, ...]: Exact lineage in manifest order.

    Raises:
        ValueError: If the record is not owned by the completion.
    """
    if (
        record.shard_index < 0
        or record.shard_index >= len(completion.records)
        or completion.records[record.shard_index] != record
    ):
        raise ValueError("source record is not owned by the completion")
    return (
        completion.completion_sha256,
        sha256_file(completion.path),
        record.shard_index,
        record.shard_id,
        record.manifest_sha256,
        record.content_sha256,
    )


def _manifest_lineage(manifest: PairShardManifest) -> tuple[object, ...]:
    """Return observed source lineage in comparison order.

    Args:
        manifest (PairShardManifest): Pair manifest.

    Returns:
        tuple[object, ...]: Observed lineage.
    """
    return (
        manifest.source_completion_sha256,
        manifest.source_completion_file_sha256,
        manifest.source_shard_index,
        manifest.source_shard_id,
        manifest.source_manifest_sha256,
        manifest.source_content_sha256,
    )


def _edge_id(edge: PairEdge) -> str:
    """Recompute one versioned pair ID.

    Args:
        edge (PairEdge): Thin edge.

    Returns:
        str: Expected digest.
    """
    identity: JsonObject = {
        "schema_version": PAIR_EDGE_SCHEMA_VERSION,
        "label_source": edge.label_source,
        "context_id": edge.context_id,
        "pair_bucket": edge.pair_bucket,
        "chosen_evaluation_id": edge.chosen_evaluation_id,
        "rejected_evaluation_id": edge.rejected_evaluation_id,
    }
    return _sha256_bytes(canonical_json(identity).encode("utf-8"))


def _canonical_edges(
    edges: Sequence[PairEdge], quota: PairQuota
) -> tuple[PairEdge, ...]:
    """Validate and sort edges for storage.

    Args:
        edges (Sequence[PairEdge]): Selected edges.
        quota (PairQuota): Per-context bucket caps.

    Returns:
        tuple[PairEdge, ...]: Canonically sorted edges.

    Raises:
        ValueError: If identity, rank, orientation, or quotas differ.
    """
    ordered: tuple[PairEdge, ...] = tuple(
        sorted(
            edges,
            key=lambda edge: (
                edge.context_id,
                LABEL_SOURCES.index(edge.label_source),
                edge.pair_rank,
                edge.pair_id,
            ),
        )
    )
    ranks: dict[tuple[str, LabelSource], int] = {}
    buckets: dict[tuple[str, LabelSource, PairTier], int] = {}
    bucket_positions: dict[tuple[str, LabelSource], int] = {}
    dense_flags: dict[str, bool] = {}
    seen_ids: set[str] = set()
    seen_pairs: set[tuple[str, LabelSource, frozenset[str]]] = set()
    caps: dict[PairTier, int] = {
        "near_cost_identity": quota.near_cost_identity,
        "local_pareto": quota.local_pareto,
        "wide_dominance": quota.wide_dominance,
    }
    tier_positions: dict[PairTier, int] = {
        "near_cost_identity": 0,
        "local_pareto": 1,
        "wide_dominance": 2,
    }
    for edge in ordered:
        if (
            not edge.context_id
            or not edge.chosen_evaluation_id
            or not edge.rejected_evaluation_id
            or edge.chosen_evaluation_id == edge.rejected_evaluation_id
            or edge.label_source not in LABEL_SOURCES
            or edge.pair_bucket not in _PAIR_BUCKETS
            or type(edge.pair_rank) is not int
            or type(edge.dense_answer_correct) is not bool
        ):
            raise ValueError("pair edge fields are invalid")
        if edge.pair_id != _edge_id(edge):
            raise ValueError("pair edge ID differs from its endpoints")
        group: tuple[str, LabelSource] = (edge.context_id, edge.label_source)
        if edge.pair_rank != ranks.get(group, 0):
            raise ValueError("pair ranks must be contiguous within context and label")
        ranks[group] = edge.pair_rank + 1
        bucket_position: int = tier_positions[edge.pair_bucket]
        if bucket_position < bucket_positions.get(group, 0):
            raise ValueError(
                "pair buckets must follow near-cost, local, then wide rank order"
            )
        bucket_positions[group] = bucket_position
        bucket_key: tuple[str, LabelSource, PairTier] = (*group, edge.pair_bucket)
        buckets[bucket_key] = buckets.get(bucket_key, 0) + 1
        if ranks[group] > quota.total or buckets[bucket_key] > caps[edge.pair_bucket]:
            raise ValueError("pair edge exceeds its selector quota")
        pair_key: tuple[str, LabelSource, frozenset[str]] = (
            *group,
            frozenset({edge.chosen_evaluation_id, edge.rejected_evaluation_id}),
        )
        if edge.pair_id in seen_ids or pair_key in seen_pairs:
            raise ValueError("pair rows repeat an ID or unordered endpoint pair")
        seen_ids.add(edge.pair_id)
        seen_pairs.add(pair_key)
        if (
            edge.context_id in dense_flags
            and dense_flags[edge.context_id] != edge.dense_answer_correct
        ):
            raise ValueError("dense correctness differs within one context")
        dense_flags[edge.context_id] = edge.dense_answer_correct
    return ordered


def _edge_dict(edge: PairEdge) -> JsonObject:
    """Convert one edge to an Arrow-compatible row.

    Args:
        edge (PairEdge): Validated edge.

    Returns:
        JsonObject: Eight physical columns.
    """
    return {
        "context_id": edge.context_id,
        "label_source": edge.label_source,
        "pair_rank": edge.pair_rank,
        "pair_id": edge.pair_id,
        "chosen_evaluation_id": edge.chosen_evaluation_id,
        "rejected_evaluation_id": edge.rejected_evaluation_id,
        "pair_bucket": edge.pair_bucket,
        "dense_answer_correct": edge.dense_answer_correct,
    }


def _table_edges(table: pa.Table, quota: PairQuota) -> tuple[PairEdge, ...]:
    """Parse and validate an exact pair table.

    Args:
        table (pa.Table): Materialized Parquet table.
        quota (PairQuota): Manifest selector quota.

    Returns:
        tuple[PairEdge, ...]: Canonical rows.

    Raises:
        ValueError: If schema, values, or ordering differ.
    """
    # Exact payload bytes are already authenticated. Arrow's private schema
    # metadata can vary by reader version without changing names or types.
    if not table.schema.equals(PAIR_SCHEMA, check_metadata=False):
        raise ValueError("pairs.parquet schema differs")
    rows: list[JsonObject] = cast(list[JsonObject], table.to_pylist())
    parsed: tuple[PairEdge, ...] = tuple(
        PairEdge(
            context_id=cast(str, row["context_id"]),
            label_source=cast(LabelSource, row["label_source"]),
            pair_rank=cast(int, row["pair_rank"]),
            pair_id=cast(str, row["pair_id"]),
            chosen_evaluation_id=cast(str, row["chosen_evaluation_id"]),
            rejected_evaluation_id=cast(str, row["rejected_evaluation_id"]),
            pair_bucket=cast(PairTier, row["pair_bucket"]),
            dense_answer_correct=cast(bool, row["dense_answer_correct"]),
        )
        for row in rows
    )
    canonical: tuple[PairEdge, ...] = _canonical_edges(parsed, quota)
    if parsed != canonical:
        raise ValueError("pairs.parquet rows are not canonically sorted")
    return canonical


def _counts(edges: Sequence[PairEdge]) -> tuple[dict[str, int], dict[str, int]]:
    """Count two physical labels and four logical views.

    Args:
        edges (Sequence[PairEdge]): Canonical edges.

    Returns:
        tuple[dict[str, int], dict[str, int]]: Label and view counts.
    """
    labels: dict[str, int] = {label: 0 for label in LABEL_SOURCES}
    views: dict[str, int] = {view: 0 for view in LOGICAL_VIEWS}
    for edge in edges:
        labels[edge.label_source] += 1
        views[f"{edge.label_source}__all"] += 1
        if edge.dense_answer_correct:
            views[f"{edge.label_source}__dense_correct"] += 1
    return labels, views


def _read_manifest(path: Path) -> PairShardManifest:
    """Read one canonical manifest.

    Args:
        path (Path): Manifest path.

    Returns:
        PairShardManifest: Validated manifest.

    Raises:
        ValueError: If file, JSON encoding, or schema differs.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError("pair manifest is not a regular file")
    text: str = path.read_text(encoding="utf-8")
    raw: object = json.loads(text)
    if text != canonical_json(raw) + "\n":
        raise ValueError("pair manifest JSON is noncanonical")
    return PairShardManifest.from_dict(raw)


def inspect_shard(
    directory: Path,
    *,
    source_completion: CompletionIndex | None = None,
    source_record: CompletionRecord | None = None,
    quota: PairQuota | None = None,
    tolerances: PairTolerances | None = None,
) -> ValidatedPairShard:
    """Authenticate manifest and payload bytes without reading rows.

    Args:
        directory (Path): Pair shard directory.
        source_completion (CompletionIndex | None): Optional expected M7.2.1 run.
        source_record (CompletionRecord | None): Optional expected source shard.
        quota (PairQuota | None): Optional expected selector quotas.
        tolerances (PairTolerances | None): Optional expected tolerances.

    Returns:
        ValidatedPairShard: Metadata with ``edges=None``.

    Raises:
        ValueError: If files, lineage, selector, or payload bytes differ.
    """
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("pair shard is not a regular directory")
    if {entry.name for entry in directory.iterdir()} != {
        PAIR_SHARD_MANIFEST_FILENAME,
        PAIRS_FILENAME,
    }:
        raise ValueError(
            "pair shard must contain exactly manifest.json and pairs.parquet"
        )
    manifest_path: Path = directory / PAIR_SHARD_MANIFEST_FILENAME
    payload_path: Path = directory / PAIRS_FILENAME
    manifest: PairShardManifest = _read_manifest(manifest_path)
    if payload_path.stat().st_size != manifest.payload_size_bytes:
        raise ValueError("pairs.parquet size differs from manifest")
    if sha256_file(payload_path) != manifest.payload_sha256:
        raise ValueError("pairs.parquet digest differs from manifest")
    if (source_completion is None) != (source_record is None):
        raise ValueError("source completion and record must be supplied together")
    if (
        source_completion is not None
        and source_record is not None
        and _manifest_lineage(manifest)
        != _source_lineage(source_completion, source_record)
    ):
        raise ValueError("pair shard source lineage differs")
    if (quota is None) != (tolerances is None):
        raise ValueError("quota and tolerances must be supplied together")
    if (
        quota is not None
        and tolerances is not None
        and manifest.selector != selector_config(quota, tolerances)
    ):
        raise ValueError("pair shard selector lineage differs")
    return ValidatedPairShard(
        path=directory,
        manifest=manifest,
        manifest_sha256=sha256_file(manifest_path),
        edges=None,
    )


def validate_shard(
    directory: Path,
    *,
    source_completion: CompletionIndex | None = None,
    source_record: CompletionRecord | None = None,
    quota: PairQuota | None = None,
    tolerances: PairTolerances | None = None,
) -> ValidatedPairShard:
    """Deeply validate one shard, including every Parquet row.

    Args:
        directory (Path): Pair shard directory.
        source_completion (CompletionIndex | None): Optional expected M7.2.1 run.
        source_record (CompletionRecord | None): Optional expected source shard.
        quota (PairQuota | None): Optional expected selector quotas.
        tolerances (PairTolerances | None): Optional expected tolerances.

    Returns:
        ValidatedPairShard: Metadata and canonical edges.

    Raises:
        ValueError: If any bundle invariant differs.
    """
    inspected: ValidatedPairShard = inspect_shard(
        directory,
        source_completion=source_completion,
        source_record=source_record,
        quota=quota,
        tolerances=tolerances,
    )
    quota_raw: JsonObject = cast(JsonObject, inspected.manifest.selector["quota"])
    manifest_quota: PairQuota = PairQuota(
        *(
            _require_int(quota_raw[key], key)
            for key in (
                "near_cost_identity",
                "local_pareto",
                "wide_dominance",
            )
        )
    )
    edges: tuple[PairEdge, ...] = _table_edges(
        pq.read_table(directory / PAIRS_FILENAME), manifest_quota
    )
    labels: dict[str, int]
    views: dict[str, int]
    labels, views = _counts(edges)
    manifest: PairShardManifest = inspected.manifest
    if (
        len(edges) != manifest.pair_count
        or _ordered_ids_sha256(tuple(edge.pair_id for edge in edges))
        != manifest.ordered_pair_ids_sha256
        or labels != dict(manifest.label_pair_counts)
        or views != dict(manifest.logical_view_pair_counts)
    ):
        raise ValueError("pairs.parquet summary differs from manifest")
    return ValidatedPairShard(directory, manifest, inspected.manifest_sha256, edges)


def _fsync(path: Path) -> None:
    """Flush one file or directory.

    Args:
        path (Path): Existing path.

    Returns:
        None.
    """
    descriptor: int = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_payload(path: Path, edges: Sequence[PairEdge]) -> None:
    """Write deterministic Parquet bytes.

    Args:
        path (Path): Output path.
        edges (Sequence[PairEdge]): Canonical rows.

    Returns:
        None.
    """
    table: pa.Table = pa.Table.from_pylist(
        [_edge_dict(edge) for edge in edges], schema=PAIR_SCHEMA
    )
    pq.write_table(
        table,
        path,
        compression="zstd",
        compression_level=3,
        data_page_version="1.0",
        version="2.6",
        row_group_size=65536,
        store_schema=True,
        use_dictionary=False,
        write_statistics=False,
    )
    _fsync(path)


def publish_shard(
    directory: Path,
    edges: Sequence[PairEdge],
    *,
    source_completion: CompletionIndex,
    source_record: CompletionRecord,
    quota: PairQuota = PairQuota(),
    tolerances: PairTolerances = PairTolerances(),
    staging_token: str,
) -> ValidatedPairShard:
    """Publish atomically or validate and reuse an identical shard.

    Args:
        directory (Path): Final shard directory.
        edges (Sequence[PairEdge]): Selected thin edges.
        source_completion (CompletionIndex): Exact upstream completion.
        source_record (CompletionRecord): Owned upstream shard record.
        quota (PairQuota): Selector quota lineage.
        tolerances (PairTolerances): Selector tolerance lineage.
        staging_token (str): Job/restart-scoped staging suffix.

    Returns:
        ValidatedPairShard: Deeply validated published or reused bundle.

    Raises:
        FileExistsError: If an incomplete staging directory exists.
        RuntimeError: If a completed bundle has different rows.
        ValueError: If inputs or output violate the contract.
    """
    if _TOKEN_RE.fullmatch(staging_token) is None:
        raise ValueError("staging_token is unsafe")
    canonical: tuple[PairEdge, ...] = _canonical_edges(edges, quota)
    lineage: tuple[object, ...] = _source_lineage(source_completion, source_record)
    if directory.exists() or directory.is_symlink():
        existing: ValidatedPairShard = validate_shard(
            directory,
            source_completion=source_completion,
            source_record=source_record,
            quota=quota,
            tolerances=tolerances,
        )
        if existing.edges != canonical:
            raise RuntimeError("existing pair shard differs from requested edges")
        return existing
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging: Path = directory.with_name(f".{directory.name}.{staging_token}.incomplete")
    if staging.exists() or staging.is_symlink():
        raise FileExistsError(f"staging path already exists: {staging}")
    staging.mkdir()
    try:
        payload_path: Path = staging / PAIRS_FILENAME
        _write_payload(payload_path, canonical)
        labels: dict[str, int]
        views: dict[str, int]
        labels, views = _counts(canonical)
        manifest: PairShardManifest = PairShardManifest(
            source_completion_sha256=cast(str, lineage[0]),
            source_completion_file_sha256=cast(str, lineage[1]),
            source_shard_index=cast(int, lineage[2]),
            source_shard_id=cast(str, lineage[3]),
            source_manifest_sha256=cast(str, lineage[4]),
            source_content_sha256=cast(str, lineage[5]),
            selector=selector_config(quota, tolerances),
            pyarrow_version=pa.__version__,
            payload_sha256=sha256_file(payload_path),
            payload_size_bytes=payload_path.stat().st_size,
            pair_count=len(canonical),
            ordered_pair_ids_sha256=_ordered_ids_sha256(
                tuple(edge.pair_id for edge in canonical)
            ),
            label_pair_counts=labels,
            logical_view_pair_counts=views,
        )
        manifest_path: Path = staging / PAIR_SHARD_MANIFEST_FILENAME
        manifest_bytes: bytes = (canonical_json(manifest.to_dict()) + "\n").encode(
            "utf-8"
        )
        with manifest_path.open("xb") as handle:
            handle.write(manifest_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        _fsync(staging)
        # Prove that both files survive a complete read-back before exposing the
        # directory at its final name.  A writer/schema regression therefore
        # removes only the hidden staging directory, never poisons replay state.
        staged: ValidatedPairShard = validate_shard(
            staging,
            source_completion=source_completion,
            source_record=source_record,
            quota=quota,
            tolerances=tolerances,
        )
        if staged.edges != canonical:
            raise ValueError("staged pair shard differs from requested edges")
        os.rename(staging, directory)
        _fsync(directory.parent)
    except BaseException:
        if staging.is_dir() and not staging.is_symlink():
            shutil.rmtree(staging)
        raise
    return ValidatedPairShard(
        path=directory,
        manifest=staged.manifest,
        manifest_sha256=staged.manifest_sha256,
        edges=staged.edges,
    )


__all__: list[str] = [
    "LABEL_SOURCES",
    "LOGICAL_VIEWS",
    "PAIRS_FILENAME",
    "PAIR_SCHEMA",
    "PAIR_SHARD_MANIFEST_FILENAME",
    "PAIR_SHARD_SCHEMA_VERSION",
    "PAIR_SORT_ORDER",
    "PairShardManifest",
    "ValidatedPairShard",
    "inspect_shard",
    "publish_shard",
    "selector_config",
    "sha256_file",
    "validate_shard",
    "writer_settings",
]
