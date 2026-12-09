# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Atomic shard and completion artifacts for correctness-first v3 pairs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast, Final

import pyarrow as pa
import pyarrow.parquet as pq
from m721.artifact.completion import CompletionIndex, CompletionRecord
from m721.artifact.rows import canonical_json
from m721.contract import candidate_profile_count, CandidateProfile

from .selector_v3 import (
    ANCHOR_RESERVE,
    PAIR_MODE_CATEGORY_TARGET,
    PAIR_MODE_TOTAL_CAP,
    PairCategory,
    V3_PAIR_SCHEMA_VERSION,
    V3PairEdge,
)

V3_SHARD_SCHEMA_VERSION: Final[str] = "m7.2.2-correctness-cost-shard-v3"
V3_COMPLETION_SCHEMA_VERSION: Final[str] = "m7.2.2-correctness-cost-completion-v3"
V3_PAIR_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("context_id", pa.string(), nullable=False),
        pa.field("pair_id", pa.string(), nullable=False),
        pa.field("pair_rank", pa.int16(), nullable=False),
        pa.field("pair_mode_rank", pa.int16(), nullable=True),
        pa.field("chosen_evaluation_id", pa.string(), nullable=False),
        pa.field("rejected_evaluation_id", pa.string(), nullable=False),
        pa.field("pair_category", pa.string(), nullable=False),
        pa.field("pareto_dominant", pa.bool_(), nullable=False),
        pa.field("anchor_pair", pa.bool_(), nullable=False),
    ]
)
_SHARD_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_COUNT_NAMES: Final[tuple[str, ...]] = (
    "context_all",
    "pair_mode",
    "correct_over_incorrect",
    "lower_cost_correct",
    "pareto",
    "anchor",
)


@dataclass(frozen=True)
class V3CompletionRecord:
    """One authenticated v3 pair-shard record.

    Attributes:
        shard_index (int): Contiguous source-shard position.
        shard_id (str): Exact M7.2.1 shard identity.
        relative_path (str): Canonical path below the pair-run root.
        manifest_sha256 (str): Exact shard-manifest digest.
        payload_sha256 (str): Exact pair-Parquet digest.
        counts (Mapping[str, int]): Exhaustive and capped pair counts.
    """

    shard_index: int
    shard_id: str
    relative_path: str
    manifest_sha256: str
    payload_sha256: str
    counts: Mapping[str, int]


@dataclass(frozen=True)
class V3CompletionIndex:
    """Authenticated v3 completion consumed by downstream training.

    Attributes:
        path (Path): Exact completion file.
        source_completion_sha256 (str): M7.2.1 semantic identity.
        selector (Mapping[str, object]): Frozen v3 selector contract.
        counts (Mapping[str, int]): Aggregate pair counts.
        records (tuple[V3CompletionRecord, ...]): Source-ordered shard records.
        completion_sha256 (str): Canonical completion-core digest.
    """

    path: Path
    source_completion_sha256: str
    selector: Mapping[str, object]
    counts: Mapping[str, int]
    records: tuple[V3CompletionRecord, ...]
    completion_sha256: str


def safe_shard_id(value: str) -> str:
    """Require one filename-safe source shard identifier.

    Args:
        value (str): Source-provided shard identifier.

    Returns:
        str: Unchanged safe identifier.

    Raises:
        ValueError: If the value could escape or nest below the shard root.
    """
    if _SHARD_ID_RE.fullmatch(value) is None:
        raise ValueError("source shard ID must be one safe path component")
    return value


def selector_config_v3(
    candidate_profile: CandidateProfile = "legacy16",
) -> dict[str, object]:
    """Return the selector capacity bound to the authenticated source profile.

    Args:
        candidate_profile (CandidateProfile): Source runtime candidate profile;
            the default preserves the historical serialized selector bytes.

    Returns:
        dict[str, object]: Canonical selector contract.
    """
    candidate_profile_count(candidate_profile)
    return {
        "schema_version": V3_PAIR_SCHEMA_VERSION,
        "context_gate": "dense_answer_correct",
        "gold_score": "restricted_choice_probability",
        "maximum_candidate_count": 17 if candidate_profile == "boundary17" else 16,
        "pair_mode_category_target": PAIR_MODE_CATEGORY_TARGET,
        "pair_mode_total_cap": PAIR_MODE_TOTAL_CAP,
        "anchor_reserve": ANCHOR_RESERVE,
        "correct_over_incorrect_winner": "correct",
        "lower_cost_correct_winner": "lower_total_tokens",
        "equal_cost_correct_pairs": "excluded",
    }


def sha256_file(path: Path) -> str:
    """Hash one regular non-symlink file.

    Args:
        path (Path): File to authenticate.

    Returns:
        str: Lowercase SHA-256.

    Raises:
        ValueError: If the path is not a regular file.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected regular file: {path}")
    digest: hashlib._Hash = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_sha256(value: object, field: str) -> str:
    """Parse one lowercase SHA-256 value.

    Args:
        value (object): Untrusted scalar.
        field (str): Diagnostic field name.

    Returns:
        str: Validated digest.

    Raises:
        ValueError: If the value is malformed.
    """
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256")
    return value


def _require_count(value: object, field: str) -> int:
    """Parse one nonnegative integer count.

    Args:
        value (object): Untrusted scalar.
        field (str): Diagnostic field name.

    Returns:
        int: Validated count.

    Raises:
        ValueError: If the value is Boolean, nonintegral, or negative.
    """
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return value


def _parse_counts(value: object, field: str) -> dict[str, int]:
    """Parse the exact v3 count mapping.

    Args:
        value (object): Untrusted mapping.
        field (str): Diagnostic prefix.

    Returns:
        dict[str, int]: Validated counts.

    Raises:
        ValueError: If keys or values differ from the schema.
    """
    if not isinstance(value, dict) or set(value) != set(_COUNT_NAMES):
        raise ValueError(f"{field} fields differ from schema")
    raw: dict[str, object] = cast(dict[str, object], value)
    return {name: _require_count(raw[name], f"{field}.{name}") for name in _COUNT_NAMES}


def load_v3_completion(
    path: Path, *, source_completion: CompletionIndex | None = None
) -> V3CompletionIndex:
    """Authenticate a published correctness-first v3 completion.

    Args:
        path (Path): Completion JSON path.
        source_completion (CompletionIndex | None): Optional expected M7.2.1 run.

    Returns:
        V3CompletionIndex: Strict source-ordered completion.

    Raises:
        ValueError: If schema, digests, counts, paths, or lineage differ.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError("v3 completion must be a regular file")
    text: str = path.read_text(encoding="utf-8")
    raw: object = json.loads(text)
    expected_fields: set[str] = {
        "schema_version",
        "source_completion_sha256",
        "selector",
        "counts",
        "records",
        "completion_sha256",
    }
    if not isinstance(raw, dict) or set(raw) != expected_fields:
        raise ValueError("v3 completion fields differ from schema")
    root: dict[str, object] = cast(dict[str, object], raw)
    if (
        text != canonical_json(root) + "\n"
        or root["schema_version"] != V3_COMPLETION_SCHEMA_VERSION
        or (
            root["selector"] != selector_config_v3(source_completion.candidate_profile)
            if source_completion is not None
            else root["selector"]
            not in (selector_config_v3(), selector_config_v3("boundary17"))
        )
    ):
        raise ValueError("v3 completion schema or selector differs")
    completion_sha256: str = _require_sha256(root["completion_sha256"], "v3 completion")
    core: dict[str, object] = {
        name: value for name, value in root.items() if name != "completion_sha256"
    }
    if (
        hashlib.sha256(canonical_json(core).encode("utf-8")).hexdigest()
        != completion_sha256
    ):
        raise ValueError("v3 completion digest differs")
    source_sha256: str = _require_sha256(
        root["source_completion_sha256"], "v3 source completion"
    )
    if (
        source_completion is not None
        and source_sha256 != source_completion.completion_sha256
    ):
        raise ValueError("v3 completion references another M7.2.1 run")
    records_raw: object = root["records"]
    if not isinstance(records_raw, list) or not records_raw:
        raise ValueError("v3 completion records must be a nonempty list")
    if source_completion is not None and len(records_raw) != len(
        source_completion.records
    ):
        raise ValueError("v3 completion shard count differs from source")
    records: list[V3CompletionRecord] = []
    for index, item in enumerate(records_raw):
        fields: set[str] = {
            "shard_index",
            "shard_id",
            "relative_path",
            "manifest_sha256",
            "payload_sha256",
            "counts",
        }
        if not isinstance(item, dict) or set(item) != fields:
            raise ValueError("v3 completion record fields differ")
        row: dict[str, object] = cast(dict[str, object], item)
        shard_index: int = _require_count(row["shard_index"], "shard index")
        shard_id_value: object = row["shard_id"]
        if not isinstance(shard_id_value, str):
            raise ValueError("v3 shard ID must be text")
        shard_id: str = safe_shard_id(shard_id_value)
        relative_path: str = f"shards/{shard_id}"
        if shard_index != index or row["relative_path"] != relative_path:
            raise ValueError("v3 completion shard order or path differs")
        if source_completion is not None:
            source_record: CompletionRecord = source_completion.records[index]
            if (shard_index, shard_id) != (
                source_record.shard_index,
                source_record.shard_id,
            ):
                raise ValueError("v3 completion shard coverage differs from source")
        records.append(
            V3CompletionRecord(
                shard_index=shard_index,
                shard_id=shard_id,
                relative_path=relative_path,
                manifest_sha256=_require_sha256(
                    row["manifest_sha256"], "v3 shard manifest"
                ),
                payload_sha256=_require_sha256(
                    row["payload_sha256"], "v3 shard payload"
                ),
                counts=_parse_counts(row["counts"], "v3 shard counts"),
            )
        )
    counts: dict[str, int] = _parse_counts(root["counts"], "v3 completion counts")
    for name in _COUNT_NAMES:
        if counts[name] != sum(record.counts[name] for record in records):
            raise ValueError("v3 completion counts differ from shard records")
    return V3CompletionIndex(
        path=path,
        source_completion_sha256=source_sha256,
        selector=cast(Mapping[str, object], root["selector"]),
        counts=counts,
        records=tuple(records),
        completion_sha256=completion_sha256,
    )


def _edge_row(edge: V3PairEdge) -> dict[str, object]:
    """Convert an edge to its Arrow row.

    Args:
        edge (V3PairEdge): Validated selector edge.

    Returns:
        dict[str, object]: Physical row.
    """
    return {
        "context_id": edge.context_id,
        "pair_id": edge.pair_id,
        "pair_rank": edge.pair_rank,
        "pair_mode_rank": edge.pair_mode_rank,
        "chosen_evaluation_id": edge.chosen_evaluation_id,
        "rejected_evaluation_id": edge.rejected_evaluation_id,
        "pair_category": edge.pair_category,
        "pareto_dominant": edge.pareto_dominant,
        "anchor_pair": edge.anchor_pair,
    }


def _parse_edge_row(row: Mapping[str, object]) -> V3PairEdge:
    """Parse one Arrow row after its exact physical schema was checked.

    Args:
        row (Mapping[str, object]): Decoded Parquet row.

    Returns:
        V3PairEdge: Typed edge for semantic validation.
    """
    pair_mode_value: object = row["pair_mode_rank"]
    category: PairCategory = cast(PairCategory, row["pair_category"])
    return V3PairEdge(
        context_id=cast(str, row["context_id"]),
        pair_id=cast(str, row["pair_id"]),
        pair_rank=cast(int, row["pair_rank"]),
        pair_mode_rank=(
            None if pair_mode_value is None else cast(int, pair_mode_value)
        ),
        chosen_evaluation_id=cast(str, row["chosen_evaluation_id"]),
        rejected_evaluation_id=cast(str, row["rejected_evaluation_id"]),
        pair_category=category,
        pareto_dominant=cast(bool, row["pareto_dominant"]),
        anchor_pair=cast(bool, row["anchor_pair"]),
    )


def read_v3_edges(path: Path) -> tuple[V3PairEdge, ...]:
    """Read and semantically validate one v3 pair Parquet file.

    Args:
        path (Path): Exact pair payload.

    Returns:
        tuple[V3PairEdge, ...]: Canonically ordered edges.

    Raises:
        ValueError: If the physical schema or edge invariants differ.
    """
    table: pa.Table = pq.read_table(path)
    if not table.schema.equals(V3_PAIR_SCHEMA, check_metadata=False):
        raise ValueError("v3 pair schema differs")
    rows: list[dict[str, object]] = cast(list[dict[str, object]], table.to_pylist())
    return _validate_edges(tuple(_parse_edge_row(row) for row in rows))


def _counts(edges: Sequence[V3PairEdge]) -> dict[str, int]:
    """Count exhaustive, capped, and category rows.

    Args:
        edges (Sequence[V3PairEdge]): Canonical shard edges.

    Returns:
        dict[str, int]: Stable count mapping.
    """
    return {
        "context_all": len(edges),
        "pair_mode": sum(edge.pair_mode_rank is not None for edge in edges),
        "correct_over_incorrect": sum(
            edge.pair_category == "correct_over_incorrect" for edge in edges
        ),
        "lower_cost_correct": sum(
            edge.pair_category == "lower_cost_correct" for edge in edges
        ),
        "pareto": sum(edge.pareto_dominant for edge in edges),
        "anchor": sum(edge.anchor_pair for edge in edges),
    }


def _semantic_sha256(edges: Sequence[V3PairEdge]) -> str:
    """Hash every canonical edge field in physical order.

    Args:
        edges (Sequence[V3PairEdge]): Canonically ordered edges.

    Returns:
        str: Lowercase SHA-256 over compact canonical JSON.
    """
    rows: list[dict[str, object]] = [_edge_row(edge) for edge in edges]
    return hashlib.sha256(canonical_json(rows).encode("utf-8")).hexdigest()


def _fsync_file(path: Path) -> None:
    """Flush one completed file before publishing its directory.

    Args:
        path (Path): Regular file to flush.

    Returns:
        None.
    """
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    """Flush directory metadata after an atomic rename.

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


def _validate_edges(edges: Sequence[V3PairEdge]) -> tuple[V3PairEdge, ...]:
    """Require canonical context ranks and capped-view ranks.

    Args:
        edges (Sequence[V3PairEdge]): Candidate rows.

    Returns:
        tuple[V3PairEdge, ...]: Canonically ordered rows.

    Raises:
        ValueError: If identities, ranks, or category values differ.
    """
    ordered: tuple[V3PairEdge, ...] = tuple(
        sorted(edges, key=lambda edge: (edge.context_id, edge.pair_rank, edge.pair_id))
    )
    expected_rank: dict[str, int] = {}
    selected_ranks: dict[str, list[int]] = {}
    ids: set[str] = set()
    endpoints: set[tuple[str, frozenset[str]]] = set()
    for edge in ordered:
        if edge.pair_category not in (
            "correct_over_incorrect",
            "lower_cost_correct",
        ):
            raise ValueError("v3 pair category is invalid")
        if edge.pair_rank != expected_rank.get(edge.context_id, 0):
            raise ValueError("v3 exhaustive ranks must be contiguous")
        expected_rank[edge.context_id] = edge.pair_rank + 1
        if edge.pair_mode_rank is not None:
            selected_ranks.setdefault(edge.context_id, []).append(edge.pair_mode_rank)
        endpoint_key: tuple[str, frozenset[str]] = (
            edge.context_id,
            frozenset((edge.chosen_evaluation_id, edge.rejected_evaluation_id)),
        )
        if edge.pair_id in ids or endpoint_key in endpoints:
            raise ValueError("v3 pair identity repeats")
        ids.add(edge.pair_id)
        endpoints.add(endpoint_key)
    for ranks in selected_ranks.values():
        if sorted(ranks) != list(range(len(ranks))) or len(ranks) > PAIR_MODE_TOTAL_CAP:
            raise ValueError("v3 pair-mode ranks are invalid")
    return ordered


def _manifest_core(
    source: CompletionIndex,
    record: CompletionRecord,
    payload_sha256: str,
    payload_size: int,
    semantic_sha256: str,
    counts: Mapping[str, int],
) -> dict[str, object]:
    """Build one shard manifest core.

    Args:
        source (CompletionIndex): Upstream completion.
        record (CompletionRecord): Upstream shard record.
        payload_sha256 (str): Exact Parquet digest.
        payload_size (int): Parquet byte count.
        semantic_sha256 (str): Canonical full-edge digest.
        counts (Mapping[str, int]): Pair counts.

    Returns:
        dict[str, object]: Canonical manifest without self digest.
    """
    return {
        "schema_version": V3_SHARD_SCHEMA_VERSION,
        "source": {
            "completion_sha256": source.completion_sha256,
            "shard_index": record.shard_index,
            "shard_id": record.shard_id,
            "manifest_sha256": record.manifest_sha256,
            "content_sha256": record.content_sha256,
        },
        "selector": selector_config_v3(source.candidate_profile),
        "payload": {
            "filename": "pairs.parquet",
            "sha256": payload_sha256,
            "size_bytes": payload_size,
        },
        "semantic_sha256": semantic_sha256,
        "counts": dict(counts),
    }


def validate_v3_shard(
    directory: Path, source: CompletionIndex, record: CompletionRecord
) -> dict[str, object]:
    """Authenticate one published v3 shard.

    Args:
        directory (Path): Published shard directory.
        source (CompletionIndex): Expected source completion.
        record (CompletionRecord): Expected source shard.

    Returns:
        dict[str, object]: Parsed manifest.

    Raises:
        ValueError: If metadata or payload bytes differ.
    """
    manifest_path: Path = directory / "manifest.json"
    payload_path: Path = directory / "pairs.parquet"
    raw: object = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("v3 shard manifest must be an object")
    manifest: dict[str, object] = cast(dict[str, object], raw)
    payload: object = manifest.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("v3 shard payload metadata is invalid")
    payload_map: dict[str, object] = cast(dict[str, object], payload)
    if sha256_file(payload_path) != payload_map.get("sha256"):
        raise ValueError("v3 pair payload digest differs")
    if payload_path.stat().st_size != payload_map.get("size_bytes"):
        raise ValueError("v3 pair payload size differs")
    canonical: tuple[V3PairEdge, ...] = read_v3_edges(payload_path)
    counts: dict[str, int] = _counts(canonical)
    expected_core: dict[str, object] = _manifest_core(
        source,
        record,
        cast(str, payload_map["sha256"]),
        cast(int, payload_map["size_bytes"]),
        _semantic_sha256(canonical),
        counts,
    )
    if manifest != expected_core:
        raise ValueError("v3 shard manifest differs")
    return manifest


def publish_v3_shard(
    directory: Path,
    edges: Sequence[V3PairEdge],
    source: CompletionIndex,
    record: CompletionRecord,
    staging_token: str,
) -> dict[str, object]:
    """Atomically publish or authenticate one v3 shard.

    Args:
        directory (Path): Final shard directory.
        edges (Sequence[V3PairEdge]): Selector output.
        source (CompletionIndex): Upstream completion.
        record (CompletionRecord): Upstream shard record.
        staging_token (str): Restart-specific safe suffix.

    Returns:
        dict[str, object]: Validated manifest.
    """
    canonical: tuple[V3PairEdge, ...] = _validate_edges(edges)
    if directory.exists():
        existing: dict[str, object] = validate_v3_shard(directory, source, record)
        if existing.get("semantic_sha256") != _semantic_sha256(canonical):
            raise RuntimeError("existing v3 shard semantics differ")
        return existing
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging: Path = directory.with_name(f".{directory.name}.{staging_token}.incomplete")
    if staging.exists():
        raise FileExistsError(staging)
    staging.mkdir()
    try:
        payload_path: Path = staging / "pairs.parquet"
        table: pa.Table = pa.Table.from_pylist(
            [_edge_row(edge) for edge in canonical], schema=V3_PAIR_SCHEMA
        )
        pq.write_table(table, payload_path, compression="zstd", compression_level=3)
        _fsync_file(payload_path)
        payload_sha256: str = sha256_file(payload_path)
        manifest: dict[str, object] = _manifest_core(
            source,
            record,
            payload_sha256,
            payload_path.stat().st_size,
            _semantic_sha256(canonical),
            _counts(canonical),
        )
        manifest_path: Path = staging / "manifest.json"
        manifest_path.write_text(canonical_json(manifest) + "\n", encoding="utf-8")
        _fsync_file(manifest_path)
        _fsync_directory(staging)
        validate_v3_shard(staging, source, record)
        os.replace(staging, directory)
        _fsync_directory(directory.parent)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return validate_v3_shard(directory, source, record)


def publish_v3_completion(
    path: Path,
    source: CompletionIndex,
    shard_root: Path,
    staging_token: str,
    *,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, object]:
    """Validate every v3 shard and atomically publish the run index.

    Args:
        path (Path): Final completion path.
        source (CompletionIndex): Exact M7.2.1 completion.
        shard_root (Path): Directory containing all v3 shard bundles.
        staging_token (str): Restart-specific safe suffix.
        progress_callback (Callable[[int, int], None] | None): Optional callback
            receiving completed and total shard counts.

    Returns:
        dict[str, object]: Completion payload.
    """
    records: list[dict[str, object]] = []
    totals: dict[str, int] = {
        "context_all": 0,
        "pair_mode": 0,
        "correct_over_incorrect": 0,
        "lower_cost_correct": 0,
        "pareto": 0,
        "anchor": 0,
    }
    total_shards: int = len(source.records)
    for completed_shards, record in enumerate(source.records, start=1):
        directory: Path = shard_root / safe_shard_id(record.shard_id)
        manifest: dict[str, object] = validate_v3_shard(directory, source, record)
        counts: Mapping[str, int] = cast(Mapping[str, int], manifest["counts"])
        for name in totals:
            totals[name] += int(counts[name])
        records.append(
            {
                "shard_index": record.shard_index,
                "shard_id": record.shard_id,
                "relative_path": f"shards/{record.shard_id}",
                "manifest_sha256": sha256_file(directory / "manifest.json"),
                "payload_sha256": cast(Mapping[str, object], manifest["payload"])[
                    "sha256"
                ],
                "counts": dict(counts),
            }
        )
        if progress_callback is not None:
            progress_callback(completed_shards, total_shards)
    core: dict[str, object] = {
        "schema_version": V3_COMPLETION_SCHEMA_VERSION,
        "source_completion_sha256": source.completion_sha256,
        "selector": selector_config_v3(source.candidate_profile),
        "counts": totals,
        "records": records,
    }
    completion: dict[str, object] = {
        **core,
        "completion_sha256": hashlib.sha256(
            canonical_json(core).encode("utf-8")
        ).hexdigest(),
    }
    payload_bytes: bytes = (canonical_json(completion) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != payload_bytes:
            raise RuntimeError("existing v3 completion differs")
        return completion
    temporary: Path = path.with_name(f".{path.name}.{staging_token}.incomplete")
    with temporary.open("xb") as handle:
        handle.write(payload_bytes)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    _fsync_directory(path.parent)
    return completion


__all__: list[str] = [
    "V3_COMPLETION_SCHEMA_VERSION",
    "V3_PAIR_SCHEMA",
    "V3_SHARD_SCHEMA_VERSION",
    "publish_v3_completion",
    "publish_v3_shard",
    "load_v3_completion",
    "read_v3_edges",
    "safe_shard_id",
    "selector_config_v3",
    "sha256_file",
    "validate_v3_shard",
    "V3CompletionIndex",
    "V3CompletionRecord",
]
