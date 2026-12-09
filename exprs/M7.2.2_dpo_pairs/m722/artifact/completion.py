# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Publish a digest-only completion index over all thin pair shards."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast, TypeAlias

from m721.artifact.completion import CompletionIndex, CompletionRecord
from m721.artifact.rows import canonical_json
from m722.artifact.shard import (
    _count_mapping,
    _exact_object,
    _require_int,
    _require_sha256,
    _require_text,
    _sha256_bytes,
    _TOKEN_RE,
    _validate_selector_config,
    inspect_shard,
    LABEL_SOURCES,
    LOGICAL_VIEWS,
    PairShardManifest,
    sha256_file,
    ValidatedPairShard,
)

PAIR_COMPLETION_SCHEMA_VERSION: str = "m7.2.2-thin-pair-completion-v2"
PAIR_COMPLETION_FILENAME: str = "completion.json"
PAIR_SHARDS_DIRECTORY: str = "shards"

JsonObject: TypeAlias = dict[str, object]


@dataclass(frozen=True)
class PairCompletionRecord:
    """One pair payload in source-completion order.

    Attributes:
        shard_index (int): Contiguous source position.
        shard_id (str): Exact M7.2.1 shard identity.
        relative_path (str): Pair bundle path below the run root.
        manifest_sha256 (str): Exact pair-manifest digest.
        payload_sha256 (str): Exact Parquet digest.
        pair_count (int): Stored pair edges.
    """

    shard_index: int
    shard_id: str
    relative_path: str
    manifest_sha256: str
    payload_sha256: str
    pair_count: int

    def to_dict(self) -> JsonObject:
        """Serialize one record.

        Returns:
            JsonObject: Canonical JSON-compatible fields.
        """
        return {
            "shard_index": self.shard_index,
            "shard_id": self.shard_id,
            "relative_path": self.relative_path,
            "manifest_sha256": self.manifest_sha256,
            "payload_sha256": self.payload_sha256,
            "pair_count": self.pair_count,
        }

    @classmethod
    def from_dict(cls, value: object, index: int) -> PairCompletionRecord:
        """Parse one strict record.

        Args:
            value (object): Untrusted decoded value.
            index (int): Expected contiguous position.

        Returns:
            PairCompletionRecord: Validated record.

        Raises:
            ValueError: If fields, identity, path, count, or digests differ.
        """
        row: JsonObject = _exact_object(
            value,
            {
                "shard_index",
                "shard_id",
                "relative_path",
                "manifest_sha256",
                "payload_sha256",
                "pair_count",
            },
            "completion record",
        )
        shard_index: int = _require_int(row["shard_index"], "shard index")
        shard_id: str = _require_text(row["shard_id"], "shard ID")
        relative_path: str = str(PurePosixPath(PAIR_SHARDS_DIRECTORY) / shard_id)
        if (
            shard_index != index
            or Path(shard_id).name != shard_id
            or shard_id in {".", ".."}
            or row["relative_path"] != relative_path
        ):
            raise ValueError("completion shard order or path differs")
        return cls(
            shard_index=shard_index,
            shard_id=shard_id,
            relative_path=relative_path,
            manifest_sha256=_require_sha256(row["manifest_sha256"], "manifest"),
            payload_sha256=_require_sha256(row["payload_sha256"], "payload"),
            pair_count=_require_int(row["pair_count"], "pair count"),
        )


@dataclass(frozen=True)
class PairCompletionIndex:
    """Compact authenticated handoff to downstream stages.

    Attributes:
        path (Path): Completion file.
        source_completion_sha256 (str): Semantic M7.2.1 completion identity.
        source_completion_file_sha256 (str): Exact M7.2.1 completion bytes.
        source_plan_sha256 (str): M7.2.1 plan identity.
        source_candidate_phase (str): M7.2.1 candidate phase.
        selector (JsonObject): Exact selector configuration shared by shards.
        records (tuple[PairCompletionRecord, ...]): Source-ordered pair shards.
        counts (Mapping[str, object]): Aggregate source and pair counts.
        completion_sha256 (str): Canonical completion-core digest.
    """

    path: Path
    source_completion_sha256: str
    source_completion_file_sha256: str
    source_plan_sha256: str
    source_candidate_phase: str
    selector: JsonObject
    records: tuple[PairCompletionRecord, ...]
    counts: Mapping[str, object]
    completion_sha256: str


def _pair_record(
    source: CompletionRecord, manifest: PairShardManifest, manifest_sha256: str
) -> PairCompletionRecord:
    """Build one compact record from authenticated shard metadata.

    Args:
        source (CompletionRecord): Matching source record.
        manifest (PairShardManifest): Pair manifest.
        manifest_sha256 (str): Exact pair-manifest digest.

    Returns:
        PairCompletionRecord: Compact completion record.
    """
    return PairCompletionRecord(
        shard_index=source.shard_index,
        shard_id=source.shard_id,
        relative_path=str(PurePosixPath(PAIR_SHARDS_DIRECTORY) / source.shard_id),
        manifest_sha256=manifest_sha256,
        payload_sha256=manifest.payload_sha256,
        pair_count=manifest.pair_count,
    )


def _aggregate(
    records: Sequence[PairCompletionRecord],
    source: Sequence[CompletionRecord],
    manifests: Sequence[PairShardManifest],
) -> JsonObject:
    """Sum source counts and manifest label/view counts once.

    Args:
        records (Sequence[PairCompletionRecord]): Pair records.
        source (Sequence[CompletionRecord]): Matching M7.2.1 records.
        manifests (Sequence[PairShardManifest]): Matching pair manifests.

    Returns:
        JsonObject: Exact run totals.
    """
    labels: dict[str, int] = {label: 0 for label in LABEL_SOURCES}
    views: dict[str, int] = {view: 0 for view in LOGICAL_VIEWS}
    for manifest in manifests:
        for label in LABEL_SOURCES:
            labels[label] += manifest.label_pair_counts[label]
        for view in LOGICAL_VIEWS:
            views[view] += manifest.logical_view_pair_counts[view]
    return {
        "shards": len(records),
        "source_contexts": sum(record.counts["contexts"] for record in source),
        "source_evaluations": sum(record.counts["evaluations"] for record in source),
        "pairs": sum(record.pair_count for record in records),
        "by_label_source": labels,
        "by_logical_view": views,
    }


def _write_atomic(path: Path, payload: bytes, token: str) -> None:
    """Publish one immutable completion file atomically.

    Args:
        path (Path): Final path.
        payload (bytes): Canonical JSON bytes.
        token (str): Job/restart-scoped staging suffix.

    Returns:
        None.

    Raises:
        FileExistsError: If final or staging state exists.
        ValueError: If the token is unsafe.
    """
    safe: str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
    if not token or any(character not in safe for character in token):
        raise ValueError("staging_token is unsafe")
    path.parent.mkdir(parents=True, exist_ok=True)
    staging: Path = path.with_name(f".{path.name}.{token}.incomplete")
    if path.exists() or path.is_symlink() or staging.exists() or staging.is_symlink():
        raise FileExistsError(f"publication target already exists: {path}")
    try:
        with staging.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staging, path)
        descriptor: int = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if staging.is_file() and not staging.is_symlink():
            staging.unlink()


def _parse_counts(value: object, records: Sequence[PairCompletionRecord]) -> JsonObject:
    """Parse and reconcile run-level counts.

    Args:
        value (object): Untrusted count object.
        records (Sequence[PairCompletionRecord]): Parsed pair records.

    Returns:
        JsonObject: Strict aggregate counts.

    Raises:
        ValueError: If schema, types, or pair totals differ.
    """
    raw: JsonObject = _exact_object(
        value,
        {
            "shards",
            "source_contexts",
            "source_evaluations",
            "pairs",
            "by_label_source",
            "by_logical_view",
        },
        "completion counts",
    )
    parsed: JsonObject = {
        "shards": _require_int(raw["shards"], "shards", positive=True),
        "source_contexts": _require_int(
            raw["source_contexts"], "source contexts", positive=True
        ),
        "source_evaluations": _require_int(
            raw["source_evaluations"], "source evaluations", positive=True
        ),
        "pairs": _require_int(raw["pairs"], "pairs"),
        "by_label_source": _count_mapping(
            raw["by_label_source"], LABEL_SOURCES, "label counts"
        ),
        "by_logical_view": _count_mapping(
            raw["by_logical_view"], LOGICAL_VIEWS, "logical view counts"
        ),
    }
    labels: Mapping[str, int] = cast(Mapping[str, int], parsed["by_label_source"])
    views: Mapping[str, int] = cast(Mapping[str, int], parsed["by_logical_view"])
    if (
        parsed["shards"] != len(records)
        or parsed["pairs"] != sum(record.pair_count for record in records)
        or sum(labels.values()) != parsed["pairs"]
        or views["ground_truth__all"] != labels["ground_truth"]
        or views["qwen9b_teacher__all"] != labels["qwen9b_teacher"]
        or views["ground_truth__dense_correct"] > labels["ground_truth"]
        or views["qwen9b_teacher__dense_correct"] > labels["qwen9b_teacher"]
    ):
        raise ValueError("completion counts differ from records or views")
    return parsed


def validate_completion(
    path: Path,
    *,
    source_completion: CompletionIndex | None = None,
    expected_selector_sha256: str | None = None,
) -> PairCompletionIndex:
    """Authenticate one compact completion index.

    Args:
        path (Path): Completion JSON.
        source_completion (CompletionIndex | None): Optional expected M7.2.1 run.
        expected_selector_sha256 (str | None): Optional required selector digest.

    Returns:
        PairCompletionIndex: Strict parsed index.

    Raises:
        ValueError: If schema, digest, order, counts, or lineage differ.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError("pair completion is not a regular file")
    text: str = path.read_text(encoding="utf-8")
    raw: object = json.loads(text)
    root: JsonObject = _exact_object(
        raw,
        {
            "schema_version",
            "source",
            "selector",
            "records",
            "counts",
            "completion_sha256",
        },
        "completion",
    )
    if (
        text != canonical_json(root) + "\n"
        or root["schema_version"] != PAIR_COMPLETION_SCHEMA_VERSION
    ):
        raise ValueError("pair completion is noncanonical or has the wrong schema")
    digest: str = _require_sha256(root["completion_sha256"], "completion")
    core: JsonObject = {
        key: value for key, value in root.items() if key != "completion_sha256"
    }
    if digest != _sha256_bytes(canonical_json(core).encode("utf-8")):
        raise ValueError("pair completion digest differs")
    source: JsonObject = _exact_object(
        root["source"],
        {
            "completion_sha256",
            "completion_file_sha256",
            "plan_sha256",
            "candidate_phase",
        },
        "completion source",
    )
    records_raw: object = root["records"]
    if not isinstance(records_raw, list) or not records_raw:
        raise ValueError("completion records must be a nonempty list")
    records: tuple[PairCompletionRecord, ...] = tuple(
        PairCompletionRecord.from_dict(item, index)
        for index, item in enumerate(records_raw)
    )
    shard_ids: tuple[str, ...] = tuple(record.shard_id for record in records)
    relative_paths: tuple[str, ...] = tuple(record.relative_path for record in records)
    if len(set(shard_ids)) != len(shard_ids) or len(set(relative_paths)) != len(
        relative_paths
    ):
        raise ValueError("completion records repeat a shard ID or path")
    counts: JsonObject = _parse_counts(root["counts"], records)
    selected: JsonObject = _validate_selector_config(root["selector"])
    if expected_selector_sha256 is not None:
        expected_selector_digest: str = _require_sha256(
            expected_selector_sha256, "expected selector"
        )
        observed_selector_digest: str = _sha256_bytes(
            canonical_json(selected).encode("utf-8")
        )
        if observed_selector_digest != expected_selector_digest:
            raise ValueError("pair completion selector SHA-256 differs")
    source_semantic: str = _require_sha256(
        source["completion_sha256"], "source completion"
    )
    source_file: str = _require_sha256(
        source["completion_file_sha256"], "source completion file"
    )
    source_plan: str = _require_sha256(source["plan_sha256"], "source plan")
    source_phase: str = _require_text(
        source["candidate_phase"], "source candidate phase"
    )
    if source_completion is not None:
        expected_ids: tuple[tuple[int, str], ...] = tuple(
            (record.shard_index, record.shard_id)
            for record in source_completion.records
        )
        observed_ids: tuple[tuple[int, str], ...] = tuple(
            (record.shard_index, record.shard_id) for record in records
        )
        if (
            (source_semantic, source_file, source_plan, source_phase)
            != (
                source_completion.completion_sha256,
                sha256_file(source_completion.path),
                source_completion.plan_sha256,
                source_completion.candidate_phase,
            )
            or observed_ids != expected_ids
            or counts["source_contexts"]
            != sum(record.counts["contexts"] for record in source_completion.records)
            or counts["source_evaluations"]
            != sum(record.counts["evaluations"] for record in source_completion.records)
        ):
            raise ValueError("completion source lineage or coverage differs")
    return PairCompletionIndex(
        path=path,
        source_completion_sha256=source_semantic,
        source_completion_file_sha256=source_file,
        source_plan_sha256=source_plan,
        source_candidate_phase=source_phase,
        selector=selected,
        records=records,
        counts=counts,
        completion_sha256=digest,
    )


def publish_completion(
    path: Path,
    *,
    source_completion: CompletionIndex,
    shard_directory: Path,
    staging_token: str,
    expected_selector_sha256: str,
) -> PairCompletionIndex:
    """Hash all expected payloads and atomically publish their index.

    Selector lineage is inferred from the first manifest and must match every
    subsequent shard. Writer provenance remains local to each shard manifest.

    Args:
        path (Path): Final ``completion.json``.
        source_completion (CompletionIndex): Exact M7.2.1 completion.
        shard_directory (Path): Sibling ``shards`` directory.
        staging_token (str): Job/restart-scoped staging suffix.
        expected_selector_sha256 (str): Required selector configuration digest.

    Returns:
        PairCompletionIndex: Validated new or identical existing index.

    Raises:
        RuntimeError: If an existing completion differs.
        ValueError: If coverage, lineage, manifests, or payload hashes differ.
    """
    if shard_directory.absolute() != (path.parent / PAIR_SHARDS_DIRECTORY).absolute():
        raise ValueError("shard_directory must be the completion sibling 'shards'")
    expected_selector_digest: str = _require_sha256(
        expected_selector_sha256, "expected selector"
    )
    if shard_directory.is_symlink() or not shard_directory.is_dir():
        raise ValueError("pair shards path is not a regular directory")
    source_records: tuple[CompletionRecord, ...] = source_completion.records
    expected_ids: tuple[str, ...] = tuple(record.shard_id for record in source_records)
    if (
        not source_records
        or any(
            record.shard_index != index for index, record in enumerate(source_records)
        )
        or len(set(expected_ids)) != len(expected_ids)
        or any(
            Path(shard_id).name != shard_id or shard_id in {".", ".."}
            for shard_id in expected_ids
        )
    ):
        raise ValueError("source completion shard order or IDs are invalid")
    unexpected: set[str] = set()
    observed_ids: set[str] = set()
    for entry in shard_directory.iterdir():
        if entry.name in expected_ids:
            observed_ids.add(entry.name)
            continue
        is_stale_staging: bool = any(
            entry.name.startswith(f".{shard_id}.")
            and entry.name.endswith(".incomplete")
            and _TOKEN_RE.fullmatch(entry.name[len(shard_id) + 2 : -len(".incomplete")])
            is not None
            and entry.is_dir()
            and not entry.is_symlink()
            for shard_id in expected_ids
        )
        if not is_stale_staging:
            unexpected.add(entry.name)
    if observed_ids != set(expected_ids) or unexpected:
        raise ValueError("pair shard directory coverage differs from source completion")
    records: list[PairCompletionRecord] = []
    manifests: list[PairShardManifest] = []
    selected: JsonObject | None = None
    for source_record in source_records:
        inspected: ValidatedPairShard = inspect_shard(
            shard_directory / source_record.shard_id,
            source_completion=source_completion,
            source_record=source_record,
        )
        manifest: PairShardManifest = inspected.manifest
        if selected is None:
            selected = manifest.selector
        elif selected != manifest.selector:
            raise ValueError("pair shards use different selector configurations")
        manifests.append(manifest)
        records.append(_pair_record(source_record, manifest, inspected.manifest_sha256))
    assert selected is not None
    observed_selector_digest: str = _sha256_bytes(
        canonical_json(selected).encode("utf-8")
    )
    if observed_selector_digest != expected_selector_digest:
        # Enforce the launch policy before even constructing the final payload,
        # so a coherent run made with the wrong quotas remains unpublished.
        raise ValueError("pair completion selector SHA-256 differs")
    core: JsonObject = {
        "schema_version": PAIR_COMPLETION_SCHEMA_VERSION,
        "source": {
            "completion_sha256": source_completion.completion_sha256,
            "completion_file_sha256": sha256_file(source_completion.path),
            "plan_sha256": source_completion.plan_sha256,
            "candidate_phase": source_completion.candidate_phase,
        },
        "selector": selected,
        "records": [record.to_dict() for record in records],
        "counts": _aggregate(records, source_records, manifests),
    }
    digest: str = _sha256_bytes(canonical_json(core).encode("utf-8"))
    payload: bytes = (
        canonical_json({**core, "completion_sha256": digest}) + "\n"
    ).encode("utf-8")
    if path.exists() or path.is_symlink():
        existing: PairCompletionIndex = validate_completion(
            path,
            source_completion=source_completion,
            expected_selector_sha256=expected_selector_digest,
        )
        if existing.completion_sha256 != digest:
            raise RuntimeError("existing pair completion differs")
        return existing
    _write_atomic(path, payload, staging_token)
    return validate_completion(
        path,
        source_completion=source_completion,
        expected_selector_sha256=expected_selector_digest,
    )


__all__: list[str] = [
    "PAIR_COMPLETION_FILENAME",
    "PAIR_COMPLETION_SCHEMA_VERSION",
    "PAIR_SHARDS_DIRECTORY",
    "PairCompletionIndex",
    "PairCompletionRecord",
    "publish_completion",
    "validate_completion",
]
