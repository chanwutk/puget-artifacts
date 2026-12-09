# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Atomic normalized video-commit and shard publication for M7.2.1."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast, Final

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from m721.artifact.boundary import (
    BoundarySamplingRecord,
    ImportedEvaluationRecord,
    validate_imported_evaluations,
)
from m721.artifact.rows import (
    ArtifactContract,
    ATTEMPT_SCHEMA_VERSION,
    AttemptRow,
    CANDIDATE_SCHEMA,
    CANDIDATE_SCHEMA_VERSION,
    CandidateRow,
    canonical_json,
    CONTEXT_SCHEMA,
    CONTEXT_SCHEMA_VERSION,
    ContextRow,
    EVALUATION_GOLD_SCHEMA,
    EVALUATION_SCHEMA,
    EVALUATION_SCHEMA_VERSION,
    EvaluationRow,
    JsonObject,
    NormalizedData,
    reference_log_probability_fp32,
    sha256_bytes,
    validate_candidate_profile,
)
from m721.contract import candidate_profile_count, CandidateProfile
from safetensors.torch import load_file, save_file
from stove.keep_mask import unpack_keep_mask

CONTEXTS_FILENAME: Final[str] = "contexts.parquet"
CANDIDATES_FILENAME: Final[str] = "candidates.parquet"
EVALUATIONS_FILENAME: Final[str] = "evaluations.parquet"
REFERENCE_SCORES_FILENAME: Final[str] = "reference_scores.safetensors"
QWEN_HIDDEN_FILENAME: Final[str] = "qwen_hidden.safetensors"
ATTEMPTS_FILENAME: Final[str] = "attempts.jsonl"
MANIFEST_FILENAME: Final[str] = "manifest.json"
VIDEO_MANIFEST_SCHEMA_VERSION: Final[str] = "m721-video-commit-v2"
SHARD_MANIFEST_SCHEMA_VERSION: Final[str] = "m721-shard-v2"

# Exact counters summarized by both shard manifests and completion records.
SHARD_COUNT_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "contexts",
        "candidates",
        "evaluations",
        "attempts",
        "succeeded_attempts",
        "failed_attempts",
        "interrupted_attempts",
        "fine_dense_tokens",
        "total_tokens",
    }
)

_DATA_FILENAMES: Final[tuple[str, ...]] = (
    CONTEXTS_FILENAME,
    CANDIDATES_FILENAME,
    EVALUATIONS_FILENAME,
    REFERENCE_SCORES_FILENAME,
    QWEN_HIDDEN_FILENAME,
)
_FILE_SCHEMAS: Final[Mapping[str, str]] = {
    CONTEXTS_FILENAME: CONTEXT_SCHEMA_VERSION,
    CANDIDATES_FILENAME: CANDIDATE_SCHEMA_VERSION,
    EVALUATIONS_FILENAME: EVALUATION_SCHEMA_VERSION,
    REFERENCE_SCORES_FILENAME: "safetensors-fp32-v1",
    QWEN_HIDDEN_FILENAME: "safetensors-bf16-v1",
    ATTEMPTS_FILENAME: ATTEMPT_SCHEMA_VERSION,
}


@dataclass(frozen=True)
class VideoCommitManifest:
    """Compact authenticated metadata for one complete video.

    Attributes:
        contract (ArtifactContract): Parent plan and model identity.
        video_index (int): Zero-based position in the shard plan.
        video_id (str): Physical video identity.
        context_ids (tuple[str, ...]): Ordered context identities.
        elapsed_seconds (float): Measured post-load video time.
        files (Mapping[str, str]): Payload file SHA-256 values.
        content_sha256 (str): Digest of the manifest core.
        boundary_sampling (tuple[BoundarySamplingRecord, ...]): Optional terminal
            boundary decisions authenticated by this manifest.
        imported_evaluations (tuple[ImportedEvaluationRecord, ...]): Truthful
            source observations reused without local charged forwards.
    """

    contract: ArtifactContract
    video_index: int
    video_id: str
    context_ids: tuple[str, ...]
    elapsed_seconds: float
    files: Mapping[str, str]
    content_sha256: str
    boundary_sampling: tuple[BoundarySamplingRecord, ...] = ()
    imported_evaluations: tuple[ImportedEvaluationRecord, ...] = ()


@dataclass(frozen=True)
class ShardManifest:
    """Compact authenticated metadata for one final shard.

    Attributes:
        contract (ArtifactContract): Plan and model identity.
        exclusion_overlay_sha256 (str | None): Recovery overlay binding for a
            reduced shard; absent for ordinary complete-plan shards.
        video_ids (tuple[str, ...]): Ordered video identities.
        video_commit_sha256s (tuple[str, ...]): Source commit identities.
        max_attempts (int): Frozen Qwen-forward ceiling.
        files (Mapping[str, str]): Payload file SHA-256 values.
        counts (Mapping[str, int]): Row, token, and attempt counts.
        elapsed_seconds (float): Sum of per-video post-load times.
        content_sha256 (str): Digest of the manifest core.
        boundary_sampling (tuple[BoundarySamplingRecord, ...]): Optional terminal
            boundary decisions authenticated by this manifest.
        imported_evaluations (tuple[ImportedEvaluationRecord, ...]): Truthful
            source observations reused without local charged forwards.
    """

    contract: ArtifactContract
    exclusion_overlay_sha256: str | None
    video_ids: tuple[str, ...]
    video_commit_sha256s: tuple[str, ...]
    max_attempts: int
    files: Mapping[str, str]
    counts: Mapping[str, int]
    elapsed_seconds: float
    content_sha256: str
    boundary_sampling: tuple[BoundarySamplingRecord, ...] = ()
    imported_evaluations: tuple[ImportedEvaluationRecord, ...] = ()


@dataclass(frozen=True)
class ShardInspection:
    """Small authenticated shard view used only by completion finalization.

    Attributes:
        manifest (ShardManifest): Authenticated manifest metadata.
        manifest_sha256 (str): Exact manifest-file digest.
        context_ids (tuple[str, ...]): Ordered projected context IDs.
    """

    manifest: ShardManifest
    manifest_sha256: str
    context_ids: tuple[str, ...]


@dataclass(frozen=True)
class ValidatedVideoCommit:
    """A fully authenticated video commit.

    Attributes:
        path (Path): Commit directory.
        manifest (VideoCommitManifest): Parsed manifest.
        data (NormalizedData): Loaded normalized payload.
    """

    path: Path
    manifest: VideoCommitManifest
    data: NormalizedData


@dataclass(frozen=True)
class ValidatedShard:
    """A fully authenticated final shard.

    Attributes:
        path (Path): Shard directory.
        manifest (ShardManifest): Parsed manifest.
        data (NormalizedData): Loaded normalized payload.
        attempts (tuple[AttemptRow, ...]): Complete attempt ledger.
    """

    path: Path
    manifest: ShardManifest
    data: NormalizedData
    attempts: tuple[AttemptRow, ...]


def sha256_file(path: Path) -> str:
    """Hash one regular file without loading it into memory.

    Args:
        path (Path): Existing regular file.

    Returns:
        str: Lowercase SHA-256.

    Raises:
        ValueError: If the path is not a regular non-symlink file.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected regular file: {path}")
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _write_bytes(path: Path, payload: bytes) -> None:
    """Write and fsync one staging file.

    Args:
        path (Path): Staging path.
        payload (bytes): Complete file bytes.

    Returns:
        None.
    """
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _fsync(path: Path) -> None:
    """Fsync one file or directory.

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


def _publish_directory(
    destination: Path, token: str, writer: Callable[[Path], None]
) -> None:
    """Stage, fsync, and atomically rename one immutable directory.

    Args:
        destination (Path): Final directory.
        token (str): Job/restart-scoped safe token.
        writer (Callable[[Path], None]): Complete staging writer.

    Returns:
        None.

    Raises:
        FileExistsError: If final or staging state already exists.
        ValueError: If the token is unsafe.
    """
    safe: str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
    if not token or any(character not in safe for character in token):
        raise ValueError("staging token is unsafe")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging: Path = destination.with_name(f".{destination.name}.{token}.incomplete")
    if (
        destination.exists()
        or destination.is_symlink()
        or staging.exists()
        or staging.is_symlink()
    ):
        raise FileExistsError(f"publication target already exists: {destination}")
    staging.mkdir()
    try:
        writer(staging)
        _fsync(staging)
        os.replace(staging, destination)
        _fsync(destination.parent)
    except BaseException:
        if staging.is_dir() and not staging.is_symlink():
            shutil.rmtree(staging)
        raise


def _write_table(
    path: Path,
    rows: Sequence[ContextRow | CandidateRow | EvaluationRow],
    schema: pa.Schema,
) -> None:
    """Write one exact-schema Parquet table.

    Args:
        path (Path): Output file.
        rows (Sequence[ContextRow | CandidateRow | EvaluationRow]): Typed rows.
        schema (pa.Schema): Exact Arrow schema.

    Returns:
        None.
    """
    records: list[JsonObject] = [row.to_dict() for row in rows]
    table: pa.Table = pa.Table.from_pylist(records, schema=schema)
    pq.write_table(table, path, compression="zstd", version="2.6")
    _fsync(path)


def _write_payload(directory: Path, data: NormalizedData) -> None:
    """Write the five normalized data files.

    Args:
        directory (Path): Empty staging directory.
        data (NormalizedData): Validated data.

    Returns:
        None.
    """
    _validate_reference_logps(data)
    _write_table(directory / CONTEXTS_FILENAME, data.contexts, CONTEXT_SCHEMA)
    _write_table(directory / CANDIDATES_FILENAME, data.candidates, CANDIDATE_SCHEMA)
    evaluation_schema: pa.Schema = (
        EVALUATION_GOLD_SCHEMA
        if any(
            row.gold_restricted_log_probability is not None for row in data.evaluations
        )
        else EVALUATION_SCHEMA
    )
    _write_table(directory / EVALUATIONS_FILENAME, data.evaluations, evaluation_schema)
    save_file(dict(data.reference_scores), directory / REFERENCE_SCORES_FILENAME)
    _fsync(directory / REFERENCE_SCORES_FILENAME)
    save_file(dict(data.qwen_hidden), directory / QWEN_HIDDEN_FILENAME)
    _fsync(directory / QWEN_HIDDEN_FILENAME)


def _validate_phase(contract: ArtifactContract, data: NormalizedData) -> None:
    """Enforce phase-specific logical-candidate cardinality.

    Args:
        contract (ArtifactContract): Candidate phase identity.
        data (NormalizedData): Normalized rows.

    Returns:
        None.

    Raises:
        ValueError: A context differs from its declared phase or profile.
    """
    if data.candidate_profile != contract.candidate_profile:
        raise ValueError("payload candidate profile differs from artifact contract")
    by_context: dict[str, tuple[CandidateRow, ...]] = {
        context.context_id: tuple(
            row for row in data.candidates if row.context_id == context.context_id
        )
        for context in data.contexts
    }
    if contract.candidate_phase == "primary":
        for rows in by_context.values():
            validate_candidate_profile(rows, contract.candidate_profile)
            if contract.candidate_profile != "legacy16":
                continue
            families: tuple[str, ...] = tuple(row.family for row in rows)
            if (
                len(rows) != 16
                or tuple(row.slot_index for row in rows) != tuple(range(16))
                or families != ("dense", *("topk",) * 7, *("bernoulli",) * 8)
            ):
                raise ValueError(
                    "primary contexts require dense + seven top-k + eight "
                    "Bernoulli slots in canonical order"
                )
    elif any(
        not rows or any(row.family != "local_swap" for row in rows)
        for rows in by_context.values()
    ):
        raise ValueError("supplemental contexts require local-swap candidates")


def _read_rows(
    path: Path,
    schema: pa.Schema,
    row_type: type[ContextRow] | type[CandidateRow] | type[EvaluationRow],
) -> tuple[ContextRow | CandidateRow | EvaluationRow, ...]:
    """Read an exact-schema Parquet table into typed rows.

    Args:
        path (Path): Parquet path.
        schema (pa.Schema): Required Arrow schema.
        row_type (type[ContextRow] | type[CandidateRow] | type[EvaluationRow]): Row class.

    Returns:
        tuple[ContextRow | CandidateRow | EvaluationRow, ...]: Parsed rows.

    Raises:
        ValueError: If the Arrow schema differs.
    """
    table: pa.Table = pq.read_table(path)
    if not table.schema.equals(schema):
        raise ValueError(f"Parquet schema differs: {path.name}")
    return tuple(row_type.from_dict(record) for record in table.to_pylist())


def _boundary_fields(data: NormalizedData) -> JsonObject:
    """Return new-profile-only metadata without changing old manifest bytes.

    Args:
        data (NormalizedData): Validated normalized payload.

    Returns:
        JsonObject: Explicit terminal metadata, or an empty historical mapping.
    """
    if data.candidate_profile != "boundary17":
        return {}
    return {
        "boundary_sampling": [record.to_dict() for record in data.boundary_sampling],
        "imported_evaluations": [
            record.to_dict() for record in data.imported_evaluations
        ],
    }


def _boundary_records(
    payload: JsonObject, profile: CandidateProfile
) -> tuple[tuple[BoundarySamplingRecord, ...], tuple[ImportedEvaluationRecord, ...]]:
    """Parse only the metadata allowed by the authenticated runtime profile.

    Args:
        payload (JsonObject): Authenticated video or shard manifest.
        profile (CandidateProfile): Exact runtime profile.

    Returns:
        tuple: Ordered terminal decisions and truthful imported observations.

    Raises:
        ValueError: If profile metadata is absent, mixed, or malformed.
    """
    names: set[str] = {"boundary_sampling", "imported_evaluations"}
    present: set[str] = names.intersection(payload)
    if profile != "boundary17":
        if present:
            raise ValueError("historical profile cannot carry boundary metadata")
        return (), ()
    if present != names or any(not isinstance(payload[name], list) for name in names):
        raise ValueError("boundary17 manifest requires explicit terminal metadata")
    return (
        tuple(
            BoundarySamplingRecord.from_dict(item)
            for item in cast(Sequence[object], payload["boundary_sampling"])
        ),
        tuple(
            ImportedEvaluationRecord.from_dict(item)
            for item in cast(Sequence[object], payload["imported_evaluations"])
        ),
    )


def _load_payload(
    directory: Path,
    *,
    candidate_profile: CandidateProfile = "legacy16",
    boundary_sampling: tuple[BoundarySamplingRecord, ...] = (),
    imported_evaluations: tuple[ImportedEvaluationRecord, ...] = (),
) -> NormalizedData:
    """Load and validate the five normalized data files.

    Args:
        directory (Path): Commit or shard directory.
        candidate_profile (CandidateProfile): Authenticated manifest roster.
        boundary_sampling (tuple[BoundarySamplingRecord, ...]): Parsed terminal decisions.
        imported_evaluations (tuple[ImportedEvaluationRecord, ...]): Parsed source evidence.

    Returns:
        NormalizedData: Loaded payload.
    """
    contexts_raw: tuple[ContextRow | CandidateRow | EvaluationRow, ...] = _read_rows(
        directory / CONTEXTS_FILENAME, CONTEXT_SCHEMA, ContextRow
    )
    candidates_raw: tuple[ContextRow | CandidateRow | EvaluationRow, ...] = _read_rows(
        directory / CANDIDATES_FILENAME, CANDIDATE_SCHEMA, CandidateRow
    )
    evaluation_path: Path = directory / EVALUATIONS_FILENAME
    evaluation_schema: pa.Schema = pq.read_schema(evaluation_path)
    if evaluation_schema.equals(EVALUATION_GOLD_SCHEMA):
        if candidate_profile != "boundary17":
            raise ValueError("gold-only evaluation schema requires boundary17")
    elif not evaluation_schema.equals(EVALUATION_SCHEMA):
        raise ValueError("Parquet evaluation schema differs")
    evaluations_raw: tuple[ContextRow | CandidateRow | EvaluationRow, ...] = _read_rows(
        evaluation_path, evaluation_schema, EvaluationRow
    )
    data: NormalizedData = NormalizedData(
        contexts=cast(tuple[ContextRow, ...], contexts_raw),
        candidates=cast(tuple[CandidateRow, ...], candidates_raw),
        evaluations=cast(tuple[EvaluationRow, ...], evaluations_raw),
        reference_scores=load_file(directory / REFERENCE_SCORES_FILENAME, device="cpu"),
        qwen_hidden=load_file(directory / QWEN_HIDDEN_FILENAME, device="cpu"),
        candidate_profile=candidate_profile,
        boundary_sampling=boundary_sampling,
        imported_evaluations=imported_evaluations,
    )
    _validate_reference_logps(data)
    return data


def _validate_reference_logps(data: NormalizedData) -> None:
    """Recompute every raw-sum FP32 mask log-probability within one ULP.

    Args:
        data (NormalizedData): Aligned scores and evaluations.

    Returns:
        None.

    Raises:
        ValueError: If a mask count or stored log-probability differs.
    """
    scores_by_context: dict[str, torch.Tensor] = {
        row.context_id: data.reference_scores[row.reference_scores_key]
        for row in data.contexts
    }
    for row in data.evaluations:
        scores: torch.Tensor = scores_by_context[row.context_id]  # (L, gh, gw)
        mask_array: np.ndarray = unpack_keep_mask(
            row.packed_mask.hex(), row.mask_shape
        )  # (L, gh, gw)
        mask: torch.Tensor = torch.from_numpy(mask_array).to(
            torch.float32
        )  # (L, gh, gw)
        if int(mask.sum().item()) != row.fine_kept_tokens:
            raise ValueError(f"mask kept-token count differs: {row.evaluation_id}")
        computed: torch.Tensor = torch.tensor(
            reference_log_probability_fp32(scores, mask), dtype=torch.float32
        )  # ()
        stored: torch.Tensor = torch.tensor(
            row.reference_log_probability, dtype=torch.float32
        )  # ()
        lower: torch.Tensor = torch.nextafter(computed, torch.tensor(-math.inf))  # ()
        upper: torch.Tensor = torch.nextafter(computed, torch.tensor(math.inf))  # ()
        if not bool((stored == computed) | (stored == lower) | (stored == upper)):
            raise ValueError(
                f"reference log-probability differs by more than one ULP: {row.evaluation_id}"
            )


def _files(directory: Path, names: Sequence[str]) -> dict[str, str]:
    """Return payload hashes.

    Args:
        directory (Path): Payload directory.
        names (Sequence[str]): Expected filenames.

    Returns:
        dict[str, str]: Filename-to-digest mapping.
    """
    return {name: sha256_file(directory / name) for name in names}


def _verify_files(
    directory: Path,
    expected: Mapping[str, str],
    manifest_name: str = MANIFEST_FILENAME,
) -> None:
    """Verify exact directory membership and payload hashes.

    Args:
        directory (Path): Published directory.
        expected (Mapping[str, str]): Expected payload hashes.
        manifest_name (str): Manifest filename.

    Returns:
        None.

    Raises:
        ValueError: If membership or a digest differs.
    """
    names: set[str] = {path.name for path in directory.iterdir()}
    if names != {*expected, manifest_name}:
        raise ValueError("published directory membership differs from manifest")
    if any(
        sha256_file(directory / name) != digest for name, digest in expected.items()
    ):
        raise ValueError("payload file digest differs from manifest")


def _manifest_core(
    kind: str,
    contract: ArtifactContract,
    fields: JsonObject,
    files: Mapping[str, str],
) -> JsonObject:
    """Build the canonical manifest core used for content identity.

    Args:
        kind (str): Manifest schema version.
        contract (ArtifactContract): Artifact identity.
        fields (JsonObject): Kind-specific fields.
        files (Mapping[str, str]): Payload hashes.

    Returns:
        JsonObject: Canonical manifest core.
    """
    return {
        "schema_version": kind,
        "contract": contract.to_dict(),
        **fields,
        "files": dict(files),
        "schemas": {name: _FILE_SCHEMAS[name] for name in files},
    }


def _write_manifest(path: Path, core: JsonObject) -> str:
    """Write a compact content-addressed manifest.

    Args:
        path (Path): Manifest path.
        core (JsonObject): Manifest fields excluding its digest.

    Returns:
        str: Content digest.
    """
    digest: str = sha256_bytes(canonical_json(core).encode("utf-8"))
    payload: bytes = (canonical_json({**core, "content_sha256": digest}) + "\n").encode(
        "utf-8"
    )
    _write_bytes(path, payload)
    return digest


def _read_manifest(path: Path, schema_version: str) -> JsonObject:
    """Read a canonical manifest and authenticate its content digest.

    Args:
        path (Path): Manifest path.
        schema_version (str): Expected schema identity.

    Returns:
        JsonObject: Parsed manifest.

    Raises:
        ValueError: If syntax, canonical bytes, schema, or digest differs.
    """
    text: str = path.read_text(encoding="utf-8")
    raw: object = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError("manifest must be an object")
    payload: JsonObject = cast(JsonObject, raw)
    if (
        text != canonical_json(payload) + "\n"
        or payload.get("schema_version") != schema_version
    ):
        raise ValueError("manifest is noncanonical or has the wrong schema")
    digest: object = payload.pop("content_sha256", None)
    if digest != sha256_bytes(canonical_json(payload).encode("utf-8")):
        raise ValueError("manifest content digest differs")
    files: Mapping[str, str] = cast(Mapping[str, str], payload.get("files"))
    schemas: object = payload.get("schemas")
    if schemas != {name: _FILE_SCHEMAS[name] for name in files}:
        raise ValueError("manifest file schemas differ")
    payload["content_sha256"] = digest
    return payload


def _same_data(left: NormalizedData, right: NormalizedData) -> bool:
    """Compare normalized rows and exact tensors.

    Args:
        left (NormalizedData): First payload.
        right (NormalizedData): Second payload.

    Returns:
        bool: Whether content is identical.
    """
    if (
        left.contexts,
        left.candidates,
        left.evaluations,
        left.candidate_profile,
        left.boundary_sampling,
        left.imported_evaluations,
    ) != (
        right.contexts,
        right.candidates,
        right.evaluations,
        right.candidate_profile,
        right.boundary_sampling,
        right.imported_evaluations,
    ):
        return False
    pairs: tuple[tuple[Mapping[str, torch.Tensor], Mapping[str, torch.Tensor]], ...] = (
        (left.reference_scores, right.reference_scores),
        (left.qwen_hidden, right.qwen_hidden),
    )
    return all(
        set(first) == set(second)
        and all(torch.equal(first[key], second[key]) for key in first)
        for first, second in pairs
    )


def publish_video_commit(
    destination: Path,
    *,
    contract: ArtifactContract,
    video_index: int,
    video_id: str,
    data: NormalizedData,
    elapsed_seconds: float,
    staging_token: str,
) -> ValidatedVideoCommit:
    """Atomically publish one complete video's normalized payload.

    Args:
        destination (Path): Final immutable directory.
        contract (ArtifactContract): Plan/model identity.
        video_index (int): Zero-based planned position.
        video_id (str): Physical video identity.
        data (NormalizedData): Complete video payload.
        elapsed_seconds (float): Post-load processing time.
        staging_token (str): Job/restart-scoped writer token.

    Returns:
        ValidatedVideoCommit: Existing identical or new commit.

    Raises:
        ValueError: If identity or data is invalid.
        RuntimeError: If an existing commit differs.
    """
    if (
        video_index < 0
        or data.video_ids != (video_id,)
        or not math.isfinite(elapsed_seconds)
        or elapsed_seconds < 0
    ):
        raise ValueError("video identity/index/timing is invalid")
    _validate_phase(contract, data)
    validate_imported_evaluations(data, contract)
    if destination.exists() or destination.is_symlink():
        existing: ValidatedVideoCommit = validate_video_commit(destination)
        if (
            existing.manifest.contract != contract
            or existing.manifest.video_index != video_index
            or existing.manifest.video_id != video_id
            or not _same_data(existing.data, data)
        ):
            raise RuntimeError("existing video commit differs")
        return existing

    def writer(staging: Path) -> None:
        """Write one video staging directory.

        Args:
            staging (Path): Empty staging directory.

        Returns:
            None.
        """
        _write_payload(staging, data)
        files: dict[str, str] = _files(staging, _DATA_FILENAMES)
        fields: JsonObject = {
            "video_index": video_index,
            "video_id": video_id,
            "context_ids": [row.context_id for row in data.contexts],
            "elapsed_seconds": elapsed_seconds,
            **_boundary_fields(data),
        }
        core: JsonObject = _manifest_core(
            VIDEO_MANIFEST_SCHEMA_VERSION, contract, fields, files
        )
        _write_manifest(staging / MANIFEST_FILENAME, core)

    _publish_directory(destination, staging_token, writer)
    return validate_video_commit(
        destination,
        expected_contract=contract,
        expected_video_index=video_index,
        expected_video_id=video_id,
    )


def validate_video_commit(
    directory: Path,
    *,
    expected_contract: ArtifactContract | None = None,
    expected_video_index: int | None = None,
    expected_video_id: str | None = None,
) -> ValidatedVideoCommit:
    """Authenticate and load one video commit.

    Args:
        directory (Path): Published commit directory.
        expected_contract (ArtifactContract | None): Optional exact contract.
        expected_video_index (int | None): Optional plan position.
        expected_video_id (str | None): Optional video identity.

    Returns:
        ValidatedVideoCommit: Manifest and payload.

    Raises:
        RuntimeError: If any trust-boundary check fails.
    """
    try:
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("video commit is not a real directory")
        payload: JsonObject = _read_manifest(
            directory / MANIFEST_FILENAME, VIDEO_MANIFEST_SCHEMA_VERSION
        )
        contract: ArtifactContract = ArtifactContract.from_dict(payload["contract"])
        files: Mapping[str, str] = cast(Mapping[str, str], payload["files"])
        _verify_files(directory, files)
        boundary_sampling, imported_evaluations = _boundary_records(
            payload, contract.candidate_profile
        )
        data: NormalizedData = _load_payload(
            directory,
            candidate_profile=contract.candidate_profile,
            boundary_sampling=boundary_sampling,
            imported_evaluations=imported_evaluations,
        )
        _validate_phase(contract, data)
        validate_imported_evaluations(data, contract)
        manifest: VideoCommitManifest = VideoCommitManifest(
            contract=contract,
            video_index=cast(int, payload["video_index"]),
            video_id=cast(str, payload["video_id"]),
            context_ids=tuple(cast(Sequence[str], payload["context_ids"])),
            elapsed_seconds=float(cast(float, payload["elapsed_seconds"])),
            files=files,
            content_sha256=cast(str, payload["content_sha256"]),
            boundary_sampling=boundary_sampling,
            imported_evaluations=imported_evaluations,
        )
        if tuple(row.context_id for row in data.contexts) != manifest.context_ids:
            raise ValueError("context roster differs from manifest")
        if expected_contract is not None and contract != expected_contract:
            raise ValueError("video contract differs")
        if (
            expected_video_index is not None
            and manifest.video_index != expected_video_index
        ):
            raise ValueError("video index differs")
        if expected_video_id is not None and manifest.video_id != expected_video_id:
            raise ValueError("video identity differs")
        if data.video_ids != (manifest.video_id,):
            raise ValueError("payload video differs from manifest")
        return ValidatedVideoCommit(directory, manifest, data)
    except (KeyError, OSError, TypeError, ValueError, pa.ArrowException) as error:
        raise RuntimeError(f"invalid video commit {directory}: {error}") from error


def _attempt_bytes(attempts: Sequence[AttemptRow]) -> bytes:
    """Serialize a canonical JSONL ledger.

    Args:
        attempts (Sequence[AttemptRow]): Ordered attempts.

    Returns:
        bytes: Canonical JSONL bytes.
    """
    return "".join(canonical_json(row.to_dict()) + "\n" for row in attempts).encode(
        "utf-8"
    )


def _read_attempts(path: Path) -> tuple[AttemptRow, ...]:
    """Parse a canonical JSONL ledger.

    Args:
        path (Path): Ledger path.

    Returns:
        tuple[AttemptRow, ...]: Parsed attempts.

    Raises:
        ValueError: If a line is noncanonical or invalid.
    """
    rows: list[AttemptRow] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        raw: object = json.loads(line)
        row: AttemptRow = AttemptRow.from_dict(raw)
        if line != canonical_json(row.to_dict()):
            raise ValueError(f"attempt line {number} is noncanonical")
        rows.append(row)
    return tuple(rows)


def _validate_attempts(
    attempts: Sequence[AttemptRow],
    contract: ArtifactContract,
    evaluations: Sequence[EvaluationRow],
    max_attempts: int,
    imported_evaluations: Sequence[ImportedEvaluationRecord] = (),
) -> None:
    """Validate frozen-budget and successful-evaluation evidence.

    Args:
        attempts (Sequence[AttemptRow]): Complete ledger.
        contract (ArtifactContract): Expected binding.
        evaluations (Sequence[EvaluationRow]): Published evaluations.
        max_attempts (int): Frozen ceiling.
        imported_evaluations (Sequence[ImportedEvaluationRecord]): Authenticated
            original successful observations that do not charge this ledger.

    Returns:
        None.

    Raises:
        ValueError: If ordering, binding, or success evidence differs.
    """
    if max_attempts <= 0 or len(attempts) > max_attempts:
        raise ValueError("attempt ceiling is invalid or exceeded")
    if tuple(row.ordinal for row in attempts) != tuple(range(len(attempts))):
        raise ValueError("attempt ordinals are not contiguous")
    if len({row.attempt_id for row in attempts}) != len(attempts):
        raise ValueError("attempt IDs are not unique")
    if any(
        row.shard_id != contract.shard_id
        or row.evaluation_contract_sha256 != contract.evaluation_contract_sha256
        or row.max_attempts != max_attempts
        for row in attempts
    ):
        raise ValueError("attempt binding differs from shard")
    by_id: dict[str, AttemptRow] = {row.attempt_id: row for row in attempts}
    imported: dict[str, ImportedEvaluationRecord] = {
        record.original_evaluation.evaluation_id: record
        for record in imported_evaluations
    }
    if len(imported) != len(imported_evaluations) or not set(imported).issubset(
        {row.evaluation_id for row in evaluations}
    ):
        raise ValueError(
            "imported provenance repeats or references unknown evaluations"
        )
    for evaluation in evaluations:
        attempt: AttemptRow | None = by_id.get(evaluation.attempt_id)
        source: ImportedEvaluationRecord | None = imported.get(evaluation.evaluation_id)
        if source is not None:
            original: EvaluationRow = (
                source.original_evaluation.as_gold_only(
                    source.source_context.gold_label
                )
                if not evaluation.option_logits
                else source.original_evaluation
            )
            if attempt is not None or original != evaluation:
                raise ValueError(
                    "evaluation must have exactly one local or imported successful provenance"
                )
            continue
        if (
            attempt is None
            or attempt.status != "succeeded"
            or attempt.context_id != evaluation.context_id
            or attempt.evaluation_id != evaluation.evaluation_id
        ):
            raise ValueError("evaluation lacks its exact successful attempt")


def publish_shard_from_video_commits(
    destination: Path,
    *,
    contract: ArtifactContract,
    video_commit_paths: Sequence[Path],
    attempts: Sequence[AttemptRow],
    max_attempts: int,
    staging_token: str,
    expected_context_ids_by_video: Sequence[Sequence[str]] | None = None,
    expected_video_indices: Sequence[int] | None = None,
    exclusion_overlay_sha256: str | None = None,
) -> ValidatedShard:
    """Assemble and atomically publish a shard using only durable commits.

    Args:
        destination (Path): Final immutable shard directory.
        contract (ArtifactContract): Expected plan/model identity.
        video_commit_paths (Sequence[Path]): Commits in plan order.
        attempts (Sequence[AttemptRow]): Complete attempt ledger.
        max_attempts (int): Frozen Qwen-forward ceiling.
        staging_token (str): Job/restart-scoped writer token.
        expected_context_ids_by_video (Sequence[Sequence[str]] | None): Optional
            exact ordered plan coverage for every video commit.
        expected_video_indices (Sequence[int] | None): Optional original
            base-plan positions. This preserves resume identities across an
            exclusion gap instead of renumbering retained videos.
        exclusion_overlay_sha256 (str | None): Required semantic overlay digest
            when publishing a reduced recovery shard.

    Returns:
        ValidatedShard: Existing identical or new shard.

    Raises:
        ValueError: If commits or attempt evidence are incomplete.
        RuntimeError: If an existing shard differs.
    """
    if not video_commit_paths:
        raise ValueError("at least one video commit is required")
    indices: tuple[int, ...] = (
        tuple(range(len(video_commit_paths)))
        if expected_video_indices is None
        else tuple(expected_video_indices)
    )
    if (
        len(indices) != len(video_commit_paths)
        or any(type(index) is not int or index < 0 for index in indices)
        or len(set(indices)) != len(indices)
        or any(left >= right for left, right in zip(indices, indices[1:]))
    ):
        raise ValueError("expected video indices must be unique and increasing")
    if exclusion_overlay_sha256 is not None:
        if len(exclusion_overlay_sha256) != 64 or any(
            character not in "0123456789abcdef"
            for character in exclusion_overlay_sha256
        ):
            raise ValueError("exclusion overlay digest must be lowercase SHA-256")
    commits: tuple[ValidatedVideoCommit, ...] = tuple(
        validate_video_commit(
            path, expected_contract=contract, expected_video_index=index
        )
        for index, path in zip(indices, video_commit_paths, strict=True)
    )
    if expected_context_ids_by_video is not None:
        expected: tuple[tuple[str, ...], ...] = tuple(
            tuple(context_ids) for context_ids in expected_context_ids_by_video
        )
        observed: tuple[tuple[str, ...], ...] = tuple(
            item.manifest.context_ids for item in commits
        )
        if len(expected) != len(commits) or observed != expected:
            raise ValueError("video-commit context coverage differs from plan")
    data: NormalizedData = NormalizedData.combine(tuple(item.data for item in commits))
    rows: tuple[AttemptRow, ...] = tuple(attempts)
    _validate_attempts(
        rows, contract, data.evaluations, max_attempts, data.imported_evaluations
    )
    video_ids: tuple[str, ...] = tuple(item.manifest.video_id for item in commits)
    commit_sha256s: tuple[str, ...] = tuple(
        item.manifest.content_sha256 for item in commits
    )
    if len(set(video_ids)) != len(video_ids):
        raise ValueError("video commits repeat a video")
    if destination.exists() or destination.is_symlink():
        existing: ValidatedShard = validate_shard(
            destination, expected_contract=contract
        )
        if (
            existing.manifest.video_commit_sha256s != commit_sha256s
            or existing.manifest.max_attempts != max_attempts
            or existing.manifest.exclusion_overlay_sha256 != exclusion_overlay_sha256
            or existing.attempts != rows
        ):
            raise RuntimeError("existing final shard differs")
        return existing

    def writer(staging: Path) -> None:
        """Write one final-shard staging directory.

        Args:
            staging (Path): Empty staging directory.

        Returns:
            None.
        """
        _write_payload(staging, data)
        _write_bytes(staging / ATTEMPTS_FILENAME, _attempt_bytes(rows))
        names: tuple[str, ...] = (*_DATA_FILENAMES, ATTEMPTS_FILENAME)
        files: dict[str, str] = _files(staging, names)
        counts: dict[str, int] = {
            "contexts": len(data.contexts),
            "candidates": len(data.candidates),
            "evaluations": len(data.evaluations),
            "attempts": len(rows),
            "succeeded_attempts": sum(row.status == "succeeded" for row in rows),
            "failed_attempts": sum(row.status == "failed" for row in rows),
            "interrupted_attempts": sum(row.status == "reserved" for row in rows),
            "fine_dense_tokens": sum(row.fine_dense_tokens for row in data.evaluations),
            "total_tokens": sum(row.total_tokens for row in data.evaluations),
        }
        fields: JsonObject = {
            "exclusion_overlay_sha256": exclusion_overlay_sha256,
            "video_ids": list(video_ids),
            "video_commit_sha256s": list(commit_sha256s),
            "max_attempts": max_attempts,
            "counts": counts,
            "elapsed_seconds": sum(item.manifest.elapsed_seconds for item in commits),
            **_boundary_fields(data),
        }
        core: JsonObject = _manifest_core(
            SHARD_MANIFEST_SCHEMA_VERSION, contract, fields, files
        )
        _write_manifest(staging / MANIFEST_FILENAME, core)

    _publish_directory(destination, staging_token, writer)
    return validate_shard(destination, expected_contract=contract)


def inspect_shard_manifest(directory: Path) -> ShardInspection:
    """Authenticate shard metadata and the projected context payload.

    The context Parquet bytes are checked against the manifest before its
    ``context_id`` column is projected. Other payloads remain deferred because
    M7.2.2 deep-validates every file when it consumes the completed shard.

    Args:
        directory (Path): Published shard directory.

    Returns:
        ShardInspection: Manifest, exact byte digest, and context roster.

    Raises:
        RuntimeError: If the manifest, membership, counts, or roster is invalid.
    """
    try:
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("shard is not a real directory")
        payload: JsonObject = _read_manifest(
            directory / MANIFEST_FILENAME, SHARD_MANIFEST_SCHEMA_VERSION
        )
        files: Mapping[str, str] = cast(Mapping[str, str], payload["files"])
        expected_files: set[str] = {*_DATA_FILENAMES, ATTEMPTS_FILENAME}
        members: set[str] = {path.name for path in directory.iterdir()}
        if set(files) != expected_files or members != {
            *expected_files,
            MANIFEST_FILENAME,
        }:
            raise ValueError("shard file membership differs")
        if any(
            path.is_symlink() or not path.is_file()
            for path in (directory / name for name in members)
        ):
            raise ValueError("shard contains a non-regular member")
        counts: Mapping[str, int] = cast(Mapping[str, int], payload["counts"])
        max_attempts: int = cast(int, payload["max_attempts"])
        if (
            set(counts) != SHARD_COUNT_FIELDS
            or any(type(value) is not int or value < 0 for value in counts.values())
            or type(max_attempts) is not int
            or counts["attempts"] > max_attempts
            or counts["succeeded_attempts"]
            + counts["failed_attempts"]
            + counts["interrupted_attempts"]
            != counts["attempts"]
        ):
            raise ValueError("shard counts are invalid")
        context_path: Path = directory / CONTEXTS_FILENAME
        if sha256_file(context_path) != files[CONTEXTS_FILENAME]:
            raise ValueError("contexts payload digest differs from manifest")
        context_table: pa.Table = pq.read_table(context_path, columns=["context_id"])
        context_field: pa.Field = context_table.schema.field("context_id")
        if not context_field.equals(CONTEXT_SCHEMA.field("context_id")):
            raise ValueError("context_id column schema differs")
        context_values: list[object] = context_table.column("context_id").to_pylist()
        if any(not isinstance(value, str) or not value for value in context_values):
            raise ValueError("context IDs must be nonempty strings")
        context_ids: tuple[str, ...] = tuple(
            cast(str, value) for value in context_values
        )
        if counts.get("contexts") != len(context_ids) or len(set(context_ids)) != len(
            context_ids
        ):
            raise ValueError("context roster differs from manifest counts")
        contract: ArtifactContract = ArtifactContract.from_dict(payload["contract"])
        boundary_sampling, imported_evaluations = _boundary_records(
            payload, contract.candidate_profile
        )
        manifest: ShardManifest = ShardManifest(
            contract=contract,
            exclusion_overlay_sha256=cast(
                str | None, payload.get("exclusion_overlay_sha256")
            ),
            video_ids=tuple(cast(Sequence[str], payload["video_ids"])),
            video_commit_sha256s=tuple(
                cast(Sequence[str], payload["video_commit_sha256s"])
            ),
            max_attempts=max_attempts,
            files=files,
            counts=counts,
            elapsed_seconds=float(cast(float, payload["elapsed_seconds"])),
            content_sha256=cast(str, payload["content_sha256"]),
            boundary_sampling=boundary_sampling,
            imported_evaluations=imported_evaluations,
        )
        if manifest.contract.candidate_phase == "primary":
            if manifest.contract.candidate_profile == "boundary17":
                if tuple(
                    record.context_id for record in manifest.boundary_sampling
                ) != context_ids or counts["candidates"] != sum(
                    9 + len(record.masks) for record in manifest.boundary_sampling
                ):
                    raise ValueError(
                        "shard candidate counts differ from terminal boundary decisions"
                    )
            elif counts["candidates"] != len(context_ids) * candidate_profile_count(
                manifest.contract.candidate_profile
            ):
                raise ValueError("shard candidate counts differ from declared profile")
        return ShardInspection(
            manifest=manifest,
            manifest_sha256=sha256_file(directory / MANIFEST_FILENAME),
            context_ids=context_ids,
        )
    except (KeyError, OSError, TypeError, ValueError, pa.ArrowException) as error:
        raise RuntimeError(f"invalid shard manifest {directory}: {error}") from error


def validate_shard(
    directory: Path, *, expected_contract: ArtifactContract | None = None
) -> ValidatedShard:
    """Authenticate and load one final normalized shard.

    Args:
        directory (Path): Published shard directory.
        expected_contract (ArtifactContract | None): Optional exact contract.

    Returns:
        ValidatedShard: Manifest, payload, and attempts.

    Raises:
        RuntimeError: If any trust-boundary check fails.
    """
    try:
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("shard is not a real directory")
        payload: JsonObject = _read_manifest(
            directory / MANIFEST_FILENAME, SHARD_MANIFEST_SCHEMA_VERSION
        )
        contract: ArtifactContract = ArtifactContract.from_dict(payload["contract"])
        files: Mapping[str, str] = cast(Mapping[str, str], payload["files"])
        _verify_files(directory, files)
        boundary_sampling, imported_evaluations = _boundary_records(
            payload, contract.candidate_profile
        )
        data: NormalizedData = _load_payload(
            directory,
            candidate_profile=contract.candidate_profile,
            boundary_sampling=boundary_sampling,
            imported_evaluations=imported_evaluations,
        )
        _validate_phase(contract, data)
        validate_imported_evaluations(data, contract)
        attempts: tuple[AttemptRow, ...] = _read_attempts(directory / ATTEMPTS_FILENAME)
        max_attempts: int = cast(int, payload["max_attempts"])
        _validate_attempts(
            attempts,
            contract,
            data.evaluations,
            max_attempts,
            data.imported_evaluations,
        )
        exclusion_overlay_raw: object = payload.get("exclusion_overlay_sha256")
        if exclusion_overlay_raw is not None and (
            not isinstance(exclusion_overlay_raw, str)
            or len(exclusion_overlay_raw) != 64
            or any(
                character not in "0123456789abcdef"
                for character in exclusion_overlay_raw
            )
        ):
            raise ValueError("exclusion overlay digest must be lowercase SHA-256")
        counts: Mapping[str, int] = cast(Mapping[str, int], payload["counts"])
        actual_counts: dict[str, int] = {
            "contexts": len(data.contexts),
            "candidates": len(data.candidates),
            "evaluations": len(data.evaluations),
            "attempts": len(attempts),
            "succeeded_attempts": sum(row.status == "succeeded" for row in attempts),
            "failed_attempts": sum(row.status == "failed" for row in attempts),
            "interrupted_attempts": sum(row.status == "reserved" for row in attempts),
            "fine_dense_tokens": sum(row.fine_dense_tokens for row in data.evaluations),
            "total_tokens": sum(row.total_tokens for row in data.evaluations),
        }
        if dict(counts) != actual_counts:
            raise ValueError("manifest counts differ from payload")
        manifest: ShardManifest = ShardManifest(
            contract=contract,
            exclusion_overlay_sha256=cast(str | None, exclusion_overlay_raw),
            video_ids=tuple(cast(Sequence[str], payload["video_ids"])),
            video_commit_sha256s=tuple(
                cast(Sequence[str], payload["video_commit_sha256s"])
            ),
            max_attempts=max_attempts,
            files=files,
            counts=counts,
            elapsed_seconds=float(cast(float, payload["elapsed_seconds"])),
            content_sha256=cast(str, payload["content_sha256"]),
            boundary_sampling=boundary_sampling,
            imported_evaluations=imported_evaluations,
        )
        if data.video_ids != manifest.video_ids:
            raise ValueError("video roster differs from manifest")
        if expected_contract is not None and contract != expected_contract:
            raise ValueError("shard contract differs")
        return ValidatedShard(directory, manifest, data, attempts)
    except (KeyError, OSError, TypeError, ValueError, pa.ArrowException) as error:
        raise RuntimeError(f"invalid shard {directory}: {error}") from error


__all__: list[str] = [
    "ATTEMPTS_FILENAME",
    "CANDIDATES_FILENAME",
    "CONTEXTS_FILENAME",
    "EVALUATIONS_FILENAME",
    "MANIFEST_FILENAME",
    "QWEN_HIDDEN_FILENAME",
    "REFERENCE_SCORES_FILENAME",
    "ShardManifest",
    "ValidatedShard",
    "ValidatedVideoCommit",
    "VideoCommitManifest",
    "publish_shard_from_video_commits",
    "publish_video_commit",
    "inspect_shard_manifest",
    "sha256_file",
    "ShardInspection",
    "validate_shard",
    "validate_video_commit",
]
