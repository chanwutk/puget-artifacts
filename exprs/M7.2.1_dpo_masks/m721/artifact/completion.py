# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Compact authenticated completion index over normalized M7.2.1 shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast, Final

EXPERIMENT_DIR: Path = Path(__file__).resolve().parents[2]
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
for import_root in (REPO_ROOT, EXPERIMENT_DIR):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m721.artifact.rows import (  # noqa: E402
    ArtifactContract,
    CandidatePhase,
    canonical_json,
    JsonObject,
    sha256_bytes,
)
from m721.artifact.shard import (  # noqa: E402
    inspect_shard_manifest,
    MANIFEST_FILENAME,
    sha256_file,
    SHARD_COUNT_FIELDS,
    ShardInspection,
    validate_shard,
    ValidatedShard,
)
from m721.contract import (  # noqa: E402
    candidate_profile_attempt_ceiling,
    candidate_profile_count,
    CANDIDATE_PROFILES,
    CandidateProfile,
)
from m721.exclusions import (  # noqa: E402
    ExclusionOverlay,
    load_exclusion_overlay,
    reconcile_exclusion_overlay,
    ReconciledOverlay,
    ShardCoverage,
    write_exclusion_overlay,
)
from m721.plan import load_run_plan, RunPlan  # noqa: E402

COMPLETION_SCHEMA_VERSION: Final[str] = "m721-completion-v2"
EXCLUSION_COMPLETION_SCHEMA_VERSION: Final[str] = "m721-completion-v3"

_RECORD_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "shard_index",
        "shard_id",
        "relative_path",
        "manifest_sha256",
        "content_sha256",
        "max_attempts",
        "counts",
    }
)


@dataclass(frozen=True)
class CompletionRecord:
    """Authenticated summary and location of one shard.

    Attributes:
        shard_index (int): Zero-based plan position.
        shard_id (str): Planned shard identity.
        relative_path (str): POSIX path relative to the completion file.
        manifest_sha256 (str): Exact shard-manifest file hash.
        content_sha256 (str): Canonical shard content identity.
        max_attempts (int): Frozen shard attempt ceiling.
        counts (Mapping[str, int]): Shard row, token, and attempt counts.
    """

    shard_index: int
    shard_id: str
    relative_path: str
    manifest_sha256: str
    content_sha256: str
    max_attempts: int
    counts: Mapping[str, int]


@dataclass(frozen=True)
class CompletionIndex:
    """Validated compact index over every planned shard.

    Attributes:
        path (Path): Completion file.
        plan_sha256 (str): Immutable plan digest.
        candidate_phase (CandidatePhase): Primary or supplemental phase.
        primary_completion_sha256 (str | None): Supplemental parent identity.
        exclusion_overlay_sha256 (str | None): Global recovery overlay identity
            for a plan-minus-overlay primary completion.
        exclusion_overlay_file_sha256 (str | None): Exact sibling overlay bytes.
        exclusion_overlay_relative_path (str | None): Portable sibling path.
        records (tuple[CompletionRecord, ...]): Plan-ordered shard records.
        counts (Mapping[str, int]): Aggregate shard counts.
        completion_sha256 (str): Digest of the canonical index core.
        candidate_profile (CandidateProfile): Runtime primary candidate roster.
    """

    path: Path
    plan_sha256: str
    candidate_phase: CandidatePhase
    primary_completion_sha256: str | None
    records: tuple[CompletionRecord, ...]
    counts: Mapping[str, int]
    completion_sha256: str
    exclusion_overlay_sha256: str | None = None
    exclusion_overlay_file_sha256: str | None = None
    exclusion_overlay_relative_path: str | None = None
    candidate_profile: CandidateProfile = "legacy16"


def _sha256(value: str, field: str) -> None:
    """Require one lowercase SHA-256.

    Args:
        value (str): Candidate digest.
        field (str): Diagnostic field name.

    Returns:
        None.

    Raises:
        ValueError: If the digest is malformed.
    """
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256")


def _shard_path(completion_path: Path, supplied: Path) -> tuple[Path, str]:
    """Resolve one shard explicitly relative to the completion location.

    Args:
        completion_path (Path): Completion index path.
        supplied (Path): Absolute path or path relative to the index parent.

    Returns:
        tuple[Path, str]: Absolute canonical path and stored relative POSIX path.

    Raises:
        ValueError: If the shard is outside the completion tree.
    """
    base: Path = completion_path.parent.resolve()
    candidate: Path = supplied if supplied.is_absolute() else base / supplied
    resolved: Path = candidate.resolve()
    try:
        relative: Path = resolved.relative_to(base)
    except ValueError as error:
        raise ValueError("shards must live below the completion directory") from error
    if not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError("shard relative path is not canonical")
    return resolved, PurePosixPath(*relative.parts).as_posix()


def _lexical_relative_path(value: object, field: str) -> str:
    """Validate a canonical relative POSIX path without filesystem access.

    Args:
        value (object): Untrusted decoded path value.
        field (str): Diagnostic field name.

    Returns:
        str: Unchanged canonical relative path.

    Raises:
        ValueError: If the value is absolute, noncanonical, or can escape.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be nonempty text")
    path: PurePosixPath = PurePosixPath(value)
    if (
        path.is_absolute()
        or not path.parts
        or any(part == ".." or "\0" in part for part in path.parts)
        or path.as_posix() != value
    ):
        raise ValueError(
            f"{field} must be a canonical relative POSIX path "
            "below the completion directory"
        )
    return value


def _record(
    index: int,
    relative_path: str,
    shard: ValidatedShard | ShardInspection,
) -> CompletionRecord:
    """Build one record from a deep validation or manifest inspection.

    Args:
        index (int): Zero-based plan position.
        relative_path (str): Canonical relative path.
        shard (ValidatedShard | ShardInspection): Authenticated shard evidence.

    Returns:
        CompletionRecord: Compact summary.
    """
    return CompletionRecord(
        shard_index=index,
        shard_id=shard.manifest.contract.shard_id,
        relative_path=relative_path,
        manifest_sha256=(
            shard.manifest_sha256
            if isinstance(shard, ShardInspection)
            else sha256_file(shard.path / MANIFEST_FILENAME)
        ),
        content_sha256=shard.manifest.content_sha256,
        max_attempts=shard.manifest.max_attempts,
        counts=dict(shard.manifest.counts),
    )


def _record_dict(record: CompletionRecord) -> JsonObject:
    """Serialize one completion record.

    Args:
        record (CompletionRecord): Typed record.

    Returns:
        JsonObject: JSON-compatible fields.
    """
    return {
        "shard_index": record.shard_index,
        "shard_id": record.shard_id,
        "relative_path": record.relative_path,
        "manifest_sha256": record.manifest_sha256,
        "content_sha256": record.content_sha256,
        "max_attempts": record.max_attempts,
        "counts": dict(record.counts),
    }


def _aggregate(records: Sequence[CompletionRecord]) -> dict[str, int]:
    """Aggregate all integer shard counts plus attempt ceilings.

    Args:
        records (Sequence[CompletionRecord]): Ordered records.

    Returns:
        dict[str, int]: Aggregate counts.
    """
    keys: set[str] = set(records[0].counts)
    if any(set(record.counts) != keys for record in records):
        raise ValueError("shard count schemas differ")
    aggregate: dict[str, int] = {
        key: sum(record.counts[key] for record in records) for key in sorted(keys)
    }
    aggregate["max_attempts"] = sum(record.max_attempts for record in records)
    aggregate["shards"] = len(records)
    return aggregate


def _parse_integer_counts(
    value: object, expected_fields: frozenset[str], field: str
) -> dict[str, int]:
    """Parse one exact mapping of nonnegative integer counts.

    Args:
        value (object): Untrusted decoded JSON value.
        expected_fields (frozenset[str]): Exact required keys.
        field (str): Diagnostic field name.

    Returns:
        dict[str, int]: Validated nonnegative counts.

    Raises:
        ValueError: If keys, scalar types, or attempt accounting differ.
    """
    if not isinstance(value, dict) or set(value) != expected_fields:
        raise ValueError(f"{field} fields differ from schema")
    counts: dict[str, int] = {}
    for key, item in value.items():
        if not isinstance(key, str) or type(item) is not int or item < 0:
            raise ValueError(f"{field} must contain nonnegative integer counts")
        counts[key] = item
    if (
        counts["succeeded_attempts"]
        + counts["failed_attempts"]
        + counts["interrupted_attempts"]
        != counts["attempts"]
    ):
        raise ValueError(f"{field} attempt accounting differs")
    return counts


def _parse_record(index: int, value: object) -> CompletionRecord:
    """Parse one completion record without opening its referenced shard.

    Args:
        index (int): Expected zero-based record position.
        value (object): Untrusted decoded record.

    Returns:
        CompletionRecord: Strict authenticated record metadata.

    Raises:
        ValueError: If schema, identity, counts, or path safety differs.
    """
    if not isinstance(value, dict) or set(value) != _RECORD_FIELDS:
        raise ValueError("completion record fields differ from schema")
    item: JsonObject = cast(JsonObject, value)
    shard_index: object = item["shard_index"]
    shard_id: object = item["shard_id"]
    relative_path: object = item["relative_path"]
    manifest_sha256: object = item["manifest_sha256"]
    content_sha256: object = item["content_sha256"]
    max_attempts: object = item["max_attempts"]
    if type(shard_index) is not int or shard_index != index:
        raise ValueError("completion record indices are not contiguous")
    if not isinstance(shard_id, str) or not shard_id:
        raise ValueError("completion shard_id must be nonempty text")
    relative: str = _lexical_relative_path(
        relative_path, "completion shard relative_path"
    )
    if not isinstance(manifest_sha256, str) or not isinstance(content_sha256, str):
        raise ValueError("completion record digests must be text")
    _sha256(manifest_sha256, "completion record manifest_sha256")
    _sha256(content_sha256, "completion record content_sha256")
    if type(max_attempts) is not int or max_attempts <= 0:
        raise ValueError("completion record max_attempts must be positive")
    counts: dict[str, int] = _parse_integer_counts(
        item["counts"], SHARD_COUNT_FIELDS, f"completion record {index} counts"
    )
    if counts["attempts"] > max_attempts:
        raise ValueError("completion record attempts exceed max_attempts")
    return CompletionRecord(
        shard_index=shard_index,
        shard_id=shard_id,
        relative_path=relative,
        manifest_sha256=manifest_sha256,
        content_sha256=content_sha256,
        max_attempts=max_attempts,
        counts=counts,
    )


def _core(
    plan_sha256: str,
    candidate_phase: CandidatePhase,
    primary_completion_sha256: str | None,
    records: Sequence[CompletionRecord],
    exclusion_overlay_sha256: str | None = None,
    exclusion_overlay_file_sha256: str | None = None,
    exclusion_overlay_relative_path: str | None = None,
    candidate_profile: CandidateProfile = "legacy16",
) -> JsonObject:
    """Build a canonical completion core.

    Args:
        plan_sha256 (str): Plan digest.
        candidate_phase (CandidatePhase): Candidate phase.
        primary_completion_sha256 (str | None): Supplemental parent identity.
        records (Sequence[CompletionRecord]): Ordered shard summaries.
        exclusion_overlay_sha256 (str | None): Optional global recovery
            overlay identity.
        exclusion_overlay_file_sha256 (str | None): Exact overlay bytes.
        exclusion_overlay_relative_path (str | None): Portable sibling path.
        candidate_profile (CandidateProfile): Runtime candidate roster.

    Returns:
        JsonObject: Canonical index fields excluding its digest.
    """
    candidate_profile_count(candidate_profile)
    if candidate_phase != "primary" and candidate_profile != "legacy16":
        raise ValueError("topk_dense9 is only a primary candidate profile")
    overlay_fields: tuple[str | None, ...] = (
        exclusion_overlay_sha256,
        exclusion_overlay_file_sha256,
        exclusion_overlay_relative_path,
    )
    if any(value is not None for value in overlay_fields) != all(
        value is not None for value in overlay_fields
    ):
        raise ValueError("completion exclusion identity must be complete")
    core: JsonObject = {
        "schema_version": (
            EXCLUSION_COMPLETION_SCHEMA_VERSION
            if exclusion_overlay_sha256 is not None
            else COMPLETION_SCHEMA_VERSION
        ),
        "plan_sha256": plan_sha256,
        "candidate_phase": candidate_phase,
        "primary_completion_sha256": primary_completion_sha256,
        "records": [_record_dict(record) for record in records],
        "counts": _aggregate(records),
    }
    if exclusion_overlay_sha256 is not None:
        core["exclusion_overlay"] = {
            "relative_path": exclusion_overlay_relative_path,
            "file_sha256": exclusion_overlay_file_sha256,
            "overlay_sha256": exclusion_overlay_sha256,
        }
    if candidate_profile != "legacy16":
        core["candidate_profile"] = candidate_profile
    return core


def _write_atomic(path: Path, payload: bytes, token: str) -> None:
    """Atomically replace one fsynced completion file.

    Args:
        path (Path): Final path.
        payload (bytes): Complete file bytes.
        token (str): Job/restart-scoped safe token.

    Returns:
        None.

    Raises:
        ValueError: If the token is unsafe.
    """
    safe: str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
    if not token or any(character not in safe for character in token):
        raise ValueError("staging_token is unsafe")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.with_name(f".{path.name}.{token}.incomplete")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"completion staging path exists: {temporary}")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        descriptor: int = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def publish_completion(
    path: Path,
    *,
    plan_sha256: str,
    candidate_phase: CandidatePhase,
    shard_paths: Sequence[Path],
    expected_shard_ids: Sequence[str],
    primary_completion_sha256: str | None = None,
    exclusion_overlay_path: Path | None = None,
    staging_token: str,
    candidate_profile: CandidateProfile = "legacy16",
    _manifest_only: bool = False,
) -> CompletionIndex:
    """Validate every planned shard once and publish a compact index.

    Args:
        path (Path): Completion file path.
        plan_sha256 (str): Exact plan digest.
        candidate_phase (CandidatePhase): Primary or supplemental phase.
        shard_paths (Sequence[Path]): Absolute paths or paths relative to ``path.parent``.
        expected_shard_ids (Sequence[str]): Exact plan-ordered shard identities.
        primary_completion_sha256 (str | None): Required supplemental parent digest.
        exclusion_overlay_path (Path | None): Canonical overlay beneath the
            completion directory for a reduced primary completion.
        staging_token (str): Job/restart-scoped writer token.
        candidate_profile (CandidateProfile): Exact runtime roster for all shards.
        _manifest_only (bool): Internal fast-finalizer mode that defers deep
            payload validation to M7.2.2.

    Returns:
        CompletionIndex: Published or identical existing completion.

    Raises:
        ValueError: If phase, coverage, identity, or shard validation differs.
        RuntimeError: If an existing completion differs.
    """
    _sha256(plan_sha256, "plan_sha256")
    candidate_profile_count(candidate_profile)
    if candidate_phase != "primary" and candidate_profile != "legacy16":
        raise ValueError("topk_dense9 is only a primary candidate profile")
    expected: tuple[str, ...] = tuple(expected_shard_ids)
    if (
        not expected
        or len(expected) != len(shard_paths)
        or len(set(expected)) != len(expected)
    ):
        raise ValueError("expected shards must be nonempty, unique, and aligned")
    if candidate_phase == "primary":
        if primary_completion_sha256 is not None:
            raise ValueError("primary completion cannot name a parent")
    elif candidate_phase == "supplemental":
        if primary_completion_sha256 is None:
            raise ValueError("supplemental completion requires a parent")
        _sha256(primary_completion_sha256, "primary_completion_sha256")
    else:
        raise ValueError("unsupported candidate phase")
    exclusion_overlay_sha256: str | None = None
    exclusion_overlay_file_sha256: str | None = None
    exclusion_overlay_relative_path: str | None = None
    if exclusion_overlay_path is not None:
        if candidate_phase != "primary":
            raise ValueError("only primary completion supports an exclusion overlay")
        resolved_overlay: Path
        resolved_overlay, exclusion_overlay_relative_path = _shard_path(
            path, exclusion_overlay_path
        )
        overlay: ExclusionOverlay = load_exclusion_overlay(resolved_overlay)
        if overlay.base_plan_sha256 != plan_sha256:
            raise ValueError("completion exclusion overlay belongs to another plan")
        exclusion_overlay_sha256 = overlay.sha256()
        exclusion_overlay_file_sha256 = hashlib.sha256(
            resolved_overlay.read_bytes()
        ).hexdigest()
    records: list[CompletionRecord] = []
    for index, (supplied, shard_id) in enumerate(
        zip(shard_paths, expected, strict=True)
    ):
        absolute: Path
        relative: str
        absolute, relative = _shard_path(path, supplied)
        if _manifest_only:
            inspection: ShardInspection = inspect_shard_manifest(absolute)
            contract: ArtifactContract = inspection.manifest.contract
            record: CompletionRecord = _record(index, relative, inspection)
        else:
            shard: ValidatedShard = validate_shard(absolute)
            contract = shard.manifest.contract
            record = _record(index, relative, shard)
        if (
            contract.plan_sha256 != plan_sha256
            or contract.candidate_phase != candidate_phase
            or contract.primary_completion_sha256 != primary_completion_sha256
            or contract.candidate_profile != candidate_profile
            or contract.shard_id != shard_id
        ):
            raise ValueError("shard contract differs from completion plan")
        records.append(record)
    core: JsonObject = _core(
        plan_sha256,
        candidate_phase,
        primary_completion_sha256,
        records,
        exclusion_overlay_sha256,
        exclusion_overlay_file_sha256,
        exclusion_overlay_relative_path,
        candidate_profile=candidate_profile,
    )
    digest: str = sha256_bytes(canonical_json(core).encode("utf-8"))
    payload: bytes = (
        canonical_json({**core, "completion_sha256": digest}) + "\n"
    ).encode("utf-8")
    if path.exists() or path.is_symlink():
        existing: CompletionIndex = validate_completion(
            path,
            expected_plan_sha256=plan_sha256,
            expected_shard_ids=expected,
            expected_candidate_profile=candidate_profile,
            _manifest_only=_manifest_only,
        )
        if existing.completion_sha256 != digest:
            raise RuntimeError("existing completion differs")
        if existing.exclusion_overlay_sha256 != exclusion_overlay_sha256:
            raise RuntimeError("existing completion has another exclusion overlay")
        return existing
    _write_atomic(path, payload, staging_token)
    return validate_completion(
        path,
        expected_plan_sha256=plan_sha256,
        expected_shard_ids=expected,
        expected_candidate_profile=candidate_profile,
        _manifest_only=_manifest_only,
    )


def parse_completion_index(
    path: Path,
    *,
    expected_plan_sha256: str | None = None,
    expected_shard_ids: Sequence[str] | None = None,
    expected_candidate_profile: CandidateProfile | None = None,
) -> CompletionIndex:
    """Authenticate a completion index without opening referenced artifacts.

    This is the narrow reader for consumers that partition work from the
    completion index before deep-validating only their assigned shards. It
    authenticates the canonical JSON, self digest, record/count schema, and
    safe relative paths. Referenced shard directories and exclusion-overlay
    files are deliberately not opened.

    Args:
        path (Path): Completion file.
        expected_plan_sha256 (str | None): Optional exact plan digest.
        expected_shard_ids (Sequence[str] | None): Optional exact ordered coverage.
        expected_candidate_profile (CandidateProfile | None): Optional runtime
            roster pin independent of the static model contract.

    Returns:
        CompletionIndex: Strict parse-only completion index.

    Raises:
        RuntimeError: If the file, schema, digest, counts, or paths differ.
    """
    try:
        if path.is_symlink() or not path.is_file():
            raise ValueError("completion is not a regular file")
        text: str = path.read_text(encoding="utf-8")
        raw: object = json.loads(text)
        if not isinstance(raw, dict):
            raise ValueError("completion must be an object")
        payload: JsonObject = cast(JsonObject, raw)
        schema_version: object = payload.get("schema_version")
        if text != canonical_json(payload) + "\n" or schema_version not in {
            COMPLETION_SCHEMA_VERSION,
            EXCLUSION_COMPLETION_SCHEMA_VERSION,
        }:
            raise ValueError("completion is noncanonical or has the wrong schema")
        expected_fields: set[str] = {
            "schema_version",
            "plan_sha256",
            "candidate_phase",
            "primary_completion_sha256",
            "records",
            "counts",
            "completion_sha256",
        }
        if schema_version == EXCLUSION_COMPLETION_SCHEMA_VERSION:
            expected_fields.add("exclusion_overlay")
        if "candidate_profile" in payload:
            expected_fields.add("candidate_profile")
        if set(payload) != expected_fields:
            raise ValueError("completion fields differ from schema")
        digest_value: object = payload["completion_sha256"]
        if not isinstance(digest_value, str):
            raise ValueError("completion_sha256 must be text")
        _sha256(digest_value, "completion_sha256")
        core: JsonObject = {
            key: value for key, value in payload.items() if key != "completion_sha256"
        }
        if digest_value != sha256_bytes(canonical_json(core).encode("utf-8")):
            raise ValueError("completion digest differs")
        plan_value: object = payload["plan_sha256"]
        if not isinstance(plan_value, str):
            raise ValueError("plan_sha256 must be text")
        plan_sha256: str = plan_value
        _sha256(plan_sha256, "plan_sha256")
        phase_value: object = payload["candidate_phase"]
        primary_value: object = payload["primary_completion_sha256"]
        if phase_value == "primary":
            phase: CandidatePhase = "primary"
            if primary_value is not None:
                raise ValueError("primary completion cannot name a parent")
            primary: str | None = None
        elif phase_value == "supplemental":
            phase = "supplemental"
            if not isinstance(primary_value, str):
                raise ValueError("supplemental completion requires a parent")
            _sha256(primary_value, "primary_completion_sha256")
            primary = primary_value
        else:
            raise ValueError("unsupported candidate phase")
        profile: CandidateProfile = cast(
            CandidateProfile, payload.get("candidate_profile", "legacy16")
        )
        count: int = candidate_profile_count(profile)
        if phase != "primary" and profile != "legacy16":
            raise ValueError("topk_dense9 is only a primary candidate profile")
        exclusion_overlay: str | None = None
        exclusion_overlay_file: str | None = None
        exclusion_overlay_relative: str | None = None
        if schema_version == COMPLETION_SCHEMA_VERSION:
            if "exclusion_overlay" in payload:
                raise ValueError("v2 completion cannot name an exclusion overlay")
        else:
            if phase != "primary":
                raise ValueError(
                    "only primary completion supports an exclusion overlay"
                )
            overlay_raw: object = payload.get("exclusion_overlay")
            if not isinstance(overlay_raw, dict) or set(overlay_raw) != {
                "relative_path",
                "file_sha256",
                "overlay_sha256",
            }:
                raise ValueError("v3 completion exclusion record differs from schema")
            overlay_sha_value: object = overlay_raw["overlay_sha256"]
            overlay_file_value: object = overlay_raw["file_sha256"]
            overlay_relative_value: object = overlay_raw["relative_path"]
            if not isinstance(overlay_sha_value, str) or not isinstance(
                overlay_file_value, str
            ):
                raise ValueError("exclusion overlay digests must be text")
            exclusion_overlay = overlay_sha_value
            exclusion_overlay_file = overlay_file_value
            exclusion_overlay_relative = _lexical_relative_path(
                overlay_relative_value, "exclusion overlay relative_path"
            )
            _sha256(exclusion_overlay, "exclusion_overlay.overlay_sha256")
            _sha256(exclusion_overlay_file, "exclusion_overlay.file_sha256")
        raw_records: object = payload["records"]
        if not isinstance(raw_records, list) or not raw_records:
            raise ValueError("completion records must be a nonempty list")
        records: list[CompletionRecord] = []
        for index, raw_record in enumerate(raw_records):
            records.append(_parse_record(index, raw_record))
        if phase == "primary":
            for record in records:
                contexts: int = record.counts["contexts"]
                candidates: int = record.counts["candidates"]
                if profile == "boundary17":
                    if (
                        not 9 * contexts <= candidates <= 17 * contexts
                        or (candidates - 9 * contexts) % 2
                        or (contexts == 1 and candidates not in {9, 11, 15, 17})
                    ):
                        raise ValueError(
                            "completion candidate counts differ from boundary17 bounds"
                        )
                elif candidates != contexts * count:
                    raise ValueError(
                        "completion candidate counts differ from declared profile"
                    )
        ids: tuple[str, ...] = tuple(record.shard_id for record in records)
        relative_paths: tuple[str, ...] = tuple(
            record.relative_path for record in records
        )
        if len(set(ids)) != len(ids) or len(set(relative_paths)) != len(relative_paths):
            raise ValueError("completion repeats a shard identity or path")
        aggregate_counts: dict[str, int] = _parse_integer_counts(
            payload["counts"],
            SHARD_COUNT_FIELDS | {"max_attempts", "shards"},
            "completion aggregate counts",
        )
        if aggregate_counts != _aggregate(records):
            raise ValueError("completion aggregate counts differ")
        if expected_plan_sha256 is not None and plan_sha256 != expected_plan_sha256:
            raise ValueError("completion plan digest differs")
        if expected_shard_ids is not None and ids != tuple(expected_shard_ids):
            raise ValueError("completion shard coverage differs")
        if (
            expected_candidate_profile is not None
            and profile != expected_candidate_profile
        ):
            raise ValueError("completion candidate profile differs")
        completion: CompletionIndex = CompletionIndex(
            path=path,
            plan_sha256=plan_sha256,
            candidate_phase=phase,
            primary_completion_sha256=primary,
            records=tuple(records),
            counts=aggregate_counts,
            completion_sha256=digest_value,
            exclusion_overlay_sha256=exclusion_overlay,
            exclusion_overlay_file_sha256=exclusion_overlay_file,
            exclusion_overlay_relative_path=exclusion_overlay_relative,
            candidate_profile=profile,
        )
        return completion
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise RuntimeError(f"invalid completion {path}: {error}") from error


def validate_completion(
    path: Path,
    *,
    expected_plan_sha256: str | None = None,
    expected_shard_ids: Sequence[str] | None = None,
    expected_plan: RunPlan | None = None,
    expected_candidate_profile: CandidateProfile | None = None,
    _manifest_only: bool = False,
) -> CompletionIndex:
    """Authenticate an index and every shard it binds.

    Args:
        path (Path): Completion file.
        expected_plan_sha256 (str | None): Optional exact plan digest.
        expected_shard_ids (Sequence[str] | None): Optional exact ordered coverage.
        expected_plan (RunPlan | None): Optional full plan used to re-prove
            exact video/context coverage, including exclusions.
        expected_candidate_profile (CandidateProfile | None): Optional runtime
            roster pin independent of the static model contract.
        _manifest_only (bool): Internal fast-finalizer mode that defers deep
            payload validation to M7.2.2.

    Returns:
        CompletionIndex: Fully reconciled completion.

    Raises:
        RuntimeError: If the index, a path, or a shard differs.
    """
    completion: CompletionIndex = parse_completion_index(
        path,
        expected_plan_sha256=expected_plan_sha256,
        expected_shard_ids=expected_shard_ids,
        expected_candidate_profile=expected_candidate_profile,
    )
    try:
        loaded_overlay: ExclusionOverlay | None = None
        if completion.exclusion_overlay_relative_path is not None:
            overlay_path: Path
            unused_relative: str
            overlay_path, unused_relative = _shard_path(
                path, Path(completion.exclusion_overlay_relative_path)
            )
            del unused_relative
            loaded_overlay = load_exclusion_overlay(
                overlay_path,
                expected_overlay_sha256=completion.exclusion_overlay_sha256,
                expected_file_sha256=completion.exclusion_overlay_file_sha256,
            )
            if loaded_overlay.base_plan_sha256 != completion.plan_sha256:
                raise ValueError("completion exclusion overlay belongs to another plan")
        inspections: list[ShardInspection] = []
        attempt_context_ids: list[frozenset[str]] = []
        for index, expected_record in enumerate(completion.records):
            absolute: Path
            relative: str
            absolute, relative = _shard_path(path, Path(expected_record.relative_path))
            if _manifest_only:
                inspection: ShardInspection = inspect_shard_manifest(absolute)
                observed_record: CompletionRecord = _record(index, relative, inspection)
            else:
                shard: ValidatedShard = validate_shard(absolute)
                observed_record = _record(index, relative, shard)
                inspection = ShardInspection(
                    manifest=shard.manifest,
                    manifest_sha256=observed_record.manifest_sha256,
                    context_ids=tuple(row.context_id for row in shard.data.contexts),
                )
                attempt_context_ids.append(
                    frozenset(attempt.context_id for attempt in shard.attempts)
                )
            if _record_dict(observed_record) != _record_dict(expected_record):
                raise ValueError("completion record differs from shard")
            if (
                inspection.manifest.contract.plan_sha256 != completion.plan_sha256
                or inspection.manifest.contract.candidate_phase
                != completion.candidate_phase
                or inspection.manifest.contract.primary_completion_sha256
                != completion.primary_completion_sha256
                or inspection.manifest.contract.candidate_profile
                != completion.candidate_profile
            ):
                raise ValueError("completion and shard contracts differ")
            inspections.append(inspection)
        if expected_plan is not None:
            if expected_plan.sha256() != completion.plan_sha256:
                raise ValueError("completion differs from expected full plan")
            reconciled: ReconciledOverlay | None = (
                None
                if loaded_overlay is None
                else reconcile_exclusion_overlay(expected_plan, loaded_overlay)
            )
            _reconcile_shard_coverage(
                expected_plan,
                inspections,
                reconciled,
                candidate_profile=completion.candidate_profile,
                attempt_context_ids=(None if _manifest_only else attempt_context_ids),
            )
        return completion
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise RuntimeError(f"invalid completion {path}: {error}") from error


__all__: list[str] = [
    "COMPLETION_SCHEMA_VERSION",
    "EXCLUSION_COMPLETION_SCHEMA_VERSION",
    "CompletionIndex",
    "CompletionRecord",
    "parse_completion_index",
    "publish_completion",
    "validate_completion",
]


@dataclass(frozen=True)
class _CliArgs:
    """Typed completion-finalizer arguments.

    Attributes:
        plan_dir (Path): Authenticated plan bundle.
        expected_plan_sha256 (str): Pinned plan digest.
        run_root (Path): Run root containing ``shards/<shard_id>``.
        output (Path): Completion index path.
        staging_token (str): Job/restart-scoped writer token.
        log_file (Path): Required durable log path.
        exclusion_overlay (Path | None): Optional immutable recovery overlay.
        expected_exclusion_overlay_sha256 (str | None): Semantic overlay pin.
        expected_exclusion_overlay_file_sha256 (str | None): Exact byte pin.
        candidate_profile (CandidateProfile): Required runtime shard roster.
    """

    plan_dir: Path
    expected_plan_sha256: str
    run_root: Path
    output: Path
    staging_token: str
    log_file: Path
    exclusion_overlay: Path | None
    expected_exclusion_overlay_sha256: str | None
    expected_exclusion_overlay_file_sha256: str | None
    candidate_profile: CandidateProfile = "legacy16"


def _parse_args(argv: Sequence[str] | None) -> _CliArgs:
    """Parse completion-finalizer arguments.

    Args:
        argv (Sequence[str] | None): Optional explicit argument vector.

    Returns:
        _CliArgs: Typed arguments.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Validate all M7.2.1 shards and publish completion.json"
    )
    parser.add_argument("--plan-dir", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--staging-token", required=True)
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--exclusion-overlay", type=Path)
    parser.add_argument("--expected-exclusion-overlay-sha256")
    parser.add_argument("--expected-exclusion-overlay-file-sha256")
    parser.add_argument(
        "--candidate-profile", choices=CANDIDATE_PROFILES, default="legacy16"
    )
    parsed: argparse.Namespace = parser.parse_args(argv)
    return _CliArgs(
        plan_dir=parsed.plan_dir,
        expected_plan_sha256=parsed.expected_plan_sha256,
        run_root=parsed.run_root,
        output=parsed.output,
        staging_token=parsed.staging_token,
        log_file=parsed.log_file,
        exclusion_overlay=parsed.exclusion_overlay,
        expected_exclusion_overlay_sha256=(parsed.expected_exclusion_overlay_sha256),
        expected_exclusion_overlay_file_sha256=(
            parsed.expected_exclusion_overlay_file_sha256
        ),
        candidate_profile=parsed.candidate_profile,
    )


def _reconcile_shard_coverage(
    plan: RunPlan,
    inspections: Sequence[ShardInspection],
    coverage: ReconciledOverlay | None,
    *,
    attempt_context_ids: Sequence[frozenset[str]] | None = None,
    candidate_profile: CandidateProfile = "legacy16",
) -> None:
    """Validate exact base-plan or plan-minus-overlay shard coverage.

    Args:
        plan (RunPlan): Authenticated unchanged base plan.
        inspections (Sequence[ShardInspection]): Plan-ordered manifest and
            context-roster evidence.
        coverage (ReconciledOverlay | None): Optional exact exclusion coverage.
        attempt_context_ids (Sequence[frozenset[str]] | None): Optional context
            sets available to standalone deep validation.
        candidate_profile (CandidateProfile): Declared runtime candidate roster.

    Returns:
        None.

    Raises:
        ValueError: If shard count, contract, budget, video, context, or
            overlay binding differs from the expected roster.
    """
    if len(inspections) != len(plan.shards) or (
        attempt_context_ids is not None and len(attempt_context_ids) != len(inspections)
    ):
        raise ValueError("final shard paths differ from the base plan")
    plan_sha256: str = plan.sha256()
    for index, (shard, inspection) in enumerate(
        zip(plan.shards, inspections, strict=True)
    ):
        selected: ShardCoverage | None = (
            None if coverage is None else coverage.shard_for_index(shard.shard_index)
        )
        expected_video_ids: tuple[str, ...] = (
            tuple(video.physical_video_id for video in shard.physical_videos)
            if selected is None
            else selected.included_video_ids
        )
        expected_context_ids: tuple[str, ...] = (
            shard.context_ids if selected is None else selected.included_context_ids
        )
        expected_overlay: str | None = None
        if coverage is not None and selected is not None and selected.is_reduced:
            expected_overlay = coverage.overlay.sha256()
        observed_attempt_contexts: frozenset[str] | None = (
            None if attempt_context_ids is None else attempt_context_ids[index]
        )
        expected_max_attempts: int = (
            candidate_profile_attempt_ceiling(
                candidate_profile, len(shard.context_ids), shard.max_attempts
            )
            if candidate_profile == "boundary17"
            else shard.max_attempts
        )
        if (
            inspection.manifest.contract.plan_sha256 != plan_sha256
            or inspection.manifest.contract.shard_id != shard.shard_id
            or inspection.manifest.contract.candidate_phase != plan.phase
            or inspection.manifest.contract.candidate_profile != candidate_profile
            or inspection.manifest.contract.primary_completion_sha256 is not None
            or inspection.manifest.max_attempts != expected_max_attempts
            or inspection.manifest.video_ids != expected_video_ids
            or inspection.context_ids != expected_context_ids
            or inspection.manifest.exclusion_overlay_sha256 != expected_overlay
            or (
                observed_attempt_contexts is not None
                and not observed_attempt_contexts.issubset(set(expected_context_ids))
            )
        ):
            raise ValueError(
                f"final shard coverage differs from plan-minus-overlay: {shard.shard_id}"
            )


def main(argv: Sequence[str] | None = None) -> int:
    """Validate a plan's shards and publish or verify its completion index.

    Args:
        argv (Sequence[str] | None): Optional explicit argument vector.

    Returns:
        int: Zero after successful publication or idempotent validation.
    """
    from stove.logging import setup_logger
    from stove.progress import report

    args: _CliArgs = _parse_args(argv)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = setup_logger("m721_completion", args.log_file, mode="a")
    plan: RunPlan = load_run_plan(args.plan_dir, args.expected_plan_sha256)
    overlay_arguments: tuple[object, ...] = (
        args.exclusion_overlay,
        args.expected_exclusion_overlay_sha256,
        args.expected_exclusion_overlay_file_sha256,
    )
    if any(value is not None for value in overlay_arguments) and not all(
        value is not None for value in overlay_arguments
    ):
        raise ValueError("all exclusion-overlay arguments must be supplied together")
    coverage: ReconciledOverlay | None = None
    overlay: ExclusionOverlay | None = None
    if args.exclusion_overlay is not None:
        overlay = load_exclusion_overlay(
            args.exclusion_overlay,
            expected_overlay_sha256=args.expected_exclusion_overlay_sha256,
            expected_file_sha256=args.expected_exclusion_overlay_file_sha256,
        )
        coverage = reconcile_exclusion_overlay(plan, overlay)
    shard_ids: tuple[str, ...] = tuple(shard.shard_id for shard in plan.shards)
    shard_paths: tuple[Path, ...] = tuple(
        args.run_root.resolve() / "shards" / shard_id for shard_id in shard_ids
    )
    output: Path = args.output.resolve()
    report(0.0, progress_total=(0, len(shard_paths)))
    inspections: list[ShardInspection] = []
    for index, shard_path in enumerate(shard_paths):
        inspection: ShardInspection = inspect_shard_manifest(shard_path)
        inspections.append(inspection)
        completed: int = index + 1
        report(
            95.0 * completed / len(shard_paths),
            progress_total=(completed, len(shard_paths)),
        )
    _reconcile_shard_coverage(
        plan, inspections, coverage, candidate_profile=args.candidate_profile
    )
    published_overlay_path: Path | None = None
    if overlay is not None:
        published_overlay_path = output.parent / "exclusion_overlay.json"
        write_exclusion_overlay(published_overlay_path, overlay)
    completion: CompletionIndex = publish_completion(
        output,
        plan_sha256=args.expected_plan_sha256,
        candidate_phase=cast(CandidatePhase, plan.phase),
        shard_paths=shard_paths,
        expected_shard_ids=shard_ids,
        exclusion_overlay_path=published_overlay_path,
        staging_token=args.staging_token,
        candidate_profile=args.candidate_profile,
        _manifest_only=True,
    )
    report(100.0, progress_total=(len(shard_paths), len(shard_paths)))
    logger.info(
        "authenticated %d shard manifests; excluded_contexts=%d completion_sha256=%s",
        len(completion.records),
        0 if coverage is None else len(coverage.excluded_context_ids),
        completion.completion_sha256,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
