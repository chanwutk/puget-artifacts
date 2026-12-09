# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticated identities for frozen-only M6.3.4 feature caches."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast, Literal, Mapping

from .json_utils import canonical_json

CacheKind = Literal["vision", "text"]
CacheDtype = Literal["bfloat16", "float32"]
# Both cache indices use the M6.3.3 example identity. Vision v6 and text v4
# additionally bind each payload's producer-time regular-file identity through
# their authenticated v3 shard manifests.
CACHE_SCHEMA_VERSION: str = "m634-frozen-feature-cache-v6"
TEXT_CACHE_SCHEMA_VERSION: str = "m634-text-prefix-cache-v4"
TEXT_CACHE_REPRESENTATION: str = "siglip2_post_block_7_fp32"
# The wider v2 teacher caches its frozen first 23 blocks, not the live tail.
M49_TEXT_CACHE_REPRESENTATION: str = "siglip2_post_block_22_fp32"
TEXT_CACHE_WIDTHS: dict[str, int] = {
    TEXT_CACHE_REPRESENTATION: 768,
    M49_TEXT_CACHE_REPRESENTATION: 1152,
}
# Legacy caches end after all eight executed vision blocks and round to BF16.
VISION_CACHE_REPRESENTATION: str = "siglip2_vision_post_block_7_bf16"
# The opt-in frozen prefix preserves its internal residual before live blocks 7–8.
VISION_PREFIX_CACHE_REPRESENTATION: str = "siglip2_vision_post_block_5_fp32"
VISION_CACHE_DEPTHS: dict[str, int] = {
    VISION_CACHE_REPRESENTATION: 8,
    VISION_PREFIX_CACHE_REPRESENTATION: 6,
}
CACHE_SHARD_SCHEMA_VERSION: str = "m634-frozen-feature-shard-v3"
CACHE_STAGING_SCHEMA_VERSION: str = "m634-cache-staging-owner-v2"
CACHE_SHARD_TARGET_BYTES: int = 512 * 1024 * 1024
# Relabeling changes only the example index and label/population bindings.
CACHE_OVERLAY_SCHEMA_VERSION: str = "m634-cache-overlay-v1"

# Exact top-level inventory for the immutable final cache manifest.
_FINAL_CACHE_MANIFEST_FIELDS: frozenset[str] = frozenset(
    {
        "schema_version",
        "kind",
        "cache_build_sha256",
        "dataset_snapshot_sha256",
        "roster_manifest_sha256",
        "labels_manifest_sha256",
        "m41_contract_sha256",
        "source_snapshot_manifest_sha256",
        "data_environment_sha256",
        "dtype",
        "contains_trainable_states",
        "record_keys",
        "example_index",
        "shards",
    }
)

# Text and opt-in vision-prefix manifests add one semantic cut-point field.
_TEXT_CACHE_MANIFEST_FIELDS: frozenset[str] = _FINAL_CACHE_MANIFEST_FIELDS | {
    "representation"
}
# Half-only vision caches retain the full mixed population identity and bind
# the authenticated roster used to execute native frozen prefixes online.
_HALF_VISION_CACHE_MANIFEST_FIELDS: frozenset[str] = frozenset(
    {"vision_half_res_only", "online_vision_roster_dir"}
)


@dataclass(frozen=True)
class CachePayloadIdentity:
    """Producer-time identity of one regular shard payload.

    Attributes:
        device (int): Filesystem device number.
        inode (int): File inode number.
        size_bytes (int): Exact payload size.
        mtime_ns (int): Nanosecond content-modification timestamp.
        ctime_ns (int): Nanosecond metadata-change timestamp.
    """

    device: int
    inode: int
    size_bytes: int
    mtime_ns: int
    ctime_ns: int


def cache_payload_identity(path: Path) -> CachePayloadIdentity:
    """Read the no-follow identity of one regular shard payload.

    Args:
        path (Path): Exact payload path.

    Returns:
        CachePayloadIdentity: Current regular-file identity.

    Raises:
        RuntimeError: The path is inaccessible or is not a regular file.
    """
    try:
        metadata: os.stat_result = path.lstat()
    except OSError as error:
        raise RuntimeError("cache shard payload identity is unavailable") from error
    if not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError("cache shard payload is no longer a regular file")
    return CachePayloadIdentity(
        device=metadata.st_dev,
        inode=metadata.st_ino,
        size_bytes=metadata.st_size,
        mtime_ns=metadata.st_mtime_ns,
        ctime_ns=metadata.st_ctime_ns,
    )


def cache_payload_identity_json(
    identity: CachePayloadIdentity,
) -> dict[str, int]:
    """Serialize one payload identity into its exact manifest shape.

    Args:
        identity (CachePayloadIdentity): Validated filesystem identity.

    Returns:
        dict[str, int]: Canonical JSON-compatible identity fields.
    """
    return {
        "device": identity.device,
        "inode": identity.inode,
        "size_bytes": identity.size_bytes,
        "mtime_ns": identity.mtime_ns,
        "ctime_ns": identity.ctime_ns,
    }


def parse_cache_payload_identity(value: object) -> CachePayloadIdentity:
    """Parse one exact payload-identity manifest object.

    Args:
        value (object): Untrusted decoded JSON value.

    Returns:
        CachePayloadIdentity: Validated identity.

    Raises:
        ValueError: The object has missing, extra, Boolean, or negative fields.
    """
    expected_fields: frozenset[str] = frozenset(
        {"device", "inode", "size_bytes", "mtime_ns", "ctime_ns"}
    )
    if not isinstance(value, dict) or set(value) != expected_fields:
        raise ValueError("cache payload identity field inventory is invalid")
    payload: dict[str, object] = cast(dict[str, object], value)
    fields: dict[str, int] = {}
    for name in expected_fields:
        field: object = payload.get(name)
        if not isinstance(field, int) or isinstance(field, bool) or field < 0:
            raise ValueError(f"cache payload identity {name} is invalid")
        fields[name] = field
    return CachePayloadIdentity(
        device=fields["device"],
        inode=fields["inode"],
        size_bytes=fields["size_bytes"],
        mtime_ns=fields["mtime_ns"],
        ctime_ns=fields["ctime_ns"],
    )


def vision_cache_representation(prefix_depth: int) -> str:
    """Return the semantic identity of an approved frozen vision boundary.

    Args:
        prefix_depth (int): Six frozen blocks or the legacy eight-block output.

    Returns:
        str: Exact representation identity.

    Raises:
        ValueError: The depth is neither six nor eight, or is Boolean.
    """
    if (
        not isinstance(prefix_depth, int)
        or isinstance(prefix_depth, bool)
        or prefix_depth not in (6, 8)
    ):
        raise ValueError("vision cache prefix depth must be 6 or 8")
    return (
        VISION_PREFIX_CACHE_REPRESENTATION
        if prefix_depth == 6
        else VISION_CACHE_REPRESENTATION
    )


def cache_dtype(kind: CacheKind, representation: str | None = None) -> CacheDtype:
    """Return the exact hidden-state dtype for one cache role.

    Text stays FP32 at the internal residual boundary so cached training and
    uncached deployment execute the inherited text tail identically. Vision
    remains BF16 at the legacy complete eight-block output. A six-block vision
    prefix likewise stays FP32 until its live tail reaches that old boundary.

    Args:
        kind (CacheKind): Vision or text cache role.
        representation (str | None): Explicit cut identity, or the legacy role.

    Returns:
        CacheDtype: Manifest/shard dtype name.

    Raises:
        ValueError: An explicit representation is invalid for the cache role.
    """
    if representation is not None and representation not in (
        TEXT_CACHE_WIDTHS if kind == "text" else VISION_CACHE_DEPTHS
    ):
        raise ValueError("cache representation is invalid for its role")
    return (
        "float32"
        if kind == "text" or representation == VISION_PREFIX_CACHE_REPRESENTATION
        else "bfloat16"
    )


def _require_sha256(value: str, field: str) -> None:
    """Require one lowercase SHA-256 digest.

    Args:
        value (str): Candidate digest.
        field (str): Diagnostic field name.

    Returns:
        None.

    Raises:
        ValueError: Digest is malformed.
    """
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{field} must be lowercase SHA-256")


def require_cache_producer_id(value: str) -> None:
    """Require one path-safe stable cache-producer identity.

    Cache jobs use ``slurm-<SLURM_JOB_ID>`` so the identity remains stable when
    SLURM requeues the allocation. Keeping this separate from the restart count
    lets a later incarnation clean only the same job's older partial shards.

    Args:
        value (str): Candidate stable producer identity.

    Returns:
        None.

    Raises:
        ValueError: The identity is empty, too long, or contains unsafe bytes.
    """
    if (
        not value
        or len(value) > 128
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]*", value) is None
    ):
        raise ValueError("cache producer identity is malformed")


def _validate_final_cache_payload(
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Validate the exact immutable final-cache manifest schema.

    Args:
        payload (Mapping[str, object]): Candidate final manifest.

    Returns:
        dict[str, object]: Plain validated payload preserving insertion order.

    Raises:
        ValueError: The schema, provenance, or inventory is malformed.
    """
    manifest: dict[str, object] = dict(payload)
    kind: object = manifest.get("kind")
    expected_fields: frozenset[str] = (
        _TEXT_CACHE_MANIFEST_FIELDS
        if kind == "text" or "representation" in manifest
        else _FINAL_CACHE_MANIFEST_FIELDS
    )
    if _HALF_VISION_CACHE_MANIFEST_FIELDS & manifest.keys():
        expected_fields |= _HALF_VISION_CACHE_MANIFEST_FIELDS
        roster_dir: object = manifest.get("online_vision_roster_dir")
        if (
            kind != "vision"
            or manifest.get("vision_half_res_only") is not True
            or manifest.get("representation") != VISION_PREFIX_CACHE_REPRESENTATION
            or not isinstance(roster_dir, str)
            or not Path(roster_dir).is_absolute()
        ):
            raise ValueError("half-only vision cache policy is invalid")
    if set(manifest) != expected_fields:
        raise ValueError("final cache manifest field inventory is invalid")
    expected_schema: str = (
        TEXT_CACHE_SCHEMA_VERSION if kind == "text" else CACHE_SCHEMA_VERSION
    )
    if manifest.get("schema_version") != expected_schema:
        raise ValueError("unsupported cache manifest schema")
    if kind not in {"vision", "text"}:
        raise ValueError("final cache manifest kind is invalid")
    if kind == "text" and manifest.get("representation") not in TEXT_CACHE_WIDTHS:
        raise ValueError("text cache representation is invalid")
    representation: object = manifest.get("representation")
    if "representation" in manifest and not isinstance(representation, str):
        raise ValueError("cache representation is invalid")
    if manifest.get("dtype") != cache_dtype(
        cast(CacheKind, kind), cast(str | None, representation)
    ):
        raise ValueError("frozen feature cache dtype differs from its role")
    if manifest.get("contains_trainable_states") is not False:
        raise ValueError("cache must contain frozen tower outputs only")
    for field in (
        "cache_build_sha256",
        "dataset_snapshot_sha256",
        "roster_manifest_sha256",
        "labels_manifest_sha256",
        "m41_contract_sha256",
        "source_snapshot_manifest_sha256",
        "data_environment_sha256",
    ):
        digest: object = manifest.get(field)
        if not isinstance(digest, str):
            raise ValueError(f"final cache manifest lacks {field}")
        _require_sha256(digest, field)

    records_value: object = manifest.get("record_keys")
    if not isinstance(records_value, list) or any(
        not isinstance(record, str) for record in records_value
    ):
        raise ValueError("cache record keys are malformed")
    record_keys: list[str] = cast(list[str], records_value)
    if len(record_keys) != len(set(record_keys)):
        raise ValueError("cache record keys are duplicated")
    for record_key in record_keys:
        _require_sha256(record_key, "record_key")

    index_value: object = manifest.get("example_index")
    if not isinstance(index_value, dict) or set(index_value) != {
        "filename",
        "sha256",
    }:
        raise ValueError("cache example-index identity is malformed")
    index: dict[str, object] = cast(dict[str, object], index_value)
    index_filename: object = index.get("filename")
    index_sha256: object = index.get("sha256")
    if (
        not isinstance(index_filename, str)
        or Path(index_filename).name != index_filename
        or index_filename in {".", ".."}
        or not isinstance(index_sha256, str)
    ):
        raise ValueError("cache example-index identity is malformed")
    _require_sha256(index_sha256, "example_index.sha256")

    shards_value: object = manifest.get("shards")
    if not isinstance(shards_value, list):
        raise ValueError("cache shard inventory is malformed")
    for index_number, shard_value in enumerate(shards_value):
        if not isinstance(shard_value, dict) or set(shard_value) != {
            "directory",
            "manifest_sha256",
        }:
            raise ValueError("cache shard identity is malformed")
        shard: dict[str, object] = cast(dict[str, object], shard_value)
        directory: object = shard.get("directory")
        manifest_sha256: object = shard.get("manifest_sha256")
        if directory != f"shard_{index_number:05d}" or not isinstance(
            manifest_sha256, str
        ):
            raise ValueError("cache shard directory inventory is noncanonical")
        _require_sha256(manifest_sha256, "shard.manifest_sha256")
    return manifest


def _existing_file_matches(path: Path, expected: bytes, *, label: str) -> bool:
    """Return whether a present regular file has the exact expected bytes.

    Args:
        path (Path): Create-only publication destination.
        expected (bytes): Exact canonical bytes.
        label (str): Artifact name used in diagnostics.

    Returns:
        bool: ``True`` for an exact existing file and ``False`` when absent.

    Raises:
        RuntimeError: A present destination is unsafe, unreadable, or conflicting.
    """
    if not path.exists() and not path.is_symlink():
        return False
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"existing {label} destination is unsafe: {path}")
    try:
        observed: bytes = path.read_bytes()
    except OSError as error:
        raise RuntimeError(f"existing {label} is unreadable: {path}") from error
    if observed != expected:
        raise RuntimeError(f"existing {label} conflicts: {path}")
    return True


def _publish_create_only(path: Path, payload: bytes, *, label: str) -> None:
    """Publish bytes atomically without ever replacing another publisher.

    A unique same-directory staging file is hard-linked into the final name.
    The hard link is an atomic create-only operation: exactly matching race
    losers are no-ops, while any different or unsafe existing target fails.

    Args:
        path (Path): Final publication path.
        payload (bytes): Exact immutable bytes.
        label (str): Artifact name used in diagnostics.

    Returns:
        None.

    Raises:
        RuntimeError: A present destination conflicts or is unsafe.
        OSError: Staging or publication fails for another filesystem reason.
    """
    if _existing_file_matches(path, payload, label=label):
        return
    temporary: Path = path.with_name(
        f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    )
    try:
        with temporary.open("xb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if not _existing_file_matches(path, payload, label=label):
                raise RuntimeError(f"{label} publication race lost without a target")
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class VisionCacheKey:
    """Exact frozen-vision identity, independent of run mode/architecture.

    Attributes:
        dataset_snapshot_sha256 (str): Pinned dataset snapshot.
        roster_manifest_sha256 (str): Exact M6.3.2 roster manifest.
        labels_manifest_sha256 (str): Exact M6.3.3 label-bundle manifest.
        media_sha256 (str): Exact physical video bytes.
        sampled_frames_sha256 (str): Ordered sampled timestamps/frame identities.
        sampled_geometry_sha256 (str): Ordered frame/patch geometry and padding.
        processor_sha256 (str): Frozen processor contract.
        model_sha256 (str): Frozen SigLIP vision model identity.
        representation (str): Exact frozen boundary; legacy eight-block BF16
            remains implicit in canonical key bytes.
    """

    dataset_snapshot_sha256: str
    roster_manifest_sha256: str
    labels_manifest_sha256: str
    media_sha256: str
    sampled_frames_sha256: str
    sampled_geometry_sha256: str
    processor_sha256: str
    model_sha256: str
    representation: str = VISION_CACHE_REPRESENTATION

    def __post_init__(self) -> None:
        """Validate every exact vision-key component.

        Returns:
            None.

        Raises:
            ValueError: A digest or frozen-boundary representation is invalid.
        """
        for field, value in asdict(self).items():
            if field != "representation":
                _require_sha256(cast(str, value), field)
        if self.representation not in VISION_CACHE_DEPTHS:
            raise ValueError("vision cache representation is invalid")

    @property
    def sha256(self) -> str:
        """Return the canonical cache-record key.

        Returns:
            str: Lowercase SHA-256 digest.
        """
        identity: dict[str, str] = cast(dict[str, str], asdict(self))
        if self.representation == VISION_CACHE_REPRESENTATION:
            del identity["representation"]
        return hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TextCacheKey:
    """Exact frozen-text identity, independent of run mode/architecture.

    Attributes:
        dataset_snapshot_sha256 (str): Pinned dataset snapshot.
        roster_manifest_sha256 (str): Exact M6.3.2 roster manifest.
        labels_manifest_sha256 (str): Exact M6.3.3 label-bundle manifest.
        prompt_sha256 (str): Exact rendered prompt bytes.
        tokenizer_sha256 (str): Tokenizer/config identity.
        model_sha256 (str): Frozen SigLIP text model identity.
        representation (str): Exact frozen text cut; defaults to the v1 cut.
    """

    dataset_snapshot_sha256: str
    roster_manifest_sha256: str
    labels_manifest_sha256: str
    prompt_sha256: str
    tokenizer_sha256: str
    model_sha256: str
    representation: str = TEXT_CACHE_REPRESENTATION

    def __post_init__(self) -> None:
        """Validate every exact text-key component.

        Returns:
            None.

        Raises:
            ValueError: A component is not SHA-256.
        """
        for field, value in asdict(self).items():
            if field != "representation":
                _require_sha256(cast(str, value), field)
        if self.representation not in TEXT_CACHE_WIDTHS:
            raise ValueError("text cache representation is invalid")

    @property
    def sha256(self) -> str:
        """Return the canonical cache-record key.

        Returns:
            str: Lowercase SHA-256 digest.
        """
        identity: dict[str, str] = cast(dict[str, str], asdict(self))
        return hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CacheBinding:
    """Authenticated manifest identities for both frozen tower caches.

    Attributes:
        vision_manifest_sha256 (str): Vision cache manifest digest.
        text_manifest_sha256 (str): Text cache manifest digest.
        population_sha256 (str): Exact all-category generation population.
    """

    vision_manifest_sha256: str
    text_manifest_sha256: str
    population_sha256: str

    def __post_init__(self) -> None:
        """Validate both manifest digests.

        Returns:
            None.

        Raises:
            ValueError: A digest is malformed.
        """
        _require_sha256(self.vision_manifest_sha256, "vision_manifest_sha256")
        _require_sha256(self.text_manifest_sha256, "text_manifest_sha256")
        _require_sha256(self.population_sha256, "population_sha256")


def unique_cache_keys(
    keys: tuple[VisionCacheKey, ...] | tuple[TextCacheKey, ...],
) -> tuple[str, ...]:
    """Deduplicate exact cache keys in stable first-occurrence order.

    Args:
        keys (tuple[VisionCacheKey, ...] | tuple[TextCacheKey, ...]): Requested
            frozen outputs across architectures, modes, and epochs.

    Returns:
        tuple[str, ...]: Unique canonical record digests.
    """
    return tuple(dict.fromkeys(key.sha256 for key in keys))


def shard_target_reached(*, actual_bytes: int, record_count: int) -> bool:
    """Apply the M4.1-compatible size-targeted shard close rule.

    Args:
        actual_bytes (int): Current role-specific payload bytes.
        record_count (int): Current records in the shard.

    Returns:
        bool: Whether a non-empty shard reached the 512-MiB target.

    Raises:
        ValueError: Counts are negative.
    """
    if actual_bytes < 0 or record_count < 0:
        raise ValueError("cache shard sizes must be non-negative")
    return record_count > 0 and actual_bytes >= CACHE_SHARD_TARGET_BYTES


def require_exact_cache_coverage(
    expected_record_keys: tuple[str, ...], produced_record_keys: tuple[str, ...]
) -> None:
    """Fail the whole build instead of changing roster membership on errors.

    Args:
        expected_record_keys (tuple[str, ...]): Deterministic deduplicated worklist.
        produced_record_keys (tuple[str, ...]): Successfully cached record keys.

    Returns:
        None.

    Raises:
        ValueError: Produced keys are missing, extra, duplicated, or reordered.
    """
    if produced_record_keys != expected_record_keys:
        raise ValueError("cache output does not exactly cover its pinned worklist")


def cleanup_owned_cache_staging(
    root: Path,
    *,
    cache_build_sha256: str,
    producer_id: str,
    restart_count: int,
) -> None:
    """Remove only this array task's shards from older restart incarnations.

    The function first authenticates the complete staging inventory. It makes
    no deletion if a current/future same-task incarnation is present. Foreign
    array tasks are identified from their canonical basenames and left
    untouched; the after-array finalizer authenticates the complete inventory.

    Args:
        root (Path): Existing cache-kind root.
        cache_build_sha256 (str): Digest of the complete cache build identity.
        producer_id (str): Stable producer identity across requeues.
        restart_count (int): Current nonnegative SLURM restart count.

    Returns:
        None.

    Raises:
        ValueError: A caller identity or restart count is malformed.
        RuntimeError: A candidate stage is unsafe, malformed, or belongs to a
            current/future same-task incarnation.
    """
    _require_sha256(cache_build_sha256, "cache_build_sha256")
    require_cache_producer_id(producer_id)
    if restart_count < 0:
        raise ValueError("cache restart count must be non-negative")
    pattern: re.Pattern[str] = re.compile(
        r"\.shard_(?P<index>[0-9]{5})\.incomplete\."
        r"(?P<producer>[A-Za-z0-9][A-Za-z0-9._:-]{0,127})\."
        r"r(?P<restart>[0-9]+)"
    )
    removable: list[Path] = []
    for child in root.iterdir():
        match: re.Match[str] | None = pattern.fullmatch(child.name)
        if match is None:
            continue
        # Do not stat or open a foreign worker's live stage. It may atomically
        # rename/remove that directory at any time, and this helper will never
        # mutate it. Cross-worker authentication belongs to the finalizer after
        # the complete array has drained.
        if match.group("producer") != producer_id:
            continue
        if child.is_symlink() or not child.is_dir():
            raise RuntimeError("cache staging candidate is not a safe directory")
        marker: Path = child / "owner.json"
        try:
            raw: str = marker.read_text(encoding="utf-8")
            value: object = json.loads(raw)
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise RuntimeError(
                "cache staging ownership marker is unreadable"
            ) from error
        if not isinstance(value, dict) or raw != canonical_json(value) + "\n":
            raise RuntimeError("cache staging ownership marker is not canonical")
        owner: dict[str, object] = cast(dict[str, object], value)
        owner_restart: int = int(match.group("restart"))
        marker_restart: object = owner.get("restart_count")
        if (
            set(owner)
            != {
                "schema_version",
                "cache_build_sha256",
                "producer_id",
                "restart_count",
                "shard_index",
            }
            or owner.get("schema_version") != CACHE_STAGING_SCHEMA_VERSION
            or owner.get("shard_index") != int(match.group("index"))
            or owner.get("producer_id") != match.group("producer")
            or not isinstance(marker_restart, int)
            or isinstance(marker_restart, bool)
            or marker_restart != owner_restart
        ):
            raise RuntimeError("cache staging ownership marker is malformed")
        if (
            owner.get("cache_build_sha256") != cache_build_sha256
            or owner.get("producer_id") != producer_id
        ):
            continue
        if owner_restart >= restart_count:
            raise RuntimeError("cache staging belongs to a live producer incarnation")
        removable.append(child)
    for child in removable:
        shutil.rmtree(child)


def retire_same_build_cache_staging(
    root: Path,
    *,
    cache_build_sha256: str,
) -> None:
    """Retire inert same-build stages after exact completed-shard coverage.

    This is a finalizer-only recovery boundary. Its caller must run after the
    current worker array succeeds and after every prior attempt has drained.
    The complete incomplete-stage inventory is authenticated before anything
    is deleted, so a malformed marker or another build leaves every stage
    untouched and fails closed.

    Args:
        root (Path): Kind-specific cache root with exact completed coverage.
        cache_build_sha256 (str): Expected complete cache-build identity.

    Returns:
        None.

    Raises:
        ValueError: The expected build digest is malformed.
        RuntimeError: A stage path, owner marker, or build identity differs.
    """
    _require_sha256(cache_build_sha256, "cache_build_sha256")
    pattern: re.Pattern[str] = re.compile(
        r"\.shard_(?P<index>[0-9]{5})\.incomplete\."
        r"(?P<producer>[A-Za-z0-9][A-Za-z0-9._:-]{0,127})\."
        r"r(?P<restart>[0-9]+)"
    )
    removable: list[Path] = []
    for child in root.iterdir():
        if ".incomplete." not in child.name:
            continue
        match: re.Match[str] | None = pattern.fullmatch(child.name)
        if match is None or child.is_symlink() or not child.is_dir():
            raise RuntimeError("cache staging candidate is malformed or unsafe")
        marker: Path = child / "owner.json"
        try:
            raw: str = marker.read_text(encoding="utf-8")
            value: object = json.loads(raw)
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise RuntimeError(
                "cache staging ownership marker is unreadable"
            ) from error
        if not isinstance(value, dict) or raw != canonical_json(value) + "\n":
            raise RuntimeError("cache staging ownership marker is not canonical")
        owner: dict[str, object] = cast(dict[str, object], value)
        owner_build: object = owner.get("cache_build_sha256")
        owner_producer: object = owner.get("producer_id")
        owner_restart: object = owner.get("restart_count")
        owner_index: object = owner.get("shard_index")
        try:
            if not isinstance(owner_build, str):
                raise ValueError("owner build digest is not a string")
            _require_sha256(owner_build, "owner.cache_build_sha256")
            if not isinstance(owner_producer, str):
                raise ValueError("owner producer is not a string")
            require_cache_producer_id(owner_producer)
        except ValueError as error:
            raise RuntimeError("cache staging ownership marker is malformed") from error
        if (
            set(owner)
            != {
                "schema_version",
                "cache_build_sha256",
                "producer_id",
                "restart_count",
                "shard_index",
            }
            or owner.get("schema_version") != CACHE_STAGING_SCHEMA_VERSION
            or owner_producer != match.group("producer")
            or not isinstance(owner_restart, int)
            or isinstance(owner_restart, bool)
            or owner_restart != int(match.group("restart"))
            or match.group("restart") != str(owner_restart)
            or not isinstance(owner_index, int)
            or isinstance(owner_index, bool)
            or owner_index != int(match.group("index"))
        ):
            raise RuntimeError("cache staging ownership marker is malformed")
        if owner_build != cache_build_sha256:
            raise RuntimeError("cache staging belongs to a foreign cache build")
        removable.append(child)
    for child in removable:
        shutil.rmtree(child)


def retire_completed_cache_owner(
    shard: Path,
    *,
    index: int,
    cache_build_sha256: str,
    producer_id: str | None,
) -> None:
    """Authenticate and retire an owner marker carried through shard rename.

    The marker deliberately survives the atomic staging-to-completed rename.
    A kill immediately after that rename therefore leaves a completed shard
    whose ownership can still be authenticated and finalized by a retry.

    Args:
        shard (Path): Authenticated completed shard directory.
        index (int): Deterministic shard index.
        cache_build_sha256 (str): Digest of the complete cache build identity.
        producer_id (str | None): Expected producer, or ``None`` to accept any
            well-formed owner of the exact build and shard during a clean
            refire/finalization.

    Returns:
        None.

    Raises:
        ValueError: Inputs are malformed.
        RuntimeError: A present ownership marker is unsafe or differs.
    """
    if index < 0:
        raise ValueError("cache shard index must be non-negative")
    _require_sha256(cache_build_sha256, "cache_build_sha256")
    if producer_id is not None:
        require_cache_producer_id(producer_id)
    marker: Path = shard / "owner.json"
    if not marker.exists() and not marker.is_symlink():
        return
    if marker.is_symlink() or not marker.is_file():
        raise RuntimeError("completed cache ownership marker is unsafe")
    try:
        raw: str = marker.read_text(encoding="utf-8")
        value: object = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError("completed cache ownership marker is unreadable") from error
    if not isinstance(value, dict) or raw != canonical_json(value) + "\n":
        raise RuntimeError("completed cache ownership marker is not canonical")
    owner: dict[str, object] = cast(dict[str, object], value)
    restart_count: object = owner.get("restart_count")
    owner_producer: object = owner.get("producer_id")
    try:
        if not isinstance(owner_producer, str):
            raise ValueError("owner producer is not a string")
        require_cache_producer_id(owner_producer)
    except ValueError as error:
        raise RuntimeError(
            "completed cache ownership marker belongs elsewhere"
        ) from error
    if (
        set(owner)
        != {
            "schema_version",
            "cache_build_sha256",
            "producer_id",
            "restart_count",
            "shard_index",
        }
        or owner.get("schema_version") != CACHE_STAGING_SCHEMA_VERSION
        or owner.get("cache_build_sha256") != cache_build_sha256
        or (producer_id is not None and owner_producer != producer_id)
        or owner.get("shard_index") != index
        or not isinstance(restart_count, int)
        or isinstance(restart_count, bool)
        or restart_count < 0
    ):
        raise RuntimeError("completed cache ownership marker belongs elsewhere")
    marker.unlink()


def prepare_cache_shard_staging(
    root: Path,
    *,
    index: int,
    restart_count: int,
    cache_build_sha256: str,
    producer_id: str,
) -> Path:
    """Clean this task's stale staging and create one owned shard directory.

    Args:
        root (Path): Existing cache-kind root.
        index (int): Deterministic shard index about to be built.
        restart_count (int): Nonnegative SLURM restart count.
        cache_build_sha256 (str): Digest of the complete cache build identity.
        producer_id (str): Stable producer identity across requeues.

    Returns:
        Path: Newly created, authenticated staging directory.

    Raises:
        ValueError: Inputs or an owned staging marker are malformed.
        RuntimeError: A candidate staging path is unsafe or belongs elsewhere.
    """
    if index < 0 or restart_count < 0:
        raise ValueError("cache shard index and restart count must be non-negative")
    require_cache_producer_id(producer_id)
    cleanup_owned_cache_staging(
        root,
        cache_build_sha256=cache_build_sha256,
        producer_id=producer_id,
        restart_count=restart_count,
    )
    staging: Path = root / (
        f".shard_{index:05d}.incomplete.{producer_id}.r{restart_count}"
    )
    if staging.exists() or staging.is_symlink():
        raise RuntimeError("cache staging path is occupied by another build")
    owner_payload: dict[str, object] = {
        "schema_version": CACHE_STAGING_SCHEMA_VERSION,
        "cache_build_sha256": cache_build_sha256,
        "producer_id": producer_id,
        "restart_count": restart_count,
        "shard_index": index,
    }
    temporary: Path = root / (
        f".cache-stage-owner.tmp.{producer_id}.{os.getpid()}.{index}"
    )
    if temporary.exists() or temporary.is_symlink():
        raise RuntimeError("cache staging-owner temporary path is occupied")
    temporary.mkdir()
    try:
        (temporary / "owner.json").write_text(
            canonical_json(owner_payload) + "\n", encoding="utf-8"
        )
        os.replace(temporary, staging)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return staging


def publish_final_cache_manifest(path: Path, payload: Mapping[str, object]) -> Path:
    """Create-only publish the final cache manifest after every shard succeeds.

    Args:
        path (Path): Final manifest path, optionally already exact.
        payload (Mapping[str, object]): Complete cache identity and shard inventory.

    Returns:
        Path: Resolved final manifest.

    Raises:
        RuntimeError: An existing final manifest is unsafe or differs.
        ValueError: Payload is not the frozen-only final cache schema.
        OSError: Staging or create-only publication fails.
    """
    manifest: dict[str, object] = _validate_final_cache_payload(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded: bytes = (canonical_json(manifest) + "\n").encode("utf-8")
    if _existing_file_matches(path, encoded, label="cache manifest"):
        return path.resolve()
    if any(
        child.is_dir() and ".incomplete." in child.name
        for child in path.parent.iterdir()
    ):
        if _existing_file_matches(path, encoded, label="cache manifest"):
            return path.resolve()
        raise ValueError("cannot publish final manifest while a shard is in progress")
    _publish_create_only(path, encoded, label="cache manifest")
    return path.resolve()


def load_cache_manifest(
    path: Path,
    *,
    expected_manifest_sha256: str,
    expected_dataset_snapshot_sha256: str,
    expected_roster_manifest_sha256: str,
    expected_labels_manifest_sha256: str,
    expected_m41_contract_sha256: str,
    expected_kind: CacheKind,
    expected_vision_prefix_depth: int | None = None,
) -> dict[str, object]:
    """Authenticate one canonical frozen-output cache manifest.

    This boundary accepts legacy BF16 eight-block vision, FP32 six-block vision
    residuals, and FP32 text-prefix output. Query vectors,
    prompt-query blocks, Q-Former states, and heads are trainable and therefore
    forbidden from cache manifests. The externally pinned manifest digest
    authenticates the cache producer's source snapshot and data environment;
    those producer identities are provenance, not requirements on a later
    cache-only consumer. Dataset, roster, labels, and M4.1 remain semantic
    compatibility identities and must match the consumer's requested inputs.
    Selected-mask overlays authenticate the original manifest and subset index,
    retaining its producer/shard identities while replacing only label bindings.

    Args:
        path (Path): Manifest JSON file.
        expected_manifest_sha256 (str): Externally pinned exact byte digest.
        expected_dataset_snapshot_sha256 (str): Pinned dataset snapshot.
        expected_roster_manifest_sha256 (str): Exact M6.3.2 roster manifest.
        expected_labels_manifest_sha256 (str): Exact M6.3.3 labels manifest.
        expected_m41_contract_sha256 (str): Exact frozen M4.1 export contract.
        expected_kind (CacheKind): Vision or text cache role.
        expected_vision_prefix_depth (int | None): Required vision boundary, or
            None when the consumer accepts either authenticated representation.

    Returns:
        dict[str, object]: Authenticated original contract, optionally hydrated
            with new label bindings and ``source_cache`` shard location.

    Raises:
        FileNotFoundError: Manifest is absent.
        ValueError: Bytes, identity, dtype, contents, or record keys mismatch.
    """
    _require_sha256(expected_manifest_sha256, "expected_manifest_sha256")
    _require_sha256(
        expected_dataset_snapshot_sha256, "expected_dataset_snapshot_sha256"
    )
    _require_sha256(expected_roster_manifest_sha256, "expected_roster_manifest_sha256")
    _require_sha256(expected_labels_manifest_sha256, "expected_labels_manifest_sha256")
    _require_sha256(expected_m41_contract_sha256, "expected_m41_contract_sha256")
    manifest: dict[str, object] = _read_cache_json(path, expected_manifest_sha256)
    if manifest.get("schema_version") == CACHE_OVERLAY_SCHEMA_VERSION:
        manifest = _load_cache_overlay(path.parent, manifest)
    else:
        manifest = _validate_final_cache_payload(manifest)
    if manifest.get("kind") != expected_kind:
        raise ValueError("cache kind differs")
    if expected_vision_prefix_depth is not None:
        if expected_kind != "vision" or manifest.get(
            "representation", VISION_CACHE_REPRESENTATION
        ) != vision_cache_representation(expected_vision_prefix_depth):
            raise ValueError("vision cache prefix depth differs")
    if manifest.get("dataset_snapshot_sha256") != expected_dataset_snapshot_sha256:
        raise ValueError("cache dataset snapshot digest differs")
    expected_compatibility: dict[str, str] = {
        "roster_manifest_sha256": expected_roster_manifest_sha256,
        "labels_manifest_sha256": expected_labels_manifest_sha256,
        "m41_contract_sha256": expected_m41_contract_sha256,
    }
    for field, expected_digest in expected_compatibility.items():
        compatibility_digest: object = manifest.get(field)
        if not isinstance(compatibility_digest, str):
            raise ValueError(f"cache {field} is absent")
        _require_sha256(compatibility_digest, field)
        if compatibility_digest != expected_digest:
            raise ValueError(f"cache {field} differs")
    return manifest


def _read_cache_json(path: Path, digest: str) -> dict[str, object]:
    """Authenticate one small canonical manifest without reading feature bytes.

    Args:
        path (Path): Regular JSON artifact.
        digest (str): Exact expected SHA-256.

    Returns:
        dict[str, object]: Authenticated metadata.

    Raises:
        FileNotFoundError: Metadata is absent.
        ValueError: File identity, JSON type, or canonical bytes differ.
    """
    _require_sha256(digest, "cache metadata digest")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("cache metadata must be a regular file")
    raw: bytes = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("cache manifest digest differs")
    value: object = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict) or raw != (canonical_json(value) + "\n").encode():
        raise ValueError("cache metadata is not a canonical JSON object")
    return cast(dict[str, object], value)


def load_cache_index(root: Path, identity: Mapping[str, object]) -> dict[str, str]:
    """Read the authenticated example-to-record index shared by both cache modes.

    Args:
        root (Path): Real cache directory.
        identity (Mapping[str, object]): Index filename and exact SHA-256.

    Returns:
        dict[str, str]: Immutable example-to-record mappings.

    Raises:
        ValueError: Directory, filename, digest, or mappings are malformed.
    """
    filename: object = identity.get("filename")
    digest: object = identity.get("sha256")
    if (
        root.is_symlink()
        or not root.is_dir()
        or set(identity) != {"filename", "sha256"}
        or not isinstance(filename, str)
        or filename in {".", ".."}
        or Path(filename).name != filename
        or not isinstance(digest, str)
    ):
        raise ValueError("cache example-index identity is malformed")
    payload: dict[str, object] = _read_cache_json(root / filename, digest)
    examples: object = payload.get("examples")
    if (
        set(payload) != {"examples"}
        or not isinstance(examples, dict)
        or any(
            not isinstance(key, str)
            or not key
            or not isinstance(value, str)
            or not value
            for key, value in examples.items()
        )
    ):
        raise ValueError("cache example index mapping is malformed")
    return cast(dict[str, str], examples)


def _load_cache_overlay(root: Path, overlay: Mapping[str, object]) -> dict[str, object]:
    """Bind a new label/index population to one unchanged original feature cache.

    Args:
        root (Path): Overlay directory containing its new example index.
        overlay (Mapping[str, object]): Authenticated overlay manifest.

    Returns:
        dict[str, object]: Original frozen-feature contract with new label bindings.
            ``source_cache`` points readers to the authenticated original shards.

    Raises:
        ValueError: Source identity, immutable contracts, or subset mapping differ.
    """
    fields: set[str] = {
        "schema_version",
        "kind",
        "source_cache",
        "example_index",
        "dataset_snapshot_sha256",
        "labels_manifest_sha256",
        "roster_manifest_sha256",
        "m41_contract_sha256",
    }
    source: object = overlay.get("source_cache")
    if (
        set(overlay) != fields
        or not isinstance(source, dict)
        or set(source) != {"root", "manifest_sha256"}
    ):
        raise ValueError("cache overlay field inventory differs")
    source_root_value: object = source.get("root")
    source_digest: object = source.get("manifest_sha256")
    if not isinstance(source_root_value, str) or not isinstance(source_digest, str):
        raise ValueError("cache overlay source identity is malformed")
    source_root: Path = Path(source_root_value)
    if (
        not source_root.is_absolute()
        or source_root.is_symlink()
        or not source_root.is_dir()
    ):
        raise ValueError("cache overlay source must be a real absolute directory")
    original: dict[str, object] = _validate_final_cache_payload(
        _read_cache_json(source_root / "manifest.json", source_digest)
    )
    for name in ("kind", "roster_manifest_sha256", "m41_contract_sha256"):
        if overlay.get(name) != original[name]:
            raise ValueError(f"cache overlay changes immutable {name}")
    index_identity: object = overlay.get("example_index")
    if not isinstance(index_identity, dict):
        raise ValueError("cache overlay lacks its example index")
    selected: dict[str, str] = load_cache_index(root, index_identity)
    original_index: dict[str, str] = load_cache_index(
        source_root, cast(Mapping[str, object], original["example_index"])
    )
    if not selected or any(
        original_index.get(key) != value for key, value in selected.items()
    ):
        raise ValueError("cache overlay is not an exact subset of its original index")
    return {
        **original,
        **{key: value for key, value in overlay.items() if key != "schema_version"},
    }
