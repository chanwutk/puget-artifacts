# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Deterministic sharded BF16 feature caches for M4.1.

Each shard stores ragged feature sequences by concatenation plus explicit
offsets, masks, and spatial shapes.  A typed Parquet index names the shard and
row; a compact manifest is atomically published last and is therefore the sole
cache-completion marker.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast, TypeAlias

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors import safe_open, SafetensorError
from safetensors.torch import save_file

from .config import (
    BackboneRoute,
    CACHE_ALLOCATION_CEILING_BYTES,
    CACHE_CONTINGENCY,
    CACHE_SCHEMA_VERSION,
    CACHE_SHARD_TARGET_BYTES,
    JsonValue,
    native_data_identity_fields,
    NativeDataMode,
    validate_vision_position_mode,
    vision_position_identity_fields,
    VisionPositionMode,
)

# Hidden features are always the fixed SigLIP2 base width.
HIDDEN_WIDTH: int = 768

# Per-shard checkpoints are an internal restart contract, separate from the
# externally consumed feature-cache schema and final manifest.
SHARD_RESUME_SCHEMA_VERSION: str = "m4.1-feature-cache-shard-resume-v1"

# The storage preflight serializes this fixed range through the production
# formats.  It spans fixed Patch32/text lengths and the NaFlex maximum while
# remaining small enough to run cheaply before any production cache write.
CACHE_OVERHEAD_PROBE_LENGTHS: tuple[int, ...] = (
    64,
    64,
    128,
    256,
    512,
    1_024,
    1_800,
    3_600,
)
CACHE_OVERHEAD_PROBE_SCHEMA_VERSION: str = "m4.1-cache-overhead-probe-v1"


class FeatureKind(StrEnum):
    """Encoder output represented by a cache."""

    VISION = "vision"
    TEXT = "text"


@dataclass(frozen=True, slots=True)
class CacheIdentity:
    """All semantic inputs that may affect cached feature values.

    Attributes:
        kind (FeatureKind): Vision or text encoder output.
        route (BackboneRoute): Matched SigLIP2 family.
        split (str): ``train`` or ``val``.
        m40_manifest_digest (str): Verified upstream corpus identity.
        repository (str): Hugging Face repository identifier.
        revision (str): Exact Hugging Face commit.
        vision_depth (int | None): Captured depth for vision caches.
        terminal_layer_norm (bool | None): Whether full-depth terminal norm ran.
        preprocessing_digest (str): Geometry/normalization/tokenization contract.
        vision_position_mode (VisionPositionMode): Vision position policy.
        native_data_coverage (NativeDataMode | None): Native-v5
            view kinds present in a vision cache; absent for historical and
            shared text caches.
        code_contract (str): Implementation compatibility marker.
        dtype (str): Serialized hidden-state dtype.
        schema_version (str): Cache schema version.
    """

    kind: FeatureKind
    route: BackboneRoute
    split: str
    m40_manifest_digest: str
    repository: str
    revision: str
    vision_depth: int | None
    terminal_layer_norm: bool | None
    preprocessing_digest: str
    code_contract: str = "m41-cache-contract-1"
    dtype: str = "bfloat16"
    schema_version: str = CACHE_SCHEMA_VERSION
    vision_position_mode: VisionPositionMode = VisionPositionMode.PRETRAINED
    native_data_coverage: NativeDataMode | None = None

    def __post_init__(self) -> None:
        """Validate identity fields before cache lookup or publication.

        Raises:
            ValueError: A required field or vision/text-specific field is invalid.
        """
        if self.split not in {"train", "val"}:
            raise ValueError("split must be train or val")
        required: tuple[str, ...] = (
            self.m40_manifest_digest,
            self.repository,
            self.revision,
            self.preprocessing_digest,
            self.code_contract,
        )
        if any(not value for value in required):
            raise ValueError("cache identity strings must be non-empty")
        if self.schema_version != CACHE_SCHEMA_VERSION:
            raise ValueError(f"unsupported cache schema: {self.schema_version}")
        if self.dtype != "bfloat16":
            raise ValueError("M4.1 encoder feature caches must use bfloat16")
        validate_vision_position_mode(self.route, self.vision_position_mode)
        if self.native_data_coverage is not None and (
            self.route is not BackboneRoute.NAFLEX
            or self.kind is not FeatureKind.VISION
        ):
            raise ValueError(
                "native NaFlex data coverage belongs only to naflex vision caches"
            )
        if (
            self.kind is FeatureKind.VISION
            and self.route is BackboneRoute.NAFLEX
            and self.vision_position_mode is VisionPositionMode.NONE
            and self.native_data_coverage is None
        ):
            raise ValueError(
                "positionless native NaFlex caches require explicit data coverage"
            )
        if self.kind is FeatureKind.VISION:
            if self.vision_depth not in {2, 4, 8, 12}:
                raise ValueError("vision cache depth must be 2, 4, 8, or 12")
            expected_norm: bool = self.vision_depth == 12
            if self.terminal_layer_norm is not expected_norm:
                raise ValueError("terminal LayerNorm must match vision depth")
        elif self.vision_depth is not None or self.terminal_layer_norm is not None:
            raise ValueError("text cache cannot declare vision-depth fields")
        if (
            self.kind is FeatureKind.TEXT
            and self.vision_position_mode is not VisionPositionMode.PRETRAINED
        ):
            raise ValueError("text caches have no vision-position policy")

    def payload(self) -> dict[str, JsonValue]:
        """Return a canonical JSON-safe mapping.

        Returns:
            dict[str, JsonValue]: Serializable identity.
        """
        values: dict[str, object] = asdict(self)
        values["kind"] = self.kind.value
        values["route"] = self.route.value
        values.pop("vision_position_mode")
        values.update(vision_position_identity_fields(self.vision_position_mode))
        values.pop("native_data_coverage")
        values.update(
            native_data_identity_fields(
                self.native_data_coverage,
                field_name="native_data_coverage",
            )
        )
        return dict(values)  # type: ignore[arg-type]

    def digest(self) -> str:
        """Return the stable SHA-256 cache identity.

        Returns:
            str: Lower-case hexadecimal digest.
        """
        encoded: bytes = json.dumps(
            self.payload(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return sha256(encoded).hexdigest()


def validate_native_cache_coverage(
    identity: CacheIdentity,
    requested_data_mode: NativeDataMode,
) -> None:
    """Require one authenticated vision cache to cover a native data cell.

    A cache produced with ``BOTH`` is a key-addressed superset and may be read
    by either single-view cell. The reverse is not true. Text caches stay shared
    and therefore never carry this vision-only coverage field.

    Args:
        identity (CacheIdentity): Authenticated cache identity.
        requested_data_mode (NativeDataMode): Training-cell data subset.

    Returns:
        None.

    Raises:
        RuntimeError: The identity is not a native NaFlex vision cache or does
            not contain every requested view kind.
    """
    if (
        identity.kind is not FeatureKind.VISION
        or identity.route is not BackboneRoute.NAFLEX
    ):
        raise RuntimeError("native data cells require a NaFlex vision cache")
    coverage: NativeDataMode | None = identity.native_data_coverage
    if coverage is None:
        raise RuntimeError("native NaFlex vision cache lacks explicit data coverage")
    available: frozenset[str] = frozenset(coverage.view_kinds)
    requested: frozenset[str] = frozenset(requested_data_mode.view_kinds)
    if not requested.issubset(available):
        raise RuntimeError(
            "native NaFlex vision cache coverage does not contain the requested "
            f"data mode: coverage={coverage.value} requested={requested_data_mode.value}"
        )


@dataclass(frozen=True, slots=True)
class FeatureRecord:
    """One ragged encoder feature record ready for serialization.

    Attributes:
        key (str): Stable ``vision_view_id`` or ``base_example_id``.
        hidden (torch.Tensor): Hidden states of shape ``(L, 768)``.
        attention_mask (torch.Tensor): Real-token mask of shape ``(L,)``.
        spatial_shape (tuple[int, int] | None): Vision grid height/width; absent
            for text features.
    """

    key: str
    hidden: torch.Tensor
    attention_mask: torch.Tensor
    spatial_shape: tuple[int, int] | None

    def validate(self, kind: FeatureKind) -> None:
        """Validate shape, mask, dtype, and feature-kind invariants.

        Args:
            kind (FeatureKind): Cache kind this record will enter.

        Returns:
            None.

        Raises:
            ValueError: The record violates the cache schema.
        """
        if not self.key:
            raise ValueError("cache record key must be non-empty")
        if self.hidden.ndim != 2 or self.hidden.shape[1] != HIDDEN_WIDTH:
            raise ValueError(f"hidden must have shape (L, {HIDDEN_WIDTH})")
        if self.hidden.dtype != torch.bfloat16:
            raise ValueError("cached hidden states must be bfloat16")
        if (
            self.attention_mask.ndim != 1
            or self.attention_mask.shape[0] != self.hidden.shape[0]
        ):
            raise ValueError("attention mask must have shape (L,)")
        if self.attention_mask.dtype != torch.bool:
            raise ValueError("attention mask must be bool")
        if self.hidden.shape[0] <= 0 or not bool(self.attention_mask.any().item()):
            raise ValueError("cache records must contain at least one real token")
        if kind is FeatureKind.VISION:
            if self.spatial_shape is None:
                raise ValueError("vision cache record requires spatial_shape")
            height: int = self.spatial_shape[0]
            width: int = self.spatial_shape[1]
            if height <= 0 or width <= 0:
                raise ValueError("vision spatial dimensions must be positive")
            if int(self.attention_mask.sum().item()) != height * width:
                raise ValueError("vision mask count must equal spatial grid area")
        elif self.spatial_shape is not None:
            raise ValueError("text cache record cannot have a spatial shape")

    @property
    def payload_bytes(self) -> int:
        """Return serialized tensor payload bytes excluding container overhead.

        Returns:
            int: Hidden, mask, and per-record offset/shape payload estimate.
        """
        hidden_bytes: int = self.hidden.numel() * self.hidden.element_size()
        mask_bytes: int = (
            self.attention_mask.numel() * self.attention_mask.element_size()
        )
        return hidden_bytes + mask_bytes + 4 * 8


@dataclass(frozen=True, slots=True)
class CacheProjection:
    """Projected storage for one complete cache.

    Attributes:
        name (str): Human-readable cache cell.
        records (int): Number of unique entries.
        tokens (int): Concatenated sequence length.
        payload_bytes (int): Exact tensor payload estimate.
        overhead_bytes (int): Measured container and index overhead.
    """

    name: str
    records: int
    tokens: int
    payload_bytes: int
    overhead_bytes: int

    @property
    def projected_bytes(self) -> int:
        """Return payload plus overhead.

        Returns:
            int: Projected cache bytes.
        """
        return self.payload_bytes + self.overhead_bytes


@dataclass(frozen=True, slots=True)
class CacheOverheadMeasurement:
    """Measured serializer overhead from a deterministic cache-format probe.

    Attributes:
        schema_version (str): Versioned probe recipe.
        records (int): Number of representative index rows.
        tokens (int): Number of representative hidden-state rows.
        tensor_payload_bytes (int): Raw bytes held by the four shard tensors.
        safetensors_bytes (int): Complete serialized tensor-shard size.
        safetensors_overhead_bytes (int): Header/alignment bytes beyond tensors.
        parquet_bytes (int): Complete serialized typed-index size.
        total_overhead_bytes (int): Safetensors overhead plus Parquet bytes.
        overhead_fraction (float): Total overhead divided by tensor payload.
    """

    schema_version: str
    records: int
    tokens: int
    tensor_payload_bytes: int
    safetensors_bytes: int
    safetensors_overhead_bytes: int
    parquet_bytes: int
    total_overhead_bytes: int
    overhead_fraction: float


@dataclass(frozen=True, slots=True)
class StoragePreflight:
    """Complete cache-allocation decision.

    Attributes:
        projected_bytes (int): Sum before contingency.
        reserved_bytes (int): Projection plus fixed 20% contingency.
        ceiling_bytes (int): Approved allocation ceiling.
        available_bytes (int): Free bytes on selected filesystem.
        fits_ceiling (bool): Whether reservation is inside approved budget.
        fits_filesystem (bool): Whether reservation fits current free space.
    """

    projected_bytes: int
    reserved_bytes: int
    ceiling_bytes: int
    available_bytes: int
    fits_ceiling: bool
    fits_filesystem: bool

    @property
    def allowed(self) -> bool:
        """Return whether production writes may begin.

        Returns:
            bool: True only when both capacity gates pass.
        """
        return self.fits_ceiling and self.fits_filesystem


@dataclass(frozen=True, slots=True)
class CacheEntry:
    """One row of the Parquet cache index.

    Attributes:
        key (str): Stable feature key.
        shard (str): Relative safetensors shard filename.
        row (int): Row position within the shard's offset table.
        offset (int): Inclusive concatenated-token offset.
        length (int): Sequence length including masked padding positions.
        valid_length (int): Number of true mask entries.
        grid_height (int | None): Vision grid height.
        grid_width (int | None): Vision grid width.
    """

    key: str
    shard: str
    row: int
    offset: int
    length: int
    valid_length: int
    grid_height: int | None
    grid_width: int | None


@dataclass(frozen=True, slots=True)
class CacheManifest:
    """Atomically published completion manifest.

    Attributes:
        schema_version (str): Cache schema version.
        identity (dict[str, JsonValue]): Canonical semantic identity.
        identity_digest (str): SHA-256 of ``identity``.
        record_count (int): Unique entry count.
        token_count (int): Concatenated sequence length.
        shard_target_bytes (int): Requested payload target.
        actual_bytes (int): Tensor shards, index, and manifest predecessor bytes.
        shards (tuple[dict[str, JsonValue], ...]): Ordered shard metadata.
        index_file (str): Relative Parquet index name.
        index_sha256 (str): Index content digest.
    """

    schema_version: str
    identity: dict[str, JsonValue]
    identity_digest: str
    record_count: int
    token_count: int
    shard_target_bytes: int
    actual_bytes: int
    shards: tuple[dict[str, JsonValue], ...]
    index_file: str
    index_sha256: str


# A restart-aware producer receives the first ordered record it must encode.
FeatureRecordFactory: TypeAlias = Callable[[int], Iterable[FeatureRecord]]
# Existing callers may still provide an in-memory sequence or a fresh iterable.
FeatureRecordSource: TypeAlias = Iterable[FeatureRecord] | FeatureRecordFactory


@dataclass(frozen=True, slots=True)
class _ResumeContract:
    """Immutable inputs that authenticate every resumable shard.

    Attributes:
        identity_digest (str): Full semantic cache identity digest.
        ordered_keys (tuple[str, ...]): Complete expected ordered work list.
        ordered_keys_digest (str): Digest of the complete ordered work list.
        shard_target_bytes (int): Boundary-defining target payload size.
    """

    identity_digest: str
    ordered_keys: tuple[str, ...]
    ordered_keys_digest: str
    shard_target_bytes: int


@dataclass(frozen=True, slots=True)
class _ResumeState:
    """Validated contiguous shard prefix recovered before encoder startup.

    Attributes:
        shard_metadata (tuple[dict[str, JsonValue], ...]): Final-manifest rows.
        shard_entries (tuple[tuple[CacheEntry, ...], ...]): Index rows by shard.
        record_count (int): Number of authenticated records already present.
        token_count (int): Number of authenticated tokens already present.
    """

    shard_metadata: tuple[dict[str, JsonValue], ...]
    shard_entries: tuple[tuple[CacheEntry, ...], ...]
    record_count: int
    token_count: int


def _canonical_json_digest(payload: object) -> str:
    """Return the SHA-256 digest of a canonical compact JSON value.

    Args:
        payload (object): JSON-compatible value.

    Returns:
        str: Lower-case hexadecimal digest.
    """
    encoded: bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    """Hash a file without loading it into memory.

    Args:
        path (Path): Existing regular file.

    Returns:
        str: Lower-case SHA-256 digest.
    """
    digest = sha256()
    with path.open("rb") as stream:
        while True:
            block: bytes = stream.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    """Write compact code-only JSON through a sibling temporary file.

    Args:
        path (Path): Destination path.
        payload (Mapping[str, object]): JSON-compatible mapping.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def project_cache(
    name: str,
    sequence_lengths: Iterable[int],
    *,
    measured_overhead_fraction: float,
) -> CacheProjection:
    """Project BF16 hidden, mask, offset, shape, and index bytes.

    Args:
        name (str): Cache cell label.
        sequence_lengths (Iterable[int]): Exact stored lengths.
        measured_overhead_fraction (float): Non-negative measured overhead
            relative to raw tensor payload.

    Returns:
        CacheProjection: Deterministic storage estimate.

    Raises:
        ValueError: A length or overhead fraction is invalid.
    """
    if measured_overhead_fraction < 0.0:
        raise ValueError("measured_overhead_fraction must be non-negative")
    records: int = 0
    tokens: int = 0
    for length in sequence_lengths:
        if length <= 0:
            raise ValueError("sequence lengths must be positive")
        records += 1
        tokens += length
    # The four shard tensors contain BF16 hidden states, byte bool masks, one
    # int64 offset per record plus the final sentinel, and two int64 shape
    # values per record.  Parquet index fields are entirely overhead below.
    payload_bytes: int = tokens * (HIDDEN_WIDTH * 2 + 1) + records * 24 + 8
    overhead_bytes: int = math_ceil(payload_bytes * measured_overhead_fraction)
    return CacheProjection(
        name=name,
        records=records,
        tokens=tokens,
        payload_bytes=payload_bytes,
        overhead_bytes=overhead_bytes,
    )


def math_ceil(value: float) -> int:
    """Return an integer ceiling without importing a broad numerical stack.

    Args:
        value (float): Finite non-negative value.

    Returns:
        int: Ceiling of ``value``.
    """
    integer: int = int(value)
    return integer if value == integer else integer + 1


def storage_preflight(
    root: Path,
    projections: Sequence[CacheProjection],
    *,
    ceiling_bytes: int = CACHE_ALLOCATION_CEILING_BYTES,
    contingency: float = CACHE_CONTINGENCY,
    available_bytes: int | None = None,
) -> StoragePreflight:
    """Evaluate the approved global cache ceiling and filesystem headroom.

    Args:
        root (Path): Selected cache filesystem path.
        projections (Sequence[CacheProjection]): All caches planned together.
        ceiling_bytes (int): Hard approved allocation ceiling.
        contingency (float): Fractional safety reservation.
        available_bytes (int | None): Test override; by default query the
            selected filesystem with ``shutil.disk_usage``.

    Returns:
        StoragePreflight: Full decision and measured values.

    Raises:
        ValueError: Capacity arguments are invalid.
    """
    if ceiling_bytes <= 0 or contingency < 0.0:
        raise ValueError("ceiling must be positive and contingency non-negative")
    projected_bytes: int = sum(item.projected_bytes for item in projections)
    reserved_bytes: int = math_ceil(projected_bytes * (1.0 + contingency))
    if available_bytes is None:
        probe: Path = root
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        available_bytes = shutil.disk_usage(probe).free
    if available_bytes < 0:
        raise ValueError("available_bytes must be non-negative")
    return StoragePreflight(
        projected_bytes=projected_bytes,
        reserved_bytes=reserved_bytes,
        ceiling_bytes=ceiling_bytes,
        available_bytes=available_bytes,
        fits_ceiling=reserved_bytes <= ceiling_bytes,
        fits_filesystem=reserved_bytes <= available_bytes,
    )


def require_storage_preflight(result: StoragePreflight) -> None:
    """Fail before production writes when a storage gate does not pass.

    Args:
        result (StoragePreflight): Previously measured decision.

    Returns:
        None.

    Raises:
        RuntimeError: The reservation exceeds the approved ceiling or free space.
    """
    if not result.fits_ceiling:
        raise RuntimeError(
            f"cache reservation {result.reserved_bytes} exceeds approved "
            f"ceiling {result.ceiling_bytes}"
        )
    if not result.fits_filesystem:
        raise RuntimeError(
            f"cache reservation {result.reserved_bytes} exceeds available "
            f"space {result.available_bytes}; select an explicit alternate cache root"
        )


def _validated_ordered_keys(keys: Sequence[str]) -> tuple[str, ...]:
    """Validate and freeze the complete cache-key work list.

    Args:
        keys (Sequence[str]): Expected keys in producer order.

    Returns:
        tuple[str, ...]: Immutable strictly increasing keys.

    Raises:
        ValueError: A key is empty, duplicated, or out of order.
    """
    ordered_keys: tuple[str, ...] = tuple(keys)
    previous_key: str | None = None
    for key in ordered_keys:
        if not isinstance(key, str) or not key:
            raise ValueError("cache record keys must be non-empty strings")
        if previous_key is not None and key <= previous_key:
            relation: str = "duplicate" if key == previous_key else "out of order"
            raise ValueError(f"cache key is {relation}: {key}")
        previous_key = key
    if not ordered_keys:
        raise ValueError("cannot publish an empty feature cache")
    return ordered_keys


def _keys_digest(keys: Sequence[str]) -> str:
    """Digest ordered cache keys incrementally without delimiter ambiguity.

    Args:
        keys (Sequence[str]): Ordered cache keys.

    Returns:
        str: Length-framed SHA-256 digest.
    """
    digest = sha256()
    digest.update(len(keys).to_bytes(8, byteorder="big", signed=False))
    for key in keys:
        encoded: bytes = key.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big", signed=False))
        digest.update(encoded)
    return digest.hexdigest()


def _entry_payload_bytes(entry: CacheEntry) -> int:
    """Return the shard-boundary payload estimate for one persisted row.

    Args:
        entry (CacheEntry): Persisted cache-index row.

    Returns:
        int: Hidden, mask, offset, and shape bytes used by sharding.
    """
    return entry.length * (HIDDEN_WIDTH * 2 + 1) + 4 * 8


def _shard_filename(shard_index: int) -> str:
    """Return the stable tensor filename for one shard number.

    Args:
        shard_index (int): Zero-based shard number.

    Returns:
        str: Relative safetensors filename.
    """
    return f"shard-{shard_index:05d}.safetensors"


def _resume_path(output_dir: Path, shard_index: int) -> Path:
    """Return the atomic resume-metadata path for one shard.

    Args:
        output_dir (Path): Cache root.
        shard_index (int): Zero-based shard number.

    Returns:
        Path: Finalized JSON checkpoint path.
    """
    return output_dir / f"shard-{shard_index:05d}.resume.json"


def _shard_tensor_metadata(
    contract: _ResumeContract,
    *,
    shard_index: int,
    record_start: int,
    record_end: int,
) -> dict[str, str]:
    """Build safetensors header metadata that binds a shard to its input range.

    Args:
        contract (_ResumeContract): Complete expected work contract.
        shard_index (int): Zero-based shard number.
        record_start (int): Inclusive ordered-record position.
        record_end (int): Exclusive ordered-record position.

    Returns:
        dict[str, str]: Safetensors string metadata.
    """
    range_keys: tuple[str, ...] = contract.ordered_keys[record_start:record_end]
    payload: dict[str, str] = {
        "format": CACHE_SCHEMA_VERSION,
        "resume_schema": SHARD_RESUME_SCHEMA_VERSION,
        "identity_digest": contract.identity_digest,
        "ordered_keys_sha256": contract.ordered_keys_digest,
        "key_range_sha256": _keys_digest(range_keys),
        "shard_target_bytes": str(contract.shard_target_bytes),
        "shard_index": str(shard_index),
        "record_start": str(record_start),
        "record_end": str(record_end),
    }
    # safetensors stores metadata through a Rust hash map. Keeping one metadata
    # key avoids nondeterministic map iteration changing otherwise identical
    # shard bytes and therefore their content digest across restarts.
    return {
        "resume_contract": json.dumps(payload, sort_keys=True, separators=(",", ":"))
    }


def _required_int(payload: Mapping[str, object], key: str) -> int:
    """Read a strict JSON integer field, excluding booleans.

    Args:
        payload (Mapping[str, object]): Parsed JSON object.
        key (str): Required field name.

    Returns:
        int: Validated integer.

    Raises:
        RuntimeError: The field is absent or is not an integer.
    """
    value: object = payload.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise RuntimeError(f"resume shard field {key!r} must be an integer")
    return value


def _required_string(payload: Mapping[str, object], key: str) -> str:
    """Read a strict non-empty JSON string field.

    Args:
        payload (Mapping[str, object]): Parsed JSON object.
        key (str): Required field name.

    Returns:
        str: Validated string.

    Raises:
        RuntimeError: The field is absent, empty, or not a string.
    """
    value: object = payload.get(key)
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"resume shard field {key!r} must be a non-empty string")
    return value


def _parse_resume_entry(
    raw: object,
    *,
    filename: str,
    row: int,
    kind: FeatureKind,
) -> CacheEntry:
    """Parse and validate one checkpointed cache-index row.

    Args:
        raw (object): Untrusted JSON row.
        filename (str): Expected owning tensor shard.
        row (int): Expected zero-based row inside the shard.
        kind (FeatureKind): Vision/text schema discriminator.

    Returns:
        CacheEntry: Strictly typed index row.

    Raises:
        RuntimeError: The row schema or values are invalid.
    """
    if not isinstance(raw, dict):
        raise RuntimeError("resume shard entry is not an object")
    payload: dict[str, object] = cast(dict[str, object], raw)
    expected_fields: set[str] = {
        "key",
        "shard",
        "row",
        "offset",
        "length",
        "valid_length",
        "grid_height",
        "grid_width",
    }
    if set(payload) != expected_fields:
        raise RuntimeError("resume shard entry fields differ from schema")
    key: str = _required_string(payload, "key")
    shard: str = _required_string(payload, "shard")
    parsed_row: int = _required_int(payload, "row")
    offset: int = _required_int(payload, "offset")
    length: int = _required_int(payload, "length")
    valid_length: int = _required_int(payload, "valid_length")
    raw_height: object = payload["grid_height"]
    raw_width: object = payload["grid_width"]
    if raw_height is not None and (
        not isinstance(raw_height, int) or isinstance(raw_height, bool)
    ):
        raise RuntimeError("resume shard grid_height must be an integer or null")
    if raw_width is not None and (
        not isinstance(raw_width, int) or isinstance(raw_width, bool)
    ):
        raise RuntimeError("resume shard grid_width must be an integer or null")
    grid_height: int | None = cast(int | None, raw_height)
    grid_width: int | None = cast(int | None, raw_width)
    if shard != filename or parsed_row != row:
        raise RuntimeError("resume shard entry location does not match its shard")
    if offset < 0 or length <= 0 or not 0 < valid_length <= length:
        raise RuntimeError("resume shard entry lengths are invalid")
    if kind is FeatureKind.VISION:
        if grid_height is None or grid_width is None:
            raise RuntimeError("resume vision shard entry lacks spatial shape")
        if grid_height <= 0 or grid_width <= 0:
            raise RuntimeError("resume vision shard spatial shape is invalid")
        if grid_height * grid_width != valid_length:
            raise RuntimeError("resume vision shard grid and mask counts differ")
    elif grid_height is not None or grid_width is not None:
        raise RuntimeError("resume text shard entry has a spatial shape")
    return CacheEntry(
        key=key,
        shard=shard,
        row=parsed_row,
        offset=offset,
        length=length,
        valid_length=valid_length,
        grid_height=grid_height,
        grid_width=grid_width,
    )


def _validate_resume_tensors(
    path: Path,
    *,
    expected_metadata: Mapping[str, str],
    entries: Sequence[CacheEntry],
    token_count: int,
) -> None:
    """Validate a shard's zero-copy schema and compact per-record tensors.

    The large hidden-state tensor is not materialized; its file digest and
    safetensors shape/dtype authenticate it. Offsets, shapes, and masks are
    small enough to read and cross-check against resume metadata.

    Args:
        path (Path): Existing safetensors shard.
        expected_metadata (Mapping[str, str]): Exact expected tensor header.
        entries (Sequence[CacheEntry]): Parsed checkpoint index rows.
        token_count (int): Expected concatenated token count.

    Returns:
        None.

    Raises:
        RuntimeError: Tensor names, header, shapes, dtypes, or row metadata differ.
    """
    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            if set(handle.keys()) != {
                "hidden",
                "attention_mask",
                "offsets",
                "spatial_shapes",
            }:
                raise RuntimeError("resume shard tensor names differ from schema")
            if handle.metadata() != dict(expected_metadata):
                raise RuntimeError("resume shard tensor contract metadata mismatch")
            tensor_specs: dict[str, tuple[list[int], str]] = {
                "hidden": ([token_count, HIDDEN_WIDTH], "BF16"),
                "attention_mask": ([token_count], "BOOL"),
                "offsets": ([len(entries) + 1], "I64"),
                "spatial_shapes": ([len(entries), 2], "I64"),
            }
            for name, (shape, dtype) in tensor_specs.items():
                actual_shape: list[int] = handle.get_slice(name).get_shape()
                actual_dtype: str = handle.get_slice(name).get_dtype()
                if actual_shape != shape or actual_dtype != dtype:
                    raise RuntimeError(
                        f"resume shard tensor {name!r} shape or dtype mismatch"
                    )
            offsets: torch.Tensor = handle.get_tensor("offsets")  # (R + 1,)
            shapes: torch.Tensor = handle.get_tensor("spatial_shapes")  # (R, 2)
            masks: torch.Tensor = handle.get_tensor("attention_mask")  # (sum(L),)
    except RuntimeError:
        raise
    except (OSError, SafetensorError, ValueError) as error:
        raise RuntimeError(f"cannot validate resumable cache shard: {path}") from error
    expected_offsets_list: list[int] = [entry.offset for entry in entries]
    expected_offsets_list.append(token_count)
    expected_offsets: torch.Tensor = torch.tensor(
        expected_offsets_list, dtype=torch.int64
    )  # (R + 1,)
    expected_shapes: torch.Tensor = torch.tensor(
        [
            (
                entry.grid_height if entry.grid_height is not None else -1,
                entry.grid_width if entry.grid_width is not None else -1,
            )
            for entry in entries
        ],
        dtype=torch.int64,
    )  # (R, 2)
    if not torch.equal(offsets, expected_offsets):
        raise RuntimeError("resume shard offsets disagree with checkpoint")
    if not torch.equal(shapes, expected_shapes):
        raise RuntimeError("resume shard spatial shapes disagree with checkpoint")
    for entry in entries:
        mask_slice: torch.Tensor = masks[
            entry.offset : entry.offset + entry.length
        ]  # (L,)
        if int(mask_slice.sum().item()) != entry.valid_length:
            raise RuntimeError("resume shard valid-token count disagrees with tensor")


def _load_resume_shard(
    output_dir: Path,
    *,
    contract: _ResumeContract,
    kind: FeatureKind,
    shard_index: int,
    record_start: int,
) -> tuple[dict[str, JsonValue], list[CacheEntry]] | None:
    """Load one fully authenticated resume shard, or report no checkpoint.

    A tensor file without its atomic JSON checkpoint is treated as an orphaned
    in-flight shard. It is not trusted here; deterministic regeneration may
    later compare and repair it. A finalized checkpoint is never downgraded to
    a cache miss: any mismatch fails closed before encoder work starts.

    Args:
        output_dir (Path): Cache root.
        contract (_ResumeContract): Expected complete work contract.
        kind (FeatureKind): Vision/text schema discriminator.
        shard_index (int): Expected zero-based shard number.
        record_start (int): Expected inclusive ordered-record position.

    Returns:
        tuple[dict[str, JsonValue], list[CacheEntry]] | None: Manifest metadata
        and index rows, or ``None`` when no finalized checkpoint exists.

    Raises:
        RuntimeError: A finalized checkpoint is malformed, stale, or corrupted.
    """
    checkpoint_path: Path = _resume_path(output_dir, shard_index)
    if not checkpoint_path.is_file():
        return None
    try:
        raw: object = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"invalid resume shard metadata: {checkpoint_path}"
        ) from error
    if not isinstance(raw, dict):
        raise RuntimeError(f"invalid resume shard metadata: {checkpoint_path}")
    document: dict[str, object] = cast(dict[str, object], raw)
    expected_fields: set[str] = {
        "schema_version",
        "cache_schema_version",
        "identity_digest",
        "ordered_keys_sha256",
        "key_range_sha256",
        "shard_target_bytes",
        "shard_index",
        "record_start",
        "record_end",
        "first_key",
        "last_key",
        "file",
        "bytes",
        "sha256",
        "records",
        "tokens",
        "entries",
        "checkpoint_sha256",
    }
    if set(document) != expected_fields:
        raise RuntimeError("resume shard metadata fields differ from schema")
    checkpoint_digest: str = _required_string(document, "checkpoint_sha256")
    payload: dict[str, object] = {
        key: value for key, value in document.items() if key != "checkpoint_sha256"
    }
    if _canonical_json_digest(payload) != checkpoint_digest:
        raise RuntimeError("resume shard metadata digest mismatch")
    if _required_string(payload, "schema_version") != SHARD_RESUME_SCHEMA_VERSION:
        raise RuntimeError("resume shard schema version mismatch")
    if _required_string(payload, "cache_schema_version") != CACHE_SCHEMA_VERSION:
        raise RuntimeError("resume shard cache schema mismatch")
    if _required_string(payload, "identity_digest") != contract.identity_digest:
        raise RuntimeError("resume shard cache identity mismatch")
    if _required_string(payload, "ordered_keys_sha256") != contract.ordered_keys_digest:
        raise RuntimeError("resume shard ordered-key contract mismatch")
    if _required_int(payload, "shard_target_bytes") != contract.shard_target_bytes:
        raise RuntimeError("resume shard target-size contract mismatch")
    if _required_int(payload, "shard_index") != shard_index:
        raise RuntimeError("resume shard index mismatch")
    if _required_int(payload, "record_start") != record_start:
        raise RuntimeError("resume shard record range is not contiguous")
    record_end: int = _required_int(payload, "record_end")
    if not record_start < record_end <= len(contract.ordered_keys):
        raise RuntimeError("resume shard record range is invalid")
    expected_keys: tuple[str, ...] = contract.ordered_keys[record_start:record_end]
    if _required_string(payload, "key_range_sha256") != _keys_digest(expected_keys):
        raise RuntimeError("resume shard key range digest mismatch")
    if _required_string(payload, "first_key") != expected_keys[0]:
        raise RuntimeError("resume shard first key mismatch")
    if _required_string(payload, "last_key") != expected_keys[-1]:
        raise RuntimeError("resume shard last key mismatch")
    filename: str = _shard_filename(shard_index)
    if _required_string(payload, "file") != filename:
        raise RuntimeError("resume shard filename mismatch")
    record_count: int = _required_int(payload, "records")
    if record_count != len(expected_keys):
        raise RuntimeError("resume shard record count mismatch")
    token_count: int = _required_int(payload, "tokens")
    byte_count: int = _required_int(payload, "bytes")
    if token_count <= 0 or byte_count <= 0:
        raise RuntimeError("resume shard byte or token count is invalid")
    raw_entries: object = payload.get("entries")
    if not isinstance(raw_entries, list) or len(raw_entries) != record_count:
        raise RuntimeError("resume shard entry count mismatch")
    entries: list[CacheEntry] = [
        _parse_resume_entry(
            raw_entry,
            filename=filename,
            row=row,
            kind=kind,
        )
        for row, raw_entry in enumerate(raw_entries)
    ]
    expected_offset: int = 0
    shard_payload_bytes: int = 0
    for expected_key, entry in zip(expected_keys, entries, strict=True):
        if entry.key != expected_key:
            raise RuntimeError("resume shard entries do not match expected key range")
        if entry.offset != expected_offset:
            raise RuntimeError("resume shard entry offsets are not contiguous")
        entry_bytes: int = _entry_payload_bytes(entry)
        if shard_payload_bytes and (
            shard_payload_bytes + entry_bytes > contract.shard_target_bytes
        ):
            raise RuntimeError("resume shard crosses its deterministic size boundary")
        shard_payload_bytes += entry_bytes
        expected_offset += entry.length
    if expected_offset != token_count:
        raise RuntimeError("resume shard token count mismatch")
    shard_path: Path = output_dir / filename
    if not shard_path.is_file() or shard_path.stat().st_size != byte_count:
        raise RuntimeError(f"missing or wrong-size resumable cache shard: {shard_path}")
    shard_digest: str = _required_string(payload, "sha256")
    if _sha256_file(shard_path) != shard_digest:
        raise RuntimeError(f"resumable cache shard digest mismatch: {shard_path}")
    tensor_metadata: dict[str, str] = _shard_tensor_metadata(
        contract,
        shard_index=shard_index,
        record_start=record_start,
        record_end=record_end,
    )
    _validate_resume_tensors(
        shard_path,
        expected_metadata=tensor_metadata,
        entries=entries,
        token_count=token_count,
    )
    metadata: dict[str, JsonValue] = {
        "file": filename,
        "sha256": shard_digest,
        "bytes": byte_count,
        "records": record_count,
        "tokens": token_count,
    }
    return metadata, entries


def _finalized_shard_indexes(output_dir: Path, suffix: str) -> set[int]:
    """Return indexes of exact finalized shard artifacts with one suffix.

    Hidden ``.incomplete`` staging files never match this inventory. A malformed
    non-hidden shard name is rejected so it cannot silently shadow resume state.

    Args:
        output_dir (Path): Cache root.
        suffix (str): Filename suffix after the five-digit shard index.

    Returns:
        set[int]: Parsed shard indexes.

    Raises:
        RuntimeError: A matching finalized filename has a malformed index.
    """
    indexes: set[int] = set()
    for path in output_dir.glob(f"shard-*{suffix}"):
        middle: str = path.name[len("shard-") : -len(suffix)]
        if len(middle) != 5 or not middle.isdigit():
            raise RuntimeError(f"malformed finalized cache shard name: {path}")
        indexes.add(int(middle))
    return indexes


def _load_resume_state(
    output_dir: Path,
    *,
    contract: _ResumeContract,
    kind: FeatureKind,
) -> _ResumeState:
    """Recover the fully authenticated contiguous completed-shard prefix.

    Args:
        output_dir (Path): Cache root.
        contract (_ResumeContract): Expected complete work contract.
        kind (FeatureKind): Vision/text schema discriminator.

    Returns:
        _ResumeState: Validated prefix and reconstructed index rows.

    Raises:
        RuntimeError: Finalized artifacts are stale, corrupt, or non-contiguous.
    """
    shard_metadata: list[dict[str, JsonValue]] = []
    shard_entries: list[tuple[CacheEntry, ...]] = []
    record_count: int = 0
    token_count: int = 0
    shard_index: int = 0
    while True:
        loaded: tuple[dict[str, JsonValue], list[CacheEntry]] | None = (
            _load_resume_shard(
                output_dir,
                contract=contract,
                kind=kind,
                shard_index=shard_index,
                record_start=record_count,
            )
        )
        if loaded is None:
            break
        metadata, entries = loaded
        shard_metadata.append(metadata)
        shard_entries.append(tuple(entries))
        record_count += len(entries)
        token_count += sum(entry.length for entry in entries)
        shard_index += 1
    checkpoint_indexes: set[int] = _finalized_shard_indexes(output_dir, ".resume.json")
    expected_checkpoint_indexes: set[int] = set(range(shard_index))
    if checkpoint_indexes != expected_checkpoint_indexes:
        raise RuntimeError("resumable cache shard checkpoints are non-contiguous")
    tensor_indexes: set[int] = _finalized_shard_indexes(output_dir, ".safetensors")
    # A preemption can leave exactly the next tensor atomically renamed but its
    # JSON checkpoint unpublished. It is regenerated and digest-compared. Any
    # later orphan is impossible under the sequential writer and fails closed.
    allowed_tensor_indexes: set[int] = set(expected_checkpoint_indexes)
    if record_count < len(contract.ordered_keys):
        allowed_tensor_indexes.add(shard_index)
    if not tensor_indexes <= allowed_tensor_indexes:
        raise RuntimeError("resumable cache tensor shards are non-contiguous")
    for current_entries, next_entries in zip(shard_entries, shard_entries[1:]):
        current_bytes: int = sum(
            _entry_payload_bytes(entry) for entry in current_entries
        )
        next_first_bytes: int = _entry_payload_bytes(next_entries[0])
        if current_bytes + next_first_bytes <= contract.shard_target_bytes:
            raise RuntimeError(
                "resumable cache shards do not follow deterministic size boundaries"
            )
    return _ResumeState(
        shard_metadata=tuple(shard_metadata),
        shard_entries=tuple(shard_entries),
        record_count=record_count,
        token_count=token_count,
    )


def _open_record_stream(
    records: FeatureRecordSource,
    *,
    record_start: int,
) -> Iterator[FeatureRecord]:
    """Open a producer at the first record not covered by resume shards.

    Args:
        records (FeatureRecordSource): Restart-aware factory, sequence, or a
            fresh non-resumed iterable.
        record_start (int): Ordered position at which production must begin.

    Returns:
        Iterator[FeatureRecord]: Stream beginning at exactly ``record_start``.

    Raises:
        RuntimeError: A resumed generic iterable cannot seek without executing
            the already completed producer prefix.
    """
    if callable(records):
        return iter(records(record_start))
    if isinstance(records, Sequence):
        return iter(records[record_start:])
    if record_start != 0:
        raise RuntimeError(
            "resuming a feature cache requires a start-index record factory "
            "or an in-memory sequence"
        )
    return iter(records)


def _write_shard(
    output_dir: Path,
    shard_index: int,
    records: Sequence[FeatureRecord],
    *,
    restart_count: str,
    record_start: int,
    resume_contract: _ResumeContract | None,
) -> tuple[dict[str, JsonValue], list[CacheEntry]]:
    """Atomically publish one deterministic safetensors shard.

    Args:
        output_dir (Path): Cache root.
        shard_index (int): Zero-based shard number.
        records (Sequence[FeatureRecord]): Stable-key-ordered records.
        restart_count (str): SLURM incarnation marker for staging isolation.
        record_start (int): Inclusive position in the complete ordered stream.
        resume_contract (_ResumeContract | None): Authentication contract; absent
            only for a legacy non-resumable iterable.

    Returns:
        tuple[dict[str, JsonValue], list[CacheEntry]]: Shard manifest metadata
        and its index rows.

    Raises:
        RuntimeError: An existing shard differs from deterministic regeneration.
    """
    filename: str = _shard_filename(shard_index)
    destination: Path = output_dir / filename
    staging: Path = output_dir / f".{filename}.{restart_count}.incomplete"
    if resume_contract is not None:
        resumed: tuple[dict[str, JsonValue], list[CacheEntry]] | None = (
            _load_resume_shard(
                output_dir,
                contract=resume_contract,
                kind=(
                    FeatureKind.VISION
                    if records[0].spatial_shape is not None
                    else FeatureKind.TEXT
                ),
                shard_index=shard_index,
                record_start=record_start,
            )
        )
        if resumed is not None:
            metadata, entries = resumed
            actual_signature: list[tuple[str, int, int, int | None, int | None]] = [
                (
                    item.key,
                    int(item.hidden.shape[0]),
                    int(item.attention_mask.sum().item()),
                    item.spatial_shape[0] if item.spatial_shape is not None else None,
                    item.spatial_shape[1] if item.spatial_shape is not None else None,
                )
                for item in records
            ]
            resumed_signature: list[tuple[str, int, int, int | None, int | None]] = [
                (
                    entry.key,
                    entry.length,
                    entry.valid_length,
                    entry.grid_height,
                    entry.grid_width,
                )
                for entry in entries
            ]
            if actual_signature != resumed_signature:
                raise RuntimeError(
                    "existing resume shard differs from produced records"
                )
            return metadata, entries
    hidden: torch.Tensor = torch.cat(
        [item.hidden.cpu() for item in records], dim=0
    )  # (sum(L), 768)
    masks: torch.Tensor = torch.cat(
        [item.attention_mask.cpu() for item in records], dim=0
    )  # (sum(L),)
    lengths: list[int] = [int(item.hidden.shape[0]) for item in records]
    offsets_list: list[int] = [0]
    for length in lengths:
        offsets_list.append(offsets_list[-1] + length)
    offsets: torch.Tensor = torch.tensor(offsets_list, dtype=torch.int64)  # (R + 1,)
    shapes: torch.Tensor = torch.tensor(
        [item.spatial_shape or (-1, -1) for item in records], dtype=torch.int64
    )  # (R, 2)
    record_end: int = record_start + len(records)
    tensor_metadata: dict[str, str] = (
        {"format": CACHE_SCHEMA_VERSION}
        if resume_contract is None
        else _shard_tensor_metadata(
            resume_contract,
            shard_index=shard_index,
            record_start=record_start,
            record_end=record_end,
        )
    )
    staging.unlink(missing_ok=True)
    try:
        save_file(
            {
                "hidden": hidden,
                "attention_mask": masks,
                "offsets": offsets,
                "spatial_shapes": shapes,
            },
            str(staging),
            metadata=tensor_metadata,
        )
        staged_digest: str = _sha256_file(staging)
        if destination.exists():
            existing_digest: str = _sha256_file(destination)
            if existing_digest != staged_digest:
                raise RuntimeError(f"existing cache shard differs: {destination}")
        else:
            os.replace(staging, destination)
    finally:
        staging.unlink(missing_ok=True)
    entries: list[CacheEntry] = []
    for row, item in enumerate(records):
        offset: int = offsets_list[row]
        shape: tuple[int, int] | None = item.spatial_shape
        entries.append(
            CacheEntry(
                key=item.key,
                shard=filename,
                row=row,
                offset=offset,
                length=lengths[row],
                valid_length=int(item.attention_mask.sum().item()),
                grid_height=shape[0] if shape is not None else None,
                grid_width=shape[1] if shape is not None else None,
            )
        )
    metadata: dict[str, JsonValue] = {
        "file": filename,
        "sha256": staged_digest,
        "bytes": destination.stat().st_size,
        "records": len(records),
        "tokens": int(hidden.shape[0]),
    }
    if resume_contract is not None:
        checkpoint_payload: dict[str, object] = {
            "schema_version": SHARD_RESUME_SCHEMA_VERSION,
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "identity_digest": resume_contract.identity_digest,
            "ordered_keys_sha256": resume_contract.ordered_keys_digest,
            "key_range_sha256": _keys_digest(
                resume_contract.ordered_keys[record_start:record_end]
            ),
            "shard_target_bytes": resume_contract.shard_target_bytes,
            "shard_index": shard_index,
            "record_start": record_start,
            "record_end": record_end,
            "first_key": records[0].key,
            "last_key": records[-1].key,
            **metadata,
            "entries": [asdict(entry) for entry in entries],
        }
        checkpoint_document: dict[str, object] = {
            **checkpoint_payload,
            "checkpoint_sha256": _canonical_json_digest(checkpoint_payload),
        }
        atomic_write_json(_resume_path(output_dir, shard_index), checkpoint_document)
    return metadata, entries


def _index_schema() -> pa.Schema:
    """Return the stable typed cache-index schema.

    Returns:
        pa.Schema: Parquet index schema.
    """
    return pa.schema(
        [
            pa.field("key", pa.string(), nullable=False),
            pa.field("shard", pa.string(), nullable=False),
            pa.field("row", pa.int32(), nullable=False),
            pa.field("offset", pa.int64(), nullable=False),
            pa.field("length", pa.int32(), nullable=False),
            pa.field("valid_length", pa.int32(), nullable=False),
            pa.field("grid_height", pa.int32(), nullable=True),
            pa.field("grid_width", pa.int32(), nullable=True),
        ]
    )


def _entry_table(entries: Sequence[CacheEntry]) -> pa.Table:
    """Materialize only one shard's index rows as an Arrow table.

    Args:
        entries (Sequence[CacheEntry]): One shard's compact metadata rows.

    Returns:
        pa.Table: Schema-stable index row group.
    """
    schema: pa.Schema = _index_schema()
    columns: dict[str, list[object]] = {
        field.name: [getattr(entry, field.name) for entry in entries]
        for field in schema
    }
    return pa.Table.from_pydict(columns, schema=schema)


def measure_cache_serialization_overhead(
    *,
    scratch_root: Path | None = None,
) -> CacheOverheadMeasurement:
    """Measure safetensors and Parquet overhead with production serializers.

    The probe writes the same four tensors, shard metadata, typed index schema,
    compression, and statistics as a production cache.  Fixed synthetic values
    make the measurement deterministic and keep it independent of model or
    dataset availability.  The caller uses the measured ratio for projection;
    the separate 20% storage contingency remains the safety margin.

    Args:
        scratch_root (Path | None): Optional existing parent for temporary probe
            files.  The system temporary directory is used by default.

    Returns:
        CacheOverheadMeasurement: Measured bytes and derived overhead ratio.

    Raises:
        ValueError: The optional scratch root does not exist as a directory.
        RuntimeError: A serializer reports a file smaller than its raw tensors.
    """
    if scratch_root is not None and not scratch_root.is_dir():
        raise ValueError("scratch_root must be an existing directory")
    lengths: tuple[int, ...] = CACHE_OVERHEAD_PROBE_LENGTHS
    records: int = len(lengths)
    tokens: int = sum(lengths)
    keys: tuple[str, ...] = tuple(
        sha256(f"m41-cache-overhead-probe-{index:05d}".encode("utf-8")).hexdigest()
        for index in range(records)
    )
    offsets_list: list[int] = [0]
    for length in lengths:
        offsets_list.append(offsets_list[-1] + length)
    hidden: torch.Tensor = torch.zeros(
        (tokens, HIDDEN_WIDTH), dtype=torch.bfloat16
    )  # (T_probe, 768)
    attention_mask: torch.Tensor = torch.ones(tokens, dtype=torch.bool)  # (T_probe,)
    offsets: torch.Tensor = torch.tensor(
        offsets_list, dtype=torch.int64
    )  # (R_probe + 1,)
    spatial_shapes: torch.Tensor = torch.tensor(
        [(1, length) for length in lengths], dtype=torch.int64
    )  # (R_probe, 2)
    tensor_payload_bytes: int = sum(
        tensor.numel() * tensor.element_size()
        for tensor in (hidden, attention_mask, offsets, spatial_shapes)
    )
    contract: _ResumeContract = _ResumeContract(
        identity_digest="0" * 64,
        ordered_keys=keys,
        ordered_keys_digest=_keys_digest(keys),
        shard_target_bytes=CACHE_SHARD_TARGET_BYTES,
    )
    entries: list[CacheEntry] = []
    for row, length in enumerate(lengths):
        entries.append(
            CacheEntry(
                key=keys[row],
                shard=_shard_filename(0),
                row=row,
                offset=offsets_list[row],
                length=length,
                valid_length=length,
                grid_height=1,
                grid_width=length,
            )
        )
    with TemporaryDirectory(
        prefix="m41-cache-overhead-",
        dir=str(scratch_root) if scratch_root is not None else None,
    ) as temporary:
        temporary_root: Path = Path(temporary)
        tensor_path: Path = temporary_root / _shard_filename(0)
        index_path: Path = temporary_root / "index.parquet"
        save_file(
            {
                "hidden": hidden,
                "attention_mask": attention_mask,
                "offsets": offsets,
                "spatial_shapes": spatial_shapes,
            },
            str(tensor_path),
            metadata=_shard_tensor_metadata(
                contract,
                shard_index=0,
                record_start=0,
                record_end=records,
            ),
        )
        writer: pq.ParquetWriter = pq.ParquetWriter(
            index_path,
            _index_schema(),
            compression="zstd",
            write_statistics=True,
        )
        try:
            writer.write_table(_entry_table(entries))
        finally:
            writer.close()
        safetensors_bytes: int = tensor_path.stat().st_size
        parquet_bytes: int = index_path.stat().st_size
    safetensors_overhead_bytes: int = safetensors_bytes - tensor_payload_bytes
    if safetensors_overhead_bytes < 0:
        raise RuntimeError("safetensors file is smaller than its tensor payload")
    total_overhead_bytes: int = safetensors_overhead_bytes + parquet_bytes
    overhead_fraction: float = total_overhead_bytes / tensor_payload_bytes
    return CacheOverheadMeasurement(
        schema_version=CACHE_OVERHEAD_PROBE_SCHEMA_VERSION,
        records=records,
        tokens=tokens,
        tensor_payload_bytes=tensor_payload_bytes,
        safetensors_bytes=safetensors_bytes,
        safetensors_overhead_bytes=safetensors_overhead_bytes,
        parquet_bytes=parquet_bytes,
        total_overhead_bytes=total_overhead_bytes,
        overhead_fraction=overhead_fraction,
    )


def write_feature_cache(
    output_dir: Path,
    identity: CacheIdentity,
    records: FeatureRecordSource,
    *,
    ordered_keys: Sequence[str] | None = None,
    shard_target_bytes: int = CACHE_SHARD_TARGET_BYTES,
    restart_count: str | None = None,
) -> CacheManifest:
    """Build or validate one complete deterministic feature cache.

    Args:
        output_dir (Path): Destination cache directory.
        identity (CacheIdentity): Full semantic cache identity.
        records (FeatureRecordSource): Restart-aware factory accepting its first
            record position, or an iterable in strictly increasing key order.
            A resumed generic iterable is rejected because advancing it would
            repeat encoder work; in-memory sequences can be sliced safely.
        ordered_keys (Sequence[str] | None): Complete expected key work list.
            Required for factories and generic iterables; inferred for an
            in-memory sequence.
        shard_target_bytes (int): Approximate tensor payload per shard.
        restart_count (str | None): Staging suffix, defaulting to the current
            ``SLURM_RESTART_COUNT``.

    Returns:
        CacheManifest: Validated complete cache manifest.

    Raises:
        ValueError: Records or their key contract are empty, duplicated, out of
            order, or invalid.
        RuntimeError: A complete cache or resumable shard is stale or corrupted.
    """
    if shard_target_bytes <= 0:
        raise ValueError("shard_target_bytes must be positive")
    manifest_path: Path = output_dir / "manifest.json"
    if manifest_path.is_file():
        manifest: CacheManifest = load_cache_manifest(output_dir, expected=identity)
        # A manifest is the sole completion marker, so accepting it must
        # authenticate the exact bytes it declares.  Size/schema checks alone
        # would let same-size corruption become a permanent cache hit.
        validate_cache(output_dir, manifest, verify_hashes=True)
        return manifest
    if ordered_keys is None:
        if isinstance(records, Sequence):
            ordered_keys = [item.key for item in records]
        else:
            raise ValueError(
                "ordered_keys is required for a restart-safe streaming producer"
            )
    expected_keys: tuple[str, ...] = _validated_ordered_keys(ordered_keys)
    resume_contract: _ResumeContract = _ResumeContract(
        identity_digest=identity.digest(),
        ordered_keys=expected_keys,
        ordered_keys_digest=_keys_digest(expected_keys),
        shard_target_bytes=shard_target_bytes,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    incarnation: str = restart_count or os.environ.get("SLURM_RESTART_COUNT", "0")
    shard_records: list[FeatureRecord] = []
    shard_bytes: int = 0
    resumed: _ResumeState = _load_resume_state(
        output_dir,
        contract=resume_contract,
        kind=identity.kind,
    )
    shard_metadata: list[dict[str, JsonValue]] = list(resumed.shard_metadata)
    shard_index: int = len(shard_metadata)
    index_path: Path = output_dir / "index.parquet"
    index_staging: Path = output_dir / f".index.parquet.{incarnation}.incomplete"
    record_count: int = resumed.record_count
    token_count: int = resumed.token_count
    previous_key: str | None = (
        expected_keys[record_count - 1] if record_count > 0 else None
    )
    writer: pq.ParquetWriter = pq.ParquetWriter(
        index_staging,
        _index_schema(),
        compression="zstd",
        write_statistics=True,
    )
    try:
        for resumed_entries in resumed.shard_entries:
            writer.write_table(_entry_table(resumed_entries))
        record_stream: Iterator[FeatureRecord] = (
            iter(())
            if record_count == len(expected_keys)
            else _open_record_stream(records, record_start=record_count)
        )
        must_validate_resume_boundary: bool = record_count > 0
        resumed_last_bytes: int = (
            sum(_entry_payload_bytes(entry) for entry in resumed.shard_entries[-1])
            if resumed.shard_entries
            else 0
        )
        for item in record_stream:
            item.validate(identity.kind)
            if previous_key is not None and item.key <= previous_key:
                relation: str = (
                    "duplicate" if item.key == previous_key else "out of order"
                )
                raise ValueError(f"cache key is {relation}: {item.key}")
            record_position: int = record_count + len(shard_records)
            if record_position >= len(expected_keys):
                raise ValueError(f"unexpected extra cache record: {item.key}")
            expected_key: str = expected_keys[record_position]
            if item.key != expected_key:
                raise ValueError(
                    "cache record key does not match ordered key contract at "
                    f"position {record_position}: {item.key} != {expected_key}"
                )
            previous_key = item.key
            item_bytes: int = item.payload_bytes
            if must_validate_resume_boundary:
                if resumed_last_bytes + item_bytes <= shard_target_bytes:
                    raise RuntimeError(
                        "resumed cache shard ended before its deterministic "
                        "size boundary"
                    )
                must_validate_resume_boundary = False
            if shard_records and shard_bytes + item_bytes > shard_target_bytes:
                metadata, shard_entries = _write_shard(
                    output_dir,
                    shard_index,
                    shard_records,
                    restart_count=incarnation,
                    record_start=record_count,
                    resume_contract=resume_contract,
                )
                writer.write_table(_entry_table(shard_entries))
                shard_metadata.append(metadata)
                record_count += len(shard_entries)
                token_count += sum(entry.length for entry in shard_entries)
                shard_index += 1
                # Drop every tensor reference from the completed shard before
                # requesting the next record from the producer.
                shard_records = []
                shard_bytes = 0
            shard_records.append(item)
            shard_bytes += item_bytes
        produced_record_count: int = record_count + len(shard_records)
        if produced_record_count != len(expected_keys):
            raise ValueError(
                "cache record stream ended before its ordered key contract: "
                f"{produced_record_count}/{len(expected_keys)}"
            )
        if shard_records:
            metadata, shard_entries = _write_shard(
                output_dir,
                shard_index,
                shard_records,
                restart_count=incarnation,
                record_start=record_count,
                resume_contract=resume_contract,
            )
            writer.write_table(_entry_table(shard_entries))
            shard_metadata.append(metadata)
            record_count += len(shard_entries)
            token_count += sum(entry.length for entry in shard_entries)
    except BaseException:
        writer.close()
        index_staging.unlink(missing_ok=True)
        raise
    writer.close()
    os.replace(index_staging, index_path)
    index_digest: str = _sha256_file(index_path)
    actual_bytes: int = index_path.stat().st_size + sum(
        cast(int, item["bytes"]) for item in shard_metadata
    )
    manifest: CacheManifest = CacheManifest(
        schema_version=CACHE_SCHEMA_VERSION,
        identity=identity.payload(),
        identity_digest=identity.digest(),
        record_count=record_count,
        token_count=token_count,
        shard_target_bytes=shard_target_bytes,
        actual_bytes=actual_bytes,
        shards=tuple(shard_metadata),
        index_file=index_path.name,
        index_sha256=index_digest,
    )
    # Validate every declared digest while the cache still has no completion
    # marker.  Publishing first would expose a corrupt cache to concurrent
    # readers and make a failed final validation look complete on re-entry.
    validate_cache(output_dir, manifest, verify_hashes=True)
    atomic_write_json(manifest_path, asdict(manifest))
    return manifest


def load_cache_manifest(
    output_dir: Path,
    *,
    expected: CacheIdentity | None = None,
) -> CacheManifest:
    """Load a complete manifest and optionally require its exact identity.

    Args:
        output_dir (Path): Cache directory.
        expected (CacheIdentity | None): Required semantic identity.

    Returns:
        CacheManifest: Parsed manifest.

    Raises:
        RuntimeError: The manifest is absent, malformed, or mismatched.
    """
    path: Path = output_dir / "manifest.json"
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError("manifest root is not an object")
        shards_raw: object = raw["shards"]
        if not isinstance(shards_raw, list):
            raise TypeError("manifest shards is not a list")
        manifest: CacheManifest = CacheManifest(
            schema_version=str(raw["schema_version"]),
            identity=cast(dict[str, JsonValue], raw["identity"]),
            identity_digest=str(raw["identity_digest"]),
            record_count=int(raw["record_count"]),
            token_count=int(raw["token_count"]),
            shard_target_bytes=int(raw["shard_target_bytes"]),
            actual_bytes=int(raw["actual_bytes"]),
            shards=tuple(cast(list[dict[str, JsonValue]], shards_raw)),
            index_file=str(raw["index_file"]),
            index_sha256=str(raw["index_sha256"]),
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"invalid or incomplete cache manifest: {path}") from error
    if manifest.schema_version != CACHE_SCHEMA_VERSION:
        raise RuntimeError(f"unsupported cache schema: {manifest.schema_version}")
    encoded: bytes = json.dumps(
        manifest.identity, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    actual_identity_digest: str = sha256(encoded).hexdigest()
    if actual_identity_digest != manifest.identity_digest:
        raise RuntimeError("cache identity digest does not match manifest payload")
    if expected is not None and manifest.identity_digest != expected.digest():
        raise RuntimeError("cache identity does not match requested contract")
    return manifest


def validate_cache(
    output_dir: Path,
    manifest: CacheManifest,
    *,
    verify_hashes: bool,
) -> None:
    """Validate cache file coverage, schemas, sizes, and optional hashes.

    Args:
        output_dir (Path): Cache directory.
        manifest (CacheManifest): Loaded completion manifest.
        verify_hashes (bool): Whether to read and SHA-256 every artifact.

    Returns:
        None.

    Raises:
        RuntimeError: Any artifact or count is inconsistent.
    """
    index_path: Path = output_dir / manifest.index_file
    if not index_path.is_file():
        raise RuntimeError(f"missing cache index: {index_path}")
    if verify_hashes and _sha256_file(index_path) != manifest.index_sha256:
        raise RuntimeError("cache index digest mismatch")
    table: pa.Table = pq.read_table(index_path)
    if table.num_rows != manifest.record_count:
        raise RuntimeError("cache index record count mismatch")
    keys: list[str] = table.column("key").to_pylist()
    if len(set(keys)) != len(keys):
        raise RuntimeError("cache index contains duplicate keys")
    token_count: int = sum(cast(list[int], table.column("length").to_pylist()))
    if token_count != manifest.token_count:
        raise RuntimeError("cache token count mismatch")
    shard_names: set[str] = set(cast(list[str], table.column("shard").to_pylist()))
    declared_names: set[str] = set()
    for shard in manifest.shards:
        filename: str = cast(str, shard["file"])
        declared_names.add(filename)
        path: Path = output_dir / filename
        if not path.is_file() or path.stat().st_size != cast(int, shard["bytes"]):
            raise RuntimeError(f"missing or wrong-size cache shard: {path}")
        if verify_hashes and _sha256_file(path) != cast(str, shard["sha256"]):
            raise RuntimeError(f"cache shard digest mismatch: {path}")
    if shard_names != declared_names:
        raise RuntimeError("cache index/manifest shard inventory mismatch")


def validate_cache_hash_partition(
    output_dir: Path,
    manifest: CacheManifest,
    *,
    rank: int,
    world_size: int,
) -> None:
    """Validate one deterministic partition of a cache's payload digests.

    All ranks first repeat the complete structural validation.  Large index
    and safetensors files are then assigned round-robin so a distributed
    consumer authenticates every byte once in aggregate instead of making one
    rank hash the entire cache while its peers wait in a collective.  A rank
    scans its complete assignment even after finding a mismatch, keeping
    failure-path arrival times close enough for synchronized error reporting.

    Args:
        output_dir (Path): Cache directory.
        manifest (CacheManifest): Loaded completion manifest.
        rank (int): Zero-based digest worker rank.
        world_size (int): Number of digest workers.

    Returns:
        None.

    Raises:
        ValueError: Rank topology is invalid.
        RuntimeError: Structural validation or an assigned digest check fails.
    """
    if (
        isinstance(rank, bool)
        or isinstance(world_size, bool)
        or world_size <= 0
        or rank < 0
        or rank >= world_size
    ):
        raise ValueError("cache hash rank must be within a positive world size")
    validate_cache(output_dir, manifest, verify_hashes=False)
    artifacts: list[tuple[str, Path, str]] = [
        (
            "index",
            output_dir / manifest.index_file,
            manifest.index_sha256,
        )
    ]
    for shard in manifest.shards:
        filename: str = cast(str, shard["file"])
        artifacts.append(
            (
                filename,
                output_dir / filename,
                cast(str, shard["sha256"]),
            )
        )
    failures: list[str] = []
    for artifact_index, (name, path, expected_digest) in enumerate(artifacts):
        if artifact_index % world_size != rank:
            continue
        try:
            actual_digest: str = _sha256_file(path)
        except OSError as error:
            failures.append(f"{name}: {type(error).__name__}: {error}")
            continue
        if actual_digest != expected_digest:
            failures.append(f"{name}: digest mismatch")
    if failures:
        raise RuntimeError("cache payload validation failed: " + "; ".join(failures))


class FeatureCacheReader:
    """Random-access reader backed by a typed Arrow index.

    Attributes:
        root (Path): Complete cache directory.
        manifest (CacheManifest): Validated manifest.
        table (pa.Table): Typed Parquet index retained in Arrow form.
    """

    def __init__(self, root: Path, *, expected: CacheIdentity | None = None) -> None:
        """Open and validate one cache.

        Args:
            root (Path): Complete cache directory.
            expected (CacheIdentity | None): Optional required identity.

        Raises:
            RuntimeError: Cache validation fails.
        """
        self.root: Path = root
        self.manifest: CacheManifest = load_cache_manifest(root, expected=expected)
        validate_cache(root, self.manifest, verify_hashes=False)
        self.table: pa.Table = pq.read_table(root / self.manifest.index_file)
        keys: list[str] = self.table.column("key").to_pylist()
        self._row_by_key: dict[str, int] = {
            key: index for index, key in enumerate(keys)
        }

    def __len__(self) -> int:
        """Return indexed feature count.

        Returns:
            int: Number of records.
        """
        return self.table.num_rows

    def get(self, key: str) -> FeatureRecord:
        """Read one exact feature sequence.

        Args:
            key (str): Stable cache key.

        Returns:
            FeatureRecord: BF16 hidden state, mask, and optional shape.

        Raises:
            KeyError: The key is absent.
            RuntimeError: Shard metadata disagrees with the index.
        """
        return self.get_many((key,))[0]

    def valid_length(self, key: str) -> int:
        """Return the indexed valid-token count without opening a tensor shard.

        Args:
            key (str): Stable cache key.

        Returns:
            int: Positive number of unpadded feature tokens.

        Raises:
            KeyError: The key is absent.
            RuntimeError: The authenticated Arrow index contains an invalid
                valid-token count.
        """
        try:
            index: int = self._row_by_key[key]
        except KeyError as error:
            raise KeyError(f"feature key not found: {key}") from error
        value: object = self.table.column("valid_length")[index].as_py()
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise RuntimeError(f"invalid cached valid_length for feature key: {key}")
        return value

    def get_many(self, keys: Sequence[str]) -> list[FeatureRecord]:
        """Read an ordered batch while opening each referenced shard once.

        A training batch commonly contains many records from the same large
        safetensors shard.  Opening that file once per record is particularly
        expensive on Lustre.  This method groups only the current request by
        shard, materializes the requested slices, closes the shard immediately,
        and restores caller order.  No handles or full shards are retained, so
        file-descriptor and resident-memory use remain bounded by one shard.

        Args:
            keys (Sequence[str]): Stable keys in the caller's required order;
                duplicates are preserved.

        Returns:
            list[FeatureRecord]: Records in exactly ``keys`` order.

        Raises:
            KeyError: Any requested key is absent.
            RuntimeError: Shard metadata disagrees with the index or a shard
                cannot be read.
        """
        if not keys:
            return []
        requests_by_shard: dict[Path, list[tuple[int, str, int, int, int]]] = {}
        for output_index, key in enumerate(keys):
            try:
                index: int = self._row_by_key[key]
            except KeyError as error:
                raise KeyError(f"feature key not found: {key}") from error
            shard_name: str = cast(str, self.table.column("shard")[index].as_py())
            shard_path: Path = self.root / shard_name
            start: int = cast(int, self.table.column("offset")[index].as_py())
            length: int = cast(int, self.table.column("length")[index].as_py())
            shard_row: int = cast(int, self.table.column("row")[index].as_py())
            requests_by_shard.setdefault(shard_path, []).append(
                (output_index, key, start, start + length, shard_row)
            )

        records: list[FeatureRecord | None] = [None] * len(keys)
        for shard_path, shard_requests in requests_by_shard.items():
            try:
                with safe_open(shard_path, framework="pt", device="cpu") as handle:
                    for output_index, key, start, stop, shard_row in shard_requests:
                        # ``get_slice`` maps only each requested record.  Grouping
                        # amortizes the filesystem open/header parse without ever
                        # loading or retaining the complete approximately 512-MiB
                        # shard.
                        hidden: torch.Tensor = handle.get_slice("hidden")[
                            start:stop
                        ]  # (L, 768)
                        attention_mask: torch.Tensor = handle.get_slice(
                            "attention_mask"
                        )[
                            start:stop
                        ]  # (L,)
                        offset_pair: torch.Tensor = handle.get_slice("offsets")[
                            shard_row : shard_row + 2
                        ]  # (2,)
                        shape_row: torch.Tensor = handle.get_slice("spatial_shapes")[
                            shard_row
                        ]  # (2,)
                        if (
                            int(offset_pair[0].item()) != start
                            or int(offset_pair[1].item()) != stop
                        ):
                            raise RuntimeError(
                                "cache index offsets disagree with shard"
                            )
                        height: int = int(shape_row[0].item())
                        width: int = int(shape_row[1].item())
                        spatial_shape: tuple[int, int] | None = (
                            None if height < 0 or width < 0 else (height, width)
                        )
                        records[output_index] = FeatureRecord(
                            key=key,
                            hidden=hidden,
                            attention_mask=attention_mask.to(torch.bool),
                            spatial_shape=spatial_shape,
                        )
            except RuntimeError:
                raise
            except (OSError, SafetensorError, ValueError) as error:
                raise RuntimeError(f"cannot read cache shard: {shard_path}") from error
        if any(record is None for record in records):
            raise RuntimeError("cache batch reader failed to materialize every key")
        return [cast(FeatureRecord, record) for record in records]
