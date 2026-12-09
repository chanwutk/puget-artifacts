# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Deterministic parallel image inspection with restart-safe cache shards.

The source adapters can reference the same COCO image more than once.  This
module inspects each unique path exactly once, keeps process scheduling out of
the corpus identity, and checkpoints completed chunks through atomic renames.
Cache rows authenticate both their source-file stat fingerprint and computed
identity payload so a truncated, stale, or edited shard is never trusted.
"""

from __future__ import annotations

import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import cast, Iterator, Mapping, Sequence, TypeVar

from .identity import inspect_image
from .records import Split

# Bump this whenever canonical decode, digest, thumbnail, or pHash semantics change.
IDENTITY_CACHE_SCHEMA: str = "m4.0-source-identities-v1"

_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class IdentityRequest:
    """One stat-authenticated image-inspection request.

    Attributes:
        path (Path): Source image path used by the decoder.
        size (int): Encoded-file size at request construction.
        mtime_ns (int): Encoded-file nanosecond modification timestamp.
    """

    path: Path
    size: int
    mtime_ns: int


@dataclass(frozen=True, slots=True)
class CachedIdentity:
    """One source fingerprint and its canonical decoded-pixel identity.

    Attributes:
        path (Path): Source image path.
        size (int): Encoded-file size used to authenticate reuse.
        mtime_ns (int): Encoded-file timestamp used to authenticate reuse.
        pixel_digest (str): SHA-256 over canonical decoded RGB pixels.
        width (int): Canonical decoded width.
        height (int): Canonical decoded height.
        phash (int): Deterministic 64-bit perceptual hash.
    """

    path: Path
    size: int
    mtime_ns: int
    pixel_digest: str
    width: int
    height: int
    phash: int


@dataclass(frozen=True, slots=True)
class IdentityCacheStats:
    """Operational counters excluded from published corpus identity.

    Attributes:
        total_images (int): Number of unique source images requested.
        cached_images (int): Images restored from authenticated cache shards.
        computed_images (int): Images decoded during this invocation.
        cache_generation (Path | None): Work-specific cache directory, if used.
    """

    total_images: int
    cached_images: int
    computed_images: int
    cache_generation: Path | None


def _compact_json(value: object) -> str:
    """Serialize one cache payload in canonical compact form.

    Args:
        value (object): JSON-compatible value.

    Returns:
        str: Stable one-line JSON text.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _payload_digest(value: Mapping[str, object]) -> str:
    """Hash one canonical cache payload.

    Args:
        value (Mapping[str, object]): Payload excluding its digest field.

    Returns:
        str: SHA-256 hexadecimal digest.
    """
    return sha256(_compact_json(dict(value)).encode("utf-8")).hexdigest()


def _request(path: Path) -> IdentityRequest:
    """Capture the inexpensive source fingerprint used for cache validation.

    Args:
        path (Path): Existing encoded image.

    Returns:
        IdentityRequest: Stable inspection request.

    Raises:
        FileNotFoundError: The image is absent.
    """
    stat_result: os.stat_result = path.stat()
    return IdentityRequest(
        path=path, size=stat_result.st_size, mtime_ns=stat_result.st_mtime_ns
    )


def _request_row(request: IdentityRequest) -> dict[str, object]:
    """Convert one request to its canonical JSON representation.

    Args:
        request (IdentityRequest): Source request.

    Returns:
        dict[str, object]: Stable JSON row.
    """
    return {
        "path": str(request.path),
        "size": request.size,
        "mtime_ns": request.mtime_ns,
    }


def _requests_digest(requests: Sequence[IdentityRequest]) -> str:
    """Hash an ordered request sequence without ambiguous concatenation.

    Args:
        requests (Sequence[IdentityRequest]): Ordered source requests.

    Returns:
        str: SHA-256 hexadecimal digest.
    """
    digest = sha256()
    for request in requests:
        encoded: bytes = _compact_json(_request_row(request)).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big"))
        digest.update(encoded)
    return digest.hexdigest()


def _inspect_request(request: IdentityRequest) -> CachedIdentity:
    """Decode and identify one request inside a worker process.

    Args:
        request (IdentityRequest): Stat-authenticated source request.

    Returns:
        CachedIdentity: Canonical decoded-pixel result.

    Raises:
        RuntimeError: The source changed between fingerprinting and decode.
        OSError: Pillow cannot decode the image.
    """
    before: os.stat_result = request.path.stat()
    if (before.st_size, before.st_mtime_ns) != (request.size, request.mtime_ns):
        raise RuntimeError(f"source changed before inspection: {request.path}")
    identity = inspect_image(request.path, str(request.path), Split.TRAIN)
    after: os.stat_result = request.path.stat()
    if (after.st_size, after.st_mtime_ns) != (request.size, request.mtime_ns):
        raise RuntimeError(f"source changed during inspection: {request.path}")
    return CachedIdentity(
        path=request.path,
        size=request.size,
        mtime_ns=request.mtime_ns,
        pixel_digest=identity.pixel_digest,
        width=identity.width,
        height=identity.height,
        phash=identity.phash,
    )


def _result_row(result: CachedIdentity) -> dict[str, object]:
    """Convert one computed result to a canonical JSON row.

    Args:
        result (CachedIdentity): Computed image identity.

    Returns:
        dict[str, object]: Stable JSON row.
    """
    row: dict[str, object] = asdict(result)
    row["path"] = str(result.path)
    return row


def _chunked(values: Sequence[_T], size: int) -> Iterator[tuple[int, tuple[_T, ...]]]:
    """Yield indexed consecutive chunks from a sequence.

    Args:
        values (Sequence[_T]): Ordered values.
        size (int): Positive chunk size.

    Yields:
        tuple[int, tuple[_T, ...]]: Zero-based chunk index and values.
    """
    for start in range(0, len(values), size):
        yield start // size, tuple(values[start : start + size])


def _parse_cached_identity(raw: object, request: IdentityRequest) -> CachedIdentity:
    """Validate and reconstruct one untrusted cache row.

    Args:
        raw (object): Parsed JSON value.
        request (IdentityRequest): Expected source fingerprint.

    Returns:
        CachedIdentity: Validated typed result.

    Raises:
        ValueError: The row is malformed, stale, or outside field ranges.
    """
    if not isinstance(raw, dict):
        raise ValueError("identity cache row is not an object")
    expected_keys: set[str] = {
        "path",
        "size",
        "mtime_ns",
        "pixel_digest",
        "width",
        "height",
        "phash",
    }
    if set(raw) != expected_keys:
        raise ValueError("identity cache row fields differ from schema")
    if (
        raw["path"] != str(request.path)
        or raw["size"] != request.size
        or raw["mtime_ns"] != request.mtime_ns
    ):
        raise ValueError("identity cache source fingerprint mismatch")
    pixel_digest: object = raw["pixel_digest"]
    width: object = raw["width"]
    height: object = raw["height"]
    phash: object = raw["phash"]
    if (
        not isinstance(pixel_digest, str)
        or len(pixel_digest) != 64
        or any(character not in "0123456789abcdef" for character in pixel_digest)
    ):
        raise ValueError("identity cache pixel digest is malformed")
    # ``bool`` is an ``int`` subclass, so reject it explicitly for typed fields.
    if (
        not isinstance(width, int)
        or isinstance(width, bool)
        or width <= 0
        or not isinstance(height, int)
        or isinstance(height, bool)
        or height <= 0
        or not isinstance(phash, int)
        or isinstance(phash, bool)
        or not 0 <= phash < 2**64
    ):
        raise ValueError("identity cache numeric field is malformed")
    return CachedIdentity(
        path=request.path,
        size=request.size,
        mtime_ns=request.mtime_ns,
        pixel_digest=pixel_digest,
        width=width,
        height=height,
        phash=phash,
    )


def _read_shard(
    path: Path,
    shard_index: int,
    requests: tuple[IdentityRequest, ...],
) -> tuple[CachedIdentity, ...] | None:
    """Read an authenticated shard or report a safe cache miss.

    Args:
        path (Path): Cache shard path.
        shard_index (int): Expected zero-based shard index.
        requests (tuple[IdentityRequest, ...]): Expected ordered inputs.

    Returns:
        tuple[CachedIdentity, ...] | None: Valid rows, or ``None`` when stale,
        malformed, edited, truncated, or absent.
    """
    try:
        parsed: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            return None
        raw_digest: object = parsed.get("payload_sha256")
        payload: dict[str, object] = {
            key: cast(object, value)
            for key, value in parsed.items()
            if key != "payload_sha256"
        }
        if not isinstance(raw_digest, str) or _payload_digest(payload) != raw_digest:
            return None
        if (
            payload.get("schema_version") != IDENTITY_CACHE_SCHEMA
            or payload.get("shard_index") != shard_index
            or payload.get("input_sha256") != _requests_digest(requests)
        ):
            return None
        raw_items: object = payload.get("items")
        if not isinstance(raw_items, list) or len(raw_items) != len(requests):
            return None
        return tuple(
            _parse_cached_identity(raw, request)
            for raw, request in zip(raw_items, requests, strict=True)
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError):
        return None


def _write_atomic_json(path: Path, value: Mapping[str, object]) -> None:
    """Write compact JSON through a same-directory atomic rename.

    Args:
        path (Path): Final path.
        value (Mapping[str, object]): JSON payload.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        temporary.write_text(_compact_json(dict(value)) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_shard(
    path: Path,
    shard_index: int,
    requests: tuple[IdentityRequest, ...],
    results: tuple[CachedIdentity, ...],
) -> str:
    """Atomically publish one authenticated cache shard.

    Args:
        path (Path): Final shard path.
        shard_index (int): Zero-based shard index.
        requests (tuple[IdentityRequest, ...]): Ordered source fingerprints.
        results (tuple[CachedIdentity, ...]): Ordered computed identities.

    Returns:
        str: Shard payload digest.

    Raises:
        ValueError: Results do not correspond exactly to requests.
    """
    if len(requests) != len(results) or any(
        result.path != request.path
        or result.size != request.size
        or result.mtime_ns != request.mtime_ns
        for request, result in zip(requests, results, strict=True)
    ):
        raise ValueError("identity worker results do not match requests")
    payload: dict[str, object] = {
        "schema_version": IDENTITY_CACHE_SCHEMA,
        "shard_index": shard_index,
        "input_sha256": _requests_digest(requests),
        "items": [_result_row(result) for result in results],
    }
    payload_digest: str = _payload_digest(payload)
    document: dict[str, object] = {**payload, "payload_sha256": payload_digest}
    _write_atomic_json(path, document)
    return payload_digest


def _write_manifest(
    generation_dir: Path,
    requests: tuple[IdentityRequest, ...],
    shard_size: int,
    shards: Sequence[Mapping[str, object]],
) -> None:
    """Atomically publish the complete work-generation manifest.

    Args:
        generation_dir (Path): Work-digest-specific cache directory.
        requests (tuple[IdentityRequest, ...]): Complete ordered work list.
        shard_size (int): Cache checkpoint granularity.
        shards (Sequence[Mapping[str, object]]): Authenticated shard inventory.

    Returns:
        None.
    """
    payload: dict[str, object] = {
        "schema_version": IDENTITY_CACHE_SCHEMA,
        "work_sha256": _requests_digest(requests),
        "item_count": len(requests),
        "shard_size": shard_size,
        "shards": [dict(shard) for shard in shards],
    }
    document: dict[str, object] = {
        **payload,
        "payload_sha256": _payload_digest(payload),
    }
    _write_atomic_json(generation_dir / "manifest.json", document)


def inspect_image_paths(
    paths: Sequence[Path],
    *,
    workers: int,
    cache_dir: Path | None = None,
    shard_size: int = 512,
) -> tuple[dict[Path, CachedIdentity], IdentityCacheStats]:
    """Inspect unique image paths with ordered processes and resumable shards.

    Worker completion order never affects the returned insertion order.  A
    worker exception is propagated, while previously completed cache shards
    remain valid for a later invocation.  Operational cache counters are
    returned separately so they cannot alter the published corpus manifest.

    Args:
        paths (Sequence[Path]): Source paths in deterministic first-use order.
        workers (int): Number of worker processes; one runs serially in-process.
        cache_dir (Path | None): Optional root for authenticated checkpoint shards.
        shard_size (int): Number of images checkpointed atomically per shard.

    Returns:
        tuple[dict[Path, CachedIdentity], IdentityCacheStats]: Ordered path lookup
        and non-semantic operational counters.

    Raises:
        ValueError: Worker/shard counts are invalid or input paths repeat.
        OSError: An image is absent, changes during work, or cannot be decoded.
    """
    if workers <= 0:
        raise ValueError("identity worker count must be positive")
    if shard_size <= 0:
        raise ValueError("identity cache shard size must be positive")
    ordered_paths: tuple[Path, ...] = tuple(paths)
    if len(set(ordered_paths)) != len(ordered_paths):
        raise ValueError("identity inspection paths must be unique")
    requests: tuple[IdentityRequest, ...] = tuple(
        _request(path) for path in ordered_paths
    )
    work_digest: str = _requests_digest(requests)
    generation_dir: Path | None = (
        cache_dir / work_digest if cache_dir is not None else None
    )
    chunks: tuple[tuple[int, tuple[IdentityRequest, ...]], ...] = tuple(
        _chunked(requests, shard_size)
    )
    results_by_chunk: list[tuple[CachedIdentity, ...] | None] = []
    cached_images: int = 0
    for shard_index, chunk_requests in chunks:
        cached: tuple[CachedIdentity, ...] | None = None
        if generation_dir is not None:
            cached = _read_shard(
                generation_dir / f"part-{shard_index:05d}.json",
                shard_index,
                chunk_requests,
            )
        results_by_chunk.append(cached)
        if cached is not None:
            cached_images += len(cached)

    missing_indices: tuple[int, ...] = tuple(
        index for index, result in enumerate(results_by_chunk) if result is None
    )
    executor: ProcessPoolExecutor | None = (
        # Scientific libraries may already own helper threads by this phase;
        # spawning avoids the fork-with-threads deadlock class.
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
        )
        if workers > 1 and missing_indices
        else None
    )
    try:
        for chunk_index in missing_indices:
            shard_index, chunk_requests = chunks[chunk_index]
            if executor is None:
                computed: tuple[CachedIdentity, ...] = tuple(
                    _inspect_request(request) for request in chunk_requests
                )
            else:
                map_chunksize: int = max(1, len(chunk_requests) // (workers * 4))
                computed = tuple(
                    executor.map(
                        _inspect_request,
                        chunk_requests,
                        chunksize=map_chunksize,
                    )
                )
            results_by_chunk[chunk_index] = computed
            if generation_dir is not None:
                _write_shard(
                    generation_dir / f"part-{shard_index:05d}.json",
                    shard_index,
                    chunk_requests,
                    computed,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    completed_chunks: tuple[tuple[CachedIdentity, ...], ...] = tuple(
        result for result in results_by_chunk if result is not None
    )
    flattened: tuple[CachedIdentity, ...] = tuple(
        result for chunk in completed_chunks for result in chunk
    )
    if len(flattened) != len(requests):
        raise RuntimeError("identity inspection ended with incomplete work")
    if generation_dir is not None:
        shard_inventory: list[dict[str, object]] = []
        for shard_index, chunk_requests in chunks:
            shard_path: Path = generation_dir / f"part-{shard_index:05d}.json"
            parsed: object = json.loads(shard_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict) or not isinstance(
                parsed.get("payload_sha256"), str
            ):
                raise RuntimeError(
                    f"published identity shard is malformed: {shard_path}"
                )
            shard_inventory.append(
                {
                    "path": shard_path.name,
                    "items": len(chunk_requests),
                    "input_sha256": _requests_digest(chunk_requests),
                    "payload_sha256": parsed["payload_sha256"],
                }
            )
        _write_manifest(generation_dir, requests, shard_size, shard_inventory)
    lookup: dict[Path, CachedIdentity] = {result.path: result for result in flattened}
    return lookup, IdentityCacheStats(
        total_images=len(requests),
        cached_images=cached_images,
        computed_images=len(requests) - cached_images,
        cache_generation=generation_dir,
    )
