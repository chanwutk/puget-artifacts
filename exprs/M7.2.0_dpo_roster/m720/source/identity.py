# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticate immutable files consumed by the M7.2.0 roster build.

This module isolates byte-level provenance from DuckDB relation assembly.  A
caller can therefore audit how file identities and metadata manifests are
validated without walking through annotation parsing or split logic.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast, Protocol

# JSON objects crossing the artifact boundary can contain heterogeneous values.
JsonObject = dict[str, object]


class HashDigest(Protocol):
    """Structural type for an incremental hash digest."""

    def update(self, data: bytes, /) -> None:
        """Add bytes to the digest.

        Args:
            data (bytes): Next byte block.

        Returns:
            None.
        """
        ...

    def hexdigest(self) -> str:
        """Return lowercase hexadecimal output.

        Returns:
            str: Final digest.
        """
        ...


@dataclass(frozen=True)
class InputIdentity:
    """Content identity for one immutable input.

    Attributes:
        logical_name (str): Host-independent name used in semantic hashes.
        sha256 (str): SHA-256 of the exact bytes.
        size_bytes (int): Exact file size.
        row_count (int): Number of physical or logical rows.
    """

    logical_name: str
    sha256: str
    size_bytes: int
    row_count: int

    def to_dict(self) -> JsonObject:
        """Return a JSON-compatible semantic identity.

        Returns:
            JsonObject: Stable identity without a machine-specific path.
        """
        return {
            "logical_name": self.logical_name,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "row_count": self.row_count,
        }


def sha256_file(path: Path) -> str:
    """Hash one file without loading it into memory.

    Args:
        path (Path): File to hash.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    digest: HashDigest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path, logical_name: str, row_count: int) -> InputIdentity:
    """Build one immutable input identity.

    Args:
        path (Path): Existing regular file.
        logical_name (str): Host-independent manifest name.
        row_count (int): Number of rows represented by the file.

    Returns:
        InputIdentity: Byte and row identity.

    Raises:
        FileNotFoundError: If the input is not a regular file.
    """
    if not path.is_file():
        raise FileNotFoundError(path)
    return InputIdentity(
        logical_name, sha256_file(path), path.stat().st_size, row_count
    )


def json_object(value: object, context: str) -> JsonObject:
    """Require one dynamic JSON object.

    Args:
        value (object): Decoded JSON value.
        context (str): Error-message context.

    Returns:
        JsonObject: Validated mapping.

    Raises:
        ValueError: If ``value`` is not an object with string keys.
    """
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{context} must be a JSON object")
    return cast(JsonObject, value)


def nonempty_text(value: object, context: str) -> str:
    """Require a nonempty string.

    Args:
        value (object): Dynamic field value.
        context (str): Error-message context.

    Returns:
        str: Validated text.

    Raises:
        ValueError: If the value is not nonempty text.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(f"{context} must be a nonempty string")
    return value


def authenticate_metadata_manifest(
    path: Path,
    metadata: InputIdentity,
    metadata_semantic_sha256: str,
) -> InputIdentity:
    """Verify that a metadata manifest authenticates the consumed table.

    Both the completed legacy JSONL inventory and the new shared Parquet cache
    are accepted during cutover. Their field names differ, but each must bind
    the exact filename, byte digest, size, and row count used by this build.

    Args:
        path (Path): Legacy or shared-cache manifest.
        metadata (InputIdentity): Observed metadata table identity.
        metadata_semantic_sha256 (str): Observed host-neutral row digest.

    Returns:
        InputIdentity: Exact manifest identity.

    Raises:
        ValueError: If the manifest does not authenticate ``metadata``.
    """
    payload: JsonObject = json_object(
        json.loads(path.read_text(encoding="utf-8")), str(path)
    )
    if "parquet_sha256" in payload:
        expected_filename: object = payload.get("parquet_filename")
        expected_sha256: object = payload.get("parquet_sha256")
        expected_size: object = payload.get("parquet_size_bytes")
    elif "metadata_sha256" in payload:
        expected_filename = payload.get("metadata_filename")
        expected_sha256 = payload.get("metadata_sha256")
        expected_size = payload.get("metadata_size_bytes")
    else:
        raise ValueError("unsupported metadata manifest schema")
    expected_rows: object = payload.get("row_count")
    observed: tuple[object, object, object, object] = (
        metadata.logical_name,
        metadata.sha256,
        metadata.size_bytes,
        metadata.row_count,
    )
    expected: tuple[object, object, object, object] = (
        expected_filename,
        expected_sha256,
        expected_size,
        expected_rows,
    )
    if observed != expected:
        raise ValueError(
            "metadata manifest does not authenticate the consumed table: "
            f"observed={observed!r}, expected={expected!r}"
        )
    declared_semantic: object = payload.get("semantic_sha256")
    if declared_semantic is not None and declared_semantic != metadata_semantic_sha256:
        raise ValueError("metadata semantic SHA-256 mismatch")
    return file_identity(path, path.name, 1)


__all__: list[str] = [
    "HashDigest",
    "InputIdentity",
    "JsonObject",
    "authenticate_metadata_manifest",
    "file_identity",
    "json_object",
    "nonempty_text",
    "sha256_file",
]
