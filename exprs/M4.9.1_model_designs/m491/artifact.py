# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Small canonical-JSON and file-identity helpers shared by M4.9 stages."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast, Mapping

from stove.slurm import atomic_write_text


def file_sha256(path: Path) -> str:
    """Hash an artifact without materializing it in memory.

    Args:
        path (Path): Existing artifact.

    Returns:
        str: SHA-256 of the exact bytes.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_json(payload: object) -> str:
    """Serialize JSON with stable ordering and no nonfinite numbers.

    Args:
        payload (object): JSON-compatible value.

    Returns:
        str: Compact canonical serialization.
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def json_sha256(payload: object) -> str:
    """Hash the canonical representation of one JSON value.

    Args:
        payload (object): JSON-compatible identity.

    Returns:
        str: SHA-256 of its canonical representation.
    """
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    """Read an object at the heterogeneous experiment JSON boundary.

    Args:
        path (Path): JSON artifact.

    Returns:
        dict[str, Any]: Heterogeneous wire fields; consumers validate their schema.

    Raises:
        ValueError: The artifact is a symlink or has a non-object root.
    """
    if path.is_symlink():
        raise ValueError(f"artifact must not be a symlink: {path}")
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"JSON artifact must be an object: {path}")
    return cast(dict[str, Any], raw)


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    """Atomically write a compact JSON object.

    Args:
        path (Path): Destination file.
        payload (Mapping[str, object]): JSON-compatible content.

    Returns:
        None.
    """
    if path.is_symlink():
        raise ValueError(f"artifact must not be a symlink: {path}")
    atomic_write_text(path, canonical_json(dict(payload)) + "\n")


def publish_json(path: Path, payload: Mapping[str, object]) -> dict[str, Any]:
    """Publish an immutable self-authenticating completion or plan.

    Args:
        path (Path): Destination; matching existing content is an idempotent no-op.
        payload (Mapping[str, object]): Schema-specific content without a digest.

    Returns:
        dict[str, Any]: Published heterogeneous JSON including ``sha256``.

    Raises:
        ValueError: The destination already contains a different identity.
    """
    identity: dict[str, Any] = dict(payload)
    identity.pop("sha256", None)
    identity["sha256"] = json_sha256(identity)
    if path.exists():
        if load_authenticated_json(path) != identity:
            raise ValueError(f"refusing to replace an immutable artifact: {path}")
        return identity
    write_json(path, identity)
    return identity


def load_authenticated_json(
    path: Path, expected_sha256: str | None = None
) -> dict[str, Any]:
    """Authenticate a completion's self-digest and optional consumer binding.

    Args:
        path (Path): Published completion or immutable plan.
        expected_sha256 (str | None): Optional expected semantic digest.

    Returns:
        dict[str, Any]: Authentic heterogeneous wire object.

    Raises:
        ValueError: Self-digest or expected identity disagrees.
    """
    raw: dict[str, Any] = read_json(path)
    digest: object = raw.get("sha256")
    content: dict[str, Any] = {
        key: value for key, value in raw.items() if key != "sha256"
    }
    if digest != json_sha256(content) or (
        expected_sha256 is not None and digest != expected_sha256
    ):
        raise ValueError(f"artifact identity mismatch: {path}")
    return raw
