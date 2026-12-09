# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Publish exclusion overlays as authenticated immutable source snapshots."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from m721.plan.types import require_sha256
from m721.recovery.schema import ExclusionOverlay, load_exclusion_overlay

# Keep recovery inputs beside source snapshots, but under their own namespace.
EXCLUSION_SNAPSHOT_SUBDIRECTORY: Final[Path] = Path(
    "exclusion_overlays/M7.2.1_dpo_masks"
)

# Staging tokens become path components and therefore use a narrow alphabet.
STAGING_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"
)


@dataclass(frozen=True)
class ExclusionSnapshot:
    """Immutable external copy of one canonical overlay.

    Attributes:
        path (Path): Absolute read-only overlay file.
        overlay_sha256 (str): Semantic overlay digest.
        file_sha256 (str): Exact canonical file digest.
        newly_published (bool): Whether this call created the snapshot.
    """

    path: Path
    overlay_sha256: str
    file_sha256: str
    newly_published: bool


def default_exclusion_snapshot_root(repository_root: Path) -> Path:
    """Resolve the required external exclusion-snapshot root.

    Args:
        repository_root (Path): Mutable checkout that snapshots must avoid.

    Returns:
        Path: External content-addressed snapshot root.

    Raises:
        RuntimeError: If ``STOVE_SOURCE_SNAPSHOTS`` is absent or relative.
        ValueError: If it resolves inside the checkout.
    """
    raw: str = os.environ.get("STOVE_SOURCE_SNAPSHOTS", "").strip()
    if not raw:
        raise RuntimeError("$STOVE_SOURCE_SNAPSHOTS is required")
    configured: Path = Path(raw).expanduser()
    if not configured.is_absolute():
        raise RuntimeError("$STOVE_SOURCE_SNAPSHOTS must be absolute")
    root: Path = configured.resolve(strict=False)
    repository: Path = repository_root.expanduser().resolve(strict=True)
    try:
        root.relative_to(repository)
    except ValueError:
        return root / EXCLUSION_SNAPSHOT_SUBDIRECTORY
    raise ValueError("exclusion snapshots must be outside the mutable repository")


def _fsync_directory(path: Path) -> None:
    """Flush a directory entry update to durable storage.

    Args:
        path (Path): Existing directory to synchronize.

    Returns:
        None.
    """
    descriptor: int = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_exclusion_snapshot(
    overlay: ExclusionOverlay,
    *,
    repository_root: Path,
    staging_token: str,
) -> ExclusionSnapshot:
    """Publish a recursively read-only, content-addressed overlay snapshot.

    Args:
        overlay (ExclusionOverlay): Reconciled overlay to publish.
        repository_root (Path): Mutable checkout excluded from destinations.
        staging_token (str): Safe controller-scoped publication token.

    Returns:
        ExclusionSnapshot: Validated immutable snapshot identity.

    Raises:
        FileExistsError: If the staging path already exists.
        ValueError: If the token or an existing snapshot is unsafe/different.
        RuntimeError: If the newly published snapshot fails validation.
    """
    if STAGING_TOKEN_RE.fullmatch(staging_token) is None:
        raise ValueError("exclusion snapshot staging token is unsafe")
    root: Path = default_exclusion_snapshot_root(repository_root)
    destination: Path = root / overlay.sha256() / "overlay.json"
    encoded: bytes = overlay.file_bytes()
    file_sha256: str = hashlib.sha256(encoded).hexdigest()
    if destination.exists() or destination.is_symlink():
        loaded: ExclusionOverlay = load_exclusion_overlay(
            destination,
            expected_overlay_sha256=overlay.sha256(),
            expected_file_sha256=file_sha256,
        )
        if (
            loaded != overlay
            or destination.stat().st_mode & 0o222
            or destination.parent.stat().st_mode & 0o222
        ):
            raise ValueError("existing exclusion snapshot is mutable or different")
        return ExclusionSnapshot(destination, overlay.sha256(), file_sha256, False)

    directory: Path = destination.parent
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging: Path = directory.with_name(f".{directory.name}.{staging_token}.incomplete")
    if staging.exists() or staging.is_symlink():
        raise FileExistsError("exclusion snapshot staging path already exists")
    staging.mkdir()
    try:
        staged_file: Path = staging / destination.name
        with staged_file.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        staged_file.chmod(staged_file.stat().st_mode & ~0o222)
        _fsync_directory(staging)
        staging.chmod(staging.stat().st_mode & ~0o222)
        os.replace(staging, directory)
        # A durable file is insufficient if the publication rename itself is
        # lost. Flush the parent after the content-addressed directory rename.
        _fsync_directory(directory.parent)
    except BaseException:
        if staging.exists() and not staging.is_symlink():
            staging.chmod(staging.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
            for child in staging.iterdir():
                child.chmod(child.stat().st_mode | stat.S_IWUSR)
            shutil.rmtree(staging)
        raise

    loaded = load_exclusion_overlay(
        destination,
        expected_overlay_sha256=overlay.sha256(),
        expected_file_sha256=file_sha256,
    )
    if (
        loaded != overlay
        or destination.stat().st_mode & 0o222
        or destination.parent.stat().st_mode & 0o222
    ):
        raise RuntimeError("published exclusion snapshot failed validation")
    return ExclusionSnapshot(destination, overlay.sha256(), file_sha256, True)


def validate_exclusion_snapshot(
    path: Path,
    *,
    expected_overlay_sha256: str,
    expected_file_sha256: str,
    repository_root: Path,
) -> ExclusionSnapshot:
    """Reauthenticate an external read-only overlay snapshot at runtime.

    Args:
        path (Path): Snapshot overlay file.
        expected_overlay_sha256 (str): Pinned semantic digest.
        expected_file_sha256 (str): Pinned exact byte digest.
        repository_root (Path): Mutable checkout the snapshot must avoid.

    Returns:
        ExclusionSnapshot: Validated snapshot identity.

    Raises:
        ValueError: If location, permissions, or content differs.
    """
    semantic_sha256: str = require_sha256(
        expected_overlay_sha256, "expected exclusion-overlay SHA-256"
    )
    resolved: Path = path.expanduser().resolve(strict=True)
    configured_root: Path = default_exclusion_snapshot_root(repository_root).resolve(
        strict=False
    )
    if (
        resolved.name != "overlay.json"
        or resolved.parent.parent != configured_root
        or resolved.parent.name != semantic_sha256
    ):
        raise ValueError(
            "exclusion snapshot must use its content-addressed "
            "$STOVE_SOURCE_SNAPSHOTS location"
        )
    if resolved.stat().st_mode & 0o222 or resolved.parent.stat().st_mode & 0o222:
        raise ValueError("exclusion snapshot is writable")
    overlay: ExclusionOverlay = load_exclusion_overlay(
        resolved,
        expected_overlay_sha256=expected_overlay_sha256,
        expected_file_sha256=expected_file_sha256,
    )
    return ExclusionSnapshot(
        resolved,
        overlay.sha256(),
        hashlib.sha256(overlay.file_bytes()).hexdigest(),
        False,
    )


__all__: list[str] = [
    "ExclusionSnapshot",
    "default_exclusion_snapshot_root",
    "publish_exclusion_snapshot",
    "validate_exclusion_snapshot",
]
