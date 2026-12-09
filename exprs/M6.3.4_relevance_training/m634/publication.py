# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Race-safe create-only publication shared by M6.3.4 controllers."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Mapping

from .json_utils import canonical_json


def fsync_directory(path: Path) -> None:
    """Persist directory-entry changes after immutable publication.

    Args:
        path (Path): Existing directory whose entries changed.

    Returns:
        None.

    Raises:
        OSError: The directory cannot be opened or synchronized.
    """
    descriptor: int = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_create_only_bytes(path: Path, payload: bytes, *, label: str) -> None:
    """Publish immutable bytes without replacing a concurrent winner.

    Args:
        path (Path): Final artifact path.
        payload (bytes): Exact bytes to publish.
        label (str): Human-readable artifact name for diagnostics.

    Returns:
        None.

    Raises:
        RuntimeError: An existing target is unsafe, unreadable, or different.
        OSError: Staging or create-only publication fails.
    """

    def require_exact_existing() -> bool:
        """Return whether a safe exact destination already exists.

        Returns:
            bool: Whether the exact destination is already published.

        Raises:
            RuntimeError: A present destination is unsafe or conflicting.
        """
        if not path.exists() and not path.is_symlink():
            return False
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"existing {label} destination is unsafe: {path}")
        try:
            observed: bytes = path.read_bytes()
        except OSError as error:
            raise RuntimeError(f"existing {label} is unreadable: {path}") from error
        if observed != payload:
            raise RuntimeError(f"existing {label} conflicts: {path}")
        return True

    if path.parent.is_symlink() or (path.parent.exists() and not path.parent.is_dir()):
        raise RuntimeError(f"{label} parent is unsafe: {path.parent}")
    if require_exact_existing():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink() or not path.parent.is_dir():
        raise RuntimeError(f"{label} parent is unsafe: {path.parent}")
    temporary: Path = path.with_name(
        f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    )
    published: bool = False
    try:
        with temporary.open("xb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        try:
            os.link(temporary, path)
            published = True
        except FileExistsError:
            if not require_exact_existing():
                raise RuntimeError(f"{label} race lost without a destination")
    finally:
        temporary.unlink(missing_ok=True)
        if published:
            fsync_directory(path.parent)


def publish_create_only_json(
    path: Path,
    payload: Mapping[str, object],
    *,
    label: str,
) -> None:
    """Publish one canonical compact-JSON artifact create-only.

    Args:
        path (Path): Final artifact path.
        payload (Mapping[str, object]): Complete JSON-compatible mapping.
        label (str): Human-readable artifact name for diagnostics.

    Returns:
        None.

    Raises:
        RuntimeError: An existing target is unsafe, unreadable, or different.
        OSError: Staging or create-only publication fails.
    """
    encoded: bytes = (canonical_json(dict(payload)) + "\n").encode("utf-8")
    publish_create_only_bytes(path, encoded, label=label)
