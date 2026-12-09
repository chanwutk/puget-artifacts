# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Small atomic file-publication helpers for SLURM coordination state."""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path


def atomic_write_text(path: str | os.PathLike[str], content: str) -> None:
    """Atomically replace one UTF-8 text file on its destination filesystem.

    The temporary file is created beside the destination so ``os.replace``
    cannot cross filesystems. Existing permissions are preserved; a new
    coordination file is mode 0644 so group tooling can consume the same
    manifests and receipts as before this helper was introduced. Flushing and
    fsyncing before the rename ensures a submission journal never advertises
    bytes that were only buffered in the Python process.

    Args:
        path (str | os.PathLike[str]): Destination file.
        content (str): Complete replacement contents.

    Returns:
        None.
    """
    destination: Path = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mode: int = (
        stat.S_IMODE(destination.stat().st_mode) if destination.exists() else 0o644
    )
    descriptor: int
    temporary_name: str
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    temporary: Path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, destination)
        directory_descriptor: int = os.open(
            destination.parent,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
        )
        try:
            # Rename atomicity alone does not make the directory entry durable
            # across a host crash; persist the parent after publication.
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
