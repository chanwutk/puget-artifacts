# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared bounded-memory SHA-256 helpers for M6.3.4 artifacts."""

from __future__ import annotations

import hashlib
from pathlib import Path


def file_sha256(path: Path) -> str:
    """Hash one file without loading it into memory.

    Args:
        path (Path): Existing file path.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    digest: hashlib._Hash = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()
