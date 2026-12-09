# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Typed values passed from the authenticated source join to label building."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple


class AuthenticatedInput(NamedTuple):
    """One authenticated upstream file.

    Attributes:
        path (Path): Resolved regular-file path.
        sha256 (str): Expected and observed SHA-256.
    """

    path: Path
    sha256: str


class BuildInput(NamedTuple):
    """Streaming input from the authenticated artifact join.

    Attributes:
        upstream (dict[str, AuthenticatedInput]): Exact upstream file identities.
        spatial_completion_sha256 (str): Semantic M6.3.3.1 completion digest.
        m62_snapshot_manifest_sha256 (str): Exact M6.2 snapshot manifest digest.
        m62_snapshot_complete (bool): Authenticated snapshot completeness.
        active_views (tuple[str, str]): Temporal/all view family to publish.
        base_context_count (int): Number of unique M6.3.2 roster contexts.
        contexts (Iterable[dict[str, object]]): Single-pass geometry exposures.
        selection_completion_sha256 (str | None): Optional M6.3.3.2 semantic digest.
        excluded_context_ids (tuple[str, ...]): Both geometries omitted after
            every tested keep fraction failed Qwen verification.
    """

    upstream: dict[str, AuthenticatedInput]
    spatial_completion_sha256: str
    m62_snapshot_manifest_sha256: str
    m62_snapshot_complete: bool
    active_views: tuple[str, str]
    base_context_count: int
    contexts: Iterable[dict[str, object]]
    selection_completion_sha256: str | None = None
    excluded_context_ids: tuple[str, ...] = ()
