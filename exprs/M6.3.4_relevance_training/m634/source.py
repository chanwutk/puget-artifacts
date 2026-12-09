# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Load the retained immutable source snapshot bound to M6.3.4 artifacts."""

from __future__ import annotations

import os
from pathlib import Path

from stove.slurm import SOURCE_SNAPSHOT_MANIFEST, SourceSnapshot, verify_source_snapshot


def load_bound_source_snapshot(
    manifest_path: Path,
    *,
    expected_manifest_sha256: str,
) -> SourceSnapshot:
    """Authenticate the exact retained snapshot named by an experiment artifact.

    Later waves must reuse the source that produced their plans even when the
    mutable checkout has advanced. The manifest path is therefore data, not a
    request to snapshot the current checkout again.

    Args:
        manifest_path (Path): Absolute in-snapshot manifest path.
        expected_manifest_sha256 (str): Exact manifest byte digest.

    Returns:
        SourceSnapshot: Fully content-verified retained source snapshot.

    Raises:
        RuntimeError: The path is relative, linked, or not the verified manifest.
        SourceSnapshotError: Snapshot identity, contents, or permissions differ.
    """
    if (
        not manifest_path.is_absolute()
        or manifest_path.name != SOURCE_SNAPSHOT_MANIFEST
        or manifest_path.is_symlink()
        or not manifest_path.is_file()
    ):
        raise RuntimeError("bound source snapshot manifest is missing or unsafe")
    snapshot: SourceSnapshot = verify_source_snapshot(
        manifest_path.parent,
        expected_manifest_sha256=expected_manifest_sha256,
        verify_contents=True,
    )
    if snapshot.manifest_path != manifest_path:
        raise RuntimeError("bound source snapshot manifest path differs")
    return snapshot


def execution_source_update(planned_manifest_sha256: str) -> dict[str, str] | None:
    """Authenticate an explicitly adopted loader-only execution revision.

    The run plan remains the optimization/checkpoint identity. A reviewed
    loader-only revision is separately pinned in the authenticated job script,
    so existing HF checkpoints and epoch watchers retain their original IDs.

    Args:
        planned_manifest_sha256 (str): Original run-plan source digest.

    Returns:
        dict[str, str] | None: Execution-source amendment, or no source change.

    Raises:
        RuntimeError: The explicit amendment names another base run source.
        SourceSnapshotError: Executed source differs from the pinned digest.
    """
    root: Path = Path(__file__).resolve().parents[3]
    snapshot: SourceSnapshot = verify_source_snapshot(
        root,
        expected_manifest_sha256=os.environ.get(
            "STOVE_CACHE_LOADER_SOURCE_SHA256", planned_manifest_sha256
        ),
        # Submission already verified every file; do not repeat it on DDP ranks.
        verify_contents=False,
    )
    if snapshot.manifest_sha256 == planned_manifest_sha256:
        return None
    if os.environ.get("STOVE_CACHE_LOADER_BASE_SHA256") != planned_manifest_sha256:
        raise RuntimeError("cache-loader source update has the wrong base source")
    return {
        "schema_version": "m634-cache-loader-source-update-v1",
        "base_source_manifest_sha256": planned_manifest_sha256,
        "execution_source_manifest_sha256": snapshot.manifest_sha256,
        "execution_source_commit": snapshot.source_commit,
        "execution_source_root": str(snapshot.path),
    }
