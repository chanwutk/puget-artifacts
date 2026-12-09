# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticated whole-video recovery overlays for M7.2.1."""

from __future__ import annotations

from m721.recovery.coverage import (
    affected_shard_indices,
    expected_video_exclusion,
    reconcile_exclusion_overlay,
    ReconciledOverlay,
    ShardCoverage,
)
from m721.recovery.schema import (
    ExcludedMedia,
    exclusion_overlay_from_payload,
    EXCLUSION_OVERLAY_SCHEMA_VERSION,
    ExclusionOverlay,
    load_exclusion_overlay,
    VideoExclusion,
    write_exclusion_overlay,
)
from m721.recovery.snapshot import (
    default_exclusion_snapshot_root,
    ExclusionSnapshot,
    publish_exclusion_snapshot,
    validate_exclusion_snapshot,
)

__all__: list[str] = [
    "EXCLUSION_OVERLAY_SCHEMA_VERSION",
    "ExcludedMedia",
    "ExclusionOverlay",
    "ExclusionSnapshot",
    "ReconciledOverlay",
    "ShardCoverage",
    "VideoExclusion",
    "affected_shard_indices",
    "default_exclusion_snapshot_root",
    "exclusion_overlay_from_payload",
    "expected_video_exclusion",
    "load_exclusion_overlay",
    "publish_exclusion_snapshot",
    "reconcile_exclusion_overlay",
    "validate_exclusion_snapshot",
    "write_exclusion_overlay",
]
