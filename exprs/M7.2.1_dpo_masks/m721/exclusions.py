# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Compatibility imports for authenticated M7.2.1 exclusion recovery.

New code is organized by responsibility under :mod:`m721.recovery`. This
facade keeps existing worker and launcher imports short and stable.
"""

from __future__ import annotations

from m721.recovery import (
    affected_shard_indices,
    default_exclusion_snapshot_root,
    ExcludedMedia,
    exclusion_overlay_from_payload,
    EXCLUSION_OVERLAY_SCHEMA_VERSION,
    ExclusionOverlay,
    ExclusionSnapshot,
    expected_video_exclusion,
    load_exclusion_overlay,
    publish_exclusion_snapshot,
    reconcile_exclusion_overlay,
    ReconciledOverlay,
    ShardCoverage,
    validate_exclusion_snapshot,
    VideoExclusion,
    write_exclusion_overlay,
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
