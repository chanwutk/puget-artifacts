# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reconcile an exclusion overlay with its immutable M7.2.1 run plan."""

from __future__ import annotations

from dataclasses import dataclass

from m721.plan import PhysicalVideoGroup, RunPlan
from m721.plan.types import require_sha256
from m721.recovery.schema import ExcludedMedia, ExclusionOverlay, VideoExclusion


@dataclass(frozen=True)
class ShardCoverage:
    """Plan-minus-overlay coverage for one unchanged shard identity.

    Attributes:
        shard_index (int): Original shard index.
        shard_id (str): Original shard identity.
        included_video_indices (tuple[int, ...]): Original in-shard positions.
        included_video_ids (tuple[str, ...]): Remaining videos in plan order.
        included_context_ids (tuple[str, ...]): Remaining samples in plan order.
        excluded_video_ids (tuple[str, ...]): Removed videos in plan order.
        excluded_sample_ids (tuple[str, ...]): Removed samples in plan order.
    """

    shard_index: int
    shard_id: str
    included_video_indices: tuple[int, ...]
    included_video_ids: tuple[str, ...]
    included_context_ids: tuple[str, ...]
    excluded_video_ids: tuple[str, ...]
    excluded_sample_ids: tuple[str, ...]

    @property
    def is_reduced(self) -> bool:
        """Return whether this shard loses at least one whole video.

        Returns:
            bool: True for an affected shard.
        """
        return bool(self.excluded_video_ids)


@dataclass(frozen=True)
class ReconciledOverlay:
    """Validated global plan-minus-overlay coverage.

    Attributes:
        overlay (ExclusionOverlay): Authenticated source overlay.
        shards (tuple[ShardCoverage, ...]): Coverage for every base shard.
        included_context_ids (tuple[str, ...]): Global retained roster order.
        excluded_context_ids (tuple[str, ...]): Global excluded roster order.
    """

    overlay: ExclusionOverlay
    shards: tuple[ShardCoverage, ...]
    included_context_ids: tuple[str, ...]
    excluded_context_ids: tuple[str, ...]

    def shard_for_index(self, shard_index: int) -> ShardCoverage:
        """Return one contiguous base-shard coverage record.

        Args:
            shard_index (int): Original zero-based shard index.

        Returns:
            ShardCoverage: Matching coverage.

        Raises:
            IndexError: If the index is outside the plan.
        """
        if shard_index < 0 or shard_index >= len(self.shards):
            raise IndexError("shard index is outside reconciled overlay")
        return self.shards[shard_index]


def _media_digest(video: PhysicalVideoGroup) -> tuple[ExcludedMedia, ...]:
    """Return exact active media hashes for one planned physical video.

    Args:
        video (PhysicalVideoGroup): Planned video group.

    Returns:
        tuple[ExcludedMedia, ...]: Exact media identities in plan order.
    """
    result: list[ExcludedMedia] = []
    for planned in video.media:
        locator = planned.contexts[0].media
        digest: str | None = (
            locator.file_sha256 if locator.kind == "file" else locator.member_sha256
        )
        result.append(
            ExcludedMedia(
                video_key=planned.video_key,
                content_sha256=require_sha256(digest, "planned media content digest"),
            )
        )
    return tuple(result)


def expected_video_exclusion(
    video: PhysicalVideoGroup, *, reason: str
) -> VideoExclusion:
    """Build the exact exclusion record required for a planned video.

    Args:
        video (PhysicalVideoGroup): Whole planned video.
        reason (str): Human-auditable exclusion rationale.

    Returns:
        VideoExclusion: Exact plan-derived inventory.
    """
    return VideoExclusion(
        physical_video_id=video.physical_video_id,
        media=_media_digest(video),
        sample_ids=tuple(row.sample_id for row in video.contexts),
        reason=reason,
    )


def reconcile_exclusion_overlay(
    plan: RunPlan, overlay: ExclusionOverlay
) -> ReconciledOverlay:
    """Prove that an overlay removes complete, exact videos from its base plan.

    Args:
        plan (RunPlan): Fully authenticated base plan.
        overlay (ExclusionOverlay): Candidate exclusion overlay.

    Returns:
        ReconciledOverlay: Exact retained and removed coverage.

    Raises:
        ValueError: If plan identity, ordering, media hashes, or samples differ.
        RuntimeError: If the resulting context partition is inconsistent.
    """
    if overlay.base_plan_sha256 != plan.sha256():
        raise ValueError("exclusion overlay belongs to another base plan")
    planned: dict[str, PhysicalVideoGroup] = {
        video.physical_video_id: video
        for shard in plan.shards
        for video in shard.physical_videos
    }
    supplied: dict[str, VideoExclusion] = {
        item.physical_video_id: item for item in overlay.exclusions
    }
    if not set(supplied).issubset(planned):
        raise ValueError("exclusion overlay names a video outside the base plan")
    for video_id, exclusion in supplied.items():
        expected: VideoExclusion = expected_video_exclusion(
            planned[video_id], reason=exclusion.reason
        )
        if exclusion != expected:
            raise ValueError(
                "exclusion media hashes or sample IDs differ from the base plan"
            )
    plan_exclusion_order: tuple[str, ...] = tuple(
        video.physical_video_id
        for shard in plan.shards
        for video in shard.physical_videos
        if video.physical_video_id in supplied
    )
    if tuple(item.physical_video_id for item in overlay.exclusions) != (
        plan_exclusion_order
    ):
        raise ValueError("exclusions must follow base-plan video order")

    shard_coverages: list[ShardCoverage] = []
    retained_global: list[str] = []
    excluded_global: list[str] = []
    for shard in plan.shards:
        included_indices: list[int] = []
        included_videos: list[str] = []
        included_contexts: list[str] = []
        excluded_videos: list[str] = []
        excluded_contexts: list[str] = []
        for video_index, video in enumerate(shard.physical_videos):
            context_ids: list[str] = [row.sample_id for row in video.contexts]
            if video.physical_video_id in supplied:
                excluded_videos.append(video.physical_video_id)
                excluded_contexts.extend(context_ids)
            else:
                included_indices.append(video_index)
                included_videos.append(video.physical_video_id)
                included_contexts.extend(context_ids)
        if not included_videos:
            raise ValueError("an exclusion overlay cannot empty an entire shard")
        shard_coverages.append(
            ShardCoverage(
                shard_index=shard.shard_index,
                shard_id=shard.shard_id,
                included_video_indices=tuple(included_indices),
                included_video_ids=tuple(included_videos),
                included_context_ids=tuple(included_contexts),
                excluded_video_ids=tuple(excluded_videos),
                excluded_sample_ids=tuple(excluded_contexts),
            )
        )
        retained_global.extend(included_contexts)
        excluded_global.extend(excluded_contexts)
    retained_set: set[str] = set(retained_global)
    excluded_set: set[str] = set(excluded_global)
    if (
        retained_set & excluded_set
        or retained_set | excluded_set != set(plan.context_ids)
        or len(retained_global) + len(excluded_global) != plan.context_count
    ):
        raise RuntimeError("plan-minus-overlay context partition is inconsistent")
    return ReconciledOverlay(
        overlay=overlay,
        shards=tuple(shard_coverages),
        included_context_ids=tuple(retained_global),
        excluded_context_ids=tuple(excluded_global),
    )


def affected_shard_indices(coverage: ReconciledOverlay) -> tuple[int, ...]:
    """Return exactly the base-shard indices reduced by the overlay.

    Args:
        coverage (ReconciledOverlay): Validated global coverage.

    Returns:
        tuple[int, ...]: Affected indices in plan order.
    """
    return tuple(item.shard_index for item in coverage.shards if item.is_reduced)


__all__: list[str] = [
    "ReconciledOverlay",
    "ShardCoverage",
    "affected_shard_indices",
    "expected_video_exclusion",
    "reconcile_exclusion_overlay",
]
