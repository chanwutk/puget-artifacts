# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Decoder clocks and outward temporal-range projection."""

from __future__ import annotations

import bisect
from dataclasses import dataclass

# Legacy clock used by already published score parts.
PROJECTION_VERSION: str = "m633-source-index-over-decoder-average-fps-v1"
# Audited VP9 packet-indexed frames use physical PTS without changing sampling.
PTS_PROJECTION_VERSION: str = "m633-vp9-packet-pts-outward-bracket-v1"

# Keep a microsecond epsilon beyond the one-frame container-duration tolerance.
DURATION_ROUNDING_TOLERANCE_SECONDS: float = 5e-6


def timestamps_fit_duration(
    timestamps_seconds: tuple[float, ...], duration_seconds: float, source_fps: float
) -> bool:
    """Return whether every timestamp fits the container duration by one frame.

    Args:
        timestamps_seconds (tuple[float, ...]): Derived decoder-clock seconds.
        duration_seconds (float): Positive authenticated source duration.
        source_fps (float): Positive decoder-average frame rate.

    Returns:
        bool: True when no timestamp exceeds duration by more than one frame.
    """
    return all(
        timestamp
        <= duration_seconds + 1.0 / source_fps + DURATION_ROUNDING_TOLERANCE_SECONDS
        for timestamp in timestamps_seconds
    )


@dataclass(frozen=True)
class TemporalRange:
    """One authoritative half-open temporal range.

    Attributes:
        start_seconds (float): Inclusive range start in seconds.
        end_seconds (float): Exclusive range end in seconds.
        range_id (str): Stable upstream range identity.
    """

    start_seconds: float
    end_seconds: float
    range_id: str


@dataclass(frozen=True)
class FrameClock:
    """Authenticated sampled-frame clock derived from decoder observations.

    Attributes:
        media_sha256 (str): SHA-256 of the physical media bytes.
        decoder_identity (str): Exact decoder contract identity.
        library_identity (str): Decoder-library name and version identity.
        source_frame_count (int): Decoder-reported source frame count.
        source_fps (float): Positive decoder-average frames per second.
        sampled_source_frame_indices (tuple[int, ...]): Strictly increasing indices.
        timestamps_seconds (tuple[float, ...]): Authenticated index/FPS or physical
            PTS clock, as identified by ``projection_version``.
        projection_version (str): Frozen projection rule version.
    """

    media_sha256: str
    decoder_identity: str
    library_identity: str
    source_frame_count: int
    source_fps: float
    sampled_source_frame_indices: tuple[int, ...]
    timestamps_seconds: tuple[float, ...]
    projection_version: str = PROJECTION_VERSION

    @classmethod
    def from_probe(
        cls,
        *,
        media_sha256: str,
        decoder_identity: str,
        library_identity: str,
        source_frame_count: int,
        source_fps: float,
        sampled_source_frame_indices: tuple[int, ...],
    ) -> FrameClock:
        """Construct a clock using only sampled source indices and decoder FPS.

        Args:
            media_sha256 (str): SHA-256 of the media bytes.
            decoder_identity (str): Frozen decoder contract identity.
            library_identity (str): Frozen library identity.
            source_frame_count (int): Decoder-reported source frame count.
            source_fps (float): Decoder-average FPS.
            sampled_source_frame_indices (tuple[int, ...]): Sampled source indices.

        Returns:
            FrameClock: Derived clock.
        """
        timestamps: tuple[float, ...] = tuple(
            index / source_fps for index in sampled_source_frame_indices
        )
        return cls(
            media_sha256=media_sha256,
            decoder_identity=decoder_identity,
            library_identity=library_identity,
            source_frame_count=source_frame_count,
            source_fps=source_fps,
            sampled_source_frame_indices=sampled_source_frame_indices,
            timestamps_seconds=timestamps,
        )


def outward_frame_mask(
    clock: FrameClock,
    ranges: tuple[TemporalRange, ...],
) -> tuple[bool, ...]:
    """Project ranges to an inclusive outward-bracketed sampled-frame mask.

    Each range starts at the last clock tick no later than its start and ends
    at the first clock tick no earlier than its end. Both endpoints clamp to
    the sampled-clock extent, and multiple ranges are unioned.

    Args:
        clock (FrameClock): Authenticated sampled-frame clock.
        ranges (tuple[TemporalRange, ...]): Authoritative half-open ranges.

    Returns:
        tuple[bool, ...]: One binary target per sampled frame.
    """
    times: tuple[float, ...] = clock.timestamps_seconds
    marked: list[bool] = [False] * len(times)
    for temporal_range in ranges:
        left: int = max(0, bisect.bisect_right(times, temporal_range.start_seconds) - 1)
        right: int = min(
            len(times) - 1,
            bisect.bisect_left(times, temporal_range.end_seconds),
        )
        if right < left:
            right = left
        # Equal-PTS frames must receive the same target at either boundary.
        left = bisect.bisect_left(times, times[left])
        right = bisect.bisect_right(times, times[right]) - 1
        for index in range(left, right + 1):
            marked[index] = True
    return tuple(marked)


def frames_to_cubes(frame_mask: tuple[bool, ...]) -> tuple[bool, ...]:
    """OR each consecutive two-frame pair into one temporal cube target.

    Args:
        frame_mask (tuple[bool, ...]): Even-length sampled-frame mask.

    Returns:
        tuple[bool, ...]: One target per existing two-frame cube.
    """
    return tuple(
        frame_mask[index] or frame_mask[index + 1]
        for index in range(0, len(frame_mask), 2)
    )
