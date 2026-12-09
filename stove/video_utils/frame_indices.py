# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Probe and decode exact display-frame indices with sequential PyAV.

M6.3 owns sampled source-frame indices through M7.2.1. The pinned torchvision
0.27 runtime no longer exposes its legacy video or timestamp readers, so this
module uses their former PyAV backend directly. The label probe counts decoded
display frames without converting pixels to RGB, while the cache path retains
only exact stored indices. M7.2's Decord packet indices can include VP9 invisible
frames; an explicitly expected count enables a narrow audited Decord fallback
that preserves those original pixels and their actual presentation timestamps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class FrameIndexClock:
    """Validated clock from one sequential display-frame pass.

    Attributes:
        source_frame_count (int): Number of decoded display frames.
        source_fps (float): Positive stream-average FPS reported by PyAV.
    """

    source_frame_count: int
    source_fps: float


@dataclass(frozen=True)
class DecodedFrameIndexVideo:
    """Validated metadata from one exact-index pixel decode.

    Attributes:
        source_frame_count (int): Full source-index count for the chosen decoder.
        source_fps (float): Positive decoder-average FPS.
        frame_height (int): Decoded source-frame height.
        frame_width (int): Decoded source-frame width.
        timestamps_seconds (tuple[float, ...] | None): Selected presentation
            timestamps for the opt-in actual PyAV clock or audited Decord
            fallback; ``None`` preserves the existing PyAV index/FPS clock.
        decoder_identity (str): Pixel/index/clock contract used for this decode.
    """

    source_frame_count: int
    source_fps: float
    frame_height: int
    frame_width: int
    timestamps_seconds: tuple[float, ...] | None = None
    decoder_identity: str = "pyav-sequential-frame-index-v1"


@dataclass(frozen=True)
class _SequentialResult:
    """Internal bounded result of one complete display-frame pass.

    Attributes:
        clock (FrameIndexClock): Validated source-frame clock.
        frame_height (int): Stable decoded source height.
        frame_width (int): Stable decoded source width.
        selected_frames (tuple[torch.Tensor, ...]): Covered requested CPU uint8 frames,
            each shaped ``(3, H, W)`` and ordered like the requested indices.
        codec_name (str): Codec used by the selected video stream.
        nonzero_packets (int): Number of nonempty selected-stream packets.
        discard_packets (int): Number of nonempty discard-only packets.
        corrupt_packets (int): Number of nonempty corrupt packets.
        timestamps_seconds (tuple[float, ...] | None): All actual display PTS normalized
            to the first decoded display frame, when explicitly requested.
    """

    clock: FrameIndexClock
    frame_height: int
    frame_width: int
    selected_frames: tuple[torch.Tensor, ...]
    codec_name: str = ""
    nonzero_packets: int = 0
    discard_packets: int = 0
    corrupt_packets: int = 0
    timestamps_seconds: tuple[float, ...] | None = None


def _validate_clock(source_frame_count: int, fps: float) -> FrameIndexClock:
    """Validate the count and average FPS defining a frame-index clock.

    Args:
        source_frame_count (int): Number of decoded display frames.
        fps (float): Stream-average frames per second.

    Returns:
        FrameIndexClock: Validated frame count and FPS.

    Raises:
        RuntimeError: The count or FPS cannot define a frame-index clock.
    """
    if type(source_frame_count) is not int or source_frame_count <= 0:
        raise RuntimeError("PyAV must decode at least one video frame")
    if isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0.0:
        raise RuntimeError("PyAV must report finite positive video FPS")
    return FrameIndexClock(source_frame_count=source_frame_count, source_fps=float(fps))


def _read_sequential(
    video_path: str | Path,
    selected_indices: tuple[int, ...],
    *,
    presentation_timestamps: bool = False,
) -> _SequentialResult:
    """Decode all display frames but materialize RGB only for selected indices.

    Args:
        video_path (str | Path): Authenticated local video file.
        selected_indices (tuple[int, ...]): Increasing indices to retain; empty
            requests a clock-only pass with no RGB conversion.
        presentation_timestamps (bool): Keyword-only opt-in actual PTS capture;
            defaults to False to preserve authenticated legacy index/FPS clocks.

    Returns:
        _SequentialResult: Source metadata and only the requested pixel frames.

    Raises:
        RuntimeError: PyAV cannot establish one stable video stream.
    """
    import av
    from av.video.stream import VideoStream

    selected_positions: dict[int, int] = {
        source_index: position for position, source_index in enumerate(selected_indices)
    }
    selected: list[torch.Tensor | None] = [None] * len(selected_indices)
    frame_height: int | None = None
    frame_width: int | None = None
    decoded_count: int = 0
    source_fps: float = 0.0
    codec_name: str = ""
    nonzero_packets: int = 0
    discard_packets: int = 0
    corrupt_packets: int = 0
    presentation_seconds: list[float] = []
    first_time: float | None = None
    last_time: float | None = None
    try:
        with av.open(str(video_path), mode="r") as container:
            streams: tuple[VideoStream, ...] = tuple(container.streams.video)
            if len(streams) != 1:
                raise RuntimeError("PyAV requires exactly one video stream")
            stream: VideoStream = streams[0]
            source_fps = float(stream.average_rate or 0.0)
            codec_name = stream.codec_context.name
            stream.thread_type = "AUTO"
            # Demux includes the terminal flush packet, just like decode(), and
            # exposes the flags needed to distinguish invisible VP9 frames
            # from truncated or corrupt source media.
            for packet in container.demux(stream):
                if int(packet.size) > 0:
                    nonzero_packets += 1
                    discard_packets += int(bool(packet.is_discard))
                    corrupt_packets += int(bool(packet.is_corrupt))
                for frame in packet.decode():
                    height: int = int(frame.height)
                    width: int = int(frame.width)
                    if height <= 0 or width <= 0:
                        raise RuntimeError("PyAV decoded invalid frame dimensions")
                    if frame_height is None:
                        frame_height, frame_width = height, width
                    elif (height, width) != (frame_height, frame_width):
                        raise RuntimeError("PyAV decoded changing frame dimensions")
                    selected_position: int | None = selected_positions.get(
                        decoded_count
                    )
                    if presentation_timestamps:
                        if frame.time is None:
                            raise RuntimeError("PyAV decoded a frame without PTS")
                        last_time = float(frame.time)
                        if first_time is None:
                            first_time = last_time
                        presentation_seconds.append(last_time)
                    if selected_position is not None:
                        rgb: torch.Tensor = torch.from_numpy(
                            frame.to_ndarray(format="rgb24")
                        )  # (H,W,3), CPU uint8
                        if (
                            rgb.dtype != torch.uint8
                            or rgb.device.type != "cpu"
                            or tuple(rgb.shape) != (height, width, 3)
                        ):
                            raise RuntimeError("PyAV decoded an invalid RGB frame")
                        selected[selected_position] = rgb.permute(
                            2, 0, 1
                        ).contiguous()  # (3,H,W)
                    decoded_count += 1
    except (RuntimeError, ValueError):
        raise
    except Exception as error:
        raise RuntimeError(f"sequential PyAV decode failed for {video_path}") from error
    timestamps: tuple[float, ...] | None = None
    if presentation_timestamps and first_time is not None and last_time is not None:
        if decoded_count > 1:
            span: float = last_time - first_time
            if span <= 0.0:
                raise RuntimeError("PyAV decoded no positive PTS span")
            source_fps = (decoded_count - 1) / span
        timestamps = tuple(time - first_time for time in presentation_seconds)
        if not all(math.isfinite(time) for time in timestamps) or any(
            current < previous for previous, current in zip(timestamps, timestamps[1:])
        ):
            raise RuntimeError("PyAV decoded invalid or decreasing PTS")
    clock: FrameIndexClock = _validate_clock(decoded_count, source_fps)
    if frame_height is None or frame_width is None:
        raise RuntimeError("PyAV decoded no video dimensions")
    return _SequentialResult(
        clock=clock,
        frame_height=frame_height,
        frame_width=frame_width,
        selected_frames=tuple(frame for frame in selected if frame is not None),
        codec_name=codec_name,
        nonzero_packets=nonzero_packets,
        discard_packets=discard_packets,
        corrupt_packets=corrupt_packets,
        timestamps_seconds=timestamps,
    )


def _decode_vp9_packet_indices(
    video_path: str | Path,
    indices: tuple[int, ...],
    expected_source_frame_count: int,
    result: _SequentialResult,
) -> tuple[torch.Tensor, DecodedFrameIndexVideo]:
    """Reproduce M7.2 Decord indices only for an audited invisible-VP9 gap.

    Args:
        video_path (str | Path): Authenticated local video file.
        indices (tuple[int, ...]): Original increasing Decord source indices.
        expected_source_frame_count (int): Authenticated M7.2 source count.
        result (_SequentialResult): Clean PyAV display-frame and packet audit.

    Returns:
        tuple[torch.Tensor, DecodedFrameIndexVideo]: Original Decord pixels
        shaped ``(F,3,H,W)`` and their selected presentation timestamps.

    Raises:
        RuntimeError: The mismatch lacks the exact invisible-frame explanation,
            or Decord pixels/timestamps differ from the authenticated geometry.
        decord.DECORDError: Both original and one-thread Decord decoding fail.
    """
    if (
        result.codec_name != "vp9"
        or result.clock.source_frame_count >= expected_source_frame_count
        or result.nonzero_packets != expected_source_frame_count
        or result.discard_packets
        or result.corrupt_packets
    ):
        raise RuntimeError("source-frame count mismatch is not audited invisible VP9")
    import numpy as np
    from decord import cpu, DECORDError, VideoReader

    from stove.video_utils.decode_decord import _batch_to_tchw

    reader: VideoReader = VideoReader(str(video_path), ctx=cpu(0))
    if len(reader) != expected_source_frame_count:
        raise RuntimeError("Decord source-frame count differs from the stored count")
    source_fps: float = float(reader.get_avg_fps())
    _validate_clock(expected_source_frame_count, source_fps)
    packet_times: np.ndarray = reader.get_frame_timestamp(  # (N,2), seconds
        list(range(expected_source_frame_count))
    )
    if packet_times.shape != (expected_source_frame_count, 2):
        raise RuntimeError("Decord packet timestamps have invalid geometry")
    starts: np.ndarray = packet_times[:, 0]  # (N,), packet presentation seconds
    if (
        not np.isfinite(packet_times).all()
        or (packet_times < 0.0).any()
        or (packet_times[:, 1] < starts).any()
        or (np.diff(starts) < 0.0).any()
        or int(np.unique(starts).size) != result.clock.source_frame_count
    ):
        raise RuntimeError("duplicate Decord timestamps do not explain the VP9 gap")
    # The original M7.2 reader uses default threading. Its one-thread retry is
    # reserved for Decord's known batch-seek failure, never generic corruption.
    try:
        frames: torch.Tensor = _batch_to_tchw(reader.get_batch(indices))  # (F,3,H,W)
    except DECORDError:
        reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        if len(reader) != expected_source_frame_count:
            raise RuntimeError("one-thread Decord source-frame count differs")
        frames = _batch_to_tchw(reader.get_batch(indices))  # (F,3,H,W)
    if (
        frames.dtype != torch.uint8
        or frames.device.type != "cpu"
        or tuple(frames.shape)
        != (len(indices), 3, result.frame_height, result.frame_width)
    ):
        raise RuntimeError("Decord selected RGB frames differ from source geometry")
    timestamps: tuple[float, ...] = tuple(float(starts[index]) for index in indices)
    return frames, DecodedFrameIndexVideo(
        source_frame_count=expected_source_frame_count,
        source_fps=source_fps,
        frame_height=result.frame_height,
        frame_width=result.frame_width,
        timestamps_seconds=timestamps,
        decoder_identity="decord-vp9-packet-index-pts-v1",
    )


def probe_frame_index_clock(video_path: str | Path) -> FrameIndexClock:
    """Count display frames and FPS without materializing RGB tensors.

    Args:
        video_path (str | Path): Authenticated local video file.

    Returns:
        FrameIndexClock: Source display-frame count and stream-average FPS.

    Raises:
        RuntimeError: PyAV cannot establish a valid frame-index clock.
    """
    return _read_sequential(video_path, ()).clock


def decode_frame_indices(
    video_path: str | Path,
    frame_indices: Sequence[int],
    *,
    expected_source_frame_count: int | None = None,
    presentation_timestamps: bool = False,
) -> tuple[torch.Tensor, DecodedFrameIndexVideo]:
    """Decode exact indices with PyAV or the audited original VP9 packet clock.

    Args:
        video_path (str | Path): Authenticated local video file.
        frame_indices (Sequence[int]): Strictly increasing source-frame indices.
        expected_source_frame_count (int | None): Optional keyword-only stored
            source count. A larger authenticated VP9 packet count may enable
            the original Decord index/PTS contract; absent keeps PyAV semantics.
        presentation_timestamps (bool): Keyword-only opt-in actual display PTS;
            defaults to False to preserve authenticated legacy index/FPS clocks.

    Returns:
        tuple[torch.Tensor, DecodedFrameIndexVideo]: Selected contiguous CPU
        uint8 frames shaped ``(F, 3, H, W)`` and full-source metadata.

    Raises:
        ValueError: Indices are empty, repeated, unordered, or out of range.
        RuntimeError: PyAV cannot reproduce the exact source-index contract.
        decord.DECORDError: Both audited Decord batch decoding attempts fail.
    """
    indices: tuple[int, ...] = tuple(frame_indices)
    if (
        not indices
        or any(type(index) is not int or index < 0 for index in indices)
        or tuple(sorted(set(indices))) != indices
    ):
        raise ValueError("frame indices must be nonempty, unique, and increasing")
    if expected_source_frame_count is not None and (
        type(expected_source_frame_count) is not int
        or expected_source_frame_count <= 0
        or indices[-1] >= expected_source_frame_count
    ):
        raise ValueError("frame indices exceed the expected source-frame count")
    result: _SequentialResult = (
        _read_sequential(video_path, indices, presentation_timestamps=True)
        if presentation_timestamps
        else _read_sequential(video_path, indices)
    )
    if (
        expected_source_frame_count is not None
        and result.clock.source_frame_count != expected_source_frame_count
    ):
        if presentation_timestamps:
            raise RuntimeError(
                f"PyAV display-frame count differs for {video_path}: "
                f"actual={result.clock.source_frame_count}, "
                f"expected={expected_source_frame_count}"
            )
        return _decode_vp9_packet_indices(
            video_path, indices, expected_source_frame_count, result
        )
    if indices[-1] >= result.clock.source_frame_count:
        raise ValueError("frame index exceeds PyAV source-frame count")
    if len(result.selected_frames) != len(indices):
        raise RuntimeError("PyAV did not decode every selected source index")
    frames: torch.Tensor = torch.stack(result.selected_frames, dim=0).contiguous()
    metadata: DecodedFrameIndexVideo = DecodedFrameIndexVideo(
        source_frame_count=result.clock.source_frame_count,
        source_fps=result.clock.source_fps,
        frame_height=result.frame_height,
        frame_width=result.frame_width,
        timestamps_seconds=(
            tuple(result.timestamps_seconds[index] for index in indices)
            if result.timestamps_seconds is not None
            else None
        ),
        decoder_identity=(
            "pyav-display-frame-index-pts-v1"
            if presentation_timestamps
            else "pyav-sequential-frame-index-v1"
        ),
    )
    return frames, metadata


__all__: list[str] = [
    "DecodedFrameIndexVideo",
    "FrameIndexClock",
    "decode_frame_indices",
    "probe_frame_index_clock",
]
