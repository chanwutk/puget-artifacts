# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Decord-based video decoder -- a FASTER, "similar" alternative to the torchvision ``decode``.

WHY THIS EXISTS
---------------
:mod:`stove.video_utils.decode` (torchvision) reproduces the Qwen3VL processor's file route
BYTE-FOR-BYTE, but to do so it full-decodes the ENTIRE clip into RAM and then indexes + resizes with
torchvision v2 BICUBIC -- slow and memory-heavy on long / high-resolution clips. This module trades
that exactness for speed: DECORD does BOTH heavy steps itself --

  * **frame selection** -- ``VideoReader.get_batch(indices)`` random-accesses the
    requested frames instead of sequentially decoding the whole clip (the codec
    may also decode intervening reference frames), and
  * **resize** -- ``VideoReader(width=, height=)`` resizes at DECODE time (ffmpeg swscale),

so only the ``num_frames`` sampled RGB frames are materialized, and resize is fused into decode.

WHAT IS SHARED vs DIFFERENT
---------------------------
Frame SELECTION (:func:`stove.video_utils.decode._sample_indices` -- the processor's
``linspace(0, total-1, N).round()``) and the returned :class:`VideoMetadata`
(:func:`stove.video_utils.decode._build_metadata`) are IMPORTED from ``decode`` and therefore
IDENTICAL to it for the same clip. Only the decoded PIXELS differ: decord's codec + swscale resize
are not bit-identical to torchvision/pyav + BICUBIC. So this is a **SIMILAR-not-identical** fast
path -- use it when decode throughput matters and small pixel differences are acceptable; use
:mod:`stove.video_utils.decode` when byte-identity to the processor's file route is required.

The output mirrors ``decode`` exactly: frames as a ``(num_frames, C, H, W)`` uint8 torch tensor +
a :class:`VideoMetadata` dict, so ``decode`` and ``decode_decord`` are interchangeable at a call
site (``resolution`` is ``(height, width)`` in both).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

# Shared, backend-independent pieces (identical frame selection + metadata as the torchvision path).
from stove.video_utils.decode import _build_metadata, _sample_indices, VideoMetadata
from stove.video_utils.frame_indices import _validate_clock, DecodedFrameIndexVideo


def _open_reader(video_path: str | Path, *, width: int = -1, height: int = -1) -> Any:
    """Open a decord ``VideoReader`` (CPU), optionally resizing at decode time.

    Args:
        video_path (str | Path): path to the video file.
        width (int): decode-time output width; ``-1`` = native (no resize). Keyword-only.
        height (int): decode-time output height; ``-1`` = native (no resize). Keyword-only.

    Returns:
        Any: a ``decord.VideoReader`` (typed ``Any`` -- decord ships no type stubs).
    """
    from decord import cpu, VideoReader  # local import: heavy + optional dependency

    return VideoReader(str(video_path), ctx=cpu(0), width=width, height=height)


def _batch_to_tchw(batch: Any) -> torch.Tensor:
    """Convert a decord ``get_batch`` result (N, H, W, C) uint8 -> a (N, C, H, W) uint8 torch tensor.

    Matches ``decode``'s channels-first layout so the two decoders are drop-in interchangeable.

    Args:
        batch (Any): a ``decord`` NDArray from ``VideoReader.get_batch`` / indexing.

    Returns:
        torch.Tensor: (num_frames, C, H, W) uint8, contiguous.
    """
    hwc: np.ndarray = batch.asnumpy()  # (N, H, W, C) uint8
    return torch.from_numpy(hwc).permute(0, 3, 1, 2).contiguous()  # (N, C, H, W) uint8


def _display_timestamps(reader: Any) -> np.ndarray:
    """Read unique packet PTS for checking whether the indexed clock is usable.

    Args:
        reader (Any): Native Decord VideoReader; Decord has no type stubs.

    Returns:
        np.ndarray: Normalized unique packet timestamps ``(N_unique_packet,)``.

    Raises:
        ValueError: The source contains no frames.
        RuntimeError: Packet timestamps are invalid or decreasing.
    """
    count: int = len(reader)
    if count <= 0:
        raise ValueError("Decord source contains no frames")
    # This is an index-metadata query, not RGB or a full frame decode.
    times: np.ndarray = np.asarray(  # (N_packet,2), packet start/end seconds.
        reader.get_frame_timestamp(list(range(count))), dtype=np.float64
    )
    starts: np.ndarray = times[:, 0] - times[0, 0]  # (N_packet,), decoded timeline.
    if not np.isfinite(starts).all() or (np.diff(starts) < 0.0).any():
        raise RuntimeError("Decord source has invalid or decreasing PTS")
    return np.unique(starts)  # (N_unique_packet,), not necessarily display frames.


def _index_clock(
    reader: Any, starts: np.ndarray, indices: Sequence[int], height: int, width: int
) -> DecodedFrameIndexVideo:
    """Bind native pixels to actual frame PTS, not unreliable container FPS.

    Args:
        reader (Any): Native Decord VideoReader; Decord has no type stubs.
        starts (np.ndarray): Normalized display timestamps ``(N_display,)``.
        indices (Sequence[int]): Requested increasing frame indices.
        height (int): Native decoded height.
        width (int): Native decoded width.

    Returns:
        DecodedFrameIndexVideo: Requested normalized PTS and measured source FPS.

    Raises:
        RuntimeError: The source has invalid or decreasing presentation timestamps.
    """
    count: int = len(starts)
    if count > 1 and starts[-1] <= 0.0:
        raise RuntimeError("Decord source has no positive PTS span")
    fps: float = (
        (count - 1) / float(starts[-1]) if count > 1 else float(reader.get_avg_fps())
    )
    _validate_clock(count, fps)
    return DecodedFrameIndexVideo(
        count,
        fps,
        height,
        width,
        tuple(float(starts[index]) for index in indices),
        "decord-frame-index-pts-v1",
    )


def probe_frame_index_clock(
    video_path: str | Path, *, num_threads: int = 4
) -> DecodedFrameIndexVideo:
    """Read the display clock, with a PyAV probe for invisible-packet codecs.

    H.264 uses indexed metadata plus frame 0 when PTS are unique. VP8/VP9 packet
    clocks can contain invisible frames even with distinct PTS; any repeated PTS
    can also belong to real display frames. Ambiguous clocks are therefore
    counted from displayed frames without RGB conversion instead of guessing.

    Args:
        video_path (str | Path): Authenticated local source video.
        num_threads (int): Keyword-only native decoder threads; defaults to four.

    Returns:
        DecodedFrameIndexVideo: Source count, measured FPS, native dimensions and
        every frame's PTS normalized to the first decoded frame.

    Raises:
        ValueError: The source contains no frames.
        RuntimeError: The source has invalid presentation timestamps.
        decord.DECORDError: Native Decord source indexing or decoding fails.
    """
    import av
    from decord import cpu, VideoReader

    with av.open(str(video_path), mode="r") as container:
        codec_name: str = container.streams.video[0].codec_context.name
    if codec_name not in {"vp8", "vp9"}:
        reader: Any = VideoReader(str(video_path), ctx=cpu(0), num_threads=num_threads)
        starts: np.ndarray = _display_timestamps(reader)  # (N_unique_packet,), seconds.
        if len(starts) == len(reader):
            frame: np.ndarray = reader[0].asnumpy()  # (H,W,3), native CPU uint8.
            return _index_clock(
                reader,
                starts,
                range(len(starts)),
                int(frame.shape[0]),
                int(frame.shape[1]),
            )
    from stove.video_utils.frame_indices import _read_sequential, _SequentialResult

    display: _SequentialResult = _read_sequential(
        video_path, (), presentation_timestamps=True
    )
    return DecodedFrameIndexVideo(
        display.clock.source_frame_count,
        display.clock.source_fps,
        display.frame_height,
        display.frame_width,
        display.timestamps_seconds,
        "pyav-display-frame-index-pts-v1",
    )


def decode_frame_indices(
    video_path: str | Path,
    frame_indices: Sequence[int],
    *,
    expected_source_frame_count: int,
    num_threads: int = 4,
) -> tuple[torch.Tensor, DecodedFrameIndexVideo]:
    """Decode only requested native-resolution frames with their actual PTS.

    Unlike the resize-at-decode API below, this retains native pixels for the
    existing Pillow fitting convention. Indexed decoding may need intervening
    codec-reference frames, but does not sequentially decode the whole video.
    Ambiguous packet counts or repeated PTS retain the existing sequential PyAV
    pixels: Decord packet-to-display seeking can shift RGB even after mapping
    unique timestamps. Actual display PTS is captured in that same pixel pass.

    Args:
        video_path (str | Path): Authenticated local source video.
        frame_indices (Sequence[int]): Nonempty, increasing unique frame indices.
        expected_source_frame_count (int): Keyword-only authenticated source count.
        num_threads (int): Keyword-only native decoder threads; defaults to four.

    Returns:
        tuple[torch.Tensor, DecodedFrameIndexVideo]: Native CPU uint8 pixels
        shaped ``(F,3,H,W)`` and exactly their normalized presentation timestamps.

    Raises:
        ValueError: Requested indices violate the authenticated source count.
        RuntimeError: Source frame count, pixels or PTS violate the input contract.
        decord.DECORDError: Native Decord source indexing or decoding fails.
    """
    from decord import cpu, DECORDError, VideoReader

    indices: tuple[int, ...] = tuple(frame_indices)
    if (
        not indices
        or any(type(index) is not int or index < 0 for index in indices)
        or tuple(sorted(set(indices))) != indices
        or expected_source_frame_count <= 0
        or indices[-1] >= expected_source_frame_count
    ):
        raise ValueError("frame indices violate the expected source-frame count")
    reader: Any = VideoReader(str(video_path), ctx=cpu(0), num_threads=num_threads)
    starts: np.ndarray = _display_timestamps(reader)  # (N_display,), seconds.
    frames: torch.Tensor  # (F,3,H,W), native RGB CPU uint8.
    if len(starts) != expected_source_frame_count or len(starts) != len(reader):
        from stove.video_utils.frame_indices import decode_frame_indices as pyav_decode

        # Correctness/cache-identity exception, not a generic decoder-error retry.
        # Distinct-PTS invisible VP8 packets also break unique packet counting.
        # Capture the real display clock during the already-required pixel pass.
        return pyav_decode(
            video_path,
            indices,
            expected_source_frame_count=expected_source_frame_count,
            presentation_timestamps=True,
        )
    else:
        try:
            frames = _batch_to_tchw(reader.get_batch(indices))
        except DECORDError:
            # Same known batch-seek retry as the legacy Decord path, not a pixel
            # backend fallback: VP9's threaded send_packet can fail with EAGAIN.
            reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
            if len(reader) != len(starts):
                raise RuntimeError("one-thread Decord source-frame count differs")
            frames = _batch_to_tchw(reader.get_batch(indices))
    if (
        frames.dtype != torch.uint8
        or frames.ndim != 4
        or frames.shape[:2]
        != (
            len(indices),
            3,
        )
    ):
        raise RuntimeError("Decord selected RGB frames differ from source geometry")
    return frames, _index_clock(
        reader, starts, indices, int(frames.shape[2]), int(frames.shape[3])
    )


def probe_native_hw(video_path: str | Path) -> tuple[int, int]:
    """Return the source (height, width) as DECORD decodes it (decodes frame 0).

    The decord counterpart of :func:`stove.video_utils.decode.probe_native_hw` (which uses
    torchvision). Decord and torchvision usually agree on the native dims; they can differ on decoded
    PIXELS, which is why this module is "similar-not-identical".

    Args:
        video_path (str | Path): path to the video file.

    Returns:
        tuple[int, int]: (native_height, native_width).

    Raises:
        ValueError: if the video decodes to zero frames.
    """
    vr: Any = _open_reader(video_path)
    if len(vr) <= 0:
        raise ValueError(f"video decoded to zero frames: {video_path}")
    frame0: np.ndarray = vr[0].asnumpy()  # (H, W, C) uint8
    return int(frame0.shape[0]), int(frame0.shape[1])


def decode_with_geometry(
    video_path: str | Path,
    num_frames: int,
    geometry: Callable[[int, int], tuple[int, int]],
) -> tuple[torch.Tensor, VideoMetadata]:
    """Decord analogue of :func:`stove.video_utils.decode.decode_with_geometry` (faster, "similar").

    Opens a native reader to get ``total`` frames + ``fps`` + the native ``(H, W)`` (the last decodes
    frame 0), samples ``num_frames`` indices with the SHARED :func:`_sample_indices`, computes
    ``geometry(native_h, native_w)``, and -- only when a resize is needed -- reopens the reader at the
    target ``(width, height)`` so decord resizes at DECODE time. Just the ``num_frames`` sampled
    frames are decoded (decord random-access), avoiding ``decode``'s full-clip decode.

    Args:
        video_path (str | Path): path to the video file.
        num_frames (int): number of frames to sample.
        geometry (Callable[[int, int], tuple[int, int]]): maps the decoded ``(native_h, native_w)``
            to the ``(target_h, target_w)`` each frame is resized to.

    Returns:
        tuple[torch.Tensor, VideoMetadata]: (frames (num_frames, C, target_h, target_w) uint8,
            metadata identical to ``decode`` for the same indices).

    Raises:
        ValueError: if the video decodes to zero frames.
    """
    vr: Any = _open_reader(video_path)  # native reader: probe + total + fps
    total: int = len(vr)
    if total <= 0:
        raise ValueError(f"video decoded to zero frames: {video_path}")
    fps: float = float(vr.get_avg_fps() or 0.0)
    frame0: np.ndarray = vr[0].asnumpy()  # (H, W, C) uint8 -- native dims
    native_h, native_w = int(frame0.shape[0]), int(frame0.shape[1])
    idx: np.ndarray = _sample_indices(total, num_frames)  # (num_frames,)
    target_h, target_w = geometry(native_h, native_w)
    # Resize INSIDE decord: reopen at the target size (decode-time swscale) unless already native.
    if (native_h, native_w) != (target_h, target_w):
        vr = _open_reader(video_path, width=target_w, height=target_h)
    frames: torch.Tensor = _batch_to_tchw(
        vr.get_batch(idx.tolist())
    )  # (num_frames, C, target_h, target_w) uint8
    return frames, _build_metadata(idx, total, fps)


def decode(
    video_path: str | Path,
    num_frames: int,
    resolution: tuple[int, int],
) -> tuple[torch.Tensor, VideoMetadata]:
    """Decord analogue of :func:`stove.video_utils.decode.decode` -- ``resolution`` GIVEN (no probe).

    Opens the reader DIRECTLY at ``resolution`` (decord decode-time swscale resize), samples with the
    shared :func:`_sample_indices`, and decodes only those frames. Faster than
    :func:`decode_with_geometry` (no native probe, a single reader). ``resolution`` is
    ``(height, width)``, matching :func:`stove.video_utils.decode.decode`.

    Args:
        video_path (str | Path): path to the video file.
        num_frames (int): number of frames to sample.
        resolution (tuple[int, int]): (target_height, target_width) to resize each frame to.

    Returns:
        tuple[torch.Tensor, VideoMetadata]: (frames (num_frames, C, target_h, target_w) uint8,
            metadata identical to ``decode`` for the same indices).

    Raises:
        ValueError: if the video decodes to zero frames.
    """
    target_h, target_w = resolution
    # Opening with width/height does NOT change len()/fps (frame count is codec-level), so we can
    # sample against total without a separate native reader.
    vr: Any = _open_reader(video_path, width=target_w, height=target_h)
    total: int = len(vr)
    if total <= 0:
        raise ValueError(f"video decoded to zero frames: {video_path}")
    fps: float = float(vr.get_avg_fps() or 0.0)
    idx: np.ndarray = _sample_indices(total, num_frames)  # (num_frames,)
    frames: torch.Tensor = _batch_to_tchw(
        vr.get_batch(idx.tolist())
    )  # (num_frames, C, target_h, target_w) uint8
    return frames, _build_metadata(idx, total, fps)
