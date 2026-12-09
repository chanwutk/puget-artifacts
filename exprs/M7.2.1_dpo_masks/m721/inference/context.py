# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Stage, decode, and assemble one video's M7.2.1 contexts."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import tarfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, cast, IO

import numpy as np
import torch
from m721.contract import sha256_file
from m721.inference.geometry import bind_decoded_source, fit_geometry, GeometryPlan
from m721.inference.prompt import prepare_prompt, PreparedPrompt, PreparedVideo
from m721.plan.roster import ContextRow, MediaLocator, PlannedGeometry
from PIL import Image

# The worker configures this named logger before decoding starts.
LOG: logging.Logger = logging.getLogger("m721.run_shard")


@dataclass(frozen=True)
class DecodedVideo:
    """One sampled frame set reused by every question for a video.

    Attributes:
        frames (tuple[Image.Image, ...]): Resized RGB frames.
        frames_uint8 (torch.Tensor): CPU uint8 frames shaped ``(F,H,W,3)``.
        geometry (GeometryPlan): Exact decoded-source geometry and indices.
        decode_seconds (float): Probe, decode, and resize wall time.
    """

    frames: tuple[Image.Image, ...]
    frames_uint8: torch.Tensor  # (F,H,W,3) CPU uint8
    geometry: GeometryPlan
    decode_seconds: float


@dataclass(frozen=True)
class PreparedContext:
    """One roster row paired with its question-specific model inputs.

    Attributes:
        row (ContextRow): Immutable M7.2.0 source row.
        prompt (PreparedPrompt): Aligned Qwen and M4.1 inputs.
    """

    row: ContextRow
    prompt: PreparedPrompt


@dataclass(frozen=True)
class _DecodeSetup:
    """One successfully probed source and its selected-frame backend.

    Attributes:
        reader (Any | None): Open Decord reader, or ``None`` when PyAV must
            perform the selected-frame decode.
        source_frame_count (int): Decoder-reported display-frame count.
        source_fps (float): Decoder-reported average frame rate.
        first (np.ndarray): First decoded RGB candidate frame.
    """

    reader: Any | None
    source_frame_count: int
    source_fps: float
    first: np.ndarray  # (H_src,W_src,3)


@dataclass(frozen=True)
class _PyAVFrameAudit:
    """Counts proving that PyAV reached a complete display-frame sequence.

    Attributes:
        declared_frames (int): Container/stream frame declaration.
        decoded_frames (int): Display frames emitted through clean EOF.
        nonzero_packets (int): Nonempty packets for the selected video stream.
        discard_packets (int): Nonempty packets explicitly marked discard-only.
        corrupt_packets (int): Nonempty packets explicitly marked corrupt.
    """

    declared_frames: int
    decoded_frames: int
    nonzero_packets: int
    discard_packets: int
    corrupt_packets: int


def _pyav_display_frame_count(audit: _PyAVFrameAudit) -> int:
    """Return the authenticated display-frame count from a clean PyAV pass.

    Most sources emit exactly their declared frame count. Some valid AV1 MP4s
    instead declare terminal discard-only packets as frames. Accept that narrow
    case only when every declared unit is a nonempty packet, no packet is
    corrupt, and the discard flags exactly explain the display-frame gap. This
    keeps genuinely truncated sources with large unexplained gaps fail-closed.

    Args:
        audit (_PyAVFrameAudit): Full-stream packet and display-frame counts.

    Returns:
        int: Positive decoded display-frame count.

    Raises:
        RuntimeError: If corruption or an unexplained count mismatch exists.
    """
    if audit.declared_frames <= 0 or audit.decoded_frames <= 0:
        raise RuntimeError("PyAV requires positive declared and decoded frame counts")
    if audit.corrupt_packets:
        raise RuntimeError("PyAV encountered a corrupt video packet")
    if audit.decoded_frames == audit.declared_frames:
        return audit.decoded_frames
    discard_explains_gap: bool = (
        audit.discard_packets > 0
        and audit.declared_frames == audit.nonzero_packets
        and audit.decoded_frames == audit.declared_frames - audit.discard_packets
    )
    if not discard_explains_gap:
        raise RuntimeError(
            "PyAV decoded frame count differs from declared source metadata"
        )
    return audit.decoded_frames


def stage_media(
    locators: Mapping[str, MediaLocator],
    staging_root: Path,
) -> dict[str, Path]:
    """Authenticate files and stream each requested tar archive once.

    Args:
        locators (Mapping[str, MediaLocator]): Exact media IDs to locators.
        staging_root (Path): Caller-owned node-local directory.

    Returns:
        dict[str, Path]: Exact media IDs mapped to regular local files.

    Raises:
        ValueError: If metadata, paths, or bytes differ from the plan.
        FileNotFoundError: If a requested tar member is absent.
    """
    if not locators:
        raise ValueError("at least one media locator is required")
    if staging_root.is_symlink():
        raise ValueError("staging_root cannot be a symlink")
    staging_root.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}
    archives: dict[Path, list[tuple[str, MediaLocator]]] = {}
    video_id: str
    locator: MediaLocator
    for video_id, locator in locators.items():
        if not video_id:
            raise ValueError("exact media IDs must be nonempty")
        if locator.kind == "file":
            path: Path = _required_path(locator.file_path, "file_path")
            expected_size: int = _required_int(
                locator.file_size_bytes, "file_size_bytes"
            )
            expected_sha256: str = _required_text(locator.file_sha256, "file_sha256")
            _validate_file(path, expected_size, expected_sha256)
            result[video_id] = path
        elif locator.kind == "tar_member":
            archive: Path = _required_path(locator.archive_path, "archive_path")
            archives.setdefault(archive, []).append((video_id, locator))
        else:
            raise ValueError(f"unsupported media locator kind: {locator.kind!r}")
    archive_path: Path
    requests: list[tuple[str, MediaLocator]]
    for archive_path, requests in archives.items():
        result.update(_stage_archive(archive_path, requests, staging_root))
    if set(result) != set(locators):
        raise RuntimeError("staged media differs from requested exact assets")
    return result


def _stage_archive(
    archive_path: Path,
    requests: Sequence[tuple[str, MediaLocator]],
    staging_root: Path,
) -> dict[str, Path]:
    """Stream one compressed archive and stage its requested members.

    Args:
        archive_path (Path): Common archive path.
        requests (Sequence[tuple[str, MediaLocator]]): Video IDs and locators.
        staging_root (Path): Node-local destination root.

    Returns:
        dict[str, Path]: Staged member paths keyed by video ID.

    Raises:
        ValueError: If archive metadata or extracted bytes differ.
        FileNotFoundError: If a requested member is absent.
    """
    first: MediaLocator = requests[0][1]
    archive_size: int = _required_int(first.archive_size_bytes, "archive_size_bytes")
    archive_index: Path = _required_path(first.archive_index_path, "archive_index_path")
    archive_index_sha256: str = _required_text(
        first.archive_index_sha256,
        "archive_index_sha256",
    )
    _validate_file(archive_path, archive_size, None)
    if sha256_file(archive_index) != archive_index_sha256:
        raise ValueError("archive index digest differs from the plan")
    by_member: dict[str, tuple[str, MediaLocator]] = {}
    for video_id, locator in requests:
        member_path: str = _safe_member(locator.member_path)
        if member_path in by_member:
            raise ValueError("one archive member maps to multiple physical videos")
        if _required_path(locator.archive_path, "archive_path") != archive_path:
            raise ValueError("archive group contains inconsistent paths")
        by_member[member_path] = (video_id, locator)
    staged: dict[str, Path] = {}
    archive_tag: str = hashlib.sha256(str(archive_path).encode("utf-8")).hexdigest()[
        :16
    ]
    with tarfile.open(archive_path, mode="r|gz") as archive:
        member: tarfile.TarInfo
        for member in archive:
            request: tuple[str, MediaLocator] | None = by_member.get(member.name)
            if request is None:
                continue
            video_id, locator = request
            expected_size: int = _required_int(
                locator.member_size_bytes, "member_size_bytes"
            )
            if not member.isfile() or member.size != expected_size:
                raise ValueError("tar member type or size differs from the plan")
            source: IO[bytes] | None = archive.extractfile(member)
            if source is None:
                raise ValueError("requested tar member cannot be opened")
            suffix: str = PurePosixPath(member.name).suffix or ".video"
            video_tag: str = hashlib.sha256(video_id.encode("utf-8")).hexdigest()[:24]
            destination: Path = staging_root / archive_tag / f"{video_tag}{suffix}"
            with source:
                _copy_atomic(
                    source,
                    destination,
                    expected_size=expected_size,
                    expected_sha256=_required_text(
                        locator.member_sha256, "member_sha256"
                    ),
                )
            staged[video_id] = destination
            if len(staged) == len(by_member):
                break
    missing: list[str] = sorted(
        video_id for video_id, _locator in by_member.values() if video_id not in staged
    )
    if missing:
        raise FileNotFoundError(f"archive lacks planned videos: {missing[:3]}")
    return staged


def _copy_atomic(
    source: IO[bytes],
    destination: Path,
    *,
    expected_size: int,
    expected_sha256: str,
) -> None:
    """Copy and hash one archive member into an atomic local file.

    Args:
        source (IO[bytes]): Open tar-member stream.
        destination (Path): Final local path.
        expected_size (int): Exact uncompressed size.
        expected_sha256 (str): Exact uncompressed digest.

    Returns:
        None.

    Raises:
        ValueError: If existing or copied bytes differ.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        _validate_file(destination, expected_size, expected_sha256)
        return
    temporary: Path = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    digest: hashlib._Hash = hashlib.sha256()
    size: int = 0
    try:
        with temporary.open("xb") as output:
            chunk: bytes = source.read(1024 * 1024)
            while chunk:
                output.write(chunk)
                digest.update(chunk)
                size += len(chunk)
                chunk = source.read(1024 * 1024)
            output.flush()
            os.fsync(output.fileno())
        if size != expected_size or digest.hexdigest() != expected_sha256:
            raise ValueError("staged tar member differs from the plan")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def decode_video(
    path: Path,
    *,
    planned: PlannedGeometry,
    duration_seconds: float,
    native_height: int,
    native_width: int,
) -> DecodedVideo:
    """Decode the exact uniform frame sample for one planned video.

    Args:
        path (Path): Authenticated regular media file.
        planned (PlannedGeometry): Metadata-derived plan frozen before launch.
        duration_seconds (float): Inventory duration.
        native_height (int): Inventory source height.
        native_width (int): Inventory source width.

    Returns:
        DecodedVideo: Reusable RGB frames, uint8 tensor, and exact geometry.

    Raises:
        RuntimeError: If decoded metadata or planned geometry differs.
    """
    started: float = time.perf_counter()
    setup: _DecodeSetup = _open_decode_setup(path)
    source_frame_count: int = setup.source_frame_count
    source_fps: float = setup.source_fps
    if source_frame_count < 2 or source_fps <= 0.0:
        raise RuntimeError("video cannot form one valid temporal pair")
    first: np.ndarray = setup.first  # (H_src,W_src,3)
    if first.ndim != 3 or int(first.shape[2]) != 3:
        raise RuntimeError("video did not decode as RGB")
    if (int(first.shape[0]), int(first.shape[1])) != (native_height, native_width):
        raise RuntimeError("decoded dimensions differ from the roster")
    # Container duration and frame_count / average_fps can legitimately differ
    # for variable-frame-rate media.  The plan already authenticates the exact
    # archive member, and the decoded dimensions/indices below bind what Qwen
    # actually saw, so a second approximate duration gate is counterproductive.
    metadata_plan: GeometryPlan = fit_geometry(
        duration_seconds,
        native_height,
        native_width,
    )
    expected: tuple[int, int, int, int, int, int] = (
        metadata_plan.frame_count,
        metadata_plan.frame_height,
        metadata_plan.frame_width,
        metadata_plan.fine_tokens,
        metadata_plan.coarse_tokens,
        metadata_plan.total_tokens,
    )
    frozen: tuple[int, int, int, int, int, int] = (
        planned.frame_count,
        planned.height,
        planned.width,
        planned.fine_tokens,
        planned.coarse_tokens,
        planned.dense_m2_tokens,
    )
    if expected != frozen:
        raise RuntimeError("runtime geometry differs from the frozen shard plan")
    geometry: GeometryPlan = bind_decoded_source(
        metadata_plan,
        source_frame_count=source_frame_count,
        source_fps=source_fps,
    )
    indices: np.ndarray = np.asarray(geometry.frame_indices, dtype=np.int64)  # (F,)
    arrays: np.ndarray  # (F,H_src,W_src,3)
    if setup.reader is None:
        arrays = _decode_selected_arrays_pyav(
            path,
            indices,
            source_frame_count=source_frame_count,
        )
    else:
        arrays = _decode_selected_arrays(
            path,
            setup.reader,
            indices,
            source_frame_count=source_frame_count,
        )
    frames: list[Image.Image] = []
    frame_array: np.ndarray
    for frame_array in arrays:
        if frame_array.shape != (native_height, native_width, 3):
            raise RuntimeError("a decoded frame differs from the roster geometry")
        frame: Image.Image = Image.fromarray(frame_array, mode="RGB")
        if frame.size != (geometry.frame_width, geometry.frame_height):
            frame = frame.resize(
                (geometry.frame_width, geometry.frame_height),
                Image.Resampling.BICUBIC,
            )
        frames.append(frame)
    stacked: np.ndarray = np.stack(  # (F,H_fit,W_fit,3)
        [np.asarray(frame, dtype=np.uint8) for frame in frames],
        axis=0,
    )
    frames_uint8: torch.Tensor = torch.from_numpy(stacked.copy()).contiguous()
    return DecodedVideo(
        frames=tuple(frames),
        frames_uint8=frames_uint8,
        geometry=geometry,
        decode_seconds=time.perf_counter() - started,
    )


def _probe_decord_setup(path: Path, *, num_threads: int | None) -> _DecodeSetup:
    """Open Decord and obtain the metadata needed to freeze source indices.

    Args:
        path (Path): Authenticated source media.
        num_threads (int | None): Explicit decoder thread count, or ``None``
            for Decord's default.

    Returns:
        _DecodeSetup: Reader, source metadata, and first decoded frame.

    Raises:
        decord.DECORDError: If Decord cannot open or probe the source.
    """
    from decord import cpu as decord_cpu, VideoReader

    reader: Any
    if num_threads is None:
        reader = VideoReader(str(path), ctx=decord_cpu(0))
    else:
        reader = VideoReader(str(path), ctx=decord_cpu(0), num_threads=num_threads)
    source_frame_count: int = len(reader)
    source_fps: float = float(reader.get_avg_fps())
    first: np.ndarray = reader[0].asnumpy()  # (H_src,W_src,3)
    return _DecodeSetup(reader, source_frame_count, source_fps, first)


def _probe_pyav_setup(path: Path) -> _DecodeSetup:
    """Probe one Decord-incompatible source with declared PyAV metadata.

    PyAV may provide codec support (notably AV1) absent from the installed
    Decord build. This pass reaches clean EOF and counts both packets and
    display frames. A declared/display mismatch is accepted only when explicit
    discard-only packets explain it exactly.

    Args:
        path (Path): Authenticated source media.

    Returns:
        _DecodeSetup: Declared source metadata and first RGB frame.

    Raises:
        RuntimeError: If stream cardinality, declarations, or RGB probing fail.
    """
    import av
    from av.video.stream import VideoStream

    try:
        with av.open(str(path), mode="r") as container:
            streams: tuple[VideoStream, ...] = tuple(container.streams.video)
            if len(streams) != 1:
                raise RuntimeError("PyAV requires exactly one video stream")
            stream: VideoStream = streams[0]
            source_frame_count: int = int(stream.frames)
            raw_rate: object = stream.average_rate
            if source_frame_count <= 0 or raw_rate is None:
                raise RuntimeError("PyAV requires positive declared frame metadata")
            source_fps: float = float(raw_rate)
            if not math.isfinite(source_fps) or source_fps <= 0.0:
                raise RuntimeError("PyAV declared an invalid average frame rate")
            if int(stream.height) <= 0 or int(stream.width) <= 0:
                raise RuntimeError("PyAV declared invalid video dimensions")
            expected_shape: tuple[int, int, int] = (
                int(stream.height),
                int(stream.width),
                3,
            )
            first: np.ndarray | None = None  # (H_src,W_src,3)
            decoded_frames: int = 0
            nonzero_packets: int = 0
            discard_packets: int = 0
            corrupt_packets: int = 0
            packet: av.Packet
            for packet in container.demux(stream):
                if int(packet.size) > 0:
                    nonzero_packets += 1
                    discard_packets += int(bool(packet.is_discard))
                    corrupt_packets += int(bool(packet.is_corrupt))
                frame: av.VideoFrame
                for frame in packet.decode():
                    if (int(frame.height), int(frame.width), 3) != expected_shape:
                        raise RuntimeError("PyAV decoded frame dimensions changed")
                    if first is None:
                        first = frame.to_ndarray(format="rgb24")
                        if first.shape != expected_shape or first.dtype != np.uint8:
                            raise RuntimeError(
                                "PyAV first RGB frame differs from declarations"
                            )
                    decoded_frames += 1
            declared_frame_count: int = source_frame_count
            source_frame_count = _pyav_display_frame_count(
                _PyAVFrameAudit(
                    declared_frames=declared_frame_count,
                    decoded_frames=decoded_frames,
                    nonzero_packets=nonzero_packets,
                    discard_packets=discard_packets,
                    corrupt_packets=corrupt_packets,
                )
            )
            if source_frame_count != declared_frame_count:
                LOG.warning(
                    "PyAV omitted %d explicitly discard-only packet(s) from "
                    "the display-frame count for %s",
                    discard_packets,
                    path,
                )
            if first is None:
                raise RuntimeError("PyAV decoded no first video frame")
    except Exception as error:
        if isinstance(error, RuntimeError) and str(error).startswith("PyAV "):
            raise
        raise RuntimeError(f"PyAV setup fallback failed for {path}") from error
    return _DecodeSetup(None, source_frame_count, source_fps, first)


def _open_decode_setup(path: Path) -> _DecodeSetup:
    """Try Decord twice, then use strict declared PyAV metadata.

    Args:
        path (Path): Authenticated source media.

    Returns:
        _DecodeSetup: Successful Decord or PyAV source setup.

    Raises:
        RuntimeError: If neither decoder can establish exact source metadata.
    """
    from decord import DECORDError

    try:
        return _probe_decord_setup(path, num_threads=None)
    except DECORDError as primary_error:
        primary_message: str = str(primary_error)
        LOG.warning(
            "Decord setup failed for %s (%s); retrying with one thread",
            path,
            primary_error,
        )
    try:
        return _probe_decord_setup(path, num_threads=1)
    except DECORDError as serial_error:
        serial_message: str = str(serial_error)
        LOG.warning(
            "one-thread Decord setup failed for %s (%s); retrying with PyAV",
            path,
            serial_error,
        )
    try:
        return _probe_pyav_setup(path)
    except RuntimeError as pyav_error:
        raise RuntimeError(
            f"Decord and PyAV setup failed for {path}; "
            f"default Decord error: {primary_message}; "
            f"one-thread Decord error: {serial_message}; "
            f"PyAV error: {pyav_error}"
        ) from pyav_error


def _decode_selected_arrays(
    path: Path,
    reader: Any,
    indices: np.ndarray,
    *,
    source_frame_count: int,
) -> np.ndarray:
    """Decode selected frames with bounded fallbacks for broken batch seeking.

    Decord's multithreaded ``get_batch`` occasionally fails on otherwise
    decodable H.264 streams with ``avcodec_send_packet(...)=EAGAIN``. Retry the
    same integer indices through a fresh one-thread Decord reader first. PyAV
    is the final fallback and is accepted only if it emits exactly the same
    total frame count, preventing index drift after dropped frames.

    Args:
        path (Path): Authenticated source media.
        reader (Any): Primary Decord reader with validated metadata.
        indices (np.ndarray): Increasing selected source indices shaped ``(F,)``.
        source_frame_count (int): Primary Decord frame count.

    Returns:
        np.ndarray: RGB uint8 frames shaped ``(F,H_src,W_src,3)``.

    Raises:
        RuntimeError: If both Decord paths fail and PyAV cannot preserve indices.
    """
    from decord import cpu as decord_cpu, DECORDError, VideoReader

    try:
        return reader.get_batch(indices).asnumpy()
    except DECORDError as batch_error:
        LOG.warning(
            "Decord batch decode failed for %s (%s); retrying with one thread",
            path,
            batch_error,
        )
    try:
        serial_reader: Any = VideoReader(str(path), ctx=decord_cpu(0), num_threads=1)
        if len(serial_reader) != source_frame_count:
            raise RuntimeError("serial Decord frame count differs from primary reader")
        return serial_reader.get_batch(indices).asnumpy()
    except (DECORDError, RuntimeError) as serial_error:
        LOG.warning(
            "one-thread Decord decode failed for %s (%s); retrying with PyAV",
            path,
            serial_error,
        )
    return _decode_selected_arrays_pyav(
        path,
        indices,
        source_frame_count=source_frame_count,
    )


def _decode_selected_arrays_pyav(
    path: Path,
    indices: np.ndarray,
    *,
    source_frame_count: int,
) -> np.ndarray:
    """Decode selected display-order indices with a frame-count-checked PyAV pass.

    Args:
        path (Path): Authenticated source media.
        indices (np.ndarray): Increasing selected source indices shaped ``(F,)``.
        source_frame_count (int): Exact declared or primary-decoder count.

    Returns:
        np.ndarray: RGB uint8 frames shaped ``(F,H_src,W_src,3)``.

    Raises:
        RuntimeError: If PyAV drops/reorders coverage or misses an index.
    """
    import av
    from av.video.stream import VideoStream

    selected_indices: tuple[int, ...] = tuple(int(index) for index in indices)
    if (
        not selected_indices
        or tuple(sorted(set(selected_indices))) != selected_indices
        or selected_indices[-1] >= source_frame_count
    ):
        raise RuntimeError("selected frame indices are invalid")
    wanted: dict[int, int] = {
        source_index: position for position, source_index in enumerate(selected_indices)
    }
    selected: list[np.ndarray | None] = [None] * len(selected_indices)
    decoded_count: int = 0
    try:
        with av.open(str(path), mode="r") as container:
            streams: tuple[VideoStream, ...] = tuple(container.streams.video)
            if len(streams) != 1:
                raise RuntimeError("PyAV requires exactly one video stream")
            stream: VideoStream = streams[0]
            declared_frame_count: int = int(stream.frames)
            if declared_frame_count <= 0:
                raise RuntimeError("PyAV requires a positive declared frame count")
            declared_shape: tuple[int, int, int] = (
                int(stream.height),
                int(stream.width),
                3,
            )
            if declared_shape[0] <= 0 or declared_shape[1] <= 0:
                raise RuntimeError("PyAV declared invalid video dimensions")
            stream.thread_type = "AUTO"
            nonzero_packets: int = 0
            discard_packets: int = 0
            corrupt_packets: int = 0
            packet: av.Packet
            for packet in container.demux(stream):
                if int(packet.size) > 0:
                    nonzero_packets += 1
                    discard_packets += int(bool(packet.is_discard))
                    corrupt_packets += int(bool(packet.is_corrupt))
                frame: av.VideoFrame
                for frame in packet.decode():
                    if (int(frame.height), int(frame.width), 3) != declared_shape:
                        raise RuntimeError("PyAV decoded frame dimensions changed")
                    position: int | None = wanted.get(decoded_count)
                    if position is not None:
                        rgb: np.ndarray = frame.to_ndarray(  # (H_src,W_src,3)
                            format="rgb24"
                        )
                        if rgb.shape != declared_shape or rgb.dtype != np.uint8:
                            raise RuntimeError("PyAV decoded an invalid RGB frame")
                        selected[position] = rgb
                    decoded_count += 1
            accepted_frame_count: int = _pyav_display_frame_count(
                _PyAVFrameAudit(
                    declared_frames=declared_frame_count,
                    decoded_frames=decoded_count,
                    nonzero_packets=nonzero_packets,
                    discard_packets=discard_packets,
                    corrupt_packets=corrupt_packets,
                )
            )
    except Exception as error:
        if isinstance(error, RuntimeError) and str(error).startswith("PyAV "):
            raise
        raise RuntimeError(f"PyAV fallback failed for {path}") from error
    if accepted_frame_count != source_frame_count:
        raise RuntimeError("PyAV display frame count differs from the probed source")
    if any(frame is None for frame in selected):
        raise RuntimeError("PyAV did not decode every selected source index")
    return np.stack([frame for frame in selected if frame is not None], axis=0)


def prepare_context(
    row: ContextRow,
    video: DecodedVideo,
    *,
    processor: Any,
    im_end_id: int,
    device: torch.device,
    prepared_video: PreparedVideo | None = None,
) -> PreparedContext:
    """Assemble and geometry-check one question from a decoded video.

    Args:
        row (ContextRow): Planned roster context.
        video (DecodedVideo): Shared sampled video.
        processor (Any): Pinned Qwen processor.
        im_end_id (int): Qwen chat-terminal token ID.
        device (torch.device): Qwen device.
        prepared_video (PreparedVideo | None): Shared visual preprocessing for
            earlier questions on this exact decoded video.

    Returns:
        PreparedContext: Source row and aligned model inputs.

    Raises:
        RuntimeError: If processor geometry differs from the plan.
    """
    prompt: PreparedPrompt = prepare_prompt(
        processor,
        im_end_id=im_end_id,
        frames=video.frames,
        question=row.question,
        gold_label=row.gold,
        choice_labels=row.choice_labels,
        sample_id=row.sample_id,
        source_frame_count=video.geometry.source_frame_count or 0,
        source_fps=video.geometry.source_fps or 0.0,
        frame_indices=video.geometry.frame_indices,
        device=device,
        prepared_video=prepared_video,
        pruner_frames=video.frames_uint8,
    )
    grid: torch.Tensor = prompt.verifier_input.grid_thw.detach().to(device="cpu")  # (1,3)
    raw_shape: tuple[int, int, int] = cast(
        tuple[int, int, int],
        tuple(int(value) for value in grid[0].tolist()),
    )
    expected_raw: tuple[int, int, int] = (
        video.geometry.fine_grid_shape[0],
        video.geometry.fine_grid_shape[1] * 2,
        video.geometry.fine_grid_shape[2] * 2,
    )
    if raw_shape != expected_raw:
        raise RuntimeError(f"processor grid {raw_shape} != planned {expected_raw}")
    if prompt.pruner_frames is not video.frames_uint8 and not torch.equal(
        prompt.pruner_frames, video.frames_uint8
    ):
        raise RuntimeError("M4.1 frames differ from the decoded Qwen frames")
    return PreparedContext(row=row, prompt=prompt)


def _validate_file(path: Path, expected_size: int, expected_sha256: str | None) -> None:
    """Validate a regular file's size and optional digest.

    Args:
        path (Path): File to validate.
        expected_size (int): Exact byte count.
        expected_sha256 (str | None): Optional exact digest.

    Returns:
        None.

    Raises:
        ValueError: If type, size, or digest differs.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"media is not a regular file: {path}")
    if path.stat().st_size != expected_size:
        raise ValueError("media size differs from the plan")
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise ValueError("media digest differs from the plan")


def _required_path(value: str | None, field: str) -> Path:
    """Parse one required absolute path from a locator.

    Args:
        value (str | None): Serialized path.
        field (str): Diagnostic field name.

    Returns:
        Path: Absolute path.

    Raises:
        ValueError: If the value is absent or relative.
    """
    if value is None:
        raise ValueError(f"{field} is required")
    path: Path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"{field} must be absolute")
    return path


def _required_int(value: int | None, field: str) -> int:
    """Parse one required positive integer locator field.

    Args:
        value (int | None): Candidate value.
        field (str): Diagnostic field name.

    Returns:
        int: Positive integer.

    Raises:
        ValueError: If the value is absent or nonpositive.
    """
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _required_text(value: str | None, field: str) -> str:
    """Parse one required nonempty locator string.

    Args:
        value (str | None): Candidate value.
        field (str): Diagnostic field name.

    Returns:
        str: Nonempty text.

    Raises:
        ValueError: If the value is absent or empty.
    """
    if not value:
        raise ValueError(f"{field} must be nonempty")
    return value


def _safe_member(value: str | None) -> str:
    """Validate one relative POSIX archive member path.

    Args:
        value (str | None): Candidate archive path.

    Returns:
        str: Safe member path.

    Raises:
        ValueError: If the member is absent, absolute, or traverses upward.
    """
    member: str = _required_text(value, "member_path")
    parsed: PurePosixPath = PurePosixPath(member)
    if parsed.is_absolute() or ".." in parsed.parts or member.endswith("/"):
        raise ValueError("member_path must be a safe relative file")
    return member


__all__: list[str] = [
    "DecodedVideo",
    "PreparedContext",
    "decode_video",
    "prepare_context",
    "stage_media",
]
