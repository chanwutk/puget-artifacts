# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Audio stripping, probing, and timeline-preserving video masks."""

from __future__ import annotations

import json
import math
import os
import subprocess
import uuid
from pathlib import Path
from typing import cast

from .common import JsonValue, sha256_file, TimeRange, VideoInfo

# H.264 settings for every video this module re-encodes (masks, and sources
# whose codec cannot be copied into MP4).
H264_ARGS: tuple[str, ...] = (
    "-c:v",
    "libx264",
    "-preset",
    "veryfast",
    "-crf",
    "18",
    "-pix_fmt",
    "yuv420p",
)


def probe_video(path: Path) -> VideoInfo:
    """Validate that a media file contains exactly one video stream.

    Args:
        path (Path): Media file to probe.

    Returns:
        VideoInfo: Validated video properties.

    Raises:
        RuntimeError: If FFprobe fails or non-video streams exist.
    """
    command: list[str] = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,width,height,avg_frame_rate",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        command, check=True, capture_output=True, text=True
    )
    payload: JsonValue = cast(JsonValue, json.loads(completed.stdout))
    if not isinstance(payload, dict):
        raise RuntimeError("ffprobe returned non-object JSON")
    streams: JsonValue = payload.get("streams")
    if not isinstance(streams, list) or len(streams) != 1:
        raise RuntimeError(f"expected exactly one stream in {path}")
    stream: JsonValue = streams[0]
    if not isinstance(stream, dict) or stream.get("codec_type") != "video":
        raise RuntimeError(f"non-video stream survived in {path}")
    format_raw: JsonValue = payload.get("format")
    if not isinstance(format_raw, dict):
        raise RuntimeError("ffprobe omitted format")
    duration_raw: JsonValue = format_raw.get("duration")
    duration: float = float(cast(str | int | float, duration_raw))
    width: int = int(cast(str | int, stream.get("width")))
    height: int = int(cast(str | int, stream.get("height")))
    frame_rate_raw: JsonValue = stream.get("avg_frame_rate")
    frame_rate: str = frame_rate_raw if isinstance(frame_rate_raw, str) else "25/1"
    if not math.isfinite(duration) or duration <= 0.0 or width <= 0 or height <= 0:
        raise RuntimeError(f"invalid video geometry or duration in {path}")
    return VideoInfo(duration, width, height, frame_rate)


def canonicalize_video(source: Path, directory: Path) -> tuple[Path, str, VideoInfo]:
    """Remux a source into an audio-free canonical MP4 atomically.

    The video stream is copied unchanged. Only if that fails (a codec MP4
    cannot hold, such as Flash ``vp6f``) is the video re-encoded to H.264; an
    odd width or height gets one black column or row, because H.264 in
    ``yuv420p`` needs even dimensions.

    Args:
        source (Path): Source video.
        directory (Path): Canonical-media directory.

    Returns:
        tuple[Path, str, VideoInfo]: Path, byte digest, and media properties.
    """
    source_digest: str = sha256_file(source)
    directory.mkdir(parents=True, exist_ok=True)
    output: Path = directory / f"{source_digest}.mp4"
    if not output.exists():
        temporary: Path = directory / f".{source_digest}.{uuid.uuid4().hex}.mp4"

        def command(codec_args: tuple[str, ...]) -> list[str]:
            """Build the FFmpeg command with the given video codec arguments.

            Args:
                codec_args (tuple[str, ...]): ``-c:v``, its options, and any
                    filter.

            Returns:
                list[str]: FFmpeg command writing the temporary file.
            """
            return [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                *codec_args,
                "-an",
                "-sn",
                "-dn",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                str(temporary),
            ]

        try:
            try:
                subprocess.run(command(("-c:v", "copy")), check=True)
            except subprocess.CalledProcessError:
                pad: tuple[str, ...] = ("-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2")
                subprocess.run(command(pad + H264_ARGS), check=True)
            probe_video(temporary)
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    info: VideoInfo = probe_video(output)
    digest: str = sha256_file(output)
    return output, digest, info


def render_mask(
    source: Path,
    ranges: tuple[TimeRange, ...],
    output: Path,
    *,
    selected_only: bool,
) -> tuple[str, VideoInfo]:
    """Render selected-only or complement video while preserving its timeline.

    Args:
        source (Path): Canonical silent input.
        ranges (tuple[TimeRange, ...]): Candidate visible/hidden intervals.
        output (Path): Destination MP4.
        selected_only (bool): Keep ranges when true; black ranges when false.

    Returns:
        tuple[str, VideoInfo]: Output byte digest and validated properties.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        terms: list[str] = [
            f"gte(t\\,{item.start_seconds:.6f})*lt(t\\,{item.end_seconds:.6f})"
            for item in ranges
        ]
        expression: str = "+".join(terms)
        enable: str = f"not({expression})" if selected_only else expression
        # No ``setpts=PTS-STARTPTS``: FFmpeg already shifts the input so the
        # file starts at 0. STARTPTS also restarts from 0 whenever FFmpeg
        # rebuilds the filter graph, which it does when a stream changes pixel
        # format midway (seen in a VP9 source); that cut the video in half.
        filter_value: str = (
            f"drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable={enable}"
        )
        temporary: Path = output.parent / f".{output.stem}.{uuid.uuid4().hex}.mp4"
        command: list[str] = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-vf",
            filter_value,
            *H264_ARGS,
            "-an",
            "-sn",
            "-dn",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-movflags",
            "+faststart",
            str(temporary),
        ]
        try:
            subprocess.run(command, check=True)
            probe_video(temporary)
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    info: VideoInfo = probe_video(output)
    return sha256_file(output), info


def frame_rate_hz(value: str) -> float:
    """Parse an FFprobe rational rate with a conservative fallback.

    Args:
        value (str): Rational frame-rate text such as ``25/1``.

    Returns:
        float: Positive frame rate, defaulting to 25 for missing/zero rates.
    """
    try:
        numerator_text: str
        denominator_text: str
        numerator_text, denominator_text = value.split("/", 1)
        numerator: float = float(numerator_text)
        denominator: float = float(denominator_text)
    except (ValueError, ZeroDivisionError):
        return 25.0
    if numerator <= 0.0 or denominator <= 0.0:
        return 25.0
    return numerator / denominator
