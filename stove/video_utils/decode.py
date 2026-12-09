# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Byte-identical video decoder for the Qwen3.5 / Qwen3VL processor's file->input path.

WHY THIS EXISTS
---------------
When you hand ``processor.apply_chat_template`` a video **file path**, the Qwen3VL processor
(which Qwen3.5 reuses) does the decoding itself: it full-decodes the clip, uniformly samples
frames, ``smart_resize``\\s them, and builds the model ``input`` (``pixel_values_videos``,
``video_grid_thw``, and the timestamp tokens spliced into ``input_ids``). Our training pipelines
instead PRE-decode frames (so we control frame count / resolution / metadata). The two paths can
silently disagree -- different decode backend, different sampling math, different resize -- which is
what caused the fps=24 timeline bug elsewhere in this repo.

:func:`decode` is the controlled decoder whose output, passed back into ``apply_chat_template`` as
pre-decoded ``video`` + ``video_metadata`` (with ``do_sample_frames=False``), reproduces the
file-path ``input`` **byte-for-byte**. That makes "our decode" provably equal to the processor's
native decode -- verified in ``tests/stove/video_utils/test_decode_byte_identity.py`` across
several pixel budgets (CPU is deterministic, so it is exact, not approximate).

THE REVERSE-ENGINEERED CONTRACT (transformers 5.10.1, env stove-qlora; verified against source)
----------------------------------------------------------------------------------------------
1. **Backend = torchvision.** ``BaseVideoProcessor.fetch_videos`` picks ``torchcodec`` if available
   else ``torchvision`` (``read_video_torchvision``). torchcodec is NOT installed here, so the file
   route uses ``torchvision.io.read_video(path, start_pts=0.0, end_pts=None, pts_unit="sec",
   output_format="TCHW")`` -- a FULL decode. decord is installed but never selected; its per-backend
   frame count AND decoded pixels differ, so we MUST decode via torchvision too.
2. **total_num_frames** = ``video.size(0)`` from that full torchvision decode (NOT container nb_frames).
3. **Sampling** = ``Qwen3VLVideoProcessor.sample_frames`` override:
   ``indices = np.linspace(0, total_num_frames - 1, num_frames).round().astype(int)`` -- 0-based,
   both endpoints inclusive, ``np.round`` = round-half-to-EVEN (banker's), then int truncation.
   (To request N frames from the file route you must pass ``num_frames=N`` AND ``fps=None`` -- the
   default ``fps=2`` is auto-injected and ``num_frames``/``fps`` are mutually exclusive.)
4. **smart_resize** decides the target (height, width). This module does NOT reimplement it -- the
   caller computes ``resolution`` by importing the processor's own
   ``transformers.models.qwen3_vl.video_processing_qwen3_vl.smart_resize`` and passing values read
   off the loaded processor: ``factor = video_processor.patch_size * merge_size`` (=32 by default),
   ``temporal_factor = temporal_patch_size`` (=2), ``min_pixels = size["shortest_edge"]``,
   ``max_pixels = size["longest_edge"]`` (a checkpoint can override these, which is why they must be
   read from the processor, not hardcoded). The budget is the 3D volume ``t_bar*h_bar*w_bar``, so the
   target H,W depends on the frame count.
5. **Resize** = torchvision v2 ``functional.resize(..., InterpolationMode.BICUBIC, antialias=True)``
   on **uint8** tensors (BEFORE rescale 1/255 + normalize mean=std=0.5). Torchvision's ``resize``
   early-returns unchanged when the input is ALREADY the target size -- so if :func:`decode`
   pre-resizes to exactly ``smart_resize(...)``, the processor's own resize is a byte-exact no-op
   (this also sidesteps the uint8-bicubic CPU-vs-GPU divergence).
6. **Odd frame counts** are handled by the PROCESSOR (it repeats the last frame to pad T to even);
   :func:`decode` returns exactly ``num_frames`` frames and lets the processor pad, matching the
   file route.
7. **Metadata** (``fps`` = ``read_video`` ``info["video_fps"]``, ``frames_indices`` = the sampled
   indices, ``total_num_frames``) drives the ``input_ids`` timestamp tokens, so it must match too.

Reference: ``models/qwen3_vl/video_processing_qwen3_vl.py`` (sample_frames, smart_resize,
_preprocess), ``video_processing_utils.py`` (fetch_videos), ``video_utils.py``
(read_video_torchvision).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, TypedDict

import numpy as np
import torch


class VideoMetadata(TypedDict):
    """The per-video metadata the Qwen3VL processor needs to reproduce timestamps + sampling.

    Passed (as a one-element list) via ``processor_kwargs["video_metadata"]`` alongside the
    pre-decoded frames and ``do_sample_frames=False``. ``fps`` + ``frames_indices`` drive the
    ``input_ids`` timestamp tokens (``timestamps = frames_indices[i]/fps``); ``total_num_frames``
    is required to construct the processor's internal ``VideoMetadata`` dataclass.

    Attributes:
        fps (float): source fps, from torchvision ``read_video`` ``info["video_fps"]``.
        frames_indices (list[int]): the sampled frame indices into the SOURCE video (len == T).
        total_num_frames (int): the full-decode frame count (``read_video`` frame count).
        duration (float): ``total_num_frames / fps`` (unused for timestamps; carried for parity).
    """

    fps: float
    frames_indices: list[int]
    total_num_frames: int
    duration: float


def _read_video_tchw(video_path: str | Path) -> tuple[torch.Tensor, float]:
    """Full-decode a video via torchvision (the backend the file route uses) -> (frames, fps).

    Matches ``read_video_torchvision``: ``torchvision.io.read_video(path, start_pts=0.0,
    end_pts=None, pts_unit="sec", output_format="TCHW")`` -- a FULL decode into RAM, so
    ``frames.shape[0]`` is the authoritative ``total_num_frames`` that feeds the sampler.

    Args:
        video_path (str | Path): path to the video file.

    Returns:
        tuple[torch.Tensor, float]: (frames (T, C, H, W) uint8, source_fps). ``fps`` is
            ``info["video_fps"]`` (0.0 if the container reports none).
    """
    import torchvision  # local import: heavy, and keeps module import cheap on the login node

    video, _audio, info = torchvision.io.read_video(
        str(video_path),
        start_pts=0.0,
        end_pts=None,
        pts_unit="sec",
        output_format="TCHW",
    )  # video: (T, C, H, W) uint8
    fps: float = float(info.get("video_fps", 0.0) or 0.0)
    return video, fps


def probe_native_hw(video_path: str | Path) -> tuple[int, int]:
    """Return the source (height, width) as torchvision decodes it -- for computing smart_resize.

    Uses the SAME torchvision full-decode as :func:`decode` so the (H, W) fed to the processor's
    ``smart_resize`` is exactly what the file route sees (a different decoder can report a
    different size). Test/caller helper; a full decode, so not perf-critical use.

    Args:
        video_path (str | Path): path to the video file.

    Returns:
        tuple[int, int]: (native_height, native_width).
    """
    video, _fps = _read_video_tchw(video_path)  # (T, C, H, W)
    return int(video.shape[-2]), int(video.shape[-1])


def _sample_indices(total: int, num_frames: int) -> np.ndarray:
    """The Qwen3VL processor's exact frame sampler: linspace over [0, total-1], round-half-to-even.

    Mirrors ``Qwen3VLVideoProcessor.sample_frames``: ``np.linspace(0, total-1,
    num_frames).round().astype(int)`` -- 0-based, both endpoints inclusive, ``np.round`` =
    round-half-to-EVEN (banker's), then int cast. NOTE the old decord path used ``.astype(int)``
    truncation, which selects DIFFERENT frames -- switching to ``.round()`` matches the processor's
    native sampler (see the module docstring, contract item 3).

    Args:
        total (int): total decoded frame count (the full torchvision decode's ``video.size(0)``).
        num_frames (int): number of frames to sample.

    Returns:
        np.ndarray: (num_frames,) int frame indices into the source video.
    """
    return np.linspace(0, total - 1, num_frames).round().astype(int)  # (num_frames,)


def _build_metadata(
    frames_indices: np.ndarray, total_num_frames: int, fps: float
) -> VideoMetadata:
    """Assemble the VideoMetadata dict shared by the torchvision + decord decoders.

    Centralizes the (fps, frames_indices, total_num_frames, duration) construction so this module
    and ``stove.video_utils.decode_decord`` produce IDENTICAL metadata for the same sampled indices
    (only their decoded pixels differ). See :class:`VideoMetadata`.

    Args:
        frames_indices (np.ndarray): (num_frames,) sampled indices into the source video.
        total_num_frames (int): the full decoded frame count.
        fps (float): source fps (0.0 if the container reports none).

    Returns:
        VideoMetadata: the per-video metadata dict for ``apply_chat_template``.
    """
    return {
        "fps": fps,
        "frames_indices": [int(i) for i in frames_indices.tolist()],
        "total_num_frames": total_num_frames,
        "duration": (total_num_frames / fps) if fps > 0 else 0.0,
    }


def decode_with_geometry(
    video_path: str | Path,
    num_frames: int,
    geometry: Callable[[int, int], tuple[int, int]],
) -> tuple[torch.Tensor, VideoMetadata]:
    """Like :func:`decode`, but the target resolution is computed from the decoded native (H, W).

    Does a SINGLE torchvision full-decode, so a caller whose geometry depends on the source dims
    (e.g. ``smart_resize`` or the training-side ``round256``) does NOT need a second full decode via
    :func:`probe_native_hw`. This matters because the torchvision backend full-decodes the whole
    clip into RAM (unlike decord's frame-selective ``get_batch``), so decoding twice is costly.
    Samples ``num_frames`` indices with :func:`_sample_indices`, calls ``geometry(native_h,
    native_w) -> (target_h, target_w)``, resizes with torchvision v2 BICUBIC (antialias) on uint8
    (a byte-exact no-op early-return when the frames are already at the target size), and returns
    the same (frames, metadata) contract as :func:`decode`.

    Args:
        video_path (str | Path): path to the video file.
        num_frames (int): number of frames to sample (== the ``num_frames`` passed the file route).
        geometry (Callable[[int, int], tuple[int, int]]): maps the decoded ``(native_h, native_w)``
            to the ``(target_h, target_w)`` each frame is resized to.

    Returns:
        tuple[torch.Tensor, VideoMetadata]: (frames (num_frames, C, target_h, target_w) uint8,
            metadata for ``apply_chat_template``).

    Raises:
        ValueError: if the video decodes to zero frames.
    """
    # torchvision.transforms.v2.functional -- the SAME resize the processor's TorchvisionBackend calls.
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.v2 import functional as tvf

    video, fps = _read_video_tchw(video_path)  # (T_total, C, H, W) uint8
    total: int = int(video.shape[0])
    if total <= 0:
        raise ValueError(f"video decoded to zero frames: {video_path}")
    idx: np.ndarray = _sample_indices(total, num_frames)  # (num_frames,)
    frames: torch.Tensor = video[torch.from_numpy(idx)]  # (num_frames, C, H, W) uint8
    native_h, native_w = int(frames.shape[-2]), int(frames.shape[-1])
    target_h, target_w = geometry(native_h, native_w)
    # BICUBIC + antialias on uint8, matching the processor. If the frames already equal the target
    # size, torchvision resize is a byte-exact no-op early-return (kept explicit for clarity/speed).
    if (native_h, native_w) != (target_h, target_w):
        frames = tvf.resize(
            frames,
            [target_h, target_w],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )  # (num_frames, C, target_h, target_w) uint8
    metadata: VideoMetadata = _build_metadata(idx, total, fps)
    return frames, metadata


def decode(
    video_path: str | Path,
    num_frames: int,
    resolution: tuple[int, int],
) -> tuple[torch.Tensor, VideoMetadata]:
    """Decode a video into (frames, metadata) that reproduce the processor's file-path input.

    Mirrors the Qwen3VL file route exactly (see module docstring): full-decode via torchvision,
    sample ``num_frames`` indices with ``np.linspace(0, total-1, num_frames).round()``, take those
    frames, and resize to ``resolution`` with torchvision v2 BICUBIC (antialias) on uint8. Feed the
    result back into ``processor.apply_chat_template`` as ``{"type": "video", "video": frames}`` +
    ``processor_kwargs={"do_sample_frames": False, "video_metadata": [metadata]}`` (with
    ``num_frames=None, fps=None``) to get byte-identical ``input`` to passing the file path -- PROVIDED
    ``resolution == smart_resize(num_frames, native_h, native_w, ...)`` (so the processor's own
    resize early-returns as a no-op). ``resolution`` is (height, width).

    The returned frames are a uint8 ``(num_frames, C, H, W)`` tensor (torchvision's native layout);
    the processor's convert_rgb / resize(no-op) / rescale / normalize then run identically on them.
    Odd ``num_frames`` is fine -- the processor pads by repeating the last frame; we return exactly
    ``num_frames`` frames.

    Args:
        video_path (str | Path): path to the video file.
        num_frames (int): number of frames to sample (== the ``num_frames`` you pass the file route).
        resolution (tuple[int, int]): (target_height, target_width) to resize each frame to; use the
            processor's ``smart_resize`` output (with min/max/factor read off the loaded processor)
            for byte-identity.

    Returns:
        tuple[torch.Tensor, VideoMetadata]: (frames (num_frames, C, H, W) uint8 at ``resolution``,
            metadata for ``apply_chat_template``).

    Raises:
        ValueError: if the video decodes to zero frames.
    """
    # Delegate to the single-decode helper with a CONSTANT geometry (resolution is given, not
    # derived from the source dims), so decode() and decode_with_geometry() share one code path --
    # keeping the tested byte-identity behavior (see test_decode_byte_identity.py) intact.
    target_h, target_w = resolution
    return decode_with_geometry(
        video_path, num_frames, lambda _native_h, _native_w: (target_h, target_w)
    )
