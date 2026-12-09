# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reconstruct M4.2 prompt-token accounting without running either model.

M4.2 timing rows record the packed visual-token count but not the final Qwen
sequence length. The missing nonvisual length is reproducible from the saved
prompt, the source video's header, the historical 64-frame sampler, and the
pinned Qwen tokenizer/template. No pixels or model weights are needed.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import numpy as np

from eval.models._video_decode import frame_indices, open_video_reader

# The shared evaluator first encoded MVBench's TVQA frame directories as a
# temporary MP4 at the dataset's native 3 fps. Qwen therefore received ordinary
# video metadata rather than a metadata-free frame list.
_TVQA_FRAME_DIRECTORY_FPS: float = 3.0
_VIDEO_FPS_FALLBACK: float = 24.0
_TEMPORAL_PATCH_SIZE: int = 2


@lru_cache(maxsize=None)
def sampled_cube_timestamps(
    video_path: str,
    expected_frame_count: int,
    *,
    frame_cap: int = 64,
) -> tuple[float, ...]:
    """Reconstruct timestamps seen by the Qwen processor for one video.

    File-backed videos retain the original sampled frame indices and source
    frame rate. Historical MVBench frame directories were first encoded from
    contiguous ``%05d.jpg`` images into a temporary 3-fps MP4, so their
    timestamps use uniformly sampled zero-based source positions at 3 fps.

    Args:
        video_path (str): Resolved MVBench video or frame-directory path.
        expected_frame_count (int): Decoded even frame count authenticated by
            the timing record.
        frame_cap (int): Historical uniform-sampling cap. Defaults to 64.

    Returns:
        tuple[float, ...]: One timestamp per two-frame temporal cube.

    Raises:
        FileNotFoundError: If ``video_path`` does not exist.
        ValueError: If counts are invalid or disagree with the timing record.
    """
    if (
        isinstance(expected_frame_count, bool)
        or not isinstance(expected_frame_count, int)
        or expected_frame_count <= 0
        or expected_frame_count % _TEMPORAL_PATCH_SIZE != 0
    ):
        raise ValueError(
            "expected_frame_count must be a positive even integer; "
            f"got {expected_frame_count!r}"
        )
    return _sampled_timestamps(
        video_path,
        expected_frame_count,
        frame_cap=frame_cap,
        fps=None,
        frame_floor=2,
        frame_divisor=2,
    )


@lru_cache(maxsize=None)
def sampled_multires_cube_timestamps(video_path: str) -> tuple[float, ...]:
    """Reconstruct the hard-dev multires sampler's two-frame cube timestamps.

    This follows the owning duration-derived 1-fps, floor-64, cap-512,
    divisor-two selector without decoding pixels. As in the historical
    sampler, MVBench TVQA directories reproduce the evaluator's temporary
    contiguous-frame 3-fps MP4. Twice the returned length is the actual frame
    count, including the selector's real-frame guard for short videos.

    Args:
        video_path (str): Resolved benchmark video or TVQA frame directory.

    Returns:
        tuple[float, ...]: Sampled timestamps for every two-frame cube.

    Raises:
        FileNotFoundError: If the media path does not exist.
        ValueError: Media headers or contiguous directory names are invalid.
    """
    return _sampled_timestamps(
        video_path,
        None,
        frame_cap=512,
        fps=1.0,
        frame_floor=64,
        frame_divisor=2,
    )


def _sampled_timestamps(
    video_path: str,
    expected_frame_count: int | None,
    *,
    frame_cap: int,
    fps: float | None,
    frame_floor: int,
    frame_divisor: int,
) -> tuple[float, ...]:
    """Inspect media headers and reuse the owning frame-index selector.

    Args:
        video_path (str): Resolved video or contiguous TVQA directory.
        expected_frame_count (int | None): Optional observed even frame count.
        frame_cap (int): Maximum sampled frames.
        fps (float | None): Requested sample rate, or historical uniform cap.
        frame_floor (int): Minimum sampled count under the fps policy.
        frame_divisor (int): Sample-count divisibility under the fps policy.

    Returns:
        tuple[float, ...]: Pair-mean sampled timestamps.

    Raises:
        FileNotFoundError: If ``video_path`` does not exist.
        ValueError: Media, sampling count, or expected count is invalid.
    """
    path: Path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(path)
    if isinstance(frame_cap, bool) or not isinstance(frame_cap, int) or frame_cap <= 0:
        raise ValueError(f"frame_cap must be a positive integer; got {frame_cap!r}")

    selected_indices: np.ndarray  # (F,) selected source indices
    timestamp_indices: np.ndarray  # (F,) indices represented in timestamps
    source_fps: float
    if path.is_dir():
        frame_files: list[Path] = sorted(path.glob("*.jpg"))
        expected_names: list[str] = [
            f"{index:05d}.jpg" for index in range(1, len(frame_files) + 1)
        ]
        observed_names: list[str] = [frame_file.name for frame_file in frame_files]
        if observed_names != expected_names:
            raise ValueError(
                "frame directory must reproduce the historical contiguous "
                f"%05d.jpg input contract: {path}"
            )
        selected_indices = frame_indices(
            len(frame_files),
            _TVQA_FRAME_DIRECTORY_FPS,
            fps=fps,
            cap=frame_cap,
            floor=frame_floor,
            divisor=frame_divisor,
            where="m42_prompt_tokens",
        )
        # ``_frame_dir_to_mp4(..., framerate=3)`` preserves the directory's
        # frame order; the encoded MP4 then exposes zero-based source indices.
        timestamp_indices = selected_indices
        source_fps = _TVQA_FRAME_DIRECTORY_FPS
    else:
        reader: Any = open_video_reader(str(path))
        total_frames: int = len(reader)
        source_fps = float(reader.get_avg_fps()) or _VIDEO_FPS_FALLBACK
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError(f"source fps must be finite and positive: {path}")
        selected_indices = frame_indices(
            total_frames,
            source_fps,
            fps=fps,
            cap=frame_cap,
            floor=frame_floor,
            divisor=frame_divisor,
            where="m42_prompt_tokens",
        )
        timestamp_indices = selected_indices

    if len(selected_indices) % _TEMPORAL_PATCH_SIZE:
        selected_indices = selected_indices[:-1]
        timestamp_indices = timestamp_indices[:-1]
    if len(selected_indices) < _TEMPORAL_PATCH_SIZE:
        raise ValueError(f"media cannot form a two-frame cube: {path}")
    if (
        expected_frame_count is not None
        and len(selected_indices) != expected_frame_count
    ):
        raise ValueError(
            "reconstructed frame count disagrees with timing record: "
            f"path={path}, reconstructed={len(selected_indices)}, "
            f"expected={expected_frame_count}"
        )

    timestamps: list[float] = []
    for start in range(0, len(timestamp_indices), _TEMPORAL_PATCH_SIZE):
        first: float = float(timestamp_indices[start]) / source_fps
        last: float = (
            float(timestamp_indices[start + _TEMPORAL_PATCH_SIZE - 1]) / source_fps
        )
        timestamps.append((first + last) / 2.0)
    return tuple(timestamps)


def count_qwen35_nonvisual_tokens(
    tokenizer: Any,
    prompt: str,
    cube_timestamps: tuple[float, ...],
    *,
    video_token: str = "<|video_pad|>",
    vision_start_token: str = "<|vision_start|>",
    vision_end_token: str = "<|vision_end|>",
) -> int:
    """Count packed Qwen tokens other than retained visual embeddings.

    ``Any`` is used for ``tokenizer`` because Hugging Face's dynamically
    selected tokenizer lacks one stable protocol annotation. The function
    invokes only ``apply_chat_template``, ``encode``, and
    ``convert_tokens_to_ids``.

    Args:
        tokenizer (Any): Pinned Qwen tokenizer.
        prompt (str): Exact lmms-eval prompt stored in the result JSON.
        cube_timestamps (tuple[float, ...]): One sampled timestamp per cube.
        video_token (str): Qwen video-placeholder token.
        vision_start_token (str): Qwen visual-span opening token.
        vision_end_token (str): Qwen visual-span closing token.

    Returns:
        int: Timestamp, wrapper, prompt, and generation-prefix token count.

    Raises:
        RuntimeError: If template rendering or video-token expansion violates
            the pinned Qwen processor contract.
    """
    if not cube_timestamps:
        raise ValueError("cube_timestamps must contain at least one cube")
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": "DUMMY"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    rendered_value: object = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not isinstance(rendered_value, str):
        raise RuntimeError("Qwen chat template did not return text")
    rendered: str = rendered_value
    if rendered.count(video_token) != 1:
        raise RuntimeError("Qwen chat template must contain one video placeholder")

    # Transformers replaces only the inner <|video_pad|>; the outer visual
    # start/end pair emitted by the chat template remains in the final prompt.
    replacement: str = "".join(
        f"<{timestamp:.1f} seconds>"
        f"{vision_start_token}{video_token}{vision_end_token}"
        for timestamp in cube_timestamps
    )
    expanded: str = rendered.replace(video_token, replacement, 1)
    encoded_value: object = tokenizer.encode(expanded, add_special_tokens=False)
    if not isinstance(encoded_value, list) or not all(
        isinstance(token_id, int) for token_id in encoded_value
    ):
        raise RuntimeError("Qwen tokenizer did not return integer token IDs")
    token_ids: list[int] = cast(list[int], encoded_value)
    video_token_id_value: object = tokenizer.convert_tokens_to_ids(video_token)
    if not isinstance(video_token_id_value, int):
        raise RuntimeError("Qwen video token did not resolve to one integer ID")
    video_token_id: int = video_token_id_value
    video_tokens: int = sum(token_id == video_token_id for token_id in token_ids)
    if video_tokens != len(cube_timestamps):
        raise RuntimeError(
            "Qwen timestamp expansion must emit one video placeholder per cube; "
            f"got {video_tokens} for {len(cube_timestamps)} cubes"
        )
    return len(token_ids) - video_tokens


def count_m41_text_chunks(tokenizer: Any, prompt: str) -> int:
    """Count fixed 64-token chunks used by the M4.1 scorer text tower.

    ``Any`` is used for the dynamically selected Hugging Face tokenizer; only
    its ``encode`` method is required.

    Args:
        tokenizer (Any): Export-local matched SigLIP/SigLIP2 tokenizer.
        prompt (str): Exact lmms-eval prompt stored in the result JSON.

    Returns:
        int: Number of 63-content-token-plus-EOS chunks, from 1 through 16.

    Raises:
        RuntimeError: If tokenization is malformed or exceeds the export cap.
    """
    encoded_value: object = tokenizer.encode(
        prompt,
        add_special_tokens=False,
        truncation=False,
    )
    if not isinstance(encoded_value, list) or not all(
        isinstance(token_id, int) for token_id in encoded_value
    ):
        raise RuntimeError("M4.1 tokenizer did not return integer token IDs")
    content_tokens: int = len(encoded_value)
    chunks: int = max(1, (content_tokens + 62) // 63)
    if chunks > 16:
        raise RuntimeError(
            f"M4.1 prompt needs {chunks} chunks, exceeding the 16-chunk cap"
        )
    return chunks
