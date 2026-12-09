# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build timestamp-correct MCQA contexts with shared per-video inputs."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import torch
from m242.verifier import VerifierInput
from PIL import Image
from training.data.distill_dataset import _pruner_frames_uint8
from training.data.mcqa_dataset import build_mcqa_messages, build_mcqa_scorer_prompt
from training.enums import McqaConversationMode, McqaScorerPromptMode


@dataclass(frozen=True)
class PreparedVideo:
    """Bounded visual inputs reused by questions on one decoded video.

    Attributes:
        processor (Any): Pinned, dynamically selected Hugging Face processor.
        frames (tuple[Image.Image, ...]): Exact source frame objects.
        source (tuple[int, float, tuple[int, ...]]): Frame count, FPS and indices.
        pixel_values (torch.Tensor): Device BF16 Qwen patches, ``(P,D_patch)``.
        grid_thw (torch.Tensor): Device Qwen grid, ``(1,3)``.
        pruner_frames (torch.Tensor): Shared CPU uint8 frames, ``(F,H,W,3)``.
        replacement (str): Qwen's timestamped visual placeholder expansion.
        frame_timestamps_seconds (tuple[float, ...] | None): Optional exact PTS;
            None preserves Hugging Face's frame-index/FPS convention.
    """

    processor: Any
    frames: tuple[Image.Image, ...]
    source: tuple[int, float, tuple[int, ...]]
    pixel_values: torch.Tensor  # (P,D_patch)
    grid_thw: torch.Tensor  # (1,3)
    pruner_frames: torch.Tensor  # (F,H,W,3)
    replacement: str
    frame_timestamps_seconds: tuple[float, ...] | None = None


@dataclass(frozen=True)
class PreparedPrompt:
    """Question-specific tensors shared by the pruner and Qwen evaluator.

    Attributes:
        verifier_input (VerifierInput): Device-resident Qwen prompt and pixels.
        pruner_frames (torch.Tensor): CPU uint8 frames shaped ``(F,H,W,3)``.
        scorer_prompt (str): Current-question-only M4.1 text prompt.
        option_token_ids (tuple[int, ...]): One Qwen token per choice label.
        prompt_sha256 (str): Hash of rendered prompt and modality token IDs.
        prepared_video (PreparedVideo | None): Shared visuals; absent in legacy
            fixtures that construct prompts directly.
    """

    verifier_input: VerifierInput
    pruner_frames: torch.Tensor  # (F,H,W,3) CPU uint8
    scorer_prompt: str
    option_token_ids: tuple[int, ...]
    prompt_sha256: str
    prepared_video: PreparedVideo | None = None


def option_token_ids(tokenizer: Any, labels: Sequence[str]) -> tuple[int, ...]:
    """Map each MCQA label to one unique Qwen token.

    Args:
        tokenizer (Any): Dynamic Hugging Face tokenizer callable.
        labels (Sequence[str]): Ordered nonempty choice labels.

    Returns:
        tuple[int, ...]: Unique token IDs in label order.

    Raises:
        ValueError: If a label is empty, multi-token, or aliases another label.
    """
    result: list[int] = []
    label: str
    for label in labels:
        if not label:
            raise ValueError("choice labels must be nonempty")
        encoded: Any = tokenizer(label, add_special_tokens=False)
        raw_ids: object = getattr(encoded, "input_ids", None)
        if not isinstance(raw_ids, list) or len(raw_ids) != 1:
            raise ValueError(f"choice label {label!r} is not one Qwen token")
        token_id: object = raw_ids[0]
        if type(token_id) is not int or token_id < 0:
            raise ValueError(f"choice label {label!r} has an invalid token ID")
        result.append(token_id)
    if not result or len(result) != len(set(result)):
        raise ValueError("choice labels must map to distinct Qwen tokens")
    return tuple(result)


def prepare_prompt(
    processor: Any,
    *,
    im_end_id: int,
    frames: Sequence[Image.Image],
    question: str,
    gold_label: str,
    choice_labels: Sequence[str],
    sample_id: str,
    source_frame_count: int,
    source_fps: float,
    frame_indices: Sequence[int],
    device: torch.device,
    prepared_video: PreparedVideo | None = None,
    pruner_frames: torch.Tensor | None = None,  # (F,H,W,3) CPU uint8
    frame_timestamps_seconds: Sequence[float] | None = None,
) -> PreparedPrompt:
    """Render one first-turn MCQA prompt and its aligned visual tensors.

    Args:
        processor (Any): Pinned Qwen3.5 multimodal processor.
        im_end_id (int): Qwen ``<|im_end|>`` token ID.
        frames (Sequence[Image.Image]): Same-size RGB sampled frames.
        question (str): First-turn question including multiple choices.
        gold_label (str): Ground-truth choice label.
        choice_labels (Sequence[str]): Ordered labels shown in the question.
        sample_id (str): Stable context identity.
        source_frame_count (int): Decoded source frame count.
        source_fps (float): Decoded average FPS.
        frame_indices (Sequence[int]): Exact sampled source indices.
        device (torch.device): Qwen device.
        prepared_video (PreparedVideo | None): Earlier inputs for this exact
            processor, frame set, source metadata and device.
        pruner_frames (torch.Tensor | None): Already decoded CPU uint8 frames,
            ``(F,H,W,3)``. Otherwise stacked once when preparing the video.
        frame_timestamps_seconds (Sequence[float] | None): Exact normalized
            sampled PTS. Overrides only Qwen's printed pair-mean timestamps;
            None retains the native frame-index/FPS prompt unchanged.

    Returns:
        PreparedPrompt: Aligned Qwen and M4.1 inputs.

    Raises:
        ValueError: If source, frames, labels, or tokenization are invalid.
        RuntimeError: If the processor omits required Qwen tensors.
    """
    if type(im_end_id) is not int or im_end_id < 0:
        raise ValueError("im_end_id must be a nonnegative integer")
    if not question or not sample_id:
        raise ValueError("question and sample_id must be nonempty")
    frame_list: list[Image.Image] = list(frames)
    if not frame_list:
        raise ValueError("frames must be nonempty")
    frame_size: tuple[int, int] = frame_list[0].size
    if any(frame.mode != "RGB" or frame.size != frame_size for frame in frame_list):
        raise ValueError("frames must be same-size RGB images")
    indices: tuple[int, ...] = tuple(frame_indices)
    if len(indices) != len(frame_list) or len(indices) % 2:
        raise ValueError("frame indices must match a positive even frame list")
    if (
        source_frame_count <= 0
        or source_fps <= 0.0
        or any(index < 0 or index >= source_frame_count for index in indices)
        or any(right <= left for left, right in zip(indices, indices[1:]))
    ):
        raise ValueError("source frame metadata is invalid")
    timestamps: tuple[float, ...] | None = (
        tuple(frame_timestamps_seconds)
        if frame_timestamps_seconds is not None
        else None
    )
    if timestamps is not None and (
        len(timestamps) != len(indices)
        or any(not math.isfinite(value) or value < 0 for value in timestamps)
        or any(right <= left for left, right in zip(timestamps, timestamps[1:]))
    ):
        raise ValueError("exact frame timestamps must be finite, ordered and aligned")
    labels: tuple[str, ...] = tuple(choice_labels)
    if len(labels) != len(set(labels)) or gold_label not in labels:
        raise ValueError("choice labels must be unique and contain the gold label")
    tokenizer: Any = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError("processor must expose a tokenizer")
    token_ids: tuple[int, ...] = option_token_ids(tokenizer, labels)
    gold_token_id: int = token_ids[labels.index(gold_label)]
    video_metadata: dict[str, object] = {
        "total_num_frames": source_frame_count,
        "fps": float(source_fps),
        "width": frame_size[0],
        "height": frame_size[1],
        "duration": source_frame_count / source_fps,
        "video_backend": "decord",
        "frames_indices": list(indices),
    }
    source: tuple[int, float, tuple[int, ...]] = (
        source_frame_count,
        float(source_fps),
        indices,
    )
    if prepared_video is None:
        # Use the same native video processor and placeholder builder as the
        # combined processor call. Qwen owns timestamps and temporal merging.
        # https://huggingface.co/docs/transformers/model_doc/qwen3_vl
        processed_video: Any = processor.video_processor(
            [[frame_list]],
            do_sample_frames=False,
            video_metadata=video_metadata,
            return_metadata=True,
            return_tensors="pt",
        )
        pixels_value: object = processed_video.get("pixel_values_videos")
        grid_value: object = processed_video.get("video_grid_thw")
        if not isinstance(pixels_value, torch.Tensor) or pixels_value.ndim != 2:
            raise RuntimeError("Qwen processor omitted pixel_values_videos")
        if not isinstance(grid_value, torch.Tensor) or tuple(grid_value.shape) != (
            1,
            3,
        ):
            raise RuntimeError("Qwen processor omitted video_grid_thw")
        if pruner_frames is None:
            pruner_frames = _pruner_frames_uint8(frame_list, None)
        if (
            pruner_frames.device.type != "cpu"
            or pruner_frames.dtype != torch.uint8
            or tuple(pruner_frames.shape)
            != (len(frame_list), frame_size[1], frame_size[0], 3)
            or not pruner_frames.is_contiguous()
        ):
            raise ValueError("pruner frames must be contiguous decoded CPU uint8 RGB")
        replacement: str = processor.replace_video_token(processed_video, video_idx=0)
        if timestamps is not None:
            # HF prints one pair-mean <x.x seconds> tag per temporal patch.
            # Keep its visual expansion and genuine frame metadata untouched.
            # https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_vl/processing_qwen3_vl.py
            pair_times: tuple[float, ...] = tuple(
                (left + right) / 2
                for left, right in zip(timestamps[::2], timestamps[1::2])
            )
            if len(re.findall(r"<\d+\.\d seconds>", replacement)) != len(pair_times):
                raise RuntimeError("Qwen native timestamp placeholder format changed")
            times: Iterator[float] = iter(pair_times)
            replacement = re.sub(
                r"<\d+\.\d seconds>",
                lambda _match: f"<{next(times):.1f} seconds>",
                replacement,
            )
        prepared_video = PreparedVideo(
            processor=processor,
            frames=tuple(frame_list),
            source=source,
            pixel_values=pixels_value.to(device=device, dtype=torch.bfloat16),
            grid_thw=grid_value.to(device),
            pruner_frames=pruner_frames,
            replacement=replacement,
            frame_timestamps_seconds=timestamps,
        )
    elif (
        prepared_video.processor is not processor
        or prepared_video.source != source
        or prepared_video.frame_timestamps_seconds != timestamps
        or len(prepared_video.frames) != len(frame_list)
        or any(
            left is not right for left, right in zip(prepared_video.frames, frame_list)
        )
        or prepared_video.pixel_values.device != device
        or (
            pruner_frames is not None
            and pruner_frames is not prepared_video.pruner_frames
        )
    ):
        raise ValueError(
            "prepared video differs from requested frames, metadata or device"
        )
    messages: list[dict[str, Any]] = build_mcqa_messages(
        frame_list,
        question,
        prior_turns=(),
        conversation_mode=McqaConversationMode.CURRENT_ONLY,
    )
    # Hugging Face multimodal chat templates accept pre-sampled frames through
    # content blocks; explicit metadata prevents the default 24-FPS timestamps.
    # https://huggingface.co/docs/transformers/main/en/chat_templating_multimodal
    rendered: Any = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not isinstance(rendered, str):
        raise RuntimeError("Qwen chat template omitted a single rendered prompt")
    expanded, _offsets = processor.get_text_with_replacements(
        [rendered], videos_replacements=[prepared_video.replacement]
    )
    # Keep Qwen's ordinary text tokenization, modality IDs and special-token
    # checks. No video is passed, so no pixel processing happens per question.
    text_kwargs: dict[str, object] = {"return_tensors": "pt"}
    bos_token: str | None = tokenizer.bos_token
    if bos_token is not None and rendered.startswith(bos_token):
        text_kwargs["add_special_tokens"] = False
    encoded: Any = processor(text=expanded, **text_kwargs)
    prompt_ids_value: object = encoded.get("input_ids")
    token_types_value: object = encoded.get("mm_token_type_ids")
    if not isinstance(prompt_ids_value, torch.Tensor) or tuple(
        prompt_ids_value.shape[:1]
    ) != (1,):
        raise RuntimeError("Qwen processor omitted batched input_ids")
    if (
        not isinstance(token_types_value, torch.Tensor)
        or token_types_value.shape != prompt_ids_value.shape
    ):
        raise RuntimeError("Qwen processor omitted aligned mm_token_type_ids")
    prompt_ids: torch.Tensor = prompt_ids_value[0]  # (S_prompt,)
    prompt_types: torch.Tensor = token_types_value[0]  # (S_prompt,)
    target: torch.Tensor = torch.tensor(  # (2,)
        [gold_token_id, im_end_id],
        dtype=torch.long,
        device=prompt_ids.device,
    )
    input_ids: torch.Tensor = torch.cat((prompt_ids, target)).unsqueeze(0)
    # (1,S_full)
    target_types: torch.Tensor = torch.zeros(  # (2,)
        (2,), dtype=prompt_types.dtype, device=prompt_types.device
    )
    mm_token_type_ids: torch.Tensor = torch.cat(  # (1,S_full)
        (prompt_types, target_types)
    ).unsqueeze(0)
    labels_tensor: torch.Tensor = torch.cat(  # (1,S_full)
        (torch.full_like(prompt_ids, -100), target)
    ).unsqueeze(0)
    attention_mask: torch.Tensor = torch.ones_like(input_ids)  # (1,S_full)
    verifier_input: VerifierInput = VerifierInput(
        pixel_values=prepared_video.pixel_values,
        grid_thw=prepared_video.grid_thw,
        input_ids=input_ids.to(device),
        attention_mask=attention_mask.to(device),
        labels=labels_tensor.to(device),
        gold_answer_token=gold_token_id,
        mm_token_type_ids=mm_token_type_ids.to(device),
    )
    scorer_prompt: str = build_mcqa_scorer_prompt(
        question,
        prior_turns=(),
        scorer_prompt_mode=McqaScorerPromptMode.CURRENT_QUESTION,
    )
    digest_payload: dict[str, object] = {
        "input_ids": [int(value) for value in prompt_ids.tolist()],
        "mm_token_type_ids": [int(value) for value in prompt_types.tolist()],
    }
    prompt_sha256: str = hashlib.sha256(
        json.dumps(
            digest_payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return PreparedPrompt(
        verifier_input=verifier_input,
        pruner_frames=prepared_video.pruner_frames,
        scorer_prompt=scorer_prompt,
        option_token_ids=token_ids,
        prompt_sha256=prompt_sha256,
        prepared_video=prepared_video,
    )


__all__: list[str] = [
    "PreparedPrompt",
    "PreparedVideo",
    "option_token_ids",
    "prepare_prompt",
]
