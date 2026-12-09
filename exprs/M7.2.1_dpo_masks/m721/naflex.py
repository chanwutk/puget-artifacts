# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared half-resolution NaFlex policy for M7.2 reference scoring and DPO.

This module reconstructs the authenticated M4.9 Text Stage-1 AP winner.
It deliberately supports only the M7.2 contract: the
native NaFlex route, pretrained positions, frozen vision/text encoders, a
trainable head, half-resolution GPU preprocessing, and mean frame-pair pooling.
"""

from __future__ import annotations

from typing import cast

import torch
from eval.models.multires.backends.m41.preprocess import (
    resize_uint8_bilinear,
    vision_inputs_from_uint8,
)
from eval.models.multires.geom import QWEN_GROUP_PX
from eval.models.multires.tile_geom import pool_frame_pairs
from m721.reference import load_reference_model, LoadedReferenceModel
from stove.pruner import (
    encode_chunked_text,
    NAFLEX_MAX_PATCHES,
    Pruner,
    PrunerHead,
    QueryStates,
    TextFeatures,
    tokenize_prompt,
    VisionFeatures,
    VisionInputs,
)
from stove.pruner._blocks import PatchBlock
from stove.qformer import set_qformer_dropout
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
    CheckpointImpl,
)
from transformers import PreTrainedTokenizerBase


def _checkpoint_head(head: PrunerHead) -> int:
    """Apply non-reentrant activation checkpointing to every patch block.

    Args:
        head (PrunerHead): Trainable M4.9 head.

    Returns:
        int: Number of wrapped blocks.
    """
    blocks: nn.ModuleList = head.patch_blocks
    block: nn.Module
    for index, block in enumerate(blocks):
        blocks[index] = checkpoint_wrapper(
            block,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
            # Every Q-Former dropout module is forced to zero before wrapping,
            # so saving and restoring CUDA RNG state cannot affect recompute.
            preserve_rng_state=False,
        )
    return len(blocks)


class NativeNaFlexPolicy(nn.Module):
    """Score masks with frozen M4.9 encoders and one trainable head.

    Attributes:
        head (PrunerHead): Sole registered trainable model subtree.
        tokenizer (PreTrainedTokenizerBase): Design-matched SO400M tokenizer.
        model_sha256 (str): Exact selected reference head-weight identity.
        frame_batch_size (int): Maximum frames per vision forward.
        activation_checkpointed_blocks (int): Wrapped head block count.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        frame_batch_size: int,
    ) -> None:
        """Load and split the authenticated M4.9 AP-selected model.

        Args:
            device (torch.device): Policy device.
            frame_batch_size (int): Positive frame-scoring batch cap.

        Returns:
            None.

        Raises:
            ValueError: If ``frame_batch_size`` is invalid.
            RuntimeError: If the reference or trainable surface differs.
        """
        super().__init__()
        if isinstance(frame_batch_size, bool) or frame_batch_size <= 0:
            raise ValueError("frame_batch_size must be positive")
        loaded: LoadedReferenceModel = load_reference_model()
        model: Pruner = loaded.model.to(device)
        model.requires_grad_(False)
        model.eval()
        head: PrunerHead = model.head
        head.requires_grad_(True)
        # _geometry and extract_patches retain exactly the real patch grid.
        # The trusted no-padding path avoids per-block GPU mask reductions.
        for block in head.patch_blocks:
            cast(PatchBlock, block).assume_no_patch_padding = True
        if set_qformer_dropout(head, 0.0) <= 0:
            raise RuntimeError("M4.9 head exposes no configurable dropout")

        self.head: PrunerHead = head
        object.__setattr__(self, "_vision_encoder", model.vision_encoder)
        object.__setattr__(self, "_text_encoder", model.text_encoder)
        self.tokenizer: PreTrainedTokenizerBase = loaded.tokenizer
        self.frame_batch_size: int = frame_batch_size
        self.activation_checkpointed_blocks: int = _checkpoint_head(head)
        self._device: torch.device = torch.device(device)
        self.model_sha256: str = loaded.model_sha256
        self.train()

    @property
    def vision_encoder(self) -> nn.Module:
        """Return the frozen unregistered vision encoder.

        Returns:
            nn.Module: Frozen vision tower.
        """
        return cast(nn.Module, object.__getattribute__(self, "_vision_encoder"))

    @property
    def text_encoder(self) -> nn.Module:
        """Return the frozen unregistered text encoder.

        Returns:
            nn.Module: Frozen text tower.
        """
        return cast(nn.Module, object.__getattribute__(self, "_text_encoder"))

    def train(self, mode: bool = True) -> NativeNaFlexPolicy:
        """Set head mode while keeping both encoders in evaluation mode.

        Args:
            mode (bool): Whether to enable head training behavior.

        Returns:
            NativeNaFlexPolicy: This module.
        """
        super().train(mode)
        self.vision_encoder.eval()
        self.text_encoder.eval()
        return self

    def _geometry(
        self,
        frames: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> tuple[int, int, int, int]:
        """Validate frames and return cube count plus spatial dimensions.

        Args:
            frames (torch.Tensor): RGB uint8 frames shaped ``(F,H,W,3)``.
            grid_thw (torch.Tensor): Qwen raw patch grid shaped ``(1,3)``.

        Returns:
            tuple[int, int, int, int]: Frame count, cubes, group rows, columns.

        Raises:
            ValueError: If frame or grid geometry differs from the contract.
            RuntimeError: If the NaFlex patch capacity is exceeded.
        """
        if (
            frames.ndim != 4
            or int(frames.shape[-1]) != 3
            or frames.dtype != torch.uint8
        ):
            raise ValueError("M4.9 frames must be uint8 (F,H,W,3)")
        if tuple(grid_thw.shape) != (1, 3) or grid_thw.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise ValueError("M4.9 grid_thw must be integer (1,3)")
        grid_t: int = int(grid_thw[0, 0].item())
        grid_h: int = int(grid_thw[0, 1].item())
        grid_w: int = int(grid_thw[0, 2].item())
        if grid_t <= 0 or grid_h <= 0 or grid_w <= 0 or grid_h % 2 or grid_w % 2:
            raise ValueError("M4.9 grid values must be positive with even H/W")
        frame_count: int = int(frames.shape[0])
        if frame_count != 2 * grid_t:
            raise ValueError("M4.9 requires two frames per Qwen temporal cube")
        group_h: int = grid_h // 2
        group_w: int = grid_w // 2
        if group_h * group_w > NAFLEX_MAX_PATCHES:
            raise RuntimeError("native NaFlex grid exceeds the export patch limit")
        expected_hw: tuple[int, int] = (
            group_h * QWEN_GROUP_PX,
            group_w * QWEN_GROUP_PX,
        )
        if tuple(frames.shape[1:3]) != expected_hw:
            raise ValueError("frame geometry differs from the Qwen grid")
        return frame_count, grid_t, group_h, group_w

    def _query(self, prompt: str) -> QueryStates:
        """Encode one prompt through the frozen tower and trainable query path.

        Args:
            prompt (str): Complete scorer prompt.

        Returns:
            QueryStates: Live prompt-query states.
        """
        token_ids: torch.Tensor
        token_mask: torch.Tensor
        token_ids, token_mask = tokenize_prompt(self.tokenizer, prompt)
        input_ids: torch.Tensor = token_ids.unsqueeze(0).to(  # (1,C,64)
            self._device, non_blocking=True
        )
        attention_mask: torch.Tensor = token_mask.unsqueeze(0).to(  # (1,C,64)
            self._device, non_blocking=True
        )
        with torch.no_grad():
            text_features: TextFeatures = encode_chunked_text(
                self.text_encoder,
                input_ids,
                attention_mask,
            )
        return self.head.encode_query(text_features)

    def _score_frames(
        self,
        frames: torch.Tensor,
        *,
        score_hw: tuple[int, int],
        patch_count: int,
        query_states: QueryStates,
    ) -> torch.Tensor:
        """Prepare, encode, and score one bounded frame batch.

        Args:
            frames (torch.Tensor): RGB uint8 frames shaped ``(B,H,W,3)``.
            score_hw (tuple[int, int]): Half-resolution NaFlex geometry.
            patch_count (int): Expected patches per frame.
            query_states (QueryStates): Shared prompt-query states.

        Returns:
            torch.Tensor: FP32 raw logits shaped ``(B,patch_count)``.

        Raises:
            TypeError: If the vision tower returns another type.
            RuntimeError: If the head returns another shape.
        """
        with torch.autocast(device_type=self._device.type, enabled=False):
            device_frames: torch.Tensor = (  # (B,3,H,W)
                frames.permute(0, 3, 1, 2)
                .contiguous()
                .to(self._device, non_blocking=True)
            )
            half_frames: torch.Tensor = resize_uint8_bilinear(  # (B,3,H/2,W/2)
                device_frames, score_hw
            )
        inputs: VisionInputs = vision_inputs_from_uint8(half_frames, "naflex")
        with torch.no_grad():
            value: object = self.vision_encoder(inputs)
        if not isinstance(value, VisionFeatures):
            raise TypeError("M4.9 vision encoder must return VisionFeatures")
        logits: torch.Tensor = self.head.score_from_query(value, query_states).float()
        expected: tuple[int, int] = (int(frames.shape[0]), patch_count)
        if tuple(logits.shape) != expected:
            raise RuntimeError(f"M4.9 output shape {tuple(logits.shape)} != {expected}")
        return logits

    def forward(
        self,
        frames_uint8_thwc: torch.Tensor,
        prompt: str,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Return differentiable native-NaFlex Bernoulli logits.

        Args:
            frames_uint8_thwc (torch.Tensor): RGB uint8 frames ``(F,H,W,3)``.
            prompt (str): Complete scorer prompt.
            grid_thw (torch.Tensor): Qwen raw patch grid ``(1,3)``.

        Returns:
            torch.Tensor: Raw logits shaped ``(L,gh,gw)``.
        """
        frame_count: int
        grid_t: int
        group_h: int
        group_w: int
        frame_count, grid_t, group_h, group_w = self._geometry(
            frames_uint8_thwc,
            grid_thw,
        )
        patch_count: int = group_h * group_w
        chunks: list[torch.Tensor] = []
        with torch.autocast(
            device_type=self._device.type,
            dtype=torch.bfloat16,
            enabled=self._device.type == "cuda",
        ):
            query_states: QueryStates = self._query(prompt)
            for start in range(0, frame_count, self.frame_batch_size):
                stop: int = min(start + self.frame_batch_size, frame_count)
                chunks.append(
                    self._score_frames(
                        frames_uint8_thwc[start:stop],
                        score_hw=(group_h * 16, group_w * 16),
                        patch_count=patch_count,
                        query_states=query_states,
                    )
                )
        per_frame: torch.Tensor = torch.cat(chunks).reshape(  # (F,gh,gw)
            frame_count, group_h, group_w
        )
        pooled: torch.Tensor = pool_frame_pairs(  # (L,gh,gw)
            per_frame,
            frame_pool="mean",
        )
        if tuple(pooled.shape) != (grid_t, group_h, group_w):
            raise RuntimeError("M4.9 frame pooling produced another grid")
        return pooled


__all__: list[str] = ["NativeNaFlexPolicy"]
