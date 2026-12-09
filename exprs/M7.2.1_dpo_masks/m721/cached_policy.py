# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Complete frozen M4.9 prefixes with trainable encoder tails and mask head.

Registered state contains only the head, original vision blocks six/seven,
and final four SO400M text blocks plus normalization. Frozen cache producers
stay outside the registered tree and on CPU until explicitly requested.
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
    NaFlexVisionEncoder,
    NaFlexVisionInputs,
    PrunerHead,
    QueryStates,
    Siglip2TextEncoder,
    Siglip2TextPrefix,
    Siglip2TextTail,
    TextFeatures,
    tokenize_prompt,
    VisionFeatures,
)
from stove.pruner._backbones import NaFlexVisionTail
from stove.pruner._blocks import PatchBlock
from stove.qformer import set_qformer_dropout
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
    CheckpointImpl,
)
from transformers import PreTrainedTokenizerBase

from .features import CachedFeatures

# SigLIP2 NaFlex tokenizes on a 16-pixel grid, so the encoder input is always
# exactly ``16 * group`` pixels per axis whichever view produced the frames.
NAFLEX_PATCH_PX: int = 16


def _checkpoint_blocks(blocks: nn.ModuleList | nn.ModuleDict) -> int:
    """Wrap live attention blocks without changing their canonical state keys.

    Args:
        blocks (nn.ModuleList | nn.ModuleDict): Live attention blocks.

    Returns:
        int: Number of checkpointed blocks.
    """
    for key, block in list(blocks.named_children()):
        wrapped: nn.Module = checkpoint_wrapper(
            block, checkpoint_impl=CheckpointImpl.NO_REENTRANT, preserve_rng_state=False
        )
        if isinstance(blocks, nn.ModuleDict):
            blocks[key] = wrapped
        else:
            blocks[int(key)] = wrapped
    return len(blocks)


def _grid_geometry(grid_thw: torch.Tensor) -> tuple[int, int, int]:
    """Validate the raw grid and return temporal/spatial action dimensions.

    Args:
        grid_thw (torch.Tensor): Integer raw patch grid ``(1,3)``.

    Returns:
        tuple[int, int, int]: Cube count, group rows, group columns.

    Raises:
        ValueError: Grid shape, dtype, or dimensions are invalid.
        RuntimeError: The encoder patch grid exceeds NaFlex capacity.
    """
    if tuple(grid_thw.shape) != (1, 3) or grid_thw.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise ValueError("M4.9 grid_thw must be integer (1,3)")
    cubes: int = int(grid_thw[0, 0].item())
    raw_h: int = int(grid_thw[0, 1].item())
    raw_w: int = int(grid_thw[0, 2].item())
    if cubes <= 0 or raw_h <= 0 or raw_w <= 0 or raw_h % 2 or raw_w % 2:
        raise ValueError("M4.9 grid values must be positive with even H/W")
    group_h: int = raw_h // 2
    group_w: int = raw_w // 2
    if group_h * group_w > NAFLEX_MAX_PATCHES:
        raise RuntimeError("native NaFlex grid exceeds the export patch limit")
    return cubes, group_h, group_w


class CachedNaFlexPolicy(nn.Module):
    """Train the selected M4.9 head, two vision blocks, and four text blocks.

    Attributes:
        head (PrunerHead): Selected head, including the SO400M text adapter.
        vision_tail (NaFlexVisionTail): Original vision blocks six and seven.
        text_tail (Siglip2TextTail): Text blocks 23--26 and terminal norm.
        tokenizer (PreTrainedTokenizerBase): Pinned SO400M tokenizer.
        frame_batch_size (int): Maximum live vision/head frame batch.
        model_sha256 (str): Initial Stage-1 policy digest.
        activation_checkpointed_blocks (int): Number of recomputed live blocks.
    """

    def __init__(self, device: torch.device, *, frame_batch_size: int) -> None:
        """Partition the authenticated model without copying any parameter.

        Args:
            device (torch.device): Device for live modules and explicit producers.
            frame_batch_size (int): Positive frame batch cap.

        Returns:
            None.

        Raises:
            ValueError: Frame cap or authenticated tower layout is invalid.
            RuntimeError: Head dropout cannot be disabled.
        """
        super().__init__()
        if isinstance(frame_batch_size, bool) or frame_batch_size <= 0:
            raise ValueError("frame_batch_size must be positive")
        loaded: LoadedReferenceModel = load_reference_model()
        # Move only the live registered tree to CUDA after splitting. Keeping
        # frozen prefix weights on the host saves optimizer-training GPU memory.
        loaded.model.to(device="cpu", dtype=torch.float32).requires_grad_(False).eval()
        vision: NaFlexVisionEncoder = cast(
            NaFlexVisionEncoder, loaded.model.vision_encoder
        )
        text: Siglip2TextEncoder = cast(Siglip2TextEncoder, loaded.model.text_encoder)
        if not isinstance(vision, NaFlexVisionEncoder) or not isinstance(
            text, Siglip2TextEncoder
        ):
            raise ValueError("cached M4.9 policy requires the native matched towers")
        text_layers: nn.ModuleList = cast(
            nn.ModuleList, getattr(text.encoder, "layers")
        )
        if len(text_layers) != 27:
            raise ValueError(
                "cached M4.9 policy requires 23 plus four SO400M text blocks"
            )
        self.head: PrunerHead = loaded.model.head
        self.vision_tail: NaFlexVisionTail = NaFlexVisionTail(vision)
        self.text_tail: Siglip2TextTail = Siglip2TextTail(text)
        text_prefix: Siglip2TextPrefix = Siglip2TextPrefix(text)
        # Tail views already own the original suffix objects; the producer must
        # discard those suffix references before being retained outside the tree.
        vision.layers = nn.ModuleList(list(vision.layers)[:6])
        vision.depth = 6
        vision.requires_grad_(False).eval()
        text_prefix.requires_grad_(False).eval()
        object.__setattr__(self, "_vision_prefix", vision)
        object.__setattr__(self, "_text_prefix", text_prefix)
        self.requires_grad_(True).to(device=device, dtype=torch.float32)
        if set_qformer_dropout(self, 0.0) <= 0:
            raise RuntimeError("M4.9 policy exposes no configurable dropout")
        for module in self.modules():
            # HF SigLIP2 attention stores its dropout as a scalar, unlike nn.Dropout.
            if isinstance(getattr(module, "dropout", None), (float, int)):
                setattr(module, "dropout", 0.0)
        self.tokenizer: PreTrainedTokenizerBase = loaded.tokenizer
        self.frame_batch_size: int = frame_batch_size
        self.model_sha256: str = loaded.model_sha256
        self._device: torch.device = torch.device(device)
        # Every M7.2 native grid is fitted exactly, and cache authentication
        # checks all-real masks on CPU before device transfer. Avoid a CUDA
        # scalar synchronization in each PSA block and checkpoint recompute.
        for block in self.head.patch_blocks:
            cast(PatchBlock, block).assume_no_patch_padding = True
        self.activation_checkpointed_blocks: int = sum(
            _checkpoint_blocks(blocks)
            for blocks in (
                self.head.prompt_blocks,
                self.head.patch_blocks,
                self.vision_tail.layers,
                self.text_tail.layers,
            )
        )
        self.train()

    @property
    def vision_prefix(self) -> NaFlexVisionEncoder:
        """Return the frozen unregistered six-block vision producer.

        Returns:
            NaFlexVisionEncoder: Embeddings and original blocks zero through five.
        """
        return cast(
            NaFlexVisionEncoder, object.__getattribute__(self, "_vision_prefix")
        )

    @property
    def text_prefix(self) -> Siglip2TextPrefix:
        """Return the frozen unregistered 23-block SO400M text producer.

        Returns:
            Siglip2TextPrefix: Embeddings and original blocks zero through 22.
        """
        return cast(Siglip2TextPrefix, object.__getattribute__(self, "_text_prefix"))

    def train(self, mode: bool = True) -> CachedNaFlexPolicy:
        """Change live-module mode while keeping both frozen producers in eval.

        Args:
            mode (bool): Requested live-module training behavior.

        Returns:
            CachedNaFlexPolicy: This policy.
        """
        super().train(mode)
        self.vision_prefix.eval()
        self.text_prefix.eval()
        return self

    def encode_vision_prefix(
        self, frames_uint8_thwc: torch.Tensor, grid_thw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode exact fitted frames to detached block-six residuals.

        Use no_grad, because ordinary cached tensors are saved by live tails
        during backward. Keep FP32 residuals rather than rounding this earlier
        cache cut to BF16, which would alter the original full-tower forward.

        Two frame geometries reach this producer, both selected by ``grid_thw``
        alone. The ``qwen_nearest32_half`` view supplies Qwen-fitted frames at
        ``32 * group`` pixels per axis and is halved here. The
        ``naflex_native_capped`` view supplies frames already fitted to
        ``16 * group`` pixels by the dataset's Pillow resize, so it passes
        through untouched.

        Args:
            frames_uint8_thwc (torch.Tensor): Fitted RGB frames ``(F,H,W,3)``.
            grid_thw (torch.Tensor): Raw patch grid ``(1,3)``.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Prefix ``(F,P,768)``,
                bool mask ``(F,P)``, and integer shapes ``(F,2)``.

        Raises:
            ValueError: Frames do not align with the raw grid.
        """
        cubes: int
        group_h: int
        group_w: int
        cubes, group_h, group_w = _grid_geometry(grid_thw)
        encoder_size: tuple[int, int] = (
            group_h * NAFLEX_PATCH_PX,
            group_w * NAFLEX_PATCH_PX,
        )
        qwen_size: tuple[int, int] = (
            group_h * QWEN_GROUP_PX,
            group_w * QWEN_GROUP_PX,
        )
        frame_size: tuple[int, ...] = tuple(frames_uint8_thwc.shape[1:3])
        if (
            frames_uint8_thwc.dtype != torch.uint8
            or frames_uint8_thwc.ndim != 4
            or int(frames_uint8_thwc.shape[0]) != 2 * cubes
            or int(frames_uint8_thwc.shape[3]) != 3
            or frame_size not in (encoder_size, qwen_size)
        ):
            raise ValueError("M4.9 frames must be aligned uint8 (F,H,W,3)")
        self.vision_prefix.to(self._device).eval()
        chunks: list[VisionFeatures] = []
        with torch.no_grad(), torch.autocast(
            self._device.type, dtype=torch.bfloat16, enabled=self._device.type == "cuda"
        ):
            for frames in frames_uint8_thwc.split(self.frame_batch_size):
                with torch.autocast(self._device.type, enabled=False):
                    device_frames: torch.Tensor = (
                        frames.permute(0, 3, 1, 2)
                        .contiguous()
                        .to(self._device, non_blocking=True)  # (B,3,H,W)
                    )
                    model_frames: torch.Tensor = (  # (B,3,16*gh,16*gw)
                        device_frames
                        if frame_size == encoder_size
                        else resize_uint8_bilinear(device_frames, encoder_size)
                    )
                inputs: NaFlexVisionInputs = cast(
                    NaFlexVisionInputs, vision_inputs_from_uint8(model_frames, "naflex")
                )
                chunks.append(self.vision_prefix(inputs))
        hidden: torch.Tensor = torch.cat(
            [chunk.hidden for chunk in chunks]
        ).detach()  # (F,P,768)
        mask: torch.Tensor = torch.cat(
            [chunk.attention_mask for chunk in chunks]
        )  # (F,P)
        shapes: torch.Tensor = torch.cat(
            [chunk.spatial_shapes for chunk in chunks]
        )  # (F,2)
        return hidden, mask, shapes

    def encode_text_prefix(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a prompt to frozen residuals in independent 64-token chunks.

        Args:
            prompt (str): Complete scorer prompt bound by the cache.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Prefix ``(1,C*64,1152)`` and
                bool valid-token mask ``(1,C*64)``.
        """
        self.text_prefix.to(self._device).eval()
        token_ids: torch.Tensor  # (C,64)
        token_mask: torch.Tensor  # (C,64)
        token_ids, token_mask = tokenize_prompt(self.tokenizer, prompt)
        input_ids: torch.Tensor = token_ids.unsqueeze(0).to(self._device)  # (1,C,64)
        attention_mask: torch.Tensor = token_mask.unsqueeze(0).to(
            self._device
        )  # (1,C,64)
        with torch.no_grad(), torch.autocast(
            self._device.type, dtype=torch.bfloat16, enabled=self._device.type == "cuda"
        ):
            features: TextFeatures = encode_chunked_text(
                self.text_prefix, input_ids, attention_mask
            )
        return features.hidden.detach(), features.attention_mask

    def encode_frozen_features(
        self, frames_uint8_thwc: torch.Tensor, prompt: str, grid_thw: torch.Tensor
    ) -> CachedFeatures:
        """Compose producer-only calls into one detached prefix record.

        Args:
            frames_uint8_thwc (torch.Tensor): Raw frames ``(F,H,W,3)``.
            prompt (str): Complete scorer prompt.
            grid_thw (torch.Tensor): Raw patch grid ``(1,3)``.

        Returns:
            CachedFeatures: Detached prefixes and exact action geometry.
        """
        vision: torch.Tensor  # (F,P,768)
        patch_mask: torch.Tensor  # (F,P)
        shapes: torch.Tensor  # (F,2)
        vision, patch_mask, shapes = self.encode_vision_prefix(
            frames_uint8_thwc, grid_thw
        )
        text: torch.Tensor  # (1,C*64,1152)
        text_mask: torch.Tensor  # (1,C*64)
        text, text_mask = self.encode_text_prefix(prompt)
        return CachedFeatures(
            vision, patch_mask, shapes, text, text_mask, grid_thw.detach()
        )

    def forward_cached(self, features: CachedFeatures) -> torch.Tensor:
        """Run live suffixes and head without accessing either frozen producer.

        Args:
            features (CachedFeatures): Authenticated frozen prefix tensors.

        Returns:
            torch.Tensor: FP32 Bernoulli logits ``(L,gh,gw)``.

        Raises:
            ValueError: Prefix shapes or masks disagree with the action grid.
        """
        cubes: int
        group_h: int
        group_w: int
        cubes, group_h, group_w = _grid_geometry(features.grid_thw)
        patch_count: int = group_h * group_w
        if (
            features.vision_prefix.ndim != 3
            or features.vision_prefix.dtype != torch.float32
            or tuple(features.vision_prefix.shape[:2]) != (2 * cubes, patch_count)
            or tuple(features.patch_mask.shape) != (2 * cubes, patch_count)
            or features.patch_mask.dtype != torch.bool
            or tuple(features.spatial_shapes.shape) != (2 * cubes, 2)
            or features.spatial_shapes.dtype != torch.int64
            or features.text_prefix.ndim != 3
            or features.text_prefix.dtype != torch.float32
            or features.text_prefix.shape[0] != 1
            or features.text_prefix.shape[1] % 64
            or not 64 <= features.text_prefix.shape[1] <= 16 * 64
            or tuple(features.text_attention_mask.shape)
            != tuple(features.text_prefix.shape[:2])
            or features.text_attention_mask.dtype != torch.bool
        ):
            raise ValueError(
                "M4.9 cached prefix shapes or masks differ from the action grid"
            )
        # Production cache validation does this on CPU before Trainer transfers
        # a batch. Keep the direct CPU API equally strict without adding a GPU
        # scalar read to every train step.
        if features.patch_mask.device.type == "cpu" and not bool(
            features.patch_mask.all()
        ):
            raise ValueError("cached M4.9 spatial attention requires all-real patches")
        prefix: torch.Tensor = features.vision_prefix.detach().to(
            self._device, non_blocking=True
        )  # (F,P,768)
        patch_mask: torch.Tensor = features.patch_mask.to(
            self._device, non_blocking=True
        )  # (F,P)
        shapes: torch.Tensor = features.spatial_shapes.to(
            self._device, non_blocking=True
        )  # (F,2)
        text_prefix: torch.Tensor = features.text_prefix.detach().to(
            self._device, non_blocking=True
        )  # (1,C*64,1152)
        text_mask: torch.Tensor = features.text_attention_mask.to(
            self._device, non_blocking=True
        )  # (1,C*64)
        outputs: list[torch.Tensor] = []
        with torch.autocast(
            self._device.type, dtype=torch.bfloat16, enabled=self._device.type == "cuda"
        ):
            text: torch.Tensor = self.text_tail(text_prefix, text_mask)  # (1,C*64,1152)
            query: QueryStates = self.head.encode_query(TextFeatures(text, text_mask))
            for start in range(0, 2 * cubes, self.frame_batch_size):
                stop: int = min(start + self.frame_batch_size, 2 * cubes)
                hidden: torch.Tensor = self.vision_tail(
                    prefix[start:stop], patch_mask[start:stop]
                )  # (B,P,768)
                vision: VisionFeatures = VisionFeatures(
                    hidden, patch_mask[start:stop], shapes[start:stop]
                )
                logits: torch.Tensor = self.head.score_from_query(
                    vision, query
                ).float()  # (B,P)
                outputs.append(logits)
        per_frame: torch.Tensor = torch.cat(outputs).reshape(
            2 * cubes, group_h, group_w
        )  # (F,gh,gw)
        return pool_frame_pairs(per_frame, frame_pool="mean")

    def forward(
        self, frames_uint8_thwc: torch.Tensor, prompt: str, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """Support explicit raw validation through temporary frozen prefixes.

        Args:
            frames_uint8_thwc (torch.Tensor): Raw RGB frames ``(F,H,W,3)``.
            prompt (str): Complete scorer prompt.
            grid_thw (torch.Tensor): Raw patch grid ``(1,3)``.

        Returns:
            torch.Tensor: Live Bernoulli logits ``(L,gh,gw)``.
        """
        return self.forward_cached(
            self.encode_frozen_features(frames_uint8_thwc, prompt, grid_thw)
        )


__all__: list[str] = ["CachedNaFlexPolicy"]
