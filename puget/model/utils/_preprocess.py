"""Prepare text and image inputs for clean-pruner inference.

Inputs use the released native NaFlex patch geometry and SigLIP2 text chunks.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import cast

import numpy as np
import torch
from PIL import Image

from ..common._types import NaFlexVisionInputs


def chunk_content_tokens(
    content_token_ids: Sequence[int],
    *,
    eos_token_id: int,
    pad_token_id: int,
    chunk_length: int = 64,
    max_chunks: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the fixed non-overlapping ``chunk64`` text contract.

    Args:
        content_token_ids (Sequence[int]): Complete prompt tokens without
            tokenizer-added special tokens.
        eos_token_id (int): EOS appended independently to every real chunk.
        pad_token_id (int): Right-padding value.
        chunk_length (int): Fixed serialized window length; must be 64.
        max_chunks (int): Maximum real windows; must be 16.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Long IDs and bool mask, each with
            shape ``(C, 64)``.

    Raises:
        ValueError: The fixed contract is changed or content exceeds 1,008
            tokens.
    """
    if chunk_length != 64 or max_chunks != 16:
        raise ValueError("The text input contract is fixed at chunk_length=64/max_chunks=16")
    content_capacity: int = chunk_length - 1
    if len(content_token_ids) > content_capacity * max_chunks:
        raise ValueError("prompt exceeds the 1,008-content-token cap")
    chunks: list[list[int]] = []
    if not content_token_ids:
        chunks.append([])
    else:
        for start in range(0, len(content_token_ids), content_capacity):
            chunks.append(list(content_token_ids[start : start + content_capacity]))
    ids: torch.Tensor = torch.full(
        (len(chunks), chunk_length), pad_token_id, dtype=torch.long
    )  # (C, 64)
    mask: torch.Tensor = torch.zeros(
        (len(chunks), chunk_length), dtype=torch.bool
    )  # (C, 64)
    for row, chunk in enumerate(chunks):
        values: list[int] = chunk + [eos_token_id]
        ids[row, : len(values)] = torch.tensor(values, dtype=torch.long)
        mask[row, : len(values)] = True
    return ids, mask


def tokenize_prompt(tokenizer: object, text: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize once without truncation and apply the fixed chunker.

    Args:
        tokenizer (object): Hugging Face tokenizer exposing ``encode``, EOS,
            and padding IDs.
        text (str): Complete prompt.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Chunked IDs and attention mask.

    Raises:
        AttributeError: The tokenizer does not expose ``encode``.
        RuntimeError: The tokenizer lacks an EOS token ID.
    """
    encode: Callable[..., object] = cast(
        Callable[..., object], getattr(tokenizer, "encode")
    )
    tokens: list[int] = cast(
        list[int], encode(text, add_special_tokens=False, truncation=False)
    )
    eos: int | None = cast(int | None, getattr(tokenizer, "eos_token_id", None))
    pad: int | None = cast(int | None, getattr(tokenizer, "pad_token_id", None))
    if eos is None:
        raise RuntimeError("matched SigLIP2 tokenizer must define eos_token_id")
    if pad is None:
        pad = eos
    return chunk_content_tokens(tokens, eos_token_id=eos, pad_token_id=pad)


def normalized_image_tensor(image: Image.Image) -> torch.Tensor:
    """Convert RGB uint8 pixels to the SigLIP2 ``[-1, 1]`` contract.

    Args:
        image (Image.Image): RGB image.

    Returns:
        torch.Tensor: FP32 normalized tensor with shape ``(3, H, W)``.

    Raises:
        ValueError: The image is not RGB.
    """
    if image.mode != "RGB":
        raise ValueError("SigLIP2 preprocessing requires explicit RGB input")
    array: np.ndarray = np.asarray(image, dtype=np.uint8)  # (H, W, 3)
    tensor: torch.Tensor = (
        torch.from_numpy(array.copy()).permute(2, 0, 1).float()
    )  # (3, H, W)
    return tensor.div_(255.0).sub_(0.5).div_(0.5)


def pack_naflex_patches(image: torch.Tensor) -> torch.Tensor:
    """Pack one normalized image in Hugging Face SigLIP2 row-major order.

    Args:
        image (torch.Tensor): Tensor with shape ``(3, H, W)`` and spatial
            dimensions divisible by 16.

    Returns:
        torch.Tensor: Packed patches with shape ``(H/16*W/16, 768)``.

    Raises:
        ValueError: Shape or divisibility is invalid.
    """
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("NaFlex image must have shape (3,H,W)")
    height: int = int(image.shape[1])
    width: int = int(image.shape[2])
    if height % 16 != 0 or width % 16 != 0:
        raise ValueError("NaFlex input dimensions must be multiples of 16")
    grid_height: int = height // 16
    grid_width: int = width // 16
    # HF convert_image_to_patches flattens pixels in (patch_y, patch_x, channel)
    # order, not PyTorch's default channel-major unfold order.
    patches: torch.Tensor = (
        image.reshape(3, grid_height, 16, grid_width, 16)
        .permute(1, 3, 2, 4, 0)
        .reshape(grid_height * grid_width, 16 * 16 * 3)
    )  # (P, 768)
    return patches


def collate_vision(images: Sequence[torch.Tensor]) -> NaFlexVisionInputs:
    """Batch normalized images as ragged NaFlex patches."""
    if not images:
        raise ValueError("cannot collate an empty image batch")

    packed: list[torch.Tensor] = [pack_naflex_patches(image) for image in images]
    lengths: list[int] = [int(item.shape[0]) for item in packed]
    maximum: int = max(lengths)
    pixel_values = torch.zeros(
        (len(images), maximum, 768), dtype=images[0].dtype
    )  # (B, P_max, 768)
    pixel_mask: torch.Tensor = torch.zeros(
        (len(images), maximum), dtype=torch.bool
    )  # (B, P_max)
    shapes: torch.Tensor = torch.empty((len(images), 2), dtype=torch.long)  # (B, 2)
    for index, (image, item) in enumerate(zip(images, packed, strict=True)):
        length: int = lengths[index]
        pixel_values[index, :length] = item
        pixel_mask[index, :length] = True
        shapes[index] = torch.tensor(
            [int(image.shape[1]) // 16, int(image.shape[2]) // 16], dtype=torch.long
        )
    return NaFlexVisionInputs(
        pixel_values=pixel_values,
        pixel_attention_mask=pixel_mask,
        spatial_shapes=shapes,
    )
