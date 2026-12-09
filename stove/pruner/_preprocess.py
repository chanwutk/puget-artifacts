# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Prepare text and image inputs for clean-pruner inference.

The helpers preserve the preprocessing contracts used to train the M4.1
pruners while keeping deployment code independent of experiment modules.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import cast, Literal, TypeAlias

import numpy as np
import torch
from PIL import Image

from ._types import (
    GlobalTileGeometry,
    NaFlexVisionInputs,
    Patch32VisionInputs,
    VisionInputs,
)

# M4.1 supports one fixed-image route and two input geometries for NaFlex.
PrunerInputRoute: TypeAlias = Literal["patch32", "naflex", "naflex_128"]

# A change in any literal must invalidate already exported encoded features.
PREPROCESSING_CONTRACT: str = (
    "m41-preprocess-v2:exif-transpose:rgb:pil-bilinear:half-open-crop:"
    "siglip2-mean-.5-std-.5:no-auto-resize:naflex-hwc-patch16:chunk64x16"
)

# NaFlex-128 adds exactly one post-view resize to the shared base contract.
NAFLEX_128_PREPROCESSING_CONTRACT: str = (
    PREPROCESSING_CONTRACT + ":naflex128:post-view-pil-bilinear-128x128"
)


@dataclass(frozen=True, slots=True)
class CropBox:
    """Describe integer half-open crop coordinates.

    The NaFlex whole-frame recipe never crops, but retaining the complete view
    contract keeps its output compatible with the M4.0 geometry recipe.

    Attributes:
        top (int): Inclusive row origin.
        left (int): Inclusive column origin.
        bottom (int): Exclusive row end.
        right (int): Exclusive column end.
    """

    top: int
    left: int
    bottom: int
    right: int

    @property
    def height(self) -> int:
        """Return the crop height.

        Returns:
            int: Number of rows.
        """
        return self.bottom - self.top

    @property
    def width(self) -> int:
        """Return the crop width.

        Returns:
            int: Number of columns.
        """
        return self.right - self.left


@dataclass(frozen=True, slots=True)
class ViewRecipe:
    """Describe a complete resize and optional crop operation.

    Attributes:
        resize_height (int): Height after resizing and before cropping.
        resize_width (int): Width after resizing and before cropping.
        crop (CropBox | None): Optional crop in resized coordinates.
        grid_height (int): Output scorer-token rows.
        grid_width (int): Output scorer-token columns.
        interpolation (str): RGB interpolation contract.
    """

    resize_height: int
    resize_width: int
    crop: CropBox | None
    grid_height: int
    grid_width: int
    interpolation: str = "pil_bilinear"

    @property
    def output_size(self) -> tuple[int, int]:
        """Return the final height and width.

        Returns:
            tuple[int, int]: Final image dimensions as ``(height, width)``.
        """
        if self.crop is None:
            return self.resize_height, self.resize_width
        return self.crop.height, self.crop.width


@dataclass(frozen=True, slots=True)
class NaFlexRecipe:
    """Hold a NaFlex whole-image recipe and diagnostic metadata.

    Attributes:
        view (ViewRecipe): Executable whole-image resize.
        requested_cap (int): User-requested patch cap.
        selected_cap (int): Memory-approved cap used by the recipe.
        native_patch_area (float): Continuous source patch area.
        scale (float): Selected spatial resize scale.
        bucket (str): Resize-policy branch label.
    """

    view: ViewRecipe
    requested_cap: int
    selected_cap: int
    native_patch_area: float
    scale: float
    bucket: str


def preprocessing_contract(route: PrunerInputRoute | None = None) -> str:
    """Return the external preprocessing contract for one input route.

    Args:
        route (PrunerInputRoute | None): Input route, or ``None`` for the base
            Patch32/native-NaFlex contract.

    Returns:
        str: Immutable preprocessing contract text.
    """
    if route == "naflex_128":
        return NAFLEX_128_PREPROCESSING_CONTRACT
    return PREPROCESSING_CONTRACT


def preprocessing_digest(route: PrunerInputRoute | None = None) -> str:
    """Return the route-specific external preprocessing contract digest.

    Args:
        route (PrunerInputRoute | None): Input route, or ``None`` for the base
            Patch32/native-NaFlex contract.

    Returns:
        str: SHA-256 hexadecimal digest.
    """
    contract: str = preprocessing_contract(route)
    return sha256(contract.encode("utf-8")).hexdigest()


def round_half_up(value: float) -> int:
    """Round a non-negative number using ``floor(x + 0.5)``.

    Args:
        value (float): Non-negative finite input.

    Returns:
        int: Rounded result.

    Raises:
        ValueError: The input is negative or non-finite.
    """
    if value < 0.0 or not math.isfinite(value):
        raise ValueError("round_half_up requires a finite non-negative value")
    return math.floor(value + 0.5)


def short_edge_resize(height: int, width: int, edge: int = 256) -> tuple[int, int]:
    """Upscale only when an image axis is below the requested edge.

    This is the exact M4.0 deployment pre-resize used before enumerating
    256-by-256 tiles for the Patch32 and NaFlex-128 routes.

    Args:
        height (int): Source height.
        width (int): Source width.
        edge (int): Minimum shorter edge.

    Returns:
        tuple[int, int]: Resized height and width.

    Raises:
        ValueError: Any dimension is non-positive.
    """
    if min(height, width, edge) <= 0:
        raise ValueError("dimensions and edge must be positive")
    if height >= edge and width >= edge:
        return height, width
    scale: float = edge / min(height, width)
    return round_half_up(height * scale), round_half_up(width * scale)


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
        raise ValueError("M4.1 text contract is fixed at chunk_length=64/max_chunks=16")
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


def collate_vision(
    images: Sequence[torch.Tensor],
    route: PrunerInputRoute,
    *,
    global_tile_geometry: GlobalTileGeometry | None = None,
) -> VisionInputs:
    """Batch normalized Patch32 images or ragged packed NaFlex patches.

    Args:
        images (Sequence[torch.Tensor]): Normalized ``(3, H, W)`` tensors.
        route (PrunerInputRoute): Model input geometry.
        global_tile_geometry (GlobalTileGeometry | None): Optional batched
            locations for global positional embeddings. The encoder performs
            the authoritative geometry validation.

    Returns:
        VisionInputs: Typed model input container.

    Raises:
        ValueError: The input list is empty, the route is unknown, or route
            geometry is invalid.
    """
    if not images:
        raise ValueError("cannot collate an empty image batch")
    if route not in ("patch32", "naflex", "naflex_128"):
        raise ValueError(f"unknown pruner input route: {route!r}")
    if route == "patch32":
        if any(tuple(image.shape) != (3, 256, 256) for image in images):
            raise ValueError("Patch32 inputs must all have shape (3,256,256)")
        pixel_values: torch.Tensor = torch.stack(
            list(images), dim=0
        )  # (B, 3, 256, 256)
        return Patch32VisionInputs(
            pixel_values=pixel_values,
            global_tile_geometry=global_tile_geometry,
        )
    if route == "naflex_128" and any(
        tuple(image.shape) != (3, 128, 128) for image in images
    ):
        raise ValueError("NaFlex-128 inputs must all have shape (3,128,128)")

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
        global_tile_geometry=global_tile_geometry,
    )


def naflex_recipe(
    height: int,
    width: int,
    selected_cap: int = 3_600,
    requested_cap: int = 3_600,
) -> NaFlexRecipe:
    """Choose an aspect-preserving patch16 grid under the M4.0 policy.

    The default cap is the SigLIP2 NaFlex limit used to train the M4.1 native
    route. The recipe applies one resize to the complete frame and never crops
    or tiles it.

    Args:
        height (int): Source height in pixels.
        width (int): Source width in pixels.
        selected_cap (int): Memory-approved maximum patch count.
        requested_cap (int): Original requested cap retained for reporting.

    Returns:
        NaFlexRecipe: Selected dimensions and branch metadata.

    Raises:
        ValueError: Dimensions are below 16, caps are invalid, or no grid fits.
    """
    if height < 16 or width < 16:
        raise ValueError("NaFlex source axes must each contain at least 16 pixels")
    if selected_cap <= 0 or requested_cap < selected_cap:
        raise ValueError("patch caps must be positive and selected <= requested")
    native_area: float = (height / 16.0) * (width / 16.0)
    if native_area > selected_cap:
        target_scale: float = math.sqrt(selected_cap / native_area)
        bucket: str = "downscaled_to_cap"
    elif native_area >= min(1_600, selected_cap) and native_area < selected_cap:
        target_scale = min(math.sqrt(selected_cap / native_area), 1.5)
        bucket = "upscaled_to_cap"
    else:
        target_scale = 1.0
        bucket = (
            "native_at_cap"
            if math.isclose(native_area, float(selected_cap))
            else "native_below_1600"
        )
    target_grid_height: float = target_scale * height / 16.0
    target_grid_width: float = target_scale * width / 16.0
    height_options: tuple[int, ...] = tuple(
        sorted(
            {
                max(1, math.floor(target_grid_height)),
                max(1, math.ceil(target_grid_height)),
            }
        )
    )
    width_options: tuple[int, ...] = tuple(
        sorted(
            {
                max(1, math.floor(target_grid_width)),
                max(1, math.ceil(target_grid_width)),
            }
        )
    )
    candidates: list[tuple[tuple[float, float, int, int, int], int, int]] = []
    source_aspect: float = height / width
    for grid_height in height_options:
        for grid_width in width_options:
            patch_count: int = grid_height * grid_width
            height_scale: float = 16.0 * grid_height / height
            width_scale: float = 16.0 * grid_width / width
            if (
                patch_count > selected_cap
                or max(height_scale, width_scale) > 1.5 + 1e-12
            ):
                continue
            aspect_error: float = abs(
                math.log((grid_height / grid_width) / source_aspect)
            )
            distance: float = (
                (grid_height - target_grid_height) / target_grid_height
            ) ** 2 + ((grid_width - target_grid_width) / target_grid_width) ** 2
            key: tuple[float, float, int, int, int] = (
                aspect_error,
                distance,
                -patch_count,
                grid_height,
                grid_width,
            )
            candidates.append((key, grid_height, grid_width))
    if not candidates:
        raise ValueError(f"no NaFlex grid fits selected cap {selected_cap}")
    candidates.sort(key=lambda item: item[0])
    grid_height: int = candidates[0][1]
    grid_width: int = candidates[0][2]
    applied_scale: float = math.sqrt(
        ((16 * grid_height) * (16 * grid_width)) / (height * width)
    )
    view: ViewRecipe = ViewRecipe(
        resize_height=16 * grid_height,
        resize_width=16 * grid_width,
        crop=None,
        grid_height=grid_height,
        grid_width=grid_width,
    )
    return NaFlexRecipe(
        view=view,
        requested_cap=requested_cap,
        selected_cap=selected_cap,
        native_patch_area=native_area,
        scale=applied_scale,
        bucket=bucket,
    )
