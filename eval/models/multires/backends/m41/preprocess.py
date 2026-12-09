# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""GPU preprocessing primitives for the M4.1 deployment backend.

The clean :mod:`stove.pruner` model deliberately consumes already-prepared
tensors.  Training keeps its Pillow-based preprocessing as the authoritative
data contract, while deployment uses these tensor-native helpers to avoid a
per-frame Pillow resize/crop/normalize loop.  Pillow images are materialized
only once for the host-to-device transfer; resize, tiling, normalization, and
NaFlex patch packing then remain on the selected torch device.

The resize helper follows the repository's established GPU approximation to
Pillow bilinear: antialiased PyTorch bilinear followed by a round-and-clamp back
to the uint8 domain.  Quantizing after every resize is important for
NaFlex-128, whose contract has two distinct resize boundaries.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from stove.pruner import (
    GlobalTileGeometry,
    NaFlexVisionInputs,
    Patch32VisionInputs,
    PrunerInputRoute,
    VisionInputs,
)

from eval.models.multires.patchify import apply_resize_ops_gpu

# SigLIP2 NaFlex flattens one 16x16 RGB patch to 16 * 16 * 3 values.
_NAFLEX_PATCH_PX: int = 16
# Both fixed deployment routes receive a 256x256 image before model-specific
# preparation; NaFlex-128 applies its second resize inside this module.
_FIXED_INPUT_PX: int = 256

__all__: list[str] = [
    "resize_uint8_bilinear",
    "stage_rgb_frames",
    "tile_frames_uint8",
    "vision_inputs_from_uint8",
]


def _validate_nchw_uint8(images: torch.Tensor) -> tuple[int, int, int]:
    """Validate a non-empty NCHW RGB uint8 image batch.

    Args:
        images (torch.Tensor): Candidate image tensor shaped ``(B, 3, H, W)``.

    Returns:
        tuple[int, int, int]: Batch size, height, and width.

    Raises:
        ValueError: The batch rank, channel count, dimensions, or dtype is
            incompatible with the deployment preprocessing contract.
    """
    if images.ndim != 4 or int(images.shape[1]) != 3:
        raise ValueError(
            "M4.1 GPU preprocessing expects images shaped (B,3,H,W); "
            f"got {tuple(images.shape)}"
        )
    batch_size: int = int(images.shape[0])
    height: int = int(images.shape[2])
    width: int = int(images.shape[3])
    if batch_size < 1 or height < 1 or width < 1:
        raise ValueError("M4.1 GPU preprocessing requires non-empty images")
    if images.dtype != torch.uint8:
        raise ValueError(
            f"M4.1 GPU preprocessing expects uint8 pixels; got {images.dtype}"
        )
    return batch_size, height, width


def stage_rgb_frames(
    frames: Sequence[Image.Image],
    device: torch.device,
    *,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Materialize uniform RGB Pillow frames once as device-resident uint8.

    Host staging is chunked so a high-resolution clip does not require a second
    full-size NumPy copy.  The returned tensor is contiguous NCHW; callers can
    retain it while preparing several scorer chunks without another upload.
    No resize, normalization, or color conversion occurs here.

    Args:
        frames (Sequence[Image.Image]): Non-empty, uniformly sized RGB frames.
        device (torch.device): Destination torch device.
        chunk_size (int): Maximum Pillow frames materialized in one NumPy batch.

    Returns:
        torch.Tensor: Contiguous uint8 pixels shaped ``(F, 3, H, W)`` on
        ``device``.

    Raises:
        ValueError: The input is empty, ``chunk_size`` is invalid, or frames do
            not share one positive RGB geometry.
    """
    frame_list: list[Image.Image] = list(frames)
    if not frame_list:
        raise ValueError("cannot stage an empty M4.1 frame sequence")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive; got {chunk_size}")

    first: Image.Image = frame_list[0]
    if first.mode != "RGB":
        raise ValueError("M4.1 deployment frames must already be RGB")
    width: int = int(first.width)
    height: int = int(first.height)
    if width <= 0 or height <= 0:
        raise ValueError("M4.1 deployment frames must have positive dimensions")
    for frame in frame_list:
        if frame.mode != "RGB":
            raise ValueError("M4.1 deployment frames must already be RGB")
        if frame.size != (width, height):
            raise ValueError("M4.1 deployment frames must share one geometry")

    staged: torch.Tensor = torch.empty(  # (F, 3, H, W) uint8
        (len(frame_list), 3, height, width),
        dtype=torch.uint8,
        device=device,
    )
    for start in range(0, len(frame_list), chunk_size):
        stop: int = min(start + chunk_size, len(frame_list))
        batch_array: NDArray[np.uint8] = np.stack(  # (b, H, W, 3) uint8
            [np.asarray(frame, dtype=np.uint8) for frame in frame_list[start:stop]],
            axis=0,
        )
        host_batch: torch.Tensor = torch.from_numpy(batch_array)  # (b, H, W, 3)
        host_nchw: torch.Tensor = host_batch.permute(0, 3, 1, 2)  # (b, 3, H, W)
        staged[start:stop].copy_(
            host_nchw,
            non_blocking=device.type == "cuda",
        )
    return staged


def resize_uint8_bilinear(
    images: torch.Tensor,
    target_hw: tuple[int, int],
) -> torch.Tensor:
    """Resize a uint8 NCHW batch with the M2.4 GPU Pillow-parity policy.

    PyTorch's antialiased bilinear kernel is followed by rounding and clamping
    at the uint8 boundary.  This keeps each resize step within one uint8 level
    of Pillow in the supported deployment geometries and prevents fractional
    pixels from leaking across a later NaFlex-128 resize.

    Args:
        images (torch.Tensor): Device-resident uint8 RGB batch ``(B, 3, H, W)``.
        target_hw (tuple[int, int]): Positive output ``(height, width)``.

    Returns:
        torch.Tensor: Contiguous uint8 RGB batch ``(B, 3, target_h, target_w)``
        on the input device.  If the dimensions already agree, the original
        tensor is returned without allocation.

    Raises:
        ValueError: The input tensor or target dimensions are invalid.
    """
    _batch_size: int
    source_height: int
    source_width: int
    _batch_size, source_height, source_width = _validate_nchw_uint8(images)
    target_height: int = int(target_hw[0])
    target_width: int = int(target_hw[1])
    if target_height <= 0 or target_width <= 0:
        raise ValueError(f"resize target must be positive; got {target_hw}")
    if (source_height, source_width) == (target_height, target_width):
        return images

    float_images: torch.Tensor = images.float()  # (B, 3, H, W), raw [0, 255]
    resized: torch.Tensor = apply_resize_ops_gpu(  # (B, 3, target_h, target_w)
        float_images,
        [("resize", (target_width, target_height))],
        pil_parity=True,
    )
    return resized.to(dtype=torch.uint8).contiguous()


def tile_frames_uint8(
    frames: torch.Tensor,
    *,
    tile_px: int = _FIXED_INPUT_PX,
) -> torch.Tensor:
    """Split an exact tile canvas into frame-major, row-major tiles.

    The operation is tensor-only and does not crop through Pillow.  Spatial
    dimensions must already be exact multiples of ``tile_px``; stretching is a
    separate, explicit call to :func:`resize_uint8_bilinear`.

    Args:
        frames (torch.Tensor): Device-resident uint8 RGB frames ``(F, 3, H, W)``.
        tile_px (int): Positive square tile side. Defaults to 256.

    Returns:
        torch.Tensor: Contiguous uint8 tiles shaped
        ``(F * H/tile_px * W/tile_px, 3, tile_px, tile_px)``. Ordering is frame,
        tile row, then tile column.

    Raises:
        ValueError: The input is invalid, ``tile_px`` is non-positive, or a
            spatial dimension is not divisible by the tile side.
    """
    frame_count: int
    height: int
    width: int
    frame_count, height, width = _validate_nchw_uint8(frames)
    if tile_px <= 0:
        raise ValueError(f"tile_px must be positive; got {tile_px}")
    if height % tile_px != 0 or width % tile_px != 0:
        raise ValueError(
            "tile canvas dimensions must be divisible by tile_px; "
            f"got {height}x{width} with tile_px={tile_px}"
        )
    tile_rows: int = height // tile_px
    tile_columns: int = width // tile_px
    tiles: torch.Tensor = (  # (F*tile_rows*tile_columns, 3, tile_px, tile_px)
        frames.reshape(frame_count, 3, tile_rows, tile_px, tile_columns, tile_px)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(frame_count * tile_rows * tile_columns, 3, tile_px, tile_px)
        .contiguous()
    )
    return tiles


def _normalize_siglip2_uint8(images: torch.Tensor) -> torch.Tensor:
    """Apply the exact M4.1 SigLIP2 normalization operation order.

    Args:
        images (torch.Tensor): Valid uint8 NCHW RGB images.

    Returns:
        torch.Tensor: Contiguous FP32 images in the SigLIP2 ``[-1, 1]`` domain.
    """
    _validate_nchw_uint8(images)
    normalized: torch.Tensor = images.float()  # (B, 3, H, W)
    return normalized.div_(255.0).sub_(0.5).div_(0.5).contiguous()


def _pack_naflex_batch(images: torch.Tensor) -> torch.Tensor:
    """Pack normalized NCHW images in Hugging Face NaFlex patch order.

    Args:
        images (torch.Tensor): Normalized FP32 images shaped ``(B, 3, H, W)``
            with both spatial dimensions divisible by 16.

    Returns:
        torch.Tensor: Contiguous packed pixels shaped ``(B, H/16*W/16, 768)``.

    Raises:
        ValueError: The tensor shape or spatial divisibility is invalid.
    """
    if images.ndim != 4 or int(images.shape[1]) != 3:
        raise ValueError(
            f"NaFlex packing expects images shaped (B,3,H,W); got {tuple(images.shape)}"
        )
    batch_size: int = int(images.shape[0])
    height: int = int(images.shape[2])
    width: int = int(images.shape[3])
    if batch_size < 1 or height % _NAFLEX_PATCH_PX or width % _NAFLEX_PATCH_PX:
        raise ValueError("NaFlex image dimensions must be non-empty multiples of 16")
    grid_height: int = height // _NAFLEX_PATCH_PX
    grid_width: int = width // _NAFLEX_PATCH_PX
    packed: torch.Tensor = (  # (B, grid_height*grid_width, 16*16*3)
        images.reshape(
            batch_size,
            3,
            grid_height,
            _NAFLEX_PATCH_PX,
            grid_width,
            _NAFLEX_PATCH_PX,
        )
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(
            batch_size,
            grid_height * grid_width,
            _NAFLEX_PATCH_PX * _NAFLEX_PATCH_PX * 3,
        )
        .contiguous()
    )
    return packed


def vision_inputs_from_uint8(
    images: torch.Tensor,
    route: PrunerInputRoute,
    *,
    global_tile_geometry: GlobalTileGeometry | None = None,
) -> VisionInputs:
    """Build one device-resident M4.1 vision-input batch.

    Patch32 consumes 256x256 images directly.  NaFlex-128 also receives
    256x256 deployment tiles, performs its separately quantized 128x128 resize,
    and then packs an 8x8 Patch16 grid.  Native NaFlex accepts any uniform
    16-divisible geometry and packs it without an automatic resize.

    Args:
        images (torch.Tensor): Device-resident uint8 RGB images ``(B, 3, H, W)``.
        route (PrunerInputRoute): ``"patch32"``, ``"naflex_128"``, or
            ``"naflex"``.
        global_tile_geometry (GlobalTileGeometry | None): Optional transformed-
            canvas grid and tile indices required by a global-position export.

    Returns:
        VisionInputs: Typed, FP32, device-resident model inputs with masks and
        spatial shapes already constructed for NaFlex.

    Raises:
        ValueError: The route is unsupported or its image geometry is invalid.
    """
    batch_size: int
    height: int
    width: int
    batch_size, height, width = _validate_nchw_uint8(images)
    if route == "patch32":
        if (height, width) != (_FIXED_INPUT_PX, _FIXED_INPUT_PX):
            raise ValueError("Patch32 inputs must have shape (B,3,256,256)")
        patch32_pixels: torch.Tensor = _normalize_siglip2_uint8(  # (B, 3, 256, 256)
            images
        )
        return Patch32VisionInputs(
            pixel_values=patch32_pixels,
            global_tile_geometry=global_tile_geometry,
        )

    naflex_images: torch.Tensor  # (B, 3, Hn, Wn) uint8
    if route == "naflex_128":
        if (height, width) != (_FIXED_INPUT_PX, _FIXED_INPUT_PX):
            raise ValueError("NaFlex-128 source tiles must have shape (B,3,256,256)")
        naflex_images = resize_uint8_bilinear(images, (128, 128))
    elif route == "naflex":
        if height % _NAFLEX_PATCH_PX or width % _NAFLEX_PATCH_PX:
            raise ValueError("native NaFlex dimensions must be multiples of 16")
        naflex_images = images
    else:
        raise ValueError(f"unknown M4.1 vision route: {route!r}")

    normalized: torch.Tensor = _normalize_siglip2_uint8(naflex_images)  # (B, 3, Hn, Wn)
    grid_height: int = int(normalized.shape[2]) // _NAFLEX_PATCH_PX
    grid_width: int = int(normalized.shape[3]) // _NAFLEX_PATCH_PX
    packed: torch.Tensor = _pack_naflex_batch(normalized)  # (B, P, 768)
    patch_count: int = grid_height * grid_width
    patch_mask: torch.Tensor = torch.ones(  # (B, P)
        (batch_size, patch_count),
        dtype=torch.bool,
        device=images.device,
    )
    spatial_shapes: torch.Tensor = torch.empty(  # (B, 2)
        (batch_size, 2),
        dtype=torch.long,
        device=images.device,
    )
    spatial_shapes[:, 0] = grid_height
    spatial_shapes[:, 1] = grid_width
    return NaFlexVisionInputs(
        pixel_values=packed,
        pixel_attention_mask=patch_mask,
        spatial_shapes=spatial_shapes,
        global_tile_geometry=global_tile_geometry,
    )
