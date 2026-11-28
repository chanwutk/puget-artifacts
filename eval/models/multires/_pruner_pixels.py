"""Prepare half-resolution SigLIP2 NaFlex inputs on the GPU."""

from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

from .patchify import apply_resize_ops_gpu

_NAFLEX_PATCH_PX = 16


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
