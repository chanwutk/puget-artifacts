# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Source-mask decoding and canonical-category union operations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from .geometry import BoolMask
from .records import MaskRef


def _polygon_mask(
    points: tuple[tuple[float, float], ...], height: int, width: int
) -> BoolMask:
    """Rasterize one COCO/LVIS-style polygon with Pillow.

    Args:
        points (tuple[tuple[float, float], ...]): Ordered ``(x, y)`` vertices.
        height (int): Canvas height.
        width (int): Canvas width.

    Returns:
        BoolMask: Binary mask shaped ``(height, width)``.
    """
    canvas: Image.Image = Image.new("L", (width, height), color=0)
    drawer: ImageDraw.ImageDraw = ImageDraw.Draw(canvas)
    drawer.polygon(points, fill=1, outline=1)
    mask: BoolMask = np.asarray(canvas, dtype=np.uint8) > 0  # (height, width)
    return mask


def _uncompressed_rle_mask(
    counts: tuple[int, ...], height: int, width: int
) -> BoolMask:
    """Decode uncompressed COCO RLE in column-major order.

    Args:
        counts (tuple[int, ...]): Alternating background/foreground run lengths.
        height (int): Mask height.
        width (int): Mask width.

    Returns:
        BoolMask: Binary mask shaped ``(height, width)``.

    Raises:
        ValueError: Counts are invalid or do not fill the canvas.
    """
    if any(count < 0 for count in counts):
        raise ValueError("RLE counts must be non-negative")
    flat: BoolMask = np.zeros(height * width, dtype=np.bool_)  # (height*width,)
    offset: int = 0
    foreground: bool = False
    for count in counts:
        end: int = offset + count
        if end > flat.size:
            raise ValueError("RLE counts exceed canvas size")
        if foreground:
            flat[offset:end] = True
        offset = end
        foreground = not foreground
    if offset != flat.size:
        raise ValueError("RLE counts do not fill canvas")
    mask: BoolMask = flat.reshape((height, width), order="F")  # (height, width)
    return mask


def decode_mask_ref(reference: MaskRef, height: int, width: int) -> BoolMask:
    """Decode one mask reference at canonical source geometry.

    Args:
        reference (MaskRef): Native mask reference.
        height (int): Expected source height.
        width (int): Expected source width.

    Returns:
        BoolMask: Binary mask shaped ``(height, width)``.

    Raises:
        ValueError: The reference is ambiguous, missing, or shape-incompatible.
    """
    modes: int = sum(
        value is not None
        for value in (
            reference.mask_path,
            reference.polygon_xy,
            reference.rle_counts,
            reference.coco_segmentation_json,
        )
    )
    if modes != 1:
        raise ValueError("exactly one mask encoding must be supplied")
    if reference.mask_path is not None:
        path: Path = reference.mask_path
        with Image.open(path) as encoded:
            values: NDArray[np.int64] = np.asarray(encoded, dtype=np.int64)  # (H, W)
        if values.shape != (height, width):
            raise ValueError(
                f"mask shape {values.shape} does not match image {(height, width)}"
            )
        if reference.mask_value is None:
            return values != 0
        return values == reference.mask_value
    if reference.polygon_xy is not None:
        return _polygon_mask(reference.polygon_xy, height, width)
    if reference.rle_counts is not None:
        return _uncompressed_rle_mask(reference.rle_counts, height, width)
    if reference.coco_segmentation_json is not None:
        try:
            from pycocotools import mask as coco_mask
        except ImportError as error:
            raise RuntimeError(
                "pycocotools is required to decode COCO/LVIS segmentation JSON"
            ) from error
        segmentation: object = json.loads(reference.coco_segmentation_json)
        encoded: object
        if isinstance(segmentation, list):
            encoded = coco_mask.frPyObjects(segmentation, height, width)
            encoded = coco_mask.merge(encoded)
        elif isinstance(segmentation, dict):
            counts: object = segmentation.get("counts")
            encoded = (
                cast(Any, coco_mask.frPyObjects)(segmentation, height, width)
                if isinstance(counts, list)
                else segmentation
            )
        else:
            raise ValueError("unsupported COCO segmentation JSON")
        decoded: NDArray[np.uint8] = coco_mask.decode(encoded)  # type: ignore[arg-type]
        if decoded.ndim == 3:
            decoded = np.any(decoded != 0, axis=2).astype(np.uint8)
        output: BoolMask = decoded != 0  # (height, width)
        return output
    raise AssertionError("unreachable mask encoding")


def _decode_coco_batch(
    references: tuple[MaskRef, ...], height: int, width: int
) -> tuple[BoolMask, ...]:
    """Decode multiple COCO/LVIS segmentations in one C-extension call.

    Args:
        references (tuple[MaskRef, ...]): JSON segmentation references only.
        height (int): Source height.
        width (int): Source width.

    Returns:
        tuple[BoolMask, ...]: One source-resolution mask per reference.

    Raises:
        RuntimeError: ``pycocotools`` is unavailable.
        ValueError: A JSON segmentation has an unsupported shape.
    """
    if not references:
        return ()
    try:
        from pycocotools import mask as coco_mask
    except ImportError as error:
        raise RuntimeError(
            "pycocotools is required to decode COCO/LVIS segmentation JSON"
        ) from error
    unique_payloads: list[str] = []
    payload_indices: dict[str, int] = {}
    reference_indices: list[int] = []
    for reference in references:
        if reference.coco_segmentation_json is None:
            raise ValueError("batch decoder requires COCO segmentation JSON")
        payload: str = reference.coco_segmentation_json
        payload_index: int | None = payload_indices.get(payload)
        if payload_index is None:
            payload_index = len(unique_payloads)
            payload_indices[payload] = payload_index
            unique_payloads.append(payload)
        reference_indices.append(payload_index)
    encodings: list[object] = []
    for payload in unique_payloads:
        segmentation: object = json.loads(payload)
        encoded: object
        if isinstance(segmentation, list):
            encoded = coco_mask.frPyObjects(segmentation, height, width)
            encoded = coco_mask.merge(encoded)
        elif isinstance(segmentation, dict):
            counts: object = segmentation.get("counts")
            encoded = (
                cast(Any, coco_mask.frPyObjects)(segmentation, height, width)
                if isinstance(counts, list)
                else segmentation
            )
        else:
            raise ValueError("unsupported COCO segmentation JSON")
        encodings.append(encoded)
    decoded: NDArray[np.uint8] = coco_mask.decode(encodings)  # type: ignore[arg-type]
    if decoded.ndim == 2:
        decoded = decoded[:, :, np.newaxis]
    if decoded.shape != (height, width, len(unique_payloads)):
        raise ValueError(
            "decoded COCO segmentation shape "
            f"{decoded.shape} does not match {(height, width, len(unique_payloads))}"
        )
    unique_masks: tuple[BoolMask, ...] = tuple(
        decoded[:, :, index] != 0 for index in range(len(unique_payloads))
    )
    return tuple(unique_masks[index] for index in reference_indices)


def union_category_masks(
    references: tuple[MaskRef, ...],
    height: int,
    width: int,
) -> tuple[dict[str, BoolMask], BoolMask]:
    """Decode and union masks by canonical category plus ignore pixels.

    Args:
        references (tuple[MaskRef, ...]): Canonical/native mask references.
        height (int): Source height.
        width (int): Source width.

    Returns:
        tuple[dict[str, BoolMask], BoolMask]: Category unions and valid-pixel mask.
    """
    unions: dict[str, BoolMask] = {}
    ignore: BoolMask = np.zeros((height, width), dtype=np.bool_)  # (height, width)
    # Semantic datasets reference the same categorical PNG once per admitted
    # class. Decode that raster once per image instead of reopening it for all
    # 19 classes and each ignore value.
    categorical_cache: dict[Path, NDArray[np.int64]] = {}
    coco_references: tuple[MaskRef, ...] = tuple(
        reference
        for reference in references
        if reference.coco_segmentation_json is not None
    )
    coco_masks: tuple[BoolMask, ...] = _decode_coco_batch(
        coco_references, height, width
    )
    coco_index: int = 0
    for reference in references:
        if reference.mask_path is not None:
            if any(
                encoding is not None
                for encoding in (
                    reference.polygon_xy,
                    reference.rle_counts,
                    reference.coco_segmentation_json,
                )
            ):
                raise ValueError("exactly one mask encoding must be supplied")
            values: NDArray[np.int64] | None = categorical_cache.get(
                reference.mask_path
            )
            if values is None:
                with Image.open(reference.mask_path) as encoded:
                    values = np.asarray(encoded, dtype=np.int64)  # (H, W)
                if values.shape != (height, width):
                    raise ValueError(
                        f"mask shape {values.shape} does not match image {(height, width)}"
                    )
                categorical_cache[reference.mask_path] = values
            mask: BoolMask = (
                values != 0
                if reference.mask_value is None
                else values == reference.mask_value
            )  # (H, W)
        elif reference.coco_segmentation_json is not None:
            modes: int = sum(
                value is not None
                for value in (
                    reference.mask_path,
                    reference.polygon_xy,
                    reference.rle_counts,
                    reference.coco_segmentation_json,
                )
            )
            if modes != 1:
                raise ValueError("exactly one mask encoding must be supplied")
            mask = coco_masks[coco_index]
            coco_index += 1
        else:
            mask = decode_mask_ref(reference, height, width)
        if reference.is_ignore:
            ignore |= mask
            continue
        existing: BoolMask | None = unions.get(reference.category_id)
        if existing is None:
            unions[reference.category_id] = mask.copy()
        else:
            existing |= mask
    valid: BoolMask = np.logical_not(ignore)  # (height, width)
    return unions, valid


def requested_union(
    category_masks: dict[str, BoolMask],
    target_category_ids: tuple[str, ...],
    height: int,
    width: int,
) -> BoolMask:
    """Union the requested categories, yielding zeros for confirmed absence.

    Args:
        category_masks (dict[str, BoolMask]): Source-resolution category masks.
        target_category_ids (tuple[str, ...]): Requested canonical targets.
        height (int): Source height.
        width (int): Source width.

    Returns:
        BoolMask: Requested union shaped ``(height, width)``.
    """
    output: BoolMask = np.zeros((height, width), dtype=np.bool_)  # (height, width)
    for category_id in target_category_ids:
        mask: BoolMask | None = category_masks.get(category_id)
        if mask is not None:
            output |= mask
    return output
