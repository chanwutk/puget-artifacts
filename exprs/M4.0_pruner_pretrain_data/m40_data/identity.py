# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Canonical decoded-pixel identity and leakage-safe near-duplicate audit."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps
from scipy.ndimage import uniform_filter

from .geometry import resize_rgb, RgbArray
from .records import Split

GrayArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ImageIdentity:
    """Identity metadata computed from one decoded source image.

    Attributes:
        source_key (str): Caller-provided native identity.
        path (Path): Local path used for decoding.
        split (Split): Official source-local split.
        pixel_digest (str): SHA-256 over dimensions and canonical RGB bytes.
        width (int): Canonical RGB width.
        height (int): Canonical RGB height.
        phash (int): 64-bit DCT perceptual hash.
    """

    source_key: str
    path: Path
    split: Split
    pixel_digest: str
    width: int
    height: int
    phash: int


@dataclass(frozen=True, slots=True)
class NearDuplicatePair:
    """One cross-split perceptual candidate and its disposition.

    Attributes:
        train_key (str): Training source identity.
        val_key (str): Validation source identity.
        hamming_distance (int): 64-bit pHash Hamming distance.
        aspect_delta_fraction (float): Relative aspect-ratio difference.
        ssim (float): RGB thumbnail structural similarity.
        high_confidence (bool): Whether validation-wins quarantine applies.
    """

    train_key: str
    val_key: str
    hamming_distance: int
    aspect_delta_fraction: float
    ssim: float
    high_confidence: bool


def canonical_rgb(path: Path) -> RgbArray:
    """Decode, EXIF-transpose, and convert an image to canonical RGB.

    Args:
        path (Path): Source image path.

    Returns:
        RgbArray: Contiguous uint8 array shaped ``(H, W, 3)``.

    Raises:
        OSError: Pillow cannot decode the source.
        ValueError: Decoding yields an empty image.
    """
    with Image.open(path) as encoded:
        transposed: Image.Image = ImageOps.exif_transpose(encoded)
        converted: Image.Image = transposed.convert("RGB")
        rgb: RgbArray = np.ascontiguousarray(np.asarray(converted, dtype=np.uint8))
    if rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ValueError(f"empty decoded image: {path}")
    return rgb


def physical_pixel_digest(rgb: RgbArray) -> str:
    """Hash dimensions and canonical decoded pixels.

    Args:
        rgb (RgbArray): Canonical RGB array shaped ``(H, W, 3)``.

    Returns:
        str: SHA-256 hexadecimal digest.

    Raises:
        ValueError: Input is not uint8 RGB.
    """
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("physical identity requires an HxWx3 uint8 RGB array")
    height: int = int(rgb.shape[0])
    width: int = int(rgb.shape[1])
    digest = sha256()
    digest.update(struct.pack(">QQ", height, width))
    digest.update(np.ascontiguousarray(rgb).tobytes(order="C"))
    return digest.hexdigest()


def canonical_thumbnail(rgb: RgbArray, size: int = 256) -> RgbArray:
    """Create an aspect-preserving center-padded square RGB thumbnail.

    Args:
        rgb (RgbArray): Canonical source RGB shaped ``(H, W, 3)``.
        size (int): Square thumbnail side.

    Returns:
        RgbArray: Center-padded RGB array shaped ``(size, size, 3)``.
    """
    if size <= 0:
        raise ValueError("thumbnail size must be positive")
    height: int = int(rgb.shape[0])
    width: int = int(rgb.shape[1])
    scale: float = min(size / height, size / width)
    resized_height: int = max(1, int(np.floor(height * scale + 0.5)))
    resized_width: int = max(1, int(np.floor(width * scale + 0.5)))
    resized: RgbArray = resize_rgb(rgb, resized_height, resized_width)
    thumbnail: RgbArray = np.zeros((size, size, 3), dtype=np.uint8)  # (size, size, 3)
    top: int = (size - resized_height) // 2
    left: int = (size - resized_width) // 2
    thumbnail[top : top + resized_height, left : left + resized_width, :] = resized
    return thumbnail


@lru_cache(maxsize=4)
def _dct_matrix(size: int) -> GrayArray:
    """Construct an orthonormal DCT-II transform matrix.

    Args:
        size (int): Matrix side.

    Returns:
        GrayArray: Orthonormal matrix shaped ``(size, size)``.
    """
    positions: NDArray[np.float64] = np.arange(size, dtype=np.float64)  # (size,)
    frequencies: NDArray[np.float64] = np.arange(size, dtype=np.float64)[
        :, None
    ]  # (size, 1)
    matrix: GrayArray = np.cos(
        np.pi * (positions + 0.5) * frequencies / size
    )  # (size, size)
    matrix[0, :] *= np.sqrt(1.0 / size)
    matrix[1:, :] *= np.sqrt(2.0 / size)
    return matrix


def perceptual_hash64(thumbnail: RgbArray) -> int:
    """Compute a deterministic 64-bit luminance DCT perceptual hash.

    Args:
        thumbnail (RgbArray): Canonical RGB thumbnail.

    Returns:
        int: Unsigned 64-bit hash represented as Python ``int``.
    """
    small_rgb: RgbArray = resize_rgb(thumbnail, 32, 32)
    gray: GrayArray = (
        0.299 * small_rgb[:, :, 0]
        + 0.587 * small_rgb[:, :, 1]
        + 0.114 * small_rgb[:, :, 2]
    )  # (32, 32)
    transform: GrayArray = _dct_matrix(32)
    coefficients: GrayArray = transform @ gray @ transform.T  # (32, 32)
    low: GrayArray = coefficients[:8, :8]  # (8, 8)
    median: float = float(np.median(low.reshape(-1)[1:]))
    bits: NDArray[np.bool_] = low.reshape(-1) >= median  # (64,)
    result: int = 0
    for bit in bits:
        result = (result << 1) | int(bit)
    return result


def rgb_ssim(first: RgbArray, second: RgbArray) -> float:
    """Compute pinned 7x7-window RGB SSIM for equal-sized thumbnails.

    The implementation fixes the otherwise library-version-sensitive SSIM
    choices: uniform 7x7 windows, sample covariance, and data range 255.

    Args:
        first (RgbArray): First RGB image shaped ``(H, W, 3)``.
        second (RgbArray): Second RGB image with identical shape.

    Returns:
        float: Mean channel-wise SSIM in approximately ``[-1, 1]``.

    Raises:
        ValueError: Shapes differ or an image is smaller than 7x7.
    """
    if first.shape != second.shape or first.ndim != 3 or first.shape[2] != 3:
        raise ValueError("SSIM inputs must be identically shaped RGB arrays")
    if min(first.shape[:2]) < 7:
        raise ValueError("SSIM inputs must be at least 7x7")
    x: NDArray[np.float64] = first.astype(np.float64)  # (H, W, 3)
    y: NDArray[np.float64] = second.astype(np.float64)  # (H, W, 3)
    ux: NDArray[np.float64] = _rgb_uniform_filter(x)  # (H, W, 3)
    uy: NDArray[np.float64] = _rgb_uniform_filter(y)  # (H, W, 3)
    covariance_norm: float = 49.0 / 48.0
    vx: NDArray[np.float64] = covariance_norm * (_rgb_uniform_filter(x * x) - ux * ux)
    vy: NDArray[np.float64] = covariance_norm * (_rgb_uniform_filter(y * y) - uy * uy)
    vxy: NDArray[np.float64] = covariance_norm * (_rgb_uniform_filter(x * y) - ux * uy)
    c1: float = (0.01 * 255.0) ** 2
    c2: float = (0.03 * 255.0) ** 2
    numerator: NDArray[np.float64] = (2.0 * ux * uy + c1) * (2.0 * vxy + c2)
    denominator: NDArray[np.float64] = (ux * ux + uy * uy + c1) * (vx + vy + c2)
    score_map: NDArray[np.float64] = numerator / denominator  # (H, W, 3)
    cropped: NDArray[np.float64] = score_map[3:-3, 3:-3, :]  # (H-6, W-6, 3)
    return float(cropped.mean())


def _rgb_uniform_filter(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Apply the pinned 7x7 mean window independently to RGB channels.

    Args:
        values (NDArray[np.float64]): RGB values shaped ``(H, W, 3)``.

    Returns:
        NDArray[np.float64]: Filtered values with the same shape.
    """
    channels: list[NDArray[np.float64]] = [
        uniform_filter(values[:, :, channel], size=7, mode="reflect")
        for channel in range(3)
    ]
    filtered: NDArray[np.float64] = np.stack(channels, axis=-1)  # (H, W, 3)
    return filtered


def inspect_image(path: Path, source_key: str, split: Split) -> ImageIdentity:
    """Decode one image and compute both exact and perceptual identities.

    Args:
        path (Path): Local image path.
        source_key (str): Native source identity.
        split (Split): Source-local split.

    Returns:
        ImageIdentity: Complete identity record.
    """
    rgb: RgbArray = canonical_rgb(path)
    thumbnail: RgbArray = canonical_thumbnail(rgb)
    return ImageIdentity(
        source_key=source_key,
        path=path,
        split=split,
        pixel_digest=physical_pixel_digest(rgb),
        width=int(rgb.shape[1]),
        height=int(rgb.shape[0]),
        phash=perceptual_hash64(thumbnail),
    )


def resolve_exact_splits(
    identities: tuple[ImageIdentity, ...],
) -> tuple[dict[str, Split], tuple[tuple[str, tuple[str, ...]], ...]]:
    """Resolve exact aliases under global validation-wins semantics.

    Args:
        identities (tuple[ImageIdentity, ...]): Native identity records.

    Returns:
        tuple[dict[str, Split], tuple[tuple[str, tuple[str, ...]], ...]]:
        Physical-digest split map and conflicting alias audit rows.
    """
    grouped: dict[str, list[ImageIdentity]] = {}
    for identity in identities:
        grouped.setdefault(identity.pixel_digest, []).append(identity)
    resolved: dict[str, Split] = {}
    conflicts: list[tuple[str, tuple[str, ...]]] = []
    for digest, aliases in sorted(grouped.items()):
        splits: set[Split] = {alias.split for alias in aliases}
        resolved[digest] = Split.VAL if Split.VAL in splits else Split.TRAIN
        if len(splits) > 1:
            conflicts.append(
                (digest, tuple(sorted(alias.source_key for alias in aliases)))
            )
    return resolved, tuple(conflicts)


def _phash_chunk_keys(value: int) -> tuple[tuple[int, int], ...]:
    """Split 64 bits into five chunks for Hamming-four candidate retrieval.

    Args:
        value (int): Unsigned 64-bit perceptual hash.

    Returns:
        tuple[tuple[int, int], ...]: ``(chunk_index, chunk_value)`` keys.
    """
    widths: tuple[int, ...] = (13, 13, 13, 13, 12)
    keys: list[tuple[int, int]] = []
    shift: int = 64
    for index, width in enumerate(widths):
        shift -= width
        keys.append((index, (value >> shift) & ((1 << width) - 1)))
    return tuple(keys)


def audit_near_duplicates(
    identities: tuple[ImageIdentity, ...],
) -> tuple[tuple[NearDuplicatePair, ...], frozenset[str]]:
    """Audit cross-split pHash candidates and quarantine confident train copies.

    Args:
        identities (tuple[ImageIdentity, ...]): Identity records after exact decode.

    Returns:
        tuple[tuple[NearDuplicatePair, ...], frozenset[str]]: Candidate audit rows
        and quarantined training source keys.
    """
    train: tuple[ImageIdentity, ...] = tuple(
        item for item in identities if item.split == Split.TRAIN
    )
    val: tuple[ImageIdentity, ...] = tuple(
        item for item in identities if item.split == Split.VAL
    )
    index: dict[tuple[int, int], list[int]] = {}
    for val_index, identity in enumerate(val):
        for key in _phash_chunk_keys(identity.phash):
            index.setdefault(key, []).append(val_index)
    pairs: list[NearDuplicatePair] = []
    quarantined: set[str] = set()
    thumbnail_cache: dict[str, RgbArray] = {}
    for train_identity in train:
        candidate_indices: set[int] = set()
        for key in _phash_chunk_keys(train_identity.phash):
            candidate_indices.update(index.get(key, ()))
        for val_index in sorted(candidate_indices):
            val_identity: ImageIdentity = val[val_index]
            distance: int = (train_identity.phash ^ val_identity.phash).bit_count()
            if distance > 4:
                continue
            train_aspect: float = train_identity.width / train_identity.height
            val_aspect: float = val_identity.width / val_identity.height
            aspect_delta: float = abs(train_aspect - val_aspect) / max(
                train_aspect, val_aspect
            )
            train_thumbnail: RgbArray | None = thumbnail_cache.get(
                train_identity.source_key
            )
            if train_thumbnail is None:
                train_thumbnail = canonical_thumbnail(
                    canonical_rgb(train_identity.path)
                )
                thumbnail_cache[train_identity.source_key] = train_thumbnail
            val_thumbnail: RgbArray | None = thumbnail_cache.get(
                val_identity.source_key
            )
            if val_thumbnail is None:
                val_thumbnail = canonical_thumbnail(canonical_rgb(val_identity.path))
                thumbnail_cache[val_identity.source_key] = val_thumbnail
            similarity: float = rgb_ssim(train_thumbnail, val_thumbnail)
            high_confidence: bool = (
                distance <= 2 and aspect_delta <= 0.01 and similarity >= 0.98
            )
            if high_confidence:
                quarantined.add(train_identity.source_key)
            pairs.append(
                NearDuplicatePair(
                    train_key=train_identity.source_key,
                    val_key=val_identity.source_key,
                    hamming_distance=distance,
                    aspect_delta_fraction=aspect_delta,
                    ssim=similarity,
                    high_confidence=high_confidence,
                )
            )
    pairs.sort(key=lambda pair: (pair.train_key, pair.val_key))
    return tuple(pairs), frozenset(quarantined)
