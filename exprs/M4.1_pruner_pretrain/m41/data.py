# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""M4.0 Arrow adapter, exact image reconstruction, and SigLIP2 collation."""

from __future__ import annotations

import json
import math
import struct
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import cast, Mapping, TypeAlias

import duckdb
import numpy as np
import pyarrow as pa
import torch
from PIL import Image, ImageOps
from stove.paths import datasets_root
from stove.pruner import (
    GlobalTileGeometry,
    NaFlexVisionInputs,
    Patch32VisionInputs,
    TextFeatures,
    VisionFeatures,
    VisionInputs,
)
from torch.utils.data import Dataset

from .cache import FeatureCacheReader, FeatureRecord
from .config import (
    BackboneRoute,
    M40_LEGACY_SCHEMA_VERSION,
    M40_NATIVE_MULTISCALE_SCHEMA_VERSION,
    M40_PRODUCTION_SCHEMA_VERSIONS,
    M40_SCHEMA_VERSIONS,
    M40_TILED_SCHEMA_VERSION,
    NativeDataMode,
    validate_native_data_contract,
)

SampleValue: TypeAlias = (
    str | int | float | bool | None | tuple[str, ...] | tuple[bool, ...]
)

# A change in any literal must invalidate existing encoded features.
PREPROCESSING_CONTRACT: str = (
    "m41-preprocess-v2:exif-transpose:rgb:pil-bilinear:half-open-crop:"
    "siglip2-mean-.5-std-.5:no-auto-resize:naflex-hwc-patch16:chunk64x16"
)
# The controlled NaFlex-128 ablation keeps the Patch32 crop recipe byte-for-
# byte, then adds exactly one route-local PIL resize before normalization.
NAFLEX_128_PREPROCESSING_CONTRACT: str = (
    PREPROCESSING_CONTRACT + ":naflex128:post-view-pil-bilinear-128x128"
)

# Corpus-v4 emits non-overlapping tiles from canvases aligned to this pixel
# quantum. Both fixed routes consume the same 256-pixel tile before the
# NaFlex-128 route's explicit 128-pixel post-view resize.
GLOBAL_TILE_SIZE: int = 256
# The producer publishes this exact recipe in corpus-v4's completion manifest.
# Checking it here prevents a schema-compatible but scientifically different
# tiling policy from entering training under the same consumer implementation.
M40_TILED_GEOMETRY_CONTRACT: dict[str, object] = {
    "version": "m4.0-patch32-tiled-v1",
    "tile_size": GLOBAL_TILE_SIZE,
    "ceil_resize_interpolation": "pil_bilinear",
    "floor_short_edge_rounding": "round_half_up",
    "floor_crop_offset": "sha256_modulo_inclusive",
    "tile_order": "row_major_non_overlapping",
    "repeat_policy": "equal_tile_weight",
}

# Corpus-v5 adds two aspect-preserving native NaFlex views while retaining the
# corpus-v4 Patch32 tables unchanged. M4.1 validates this producer declaration
# before selecting either subset so a schema string alone cannot redefine the
# data transformation.
M40_NATIVE_MULTISCALE_GEOMETRY_CONTRACT: dict[str, object] = {
    "version": "m4.0-naflex-native-multiscale-v1",
    "patch_size": 16,
    "view_kinds": {
        "naflex_downscale": {
            "axis_rounding": "nearest_multiple_32_positive_half_up",
            "post_round_scale": "one_half",
            "patch_cap": None,
        },
        "naflex_no_downscale": {
            "axis_rounding": "nearest_multiple_16_positive_half_up",
            "cap_resize": "closest_aspect_preserving_patch16_grid_no_upscale",
            "patch_cap": 3_600,
        },
    },
    "label_rasterization": "direct_from_source_mask_at_final_geometry",
    "repeat_policy": "equal_view_weight",
}
# Corpus-v5 promises that its Patch32 side is the unchanged v4 tile contract.
M40_NATIVE_PATCH32_CONTRACT: dict[str, object] = {
    "inherited_from_schema": M40_TILED_SCHEMA_VERSION,
    "geometry": M40_TILED_GEOMETRY_CONTRACT,
}


# Versioned M4.0 locator that avoids persisting a host's dataset mount path.
_PORTABLE_ROOT_LOCATOR_SCHEME: str = "stove-datasets-suffix-v1"

# The parent permits shared releases beside a per-user ``$STOVE_DATASETS``.
_PORTABLE_ROOT_SEARCH_BASES: tuple[str, str] = (
    "datasets_root",
    "datasets_root_parent",
)

# Source-specific suffix allowlist shared conceptually with M4.0 discovery.
_PORTABLE_SOURCE_SUFFIXES: dict[str, frozenset[str]] = {
    "coco": frozenset({"coco/2017", "coco"}),
    "lvis": frozenset({"lvis/v1", "lvis"}),
    "bdd100k": frozenset({"bdd100k", "BDD100K"}),
    "cityscapes": frozenset({"cityscapes", "Cityscapes"}),
}


def _matches_numeric_sequence(value: object, expected: tuple[float, ...]) -> bool:
    """Compare list/tuple metadata without weakening numeric validation.

    Transformers normalizes JSON arrays to tuples in some fast image-processor
    implementations and leaves them as lists in others.  Container type is not
    part of the pixel contract, but length, numeric type, finiteness, and values
    all are.

    Args:
        value (object): Runtime processor metadata value.
        expected (tuple[float, ...]): Exact expected numeric sequence.

    Returns:
        bool: Whether ``value`` is a finite numeric list/tuple equal to expected.
    """
    if not isinstance(value, (list, tuple)) or len(value) != len(expected):
        return False
    for actual, target in zip(value, expected, strict=True):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return False
        numeric: float = float(actual)
        if not math.isfinite(numeric) or abs(numeric - target) > 1e-12:
            return False
    return True


def validate_image_processor_contract(
    processor: object,
    route: BackboneRoute,
) -> None:
    """Verify the pinned SigLIP2 pixel contract used by external preprocessing.

    The processor itself is never called by the model pipeline because resize,
    normalization, and NaFlex packing are deliberately external.  Checking its
    published metadata here prevents those hand-executed transforms from
    silently drifting away from the pinned checkpoint.

    Args:
        processor (object): Pinned Hugging Face image processor.
        route (BackboneRoute): Fixed Patch32 or NaFlex route.

    Returns:
        None.

    Raises:
        RuntimeError: Resampling, normalization, or patch geometry differs from
            the expected pinned contract.
    """
    expected_common: dict[str, object] = {
        "resample": 2,  # PIL.Image.Resampling.BILINEAR
        "do_rescale": True,
        "do_normalize": True,
    }
    mismatches: list[str] = [
        name
        for name, expected in expected_common.items()
        if getattr(processor, name, None) != expected
    ]
    expected_channels: tuple[float, float, float] = (0.5, 0.5, 0.5)
    for name in ("image_mean", "image_std"):
        if not _matches_numeric_sequence(
            getattr(processor, name, None), expected_channels
        ):
            mismatches.append(name)
    factor: object = getattr(processor, "rescale_factor", None)
    if not isinstance(factor, (int, float)) or abs(float(factor) - 1.0 / 255.0) > 1e-12:
        mismatches.append("rescale_factor")
    if route.backbone_kind == "patch32":
        size: object = getattr(processor, "size", None)
        if size != {"height": 256, "width": 256}:
            mismatches.append("size")
    elif getattr(processor, "patch_size", None) != 16:
        mismatches.append("patch_size")
    if mismatches:
        raise RuntimeError(
            "pinned SigLIP2 image processor contract mismatch: "
            + ", ".join(sorted(set(mismatches)))
        )


def preprocessing_contract(route: BackboneRoute | None = None) -> str:
    """Return the external preprocessing contract for one route.

    The optional default preserves the original two-route API for existing
    diagnostic consumers. New route-aware code always supplies a route.

    Args:
        route (BackboneRoute | None): Experiment route, or None for the
            original baseline contract.

    Returns:
        str: Immutable preprocessing contract text.
    """
    if route is BackboneRoute.NAFLEX_128:
        return NAFLEX_128_PREPROCESSING_CONTRACT
    return PREPROCESSING_CONTRACT


def preprocessing_digest(route: BackboneRoute | None = None) -> str:
    """Return the route-specific external preprocessing contract digest.

    Args:
        route (BackboneRoute | None): Experiment route, or None for the
            original baseline contract.

    Returns:
        str: SHA-256 hexadecimal digest.
    """
    contract: str = preprocessing_contract(route)
    return sha256(contract.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class CorpusManifest:
    """Verified M4.0 corpus completion marker.

    Attributes:
        root (Path): Published M4.0 corpus directory.
        digest (str): SHA-256 of the exact compact manifest bytes.
        schema_version (str): Upstream schema.
        raw (dict[str, object]): Parsed manifest for provenance reporting.
        image_roots (dict[str, Path]): Explicit source-key-to-image-root map
            published by M4.0's dataset inventory.
    """

    root: Path
    digest: str
    schema_version: str
    raw: dict[str, object]
    image_roots: dict[str, Path]

    def resolve_image_path(self, image_root_key: str, relative_path: str) -> Path:
        """Resolve one source image without guessing from provenance labels.

        Args:
            image_root_key (str): M4.0-published dataset-root key.
            relative_path (str): Path relative to that exact source root.

        Returns:
            Path: Host image path declared by the corpus manifest.

        Raises:
            RuntimeError: The key is unknown or the relative path escapes its root.
        """
        relative: Path = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError("M4.0 image path must be source-root-relative")
        try:
            root: Path = self.image_roots[image_root_key]
        except KeyError as error:
            raise RuntimeError(
                f"M4.0 image_root_key has no published root: {image_root_key}"
            ) from error
        return root / relative


@dataclass(frozen=True, slots=True)
class RouteSample:
    """One joined prompt/view row without materialized image pixels.

    Attributes:
        sample_id (str): Stable emitted-view identity.
        vision_view_id (str): Prompt-independent geometry identity.
        base_example_id (str): Shared semantic-example identity.
        physical_id (str): Image-disjoint split identity.
        image_root_key (str): Explicit key into ``CorpusManifest.image_roots``.
        image_relative_path (str): Source-root-relative source path.
        prompt_text (str): Rendered locate/count question.
        target_category_ids (tuple[str, ...]): Canonical requested categories.
        target_present (bool): Present/absent prompt provenance.
        negative_kind (str): None/random/hard provenance.
        source_aggregate (str): Broad or high-resolution stratum.
        provenance_stratum (str): Disjoint source stratum.
        view_kind (str): Global/tile/NaFlex whole view.
        resize_height (int): Stored reconstructed height before crop.
        resize_width (int): Stored reconstructed width before crop.
        crop_top (int | None): Half-open crop top.
        crop_left (int | None): Half-open crop left.
        crop_bottom (int | None): Half-open crop bottom.
        crop_right (int | None): Half-open crop right.
        canvas_top (int | None): Top of the enclosing tiled canvas.
        canvas_left (int | None): Left of the enclosing tiled canvas.
        canvas_bottom (int | None): Bottom of the enclosing tiled canvas.
        canvas_right (int | None): Right of the enclosing tiled canvas.
        grid_height (int): Patch-label grid height.
        grid_width (int): Patch-label grid width.
        labels (tuple[bool, ...]): Row-major patch labels.
        repeat_count (int): Training-only effective multiplicity.
        resolution_bucket (str | None): Fixed M4.0 NaFlex bucket.
    """

    sample_id: str
    vision_view_id: str
    base_example_id: str
    physical_id: str
    image_root_key: str
    image_relative_path: str
    prompt_text: str
    target_category_ids: tuple[str, ...]
    target_present: bool
    negative_kind: str
    source_aggregate: str
    provenance_stratum: str
    view_kind: str
    resize_height: int
    resize_width: int
    crop_top: int | None
    crop_left: int | None
    crop_bottom: int | None
    crop_right: int | None
    grid_height: int
    grid_width: int
    labels: tuple[bool, ...]
    repeat_count: int
    resolution_bucket: str | None
    canvas_top: int | None = None
    canvas_left: int | None = None
    canvas_bottom: int | None = None
    canvas_right: int | None = None

    def __post_init__(self) -> None:
        """Validate joined row invariants before model preprocessing.

        Raises:
            ValueError: IDs, geometry, labels, or repetition are invalid.
        """
        required: tuple[str, ...] = (
            self.sample_id,
            self.vision_view_id,
            self.base_example_id,
            self.physical_id,
            self.image_root_key,
            self.image_relative_path,
            self.prompt_text,
        )
        if any(not value for value in required):
            raise ValueError("joined sample identity/text fields must be non-empty")
        if self.resize_height <= 0 or self.resize_width <= 0:
            raise ValueError("resize dimensions must be positive")
        if self.grid_height <= 0 or self.grid_width <= 0:
            raise ValueError("grid dimensions must be positive")
        if len(self.labels) != self.grid_height * self.grid_width:
            raise ValueError("label length must equal grid area")
        if self.repeat_count <= 0:
            raise ValueError("repeat_count must be positive")
        crop_values: tuple[int | None, ...] = (
            self.crop_top,
            self.crop_left,
            self.crop_bottom,
            self.crop_right,
        )
        if any(value is None for value in crop_values) and not all(
            value is None for value in crop_values
        ):
            raise ValueError("crop coordinates must be all-null or all-present")
        if all(value is not None for value in crop_values):
            top: int = cast(int, self.crop_top)
            left: int = cast(int, self.crop_left)
            bottom: int = cast(int, self.crop_bottom)
            right: int = cast(int, self.crop_right)
            if not (0 <= top < bottom <= self.resize_height):
                raise ValueError("invalid half-open vertical crop")
            if not (0 <= left < right <= self.resize_width):
                raise ValueError("invalid half-open horizontal crop")
        canvas_values: tuple[int | None, ...] = (
            self.canvas_top,
            self.canvas_left,
            self.canvas_bottom,
            self.canvas_right,
        )
        if any(value is None for value in canvas_values) and not all(
            value is None for value in canvas_values
        ):
            raise ValueError("canvas coordinates must be all-null or all-present")
        tiled_view_kinds: frozenset[str] = frozenset(
            {"patch32_ceil_tile", "patch32_floor_crop_tile"}
        )
        if self.view_kind in tiled_view_kinds and all(
            value is None for value in canvas_values
        ):
            raise ValueError("corpus-v4 tile views require canvas coordinates")
        if all(value is not None for value in canvas_values):
            if self.view_kind not in tiled_view_kinds:
                raise ValueError("global tile geometry requires a corpus-v4 view kind")
            if (self.grid_height, self.grid_width) != (8, 8):
                raise ValueError("corpus-v4 tiles require an 8x8 supervision grid")
            if not all(value is not None for value in crop_values):
                raise ValueError("global tile geometry requires tile crop coordinates")
            canvas_top: int = cast(int, self.canvas_top)
            canvas_left: int = cast(int, self.canvas_left)
            canvas_bottom: int = cast(int, self.canvas_bottom)
            canvas_right: int = cast(int, self.canvas_right)
            crop_top: int = cast(int, self.crop_top)
            crop_left: int = cast(int, self.crop_left)
            crop_bottom: int = cast(int, self.crop_bottom)
            crop_right: int = cast(int, self.crop_right)
            if not (0 <= canvas_top < canvas_bottom <= self.resize_height):
                raise ValueError("invalid half-open vertical canvas")
            if not (0 <= canvas_left < canvas_right <= self.resize_width):
                raise ValueError("invalid half-open horizontal canvas")
            canvas_height: int = canvas_bottom - canvas_top
            canvas_width: int = canvas_right - canvas_left
            if (
                canvas_height % GLOBAL_TILE_SIZE != 0
                or canvas_width % GLOBAL_TILE_SIZE != 0
            ):
                raise ValueError("canvas dimensions must be multiples of 256")
            if (
                crop_bottom - crop_top != GLOBAL_TILE_SIZE
                or crop_right - crop_left != GLOBAL_TILE_SIZE
            ):
                raise ValueError("corpus-v4 views must be exactly 256x256 tiles")
            if not (
                canvas_top <= crop_top < crop_bottom <= canvas_bottom
                and canvas_left <= crop_left < crop_right <= canvas_right
            ):
                raise ValueError("tile crop must lie inside its enclosing canvas")
            if (crop_top - canvas_top) % GLOBAL_TILE_SIZE != 0 or (
                crop_left - canvas_left
            ) % GLOBAL_TILE_SIZE != 0:
                raise ValueError("tile crop must align to its enclosing canvas")

    @property
    def global_tile_coordinates(
        self,
    ) -> tuple[tuple[int, int], tuple[int, int]] | None:
        """Return the canvas tile grid and this tile's zero-based index.

        Returns:
            tuple[tuple[int, int], tuple[int, int]] | None: ``((rows, cols),
                (row, col))`` for a corpus-v4 tiled view, otherwise ``None``.
        """
        if self.canvas_top is None:
            return None
        canvas_top: int = self.canvas_top
        canvas_left: int = cast(int, self.canvas_left)
        canvas_bottom: int = cast(int, self.canvas_bottom)
        canvas_right: int = cast(int, self.canvas_right)
        crop_top: int = cast(int, self.crop_top)
        crop_left: int = cast(int, self.crop_left)
        return (
            (
                (canvas_bottom - canvas_top) // GLOBAL_TILE_SIZE,
                (canvas_right - canvas_left) // GLOBAL_TILE_SIZE,
            ),
            (
                (crop_top - canvas_top) // GLOBAL_TILE_SIZE,
                (crop_left - canvas_left) // GLOBAL_TILE_SIZE,
            ),
        )


@dataclass(frozen=True, slots=True)
class CollatedBatch:
    """One model-ready batch plus labels and stable metadata.

    Attributes:
        samples (tuple[RouteSample, ...]): Original joined rows.
        vision_inputs (VisionInputs | None): Live vision input when requested.
        input_ids (torch.Tensor | None): Live text IDs, shape ``(B,C,64)``.
        text_attention_mask (torch.Tensor | None): Live text mask, same shape.
        vision_features (VisionFeatures | None): Cached Stage-1 vision output.
        text_features (TextFeatures | None): Cached Stage-1/2 text output.
        labels (torch.Tensor): Padded binary labels, shape ``(B,P_max)``.
        patch_attention_mask (torch.Tensor): Real-patch mask, shape ``(B,P_max)``.
    """

    samples: tuple[RouteSample, ...]
    vision_inputs: VisionInputs | None
    input_ids: torch.Tensor | None
    text_attention_mask: torch.Tensor | None
    vision_features: VisionFeatures | None
    text_features: TextFeatures | None
    labels: torch.Tensor
    patch_attention_mask: torch.Tensor


def _sha256_file(path: Path) -> str:
    """Return one file's SHA-256 digest.

    Args:
        path (Path): Existing file.

    Returns:
        str: Lower-case digest.
    """
    digest = sha256()
    with path.open("rb") as stream:
        while True:
            block: bytes = stream.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _physical_pixel_digest(image: Image.Image) -> str:
    """Hash canonical decoded RGB dimensions and pixels using M4.0's contract.

    Args:
        image (Image.Image): EXIF-transposed image converted to RGB, before any
            M4.1 resize or crop.

    Returns:
        str: SHA-256 hexadecimal digest matching M4.0 ``physical_id`` values.

    Raises:
        ValueError: The image is not non-empty RGB.
    """
    if image.mode != "RGB":
        raise ValueError("physical identity requires an RGB image")
    rgb: np.ndarray = np.ascontiguousarray(
        np.asarray(image, dtype=np.uint8)
    )  # (H, W, 3)
    if rgb.ndim != 3 or rgb.shape[0] <= 0 or rgb.shape[1] <= 0 or rgb.shape[2] != 3:
        raise ValueError("physical identity requires a non-empty HxWx3 RGB array")
    height: int = int(rgb.shape[0])
    width: int = int(rgb.shape[1])
    dimensions: bytes = struct.pack(">QQ", height, width)
    pixels: bytes = rgb.tobytes(order="C")
    return sha256(dimensions + pixels).hexdigest()


def _portable_source_root(source_key: str, locator: object) -> Path:
    """Resolve a versioned M4.0 source locator within approved runtime bases.

    ``$STOVE_DATASETS`` is the primary base. Its parent is also searched because
    this cluster keeps some shared releases (for example COCO) directly under
    ``/datasets`` while ``$STOVE_DATASETS`` points at a per-user child. Exactly
    one candidate must exist. This intentionally rejects silent precedence when
    both a private and shared copy match the same logical locator.

    Args:
        source_key (str): Canonical M4.0 source key.
        locator (object): JSON-decoded portable locator object.

    Returns:
        Path: Unique existing source root resolved without symlinks.

    Raises:
        RuntimeError: The locator is malformed, escapes an approved base, has
            no existing match, or resolves ambiguously.
    """
    if not isinstance(locator, dict):
        raise RuntimeError(f"portable root locator for {source_key} must be an object")
    expected_fields: set[str] = {"scheme", "suffix", "search_bases"}
    actual_fields: set[object] = set(locator)
    if actual_fields != expected_fields:
        raise RuntimeError(
            f"portable root locator for {source_key} has unexpected fields"
        )
    if locator.get("scheme") != _PORTABLE_ROOT_LOCATOR_SCHEME:
        raise RuntimeError(f"unsupported portable root locator for {source_key}")
    suffix_value: object = locator.get("suffix")
    if not isinstance(suffix_value, str) or not suffix_value:
        raise RuntimeError(f"portable root suffix for {source_key} must be a string")
    suffix: Path = Path(suffix_value)
    if (
        suffix.is_absolute()
        or suffix_value != suffix.as_posix()
        or any(part in {"", ".", ".."} for part in suffix.parts)
    ):
        raise RuntimeError(f"portable root suffix for {source_key} is unsafe")
    admitted_suffixes: frozenset[str] | None = _PORTABLE_SOURCE_SUFFIXES.get(source_key)
    if admitted_suffixes is None or suffix_value not in admitted_suffixes:
        raise RuntimeError(
            f"portable root suffix is not recognized for {source_key}: {suffix_value}"
        )
    search_bases: object = locator.get("search_bases")
    if search_bases != list(_PORTABLE_ROOT_SEARCH_BASES):
        raise RuntimeError(
            f"portable root search bases for {source_key} do not match the contract"
        )
    configured_root: Path = datasets_root()
    try:
        resolved_datasets_root: Path = configured_root.resolve(strict=True)
    except OSError as error:
        raise RuntimeError(
            f"configured $STOVE_DATASETS root does not exist: {configured_root}"
        ) from error
    named_bases: dict[str, Path] = {
        "datasets_root": resolved_datasets_root,
        "datasets_root_parent": resolved_datasets_root.parent,
    }
    matches: dict[Path, str] = {}
    for base_name in _PORTABLE_ROOT_SEARCH_BASES:
        base: Path = named_bases[base_name]
        candidate: Path = base / suffix
        if not candidate.exists():
            continue
        if not candidate.is_dir():
            raise RuntimeError(
                f"portable root candidate for {source_key} is not a directory: "
                f"{base_name}/{suffix_value}"
            )
        try:
            resolved_candidate: Path = candidate.resolve(strict=True)
            resolved_candidate.relative_to(base)
        except (OSError, ValueError) as error:
            raise RuntimeError(
                f"portable root candidate for {source_key} escapes {base_name}"
            ) from error
        matches[resolved_candidate] = base_name
    if not matches:
        raise RuntimeError(
            f"portable root for {source_key} is missing beneath the approved bases"
        )
    if len(matches) != 1:
        matched_bases: list[str] = sorted(matches.values())
        raise RuntimeError(
            f"portable root for {source_key} is ambiguous across bases: {matched_bases}"
        )
    return next(iter(matches))


def _source_image_roots(
    source_rows: object,
    *,
    schema_version: str,
) -> dict[str, Path]:
    """Decode portable roots and explicitly supported legacy-v1 host roots.

    Args:
        source_rows (object): JSON-decoded ``sources.inventory.sources`` value.
        schema_version (str): Validated M4.0 corpus schema.

    Returns:
        dict[str, Path]: Source key to runtime image root.

    Raises:
        RuntimeError: Source rows are malformed, mix locator forms, or use a
            legacy absolute root outside the v1 compatibility boundary.
    """
    if not isinstance(source_rows, dict):
        raise RuntimeError("sources.inventory.sources must be an object")
    image_roots: dict[str, Path] = {}
    for key, row in source_rows.items():
        if not isinstance(key, str) or not isinstance(row, dict):
            raise RuntimeError("source inventory entries must be objects")
        root_value: object = row.get("root")
        locator: object = row.get("root_locator")
        if root_value is not None and locator is not None:
            raise RuntimeError(f"source inventory entry mixes root forms for {key}")
        if locator is not None:
            image_roots[key] = _portable_source_root(key, locator)
            continue
        if root_value is not None:
            if schema_version != M40_LEGACY_SCHEMA_VERSION:
                raise RuntimeError(
                    f"absolute source root is allowed only for legacy v1: {key}"
                )
            if not isinstance(root_value, str) or not root_value:
                raise RuntimeError(
                    f"legacy source inventory root for {key} must be a string"
                )
            source_root: Path = Path(root_value)
            if not source_root.is_absolute():
                raise RuntimeError(
                    f"legacy source inventory root for {key} must be absolute"
                )
            image_roots[key] = source_root
            continue
        if row.get("status") != "missing":
            raise RuntimeError(f"source inventory entry lacks a root locator: {key}")
    if not image_roots:
        raise RuntimeError("source inventory contains no usable image roots")
    return image_roots


def load_corpus_manifest(
    root: Path,
    *,
    verify_files: bool = True,
    required_schema: str | None = None,
) -> CorpusManifest:
    """Load the M4.0 completion marker and verify its declared files.

    Callers in the corrected production graph pass ``required_schema``
    explicitly.  Omitting it intentionally retains read-only compatibility
    with every supported M4.0 corpus for diagnostic workflows; no behavior is
    inferred from the corpus directory's basename.

    Args:
        root (Path): Published M4.0 corpus directory.
        verify_files (bool): Whether to SHA-256 every declared inventory entry.
        required_schema (str | None): Exact supported schema required by this
            consumer, or ``None`` to accept any supported schema.

    Returns:
        CorpusManifest: Verified corpus identity.

    Raises:
        RuntimeError: The marker/schema/inventory is malformed or mismatched.
    """
    manifest_path: Path = root / "manifest.json"
    try:
        raw_bytes: bytes = manifest_path.read_bytes()
        value: object = json.loads(raw_bytes)
        if not isinstance(value, dict):
            raise TypeError("manifest root must be an object")
        raw: dict[str, object] = cast(dict[str, object], value)
        schema_version: str = str(raw["schema_version"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"invalid M4.0 completion manifest: {manifest_path}"
        ) from error
    if schema_version not in M40_SCHEMA_VERSIONS:
        raise RuntimeError(f"unsupported M4.0 schema: {schema_version}")
    if required_schema is not None and required_schema not in M40_SCHEMA_VERSIONS:
        raise RuntimeError(f"unsupported required M4.0 schema: {required_schema}")
    if required_schema is not None and schema_version != required_schema:
        raise RuntimeError(
            "M4.0 schema requirement mismatch: "
            f"required={required_schema} actual={schema_version}"
        )
    if (
        schema_version
        in {
            M40_TILED_SCHEMA_VERSION,
            M40_NATIVE_MULTISCALE_SCHEMA_VERSION,
        }
        and raw.get("tiled_geometry") != M40_TILED_GEOMETRY_CONTRACT
    ):
        raise RuntimeError("M4.0 corpus-v4 tiled geometry contract mismatch")
    if (
        schema_version == M40_NATIVE_MULTISCALE_SCHEMA_VERSION
        and raw.get("native_multiscale_geometry")
        != M40_NATIVE_MULTISCALE_GEOMETRY_CONTRACT
    ):
        raise RuntimeError("M4.0 corpus-v5 native multiscale contract mismatch")
    if (
        schema_version == M40_NATIVE_MULTISCALE_SCHEMA_VERSION
        and raw.get("patch32_contract") != M40_NATIVE_PATCH32_CONTRACT
    ):
        raise RuntimeError("M4.0 corpus-v5 Patch32 inheritance contract mismatch")
    file_inventory: object = raw.get("files")
    if not isinstance(file_inventory, list):
        raise RuntimeError("M4.0 manifest files inventory must be a list")
    if verify_files:
        for item in file_inventory:
            if not isinstance(item, dict):
                raise RuntimeError("M4.0 file inventory entry must be an object")
            relative: object = item.get("path", item.get("file"))
            expected_digest: object = item.get("sha256")
            if not isinstance(relative, str) or not isinstance(expected_digest, str):
                raise RuntimeError("M4.0 inventory entry lacks path/sha256")
            artifact: Path = root / relative
            if not artifact.is_file() or _sha256_file(artifact) != expected_digest:
                raise RuntimeError(f"M4.0 artifact digest mismatch: {artifact}")
    try:
        sources: object = raw["sources"]
        if not isinstance(sources, dict):
            raise TypeError("sources must be an object")
        inventory: object = sources["inventory"]
        if not isinstance(inventory, dict):
            raise TypeError("sources.inventory must be an object")
        source_rows: object = inventory["sources"]
        image_roots: dict[str, Path] = _source_image_roots(
            source_rows,
            schema_version=schema_version,
        )
    except (KeyError, TypeError) as error:
        raise RuntimeError(
            "M4.0 manifest lacks an explicit source-root mapping"
        ) from error
    return CorpusManifest(
        root=root,
        digest=sha256(raw_bytes).hexdigest(),
        schema_version=schema_version,
        raw=raw,
        image_roots=image_roots,
    )


def load_route_table(
    corpus: CorpusManifest,
    *,
    route: BackboneRoute,
    split: str,
    native_data_mode: NativeDataMode | None = None,
) -> pa.Table:
    """Join selected M4.0 prompt and view columns once through DuckDB.

    Args:
        corpus (CorpusManifest): Verified upstream corpus.
        route (BackboneRoute): Route view table to load.
        split (str): ``train`` or ``val``.
        native_data_mode (NativeDataMode | None): Explicit v5
            native-view subset; absent for every earlier corpus.

    Returns:
        pa.Table: Stable-ID-ordered Arrow-backed joined index.

    Raises:
        ValueError: Split is invalid.
        RuntimeError: Required shards or columns are absent.
    """
    if split not in {"train", "val"}:
        raise ValueError("split must be train or val")
    validate_native_data_contract(
        route,
        native_data_mode,
        corpus.schema_version,
    )
    prompt_glob: Path = corpus.root / f"prompts/{split}/part-*.parquet"
    view_glob: Path = corpus.root / f"views/{route.corpus_route}/{split}/part-*.parquet"
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    canvas_projection: str = (
        "v.canvas_top, v.canvas_left, v.canvas_bottom, v.canvas_right"
        if corpus.schema_version
        in {M40_TILED_SCHEMA_VERSION, M40_NATIVE_MULTISCALE_SCHEMA_VERSION}
        else (
            "NULL::INTEGER AS canvas_top, NULL::INTEGER AS canvas_left, "
            "NULL::INTEGER AS canvas_bottom, NULL::INTEGER AS canvas_right"
        )
    )
    view_filter: str = ""
    parameters: list[str] = [str(view_glob), str(prompt_glob)]
    if native_data_mode is not None:
        selected_view_kinds: tuple[str, ...] = native_data_mode.view_kinds
        placeholders: str = ", ".join("?" for _value in selected_view_kinds)
        view_filter = f"WHERE v.view_kind IN ({placeholders})"
        parameters.extend(selected_view_kinds)
    sql: str = f"""
        SELECT
            v.sample_id, v.vision_view_id, v.base_example_id, v.physical_id,
            p.image_root_key, p.image_relative_path, p.prompt_text, p.target_category_ids,
            p.target_present, p.negative_kind, p.source_aggregate,
            p.provenance_stratum, v.view_kind, v.resize_height, v.resize_width,
            v.crop_top, v.crop_left, v.crop_bottom, v.crop_right,
            {canvas_projection},
            v.grid_height, v.grid_width, v.labels, v.positive_cells, v.repeat_count,
            v.resolution_bucket
        FROM read_parquet(?) AS v
        INNER JOIN read_parquet(?) AS p USING (base_example_id)
        {view_filter}
        ORDER BY v.sample_id
    """
    try:
        table: pa.Table = connection.execute(sql, parameters).to_arrow_table()
    except duckdb.Error as error:
        raise RuntimeError(
            f"cannot join M4.0 route={route.value} split={split}"
        ) from error
    finally:
        connection.close()
    if table.num_rows <= 0:
        raise RuntimeError(f"M4.0 route={route.value} split={split} is empty")
    if (
        corpus.schema_version
        in {M40_TILED_SCHEMA_VERSION, M40_NATIVE_MULTISCALE_SCHEMA_VERSION}
        and route.corpus_route == "patch32"
    ):
        for column_name in (
            "canvas_top",
            "canvas_left",
            "canvas_bottom",
            "canvas_right",
        ):
            if table.column(column_name).null_count != 0:
                raise RuntimeError(
                    f"M4.0 corpus-v4 {column_name} contains null tile geometry"
                )
    if native_data_mode is not None:
        expected_view_kinds: frozenset[str] = frozenset(native_data_mode.view_kinds)
        actual_view_kinds: frozenset[str] = frozenset(
            cast(list[str], table.column("view_kind").to_pylist())
        )
        if actual_view_kinds != expected_view_kinds:
            raise RuntimeError(
                "M4.0 corpus-v5 native view kinds differ from the requested "
                f"data mode: expected={sorted(expected_view_kinds)} "
                f"actual={sorted(actual_view_kinds)}"
            )
    return table


def validate_route_fairness(patch32: pa.Table, naflex: pa.Table) -> None:
    """Require identical physical images and semantic base examples by route.

    Args:
        patch32 (pa.Table): Joined Patch32 split table.
        naflex (pa.Table): Joined NaFlex split table.

    Returns:
        None.

    Raises:
        RuntimeError: Physical/base-example sets or prompt metadata differ.
    """
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    connection.register("patch32", patch32)
    connection.register("naflex", naflex)
    projection: str = (
        "base_example_id, physical_id, prompt_text, target_category_ids, "
        "target_present, negative_kind"
    )
    query: str = f"""
        WITH p AS (SELECT DISTINCT {projection} FROM patch32),
             n AS (SELECT DISTINCT {projection} FROM naflex)
        SELECT
          (SELECT count(*) FROM (SELECT * FROM p EXCEPT SELECT * FROM n)) AS p_only,
          (SELECT count(*) FROM (SELECT * FROM n EXCEPT SELECT * FROM p)) AS n_only,
          (SELECT count(*) FROM (
             SELECT DISTINCT physical_id FROM patch32
             EXCEPT SELECT DISTINCT physical_id FROM naflex)) AS p_image_only,
          (SELECT count(*) FROM (
             SELECT DISTINCT physical_id FROM naflex
             EXCEPT SELECT DISTINCT physical_id FROM patch32)) AS n_image_only
    """
    result: tuple[int, int, int, int] = cast(
        tuple[int, int, int, int], connection.execute(query).fetchone()
    )
    connection.close()
    if any(count != 0 for count in result):
        raise RuntimeError(
            "route fairness mismatch: "
            f"patch32_only={result[0]} naflex_only={result[1]} "
            f"patch32_image_only={result[2]} naflex_image_only={result[3]}"
        )


def _sample_from_table(table: pa.Table, index: int) -> RouteSample:
    """Construct one typed sample from an Arrow row.

    Args:
        table (pa.Table): Joined route table.
        index (int): Physical row index.

    Returns:
        RouteSample: Validated immutable sample.
    """

    def value(name: str) -> object:
        """Read one Arrow scalar as a Python value.

        Args:
            name (str): Column name.

        Returns:
            object: Scalar Python value.
        """
        return table.column(name)[index].as_py()

    return RouteSample(
        sample_id=str(value("sample_id")),
        vision_view_id=str(value("vision_view_id")),
        base_example_id=str(value("base_example_id")),
        physical_id=str(value("physical_id")),
        image_root_key=str(value("image_root_key")),
        image_relative_path=str(value("image_relative_path")),
        prompt_text=str(value("prompt_text")),
        target_category_ids=tuple(cast(list[str], value("target_category_ids"))),
        target_present=bool(value("target_present")),
        negative_kind=str(value("negative_kind")),
        source_aggregate=str(value("source_aggregate")),
        provenance_stratum=str(value("provenance_stratum")),
        view_kind=str(value("view_kind")),
        resize_height=int(cast(int, value("resize_height"))),
        resize_width=int(cast(int, value("resize_width"))),
        crop_top=cast(int | None, value("crop_top")),
        crop_left=cast(int | None, value("crop_left")),
        crop_bottom=cast(int | None, value("crop_bottom")),
        crop_right=cast(int | None, value("crop_right")),
        grid_height=int(cast(int, value("grid_height"))),
        grid_width=int(cast(int, value("grid_width"))),
        labels=tuple(cast(list[bool], value("labels"))),
        repeat_count=int(cast(int, value("repeat_count"))),
        resolution_bucket=cast(str | None, value("resolution_bucket")),
        canvas_top=cast(int | None, value("canvas_top")),
        canvas_left=cast(int | None, value("canvas_left")),
        canvas_bottom=cast(int | None, value("canvas_bottom")),
        canvas_right=cast(int | None, value("canvas_right")),
    )


class ArrowRouteDataset(Dataset[RouteSample]):
    """Arrow-backed M4.0 index with lazy repeat expansion.

    Attributes:
        table (pa.Table): Joined prompt/view columns.
        split (str): Train or validation.
        patch_counts (tuple[int, ...]): Cached logical-stream patch counts,
            including training repeats exactly once.
    """

    def __init__(self, table: pa.Table, *, split: str) -> None:
        """Build a compact cumulative repeat index.

        Args:
            table (pa.Table): Joined M4.0 route table.
            split (str): ``train`` applies repeats; ``val`` ignores them.

        Raises:
            ValueError: Split or repeat values are invalid.
        """
        if split not in {"train", "val"}:
            raise ValueError("split must be train or val")
        self.table: pa.Table = table
        self.split: str = split
        repeats: list[int] = cast(list[int], table.column("repeat_count").to_pylist())
        grid_heights: list[int] = cast(
            list[int], table.column("grid_height").to_pylist()
        )
        grid_widths: list[int] = cast(list[int], table.column("grid_width").to_pylist())
        if any(repeat <= 0 for repeat in repeats):
            raise ValueError("repeat_count must be positive")
        physical_patch_counts: list[int] = [
            height * width
            for height, width in zip(grid_heights, grid_widths, strict=True)
        ]
        if any(count <= 0 for count in physical_patch_counts):
            raise ValueError("grid dimensions must yield a positive patch count")
        if split == "val":
            repeats = [1] * len(repeats)
        cumulative: list[int] = []
        logical_patch_counts: list[int] = []
        total: int = 0
        for repeat, patch_count in zip(repeats, physical_patch_counts, strict=True):
            total += repeat
            cumulative.append(total)
            logical_patch_counts.extend([patch_count] * repeat)
        self._cumulative: tuple[int, ...] = tuple(cumulative)
        self.patch_counts: tuple[int, ...] = tuple(logical_patch_counts)

    def __len__(self) -> int:
        """Return effective emitted-view count.

        Returns:
            int: Sum of training repeats or raw validation rows.
        """
        return self._cumulative[-1] if self._cumulative else 0

    def __getitem__(self, index: int) -> RouteSample:
        """Read one logical sample without materializing all rows as dicts.

        Args:
            index (int): Python-style logical index.

        Returns:
            RouteSample: Joined prompt/view row.

        Raises:
            IndexError: Index is outside the effective dataset.
        """
        length: int = len(self)
        normalized: int = index + length if index < 0 else index
        if normalized < 0 or normalized >= length:
            raise IndexError(index)
        physical_index: int = bisect_right(self._cumulative, normalized)
        return _sample_from_table(self.table, physical_index)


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
        tuple[torch.Tensor, torch.Tensor]: Long IDs and bool mask, each ``(C,64)``.

    Raises:
        ValueError: The fixed contract is changed or content exceeds 1,008 tokens.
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
        RuntimeError: Tokenizer lacks an EOS or usable padding ID.
    """
    encode = getattr(tokenizer, "encode")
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


def reconstruct_view(
    sample: RouteSample,
    corpus: CorpusManifest | Mapping[str, Path],
) -> Image.Image:
    """Reconstruct one exact M4.0 RGB view without model-side resizing.

    Args:
        sample (RouteSample): Stored transform recipe.
        corpus (CorpusManifest | Mapping[str, Path]): Verified manifest, or an
            explicit source-root map used by focused tests.

    Returns:
        Image.Image: RGB model input at exact declared dimensions.

    Raises:
        RuntimeError: The source or reconstructed geometry is invalid.
    """
    if isinstance(corpus, CorpusManifest):
        source: Path = corpus.resolve_image_path(
            sample.image_root_key,
            sample.image_relative_path,
        )
    else:
        relative: Path = Path(sample.image_relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError("M4.0 image path must be source-root-relative")
        try:
            source_root: Path = corpus[sample.image_root_key]
        except KeyError as error:
            raise RuntimeError(
                f"M4.0 image_root_key has no published root: {sample.image_root_key}"
            ) from error
        source = source_root / relative
    try:
        with Image.open(source) as opened:
            image: Image.Image = ImageOps.exif_transpose(opened).convert("RGB")
    except OSError as error:
        raise RuntimeError(f"cannot decode source image: {source}") from error
    if (
        isinstance(corpus, CorpusManifest)
        and corpus.schema_version in M40_PRODUCTION_SCHEMA_VERSIONS
    ):
        actual_physical_id: str = _physical_pixel_digest(image)
        if actual_physical_id != sample.physical_id:
            raise RuntimeError(
                "source RGB does not match M4.0 physical_id: "
                f"sample={sample.sample_id} source={source} "
                f"expected={sample.physical_id} actual={actual_physical_id}"
            )
    image = image.resize(
        (sample.resize_width, sample.resize_height),
        resample=Image.Resampling.BILINEAR,
    )
    if sample.crop_top is not None:
        image = image.crop(
            (
                cast(int, sample.crop_left),
                cast(int, sample.crop_top),
                cast(int, sample.crop_right),
                cast(int, sample.crop_bottom),
            )
        )
    expected: tuple[int, int] = (
        sample.grid_width * (32 if sample.view_kind.startswith("patch32") else 16),
        sample.grid_height * (32 if sample.view_kind.startswith("patch32") else 16),
    )
    if image.size != expected:
        raise RuntimeError(
            f"reconstructed size {image.size} disagrees with grid-derived {expected}"
        )
    return image


def normalized_image_tensor(image: Image.Image) -> torch.Tensor:
    """Convert RGB uint8 pixels to the SigLIP2 ``[-1,1]`` contract.

    Args:
        image (Image.Image): RGB image.

    Returns:
        torch.Tensor: FP32 normalized tensor of shape ``(3,H,W)``.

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


def prepare_vision_image(
    sample: RouteSample,
    corpus: CorpusManifest | Mapping[str, Path],
    route: BackboneRoute,
) -> torch.Tensor:
    """Reconstruct and normalize one route-specific model input.

    NaFlex-128 deliberately reconstructs the complete Patch32 recipe first,
    including its crop, and only then downsamples the finished view.

    Args:
        sample (RouteSample): Stored M4.0 transform recipe.
        corpus (CorpusManifest | Mapping[str, Path]): Verified source mapping.
        route (BackboneRoute): Experiment input route.

    Returns:
        torch.Tensor: Normalized channel-first image.

    Raises:
        RuntimeError: The NaFlex-128 source is not the exact Patch32 view.
    """
    image: Image.Image = reconstruct_view(sample, corpus)
    post_view_size: tuple[int, int] | None = route.post_view_size
    if post_view_size is not None:
        if not image.size == (256, 256):
            raise RuntimeError("naflex_128 requires a reconstructed 256x256 view")
        image = image.resize(post_view_size, resample=Image.Resampling.BILINEAR)
    return normalized_image_tensor(image)


def pack_naflex_patches(image: torch.Tensor) -> torch.Tensor:
    """Pack one normalized image in Hugging Face SigLIP2 row-major order.

    Args:
        image (torch.Tensor): Tensor of shape ``(3,H,W)`` with dimensions
            divisible by 16.

    Returns:
        torch.Tensor: Packed patches of shape ``(H/16*W/16, 768)``.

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


def _collate_global_tile_geometry(
    samples: Sequence[RouteSample] | None,
    *,
    batch_size: int,
) -> GlobalTileGeometry | None:
    """Collate optional corpus-v4 canvas coordinates for the vision tower.

    Args:
        samples (Sequence[RouteSample] | None): Rows corresponding one-to-one
            with the image tensors, or ``None`` for legacy/direct callers.
        batch_size (int): Number of image tensors in the batch.

    Returns:
        GlobalTileGeometry | None: Batched canvas-grid shapes and tile indices,
            or ``None`` when every row predates corpus v4.

    Raises:
        ValueError: Sample cardinality differs or old/new geometry is mixed.
    """
    if samples is None:
        return None
    if len(samples) != batch_size:
        raise ValueError("vision samples must correspond one-to-one with images")
    coordinates: list[tuple[tuple[int, int], tuple[int, int]] | None] = [
        sample.global_tile_coordinates for sample in samples
    ]
    if all(coordinate is None for coordinate in coordinates):
        return None
    if any(coordinate is None for coordinate in coordinates):
        raise ValueError("cannot mix corpus-v4 tiled and legacy views in one batch")
    concrete: list[tuple[tuple[int, int], tuple[int, int]]] = cast(
        list[tuple[tuple[int, int], tuple[int, int]]], coordinates
    )
    tile_grid_shapes: torch.Tensor = torch.tensor(  # (B, 2)
        [coordinate[0] for coordinate in concrete], dtype=torch.long
    )
    tile_indices: torch.Tensor = torch.tensor(  # (B, 2)
        [coordinate[1] for coordinate in concrete], dtype=torch.long
    )
    return GlobalTileGeometry(
        tile_grid_shapes=tile_grid_shapes,
        tile_indices=tile_indices,
    )


def collate_vision(
    images: Sequence[torch.Tensor],
    route: BackboneRoute,
    samples: Sequence[RouteSample] | None = None,
) -> VisionInputs:
    """Batch normalized Patch32 images or ragged packed NaFlex patches.

    Args:
        images (Sequence[torch.Tensor]): Normalized ``(3,H,W)`` tensors.
        route (BackboneRoute): Model input contract.
        samples (Sequence[RouteSample] | None): Optional matching corpus rows;
            corpus-v4 rows supply canvas-relative global tile coordinates.

    Returns:
        VisionInputs: Typed model input container.

    Raises:
        ValueError: Input list is empty or route geometry is invalid.
    """
    if not images:
        raise ValueError("cannot collate an empty image batch")
    global_tile_geometry: GlobalTileGeometry | None = _collate_global_tile_geometry(
        samples,
        batch_size=len(images),
    )
    if route is BackboneRoute.PATCH32:
        if any(tuple(image.shape) != (3, 256, 256) for image in images):
            raise ValueError("Patch32 inputs must all have shape (3,256,256)")
        pixel_values: torch.Tensor = torch.stack(
            list(images), dim=0
        )  # (B, 3, 256, 256)
        return Patch32VisionInputs(
            pixel_values=pixel_values,
            global_tile_geometry=global_tile_geometry,
        )
    if route is BackboneRoute.NAFLEX_128 and any(
        not tuple(image.shape) == (3, 128, 128) for image in images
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


def collate_labels(samples: Sequence[RouteSample]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad row-major labels while keeping geometric padding out of the loss.

    Args:
        samples (Sequence[RouteSample]): Non-empty sample list.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: FP32 labels and bool mask, shape
        ``(B,P_max)``.

    Raises:
        ValueError: Samples are empty.
    """
    if not samples:
        raise ValueError("cannot collate empty labels")
    maximum: int = max(len(sample.labels) for sample in samples)
    labels: torch.Tensor = torch.zeros(
        (len(samples), maximum), dtype=torch.float32
    )  # (B, P_max)
    mask: torch.Tensor = torch.zeros(
        (len(samples), maximum), dtype=torch.bool
    )  # (B, P_max)
    for index, sample in enumerate(samples):
        length: int = len(sample.labels)
        labels[index, :length] = torch.tensor(sample.labels, dtype=torch.float32)
        mask[index, :length] = True
    return labels, mask


def collate_tokenized(
    tokenized: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad only the chunk axis with dummy all-false windows.

    Args:
        tokenized (Sequence[tuple[torch.Tensor, torch.Tensor]]): Per-prompt
            chunk64 tensors.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: IDs and masks of shape ``(B,C_max,64)``.

    Raises:
        ValueError: Input is empty or violates chunk64 shape.
    """
    if not tokenized:
        raise ValueError("cannot collate zero tokenized prompts")
    max_chunks: int = max(int(ids.shape[0]) for ids, _mask in tokenized)
    batch_ids: torch.Tensor = torch.zeros(
        (len(tokenized), max_chunks, 64), dtype=torch.long
    )  # (B, C_max, 64)
    batch_mask: torch.Tensor = torch.zeros(
        (len(tokenized), max_chunks, 64), dtype=torch.bool
    )  # (B, C_max, 64)
    for index, (ids, mask) in enumerate(tokenized):
        if ids.ndim != 2 or tuple(ids.shape[1:]) != (64,) or ids.shape != mask.shape:
            raise ValueError("tokenized prompts must have equal (C,64) IDs/masks")
        chunks: int = int(ids.shape[0])
        batch_ids[index, :chunks] = ids
        batch_mask[index, :chunks] = mask.to(torch.bool)
    return batch_ids, batch_mask


def _collate_feature_records(
    records: Sequence[FeatureRecord], *, vision: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Pad cached ragged features into one batch.

    Args:
        records (Sequence[FeatureRecord]): Cache records.
        vision (bool): Whether spatial shapes are required.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]: Hidden states,
        masks, and optional spatial shapes.
    """
    maximum: int = max(int(record.hidden.shape[0]) for record in records)
    width: int = int(records[0].hidden.shape[-1])
    hidden: torch.Tensor = torch.zeros(
        (len(records), maximum, width), dtype=torch.bfloat16
    )  # (B, L_max, H_tower), H_tower is 768 or 1152 for M4.9.
    mask: torch.Tensor = torch.zeros(
        (len(records), maximum), dtype=torch.bool
    )  # (B, L_max)
    shapes: torch.Tensor | None = (
        torch.empty((len(records), 2), dtype=torch.long) if vision else None
    )  # (B, 2) or None
    for index, record in enumerate(records):
        length: int = int(record.hidden.shape[0])
        hidden[index, :length] = record.hidden
        mask[index, :length] = record.attention_mask
        if vision:
            if record.spatial_shape is None or shapes is None:
                raise ValueError("vision feature cache record lacks spatial shape")
            shapes[index] = torch.tensor(record.spatial_shape, dtype=torch.long)
    return hidden, mask, shapes


def collate_cached_vision(
    samples: Sequence[RouteSample], reader: FeatureCacheReader
) -> VisionFeatures:
    """Load and collate Stage-1 cached vision features.

    Args:
        samples (Sequence[RouteSample]): Batch samples.
        reader (FeatureCacheReader): Matching route/split vision cache.

    Returns:
        VisionFeatures: Padded BF16 features with masks and geometry.
    """
    records: list[FeatureRecord] = reader.get_many(
        [sample.vision_view_id for sample in samples]
    )
    hidden, mask, shapes = _collate_feature_records(records, vision=True)
    if shapes is None:
        raise RuntimeError("vision collation unexpectedly omitted shapes")
    return VisionFeatures(hidden=hidden, attention_mask=mask, spatial_shapes=shapes)


def collate_cached_text(
    samples: Sequence[RouteSample], reader: FeatureCacheReader
) -> TextFeatures:
    """Load and collate Stage-1/2 cached text features.

    Args:
        samples (Sequence[RouteSample]): Batch samples.
        reader (FeatureCacheReader): Matching route/split text cache.

    Returns:
        TextFeatures: Padded BF16 states and bool masks.
    """
    records: list[FeatureRecord] = reader.get_many(
        [sample.base_example_id for sample in samples]
    )
    hidden, mask, _shapes = _collate_feature_records(records, vision=False)
    return TextFeatures(hidden=hidden, attention_mask=mask)
