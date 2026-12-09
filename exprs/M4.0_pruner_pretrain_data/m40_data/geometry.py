# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Deterministic image geometry and direct scorer-token rasterization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from numpy.typing import NDArray
from PIL import Image

BoolMask = NDArray[np.bool_]
RgbArray = NDArray[np.uint8]

# Versioned salt for deterministic outer-crop selection and manifest identity.
PATCH32_TILED_GEOMETRY_VERSION: str = "m4.0-patch32-tiled-v1"
# The fixed tile size matches the SigLIP2 Patch32 deployment input contract.
PATCH32_TILE_SIZE: int = 256
# Native NaFlex consumes one token per 16-square image patch.
NAFLEX_PATCH_SIZE: int = 16
# Versioned policy and view-kind names are part of corpus-v5 identity.
NAFLEX_NATIVE_MULTISCALE_GEOMETRY_VERSION: str = "m4.0-naflex-native-multiscale-v1"
NAFLEX_DOWNSCALE_VIEW_KIND: str = "naflex_downscale"
NAFLEX_NO_DOWNSCALE_VIEW_KIND: str = "naflex_no_downscale"


@dataclass(frozen=True, slots=True)
class CropBox:
    """Integer half-open crop coordinates.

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
        """Return crop height.

        Returns:
            int: Number of rows.
        """
        return self.bottom - self.top

    @property
    def width(self) -> int:
        """Return crop width.

        Returns:
            int: Number of columns.
        """
        return self.right - self.left


@dataclass(frozen=True, slots=True)
class ViewRecipe:
    """A complete resize and optional crop operation.

    Attributes:
        resize_height (int): Height after resizing and before cropping.
        resize_width (int): Width after resizing and before cropping.
        crop (CropBox | None): Optional crop in resized coordinates.
        grid_height (int): Output scorer-token rows.
        grid_width (int): Output scorer-token columns.
        interpolation (str): RGB interpolation contract.
        canvas (CropBox | None): Optional enclosing aligned canvas in resized
            image coordinates. Corpus v4 tiles use this to retain their global
            position after an outer crop.
    """

    resize_height: int
    resize_width: int
    crop: CropBox | None
    grid_height: int
    grid_width: int
    interpolation: str = "pil_bilinear"
    canvas: CropBox | None = None

    @property
    def output_size(self) -> tuple[int, int]:
        """Return final ``(height, width)``.

        Returns:
            tuple[int, int]: Final image dimensions.
        """
        if self.crop is None:
            return self.resize_height, self.resize_width
        return self.crop.height, self.crop.width


@dataclass(frozen=True, slots=True)
class NaFlexRecipe:
    """NaFlex whole-image recipe and diagnostic metadata.

    Attributes:
        view (ViewRecipe): Executable whole-image resize.
        requested_cap (int | None): User-requested patch cap, or ``None`` for
            a transformation that has no cap.
        selected_cap (int | None): Memory-approved cap used by this artifact,
            or ``None`` when the transformation is intrinsically uncapped.
        native_patch_area (float): Continuous source patch area.
        scale (float): Selected spatial resize scale.
        bucket (str): Resize-policy branch label.
    """

    view: ViewRecipe
    requested_cap: int | None
    selected_cap: int | None
    native_patch_area: float
    scale: float
    bucket: str


@dataclass(frozen=True, slots=True)
class Patch32TiledBranch:
    """One aligned canvas and all of its non-overlapping Patch32 tiles.

    Attributes:
        view_kind (str): Stable branch-specific published view kind.
        canvas (CropBox): Enclosing canvas in resized image coordinates.
        tiles (tuple[ViewRecipe, ...]): Complete row-major tile inventory.
    """

    view_kind: str
    canvas: CropBox
    tiles: tuple[ViewRecipe, ...]


def round_half_up(value: float) -> int:
    """Round a non-negative number using ``floor(x + 0.5)``.

    Args:
        value (float): Non-negative finite input.

    Returns:
        int: Rounded result.

    Raises:
        ValueError: Input is negative or non-finite.
    """
    if value < 0.0 or not math.isfinite(value):
        raise ValueError("round_half_up requires a finite non-negative value")
    return math.floor(value + 0.5)


def round_to_nearest_multiple_half_up(value: int, multiple: int) -> int:
    """Round a positive integer to its nearest positive aligned value.

    Exact half-way values select the larger multiple.  The result is clamped
    to one positive multiple because a valid image axis can never become zero.
    Integer remainder arithmetic avoids floating-point ambiguity at ties.

    Args:
        value (int): Positive source-axis length.
        multiple (int): Positive alignment unit.

    Returns:
        int: Nearest positive multiple, with half-way ties rounded upward.

    Raises:
        ValueError: Either argument is non-positive.
    """
    if value <= 0 or multiple <= 0:
        raise ValueError("value and multiple must be positive")
    lower: int = (value // multiple) * multiple
    remainder: int = value - lower
    rounded: int = lower + multiple if remainder * 2 >= multiple else lower
    return max(multiple, rounded)


def short_edge_resize(height: int, width: int, edge: int = 256) -> tuple[int, int]:
    """Upscale only when an image axis is below the requested edge.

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


def tile_origins(length: int, tile_size: int = 256) -> tuple[int, ...]:
    """Enumerate regular origins plus one edge-aligned remainder tile.

    Args:
        length (int): Aligned image-axis length.
        tile_size (int): Square tile size.

    Returns:
        tuple[int, ...]: Sorted distinct origins.

    Raises:
        ValueError: The aligned length is smaller than the tile.
    """
    if tile_size <= 0 or length < tile_size:
        raise ValueError("length must be at least one positive tile")
    origins: list[int] = list(range(0, length - tile_size + 1, tile_size))
    origins.append(length - tile_size)
    return tuple(sorted(set(origins)))


def deployment_tiles(
    height: int, width: int, tile_size: int = 256
) -> tuple[CropBox, ...]:
    """Return the top-to-bottom, left-to-right deployment tile grid.

    Args:
        height (int): Resized image height.
        width (int): Resized image width.
        tile_size (int): Square crop side.

    Returns:
        tuple[CropBox, ...]: Deterministically ordered half-open crops.
    """
    rows: tuple[int, ...] = tile_origins(height, tile_size)
    columns: tuple[int, ...] = tile_origins(width, tile_size)
    return tuple(
        CropBox(top, left, top + tile_size, left + tile_size)
        for top in rows
        for left in columns
    )


def patch32_global_recipe() -> ViewRecipe:
    """Create the fixed 256-square whole-image recipe.

    Returns:
        ViewRecipe: Fixed Patch32 global recipe.
    """
    return ViewRecipe(256, 256, None, 8, 8)


def patch32_tile_recipes(height: int, width: int) -> tuple[ViewRecipe, ...]:
    """Create all deployment-tile recipes after optional short-edge upscaling.

    Args:
        height (int): Source height.
        width (int): Source width.

    Returns:
        tuple[ViewRecipe, ...]: Complete deterministic tile inventory.
    """
    resized_height: int
    resized_width: int
    resized_height, resized_width = short_edge_resize(height, width)
    crops: tuple[CropBox, ...] = deployment_tiles(resized_height, resized_width)
    return tuple(
        ViewRecipe(resized_height, resized_width, crop, 8, 8) for crop in crops
    )


def _ceil_to_multiple(value: int, multiple: int) -> int:
    """Round one positive integer upward to a positive multiple.

    Args:
        value (int): Positive source value.
        multiple (int): Positive alignment.

    Returns:
        int: Smallest aligned value greater than or equal to ``value``.

    Raises:
        ValueError: Either input is non-positive.
    """
    if value <= 0 or multiple <= 0:
        raise ValueError("value and multiple must be positive")
    return ((value + multiple - 1) // multiple) * multiple


def _deterministic_crop_offset(
    physical_id: str,
    seed: int,
    axis: str,
    maximum: int,
) -> int:
    """Choose one reproducible integer outer-crop offset.

    Args:
        physical_id (str): Canonical decoded-pixel identity.
        seed (int): Corpus-global deterministic seed.
        axis (str): ``height`` or ``width`` domain separator.
        maximum (int): Largest inclusive legal offset.

    Returns:
        int: Uniform hash-derived integer in ``[0, maximum]``.

    Raises:
        ValueError: Identity, axis, or maximum is invalid.
    """
    if not physical_id:
        raise ValueError("physical_id must be non-empty")
    if axis not in {"height", "width"}:
        raise ValueError("crop-offset axis must be height or width")
    if maximum < 0:
        raise ValueError("maximum crop offset must be non-negative")
    payload: str = f"{PATCH32_TILED_GEOMETRY_VERSION}\0{seed}\0{physical_id}\0{axis}"
    hashed: int = int.from_bytes(sha256(payload.encode("utf-8")).digest(), "big")
    return hashed % (maximum + 1)


def _aligned_canvas_tiles(
    resize_height: int,
    resize_width: int,
    canvas: CropBox,
) -> tuple[ViewRecipe, ...]:
    """Tile one aligned canvas completely in deterministic row-major order.

    Args:
        resize_height (int): Full resized-image height.
        resize_width (int): Full resized-image width.
        canvas (CropBox): Aligned enclosing canvas in resized coordinates.

    Returns:
        tuple[ViewRecipe, ...]: Non-overlapping 256-square tile recipes.

    Raises:
        ValueError: Canvas bounds or alignment violate the v4 contract.
    """
    if resize_height <= 0 or resize_width <= 0:
        raise ValueError("resize dimensions must be positive")
    if (
        canvas.top < 0
        or canvas.left < 0
        or canvas.bottom > resize_height
        or canvas.right > resize_width
        or canvas.top >= canvas.bottom
        or canvas.left >= canvas.right
    ):
        raise ValueError("canvas must be a non-empty subset of the resized image")
    if canvas.height % PATCH32_TILE_SIZE != 0 or canvas.width % PATCH32_TILE_SIZE != 0:
        raise ValueError("canvas axes must be multiples of 256")
    return tuple(
        ViewRecipe(
            resize_height=resize_height,
            resize_width=resize_width,
            crop=CropBox(
                top,
                left,
                top + PATCH32_TILE_SIZE,
                left + PATCH32_TILE_SIZE,
            ),
            grid_height=8,
            grid_width=8,
            canvas=canvas,
        )
        for top in range(canvas.top, canvas.bottom, PATCH32_TILE_SIZE)
        for left in range(canvas.left, canvas.right, PATCH32_TILE_SIZE)
    )


def patch32_tiled_branches(
    height: int,
    width: int,
    physical_id: str,
    seed: int = 42,
) -> tuple[Patch32TiledBranch, ...]:
    """Build the complete corpus-v4 ceil and optional floor-crop branches.

    The ceil branch directly stretches each source axis to its next multiple of
    256. The optional floor branch first raises a sub-256 short edge while
    preserving aspect ratio, chooses one deterministic outer crop whose axes
    are floor multiples of 256, and then emits every tile. The square/aligned
    skip decision intentionally uses the original dimensions.

    Args:
        height (int): Original canonical image height.
        width (int): Original canonical image width.
        physical_id (str): Canonical decoded-pixel identity.
        seed (int): Corpus-global deterministic crop seed.

    Returns:
        tuple[Patch32TiledBranch, ...]: Ceil branch followed by at most one
            distinct floor-crop branch.

    Raises:
        ValueError: Dimensions or physical identity are invalid.
    """
    if height <= 0 or width <= 0:
        raise ValueError("source dimensions must be positive")
    if not physical_id:
        raise ValueError("physical_id must be non-empty")
    ceil_height: int = _ceil_to_multiple(height, PATCH32_TILE_SIZE)
    ceil_width: int = _ceil_to_multiple(width, PATCH32_TILE_SIZE)
    ceil_canvas: CropBox = CropBox(0, 0, ceil_height, ceil_width)
    ceil_tiles: tuple[ViewRecipe, ...] = _aligned_canvas_tiles(
        ceil_height,
        ceil_width,
        ceil_canvas,
    )
    branches: list[Patch32TiledBranch] = [
        Patch32TiledBranch("patch32_ceil_tile", ceil_canvas, ceil_tiles)
    ]
    if height == width or (
        height % PATCH32_TILE_SIZE == 0 and width % PATCH32_TILE_SIZE == 0
    ):
        return tuple(branches)

    floor_resize_height: int
    floor_resize_width: int
    floor_resize_height, floor_resize_width = short_edge_resize(
        height,
        width,
        PATCH32_TILE_SIZE,
    )
    floor_height: int = (floor_resize_height // PATCH32_TILE_SIZE) * PATCH32_TILE_SIZE
    floor_width: int = (floor_resize_width // PATCH32_TILE_SIZE) * PATCH32_TILE_SIZE
    top: int = _deterministic_crop_offset(
        physical_id,
        seed,
        "height",
        floor_resize_height - floor_height,
    )
    left: int = _deterministic_crop_offset(
        physical_id,
        seed,
        "width",
        floor_resize_width - floor_width,
    )
    floor_canvas: CropBox = CropBox(
        top,
        left,
        top + floor_height,
        left + floor_width,
    )
    floor_tiles: tuple[ViewRecipe, ...] = _aligned_canvas_tiles(
        floor_resize_height,
        floor_resize_width,
        floor_canvas,
    )
    if floor_tiles != ceil_tiles:
        branches.append(
            Patch32TiledBranch(
                "patch32_floor_crop_tile",
                floor_canvas,
                floor_tiles,
            )
        )
    return tuple(branches)


def naflex_recipe(
    height: int,
    width: int,
    selected_cap: int = 3_600,
    requested_cap: int = 3_600,
) -> NaFlexRecipe:
    """Choose an aspect-preserving patch16 grid under the settled policy.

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


def naflex_downscale_recipe(height: int, width: int) -> NaFlexRecipe:
    """Create the corpus-v5 half-resolution whole-image NaFlex view.

    Each source axis is independently rounded to its nearest multiple of 32,
    with exact ties rounded upward, and is then halved.  The resulting axes are
    therefore Patch16-aligned without applying the no-downscale patch cap.

    Args:
        height (int): Original source height in pixels.
        width (int): Original source width in pixels.

    Returns:
        NaFlexRecipe: Uncropped Patch16-aligned downscale recipe.

    Raises:
        ValueError: Either source dimension is non-positive.
    """
    rounded_height: int = round_to_nearest_multiple_half_up(height, 32)
    rounded_width: int = round_to_nearest_multiple_half_up(width, 32)
    resize_height: int = rounded_height // 2
    resize_width: int = rounded_width // 2
    grid_height: int = resize_height // NAFLEX_PATCH_SIZE
    grid_width: int = resize_width // NAFLEX_PATCH_SIZE
    scale: float = math.sqrt((resize_height * resize_width) / float(height * width))
    return NaFlexRecipe(
        view=ViewRecipe(
            resize_height=resize_height,
            resize_width=resize_width,
            crop=None,
            grid_height=grid_height,
            grid_width=grid_width,
        ),
        requested_cap=None,
        selected_cap=None,
        native_patch_area=(height / NAFLEX_PATCH_SIZE) * (width / NAFLEX_PATCH_SIZE),
        scale=scale,
        bucket="native_multiscale_downscale",
    )


def _closest_capped_patch16_grid(
    grid_height: int,
    grid_width: int,
    patch_cap: int,
) -> tuple[int, int]:
    """Select the closest aspect-preserving grid under one patch cap.

    The floor/ceiling neighbors of the continuous area-preserving scale retain
    the established near-cap behavior. For an extreme aspect ratio, clamping a
    sub-one-patch target axis can make all four neighbors exceed the cap; that
    case falls back to the largest legal value on the long axis. Aspect-ratio
    error, distance from the continuous target, retained patch area, and
    dimensions provide deterministic tie-breakers. Candidate axes may never
    exceed the already-aligned input grid.

    Args:
        grid_height (int): Patch16 rows before cap reduction.
        grid_width (int): Patch16 columns before cap reduction.
        patch_cap (int): Maximum legal patch count.

    Returns:
        tuple[int, int]: Selected grid height and width.

    Raises:
        ValueError: Dimensions/cap are invalid or no legal grid exists.
    """
    if grid_height <= 0 or grid_width <= 0 or patch_cap <= 0:
        raise ValueError("grid dimensions and patch cap must be positive")
    if grid_height * grid_width <= patch_cap:
        return grid_height, grid_width
    target_scale: float = math.sqrt(patch_cap / (grid_height * grid_width))
    target_height: float = grid_height * target_scale
    target_width: float = grid_width * target_scale
    height_options: tuple[int, ...] = tuple(
        sorted({max(1, math.floor(target_height)), max(1, math.ceil(target_height))})
    )
    width_options: tuple[int, ...] = tuple(
        sorted({max(1, math.floor(target_width)), max(1, math.ceil(target_width))})
    )
    source_aspect: float = grid_height / grid_width
    candidates: list[tuple[tuple[float, float, int, int, int], int, int]] = []
    for candidate_height in height_options:
        for candidate_width in width_options:
            patch_count: int = candidate_height * candidate_width
            if (
                candidate_height > grid_height
                or candidate_width > grid_width
                or patch_count > patch_cap
            ):
                continue
            aspect_error: float = abs(
                math.log((candidate_height / candidate_width) / source_aspect)
            )
            distance: float = (
                (candidate_height - target_height) / target_height
            ) ** 2 + ((candidate_width - target_width) / target_width) ** 2
            key: tuple[float, float, int, int, int] = (
                aspect_error,
                distance,
                -patch_count,
                candidate_height,
                candidate_width,
            )
            candidates.append((key, candidate_height, candidate_width))
    if not candidates:
        if target_height < 1.0:
            candidates.append(((0.0, 0.0, -patch_cap, 1, patch_cap), 1, patch_cap))
        elif target_width < 1.0:
            candidates.append(((0.0, 0.0, -patch_cap, patch_cap, 1), patch_cap, 1))
        else:
            raise ValueError(f"no NaFlex grid fits selected cap {patch_cap}")
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1], candidates[0][2]


def naflex_no_downscale_recipe(
    height: int,
    width: int,
    selected_cap: int = 3_600,
    requested_cap: int = 3_600,
) -> NaFlexRecipe:
    """Create the corpus-v5 native-size whole-image NaFlex view.

    Source axes are independently rounded to their nearest multiple of 16 with
    positive half-up ties.  Only a resulting grid above ``selected_cap`` is
    reduced; that reduction preserves aspect ratio as closely as the discrete
    Patch16 grid permits and never enlarges either aligned axis.

    Args:
        height (int): Original source height in pixels.
        width (int): Original source width in pixels.
        selected_cap (int): Memory-approved maximum Patch16 token count.
        requested_cap (int): User-requested cap retained for reporting.

    Returns:
        NaFlexRecipe: Uncropped aligned and optionally capped recipe.

    Raises:
        ValueError: Source dimensions or patch caps are invalid.
    """
    if selected_cap <= 0 or requested_cap < selected_cap:
        raise ValueError("patch caps must be positive and selected <= requested")
    resize_height: int = round_to_nearest_multiple_half_up(height, NAFLEX_PATCH_SIZE)
    resize_width: int = round_to_nearest_multiple_half_up(width, NAFLEX_PATCH_SIZE)
    original_grid_height: int = resize_height // NAFLEX_PATCH_SIZE
    original_grid_width: int = resize_width // NAFLEX_PATCH_SIZE
    grid_height: int
    grid_width: int
    grid_height, grid_width = _closest_capped_patch16_grid(
        original_grid_height,
        original_grid_width,
        selected_cap,
    )
    capped: bool = (grid_height, grid_width) != (
        original_grid_height,
        original_grid_width,
    )
    if capped:
        bucket: str = "downscaled_to_cap"
    else:
        patch_count: int = grid_height * grid_width
        if patch_count == selected_cap:
            bucket = "native_at_cap"
        elif patch_count < min(1_600, selected_cap):
            bucket = "native_below_1600"
        else:
            bucket = "native_below_cap"
    final_height: int = grid_height * NAFLEX_PATCH_SIZE
    final_width: int = grid_width * NAFLEX_PATCH_SIZE
    scale: float = math.sqrt((final_height * final_width) / float(height * width))
    return NaFlexRecipe(
        view=ViewRecipe(
            resize_height=final_height,
            resize_width=final_width,
            crop=None,
            grid_height=grid_height,
            grid_width=grid_width,
        ),
        requested_cap=requested_cap,
        selected_cap=selected_cap,
        native_patch_area=(height / NAFLEX_PATCH_SIZE) * (width / NAFLEX_PATCH_SIZE),
        scale=scale,
        bucket=bucket,
    )


def naflex_native_multiscale_recipes(
    height: int,
    width: int,
    selected_cap: int = 3_600,
    requested_cap: int = 3_600,
) -> tuple[tuple[str, NaFlexRecipe], ...]:
    """Return both ordered corpus-v5 native-NaFlex transformations.

    Args:
        height (int): Original source height in pixels.
        width (int): Original source width in pixels.
        selected_cap (int): No-downscale maximum Patch16 token count.
        requested_cap (int): User-requested cap retained for reporting.

    Returns:
        tuple[tuple[str, NaFlexRecipe], ...]: Downscale then no-downscale view
            kinds and executable recipes.
    """
    return (
        (NAFLEX_DOWNSCALE_VIEW_KIND, naflex_downscale_recipe(height, width)),
        (
            NAFLEX_NO_DOWNSCALE_VIEW_KIND,
            naflex_no_downscale_recipe(
                height,
                width,
                selected_cap=selected_cap,
                requested_cap=requested_cap,
            ),
        ),
    )


def resize_rgb(rgb: RgbArray, height: int, width: int) -> RgbArray:
    """Resize canonical RGB with the pinned SigLIP2 Pillow bilinear kernel.

    Args:
        rgb (RgbArray): Source RGB array shaped ``(H, W, 3)``.
        height (int): Destination height.
        width (int): Destination width.

    Returns:
        RgbArray: Resized uint8 RGB array shaped ``(height, width, 3)``.
    """
    image: Image.Image = Image.fromarray(rgb, mode="RGB")
    resized: Image.Image = image.resize(
        (width, height), resample=Image.Resampling.BILINEAR
    )
    output: RgbArray = np.asarray(resized, dtype=np.uint8)  # (height, width, 3)
    return output


def resize_mask(mask: BoolMask, height: int, width: int) -> BoolMask:
    """Resize a binary mask with exact nearest-neighbor sampling.

    Args:
        mask (BoolMask): Source mask shaped ``(H, W)``.
        height (int): Destination height.
        width (int): Destination width.

    Returns:
        BoolMask: Resized boolean mask shaped ``(height, width)``.
    """
    image: Image.Image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    resized: Image.Image = image.resize(
        (width, height), resample=Image.Resampling.NEAREST
    )
    output: BoolMask = np.asarray(resized, dtype=np.uint8) > 0  # (height, width)
    return output


def apply_recipe_mask(mask: BoolMask, recipe: ViewRecipe) -> BoolMask:
    """Apply one stored resize/crop recipe to a binary mask.

    Args:
        mask (BoolMask): Source mask shaped ``(H, W)``.
        recipe (ViewRecipe): Geometry to execute.

    Returns:
        BoolMask: Final transformed mask.
    """
    transformed: BoolMask = resize_mask(mask, recipe.resize_height, recipe.resize_width)
    if recipe.crop is None:
        return transformed
    crop: CropBox = recipe.crop
    cropped: BoolMask = transformed[crop.top : crop.bottom, crop.left : crop.right]
    return cropped


def apply_recipe_rgb(rgb: RgbArray, recipe: ViewRecipe) -> RgbArray:
    """Apply one stored resize/crop recipe to canonical RGB pixels.

    Args:
        rgb (RgbArray): Source array shaped ``(H, W, 3)``.
        recipe (ViewRecipe): Geometry to execute.

    Returns:
        RgbArray: Final transformed RGB array.
    """
    transformed: RgbArray = resize_rgb(rgb, recipe.resize_height, recipe.resize_width)
    if recipe.crop is None:
        return transformed
    crop: CropBox = recipe.crop
    cropped: RgbArray = transformed[crop.top : crop.bottom, crop.left : crop.right, :]
    return cropped


def token_labels(
    foreground: BoolMask,
    grid_height: int,
    grid_width: int,
    threshold: float = 0.25,
    valid_pixels: BoolMask | None = None,
) -> tuple[BoolMask, int]:
    """Rasterize a transformed union mask directly onto its scorer grid.

    Ignore pixels count as background in the returned labels.  When
    ``valid_pixels`` is supplied, the second return value reports how many
    cells would differ under a valid-pixels-only diagnostic denominator.

    Args:
        foreground (BoolMask): Transformed foreground shaped ``(H, W)``.
        grid_height (int): Scorer-token rows.
        grid_width (int): Scorer-token columns.
        threshold (float): Inclusive foreground threshold.
        valid_pixels (BoolMask | None): Optional non-ignore mask shaped ``(H, W)``.

    Returns:
        tuple[BoolMask, int]: Boolean labels shaped ``(grid_height, grid_width)``
        and diagnostic disagreement count.

    Raises:
        ValueError: Shapes, grid divisibility, or threshold are invalid.
    """
    if foreground.ndim != 2:
        raise ValueError("foreground mask must be two-dimensional")
    height: int = int(foreground.shape[0])
    width: int = int(foreground.shape[1])
    if grid_height <= 0 or grid_width <= 0:
        raise ValueError("grid dimensions must be positive")
    if height % grid_height != 0 or width % grid_width != 0:
        raise ValueError(
            "transformed dimensions must divide evenly into the scorer grid"
        )
    if threshold < 0.0 or threshold > 1.0:
        raise ValueError("threshold must be in [0, 1]")
    cell_height: int = height // grid_height
    cell_width: int = width // grid_width
    cells: NDArray[np.bool_] = foreground.reshape(
        grid_height, cell_height, grid_width, cell_width
    )  # (grid_height, cell_height, grid_width, cell_width)
    fractions: NDArray[np.float64] = cells.mean(
        axis=(1, 3)
    )  # (grid_height, grid_width)
    labels: BoolMask = fractions >= threshold  # (grid_height, grid_width)
    disagreement: int = 0
    if valid_pixels is not None:
        if valid_pixels.shape != foreground.shape:
            raise ValueError("valid-pixel and foreground shapes must match")
        valid_cells: NDArray[np.bool_] = valid_pixels.reshape(
            grid_height, cell_height, grid_width, cell_width
        )  # (grid_height, cell_height, grid_width, cell_width)
        valid_counts: NDArray[np.int64] = valid_cells.sum(
            axis=(1, 3)
        )  # (grid_height, grid_width)
        positive_valid: NDArray[np.int64] = np.logical_and(cells, valid_cells).sum(
            axis=(1, 3)
        )  # (grid_height, grid_width)
        alternative: BoolMask = np.logical_and(
            valid_counts > 0,
            np.divide(
                positive_valid,
                valid_counts,
                out=np.zeros_like(positive_valid, dtype=np.float64),
                where=valid_counts > 0,
            )
            >= threshold,
        )  # (grid_height, grid_width)
        disagreement = int(np.count_nonzero(labels != alternative))
    return labels, disagreement


def _uniform_tile_key(
    seed: int,
    selection_identity: str,
    role: str,
    crop: CropBox,
) -> str:
    """Return a content hash used as a deterministic uniform ordering.

    Args:
        seed (int): Global seed.
        selection_identity (str): Surface-independent semantic identity.
        role (str): Selection role.
        crop (CropBox): Candidate tile.

    Returns:
        str: Hexadecimal ordering key.
    """
    payload: str = (
        f"{seed}\0{selection_identity}\0{role}\0{crop.top},{crop.left},"
        f"{crop.bottom},{crop.right}"
    )
    return sha256(payload.encode("utf-8")).hexdigest()


def select_patch32_tiles(
    recipes: tuple[ViewRecipe, ...],
    resized_category_masks: dict[str, BoolMask],
    target_category_ids: tuple[str, ...],
    target_present: bool,
    selection_identity: str,
    seed: int = 42,
    limit: int = 4,
) -> tuple[ViewRecipe, ...]:
    """Select target-reserved and deterministic filler Patch32 tiles.

    Args:
        recipes (tuple[ViewRecipe, ...]): Complete deployment tile inventory.
        resized_category_masks (dict[str, BoolMask]): Masks already resized to
            the recipes' common pre-crop geometry.
        target_category_ids (tuple[str, ...]): Requested canonical categories.
        target_present (bool): Whether this is a source-positive prompt.
        selection_identity (str): Stable surface-independent prompt identity.
        seed (int): Global deterministic seed.
        limit (int): Maximum number of distinct tiles.

    Returns:
        tuple[ViewRecipe, ...]: Selected recipes in reservation/filler order.
    """
    if limit <= 0:
        raise ValueError("tile limit must be positive")
    if len(recipes) <= limit:
        return recipes
    selected: list[ViewRecipe] = []
    if target_present:
        for category_id in target_category_ids:
            category_mask: BoolMask | None = resized_category_masks.get(category_id)
            if category_mask is None:
                continue
            ranked: list[tuple[int, int, int, int, ViewRecipe]] = []
            for recipe in recipes:
                if recipe.crop is None:
                    continue
                crop: CropBox = recipe.crop
                tile_mask: BoolMask = category_mask[
                    crop.top : crop.bottom, crop.left : crop.right
                ]  # (256, 256)
                labels: BoolMask
                labels, _ = token_labels(tile_mask, 8, 8)
                ranked.append(
                    (
                        -int(labels.sum()),
                        -int(tile_mask.sum()),
                        crop.top,
                        crop.left,
                        recipe,
                    )
                )
            ranked.sort(key=lambda item: item[:4])
            if ranked and ranked[0][4] not in selected:
                selected.append(ranked[0][4])
    unused: list[ViewRecipe] = [recipe for recipe in recipes if recipe not in selected]
    unused.sort(
        key=lambda recipe: _uniform_tile_key(
            seed,
            selection_identity,
            "filler",
            recipe.crop if recipe.crop is not None else CropBox(0, 0, 0, 0),
        )
    )
    selected.extend(unused[: max(0, limit - len(selected))])
    return tuple(selected[:limit])


def geometry_identity(physical_id: str, kind: str, recipe: ViewRecipe) -> str:
    """Derive a prompt-independent visual-view ID.

    Args:
        physical_id (str): Physical image identity.
        kind (str): View kind.
        recipe (ViewRecipe): Complete view geometry.

    Returns:
        str: Stable SHA-256 hexadecimal identifier.
    """
    crop_text: str = "none"
    if recipe.crop is not None:
        crop: CropBox = recipe.crop
        crop_text = f"{crop.top},{crop.left},{crop.bottom},{crop.right}"
    payload: str = (
        f"{physical_id}\0{kind}\0{recipe.resize_height}x{recipe.resize_width}\0"
        f"{crop_text}\0{recipe.grid_height}x{recipe.grid_width}"
    )
    # Preserve byte-identical historical identities when no v4 canvas exists.
    if recipe.canvas is not None:
        canvas: CropBox = recipe.canvas
        payload += f"\0canvas:{canvas.top},{canvas.left},{canvas.bottom},{canvas.right}"
    return sha256(payload.encode("utf-8")).hexdigest()
