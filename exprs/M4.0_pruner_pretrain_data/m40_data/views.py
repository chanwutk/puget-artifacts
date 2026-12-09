# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Route-specific view expansion from shared images and base prompts."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from typing import NamedTuple

from .config import (
    BuildConfig,
    CORPUS_SCHEMA_VERSION,
    NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION,
)
from .geometry import (
    BoolMask,
    CropBox,
    geometry_identity,
    naflex_native_multiscale_recipes,
    naflex_recipe,
    NaFlexRecipe,
    patch32_global_recipe,
    patch32_tile_recipes,
    patch32_tiled_branches,
    Patch32TiledBranch,
    resize_mask,
    select_patch32_tiles,
    token_labels,
    ViewRecipe,
)
from .masks import requested_union, union_category_masks
from .records import CanonicalImage, PromptRecord, Split, ViewRecord


class RasterizedLabels(NamedTuple):
    """Compact reusable result of scorer-grid rasterization.

    Attributes:
        labels (tuple[bool, ...]): Flattened row-major scorer labels.
        positive_cells (int): Number of positive scorer cells.
        disagreement_cells (int): Ignore-denominator diagnostic count.
    """

    labels: tuple[bool, ...]
    positive_cells: int
    disagreement_cells: int


def sample_identity(base_example_id: str, vision_view_id: str) -> str:
    """Derive one stable prompt/view sample ID.

    Args:
        base_example_id (str): Shared prompt identity.
        vision_view_id (str): Prompt-independent geometry identity.

    Returns:
        str: SHA-256 hexadecimal ID.
    """
    return sha256(f"{base_example_id}\0{vision_view_id}".encode("utf-8")).hexdigest()


def recipe_from_view(row: ViewRecord) -> ViewRecipe:
    """Reconstruct and validate the geometry stored in one view record.

    Args:
        row (ViewRecord): Published or in-memory route view.

    Returns:
        ViewRecipe: Complete executable resize/crop recipe.

    Raises:
        ValueError: Crop/canvas coordinates are partial or geometrically invalid.
    """
    crop_values: tuple[int | None, ...] = (
        row.crop_top,
        row.crop_left,
        row.crop_bottom,
        row.crop_right,
    )
    if any(value is None for value in crop_values) and not all(
        value is None for value in crop_values
    ):
        raise ValueError(f"partially populated crop geometry: {row.sample_id}")
    if row.resize_height <= 0 or row.resize_width <= 0:
        raise ValueError(f"invalid resize geometry for {row.sample_id}")
    if row.grid_height <= 0 or row.grid_width <= 0:
        raise ValueError(f"invalid scorer grid for {row.sample_id}")
    canvas_values: tuple[int | None, ...] = (
        row.canvas_top,
        row.canvas_left,
        row.canvas_bottom,
        row.canvas_right,
    )
    if any(value is None for value in canvas_values) and not all(
        value is None for value in canvas_values
    ):
        raise ValueError(f"partially populated canvas geometry: {row.sample_id}")
    crop: CropBox | None = None
    if row.crop_top is not None:
        assert row.crop_left is not None
        assert row.crop_bottom is not None
        assert row.crop_right is not None
        crop = CropBox(
            row.crop_top,
            row.crop_left,
            row.crop_bottom,
            row.crop_right,
        )
        if (
            crop.top < 0
            or crop.left < 0
            or crop.bottom > row.resize_height
            or crop.right > row.resize_width
            or crop.top >= crop.bottom
            or crop.left >= crop.right
        ):
            raise ValueError(f"invalid crop geometry for {row.sample_id}")
    canvas: CropBox | None = None
    if row.canvas_top is not None:
        assert row.canvas_left is not None
        assert row.canvas_bottom is not None
        assert row.canvas_right is not None
        canvas = CropBox(
            row.canvas_top,
            row.canvas_left,
            row.canvas_bottom,
            row.canvas_right,
        )
        if (
            canvas.top < 0
            or canvas.left < 0
            or canvas.bottom > row.resize_height
            or canvas.right > row.resize_width
            or canvas.top >= canvas.bottom
            or canvas.left >= canvas.right
        ):
            raise ValueError(f"invalid canvas geometry for {row.sample_id}")
        if crop is None or (
            crop.top < canvas.top
            or crop.left < canvas.left
            or crop.bottom > canvas.bottom
            or crop.right > canvas.right
        ):
            raise ValueError(f"crop lies outside canvas for {row.sample_id}")
    return ViewRecipe(
        row.resize_height,
        row.resize_width,
        crop,
        row.grid_height,
        row.grid_width,
        canvas=canvas,
    )


def _record_from_transformed(
    image: CanonicalImage,
    prompt: PromptRecord,
    recipe: ViewRecipe,
    route: str,
    kind: str,
    transformed_union: BoolMask,
    transformed_valid: BoolMask,
    label_threshold: float,
    naflex: NaFlexRecipe | None = None,
    rasterized: RasterizedLabels | None = None,
) -> ViewRecord:
    """Rasterize already transformed masks and create one typed view row.

    Args:
        image (CanonicalImage): Source image.
        prompt (PromptRecord): Shared base prompt.
        recipe (ViewRecipe): Exact geometry.
        route (str): Route name.
        kind (str): View-kind name.
        transformed_union (BoolMask): Requested foreground after the recipe.
        transformed_valid (BoolMask): Non-ignore pixels after the recipe.
        label_threshold (float): Inclusive foreground fraction for a positive cell.
        naflex (NaFlexRecipe | None): Optional NaFlex metadata.
        rasterized (RasterizedLabels | None): Optional cached label result for
            this exact transformed union and validity mask.

    Returns:
        ViewRecord: Fully rasterized view row.
    """
    if rasterized is None:
        labels: BoolMask
        disagreement: int
        labels, disagreement = token_labels(
            transformed_union,
            recipe.grid_height,
            recipe.grid_width,
            threshold=label_threshold,
            valid_pixels=transformed_valid,
        )
        rasterized = RasterizedLabels(
            tuple(bool(value) for value in labels.reshape(-1)),
            int(labels.sum()),
            disagreement,
        )
    vision_view_id: str = geometry_identity(image.physical_id, kind, recipe)
    crop_top: int | None = recipe.crop.top if recipe.crop is not None else None
    crop_left: int | None = recipe.crop.left if recipe.crop is not None else None
    crop_bottom: int | None = recipe.crop.bottom if recipe.crop is not None else None
    crop_right: int | None = recipe.crop.right if recipe.crop is not None else None
    canvas_top: int | None = recipe.canvas.top if recipe.canvas is not None else None
    canvas_left: int | None = recipe.canvas.left if recipe.canvas is not None else None
    canvas_bottom: int | None = (
        recipe.canvas.bottom if recipe.canvas is not None else None
    )
    canvas_right: int | None = (
        recipe.canvas.right if recipe.canvas is not None else None
    )
    return ViewRecord(
        sample_id=sample_identity(prompt.base_example_id, vision_view_id),
        vision_view_id=vision_view_id,
        base_example_id=prompt.base_example_id,
        physical_id=image.physical_id,
        split=prompt.split,
        route=route,
        view_kind=kind,
        resize_height=recipe.resize_height,
        resize_width=recipe.resize_width,
        crop_top=crop_top,
        crop_left=crop_left,
        crop_bottom=crop_bottom,
        crop_right=crop_right,
        grid_height=recipe.grid_height,
        grid_width=recipe.grid_width,
        # Reusing this immutable tuple across template variants avoids keeping
        # thousands of identical large NaFlex label vectors per image.
        labels=rasterized.labels,
        requested_category_present=bool(transformed_union.any()),
        positive_cells=rasterized.positive_cells,
        resolution_bucket=naflex.bucket if naflex is not None else None,
        requested_patch_cap=naflex.requested_cap if naflex is not None else None,
        selected_patch_cap=naflex.selected_cap if naflex is not None else None,
        native_patch_area=naflex.native_patch_area if naflex is not None else None,
        applied_scale=naflex.scale if naflex is not None else 1.0,
        ignore_disagreement_cells=rasterized.disagreement_cells,
        canvas_top=canvas_top,
        canvas_left=canvas_left,
        canvas_bottom=canvas_bottom,
        canvas_right=canvas_right,
    )


def _rasterize_labels(
    transformed_union: BoolMask,
    transformed_valid: BoolMask,
    recipe: ViewRecipe,
    label_threshold: float,
) -> RasterizedLabels:
    """Rasterize one transformed union into an immutable reusable result.

    Args:
        transformed_union (BoolMask): Foreground mask at view resolution.
        transformed_valid (BoolMask): Non-ignore mask at view resolution.
        recipe (ViewRecipe): Geometry and scorer-grid contract.
        label_threshold (float): Inclusive foreground fraction threshold.

    Returns:
        RasterizedLabels: Flattened labels and audit scalars.
    """
    labels: BoolMask
    disagreement: int
    labels, disagreement = token_labels(
        transformed_union,
        recipe.grid_height,
        recipe.grid_width,
        threshold=label_threshold,
        valid_pixels=transformed_valid,
    )
    return RasterizedLabels(
        tuple(bool(value) for value in labels.reshape(-1)),
        int(labels.sum()),
        disagreement,
    )


def _expand_tiled_views_serial(
    images: tuple[CanonicalImage, ...],
    prompts: tuple[PromptRecord, ...],
    config: BuildConfig,
) -> tuple[tuple[ViewRecord, ...], tuple[ViewRecord, ...]]:
    """Expand v4/v5 prompts into tiled Patch32 and whole-image NaFlex views.

    Every prompt attached to one physical image receives the same deterministic
    tile geometry. No target-aware selection is performed, so negative tiles
    and lexical variants retain the complete branch roster. Corpus v4 retains
    its historical single NaFlex recipe; opt-in v5 emits both native-multiscale
    recipes while preserving the exact v4 Patch32 rows.

    Args:
        images (tuple[CanonicalImage, ...]): Canonical physical images.
        prompts (tuple[PromptRecord, ...]): Shared base prompts.
        config (BuildConfig): Frozen v4/v5 geometry and label settings.

    Returns:
        tuple[tuple[ViewRecord, ...], tuple[ViewRecord, ...]]: Patch32 tiled
            rows and schema-selected NaFlex rows, each sorted by sample ID.
    """
    prompts_by_image: dict[str, list[PromptRecord]] = {}
    for prompt in prompts:
        prompts_by_image.setdefault(prompt.physical_id, []).append(prompt)
    patch_rows: list[ViewRecord] = []
    naflex_rows: list[ViewRecord] = []
    for image in sorted(images, key=lambda item: item.physical_id):
        image_prompts: list[PromptRecord] = prompts_by_image.get(image.physical_id, [])
        if not image_prompts:
            continue
        category_masks: dict[str, BoolMask]
        source_valid: BoolMask
        category_masks, source_valid = union_category_masks(
            image.masks,
            image.height,
            image.width,
        )
        requested_ids: set[str] = {
            category_id
            for prompt in image_prompts
            for category_id in prompt.target_category_ids
        }
        requested_category_masks: dict[str, BoolMask] = {
            category_id: mask
            for category_id, mask in category_masks.items()
            if category_id in requested_ids
        }
        branches: tuple[Patch32TiledBranch, ...] = patch32_tiled_branches(
            image.height,
            image.width,
            image.physical_id,
            config.seed,
        )
        naflex_recipes: tuple[tuple[str, NaFlexRecipe], ...]
        if config.schema_version == NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION:
            naflex_recipes = naflex_native_multiscale_recipes(
                image.height,
                image.width,
                selected_cap=config.naflex_patch_cap,
                requested_cap=3_600,
            )
        else:
            naflex_recipes = (
                (
                    "naflex_whole",
                    naflex_recipe(
                        image.height,
                        image.width,
                        selected_cap=config.naflex_patch_cap,
                        requested_cap=3_600,
                    ),
                ),
            )

        # Branches can share a resize geometry. Cache each category and valid
        # mask at most once per distinct geometry, then take inexpensive views
        # for the 256-square tiles.
        branch_geometries: set[tuple[int, int]] = {
            (branch.tiles[0].resize_height, branch.tiles[0].resize_width)
            for branch in branches
        }
        resized_categories: dict[tuple[int, int], dict[str, BoolMask]] = {}
        resized_valid: dict[tuple[int, int], BoolMask] = {}
        for resize_height, resize_width in sorted(branch_geometries):
            resized_categories[(resize_height, resize_width)] = {
                category_id: resize_mask(mask, resize_height, resize_width)
                for category_id, mask in requested_category_masks.items()
            }
            resized_valid[(resize_height, resize_width)] = resize_mask(
                source_valid,
                resize_height,
                resize_width,
            )
        naflex_geometries: set[tuple[int, int]] = {
            (recipe.view.resize_height, recipe.view.resize_width)
            for _, recipe in naflex_recipes
        }
        naflex_categories_by_geometry: dict[tuple[int, int], dict[str, BoolMask]] = {}
        naflex_valid_by_geometry: dict[tuple[int, int], BoolMask] = {}
        for resize_height, resize_width in sorted(naflex_geometries):
            # Each final geometry is rasterized directly from the source mask;
            # the downscale view is never derived from the no-downscale view.
            naflex_categories_by_geometry[(resize_height, resize_width)] = {
                category_id: resize_mask(mask, resize_height, resize_width)
                for category_id, mask in requested_category_masks.items()
            }
            naflex_valid_by_geometry[(resize_height, resize_width)] = resize_mask(
                source_valid,
                resize_height,
                resize_width,
            )
        branch_union_cache: dict[tuple[tuple[str, ...], int, int], BoolMask] = {}
        tile_label_cache: dict[
            tuple[tuple[str, ...], str, CropBox], RasterizedLabels
        ] = {}
        naflex_union_cache: dict[tuple[tuple[str, ...], int, int], BoolMask] = {}
        naflex_label_cache: dict[tuple[tuple[str, ...], int, int], RasterizedLabels] = (
            {}
        )

        for prompt in image_prompts:
            targets: tuple[str, ...] = prompt.target_category_ids
            for branch in branches:
                first_tile: ViewRecipe = branch.tiles[0]
                geometry_key: tuple[int, int] = (
                    first_tile.resize_height,
                    first_tile.resize_width,
                )
                union_key: tuple[tuple[str, ...], int, int] = (
                    targets,
                    geometry_key[0],
                    geometry_key[1],
                )
                branch_union: BoolMask | None = branch_union_cache.get(union_key)
                if branch_union is None:
                    branch_union = requested_union(
                        resized_categories[geometry_key],
                        targets,
                        geometry_key[0],
                        geometry_key[1],
                    )
                    branch_union_cache[union_key] = branch_union
                valid_mask: BoolMask = resized_valid[geometry_key]
                for tile_recipe in branch.tiles:
                    if tile_recipe.crop is None:
                        raise ValueError("corpus-v4 tile recipe must contain a crop")
                    crop: CropBox = tile_recipe.crop
                    cropped_union: BoolMask = branch_union[
                        crop.top : crop.bottom,
                        crop.left : crop.right,
                    ]
                    cropped_valid: BoolMask = valid_mask[
                        crop.top : crop.bottom,
                        crop.left : crop.right,
                    ]
                    label_key: tuple[tuple[str, ...], str, CropBox] = (
                        targets,
                        branch.view_kind,
                        crop,
                    )
                    tile_labels: RasterizedLabels | None = tile_label_cache.get(
                        label_key
                    )
                    if tile_labels is None:
                        tile_labels = _rasterize_labels(
                            cropped_union,
                            cropped_valid,
                            tile_recipe,
                            config.label_threshold,
                        )
                        tile_label_cache[label_key] = tile_labels
                    patch_rows.append(
                        _record_from_transformed(
                            image,
                            prompt,
                            tile_recipe,
                            "patch32",
                            branch.view_kind,
                            cropped_union,
                            cropped_valid,
                            config.label_threshold,
                            rasterized=tile_labels,
                        )
                    )

            for view_kind, naflex in naflex_recipes:
                naflex_geometry: tuple[int, int] = (
                    naflex.view.resize_height,
                    naflex.view.resize_width,
                )
                naflex_key: tuple[tuple[str, ...], int, int] = (
                    targets,
                    naflex_geometry[0],
                    naflex_geometry[1],
                )
                naflex_union: BoolMask | None = naflex_union_cache.get(naflex_key)
                if naflex_union is None:
                    naflex_union = requested_union(
                        naflex_categories_by_geometry[naflex_geometry],
                        targets,
                        naflex_geometry[0],
                        naflex_geometry[1],
                    )
                    naflex_union_cache[naflex_key] = naflex_union
                naflex_labels: RasterizedLabels | None = naflex_label_cache.get(
                    naflex_key
                )
                if naflex_labels is None:
                    naflex_labels = _rasterize_labels(
                        naflex_union,
                        naflex_valid_by_geometry[naflex_geometry],
                        naflex.view,
                        config.label_threshold,
                    )
                    naflex_label_cache[naflex_key] = naflex_labels
                naflex_rows.append(
                    _record_from_transformed(
                        image,
                        prompt,
                        naflex.view,
                        "naflex",
                        view_kind,
                        naflex_union,
                        naflex_valid_by_geometry[naflex_geometry],
                        config.label_threshold,
                        naflex,
                        rasterized=naflex_labels,
                    )
                )
    return (
        tuple(sorted(patch_rows, key=lambda row: row.sample_id)),
        tuple(sorted(naflex_rows, key=lambda row: row.sample_id)),
    )


def _expand_legacy_views_serial(
    images: tuple[CanonicalImage, ...],
    prompts: tuple[PromptRecord, ...],
    config: BuildConfig,
) -> tuple[tuple[ViewRecord, ...], tuple[ViewRecord, ...]]:
    """Expand one bounded image partition into route-specific view rows.

    Args:
        images (tuple[CanonicalImage, ...]): Canonical physical images.
        prompts (tuple[PromptRecord, ...]): Shared base prompts.
        config (BuildConfig): Frozen geometry settings.

    Returns:
        tuple[tuple[ViewRecord, ...], tuple[ViewRecord, ...]]: Patch32 and
        NaFlex rows, each sorted by sample ID.

    Raises:
        KeyError: A prompt references a missing image.
    """
    prompts_by_image: dict[str, list[PromptRecord]] = {}
    for prompt in prompts:
        prompts_by_image.setdefault(prompt.physical_id, []).append(prompt)
    patch_rows: list[ViewRecord] = []
    naflex_rows: list[ViewRecord] = []
    for image in sorted(images, key=lambda item: item.physical_id):
        image_prompts: list[PromptRecord] = prompts_by_image.get(image.physical_id, [])
        if not image_prompts:
            continue
        category_masks: dict[str, BoolMask]
        source_valid: BoolMask
        category_masks, source_valid = union_category_masks(
            image.masks, image.height, image.width
        )
        requested_ids: set[str] = {
            category_id
            for prompt in image_prompts
            for category_id in prompt.target_category_ids
        }
        requested_category_masks: dict[str, BoolMask] = {
            category_id: mask
            for category_id, mask in category_masks.items()
            if category_id in requested_ids
        }
        global_recipe: ViewRecipe = patch32_global_recipe()
        all_tile_recipes: tuple[ViewRecipe, ...] = patch32_tile_recipes(
            image.height, image.width
        )
        common_height: int = all_tile_recipes[0].resize_height
        common_width: int = all_tile_recipes[0].resize_width
        tile_category_masks: dict[str, BoolMask] = {
            category_id: resize_mask(mask, common_height, common_width)
            for category_id, mask in requested_category_masks.items()
        }
        naflex: NaFlexRecipe = naflex_recipe(
            image.height,
            image.width,
            selected_cap=config.naflex_patch_cap,
            requested_cap=3_600,
        )
        # Nearest-neighbor resize and cropping commute exactly with Boolean
        # union: every destination pixel samples one source pixel. Transform
        # each category and the validity mask once per image/route, then form
        # each prompt's one- or two-category union cheaply in destination space.
        global_category_masks: dict[str, BoolMask] = {
            category_id: resize_mask(mask, 256, 256)
            for category_id, mask in requested_category_masks.items()
        }
        naflex_category_masks: dict[str, BoolMask] = {
            category_id: resize_mask(
                mask, naflex.view.resize_height, naflex.view.resize_width
            )
            for category_id, mask in requested_category_masks.items()
        }
        global_valid: BoolMask = resize_mask(source_valid, 256, 256)
        tile_valid: BoolMask = resize_mask(source_valid, common_height, common_width)
        naflex_valid: BoolMask = resize_mask(
            source_valid, naflex.view.resize_height, naflex.view.resize_width
        )
        global_union_cache: dict[tuple[str, ...], BoolMask] = {}
        tile_union_cache: dict[tuple[str, ...], BoolMask] = {}
        naflex_union_cache: dict[tuple[str, ...], BoolMask] = {}
        global_label_cache: dict[tuple[str, ...], RasterizedLabels] = {}
        naflex_label_cache: dict[tuple[str, ...], RasterizedLabels] = {}
        tile_label_cache: dict[tuple[tuple[str, ...], CropBox], RasterizedLabels] = {}
        for prompt in image_prompts:
            targets: tuple[str, ...] = prompt.target_category_ids
            global_union: BoolMask | None = global_union_cache.get(targets)
            if global_union is None:
                global_union = requested_union(global_category_masks, targets, 256, 256)
                global_union_cache[targets] = global_union
            tile_union: BoolMask | None = tile_union_cache.get(targets)
            if tile_union is None:
                tile_union = requested_union(
                    tile_category_masks, targets, common_height, common_width
                )
                tile_union_cache[targets] = tile_union
            naflex_union: BoolMask | None = naflex_union_cache.get(targets)
            if naflex_union is None:
                naflex_union = requested_union(
                    naflex_category_masks,
                    targets,
                    naflex.view.resize_height,
                    naflex.view.resize_width,
                )
                naflex_union_cache[targets] = naflex_union
            global_labels: RasterizedLabels | None = global_label_cache.get(targets)
            if global_labels is None:
                global_labels = _rasterize_labels(
                    global_union,
                    global_valid,
                    global_recipe,
                    config.label_threshold,
                )
                global_label_cache[targets] = global_labels
            naflex_labels: RasterizedLabels | None = naflex_label_cache.get(targets)
            if naflex_labels is None:
                naflex_labels = _rasterize_labels(
                    naflex_union,
                    naflex_valid,
                    naflex.view,
                    config.label_threshold,
                )
                naflex_label_cache[targets] = naflex_labels
            patch_rows.append(
                _record_from_transformed(
                    image,
                    prompt,
                    global_recipe,
                    "patch32",
                    "patch32_global",
                    global_union,
                    global_valid,
                    config.label_threshold,
                    rasterized=global_labels,
                )
            )
            resized_targets: dict[str, BoolMask] = {
                category_id: mask
                for category_id, mask in tile_category_masks.items()
                if category_id in prompt.target_category_ids
            }
            selected_tiles: tuple[ViewRecipe, ...] = select_patch32_tiles(
                all_tile_recipes,
                resized_targets,
                prompt.target_category_ids,
                prompt.target_present,
                # Synonymous prompts must see identical visual geometry.  The
                # legacy fallback is read-only compatibility for v1/v2 test
                # records; v3 publication rejects an empty semantic ID.
                prompt.semantic_example_id or prompt.base_example_id,
                config.seed,
                config.patch32_crop_limit,
            )
            for tile_recipe in selected_tiles:
                if tile_recipe.crop is None:
                    raise ValueError("Patch32 tile recipe must contain a crop")
                crop: CropBox = tile_recipe.crop
                cropped_union: BoolMask = tile_union[
                    crop.top : crop.bottom, crop.left : crop.right
                ]
                cropped_valid: BoolMask = tile_valid[
                    crop.top : crop.bottom, crop.left : crop.right
                ]
                tile_cache_key: tuple[tuple[str, ...], CropBox] = (targets, crop)
                tile_labels: RasterizedLabels | None = tile_label_cache.get(
                    tile_cache_key
                )
                if tile_labels is None:
                    tile_labels = _rasterize_labels(
                        cropped_union,
                        cropped_valid,
                        tile_recipe,
                        config.label_threshold,
                    )
                    tile_label_cache[tile_cache_key] = tile_labels
                patch_rows.append(
                    _record_from_transformed(
                        image,
                        prompt,
                        tile_recipe,
                        "patch32",
                        "patch32_tile",
                        cropped_union,
                        cropped_valid,
                        config.label_threshold,
                        rasterized=tile_labels,
                    )
                )
            naflex_rows.append(
                _record_from_transformed(
                    image,
                    prompt,
                    naflex.view,
                    "naflex",
                    "naflex_whole",
                    naflex_union,
                    naflex_valid,
                    config.label_threshold,
                    naflex,
                    rasterized=naflex_labels,
                )
            )
    return (
        tuple(sorted(patch_rows, key=lambda row: row.sample_id)),
        tuple(sorted(naflex_rows, key=lambda row: row.sample_id)),
    )


def _expand_views_serial(
    images: tuple[CanonicalImage, ...],
    prompts: tuple[PromptRecord, ...],
    config: BuildConfig,
) -> tuple[tuple[ViewRecord, ...], tuple[ViewRecord, ...]]:
    """Dispatch serial expansion without changing historical corpus geometry.

    Args:
        images (tuple[CanonicalImage, ...]): Canonical physical images.
        prompts (tuple[PromptRecord, ...]): Shared base prompts.
        config (BuildConfig): Frozen schema and geometry settings.

    Returns:
        tuple[tuple[ViewRecord, ...], tuple[ViewRecord, ...]]: Patch32 and
            NaFlex rows sorted by sample ID.
    """
    if config.schema_version in {
        CORPUS_SCHEMA_VERSION,
        NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION,
    }:
        return _expand_tiled_views_serial(images, prompts, config)
    return _expand_legacy_views_serial(images, prompts, config)


def _expand_partition(
    task: tuple[tuple[CanonicalImage, ...], tuple[PromptRecord, ...], BuildConfig],
) -> tuple[tuple[ViewRecord, ...], tuple[ViewRecord, ...]]:
    """Process one picklable worker partition.

    Args:
        task (tuple[tuple[CanonicalImage, ...], tuple[PromptRecord, ...],
            BuildConfig]): Images, their prompts, and frozen geometry config.

    Returns:
        tuple[tuple[ViewRecord, ...], tuple[ViewRecord, ...]]: Sorted route rows.
    """
    images: tuple[CanonicalImage, ...] = task[0]
    prompts: tuple[PromptRecord, ...] = task[1]
    config: BuildConfig = task[2]
    return _expand_views_serial(images, prompts, config)


def expand_views(
    images: tuple[CanonicalImage, ...],
    prompts: tuple[PromptRecord, ...],
    config: BuildConfig,
    workers: int = 1,
) -> tuple[tuple[ViewRecord, ...], tuple[ViewRecord, ...]]:
    """Expand shared prompts with deterministic bounded process parallelism.

    Parallel execution is an implementation detail: partitions are collected
    in source order and both outputs are globally stable-ID sorted.  Work is
    submitted in batches of at most ``workers`` so completed workers cannot
    accumulate the entire corpus again inside ``Future`` objects.

    Args:
        images (tuple[CanonicalImage, ...]): Canonical physical images.
        prompts (tuple[PromptRecord, ...]): Shared base prompts.
        config (BuildConfig): Frozen geometry settings.
        workers (int): Maximum worker processes; one runs in-process.

    Returns:
        tuple[tuple[ViewRecord, ...], tuple[ViewRecord, ...]]: Patch32 and
        NaFlex rows, each globally sorted by sample ID.

    Raises:
        ValueError: ``workers`` is not positive.
    """
    if workers <= 0:
        raise ValueError("view workers must be positive")
    if workers == 1 or len(images) < workers * 2:
        return _expand_views_serial(images, prompts, config)
    prompts_by_image: dict[str, list[PromptRecord]] = {}
    for prompt in prompts:
        prompts_by_image.setdefault(prompt.physical_id, []).append(prompt)
    ordered_images: tuple[CanonicalImage, ...] = tuple(
        sorted(images, key=lambda image: image.physical_id)
    )
    # Four partitions per worker smooth heterogeneous image resolutions while
    # keeping each returned pickle bounded.  Only one worker-width batch is in
    # flight at a time.
    partition_count: int = min(len(ordered_images), workers * 4)
    partition_size: int = (len(ordered_images) + partition_count - 1) // partition_count
    tasks: list[
        tuple[tuple[CanonicalImage, ...], tuple[PromptRecord, ...], BuildConfig]
    ] = []
    for start in range(0, len(ordered_images), partition_size):
        partition_images: tuple[CanonicalImage, ...] = ordered_images[
            start : start + partition_size
        ]
        partition_prompts: tuple[PromptRecord, ...] = tuple(
            prompt
            for image in partition_images
            for prompt in prompts_by_image.get(image.physical_id, ())
        )
        tasks.append((partition_images, partition_prompts, config))
    patch_rows: list[ViewRecord] = []
    naflex_rows: list[ViewRecord] = []
    # Spawn avoids inheriting native-library helper threads from NumPy,
    # Pillow, or PyArrow into forked workers.  Tasks cross a process queue in
    # either mode, so this safety choice does not add another corpus copy.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        for batch_start in range(0, len(tasks), workers):
            task_batch = tasks[batch_start : batch_start + workers]
            futures: list[
                Future[tuple[tuple[ViewRecord, ...], tuple[ViewRecord, ...]]]
            ] = [executor.submit(_expand_partition, task) for task in task_batch]
            for future in futures:
                patch_partition: tuple[ViewRecord, ...]
                naflex_partition: tuple[ViewRecord, ...]
                patch_partition, naflex_partition = future.result()
                patch_rows.extend(patch_partition)
                naflex_rows.extend(naflex_partition)
    return (
        tuple(sorted(patch_rows, key=lambda row: row.sample_id)),
        tuple(sorted(naflex_rows, key=lambda row: row.sample_id)),
    )


def assign_training_repeats(
    rows: tuple[ViewRecord, ...],
    prompts: tuple[PromptRecord, ...],
    high_resolution_target: float = 0.25,
) -> tuple[ViewRecord, ...]:
    """Repeat complete high-resolution bundles evenly toward the target share.

    Validation rows are never repeated.  All sibling Patch32 views receive the
    same count because repetition is assigned by ``base_example_id``.

    Args:
        rows (tuple[ViewRecord, ...]): One route's distinct view rows.
        prompts (tuple[PromptRecord, ...]): Shared base prompts.
        high_resolution_target (float): Desired effective high-resolution share.

    Returns:
        tuple[ViewRecord, ...]: Rows with explicit integer repeat counts.
    """
    if not rows:
        return rows
    if high_resolution_target <= 0.0 or high_resolution_target >= 1.0:
        raise ValueError("high-resolution target must be strictly between zero and one")
    prompt_map: dict[str, PromptRecord] = {
        prompt.base_example_id: prompt for prompt in prompts
    }
    bundle_sizes: dict[str, int] = {}
    for row in rows:
        if row.split != Split.TRAIN:
            continue
        bundle_sizes[row.base_example_id] = bundle_sizes.get(row.base_example_id, 0) + 1
    high_ids: list[str] = sorted(
        base_id
        for base_id in bundle_sizes
        if prompt_map[base_id].source_aggregate == "high_resolution"
    )
    if not high_ids:
        return rows
    if not bundle_sizes:
        return rows
    total_views: int = sum(bundle_sizes.values())
    high_views: int = sum(bundle_sizes[base_id] for base_id in high_ids)
    repeat_counts: dict[str, int] = {base_id: 1 for base_id in bundle_sizes}
    cursor: int = 0
    while high_views / total_views < high_resolution_target:
        base_id: str = high_ids[cursor % len(high_ids)]
        repeat_counts[base_id] += 1
        added: int = bundle_sizes[base_id]
        high_views += added
        total_views += added
        cursor += 1
    return tuple(
        (
            replace(row, repeat_count=repeat_counts[row.base_example_id])
            if row.split == Split.TRAIN
            else row
        )
        for row in rows
    )
