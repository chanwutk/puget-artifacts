# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Deterministic diagnostic overlays for post-generation human sign-off."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from .geometry import (
    apply_recipe_mask,
    apply_recipe_rgb,
    RgbArray,
    token_labels,
    ViewRecipe,
)
from .identity import canonical_rgb, physical_pixel_digest
from .masks import requested_union, union_category_masks
from .records import CanonicalImage, PromptRecord, ViewRecord
from .views import recipe_from_view


def write_representative_overlays(
    directory: Path,
    images: tuple[CanonicalImage, ...],
    prompts: tuple[PromptRecord, ...],
    views: tuple[ViewRecord, ...],
    maximum: int = 24,
) -> tuple[Path, ...]:
    """Write deterministic foreground/grid overlays spanning key dimensions.

    The greedy selector takes the first stable-ID row that adds a previously
    unseen source stratum, view kind, positive/negative status, or target width.

    Args:
        directory (Path): Output directory.
        images (tuple[CanonicalImage, ...]): Canonical sources with mask refs.
        prompts (tuple[PromptRecord, ...]): Shared prompt rows.
        views (tuple[ViewRecord, ...]): Both visual routes.
        maximum (int): Maximum PNG files.

    Returns:
        tuple[Path, ...]: Written overlay paths.
    """
    prompt_map: dict[str, PromptRecord] = {
        prompt.base_example_id: prompt for prompt in prompts
    }
    covered: set[str] = set()
    selected: list[ViewRecord] = []
    for row in sorted(views, key=lambda item: item.sample_id):
        prompt: PromptRecord = prompt_map[row.base_example_id]
        keys: set[str] = {
            f"source:{prompt.provenance_stratum}",
            f"kind:{row.view_kind}",
            f"status:{prompt.target_present}",
            f"width:{len(prompt.target_category_ids)}",
        }
        if keys <= covered and selected:
            continue
        selected.append(row)
        covered.update(keys)
        if len(selected) >= maximum:
            break
    return write_selected_overlays(directory, images, prompts, tuple(selected))


def write_selected_overlays(
    directory: Path,
    images: tuple[CanonicalImage, ...],
    prompts: tuple[PromptRecord, ...],
    views: tuple[ViewRecord, ...],
) -> tuple[Path, ...]:
    """Render every supplied view without applying another selection policy.

    This entrypoint lets a posthoc audit choose explicit coverage predicates
    while retaining the exact mask rendering used during corpus publication.
    Decoded RGB must reproduce the immutable physical-image digest, and
    recomputed token labels must equal the stored labels before an image is
    written. The v2 publisher separately snapshots native mask bytes/reference
    semantics because the legacy corpus did not retain those historical hashes.

    Args:
        directory (Path): Output directory.
        images (tuple[CanonicalImage, ...]): Canonical sources with mask refs.
        prompts (tuple[PromptRecord, ...]): Shared prompt rows.
        views (tuple[ViewRecord, ...]): Exact views to render once each.

    Returns:
        tuple[Path, ...]: Written overlay paths in stable sample-ID order.

    Raises:
        ValueError: A selected record is duplicated, unresolved, or no longer
            reproduces its stored token labels.
    """
    directory.mkdir(parents=True, exist_ok=True)
    mask_cache: dict[str, tuple[dict[str, NDArray[np.bool_]], NDArray[np.bool_]]] = {}
    rgb_cache: dict[str, RgbArray] = {}
    image_map: dict[str, CanonicalImage] = {
        image.physical_id: image for image in images
    }
    prompt_map: dict[str, PromptRecord] = {
        prompt.base_example_id: prompt for prompt in prompts
    }
    ordered_views: tuple[ViewRecord, ...] = tuple(
        sorted(views, key=lambda item: item.sample_id)
    )
    sample_ids: tuple[str, ...] = tuple(row.sample_id for row in ordered_views)
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("selected overlay views contain duplicate sample IDs")
    paths: list[Path] = []
    for row in ordered_views:
        try:
            image_record: CanonicalImage = image_map[row.physical_id]
            prompt: PromptRecord = prompt_map[row.base_example_id]
        except KeyError as error:
            raise ValueError(
                f"selected overlay reference is unresolved: {row.sample_id}"
            ) from error
        if row.physical_id not in mask_cache:
            mask_cache[row.physical_id] = union_category_masks(
                image_record.masks, image_record.height, image_record.width
            )
            source_rgb: RgbArray = canonical_rgb(image_record.image_path)
            if physical_pixel_digest(source_rgb) != row.physical_id:
                raise ValueError(
                    "selected overlay RGB does not match physical_id: "
                    f"{row.sample_id}"
                )
            rgb_cache[row.physical_id] = source_rgb
        category_masks, _valid = mask_cache[row.physical_id]
        source_union: NDArray[np.bool_] = requested_union(
            category_masks,
            prompt.target_category_ids,
            image_record.height,
            image_record.width,
        )
        recipe: ViewRecipe = recipe_from_view(row)
        rgb: RgbArray = apply_recipe_rgb(rgb_cache[row.physical_id], recipe)
        mask: NDArray[np.bool_] = apply_recipe_mask(source_union, recipe)
        recomputed: NDArray[np.bool_]
        recomputed, _disagreement = token_labels(
            mask,
            row.grid_height,
            row.grid_width,
        )
        recomputed_labels: tuple[bool, ...] = tuple(
            bool(value) for value in recomputed.reshape(-1)
        )
        if recomputed_labels != row.labels:
            raise ValueError(
                f"selected overlay labels do not reproduce: {row.sample_id}"
            )
        blended: NDArray[np.uint8] = rgb.copy()  # (H, W, 3)
        if mask.any():
            red: NDArray[np.float32] = np.array(
                [255.0, 32.0, 32.0], dtype=np.float32
            )  # (3,)
            blended[mask] = np.rint(
                0.55 * blended[mask].astype(np.float32) + 0.45 * red
            ).astype(np.uint8)
        canvas: Image.Image = Image.fromarray(blended, mode="RGB")
        drawer: ImageDraw.ImageDraw = ImageDraw.Draw(canvas)
        height: int = blended.shape[0]
        width: int = blended.shape[1]
        for row_index in range(1, row.grid_height):
            y: int = row_index * height // row.grid_height
            drawer.line((0, y, width - 1, y), fill=(255, 255, 255), width=1)
        for column_index in range(1, row.grid_width):
            x: int = column_index * width // row.grid_width
            drawer.line((x, 0, x, height - 1), fill=(255, 255, 255), width=1)
        path: Path = directory / f"{row.sample_id}.png"
        canvas.save(path)
        paths.append(path)
    return tuple(paths)
