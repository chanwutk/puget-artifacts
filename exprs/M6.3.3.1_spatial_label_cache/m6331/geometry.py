# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Single-source M4.0 native-capped geometry for M6.3.3.1."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
M40_ROOT: Path = REPO_ROOT / "exprs" / "M4.0_pruner_pretrain_data"
if str(M40_ROOT) not in sys.path:
    sys.path.insert(0, str(M40_ROOT))

from m40_data.geometry import (  # noqa: E402
    NAFLEX_NATIVE_MULTISCALE_GEOMETRY_VERSION,
    naflex_no_downscale_recipe,
    NaFlexRecipe,
)

# The exact memory-approved full-grid cap used by both plan and loader.
NAFLEX_NATIVE_PATCH_CAP: int = 3_600
# Re-export the established M4.0 recipe identity beside the cap.
NAFLEX_NATIVE_GEOMETRY_VERSION: str = NAFLEX_NATIVE_MULTISCALE_GEOMETRY_VERSION
# Canonical per-example geometry payload schema.
GEOMETRY_SCHEMA_VERSION: str = "m6331-spatial-geometry-v1"


def native_capped_recipe(height: int, width: int) -> NaFlexRecipe:
    """Return the exact M4.0 no-downscale recipe at the fixed 3,600 cap.

    Args:
        height (int): Native source height.
        width (int): Native source width.

    Returns:
        NaFlexRecipe: Nearest16 half-up, optionally cap-reduced geometry.
    """
    return naflex_no_downscale_recipe(
        height,
        width,
        selected_cap=NAFLEX_NATIVE_PATCH_CAP,
        requested_cap=NAFLEX_NATIVE_PATCH_CAP,
    )


def qwen_half_geometry_payload(
    source_height: int,
    source_width: int,
    fit_height: int,
    fit_width: int,
    grid_height: int,
    grid_width: int,
) -> dict[str, object]:
    """Return the exact legacy nearest32-then-half geometry payload.

    Args:
        source_height (int): Native source height.
        source_width (int): Native source width.
        fit_height (int): M7.2 nearest32 height before half resize.
        fit_width (int): M7.2 nearest32 width before half resize.
        grid_height (int): Final Patch16 rows.
        grid_width (int): Final Patch16 columns.

    Returns:
        dict[str, object]: Complete geometry provenance.
    """
    return {
        "schema_version": GEOMETRY_SCHEMA_VERSION,
        "spatial_view": "qwen_nearest32_half",
        "source_size": [source_height, source_width],
        "source_to_fit": {
            "height": fit_height,
            "width": fit_width,
            "interpolation": "pil_bicubic",
            "policy": "m721_fitted_nearest32",
        },
        "fit_to_model": {
            "height": 16 * grid_height,
            "width": 16 * grid_width,
            "interpolation": "gpu_bilinear_fp32_uint8",
            "policy": "naflex_half_size",
        },
        "patch16_grid": [grid_height, grid_width],
        "patch_cap": None,
        "spatial_pooling": "none",
    }


def native_capped_geometry_payload(
    source_height: int,
    source_width: int,
) -> tuple[NaFlexRecipe, dict[str, object]]:
    """Return the established M4.0 recipe and its complete provenance.

    Args:
        source_height (int): Native source height.
        source_width (int): Native source width.

    Returns:
        tuple[NaFlexRecipe, dict[str, object]]: Exact recipe and payload.
    """
    recipe: NaFlexRecipe = native_capped_recipe(source_height, source_width)
    return recipe, {
        "schema_version": GEOMETRY_SCHEMA_VERSION,
        "spatial_view": "naflex_native_capped",
        "source_size": [source_height, source_width],
        "source_to_fit": {
            "height": recipe.view.resize_height,
            "width": recipe.view.resize_width,
            "interpolation": "pil_bilinear",
            "policy": "direct_source_to_final",
        },
        "fit_to_model": None,
        "patch16_grid": [recipe.view.grid_height, recipe.view.grid_width],
        "patch_cap": {
            "requested": recipe.requested_cap,
            "selected": recipe.selected_cap,
        },
        "recipe": {
            "name": "m40_data.geometry.naflex_no_downscale_recipe",
            "version": NAFLEX_NATIVE_GEOMETRY_VERSION,
            "bucket": recipe.bucket,
            "native_patch_area": recipe.native_patch_area,
            "scale": recipe.scale,
        },
        "spatial_pooling": "none",
    }


__all__: list[str] = [
    "NAFLEX_NATIVE_GEOMETRY_VERSION",
    "NAFLEX_NATIVE_PATCH_CAP",
    "GEOMETRY_SCHEMA_VERSION",
    "NaFlexRecipe",
    "native_capped_geometry_payload",
    "native_capped_recipe",
    "qwen_half_geometry_payload",
]
