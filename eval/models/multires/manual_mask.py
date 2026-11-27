"""Compatibility imports for the relocated manual-backend mask helpers."""

from __future__ import annotations

from eval.models.multires.backends.manual.mask import (
    bbox_to_cells,
    build_manual_keep_grid,
    draw_grid_overlay,
    MaskRegion,
    MaskRegionDict,
    regions_from_spec,
    render_masked_frames,
)

__all__ = [
    "bbox_to_cells",
    "build_manual_keep_grid",
    "draw_grid_overlay",
    "MaskRegion",
    "MaskRegionDict",
    "regions_from_spec",
    "render_masked_frames",
]
