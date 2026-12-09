# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Hand-authored object masks for the ``manual`` multi-res backend (M1.8.2).

The M1.8.2 object-permanence probe removes a *specific* object's patches from
Qwen3.5-VL's visual token stream -- the same token-drop the trained pruner
does, but driven by a human-drawn region + frame range instead of the learned
scorer. This module is the pure, GPU-free core of that: it converts a list of
:class:`MaskRegion` (a pixel bounding box + the frame range to hide it over)
into the ``(grid_t, gh, gw)`` boolean **keep grid** the wrapper's sparse encode
path consumes (``eval/models/qwen35_multires.py::_encode_specs``), and renders a
cell-accurate blackout **preview** so a human can confirm -- before spending a
GPU -- that the cells being dropped are exactly the ones they intended.

Why it lives here (not in ``geom.py``): ``geom.py`` is the packing reference
with a strict Cython twin API; this is an experiment-specific, backend-only
helper. It is deliberately importable on a CPU-only dev box (numpy + PIL only,
no torch, no lmms-eval stack) so the mask-authoring notebook and the CPU unit
test can both use it.

Coordinate conventions (all at *decode resolution*, matching what the wrapper
feeds Qwen):
  * A keep-grid cell is a ``QWEN_GROUP_PX`` (32) px block = one Qwen merged
    group (spatial_merge_size(2) * patch(16)).
  * A bbox is ``(x0, y0, x1, y1)`` in pixels; ``x`` is horizontal (column ->
    ``gj``), ``y`` is vertical (row -> ``gi``). This matches the wrapper's
    ``coverage_center`` (h = row, w = col).
  * The keep grid's dim 0 is the **cube** axis (``grid_t``), not the frame
    axis: Qwen pairs frames (temporal_patch_size=2), so sampled frame ``f``
    lives in cube ``f // 2``.

Shape legend: grid_t = cubes (frame pairs); gh/gw = finest merged grid
(H/32, W/32); the grid is ``(grid_t, gh, gw)`` bool where True = KEEP.
"""

from __future__ import annotations

import math
from typing import NamedTuple, NotRequired, Optional, TypedDict, Union

import numpy as np
from PIL import Image as _PILImage, ImageDraw

from eval.models.multires.geom import QWEN_GROUP_PX


class MaskRegionDict(TypedDict):
    """Raw mask region at the manifest and notebook boundary.

    Attributes:
        bbox (list[int] | tuple[int, ...]): Four pixel coordinates.
        from_frame (int): Optional inclusive first sampled-frame index.
        to_frame (int | None): Optional inclusive last index; ``None`` means
            through the end of the video.
    """

    bbox: list[int] | tuple[int, ...]
    from_frame: NotRequired[int]
    to_frame: NotRequired[int | None]


class MaskRegion(NamedTuple):
    """One hand-authored object mask: a pixel bbox over a sampled-frame range.

    Attributes:
        bbox (tuple[int, int, int, int]): ``(x0, y0, x1, y1)`` in decode-resolution
            pixels (x = horizontal, y = vertical). Order-insensitive (normalized
            in :func:`bbox_to_cells`).
        from_frame (int): first sampled-frame index to hide the object (inclusive).
            Frames before this are the "establishment" window kept intact.
        to_frame (Optional[int]): last sampled-frame index to hide (inclusive);
            ``None`` = hide through the end of the video.
    """

    bbox: tuple[int, int, int, int]
    from_frame: int = 0
    to_frame: Optional[int] = None


def regions_from_spec(
    raw: list[MaskRegionDict] | list[MaskRegion] | None,
) -> list[MaskRegion]:
    """Parse manifest/JSON mask entries into :class:`MaskRegion` objects.

    Accepts a list of dicts (``{"bbox": [x0, y0, x1, y1], "from_frame": k,
    "to_frame": m}``) as written by the notebook / job manifest, or an already-
    parsed ``list[MaskRegion]`` (returned unchanged), or ``None`` (-> ``[]``,
    the "unmasked" condition).

    Args:
        raw (list[MaskRegionDict] | list[MaskRegion] | None): mask entries.

    Returns:
        list[MaskRegion]: parsed regions (empty list for ``None`` / ``[]``).

    Raises:
        ValueError: if a dict entry lacks a 4-element ``bbox``.
    """
    if not raw:
        return []
    out: list[MaskRegion] = []
    for r in raw:
        if isinstance(r, MaskRegion):
            out.append(r)
            continue
        bbox_raw: Union[list[int], tuple[int, ...]] = r["bbox"]
        if len(bbox_raw) != 4:
            raise ValueError(
                f"mask region bbox must be (x0,y0,x1,y1); got {bbox_raw!r}"
            )
        x0, y0, x1, y1 = (int(v) for v in bbox_raw)
        to_frame_raw: Optional[int] = r.get("to_frame")
        out.append(
            MaskRegion(
                bbox=(x0, y0, x1, y1),
                from_frame=int(r.get("from_frame", 0)),
                to_frame=None if to_frame_raw is None else int(to_frame_raw),
            )
        )
    return out


def bbox_to_cells(
    bbox: tuple[int, int, int, int],
    gh: int,
    gw: int,
    group_px: int = QWEN_GROUP_PX,
) -> tuple[int, int, int, int]:
    """Map a pixel bbox to the inclusive keep-grid cell range it OVERLAPS.

    A cell ``c`` on an axis spans ``[c*group_px, (c+1)*group_px)``; it overlaps
    ``[lo, hi)`` iff ``c*group_px < hi`` and ``(c+1)*group_px > lo``. So the
    touched cells are ``floor(lo/group_px) .. ceil(hi/group_px)-1``. Overlap (not
    strict containment) semantics deliberately over-cover by up to one cell per
    edge so a hand-drawn box that clips the object still hides all of it; the
    human confirms via :func:`render_masked_frames`.

    Args:
        bbox (tuple[int, int, int, int]): ``(x0, y0, x1, y1)`` in pixels
            (order-insensitive; normalized here).
        gh (int): grid rows (H // group_px).
        gw (int): grid cols (W // group_px).
        group_px (int): cell size in pixels (default ``QWEN_GROUP_PX`` = 32).

    Returns:
        tuple[int, int, int, int]: ``(gi0, gi1, gj0, gj1)`` inclusive cell
        bounds, clamped to the grid. ``gi1 < gi0`` or ``gj1 < gj0`` means the
        bbox is empty / entirely off-grid (no cells).
    """
    x0f, x1f = sorted((float(bbox[0]), float(bbox[2])))
    y0f, y1f = sorted((float(bbox[1]), float(bbox[3])))
    gj0: int = max(0, int(math.floor(x0f / group_px)))
    gj1: int = min(gw - 1, int(math.ceil(x1f / group_px)) - 1)
    gi0: int = max(0, int(math.floor(y0f / group_px)))
    gi1: int = min(gh - 1, int(math.ceil(y1f / group_px)) - 1)
    return gi0, gi1, gj0, gj1


def build_manual_keep_grid(
    grid_t: int,
    gh: int,
    gw: int,
    regions: list[MaskRegion],
    group_px: int = QWEN_GROUP_PX,
) -> np.ndarray:
    """Build the ``(grid_t, gh, gw)`` bool keep grid (True = keep) for a mask.

    Starts all-kept and clears each region's overlapping cells over its cube
    range. Sampled frame ``f`` -> cube ``f // 2``; ``from_frame`` and (inclusive)
    ``to_frame`` bound the masked cube slice. Regions with an empty cell range or
    empty cube range are skipped. An empty ``regions`` list yields the all-kept
    grid -- i.e. the "unmasked" control, which then flows through the identical
    sparse encode path as the masked arm (only the grid differs).

    Args:
        grid_t (int): number of cubes (frame pairs) == ``video_grid_thw[0,0]``.
        gh (int): grid rows (H // group_px == grid_h // 2).
        gw (int): grid cols (W // group_px == grid_w // 2).
        regions (list[MaskRegion]): hand-authored masks.
        group_px (int): cell size in pixels (default 32).

    Returns:
        np.ndarray: ``(grid_t, gh, gw)`` bool, True where the patch is KEPT.
    """
    keep: np.ndarray = np.ones((grid_t, gh, gw), dtype=bool)  # (grid_t, gh, gw)
    for r in regions:
        gi0, gi1, gj0, gj1 = bbox_to_cells(r.bbox, gh, gw, group_px)
        if gi1 < gi0 or gj1 < gj0:
            continue  # empty / off-grid bbox
        from_cube: int = max(0, r.from_frame // 2)
        to_cube: int = (  # exclusive
            grid_t if r.to_frame is None else min(grid_t, r.to_frame // 2 + 1)
        )
        if to_cube <= from_cube:
            continue  # empty cube range
        keep[from_cube:to_cube, gi0 : gi1 + 1, gj0 : gj1 + 1] = False
    return keep


def render_masked_frames(
    frames: list[_PILImage.Image],
    regions: list[MaskRegion],
    group_px: int = QWEN_GROUP_PX,
    draw_bbox: bool = True,
) -> list[_PILImage.Image]:
    """Render a cell-accurate blackout PREVIEW of what the model will drop.

    For each sampled frame, blacks out exactly the keep-grid cells that
    :func:`build_manual_keep_grid` clears for that frame's cube -- so the preview
    is byte-faithful to the tokens the model loses (preview fidelity, not the raw
    hand-drawn bbox). Optionally overlays the original bbox outline (red) so the
    human sees both their box and the cell-snapped mask it produced. Pure PIL /
    numpy (no GPU, no model), so the authoring notebook can call it on a
    CPU-only machine.

    Args:
        frames (list[_PILImage.Image]): the sampled frames (same sampling +
            resolution as inference), each ``(H, W)`` with H, W multiples of
            ``group_px``.
        regions (list[MaskRegion]): the masks to preview.
        group_px (int): cell size in pixels (default 32).
        draw_bbox (bool): overlay the original bbox outline(s).

    Returns:
        list[_PILImage.Image]: RGB frames with the dropped cells blacked out.

    Raises:
        ValueError: if ``frames`` is empty.
    """
    if not frames:
        raise ValueError("render_masked_frames: no frames")
    w, h = frames[0].size  # PIL size is (W, H)
    gw: int = w // group_px
    gh: int = h // group_px
    grid_t: int = max(1, len(frames) // 2)
    keep: np.ndarray = build_manual_keep_grid(grid_t, gh, gw, regions, group_px)
    out: list[_PILImage.Image] = []
    for i, f in enumerate(frames):
        cube: int = min(grid_t - 1, i // 2)
        arr: np.ndarray = np.asarray(f.convert("RGB")).copy()  # (H, W, 3) uint8
        cleared: np.ndarray = ~keep[cube]  # (gh, gw) bool: True where dropped
        for gi, gj in np.argwhere(cleared):
            y0: int = int(gi) * group_px
            x0: int = int(gj) * group_px
            arr[y0 : y0 + group_px, x0 : x0 + group_px] = 0
        img: _PILImage.Image = _PILImage.fromarray(arr)
        if draw_bbox and regions:
            draw: ImageDraw.ImageDraw = ImageDraw.Draw(img)
            for r in regions:
                # Only outline on frames where this region is actually active.
                active: bool = (i >= r.from_frame) and (
                    r.to_frame is None or i <= r.to_frame
                )
                if active:
                    draw.rectangle(list(r.bbox), outline=(255, 0, 0), width=2)
        out.append(img)
    return out


def draw_grid_overlay(
    frame: _PILImage.Image,
    group_px: int = QWEN_GROUP_PX,
    label_every: int = 4,
) -> _PILImage.Image:
    """Overlay a ``group_px`` gridline mesh + pixel-coordinate labels on a frame.

    A coordinate-picking aid for the mask-authoring notebook: the human reads a
    bbox's ``(x0, y0, x1, y1)`` straight off the labeled gridlines. Pure PIL (no
    GPU). Does not modify the input.

    Args:
        frame (_PILImage.Image): a sampled frame.
        group_px (int): gridline spacing in pixels (default 32 = one cell).
        label_every (int): label every Nth gridline (keeps the mesh readable).

    Returns:
        _PILImage.Image: a copy with the grid + labels drawn.
    """
    img: _PILImage.Image = frame.convert("RGB").copy()
    draw: ImageDraw.ImageDraw = ImageDraw.Draw(img)
    w, h = img.size
    for x in range(0, w + 1, group_px):
        draw.line([(x, 0), (x, h)], fill=(0, 255, 0), width=1)
        if (x // group_px) % label_every == 0:
            draw.text((x + 1, 1), str(x), fill=(255, 255, 0))
    for y in range(0, h + 1, group_px):
        draw.line([(0, y), (w, y)], fill=(0, 255, 0), width=1)
        if (y // group_px) % label_every == 0:
            draw.text((1, y + 1), str(y), fill=(255, 255, 0))
    return img
