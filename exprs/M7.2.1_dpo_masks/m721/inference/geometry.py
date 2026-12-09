# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pure frame and multires-token geometry for M7.2.1.

The policy keeps the duration-derived frame count and lowers only spatial
resolution when dense fine plus ``coarse_m=2`` tokens exceed Qwen's budget.
Media decoding later caps the requested frame count to distinct source frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Final

from eval.models.multires.tile_geom import coarse_grid_for
from m721.contract import CONTRACT
from stove.video_geometry import fit_spatial_grid_under_budget

GEOMETRY_SCHEMA_VERSION: Final[str] = "m721-geometry-v2"
TEMPORAL_PATCH_SIZE: Final[int] = 2
MERGED_TOKEN_EDGE_PX: Final[int] = 32
RESOLUTION_SEARCH_STEPS: Final[int] = 64


@dataclass(frozen=True)
class GeometryPlan:
    """Exact geometry and visual-token cost for one decoded video.

    Attributes:
        source_frame_count (int | None): Decoded source count, if known.
        source_fps (float | None): Decoded average FPS, if known.
        frame_count (int): Even number of frames to sample.
        frame_height (int): Resized frame height, divisible by 32.
        frame_width (int): Resized frame width, divisible by 32.
        fine_grid_shape (tuple[int, int, int]): Fine ``(L, gh, gw)`` grid.
        coarse_grid_shape (tuple[int, int, int]): Coarse ``(L, cgh, cgw)`` grid.
        fine_tokens (int): Dense fine-token count.
        coarse_tokens (int): Always-kept coarse-token count.
        total_tokens (int): Fine plus coarse tokens.
        frame_indices (tuple[int, ...]): Exact source indices after decoding.
    """

    source_frame_count: int | None
    source_fps: float | None
    frame_count: int
    frame_height: int
    frame_width: int
    fine_grid_shape: tuple[int, int, int]
    coarse_grid_shape: tuple[int, int, int]
    fine_tokens: int
    coarse_tokens: int
    total_tokens: int
    frame_indices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Validate the geometry identities.

        Returns:
            None.

        Raises:
            ValueError: If dimensions, grids, counts, or indices disagree.
        """
        if self.frame_count <= 0 or self.frame_count % TEMPORAL_PATCH_SIZE:
            raise ValueError("frame_count must be positive and even")
        if (
            self.frame_height <= 0
            or self.frame_width <= 0
            or self.frame_height % MERGED_TOKEN_EDGE_PX
            or self.frame_width % MERGED_TOKEN_EDGE_PX
        ):
            raise ValueError("frame dimensions must be positive multiples of 32")
        grid_t: int = self.frame_count // TEMPORAL_PATCH_SIZE
        grid_h: int = self.frame_height // MERGED_TOKEN_EDGE_PX
        grid_w: int = self.frame_width // MERGED_TOKEN_EDGE_PX
        if self.fine_grid_shape != (grid_t, grid_h, grid_w):
            raise ValueError("fine_grid_shape differs from frame geometry")
        coarse_h: int
        coarse_w: int
        coarse_h, coarse_w = coarse_grid_for(
            self.frame_height,
            self.frame_width,
            CONTRACT.coarse_m,
        )
        if self.coarse_grid_shape != (grid_t, coarse_h, coarse_w):
            raise ValueError("coarse_grid_shape differs from frame geometry")
        if self.fine_tokens != grid_t * grid_h * grid_w:
            raise ValueError("fine_tokens differs from the fine grid")
        if self.coarse_tokens != grid_t * coarse_h * coarse_w:
            raise ValueError("coarse_tokens differs from the coarse grid")
        if self.total_tokens != self.fine_tokens + self.coarse_tokens:
            raise ValueError("total_tokens must equal fine plus coarse tokens")
        if self.total_tokens > CONTRACT.max_visual_tokens:
            raise ValueError("geometry exceeds the frozen visual-token budget")
        if self.source_frame_count is not None and self.source_frame_count <= 0:
            raise ValueError("source_frame_count must be positive when present")
        if self.source_fps is not None and (
            not math.isfinite(self.source_fps) or self.source_fps <= 0.0
        ):
            raise ValueError("source_fps must be finite and positive when present")
        if self.frame_indices:
            if len(self.frame_indices) != self.frame_count:
                raise ValueError("frame_indices length differs from frame_count")
            if any(
                right <= left
                for left, right in zip(self.frame_indices, self.frame_indices[1:])
            ):
                raise ValueError("frame_indices must be strictly increasing")
            if self.source_frame_count is None:
                raise ValueError("frame_indices require source_frame_count")
            if (
                self.frame_indices[0] < 0
                or self.frame_indices[-1] >= self.source_frame_count
            ):
                raise ValueError("frame index lies outside the decoded source")


def sampled_frame_count(duration_seconds: float) -> int:
    """Return the one-FPS frame count clamped to the frozen even range.

    Args:
        duration_seconds (float): Finite nonnegative source duration.

    Returns:
        int: Even frame count in ``[64, 512]``.

    Raises:
        ValueError: If the duration is negative or non-finite.
    """
    duration: float = float(duration_seconds)
    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError("duration_seconds must be finite and nonnegative")
    count: int = min(
        CONTRACT.max_frames, max(CONTRACT.min_frames, math.floor(duration))
    )
    return count - count % TEMPORAL_PATCH_SIZE


def token_counts(
    frame_count: int,
    frame_height: int,
    frame_width: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int], int, int, int]:
    """Calculate fine/coarse grids and token counts.

    Args:
        frame_count (int): Positive even frame count.
        frame_height (int): Positive height divisible by 32.
        frame_width (int): Positive width divisible by 32.

    Returns:
        tuple[tuple[int, int, int], tuple[int, int, int], int, int, int]: Fine
        grid, coarse grid, fine tokens, coarse tokens, and total tokens.

    Raises:
        ValueError: If the dimensions cannot form Qwen merged groups.
    """
    if frame_count <= 0 or frame_count % TEMPORAL_PATCH_SIZE:
        raise ValueError("frame_count must be positive and even")
    if (
        frame_height <= 0
        or frame_width <= 0
        or frame_height % MERGED_TOKEN_EDGE_PX
        or frame_width % MERGED_TOKEN_EDGE_PX
    ):
        raise ValueError("frame dimensions must be positive multiples of 32")
    grid_t: int = frame_count // TEMPORAL_PATCH_SIZE
    grid_h: int = frame_height // MERGED_TOKEN_EDGE_PX
    grid_w: int = frame_width // MERGED_TOKEN_EDGE_PX
    coarse_h: int
    coarse_w: int
    coarse_h, coarse_w = coarse_grid_for(
        frame_height,
        frame_width,
        CONTRACT.coarse_m,
    )
    fine: int = grid_t * grid_h * grid_w
    coarse: int = grid_t * coarse_h * coarse_w
    return (
        (grid_t, grid_h, grid_w),
        (grid_t, coarse_h, coarse_w),
        fine,
        coarse,
        fine + coarse,
    )


def fit_geometry(
    duration_seconds: float,
    native_height: int,
    native_width: int,
) -> GeometryPlan:
    """Fit fixed-duration frames by reducing spatial resolution only.

    Args:
        duration_seconds (float): Source duration used for one-FPS sampling.
        native_height (int): Positive source height.
        native_width (int): Positive source width.

    Returns:
        GeometryPlan: Largest nearest-32 aspect-preserving geometry that fits.

    Raises:
        ValueError: If metadata is invalid or even 32x32 cannot fit.
    """
    if native_height <= 0 or native_width <= 0:
        raise ValueError("native dimensions must be positive")
    frame_count: int = sampled_frame_count(duration_seconds)

    def total_tokens(height: int, width: int) -> int:
        """Return the exact dense fine-plus-coarse cost for one grid.

        Args:
            height (int): Multiple-of-32 frame height.
            width (int): Multiple-of-32 frame width.

        Returns:
            int: Total visual-token count.
        """
        counts: tuple[
            tuple[int, int, int],
            tuple[int, int, int],
            int,
            int,
            int,
        ] = token_counts(frame_count, height, width)
        return counts[-1]

    selected_height: int
    selected_width: int
    selected_height, selected_width = fit_spatial_grid_under_budget(
        native_height,
        native_width,
        max_h=CONTRACT.max_height,
        max_w=CONTRACT.max_width,
        quantum=MERGED_TOKEN_EDGE_PX,
        budget=CONTRACT.max_visual_tokens,
        cost_fn=total_tokens,
        search_steps=RESOLUTION_SEARCH_STEPS,
    )
    return _make_plan(frame_count, selected_height, selected_width)


def bind_decoded_source(
    plan: GeometryPlan,
    *,
    source_frame_count: int,
    source_fps: float,
) -> GeometryPlan:
    """Cap a planned sample to distinct frames and bind exact indices.

    Args:
        plan (GeometryPlan): Metadata-derived geometry before decoding.
        source_frame_count (int): Number of frames exposed by the decoder.
        source_fps (float): Decoder-reported average FPS.

    Returns:
        GeometryPlan: Runtime geometry with exact uniform source indices.

    Raises:
        ValueError: If the decoded source cannot form one temporal pair.
    """
    if source_frame_count < TEMPORAL_PATCH_SIZE:
        raise ValueError("video cannot form one Qwen temporal pair")
    if not math.isfinite(source_fps) or source_fps <= 0.0:
        raise ValueError("source_fps must be finite and positive")
    count: int = min(plan.frame_count, source_frame_count)
    count -= count % TEMPORAL_PATCH_SIZE
    if count < TEMPORAL_PATCH_SIZE:
        raise ValueError("video cannot form one Qwen temporal pair")
    if count == 1:
        indices: tuple[int, ...] = (0,)
    else:
        denominator: int = count - 1
        indices = tuple(
            (position * (source_frame_count - 1)) // denominator
            for position in range(count)
        )
    fine_grid: tuple[int, int, int]
    coarse_grid: tuple[int, int, int]
    fine: int
    coarse: int
    total: int
    fine_grid, coarse_grid, fine, coarse, total = token_counts(
        count,
        plan.frame_height,
        plan.frame_width,
    )
    return replace(
        plan,
        source_frame_count=source_frame_count,
        source_fps=float(source_fps),
        frame_count=count,
        fine_grid_shape=fine_grid,
        coarse_grid_shape=coarse_grid,
        fine_tokens=fine,
        coarse_tokens=coarse,
        total_tokens=total,
        frame_indices=indices,
    )


def _make_plan(frame_count: int, height: int, width: int) -> GeometryPlan:
    """Construct one validated metadata-only plan.

    Args:
        frame_count (int): Positive even frame count.
        height (int): Frame height divisible by 32.
        width (int): Frame width divisible by 32.

    Returns:
        GeometryPlan: Validated geometry without decoded-source fields.
    """
    fine_grid: tuple[int, int, int]
    coarse_grid: tuple[int, int, int]
    fine: int
    coarse: int
    total: int
    fine_grid, coarse_grid, fine, coarse, total = token_counts(
        frame_count,
        height,
        width,
    )
    return GeometryPlan(
        source_frame_count=None,
        source_fps=None,
        frame_count=frame_count,
        frame_height=height,
        frame_width=width,
        fine_grid_shape=fine_grid,
        coarse_grid_shape=coarse_grid,
        fine_tokens=fine,
        coarse_tokens=coarse,
        total_tokens=total,
    )


__all__: list[str] = [
    "GEOMETRY_SCHEMA_VERSION",
    "GeometryPlan",
    "bind_decoded_source",
    "fit_geometry",
    "sampled_frame_count",
    "token_counts",
]
