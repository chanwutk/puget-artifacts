# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Strict spatial targets and temporal/spatial joint labels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from .clock import FrameClock, frames_to_cubes, outward_frame_mask, TemporalRange

BinaryGrid = tuple[tuple[tuple[bool, ...], ...], ...]
FloatGrid = tuple[tuple[tuple[float, ...], ...], ...]
TargetPolicy: TypeAlias = Literal["range_projected", "all_cubes"]


@dataclass(frozen=True)
class LabelTargets:
    """Three binary targets and their valid-cell mask.

    Attributes:
        temporal (tuple[bool, ...]): One target per two-frame cube.
        spatial (BinaryGrid): Strict-positive spatial target.
        joint (BinaryGrid): Broadcast temporal AND spatial target.
        valid (BinaryGrid): All-true grid retained by the artifact contract.
        contingency (tuple[int, int, int, int]): Counts for ``00, 01, 10, 11``.
    """

    temporal: tuple[bool, ...]
    spatial: BinaryGrid
    joint: BinaryGrid
    valid: BinaryGrid
    contingency: tuple[int, int, int, int]


@dataclass(frozen=True)
class PackedLabelTargets:
    """Packed production targets and their exact positive counts.

    Attributes:
        temporal (tuple[bool, ...]): One target per two-frame cube.
        temporal_bits (bytes): Little-endian packed temporal target.
        spatial_bits (bytes): Little-endian packed strict-positive spatial target.
        joint_bits (bytes): Little-endian packed temporal/spatial AND target.
        valid_bits (bytes): Little-endian packed all-valid target.
        grid_shape (tuple[int, int, int]): Cube, row, and column counts.
        contingency (tuple[int, int, int, int]): Counts for ``00, 01, 10, 11``.
        spatial_positive_count (int): Strict-positive spatial cell count.
        joint_positive_count (int): Positive joint cell count.
    """

    temporal: tuple[bool, ...]
    temporal_bits: bytes
    spatial_bits: bytes
    joint_bits: bytes
    valid_bits: bytes
    grid_shape: tuple[int, int, int]
    contingency: tuple[int, int, int, int]
    spatial_positive_count: int
    joint_positive_count: int

    @property
    def cell_count(self) -> int:
        """Return the number of valid spatial cells.

        Returns:
            int: Product of the three grid dimensions.
        """
        cubes: int
        rows: int
        columns: int
        cubes, rows, columns = self.grid_shape
        return cubes * rows * columns


def _pack(bits: NDArray[np.bool_]) -> bytes:
    """Pack a C-order Boolean array little-endian within each byte.

    Args:
        bits (NDArray[np.bool_]): Boolean target of any shape.

    Returns:
        bytes: Packed C-order target bytes.
    """
    flat: NDArray[np.bool_] = bits.reshape(-1)  # (N,)
    packed: NDArray[np.uint8] = np.packbits(flat, bitorder="little")  # (ceil(N/8),)
    return packed.tobytes()


def _valid_bits(cell_count: int) -> bytes:
    """Return a packed all-true mask with zeroed byte padding.

    Args:
        cell_count (int): Number of logical valid cells.

    Returns:
        bytes: Little-endian packed all-true mask.
    """
    full_bytes: int
    remainder: int
    full_bytes, remainder = divmod(cell_count, 8)
    tail: bytes = bytes(((1 << remainder) - 1,)) if remainder else b""
    return b"\xff" * full_bytes + tail


def _temporal_target(
    *,
    clock: FrameClock,
    ranges: tuple[TemporalRange, ...],
    target_policy: TargetPolicy,
    cubes: int,
) -> tuple[bool, ...]:
    """Construct the shared policy-selected cube target.

    Args:
        clock (FrameClock): Sampled-frame clock.
        ranges (tuple[TemporalRange, ...]): Policy-matched range inventory.
        target_policy (TargetPolicy): Temporal target construction rule.
        cubes (int): Number of spatial cubes.

    Returns:
        tuple[bool, ...]: One Boolean target per temporal cube.

    Raises:
        ValueError: The policy and range inventory are inconsistent.
    """
    if target_policy == "range_projected":
        if not ranges:
            raise ValueError("range_projected targets require temporal ranges")
        frame_mask: tuple[bool, ...] = outward_frame_mask(clock, ranges)
        return frames_to_cubes(frame_mask)
    if target_policy == "all_cubes":
        if ranges:
            raise ValueError("all_cubes targets must not carry temporal ranges")
        return (True,) * cubes
    raise ValueError(f"unknown temporal target policy: {target_policy}")


def build_packed_targets(
    *,
    logits: NDArray[np.float32] | None = None,
    clock: FrameClock,
    ranges: tuple[TemporalRange, ...],
    target_policy: TargetPolicy,
    spatial_mask: NDArray[np.bool_] | None = None,
) -> PackedLabelTargets:
    """Construct production targets without expanding cells into Python objects.

    Args:
        logits (NDArray[np.float32] | None): Legacy FP32 scores, thresholded at zero.
        clock (FrameClock): Clock with exactly ``2 * L`` sampled frames.
        ranges (tuple[TemporalRange, ...]): Authoritative temporal ranges for
            ``range_projected``; empty for ``all_cubes``.
        target_policy (TargetPolicy): Temporal target construction rule.
        spatial_mask (NDArray[np.bool_] | None): Selected binary ``(L, gh, gw)``
            mask. Exactly one of ``logits`` and ``spatial_mask`` is supplied.

    Returns:
        PackedLabelTargets: Packed masks, counts, and temporal target.

    Raises:
        ValueError: The array shape or policy/range inventory is inconsistent.
    """
    if (logits is None) == (spatial_mask is None):
        raise ValueError("supply exactly one of logits and spatial_mask")
    spatial: NDArray[np.bool_] = (
        np.greater(logits, 0.0) if logits is not None else np.asarray(spatial_mask)
    )  # (L, gh, gw)
    if spatial.ndim != 3 or any(size <= 0 for size in spatial.shape):
        raise ValueError("spatial input must have nonempty (L, gh, gw) shape")
    if spatial.dtype != np.bool_:
        raise ValueError("spatial_mask must be Boolean")
    cubes: int
    rows: int
    columns: int
    cubes, rows, columns = (int(size) for size in spatial.shape)
    temporal: tuple[bool, ...] = _temporal_target(
        clock=clock,
        ranges=ranges,
        target_policy=target_policy,
        cubes=cubes,
    )
    if len(temporal) != cubes:
        raise ValueError("temporal target and spatial cube counts differ")

    temporal_array: NDArray[np.bool_] = np.asarray(temporal, dtype=np.bool_)  # (L,)
    joint: NDArray[np.bool_] = np.logical_and(
        spatial, temporal_array[:, None, None]
    )  # (L, gh, gw)
    spatial_positive_count: int = int(np.count_nonzero(spatial))
    joint_positive_count: int = int(np.count_nonzero(joint))
    cells_per_cube: int = rows * columns
    temporal_positive_cells: int = (
        int(np.count_nonzero(temporal_array)) * cells_per_cube
    )
    cell_count: int = cubes * cells_per_cube
    contingency: tuple[int, int, int, int] = (
        cell_count
        - temporal_positive_cells
        - (spatial_positive_count - joint_positive_count),
        spatial_positive_count - joint_positive_count,
        temporal_positive_cells - joint_positive_count,
        joint_positive_count,
    )
    return PackedLabelTargets(
        temporal=temporal,
        temporal_bits=_pack(temporal_array),
        spatial_bits=_pack(spatial),
        joint_bits=_pack(joint),
        valid_bits=_valid_bits(cell_count),
        grid_shape=(cubes, rows, columns),
        contingency=contingency,
        spatial_positive_count=spatial_positive_count,
        joint_positive_count=joint_positive_count,
    )


def build_targets(
    *,
    logits: FloatGrid,
    clock: FrameClock,
    ranges: tuple[TemporalRange, ...],
    target_policy: TargetPolicy,
) -> LabelTargets:
    """Construct spatial, policy-selected temporal, and joint targets.

    Args:
        logits (FloatGrid): Stored contiguous FP32-compatible ``(L, gh, gw)`` logits.
        clock (FrameClock): Clock with exactly ``2 * L`` sampled frames.
        ranges (tuple[TemporalRange, ...]): Authoritative temporal ranges for
            ``range_projected``; empty for ``all_cubes``.
        target_policy (TargetPolicy): Temporal target construction rule.

    Returns:
        LabelTargets: Binary targets, validity, and contingency diagnostic.

    Raises:
        ValueError: The target policy and range inventory are inconsistent.
    """
    cubes: int = len(logits)
    rows: int = len(logits[0])
    columns: int = len(logits[0][0])
    valid_grid: BinaryGrid = tuple(
        tuple(tuple(True for _column in range(columns)) for _row in range(rows))
        for _cube in range(cubes)
    )
    temporal: tuple[bool, ...] = _temporal_target(
        clock=clock,
        ranges=ranges,
        target_policy=target_policy,
        cubes=cubes,
    )
    spatial: BinaryGrid = tuple(
        tuple(tuple(value > 0.0 for value in row) for row in cube) for cube in logits
    )
    joint: BinaryGrid = tuple(
        tuple(
            tuple(
                temporal[cube_index] and spatial[cube_index][row_index][column_index]
                for column_index in range(columns)
            )
            for row_index in range(rows)
        )
        for cube_index in range(cubes)
    )
    contingency_counts: list[int] = [0, 0, 0, 0]
    for cube_index in range(cubes):
        for row_index in range(rows):
            for column_index in range(columns):
                temporal_bit: int = int(temporal[cube_index])
                spatial_bit: int = int(spatial[cube_index][row_index][column_index])
                contingency_counts[2 * temporal_bit + spatial_bit] += 1
    return LabelTargets(
        temporal=temporal,
        spatial=spatial,
        joint=joint,
        valid=valid_grid,
        contingency=(
            contingency_counts[0],
            contingency_counts[1],
            contingency_counts[2],
            contingency_counts[3],
        ),
    )
