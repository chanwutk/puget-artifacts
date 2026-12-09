# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Exact sample-normalized class masses for all views and label heads."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

from .labels import BinaryGrid, LabelTargets, PackedLabelTargets

VIEWS: tuple[str, ...] = (
    "temporal_s",
    "temporal_l",
    "all_s",
    "all_l",
    "temporal_as_is",
    "all_as_is",
)
HEADS: tuple[str, ...] = ("spatial", "temporal", "joint")


@dataclass(frozen=True)
class HeadMass:
    """Sample-normalized positive/negative class mass.

    Attributes:
        positive_mass (float): Sum of per-sample positive fractions.
        negative_mass (float): Sum of per-sample negative fractions.
        pos_weight (float): Negative mass divided by positive mass.
        sample_count (int): Number of repeat-one samples contributing.
    """

    positive_mass: float
    negative_mass: float
    pos_weight: float
    sample_count: int


class LabelSample(NamedTuple):
    """One labeled geometry exposure and its exact view memberships.

    Attributes:
        views (tuple[str, ...]): Nonempty subset of the four frozen views.
        targets (LabelTargets): Validated targets for the exposure.
    """

    views: tuple[str, ...]
    targets: LabelTargets


class MassAccumulator:
    """Accumulate only per-sample fractions, never full target grids.

    Attributes:
        required_views (tuple[str, ...]): Views that must be populated.
        fractions (dict[str, dict[str, list[float]]]): Scalar fractions.
    """

    def __init__(self, required_views: tuple[str, ...] = VIEWS) -> None:
        """Initialize empty scalar accumulators.

        Args:
            required_views (tuple[str, ...]): Required unique views.
        """
        self.required_views: tuple[str, ...] = required_views
        self.fractions: dict[str, dict[str, list[float]]] = {
            view: {head: [] for head in HEADS} for view in required_views
        }

    def add(self, sample: LabelSample) -> None:
        """Add one sample's three scalar fractions.

        Args:
            sample (LabelSample): One labeled geometry exposure.

        Returns:
            None.
        """
        values: dict[str, float] = {
            "spatial": _grid_fraction(sample.targets.spatial, sample.targets.valid),
            "temporal": sum(int(value) for value in sample.targets.temporal)
            / len(sample.targets.temporal),
            "joint": _grid_fraction(sample.targets.joint, sample.targets.valid),
        }
        self._add_values(sample.views, values)

    def add_packed(self, views: tuple[str, ...], targets: PackedLabelTargets) -> None:
        """Add one packed production sample without unpacking its masks.

        Args:
            views (tuple[str, ...]): Exact view memberships.
            targets (PackedLabelTargets): Packed targets and positive counts.

        Returns:
            None.
        """
        cell_count: int = targets.cell_count
        values: dict[str, float] = {
            "spatial": targets.spatial_positive_count / cell_count,
            "temporal": sum(int(value) for value in targets.temporal)
            / len(targets.temporal),
            "joint": targets.joint_positive_count / cell_count,
        }
        self._add_values(views, values)

    def _add_values(self, views: tuple[str, ...], values: dict[str, float]) -> None:
        """Append one sample's precomputed head fractions.

        Args:
            views (tuple[str, ...]): Exact view memberships.
            values (dict[str, float]): Positive fraction for each head.

        Returns:
            None.
        """
        for view in views:
            if view in self.fractions:
                for head in HEADS:
                    self.fractions[view][head].append(values[head])

    def finish(self) -> dict[str, dict[str, HeadMass]]:
        """Finalize exact masses with stable summation.

        Returns:
            dict[str, dict[str, HeadMass]]: View/head masses.
        """
        result: dict[str, dict[str, HeadMass]] = {
            view: {} for view in self.required_views
        }
        for view in self.required_views:
            for head in HEADS:
                values: list[float] = self.fractions[view][head]
                if not values:
                    raise ValueError(f"view {view!r} has no samples")
                positive: float = math.fsum(values)
                negative: float = math.fsum(1.0 - value for value in values)
                if positive <= 0.0:
                    raise ValueError(
                        f"view {view!r} head {head!r} has zero positive mass"
                    )
                result[view][head] = HeadMass(
                    positive, negative, negative / positive, len(values)
                )
        return result


def _grid_fraction(grid: BinaryGrid, valid: BinaryGrid) -> float:
    """Return positive fraction over valid cells only.

    Args:
        grid (BinaryGrid): Binary head target.
        valid (BinaryGrid): Parallel validity mask.

    Returns:
        float: Positive count divided by valid count.

    Raises:
        ValueError: The sample has no valid cells.
    """
    valid_count: int = sum(
        int(value) for cube in valid for row in cube for value in row
    )
    if valid_count == 0:
        raise ValueError("sample contains no valid cells")
    positive_count: int = sum(
        int(value and valid[cube_index][row_index][column_index])
        for cube_index, cube in enumerate(grid)
        for row_index, row in enumerate(cube)
        for column_index, value in enumerate(row)
    )
    return positive_count / valid_count


def compute_view_masses(
    samples: tuple[LabelSample, ...],
    *,
    required_views: tuple[str, ...] = VIEWS,
) -> dict[str, dict[str, HeadMass]]:
    """Compute every per-view/head sample-normalized mass.

    Args:
        samples (tuple[LabelSample, ...]): Labeled geometry exposures.
        required_views (tuple[str, ...]): Views that must be populated.

    Returns:
        dict[str, dict[str, HeadMass]]: Six views by three heads.

    Raises:
        ValueError: A view is empty or its positive mass is zero.
    """
    accumulator: MassAccumulator = MassAccumulator(required_views)
    for sample in samples:
        accumulator.add(sample)
    return accumulator.finish()
