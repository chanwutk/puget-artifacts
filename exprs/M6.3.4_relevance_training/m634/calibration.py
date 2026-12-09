# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Frozen six-arm learning-rate calibration plan and decision rule."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Mapping

from .json_utils import canonical_json
from .optimizer import OPTIMIZER_GROUP_NAMES
from .schema import Architecture, ARCHITECTURES, HeadName

CALIBRATION_MULTIPLIERS: tuple[float, ...] = (0.5, 1.0, 2.0)
CALIBRATION_EXAMPLES: int = 512
CALIBRATION_STEPS: int = 16
CALIBRATION_WARMUP_STEPS: int = 1
CALIBRATION_EFFECTIVE_BATCH: int = 32


def calibration_slice(
    example_ids: tuple[str, ...], *, seed: int = 0, count: int = 512
) -> tuple[tuple[int, ...], str]:
    """Select examples in deterministic seed-hash order across both views.

    Args:
        example_ids (tuple[str, ...]): Exact view-order training identities.
        seed (int): Frozen ordering seed.
        count (int): Required calibration examples.

    Returns:
        tuple[tuple[int, ...], str]: Source indices and selected-ID digest.

    Raises:
        ValueError: The view is too small or identities repeat.
    """
    if len(example_ids) < count or len(set(example_ids)) != len(example_ids):
        raise ValueError("calibration view is too small or repeats examples")
    ordered: list[int] = sorted(
        range(len(example_ids)),
        key=lambda index: hashlib.sha256(
            f"{seed}\0{example_ids[index]}".encode("utf-8")
        ).digest(),
    )
    selected: tuple[int, ...] = tuple(ordered[:count])
    digest: str = hashlib.sha256(
        canonical_json([example_ids[index] for index in selected]).encode("utf-8")
    ).hexdigest()
    return selected, digest


@dataclass(frozen=True)
class CalibrationArm:
    """One disposable architecture-by-LR calibration arm.

    Attributes:
        architecture (Architecture): Add-back cadence.
        multiplier (float): Common multiplier for both linked LR roles.
        seed (int): Frozen model/sampler/dropout seed.
        view (str): Fixed canonical calibration view.
    """

    architecture: Architecture
    multiplier: float
    seed: int = 0
    view: str = "temporal_as_is"

    def __post_init__(self) -> None:
        """Validate the frozen calibration cell.

        Returns:
            None.

        Raises:
            ValueError: A field differs from the frozen grid.
        """
        if self.architecture not in ARCHITECTURES:
            raise ValueError("unsupported calibration architecture")
        if self.multiplier not in CALIBRATION_MULTIPLIERS:
            raise ValueError("unsupported calibration multiplier")
        if self.seed != 0 or self.view != "temporal_as_is":
            raise ValueError("calibration seed/view are frozen")


@dataclass(frozen=True)
class StepTrace:
    """Compact stability trace for one optimizer step.

    Attributes:
        loss (float): Equal three-head loss.
        finite (bool): Whether every recorded number is finite.
        head_losses (Mapping[HeadName, float]): Spatial/temporal/joint losses.
        gradient_norms (Mapping[str, float]): Post-clipping per-group norms.
        peak_memory_bytes (int): Peak device allocation.
        step_seconds (float): Optimizer-step wall time.
    """

    loss: float
    finite: bool
    head_losses: Mapping[HeadName, float]
    gradient_norms: Mapping[str, float]
    peak_memory_bytes: int
    step_seconds: float

    def __post_init__(self) -> None:
        """Require every frozen per-step diagnostic.

        Returns:
            None.

        Raises:
            ValueError: Required heads or numerical diagnostics are malformed.
        """
        if set(self.head_losses) != {"spatial", "temporal", "joint"}:
            raise ValueError("step trace requires all three head losses")
        if set(self.gradient_norms) != set(OPTIMIZER_GROUP_NAMES):
            raise ValueError("step trace requires all optimizer groups")
        if self.peak_memory_bytes < 0 or self.step_seconds <= 0.0:
            raise ValueError("memory and step-time diagnostics are invalid")
        numerical: tuple[float, ...] = (
            self.loss,
            *self.head_losses.values(),
            *self.gradient_norms.values(),
            self.step_seconds,
        )
        if self.finite and any(not math.isfinite(value) for value in numerical):
            raise ValueError("finite trace contains a non-finite diagnostic")


def calibration_grid() -> tuple[CalibrationArm, ...]:
    """Return all six arms in deterministic architecture-major order.

    Returns:
        tuple[CalibrationArm, ...]: Frozen grid.
    """
    return tuple(
        CalibrationArm(architecture, multiplier)
        for architecture in ARCHITECTURES
        for multiplier in CALIBRATION_MULTIPLIERS
    )


def arm_is_stable(traces: tuple[StepTrace, ...]) -> bool:
    """Apply every frozen hard calibration stability rule.

    Args:
        traces (tuple[StepTrace, ...]): Exactly 16 optimizer-step traces.
    Returns:
        bool: Whether the arm passes every hard rule.
    """
    if len(traces) != CALIBRATION_STEPS:
        return False
    if any(not trace.finite for trace in traces):
        return False
    reached_by_step_eight: frozenset[str] = frozenset(
        group
        for trace in traces[:8]
        for group, norm in trace.gradient_norms.items()
        if norm > 0.0
    )
    if not OPTIMIZER_GROUP_NAMES <= reached_by_step_eight:
        return False
    post_warmup: tuple[StepTrace, ...] = traces[CALIBRATION_WARMUP_STEPS:]
    baseline: float = sum(trace.loss for trace in post_warmup[:8]) / 8.0
    if baseline <= 0.0:
        return False
    for start in range(1, len(post_warmup) - 7):
        moving_average: float = (
            sum(trace.loss for trace in post_warmup[start : start + 8]) / 8.0
        )
        if moving_average > 2.0 * baseline:
            return False
    return True


def select_common_multiplier(
    stability: Mapping[tuple[Architecture, float], bool],
) -> float:
    """Select the highest multiplier stable for both architectures.

    Args:
        stability (Mapping[tuple[Architecture, float], bool]): Six-arm outcomes.

    Returns:
        float: Highest common passing multiplier.

    Raises:
        ValueError: Results are incomplete or no multiplier passes both arms.
    """
    expected: set[tuple[Architecture, float]] = {
        (architecture, multiplier)
        for architecture in ARCHITECTURES
        for multiplier in CALIBRATION_MULTIPLIERS
    }
    if set(stability) != expected:
        raise ValueError("calibration results must contain exactly all six arms")
    for multiplier in reversed(CALIBRATION_MULTIPLIERS):
        if all(stability[(architecture, multiplier)] for architecture in ARCHITECTURES):
            return multiplier
    raise ValueError("no common stable learning-rate multiplier")
