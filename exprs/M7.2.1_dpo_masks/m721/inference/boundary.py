# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Calibrate shifted Bernoulli proposals around an exact tested top-k mask.

For a stable top-k anchor, ``q_i = sigmoid((z_i - T) / temperature)`` flips
each anchor decision with probability ``sigmoid(-abs(z_i - T) / temperature)``.
The mean is the expected normalized Hamming distance, including a half-flip
probability for every score tied at the cutoff. This module changes proposal
probabilities only; callers continue to compute DPO reference log-probabilities
from the original FP32 logits. Shapes use ``(L, gh, gw)`` for the fine grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Literal

import torch
from stove.topk import stable_frame_global_topk

# Absolute tolerance on the expected fraction of changed anchor decisions.
CALIBRATION_ABSOLUTE_TOLERANCE: Final[float] = 1e-8
# Log-space bisection covers the complete finite FP32 score dynamic range.
_MAX_CALIBRATION_ITERATIONS: Final[int] = 96

CalibrationStatus = Literal["attained", "unattainable_tie_floor"]


@dataclass(frozen=True)
class BoundaryCalibration:
    """One target's calibrated proposal or explicit unattainable tie floor.

    Attributes:
        target_flip_rate (float): Requested normalized Hamming distance.
        cutoff (float): FP64 midpoint of the kept/dropped boundary scores.
        temperature (float | None): Positive scale when the target is attained.
        expected_flip_rate (float | None): Achieved expectation when attained.
        tie_floor (float): Half the fraction of scores exactly at the cutoff.
        status (CalibrationStatus): Attained or blocked by the immutable ties.
    """

    target_flip_rate: float
    cutoff: float
    temperature: float | None
    expected_flip_rate: float | None
    tie_floor: float
    status: CalibrationStatus

    def __post_init__(self) -> None:
        """Reject inconsistent metadata before a proposal can be sampled.

        Returns:
            None.

        Raises:
            ValueError: A scalar is invalid or does not match the status.
        """
        if (
            not math.isfinite(self.target_flip_rate)
            or not 0 < self.target_flip_rate < 0.5
            or not math.isfinite(self.cutoff)
            or not math.isfinite(self.tie_floor)
            or not 0 <= self.tie_floor <= 0.5
        ):
            raise ValueError("invalid boundary calibration scalar")
        if self.status == "unattainable_tie_floor":
            if (
                self.tie_floor < self.target_flip_rate
                or self.temperature is not None
                or self.expected_flip_rate is not None
            ):
                raise ValueError("unattainable calibration must preserve its tie floor")
        elif self.status == "attained":
            if (
                self.temperature is None
                or not math.isfinite(self.temperature)
                or self.temperature <= 0
                or self.expected_flip_rate is None
                or not math.isfinite(self.expected_flip_rate)
                or abs(self.expected_flip_rate - self.target_flip_rate)
                > CALIBRATION_ABSOLUTE_TOLERANCE
                or self.tie_floor >= self.target_flip_rate
            ):
                raise ValueError("attained calibration must meet its requested target")
        else:
            raise ValueError(f"unknown boundary calibration status: {self.status}")


def _validate_scores(reference_logits_fp32: torch.Tensor) -> None:
    """Require original finite CPU-FP32 logits without copying or transforming.

    Args:
        reference_logits_fp32 (torch.Tensor): Raw fine-grid ``(L, gh, gw)`` logits.

    Returns:
        None.

    Raises:
        TypeError: The input is not a CPU-FP32 tensor.
        ValueError: The grid is empty, has the wrong rank, or contains nonfinite values.
    """
    if (
        not isinstance(reference_logits_fp32, torch.Tensor)
        or reference_logits_fp32.device.type != "cpu"
        or reference_logits_fp32.dtype != torch.float32
    ):
        raise TypeError("reference logits must be the original CPU-FP32 tensor")
    if (
        reference_logits_fp32.ndim != 3
        or reference_logits_fp32.numel() == 0
        or not bool(torch.isfinite(reference_logits_fp32).all().item())
    ):
        raise ValueError("reference logits must be a finite nonempty (L, gh, gw) grid")


def _expected_flip_rate(distances: torch.Tensor, temperature: float) -> float:
    """Evaluate expected normalized anchor Hamming distance in FP64.

    Args:
        distances (torch.Tensor): FP64 absolute boundary distances ``(L, gh, gw)``.
        temperature (float): Positive proposal scale.

    Returns:
        float: Mean per-decision flip probability.
    """
    return float(torch.sigmoid(-distances / temperature).mean().item())


def calibrate_boundary(
    reference_logits_fp32: torch.Tensor,
    anchor_mask: torch.Tensor,
    *,
    target_flip_rate: float,
) -> BoundaryCalibration:
    """Fit a proposal scale to an exact tested stable top-k anchor.

    The caller selects the lowest tested Qwen-correct top-k mask. Equal boundary
    scores keep their shared value as the cutoff; a target at or below their
    unavoidable half-flip floor is reported as unattainable, never increased.

    Args:
        reference_logits_fp32 (torch.Tensor): Original CPU-FP32 ``(L, gh, gw)`` logits.
        anchor_mask (torch.Tensor): Exact CPU-Boolean stable global top-k mask.
        target_flip_rate (float): Desired expected fraction of changed decisions.

    Returns:
        BoundaryCalibration: Finite calibrated scale or explicit tie-floor status.

    Raises:
        TypeError: The logits or mask do not have their required CPU dtypes.
        ValueError: A grid, target, or exact nontrivial stable top-k anchor is invalid.
        RuntimeError: FP64 calibration does not attain the declared tolerance.
    """
    _validate_scores(reference_logits_fp32)
    if (
        not isinstance(anchor_mask, torch.Tensor)
        or anchor_mask.dtype != torch.bool
        or anchor_mask.device.type != "cpu"
    ):
        raise TypeError("anchor mask must be a CPU-Boolean tensor")
    if anchor_mask.shape != reference_logits_fp32.shape:
        raise ValueError("anchor mask shape differs from the reference logits")
    if not math.isfinite(target_flip_rate) or not 0 < target_flip_rate < 0.5:
        raise ValueError(
            "target_flip_rate must be finite and strictly between 0 and 0.5"
        )
    kept: int = int(anchor_mask.sum().item())
    if not 0 < kept < anchor_mask.numel():
        raise ValueError("anchor must keep and drop at least one fine decision")
    expected_anchor: torch.Tensor = stable_frame_global_topk(  # (L, gh, gw) bool
        reference_logits_fp32, k=kept
    )
    if not torch.equal(expected_anchor, anchor_mask):
        raise ValueError("anchor must be the exact stable global top-k mask")
    # Keep the raw FP32 tensor unchanged; FP64 protects midpoint/subtraction and
    # calibration when logits span very different magnitudes.
    scores: torch.Tensor = reference_logits_fp32.detach().to(
        torch.float64
    )  # (L, gh, gw)
    last_kept: float = float(scores[anchor_mask].min().item())
    first_dropped: float = float(scores[~anchor_mask].max().item())
    cutoff: float = (last_kept + first_dropped) / 2
    distances: torch.Tensor = (scores - cutoff).abs()  # (L, gh, gw) FP64
    tie_floor: float = 0.5 * float((distances == 0).to(torch.float64).mean().item())
    if tie_floor >= target_flip_rate:
        return BoundaryCalibration(
            target_flip_rate, cutoff, None, None, tie_floor, "unattainable_tie_floor"
        )
    nonzero_distances: torch.Tensor = distances[distances > 0]  # (N_nonzero,) FP64
    # At this lower bound every untied flip probability is at most sigmoid(-64).
    # Bisect logarithms rather than raw scales: finite FP32 gaps can span 83 orders.
    low: float = float(nonzero_distances.min().item()) / 64
    high: float = float(nonzero_distances.max().item())
    while _expected_flip_rate(distances, low) > target_flip_rate:
        low /= 2
    while _expected_flip_rate(distances, high) < target_flip_rate:
        high *= 2
    log_low: float = math.log(low)
    log_high: float = math.log(high)
    for _iteration in range(_MAX_CALIBRATION_ITERATIONS):
        log_temperature: float = (log_low + log_high) / 2
        temperature: float = math.exp(log_temperature)
        expected_flip_rate: float = _expected_flip_rate(distances, temperature)
        if abs(expected_flip_rate - target_flip_rate) <= CALIBRATION_ABSOLUTE_TOLERANCE:
            return BoundaryCalibration(
                target_flip_rate,
                cutoff,
                temperature,
                expected_flip_rate,
                tie_floor,
                "attained",
            )
        if expected_flip_rate < target_flip_rate:
            log_low = log_temperature
        else:
            log_high = log_temperature
    raise RuntimeError("boundary calibration did not attain its requested target")


def sample_boundary_mask(
    reference_logits_fp32: torch.Tensor,
    calibration: BoundaryCalibration,
    *,
    generator_seed: int,
) -> torch.Tensor:
    """Draw one independent shifted proposal without touching global RNG state.

    Callers reuse the existing context-bound seed derivation for indices 0..5
    at target .10 and indices 6..7 at .20. Sampling remains independent across
    these generators; the reference policy uses the original unshifted logits.

    Args:
        reference_logits_fp32 (torch.Tensor): Original CPU-FP32 ``(L, gh, gw)`` logits.
        calibration (BoundaryCalibration): Attained calibration for this score grid.
        generator_seed (int): Nonnegative signed-64-bit context-bound draw seed.

    Returns:
        torch.Tensor: Contiguous CPU-Boolean ``(L, gh, gw)`` proposal mask.

    Raises:
        TypeError: The original logits or integer seed have the wrong type.
        ValueError: Scores, seed, or calibration status are invalid.
    """
    _validate_scores(reference_logits_fp32)
    if type(generator_seed) is not int:
        raise TypeError("generator_seed must be a plain integer")
    if not 0 <= generator_seed < 1 << 63:
        raise ValueError("generator_seed must be a nonnegative signed-64-bit integer")
    if calibration.status != "attained" or calibration.temperature is None:
        raise ValueError("cannot sample an unattainable boundary calibration")
    scores: torch.Tensor = reference_logits_fp32.detach().to(
        torch.float64
    )  # (L, gh, gw)
    probabilities: torch.Tensor = torch.sigmoid(  # (L, gh, gw) FP64
        (scores - calibration.cutoff) / calibration.temperature
    )
    generator: torch.Generator = torch.Generator(device="cpu").manual_seed(
        generator_seed
    )
    uniforms: torch.Tensor = torch.rand(  # (L, gh, gw) FP64
        probabilities.shape, dtype=torch.float64, generator=generator
    )
    return (uniforms < probabilities).contiguous()


__all__: list[str] = [
    "BoundaryCalibration",
    "CALIBRATION_ABSOLUTE_TOLERANCE",
    "CalibrationStatus",
    "calibrate_boundary",
    "sample_boundary_mask",
]
