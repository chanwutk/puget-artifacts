# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Exact sample-normalized three-head M6.3.4 objective."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F

from .schema import HEAD_NAMES, HeadName


@dataclass(frozen=True)
class ClassMass:
    """Sample-normalized positive and negative mass for one head.

    Attributes:
        positive (float): Sum of per-sample positive fractions.
        negative (float): Sum of per-sample negative fractions.
    """

    positive: float
    negative: float

    def __post_init__(self) -> None:
        """Reject absent or non-finite class mass before plan publication.

        Returns:
            None.

        Raises:
            ValueError: Either mass is non-finite or non-positive.
        """
        if (
            not math.isfinite(self.positive)
            or not math.isfinite(self.negative)
            or self.positive <= 0.0
            or self.negative <= 0.0
        ):
            raise ValueError("positive and negative class masses must both be positive")

    @property
    def pos_weight(self) -> float:
        """Return the exact negative-to-positive mass ratio.

        Returns:
            float: BCE positive weight.

        Raises:
            ValueError: Either mass is non-positive.
        """
        return self.negative / self.positive


def recompute_class_mass(target: torch.Tensor, valid: torch.Tensor) -> ClassMass:
    """Recompute sample-normalized class masses from a complete view.

    Args:
        target (torch.Tensor): Binary targets shaped ``(B, ...)``.
        valid (torch.Tensor): Boolean validity mask with the same shape.

    Returns:
        ClassMass: Positive and negative sample-normalized masses.

    Raises:
        ValueError: Shapes, target values, or per-sample valid counts are invalid.
    """
    _validate_target_and_mask(target, valid)
    target_fp64: torch.Tensor = target.to(torch.float64)  # (B, ...)
    valid_fp64: torch.Tensor = valid.to(torch.float64)  # (B, ...)
    flat_target: torch.Tensor = target_fp64.flatten(start_dim=1)  # (B, C)
    flat_valid: torch.Tensor = valid_fp64.flatten(start_dim=1)  # (B, C)
    counts: torch.Tensor = flat_valid.sum(dim=1)  # (B,)
    positive: torch.Tensor = (flat_target * flat_valid).sum(dim=1) / counts  # (B,)
    negative: torch.Tensor = ((1.0 - flat_target) * flat_valid).sum(dim=1) / counts
    return ClassMass(
        positive=float(positive.sum().item()),
        negative=float(negative.sum().item()),
    )


def recompute_class_mass_rows(
    rows: Iterable[tuple[torch.Tensor, torch.Tensor]],
) -> ClassMass:
    """Recompute stable sample-normalized mass from variable-shape rows.

    This is the runtime authentication path for a complete selected label view.
    Keeping only one scalar fraction per row avoids padding variable geometries,
    while :func:`math.fsum` exactly matches M6.3.3's manifest producer.

    Args:
        rows (Iterable[tuple[torch.Tensor, torch.Tensor]]): Target/valid pairs,
            each lacking a batch dimension and allowed to vary in shape.

    Returns:
        ClassMass: Stable sum of per-row positive and negative fractions.

    Raises:
        ValueError: No rows are supplied or a target/mask pair is invalid.
    """
    fractions: list[float] = []
    for target, valid in rows:
        batched_target: torch.Tensor = target.unsqueeze(0)  # (1, ...)
        batched_valid: torch.Tensor = valid.unsqueeze(0)  # (1, ...)
        _validate_target_and_mask(batched_target, batched_valid)
        valid_count: int = int(valid.sum().item())
        positive_count: int = int(target[valid].sum().item())
        fractions.append(positive_count / valid_count)
    if not fractions:
        raise ValueError("class-mass recomputation requires at least one row")
    return ClassMass(
        positive=math.fsum(fractions),
        negative=math.fsum(1.0 - fraction for fraction in fractions),
    )


def require_matching_mass(
    recomputed: ClassMass, declared: ClassMass, *, atol: float = 1e-9
) -> None:
    """Fail when a label manifest's mass differs from the complete view.

    Args:
        recomputed (ClassMass): Mass derived from exact training rows.
        declared (ClassMass): M6.3.3 manifest mass.
        atol (float): Absolute comparison tolerance.

    Returns:
        None.

    Raises:
        ValueError: Either component differs beyond tolerance.
    """
    if (
        abs(recomputed.positive - declared.positive) > atol
        or abs(recomputed.negative - declared.negative) > atol
    ):
        raise ValueError("recomputed class mass differs from M6.3.3 manifest")


def sample_normalized_weighted_bce(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    *,
    pos_weight: float,
) -> torch.Tensor:
    """Return one FP32 padding-masked weighted BCE value per real sample.

    Args:
        logits (torch.Tensor): Raw logits shaped ``(B, ...)``.
        target (torch.Tensor): Binary targets with the same shape.
        valid (torch.Tensor): Boolean padding mask with the same shape.
        pos_weight (float): Frozen per-head positive weight.

    Returns:
        torch.Tensor: Per-sample losses shaped ``(B,)`` in FP32.

    Requirements:
        ``logits``, ``target``, and ``valid`` share one shape with a batch plus
        at least one cell axis. ``valid`` is boolean, every valid target is
        binary, every sample has at least one valid cell, and ``pos_weight`` is
        positive.
    """
    logits_fp32: torch.Tensor = logits.float()  # (B, ...)
    target_fp32: torch.Tensor = target.float()  # (B, ...)
    element: torch.Tensor = F.binary_cross_entropy_with_logits(
        logits_fp32,
        target_fp32,
        pos_weight=torch.tensor(pos_weight, device=logits.device, dtype=torch.float32),
        reduction="none",
    )  # (B, ...)
    flat_valid: torch.Tensor = valid.flatten(start_dim=1)  # (B, C)
    flat_element: torch.Tensor = element.flatten(start_dim=1)  # (B, C)
    counts: torch.Tensor = flat_valid.sum(dim=1)  # (B,)
    return (flat_element * flat_valid.float()).sum(dim=1) / counts


def three_head_loss(
    logits: Mapping[HeadName, torch.Tensor],
    targets: Mapping[HeadName, torch.Tensor],
    valid_masks: Mapping[HeadName, torch.Tensor],
    pos_weights: Mapping[HeadName, float],
) -> tuple[torch.Tensor, dict[HeadName, torch.Tensor]]:
    """Compute sample-normalized head losses with exact equal weighting.

    Args:
        logits (Mapping[HeadName, torch.Tensor]): Final-output head logits.
        targets (Mapping[HeadName, torch.Tensor]): Binary head targets.
        valid_masks (Mapping[HeadName, torch.Tensor]): Per-head validity masks.
        pos_weights (Mapping[HeadName, float]): Frozen per-head positive weights.
    Returns:
        tuple[torch.Tensor, dict[HeadName, torch.Tensor]]: Equal total loss and
            separately logged head losses.

    Requirements:
        Every mapping contains all three names in ``HEAD_NAMES``. Each head
        satisfies :func:`sample_normalized_weighted_bce`. Hugging Face Trainer
        owns distributed sampling and DDP gradient averaging; as usual, its
        sampler may repeat a few tail rows to keep ranks even.
    """
    head_losses: dict[HeadName, torch.Tensor] = {}
    for head in HEAD_NAMES:
        sample_losses: torch.Tensor = sample_normalized_weighted_bce(
            logits[head], targets[head], valid_masks[head], pos_weight=pos_weights[head]
        )  # (B_local,)
        head_losses[head] = sample_losses.mean()
    total: torch.Tensor = torch.stack(tuple(head_losses.values())).sum() / 3.0
    return total, head_losses


def _validate_target_and_mask(target: torch.Tensor, valid: torch.Tensor) -> None:
    """Validate a binary target and its per-sample padding mask.

    Args:
        target (torch.Tensor): Candidate target shaped ``(B, ...)``.
        valid (torch.Tensor): Candidate boolean mask.

    Returns:
        None.

    Raises:
        ValueError: Shape, rank, dtype, values, or valid counts are invalid.
    """
    if target.shape != valid.shape or target.ndim < 2:
        raise ValueError("target/mask must share a shape with batch plus cells")
    if valid.dtype != torch.bool:
        raise ValueError("valid mask must be boolean")
    valid_values: torch.Tensor = target[valid]  # (V,)
    if torch.any((valid_values != 0) & (valid_values != 1)):
        raise ValueError("valid targets must be binary")
    counts: torch.Tensor = valid.flatten(start_dim=1).sum(dim=1)  # (B,)
    if torch.any(counts == 0):
        raise ValueError("every sample must contain at least one valid cell")
