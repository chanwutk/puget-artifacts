# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Sample-normalized weighted BCE and exact distributed loss scaling."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class LossMass:
    """Positive and negative sample-normalized training mass.

    Attributes:
        positive (float): Repeat-weighted positive fraction mass.
        negative (float): Repeat-weighted negative fraction mass.
    """

    positive: float
    negative: float

    @property
    def pos_weight(self) -> float:
        """Return ``negative / positive``.

        Returns:
            float: Exact positive-class BCE multiplier.

        Raises:
            ValueError: No positive mass exists.
        """
        if self.positive <= 0.0:
            raise ValueError("zero positive training mass is a dataset-contract error")
        return self.negative / self.positive


def compute_pos_weight(
    records: Iterable[tuple[torch.Tensor, torch.Tensor, int]],
) -> LossMass:
    """Accumulate the route-level sample-normalized class balance.

    Args:
        records (Iterable[tuple[torch.Tensor, torch.Tensor, int]]): Triples of
            row-major labels, valid-patch mask, and effective repeat count.

    Returns:
        LossMass: Positive/negative mass and derived ``pos_weight``.

    Raises:
        ValueError: Shapes, repeat counts, valid-patch counts, or labels fail
            the training contract.
    """
    positive: float = 0.0
    negative: float = 0.0
    seen: int = 0
    for labels, mask, repeat_count in records:
        if labels.shape != mask.shape:
            raise ValueError("labels and mask must have identical shape")
        if repeat_count <= 0:
            raise ValueError("repeat_count must be positive")
        valid_count: int = int(mask.to(dtype=torch.bool).sum().item())
        if valid_count <= 0:
            raise ValueError("every training sample must contain a valid patch")
        valid_labels: torch.Tensor = labels[mask.to(dtype=torch.bool)].to(
            torch.float64
        )  # (P_valid,)
        if bool(((valid_labels != 0.0) & (valid_labels != 1.0)).any().item()):
            raise ValueError("labels must be binary")
        positive_fraction: float = float(valid_labels.mean().item())
        positive += repeat_count * positive_fraction
        negative += repeat_count * (1.0 - positive_fraction)
        seen += 1
    if seen == 0:
        raise ValueError("cannot compute class balance from zero samples")
    mass: LossMass = LossMass(positive=positive, negative=negative)
    # Force early validation of the otherwise-lazy denominator error.
    _weight: float = mass.pos_weight
    return mass


def masked_bce_per_sample(
    logits: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    pos_weight: float | torch.Tensor,
) -> torch.Tensor:
    """Return one FP32 valid-patch mean BCE for every sample.

    Args:
        logits (torch.Tensor): Raw model scores of shape ``(B, P)``.
        labels (torch.Tensor): Binary labels of shape ``(B, P)``.
        attention_mask (torch.Tensor): True for real patches, shape ``(B, P)``.
        pos_weight (float | torch.Tensor): Fixed route-level positive weight.

    Returns:
        torch.Tensor: FP32 losses of shape ``(B,)``.

    Raises:
        ValueError: Inputs differ in shape, are not rank two, contain no valid
            patch for a sample, or contain non-binary valid labels.
    """
    if logits.ndim != 2:
        raise ValueError("logits, labels, and attention_mask must be rank two")
    if logits.shape != labels.shape or logits.shape != attention_mask.shape:
        raise ValueError("logits, labels, and attention_mask must share shape")
    mask: torch.Tensor = attention_mask.to(
        device=logits.device, dtype=torch.bool
    )  # (B, P)
    counts: torch.Tensor = mask.sum(dim=1)  # (B,)
    if bool((counts == 0).any().item()):
        raise ValueError("every sample must have at least one valid patch")
    labels_fp32: torch.Tensor = labels.to(
        device=logits.device, dtype=torch.float32
    )  # (B, P)
    valid_labels: torch.Tensor = labels_fp32[mask]  # (sum(P_valid),)
    if bool(((valid_labels != 0.0) & (valid_labels != 1.0)).any().item()):
        raise ValueError("valid labels must be binary")
    weight: torch.Tensor = torch.as_tensor(
        pos_weight, dtype=torch.float32, device=logits.device
    )
    element_losses: torch.Tensor = F.binary_cross_entropy_with_logits(
        logits.float(), labels_fp32, pos_weight=weight, reduction="none"
    )  # (B, P)
    masked_sums: torch.Tensor = (element_losses * mask).sum(dim=1)  # (B,)
    return masked_sums / counts.to(torch.float32)


def ddp_sample_mean_loss(
    local_sample_losses: torch.Tensor,
    *,
    global_real_count: int,
    world_size: int,
) -> torch.Tensor:
    """Scale a local loss sum so DDP averaging yields the global sample mean.

    DDP averages rank gradients.  Rank ``r`` must therefore backpropagate
    ``world_size * S_r / N`` for local loss sum ``S_r`` and global real-sample
    count ``N``.  Execution-padding samples are represented by omitting them
    from ``local_sample_losses``.

    Args:
        local_sample_losses (torch.Tensor): One scalar loss per real local
            sample, shape ``(n_r,)``.
        global_real_count (int): ``N`` across all ranks in this update window.
        world_size (int): DDP rank count.

    Returns:
        torch.Tensor: Scalar backward loss for this rank.

    Raises:
        ValueError: Counts or tensor rank are invalid.
    """
    if local_sample_losses.ndim != 1:
        raise ValueError("local_sample_losses must be rank one")
    if global_real_count <= 0 or world_size <= 0:
        raise ValueError("global_real_count and world_size must be positive")
    return local_sample_losses.sum() * (float(world_size) / global_real_count)
