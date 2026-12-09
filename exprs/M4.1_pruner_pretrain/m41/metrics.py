# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Mask-aware patch-ranking metrics for M4.1 validation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .config import KEEP_RATIOS


@dataclass(frozen=True, slots=True)
class BudgetMetrics:
    """One sample's metrics at a fixed valid-patch keep ratio.

    Attributes:
        requested_ratio (float): Requested fraction of valid patches.
        kept (int): Integer top-K count after ceiling/clamping.
        valid_count (int): Number of real patches.
        realized_ratio (float): ``kept / valid_count``.
        precision (float): Positive fraction among retained patches.
        positive_recall (float | None): Recalled positive fraction, undefined
            for all-negative samples.
    """

    requested_ratio: float
    kept: int
    valid_count: int
    realized_ratio: float
    precision: float
    positive_recall: float | None


@dataclass(frozen=True, slots=True)
class SampleMetrics:
    """All diagnostic metrics for one emitted view.

    Attributes:
        average_precision (float | None): Threshold-grouped AP, undefined only
            for all-negative samples (all-positive AP is one).
        positive_count (int): Number of positive valid patches.
        negative_count (int): Number of negative valid patches.
        mean_probability (float): Mean sigmoid score over valid patches.
        budgets (tuple[BudgetMetrics, ...]): Fixed-budget diagnostics.
    """

    average_precision: float | None
    positive_count: int
    negative_count: int
    mean_probability: float
    budgets: tuple[BudgetMetrics, ...]


def binary_average_precision(
    scores: torch.Tensor, labels: torch.Tensor
) -> float | None:
    """Compute tie-invariant binary average precision for one sample.

    Score ties are consumed as one threshold group, matching the precision-
    recall threshold definition rather than assigning an arbitrary row order.

    Args:
        scores (torch.Tensor): Flat finite scores.
        labels (torch.Tensor): Flat binary labels with the same length.

    Returns:
        float | None: AP, or ``None`` when no positive label exists.

    Raises:
        ValueError: Shapes, dimensionality, finiteness, or labels are invalid.
    """
    if scores.ndim != 1 or labels.ndim != 1 or scores.shape != labels.shape:
        raise ValueError("scores and labels must be equal-length rank-one tensors")
    if scores.numel() == 0:
        raise ValueError("scores must be non-empty")
    if not bool(torch.isfinite(scores).all().item()):
        raise ValueError("scores must be finite")
    labels_bool: torch.Tensor = labels.to(dtype=torch.bool)  # (P_valid,)
    if bool((labels.to(torch.int64) != labels_bool.to(torch.int64)).any().item()):
        raise ValueError("labels must be binary")
    positives: int = int(labels_bool.sum().item())
    negatives: int = labels_bool.numel() - positives
    if positives == 0:
        return None
    if negatives == 0:
        return 1.0

    order: torch.Tensor = torch.argsort(
        scores, descending=True, stable=True
    )  # (P_valid,)
    sorted_scores: torch.Tensor = scores[order]  # (P_valid,)
    sorted_labels: torch.Tensor = labels_bool[order].to(torch.float64)  # (P_valid,)
    cumulative_tp: torch.Tensor = sorted_labels.cumsum(dim=0)  # (P_valid,)
    group_end: torch.Tensor = torch.ones_like(
        sorted_scores, dtype=torch.bool
    )  # (P_valid,)
    group_end[:-1] = sorted_scores[:-1] != sorted_scores[1:]
    end_indices: torch.Tensor = torch.nonzero(
        group_end, as_tuple=False
    ).flatten()  # (G,)
    tp_at_end: torch.Tensor = cumulative_tp[end_indices]  # (G,)
    previous_tp: torch.Tensor = torch.cat(
        [torch.zeros(1, dtype=torch.float64, device=scores.device), tp_at_end[:-1]]
    )  # (G,)
    new_tp: torch.Tensor = tp_at_end - previous_tp  # (G,)
    ranks: torch.Tensor = end_indices.to(torch.float64) + 1.0  # (G,)
    precision: torch.Tensor = tp_at_end / ranks  # (G,)
    ap: torch.Tensor = (new_tp / positives * precision).sum()
    # AP is mathematically bounded, but summing values such as thirteen copies
    # of ``1 / 13`` in float64 can finish one ULP above one.  Keep the persisted
    # validation contract exact instead of leaking reduction roundoff into
    # downstream unit-interval checks.
    ap_value: float = float(ap.item())
    return min(1.0, max(0.0, ap_value))


def fixed_budget_metrics(
    scores: torch.Tensor,
    labels: torch.Tensor,
    ratio: float,
) -> BudgetMetrics:
    """Compute deterministic row-major-tied top-K metrics.

    Args:
        scores (torch.Tensor): Flat valid-patch logits.
        labels (torch.Tensor): Flat valid-patch binary labels.
        ratio (float): Requested keep fraction in ``(0, 1]``.

    Returns:
        BudgetMetrics: Precision, recall, and realized budget.

    Raises:
        ValueError: Inputs or ratio are invalid.
    """
    if scores.ndim != 1 or labels.ndim != 1 or scores.shape != labels.shape:
        raise ValueError("scores and labels must be equal-length rank-one tensors")
    valid_count: int = scores.numel()
    if valid_count <= 0:
        raise ValueError("budget metrics require at least one valid patch")
    if not 0.0 < ratio <= 1.0:
        raise ValueError("ratio must be in (0, 1]")
    labels_bool: torch.Tensor = labels.to(dtype=torch.bool)  # (P_valid,)
    if bool((labels.to(torch.int64) != labels_bool.to(torch.int64)).any().item()):
        raise ValueError("labels must be binary")
    kept: int = min(valid_count, max(1, math.ceil(ratio * valid_count)))
    # stable=True makes the original row-major position the tie-break.
    selected: torch.Tensor = torch.argsort(scores, descending=True, stable=True)[
        :kept
    ]  # (K,)
    true_kept: int = int(labels_bool[selected].sum().item())
    positive_count: int = int(labels_bool.sum().item())
    recall: float | None = true_kept / positive_count if positive_count > 0 else None
    return BudgetMetrics(
        requested_ratio=ratio,
        kept=kept,
        valid_count=valid_count,
        realized_ratio=kept / valid_count,
        precision=true_kept / kept,
        positive_recall=recall,
    )


def evaluate_sample(
    logits: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    keep_ratios: tuple[float, ...] = KEEP_RATIOS,
) -> SampleMetrics:
    """Evaluate one sample while completely excluding padded positions.

    Args:
        logits (torch.Tensor): Flat raw scores.
        labels (torch.Tensor): Flat binary labels.
        attention_mask (torch.Tensor): Flat real-patch mask.
        keep_ratios (tuple[float, ...]): Ratios to evaluate.

    Returns:
        SampleMetrics: AP, calibration, and budget metrics.

    Raises:
        ValueError: Inputs differ in shape or contain no real patches.
    """
    if (
        logits.ndim != 1
        or logits.shape != labels.shape
        or logits.shape != attention_mask.shape
    ):
        raise ValueError(
            "logits, labels, and mask must be equal-length rank-one tensors"
        )
    mask: torch.Tensor = attention_mask.to(dtype=torch.bool)  # (P,)
    scores: torch.Tensor = logits[mask].float()  # (P_valid,)
    valid_labels: torch.Tensor = labels[mask].to(torch.int64)  # (P_valid,)
    if scores.numel() == 0:
        raise ValueError("sample contains no real patches")
    positive_count: int = int(valid_labels.sum().item())
    negative_count: int = valid_labels.numel() - positive_count
    ap: float | None = binary_average_precision(scores, valid_labels)
    budgets: tuple[BudgetMetrics, ...] = tuple(
        fixed_budget_metrics(scores, valid_labels, ratio) for ratio in keep_ratios
    )
    return SampleMetrics(
        average_precision=ap,
        positive_count=positive_count,
        negative_count=negative_count,
        mean_probability=float(torch.sigmoid(scores).mean().item()),
        budgets=budgets,
    )
