# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Ascending global top-k selection with first-correct early stopping."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from stove.topk import budget_from_ratio

# Frozen fine-tier budgets; the fully retained coarse tier is outside this sweep.
KEEP_FRACTIONS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0)


@dataclass(frozen=True)
class Attempt:
    """One restricted-choice Qwen evaluation.

    Attributes:
        keep_fraction (float): Requested fine-tier retained fraction.
        answer (str): Winning restricted-choice label.
        correct (bool): Whether answer matches the gold label.
        fine_kept_tokens (int): Exact globally retained fine-token count.
    """

    keep_fraction: float
    answer: str
    correct: bool
    fine_kept_tokens: int


@dataclass(frozen=True)
class SweepResult:
    """First successful mask, or explicit exhaustion of the complete sweep.

    Attributes:
        selected_fraction (float | None): First successful fraction, else None.
        mask (torch.Tensor | None): Boolean ``(L,gh,gw)`` fine mask, else None.
        attempts (tuple[Attempt, ...]): Ordered evaluated budgets through stopping.
    """

    selected_fraction: float | None
    mask: torch.Tensor | None
    attempts: tuple[Attempt, ...]


def select_mask(
    logits: torch.Tensor, evaluate: Callable[[torch.Tensor], str], gold_label: str
) -> SweepResult:
    """Sort cached scores once and stop at the first correct restricted answer.

    Args:
        logits (torch.Tensor): Finite CPU score tensor ``(L,gh,gw)``.
        evaluate (Callable[[torch.Tensor], str]): Qwen callback accepting a
            boolean fine mask and returning its winning choice label.
        gold_label (str): Correct choice label.

    Returns:
        SweepResult: Selected mask or explicit no-success outcome.

    Raises:
        ValueError: Input scores or the gold label are malformed.
    """
    if logits.ndim != 3 or logits.numel() == 0 or not gold_label:
        raise ValueError("selection requires nonempty cube logits and gold label")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("selection scores must be finite")
    order: torch.Tensor = torch.argsort(  # (L*gh*gw,), row-major ties.
        logits.reshape(-1), descending=True, stable=True
    )
    mask: torch.Tensor = torch.zeros_like(logits, dtype=torch.bool)  # (L,gh,gw)
    attempts: list[Attempt] = []
    for fraction in KEEP_FRACTIONS:
        kept: int = budget_from_ratio(logits.numel(), fraction)
        mask.reshape(-1)[order[:kept]] = True
        answer: str = evaluate(mask)
        correct: bool = answer == gold_label
        attempts.append(Attempt(fraction, answer, correct, kept))
        if correct:
            return SweepResult(fraction, mask.clone(), tuple(attempts))
    return SweepResult(None, None, tuple(attempts))
