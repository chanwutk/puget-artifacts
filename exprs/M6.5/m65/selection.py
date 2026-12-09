# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Precompute spatial/temporal masks and verify them in retained-token order."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from m6332.selection import KEEP_FRACTIONS
from stove.topk import budget_from_ratio

# V3 keeps temporal context by downweighting, not deleting, irrelevant cubes.
SCORE_WEIGHTED_POLICY: str = "temporal_score_half_v1"


@dataclass(frozen=True)
class Candidate:
    """One testable fine-tier mask and its pre-temporal spatial target.

    Attributes:
        branch (Literal["spatial", "temporal"]): Candidate supervision branch.
        keep_fraction (float): Requested spatial top-k fraction.
        spatial_mask (torch.Tensor): Boolean pre-temporal mask ``(C,H,W)``.
        mask (torch.Tensor): Boolean tested fine mask ``(C,H,W)``.
        fine_kept_tokens (int): Actual retained fine tokens, excluding coarse.
        keep_ratio (float): Actual retained fraction of all fine tokens.
        score_cutoff (float | None): V3 adjusted-score cutoff for spatial targets.
    """

    branch: Literal["spatial", "temporal"]
    keep_fraction: float
    spatial_mask: torch.Tensor  # (C,H,W)
    mask: torch.Tensor  # (C,H,W)
    fine_kept_tokens: int
    keep_ratio: float
    score_cutoff: float | None = None


@dataclass(frozen=True)
class Attempt:
    """One evaluated candidate, without inventing results for untested masks.

    Attributes:
        candidate (Candidate): Candidate passed to Qwen.
        answer (str): Winning restricted-choice label.
        correct (bool): Whether that label equals the gold label.
    """

    candidate: Candidate
    answer: str
    correct: bool


@dataclass(frozen=True)
class SweepResult:
    """Complete candidate inventory and the evaluated prefix through stopping.

    Attributes:
        candidates (tuple[Candidate, ...]): All candidates in evaluation order.
        attempts (tuple[Attempt, ...]): Only candidates actually evaluated.
        winner (Candidate | None): First correct candidate, else discard sample.
    """

    candidates: tuple[Candidate, ...]
    attempts: tuple[Attempt, ...]
    winner: Candidate | None


def make_candidates(
    logits: torch.Tensor,
    temporal_mask: torch.Tensor | None = None,
    *,
    score_weighted: bool = False,
) -> tuple[Candidate, ...]:
    """Build hard intersections or V3 equal-budget score-weighted candidates.

    Match M6.3.3.2's global stable ranking and exact integer budgets. The coarse
    tier stays fully retained and is outside the cost denominator. Zero-kept
    temporal intersections remain valid: Qwen still receives the coarse tier.
    Masks are not mutated after construction; callbacks must treat them as input.
    V3 instead ranks sigmoid scores with a 0.5 penalty outside the range and
    tests temporal then spatial at each k. It never hard-excludes a frame.

    Args:
        logits (torch.Tensor): Finite nonempty CPU logits ``(C,H,W)``.
        temporal_mask (torch.Tensor | None): CPU Boolean mask ``(C,)`` or
            ``(C,H,W)``; None produces only the seven spatial candidates.
        score_weighted (bool): V3 sigmoid-score weighting and temporal-first
            equal-budget order; defaults to the unchanged hard-intersection policy.

    Returns:
        tuple[Candidate, ...]: Seven spatial candidates, plus seven temporal
            candidates when localized; V2 orders by actual cost,
            V3 orders temporal then spatial at each increasing budget.

    Raises:
        ValueError: Scores or temporal-mask device, dtype, or shape are invalid.
    """
    if logits.device.type != "cpu" or logits.ndim != 3 or logits.numel() == 0:
        raise ValueError("selection requires nonempty CPU cube logits")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("selection scores must be finite")
    if temporal_mask is not None:
        if temporal_mask.device.type != "cpu" or temporal_mask.dtype != torch.bool:
            raise ValueError("temporal mask must be a CPU Boolean tensor")
        if temporal_mask.shape == logits.shape[:1]:
            temporal_mask = temporal_mask[:, None, None]  # (C,1,1)
        elif temporal_mask.shape != logits.shape:
            raise ValueError("temporal mask must match cube count or score shape")

    total: int = logits.numel()
    order: torch.Tensor = torch.argsort(  # (C*H*W,), row-major ties.
        logits.reshape(-1), descending=True, stable=True
    )
    cumulative: torch.Tensor = torch.zeros_like(logits, dtype=torch.bool)  # (C,H,W)
    scores: torch.Tensor = logits.sigmoid() if score_weighted else logits  # (C,H,W)
    adjusted: torch.Tensor = scores  # (C,H,W)
    temporal_order: torch.Tensor = order  # (C*H*W,)
    if score_weighted and temporal_mask is not None:
        adjusted = torch.where(temporal_mask, scores, 0.5 * scores)  # (C,H,W)
        temporal_order = torch.argsort(  # (C*H*W,), stable row-major ties.
            adjusted.reshape(-1), descending=True, stable=True
        )
    candidates: list[Candidate] = []
    for fraction in KEEP_FRACTIONS:
        kept: int = budget_from_ratio(total, fraction)
        cumulative.reshape(-1)[order[:kept]] = True
        spatial: torch.Tensor = cumulative.clone()  # (C,H,W)
        if score_weighted and temporal_mask is not None:
            joint: torch.Tensor = torch.zeros_like(logits, dtype=torch.bool)  # (C,H,W)
            joint.reshape(-1)[temporal_order[:kept]] = True
            cutoff: float = float(adjusted[joint].min())
            # Include the cutoff ties. S is intentionally NOT a same-k mask:
            # undoing the temporal penalty may retain more original patches.
            candidates.append(
                Candidate(
                    "temporal",
                    fraction,
                    scores >= cutoff,
                    joint,
                    kept,
                    kept / total,
                    cutoff,
                )
            )
        candidates.append(
            Candidate("spatial", fraction, spatial, spatial, kept, kept / total)
        )
        if temporal_mask is not None and not score_weighted:
            joint: torch.Tensor = spatial & temporal_mask  # (C,H,W)
            joint_kept: int = int(joint.sum())
            candidates.append(
                Candidate(
                    "temporal", fraction, spatial, joint, joint_kept, joint_kept / total
                )
            )
    # Stable sort retains ascending k within equal-cost candidates of one branch.
    if not score_weighted:
        candidates.sort(
            key=lambda candidate: (
                candidate.fine_kept_tokens,
                candidate.branch != "temporal",
            )
        )
    return tuple(candidates)


def select_mask(
    logits: torch.Tensor,
    evaluate: Callable[[torch.Tensor], str],
    gold_label: str,
    temporal_mask: torch.Tensor | None = None,
    *,
    score_weighted: bool = False,
) -> SweepResult:
    """Evaluate the policy-ordered masks until the first correct answer.

    Args:
        logits (torch.Tensor): Finite CPU logits ``(C,H,W)``.
        evaluate (Callable[[torch.Tensor], str]): Qwen callback accepting a
            read-only Boolean fine mask ``(C,H,W)`` and returning a choice label.
        gold_label (str): Correct restricted-choice label.
        temporal_mask (torch.Tensor | None): Optional Boolean ``(C,)`` or
            ``(C,H,W)`` temporal mask.
        score_weighted (bool): Use V3's equal-budget weighted-score candidates.

    Returns:
        SweepResult: All candidates, evaluated attempts, and optional winner.

    Raises:
        ValueError: Scores, temporal mask, or gold label are malformed.
        RuntimeError: A verifier failure propagates; it is not a wrong answer.
    """
    if not gold_label:
        raise ValueError("selection requires a gold label")
    candidates: tuple[Candidate, ...] = make_candidates(
        logits, temporal_mask, score_weighted=score_weighted
    )
    attempts: list[Attempt] = []
    for candidate in candidates:
        answer: str = evaluate(candidate.mask)
        correct: bool = answer == gold_label
        attempts.append(Attempt(candidate, answer, correct))
        if correct:
            return SweepResult(candidates, tuple(attempts), candidate)
    return SweepResult(candidates, tuple(attempts), None)
