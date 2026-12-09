# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Correctness-first v3 preference selection over cached M7.2.1 candidates."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from .selector import CandidateView

V3_PAIR_SCHEMA_VERSION: Final[str] = "m7.2.2-correctness-cost-pair-v3"
PAIR_MODE_CATEGORY_TARGET: Final[int] = 16
PAIR_MODE_TOTAL_CAP: Final[int] = 32
ANCHOR_RESERVE: Final[int] = 4

PairCategory = Literal["correct_over_incorrect", "lower_cost_correct"]


@dataclass(frozen=True)
class V3PairEdge:
    """One exhaustive v3 edge with its optional pair-mode rank.

    Attributes:
        context_id (str): Video-question context.
        pair_id (str): Stable directional edge identity.
        pair_rank (int): Rank in the exhaustive context-group pool.
        pair_mode_rank (int | None): Rank in the capped pair-mode view.
        chosen_evaluation_id (str): Preferred cached mask evaluation.
        rejected_evaluation_id (str): Dispreferred cached mask evaluation.
        pair_category (PairCategory): Correctness or cost teaching objective.
        pareto_dominant (bool): Whether the winner dominates all relevant axes.
        anchor_pair (bool): Whether the cheapest-correct mask is an endpoint.
    """

    context_id: str
    pair_id: str
    pair_rank: int
    pair_mode_rank: int | None
    chosen_evaluation_id: str
    rejected_evaluation_id: str
    pair_category: PairCategory
    pareto_dominant: bool
    anchor_pair: bool


@dataclass(frozen=True)
class _Proposal:
    """Internal ranked v3 comparison.

    Attributes:
        chosen (CandidateView): Directional winner.
        rejected (CandidateView): Directional loser.
        category (PairCategory): Training objective represented by the edge.
        pareto (bool): Whether the winner is Pareto dominant.
        anchor (bool): Whether the winner is the cheapest-correct anchor.
        cost_gap (float): Absolute dense-normalized token-cost difference.
        gold_gap (float): Winner minus loser restricted gold probability.
    """

    chosen: CandidateView
    rejected: CandidateView
    category: PairCategory
    pareto: bool
    anchor: bool
    cost_gap: float
    gold_gap: float

    def rank_key(self) -> tuple[object, ...]:
        """Return the general deterministic category rank.

        Returns:
            tuple[object, ...]: Ascending lexicographic key.
        """
        return (
            -int(self.pareto),
            -self.cost_gap,
            -self.gold_gap,
            self.chosen.candidate_id,
            self.rejected.candidate_id,
        )


def _gold_probability(candidate: CandidateView) -> float:
    """Return the restricted-choice gold probability.

    Args:
        candidate (CandidateView): Evaluated mask candidate.

    Returns:
        float: Gold probability in ``(0, 1]``.
    """
    return math.exp(candidate.gold_log_probability)


def _pair_id(proposal: _Proposal) -> str:
    """Build a stable directional v3 pair identifier.

    Args:
        proposal (_Proposal): Ranked comparison.

    Returns:
        str: Lowercase SHA-256.
    """
    payload: dict[str, object] = {
        "schema_version": V3_PAIR_SCHEMA_VERSION,
        "context_id": proposal.chosen.context_id,
        "pair_category": proposal.category,
        "chosen_evaluation_id": proposal.chosen.candidate_id,
        "rejected_evaluation_id": proposal.rejected.candidate_id,
    }
    encoded: str = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _validate_context(candidates: Sequence[CandidateView]) -> CandidateView:
    """Validate one candidate group and return its dense anchor.

    Args:
        candidates (Sequence[CandidateView]): One context's physical candidates.

    Returns:
        CandidateView: Unique no-prune candidate.

    Raises:
        ValueError: If identities repeat or context invariants differ.
    """
    if not candidates:
        raise ValueError("a context must contain candidates")
    first: CandidateView = candidates[0]
    ids: set[str] = set()
    dense: list[CandidateView] = []
    for candidate in candidates:
        if candidate.candidate_id in ids:
            raise ValueError("candidate IDs must be unique")
        ids.add(candidate.candidate_id)
        if (
            candidate.context_id != first.context_id
            or candidate.video_id != first.video_id
        ):
            raise ValueError("candidate context identity differs")
        if not math.isclose(
            candidate.dense_cost, first.dense_cost, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError("candidate dense cost differs")
        if candidate.is_dense_anchor:
            dense.append(candidate)
    if len(dense) != 1:
        raise ValueError("each context must contain one no-prune candidate")
    return dense[0]


def _proposal(
    chosen: CandidateView,
    rejected: CandidateView,
    category: PairCategory,
    anchor: CandidateView,
) -> _Proposal:
    """Annotate one directional candidate comparison.

    Args:
        chosen (CandidateView): Preferred endpoint.
        rejected (CandidateView): Dispreferred endpoint.
        category (PairCategory): Teaching category.
        anchor (CandidateView): Cheapest correct candidate.

    Returns:
        _Proposal: Ranked comparison diagnostics.
    """
    chosen_gold: float = _gold_probability(chosen)
    rejected_gold: float = _gold_probability(rejected)
    cost_gap: float = abs(chosen.cost - rejected.cost) / chosen.dense_cost
    pareto: bool = chosen.cost <= rejected.cost and chosen_gold >= rejected_gold
    return _Proposal(
        chosen=chosen,
        rejected=rejected,
        category=category,
        pareto=pareto,
        anchor=chosen.candidate_id == anchor.candidate_id,
        cost_gap=cost_gap,
        gold_gap=chosen_gold - rejected_gold,
    )


def _anchor_extremes(proposals: Sequence[_Proposal]) -> tuple[_Proposal, ...]:
    """Select up to two nearest and two farthest all-correct anchor edges.

    Args:
        proposals (Sequence[_Proposal]): Anchor comparisons.

    Returns:
        tuple[_Proposal, ...]: Deduplicated near/far reserve in stable order.
    """
    ordered: list[_Proposal] = sorted(
        proposals,
        key=lambda item: (
            item.cost_gap,
            -int(item.pareto),
            -item.gold_gap,
            item.rejected.candidate_id,
        ),
    )
    requested: list[_Proposal] = ordered[:2] + list(reversed(ordered[-2:]))
    selected: list[_Proposal] = []
    seen: set[tuple[str, str]] = set()
    for proposal in requested:
        key: tuple[str, str] = (
            proposal.chosen.candidate_id,
            proposal.rejected.candidate_id,
        )
        if key not in seen:
            selected.append(proposal)
            seen.add(key)
    return tuple(selected)


def _select_category(
    proposals: Sequence[_Proposal], anchor_reserve: Sequence[_Proposal]
) -> list[_Proposal]:
    """Fill four soft anchor slots and twelve general category slots.

    Args:
        proposals (Sequence[_Proposal]): Complete category pool.
        anchor_reserve (Sequence[_Proposal]): Preferred anchor coverage.

    Returns:
        list[_Proposal]: Up to sixteen selected proposals.
    """
    ranked: list[_Proposal] = sorted(proposals, key=lambda item: item.rank_key())
    selected: list[_Proposal] = list(anchor_reserve[:ANCHOR_RESERVE])
    selected_ids: set[str] = {_pair_id(item) for item in selected}
    non_anchor: list[_Proposal] = [item for item in ranked if not item.anchor]
    for proposal in non_anchor:
        if len(selected) >= PAIR_MODE_CATEGORY_TARGET:
            break
        selected.append(proposal)
        selected_ids.add(_pair_id(proposal))
    for proposal in ranked:
        if len(selected) >= PAIR_MODE_CATEGORY_TARGET:
            break
        if _pair_id(proposal) not in selected_ids:
            selected.append(proposal)
            selected_ids.add(_pair_id(proposal))
    return selected


def _context_edges(candidates: Sequence[CandidateView]) -> tuple[V3PairEdge, ...]:
    """Select exhaustive and capped v3 views for one context.

    Args:
        candidates (Sequence[CandidateView]): One validated context.

    Returns:
        tuple[V3PairEdge, ...]: Exhaustive edges carrying pair-mode ranks.
    """
    dense: CandidateView = _validate_context(candidates)
    if not dense.correct:
        return ()
    correct: list[CandidateView] = sorted(
        (item for item in candidates if item.correct),
        key=lambda item: item.candidate_id,
    )
    incorrect: list[CandidateView] = sorted(
        (item for item in candidates if not item.correct),
        key=lambda item: item.candidate_id,
    )
    anchor: CandidateView = min(
        correct,
        key=lambda item: (
            item.cost,
            -_gold_probability(item),
            item.candidate_id,
        ),
    )
    mixed: list[_Proposal] = [
        _proposal(winner, loser, "correct_over_incorrect", anchor)
        for winner in correct
        for loser in incorrect
    ]
    all_correct: list[_Proposal] = []
    for left_index, left in enumerate(correct):
        for right in correct[left_index + 1 :]:
            if left.cost == right.cost:
                continue
            winner: CandidateView = left if left.cost < right.cost else right
            loser: CandidateView = right if winner is left else left
            all_correct.append(_proposal(winner, loser, "lower_cost_correct", anchor))
    mixed.sort(key=lambda item: item.rank_key())
    all_correct.sort(key=lambda item: item.rank_key())
    mixed_anchor: list[_Proposal] = sorted(
        (item for item in mixed if item.anchor), key=lambda item: item.rank_key()
    )
    selected_mixed: list[_Proposal] = _select_category(mixed, mixed_anchor)
    correct_anchor: list[_Proposal] = [item for item in all_correct if item.anchor]
    selected_correct: list[_Proposal] = _select_category(
        all_correct, _anchor_extremes(correct_anchor)
    )
    selected: list[_Proposal] = selected_mixed + selected_correct
    selected_ids: set[str] = {_pair_id(item) for item in selected}
    remaining_capacity: int = PAIR_MODE_TOTAL_CAP - len(selected)
    if remaining_capacity > 0:
        source: list[_Proposal]
        if len(mixed) < PAIR_MODE_CATEGORY_TARGET:
            source = all_correct
        elif len(all_correct) < PAIR_MODE_CATEGORY_TARGET:
            source = mixed
        else:
            source = []
        spill_order: list[_Proposal] = [item for item in source if not item.anchor] + [
            item for item in source if item.anchor
        ]
        for proposal in spill_order:
            pair_id: str = _pair_id(proposal)
            if pair_id in selected_ids:
                continue
            selected.append(proposal)
            selected_ids.add(pair_id)
            if len(selected) == PAIR_MODE_TOTAL_CAP:
                break
    pair_mode_ranks: dict[str, int] = {
        _pair_id(item): rank for rank, item in enumerate(selected)
    }
    exhaustive: list[_Proposal] = mixed + all_correct
    return tuple(
        V3PairEdge(
            context_id=proposal.chosen.context_id,
            pair_id=_pair_id(proposal),
            pair_rank=rank,
            pair_mode_rank=pair_mode_ranks.get(_pair_id(proposal)),
            chosen_evaluation_id=proposal.chosen.candidate_id,
            rejected_evaluation_id=proposal.rejected.candidate_id,
            pair_category=proposal.category,
            pareto_dominant=proposal.pareto,
            anchor_pair=proposal.anchor,
        )
        for rank, proposal in enumerate(exhaustive)
    )


def select_v3_pair_edges(candidates: Sequence[CandidateView]) -> tuple[V3PairEdge, ...]:
    """Select v3 edges across candidate groups in canonical context order.

    Args:
        candidates (Sequence[CandidateView]): Cached M7.2.1 candidates.

    Returns:
        tuple[V3PairEdge, ...]: Exhaustive context-group edges with pair-mode ranks.

    Raises:
        ValueError: If candidate IDs repeat globally or a context is malformed.
    """
    candidate_ids: list[str] = [item.candidate_id for item in candidates]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("candidate IDs must be globally unique")
    grouped: dict[str, list[CandidateView]] = {}
    for candidate in candidates:
        grouped.setdefault(candidate.context_id, []).append(candidate)
    edges: list[V3PairEdge] = []
    for context_id in sorted(grouped):
        context_candidates: list[CandidateView] = sorted(
            grouped[context_id], key=lambda item: item.candidate_id
        )
        edges.extend(_context_edges(context_candidates))
    return tuple(edges)


__all__: list[str] = [
    "ANCHOR_RESERVE",
    "PAIR_MODE_CATEGORY_TARGET",
    "PAIR_MODE_TOTAL_CAP",
    "PairCategory",
    "V3_PAIR_SCHEMA_VERSION",
    "V3PairEdge",
    "select_v3_pair_edges",
]
