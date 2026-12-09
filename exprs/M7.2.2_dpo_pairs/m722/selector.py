# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Deterministic quality projection and pair selection for M7.2.2.

The selector deliberately consumes a small typed view rather than an M7.2.1
JSON row.  This keeps preference policy independent from cache serialization
while retaining every quantity needed to audit pair direction and strength.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from stove.keep_mask import pack_keep_mask, unpack_keep_mask

# Version stable pair IDs whenever selection semantics or durable fields change.
PAIR_EDGE_SCHEMA_VERSION: str = "m7.2.2-thin-pair-edge-v2"
# Every policy may select at most sixteen pairs; production currently uses 2/6/8.
MAX_PAIRS_PER_CONTEXT: int = 16

LabelSource = Literal["ground_truth", "qwen9b_teacher"]
PairTier = Literal["near_cost_identity", "local_pareto", "wide_dominance"]


def _is_plain_number(value: object) -> bool:
    """Return whether a value is a real number but not Boolean.

    Args:
        value (object): Candidate value.

    Returns:
        bool: Whether ``value`` is an integer or float excluding Boolean.
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _canonical_json(value: object) -> str:
    """Serialize a JSON-compatible value canonically for hashing.

    Args:
        value (object): JSON-compatible value.

    Returns:
        str: Compact key-sorted JSON text.
    """
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


@dataclass(frozen=True)
class CandidateView:
    """Serialization-independent evaluated-mask view used by the selector.

    Attributes:
        candidate_id (str): Globally unique physical candidate identifier.
        context_id (str): Exact video-question context identifier.
        video_id (str): Canonical physical-video identifier.
        cost (float): Realized candidate cost in caller-defined units.
        dense_cost (float): Dense-anchor cost in the same units.
        mask_shape (tuple[int, ...]): Shape of the exact Boolean action mask.
        mask_packed_hex (str): C-order ``numpy.packbits`` mask payload.
        correct (bool): Ground-truth answer correctness.
        gold_log_probability (float): Restricted-choice gold log-probability.
        choice_probabilities (tuple[float, ...]): Restricted-choice distribution,
            or empty for gold-only input. Teacher KL requires a full distribution.
        is_dense_anchor (bool): Whether this row is the dense Qwen anchor.
    """

    candidate_id: str
    context_id: str
    video_id: str
    cost: float
    dense_cost: float
    mask_shape: tuple[int, ...]
    mask_packed_hex: str
    correct: bool
    gold_log_probability: float
    choice_probabilities: tuple[float, ...] = ()
    is_dense_anchor: bool = False

    def __post_init__(self) -> None:
        """Validate exact identity, cost, distribution, and packed mask.

        Returns:
            None.

        Raises:
            TypeError: If a typed scalar has an incompatible runtime type.
            ValueError: If a value is empty, non-finite, or noncanonical.
        """
        for field_name, value in (
            ("candidate_id", self.candidate_id),
            ("context_id", self.context_id),
            ("video_id", self.video_id),
        ):
            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string")
            if not value:
                raise ValueError(f"{field_name} must be nonempty")
        if not _is_plain_number(self.cost) or not _is_plain_number(self.dense_cost):
            raise TypeError("cost and dense_cost must be numeric")
        cost: float = float(self.cost)
        dense_cost: float = float(self.dense_cost)
        if not math.isfinite(cost) or cost < 0.0:
            raise ValueError("cost must be finite and nonnegative")
        if not math.isfinite(dense_cost) or dense_cost <= 0.0:
            raise ValueError("dense_cost must be finite and positive")
        if cost > dense_cost + 1e-12:
            raise ValueError("candidate cost cannot exceed dense_cost")
        if not isinstance(self.correct, bool) or not isinstance(
            self.is_dense_anchor, bool
        ):
            raise TypeError("correct and is_dense_anchor must be Boolean")
        if not _is_plain_number(self.gold_log_probability):
            raise TypeError("gold_log_probability must be numeric")
        gold_log_probability: float = float(self.gold_log_probability)
        if not math.isfinite(gold_log_probability) or gold_log_probability > 1e-12:
            raise ValueError("gold_log_probability must be finite and nonpositive")
        if not isinstance(self.mask_shape, tuple):
            raise TypeError("mask_shape must be a tuple")
        if not isinstance(self.mask_packed_hex, str):
            raise TypeError("mask_packed_hex must be a string")
        try:
            mask: np.ndarray = unpack_keep_mask(  # (*A,) bool
                self.mask_packed_hex,
                self.mask_shape,
            )
        except (TypeError, ValueError) as error:
            raise ValueError("packed mask is invalid") from error
        canonical_shape: list[int]
        canonical_hex: str
        canonical_shape, canonical_hex = pack_keep_mask(mask)
        if (
            tuple(canonical_shape) != self.mask_shape
            or canonical_hex != self.mask_packed_hex
        ):
            raise ValueError("packed mask must be canonical with zero-only padding")
        if not isinstance(self.choice_probabilities, tuple):
            raise TypeError("choice_probabilities must be a tuple")
        if self.choice_probabilities:
            if len(self.choice_probabilities) < 2:
                raise ValueError(
                    "choice_probabilities must contain at least two choices"
                )
            probabilities: list[float] = []
            for probability_value in self.choice_probabilities:
                if not _is_plain_number(probability_value):
                    raise TypeError("choice probabilities must be numeric")
                probability: float = float(probability_value)
                if not math.isfinite(probability) or probability <= 0.0:
                    raise ValueError("choice probabilities must be finite and positive")
                probabilities.append(probability)
            probability_sum: float = math.fsum(probabilities)
            if not math.isclose(probability_sum, 1.0, rel_tol=0.0, abs_tol=1e-6):
                raise ValueError("choice probabilities must sum to one within 1e-6")
        if self.is_dense_anchor:
            if not math.isclose(cost, dense_cost, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("dense anchor cost must equal dense_cost")
            if not bool(mask.all()):
                raise ValueError("dense anchor must carry an all-ones exact mask")

    @property
    def normalized_cost(self) -> float:
        """Return realized cost divided by dense-anchor cost.

        Returns:
            float: Dense-normalized cost in ``[0, 1]``.
        """
        return float(self.cost) / float(self.dense_cost)

    def unpack_mask(self) -> np.ndarray:
        """Decode a defensive copy of the exact Boolean mask.

        Returns:
            np.ndarray: Boolean mask with shape ``mask_shape``.
        """
        mask: np.ndarray = unpack_keep_mask(  # (*A,) bool
            self.mask_packed_hex,
            self.mask_shape,
        )
        return mask.copy()


@dataclass(frozen=True)
class PairQuota:
    """Maximum selected pairs of each tier per context.

    Attributes:
        near_cost_identity (int): Maximum near-cost quality comparisons.
        local_pareto (int): Maximum nearby Pareto-dominating comparisons.
        wide_dominance (int): Maximum strong wide Pareto comparisons.
    """

    near_cost_identity: int = 6
    local_pareto: int = 6
    wide_dominance: int = 4

    def __post_init__(self) -> None:
        """Require nonnegative integer tier caps.

        Returns:
            None.

        Raises:
            TypeError: If a cap is Boolean or nonintegral.
            ValueError: If a cap is negative or the combined cap exceeds 16.
        """
        for field_name, value in (
            ("near_cost_identity", self.near_cost_identity),
            ("local_pareto", self.local_pareto),
            ("wide_dominance", self.wide_dominance),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} quota must be an integer")
            if value < 0:
                raise ValueError(f"{field_name} quota must be nonnegative")
        if self.total > MAX_PAIRS_PER_CONTEXT:
            raise ValueError(
                f"combined pair quota cannot exceed {MAX_PAIRS_PER_CONTEXT}"
            )

    @property
    def total(self) -> int:
        """Return the maximum number of pairs selected per context.

        Returns:
            int: Sum of all three tier caps.
        """
        return self.near_cost_identity + self.local_pareto + self.wide_dominance


@dataclass(frozen=True)
class PairTolerances:
    """Explicit boundaries separating near, local, wide, and weak edges.

    Attributes:
        near_cost_fraction (float): Largest cost gap allowed for a quality-up,
            cost-up tradeoff and for the near-cost tier.
        local_cost_fraction (float): Largest cost gap considered locally Pareto.
        wide_cost_fraction (float): Cost gap sufficient for wide dominance.
        wide_quality_gap (float): Scalar quality gap sufficient for wide dominance.
        quality_epsilon (float): Largest scalar difference treated as a tie.
    """

    near_cost_fraction: float = 0.025
    local_cost_fraction: float = 0.15
    wide_cost_fraction: float = 0.25
    wide_quality_gap: float = 0.50
    quality_epsilon: float = 1e-8

    def __post_init__(self) -> None:
        """Validate finite, ordered nonnegative boundaries.

        Returns:
            None.

        Raises:
            TypeError: If a tolerance is Boolean or nonnumeric.
            ValueError: If boundaries are negative, non-finite, or unordered.
        """
        values: tuple[tuple[str, float], ...] = (
            ("near_cost_fraction", self.near_cost_fraction),
            ("local_cost_fraction", self.local_cost_fraction),
            ("wide_cost_fraction", self.wide_cost_fraction),
            ("wide_quality_gap", self.wide_quality_gap),
            ("quality_epsilon", self.quality_epsilon),
        )
        for field_name, value in values:
            if not _is_plain_number(value):
                raise TypeError(f"{field_name} must be numeric")
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"{field_name} must be finite and nonnegative")
        if self.near_cost_fraction > self.local_cost_fraction:
            raise ValueError("near_cost_fraction cannot exceed local_cost_fraction")
        if self.local_cost_fraction > self.wide_cost_fraction:
            raise ValueError("local_cost_fraction cannot exceed wide_cost_fraction")
        if self.wide_quality_gap <= self.quality_epsilon:
            raise ValueError("wide_quality_gap must exceed quality_epsilon")


@dataclass(frozen=True)
class PairEdge:
    """Thin v2 preference edge that joins back to M7.2.1 evaluations.

    Attributes:
        context_id (str): Shared video-question context identifier.
        label_source (LabelSource): Quality projection used for orientation.
        pair_rank (int): Zero-based selection rank within context and label.
        pair_id (str): Stable v2 directional edge identifier.
        chosen_evaluation_id (str): Preferred M7.2.1 evaluation identifier.
        rejected_evaluation_id (str): Dispreferred M7.2.1 evaluation identifier.
        pair_bucket (PairTier): Selection bucket establishing this edge.
        dense_answer_correct (bool): Whether dense Qwen answered the gold choice.
    """

    context_id: str
    label_source: LabelSource
    pair_rank: int
    pair_id: str
    chosen_evaluation_id: str
    rejected_evaluation_id: str
    pair_bucket: PairTier
    dense_answer_correct: bool


@dataclass(frozen=True)
class _Quality:
    """Internal label-source-specific quality projection.

    Attributes:
        correctness_rank (int): Ground-truth correctness rank, or zero for teacher.
        score (float): Gold log-probability or negative dense-to-candidate KL.
    """

    correctness_rank: int
    score: float


@dataclass(frozen=True)
class _Proposal:
    """Internal tier proposal with deterministic ranking fields.

    Attributes:
        chosen (CandidateView): Preferred candidate.
        rejected (CandidateView): Dispreferred candidate.
        tier (PairTier): Proposed selection tier.
        chosen_quality (_Quality): Chosen quality projection.
        rejected_quality (_Quality): Rejected quality projection.
        dense_correct (bool): Dense-anchor correctness for the context.
        normalized_cost_gap (float): Absolute normalized cost difference.
        chosen_cost_advantage (float): Rejected minus chosen normalized cost.
        normalized_hamming_distance (float): Exact bit-disagreement fraction.
        mask_jaccard_distance (float): Exact mask Jaccard distance.
    """

    chosen: CandidateView
    rejected: CandidateView
    tier: PairTier
    chosen_quality: _Quality
    rejected_quality: _Quality
    dense_correct: bool
    normalized_cost_gap: float
    chosen_cost_advantage: float
    normalized_hamming_distance: float
    mask_jaccard_distance: float

    @property
    def correctness_flip(self) -> bool:
        """Return whether the pair changes ground-truth correctness.

        Returns:
            bool: Whether candidate correctness differs.
        """
        return self.chosen.correct != self.rejected.correct

    @property
    def quality_gap(self) -> float:
        """Return chosen minus rejected scalar quality.

        Returns:
            float: Scalar quality gap; correctness remains a separate rank.
        """
        return self.chosen_quality.score - self.rejected_quality.score

    def rank_key(self) -> tuple[object, ...]:
        """Return the deterministic tier-specific priority key.

        Returns:
            tuple[object, ...]: Ascending canonical sort key.
        """
        identity_tail: tuple[object, ...] = (
            -self.mask_jaccard_distance,
            -self.normalized_hamming_distance,
            self.chosen.candidate_id,
            self.rejected.candidate_id,
        )
        if self.tier == "near_cost_identity":
            return (
                -int(self.correctness_flip),
                -self.quality_gap,
                *identity_tail,
            )
        if self.tier == "local_pareto":
            return (
                self.normalized_cost_gap,
                abs(self.quality_gap),
                *identity_tail,
            )
        return (
            -int(self.correctness_flip),
            -self.normalized_cost_gap,
            -abs(self.quality_gap),
            *identity_tail,
        )


def normalized_hamming_distance(left: CandidateView, right: CandidateView) -> float:
    """Return exact mask disagreement divided by action count.

    Args:
        left (CandidateView): First same-context candidate.
        right (CandidateView): Second same-context candidate.

    Returns:
        float: Fraction of differing mask bits.

    Raises:
        ValueError: If mask shapes differ.
    """
    left_mask: np.ndarray = left.unpack_mask()  # (*A,) bool
    right_mask: np.ndarray = right.unpack_mask()  # (*A,) bool
    if left_mask.shape != right_mask.shape:
        raise ValueError("pair masks must have identical shapes")
    differences: int = int(np.count_nonzero(left_mask != right_mask))
    return differences / int(left_mask.size)


def mask_jaccard_distance(left: CandidateView, right: CandidateView) -> float:
    """Return exact mask symmetric difference divided by mask union.

    Args:
        left (CandidateView): First same-context candidate.
        right (CandidateView): Second same-context candidate.

    Returns:
        float: Jaccard distance, or zero when both masks are empty.

    Raises:
        ValueError: If mask shapes differ.
    """
    left_mask: np.ndarray = left.unpack_mask()  # (*A,) bool
    right_mask: np.ndarray = right.unpack_mask()  # (*A,) bool
    if left_mask.shape != right_mask.shape:
        raise ValueError("pair masks must have identical shapes")
    union_count: int = int(np.count_nonzero(left_mask | right_mask))
    if union_count == 0:
        return 0.0
    differences: int = int(np.count_nonzero(left_mask != right_mask))
    return differences / union_count


def _normalized_distribution(candidate: CandidateView) -> tuple[float, ...]:
    """Normalize an already validated restricted-choice distribution.

    Args:
        candidate (CandidateView): Candidate holding choice probabilities.

    Returns:
        tuple[float, ...]: Unit-sum probabilities in stable input order.

    Raises:
        ValueError: If only the gold score is available for teacher KL.
    """
    if not candidate.choice_probabilities:
        raise ValueError(
            "Qwen teacher KL requires complete restricted-choice distributions; "
            "gold-only candidates are unsupported"
        )
    total: float = math.fsum(candidate.choice_probabilities)
    return tuple(float(value) / total for value in candidate.choice_probabilities)


def _teacher_score(dense: CandidateView, candidate: CandidateView) -> float:
    """Compute negative ``KL(dense choices || candidate choices)``.

    Args:
        dense (CandidateView): Dense anchor defining the teacher distribution.
        candidate (CandidateView): Candidate distribution being scored.

    Returns:
        float: Nonpositive negative KL divergence.

    Raises:
        ValueError: If distributions are absent or choice counts differ.
    """
    dense_probabilities: tuple[float, ...] = _normalized_distribution(dense)
    candidate_probabilities: tuple[float, ...] = _normalized_distribution(candidate)
    if len(dense_probabilities) != len(candidate_probabilities):
        raise ValueError("one context cannot mix restricted choice counts")
    terms: list[float] = [
        dense_probability
        * (math.log(dense_probability) - math.log(candidate_probability))
        for dense_probability, candidate_probability in zip(
            dense_probabilities,
            candidate_probabilities,
            strict=True,
        )
    ]
    divergence: float = max(0.0, math.fsum(terms))
    return -divergence


def _quality_map(
    candidates: Sequence[CandidateView],
    dense: CandidateView,
    label_source: LabelSource,
) -> dict[str, _Quality]:
    """Project candidate quality under one independent label source.

    Args:
        candidates (Sequence[CandidateView]): Same-context candidates.
        dense (CandidateView): Dense anchor for teacher projection.
        label_source (LabelSource): Ground-truth or Qwen-teacher view.

    Returns:
        dict[str, _Quality]: Candidate ID to projected quality.
    """
    qualities: dict[str, _Quality] = {}
    for candidate in candidates:
        if label_source == "ground_truth":
            quality: _Quality = _Quality(
                correctness_rank=int(candidate.correct),
                score=float(candidate.gold_log_probability),
            )
        else:
            quality = _Quality(
                correctness_rank=0,
                score=_teacher_score(dense, candidate),
            )
        qualities[candidate.candidate_id] = quality
    return qualities


def _compare_quality(left: _Quality, right: _Quality, epsilon: float) -> int:
    """Compare two qualities lexicographically with a scalar tie tolerance.

    Args:
        left (_Quality): First projected quality.
        right (_Quality): Second projected quality.
        epsilon (float): Scalar equality tolerance.

    Returns:
        int: One when left is better, minus one when right is better, else zero.
    """
    if left.correctness_rank != right.correctness_rank:
        return 1 if left.correctness_rank > right.correctness_rank else -1
    difference: float = left.score - right.score
    if difference > epsilon:
        return 1
    if difference < -epsilon:
        return -1
    return 0


def _validate_context(candidates: Sequence[CandidateView]) -> CandidateView:
    """Validate one context and return its unique dense anchor.

    Args:
        candidates (Sequence[CandidateView]): Rows sharing a context key.

    Returns:
        CandidateView: Unique dense anchor.

    Raises:
        ValueError: If identity, geometry, probabilities, or masks conflict.
    """
    if not candidates:
        raise ValueError("a context must contain at least one candidate")
    first: CandidateView = candidates[0]
    dense_candidates: list[CandidateView] = []
    seen_masks: set[tuple[tuple[int, ...], str]] = set()
    for candidate in candidates:
        if not candidate.choice_probabilities:
            raise ValueError(
                "Qwen teacher KL requires complete restricted-choice distributions; "
                "gold-only candidates are unsupported"
            )
        if candidate.context_id != first.context_id:
            raise ValueError("internal error: mixed context IDs")
        if candidate.video_id != first.video_id:
            raise ValueError("one context cannot span physical videos")
        if not math.isclose(
            float(candidate.dense_cost),
            float(first.dense_cost),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("one context cannot mix dense_cost values")
        if candidate.mask_shape != first.mask_shape:
            raise ValueError("one context cannot mix mask geometry")
        if len(candidate.choice_probabilities) != len(first.choice_probabilities):
            raise ValueError("one context cannot mix restricted choice counts")
        mask_key: tuple[tuple[int, ...], str] = (
            candidate.mask_shape,
            candidate.mask_packed_hex,
        )
        if mask_key in seen_masks:
            raise ValueError("one context cannot repeat an exact physical mask")
        seen_masks.add(mask_key)
        if candidate.is_dense_anchor:
            dense_candidates.append(candidate)
    if len(dense_candidates) != 1:
        raise ValueError("each context must contain exactly one dense anchor")
    return dense_candidates[0]


def _pair_geometry(
    chosen: CandidateView,
    rejected: CandidateView,
) -> tuple[float, float, float]:
    """Compute normalized cost and exact-mask pair diagnostics.

    Args:
        chosen (CandidateView): Preferred candidate.
        rejected (CandidateView): Dispreferred candidate.

    Returns:
        tuple[float, float, float]: Absolute normalized cost gap, normalized
        Hamming distance, and mask Jaccard distance.
    """
    cost_gap: float = abs(chosen.cost - rejected.cost) / chosen.dense_cost
    hamming: float = normalized_hamming_distance(chosen, rejected)
    jaccard: float = mask_jaccard_distance(chosen, rejected)
    return cost_gap, hamming, jaccard


def _proposal(
    chosen: CandidateView,
    rejected: CandidateView,
    *,
    tier: PairTier,
    qualities: dict[str, _Quality],
    dense_correct: bool,
) -> _Proposal:
    """Create one proposal and all of its diagnostics.

    Args:
        chosen (CandidateView): Preferred candidate.
        rejected (CandidateView): Dispreferred candidate.
        tier (PairTier): Rule proposing the edge.
        qualities (dict[str, _Quality]): Context quality projection.
        dense_correct (bool): Dense-anchor correctness.

    Returns:
        _Proposal: Fully diagnosed internal proposal.
    """
    cost_gap: float
    hamming: float
    jaccard: float
    cost_gap, hamming, jaccard = _pair_geometry(chosen, rejected)
    cost_advantage: float = (rejected.cost - chosen.cost) / chosen.dense_cost
    return _Proposal(
        chosen=chosen,
        rejected=rejected,
        tier=tier,
        chosen_quality=qualities[chosen.candidate_id],
        rejected_quality=qualities[rejected.candidate_id],
        dense_correct=dense_correct,
        normalized_cost_gap=cost_gap,
        chosen_cost_advantage=cost_advantage,
        normalized_hamming_distance=hamming,
        mask_jaccard_distance=jaccard,
    )


def _propose_combination(
    left: CandidateView,
    right: CandidateView,
    *,
    qualities: dict[str, _Quality],
    dense_correct: bool,
    tolerances: PairTolerances,
) -> tuple[_Proposal, ...]:
    """Generate every eligible tier proposal for one unordered combination.

    A quality-improving but more expensive candidate is legal only inside the
    explicit near-cost band.  Every local or wide edge is tolerance-aware
    Pareto dominance: quality is no worse and cost is no greater, with at least
    one strict improvement.

    Args:
        left (CandidateView): First candidate in canonical ID order.
        right (CandidateView): Second candidate in canonical ID order.
        qualities (dict[str, _Quality]): Context quality projection.
        dense_correct (bool): Dense-anchor correctness.
        tolerances (PairTolerances): Explicit edge boundaries.

    Returns:
        tuple[_Proposal, ...]: Eligible near/local/wide proposals.
    """
    left_quality: _Quality = qualities[left.candidate_id]
    right_quality: _Quality = qualities[right.candidate_id]
    comparison: int = _compare_quality(
        left_quality,
        right_quality,
        tolerances.quality_epsilon,
    )
    exact_comparison: int = _compare_quality(left_quality, right_quality, 0.0)
    normalized_cost_difference: float = (float(left.cost) - float(right.cost)) / float(
        left.dense_cost
    )
    cost_gap: float = abs(normalized_cost_difference)
    if comparison == 0 and cost_gap <= 1e-12:
        return ()
    if comparison > 0:
        chosen: CandidateView = left
        rejected: CandidateView = right
        quality_is_strict: bool = True
    elif comparison < 0:
        chosen = right
        rejected = left
        quality_is_strict = True
    elif left.cost < right.cost:
        if exact_comparison < 0:
            # A tolerance-sized quality loss is still not Pareto dominance.
            return ()
        chosen = left
        rejected = right
        quality_is_strict = False
    else:
        if exact_comparison > 0:
            # A tolerance-sized quality loss is still not Pareto dominance.
            return ()
        chosen = right
        rejected = left
        quality_is_strict = False

    chosen_cost_advantage: float = (float(rejected.cost) - float(chosen.cost)) / float(
        chosen.dense_cost
    )
    if quality_is_strict and cost_gap <= tolerances.near_cost_fraction + 1e-12:
        return (
            _proposal(
                chosen,
                rejected,
                tier="near_cost_identity",
                qualities=qualities,
                dense_correct=dense_correct,
            ),
        )
    if chosen_cost_advantage < -1e-12:
        return ()

    scalar_gap: float = (
        qualities[chosen.candidate_id].score - qualities[rejected.candidate_id].score
    )
    correctness_improvement: bool = (
        qualities[chosen.candidate_id].correctness_rank
        > qualities[rejected.candidate_id].correctness_rank
    )
    proposals: list[_Proposal] = []
    if cost_gap <= tolerances.local_cost_fraction + 1e-12:
        proposals.append(
            _proposal(
                chosen,
                rejected,
                tier="local_pareto",
                qualities=qualities,
                dense_correct=dense_correct,
            )
        )
    is_wide: bool = (
        cost_gap + 1e-12 >= tolerances.wide_cost_fraction
        or scalar_gap + 1e-12 >= tolerances.wide_quality_gap
        or correctness_improvement
    )
    if is_wide:
        proposals.append(
            _proposal(
                chosen,
                rejected,
                tier="wide_dominance",
                qualities=qualities,
                dense_correct=dense_correct,
            )
        )
    return tuple(proposals)


def _pair_edge_id(proposal: _Proposal, label_source: LabelSource) -> str:
    """Hash one thin directional edge.

    Args:
        proposal (_Proposal): Selected directional proposal.
        label_source (LabelSource): Quality projection used for orientation.

    Returns:
        str: Lowercase SHA-256 edge identifier.
    """
    payload: dict[str, object] = {
        "schema_version": PAIR_EDGE_SCHEMA_VERSION,
        "label_source": label_source,
        "context_id": proposal.chosen.context_id,
        "pair_bucket": proposal.tier,
        "chosen_evaluation_id": proposal.chosen.candidate_id,
        "rejected_evaluation_id": proposal.rejected.candidate_id,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _select_context_proposals(
    candidates: Sequence[CandidateView],
    dense: CandidateView,
    *,
    label_source: LabelSource,
    quota: PairQuota,
    tolerances: PairTolerances,
) -> tuple[_Proposal, ...]:
    """Select one label view for one validated context.

    Args:
        candidates (Sequence[CandidateView]): Candidate-ID-sorted context rows.
        dense (CandidateView): Unique dense anchor in ``candidates``.
        label_source (LabelSource): Ground-truth or dense-Qwen teacher quality.
        quota (PairQuota): Per-tier maxima.
        tolerances (PairTolerances): Comparison boundaries.

    Returns:
        tuple[_Proposal, ...]: Selected proposals in tier/rank order.
    """
    qualities: dict[str, _Quality] = _quality_map(candidates, dense, label_source)
    proposals_by_tier: dict[PairTier, list[_Proposal]] = {
        "near_cost_identity": [],
        "local_pareto": [],
        "wide_dominance": [],
    }
    for left, right in itertools.combinations(candidates, 2):
        for proposal in _propose_combination(
            left,
            right,
            qualities=qualities,
            dense_correct=dense.correct,
            tolerances=tolerances,
        ):
            proposals_by_tier[proposal.tier].append(proposal)

    tier_caps: tuple[tuple[PairTier, int], ...] = (
        ("near_cost_identity", quota.near_cost_identity),
        ("local_pareto", quota.local_pareto),
        ("wide_dominance", quota.wide_dominance),
    )
    selected: list[_Proposal] = []
    used_unordered_pairs: set[frozenset[str]] = set()
    for tier, cap in tier_caps:
        if cap == 0:
            continue
        tier_count: int = 0
        proposals_by_tier[tier].sort(key=lambda proposal: proposal.rank_key())
        for proposal in proposals_by_tier[tier]:
            pair_key: frozenset[str] = frozenset(
                (proposal.chosen.candidate_id, proposal.rejected.candidate_id)
            )
            if pair_key in used_unordered_pairs:
                continue
            selected.append(proposal)
            used_unordered_pairs.add(pair_key)
            tier_count += 1
            if tier_count >= cap:
                break
    return tuple(selected)


def select_pair_edges(
    candidates: Sequence[CandidateView],
    quota: PairQuota = PairQuota(),
    tolerances: PairTolerances = PairTolerances(),
) -> tuple[PairEdge, ...]:
    """Select the two label views as thin, canonically ordered edges.

    Args:
        candidates (Sequence[CandidateView]): Evaluated physical candidates.
        quota (PairQuota): Per-context 6/6/4 tier maxima by default.
        tolerances (PairTolerances): Frozen v1 comparison boundaries by default.

    Returns:
        tuple[PairEdge, ...]: Edges ordered by context, label, then pair rank.

    Raises:
        ValueError: If identity or context is invalid, or teacher KL lacks a full
            restricted-choice distribution. Gold-only input uses the v3 selector.
    """
    candidate_ids: list[str] = [candidate.candidate_id for candidate in candidates]
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("candidate_id values must be globally unique")
    by_context: defaultdict[str, list[CandidateView]] = defaultdict(list)
    for candidate in candidates:
        by_context[candidate.context_id].append(candidate)

    label_order: tuple[LabelSource, ...] = ("ground_truth", "qwen9b_teacher")
    edges: list[PairEdge] = []
    for context_id in sorted(by_context):
        context_candidates: list[CandidateView] = sorted(
            by_context[context_id], key=lambda candidate: candidate.candidate_id
        )
        dense: CandidateView = _validate_context(context_candidates)
        for label_source in label_order:
            proposals: tuple[_Proposal, ...] = _select_context_proposals(
                context_candidates,
                dense,
                label_source=label_source,
                quota=quota,
                tolerances=tolerances,
            )
            for pair_rank, proposal in enumerate(proposals):
                edges.append(
                    PairEdge(
                        context_id=context_id,
                        label_source=label_source,
                        pair_rank=pair_rank,
                        pair_id=_pair_edge_id(proposal, label_source),
                        chosen_evaluation_id=proposal.chosen.candidate_id,
                        rejected_evaluation_id=proposal.rejected.candidate_id,
                        pair_bucket=proposal.tier,
                        dense_answer_correct=proposal.dense_correct,
                    )
                )
    return tuple(edges)


__all__: list[str] = [
    "MAX_PAIRS_PER_CONTEXT",
    "PAIR_EDGE_SCHEMA_VERSION",
    "CandidateView",
    "LabelSource",
    "PairQuota",
    "PairEdge",
    "PairTier",
    "PairTolerances",
    "mask_jaccard_distance",
    "normalized_hamming_distance",
    "select_pair_edges",
]
