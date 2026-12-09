# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Small typed records used while constructing the fixed M6.3.2 roster."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

M720_ADAPTER_SCHEMA_VERSION: str = "m632-m720-adapter-v3"
M721_ADAPTER_SCHEMA_VERSION: str = "m632-m721-dense-adapter-v3"
ROSTER_SCHEMA_VERSION: str = "m632-roster-parquet-v4"
MANIFEST_SCHEMA_VERSION: str = "m632-roster-bundle-v4"
POLICY_VERSION: str = "m632-balanced-as-is-v4"
# Existing best-AP caches bind this policy with the same v4 wire schema.
HISTORICAL_POLICY_VERSION: str = "m632-balanced-as-is-v5"
VALIDATION_POLICY_VERSION: str = "m632-balanced-validation-s-v1"

TRAINING_BANDS: frozenset[str] = frozenset({"train_s", "train_m_rest", "train_l_rest"})
VALIDATION_CORE_BANDS: frozenset[str] = frozenset({"val_s"})
TEMPORAL_ONLY_CATEGORIES: frozenset[str] = frozenset(
    {"timestamp", "relative_segment", "event_relationship"}
)
NONLOCALIZED_CATEGORIES: frozenset[str] = frozenset({"other_temporal", "no_temporal"})
TemporalTargetPolicy = Literal["range_projected", "all_cubes"]


@dataclass(frozen=True)
class ContextIdentity:
    """Exact context/media fields shared by M6.2, M7.2.0, and M7.2.1.

    All text is nonempty, choices are aligned and include ``gold_label``, and
    ``media_sha256`` is a lowercase SHA-256 digest in authenticated inputs.

    Attributes:
        context_id (str): Canonical context identifier.
        question (str): Exact question text.
        choice_labels (tuple[str, ...]): Ordered answer labels.
        choice_texts (tuple[str, ...]): Ordered answer texts.
        gold_label (str): Gold answer label.
        physical_video_namespace (str): Video namespace.
        physical_video_key (str): Video key.
        media_path (str): Authenticated media reference.
        media_sha256 (str): Exact media digest.
        media_locator_json (str | None): Canonical M7.2 locator JSON.
    """

    context_id: str
    question: str
    choice_labels: tuple[str, ...]
    choice_texts: tuple[str, ...]
    gold_label: str
    physical_video_namespace: str
    physical_video_key: str
    media_path: str
    media_sha256: str
    media_locator_json: str | None = None

    @property
    def physical_video_id(self) -> str:
        """Return the M7.2 NUL-framed physical-video identity.

        Returns:
            str: Namespace and key separated by NUL.
        """
        return f"{self.physical_video_namespace}\0{self.physical_video_key}"


@dataclass(frozen=True)
class M720Context:
    """Projected row from the authenticated M7.2.0 roster.

    Attributes:
        identity (ContextIdentity): Exact join identity.
        membership_band (str): M7.2.0 split band.
        source_dataset (str): Source dataset/subset.
        source_row_sha256 (str): Complete planned-row identity.
        muse_source (str): M7.2 route source, ``first_turn`` or ``legacy``.
        muse_source_sample_id (str): Source ID used by Muse and M6.2.
        muse_question_sha256 (str): Digest of question text shown to Muse.
        duration_seconds (float | None): M7.2 duration provenance.
        frame_width (int | None): Native width.
        frame_height (int | None): Native height.
    """

    identity: ContextIdentity
    membership_band: str
    source_dataset: str
    source_row_sha256: str
    muse_source: str
    muse_source_sample_id: str
    muse_question_sha256: str
    duration_seconds: float | None = None
    frame_width: int | None = None
    frame_height: int | None = None


@dataclass(frozen=True)
class M721DenseEvaluation:
    """Projected dense restricted-choice evaluation from M7.2.1.

    ``option_labels`` follows the context choice order and ``option_logits`` is
    finite and aligned in authenticated input.

    Attributes:
        identity (ContextIdentity): Exact join identity.
        evaluation_id (str): Published evaluation identity.
        mask_sha256 (str): Dense-mask digest.
        option_labels (tuple[str, ...]): Stored option order.
        option_logits (tuple[float, ...]): Restricted-choice logits.
    """

    identity: ContextIdentity
    evaluation_id: str
    mask_sha256: str
    option_labels: tuple[str, ...]
    option_logits: tuple[float, ...]

    @property
    def selected_label(self) -> str:
        """Return the first maximum label, matching ordinary argmax.

        Returns:
            str: Selected option label.
        """
        index: int = max(
            range(len(self.option_logits)), key=self.option_logits.__getitem__
        )
        return self.option_labels[index]

    @property
    def correct(self) -> bool:
        """Return whether the dense evaluation selects the gold label.

        Returns:
            bool: Restricted-choice correctness.
        """
        return self.selected_label == self.identity.gold_label


@dataclass(frozen=True)
class CanonicalRange:
    """One half-open producer-selected interval.

    Attributes:
        start_seconds (float): Inclusive stream time.
        end_seconds (float): Exclusive stream time.
        range_id (str): Stable proposal-local identifier.
    """

    start_seconds: float
    end_seconds: float
    range_id: str

    def __post_init__(self) -> None:
        """Require one finite, nonnegative, nonempty half-open interval.

        Returns:
            None.

        Raises:
            ValueError: The ID is empty or the interval bounds are invalid.
        """
        if not self.range_id:
            raise ValueError("canonical temporal range ID must be nonempty")
        if (
            isinstance(self.start_seconds, bool)
            or isinstance(self.end_seconds, bool)
            or not math.isfinite(self.start_seconds)
            or not math.isfinite(self.end_seconds)
            or not 0.0 <= self.start_seconds < self.end_seconds
        ):
            raise ValueError("canonical temporal range must be finite and increasing")


@dataclass(frozen=True)
class MuseRoute:
    """Authoritative question-only temporal category.

    Attributes:
        source (str): M7.2 route source, ``first_turn`` or ``legacy``.
        source_sample_id (str): Source-local question identity.
        question_sha256 (str): Digest of question text shown to Muse.
        category (str): One of the five M6.3 categories.
        subtype (str): Muse category refinement.
    """

    source: str
    source_sample_id: str
    question_sha256: str
    category: str
    subtype: str

    def __post_init__(self) -> None:
        """Require one successful route with a supported category.

        Returns:
            None.

        Raises:
            ValueError: Any identity or route field is invalid.
        """
        if self.source not in {"first_turn", "legacy"}:
            raise ValueError("Muse route source is invalid")
        if not self.source_sample_id or not self.subtype:
            raise ValueError("Muse route identity/subtype must be nonempty")
        if len(self.question_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.question_sha256
        ):
            raise ValueError("Muse question digest is invalid")
        if self.category not in TEMPORAL_ONLY_CATEGORIES | NONLOCALIZED_CATEGORIES:
            raise ValueError("Muse category is unsupported")


@dataclass(frozen=True)
class M62Evidence:
    """M6.2 fields needed by the fixed temporal ``as_is`` policy.

    Ranges are nonempty, ordered, disjoint, and within ``duration_seconds`` in
    the authenticated compact producer export.

    Attributes:
        identity (ContextIdentity): Exact join identity.
        label_tier (str): Necessity or authoritative-rejected tier.
        proposal_id (str): Selected producer proposal.
        canonical_ranges (tuple[CanonicalRange, ...]): Selected intervals.
        question_only_answerable (bool | None): Rejected-tier predicate.
        selected_footage_sufficient (bool | None): Rejected-tier predicate.
        complement_passed_necessity (bool | None): Rejected-tier predicate.
        duration_seconds (float | None): M6.2 source-stream duration.
    """

    identity: ContextIdentity
    label_tier: str
    proposal_id: str
    canonical_ranges: tuple[CanonicalRange, ...]
    question_only_answerable: bool | None = None
    selected_footage_sufficient: bool | None = None
    complement_passed_necessity: bool | None = None
    duration_seconds: float | None = None

    def __post_init__(self) -> None:
        """Require usable ordered ranges on the producer's video timeline.

        Returns:
            None.

        Raises:
            ValueError: Ranges are absent, overlap, are out of order, or exceed
                an invalid or shorter source duration.
        """
        if not self.canonical_ranges:
            raise ValueError("M6.2 evidence requires at least one canonical range")
        if any(
            previous.end_seconds > current.start_seconds
            for previous, current in zip(
                self.canonical_ranges, self.canonical_ranges[1:]
            )
        ):
            raise ValueError("canonical temporal ranges must be ordered and disjoint")
        duration: float | None = self.duration_seconds
        if duration is not None:
            if (
                isinstance(duration, bool)
                or not math.isfinite(duration)
                or duration <= 0.0
            ):
                raise ValueError("M6.2 duration_seconds must be finite and positive")
            if any(item.end_seconds > duration for item in self.canonical_ranges):
                raise ValueError("canonical temporal range exceeds video duration")


@dataclass(frozen=True)
class RosterRow:
    """One eligible joined context and its compatibility view flags.

    Attributes:
        m720 (M720Context): Whole-video provenance.
        m721 (M721DenseEvaluation): Correct dense evaluation.
        route (MuseRoute): Authoritative temporal category.
        m62 (M62Evidence | None): Range evidence for localized questions.
        temporal_target_policy (TemporalTargetPolicy): Range or all-cube target.
        temporal_s (bool): Canonical small temporal view; unavailable here.
        temporal_l (bool): Canonical large temporal view; unavailable here.
        all_s (bool): Canonical small all-category view; unavailable here.
        all_l (bool): Canonical large all-category view; unavailable here.
        temporal_as_is (bool): Current temporal snapshot membership.
        all_as_is (bool): Balanced all-category membership.
    """

    m720: M720Context
    m721: M721DenseEvaluation
    route: MuseRoute
    m62: M62Evidence | None
    temporal_target_policy: TemporalTargetPolicy
    temporal_s: bool = False
    temporal_l: bool = False
    all_s: bool = False
    all_l: bool = False
    temporal_as_is: bool = False
    all_as_is: bool = False

    def __post_init__(self) -> None:
        """Require category, evidence, policy, and identity to agree.

        Returns:
            None.

        Raises:
            ValueError: The joined row is internally inconsistent.
        """
        source_identity: tuple[str, str, str] = (
            self.m720.muse_source,
            self.m720.muse_source_sample_id,
            self.m720.muse_question_sha256,
        )
        route_identity: tuple[str, str, str] = (
            self.route.source,
            self.route.source_sample_id,
            self.route.question_sha256,
        )
        if (
            self.m721.identity != self.m720.identity
            or source_identity != route_identity
        ):
            raise ValueError("roster join identity differs")
        localized: bool = self.route.category in TEMPORAL_ONLY_CATEGORIES
        if localized != (self.temporal_target_policy == "range_projected"):
            raise ValueError("temporal target policy differs from category")
        if localized != (self.m62 is not None):
            raise ValueError("M6.2 evidence presence differs from category")
        if self.m62 is not None and self.m62.identity != self.m720.identity:
            raise ValueError("M6.2 evidence identity differs")

    def with_as_is_views(self, *, temporal: bool) -> RosterRow:
        """Assign the all view and optional localized-temporal view.

        Args:
            temporal (bool): Whether this row belongs to ``temporal_as_is``.

        Returns:
            RosterRow: Row with its final as-is memberships.
        """
        return replace(self, temporal_as_is=temporal, all_as_is=True)
