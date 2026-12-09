# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Deterministic base-prompt allocation with source-aware negatives."""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import Mapping, TypeAlias

from .lexicon import build_surface_lexicon, eligible_surface_forms, LEXICON_VERSION
from .neighbors import HardNeighborMap, ScoredNeighbor
from .records import (
    BuildAudit,
    CanonicalImage,
    Category,
    Coverage,
    NegativeKind,
    PromptFamily,
    PromptRecord,
    Split,
    SurfaceForm,
)
from .templates import (
    COUNT_TEMPLATES,
    LOCATE_TEMPLATES,
    render_prompt,
    TEMPLATE_SET_VERSION,
)

# Mutable counts are deliberately supplied by the split-level pipeline so
# independent source-aggregate allocator calls share one lexical balance.
SurfaceUsageKey: TypeAlias = tuple[str, str, bool, str, str]
SurfaceUsage: TypeAlias = dict[SurfaceUsageKey, int]

# Exact canonical allocation cell retained by the post-allocation pairing pass.
CanonicalQuotaKey: TypeAlias = tuple[
    Split,
    str,
    str,
    tuple[str, ...],
    bool,
    NegativeKind,
    PromptFamily,
]

# User-facing lexical diagnostic cell; negative provenance remains fixed by
# pairing only within a CanonicalQuotaKey.
LexicalPairCell: TypeAlias = tuple[Split, str, bool, PromptFamily]


@dataclass(frozen=True, slots=True)
class PromptQuota:
    """Integer semantic-cell targets for one allocation stratum.

    Attributes:
        present_single (int): One-category positive target.
        present_double (int): Two-category positive target.
        random_negative (int): Ordinary confirmed-absent target.
        hard_negative (int): Hard confirmed-absent target.
    """

    present_single: int
    present_double: int
    random_negative: int
    hard_negative: int

    @property
    def total(self) -> int:
        """Return total requested records.

        Returns:
            int: Sum of semantic cells.
        """
        return (
            self.present_single
            + self.present_double
            + self.random_negative
            + self.hard_negative
        )


@dataclass(frozen=True, slots=True)
class LexicalPairCandidate:
    """One safe donor-to-anchor rewrite for a lexical diagnostic pair.

    Attributes:
        anchor_index (int): Record retaining its original semantic identity.
        donor_index (int): Record whose wording is moved to the anchor semantic.
        same_image (bool): Whether the rewrite preserves per-image counts too.
        donor_image_count (int): Donor image multiplicity before the rewrite.
        ordering_key (str): Stable seed-derived tie breaker.
    """

    anchor_index: int
    donor_index: int
    same_image: bool
    donor_image_count: int
    ordering_key: str


def quota_for_count(
    count: int,
    positive_fraction: float = 0.70,
    two_target_fraction: float = 0.40,
    hard_negative_fraction: float = 0.30,
) -> PromptQuota:
    """Convert fractional policy into stable exact integer quotas.

    Args:
        count (int): Total stratum prompt count.
        positive_fraction (float): Positive share.
        two_target_fraction (float): Positive two-category share.
        hard_negative_fraction (float): Negative hard share.

    Returns:
        PromptQuota: Integer cells summing exactly to ``count``.
    """
    if count < 0:
        raise ValueError("prompt count must be non-negative")
    positive: int = int(count * positive_fraction + 0.5)
    negative: int = count - positive
    double: int = int(positive * two_target_fraction + 0.5)
    hard: int = int(negative * hard_negative_fraction + 0.5)
    return PromptQuota(
        present_single=positive - double,
        present_double=double,
        random_negative=negative - hard,
        hard_negative=hard,
    )


def base_example_identity(
    physical_id: str,
    prompt_text: str,
    category_ids: tuple[str, ...],
    surface_form_ids: tuple[str, ...],
    target_present: bool,
    negative_kind: NegativeKind,
    family: PromptFamily,
    template_id: str,
    template_set_version: str,
    lexicon_version: str,
) -> str:
    """Hash every immutable semantic and lexical prompt field.

    Args:
        physical_id (str): Physical-image digest.
        prompt_text (str): Final rendered question.
        category_ids (tuple[str, ...]): Ordered requested targets.
        surface_form_ids (tuple[str, ...]): Aligned selected lexical forms.
        target_present (bool): Source-level prompt status.
        negative_kind (NegativeKind): Negative provenance.
        family (PromptFamily): Locate or count prompt family.
        template_id (str): Exact template identifier.
        template_set_version (str): Complete prompt-template inventory version.
        lexicon_version (str): Complete surface-form inventory version.

    Returns:
        str: Stable SHA-256 hexadecimal ID.
    """
    payload: str = "\0".join(
        (
            physical_id,
            ",".join(category_ids),
            ",".join(surface_form_ids),
            prompt_text,
            str(int(target_present)),
            negative_kind.value,
            family.value,
            template_id,
            template_set_version,
            lexicon_version,
        )
    )
    return sha256(payload.encode("utf-8")).hexdigest()


def semantic_example_identity(
    physical_id: str,
    category_ids: tuple[str, ...],
    target_present: bool,
    negative_kind: NegativeKind,
    family: PromptFamily,
    template_id: str,
    template_set_version: str,
) -> str:
    """Hash the prompt contract after removing only its surface wording.

    Lexical-equivalence pairs share this identity.  It also seeds Patch32 crop
    selection, ensuring an approved synonym cannot silently alter image
    geometry or token labels.

    Args:
        physical_id (str): Physical-image digest.
        category_ids (tuple[str, ...]): Ordered canonical targets.
        target_present (bool): Source-level prompt status.
        negative_kind (NegativeKind): Negative provenance.
        family (PromptFamily): Locate or count prompt family.
        template_id (str): Exact template identifier.
        template_set_version (str): Complete template inventory version.

    Returns:
        str: Stable surface-independent SHA-256 identity.
    """
    payload: str = "\0".join(
        (
            physical_id,
            ",".join(category_ids),
            str(int(target_present)),
            negative_kind.value,
            family.value,
            template_id,
            template_set_version,
        )
    )
    return sha256(payload.encode("utf-8")).hexdigest()


def semantic_conflicts(
    category_id: str, categories: dict[str, Category]
) -> frozenset[str]:
    """Return self, ancestors, and descendants excluded from hard negatives.

    Args:
        category_id (str): Anchor category.
        categories (dict[str, Category]): Canonical category map.

    Returns:
        frozenset[str]: Semantically conflicting IDs.
    """
    category: Category = categories[category_id]
    conflicts: set[str] = {category_id, *category.ancestors}
    for candidate in categories.values():
        if category_id in candidate.ancestors:
            conflicts.add(candidate.category_id)
    return frozenset(conflicts)


def eligible_hard_neighbors(
    image: CanonicalImage,
    categories: dict[str, Category],
    hard_neighbors: HardNeighborMap,
    conflicts_by_category: Mapping[str, frozenset[str]] | None = None,
    promptable_category_ids: frozenset[str] | None = None,
) -> tuple[str, ...]:
    """Return the image's top eligible candidates by strongest anchor match.

    Args:
        image (CanonicalImage): Image with tri-state evidence.
        categories (dict[str, Category]): Canonical category map.
        hard_neighbors (HardNeighborMap): Exact scored similarity rankings.
        conflicts_by_category (Mapping[str, frozenset[str]] | None): Optional
            precomputed self/ancestor/descendant exclusions.
        promptable_category_ids (frozenset[str] | None): Optional closed set of
            categories with at least one approved surface form.

    Returns:
        tuple[str, ...]: Up to eight candidates ordered by descending maximum
            similarity to any present category, then canonical ID.
    """
    present: tuple[str, ...] = tuple(
        sorted(
            category_id
            for category_id, state in image.coverage.items()
            if state == Coverage.PRESENT and category_id in categories
        )
    )
    excluded: set[str] = set()
    for category_id in present:
        excluded.update(
            conflicts_by_category[category_id]
            if conflicts_by_category is not None
            else semantic_conflicts(category_id, categories)
        )
    best_scores: dict[str, float] = {}
    for category_id in present:
        neighbor: ScoredNeighbor
        for neighbor in hard_neighbors.get(category_id, ()):
            candidate_id: str = neighbor.category_id
            category: Category | None = categories.get(candidate_id)
            if (
                category is None
                or not category.resolved
                or candidate_id in excluded
                or image.coverage.get(candidate_id) != Coverage.ABSENT
                or (
                    promptable_category_ids is not None
                    and candidate_id not in promptable_category_ids
                )
            ):
                continue
            previous: float | None = best_scores.get(candidate_id)
            if previous is None or neighbor.similarity > previous:
                best_scores[candidate_id] = neighbor.similarity
    ranked: list[str] = sorted(
        best_scores,
        key=lambda candidate_id: (-best_scores[candidate_id], candidate_id),
    )
    return tuple(ranked[:8])


def _hash_order(seed: int, *parts: str) -> str:
    """Return a stable pseudo-random ordering key.

    Args:
        seed (int): Global seed.
        *parts (str): Immutable identity fragments.

    Returns:
        str: Hexadecimal SHA-256 ordering key.
    """
    payload: str = "\0".join((str(seed), *parts))
    return sha256(payload.encode("utf-8")).hexdigest()


def _target_candidates(
    image: CanonicalImage,
    width: int,
    present: bool,
    negative_kind: NegativeKind,
    categories: dict[str, Category],
    hard_neighbors: HardNeighborMap,
    seed: int,
    conflicts_by_category: Mapping[str, frozenset[str]] | None = None,
    promptable_category_ids: frozenset[str] | None = None,
) -> tuple[tuple[str, ...], ...]:
    """Enumerate valid target sets for one semantic quota cell.

    Args:
        image (CanonicalImage): Candidate image.
        width (int): One or two requested categories.
        present (bool): Desired source-level status.
        negative_kind (NegativeKind): Requested negative family.
        categories (dict[str, Category]): Canonical categories.
        hard_neighbors (HardNeighborMap): Scored text neighbors.
        seed (int): Deterministic tie-breaking seed.
        conflicts_by_category (Mapping[str, frozenset[str]] | None): Optional
            precomputed semantic exclusions for hard-negative filtering.
        promptable_category_ids (frozenset[str] | None): Optional closed set of
            categories with at least one approved prompt spelling.

    Returns:
        tuple[tuple[str, ...], ...]: Stable pseudo-random target order.
    """
    if present:
        pool: tuple[str, ...] = tuple(
            sorted(
                category_id
                for category_id, state in image.coverage.items()
                if state == Coverage.PRESENT
                and category_id in categories
                and (
                    promptable_category_ids is None
                    or category_id in promptable_category_ids
                )
            )
        )
    elif negative_kind == NegativeKind.HARD:
        pool = eligible_hard_neighbors(
            image,
            categories,
            hard_neighbors,
            conflicts_by_category,
            promptable_category_ids,
        )
    else:
        pool = tuple(
            sorted(
                category_id
                for category_id, state in image.coverage.items()
                if state == Coverage.ABSENT
                and category_id in categories
                and categories[category_id].resolved
                and (
                    promptable_category_ids is None
                    or category_id in promptable_category_ids
                )
            )
        )
    # ``try_emit`` applies the final category-usage/hash ordering using live
    # allocator state.  Sorting here used to perform an immediately discarded
    # O(C log C) hash sort on every attempt, especially costly for LVIS's large
    # confirmed-absent pool.
    return tuple(itertools.combinations(pool, width))


def _choose_family(
    targets: tuple[str, ...],
    categories: dict[str, Category],
    family_counts: dict[PromptFamily, int],
    count_fraction: float = 0.50,
) -> PromptFamily:
    """Choose count/locate while balancing only eligible prompts.

    Args:
        targets (tuple[str, ...]): Requested canonical IDs.
        categories (dict[str, Category]): Canonical category map.
        family_counts (dict[PromptFamily, int]): Realized eligible-family counts.
        count_fraction (float): Target count-family share among eligible rows.

    Returns:
        PromptFamily: Selected wording family.
    """
    if not all(categories[target].countable for target in targets):
        return PromptFamily.LOCATE
    eligible_total: int = sum(family_counts.values())
    if eligible_total == 0:
        return PromptFamily.COUNT if count_fraction > 0.50 else PromptFamily.LOCATE
    if family_counts[PromptFamily.COUNT] < count_fraction * eligible_total:
        return PromptFamily.COUNT
    return PromptFamily.LOCATE


def _surface_usage_key(
    split: Split,
    category_id: str,
    target_present: bool,
    family: PromptFamily,
    surface_form_id: str,
) -> SurfaceUsageKey:
    """Build one balancing-cell key.

    Args:
        split (Split): Corpus split.
        category_id (str): Canonical category ID.
        target_present (bool): Present/absent prompt cell.
        family (PromptFamily): Locate/count wording family.
        surface_form_id (str): Candidate surface form.

    Returns:
        SurfaceUsageKey: Exact balancing key requested by the v3 contract.
    """
    return (
        split.value,
        category_id,
        target_present,
        family.value,
        surface_form_id,
    )


def _ordered_surface_combinations(
    *,
    image: CanonicalImage,
    targets: tuple[str, ...],
    target_present: bool,
    family: PromptFamily,
    lexicon: Mapping[str, tuple[SurfaceForm, ...]],
    surface_usage: Mapping[SurfaceUsageKey, int],
    seed: int,
) -> tuple[tuple[SurfaceForm, ...], ...]:
    """Order lexical combinations by independent per-category underfill.

    Args:
        image (CanonicalImage): Image receiving the prompt.
        targets (tuple[str, ...]): Canonical target IDs.
        target_present (bool): Present/absent prompt cell.
        family (PromptFamily): Selected prompt family.
        lexicon (Mapping[str, tuple[SurfaceForm, ...]]): Closed lexical inventory.
        surface_usage (Mapping[SurfaceUsageKey, int]): Counts shared across the
            complete split.
        seed (int): Global deterministic tie-breaking seed.

    Returns:
        tuple[tuple[SurfaceForm, ...], ...]: Best-balanced combinations first.
    """
    choices: tuple[tuple[SurfaceForm, ...], ...] = tuple(
        eligible_surface_forms(lexicon, target) for target in targets
    )
    combinations: tuple[tuple[SurfaceForm, ...], ...] = tuple(
        itertools.product(*choices)
    )

    def ranking(forms: tuple[SurfaceForm, ...]) -> tuple[object, ...]:
        """Rank one aligned lexical combination.

        Args:
            forms (tuple[SurfaceForm, ...]): Candidate aligned forms.

        Returns:
            tuple[object, ...]: Stable least-used-first ordering key.
        """
        counts: tuple[int, ...] = tuple(
            surface_usage.get(
                _surface_usage_key(
                    image.split,
                    category_id,
                    target_present,
                    family,
                    form.surface_form_id,
                ),
                0,
            )
            for category_id, form in zip(targets, forms, strict=True)
        )
        return (
            max(counts, default=0),
            sum(counts),
            counts,
            _hash_order(
                seed,
                image.physical_id,
                family.value,
                *(form.surface_form_id for form in forms),
            ),
        )

    return tuple(sorted(combinations, key=ranking))


def _canonical_quota_key(record: PromptRecord) -> CanonicalQuotaKey:
    """Return every allocation dimension a lexical rewrite must preserve.

    Args:
        record (PromptRecord): Generated prompt row.

    Returns:
        CanonicalQuotaKey: Split, source, exact targets, status, negative kind,
        and family.
    """
    return (
        record.split,
        record.source_aggregate,
        record.provenance_stratum,
        record.target_category_ids,
        record.target_present,
        record.negative_kind,
        record.family,
    )


def _lexical_pair_cell(record: PromptRecord) -> LexicalPairCell:
    """Return the diagnostic cell represented by a single-target prompt.

    Args:
        record (PromptRecord): Single-target generated prompt.

    Returns:
        LexicalPairCell: Split, category, presence status, and prompt family.

    Raises:
        ValueError: The record is not single-target.
    """
    if len(record.target_category_ids) != 1:
        raise ValueError("lexical diagnostic cells require one canonical target")
    return (
        record.split,
        record.target_category_ids[0],
        record.target_present,
        record.family,
    )


def _group_has_lexical_pair(
    indices: tuple[int, ...],
    records: list[PromptRecord],
) -> bool:
    """Check whether an exact quota group already contains a matched pair.

    Args:
        indices (tuple[int, ...]): Record positions in one canonical quota group.
        records (list[PromptRecord]): Current mutable prompt sequence.

    Returns:
        bool: Whether one semantic identity has at least two distinct forms.
    """
    forms_by_semantic: dict[str, set[tuple[str, ...]]] = {}
    for index in indices:
        record: PromptRecord = records[index]
        forms_by_semantic.setdefault(record.semantic_example_id, set()).add(
            record.target_surface_form_ids
        )
    return any(len(forms) > 1 for forms in forms_by_semantic.values())


def _pair_candidate_for_group(
    indices: tuple[int, ...],
    records: list[PromptRecord],
    image_counts: Mapping[str, int],
    seed: int,
) -> LexicalPairCandidate | None:
    """Choose one deterministic coverage-safe rewrite inside a quota group.

    The donor keeps its lexical form and canonical allocation cell, but moves
    to the anchor image/template. A same-image donor is preferred because it
    also preserves exact per-image counts. Otherwise, only an image with at
    least two prompts may donate, preserving the all-image coverage guarantee.

    Args:
        indices (tuple[int, ...]): Positions sharing one canonical quota key.
        records (list[PromptRecord]): Current mutable prompt rows.
        image_counts (Mapping[str, int]): Current prompt multiplicity by image.
        seed (int): Global deterministic tie-breaking seed.

    Returns:
        LexicalPairCandidate | None: Best safe candidate, if the group contains
        two distinct surface forms.
    """
    indices_by_form: dict[tuple[str, ...], list[int]] = {}
    for index in indices:
        form_ids: tuple[str, ...] = records[index].target_surface_form_ids
        indices_by_form.setdefault(form_ids, []).append(index)
    if len(indices_by_form) < 2:
        return None
    candidates: list[LexicalPairCandidate] = []
    form_pairs: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = tuple(
        itertools.permutations(sorted(indices_by_form), 2)
    )
    for anchor_form, donor_form in form_pairs:
        anchor_indices: list[int] = sorted(
            indices_by_form[anchor_form],
            key=lambda index: _hash_order(
                seed,
                "lexical-anchor",
                records[index].base_example_id,
            ),
        )
        donor_indices: list[int] = sorted(
            indices_by_form[donor_form],
            key=lambda index: (
                -image_counts[records[index].physical_id],
                _hash_order(
                    seed,
                    "lexical-donor",
                    records[index].base_example_id,
                ),
            ),
        )
        donors_by_image: dict[str, list[int]] = {}
        for donor_index in donor_indices:
            donor: PromptRecord = records[donor_index]
            donors_by_image.setdefault(donor.physical_id, []).append(donor_index)
        same_image_pairs: list[tuple[int, int]] = []
        for anchor_index in anchor_indices:
            anchor: PromptRecord = records[anchor_index]
            same_image_donors: list[int] | None = donors_by_image.get(
                anchor.physical_id
            )
            if same_image_donors:
                same_image_pairs.append((anchor_index, same_image_donors[0]))
        if same_image_pairs:
            anchor_index: int
            donor_index: int
            anchor_index, donor_index = min(
                same_image_pairs,
                key=lambda pair: _hash_order(
                    seed,
                    "lexical-same-image-pair",
                    records[pair[0]].base_example_id,
                    records[pair[1]].base_example_id,
                ),
            )
            candidates.append(
                LexicalPairCandidate(
                    anchor_index=anchor_index,
                    donor_index=donor_index,
                    same_image=True,
                    donor_image_count=image_counts[records[donor_index].physical_id],
                    ordering_key=_hash_order(
                        seed,
                        "lexical-pair-candidate",
                        records[anchor_index].base_example_id,
                        records[donor_index].base_example_id,
                    ),
                )
            )
        removable_donors: list[int] = [
            index
            for index in donor_indices
            if image_counts[records[index].physical_id] > 1
        ]
        if removable_donors:
            anchor_index = anchor_indices[0]
            donor_index = removable_donors[0]
            candidates.append(
                LexicalPairCandidate(
                    anchor_index=anchor_index,
                    donor_index=donor_index,
                    same_image=(
                        records[anchor_index].physical_id
                        == records[donor_index].physical_id
                    ),
                    donor_image_count=image_counts[records[donor_index].physical_id],
                    ordering_key=_hash_order(
                        seed,
                        "lexical-pair-candidate",
                        records[anchor_index].base_example_id,
                        records[donor_index].base_example_id,
                    ),
                )
            )
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda candidate: (
            not candidate.same_image,
            -candidate.donor_image_count,
            candidate.ordering_key,
        ),
    )


def _template_index_for_record(record: PromptRecord) -> int:
    """Resolve a generated record's stable family-specific template index.

    Args:
        record (PromptRecord): Generated prompt record.

    Returns:
        int: Zero-based template index.

    Raises:
        ValueError: The record carries an unsupported version or template ID.
    """
    if record.template_set_version != TEMPLATE_SET_VERSION:
        raise ValueError(
            f"unsupported template set for lexical pairing: "
            f"{record.template_set_version}"
        )
    templates: tuple[tuple[str, str], ...] = (
        COUNT_TEMPLATES if record.family == PromptFamily.COUNT else LOCATE_TEMPLATES
    )
    template_ids: tuple[str, ...] = tuple(template_id for template_id, _ in templates)
    try:
        return template_ids.index(record.template_id)
    except ValueError as error:
        raise ValueError(
            f"unknown template ID for lexical pairing: {record.template_id}"
        ) from error


def _rewrite_as_lexical_pair(
    anchor: PromptRecord,
    donor: PromptRecord,
    categories: Mapping[str, Category],
    forms_by_id: Mapping[str, SurfaceForm],
) -> PromptRecord:
    """Move donor wording onto an anchor semantic identity without relabeling.

    Args:
        anchor (PromptRecord): Record whose image/template define the pair.
        donor (PromptRecord): Record whose selected surface forms are retained.
        categories (Mapping[str, Category]): Canonical-category lookup.
        forms_by_id (Mapping[str, SurfaceForm]): Approved surface-form lookup.

    Returns:
        PromptRecord: Rewritten donor sharing the anchor semantic identity.

    Raises:
        ValueError: The records differ in an allocation field or reference an
            unknown/ineligible surface form.
    """
    if _canonical_quota_key(anchor) != _canonical_quota_key(donor):
        raise ValueError("lexical pair rewrite crossed canonical quota cells")
    selected_categories: tuple[Category, ...] = tuple(
        categories[category_id] for category_id in donor.target_category_ids
    )
    selected_forms: tuple[SurfaceForm, ...] = tuple(
        forms_by_id[surface_form_id]
        for surface_form_id in donor.target_surface_form_ids
    )
    if any(
        form.canonical_category_id != category_id
        for category_id, form in zip(
            donor.target_category_ids,
            selected_forms,
            strict=True,
        )
    ):
        raise ValueError("lexical pair surface form targets the wrong category")
    if any(not form.prompt_eligible for form in selected_forms):
        raise ValueError("lexical pair donor uses an ineligible surface form")
    template_index: int = _template_index_for_record(anchor)
    template_id: str
    prompt_text: str
    template_id, prompt_text = render_prompt(
        anchor.family,
        template_index,
        selected_categories,
        selected_forms,
    )
    if template_id != anchor.template_id:
        raise RuntimeError("lexical pair template lookup changed stable ID")
    semantic_id: str = semantic_example_identity(
        anchor.physical_id,
        anchor.target_category_ids,
        anchor.target_present,
        anchor.negative_kind,
        anchor.family,
        anchor.template_id,
        anchor.template_set_version,
    )
    base_id: str = base_example_identity(
        anchor.physical_id,
        prompt_text,
        anchor.target_category_ids,
        donor.target_surface_form_ids,
        anchor.target_present,
        anchor.negative_kind,
        anchor.family,
        anchor.template_id,
        anchor.template_set_version,
        donor.lexicon_version,
    )
    return replace(
        donor,
        base_example_id=base_id,
        semantic_example_id=semantic_id,
        physical_id=anchor.physical_id,
        prompt_text=prompt_text,
        template_set_version=anchor.template_set_version,
        template_id=anchor.template_id,
    )


def ensure_lexical_equivalence_pairs(
    prompts: tuple[PromptRecord, ...],
    canonical_categories: tuple[Category, ...],
    surface_lexicon: Mapping[str, tuple[SurfaceForm, ...]],
    seed: int,
    audit: BuildAudit,
    *,
    require_all: bool = True,
) -> tuple[PromptRecord, ...]:
    """Guarantee matched synonym pairs wherever fixed-budget rewrites permit.

    For every realized ``split x multi-form category x present/absent x
    family`` single-target cell, this pass retains an existing matched pair or
    deterministically creates one. Creation rewires a redundant donor prompt
    within the exact same source/provenance/canonical quota cell to an anchor's
    image and template while retaining the donor's surface form. Therefore no
    row is added, no surface-form count changes, and no image loses its final
    prompt. View expansion subsequently gives both variants identical geometry
    and token labels because they share image, canonical targets, and
    ``semantic_example_id``.

    A cell is feasible when one exact quota group contains two forms and either
    they already share an image or one donor image has another prompt. An
    infeasible realized cell is recorded explicitly rather than weakening any
    corpus invariant.

    Args:
        prompts (tuple[PromptRecord, ...]): Fully allocated prompt rows before
            visual-view expansion.
        canonical_categories (tuple[Category, ...]): Complete vocabulary.
        surface_lexicon (Mapping[str, tuple[SurfaceForm, ...]]): Closed lexical
            inventory used during allocation.
        seed (int): Global deterministic tie-breaking seed.
        audit (BuildAudit): Mutable build diagnostics.
        require_all (bool): Fail closed when a realized lexical cell has no
            coverage-safe within-budget rewrite. Production enables this;
            diagnostic callers may inspect explicit shortfalls instead.

    Returns:
        tuple[PromptRecord, ...]: Stable-ID-sorted prompts with matched pairs.

    Raises:
        ValueError: ``require_all`` is true and at least one realized lexical
            cell cannot be paired without violating a protected invariant.
        RuntimeError: A rewrite changes a protected allocation, surface count,
            image-coverage invariant, total, or creates an identity collision.
    """
    categories: dict[str, Category] = {
        category.category_id: category for category in canonical_categories
    }
    forms_by_id: dict[str, SurfaceForm] = {
        form.surface_form_id: form
        for forms in surface_lexicon.values()
        for form in forms
    }
    multi_form_categories: frozenset[str] = frozenset(
        category_id
        for category_id in categories
        if len(eligible_surface_forms(surface_lexicon, category_id)) > 1
    )
    records: list[PromptRecord] = list(prompts)
    image_counts: Counter[str] = Counter(record.physical_id for record in records)
    groups: dict[CanonicalQuotaKey, list[int]] = {}
    cells: set[LexicalPairCell] = set()
    for index, record in enumerate(records):
        if (
            len(record.target_category_ids) == 1
            and record.target_category_ids[0] in multi_form_categories
        ):
            groups.setdefault(_canonical_quota_key(record), []).append(index)
            cells.add(_lexical_pair_cell(record))
    group_indices: dict[CanonicalQuotaKey, tuple[int, ...]] = {
        key: tuple(indices) for key, indices in groups.items()
    }
    occupied_base_ids: set[str] = {record.base_example_id for record in records}
    shortfall_cells: int = 0
    audit.increment("lexical_pair_cells_requested", len(cells))
    for cell in sorted(
        cells,
        key=lambda value: (
            value[0].value,
            value[1],
            value[2],
            value[3].value,
        ),
    ):
        matching_groups: tuple[tuple[int, ...], ...] = tuple(
            indices
            for key, indices in sorted(
                group_indices.items(),
                key=lambda item: repr(item[0]),
            )
            if len(key[3]) == 1 and (key[0], key[3][0], key[4], key[6]) == cell
        )
        if any(
            _group_has_lexical_pair(indices, records) for indices in matching_groups
        ):
            audit.increment("lexical_pair_cells_achieved")
            audit.increment("lexical_pair_cells_existing")
            continue
        candidates: list[LexicalPairCandidate] = []
        for indices in matching_groups:
            candidate: LexicalPairCandidate | None = _pair_candidate_for_group(
                indices,
                records,
                image_counts,
                seed,
            )
            if candidate is not None:
                candidates.append(candidate)
        if candidates:
            selected: LexicalPairCandidate = min(
                candidates,
                key=lambda candidate: (
                    not candidate.same_image,
                    -candidate.donor_image_count,
                    candidate.ordering_key,
                ),
            )
            anchor: PromptRecord = records[selected.anchor_index]
            donor: PromptRecord = records[selected.donor_index]
            replacement: PromptRecord = _rewrite_as_lexical_pair(
                anchor,
                donor,
                categories,
                forms_by_id,
            )
            if _canonical_quota_key(replacement) != _canonical_quota_key(donor):
                raise RuntimeError("lexical pairing changed a canonical quota cell")
            if replacement.target_surface_form_ids != donor.target_surface_form_ids:
                raise RuntimeError("lexical pairing changed surface-form allocation")
            if (
                replacement.base_example_id in occupied_base_ids
                and replacement.base_example_id != donor.base_example_id
            ):
                raise RuntimeError(
                    "lexical pairing created a duplicate base prompt identity"
                )
            occupied_base_ids.remove(donor.base_example_id)
            occupied_base_ids.add(replacement.base_example_id)
            if donor.physical_id != replacement.physical_id:
                image_counts[donor.physical_id] -= 1
                image_counts[replacement.physical_id] += 1
            records[selected.donor_index] = replacement
            audit.increment("lexical_pair_cells_achieved")
            audit.increment("lexical_pair_cells_rewired")
            continue
        shortfall_cells += 1
        audit.increment("lexical_pair_cells_shortfall")
        audit.warnings.append(
            "lexical-pair shortfall: no coverage-safe pair for "
            f"{cell[0].value}/{cell[1]}/"
            f"{'present' if cell[2] else 'absent'}/{cell[3].value}"
        )
    result: tuple[PromptRecord, ...] = tuple(
        sorted(records, key=lambda record: record.base_example_id)
    )
    if len(result) != len(prompts):
        raise RuntimeError("lexical pairing changed the fixed prompt budget")
    original_images: set[str] = {record.physical_id for record in prompts}
    result_images: set[str] = {record.physical_id for record in result}
    if result_images != original_images:
        raise RuntimeError("lexical pairing changed physical-image coverage")
    if len({record.base_example_id for record in result}) != len(result):
        raise RuntimeError("lexical pairing produced duplicate prompt identities")
    if require_all and shortfall_cells:
        raise ValueError(
            "cannot guarantee lexical-equivalence pairs for every realized "
            f"cell: shortfall={shortfall_cells}"
        )
    return result


def generate_stratum_prompts(
    images: tuple[CanonicalImage, ...],
    canonical_categories: tuple[Category, ...],
    count: int,
    hard_neighbors: HardNeighborMap,
    seed: int,
    audit: BuildAudit,
    provenance_targets: Mapping[str, int] | None = None,
    surface_lexicon: Mapping[str, tuple[SurfaceForm, ...]] | None = None,
    surface_usage: SurfaceUsage | None = None,
    positive_fraction: float = 0.70,
    two_target_fraction: float = 0.40,
    hard_negative_fraction: float = 0.30,
    count_fraction: float = 0.50,
) -> tuple[PromptRecord, ...]:
    """Allocate distinct prompts for one split/source-aggregate stratum.

    The allocator performs an image-coverage pass first, then greedily fills
    the most underfilled semantic quota.  Eligibility shortfalls fall through
    the documented precedence and are recorded rather than mislabeled.

    Args:
        images (tuple[CanonicalImage, ...]): Images from one allocation stratum.
        canonical_categories (tuple[Category, ...]): Complete vocabulary.
        count (int): Requested number of distinct base prompts.
        hard_neighbors (HardNeighborMap): Exact scored text-neighbor ranking.
        seed (int): Deterministic tie-breaking seed.
        audit (BuildAudit): Mutable audit counters/warnings.
        provenance_targets (Mapping[str, int] | None): Optional exact prompt
            allocation by provenance stratum. Semantic quotas are still shared
            across the complete input aggregate.
        surface_lexicon (Mapping[str, tuple[SurfaceForm, ...]] | None): Closed
            lexical inventory. The production inventory is built when omitted.
        surface_usage (SurfaceUsage | None): Mutable split-global usage counts.
            Supplying the same mapping to every source aggregate makes lexical
            balancing independent of allocator call boundaries.
        positive_fraction (float): Target-present prompt share.
        two_target_fraction (float): Two-category share among positives.
        hard_negative_fraction (float): Hard share among negative prompts.
        count_fraction (float): Count-family share among eligible prompts.

    Returns:
        tuple[PromptRecord, ...]: Stable-ID-sorted distinct prompt rows.

    Raises:
        ValueError: The hard image-coverage or total distinct-prompt constraint fails.
    """
    if count < len(images):
        raise ValueError("prompt target cannot cover every image at least once")
    if provenance_targets is not None:
        if sum(provenance_targets.values()) != count:
            raise ValueError("provenance targets must sum to the prompt count")
        image_strata: set[str] = {image.provenance_stratum for image in images}
        if set(provenance_targets) != image_strata:
            raise ValueError("provenance targets must match the image strata")
        for stratum in image_strata:
            image_count: int = sum(
                image.provenance_stratum == stratum for image in images
            )
            if provenance_targets[stratum] < image_count:
                raise ValueError(
                    f"provenance target for {stratum} cannot cover every image"
                )
    categories: dict[str, Category] = {
        category.category_id: category for category in canonical_categories
    }
    lexicon: Mapping[str, tuple[SurfaceForm, ...]] = (
        build_surface_lexicon(canonical_categories)
        if surface_lexicon is None
        else surface_lexicon
    )
    usage: SurfaceUsage = {} if surface_usage is None else surface_usage
    promptable_category_ids: frozenset[str] = frozenset(
        category_id
        for category_id in categories
        if eligible_surface_forms(lexicon, category_id)
    )
    conflicts_by_category: dict[str, frozenset[str]] = {
        category_id: semantic_conflicts(category_id, categories)
        for category_id in categories
    }
    quota: PromptQuota = quota_for_count(
        count,
        positive_fraction=positive_fraction,
        two_target_fraction=two_target_fraction,
        hard_negative_fraction=hard_negative_fraction,
    )
    remaining: dict[str, int] = {
        "present_single": quota.present_single,
        "present_double": quota.present_double,
        "random_negative": quota.random_negative,
        "hard_negative": quota.hard_negative,
    }
    category_usage: dict[str, int] = {category_id: 0 for category_id in categories}
    image_usage: dict[str, int] = {image.physical_id: 0 for image in images}
    # Forced locate prompts for stuff categories are outside the eligible
    # locate/count population and therefore must not bias this 50/50 counter.
    eligible_family_counts: dict[PromptFamily, int] = {
        PromptFamily.LOCATE: 0,
        PromptFamily.COUNT: 0,
    }
    provenance_counts: dict[str, int] = {
        stratum: 0 for stratum in (provenance_targets or {})
    }
    records: dict[str, PromptRecord] = {}
    ordered_images: tuple[CanonicalImage, ...] = tuple(
        sorted(images, key=lambda image: _hash_order(seed, image.physical_id))
    )

    def try_emit(
        image: CanonicalImage,
        cell: str,
        prepared_candidates: tuple[tuple[str, ...], ...] | None = None,
    ) -> bool:
        """Try to emit one unused record for an image/quota cell.

        Args:
            image (CanonicalImage): Candidate physical image.
            cell (str): Semantic quota cell.
            prepared_candidates (tuple[tuple[str, ...], ...] | None): Optional
                candidates already computed by the coverage eligibility pass.

        Returns:
            bool: Whether a distinct prompt was emitted.
        """
        present: bool = cell.startswith("present")
        width: int = 2 if cell == "present_double" else 1
        negative_kind: NegativeKind = (
            NegativeKind.NONE
            if present
            else NegativeKind.HARD if cell == "hard_negative" else NegativeKind.RANDOM
        )
        candidates: tuple[tuple[str, ...], ...] = (
            prepared_candidates
            if prepared_candidates is not None
            else _target_candidates(
                image,
                width,
                present,
                negative_kind,
                categories,
                hard_neighbors,
                seed,
                conflicts_by_category,
                promptable_category_ids,
            )
        )
        if cell == "hard_negative":
            # Each emission gets an independent deterministic pseudo-random
            # ordering over the already filtered top-eight pool.  Category-use
            # balancing here would bias the approved uniform hard draw.
            candidates = tuple(
                sorted(
                    candidates,
                    key=lambda target: _hash_order(
                        seed,
                        image.physical_id,
                        cell,
                        str(image_usage[image.physical_id]),
                        *target,
                    ),
                )
            )
        else:
            candidates = tuple(
                sorted(
                    candidates,
                    key=lambda target: (
                        sum(category_usage[category_id] for category_id in target),
                        _hash_order(seed, image.physical_id, cell, *target),
                    ),
                )
            )
        for targets in candidates:
            count_eligible: bool = all(
                categories[target].countable for target in targets
            )
            family: PromptFamily = _choose_family(
                targets,
                categories,
                eligible_family_counts,
                count_fraction,
            )
            family_options: tuple[PromptFamily, ...] = (
                (family,)
                if not count_eligible
                else (
                    family,
                    (
                        PromptFamily.COUNT
                        if family == PromptFamily.LOCATE
                        else PromptFamily.LOCATE
                    ),
                )
            )
            for family_option in family_options:
                template_count: int = 8
                start_index: int = (
                    int(_hash_order(seed, image.physical_id, cell, *targets)[:8], 16)
                    % template_count
                )
                surface_combinations: tuple[tuple[SurfaceForm, ...], ...] = (
                    _ordered_surface_combinations(
                        image=image,
                        targets=targets,
                        target_present=present,
                        family=family_option,
                        lexicon=lexicon,
                        surface_usage=usage,
                        seed=seed,
                    )
                )
                for selected_forms in surface_combinations:
                    surface_form_ids: tuple[str, ...] = tuple(
                        form.surface_form_id for form in selected_forms
                    )
                    for offset in range(template_count):
                        template_id: str
                        prompt_text: str
                        template_id, prompt_text = render_prompt(
                            family_option,
                            start_index + offset,
                            tuple(categories[target] for target in targets),
                            selected_forms,
                        )
                        semantic_id: str = semantic_example_identity(
                            image.physical_id,
                            targets,
                            present,
                            negative_kind,
                            family_option,
                            template_id,
                            TEMPLATE_SET_VERSION,
                        )
                        base_id: str = base_example_identity(
                            image.physical_id,
                            prompt_text,
                            targets,
                            surface_form_ids,
                            present,
                            negative_kind,
                            family_option,
                            template_id,
                            TEMPLATE_SET_VERSION,
                            LEXICON_VERSION,
                        )
                        if base_id in records:
                            continue
                        records[base_id] = PromptRecord(
                            base_example_id=base_id,
                            physical_id=image.physical_id,
                            split=image.split,
                            prompt_text=prompt_text,
                            family=family_option,
                            template_set_version=TEMPLATE_SET_VERSION,
                            template_id=template_id,
                            target_category_ids=targets,
                            target_present=present,
                            negative_kind=negative_kind,
                            source_aggregate=image.source_aggregate,
                            provenance_stratum=image.provenance_stratum,
                            semantic_example_id=semantic_id,
                            lexicon_version=LEXICON_VERSION,
                            target_surface_form_ids=surface_form_ids,
                        )
                        for target, form in zip(targets, selected_forms, strict=True):
                            category_usage[target] += 1
                            key: SurfaceUsageKey = _surface_usage_key(
                                image.split,
                                target,
                                present,
                                family_option,
                                form.surface_form_id,
                            )
                            usage[key] = usage.get(key, 0) + 1
                        image_usage[image.physical_id] += 1
                        if count_eligible:
                            eligible_family_counts[family_option] += 1
                        if provenance_targets is not None:
                            provenance_counts[image.provenance_stratum] += 1
                        remaining[cell] = max(0, remaining[cell] - 1)
                        return True
        return False

    cells: tuple[str, ...] = (
        "present_single",
        "present_double",
        "hard_negative",
        "random_negative",
    )
    for image in ordered_images:
        compatible: list[tuple[str, tuple[tuple[str, ...], ...]]] = []
        for cell in cells:
            present: bool = cell.startswith("present")
            width: int = 2 if cell == "present_double" else 1
            negative_kind: NegativeKind = (
                NegativeKind.HARD if cell == "hard_negative" else NegativeKind.RANDOM
            )
            prepared: tuple[tuple[str, ...], ...] = _target_candidates(
                image,
                width,
                present,
                negative_kind,
                categories,
                hard_neighbors,
                seed,
                conflicts_by_category,
                promptable_category_ids,
            )
            if prepared:
                compatible.append((cell, prepared))
        compatible.sort(key=lambda item: (-remaining[item[0]], cells.index(item[0])))
        if not any(try_emit(image, cell, prepared) for cell, prepared in compatible):
            raise ValueError(
                f"cannot generate a valid coverage prompt for {image.physical_id}"
            )
    stalled_rounds: int = 0
    round_index: int = 0
    while len(records) < count:
        made_progress: bool = False
        # Prompt counts are only a few rounds per image in the production
        # corpus. Sorting once per round preserves least-used-image fairness
        # without the prohibitive O(prompts * images log images) old loop.
        image_order: list[CanonicalImage] = sorted(
            ordered_images,
            key=lambda image: (
                image_usage[image.physical_id],
                _hash_order(seed, "round", str(round_index), image.physical_id),
            ),
        )
        for image in image_order:
            if len(records) >= count:
                break
            if (
                provenance_targets is not None
                and provenance_counts[image.provenance_stratum]
                >= provenance_targets[image.provenance_stratum]
            ):
                continue
            requested_cells: list[str] = sorted(
                cells,
                key=lambda cell: (-remaining[cell], cells.index(cell)),
            )
            if remaining["hard_negative"] > 0:
                requested_cells = [
                    "hard_negative",
                    *[cell for cell in requested_cells if cell != "hard_negative"],
                ]
            for cell in requested_cells:
                if remaining[cell] <= 0 and any(
                    value > 0 for value in remaining.values()
                ):
                    continue
                if try_emit(image, cell):
                    made_progress = True
                    break
        if not made_progress:
            stalled_rounds += 1
            if stalled_rounds > 1:
                raise ValueError(
                    f"distinct prompt space exhausted at {len(records)}/{count} records"
                )
            # A hard-negative shortfall truthfully falls back to random.
            if remaining["hard_negative"] > 0:
                shortfall: int = remaining["hard_negative"]
                remaining["hard_negative"] = 0
                remaining["random_negative"] += shortfall
                audit.warnings.append(
                    f"hard-negative shortfall: reassigned {shortfall} slots to random"
                )
                audit.increment("hard_negative_shortfall", shortfall)
        round_index += 1
    for cell, residual in remaining.items():
        if residual > 0:
            audit.warnings.append(f"quota shortfall {cell}: {residual}")
    return tuple(sorted(records.values(), key=lambda record: record.base_example_id))
