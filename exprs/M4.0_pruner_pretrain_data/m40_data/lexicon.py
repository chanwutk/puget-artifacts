# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Versioned prompt surface forms separated from semantic categories."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256

from .records import Category, SurfaceForm

# Every corpus row binds this exact inventory version into its identity.
LEXICON_VERSION: str = "m4.0-lexicon-v1"

# Approved lexical variants.  The tuple order is policy, not randomization;
# generation balances the eligible rows independently within each stratum.
_APPROVED_FORMS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "bicycle": (
        ("bicycle", "bicycles", "canonical_display_name"),
        ("bike", "bikes", "approved_surface_alias"),
    ),
    "person": (
        ("person", "people", "canonical_display_name"),
        ("pedestrian", "pedestrians", "approved_surface_alias"),
    ),
    "motorcycle": (("motorcycle", "motorcycles", "canonical_display_name"),),
}

# ``motor`` is an ambiguous LVIS category, not approved shorthand for motorcycle.
_EXCLUDED_CANONICAL_NAMES: frozenset[str] = frozenset({"motor"})


def _normalized_name(value: str) -> str:
    """Normalize a category display name for closed policy lookup.

    Args:
        value (str): Category display name.

    Returns:
        str: Lowercase, whitespace-normalized name.
    """
    return " ".join(value.casefold().replace("_", " ").split())


def surface_form_identity(
    canonical_category_id: str,
    singular: str,
    plural: str,
    provenance: str,
    prompt_eligible: bool,
    *,
    lexicon_version: str = LEXICON_VERSION,
) -> str:
    """Derive a stable ID from every immutable surface-form field.

    Args:
        canonical_category_id (str): Canonical category receiving supervision.
        singular (str): Frozen singular wording.
        plural (str): Frozen plural wording.
        provenance (str): Origin of the approved wording.
        prompt_eligible (bool): Whether generation may select the form.
        lexicon_version (str): Complete lexicon version.

    Returns:
        str: ``form_``-prefixed content identifier.

    Raises:
        ValueError: A required identity field is empty.
    """
    fields: tuple[str, ...] = (
        lexicon_version,
        canonical_category_id,
        singular,
        plural,
        provenance,
    )
    if any(not field for field in fields):
        raise ValueError("surface-form identity fields must be non-empty")
    payload: str = "\0".join((*fields, str(int(prompt_eligible))))
    return f"form_{sha256(payload.encode('utf-8')).hexdigest()[:20]}"


def _surface_form(
    category: Category,
    singular: str,
    plural: str,
    provenance: str,
    prompt_eligible: bool,
    lexicon_version: str,
) -> SurfaceForm:
    """Construct one internally consistent surface-form row.

    Args:
        category (Category): Canonical semantic category.
        singular (str): Frozen singular wording.
        plural (str): Frozen plural wording.
        provenance (str): Origin of the wording.
        prompt_eligible (bool): Whether prompt generation may use it.
        lexicon_version (str): Complete lexicon version.

    Returns:
        SurfaceForm: Typed surface-form record.
    """
    surface_form_id: str = surface_form_identity(
        category.category_id,
        singular,
        plural,
        provenance,
        prompt_eligible,
        lexicon_version=lexicon_version,
    )
    return SurfaceForm(
        surface_form_id=surface_form_id,
        canonical_category_id=category.category_id,
        singular=singular,
        plural=plural,
        provenance=provenance,
        prompt_eligible=prompt_eligible,
        lexicon_version=lexicon_version,
    )


def build_surface_lexicon(
    categories: tuple[Category, ...],
    *,
    lexicon_version: str = LEXICON_VERSION,
) -> dict[str, tuple[SurfaceForm, ...]]:
    """Build the closed surface-form inventory nested by canonical category.

    Most categories retain exactly their canonical display form.  Bicycle and
    person receive the two explicitly approved alternatives, motorcycle keeps
    only its full spelling, and the distinct raw ``motor`` category is retained
    as an ineligible audit row rather than silently relabeled.

    Args:
        categories (tuple[Category, ...]): Complete canonical vocabulary.
        lexicon_version (str): Required current inventory version.

    Returns:
        dict[str, tuple[SurfaceForm, ...]]: Stable category-ID-keyed inventory.

    Raises:
        ValueError: The version is unsupported, a category ID is duplicated, or
            a canonical display form is empty.
    """
    if lexicon_version != LEXICON_VERSION:
        raise ValueError(
            "unsupported M4.0 lexicon version: "
            f"required={LEXICON_VERSION} actual={lexicon_version}"
        )
    category_ids: tuple[str, ...] = tuple(
        category.category_id for category in categories
    )
    if len(set(category_ids)) != len(category_ids):
        raise ValueError("duplicate canonical category ID in surface lexicon")

    result: dict[str, tuple[SurfaceForm, ...]] = {}
    for category in sorted(categories, key=lambda item: item.category_id):
        canonical_name: str = _normalized_name(category.display_name)
        if not canonical_name or not category.plural_name:
            raise ValueError(f"category lacks prompt wording: {category.category_id}")
        approved: tuple[tuple[str, str, str], ...] | None = _APPROVED_FORMS.get(
            canonical_name
        )
        if approved is not None:
            forms: tuple[SurfaceForm, ...] = tuple(
                _surface_form(
                    category,
                    singular,
                    plural,
                    provenance,
                    True,
                    lexicon_version,
                )
                for singular, plural, provenance in approved
            )
        else:
            prompt_eligible: bool = canonical_name not in _EXCLUDED_CANONICAL_NAMES
            provenance: str = (
                "canonical_display_name"
                if prompt_eligible
                else "excluded_ambiguous_surface"
            )
            forms = (
                _surface_form(
                    category,
                    category.display_name,
                    category.plural_name,
                    provenance,
                    prompt_eligible,
                    lexicon_version,
                ),
            )
        result[category.category_id] = forms
    return result


def eligible_surface_forms(
    lexicon: Mapping[str, tuple[SurfaceForm, ...]],
    canonical_category_id: str,
) -> tuple[SurfaceForm, ...]:
    """Return prompt-eligible forms for one canonical category.

    Args:
        lexicon (Mapping[str, tuple[SurfaceForm, ...]]): Nested inventory.
        canonical_category_id (str): Requested canonical category.

    Returns:
        tuple[SurfaceForm, ...]: Eligible forms in stable inventory order.

    Raises:
        KeyError: The canonical category is absent from the inventory.
        ValueError: A row is assigned to the wrong category or wrong version.
    """
    rows: tuple[SurfaceForm, ...] = lexicon[canonical_category_id]
    for row in rows:
        if row.canonical_category_id != canonical_category_id:
            raise ValueError("surface-form row is nested under the wrong category")
        if row.lexicon_version != LEXICON_VERSION:
            raise ValueError(f"unsupported surface-form lexicon: {row.lexicon_version}")
    return tuple(row for row in rows if row.prompt_eligible)


def flatten_surface_lexicon(
    lexicon: Mapping[str, tuple[SurfaceForm, ...]],
) -> tuple[SurfaceForm, ...]:
    """Flatten a nested lexicon into stable publication order.

    Args:
        lexicon (Mapping[str, tuple[SurfaceForm, ...]]): Nested inventory.

    Returns:
        tuple[SurfaceForm, ...]: Rows ordered by category and surface-form ID.
    """
    rows: tuple[SurfaceForm, ...] = tuple(
        row for category_rows in lexicon.values() for row in category_rows
    )
    return tuple(
        sorted(
            rows,
            key=lambda row: (row.canonical_category_id, row.surface_form_id),
        )
    )
