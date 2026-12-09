# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Versioned M4.0 locate/count prompt templates and rendering."""

from __future__ import annotations

from .lexicon import LEXICON_VERSION
from .records import Category, PromptFamily, SurfaceForm

TEMPLATE_SET_VERSION: str = "m4.0-prompts-v2"

# Verbatim locate wording retained from M1.7, with new stable M4.0 IDs.
LOCATE_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("m40_locate_0", "Locate {target} in the image."),
    ("m40_locate_1", "Locate {target} in this image."),
    ("m40_locate_2", "Find {target} in the image."),
    ("m40_locate_3", "Where {verb_be} {target} in the image?"),
    ("m40_locate_4", "Where {verb_be} {target}?"),
    ("m40_locate_5", "Show me {target} in the image."),
    ("m40_locate_6", "Point out {target}."),
    ("m40_locate_7", "Locate {plural_target} in the image."),
)

# The eight unique rendered count patterns from M1.7's nominal twelve.
COUNT_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("m40_count_0", "How many {plural_target} are in this image?"),
    ("m40_count_1", "How many {plural_target} are in the image?"),
    ("m40_count_2", "Count the number of {plural_target}."),
    ("m40_count_3", "Count the {plural_target} in the image."),
    ("m40_count_4", "Count all {plural_target} in this image."),
    ("m40_count_5", "What is the total count of {plural_target}?"),
    ("m40_count_6", "How many {plural_target} can you see?"),
    ("m40_count_7", "How many {plural_target} are there in the image?"),
)


def _join(parts: tuple[str, ...]) -> str:
    """Join one or two category phrases with natural conjunction.

    Args:
        parts (tuple[str, ...]): One or two rendered category phrases.

    Returns:
        str: Joined phrase.

    Raises:
        ValueError: The target width is outside the M4.0 contract.
    """
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    raise ValueError("M4.0 prompts require one or two target categories")


def render_prompt(
    family: PromptFamily,
    template_index: int,
    categories: tuple[Category, ...],
    surface_forms: tuple[SurfaceForm, ...] | None = None,
) -> tuple[str, str]:
    """Render one prompt and return its stable template ID.

    Args:
        family (PromptFamily): Locate or count wording.
        template_index (int): Deterministic template selector.
        categories (tuple[Category, ...]): One or two ID-sorted categories.
        surface_forms (tuple[SurfaceForm, ...] | None): Optional forms aligned
            positionally with ``categories``. Omitting them preserves canonical
            category wording for legacy callers.

    Returns:
        tuple[str, str]: Template ID and final prompt text.

    Raises:
        ValueError: Count wording is requested for a stuff/unknown category, or
            supplied surface forms are not eligible and positionally aligned.
    """
    if len(categories) not in (1, 2):
        raise ValueError("M4.0 prompts require one or two categories")
    category_ids: tuple[str, ...] = tuple(
        category.category_id for category in categories
    )
    if len(set(category_ids)) != len(category_ids):
        raise ValueError("M4.0 prompts require distinct canonical categories")
    rendering_rows: tuple[tuple[Category, str, str], ...]
    if surface_forms is None:
        rendering_rows = tuple(
            (category, category.display_name, category.plural_name)
            for category in categories
        )
    else:
        if len(surface_forms) != len(categories):
            raise ValueError("surface forms must align one-to-one with categories")
        paired_rows: list[tuple[Category, str, str]] = []
        for category, surface_form in zip(categories, surface_forms, strict=True):
            if surface_form.canonical_category_id != category.category_id:
                raise ValueError(
                    "surface form does not match its aligned canonical category"
                )
            if not surface_form.prompt_eligible:
                raise ValueError("cannot render a prompt-ineligible surface form")
            if surface_form.lexicon_version != LEXICON_VERSION:
                raise ValueError(
                    "cannot render an unsupported surface-form lexicon: "
                    f"{surface_form.lexicon_version}"
                )
            paired_rows.append((category, surface_form.singular, surface_form.plural))
        rendering_rows = tuple(paired_rows)
    ordered_rows: tuple[tuple[Category, str, str], ...] = tuple(
        sorted(rendering_rows, key=lambda row: row[0].category_id)
    )
    ordered: tuple[Category, ...] = tuple(row[0] for row in ordered_rows)
    plural_target: str = _join(tuple(row[2] for row in ordered_rows))
    locate_parts: tuple[str, ...] = tuple(
        plural if category.countable else singular
        for category, singular, plural in ordered_rows
    )
    target: str = _join(tuple(f"the {part}" for part in locate_parts))
    verb_be: str = (
        "are"
        if len(ordered) == 2 or all(category.countable for category in ordered)
        else "is"
    )
    if family == PromptFamily.COUNT:
        if not all(category.countable for category in ordered):
            raise ValueError("count prompts require every target to be countable")
        template_id: str
        template: str
        template_id, template = COUNT_TEMPLATES[template_index % len(COUNT_TEMPLATES)]
    else:
        template_id, template = LOCATE_TEMPLATES[template_index % len(LOCATE_TEMPLATES)]
    rendered: str = template.format(
        target=target,
        plural_target=plural_target,
        verb_be=verb_be,
    )
    return template_id, rendered


def assert_unique_renderings(
    categories: tuple[Category, ...],
    surface_forms: tuple[SurfaceForm, ...] | None = None,
) -> None:
    """Verify each family has no duplicate rendered strings for one target.

    Args:
        categories (tuple[Category, ...]): Representative one/two-category target.
        surface_forms (tuple[SurfaceForm, ...] | None): Optional forms aligned
            positionally with ``categories``.

    Returns:
        None.

    Raises:
        ValueError: A template family contains duplicate rendered text.
    """
    for family, templates in (
        (PromptFamily.LOCATE, LOCATE_TEMPLATES),
        (PromptFamily.COUNT, COUNT_TEMPLATES),
    ):
        if family == PromptFamily.COUNT and not all(
            category.countable for category in categories
        ):
            continue
        rendered: tuple[str, ...] = tuple(
            render_prompt(family, index, categories, surface_forms)[1]
            for index in range(len(templates))
        )
        if len(set(rendered)) != len(rendered):
            raise ValueError(f"duplicate {family.value} template rendering")
