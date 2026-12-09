# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Assign localized and balanced all-category as-is views."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import replace

from .schema import RosterRow, TEMPORAL_ONLY_CATEGORIES

# This public seed makes no-temporal sampling stable across input order/rebuilds.
NO_TEMPORAL_SAMPLE_SEED: bytes = b"m632-no-temporal-balance-v1\0"


def _no_temporal_rank(row: RosterRow) -> tuple[bytes, str]:
    """Return the deterministic sampling rank for one no-temporal row.

    Args:
        row (RosterRow): Eligible no-temporal context.

    Returns:
        tuple[bytes, str]: Seeded digest and context-ID tie break.
    """
    context_id: str = row.m720.identity.context_id
    digest: bytes = hashlib.sha256(
        NO_TEMPORAL_SAMPLE_SEED + context_id.encode("utf-8")
    ).digest()
    return digest, context_id


def compute_view_diagnostics(
    rows: Sequence[RosterRow], *, no_temporal_available: int
) -> dict[str, dict[str, int]]:
    """Recompute and validate diagnostics from final assigned rows.

    The pre-sampling ``no_temporal`` inventory is the only value that cannot be
    recovered from the published rows. Every membership and selected-count
    field is derived here so the artifact publisher can reject stale or
    caller-fabricated diagnostics.

    Args:
        rows (Sequence[RosterRow]): Final balanced rows with assigned views.
        no_temporal_available (int): Eligible pre-sampling ``no_temporal`` count.

    Returns:
        dict[str, dict[str, int]]: Canonical view diagnostics.

    Raises:
        ValueError: View flags, balance, or the available inventory is invalid.
    """
    localized: int = sum(row.route.category in TEMPORAL_ONLY_CATEGORIES for row in rows)
    other_temporal: int = sum(row.route.category == "other_temporal" for row in rows)
    no_temporal_selected: int = sum(row.route.category == "no_temporal" for row in rows)
    if localized + other_temporal + no_temporal_selected != len(rows):
        raise ValueError("assigned roster contains an unsupported category")
    if any(
        row.temporal_s
        or row.temporal_l
        or row.all_s
        or row.all_l
        or not row.all_as_is
        or row.temporal_as_is != (row.route.category in TEMPORAL_ONLY_CATEGORIES)
        for row in rows
    ):
        raise ValueError("assigned roster view flags differ from category policy")
    if other_temporal + no_temporal_selected != localized:
        raise ValueError("assigned roster is not balanced by temporal category")
    if (
        type(no_temporal_available) is not int
        or no_temporal_available < no_temporal_selected
    ):
        raise ValueError("available no_temporal inventory is invalid")
    return {
        "all": {
            "snapshot_complete": 0,
            "small_views_available": 0,
            "eligible_contexts": len(rows),
            "small_contexts": 0,
            "small_videos": 0,
            "target": 20_000,
            "localized_contexts": localized,
            "other_temporal_contexts": other_temporal,
            "no_temporal_available": no_temporal_available,
            "no_temporal_selected": no_temporal_selected,
        },
        "temporal_only": {
            "snapshot_complete": 0,
            "small_views_available": 0,
            "eligible_contexts": localized,
            "small_contexts": 0,
            "small_videos": 0,
            "target": 20_000,
        },
    }


def assign_views(
    rows: Sequence[RosterRow],
    *,
    previous_replay_ids: frozenset[str] = frozenset(),
) -> tuple[tuple[RosterRow, ...], dict[str, dict[str, int]]]:
    """Keep all localized/other-temporal rows and balance with no-temporal rows.

    Args:
        rows (Sequence[RosterRow]): Eligible rows before no-temporal sampling.
        previous_replay_ids (frozenset[str]): Previous replay membership to
            retain when still eligible; additional rows use the same hash seed.

    Returns:
        tuple[tuple[RosterRow, ...], dict[str, dict[str, int]]]: Sorted rows and
        compact diagnostics for the manifest.

    Raises:
        ValueError: Categories are unsupported or cannot form an exactly
            balanced all-category view.
    """
    localized: list[RosterRow] = [
        row for row in rows if row.route.category in TEMPORAL_ONLY_CATEGORIES
    ]
    other_temporal: list[RosterRow] = [
        row for row in rows if row.route.category == "other_temporal"
    ]
    no_temporal: list[RosterRow] = [
        row for row in rows if row.route.category == "no_temporal"
    ]
    if len(localized) + len(other_temporal) + len(no_temporal) != len(rows):
        raise ValueError("eligible roster contains an unsupported category")
    if len(other_temporal) > len(localized):
        raise ValueError("other_temporal inventory exceeds localized inventory")
    no_temporal_target: int = len(localized) - len(other_temporal)
    if len(no_temporal) < no_temporal_target:
        raise ValueError("no_temporal inventory cannot complete the balanced view")
    retained_no_temporal: list[RosterRow] = [
        row
        for row in no_temporal
        if row.m720.identity.context_id in previous_replay_ids
    ]
    if len(retained_no_temporal) > no_temporal_target:
        raise ValueError("eligible previous replay exceeds the balanced view")
    additional_no_temporal: list[RosterRow] = sorted(
        (
            row
            for row in no_temporal
            if row.m720.identity.context_id not in previous_replay_ids
        ),
        key=_no_temporal_rank,
    )[: no_temporal_target - len(retained_no_temporal)]
    selected_no_temporal: list[RosterRow] = [
        *retained_no_temporal,
        *additional_no_temporal,
    ]
    selected: list[RosterRow] = [
        *(row.with_as_is_views(temporal=True) for row in localized),
        *(row.with_as_is_views(temporal=False) for row in other_temporal),
        *(row.with_as_is_views(temporal=False) for row in selected_no_temporal),
    ]
    assigned: tuple[RosterRow, ...] = tuple(
        sorted(selected, key=lambda item: item.m720.identity.context_id)
    )
    diagnostics: dict[str, dict[str, int]] = compute_view_diagnostics(
        assigned, no_temporal_available=len(no_temporal)
    )
    return assigned, diagnostics


def compute_validation_view_diagnostics(
    rows: Sequence[RosterRow], *, no_temporal_available: int
) -> dict[str, dict[str, int]]:
    """Validate and describe a balanced held-out ``temporal_s``/``all_s`` set.

    Args:
        rows (Sequence[RosterRow]): Assigned validation-core rows.
        no_temporal_available (int): Eligible pre-sampling ``no_temporal`` count.

    Returns:
        dict[str, dict[str, int]]: Canonical held-out view diagnostics.

    Raises:
        ValueError: View flags or balance differ from validation policy.
    """
    localized: int = sum(row.route.category in TEMPORAL_ONLY_CATEGORIES for row in rows)
    other_temporal: int = sum(row.route.category == "other_temporal" for row in rows)
    no_temporal_selected: int = sum(row.route.category == "no_temporal" for row in rows)
    if any(
        row.temporal_s != (row.route.category in TEMPORAL_ONLY_CATEGORIES)
        or not row.all_s
        or row.temporal_l
        or row.all_l
        or row.temporal_as_is
        or row.all_as_is
        for row in rows
    ):
        raise ValueError("assigned validation roster has incorrect view flags")
    if other_temporal + no_temporal_selected != localized:
        raise ValueError("assigned validation roster is not category-balanced")
    if (
        type(no_temporal_available) is not int
        or no_temporal_available < no_temporal_selected
    ):
        raise ValueError("available validation no_temporal inventory is invalid")
    return {
        "all": {
            "snapshot_complete": 0,
            "small_views_available": 1,
            "eligible_contexts": len(rows),
            "small_contexts": len(rows),
            "small_videos": len({row.m720.identity.physical_video_id for row in rows}),
            "target": 5_000,
            "localized_contexts": localized,
            "other_temporal_contexts": other_temporal,
            "no_temporal_available": no_temporal_available,
            "no_temporal_selected": no_temporal_selected,
        },
        "temporal_only": {
            "snapshot_complete": 0,
            "small_views_available": 1,
            "eligible_contexts": localized,
            "small_contexts": localized,
            "small_videos": len(
                {row.m720.identity.physical_video_id for row in rows if row.temporal_s}
            ),
            "target": 5_000,
        },
    }


def assign_validation_views(
    rows: Sequence[RosterRow],
) -> tuple[tuple[RosterRow, ...], dict[str, dict[str, int]]]:
    """Reuse balanced sampling while publishing canonical small-view flags.

    Args:
        rows (Sequence[RosterRow]): Eligible validation-core rows.

    Returns:
        tuple[tuple[RosterRow, ...], dict[str, dict[str, int]]]: Assigned rows
            and canonical diagnostics.
    """
    as_is_rows: tuple[RosterRow, ...]
    as_is_diagnostics: dict[str, dict[str, int]]
    as_is_rows, as_is_diagnostics = assign_views(rows)
    assigned: tuple[RosterRow, ...] = tuple(
        replace(
            row,
            temporal_s=row.temporal_as_is,
            all_s=True,
            temporal_as_is=False,
            all_as_is=False,
        )
        for row in as_is_rows
    )
    diagnostics: dict[str, dict[str, int]] = compute_validation_view_diagnostics(
        assigned,
        no_temporal_available=as_is_diagnostics["all"]["no_temporal_available"],
    )
    return assigned, diagnostics
