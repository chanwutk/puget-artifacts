# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Lightweight declared-geometry identities for one M6.3.3 label view."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from m634.labels import LabelView
from m634.schema import SPATIAL_VIEWS, SpatialView


@dataclass(frozen=True)
class ViewPopulation:
    """Ordered example identities and their base-context membership.

    Attributes:
        example_ids (tuple[str, ...]): Unique geometry-specific cache keys.
        context_ids (tuple[str, ...]): Base context aligned with each example.
        spatial_views (tuple[SpatialView, ...]): Geometry aligned with each example.
        base_context_ids (tuple[str, ...]): Unique contexts in first-seen order.
    """

    example_ids: tuple[str, ...]
    context_ids: tuple[str, ...]
    spatial_views: tuple[SpatialView, ...]
    base_context_ids: tuple[str, ...]


def view_population(labels: LabelView) -> ViewPopulation:
    """Project and verify the declared examples for every base context.

    An explicit ``spatial_views`` manifest field selects an ablation's geometry.
    V2 declares both ordinary views; legacy bundles without this field still
    require both.

    Args:
        labels (LabelView): Authenticated M6.3.3 selected view.

    Returns:
        ViewPopulation: Lightweight identities without decoding target masks.

    Raises:
        RuntimeError: Declared views are invalid, or a context repeats or lacks
            a declared geometry.
    """
    declared_views: object = labels.bundle.manifest.get(
        "spatial_views", list(SPATIAL_VIEWS)
    )
    if (
        not isinstance(declared_views, list)
        or not declared_views
        or any(
            not isinstance(view, str) or view not in SPATIAL_VIEWS
            for view in declared_views
        )
        or len(set(declared_views)) != len(declared_views)
    ):
        raise RuntimeError("label manifest spatial views are invalid")
    expected_views: set[SpatialView] = set(cast(list[SpatialView], declared_views))
    context_ids: tuple[str, ...] = tuple(
        labels.bundle.rows.context_ids[index] for index in labels.source_indices
    )
    spatial_views: tuple[SpatialView, ...] = tuple(
        cast(SpatialView, labels.bundle.rows.spatial_views[index])
        for index in labels.source_indices
    )
    if not labels.example_ids or not (
        len(labels.example_ids) == len(context_ids) == len(spatial_views)
    ):
        raise RuntimeError("selected label identities are misaligned")

    context_views: dict[str, set[SpatialView]] = {}
    context_counts: dict[str, int] = {}
    for context_id, spatial_view in zip(context_ids, spatial_views, strict=True):
        if spatial_view not in SPATIAL_VIEWS:
            raise RuntimeError("selected label spatial view is unsupported")
        context_views.setdefault(context_id, set()).add(spatial_view)
        context_counts[context_id] = context_counts.get(context_id, 0) + 1
    if any(views != expected_views for views in context_views.values()) or any(
        count != len(expected_views) for count in context_counts.values()
    ):
        raise RuntimeError(
            "each validation context must contain exactly the declared spatial views"
        )
    return ViewPopulation(
        example_ids=labels.example_ids,
        context_ids=context_ids,
        spatial_views=spatial_views,
        base_context_ids=tuple(context_views),
    )
