# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end orchestration over normalized canonical image records."""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Mapping

from .config import (
    BuildConfig,
    CORPUS_SCHEMA_VERSION,
    NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION,
)
from .lexicon import build_surface_lexicon
from .mask_identity import mask_source_identity
from .neighbors import HardNeighborMap
from .prompts import (
    ensure_lexical_equivalence_pairs,
    generate_stratum_prompts,
    SurfaceUsage,
)
from .publish import publish_corpus
from .records import (
    BuildAudit,
    CanonicalImage,
    PromptRecord,
    Split,
    SurfaceForm,
    ViewRecord,
)
from .taxonomy import Taxonomy
from .views import assign_training_repeats, expand_views


def _view_worker_count() -> int:
    """Choose bounded view-expansion parallelism from the job allocation.

    ``M40_VIEW_WORKERS`` is an execution-only override and therefore does not
    enter the corpus identity.  Local/test runs default to one process, while
    SLURM builds use at most eight workers to bound decoded-mask memory.

    Returns:
        int: Positive view worker count.

    Raises:
        ValueError: An explicit worker override is not positive.
    """
    override: str | None = os.environ.get("M40_VIEW_WORKERS")
    if override is not None:
        workers: int = int(override)
        if workers <= 0:
            raise ValueError("M40_VIEW_WORKERS must be positive")
        return workers
    slurm_cpus: str | None = os.environ.get("SLURM_CPUS_PER_TASK")
    return min(8, max(1, int(slurm_cpus))) if slurm_cpus is not None else 1


def _apportion_with_coverage(
    total: int,
    groups: Mapping[str, tuple[CanonicalImage, ...]],
) -> dict[str, int]:
    """Allocate totals proportional to image counts with one-prompt coverage.

    Args:
        total (int): Total prompt slots.
        groups (Mapping[str, tuple[CanonicalImage, ...]]): Disjoint image strata.

    Returns:
        dict[str, int]: Exact integer allocation summing to ``total``.

    Raises:
        ValueError: Total cannot cover every image.
    """
    image_total: int = sum(len(images) for images in groups.values())
    if total < image_total:
        raise ValueError(f"{total} prompts cannot cover {image_total} images")
    allocation: dict[str, int] = {name: len(images) for name, images in groups.items()}
    residual: int = total - image_total
    if residual == 0 or image_total == 0:
        return allocation
    exact: dict[str, float] = {
        name: residual * len(images) / image_total for name, images in groups.items()
    }
    for name in sorted(groups):
        allocation[name] += int(exact[name])
    assigned: int = sum(allocation.values())
    remainder_order: list[str] = sorted(
        groups,
        key=lambda name: (-(exact[name] - int(exact[name])), name),
    )
    for name in remainder_order[: total - assigned]:
        allocation[name] += 1
    return allocation


def allocate_split_counts(
    images: tuple[CanonicalImage, ...],
    total: int,
    high_resolution_fraction: float = 0.25,
) -> dict[str, int]:
    """Allocate split prompt counts across aggregate and provenance strata.

    Args:
        images (tuple[CanonicalImage, ...]): One split's admitted images.
        total (int): Requested distinct prompts.
        high_resolution_fraction (float): Broad/high-resolution target.

    Returns:
        dict[str, int]: Count by ``aggregate/provenance`` group key.

    Raises:
        ValueError: A hard image-coverage constraint cannot fit.
    """
    grouped: dict[str, list[CanonicalImage]] = defaultdict(list)
    for image in images:
        grouped[f"{image.source_aggregate}/{image.provenance_stratum}"].append(image)
    frozen_groups: dict[str, tuple[CanonicalImage, ...]] = {
        name: tuple(values) for name, values in grouped.items()
    }
    # Reserve image coverage before applying the best-effort 25% aggregate aim.
    allocation: dict[str, int] = _apportion_with_coverage(total, frozen_groups)
    high_keys: tuple[str, ...] = tuple(
        name for name in allocation if name.startswith("high_resolution/")
    )
    broad_keys: tuple[str, ...] = tuple(
        name for name in allocation if name.startswith("broad/")
    )
    desired_high: int = int(total * high_resolution_fraction + 0.5)
    current_high: int = sum(allocation[name] for name in high_keys)
    transfer: int = desired_high - current_high
    if transfer > 0 and high_keys and broad_keys:
        for _ in range(transfer):
            donor: str | None = next(
                (
                    name
                    for name in sorted(
                        broad_keys, key=lambda key: (-allocation[key], key)
                    )
                    if allocation[name] > len(frozen_groups[name])
                ),
                None,
            )
            if donor is None:
                break
            receiver: str = min(
                high_keys,
                key=lambda name: (
                    allocation[name] / max(1, len(frozen_groups[name])),
                    name,
                ),
            )
            allocation[donor] -= 1
            allocation[receiver] += 1
    return allocation


def build_corpus(
    output_dir: Path,
    images: tuple[CanonicalImage, ...],
    taxonomy: Taxonomy,
    hard_neighbors: HardNeighborMap,
    config: BuildConfig,
    source_metadata: Mapping[str, object],
) -> Path:
    """Generate shared prompts, route views, checks, and immutable artifacts.

    Args:
        output_dir (Path): Fresh final corpus directory.
        images (tuple[CanonicalImage, ...]): Deduplicated source records.
        taxonomy (Taxonomy): Canonical category vocabulary.
        hard_neighbors (HardNeighborMap): Filter-before-top-eight scored map.
        config (BuildConfig): Frozen generation contract.
        source_metadata (Mapping[str, object]): Release IDs and source digests.

    Returns:
        Path: Published ``manifest.json`` path.
    """
    # Snapshot native supervision before rasterization. Rechecking the same
    # identity afterward prevents a concurrently replaced source mask from
    # being authenticated under bytes different from those used for labels.
    admitted_physical_ids: set[str] = {image.physical_id for image in images}
    initial_mask_identity: dict[str, object] = mask_source_identity(
        images,
        admitted_physical_ids,
    )
    audit: BuildAudit = BuildAudit()
    prompts: list[PromptRecord] = []
    surface_lexicon: dict[str, tuple[SurfaceForm, ...]] = build_surface_lexicon(
        taxonomy.categories
    )
    for split, requested_count in (
        (Split.TRAIN, config.train_prompts),
        (Split.VAL, config.val_prompts),
    ):
        # Every source aggregate in this split contributes to one common
        # lexical-balancing ledger.  Source iteration order therefore cannot
        # accidentally reset bicycle/bike or person/pedestrian allocation.
        surface_usage: SurfaceUsage = {}
        split_images: tuple[CanonicalImage, ...] = tuple(
            image for image in images if image.split == split
        )
        allocation: dict[str, int] = allocate_split_counts(
            split_images, requested_count
        )
        aggregates: tuple[str, ...] = tuple(
            sorted({key.split("/", maxsplit=1)[0] for key in allocation})
        )
        for aggregate in aggregates:
            aggregate_images: tuple[CanonicalImage, ...] = tuple(
                image for image in split_images if image.source_aggregate == aggregate
            )
            provenance_targets: dict[str, int] = {
                key.split("/", maxsplit=1)[1]: value
                for key, value in allocation.items()
                if key.startswith(f"{aggregate}/")
            }
            aggregate_count: int = sum(provenance_targets.values())
            prompts.extend(
                generate_stratum_prompts(
                    aggregate_images,
                    taxonomy.categories,
                    aggregate_count,
                    hard_neighbors,
                    config.seed,
                    audit,
                    provenance_targets,
                    surface_lexicon,
                    surface_usage,
                    positive_fraction=config.positive_fraction,
                    two_target_fraction=config.two_target_fraction,
                    hard_negative_fraction=config.hard_negative_fraction,
                    count_fraction=config.count_fraction,
                )
            )
    prompt_rows: tuple[PromptRecord, ...] = ensure_lexical_equivalence_pairs(
        tuple(prompts),
        taxonomy.categories,
        surface_lexicon,
        config.seed,
        audit,
    )
    patch_rows: tuple[ViewRecord, ...]
    naflex_rows: tuple[ViewRecord, ...]
    patch_rows, naflex_rows = expand_views(
        images,
        prompt_rows,
        config,
        workers=_view_worker_count(),
    )
    # Corpus v4 and v5 make every retained Patch32 tile one equally weighted
    # example. Keep those rows at ``repeat_count=1`` instead of applying the
    # historical 25% high-resolution route rebalance; large images naturally
    # contribute more complete tiles.
    if config.schema_version not in {
        CORPUS_SCHEMA_VERSION,
        NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION,
    }:
        patch_rows = assign_training_repeats(patch_rows, prompt_rows)
    # V5's two views are equal-weight alternatives.  V4 and earlier retain the
    # historical high-resolution NaFlex repeat policy byte-for-byte.
    if config.schema_version != NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION:
        naflex_rows = assign_training_repeats(naflex_rows, prompt_rows)
    audit_metadata: dict[str, object] = {
        "counts": dict(sorted(audit.counts.items())),
        "warnings": audit.warnings,
        "physical_images": len(images),
        "base_prompts": len(prompt_rows),
        "patch32_views": len(patch_rows),
        "naflex_views": len(naflex_rows),
    }
    final_mask_identity: dict[str, object] = mask_source_identity(
        images,
        admitted_physical_ids,
    )
    if final_mask_identity != initial_mask_identity:
        raise RuntimeError("native mask sources changed during corpus construction")
    # Bind every admitted native mask byte/reference to both the publication
    # resume contract and final manifest without mutating inventory metadata
    # retained by the caller for other artifacts.
    bound_source_metadata: dict[str, object] = dict(source_metadata)
    bound_source_metadata["mask_source_identity"] = initial_mask_identity
    return publish_corpus(
        output_dir,
        config,
        taxonomy,
        images,
        prompt_rows,
        patch_rows,
        naflex_rows,
        bound_source_metadata,
        audit_metadata,
        surface_lexicon=surface_lexicon,
    )
