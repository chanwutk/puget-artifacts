# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Native adapters for COCO, LVIS, BDD100K semantic, and Cityscapes gtFine."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .identity import audit_near_duplicates, ImageIdentity
from .identity_cache import CachedIdentity, IdentityCacheStats, inspect_image_paths
from .inventory import (
    DatasetLayout,
    require_bdd_semantic_pairs,
    require_cityscapes_semantic_pairs,
)
from .records import CanonicalImage, Coverage, MaskRef, SourceRef, Split
from .taxonomy import (
    apply_presence_closure,
    build_taxonomy,
    NativeCategory,
    Taxonomy,
    WordNetGraph,
)

# BDD100K semantic masks use the Cityscapes-compatible train-ID taxonomy.
BDD_TRAIN_CATEGORIES: tuple[tuple[int, str, bool], ...] = (
    (0, "road", False),
    (1, "sidewalk", False),
    (2, "building", False),
    (3, "wall", False),
    (4, "fence", False),
    (5, "pole", False),
    (6, "traffic light", True),
    (7, "traffic sign", True),
    (8, "vegetation", False),
    (9, "terrain", False),
    (10, "sky", False),
    (11, "person", True),
    (12, "rider", True),
    (13, "car", True),
    (14, "truck", True),
    (15, "bus", True),
    (16, "train", True),
    (17, "motorcycle", True),
    (18, "bicycle", True),
)

# Cityscapes ``labelIds`` values admitted for standard 19-class evaluation.
CITYSCAPES_CATEGORIES: tuple[tuple[int, str, bool], ...] = (
    (7, "road", False),
    (8, "sidewalk", False),
    (11, "building", False),
    (12, "wall", False),
    (13, "fence", False),
    (17, "pole", False),
    (19, "traffic light", True),
    (20, "traffic sign", True),
    (21, "vegetation", False),
    (22, "terrain", False),
    (23, "sky", False),
    (24, "person", True),
    (25, "rider", True),
    (26, "car", True),
    (27, "truck", True),
    (28, "bus", True),
    (31, "train", True),
    (32, "motorcycle", True),
    (33, "bicycle", True),
)

# Reuse the entrypoint's file-backed logger without changing library callers.
LOGGER: logging.Logger = logging.getLogger("m40")


@dataclass(frozen=True, slots=True)
class NativeContribution:
    """One source-local record before physical-image merging.

    Attributes:
        image_path (Path): Resolved source RGB path.
        width (int): Declared source width.
        height (int): Declared source height.
        split (Split): Official source-local split.
        source_ref (SourceRef): Native provenance.
        masks (tuple[MaskRef, ...]): Canonicalized direct/ancestor masks.
        coverage (dict[str, Coverage]): Canonical evidence states.
        source (str): Source name.
        semantic_mask_shape (tuple[int, ...] | None): Native categorical-mask
            ``(height, width)`` when this is a semantic source contribution.
    """

    image_path: Path
    width: int
    height: int
    split: Split
    source_ref: SourceRef
    masks: tuple[MaskRef, ...]
    coverage: dict[str, Coverage]
    source: str
    semantic_mask_shape: tuple[int, ...] | None = None


def _iter_json_items(path: Path, prefix: str) -> Iterator[dict[str, Any]]:
    """Stream objects from one large top-level JSON array.

    Dynamic annotation objects are the deliberate ``Any`` boundary; all
    values are validated/coerced while constructing typed records.

    Args:
        path (Path): COCO-family JSON file.
        prefix (str): IJSON prefix such as ``images.item``.

    Yields:
        dict[str, Any]: One dynamic source object.

    Raises:
        RuntimeError: The streaming parser dependency is unavailable.
    """
    try:
        import ijson
    except ImportError:
        # This fallback keeps tiny synthetic/unit fixtures self-contained.  The
        # production environment pins ijson so gigabyte LVIS files are streamed.
        document: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError(f"expected top-level object in {path}")
        key: str = prefix.removesuffix(".item")
        raw_items: object = document.get(key)
        if not isinstance(raw_items, list):
            raise ValueError(f"expected array {key!r} in {path}")
        for item in raw_items:
            if not isinstance(item, dict):
                raise ValueError(f"expected JSON object at {prefix} in {path}")
            yield item
        return
    with path.open("rb") as handle:
        for item in ijson.items(handle, prefix, use_float=True):
            if not isinstance(item, dict):
                raise ValueError(f"expected JSON object at {prefix} in {path}")
            yield item


def native_categories(layout: DatasetLayout) -> tuple[NativeCategory, ...]:
    """Read native vocabularies from all available source contracts.

    Args:
        layout (DatasetLayout): Complete dataset layout.

    Returns:
        tuple[NativeCategory, ...]: Stable source/category rows.
    """
    categories: list[NativeCategory] = []
    if layout.coco is not None:
        path: Path = layout.coco / "annotations" / "instances_train2017.json"
        for row in _iter_json_items(path, "categories.item"):
            categories.append(
                NativeCategory("coco", str(row["id"]), str(row["name"]), None, True)
            )
    if layout.lvis is not None:
        path = (
            layout.lvis / "lvis_v1_train.json"
            if (layout.lvis / "lvis_v1_train.json").exists()
            else layout.lvis / "annotations" / "lvis_v1_train.json"
        )
        for row in _iter_json_items(path, "categories.item"):
            categories.append(
                NativeCategory(
                    "lvis",
                    str(row["id"]),
                    str(row["name"]),
                    str(row["synset"]) if row.get("synset") else None,
                    True,
                )
            )
    categories.extend(
        NativeCategory("bdd100k", str(category_id), name, None, is_thing)
        for category_id, name, is_thing in BDD_TRAIN_CATEGORIES
    )
    categories.extend(
        NativeCategory("cityscapes", str(category_id), name, None, is_thing)
        for category_id, name, is_thing in CITYSCAPES_CATEGORIES
    )
    return tuple(categories)


def _annotation_path(root: Path, name: str) -> Path:
    """Resolve root-level or nested annotation JSON.

    Args:
        root (Path): Source root.
        name (str): Annotation basename.

    Returns:
        Path: Existing path.
    """
    direct: Path = root / name
    return direct if direct.exists() else root / "annotations" / name


def _expand_ancestor_masks(
    masks: list[MaskRef], taxonomy: Taxonomy
) -> tuple[MaskRef, ...]:
    """Reference each descendant mask under every admitted canonical ancestor.

    Args:
        masks (list[MaskRef]): Direct native masks after canonical mapping.
        taxonomy (Taxonomy): Admitted hierarchy.

    Returns:
        tuple[MaskRef, ...]: Direct and ancestor references.
    """
    category_map = {category.category_id: category for category in taxonomy.categories}
    output: list[MaskRef] = list(masks)
    for mask in masks:
        category = category_map.get(mask.category_id)
        if category is None or mask.is_ignore:
            continue
        output.extend(
            replace(mask, category_id=ancestor) for ancestor in category.ancestors
        )
    return tuple(output)


def _load_coco_family(
    source: str,
    split: Split,
    annotation_path: Path,
    image_root: Path,
    taxonomy: Taxonomy,
) -> tuple[NativeContribution, ...]:
    """Stream a COCO/LVIS split into typed native contributions.

    Args:
        source (str): ``coco`` or ``lvis``.
        split (Split): Source-local split.
        annotation_path (Path): Annotation JSON.
        image_root (Path): COCO release root containing image split folders.
        taxonomy (Taxonomy): Canonical vocabulary.

    Returns:
        tuple[NativeContribution, ...]: Source-local image records.
    """
    native_map: dict[str, str] = taxonomy.native_to_canonical
    annotation_masks: dict[str, list[MaskRef]] = defaultdict(list)
    present_native: dict[str, set[str]] = defaultdict(set)
    for annotation in _iter_json_items(annotation_path, "annotations.item"):
        image_id: str = str(annotation["image_id"])
        native_key: str = f"{source}:{annotation['category_id']}"
        category_id: str | None = native_map.get(native_key)
        if category_id is None:
            continue
        segmentation_json: str = json.dumps(
            annotation["segmentation"], separators=(",", ":")
        )
        annotation_masks[image_id].append(
            MaskRef(
                category_id=category_id,
                coco_segmentation_json=segmentation_json,
                is_crowd=bool(annotation.get("iscrowd", False)),
                contributor=f"{source}:{annotation['id']}",
            )
        )
        present_native[image_id].add(native_key)
    source_category_ids: tuple[str, ...] = tuple(
        sorted(
            canonical
            for native, canonical in native_map.items()
            if native.startswith(f"{source}:")
        )
    )
    contributions: list[NativeContribution] = []
    for image in _iter_json_items(annotation_path, "images.item"):
        image_id = str(image["id"])
        masks: list[MaskRef] = annotation_masks.get(image_id, [])
        if not masks:
            continue
        if source == "lvis":
            coco_url: str = str(image.get("coco_url", ""))
            subdirectory: str = "train2017" if "/train2017/" in coco_url else "val2017"
        else:
            subdirectory = f"{split.value}2017"
        filename: str = str(image.get("file_name") or f"{int(image_id):012d}.jpg")
        image_path: Path = image_root / subdirectory / filename
        present_ids: frozenset[str] = apply_presence_closure(
            frozenset(mask.category_id for mask in masks), taxonomy
        )
        coverage: dict[str, Coverage] = {
            category_id: Coverage.UNKNOWN for category_id in source_category_ids
        }
        for category_id in present_ids:
            coverage[category_id] = Coverage.PRESENT
        if source == "coco":
            for category_id in source_category_ids:
                if category_id not in present_ids:
                    coverage[category_id] = Coverage.ABSENT
        else:
            negative_native_ids: tuple[str, ...] = tuple(
                str(value) for value in image.get("neg_category_ids", [])
            )
            for native_id in negative_native_ids:
                category_id = native_map.get(f"lvis:{native_id}")
                if category_id is not None and category_id not in present_ids:
                    coverage[category_id] = Coverage.ABSENT
        relative_path: str = str(image_path.relative_to(image_root))
        reference: SourceRef = SourceRef(
            source,
            split.value,
            image_id,
            relative_path,
            f"{annotation_path.name}:image={image_id}",
        )
        contributions.append(
            NativeContribution(
                image_path=image_path,
                width=int(image["width"]),
                height=int(image["height"]),
                split=split,
                source_ref=reference,
                masks=_expand_ancestor_masks(masks, taxonomy),
                coverage=coverage,
                source=source,
            )
        )
    return tuple(contributions)


def _semantic_pairs(
    root: Path,
    source: str,
    split: Split,
    *,
    require_official_count: bool = False,
) -> tuple[tuple[Path, Path], ...]:
    """Match semantic masks to their source images by published basename.

    Args:
        root (Path): Dataset root.
        source (str): ``bdd100k`` or ``cityscapes``.
        split (Split): Source split.
        require_official_count (bool): Enforce the source's published split
            size when True.

    Returns:
        tuple[tuple[Path, Path], ...]: Image/mask pairs.

    Raises:
        FileNotFoundError: The selected split has no semantic masks.
        ValueError: The image/mask inventory is not one-to-one or an enforced
            official count does not match.
    """
    if source == "cityscapes":
        return require_cityscapes_semantic_pairs(
            root,
            split.value,
            require_official_count=require_official_count,
        )
    return require_bdd_semantic_pairs(
        root,
        split.value,
        require_official_count=require_official_count,
    )


def _load_semantic_source(
    source: str,
    split: Split,
    root: Path,
    native_definitions: tuple[tuple[int, str, bool], ...],
    taxonomy: Taxonomy,
    *,
    require_official_count: bool = False,
) -> tuple[NativeContribution, ...]:
    """Load one closed-taxonomy semantic segmentation source.

    Args:
        source (str): Source name.
        split (Split): Official split.
        root (Path): Dataset root.
        native_definitions (tuple[tuple[int, str, bool], ...]): Pixel-value taxonomy.
        taxonomy (Taxonomy): Canonical vocabulary.
        require_official_count (bool): Enforce the source's published split
            size when True.

    Returns:
        tuple[NativeContribution, ...]: Source image records.

    Raises:
        FileNotFoundError: The selected split has no semantic masks.
        ValueError: Pairing, count, or image decoding validation fails.
    """
    native_map: dict[str, str] = taxonomy.native_to_canonical
    admitted_values: dict[int, str] = {
        value: native_map[f"{source}:{value}"] for value, _, _ in native_definitions
    }
    canonical_scope: frozenset[str] = frozenset(admitted_values.values())
    contributions: list[NativeContribution] = []
    pairs: tuple[tuple[Path, Path], ...] = _semantic_pairs(
        root,
        source,
        split,
        require_official_count=require_official_count,
    )
    for image_path, mask_path in pairs:
        with Image.open(mask_path) as encoded_mask:
            values: NDArray[np.int64] = np.asarray(
                encoded_mask, dtype=np.int64
            )  # (H, W)
        unique_values: frozenset[int] = frozenset(
            int(value) for value in np.unique(values)
        )
        masks: list[MaskRef] = []
        direct_present: set[str] = set()
        for value, category_id in admitted_values.items():
            if value in unique_values:
                masks.append(
                    MaskRef(
                        category_id,
                        mask_path=mask_path,
                        mask_value=value,
                        contributor=f"{source}:{mask_path.name}:value={value}",
                    )
                )
                direct_present.add(category_id)
        for value in sorted(unique_values - set(admitted_values)):
            masks.append(
                MaskRef(
                    f"{source}:ignore",
                    mask_path=mask_path,
                    mask_value=value,
                    is_ignore=True,
                    contributor=f"{source}:{mask_path.name}:ignore={value}",
                )
            )
        present: frozenset[str] = apply_presence_closure(
            frozenset(direct_present), taxonomy
        )
        coverage: dict[str, Coverage] = {
            category_id: Coverage.PRESENT if category_id in present else Coverage.ABSENT
            for category_id in canonical_scope
        }
        # Ancestors need not be native categories in this source's closed
        # taxonomy. They are nevertheless known present when a descendant mask
        # exists, and must agree with the ancestor mask references emitted
        # below. Keep unrelated out-of-scope categories unknown by omission.
        for category_id in present:
            coverage[category_id] = Coverage.PRESENT
        with Image.open(image_path) as encoded_image:
            width: int
            height: int
            width, height = encoded_image.size
        reference: SourceRef = SourceRef(
            source,
            split.value,
            image_path.stem,
            str(image_path.relative_to(root)),
            str(mask_path.relative_to(root)),
        )
        contributions.append(
            NativeContribution(
                image_path=image_path,
                width=width,
                height=height,
                split=split,
                source_ref=reference,
                masks=_expand_ancestor_masks(masks, taxonomy),
                coverage=coverage,
                source=source,
                semantic_mask_shape=tuple(int(dimension) for dimension in values.shape),
            )
        )
    return tuple(contributions)


def _filter_incompatible_semantic_contributions(
    contributions: list[NativeContribution],
    inspected: dict[Path, CachedIdentity],
) -> tuple[list[NativeContribution], list[dict[str, object]]]:
    """Drop semantic annotations whose raster cannot align to canonical RGB.

    The source image remains in ``inspected`` so a retry can reuse the same
    completed identity-cache generation.  Guessing a rotation or resizing a
    categorical mask would silently corrupt supervision, so malformed pairs
    are excluded and fully recorded instead.

    Args:
        contributions (list[NativeContribution]): All native source records.
        inspected (dict[Path, CachedIdentity]): Canonical decoded identities.

    Returns:
        tuple[list[NativeContribution], list[dict[str, object]]]: Retained
        contributions and stable audit rows for excluded semantic pairs.

    Raises:
        KeyError: A contribution has no inspected image identity.
    """
    retained: list[NativeContribution] = []
    skipped: list[dict[str, object]] = []
    for contribution in contributions:
        cached: CachedIdentity = inspected[contribution.image_path]
        mask_shape: tuple[int, ...] | None = contribution.semantic_mask_shape
        image_shape: tuple[int, int] = (cached.height, cached.width)
        if mask_shape is None or mask_shape == image_shape:
            retained.append(contribution)
            continue
        skipped.append(
            {
                "source": contribution.source,
                "source_split": contribution.source_ref.source_split,
                "image_id": contribution.source_ref.image_id,
                "image_relative_path": contribution.source_ref.relative_path,
                "annotation_ref": contribution.source_ref.annotation_ref,
                "decoded_image_shape": [cached.height, cached.width],
                "mask_shape": list(mask_shape),
                "reason": "semantic_mask_geometry_mismatch",
            }
        )
    skipped.sort(
        key=lambda row: (
            str(row["source"]),
            str(row["source_split"]),
            str(row["image_id"]),
        )
    )
    return retained, skipped


def _merge_coverage(contributions: list[NativeContribution]) -> dict[str, Coverage]:
    """Merge evidence with present-over-absent-over-unknown precedence.

    Args:
        contributions (list[NativeContribution]): Exact-image aliases.

    Returns:
        dict[str, Coverage]: Merged canonical evidence.
    """
    all_ids: set[str] = set().union(
        *(set(contribution.coverage) for contribution in contributions)
    )
    merged: dict[str, Coverage] = {}
    for category_id in all_ids:
        states: set[Coverage] = {
            contribution.coverage.get(category_id, Coverage.UNKNOWN)
            for contribution in contributions
        }
        merged[category_id] = (
            Coverage.PRESENT
            if Coverage.PRESENT in states
            else Coverage.ABSENT if Coverage.ABSENT in states else Coverage.UNKNOWN
        )
    return merged


def load_canonical_sources(
    layout: DatasetLayout,
    graph: WordNetGraph,
    *,
    source_workers: int = 1,
    identity_cache_dir: Path | None = None,
) -> tuple[tuple[CanonicalImage, ...], Taxonomy, dict[str, object]]:
    """Load, canonicalize, deduplicate, and leakage-filter all four sources.

    Args:
        layout (DatasetLayout): Complete source locations.
        graph (WordNetGraph): Pinned WordNet 3.0 graph.
        source_workers (int): Ordered image-identity worker-process count.
        identity_cache_dir (Path | None): Optional restart-safe identity cache.

    Returns:
        tuple[tuple[CanonicalImage, ...], Taxonomy, dict[str, object]]:
        Canonical images, vocabulary, and leakage audit metadata.

    Raises:
        FileNotFoundError: Any required source is absent.
    """
    if not layout.complete:
        raise FileNotFoundError(f"all four datasets are required: {layout}")
    assert layout.coco is not None
    assert layout.lvis is not None
    assert layout.bdd100k is not None
    assert layout.cityscapes is not None
    taxonomy: Taxonomy = build_taxonomy(native_categories(layout), graph)
    contributions: list[NativeContribution] = []
    for split in (Split.TRAIN, Split.VAL):
        contributions.extend(
            _load_coco_family(
                "coco",
                split,
                _annotation_path(layout.coco, f"instances_{split.value}2017.json"),
                layout.coco,
                taxonomy,
            )
        )
        contributions.extend(
            _load_coco_family(
                "lvis",
                split,
                _annotation_path(layout.lvis, f"lvis_v1_{split.value}.json"),
                layout.coco,
                taxonomy,
            )
        )
        contributions.extend(
            _load_semantic_source(
                "bdd100k",
                split,
                layout.bdd100k,
                BDD_TRAIN_CATEGORIES,
                taxonomy,
                require_official_count=True,
            )
        )
        contributions.extend(
            _load_semantic_source(
                "cityscapes",
                split,
                layout.cityscapes,
                CITYSCAPES_CATEGORIES,
                taxonomy,
                require_official_count=True,
            )
        )
    ordered_paths: tuple[Path, ...] = tuple(
        dict.fromkeys(contribution.image_path for contribution in contributions)
    )
    inspected: dict[Path, CachedIdentity]
    cache_stats: IdentityCacheStats
    inspected, cache_stats = inspect_image_paths(
        ordered_paths,
        workers=source_workers,
        cache_dir=identity_cache_dir,
    )
    LOGGER.info(
        "source identities ready: total=%d cached=%d computed=%d workers=%d cache=%s",
        cache_stats.total_images,
        cache_stats.cached_images,
        cache_stats.computed_images,
        source_workers,
        cache_stats.cache_generation,
    )
    native_contribution_count: int = len(contributions)
    skipped_semantic_geometry: list[dict[str, object]]
    contributions, skipped_semantic_geometry = (
        _filter_incompatible_semantic_contributions(contributions, inspected)
    )
    if skipped_semantic_geometry:
        LOGGER.warning(
            "excluded %d semantic image/mask pairs with incompatible geometry",
            len(skipped_semantic_geometry),
        )
    grouped: dict[str, list[NativeContribution]] = defaultdict(list)
    for contribution in contributions:
        cached: CachedIdentity = inspected[contribution.image_path]
        grouped[cached.pixel_digest].append(contribution)
    canonical: list[CanonicalImage] = []
    identities: list[ImageIdentity] = []
    split_conflicts: int = 0
    for digest, aliases in sorted(grouped.items()):
        split: Split = (
            Split.VAL
            if any(alias.split == Split.VAL for alias in aliases)
            else Split.TRAIN
        )
        if len({alias.split for alias in aliases}) > 1:
            split_conflicts += 1
        sources: set[str] = {alias.source for alias in aliases}
        provenance: str = (
            "COCO+LVIS"
            if {"coco", "lvis"}.issubset(sources)
            else (
                "COCO-only"
                if sources == {"coco"}
                else (
                    "LVIS-only"
                    if sources == {"lvis"}
                    else "BDD100K" if sources == {"bdd100k"} else "Cityscapes"
                )
            )
        )
        aggregate: str = (
            "high_resolution" if sources & {"bdd100k", "cityscapes"} else "broad"
        )
        representative: NativeContribution = aliases[0]
        canonical.append(
            CanonicalImage(
                physical_id=digest,
                image_path=representative.image_path,
                width=representative.width,
                height=representative.height,
                split=split,
                source_refs=tuple(
                    sorted(
                        (alias.source_ref for alias in aliases),
                        key=lambda ref: (ref.source, ref.image_id),
                    )
                ),
                masks=tuple(mask for alias in aliases for mask in alias.masks),
                coverage=_merge_coverage(aliases),
                source_aggregate=aggregate,
                provenance_stratum=provenance,
            )
        )
        cached = inspected[representative.image_path]
        identities.append(
            ImageIdentity(
                digest,
                representative.image_path,
                split,
                digest,
                cached.width,
                cached.height,
                cached.phash,
            )
        )
    near_pairs, quarantined = audit_near_duplicates(tuple(identities))
    retained: tuple[CanonicalImage, ...] = tuple(
        image
        for image in canonical
        if image.split == Split.VAL or image.physical_id not in quarantined
    )
    audit: dict[str, object] = {
        "native_contributions": native_contribution_count,
        "retained_native_contributions": len(contributions),
        "semantic_mask_geometry_skipped": len(skipped_semantic_geometry),
        "semantic_mask_geometry_skips": skipped_semantic_geometry,
        "physical_images_before_near_dedup": len(canonical),
        "physical_images_after_near_dedup": len(retained),
        "validation_wins_exact_conflicts": split_conflicts,
        "near_duplicate_candidates": len(near_pairs),
        "near_duplicate_quarantined_train": len(quarantined),
        "near_duplicate_pairs": [
            {
                "train_key": pair.train_key,
                "val_key": pair.val_key,
                "hamming_distance": pair.hamming_distance,
                "aspect_delta_fraction": pair.aspect_delta_fraction,
                "ssim": pair.ssim,
                "high_confidence": pair.high_confidence,
            }
            for pair in near_pairs
        ],
    }
    return retained, taxonomy, audit
