# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Dataset discovery, release checksums, and locate/count inventory reports."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterator

# Versioned locator understood by M4.1 without embedding a host mount path.
PORTABLE_ROOT_LOCATOR_SCHEME: str = "stove-datasets-suffix-v1"

# Runtime searches these logical bases in order and rejects multiple matches.
PORTABLE_ROOT_SEARCH_BASES: tuple[str, str] = (
    "datasets_root",
    "datasets_root_parent",
)

# Dataset release suffixes admitted by discovery and portable publication.
DATASET_ROOT_SUFFIXES: dict[str, tuple[Path, ...]] = {
    "coco": (Path("coco/2017"), Path("coco")),
    "lvis": (Path("lvis/v1"), Path("lvis")),
    "bdd100k": (Path("bdd100k"), Path("BDD100K")),
    "cityscapes": (
        Path("cityscapes"),
        Path("Cityscapes"),
    ),
}

# Official BDD100K 10K semantic-segmentation split sizes.
BDD_EXPECTED_SPLIT_COUNTS: dict[str, int] = {"train": 7_000, "val": 1_000}

# Official Cityscapes gtFine semantic-segmentation split sizes.
CITYSCAPES_EXPECTED_SPLIT_COUNTS: dict[str, int] = {"train": 2_975, "val": 500}


@dataclass(frozen=True, slots=True)
class BddSplitInventory:
    """Resolved files and pairing diagnostics for one BDD100K split.

    Attributes:
        images (tuple[Path, ...]): RGB files from the official ``10k`` tree.
        masks (tuple[Path, ...]): Train-ID semantic masks from ``labels``.
        pairs (tuple[tuple[Path, Path], ...]): Basename-matched RGB/mask pairs.
        images_without_masks (tuple[Path, ...]): RGB files lacking supervision.
        masks_without_images (tuple[Path, ...]): Masks lacking source pixels.
    """

    images: tuple[Path, ...]
    masks: tuple[Path, ...]
    pairs: tuple[tuple[Path, Path], ...]
    images_without_masks: tuple[Path, ...]
    masks_without_images: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class CityscapesSplitInventory:
    """Resolved files and pairing diagnostics for one Cityscapes split.

    Attributes:
        images (tuple[Path, ...]): RGB files from ``leftImg8bit``.
        masks (tuple[Path, ...]): Fine semantic ``labelIds`` masks.
        pairs (tuple[tuple[Path, Path], ...]): Relative-basename-matched pairs.
        images_without_masks (tuple[Path, ...]): RGB files lacking supervision.
        masks_without_images (tuple[Path, ...]): Masks lacking source pixels.
    """

    images: tuple[Path, ...]
    masks: tuple[Path, ...]
    pairs: tuple[tuple[Path, Path], ...]
    images_without_masks: tuple[Path, ...]
    masks_without_images: tuple[Path, ...]


def inspect_bdd_split(root: Path, split: str) -> BddSplitInventory:
    """Inspect the exact layout emitted by the pinned BDD100K archives.

    The image archive expands to ``10k/{split}/*.jpg`` and the segmentation
    archive expands to ``labels/{split}/*_train_id.png``. Color renderings in
    ``color_labels`` are intentionally excluded because their RGB pixels are
    not semantic class IDs.

    Args:
        root (Path): BDD100K archive extraction root.
        split (str): Official ``train`` or ``val`` split.

    Returns:
        BddSplitInventory: Exact files, matched pairs, and orphan diagnostics.

    Raises:
        ValueError: The split is not part of the admitted release.
    """
    if split not in BDD_EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"unsupported BDD100K split: {split}")
    images: tuple[Path, ...] = tuple(sorted((root / "10k" / split).glob("*.jpg")))
    masks: tuple[Path, ...] = tuple(
        sorted((root / "labels" / split).glob("*_train_id.png"))
    )
    images_by_id: dict[str, Path] = {path.stem: path for path in images}
    masks_by_id: dict[str, Path] = {
        path.name.removesuffix("_train_id.png"): path for path in masks
    }
    shared_ids: tuple[str, ...] = tuple(
        sorted(images_by_id.keys() & masks_by_id.keys())
    )
    pairs: tuple[tuple[Path, Path], ...] = tuple(
        (images_by_id[image_id], masks_by_id[image_id]) for image_id in shared_ids
    )
    images_without_masks: tuple[Path, ...] = tuple(
        images_by_id[image_id]
        for image_id in sorted(images_by_id.keys() - masks_by_id.keys())
    )
    masks_without_images: tuple[Path, ...] = tuple(
        masks_by_id[image_id]
        for image_id in sorted(masks_by_id.keys() - images_by_id.keys())
    )
    return BddSplitInventory(
        images=images,
        masks=masks,
        pairs=pairs,
        images_without_masks=images_without_masks,
        masks_without_images=masks_without_images,
    )


def require_bdd_semantic_pairs(
    root: Path, split: str, *, require_official_count: bool
) -> tuple[tuple[Path, Path], ...]:
    """Return BDD RGB/mask pairs after enforcing semantic-data integrity.

    Args:
        root (Path): BDD100K archive extraction root.
        split (str): Official ``train`` or ``val`` split.
        require_official_count (bool): Require the published 7,000/1,000 count.

    Returns:
        tuple[tuple[Path, Path], ...]: One semantic mask for every RGB image.

    Raises:
        FileNotFoundError: No train-ID semantic masks exist for the split.
        ValueError: Images and masks are not one-to-one or the official count
            is required and does not match.
    """
    inspected: BddSplitInventory = inspect_bdd_split(root, split)
    if not inspected.masks:
        raise FileNotFoundError(
            f"BDD100K {split} has no train-ID semantic masks under "
            f"{root / 'labels' / split}"
        )
    if inspected.images_without_masks or inspected.masks_without_images:
        raise ValueError(
            f"BDD100K {split} image/mask mismatch: "
            f"{len(inspected.images_without_masks)} images lack masks and "
            f"{len(inspected.masks_without_images)} masks lack images"
        )
    expected_count: int = BDD_EXPECTED_SPLIT_COUNTS[split]
    if require_official_count and len(inspected.pairs) != expected_count:
        raise ValueError(
            f"BDD100K {split} expected {expected_count} semantic pairs, "
            f"found {len(inspected.pairs)}"
        )
    return inspected.pairs


def _cityscapes_pair_key(path: Path, split_root: Path, suffix: str) -> Path:
    """Return a Cityscapes pair key preserving the relative city directory.

    Cityscapes RGB and gtFine trees mirror one another, but their terminal
    filename suffixes differ. Keeping the relative city directory in the key
    prevents an identically named file in the wrong city from being admitted.

    Args:
        path (Path): Cityscapes RGB or semantic-mask file.
        split_root (Path): Corresponding source split root.
        suffix (str): Required terminal filename suffix.

    Returns:
        Path: Relative city path plus the suffix-free sample basename.

    Raises:
        ValueError: The file does not use the required suffix.
    """
    if not path.name.endswith(suffix):
        raise ValueError(f"Cityscapes file lacks expected suffix {suffix}: {path}")
    relative_path: Path = path.relative_to(split_root)
    return relative_path.with_name(path.name.removesuffix(suffix))


def inspect_cityscapes_split(root: Path, split: str) -> CityscapesSplitInventory:
    """Inspect and explicitly pair one Cityscapes gtFine split.

    Pairing uses the relative city directory and the published sample basename,
    not independent file counts. This exposes both orphan RGBs and orphan masks
    instead of allowing the source adapter to silently discard either side.

    Args:
        root (Path): Cityscapes release root.
        split (str): Official ``train`` or ``val`` split.

    Returns:
        CityscapesSplitInventory: Exact files, pairs, and orphan diagnostics.

    Raises:
        ValueError: The split is not part of the admitted release.
    """
    if split not in CITYSCAPES_EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"unsupported Cityscapes split: {split}")
    image_root: Path = root / "leftImg8bit" / split
    mask_root: Path = root / "gtFine" / split
    images: tuple[Path, ...] = tuple(sorted(image_root.glob("**/*_leftImg8bit.png")))
    masks: tuple[Path, ...] = tuple(sorted(mask_root.glob("**/*_gtFine_labelIds.png")))
    images_by_key: dict[Path, Path] = {
        _cityscapes_pair_key(path, image_root, "_leftImg8bit.png"): path
        for path in images
    }
    masks_by_key: dict[Path, Path] = {
        _cityscapes_pair_key(path, mask_root, "_gtFine_labelIds.png"): path
        for path in masks
    }
    shared_keys: tuple[Path, ...] = tuple(
        sorted(images_by_key.keys() & masks_by_key.keys())
    )
    pairs: tuple[tuple[Path, Path], ...] = tuple(
        (images_by_key[key], masks_by_key[key]) for key in shared_keys
    )
    images_without_masks: tuple[Path, ...] = tuple(
        images_by_key[key] for key in sorted(images_by_key.keys() - masks_by_key.keys())
    )
    masks_without_images: tuple[Path, ...] = tuple(
        masks_by_key[key] for key in sorted(masks_by_key.keys() - images_by_key.keys())
    )
    return CityscapesSplitInventory(
        images=images,
        masks=masks,
        pairs=pairs,
        images_without_masks=images_without_masks,
        masks_without_images=masks_without_images,
    )


def require_cityscapes_semantic_pairs(
    root: Path, split: str, *, require_official_count: bool
) -> tuple[tuple[Path, Path], ...]:
    """Return Cityscapes pairs after enforcing exact basename coverage.

    Args:
        root (Path): Cityscapes release root.
        split (str): Official ``train`` or ``val`` split.
        require_official_count (bool): Require the published 2,975/500 count.

    Returns:
        tuple[tuple[Path, Path], ...]: One fine semantic mask per RGB image.

    Raises:
        FileNotFoundError: No gtFine ``labelIds`` masks exist for the split.
        ValueError: Images and masks are not one-to-one or the official count
            is required and does not match.
    """
    inspected: CityscapesSplitInventory = inspect_cityscapes_split(root, split)
    if not inspected.masks:
        raise FileNotFoundError(
            f"Cityscapes {split} has no gtFine labelIds masks under "
            f"{root / 'gtFine' / split}"
        )
    if inspected.images_without_masks or inspected.masks_without_images:
        raise ValueError(
            f"Cityscapes {split} image/mask mismatch: "
            f"{len(inspected.images_without_masks)} images lack masks and "
            f"{len(inspected.masks_without_images)} masks lack images"
        )
    expected_count: int = CITYSCAPES_EXPECTED_SPLIT_COUNTS[split]
    if require_official_count and len(inspected.pairs) != expected_count:
        raise ValueError(
            f"Cityscapes {split} expected {expected_count} semantic pairs, "
            f"found {len(inspected.pairs)}"
        )
    return inspected.pairs


@dataclass(frozen=True, slots=True)
class DatasetLayout:
    """Resolved roots for every admitted segmentation source.

    Attributes:
        coco (Path | None): COCO 2017 root.
        lvis (Path | None): LVIS v1 annotation root.
        bdd100k (Path | None): BDD100K 10K image/semantic-mask root.
        cityscapes (Path | None): Cityscapes leftImg8bit/gtFine root.
    """

    coco: Path | None
    lvis: Path | None
    bdd100k: Path | None
    cityscapes: Path | None

    @property
    def complete(self) -> bool:
        """Return whether all four source roots were found.

        Returns:
            bool: True only when every source root is present.
        """
        return all(path is not None for path in asdict(self).values())


def _first_existing(candidates: Iterator[Path]) -> Path | None:
    """Return the first existing candidate.

    Args:
        candidates (Iterator[Path]): Ordered candidates.

    Returns:
        Path | None: First existing path.
    """
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def discover_datasets(search_roots: tuple[Path, ...]) -> DatasetLayout:
    """Locate known release layouts without recursively crawling huge mounts.

    Args:
        search_roots (tuple[Path, ...]): Ordered generic dataset roots.

    Returns:
        DatasetLayout: Resolved source roots; missing datasets remain ``None``.
    """
    coco_suffixes: tuple[Path, ...] = DATASET_ROOT_SUFFIXES["coco"]
    lvis_suffixes: tuple[Path, ...] = DATASET_ROOT_SUFFIXES["lvis"]
    bdd_suffixes: tuple[Path, ...] = DATASET_ROOT_SUFFIXES["bdd100k"]
    city_suffixes: tuple[Path, ...] = DATASET_ROOT_SUFFIXES["cityscapes"]
    coco: Path | None = _first_existing(
        root / suffix
        for root in search_roots
        for suffix in coco_suffixes
        if (root / suffix / "annotations" / "instances_train2017.json").exists()
    )
    lvis: Path | None = _first_existing(
        root / suffix
        for root in search_roots
        for suffix in lvis_suffixes
        if (root / suffix / "lvis_v1_train.json").exists()
        or (root / suffix / "annotations" / "lvis_v1_train.json").exists()
    )
    bdd100k: Path | None = _first_existing(
        root / suffix
        for root in search_roots
        for suffix in bdd_suffixes
        if (root / suffix / "10k").is_dir() and (root / suffix / "labels").is_dir()
    )
    cityscapes: Path | None = _first_existing(
        root / suffix
        for root in search_roots
        for suffix in city_suffixes
        if (root / suffix / "leftImg8bit").is_dir()
        and (root / suffix / "gtFine").is_dir()
    )
    return DatasetLayout(coco=coco, lvis=lvis, bdd100k=bdd100k, cityscapes=cityscapes)


def source_root_locator(source_key: str, root: Path) -> dict[str, object]:
    """Encode one discovered root as a host-independent logical locator.

    M4.0 deliberately publishes only the recognized release suffix. M4.1
    resolves that suffix beneath ``$STOVE_DATASETS`` and its parent, the latter
    covering cluster-wide releases such as ``<parent>/coco/2017`` when
    ``$STOVE_DATASETS`` is a per-user directory. Publishing both logical base
    names makes that bounded search explicit without recording either host path.

    Args:
        source_key (str): Canonical source key.
        root (Path): Discovered release root.

    Returns:
        dict[str, object]: JSON-compatible versioned root locator.

    Raises:
        ValueError: The source is unknown or the root does not end in one of
            that source's admitted release suffixes.
    """
    try:
        admitted_suffixes: tuple[Path, ...] = DATASET_ROOT_SUFFIXES[source_key]
    except KeyError as error:
        raise ValueError(f"unknown dataset source key: {source_key}") from error
    matching_suffixes: list[Path] = [
        suffix
        for suffix in admitted_suffixes
        if len(root.parts) >= len(suffix.parts)
        and root.parts[-len(suffix.parts) :] == suffix.parts
    ]
    if len(matching_suffixes) != 1:
        raise ValueError(
            f"{source_key} root does not have one recognized release suffix: {root}"
        )
    suffix: Path = matching_suffixes[0]
    return {
        "scheme": PORTABLE_ROOT_LOCATOR_SCHEME,
        "suffix": suffix.as_posix(),
        "search_bases": list(PORTABLE_ROOT_SEARCH_BASES),
    }


def _file_digest(path: Path) -> str:
    """Hash one source-contract file.

    Args:
        path (Path): Source file.

    Returns:
        str: SHA-256 hexadecimal digest.
    """
    digest = sha256()
    with path.open("rb") as handle:
        while True:
            block: bytes = handle.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _json_counts(path: Path) -> dict[str, int]:
    """Count major arrays in a COCO-family annotation JSON.

    Args:
        path (Path): COCO/LVIS JSON file.

    Returns:
        dict[str, int]: Image, annotation, and category counts.
    """
    result: dict[str, int] = {"images": 0, "annotations": 0, "categories": 0}
    try:
        import ijson

        with path.open("rb") as handle:
            for prefix, event, _value in ijson.parse(handle):
                if event == "start_map" and prefix in {
                    "images.item",
                    "annotations.item",
                    "categories.item",
                }:
                    result[prefix.removesuffix(".item")] += 1
        return result
    except ImportError:
        # Small synthetic fixtures and developer checks can still run without
        # ijson; production's pinned environment always streams large files.
        document: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
        for key in result:
            value: object = document.get(key, [])
            result[key] = len(value) if isinstance(value, list) else 0
        return result


def _annotation_file(root: Path, name: str) -> Path:
    """Resolve an annotation stored at root or under ``annotations``.

    Args:
        root (Path): Dataset root.
        name (str): File basename.

    Returns:
        Path: Existing annotation path.

    Raises:
        FileNotFoundError: Neither supported layout contains the file.
    """
    direct: Path = root / name
    nested: Path = root / "annotations" / name
    if direct.exists():
        return direct
    if nested.exists():
        return nested
    raise FileNotFoundError(name)


def inventory(layout: DatasetLayout) -> dict[str, object]:
    """Compute a source-locate/count report and release-contract digests.

    Args:
        layout (DatasetLayout): Resolved source roots.

    Returns:
        dict[str, object]: JSON-compatible inventory.
    """
    report: dict[str, object] = {"complete": layout.complete, "sources": {}}
    sources: dict[str, object] = {}
    report["sources"] = sources
    if layout.coco is None:
        sources["coco"] = {"status": "missing"}
    else:
        splits: dict[str, object] = {}
        for split in ("train", "val"):
            annotation: Path = _annotation_file(
                layout.coco, f"instances_{split}2017.json"
            )
            counts: dict[str, int] = _json_counts(annotation)
            image_count: int = sum(1 for _ in (layout.coco / f"{split}2017").glob("*"))
            splits[split] = {
                **counts,
                "image_files": image_count,
                "annotation_sha256": _file_digest(annotation),
            }
        sources["coco"] = {
            "status": "ready",
            "root_locator": source_root_locator("coco", layout.coco),
            "splits": splits,
        }
    if layout.lvis is None:
        sources["lvis"] = {"status": "missing"}
    else:
        splits = {}
        for split in ("train", "val"):
            annotation = _annotation_file(layout.lvis, f"lvis_v1_{split}.json")
            splits[split] = {
                **_json_counts(annotation),
                "annotation_sha256": _file_digest(annotation),
            }
        sources["lvis"] = {
            "status": "ready",
            "root_locator": source_root_locator("lvis", layout.lvis),
            "splits": splits,
        }
    if layout.bdd100k is None:
        sources["bdd100k"] = {
            "status": "missing",
            "expected_train_images": 7_000,
            "expected_val_images": 1_000,
        }
    else:
        splits = {}
        bdd_ready: bool = True
        for split in ("train", "val"):
            inspected: BddSplitInventory = inspect_bdd_split(layout.bdd100k, split)
            expected_count: int = BDD_EXPECTED_SPLIT_COUNTS[split]
            split_ready: bool = (
                len(inspected.images) == expected_count
                and len(inspected.masks) == expected_count
                and len(inspected.pairs) == expected_count
                and not inspected.images_without_masks
                and not inspected.masks_without_images
            )
            bdd_ready = bdd_ready and split_ready
            splits[split] = {
                "image_files": len(inspected.images),
                "semantic_masks": len(inspected.masks),
                "paired_files": len(inspected.pairs),
                "images_without_masks": len(inspected.images_without_masks),
                "masks_without_images": len(inspected.masks_without_images),
                "expected_files": expected_count,
                "status": "ready" if split_ready else "incomplete",
            }
        sources["bdd100k"] = {
            "status": "ready" if bdd_ready else "incomplete",
            "root_locator": source_root_locator("bdd100k", layout.bdd100k),
            "splits": splits,
        }
    if layout.cityscapes is None:
        sources["cityscapes"] = {
            "status": "missing",
            "expected_train_images": 2_975,
            "expected_val_images": 500,
        }
    else:
        splits = {}
        cityscapes_ready: bool = True
        for split in ("train", "val"):
            inspected_cityscapes: CityscapesSplitInventory = inspect_cityscapes_split(
                layout.cityscapes, split
            )
            expected_count: int = CITYSCAPES_EXPECTED_SPLIT_COUNTS[split]
            split_ready: bool = (
                len(inspected_cityscapes.images) == expected_count
                and len(inspected_cityscapes.masks) == expected_count
                and len(inspected_cityscapes.pairs) == expected_count
                and not inspected_cityscapes.images_without_masks
                and not inspected_cityscapes.masks_without_images
            )
            cityscapes_ready = cityscapes_ready and split_ready
            splits[split] = {
                "image_files": len(inspected_cityscapes.images),
                "semantic_masks": len(inspected_cityscapes.masks),
                "paired_files": len(inspected_cityscapes.pairs),
                "images_without_masks": len(inspected_cityscapes.images_without_masks),
                "masks_without_images": len(inspected_cityscapes.masks_without_images),
                "expected_files": expected_count,
                "status": "ready" if split_ready else "incomplete",
            }
        sources["cityscapes"] = {
            "status": "ready" if cityscapes_ready else "incomplete",
            "root_locator": source_root_locator("cityscapes", layout.cityscapes),
            "splits": splits,
        }
    report["complete"] = bool(layout.complete) and all(
        isinstance(source, dict) and source.get("status") == "ready"
        for source in sources.values()
    )
    return report
