# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared COCO 2017 + LVIS v1 annotation loaders.

Both datasets share the same image files at
``<COCO_IMG_ROOT>/{train,val}2017/``. COCO 2017 instances live at
``<COCO_ANN_DIR>/instances_{train,val}2017.json``;
LVIS v1 lives at ``<LVIS_ANN_DIR>/lvis_v1_{train,val}.json``.

LVIS uses COCO image IDs but its own 1203-category vocabulary with
frequency annotations (``f``/``c``/``r``) and per-image
``not_exhaustive_category_ids`` lists.  Consumers that count category
instances should respect the latter (counting categories flagged as
not-exhaustive in an image would produce wrong answers).

Public surface:
  * ``CategoryRef`` / ``DatasetIndex`` -- data containers.
  * ``load_split(split)`` -- build the index for ``"train"`` or ``"val"``.
  * ``resolve_record(record, idx)`` -- map an M1.7-style JSONL record
    (with ``ann_refs``) to the underlying COCO/LVIS annotation dicts.
  * ``ann_bbox_xyxy(ann)`` / ``union_bboxes(anns)`` -- geometry helpers.

Run as a script for a tiny CLI lookup over an M1.7-style JSONL:

    python -m stove.coco_lvis lookup \\
        --jsonl /path/to/artifacts/M1.7_pruner_data/val.jsonl \\
        --id 42

Built originally for ``exprs/M1.7_pruner_data/``; promoted to ``stove/``
because the same load + resolve flow is reusable by any downstream
training or eval that consumes M1.7's JSONL output.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

COCO_ANN_DIR = Path("/path/to/coco/annotations")
LVIS_ANN_DIR = Path("/path/to/lvis")
COCO_IMG_ROOT = Path("/path/to/coco")


# ---------------------------------------------------------------------------
# Category union
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CategoryRef:
    """A single category from either COCO or LVIS.

    The same conceptual category may appear twice in the union (once from
    COCO with id=18, once from LVIS with id=225) -- we keep both because
    their ID spaces are independent and their per-image presence lists
    don't line up. The sampler treats them as distinct entries; the
    prompt text uses ``display_name`` which is identical across sources
    for shared concepts.
    """

    name: str  # raw name as it appears in the source (LVIS uses underscores)
    display_name: str  # underscores stripped, ready for prompt insertion
    source: str  # "coco" or "lvis"
    cat_id: int  # source-local category id
    supercategory: Optional[str]
    lvis_frequency: Optional[str]  # "f"/"c"/"r" for LVIS; None for COCO


# ---------------------------------------------------------------------------
# Per-split index
# ---------------------------------------------------------------------------


@dataclass
class DatasetIndex:
    """Aggregated COCO + LVIS index for one split.

    Cheap lookups:
      * ``cat_to_images[(source, cat_id)] -> list[image_id]``
      * ``image_to_cats[image_id] -> set[(source, cat_id)]``
      * ``image_to_anns[(image_id, source, cat_id)] -> list[ann_id]``
      * ``image_dims[image_id] -> (h, w)``
      * ``image_not_exhaustive[image_id] -> set[lvis_cat_id]``
      * ``ann_by_id[(source, ann_id)] -> annotation dict``
    """

    split: str  # "train" or "val"
    coco: object  # pycocotools.COCO instance
    lvis: object  # lvis.LVIS instance
    categories: list[CategoryRef] = field(default_factory=list)
    cat_by_key: dict[tuple[str, int], CategoryRef] = field(default_factory=dict)
    cat_to_images: dict[tuple[str, int], list[int]] = field(default_factory=dict)
    image_to_cats: dict[int, set[tuple[str, int]]] = field(default_factory=dict)
    image_to_anns: dict[tuple[int, str, int], list[int]] = field(default_factory=dict)
    image_dims: dict[int, tuple[int, int]] = field(default_factory=dict)
    image_not_exhaustive: dict[int, set[int]] = field(default_factory=dict)
    ann_by_id: dict[tuple[str, int], dict] = field(default_factory=dict)
    # Some LVIS-val images live under COCO's train2017/ (LVIS expanded the
    # val image pool with what COCO had labeled as train). We record the
    # actual subdir per image_id from the source ``coco_url`` field.
    image_subdir: dict[int, str] = field(default_factory=dict)

    def image_path(self, image_id: int) -> str:
        # COCO file_name is "000000123456.jpg" -- the 12-digit zero-padded id.
        # The subdir is either "train2017" or "val2017"; default to the split's
        # subdir, override via image_subdir for the LVIS-val crossover cases.
        subdir = self.image_subdir.get(image_id, f"{self.split}2017")
        return str(COCO_IMG_ROOT / subdir / f"{image_id:012d}.jpg")

    def lookup_ann(self, source: str, ann_id: int) -> dict:
        """Return the underlying COCO/LVIS annotation dict for ``(source, ann_id)``.

        Raises ``KeyError`` if not present. The returned dict has the
        source's native shape: ``segmentation`` (polygon list or RLE),
        ``bbox`` (``[x, y, w, h]``), ``area``, ``category_id``,
        ``image_id``, and LVIS-specific fields when applicable.
        """
        return self.ann_by_id[(source, int(ann_id))]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _strip_display(raw: str) -> str:
    """Normalize a source-native category name for use in prompts.

    Two LVIS-specific cleanups:
      * underscores -> spaces (``"baseball_bat"`` -> ``"baseball bat"``)
      * strip parenthetical sense-disambiguators (LVIS uses these to
        distinguish homonyms, e.g. ``"bat_(animal)"`` vs
        ``"bat_(baseball)"``).  The parenthetical breaks pluralization
        ("flip-flop (sandal)s" instead of "flip-flops") and reads
        awkwardly in a natural-language prompt.  Stripping loses the
        sense info, but the underlying ``CategoryRef.name`` and
        ``cat_id`` still disambiguate downstream.

    COCO category names contain neither pattern, so this is a no-op
    for COCO inputs.
    """
    import re

    out = raw.replace("_", " ")
    # Remove any "(...)" group plus any leading whitespace, then collapse
    # double spaces and trim.
    out = re.sub(r"\s*\([^)]*\)", "", out)
    return re.sub(r"\s+", " ", out).strip()


def load_split(split: str) -> DatasetIndex:
    """Load COCO + LVIS for one split and build all indexes.

    Heavy: ~8s for val, ~3min for train due to LVIS train JSON
    size (~1.1GB). Cache the result in the caller; don't call repeatedly.
    """
    from lvis import LVIS

    # Imported lazily so this module can be imported on the login node
    # without pycocotools / lvis present (e.g., for reading types).
    from pycocotools.coco import COCO

    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")

    coco_path = COCO_ANN_DIR / f"instances_{split}2017.json"
    lvis_path = LVIS_ANN_DIR / f"lvis_v1_{split}.json"
    if not coco_path.exists():
        raise FileNotFoundError(coco_path)
    if not lvis_path.exists():
        raise FileNotFoundError(lvis_path)

    coco = COCO(str(coco_path))
    lvis = LVIS(str(lvis_path))

    idx = DatasetIndex(split=split, coco=coco, lvis=lvis)

    # --- COCO categories ---
    for cat_id in coco.getCatIds():
        cat = coco.loadCats([cat_id])[0]
        ref = CategoryRef(
            name=cat["name"],
            display_name=_strip_display(cat["name"]),
            source="coco",
            cat_id=cat_id,
            supercategory=cat.get("supercategory"),
            lvis_frequency=None,
        )
        idx.categories.append(ref)
        idx.cat_by_key[("coco", cat_id)] = ref
        img_ids = coco.getImgIds(catIds=[cat_id])
        idx.cat_to_images[("coco", cat_id)] = list(img_ids)

    # --- LVIS categories ---
    for cat_id in lvis.get_cat_ids():
        cat = lvis.load_cats([cat_id])[0]
        ref = CategoryRef(
            name=cat["name"],
            display_name=_strip_display(cat["name"]),
            source="lvis",
            cat_id=cat_id,
            supercategory=cat.get(
                "synset"
            ),  # LVIS has no supercategory; synset is the closest
            lvis_frequency=cat.get("frequency"),
        )
        idx.categories.append(ref)
        idx.cat_by_key[("lvis", cat_id)] = ref
        # LVIS exposes the reverse cat -> image index as ``cat_img_map``.
        img_ids = lvis.cat_img_map.get(cat_id, [])
        idx.cat_to_images[("lvis", cat_id)] = list(img_ids)

    # --- COCO annotations + image dims ---
    for img_id in coco.getImgIds():
        img = coco.loadImgs([img_id])[0]
        idx.image_dims[img_id] = (int(img["height"]), int(img["width"]))
        idx.image_to_cats.setdefault(img_id, set())
        idx.image_not_exhaustive.setdefault(img_id, set())
        idx.image_subdir.setdefault(img_id, f"{split}2017")
    for ann in coco.loadAnns(coco.getAnnIds()):
        img_id = ann["image_id"]
        cat_id = ann["category_id"]
        ann_id = ann["id"]
        idx.image_to_cats[img_id].add(("coco", cat_id))
        idx.image_to_anns.setdefault((img_id, "coco", cat_id), []).append(ann_id)
        idx.ann_by_id[("coco", ann_id)] = ann

    # --- LVIS annotations + image-level not_exhaustive lists ---
    for img_id in lvis.get_img_ids():
        img = lvis.load_imgs([img_id])[0]
        # LVIS may include images COCO doesn't; record dims if new.
        idx.image_dims.setdefault(img_id, (int(img["height"]), int(img["width"])))
        idx.image_to_cats.setdefault(img_id, set())
        not_exh = set(img.get("not_exhaustive_category_ids") or [])
        idx.image_not_exhaustive.setdefault(img_id, set()).update(not_exh)
        # LVIS-val pulls some images from COCO's train2017/. Use the
        # ``coco_url`` to figure out which subdir on disk holds the file.
        coco_url = img.get("coco_url") or ""
        if "/train2017/" in coco_url:
            idx.image_subdir[img_id] = "train2017"
        elif "/val2017/" in coco_url:
            idx.image_subdir[img_id] = "val2017"
        else:
            idx.image_subdir.setdefault(img_id, f"{split}2017")
    for ann in lvis.load_anns(lvis.get_ann_ids()):
        img_id = ann["image_id"]
        cat_id = ann["category_id"]
        ann_id = ann["id"]
        idx.image_to_cats[img_id].add(("lvis", cat_id))
        idx.image_to_anns.setdefault((img_id, "lvis", cat_id), []).append(ann_id)
        idx.ann_by_id[("lvis", ann_id)] = ann

    return idx


# ---------------------------------------------------------------------------
# Record-level resolution (M1.7 JSONL -> annotation dicts)
# ---------------------------------------------------------------------------


def resolve_record(record: dict, idx: DatasetIndex) -> list[dict]:
    """Resolve an M1.7-style record's ``ann_refs`` to the raw annotation
    dicts via ``idx.ann_by_id``.

    A "record" here is any dict with an ``ann_refs`` field of the shape::

        [{"source": "coco"|"lvis", "ann_id": int, ...}, ...]

    The returned list preserves the input order and skips any refs
    whose ``(source, ann_id)`` isn't in ``idx`` (warns to stderr instead
    of raising, so a single dataset/index mismatch doesn't kill a
    notebook).
    """
    out: list[dict] = []
    for ref in record.get("ann_refs", []):
        key = (ref["source"], int(ref["ann_id"]))
        ann = idx.ann_by_id.get(key)
        if ann is None:
            print(
                f"warning: ann_ref {key} not found in {idx.split} index",
                file=sys.stderr,
            )
            continue
        out.append(ann)
    return out


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def ann_bbox_xyxy(ann: dict) -> tuple[float, float, float, float]:
    """Convert a COCO-style ``[x, y, w, h]`` bbox to ``[x1, y1, x2, y2]``."""
    x, y, w, h = ann["bbox"]
    return (float(x), float(y), float(x + w), float(y + h))


def union_bboxes(anns: Iterable[dict]) -> list[tuple[float, float, float, float]]:
    return [ann_bbox_xyxy(a) for a in anns]


# ---------------------------------------------------------------------------
# CLI: lookup
# ---------------------------------------------------------------------------


def _cmd_lookup(args: argparse.Namespace) -> int:
    jsonl_path = Path(args.jsonl)
    if not jsonl_path.exists():
        print(f"error: jsonl not found: {jsonl_path}", file=sys.stderr)
        return 1

    # Find the target record by id (defaults to first).
    target = None
    with jsonl_path.open() as f:
        for line in f:
            rec = json.loads(line)
            if args.id is None or rec.get("id") == args.id:
                target = rec
                break
    if target is None:
        print(f"error: id={args.id} not found in {jsonl_path}", file=sys.stderr)
        return 2

    split = args.split or ("train" if "train" in jsonl_path.name else "val")
    print(f"# Loading {split} index (~8s for val, ~3min for train)...", file=sys.stderr)
    idx = load_split(split)
    anns = resolve_record(target, idx)

    out = {
        "id": target.get("id"),
        "image_id": target.get("image_id"),
        "image_path": idx.image_path(target["image_id"]),
        "prompt": target.get("prompt"),
        "answer": target.get("answer"),
        "is_negative": target.get("is_negative"),
        "n_annotations": len(anns),
        "annotations": [
            {
                "source": ref["source"],
                "ann_id": ref["ann_id"],
                "category_name": ref.get("category_name"),
                "bbox": ann.get("bbox"),
                "area": ann.get("area"),
                "segmentation_kind": (
                    "polygon" if isinstance(ann.get("segmentation"), list) else "rle"
                ),
                "n_polygon_pieces": (
                    len(ann["segmentation"])
                    if isinstance(ann.get("segmentation"), list)
                    else None
                ),
            }
            for ref, ann in zip(target["ann_refs"], anns)
        ],
    }
    print(json.dumps(out, indent=2))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subs = p.add_subparsers(dest="cmd", required=True)

    lookup = subs.add_parser(
        "lookup",
        help="Resolve an M1.7-style JSONL record's ann_refs to annotation dicts.",
    )
    lookup.add_argument("--jsonl", required=True, help="Path to a JSONL file.")
    lookup.add_argument(
        "--id", type=int, default=None, help="Record id; defaults to the first record."
    )
    lookup.add_argument(
        "--split",
        choices=("train", "val"),
        default=None,
        help="Override the split inferred from the jsonl filename.",
    )
    lookup.set_defaults(func=_cmd_lookup)

    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
