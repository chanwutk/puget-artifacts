# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Content identities for source masks used by derived M4 artifacts."""

from __future__ import annotations

import json
from collections.abc import Sequence, Set as AbstractSet
from hashlib import sha256
from pathlib import Path
from typing import Any

from .records import CanonicalImage, MaskRef


def _file_digest(path: Path) -> str:
    """Hash one regular, non-symlink source file.

    Args:
        path (Path): Source file to authenticate.

    Returns:
        str: Lower-case SHA-256 hexadecimal digest.

    Raises:
        RuntimeError: The path is missing, non-regular, or a symbolic link.
    """
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"source mask is missing or unsafe: {path}")
    # ``hashlib`` does not expose a public concrete hash-object type.
    digest: Any = sha256()
    with path.open("rb") as stream:
        while True:
            block: bytes = stream.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def ordered_string_digest(values: Sequence[str]) -> str:
    """Hash an already ordered sequence with unambiguous length framing.

    Args:
        values (Sequence[str]): Stable ordered strings.

    Returns:
        str: Lower-case SHA-256 hexadecimal digest.
    """
    # ``hashlib`` does not expose a public concrete hash-object type.
    digest: Any = sha256()
    for value in values:
        encoded: bytes = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def mask_source_identity(
    images: Sequence[CanonicalImage],
    physical_ids: AbstractSet[str],
) -> dict[str, object]:
    """Hash native mask inputs and exact reference semantics for selected images.

    File paths are intentionally excluded from the returned identity so moving a
    pinned dataset root does not change it. File content, inline encodings,
    canonical category mappings, ignore/crowd flags, and contributor identities
    are all bound. This is shared by M4.0's posthoc audit and M4.1's paired-target
    preparation so the two artifacts use one source-mask identity contract.

    Args:
        images (Sequence[CanonicalImage]): Reconstructed canonical sources.
        physical_ids (AbstractSet[str]): Physical images in the snapshot scope.

    Returns:
        dict[str, object]: Counts and framed SHA-256 content/reference digests.

    Raises:
        RuntimeError: A selected image is absent/duplicated or a mask is unsafe
            or lacks exactly one encoding.
    """
    selected: list[CanonicalImage] = sorted(
        (image for image in images if image.physical_id in physical_ids),
        key=lambda image: image.physical_id,
    )
    selected_ids: set[str] = {image.physical_id for image in selected}
    if len(selected_ids) != len(selected):
        raise RuntimeError("mask identity contains duplicate physical images")
    missing: list[str] = sorted(set(physical_ids) - selected_ids)
    if missing:
        raise RuntimeError(f"mask identity lacks {len(missing)} physical images")

    file_digests: dict[Path, str] = {}
    reference_rows: list[str] = []
    image: CanonicalImage
    for image in selected:
        reference: MaskRef
        for reference in image.masks:
            modes: int = sum(
                value is not None
                for value in (
                    reference.mask_path,
                    reference.polygon_xy,
                    reference.rle_counts,
                    reference.coco_segmentation_json,
                )
            )
            if modes != 1:
                raise RuntimeError("mask reference must have exactly one encoding")
            encoding: dict[str, object]
            if reference.mask_path is not None:
                mask_path: Path = reference.mask_path
                digest: str | None = file_digests.get(mask_path)
                if digest is None:
                    digest = _file_digest(mask_path)
                    file_digests[mask_path] = digest
                encoding = {"mask_file_sha256": digest}
            elif reference.polygon_xy is not None:
                encoding = {"polygon_xy": reference.polygon_xy}
            elif reference.rle_counts is not None:
                encoding = {"rle_counts": reference.rle_counts}
            elif reference.coco_segmentation_json is not None:
                encoding = {
                    "coco_segmentation_sha256": sha256(
                        reference.coco_segmentation_json.encode("utf-8")
                    ).hexdigest()
                }
            else:
                raise AssertionError("validated mask reference lost its encoding")
            reference_rows.append(
                json.dumps(
                    {
                        "physical_id": image.physical_id,
                        "category_id": reference.category_id,
                        "mask_value": reference.mask_value,
                        "encoding": encoding,
                        "is_crowd": reference.is_crowd,
                        "is_ignore": reference.is_ignore,
                        "contributor": reference.contributor,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
    file_rows: list[str] = sorted(file_digests.values())
    return {
        "physical_image_count": len(selected),
        "mask_reference_count": len(reference_rows),
        "mask_file_count": len(file_digests),
        "mask_file_content_sha256": ordered_string_digest(file_rows),
        "mask_reference_sha256": ordered_string_digest(sorted(reference_rows)),
    }
