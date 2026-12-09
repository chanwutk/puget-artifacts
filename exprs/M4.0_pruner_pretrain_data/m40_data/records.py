# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Typed in-memory records shared by M4.0 construction phases."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path


class Split(StrEnum):
    """Resolved global corpus split."""

    TRAIN = "train"
    VAL = "val"


class Coverage(StrEnum):
    """Per-image canonical-category evidence state."""

    PRESENT = "present"
    ABSENT = "confirmed_absent"
    UNKNOWN = "unknown"


class PromptFamily(StrEnum):
    """Question wording family."""

    LOCATE = "locate"
    COUNT = "count"


class NegativeKind(StrEnum):
    """Negative prompt provenance."""

    NONE = "none"
    RANDOM = "random"
    HARD = "hard"


@dataclass(frozen=True, slots=True)
class SourceRef:
    """One native dataset reference contributing to a physical image.

    Attributes:
        source (str): Dataset name.
        source_split (str): Official source-local split.
        image_id (str): Native image identifier.
        relative_path (str): Dataset-root-relative image path.
        annotation_ref (str): Native annotation identifier or relative path.
    """

    source: str
    source_split: str
    image_id: str
    relative_path: str
    annotation_ref: str


@dataclass(frozen=True, slots=True)
class MaskRef:
    """A canonical-category mask associated with one image.

    Attributes:
        category_id (str): Stable canonical category ID.
        mask_path (Path | None): Optional categorical/binary mask path.
        mask_value (int | None): Pixel value selecting the category.
        polygon_xy (tuple[tuple[float, float], ...] | None): Optional polygon.
        rle_counts (tuple[int, ...] | None): Optional uncompressed COCO RLE counts.
        coco_segmentation_json (str | None): Optional polygon/RLE JSON decoded
            through pycocotools for exact COCO-family compatibility.
        is_crowd (bool): Whether foreground came from crowd/group annotation.
        is_ignore (bool): Whether this mask describes void pixels.
        contributor (str): Reversible native annotation provenance.
    """

    category_id: str
    mask_path: Path | None = None
    mask_value: int | None = None
    polygon_xy: tuple[tuple[float, float], ...] | None = None
    rle_counts: tuple[int, ...] | None = None
    coco_segmentation_json: str | None = None
    is_crowd: bool = False
    is_ignore: bool = False
    contributor: str = ""


@dataclass(slots=True)
class CanonicalImage:
    """One deduplicated physical image before prompt/view expansion.

    Attributes:
        physical_id (str): Canonical decoded-pixel digest.
        image_path (Path): Locally resolved source image path.
        width (int): Canonical decoded width.
        height (int): Canonical decoded height.
        split (Split): Global validation-wins split.
        source_refs (tuple[SourceRef, ...]): All contributing native records.
        masks (tuple[MaskRef, ...]): Canonical masks with provenance.
        coverage (dict[str, Coverage]): Category evidence after closure.
        source_aggregate (str): Broad or high-resolution quota stratum.
        provenance_stratum (str): Disjoint source provenance stratum.
    """

    physical_id: str
    image_path: Path
    width: int
    height: int
    split: Split
    source_refs: tuple[SourceRef, ...]
    masks: tuple[MaskRef, ...]
    coverage: dict[str, Coverage]
    source_aggregate: str
    provenance_stratum: str


@dataclass(frozen=True, slots=True)
class Category:
    """A canonical category and its prompt-facing metadata.

    Attributes:
        category_id (str): Stable content-derived identifier.
        display_name (str): Deterministic singular prompt text.
        plural_name (str): Frozen plural prompt text.
        countable (bool): Whether count wording is permitted.
        resolved (bool): Whether semantic mapping is confident enough for negatives.
        synset (str | None): Optional pinned WordNet synset.
        native_mappings (tuple[str, ...]): Source-qualified native labels.
        ancestors (tuple[str, ...]): Existing canonical ancestors.
    """

    category_id: str
    display_name: str
    plural_name: str
    countable: bool
    resolved: bool
    synset: str | None = None
    native_mappings: tuple[str, ...] = ()
    ancestors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SurfaceForm:
    """One versioned prompt spelling for a canonical category.

    A surface form changes only the text shown to the text encoder.  Its
    canonical category remains the sole owner of supervision and masks.

    Attributes:
        surface_form_id (str): Stable content-derived surface-form identifier.
        canonical_category_id (str): Canonical category receiving supervision.
        singular (str): Singular wording used where grammar requires it.
        plural (str): Frozen plural wording used by locate/count templates.
        provenance (str): Human-readable origin of the approved wording.
        prompt_eligible (bool): Whether generation may select this wording.
        lexicon_version (str): Version of the complete surface-form inventory.
    """

    surface_form_id: str
    canonical_category_id: str
    singular: str
    plural: str
    provenance: str
    prompt_eligible: bool
    lexicon_version: str


@dataclass(frozen=True, slots=True)
class PromptRecord:
    """A shared base prompt used by both visual routes.

    Attributes:
        base_example_id (str): Stable prompt identity.
        physical_id (str): Referenced physical image.
        split (Split): Resolved split.
        prompt_text (str): Fully rendered question.
        family (PromptFamily): Locate or count wording.
        template_set_version (str): Version of the complete wording inventory.
        template_id (str): Versioned template identifier.
        target_category_ids (tuple[str, ...]): Sorted requested categories.
        target_present (bool): Whether all requested categories are present.
        negative_kind (NegativeKind): Negative provenance.
        source_aggregate (str): Broad/high-resolution quota stratum.
        provenance_stratum (str): Disjoint source stratum.
        semantic_example_id (str): Surface-independent prompt identity used for
            lexical-equivalence checks and deterministic visual-view selection.
        lexicon_version (str): Version of the surface-form inventory.
        target_surface_form_ids (tuple[str, ...]): Surface IDs positionally
            aligned with ``target_category_ids``.
    """

    base_example_id: str
    physical_id: str
    split: Split
    prompt_text: str
    family: PromptFamily
    template_set_version: str
    template_id: str
    target_category_ids: tuple[str, ...]
    target_present: bool
    negative_kind: NegativeKind
    source_aggregate: str
    provenance_stratum: str
    # Empty defaults keep legacy v1/v2 diagnostic fixtures readable.  The v3
    # publisher validates and rejects missing lexical identity fields.
    semantic_example_id: str = ""
    lexicon_version: str = ""
    target_surface_form_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ViewRecord:
    """One route-specific geometry and label row.

    Attributes:
        sample_id (str): Stable prompt/view identity.
        vision_view_id (str): Prompt-independent image/geometry identity.
        base_example_id (str): Shared prompt foreign key.
        physical_id (str): Physical-image identity for leakage audits.
        split (Split): Resolved split.
        route (str): ``patch32`` or ``naflex``.
        view_kind (str): Global, tile, or NaFlex whole image.
        resize_height (int): Height before optional crop.
        resize_width (int): Width before optional crop.
        crop_top (int | None): Half-open crop top.
        crop_left (int | None): Half-open crop left.
        crop_bottom (int | None): Half-open crop bottom.
        crop_right (int | None): Half-open crop right.
        canvas_top (int | None): Enclosing aligned-canvas top in resized pixels.
        canvas_left (int | None): Enclosing aligned-canvas left in resized pixels.
        canvas_bottom (int | None): Enclosing aligned-canvas bottom in resized pixels.
        canvas_right (int | None): Enclosing aligned-canvas right in resized pixels.
        grid_height (int): Label grid height.
        grid_width (int): Label grid width.
        labels (tuple[bool, ...]): Row-major direct scorer-token labels.
        requested_category_present (bool): Whether any requested-category
            foreground pixel remains after the view's resize/crop transform.
        positive_cells (int): Number of positive label cells.
        repeat_count (int): Explicit route-specific training multiplicity.
        resolution_bucket (str | None): NaFlex resize-policy bucket.
        requested_patch_cap (int | None): Requested NaFlex cap.
        selected_patch_cap (int | None): Actual NaFlex cap.
        native_patch_area (float | None): Continuous native patch area.
        applied_scale (float): Resize scale relative to source dimensions.
        ignore_disagreement_cells (int): Diagnostic alternative-denominator changes.
    """

    sample_id: str
    vision_view_id: str
    base_example_id: str
    physical_id: str
    split: Split
    route: str
    view_kind: str
    resize_height: int
    resize_width: int
    crop_top: int | None
    crop_left: int | None
    crop_bottom: int | None
    crop_right: int | None
    grid_height: int
    grid_width: int
    labels: tuple[bool, ...]
    requested_category_present: bool
    positive_cells: int
    repeat_count: int = 1
    resolution_bucket: str | None = None
    requested_patch_cap: int | None = None
    selected_patch_cap: int | None = None
    native_patch_area: float | None = None
    applied_scale: float = 1.0
    ignore_disagreement_cells: int = 0
    # These nullable defaults retain in-memory compatibility with v1-v3 rows.
    # Corpus v4 validation requires all four fields for every Patch32 tile.
    canvas_top: int | None = None
    canvas_left: int | None = None
    canvas_bottom: int | None = None
    canvas_right: int | None = None


@dataclass(slots=True)
class BuildAudit:
    """Mutable counters and warnings accumulated during a build.

    Attributes:
        counts (dict[str, int]): Named deterministic event counters.
        warnings (list[str]): Non-fatal achieved-versus-target messages.
    """

    counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def increment(self, key: str, amount: int = 1) -> None:
        """Increase one audit counter.

        Args:
            key (str): Counter name.
            amount (int): Signed increment.

        Returns:
            None.
        """
        self.counts[key] = self.counts.get(key, 0) + amount
