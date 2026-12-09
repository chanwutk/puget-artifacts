# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Atomic typed-Parquet publication and fail-closed manifest verification."""

from __future__ import annotations

import itertools
import json
import os
from collections.abc import Iterator
from dataclasses import asdict
from hashlib import sha256
from heapq import merge
from pathlib import Path
from typing import Callable, Iterable, Mapping, NamedTuple, Sequence, TypeVar

import pyarrow as pa
import pyarrow.parquet as pq

from .config import (
    BuildConfig,
    CORPUS_SCHEMA_VERSION,
    M40_NATIVE_MULTISCALE_PATCH_CAP,
    NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION,
    PREVIOUS_CORPUS_SCHEMA_VERSION,
    SUPPORTED_CORPUS_SCHEMA_VERSIONS,
)
from .geometry import (
    geometry_identity,
    NAFLEX_DOWNSCALE_VIEW_KIND,
    NAFLEX_NATIVE_MULTISCALE_GEOMETRY_VERSION,
    naflex_native_multiscale_recipes,
    NAFLEX_NO_DOWNSCALE_VIEW_KIND,
    NAFLEX_PATCH_SIZE,
    NaFlexRecipe,
    PATCH32_TILE_SIZE,
    patch32_tiled_branches,
    PATCH32_TILED_GEOMETRY_VERSION,
    ViewRecipe,
)
from .lexicon import LEXICON_VERSION, surface_form_identity
from .overlays import write_representative_overlays
from .prompts import base_example_identity, semantic_example_identity
from .records import (
    CanonicalImage,
    Category,
    Coverage,
    NegativeKind,
    PromptRecord,
    SourceRef,
    SurfaceForm,
    ViewRecord,
)
from .taxonomy import Taxonomy
from .templates import (
    COUNT_TEMPLATES,
    LOCATE_TEMPLATES,
    render_prompt,
    TEMPLATE_SET_VERSION,
)
from .views import recipe_from_view, sample_identity

# Publication converts no more than this many Python records into Arrow at
# once.  In particular, a 96-MiB NaFlex shard can contain hundreds of millions
# of logical booleans whose Python-list representation would otherwise be far
# larger than the packed Arrow column.
ARROW_BATCH_ROWS: int = 2_048

# Generic record type accepted by the bounded-memory shard writer.
RecordT = TypeVar("RecordT")


class PromptImageMetadata(NamedTuple):
    """Prompt-table metadata shared by every prompt for one image.

    Attributes:
        image_root_key (str): Runtime source-root mapping key.
        image_relative_path (str): Path relative to that source root.
        source_refs_json (str): Compact reversible source references.
        mask_provenance_json (str): Compact mask-contributor provenance.
    """

    image_root_key: str
    image_relative_path: str
    source_refs_json: str
    mask_provenance_json: str


class LexiconInventory(NamedTuple):
    """Validated, flattened surface-form publication inventory.

    Attributes:
        rows (tuple[SurfaceForm, ...]): Stable category/form-sorted rows.
        by_id (dict[str, SurfaceForm]): Unique surface-form lookup.
        version (str): Exact supported lexicon version.
        content_sha256 (str): Deterministic digest of every form field.
    """

    rows: tuple[SurfaceForm, ...]
    by_id: dict[str, SurfaceForm]
    version: str
    content_sha256: str


PROMPT_SCHEMA: pa.Schema = pa.schema(
    [
        ("base_example_id", pa.string()),
        ("semantic_example_id", pa.string()),
        ("physical_id", pa.string()),
        ("split", pa.string()),
        ("prompt_text", pa.string()),
        ("family", pa.string()),
        ("template_set_version", pa.string()),
        ("template_id", pa.string()),
        ("lexicon_version", pa.string()),
        ("target_category_ids", pa.list_(pa.string())),
        ("target_surface_form_ids", pa.list_(pa.string())),
        ("target_present", pa.bool_()),
        ("negative_kind", pa.string()),
        ("source_aggregate", pa.string()),
        ("provenance_stratum", pa.string()),
        ("image_root_key", pa.string()),
        ("image_relative_path", pa.string()),
        ("source_width", pa.int32()),
        ("source_height", pa.int32()),
        ("source_refs_json", pa.string()),
        ("mask_provenance_json", pa.string()),
    ]
)

# Historical v1-v3 files have no enclosing-canvas coordinates.
LEGACY_VIEW_SCHEMA: pa.Schema = pa.schema(
    [
        ("sample_id", pa.string()),
        ("vision_view_id", pa.string()),
        ("base_example_id", pa.string()),
        ("physical_id", pa.string()),
        ("split", pa.string()),
        ("route", pa.string()),
        ("view_kind", pa.string()),
        ("resize_height", pa.int32()),
        ("resize_width", pa.int32()),
        ("crop_top", pa.int32()),
        ("crop_left", pa.int32()),
        ("crop_bottom", pa.int32()),
        ("crop_right", pa.int32()),
        ("grid_height", pa.int32()),
        ("grid_width", pa.int32()),
        ("labels", pa.list_(pa.bool_())),
        ("requested_category_present", pa.bool_()),
        ("positive_cells", pa.int32()),
        ("repeat_count", pa.int32()),
        ("resolution_bucket", pa.string()),
        ("requested_patch_cap", pa.int32()),
        ("selected_patch_cap", pa.int32()),
        ("native_patch_area", pa.float64()),
        ("applied_scale", pa.float64()),
        ("ignore_disagreement_cells", pa.int32()),
    ]
)

# Corpus v4 stores the aligned canvas separately from the absolute tile crop so
# consumers can reconstruct global tile coordinates without replaying a hash.
VIEW_SCHEMA: pa.Schema = pa.schema(
    [
        *list(LEGACY_VIEW_SCHEMA)[:13],
        ("canvas_top", pa.int32()),
        ("canvas_left", pa.int32()),
        ("canvas_bottom", pa.int32()),
        ("canvas_right", pa.int32()),
        *list(LEGACY_VIEW_SCHEMA)[13:],
    ]
)

VOCABULARY_SCHEMA: pa.Schema = pa.schema(
    [
        ("category_id", pa.string()),
        ("display_name", pa.string()),
        ("plural_name", pa.string()),
        ("countable", pa.bool_()),
        ("resolved", pa.bool_()),
        ("synset", pa.string()),
        ("native_mappings", pa.list_(pa.string())),
        ("ancestors", pa.list_(pa.string())),
        ("ancestor_paths_json", pa.string()),
        (
            "surface_forms",
            pa.list_(
                pa.struct(
                    [
                        ("surface_form_id", pa.string()),
                        ("canonical_category_id", pa.string()),
                        ("singular", pa.string()),
                        ("plural", pa.string()),
                        ("provenance", pa.string()),
                        ("prompt_eligible", pa.bool_()),
                        ("lexicon_version", pa.string()),
                    ]
                )
            ),
        ),
    ]
)

AUDIT_SCHEMA: pa.Schema = pa.schema(
    [
        ("entity", pa.string()),
        ("split", pa.string()),
        ("dimension", pa.string()),
        ("value", pa.string()),
        ("count", pa.int64()),
    ]
)


def _tiled_geometry_metadata() -> dict[str, object]:
    """Return the exact corpus-v4 tiled-view policy recorded in manifests.

    Returns:
        dict[str, object]: Stable JSON-compatible policy metadata.
    """
    return {
        "version": PATCH32_TILED_GEOMETRY_VERSION,
        "tile_size": PATCH32_TILE_SIZE,
        "ceil_resize_interpolation": "pil_bilinear",
        "floor_short_edge_rounding": "round_half_up",
        "floor_crop_offset": "sha256_modulo_inclusive",
        "tile_order": "row_major_non_overlapping",
        "repeat_policy": "equal_tile_weight",
    }


def _native_multiscale_geometry_metadata(patch_cap: int) -> dict[str, object]:
    """Return the exact opt-in corpus-v5 NaFlex transformation contract.

    Args:
        patch_cap (int): Exact v5 no-downscale Patch16 token count.

    Returns:
        dict[str, object]: Stable JSON-compatible policy metadata.

    Raises:
        ValueError: ``patch_cap`` is not the immutable v5 cap.
    """
    if patch_cap != M40_NATIVE_MULTISCALE_PATCH_CAP:
        raise ValueError(
            f"corpus v5 requires naflex_patch_cap={M40_NATIVE_MULTISCALE_PATCH_CAP}"
        )
    return {
        "version": NAFLEX_NATIVE_MULTISCALE_GEOMETRY_VERSION,
        "patch_size": NAFLEX_PATCH_SIZE,
        "view_kinds": {
            NAFLEX_DOWNSCALE_VIEW_KIND: {
                "axis_rounding": "nearest_multiple_32_positive_half_up",
                "post_round_scale": "one_half",
                "patch_cap": None,
            },
            NAFLEX_NO_DOWNSCALE_VIEW_KIND: {
                "axis_rounding": "nearest_multiple_16_positive_half_up",
                "cap_resize": "closest_aspect_preserving_patch16_grid_no_upscale",
                "patch_cap": patch_cap,
            },
        },
        "label_rasterization": "direct_from_source_mask_at_final_geometry",
        "repeat_policy": "equal_view_weight",
    }


def _v5_patch32_contract_metadata() -> dict[str, object]:
    """Describe corpus-v5's byte-preserving inheritance of Patch32 geometry.

    Returns:
        dict[str, object]: Stable inherited-contract metadata.
    """
    return {
        "inherited_from_schema": CORPUS_SCHEMA_VERSION,
        "geometry": _tiled_geometry_metadata(),
    }


def _view_schema(schema_version: str) -> pa.Schema:
    """Select the immutable view schema for one corpus revision.

    Args:
        schema_version (str): Supported corpus schema version.

    Returns:
        pa.Schema: Historical or canvas-aware view schema.

    Raises:
        ValueError: The schema version is unsupported.
    """
    if schema_version not in SUPPORTED_CORPUS_SCHEMA_VERSIONS:
        raise ValueError(f"unknown M4.0 schema: {schema_version}")
    return (
        VIEW_SCHEMA
        if schema_version
        in {CORPUS_SCHEMA_VERSION, NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION}
        else LEGACY_VIEW_SCHEMA
    )


def file_sha256(path: Path, block_bytes: int = 4 * 1024 * 1024) -> str:
    """Stream a file into SHA-256 without loading it in memory.

    Args:
        path (Path): Input file.
        block_bytes (int): Read block size.

    Returns:
        str: Hexadecimal digest.
    """
    digest = sha256()
    with path.open("rb") as handle:
        while True:
            block: bytes = handle.read(block_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _compact_json(value: object) -> str:
    """Serialize code-only metadata deterministically on one line.

    Args:
        value (object): JSON-compatible value.

    Returns:
        str: Compact sorted JSON.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _surface_form_row(surface_form: SurfaceForm) -> dict[str, object]:
    """Convert one surface form to its stable publication representation.

    Args:
        surface_form (SurfaceForm): Validated lexical row.

    Returns:
        dict[str, object]: JSON- and Arrow-compatible field mapping.
    """
    return {
        "surface_form_id": surface_form.surface_form_id,
        "canonical_category_id": surface_form.canonical_category_id,
        "singular": surface_form.singular,
        "plural": surface_form.plural,
        "provenance": surface_form.provenance,
        "prompt_eligible": surface_form.prompt_eligible,
        "lexicon_version": surface_form.lexicon_version,
    }


def _surface_form_content_digest(rows: Iterable[SurfaceForm]) -> str:
    """Hash every field of a stable-order surface-form sequence.

    Args:
        rows (Iterable[SurfaceForm]): Stable-order lexical records.

    Returns:
        str: Hexadecimal SHA-256 content digest.
    """
    digest = sha256()
    for row in rows:
        digest.update(_compact_json(_surface_form_row(row)).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _surface_lexicon_inventory(
    taxonomy: Taxonomy,
    surface_lexicon: Mapping[str, tuple[SurfaceForm, ...]],
) -> LexiconInventory:
    """Validate and flatten the complete versioned surface-form inventory.

    Validation is deliberately independent of prompt use: even an ineligible
    audit-only form is authenticated in ``vocabulary.parquet`` and the corpus
    manifest. This prevents a resumed publication from combining prompt rows
    with a subtly different vocabulary policy.

    Args:
        taxonomy (Taxonomy): Complete canonical vocabulary.
        surface_lexicon (Mapping[str, tuple[SurfaceForm, ...]]): Forms nested
            by canonical category ID.

    Returns:
        LexiconInventory: Stable validated rows, lookup, version, and digest.

    Raises:
        ValueError: Category coverage, row alignment, identity, or version is
            missing, duplicated, or unsupported.
    """
    category_ids: set[str] = {category.category_id for category in taxonomy.categories}
    if len(category_ids) != len(taxonomy.categories):
        raise ValueError("taxonomy duplicates a canonical category ID")
    lexical_category_ids: set[str] = set(surface_lexicon)
    if lexical_category_ids != category_ids:
        missing: list[str] = sorted(category_ids - lexical_category_ids)
        extra: list[str] = sorted(lexical_category_ids - category_ids)
        raise ValueError(
            f"surface lexicon/category roster mismatch: missing={missing} extra={extra}"
        )
    flattened: list[SurfaceForm] = []
    by_id: dict[str, SurfaceForm] = {}
    for category_id in sorted(category_ids):
        category_rows: tuple[SurfaceForm, ...] = surface_lexicon[category_id]
        if not category_rows:
            raise ValueError(f"surface lexicon category has no rows: {category_id}")
        lexical_spellings: set[tuple[str, str]] = set()
        for row in category_rows:
            if row.canonical_category_id != category_id:
                raise ValueError(
                    "surface-form row is nested under the wrong category: "
                    f"{row.surface_form_id}"
                )
            if row.lexicon_version != LEXICON_VERSION:
                raise ValueError(
                    f"unsupported surface-form lexicon: {row.lexicon_version!r}"
                )
            fields: tuple[str, ...] = (
                row.surface_form_id,
                row.singular,
                row.plural,
                row.provenance,
            )
            if any(not field for field in fields):
                raise ValueError("surface-form publication fields must be non-empty")
            expected_id: str = surface_form_identity(
                row.canonical_category_id,
                row.singular,
                row.plural,
                row.provenance,
                row.prompt_eligible,
                lexicon_version=row.lexicon_version,
            )
            if row.surface_form_id != expected_id:
                raise ValueError(
                    f"surface-form content identity mismatch: {row.surface_form_id}"
                )
            if row.surface_form_id in by_id:
                raise ValueError(
                    f"duplicate surface-form identity: {row.surface_form_id}"
                )
            spelling: tuple[str, str] = (row.singular, row.plural)
            if spelling in lexical_spellings:
                raise ValueError(
                    f"duplicate surface-form spelling for {category_id}: {spelling}"
                )
            lexical_spellings.add(spelling)
            by_id[row.surface_form_id] = row
            flattened.append(row)
    rows: tuple[SurfaceForm, ...] = tuple(
        sorted(
            flattened,
            key=lambda row: (row.canonical_category_id, row.surface_form_id),
        )
    )
    return LexiconInventory(
        rows=rows,
        by_id=by_id,
        version=LEXICON_VERSION,
        content_sha256=_surface_form_content_digest(rows),
    )


def _semantic_bridge_metadata(taxonomy: Taxonomy) -> dict[str, object]:
    """Serialize and authenticate semantic-bridge policy and provenance.

    Args:
        taxonomy (Taxonomy): Canonical vocabulary carrying its bridge policy.

    Returns:
        dict[str, object]: Version, full policy, and deterministic digest.

    Raises:
        ValueError: The policy version is empty or a hierarchy edge cites an
            undeclared bridge identifier.
    """
    policy: dict[str, object] = asdict(taxonomy.semantic_bridges)
    version: object = policy.get("version")
    if not isinstance(version, str) or not version:
        raise ValueError("semantic bridge policy version must be non-empty")
    declared_ids: set[str] = {
        bridge.bridge_id
        for bridge in (
            *taxonomy.semantic_bridges.native_synset_bridges,
            *taxonomy.semantic_bridges.parent_bridges,
        )
    }
    for edge in taxonomy.hierarchy_edges:
        unknown_ids: set[str] = set(edge.bridge_ids) - declared_ids
        if unknown_ids:
            raise ValueError(
                "hierarchy edge cites undeclared semantic bridges: "
                f"{sorted(unknown_ids)}"
            )
    content_sha256: str = sha256(_compact_json(policy).encode("utf-8")).hexdigest()
    return {
        "version": version,
        "content_sha256": content_sha256,
        "policy": policy,
    }


def _ordered_identity_digest(values: Iterable[str]) -> str:
    """Hash an ordered string sequence without constructing one giant payload.

    Args:
        values (Iterable[str]): Stable-order identity strings.

    Returns:
        str: Hexadecimal SHA-256 digest.
    """
    digest = sha256()
    for value in values:
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _publication_contract(
    config: BuildConfig,
    taxonomy: Taxonomy,
    lexicon_inventory: LexiconInventory | None,
    images: tuple[CanonicalImage, ...],
    prompts: tuple[PromptRecord, ...],
    patch32_views: tuple[ViewRecord, ...],
    naflex_views: tuple[ViewRecord, ...],
    source_metadata: Mapping[str, object],
) -> dict[str, object]:
    """Build the identity gate for safely reusing atomically closed shards.

    Args:
        config (BuildConfig): Frozen generation configuration.
        taxonomy (Taxonomy): Canonical vocabulary and semantic bridge policy.
        lexicon_inventory (LexiconInventory | None): Validated lexical policy,
            required for corpus v3-v5 and absent for older diagnostics.
        images (tuple[CanonicalImage, ...]): Physical source records.
        prompts (tuple[PromptRecord, ...]): Stable-ID-sorted prompt records.
        patch32_views (tuple[ViewRecord, ...]): Stable-ID-sorted Patch32 rows.
        naflex_views (tuple[ViewRecord, ...]): Stable-ID-sorted NaFlex rows.
        source_metadata (Mapping[str, object]): Pinned source metadata.

    Returns:
        dict[str, object]: Compact deterministic resume contract.
    """
    image_identities: Iterable[str] = (
        f"{image.physical_id}:{image.split.value}" for image in images
    )
    prompt_identities: Iterable[str] = (
        f"{prompt.base_example_id}:{prompt.split.value}" for prompt in prompts
    )
    source_payload: bytes = _compact_json(dict(source_metadata)).encode("utf-8")
    bridge_metadata: dict[str, object] = _semantic_bridge_metadata(taxonomy)
    contract: dict[str, object] = {
        "config_sha256": config.digest(),
        "source_metadata_sha256": sha256(source_payload).hexdigest(),
        "prompt_template_set_version": TEMPLATE_SET_VERSION,
        "semantic_bridge_policy_sha256": bridge_metadata["content_sha256"],
        "semantic_bridge_policy_version": bridge_metadata["version"],
        "physical_images": len(images),
        "base_prompts": len(prompts),
        "patch32_views": len(patch32_views),
        "naflex_views": len(naflex_views),
        "physical_identity_sha256": _ordered_identity_digest(image_identities),
        "prompt_identity_sha256": _ordered_identity_digest(prompt_identities),
        "patch32_identity_sha256": _view_content_digest(patch32_views),
        "naflex_identity_sha256": _view_content_digest(naflex_views),
    }
    if config.schema_version == CORPUS_SCHEMA_VERSION:
        contract["tiled_geometry"] = _tiled_geometry_metadata()
    if config.schema_version == NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION:
        contract["tiled_geometry"] = _tiled_geometry_metadata()
        contract["patch32_contract"] = _v5_patch32_contract_metadata()
        contract["native_multiscale_geometry"] = _native_multiscale_geometry_metadata(
            config.naflex_patch_cap
        )
    if lexicon_inventory is not None:
        contract["surface_lexicon_sha256"] = lexicon_inventory.content_sha256
        contract["surface_lexicon_version"] = lexicon_inventory.version
    return contract


def _view_content_digest(views: tuple[ViewRecord, ...]) -> str:
    """Hash ordered view identities, repeats, and exact Boolean labels.

    Args:
        views (tuple[ViewRecord, ...]): Stable-ID-sorted route rows.

    Returns:
        str: Hexadecimal SHA-256 content digest.
    """
    digest = sha256()
    for view in views:
        digest.update(view.sample_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(view.repeat_count.to_bytes(4, "little", signed=False))
        digest.update(view.grid_height.to_bytes(4, "little", signed=False))
        digest.update(view.grid_width.to_bytes(4, "little", signed=False))
        digest.update(bytes(view.labels))
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: object) -> None:
    """Write compact JSON through an atomic sibling rename.

    Args:
        path (Path): Final JSON path.
        value (object): JSON-compatible value.

    Returns:
        None.
    """
    temporary: Path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(f"{_compact_json(value)}\n", encoding="utf-8")
    os.replace(temporary, path)


def _prompt_row(
    prompt: PromptRecord,
    image_map: Mapping[str, CanonicalImage],
    metadata_cache: dict[str, PromptImageMetadata] | None = None,
) -> dict[str, object]:
    """Convert one prompt to its Arrow-facing row.

    Args:
        prompt (PromptRecord): Shared base prompt.
        image_map (Mapping[str, CanonicalImage]): Physical-image lookup.
        metadata_cache (dict[str, PromptImageMetadata] | None): Optional
            per-image serialization cache shared across prompt rows.

    Returns:
        dict[str, object]: Schema-compatible row.
    """
    image: CanonicalImage = image_map[prompt.physical_id]
    metadata: PromptImageMetadata | None = (
        metadata_cache.get(prompt.physical_id) if metadata_cache is not None else None
    )
    if metadata is None:
        primary_ref: SourceRef = image.source_refs[0]
        # LVIS images are hosted by the COCO release even though their
        # annotation provenance remains LVIS.  Persist this explicit root key
        # so consumers never guess from provenance labels.
        image_root_key: str = (
            "coco" if primary_ref.source in {"coco", "lvis"} else primary_ref.source
        )
        source_refs: list[dict[str, str]] = [
            asdict(reference) for reference in image.source_refs
        ]
        mask_provenance: list[dict[str, object]] = [
            {
                "category_id": mask.category_id,
                "contributor": mask.contributor,
                "is_crowd": mask.is_crowd,
                "is_ignore": mask.is_ignore,
            }
            for mask in image.masks
        ]
        metadata = PromptImageMetadata(
            image_root_key,
            primary_ref.relative_path,
            _compact_json(source_refs),
            _compact_json(mask_provenance),
        )
        if metadata_cache is not None:
            metadata_cache[prompt.physical_id] = metadata
    return {
        "base_example_id": prompt.base_example_id,
        "semantic_example_id": prompt.semantic_example_id,
        "physical_id": prompt.physical_id,
        "split": prompt.split.value,
        "prompt_text": prompt.prompt_text,
        "family": prompt.family.value,
        "template_set_version": prompt.template_set_version,
        "template_id": prompt.template_id,
        "lexicon_version": prompt.lexicon_version,
        "target_category_ids": list(prompt.target_category_ids),
        "target_surface_form_ids": list(prompt.target_surface_form_ids),
        "target_present": prompt.target_present,
        "negative_kind": prompt.negative_kind.value,
        "source_aggregate": prompt.source_aggregate,
        "provenance_stratum": prompt.provenance_stratum,
        "image_root_key": metadata.image_root_key,
        "image_relative_path": metadata.image_relative_path,
        "source_width": image.width,
        "source_height": image.height,
        "source_refs_json": metadata.source_refs_json,
        "mask_provenance_json": metadata.mask_provenance_json,
    }


def _view_row(view: ViewRecord) -> dict[str, object]:
    """Convert one view record to its Arrow-facing row.

    Args:
        view (ViewRecord): Route-specific view.

    Returns:
        dict[str, object]: Schema-compatible row.
    """
    return {
        "sample_id": view.sample_id,
        "vision_view_id": view.vision_view_id,
        "base_example_id": view.base_example_id,
        "physical_id": view.physical_id,
        "split": view.split.value,
        "route": view.route,
        "view_kind": view.view_kind,
        "resize_height": view.resize_height,
        "resize_width": view.resize_width,
        "crop_top": view.crop_top,
        "crop_left": view.crop_left,
        "crop_bottom": view.crop_bottom,
        "crop_right": view.crop_right,
        "canvas_top": view.canvas_top,
        "canvas_left": view.canvas_left,
        "canvas_bottom": view.canvas_bottom,
        "canvas_right": view.canvas_right,
        "grid_height": view.grid_height,
        "grid_width": view.grid_width,
        # PyArrow accepts tuples directly; copying a 3,600-cell NaFlex tuple to
        # a list for every row needlessly doubles the dominant transient object.
        "labels": view.labels,
        "requested_category_present": view.requested_category_present,
        "positive_cells": view.positive_cells,
        "repeat_count": view.repeat_count,
        "resolution_bucket": view.resolution_bucket,
        "requested_patch_cap": view.requested_patch_cap,
        "selected_patch_cap": view.selected_patch_cap,
        "native_patch_area": view.native_patch_area,
        "applied_scale": view.applied_scale,
        "ignore_disagreement_cells": view.ignore_disagreement_cells,
    }


def _vocabulary_rows(
    taxonomy: Taxonomy,
    lexicon_inventory: LexiconInventory | None,
) -> list[dict[str, object]]:
    """Convert taxonomy categories and paths to Arrow-facing rows.

    Args:
        taxonomy (Taxonomy): Canonical vocabulary.
        lexicon_inventory (LexiconInventory | None): Validated forms, or
            ``None`` for a historical diagnostic publication.

    Returns:
        list[dict[str, object]]: Stable category rows.
    """
    paths: dict[str, list[dict[str, object]]] = {}
    for edge in taxonomy.hierarchy_edges:
        paths.setdefault(edge.child_id, []).append(
            {
                "parent_id": edge.parent_id,
                "synset_path": list(edge.synset_path),
                "bridge_ids": list(edge.bridge_ids),
            }
        )
    forms_by_category: dict[str, list[dict[str, object]]] = {}
    if lexicon_inventory is not None:
        for surface_form in lexicon_inventory.rows:
            forms_by_category.setdefault(surface_form.canonical_category_id, []).append(
                _surface_form_row(surface_form)
            )
    rows: list[dict[str, object]] = []
    for category in taxonomy.categories:
        rows.append(
            {
                "category_id": category.category_id,
                "display_name": category.display_name,
                "plural_name": category.plural_name,
                "countable": category.countable,
                "resolved": category.resolved,
                "synset": category.synset,
                "native_mappings": list(category.native_mappings),
                "ancestors": list(category.ancestors),
                "ancestor_paths_json": _compact_json(
                    paths.get(category.category_id, [])
                ),
                "surface_forms": forms_by_category.get(category.category_id, []),
            }
        )
    return rows


def _audit_rows(
    images: tuple[CanonicalImage, ...],
    prompts: tuple[PromptRecord, ...],
    patch32_views: tuple[ViewRecord, ...],
    naflex_views: tuple[ViewRecord, ...],
) -> list[dict[str, object]]:
    """Aggregate corpus distributions into one queryable long-form table.

    Args:
        images (tuple[CanonicalImage, ...]): Physical-image records.
        prompts (tuple[PromptRecord, ...]): Shared prompts.
        patch32_views (tuple[ViewRecord, ...]): Patch32 rows.
        naflex_views (tuple[ViewRecord, ...]): NaFlex rows.

    Returns:
        list[dict[str, object]]: Stable long-form count rows.
    """
    counts: dict[tuple[str, str, str, str], int] = {}

    def add(
        entity: str, split: str, dimension: str, value: str, amount: int = 1
    ) -> None:
        """Increment one long-form audit cell."""
        key: tuple[str, str, str, str] = (entity, split, dimension, value)
        counts[key] = counts.get(key, 0) + amount

    for image in images:
        add("image", image.split.value, "provenance_stratum", image.provenance_stratum)
        add("image", image.split.value, "source_aggregate", image.source_aggregate)
    for prompt in prompts:
        add("prompt", prompt.split.value, "family", prompt.family.value)
        add(
            "prompt",
            prompt.split.value,
            "target_status",
            "present" if prompt.target_present else "absent",
        )
        add("prompt", prompt.split.value, "negative_kind", prompt.negative_kind.value)
        add(
            "prompt",
            prompt.split.value,
            "target_width",
            str(len(prompt.target_category_ids)),
        )
        add(
            "prompt",
            prompt.split.value,
            "provenance_stratum",
            prompt.provenance_stratum,
        )
        if prompt.lexicon_version:
            add(
                "prompt",
                prompt.split.value,
                "lexicon_version",
                prompt.lexicon_version,
            )
        for category_index, category_id in enumerate(prompt.target_category_ids):
            add("prompt", prompt.split.value, "category_id", category_id)
            if category_index < len(prompt.target_surface_form_ids):
                surface_form_id: str = prompt.target_surface_form_ids[category_index]
                add(
                    "prompt",
                    prompt.split.value,
                    "surface_form_id",
                    surface_form_id,
                )
                add(
                    "prompt",
                    prompt.split.value,
                    "category_surface_form",
                    f"{category_id}/{surface_form_id}",
                )
    prompt_by_id: dict[str, PromptRecord] = {
        prompt.base_example_id: prompt for prompt in prompts
    }
    all_views: Iterator[ViewRecord] = itertools.chain(patch32_views, naflex_views)
    for view in all_views:
        prompt: PromptRecord = prompt_by_id[view.base_example_id]
        add("view", view.split.value, "route", view.route)
        add(
            "view",
            view.split.value,
            "route_source_aggregate",
            f"{view.route}/{prompt.source_aggregate}",
        )
        add(
            "effective_view",
            view.split.value,
            "route_source_aggregate",
            f"{view.route}/{prompt.source_aggregate}",
            view.repeat_count,
        )
        add(
            "effective_view",
            view.split.value,
            "route_provenance_stratum",
            f"{view.route}/{prompt.provenance_stratum}",
            view.repeat_count,
        )
        add("view", view.split.value, "view_kind", view.view_kind)
        add(
            "view",
            view.split.value,
            "requested_category_present",
            str(view.requested_category_present).lower(),
        )
        add(
            "view",
            view.split.value,
            "all_negative",
            str(view.positive_cells == 0).lower(),
        )
        add("view", view.split.value, "repeat_count", str(view.repeat_count))
        if view.resolution_bucket is not None:
            add("view", view.split.value, "resolution_bucket", view.resolution_bucket)
            add(
                "view",
                view.split.value,
                "naflex_patch_count",
                str(view.grid_height * view.grid_width),
            )
        if view.ignore_disagreement_cells:
            add(
                "view",
                view.split.value,
                "ignore_disagreement_cells",
                "changed",
                view.ignore_disagreement_cells,
            )
    return [
        {
            "entity": key[0],
            "split": key[1],
            "dimension": key[2],
            "value": key[3],
            "count": count,
        }
        for key, count in sorted(counts.items())
    ]


def _write_table_atomic(table: pa.Table, path: Path) -> None:
    """Write one Zstd Parquet shard through an atomic sibling rename.

    Args:
        table (pa.Table): Typed Arrow table.
        path (Path): Final shard path.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    pq.write_table(
        table,
        temporary,
        compression="zstd",
        use_dictionary=True,
        write_statistics=True,
    )
    os.replace(temporary, path)


def _write_shards(
    records: Sequence[RecordT],
    schema: pa.Schema,
    directory: Path,
    target_bytes: int,
    row_converter: Callable[[RecordT], dict[str, object]],
) -> list[dict[str, object]]:
    """Write stable-order size-targeted Parquet shards with bounded memory.

    Args:
        records (Sequence[RecordT]): Already stable-sorted typed records.
        schema (pa.Schema): Explicit Arrow schema.
        directory (Path): Shard destination.
        target_bytes (int): Approximate uncompressed bytes per shard.
        row_converter (Callable[[RecordT], dict[str, object]]): Typed-record
            conversion applied only to bounded Arrow batches.

    Returns:
        list[dict[str, object]]: File inventory entries.
    """
    if not records:
        directory.mkdir(parents=True, exist_ok=True)
        return []
    probe_count: int = min(ARROW_BATCH_ROWS, len(records))
    probe_rows: list[dict[str, object]] = [
        row_converter(record) for record in records[:probe_count]
    ]
    probe: pa.Table = pa.Table.from_pylist(probe_rows, schema=schema)
    bytes_per_row: float = max(1.0, probe.nbytes / probe_count)
    rows_per_shard: int = max(1, int(target_bytes / bytes_per_row))
    inventory: list[dict[str, object]] = []
    for shard_index, start in enumerate(range(0, len(records), rows_per_shard)):
        end: int = min(len(records), start + rows_per_shard)
        path: Path = directory / f"part-{shard_index:05d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        digest_path: Path = path.with_suffix(f"{path.suffix}.sha256")
        if path.is_file() and digest_path.is_file():
            expected_digest: str = digest_path.read_text(encoding="utf-8").strip()
            actual_digest: str = file_sha256(path)
            if actual_digest != expected_digest:
                raise ValueError(f"resumable shard digest mismatch: {path}")
            parquet_file: pq.ParquetFile = pq.ParquetFile(path)
            if parquet_file.metadata.num_rows != end - start:
                raise ValueError(f"resumable shard row-count mismatch: {path}")
            if parquet_file.schema_arrow != schema:
                raise ValueError(f"resumable shard schema mismatch: {path}")
            inventory.append(
                {
                    "path": str(path),
                    "rows": end - start,
                    "bytes": path.stat().st_size,
                    "sha256": actual_digest,
                }
            )
            continue
        temporary: Path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        writer: pq.ParquetWriter | None = None
        try:
            writer = pq.ParquetWriter(
                temporary,
                schema,
                compression="zstd",
                use_dictionary=True,
                write_statistics=True,
            )
            for batch_start in range(start, end, ARROW_BATCH_ROWS):
                batch_end: int = min(end, batch_start + ARROW_BATCH_ROWS)
                batch_rows: list[dict[str, object]] = [
                    row_converter(record) for record in records[batch_start:batch_end]
                ]
                table: pa.Table = pa.Table.from_pylist(batch_rows, schema=schema)
                writer.write_table(table)
            writer.close()
            writer = None
            os.replace(temporary, path)
        finally:
            if writer is not None:
                writer.close()
            # A failed conversion/write never leaves a shard that a resumed
            # publication could mistake for an atomically complete artifact.
            temporary.unlink(missing_ok=True)
        digest: str = file_sha256(path)
        temporary_digest: Path = digest_path.with_name(
            f".{digest_path.name}.tmp.{os.getpid()}"
        )
        temporary_digest.write_text(f"{digest}\n", encoding="utf-8")
        os.replace(temporary_digest, digest_path)
        inventory.append(
            {
                "path": str(path),
                "rows": end - start,
                "bytes": path.stat().st_size,
                "sha256": digest,
            }
        )
    return inventory


def _representative_views(
    prompts: tuple[PromptRecord, ...],
    patch32_views: tuple[ViewRecord, ...],
    naflex_views: tuple[ViewRecord, ...],
    maximum: int = 24,
) -> tuple[ViewRecord, ...]:
    """Select the overlay input without concatenating all route rows.

    This reproduces ``write_representative_overlays``' stable-ID greedy
    selection exactly.  Both route inputs are already stable-ID sorted, so a
    lazy merge avoids allocating and sorting another multi-million-row tuple.

    Args:
        prompts (tuple[PromptRecord, ...]): Shared prompt records.
        patch32_views (tuple[ViewRecord, ...]): Sorted Patch32 rows.
        naflex_views (tuple[ViewRecord, ...]): Sorted NaFlex rows.
        maximum (int): Maximum representative rows.

    Returns:
        tuple[ViewRecord, ...]: Small stable-ID-sorted overlay selection.
    """
    prompt_map: dict[str, PromptRecord] = {
        prompt.base_example_id: prompt for prompt in prompts
    }
    covered: set[str] = set()
    selected: list[ViewRecord] = []
    rows: Iterator[ViewRecord] = merge(
        patch32_views,
        naflex_views,
        key=lambda item: item.sample_id,
    )
    for row in rows:
        prompt: PromptRecord = prompt_map[row.base_example_id]
        keys: set[str] = {
            f"source:{prompt.provenance_stratum}",
            f"kind:{row.view_kind}",
            f"status:{prompt.target_present}",
            f"width:{len(prompt.target_category_ids)}",
        }
        if keys <= covered and selected:
            continue
        selected.append(row)
        covered.update(keys)
        if len(selected) >= maximum:
            break
    return tuple(selected)


def publish_corpus(
    output_dir: Path,
    config: BuildConfig,
    taxonomy: Taxonomy,
    images: tuple[CanonicalImage, ...],
    prompts: tuple[PromptRecord, ...],
    patch32_views: tuple[ViewRecord, ...],
    naflex_views: tuple[ViewRecord, ...],
    source_metadata: Mapping[str, object],
    audit_metadata: Mapping[str, object],
    *,
    surface_lexicon: Mapping[str, tuple[SurfaceForm, ...]] | None = None,
) -> Path:
    """Publish a complete immutable corpus with manifest last.

    Args:
        output_dir (Path): Final artifact directory, which must not exist.
        config (BuildConfig): Frozen generation configuration.
        taxonomy (Taxonomy): Canonical vocabulary.
        images (tuple[CanonicalImage, ...]): Physical-image records.
        prompts (tuple[PromptRecord, ...]): Shared base prompts.
        patch32_views (tuple[ViewRecord, ...]): Patch32 route rows.
        naflex_views (tuple[ViewRecord, ...]): NaFlex route rows.
        source_metadata (Mapping[str, object]): Pinned release/digest metadata.
        audit_metadata (Mapping[str, object]): Build counters and warnings.
        surface_lexicon (Mapping[str, tuple[SurfaceForm, ...]] | None): Complete
            versioned lexical policy. Required for corpus v3-v5; optional only
            for read-only older diagnostics.

    Returns:
        Path: Atomically published manifest path.

    Raises:
        FileExistsError: The immutable output already exists.
        ValueError: Referential, route-fairness, or leakage checks fail.
    """
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing corpus: {output_dir}")
    validate_corpus(
        images,
        prompts,
        patch32_views,
        naflex_views,
        config,
        taxonomy=taxonomy,
        surface_lexicon=surface_lexicon,
    )
    lexicon_inventory: LexiconInventory | None = None
    if surface_lexicon is not None:
        lexicon_inventory = _surface_lexicon_inventory(taxonomy, surface_lexicon)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage: Path = output_dir.with_name(f".{output_dir.name}.incomplete")
    contract_path: Path = stage / ".publication-contract.json"
    expected_contract: dict[str, object] = _publication_contract(
        config,
        taxonomy,
        lexicon_inventory,
        images,
        prompts,
        patch32_views,
        naflex_views,
        source_metadata,
    )
    if stage.exists():
        # The manifest is written immediately before the final directory
        # rename.  A preemption in that tiny window is completed as a cheap
        # authenticated rename rather than rebuilding the corpus.
        if (stage / "manifest.json").is_file() and not contract_path.exists():
            verify_manifest(stage)
            stage.rename(output_dir)
            return output_dir / "manifest.json"
        if not contract_path.is_file():
            raise ValueError(f"staging directory lacks a resume contract: {stage}")
        existing_contract: object = json.loads(
            contract_path.read_text(encoding="utf-8")
        )
        if existing_contract != expected_contract:
            raise ValueError(
                f"staging directory has a different build identity: {stage}"
            )
    else:
        stage.mkdir(parents=True)
        _write_json_atomic(contract_path, expected_contract)
    image_map: dict[str, CanonicalImage] = {
        image.physical_id: image for image in images
    }
    prompt_metadata_cache: dict[str, PromptImageMetadata] = {}
    files: list[dict[str, object]] = []
    vocabulary_path: Path = stage / "vocabulary.parquet"
    vocabulary: pa.Table = pa.Table.from_pylist(
        _vocabulary_rows(taxonomy, lexicon_inventory), schema=VOCABULARY_SCHEMA
    )
    _write_table_atomic(vocabulary, vocabulary_path)
    files.append(
        {
            "path": "vocabulary.parquet",
            "rows": vocabulary.num_rows,
            "bytes": vocabulary_path.stat().st_size,
            "sha256": file_sha256(vocabulary_path),
        }
    )
    audit_path: Path = stage / "audit" / "summary.parquet"
    audit_table: pa.Table = pa.Table.from_pylist(
        _audit_rows(images, prompts, patch32_views, naflex_views),
        schema=AUDIT_SCHEMA,
    )
    _write_table_atomic(audit_table, audit_path)
    files.append(
        {
            "path": "audit/summary.parquet",
            "rows": audit_table.num_rows,
            "bytes": audit_path.stat().st_size,
            "sha256": file_sha256(audit_path),
        }
    )
    for split in ("train", "val"):
        # Filtering a tuple copies only references.  Conversion of nested
        # labels/provenance is delayed to bounded Arrow batches below.
        split_prompts: tuple[PromptRecord, ...] = tuple(
            prompt for prompt in prompts if prompt.split.value == split
        )
        shard_entries: list[dict[str, object]] = _write_shards(
            split_prompts,
            PROMPT_SCHEMA,
            stage / "prompts" / split,
            config.parquet_target_bytes,
            lambda prompt: _prompt_row(prompt, image_map, prompt_metadata_cache),
        )
        for entry in shard_entries:
            entry["path"] = str(Path(str(entry["path"])).relative_to(stage))
        files.extend(shard_entries)
        for route, route_rows in (
            ("patch32", patch32_views),
            ("naflex", naflex_views),
        ):
            split_views: tuple[ViewRecord, ...] = tuple(
                view for view in route_rows if view.split.value == split
            )
            shard_entries = _write_shards(
                split_views,
                _view_schema(config.schema_version),
                stage / "views" / route / split,
                config.parquet_target_bytes,
                _view_row,
            )
            for entry in shard_entries:
                entry["path"] = str(Path(str(entry["path"])).relative_to(stage))
            files.extend(shard_entries)
    overlay_paths: tuple[Path, ...] = write_representative_overlays(
        stage / "audit" / "overlays",
        images,
        prompts,
        _representative_views(prompts, patch32_views, naflex_views),
    )
    for overlay_path in overlay_paths:
        files.append(
            {
                "path": str(overlay_path.relative_to(stage)),
                "rows": 1,
                "bytes": overlay_path.stat().st_size,
                "sha256": file_sha256(overlay_path),
            }
        )
    files.sort(key=lambda entry: str(entry["path"]))
    bridge_metadata: dict[str, object] = _semantic_bridge_metadata(taxonomy)
    manifest: dict[str, object] = {
        "schema_version": config.schema_version,
        "config": asdict(config),
        "config_sha256": config.digest(),
        "sources": dict(source_metadata),
        "audit": dict(audit_metadata),
        "prompt_templates": {"version": TEMPLATE_SET_VERSION},
        "semantic_bridges": bridge_metadata,
        "files": files,
    }
    if config.schema_version == CORPUS_SCHEMA_VERSION:
        manifest["tiled_geometry"] = _tiled_geometry_metadata()
    if config.schema_version == NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION:
        manifest["tiled_geometry"] = _tiled_geometry_metadata()
        manifest["patch32_contract"] = _v5_patch32_contract_metadata()
        manifest["native_multiscale_geometry"] = _native_multiscale_geometry_metadata(
            config.naflex_patch_cap
        )
    if lexicon_inventory is not None:
        manifest["prompt_lexicon"] = {
            "version": lexicon_inventory.version,
            "content_sha256": lexicon_inventory.content_sha256,
        }
    manifest_payload: bytes = _compact_json(manifest).encode("utf-8") + b"\n"
    temporary_manifest: Path = stage / ".manifest.json.tmp"
    temporary_manifest.write_bytes(manifest_payload)
    os.replace(temporary_manifest, stage / "manifest.json")
    # Digest sidecars are private resume metadata.  Remove them only after the
    # final manifest is durable; if preempted earlier, they authenticate reuse.
    digest_sidecars: tuple[Path, ...] = tuple(sorted(stage.rglob("*.parquet.sha256")))
    for digest_sidecar in digest_sidecars:
        digest_sidecar.unlink()
    stale_temporaries: tuple[Path, ...] = tuple(sorted(stage.rglob(".*.tmp.*")))
    for stale_temporary in stale_temporaries:
        stale_temporary.unlink()
    contract_path.unlink()
    stage.rename(output_dir)
    return output_dir / "manifest.json"


def _template_index(prompt: PromptRecord) -> int:
    """Resolve and validate one prompt's family-specific template index.

    Args:
        prompt (PromptRecord): Prompt carrying a stable template ID.

    Returns:
        int: Zero-based index in the selected template family.

    Raises:
        ValueError: The template version is unsupported or the ID is absent
            from the prompt's declared family.
    """
    if prompt.template_set_version != TEMPLATE_SET_VERSION:
        raise ValueError(
            f"unsupported prompt template set: {prompt.template_set_version!r}"
        )
    templates: tuple[tuple[str, str], ...] = (
        COUNT_TEMPLATES if prompt.family.value == "count" else LOCATE_TEMPLATES
    )
    template_ids: tuple[str, ...] = tuple(template_id for template_id, _ in templates)
    try:
        return template_ids.index(prompt.template_id)
    except ValueError as error:
        raise ValueError(
            "unknown template ID for prompt family: "
            f"family={prompt.family.value} id={prompt.template_id!r}"
        ) from error


def _validate_lexical_prompt(
    prompt: PromptRecord,
    image: CanonicalImage,
    category_by_id: Mapping[str, Category],
    lexicon_inventory: LexiconInventory,
) -> None:
    """Authenticate one v3 prompt's semantic and lexical identity contract.

    Args:
        prompt (PromptRecord): Prompt to validate.
        image (CanonicalImage): Referenced physical image.
        category_by_id (Mapping[str, Category]): Canonical vocabulary lookup.
        lexicon_inventory (LexiconInventory): Complete validated lexicon.

    Returns:
        None.

    Raises:
        ValueError: Any version, alignment, rendering, coverage, or identity
            field is inconsistent.
    """
    if prompt.lexicon_version != lexicon_inventory.version:
        raise ValueError(
            f"unsupported prompt lexicon version: {prompt.lexicon_version!r}"
        )
    target_ids: tuple[str, ...] = prompt.target_category_ids
    surface_ids: tuple[str, ...] = prompt.target_surface_form_ids
    if len(target_ids) not in (1, 2):
        raise ValueError("v3 prompts require one or two canonical targets")
    if target_ids != tuple(sorted(target_ids)) or len(set(target_ids)) != len(
        target_ids
    ):
        raise ValueError("v3 prompt canonical targets must be distinct and sorted")
    if len(surface_ids) != len(target_ids):
        raise ValueError(
            "surface-form IDs must align one-to-one with canonical targets"
        )
    categories: list[Category] = []
    surface_forms: list[SurfaceForm] = []
    for category_id, surface_form_id in zip(target_ids, surface_ids, strict=True):
        category: Category | None = category_by_id.get(category_id)
        if category is None:
            raise ValueError(f"prompt references unknown category: {category_id}")
        surface_form: SurfaceForm | None = lexicon_inventory.by_id.get(surface_form_id)
        if surface_form is None:
            raise ValueError(
                f"prompt references unknown surface form: {surface_form_id}"
            )
        if surface_form.canonical_category_id != category_id:
            raise ValueError(
                "surface form does not match its aligned canonical category: "
                f"{surface_form_id}"
            )
        if not surface_form.prompt_eligible:
            raise ValueError(
                f"prompt selects an ineligible surface form: {surface_form_id}"
            )
        categories.append(category)
        surface_forms.append(surface_form)
        expected_coverage: Coverage = (
            Coverage.PRESENT if prompt.target_present else Coverage.ABSENT
        )
        if image.coverage.get(category_id) != expected_coverage:
            raise ValueError(
                "prompt target status disagrees with canonical image coverage: "
                f"{prompt.base_example_id}/{category_id}"
            )
    if prompt.target_present != (prompt.negative_kind == NegativeKind.NONE):
        raise ValueError("prompt target status and negative kind disagree")
    template_index: int = _template_index(prompt)
    expected_template_id: str
    expected_text: str
    expected_template_id, expected_text = render_prompt(
        prompt.family,
        template_index,
        tuple(categories),
        tuple(surface_forms),
    )
    if (
        prompt.template_id != expected_template_id
        or prompt.prompt_text != expected_text
    ):
        raise ValueError(
            f"prompt text/template rendering mismatch: {prompt.base_example_id}"
        )
    expected_semantic_id: str = semantic_example_identity(
        prompt.physical_id,
        target_ids,
        prompt.target_present,
        prompt.negative_kind,
        prompt.family,
        prompt.template_id,
        prompt.template_set_version,
    )
    if prompt.semantic_example_id != expected_semantic_id:
        raise ValueError(f"semantic prompt identity mismatch: {prompt.base_example_id}")
    expected_base_id: str = base_example_identity(
        prompt.physical_id,
        prompt.prompt_text,
        target_ids,
        surface_ids,
        prompt.target_present,
        prompt.negative_kind,
        prompt.family,
        prompt.template_id,
        prompt.template_set_version,
        prompt.lexicon_version,
    )
    if prompt.base_example_id != expected_base_id:
        raise ValueError(f"base prompt identity mismatch: {prompt.base_example_id}")


def _lexical_view_signature(view: ViewRecord) -> tuple[object, ...]:
    """Return geometry and labels that synonyms are forbidden to change.

    Args:
        view (ViewRecord): One route-specific prompt/view row.

    Returns:
        tuple[object, ...]: Prompt-independent geometry and supervision fields.
    """
    return (
        view.vision_view_id,
        view.view_kind,
        view.resize_height,
        view.resize_width,
        view.crop_top,
        view.crop_left,
        view.crop_bottom,
        view.crop_right,
        view.canvas_top,
        view.canvas_left,
        view.canvas_bottom,
        view.canvas_right,
        view.grid_height,
        view.grid_width,
        view.labels,
        view.requested_category_present,
        view.positive_cells,
    )


def _validate_lexical_view_equivalence(
    prompts: tuple[PromptRecord, ...],
    rows: tuple[ViewRecord, ...],
    *,
    route: str,
) -> None:
    """Require lexical variants to retain identical route geometry and labels.

    Args:
        prompts (tuple[PromptRecord, ...]): Shared v3 prompts.
        rows (tuple[ViewRecord, ...]): Rows from one visual route.
        route (str): Route name used in diagnostics.

    Returns:
        None.

    Raises:
        ValueError: Prompts sharing a semantic identity differ in image
            geometry or token supervision.
    """
    # Sorting a list of references is substantially smaller than retaining a
    # list-valued dictionary for all 550k prompts. In the usual case there are
    # few or no lexical pairs, so only duplicate groups survive this pass.
    ordered_prompts: list[PromptRecord] = sorted(
        prompts,
        key=lambda prompt: (prompt.semantic_example_id, prompt.base_example_id),
    )
    lexical_groups: list[tuple[str, tuple[str, ...]]] = []
    for semantic_id, semantic_group in itertools.groupby(
        ordered_prompts,
        key=lambda prompt: prompt.semantic_example_id,
    ):
        base_ids: tuple[str, ...] = tuple(
            prompt.base_example_id for prompt in semantic_group
        )
        if len(base_ids) > 1:
            lexical_groups.append((semantic_id, base_ids))
    relevant_bases: set[str] = {
        base_id for _, base_ids in lexical_groups for base_id in base_ids
    }
    if not relevant_bases:
        return
    signatures_by_base: dict[str, list[tuple[object, ...]]] = {}
    for row in rows:
        if row.base_example_id not in relevant_bases:
            continue
        signatures_by_base.setdefault(row.base_example_id, []).append(
            _lexical_view_signature(row)
        )
    for semantic_id, base_ids in lexical_groups:
        reference: tuple[tuple[object, ...], ...] = tuple(
            sorted(signatures_by_base[base_ids[0]], key=repr)
        )
        for base_id in base_ids[1:]:
            candidate: tuple[tuple[object, ...], ...] = tuple(
                sorted(signatures_by_base[base_id], key=repr)
            )
            if candidate != reference:
                raise ValueError(
                    "lexical variants changed route geometry or labels: "
                    f"route={route} semantic_example_id={semantic_id}"
                )


def _validate_view_rows(
    rows: tuple[ViewRecord, ...],
    *,
    expected_route: str,
    prompts: Mapping[str, PromptRecord],
    config: BuildConfig,
    seen_sample_ids: set[str],
    vision_signatures: dict[str, tuple[object, ...]],
) -> None:
    """Validate identities, provenance, geometry, and labels for one route.

    A visual view is deliberately reusable across prompt rows, so repeated
    ``vision_view_id`` values are legal only when every geometry/provenance
    field agrees. In contrast, ``sample_id`` identifies one prompt/view pair
    and must be globally unique.

    Args:
        rows (tuple[ViewRecord, ...]): Rows assigned to one route table.
        expected_route (str): Route name implied by the destination table.
        prompts (Mapping[str, PromptRecord]): Base-example lookup.
        config (BuildConfig): Selected geometry contract.
        seen_sample_ids (set[str]): Mutable global sample-ID registry.
        vision_signatures (dict[str, tuple[object, ...]]): Mutable mapping from
            reusable vision IDs to their canonical geometry/provenance tuple.

    Returns:
        None.

    Raises:
        ValueError: A row violates its route, identity, provenance, geometry,
            or label contract.
    """
    for row in rows:
        if row.route != expected_route:
            raise ValueError(
                f"{expected_route} table contains {row.route} row: {row.sample_id}"
            )
        if row.sample_id in seen_sample_ids:
            raise ValueError(f"duplicate view sample identity: {row.sample_id}")
        seen_sample_ids.add(row.sample_id)
        prompt: PromptRecord | None = prompts.get(row.base_example_id)
        if prompt is None:
            raise ValueError(f"view references unknown prompt: {row.sample_id}")
        if row.physical_id != prompt.physical_id or row.split != prompt.split:
            raise ValueError(f"view/prompt provenance mismatch: {row.sample_id}")
        recipe: ViewRecipe = recipe_from_view(row)
        expected_vision_id: str = geometry_identity(
            row.physical_id, row.view_kind, recipe
        )
        if row.vision_view_id != expected_vision_id:
            raise ValueError(f"view geometry identity mismatch: {row.sample_id}")
        if row.sample_id != sample_identity(row.base_example_id, row.vision_view_id):
            raise ValueError(f"view sample identity mismatch: {row.sample_id}")
        signature: tuple[object, ...] = (
            row.physical_id,
            row.split,
            row.route,
            row.view_kind,
            row.resize_height,
            row.resize_width,
            row.crop_top,
            row.crop_left,
            row.crop_bottom,
            row.crop_right,
            row.canvas_top,
            row.canvas_left,
            row.canvas_bottom,
            row.canvas_right,
            row.grid_height,
            row.grid_width,
        )
        prior_signature: tuple[object, ...] | None = vision_signatures.get(
            row.vision_view_id
        )
        if prior_signature is not None and prior_signature != signature:
            raise ValueError(f"vision-view identity collision: {row.vision_view_id}")
        vision_signatures[row.vision_view_id] = signature
        if len(row.labels) != row.grid_height * row.grid_width:
            raise ValueError(f"label/grid mismatch for {row.sample_id}")
        if row.positive_cells != sum(row.labels):
            raise ValueError(f"positive-cell count mismatch for {row.sample_id}")
        if row.positive_cells > 0 and not row.requested_category_present:
            raise ValueError(
                f"positive labels require requested-category pixels: {row.sample_id}"
            )
        if not prompt.target_present and row.requested_category_present:
            raise ValueError(
                f"absent prompt contains requested-category pixels: {row.sample_id}"
            )
        if row.repeat_count <= 0:
            raise ValueError(f"view repeat count must be positive: {row.sample_id}")
        if row.route == "patch32":
            if (row.grid_height, row.grid_width) != (8, 8):
                raise ValueError("Patch32 labels must use an 8x8 grid")
            if config.schema_version in {
                CORPUS_SCHEMA_VERSION,
                NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION,
            }:
                if row.view_kind not in {
                    "patch32_ceil_tile",
                    "patch32_floor_crop_tile",
                }:
                    raise ValueError(
                        f"invalid tiled Patch32 view kind: {row.view_kind}"
                    )
                if recipe.crop is None or recipe.canvas is None:
                    raise ValueError(
                        f"v4 Patch32 row requires crop and canvas: {row.sample_id}"
                    )
                if (recipe.crop.height, recipe.crop.width) != (
                    PATCH32_TILE_SIZE,
                    PATCH32_TILE_SIZE,
                ):
                    raise ValueError(
                        f"v4 Patch32 tile is not 256-square: {row.sample_id}"
                    )
                if (
                    recipe.canvas.height % PATCH32_TILE_SIZE != 0
                    or recipe.canvas.width % PATCH32_TILE_SIZE != 0
                    or (recipe.crop.top - recipe.canvas.top) % PATCH32_TILE_SIZE != 0
                    or (recipe.crop.left - recipe.canvas.left) % PATCH32_TILE_SIZE != 0
                ):
                    raise ValueError(
                        f"v4 Patch32 canvas is not aligned: {row.sample_id}"
                    )
            else:
                if row.view_kind not in {"patch32_global", "patch32_tile"}:
                    raise ValueError(f"invalid Patch32 view kind: {row.view_kind}")
                if (row.view_kind == "patch32_tile") != (recipe.crop is not None):
                    raise ValueError(f"Patch32 crop-kind mismatch: {row.sample_id}")
        if row.route == "naflex":
            if recipe.crop is not None:
                raise ValueError(f"NaFlex view must be whole-image: {row.sample_id}")
            if config.schema_version == NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION:
                if row.view_kind not in {
                    NAFLEX_DOWNSCALE_VIEW_KIND,
                    NAFLEX_NO_DOWNSCALE_VIEW_KIND,
                }:
                    raise ValueError(f"invalid v5 NaFlex view kind: {row.view_kind}")
                if row.view_kind == NAFLEX_DOWNSCALE_VIEW_KIND:
                    if (
                        row.requested_patch_cap is not None
                        or row.selected_patch_cap is not None
                    ):
                        raise ValueError(
                            "v5 downscale view must not claim a patch cap: "
                            f"{row.sample_id}"
                        )
                elif (
                    row.grid_height * row.grid_width > config.naflex_patch_cap
                    or row.selected_patch_cap != config.naflex_patch_cap
                ):
                    raise ValueError(
                        "v5 no-downscale view violates the selected patch cap: "
                        f"{row.sample_id}"
                    )
            else:
                if row.grid_height * row.grid_width > config.naflex_patch_cap:
                    raise ValueError("NaFlex view exceeds the selected patch cap")
                if row.view_kind != "naflex_whole":
                    raise ValueError(
                        f"invalid NaFlex whole-image geometry: {row.sample_id}"
                    )
        if (
            config.schema_version
            in {CORPUS_SCHEMA_VERSION, NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION}
            and row.route == "patch32"
            and row.repeat_count != 1
        ):
            raise ValueError(
                f"tiled corpus requires equal tile weights: {row.sample_id}"
            )
        if (
            config.schema_version == NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION
            and row.route == "naflex"
            and row.repeat_count != 1
        ):
            raise ValueError(
                f"corpus v5 requires equal NaFlex view weights: {row.sample_id}"
            )


def _validate_v4_view_rosters(
    images: Mapping[str, CanonicalImage],
    prompts: tuple[PromptRecord, ...],
    patch32_views: tuple[ViewRecord, ...],
    naflex_views: tuple[ViewRecord, ...],
    config: BuildConfig,
) -> None:
    """Require every prompt to carry its complete deterministic v4 tile set.

    Args:
        images (Mapping[str, CanonicalImage]): Physical-image lookup.
        prompts (tuple[PromptRecord, ...]): Shared prompt roster.
        patch32_views (tuple[ViewRecord, ...]): Published Patch32 rows.
        naflex_views (tuple[ViewRecord, ...]): Published native-NaFlex rows.
        config (BuildConfig): Frozen crop seed and geometry contract.

    Returns:
        None.

    Raises:
        ValueError: A tile is missing, duplicated, prompt-dependent, or stale.
    """
    patch_by_base: dict[str, list[tuple[str, str]]] = {}
    for row in patch32_views:
        patch_by_base.setdefault(row.base_example_id, []).append(
            (row.view_kind, row.vision_view_id)
        )
    naflex_counts: dict[str, int] = {}
    for row in naflex_views:
        naflex_counts[row.base_example_id] = (
            naflex_counts.get(row.base_example_id, 0) + 1
        )
    expected_by_physical: dict[str, tuple[tuple[str, str], ...]] = {}
    for prompt in prompts:
        expected: tuple[tuple[str, str], ...] | None = expected_by_physical.get(
            prompt.physical_id
        )
        if expected is None:
            image: CanonicalImage = images[prompt.physical_id]
            expected = tuple(
                (
                    branch.view_kind,
                    geometry_identity(image.physical_id, branch.view_kind, tile),
                )
                for branch in patch32_tiled_branches(
                    image.height,
                    image.width,
                    image.physical_id,
                    config.seed,
                )
                for tile in branch.tiles
            )
            expected_by_physical[prompt.physical_id] = expected
        actual: tuple[tuple[str, str], ...] = tuple(
            sorted(patch_by_base.get(prompt.base_example_id, ()))
        )
        if actual != tuple(sorted(expected)):
            raise ValueError(
                f"corpus v4 Patch32 tile roster mismatch: {prompt.base_example_id}"
            )
        if naflex_counts.get(prompt.base_example_id, 0) != 1:
            raise ValueError(
                f"corpus v4 requires one NaFlex view: {prompt.base_example_id}"
            )


def _validate_v5_naflex_recipe(
    row: ViewRecord,
    image: CanonicalImage,
    expected: NaFlexRecipe,
) -> None:
    """Authenticate one v5 NaFlex row against its source-derived recipe.

    Args:
        row (ViewRecord): Published native-multiscale route row.
        image (CanonicalImage): Original image referenced by the row's prompt.
        expected (NaFlexRecipe): Recipe recomputed from the original dimensions.

    Returns:
        None.

    Raises:
        ValueError: Geometry, identities, or diagnostic metadata differ from
            the source-derived recipe.
    """
    actual_view: ViewRecipe = recipe_from_view(row)
    if actual_view != expected.view:
        raise ValueError(f"corpus v5 NaFlex geometry mismatch: {row.sample_id}")
    expected_vision_id: str = geometry_identity(
        image.physical_id,
        row.view_kind,
        expected.view,
    )
    if row.vision_view_id != expected_vision_id:
        raise ValueError(
            f"corpus v5 NaFlex vision-view identity mismatch: {row.sample_id}"
        )
    expected_sample_id: str = sample_identity(
        row.base_example_id,
        expected_vision_id,
    )
    if row.sample_id != expected_sample_id:
        raise ValueError(f"corpus v5 NaFlex sample identity mismatch: {row.sample_id}")
    expected_metadata: tuple[tuple[str, object], ...] = (
        ("requested_patch_cap", expected.requested_cap),
        ("selected_patch_cap", expected.selected_cap),
        ("resolution_bucket", expected.bucket),
        ("native_patch_area", expected.native_patch_area),
        ("applied_scale", expected.scale),
    )
    for field, expected_value in expected_metadata:
        if getattr(row, field) != expected_value:
            raise ValueError(f"corpus v5 NaFlex {field} mismatch: {row.sample_id}")


def _validate_v5_view_rosters(
    images: Mapping[str, CanonicalImage],
    prompts: tuple[PromptRecord, ...],
    patch32_views: tuple[ViewRecord, ...],
    naflex_views: tuple[ViewRecord, ...],
    config: BuildConfig,
) -> None:
    """Require exact inherited Patch32 and native-multiscale view rosters.

    Args:
        images (Mapping[str, CanonicalImage]): Physical-image lookup.
        prompts (tuple[PromptRecord, ...]): Shared prompt roster.
        patch32_views (tuple[ViewRecord, ...]): Inherited v4 Patch32 rows.
        naflex_views (tuple[ViewRecord, ...]): Two native-multiscale rows per prompt.
        config (BuildConfig): Frozen crop seed and no-downscale cap.

    Returns:
        None.

    Raises:
        ValueError: A prompt lacks an exact, prompt-independent route roster.
    """
    patch_by_base: dict[str, list[tuple[str, str]]] = {}
    for row in patch32_views:
        patch_by_base.setdefault(row.base_example_id, []).append(
            (row.view_kind, row.vision_view_id)
        )
    naflex_by_base: dict[str, list[ViewRecord]] = {}
    for row in naflex_views:
        naflex_by_base.setdefault(row.base_example_id, []).append(row)
    expected_patch_by_physical: dict[str, tuple[tuple[str, str], ...]] = {}
    expected_naflex_by_physical: dict[str, dict[str, NaFlexRecipe]] = {}
    for prompt in prompts:
        image: CanonicalImage = images[prompt.physical_id]
        expected_patch: tuple[tuple[str, str], ...] | None = (
            expected_patch_by_physical.get(prompt.physical_id)
        )
        if expected_patch is None:
            expected_patch = tuple(
                (
                    branch.view_kind,
                    geometry_identity(image.physical_id, branch.view_kind, tile),
                )
                for branch in patch32_tiled_branches(
                    image.height,
                    image.width,
                    image.physical_id,
                    config.seed,
                )
                for tile in branch.tiles
            )
            expected_patch_by_physical[prompt.physical_id] = expected_patch
        actual_patch: tuple[tuple[str, str], ...] = tuple(
            sorted(patch_by_base.get(prompt.base_example_id, ()))
        )
        if actual_patch != tuple(sorted(expected_patch)):
            raise ValueError(
                f"corpus v5 Patch32 tile roster mismatch: {prompt.base_example_id}"
            )

        expected_naflex: dict[str, NaFlexRecipe] | None = (
            expected_naflex_by_physical.get(prompt.physical_id)
        )
        if expected_naflex is None:
            expected_naflex = dict(
                naflex_native_multiscale_recipes(
                    image.height,
                    image.width,
                    selected_cap=M40_NATIVE_MULTISCALE_PATCH_CAP,
                    requested_cap=M40_NATIVE_MULTISCALE_PATCH_CAP,
                )
            )
            expected_naflex_by_physical[prompt.physical_id] = expected_naflex
        actual_rows: tuple[ViewRecord, ...] = tuple(
            naflex_by_base.get(prompt.base_example_id, ())
        )
        for row in actual_rows:
            expected_recipe: NaFlexRecipe | None = expected_naflex.get(row.view_kind)
            if expected_recipe is not None:
                _validate_v5_naflex_recipe(row, image, expected_recipe)
        expected_roster: tuple[tuple[str, str], ...] = tuple(
            sorted(
                (
                    view_kind,
                    geometry_identity(image.physical_id, view_kind, recipe.view),
                )
                for view_kind, recipe in expected_naflex.items()
            )
        )
        actual_naflex: tuple[tuple[str, str], ...] = tuple(
            sorted((row.view_kind, row.vision_view_id) for row in actual_rows)
        )
        if actual_naflex != expected_roster:
            raise ValueError(
                "corpus v5 NaFlex native-multiscale roster mismatch: "
                f"{prompt.base_example_id}"
            )


def validate_corpus(
    images: tuple[CanonicalImage, ...],
    prompts: tuple[PromptRecord, ...],
    patch32_views: tuple[ViewRecord, ...],
    naflex_views: tuple[ViewRecord, ...],
    config: BuildConfig,
    *,
    taxonomy: Taxonomy | None = None,
    surface_lexicon: Mapping[str, tuple[SurfaceForm, ...]] | None = None,
) -> None:
    """Enforce hard leakage, route-roster, and label-shape gates.

    Args:
        images (tuple[CanonicalImage, ...]): Physical images.
        prompts (tuple[PromptRecord, ...]): Shared prompts.
        patch32_views (tuple[ViewRecord, ...]): Patch32 rows.
        naflex_views (tuple[ViewRecord, ...]): NaFlex rows.
        config (BuildConfig): Selected cap and schema config.
        taxonomy (Taxonomy | None): Canonical vocabulary required by v3-v5.
        surface_lexicon (Mapping[str, tuple[SurfaceForm, ...]] | None): Complete
            versioned prompt lexicon required by v3-v5.

    Returns:
        None.

    Raises:
        ValueError: Any hard corpus invariant fails.
    """
    if config.schema_version not in SUPPORTED_CORPUS_SCHEMA_VERSIONS:
        raise ValueError(f"unknown M4.0 schema: {config.schema_version}")
    lexicon_inventory: LexiconInventory | None = None
    category_by_id: dict[str, Category] = {}
    if config.schema_version in {
        PREVIOUS_CORPUS_SCHEMA_VERSION,
        CORPUS_SCHEMA_VERSION,
        NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION,
    }:
        if taxonomy is None:
            raise ValueError("corpus v3-v5 validation requires the canonical taxonomy")
        if surface_lexicon is None:
            raise ValueError("corpus v3-v5 validation requires the surface lexicon")
        lexicon_inventory = _surface_lexicon_inventory(taxonomy, surface_lexicon)
        category_by_id = {
            category.category_id: category for category in taxonomy.categories
        }
        _semantic_bridge_metadata(taxonomy)
    image_by_id: dict[str, CanonicalImage] = {
        image.physical_id: image for image in images
    }
    if len(image_by_id) != len(images):
        raise ValueError("duplicate physical-image identity")
    train_ids: set[str] = {
        image.physical_id for image in images if image.split.value == "train"
    }
    val_ids: set[str] = {
        image.physical_id for image in images if image.split.value == "val"
    }
    if train_ids & val_ids:
        raise ValueError("train/validation physical-image overlap")
    prompt_ids: set[str] = {prompt.base_example_id for prompt in prompts}
    if len(prompt_ids) != len(prompts):
        raise ValueError("duplicate base prompt identity")
    prompt_by_id: dict[str, PromptRecord] = {
        prompt.base_example_id: prompt for prompt in prompts
    }
    for prompt in prompts:
        image: CanonicalImage | None = image_by_id.get(prompt.physical_id)
        if image is None:
            raise ValueError(
                f"prompt references unknown image: {prompt.base_example_id}"
            )
        if prompt.split != image.split:
            raise ValueError(f"prompt/image split mismatch: {prompt.base_example_id}")
        if (
            prompt.source_aggregate != image.source_aggregate
            or prompt.provenance_stratum != image.provenance_stratum
        ):
            raise ValueError(
                f"prompt/image source provenance mismatch: {prompt.base_example_id}"
            )
        if lexicon_inventory is not None:
            _validate_lexical_prompt(
                prompt,
                image,
                category_by_id,
                lexicon_inventory,
            )
    patch_base: set[str] = {view.base_example_id for view in patch32_views}
    naflex_base: set[str] = {view.base_example_id for view in naflex_views}
    if patch_base != prompt_ids or naflex_base != prompt_ids:
        raise ValueError("route base-example rosters differ from shared prompts")
    seen_sample_ids: set[str] = set()
    vision_signatures: dict[str, tuple[object, ...]] = {}
    _validate_view_rows(
        patch32_views,
        expected_route="patch32",
        prompts=prompt_by_id,
        config=config,
        seen_sample_ids=seen_sample_ids,
        vision_signatures=vision_signatures,
    )
    if config.schema_version == CORPUS_SCHEMA_VERSION:
        _validate_v4_view_rosters(
            image_by_id,
            prompts,
            patch32_views,
            naflex_views,
            config,
        )
    if config.schema_version == NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION:
        _validate_v5_view_rosters(
            image_by_id,
            prompts,
            patch32_views,
            naflex_views,
            config,
        )
    _validate_view_rows(
        naflex_views,
        expected_route="naflex",
        prompts=prompt_by_id,
        config=config,
        seen_sample_ids=seen_sample_ids,
        vision_signatures=vision_signatures,
    )
    if lexicon_inventory is not None:
        _validate_lexical_view_equivalence(
            prompts,
            patch32_views,
            route="patch32",
        )
        _validate_lexical_view_equivalence(
            prompts,
            naflex_views,
            route="naflex",
        )


def _published_surface_lexicon(corpus_dir: Path) -> LexiconInventory:
    """Read and authenticate the v3 lexicon nested in the vocabulary table.

    Args:
        corpus_dir (Path): Published corpus root.

    Returns:
        LexiconInventory: Stable lexical rows reconstructed from Parquet.

    Raises:
        FileNotFoundError: The vocabulary artifact is absent.
        ValueError: Its schema, row types, alignment, version, or IDs are
            malformed.
    """
    path: Path = corpus_dir / "vocabulary.parquet"
    parquet_file: pq.ParquetFile = pq.ParquetFile(path)
    if parquet_file.schema_arrow != VOCABULARY_SCHEMA:
        raise ValueError("v3 vocabulary schema mismatch")
    table: pa.Table = pq.read_table(
        path,
        columns=["category_id", "surface_forms"],
    )
    category_rows: list[dict[str, object]] = table.to_pylist()
    category_ids: set[str] = set()
    forms: list[SurfaceForm] = []
    by_id: dict[str, SurfaceForm] = {}
    for category_row in category_rows:
        category_id_value: object = category_row.get("category_id")
        raw_forms: object = category_row.get("surface_forms")
        if not isinstance(category_id_value, str) or not category_id_value:
            raise ValueError("v3 vocabulary contains an invalid category ID")
        if category_id_value in category_ids:
            raise ValueError(
                f"v3 vocabulary duplicates category ID: {category_id_value}"
            )
        category_ids.add(category_id_value)
        if not isinstance(raw_forms, list) or not raw_forms:
            raise ValueError(
                f"v3 vocabulary category lacks surface forms: {category_id_value}"
            )
        for raw_form in raw_forms:
            if not isinstance(raw_form, dict):
                raise ValueError("v3 vocabulary surface-form row is malformed")
            string_fields: tuple[str, ...] = (
                "surface_form_id",
                "canonical_category_id",
                "singular",
                "plural",
                "provenance",
                "lexicon_version",
            )
            values: dict[str, str] = {}
            for field in string_fields:
                value: object = raw_form.get(field)
                if not isinstance(value, str) or not value:
                    raise ValueError(
                        f"v3 vocabulary surface-form field is invalid: {field}"
                    )
                values[field] = value
            eligibility: object = raw_form.get("prompt_eligible")
            if not isinstance(eligibility, bool):
                raise ValueError("v3 vocabulary prompt_eligible is not Boolean")
            if values["canonical_category_id"] != category_id_value:
                raise ValueError(
                    "v3 vocabulary surface form is nested under the wrong category"
                )
            if values["lexicon_version"] != LEXICON_VERSION:
                raise ValueError(
                    "unsupported published surface-form lexicon: "
                    f"{values['lexicon_version']}"
                )
            row: SurfaceForm = SurfaceForm(
                surface_form_id=values["surface_form_id"],
                canonical_category_id=values["canonical_category_id"],
                singular=values["singular"],
                plural=values["plural"],
                provenance=values["provenance"],
                prompt_eligible=eligibility,
                lexicon_version=values["lexicon_version"],
            )
            expected_id: str = surface_form_identity(
                row.canonical_category_id,
                row.singular,
                row.plural,
                row.provenance,
                row.prompt_eligible,
                lexicon_version=row.lexicon_version,
            )
            if row.surface_form_id != expected_id:
                raise ValueError(
                    f"published surface-form identity mismatch: {row.surface_form_id}"
                )
            if row.surface_form_id in by_id:
                raise ValueError(
                    f"published duplicate surface-form ID: {row.surface_form_id}"
                )
            by_id[row.surface_form_id] = row
            forms.append(row)
    rows: tuple[SurfaceForm, ...] = tuple(
        sorted(
            forms,
            key=lambda row: (row.canonical_category_id, row.surface_form_id),
        )
    )
    return LexiconInventory(
        rows=rows,
        by_id=by_id,
        version=LEXICON_VERSION,
        content_sha256=_surface_form_content_digest(rows),
    )


def _verify_v3_manifest_metadata(
    corpus_dir: Path,
    manifest: Mapping[str, object],
) -> None:
    """Verify versioned prompt and semantic policy metadata for corpus v3.

    Args:
        corpus_dir (Path): Published corpus root.
        manifest (Mapping[str, object]): Parsed manifest mapping.

    Returns:
        None.

    Raises:
        ValueError: A policy block is absent, unsupported, malformed, or does
            not match its authenticated content.
    """
    template_metadata: object = manifest.get("prompt_templates")
    if not isinstance(template_metadata, dict):
        raise ValueError("v3 manifest lacks prompt-template metadata")
    if template_metadata.get("version") != TEMPLATE_SET_VERSION:
        raise ValueError(
            "unsupported v3 prompt-template version: "
            f"{template_metadata.get('version')!r}"
        )
    lexicon_metadata: object = manifest.get("prompt_lexicon")
    if not isinstance(lexicon_metadata, dict):
        raise ValueError("v3 manifest lacks prompt-lexicon metadata")
    if lexicon_metadata.get("version") != LEXICON_VERSION:
        raise ValueError(
            "unsupported v3 prompt-lexicon version: "
            f"{lexicon_metadata.get('version')!r}"
        )
    published_lexicon: LexiconInventory = _published_surface_lexicon(corpus_dir)
    if lexicon_metadata.get("content_sha256") != published_lexicon.content_sha256:
        raise ValueError("v3 manifest prompt-lexicon content digest mismatch")
    bridge_metadata: object = manifest.get("semantic_bridges")
    if not isinstance(bridge_metadata, dict):
        raise ValueError("v3 manifest lacks semantic-bridge metadata")
    bridge_version: object = bridge_metadata.get("version")
    bridge_digest: object = bridge_metadata.get("content_sha256")
    bridge_policy: object = bridge_metadata.get("policy")
    if not isinstance(bridge_version, str) or not bridge_version:
        raise ValueError("v3 semantic-bridge version is malformed")
    if not isinstance(bridge_digest, str) or not isinstance(bridge_policy, dict):
        raise ValueError("v3 semantic-bridge content metadata is malformed")
    if bridge_policy.get("version") != bridge_version:
        raise ValueError("v3 semantic-bridge policy/version mismatch")
    expected_bridge_digest: str = sha256(
        _compact_json(bridge_policy).encode("utf-8")
    ).hexdigest()
    if bridge_digest != expected_bridge_digest:
        raise ValueError("v3 semantic-bridge content digest mismatch")


def _verify_v4_manifest_metadata(
    corpus_dir: Path,
    manifest: Mapping[str, object],
) -> None:
    """Verify corpus-v4 tiled geometry metadata and exact view schemas.

    Args:
        corpus_dir (Path): Published corpus root.
        manifest (Mapping[str, object]): Parsed and file-authenticated manifest.

    Returns:
        None.

    Raises:
        ValueError: Geometry metadata, view inventory, or a view schema differs.
    """
    geometry_metadata: object = manifest.get("tiled_geometry")
    if geometry_metadata != _tiled_geometry_metadata():
        raise ValueError("v4 manifest tiled-geometry metadata mismatch")
    raw_files: object = manifest.get("files")
    if not isinstance(raw_files, list):
        raise ValueError("manifest files inventory is malformed")
    view_paths: list[Path] = []
    for raw_entry in raw_files:
        if not isinstance(raw_entry, dict):
            raise ValueError("manifest file entry is malformed")
        relative: object = raw_entry.get("path")
        if (
            isinstance(relative, str)
            and relative.startswith("views/")
            and relative.endswith(".parquet")
        ):
            view_paths.append(corpus_dir / relative)
    if not view_paths:
        raise ValueError("v4 manifest lacks view Parquet shards")
    for path in view_paths:
        if pq.ParquetFile(path).schema_arrow != VIEW_SCHEMA:
            raise ValueError(f"v4 view schema mismatch: {path.relative_to(corpus_dir)}")


def _verify_v5_manifest_metadata(manifest: Mapping[str, object]) -> None:
    """Verify corpus-v5 native-multiscale and inherited Patch32 metadata.

    Args:
        manifest (Mapping[str, object]): Parsed and file-authenticated manifest.

    Returns:
        None.

    Raises:
        ValueError: Configuration or either geometry contract is malformed.
    """
    raw_config: object = manifest.get("config")
    if not isinstance(raw_config, dict):
        raise ValueError("v5 manifest config is malformed")
    patch_cap: object = raw_config.get("naflex_patch_cap")
    if (
        not isinstance(patch_cap, int)
        or isinstance(patch_cap, bool)
        or patch_cap != M40_NATIVE_MULTISCALE_PATCH_CAP
    ):
        raise ValueError(
            f"v5 manifest requires NaFlex patch cap {M40_NATIVE_MULTISCALE_PATCH_CAP}"
        )
    if manifest.get("patch32_contract") != _v5_patch32_contract_metadata():
        raise ValueError("v5 manifest inherited Patch32 contract mismatch")
    expected_native: dict[str, object] = _native_multiscale_geometry_metadata(patch_cap)
    if manifest.get("native_multiscale_geometry") != expected_native:
        raise ValueError("v5 manifest native-multiscale geometry metadata mismatch")


def verify_manifest(
    corpus_dir: Path,
    *,
    required_schema: str | None = None,
) -> dict[str, object]:
    """Verify schema and every recorded file digest before consumption.

    ``required_schema`` is deliberately explicit instead of being inferred
    from a directory name.  Corrected production entrypoints use it to prevent
    a valid legacy manifest from being accepted at a version-two destination,
    while diagnostic callers may omit it to retain read-only v1 support.

    Args:
        corpus_dir (Path): Published corpus root.
        required_schema (str | None): Exact schema required by the caller, or
            ``None`` to accept every supported historical schema.

    Returns:
        dict[str, object]: Parsed manifest.

    Raises:
        FileNotFoundError: Completion marker or shard is absent.
        ValueError: Schema or file digest does not match.
    """
    manifest_path: Path = corpus_dir / "manifest.json"
    manifest: dict[str, object] = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema_version: object = manifest.get("schema_version")
    if schema_version not in SUPPORTED_CORPUS_SCHEMA_VERSIONS:
        raise ValueError(f"unknown M4.0 schema: {schema_version}")
    if (
        required_schema is not None
        and required_schema not in SUPPORTED_CORPUS_SCHEMA_VERSIONS
    ):
        raise ValueError(f"unsupported required M4.0 schema: {required_schema}")
    if required_schema is not None and schema_version != required_schema:
        raise ValueError(
            "M4.0 schema requirement mismatch: "
            f"required={required_schema} actual={schema_version}"
        )
    raw_files: object = manifest.get("files")
    if not isinstance(raw_files, list):
        raise ValueError("manifest files inventory is malformed")
    for raw_entry in raw_files:
        if not isinstance(raw_entry, dict):
            raise ValueError("manifest file entry is malformed")
        relative: object = raw_entry.get("path")
        expected: object = raw_entry.get("sha256")
        if not isinstance(relative, str) or not isinstance(expected, str):
            raise ValueError("manifest file path/digest is malformed")
        path: Path = corpus_dir / relative
        if file_sha256(path) != expected:
            raise ValueError(f"digest mismatch: {relative}")
    if schema_version in {
        PREVIOUS_CORPUS_SCHEMA_VERSION,
        CORPUS_SCHEMA_VERSION,
        NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION,
    }:
        _verify_v3_manifest_metadata(corpus_dir, manifest)
    if schema_version in {
        CORPUS_SCHEMA_VERSION,
        NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION,
    }:
        _verify_v4_manifest_metadata(corpus_dir, manifest)
    if schema_version == NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION:
        _verify_v5_manifest_metadata(manifest)
    return manifest


def parquet_files(corpus_dir: Path, table: str, split: str) -> tuple[Path, ...]:
    """Resolve stable route/prompt shard paths after manifest verification.

    Args:
        corpus_dir (Path): Published corpus root.
        table (str): ``prompts``, ``views/patch32``, or ``views/naflex``.
        split (str): ``train`` or ``val``.

    Returns:
        tuple[Path, ...]: Stable shard paths.
    """
    verify_manifest(corpus_dir)
    directory: Path = corpus_dir / table / split
    return tuple(sorted(directory.glob("part-*.parquet")))
