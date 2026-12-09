# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pinned identity and validation contracts for hard-negative neighbors."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from hashlib import sha256
from typing import cast, NamedTuple, TypeAlias

from .taxonomy import Taxonomy

# These are the exact public checkpoints used by the initial M4.1 comparison.
PINNED_MODEL_REVISIONS: tuple[tuple[str, str], ...] = (
    (
        "google/siglip2-base-patch32-256",
        "94dffa8cb1179de3e03f091dbc3917e5d5a9ae84",
    ),
    (
        "google/siglip2-base-patch16-naflex",
        "b53b807d3a2d5e2b3911292f2d69e5341cdc064c",
    ),
)

# Bump whenever the persisted neighbor contract changes incompatibly.
NEIGHBOR_SCHEMA_VERSION: str = "m4.0-hard-neighbors-v4"


class ScoredNeighbor(NamedTuple):
    """Pair one candidate category with its exact combined cosine score.

    Attributes:
        category_id (str): Canonical candidate category identifier.
        similarity (float): Combined pinned-tower cosine similarity.
    """

    category_id: str
    similarity: float


# Complete scored ranking for every canonical anchor category.
HardNeighborMap: TypeAlias = dict[str, tuple[ScoredNeighbor, ...]]


def taxonomy_sha256(taxonomy: Taxonomy) -> str:
    """Hash every semantic field that can change neighbor interpretation.

    Args:
        taxonomy (Taxonomy): Canonical M4.0 taxonomy.

    Returns:
        str: SHA-256 digest of the canonical compact taxonomy payload.
    """
    payload: dict[str, object] = {
        "categories": [asdict(category) for category in taxonomy.categories],
        "native_to_canonical": dict(sorted(taxonomy.native_to_canonical.items())),
        "hierarchy_edges": [asdict(edge) for edge in taxonomy.hierarchy_edges],
        "unresolved_native_keys": list(taxonomy.unresolved_native_keys),
        "semantic_bridges": asdict(taxonomy.semantic_bridges),
    }
    encoded: bytes = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _require_sha256(value: object, *, field: str) -> str:
    """Require one lowercase SHA-256 hexadecimal string.

    Args:
        value (object): Candidate digest.
        field (str): Field name used in diagnostics.

    Returns:
        str: Validated digest.

    Raises:
        ValueError: The candidate is not a lowercase SHA-256 digest.
    """
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def validate_neighbor_artifact(
    raw_artifact: object,
    taxonomy: Taxonomy,
) -> HardNeighborMap:
    """Validate a neighbor artifact against the exact current taxonomy and pins.

    Args:
        raw_artifact (object): Decoded JSON artifact.
        taxonomy (Taxonomy): Taxonomy built from the current source inventory.

    Returns:
        HardNeighborMap: Complete deterministic scored rankings.

    Raises:
        ValueError: The artifact is malformed, stale, incomplete, or unpinned.
    """
    if not isinstance(raw_artifact, dict):
        raise ValueError("hard-neighbor artifact must be a JSON object")
    artifact: dict[str, object] = cast(dict[str, object], raw_artifact)
    if artifact.get("schema_version") != NEIGHBOR_SCHEMA_VERSION:
        raise ValueError("unsupported hard-neighbor schema")
    expected_models: list[dict[str, str]] = [
        {"model_id": model_id, "revision": revision}
        for model_id, revision in PINNED_MODEL_REVISIONS
    ]
    if artifact.get("models") != expected_models:
        raise ValueError("hard-neighbor model revisions do not match M4.1 pins")
    if artifact.get("taxonomy_sha256") != taxonomy_sha256(taxonomy):
        raise ValueError("hard-neighbor taxonomy digest is stale")
    expected_strings: dict[str, str] = {
        category.category_id: category.display_name for category in taxonomy.categories
    }
    if artifact.get("category_strings") != expected_strings:
        raise ValueError("hard-neighbor category strings do not match the taxonomy")
    combination: object = artifact.get("combination")
    if combination not in {"encode_once", "equal_cosine_average"}:
        raise ValueError("hard-neighbor combination rule is invalid")
    for field in ("text_tower_sha256", "tokenizer_contract_sha256"):
        digest_values: object = artifact.get(field)
        if not isinstance(digest_values, list) or len(digest_values) != len(
            expected_models
        ):
            raise ValueError(f"{field} must contain one digest per pinned model")
        for index, value in enumerate(digest_values):
            _require_sha256(value, field=f"{field}[{index}]")

    raw_neighbors: object = artifact.get("neighbors")
    if not isinstance(raw_neighbors, dict):
        raise ValueError("hard-neighbor artifact must contain object-valued neighbors")
    neighbor_rows: dict[str, object] = cast(dict[str, object], raw_neighbors)
    category_ids: set[str] = set(expected_strings)
    if set(neighbor_rows) != category_ids:
        raise ValueError("hard-neighbor rows do not cover the exact taxonomy")
    validated: HardNeighborMap = {}
    category_id: str
    raw_values: object
    for category_id, raw_values in neighbor_rows.items():
        if not isinstance(raw_values, list):
            raise ValueError(f"malformed hard-neighbor row for {category_id}")
        ranking: list[ScoredNeighbor] = []
        for index, raw_value in enumerate(raw_values):
            if not isinstance(raw_value, dict):
                raise ValueError(f"malformed hard-neighbor row for {category_id}")
            value: dict[str, object] = cast(dict[str, object], raw_value)
            if set(value) != {"category_id", "similarity"}:
                raise ValueError(f"malformed hard-neighbor row for {category_id}")
            candidate_id: object = value["category_id"]
            raw_similarity: object = value["similarity"]
            if not isinstance(candidate_id, str):
                raise ValueError(
                    f"hard-neighbor candidate {category_id}[{index}] must be a string"
                )
            if isinstance(raw_similarity, bool) or not isinstance(
                raw_similarity, (int, float)
            ):
                raise ValueError(
                    f"hard-neighbor similarity {category_id}[{index}] must be numeric"
                )
            similarity: float = float(raw_similarity)
            if not math.isfinite(similarity) or not -1.000001 <= similarity <= 1.000001:
                raise ValueError(
                    f"hard-neighbor similarity {category_id}[{index}] is invalid"
                )
            ranking.append(ScoredNeighbor(candidate_id, similarity))
        expected_neighbors: set[str] = category_ids - {category_id}
        ranked_ids: list[str] = [neighbor.category_id for neighbor in ranking]
        if (
            len(ranking) != len(expected_neighbors)
            or set(ranked_ids) != expected_neighbors
        ):
            raise ValueError(
                f"hard-neighbor row for {category_id} is not a complete ranking"
            )
        expected_ranking: list[ScoredNeighbor] = sorted(
            ranking,
            key=lambda neighbor: (-neighbor.similarity, neighbor.category_id),
        )
        if ranking != expected_ranking:
            raise ValueError(f"hard-neighbor row for {category_id} is not score-sorted")
        validated[category_id] = tuple(ranking)
    return validated
