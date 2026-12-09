# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Publish independent packed label shards and merge their exact ordered rows."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pyarrow.parquet as pq
from build_labels import iter_packed_rows

from .artifact import (
    file_sha256,
    JsonValue,
    LabelBundle,
    LABELS_FILENAME,
    load_bundle,
    publish_bundle,
    require_file,
    SELECTED_LABEL_BUNDLE_SCHEMA_VERSION,
)
from .integration import SPATIAL_VIEWS
from .mass import HeadMass, HEADS, MassAccumulator
from .parallel_input import _header, load_parallel_plan
from .source import BuildInput

# These fields are recomputed over all ordered rows, never summed from shards.
_LOCAL_FIELDS: frozenset[str] = frozenset(
    {
        "schema_version",
        "row_count",
        "outputs",
        "geometry_exposure_count",
        "masses",
        "contingency_00_01_10_11",
        "distinct_media_sources",
        "parallel_shard",
    }
)


def _common_manifest(manifest: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Return global input and policy metadata shared by every partial bundle.

    Args:
        manifest (dict[str, JsonValue]): Published partial or full manifest.

    Returns:
        dict[str, JsonValue]: Metadata excluding shard-local statistics.
    """
    return {key: value for key, value in manifest.items() if key not in _LOCAL_FIELDS}


def _binding(
    plan_path: Path, plan_sha256: str, shard: dict[str, JsonValue]
) -> dict[str, JsonValue]:
    """Describe the exact prepared input consumed by a shard.

    Args:
        plan_path (Path): Authenticated prepared plan.
        plan_sha256 (str): Exact plan-file digest.
        shard (dict[str, JsonValue]): One ordered prepared shard entry.

    Returns:
        dict[str, JsonValue]: Stable shard provenance binding.
    """
    return {
        "plan_path": str(plan_path),
        "plan_sha256": plan_sha256,
        "shard_index": shard["shard_index"],
        "input_sha256": shard["sha256"],
    }


def _validate_rows(bundle: LabelBundle, shard: dict[str, JsonValue]) -> None:
    """Require the exact ordered example and paired-context coverage.

    Args:
        bundle (LabelBundle): Authenticated packed label shard.
        shard (dict[str, JsonValue]): Prepared expected identities.

    Returns:
        None.

    Raises:
        RuntimeError: A row identity, order, or geometry differs.
    """
    context_ids: tuple[str, ...] = tuple(cast(list[str], shard["context_ids"]))
    if (
        bundle.rows.example_ids != tuple(cast(list[str], shard["example_ids"]))
        or bundle.rows.context_ids
        != tuple(context_id for context_id in context_ids for _view in SPATIAL_VIEWS)
        or bundle.rows.spatial_views != SPATIAL_VIEWS * len(context_ids)
    ):
        raise RuntimeError("label shard ordered identities or coverage differ")


def build_shard(
    input_bundle: BuildInput,
    *,
    input_path: Path,
    destination: Path,
    plan_path: Path,
    plan_sha256: str,
    shard_index: int,
) -> dict[str, JsonValue]:
    """Atomically build or reuse one authenticated, independently complete shard.

    Args:
        input_bundle (BuildInput): Prepared subset with global source metadata.
        input_path (Path): Bound roster manifest.
        destination (Path): Canonical ``shards/NNN`` output directory.
        plan_path (Path): Prepared authenticated plan path.
        plan_sha256 (str): Trusted exact plan digest.
        shard_index (int): Prepared shard index.

    Returns:
        dict[str, JsonValue]: Complete partial label manifest.

    Raises:
        RuntimeError: Prepared identities, existing output, or coverage differ.
    """
    plan: dict[str, JsonValue] = load_parallel_plan(
        plan_path, expected_plan_sha256=plan_sha256
    )
    shards: list[dict[str, JsonValue]] = cast(
        list[dict[str, JsonValue]], plan["shards"]
    )
    if shard_index < 0 or shard_index >= len(shards):
        raise RuntimeError("label shard index is outside the prepared plan")
    shard: dict[str, JsonValue] = shards[shard_index]
    if destination != plan_path.parent / "shards" / f"{shard_index:03d}":
        raise RuntimeError("label shard destination differs from its prepared plan")
    require_file(
        plan_path.parent / cast(str, shard["input_file"]),
        cast(str, shard["sha256"]),
        label="prepared label shard",
    )
    header: dict[str, JsonValue] = cast(dict[str, JsonValue], plan["global_header"])
    if (
        _header(input_bundle, input_path) != header
        or input_bundle.selection_completion_sha256 is None
    ):
        raise RuntimeError("label shard source metadata differs from its prepared plan")
    binding: dict[str, JsonValue] = _binding(plan_path, plan_sha256, shard)
    if destination.exists() or destination.is_symlink():
        existing: LabelBundle = load_bundle(destination)
        if (
            existing.manifest.get("schema_version")
            != SELECTED_LABEL_BUNDLE_SCHEMA_VERSION
            or existing.manifest.get("parallel_shard") != binding
        ):
            raise RuntimeError("existing label shard belongs to different inputs")
        _validate_rows(existing, shard)
        return existing.manifest
    manifest_core: dict[str, JsonValue] = {"parallel_shard": binding}

    def rows() -> Iterator[dict[str, object]]:
        """Check exact prepared row order while reusing production packing.

        Yields:
            dict[str, object]: Already packed production rows.
        """
        expected: list[str] = cast(list[str], shard["example_ids"])
        count: int = 0
        context_ids: list[str] = cast(list[str], shard["context_ids"])
        for row in iter_packed_rows(
            input_bundle, input_path, manifest_core, partial=True
        ):
            if (
                count >= len(expected)
                or row["example_id"] != expected[count]
                or row["context_id"] != context_ids[count // len(SPATIAL_VIEWS)]
                or row["spatial_view"] != SPATIAL_VIEWS[count % len(SPATIAL_VIEWS)]
            ):
                raise RuntimeError("label shard source row order differs")
            count += 1
            yield row
        if count != len(expected):
            raise RuntimeError("label shard source coverage differs")

    return publish_bundle(
        destination,
        rows=rows(),
        manifest_core=manifest_core,
        schema_version=SELECTED_LABEL_BUNDLE_SCHEMA_VERSION,
    )


def aggregate(
    plan_path: Path,
    *,
    destination: Path,
    expected_plan_sha256: str | None = None,
) -> dict[str, JsonValue]:
    """Stream ordered packed shards into the unchanged single v5 label bundle.

    Args:
        plan_path (Path): Prepared plan binding the complete ordered population.
        destination (Path): Final canonical label bundle directory.
        expected_plan_sha256 (str | None): Optional trusted plan-file digest.

    Returns:
        dict[str, JsonValue]: Complete manifest with exact global class masses.

    Raises:
        RuntimeError: A prepared file or shard is missing, incomplete, or mismatched.
        ValueError: A global active view/head lacks positive class mass.
    """
    plan: dict[str, JsonValue] = load_parallel_plan(
        plan_path, expected_plan_sha256=expected_plan_sha256
    )
    plan_sha256: str = file_sha256(plan_path)
    shards: list[dict[str, JsonValue]] = cast(
        list[dict[str, JsonValue]], plan["shards"]
    )
    bundles: list[LabelBundle] = []
    manifest_core: dict[str, JsonValue] | None = None
    for shard in shards:
        require_file(
            plan_path.parent / cast(str, shard["input_file"]),
            cast(str, shard["sha256"]),
            label="prepared label shard",
        )
        index: int = cast(int, shard["shard_index"])
        bundle: LabelBundle = load_bundle(plan_path.parent / "shards" / f"{index:03d}")
        if bundle.manifest.get(
            "schema_version"
        ) != SELECTED_LABEL_BUNDLE_SCHEMA_VERSION or bundle.manifest.get(
            "parallel_shard"
        ) != _binding(
            plan_path, plan_sha256, shard
        ):
            raise RuntimeError("label shard belongs to different prepared inputs")
        _validate_rows(bundle, shard)
        common: dict[str, JsonValue] = _common_manifest(bundle.manifest)
        if manifest_core is not None and common != manifest_core:
            raise RuntimeError("label shards disagree on global source metadata")
        manifest_core = common
        bundles.append(bundle)
    if manifest_core is None:
        raise RuntimeError("prepared label plan has no shards")
    global_shard: dict[str, JsonValue] = {
        "context_ids": plan["context_ids"],
        "example_ids": plan["example_ids"],
    }
    if destination.exists() or destination.is_symlink():
        existing: LabelBundle = load_bundle(destination)
        if (
            existing.manifest.get("schema_version")
            != SELECTED_LABEL_BUNDLE_SCHEMA_VERSION
            or _common_manifest(existing.manifest) != manifest_core
        ):
            raise RuntimeError("existing label bundle belongs to different inputs")
        _validate_rows(existing, global_shard)
        return existing.manifest
    core: dict[str, JsonValue] = manifest_core

    def rows() -> Iterator[dict[str, object]]:
        """Accumulate per-row scalar fractions without decoding target masks.

        Yields:
            dict[str, object]: Packed rows in exact global source order.
        """
        accumulator: MassAccumulator = MassAccumulator(
            tuple(cast(list[str], core["views"]))
        )
        contingency: Counter[int] = Counter()
        media_digests: set[str] = set()
        count: int = 0
        expected: list[str] = cast(list[str], plan["example_ids"])
        for bundle in bundles:
            parquet: pq.ParquetFile = pq.ParquetFile(bundle.path / LABELS_FILENAME)
            for batch in parquet.iter_batches(batch_size=128):
                for row in cast(list[dict[str, object]], batch.to_pylist()):
                    if count >= len(expected) or row["example_id"] != expected[count]:
                        raise RuntimeError("merged label order or coverage differs")
                    count += 1
                    cubes: int = cast(int, row["cube_count"])
                    cells_per_cube: int = cast(int, row["grid_height"]) * cast(
                        int, row["grid_width"]
                    )
                    cells: int = cubes * cells_per_cube
                    counts: list[int] = cast(list[int], row["contingency"])
                    if (
                        cells <= 0
                        or len(counts) != 4
                        or min(counts) < 0
                        or sum(counts) != cells
                        or (counts[2] + counts[3]) % cells_per_cube
                    ):
                        raise RuntimeError("label shard integer target counts differ")
                    views: tuple[str, ...] = tuple(
                        json.loads(cast(str, row["views_json"]))
                    )
                    # Reuse the serial accumulator; fsum receives every original
                    # per-row fraction, not rounded partial-shard totals.
                    accumulator._add_values(
                        views,
                        {
                            "spatial": (counts[1] + counts[3]) / cells,
                            "temporal": ((counts[2] + counts[3]) // cells_per_cube)
                            / cubes,
                            "joint": counts[3] / cells,
                        },
                    )
                    for index, value in enumerate(counts):
                        contingency[index] += value
                    clock: dict[str, JsonValue] = json.loads(
                        cast(str, row["clock_provenance_json"])
                    )
                    media_digests.add(cast(str, clock["media_sha256"]))
                    yield row
        if count != len(expected) or count != 2 * cast(int, core["base_context_count"]):
            raise RuntimeError("merged labels lack full retained-context coverage")
        masses: dict[str, dict[str, HeadMass]] = accumulator.finish()
        core.update(
            {
                "geometry_exposure_count": count,
                "masses": {
                    view: {
                        head: {
                            "positive_mass": masses[view][head].positive_mass,
                            "negative_mass": masses[view][head].negative_mass,
                            "pos_weight": masses[view][head].pos_weight,
                            "sample_count": masses[view][head].sample_count,
                        }
                        for head in HEADS
                    }
                    for view in masses
                },
                "contingency_00_01_10_11": [contingency[index] for index in range(4)],
                "distinct_media_sources": len(media_digests),
            }
        )

    return publish_bundle(
        destination,
        rows=rows(),
        manifest_core=core,
        schema_version=SELECTED_LABEL_BUNDLE_SCHEMA_VERSION,
    )
