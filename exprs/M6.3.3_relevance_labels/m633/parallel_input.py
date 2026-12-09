# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Prepare authenticated, metadata-only inputs for independent label workers."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import cast, TYPE_CHECKING

from m6331 import PlanRow, SpatialCompletion
from stove.progress import report

from .artifact import canonical_json, file_sha256, JsonValue
from .integration import (
    _native_rows,
    _SourceContexts,
    load_build_input_from_artifacts,
    source_schema_identity,
)
from .source import BuildInput

if TYPE_CHECKING:
    from m6332 import SelectionCompletion

# Local worker capsules are bound to one authenticated source adapter.
PLAN_SCHEMA: str = "m633-parallel-input-v1"


def _header(input_bundle: BuildInput, input_path: Path) -> dict[str, JsonValue]:
    """Serialize the global label identity without the lazy context stream.

    Args:
        input_bundle (BuildInput): Globally authenticated input metadata.
        input_path (Path): Original roster manifest.

    Returns:
        dict[str, JsonValue]: JSON header for workers and aggregation.
    """
    return {
        "upstream": {
            name: {"path": str(identity.path), "sha256": identity.sha256}
            for name, identity in input_bundle.upstream.items()
        },
        "spatial_completion_sha256": input_bundle.spatial_completion_sha256,
        "m62_snapshot_manifest_sha256": input_bundle.m62_snapshot_manifest_sha256,
        "m62_snapshot_complete": input_bundle.m62_snapshot_complete,
        "active_views": list(input_bundle.active_views),
        "base_context_count": input_bundle.base_context_count,
        "selection_completion_sha256": input_bundle.selection_completion_sha256,
        "excluded_context_ids": list(input_bundle.excluded_context_ids),
        "input_path": str(input_path),
    }


def load_parallel_plan(
    plan_path: Path, *, expected_plan_sha256: str | None = None
) -> dict[str, JsonValue]:
    """Authenticate the completed plan without scanning any worker capsules.

    Args:
        plan_path (Path): Prepared ``plan.json`` file.
        expected_plan_sha256 (str | None): Optional additional externally pinned SHA.

    Returns:
        dict[str, JsonValue]: Exact global identity and ordered shard descriptors.

    Raises:
        RuntimeError: The completion, plan, schema, or externally trusted pin differs.
    """
    if (
        plan_path.parent.is_symlink()
        or plan_path.is_symlink()
        or not plan_path.is_file()
    ):
        raise RuntimeError("parallel input plan must be a regular file")
    payload: bytes = plan_path.read_bytes()
    digest: str = hashlib.sha256(payload).hexdigest()
    marker_path: Path = plan_path.parent / "complete.json"
    if marker_path.is_symlink() or not marker_path.is_file():
        raise RuntimeError("parallel input completion must be a regular file")
    marker: dict[str, JsonValue] = json.loads(marker_path.read_bytes())
    plan: dict[str, JsonValue] = json.loads(payload)
    if (
        marker != {"schema_version": PLAN_SCHEMA, "manifest_sha256": digest}
        or (expected_plan_sha256 is not None and digest != expected_plan_sha256)
        or plan.get("schema_version") != PLAN_SCHEMA
        or plan.get("source_schema_identity") != source_schema_identity(selection=True)
    ):
        raise RuntimeError("parallel input plan identity differs")
    descriptors: list[dict[str, JsonValue]] = cast(
        list[dict[str, JsonValue]], plan["shards"]
    )
    context_ids: list[str] = []
    example_ids: list[str] = []
    for index, descriptor in enumerate(descriptors):
        if (
            descriptor["shard_index"] != index
            or descriptor["input_file"] != f"input_{index:03d}.pkl"
        ):
            raise RuntimeError("parallel input shard identity differs")
        context_ids.extend(cast(list[str], descriptor["context_ids"]))
        example_ids.extend(cast(list[str], descriptor["example_ids"]))
    header: dict[str, JsonValue] = cast(dict[str, JsonValue], plan["global_header"])
    exclusions: list[str] = cast(list[str], header["excluded_context_ids"])
    if (
        not context_ids
        or context_ids != plan["context_ids"]
        or example_ids != plan["example_ids"]
        or len(set(context_ids)) != len(context_ids)
        or len(example_ids) != 2 * len(context_ids)
        or len(set(example_ids)) != len(example_ids)
        or len(set(exclusions)) != len(exclusions)
        or set(context_ids) & set(exclusions)
        or len(context_ids) != cast(int, header["base_context_count"]) - len(exclusions)
    ):
        raise RuntimeError("parallel input context coverage differs")
    return plan


def prepare_inputs(
    *,
    roster_dir: Path,
    roster_manifest_sha256: str,
    spatial_completion_path: Path,
    spatial_completion_file_sha256: str,
    spatial_completion_sha256: str,
    selection_completion_path: Path,
    selection_completion_file_sha256: str,
    destination: Path,
    shards: int = 32,
) -> dict[str, JsonValue]:
    """Authenticate global sources once and publish contiguous worker inputs.

    Only metadata, packed selected masks, and lazy half-score references are
    serialized. Worker capsules are trusted local pickle files, authenticated
    against the source-bound plan before deserialization; they are not portable
    interchange files. Native masks remain worker-local tensor calculations.

    Args:
        roster_dir (Path): Bound roster directory.
        roster_manifest_sha256 (str): Exact roster manifest SHA.
        spatial_completion_path (Path): Bound spatial score completion.
        spatial_completion_file_sha256 (str): Exact score completion file SHA.
        spatial_completion_sha256 (str): Semantic score completion SHA.
        selection_completion_path (Path): Full-roster selected-mask completion.
        selection_completion_file_sha256 (str): Exact selected completion SHA.
        destination (Path): New parallel-input directory, published atomically.
        shards (int): Requested nonempty shard count, capped by successful contexts.

    Returns:
        dict[str, JsonValue]: Completed global plan and ordered shard descriptors.

    Raises:
        ValueError: Shard count or destination is invalid.
        RuntimeError: Existing inputs differ or no selected contexts remain.
    """
    if not destination.is_absolute() or shards < 1:
        raise ValueError(
            "parallel inputs require an absolute destination and shards > 0"
        )
    arguments: dict[str, JsonValue] = {
        "roster_dir": str(roster_dir.resolve()),
        "roster_manifest_sha256": roster_manifest_sha256,
        "spatial_completion_path": str(spatial_completion_path.resolve()),
        "spatial_completion_file_sha256": spatial_completion_file_sha256,
        "spatial_completion_sha256": spatial_completion_sha256,
        "selection_completion_path": str(selection_completion_path.resolve()),
        "selection_completion_file_sha256": selection_completion_file_sha256,
        "shards": shards,
    }
    if destination.exists() or destination.is_symlink():
        existing: dict[str, JsonValue] = load_parallel_plan(destination / "plan.json")
        if existing.get("arguments") != arguments:
            raise RuntimeError("existing parallel inputs belong to different sources")
        return existing
    input_bundle: BuildInput
    input_path: Path
    input_bundle, input_path = load_build_input_from_artifacts(
        roster_dir=roster_dir,
        roster_manifest_sha256=roster_manifest_sha256,
        spatial_completion_path=spatial_completion_path,
        spatial_completion_file_sha256=spatial_completion_file_sha256,
        spatial_completion_sha256=spatial_completion_sha256,
        selection_completion_path=selection_completion_path,
        selection_completion_file_sha256=selection_completion_file_sha256,
    )
    sources: _SourceContexts = cast(_SourceContexts, input_bundle.contexts)
    if sources.selection is None:
        raise RuntimeError("parallel labels require selected spatial masks")
    exclusions: set[str] = set(input_bundle.excluded_context_ids)
    ordered_ids: tuple[str, ...] = tuple(
        cast(str, row["context_id"])
        for part in sources.completion.parts
        for row in part.rows
        if row["spatial_view"] == "qwen_nearest32_half"
        and row["context_id"] not in exclusions
    )
    if not ordered_ids:
        raise RuntimeError("no Qwen-verified contexts remain")
    native_by_context: dict[str, PlanRow] = _native_rows(sources.completion.plan.rows)
    examples_by_context: dict[str, tuple[str, str]] = {
        row.context_id: (row.example_id, native_by_context[row.context_id].example_id)
        for row in sources.completion.plan.rows
        if row.spatial_view == "qwen_nearest32_half"
    }
    count: int = min(shards, len(ordered_ids))
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging: Path = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.inputs.", dir=destination.parent)
    )
    descriptors: list[JsonValue] = []
    try:
        for index in range(count):
            context_ids: tuple[str, ...] = ordered_ids[
                index
                * len(ordered_ids)
                // count : (index + 1)
                * len(ordered_ids)
                // count
            ]
            wanted: set[str] = set(context_ids)
            roster_subset: dict[str, dict[str, object]] = {
                context: sources.roster_by_id[context] for context in context_ids
            }
            completion: SpatialCompletion = replace(
                sources.completion,
                plan=replace(
                    sources.completion.plan,
                    manifest={
                        key: value
                        for key, value in sources.completion.plan.manifest.items()
                        if key != "rows"
                    },
                    rows=tuple(
                        row
                        for row in sources.completion.plan.rows
                        if row.context_id in wanted
                    ),
                ),
                parts=tuple(
                    replace(
                        part,
                        rows=tuple(
                            row
                            for row in part.rows
                            if row["context_id"] in wanted
                            and row["spatial_view"] == "qwen_nearest32_half"
                        ),
                    )
                    for part in sources.completion.parts
                    if any(row["context_id"] in wanted for row in part.rows)
                ),
            )
            selection: SelectionCompletion = replace(
                sources.selection,
                plan=replace(
                    sources.selection.plan,
                    scores=completion,
                    rows=tuple(
                        row
                        for row in sources.selection.plan.rows
                        if row.context_id in wanted
                    ),
                    roster_rows=roster_subset,
                    score_metadata={},
                ),
                results={
                    context: sources.selection.results[context]
                    for context in context_ids
                },
            )
            capsule: tuple[BuildInput, Path] = (
                input_bundle._replace(
                    contexts=replace(
                        sources,
                        completion=completion,
                        selection=selection,
                        roster_by_id=roster_subset,
                    )
                ),
                input_path,
            )
            payload: bytes = pickle.dumps(capsule, protocol=pickle.HIGHEST_PROTOCOL)
            name: str = f"input_{index:03d}.pkl"
            (staging / name).write_bytes(payload)
            descriptors.append(
                {
                    "shard_index": index,
                    "input_file": name,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "context_ids": list(context_ids),
                    "example_ids": [
                        example
                        for context in context_ids
                        for example in examples_by_context[context]
                    ],
                }
            )
            report(100.0 * (index + 1) / count, progress_total=(index + 1, count))
        plan: dict[str, JsonValue] = {
            "schema_version": PLAN_SCHEMA,
            "source_schema_identity": source_schema_identity(selection=True),
            "arguments": arguments,
            "global_header": _header(input_bundle, input_path),
            "context_ids": list(ordered_ids),
            "example_ids": [
                example
                for context in ordered_ids
                for example in examples_by_context[context]
            ],
            "shards": descriptors,
        }
        plan_payload: bytes = (canonical_json(plan) + "\n").encode()
        (staging / "plan.json").write_bytes(plan_payload)
        (staging / "complete.json").write_text(
            canonical_json(
                {
                    "schema_version": PLAN_SCHEMA,
                    "manifest_sha256": hashlib.sha256(plan_payload).hexdigest(),
                }
            )
            + "\n"
        )
        os.replace(staging, destination)
        return plan
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def load_shard_input(
    plan_path: Path,
    shard_index: int,
    *,
    expected_plan_sha256: str | None = None,
) -> tuple[BuildInput, Path]:
    """Read only one SHA-bound local capsule without reopening global sources.

    Args:
        plan_path (Path): Source-bound prepared plan.
        shard_index (int): Zero-based contiguous worker identity.
        expected_plan_sha256 (str | None): Optional externally trusted plan SHA.

    Returns:
        tuple[BuildInput, Path]: Global header and shard-local lazy row stream.

    Raises:
        RuntimeError: Plan, capsule bytes, header, or assigned contexts differ.
        IndexError: Worker index is outside the prepared shard inventory.
    """
    plan: dict[str, JsonValue] = load_parallel_plan(
        plan_path, expected_plan_sha256=expected_plan_sha256
    )
    descriptors: list[dict[str, JsonValue]] = cast(
        list[dict[str, JsonValue]], plan["shards"]
    )
    if not 0 <= shard_index < len(descriptors):
        raise IndexError("parallel input shard index is out of range")
    descriptor: dict[str, JsonValue] = descriptors[shard_index]
    capsule_path: Path = plan_path.parent / f"input_{shard_index:03d}.pkl"
    if capsule_path.is_symlink() or not capsule_path.is_file():
        raise RuntimeError("parallel input capsule must be a regular file")
    # Never unpickle unverified bytes or an externally supplied interchange file.
    payload: bytes = capsule_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != descriptor["sha256"]:
        raise RuntimeError("parallel input capsule digest differs")
    input_bundle: BuildInput
    input_path: Path
    input_bundle, input_path = pickle.loads(payload)
    sources: _SourceContexts = cast(_SourceContexts, input_bundle.contexts)
    if (
        _header(input_bundle, input_path) != plan["global_header"]
        or list(sources.roster_by_id) != descriptor["context_ids"]
    ):
        raise RuntimeError("parallel input capsule assignment differs")
    return input_bundle, input_path
