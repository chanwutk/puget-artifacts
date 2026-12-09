# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build M6.3.3.1 work plans from roster and M7.2 sampling metadata only."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import cast

import pyarrow as pa
import pyarrow.parquet as pq

from .artifact import (
    canonical_json,
    file_sha256,
    JsonValue,
    PlanRow,
    spatial_example_id,
    SPATIAL_VIEWS,
    SpatialView,
)
from .geometry import (
    GEOMETRY_SCHEMA_VERSION,
    native_capped_geometry_payload,
    qwen_half_geometry_payload,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
M632_ROOT: Path = REPO_ROOT / "exprs" / "M6.3.2_relevance_roster"
M721_ROOT: Path = REPO_ROOT / "exprs" / "M7.2.1_dpo_masks"
M496_ROOT: Path = REPO_ROOT / "exprs" / "M4.9.6_benchmark"
M491_ROOT: Path = REPO_ROOT / "exprs" / "M4.9.1_model_designs"
for import_root in (REPO_ROOT, M632_ROOT, M721_ROOT, M496_ROOT, M491_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m632.artifact import load_roster  # noqa: E402
from m721.artifact.completion import (  # noqa: E402
    CompletionIndex,
    CompletionRecord,
    validate_completion,
)
from m721.artifact.rows import CONTEXT_SCHEMA, ContextRow  # noqa: E402
from m721.artifact.shard import (  # noqa: E402
    CONTEXTS_FILENAME,
    inspect_shard_manifest,
    ShardInspection,
)
from m721.plan.types import MediaLocator  # noqa: E402


def load_m49_teacher(
    selection_path: Path, training_plan_sha256: str, stage: int
) -> dict[str, JsonValue]:
    """Reuse M4.9.6 authentication for the text-SO400M best-AP teacher.

    Args:
        selection_path (Path): Published best-AP stage selection.
        training_plan_sha256 (str): Exact producing all-stage plan digest.
        stage (int): Selected one-based M4.9 stage.

    Returns:
        dict[str, JsonValue]: Explicit checkpoint, selection and tower provenance.
    """
    from m491.design import BASE_REVISION, SO400M_REVISION
    from m496.deployment import load_selected_model, SelectedModel

    selected: SelectedModel = load_selected_model(
        selection_path,
        expected_training_plan_sha256=training_plan_sha256,
        expected_stage=stage,
        design_name="text_so400m",
        base_revision=BASE_REVISION,
        so400m_revision=SO400M_REVISION,
    )
    return {
        "selection_path": str(selection_path.resolve()),
        "selection_file_sha256": file_sha256(selection_path),
        "selection_sha256": selected.selection_sha256,
        **cast(dict[str, JsonValue], asdict(selected.selection)),
        "design_name": selected.design_name,
        "base_revision": selected.base_revision,
        "so400m_revision": selected.so400m_revision,
    }


def _input_binding(
    manifest: Mapping[str, object], logical_name: str
) -> Mapping[str, object]:
    """Return one exact upstream binding from an M6.3.2 manifest.

    Args:
        manifest (Mapping[str, object]): Authenticated roster manifest.
        logical_name (str): Required logical input role.

    Returns:
        Mapping[str, object]: Unique binding.

    Raises:
        RuntimeError: The input binding is absent, repeated, or malformed.
    """
    raw: object = manifest.get("inputs")
    if not isinstance(raw, list):
        raise RuntimeError("roster input bindings are malformed")
    matches: list[Mapping[str, object]] = [
        cast(Mapping[str, object], item)
        for item in raw
        if isinstance(item, dict) and item.get("logical_name") == logical_name
    ]
    if len(matches) != 1:
        raise RuntimeError(f"roster must bind one {logical_name} input")
    return matches[0]


def _load_sampling_contexts(
    completion_path: Path,
    *,
    completion_file_sha256: str,
    completion_sha256: str,
    selected_context_ids: set[str],
) -> dict[str, ContextRow]:
    """Load selected context rows without opening M7.2 reference scores.

    Args:
        completion_path (Path): M7.2.1 completion index.
        completion_file_sha256 (str): Exact completion-file digest.
        completion_sha256 (str): Exact semantic completion digest.
        selected_context_ids (set[str]): Roster contexts to project.

    Returns:
        dict[str, ContextRow]: Exact selected sampling metadata.

    Raises:
        RuntimeError: Completion, shard, schema, or coverage differs.
    """
    if file_sha256(completion_path) != completion_file_sha256:
        raise RuntimeError("M7.2.1 completion file digest differs")
    completion: CompletionIndex = validate_completion(
        completion_path, _manifest_only=True
    )
    if completion.completion_sha256 != completion_sha256:
        raise RuntimeError("M7.2.1 semantic completion differs")
    result: dict[str, ContextRow] = {}
    completion_root: Path = completion_path.parent.resolve()
    for record in completion.records:
        record_value: CompletionRecord = record
        shard_path: Path = (completion_root / record_value.relative_path).resolve()
        try:
            shard_path.relative_to(completion_root)
        except ValueError as error:
            raise RuntimeError("M7.2.1 shard escapes its completion root") from error
        inspection: ShardInspection = inspect_shard_manifest(shard_path)
        if (
            inspection.manifest_sha256 != record_value.manifest_sha256
            or inspection.manifest.content_sha256 != record_value.content_sha256
        ):
            raise RuntimeError("M7.2.1 shard differs from its completion")
        wanted: tuple[str, ...] = tuple(
            context_id
            for context_id in inspection.context_ids
            if context_id in selected_context_ids
        )
        if not wanted:
            continue
        contexts_path: Path = shard_path / CONTEXTS_FILENAME
        declared_digest: str = cast(str, inspection.manifest.files[CONTEXTS_FILENAME])
        if file_sha256(contexts_path) != declared_digest:
            raise RuntimeError("M7.2.1 context rows differ from their manifest")
        table: pa.Table = pq.read_table(
            contexts_path,
            filters=[("context_id", "in", wanted)],
        )
        if not table.schema.equals(CONTEXT_SCHEMA):
            raise RuntimeError("M7.2.1 context schema differs")
        for value in table.to_pylist():
            context: ContextRow = ContextRow.from_dict(value)
            if context.context_id in result:
                raise RuntimeError("M7.2.1 repeats a selected context")
            result[context.context_id] = context
    if set(result) != selected_context_ids:
        raise RuntimeError("M7.2.1 sampling-context coverage differs")
    return result


def _geometry_identity(payload: Mapping[str, JsonValue]) -> tuple[str, str]:
    """Encode and hash one complete spatial preprocessing recipe.

    Args:
        payload (Mapping[str, JsonValue]): Complete geometry provenance.

    Returns:
        tuple[str, str]: Canonical JSON and its SHA-256 digest.
    """
    geometry_json: str = canonical_json(dict(payload))
    return geometry_json, hashlib.sha256(geometry_json.encode("utf-8")).hexdigest()


def _candidate_rows(
    roster_row: Mapping[str, object], context: ContextRow
) -> tuple[PlanRow, PlanRow]:
    """Join one roster context and expand it to both spatial views.

    Args:
        roster_row (Mapping[str, object]): Authenticated M6.3.2 row.
        context (ContextRow): Authenticated M7.2.1 sampling metadata.

    Returns:
        tuple[PlanRow, PlanRow]: Qwen-half then native-capped unassigned rows.

    Raises:
        RuntimeError: Text, media, geometry, clock, or source identity differs.
    """
    context_id: str = cast(str, roster_row["context_id"])
    question: str = cast(str, roster_row["question"])
    labels: tuple[str, ...] = tuple(cast(Sequence[str], roster_row["choice_labels"]))
    choices: tuple[str, ...] = tuple(cast(Sequence[str], roster_row["choice_texts"]))
    physical_video_id: str = (
        f"{roster_row['physical_video_namespace']}\0{roster_row['physical_video_key']}"
    )
    if (
        context.context_id != context_id
        or context.sample_id != context_id
        or context.prompt != question
        or context.choice_labels != labels
        or context.choice_texts != choices
        or context.gold_label != roster_row["gold_label"]
        or context.source_dataset != roster_row["source_dataset"]
        or context.source_row_sha256 != roster_row["m721_source_row_sha256"]
        or context.physical_video_id != physical_video_id
    ):
        raise RuntimeError("roster and M7.2.1 sampling context differ")
    locator_raw: object = roster_row.get("media_locator_json")
    if not isinstance(locator_raw, str):
        raise RuntimeError("roster lacks a media locator")
    locator_value: object = json.loads(locator_raw)
    if not isinstance(locator_value, dict):
        raise RuntimeError("roster media locator is malformed")
    locator: MediaLocator = MediaLocator(**locator_value)
    media_sha256: str = cast(str, roster_row["media_sha256"])
    locator_sha256: str | None = (
        locator.file_sha256 if locator.kind == "file" else locator.member_sha256
    )
    active_path: str | None = (
        locator.file_path if locator.kind == "file" else locator.archive_path
    )
    if locator_sha256 != media_sha256:
        raise RuntimeError("roster and locator media digests differ")
    if active_path is None or not Path(active_path).is_absolute():
        raise RuntimeError("media locator lacks an absolute active path")
    cube_count: int
    grid_height: int
    grid_width: int
    cube_count, grid_height, grid_width = context.fine_grid_shape
    if (
        len(context.frame_indices) != 2 * cube_count
        or context.frame_height != 32 * grid_height
        or context.frame_width != 32 * grid_width
    ):
        raise RuntimeError("M7.2.1 frame and cube geometry differ")
    duration_value: object = roster_row.get("duration_seconds")
    native_height: object = roster_row.get("frame_height")
    native_width: object = roster_row.get("frame_width")
    if (
        not isinstance(duration_value, (int, float))
        or isinstance(duration_value, bool)
        or float(duration_value) <= 0.0
        or type(native_height) is not int
        or cast(int, native_height) <= 0
        or type(native_width) is not int
        or cast(int, native_width) <= 0
    ):
        raise RuntimeError("roster duration or native geometry is malformed")
    source_height: int = cast(int, native_height)
    source_width: int = cast(int, native_width)
    qwen_view: SpatialView = "qwen_nearest32_half"
    qwen_geometry: dict[str, JsonValue] = cast(
        dict[str, JsonValue],
        qwen_half_geometry_payload(
            source_height,
            source_width,
            context.frame_height,
            context.frame_width,
            grid_height,
            grid_width,
        ),
    )
    qwen_json: str
    qwen_digest: str
    qwen_json, qwen_digest = _geometry_identity(qwen_geometry)
    qwen_row: PlanRow = PlanRow(
        part_id=0,
        source_group=f"{locator.kind}:{active_path}",
        example_id=spatial_example_id(context_id, qwen_view, qwen_digest),
        context_id=context_id,
        spatial_view=qwen_view,
        geometry_json=qwen_json,
        geometry_sha256=qwen_digest,
        fit_interpolation="pil_bicubic",
        question=question,
        media_locator_json=json.dumps(
            asdict(locator), sort_keys=True, separators=(",", ":")
        ),
        media_sha256=media_sha256,
        duration_seconds=float(duration_value),
        native_height=source_height,
        native_width=source_width,
        source_row_sha256=context.source_row_sha256,
        source_frame_count=context.source_frame_count,
        frame_indices=context.frame_indices,
        cube_count=cube_count,
        grid_height=grid_height,
        grid_width=grid_width,
        fit_height=context.frame_height,
        fit_width=context.frame_width,
    )

    native_view: SpatialView = "naflex_native_capped"
    native_geometry_raw: dict[str, object]
    recipe, native_geometry_raw = native_capped_geometry_payload(
        source_height,
        source_width,
    )
    native_geometry: dict[str, JsonValue] = cast(
        dict[str, JsonValue], native_geometry_raw
    )
    native_json: str
    native_digest: str
    native_json, native_digest = _geometry_identity(native_geometry)
    native_row: PlanRow = replace(
        qwen_row,
        example_id=spatial_example_id(context_id, native_view, native_digest),
        spatial_view=native_view,
        geometry_json=native_json,
        geometry_sha256=native_digest,
        fit_interpolation="pil_bilinear",
        grid_height=recipe.view.grid_height,
        grid_width=recipe.view.grid_width,
        fit_height=recipe.view.resize_height,
        fit_width=recipe.view.resize_width,
    )
    return qwen_row, native_row


def _assign_parts(rows: Sequence[PlanRow], worker_count: int) -> tuple[PlanRow, ...]:
    """Greedily balance complete archive groups across score parts.

    Args:
        rows (Sequence[PlanRow]): Unassigned selected rows.
        worker_count (int): Required number of nonempty parts.

    Returns:
        tuple[PlanRow, ...]: Stable part-major assigned rows.

    Raises:
        ValueError: There are fewer archive groups than workers.
    """
    groups: dict[str, list[PlanRow]] = {}
    for row in rows:
        groups.setdefault(row.source_group, []).append(row)
    if worker_count <= 0 or worker_count > len(groups):
        raise ValueError("worker count must not exceed selected source groups")
    weighted: list[tuple[int, str, list[PlanRow]]] = []
    for source_group, group_rows in groups.items():
        cost: int = sum(
            2 * row.cube_count * row.grid_height * row.grid_width for row in group_rows
        )
        weighted.append((cost, source_group, group_rows))
    weighted.sort(key=lambda item: (-item[0], item[1]))
    loads: list[int] = [0] * worker_count
    assigned: list[list[PlanRow]] = [[] for _index in range(worker_count)]
    for cost, _source_group_value, group_rows in weighted:
        part_id: int = min(range(worker_count), key=lambda item: (loads[item], item))
        loads[part_id] += cost
        assigned[part_id].extend(group_rows)
    result: list[PlanRow] = []
    for part_id, part_rows in enumerate(assigned):
        for row in sorted(
            part_rows, key=lambda item: (item.source_group, item.example_id)
        ):
            result.append(replace(row, part_id=part_id))
    return tuple(result)


def build_plan_source(
    *,
    roster_dir: Path,
    roster_manifest_sha256: str,
    completion_path: Path,
    completion_file_sha256: str,
    completion_sha256: str,
    m41_export_dir: Path | None = None,
    m41_contract_sha256: str | None = None,
    m41_weights_sha256: str | None = None,
    worker_count: int,
    max_contexts: int | None,
    m49_selection_path: Path | None = None,
    m49_training_plan_sha256: str | None = None,
    m49_stage: int | None = None,
) -> tuple[tuple[PlanRow, ...], dict[str, JsonValue]]:
    """Authenticate inputs and construct one archive-preserving plan.

    Args:
        roster_dir (Path): Published M6.3.2 roster bundle.
        roster_manifest_sha256 (str): Exact roster manifest digest.
        completion_path (Path): Bound M7.2.1 sampling completion.
        completion_file_sha256 (str): Exact completion-file digest.
        completion_sha256 (str): Exact semantic completion digest.
        m41_export_dir (Path | None): Best-AP M4.1 export for v1.
        m41_contract_sha256 (str | None): Exact v1 export contract digest.
        m41_weights_sha256 (str | None): Exact v1 model digest.
        worker_count (int): Fixed score-part count.
        max_contexts (int | None): Optional base-context smoke/pilot limit,
            applied before exact two-view expansion.
        m49_selection_path (Path | None): V2 M4.9 best-AP selection; half view only.
        m49_training_plan_sha256 (str | None): Producing M4.9 training plan digest.
        m49_stage (int | None): One-based selected M4.9 stage.

    Returns:
        tuple[tuple[PlanRow, ...], dict[str, JsonValue]]: Assigned rows and
        authenticated plan input identity.

    Raises:
        RuntimeError: Roster/completion/export identities differ.
        ValueError: Limit or worker count cannot form the requested plan.
    """
    teacher: dict[str, JsonValue]
    spatial_views: tuple[SpatialView, ...] = SPATIAL_VIEWS
    if m49_selection_path is not None:
        if m41_export_dir is not None or any(
            value is None for value in (m49_training_plan_sha256, m49_stage)
        ):
            raise ValueError("M4.9 requires selection, plan and stage, without M4.1")
        teacher = {
            "m49": load_m49_teacher(
                m49_selection_path,
                cast(str, m49_training_plan_sha256),
                cast(int, m49_stage),
            )
        }
        spatial_views = ("qwen_nearest32_half",)
    else:
        if m41_export_dir is None:
            raise ValueError("select an M4.1 export or M4.9 stage selection")
        if file_sha256(m41_export_dir / "contract.json") != m41_contract_sha256:
            raise RuntimeError("M4.1 export contract digest differs")
        if file_sha256(m41_export_dir / "model.safetensors") != m41_weights_sha256:
            raise RuntimeError("M4.1 export weights digest differs")
        teacher = {
            "m41": {
                "export_dir": str(m41_export_dir.resolve()),
                "contract_sha256": m41_contract_sha256,
                "weights_sha256": m41_weights_sha256,
            }
        }
    roster_manifest: dict[str, object]
    roster_table: pa.Table
    roster_manifest, roster_table = load_roster(
        roster_dir, expected_manifest_sha256=roster_manifest_sha256
    )
    m721_binding: Mapping[str, object] = _input_binding(roster_manifest, "m721")
    if (
        m721_binding.get("sha256") != completion_file_sha256
        or not isinstance(m721_binding.get("path"), str)
        or Path(cast(str, m721_binding["path"])).resolve() != completion_path.resolve()
    ):
        raise RuntimeError("roster binds a different M7.2.1 completion")
    raw_rows: list[dict[str, object]] = cast(
        list[dict[str, object]], roster_table.to_pylist()
    )
    selected_ids: set[str] = {cast(str, row["context_id"]) for row in raw_rows}
    contexts: dict[str, ContextRow] = _load_sampling_contexts(
        completion_path,
        completion_file_sha256=completion_file_sha256,
        completion_sha256=completion_sha256,
        selected_context_ids=selected_ids,
    )
    candidates: list[tuple[PlanRow, PlanRow]] = [
        _candidate_rows(row, contexts[cast(str, row["context_id"])]) for row in raw_rows
    ]
    candidates.sort(
        key=lambda pair: (
            -max(
                row.cube_count * row.grid_height * row.grid_width
                for row in pair
                if row.spatial_view in spatial_views
            ),
            pair[0].context_id,
        )
    )
    if max_contexts is not None:
        if max_contexts <= 0:
            raise ValueError("max_contexts must be positive")
        candidates = candidates[:max_contexts]
    expanded: tuple[PlanRow, ...] = tuple(
        row for pair in candidates for row in pair if row.spatial_view in spatial_views
    )
    assigned: tuple[PlanRow, ...] = _assign_parts(expanded, worker_count)
    inputs: dict[str, JsonValue] = {
        "roster": {
            "path": str((roster_dir / "manifest.json").resolve()),
            "manifest_sha256": roster_manifest_sha256,
        },
        "m721_sampling": {
            "path": str(completion_path.resolve()),
            "file_sha256": completion_file_sha256,
            "completion_sha256": completion_sha256,
            "reference_scores_read": False,
        },
        **teacher,
        "spatial_views": {
            "base_context_count": len(candidates),
            "example_count": len(expanded),
            "geometry_schema_version": GEOMETRY_SCHEMA_VERSION,
            "views": list(spatial_views),
        },
    }
    return assigned, inputs


__all__: list[str] = ["build_plan_source"]
