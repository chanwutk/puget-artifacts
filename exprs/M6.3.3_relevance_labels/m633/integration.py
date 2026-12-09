# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Join the M6.3.2 roster to authenticated M6.3.3.1 spatial scores."""

from __future__ import annotations

import hashlib
import math
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast, TYPE_CHECKING

import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from .artifact import canonical_json, JsonValue
from .clock import (
    FrameClock,
    PROJECTION_VERSION,
    PTS_PROJECTION_VERSION,
    timestamps_fit_duration,
)
from .labels import TargetPolicy
from .source import AuthenticatedInput, BuildInput

# Import experiment-owned artifact APIs without copying either wire schema.
REPO_ROOT: Path = Path(__file__).resolve().parents[3]
M632_ROOT: Path = REPO_ROOT / "exprs" / "M6.3.2_relevance_roster"
M6331_ROOT: Path = REPO_ROOT / "exprs" / "M6.3.3.1_spatial_label_cache"
M6332_ROOT: Path = REPO_ROOT / "exprs" / "M6.3.3.2_spatial_mask_selection"
for import_root in (REPO_ROOT, M632_ROOT, M6331_ROOT, M6332_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m632.artifact import load_roster  # noqa: E402
from m632.schema import (  # noqa: E402
    HISTORICAL_POLICY_VERSION as M632_HISTORICAL_POLICY_VERSION,
    MANIFEST_SCHEMA_VERSION as M632_MANIFEST_SCHEMA_VERSION,
    POLICY_VERSION as M632_POLICY_VERSION,
    ROSTER_SCHEMA_VERSION as M632_ROSTER_SCHEMA_VERSION,
    VALIDATION_POLICY_VERSION as M632_VALIDATION_POLICY_VERSION,
)
from m6331 import (  # noqa: E402
    iter_scores,
    load_completion,
    PlanRow,
    spatial_example_id,
    SPATIAL_VIEWS as M6331_SPATIAL_VIEWS,
    SpatialCompletion,
    SpatialScoreRecord,
)
from m6331.geometry import native_capped_geometry_payload  # noqa: E402

if TYPE_CHECKING:
    from m6332 import SelectionCompletion

# Changing any interpretation below invalidates completed-output reuse.
SOURCE_ADAPTER_SCHEMA_VERSION: str = "m633-source-adapter-v9"
AS_IS_VIEWS: tuple[str, str] = ("temporal_as_is", "all_as_is")
SMALL_VIEWS: tuple[str, str] = ("temporal_s", "all_s")
SPATIAL_VIEWS: tuple[str, ...] = tuple(M6331_SPATIAL_VIEWS)
VIEW_NAMES: tuple[str, ...] = (
    "temporal_s",
    "temporal_l",
    "all_s",
    "all_l",
    "temporal_as_is",
    "all_as_is",
)


def source_schema_identity(*, selection: bool = False) -> dict[str, JsonValue]:
    """Return the exact upstream contracts interpreted by this adapter.

    Args:
        selection (bool): Whether M6.3.3.2 selected-mask semantics are active.

    Returns:
        dict[str, JsonValue]: Stable source-contract identity.
    """
    return {
        "adapter_schema_version": (
            "m633-source-adapter-v10" if selection else SOURCE_ADAPTER_SCHEMA_VERSION
        ),
        "m632": {
            "manifest_schema_version": M632_MANIFEST_SCHEMA_VERSION,
            "roster_schema_version": M632_ROSTER_SCHEMA_VERSION,
            "policy_versions": [
                M632_POLICY_VERSION,
                M632_VALIDATION_POLICY_VERSION,
            ]
            + ([M632_HISTORICAL_POLICY_VERSION] if selection else []),
        },
        # M6.3.3.1 authenticates its own plan, parts, tensors, and schemas before
        # yielding a record. M6.3.3 deliberately depends only on that public API.
        "m6331_api": "authenticated-dual-geometry-score-iterator-v2",
        **(
            {"m6332_api": "qwen-selected-half-mask-native-area-v1"} if selection else {}
        ),
    }


def _input_binding(
    manifest: Mapping[str, object], logical_name: str
) -> Mapping[str, object]:
    """Return one exact source binding from the roster manifest.

    Args:
        manifest (Mapping[str, object]): Authenticated M6.3.2 manifest.
        logical_name (str): Required input role.

    Returns:
        Mapping[str, object]: Unique matching input binding.

    Raises:
        RuntimeError: The binding is absent, repeated, or malformed.
    """
    raw_inputs: object = manifest.get("inputs")
    if not isinstance(raw_inputs, list):
        raise RuntimeError("M6.3.2 input bindings are malformed")
    matches: list[Mapping[str, object]] = [
        cast(Mapping[str, object], item)
        for item in raw_inputs
        if isinstance(item, dict) and item.get("logical_name") == logical_name
    ]
    if len(matches) != 1:
        raise RuntimeError(f"M6.3.2 must bind exactly one {logical_name} input")
    return matches[0]


def _snapshot_identity(manifest: Mapping[str, object]) -> tuple[str, bool]:
    """Recover the bound M6.2 snapshot digest and completeness bit.

    Args:
        manifest (Mapping[str, object]): Authenticated M6.3.2 manifest.

    Returns:
        tuple[str, bool]: M6.2 manifest digest and completeness state.

    Raises:
        RuntimeError: Either identity field is malformed.
    """
    m62: Mapping[str, object] = _input_binding(manifest, "m62")
    digest: object = m62.get("sha256")
    complete: object = manifest.get("m62_snapshot_complete")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        or type(complete) is not bool
    ):
        raise RuntimeError("M6.3.2 M6.2 snapshot identity is malformed")
    return digest, cast(bool, complete)


def _active_views(manifest: Mapping[str, object]) -> tuple[str, str]:
    """Map one authenticated roster policy to its two label views.

    Args:
        manifest (Mapping[str, object]): M6.3.2 roster manifest.

    Returns:
        tuple[str, str]: Temporal then all-category view.

    Raises:
        RuntimeError: Roster policy is unsupported.
    """
    policy: object = manifest.get("policy_version")
    if policy in {M632_POLICY_VERSION, M632_HISTORICAL_POLICY_VERSION}:
        return AS_IS_VIEWS
    if policy == M632_VALIDATION_POLICY_VERSION:
        return SMALL_VIEWS
    raise RuntimeError("M6.3.2 roster policy is unsupported")


def _views(row: Mapping[str, object]) -> list[str]:
    """Return one row's small or as-is memberships.

    Args:
        row (Mapping[str, object]): Authenticated roster row.

    Returns:
        list[str]: Active view names in canonical order.

    Raises:
        RuntimeError: View flags are malformed, mixed, or empty.
    """
    flags: dict[str, object] = {name: row.get(name) for name in VIEW_NAMES}
    if any(type(value) is not bool for value in flags.values()):
        raise RuntimeError("roster view flags are malformed")
    views: list[str] = [name for name in VIEW_NAMES if cast(bool, flags[name])]
    if (
        not views
        or any(cast(bool, flags[name]) for name in ("temporal_l", "all_l"))
        or not (
            set(views) <= set(AS_IS_VIEWS)
            and "all_as_is" in views
            or set(views) <= set(SMALL_VIEWS)
            and "all_s" in views
        )
    ):
        raise RuntimeError("roster context has mixed or unsupported views")
    return views


def _ranges(row: Mapping[str, object]) -> list[JsonValue]:
    """Encode the roster's optional canonical ranges for the label builder.

    Args:
        row (Mapping[str, object]): Authenticated roster row.

    Returns:
        list[JsonValue]: Canonical range dictionaries.

    Raises:
        RuntimeError: A present range inventory is malformed.
    """
    raw_ranges: object = row.get("canonical_ranges")
    if raw_ranges is None:
        return []
    if not isinstance(raw_ranges, list):
        raise RuntimeError("roster temporal ranges are malformed")
    result: list[JsonValue] = []
    for raw_range in raw_ranges:
        if not isinstance(raw_range, dict):
            raise RuntimeError("roster temporal range is malformed")
        result.append(
            {
                "start_seconds": float(cast(float, raw_range["start_seconds"])),
                "end_seconds": float(cast(float, raw_range["end_seconds"])),
                "range_id": cast(str, raw_range["range_id"]),
            }
        )
    return result


def _temporal_provenance(
    row: Mapping[str, object], *, m62_manifest_sha256: str
) -> dict[str, JsonValue]:
    """Project one roster row's explicit temporal-label policy and provenance.

    Muse routing applies to every row, whereas M6.2 evidence exists only for
    range-projected rows. Optional M6.2 fields therefore live in a nested
    object instead of acquiring placeholder values on non-localized samples.

    Args:
        row (Mapping[str, object]): Authenticated M6.3.2 roster row.
        m62_manifest_sha256 (str): Bound M6.2 snapshot manifest digest.

    Returns:
        dict[str, JsonValue]: Policy, route, ranges, and optional M6.2 evidence.

    Raises:
        RuntimeError: Policy, routing fields, ranges, or M6.2 evidence differ.
    """
    raw_policy: object = row.get("temporal_target_policy")
    muse_category: object = row.get("muse_category")
    muse_subtype: object = row.get("muse_subtype")
    if raw_policy not in {"range_projected", "all_cubes"}:
        raise RuntimeError("roster temporal target policy is malformed")
    if not isinstance(muse_category, str) or not isinstance(muse_subtype, str):
        raise RuntimeError("roster Muse route is malformed")
    target_policy: TargetPolicy = cast(TargetPolicy, raw_policy)
    ranges: list[JsonValue] = _ranges(row)
    if (target_policy == "range_projected") != bool(ranges):
        raise RuntimeError("roster temporal policy and ranges differ")

    optional_m62: dict[str, JsonValue] = {}
    for source_name, output_name in (
        ("m62_label_tier", "label_tier"),
        ("m62_proposal_id", "proposal_id"),
    ):
        value: object = row.get(source_name)
        if value is not None:
            if not isinstance(value, str):
                raise RuntimeError(f"roster {source_name} is malformed")
            optional_m62[output_name] = value
    if (
        target_policy == "range_projected"
        and not {
            "label_tier",
            "proposal_id",
        }
        <= optional_m62.keys()
    ):
        raise RuntimeError("range-projected row lacks M6.2 label provenance")

    result: dict[str, JsonValue] = {
        "target_policy": target_policy,
        "m62_snapshot_manifest_sha256": m62_manifest_sha256,
        "muse_category": muse_category,
        "muse_subtype": muse_subtype,
        "ranges": ranges,
    }
    if optional_m62:
        result["m62"] = optional_m62
    return result


def _clock(record: SpatialScoreRecord) -> FrameClock:
    """Construct and verify the frame clock carried by a spatial-score record.

    Args:
        record (SpatialScoreRecord): Authenticated M6.3.3.1 score record.

    Returns:
        FrameClock: Clock used for temporal projection.

    Raises:
        RuntimeError: Frame indices, timestamps, or duration are inconsistent.
    """
    frame_indices: tuple[int, ...] = record.frame_indices
    cube_count: int = record.grid_shape[0]
    if (
        len(frame_indices) != 2 * cube_count
        or len(record.timestamps_seconds) != len(frame_indices)
        or any(left >= right for left, right in zip(frame_indices, frame_indices[1:]))
        or frame_indices[0] < 0
        or frame_indices[-1] >= record.source_frame_count
    ):
        raise RuntimeError("spatial-score frame clock geometry differs")
    timestamps: tuple[float, ...] = record.timestamps_seconds
    if (
        not math.isfinite(record.source_fps)
        or record.source_fps <= 0.0
        or any(not math.isfinite(time) or time < 0.0 for time in timestamps)
        or any(left > right for left, right in zip(timestamps, timestamps[1:]))
        or not timestamps_fit_duration(
            timestamps, record.duration_seconds, record.source_fps
        )
    ):
        raise RuntimeError("spatial-score timestamps differ from their frame clock")
    projection_version: str = PROJECTION_VERSION
    if record.decoder_identity == "decord-vp9-packet-index-pts-v1":
        projection_version = PTS_PROJECTION_VERSION
    elif timestamps != tuple(index / record.source_fps for index in frame_indices):
        raise RuntimeError("spatial-score timestamps differ from their frame clock")
    return FrameClock(
        media_sha256=record.media_sha256,
        decoder_identity=record.decoder_identity,
        library_identity=record.library_identity,
        source_frame_count=record.source_frame_count,
        source_fps=record.source_fps,
        sampled_source_frame_indices=frame_indices,
        timestamps_seconds=record.timestamps_seconds,
        projection_version=projection_version,
    )


def _native_rows(plan_rows: tuple[PlanRow, ...]) -> dict[str, PlanRow]:
    """Reuse native rows or derive their metadata from half-view source dimensions.

    Half-only teacher caches have no native logits. Native labels need only the
    existing geometry recipe and example identity before transferring the mask.

    Args:
        plan_rows (tuple[PlanRow, ...]): Authenticated teacher plan rows.

    Returns:
        dict[str, PlanRow]: Native geometry metadata keyed by context identity.
    """
    native: dict[str, PlanRow] = {
        row.context_id: row
        for row in plan_rows
        if row.spatial_view == "naflex_native_capped"
    }
    for row in plan_rows:
        if row.context_id in native:
            continue
        recipe, payload = native_capped_geometry_payload(
            row.native_height, row.native_width
        )
        geometry_json: str = canonical_json(cast(JsonValue, payload))
        geometry_sha256: str = hashlib.sha256(geometry_json.encode()).hexdigest()
        native[row.context_id] = replace(
            row,
            example_id=spatial_example_id(
                row.context_id, "naflex_native_capped", geometry_sha256
            ),
            spatial_view="naflex_native_capped",
            geometry_json=geometry_json,
            geometry_sha256=geometry_sha256,
            fit_interpolation="pil_bilinear",
            grid_height=recipe.view.grid_height,
            grid_width=recipe.view.grid_width,
            fit_height=recipe.view.resize_height,
            fit_width=recipe.view.resize_width,
        )
    return native


def _join_record(
    row: Mapping[str, object],
    record: SpatialScoreRecord,
    completion: SpatialCompletion,
    *,
    m62_manifest_sha256: str,
) -> dict[str, object]:
    """Exact-join one roster context to its spatial score.

    Args:
        row (Mapping[str, object]): Authenticated M6.3.2 roster row.
        record (SpatialScoreRecord): Authenticated M6.3.3.1 score record.
        completion (SpatialCompletion): Owning authenticated completion.
        m62_manifest_sha256 (str): Exact temporal-label snapshot identity.

    Returns:
        dict[str, object]: One streaming input to label construction.

    Raises:
        RuntimeError: Context, question, media, duration, or geometry differs.
    """
    example_id: str = record.example_id
    context_id: str = cast(str, row["context_id"])
    question: str = cast(str, row["question"])
    media_sha256: str = cast(str, row["media_sha256"])
    duration_seconds: float = float(cast(float, row["duration_seconds"]))
    native_size: tuple[int, int] = (
        cast(int, row["frame_height"]),
        cast(int, row["frame_width"]),
    )
    question_sha256: str = hashlib.sha256(question.encode("utf-8")).hexdigest()
    if (
        record.context_id != context_id
        or record.spatial_view not in SPATIAL_VIEWS
        or record.question_sha256 != question_sha256
        or record.media_sha256 != media_sha256
        or record.duration_seconds != duration_seconds
        or record.native_frame_size != native_size
    ):
        raise RuntimeError(f"roster and spatial-score identity differ for {context_id}")
    cube_count: int
    grid_height: int
    grid_width: int
    cube_count, grid_height, grid_width = record.grid_shape
    score_stride: int = 32 if record.spatial_view == "qwen_nearest32_half" else 16
    if (
        tuple(record.logits.shape) != record.grid_shape
        or record.fitted_frame_size
        != (score_stride * grid_height, score_stride * grid_width)
        or not bool(record.logits.isfinite().all().item())
    ):
        raise RuntimeError(f"spatial-score geometry differs for {context_id}")
    clock: FrameClock = _clock(record)
    temporal_provenance: dict[str, JsonValue] = _temporal_provenance(
        row, m62_manifest_sha256=m62_manifest_sha256
    )
    spatial_provenance: dict[str, JsonValue] = {
        "completion_sha256": completion.completion_sha256,
        "plan_manifest_sha256": completion.plan.manifest_sha256,
        "part_id": record.part_id,
        "part_manifest_sha256": record.part_manifest_sha256,
        "score_sha256": record.score_sha256,
        "spatial_view": record.spatial_view,
        "geometry_json": record.geometry_json,
        "geometry_sha256": record.geometry_sha256,
        "shape": [cube_count, grid_height, grid_width],
        "m41_contract_sha256": record.m41_contract_sha256,
        "m41_weights_sha256": record.m41_weights_sha256,
        "pooling": "adjacent_pair_raw_logit_mean",
        "policy": "logit > 0",
    }
    clock_provenance: dict[str, JsonValue] = {
        "media_sha256": clock.media_sha256,
        "decoder_identity": clock.decoder_identity,
        "library_identity": clock.library_identity,
        "source_frame_count": clock.source_frame_count,
        "source_fps": clock.source_fps,
        "duration_seconds": duration_seconds,
        "sampled_source_frame_indices": list(clock.sampled_source_frame_indices),
        "timestamps_seconds": list(clock.timestamps_seconds),
        "native_frame_size": list(record.native_frame_size),
        "fitted_frame_size": list(record.fitted_frame_size),
        "projection_version": clock.projection_version,
    }
    logits: NDArray[np.float32] = record.logits.numpy()  # (L, gh, gw)
    return {
        "example_id": example_id,
        "context_id": context_id,
        "spatial_view": record.spatial_view,
        "views": cast(list[JsonValue], _views(row)),
        "logits": logits,
        "temporal_provenance": temporal_provenance,
        "spatial_provenance": spatial_provenance,
        "clock_provenance": clock_provenance,
    }


@dataclass(frozen=True)
class _SourceContexts:
    """Lazy row materialization from already-authenticated source metadata.

    Kept separate from source authentication so a prepared worker capsule can
    carry only its own context metadata. No score tensors or native masks are
    stored here.

    Attributes:
        completion (SpatialCompletion): Authenticated lazy score handles.
        selection (SelectionCompletion | None): Authenticated selected masks.
        roster_by_id (dict[str, dict[str, object]]): Exact roster subset.
        m62_manifest_sha256 (str): Temporal-label snapshot identity.
        excluded_context_ids (tuple[str, ...]): Global no-success inventory.
        progress_callback (Callable[[int, int], None] | None): Batched row progress.
    """

    completion: SpatialCompletion
    selection: SelectionCompletion | None
    roster_by_id: dict[str, dict[str, object]]
    m62_manifest_sha256: str
    excluded_context_ids: tuple[str, ...]
    progress_callback: Callable[[int, int], None] | None = None

    def __iter__(self) -> Iterator[dict[str, object]]:
        """Yield exact joins in immutable spatial-plan order.

        Yields:
            dict[str, object]: One label-construction context.
        """
        completion: SpatialCompletion = self.completion
        selection: SelectionCompletion | None = self.selection
        roster_by_id: dict[str, dict[str, object]] = self.roster_by_id
        plan_rows: tuple[PlanRow, ...] = completion.plan.rows
        expected_example_ids: set[str] = {row.example_id for row in plan_rows}
        excluded_ids: set[str] = set(self.excluded_context_ids)
        total: int = 2 * (len(roster_by_id) - len(excluded_ids & set(roster_by_id)))
        m62_manifest_sha256: str = self.m62_manifest_sha256
        progress_callback: Callable[[int, int], None] | None = self.progress_callback
        completed: int = 0
        if selection is not None:
            from m6332 import decode_mask

            native_by_context: dict[str, PlanRow] = _native_rows(plan_rows)
            selected_ids: set[str] = {
                row.example_id
                for row in selection.plan.rows
                if row.context_id not in excluded_ids
            }
            observed: set[str] = set()
            for record in iter_scores(completion, selected_ids):
                result: dict[str, object] = selection.results[record.context_id]
                mask: torch.Tensor = decode_mask(result)  # (L, gh_half, gw_half)
                if (
                    record.spatial_view != "qwen_nearest32_half"
                    or result["outcome"] != "success"
                    or result["example_id"] != record.example_id
                    or result["score_sha256"] != record.score_sha256
                    or tuple(mask.shape) != record.grid_shape
                    or record.example_id in observed
                ):
                    raise RuntimeError("selected mask and half-view score differ")
                observed.add(record.example_id)
                half: dict[str, object] = _join_record(
                    roster_by_id[record.context_id],
                    record,
                    completion,
                    m62_manifest_sha256=m62_manifest_sha256,
                )
                half.pop("logits")
                half["spatial_mask"] = mask.numpy()
                spatial: dict[str, JsonValue] = cast(
                    dict[str, JsonValue], half["spatial_provenance"]
                )
                spatial.update(
                    {
                        "policy": "first_correct_global_topk",
                        "selection_completion_sha256": selection.completion_sha256,
                        "selection_plan_manifest_sha256": selection.plan.manifest_sha256,
                        "selected_fraction": cast(float, result["selected_fraction"]),
                        "source_example_id": record.example_id,
                        "source_spatial_view": record.spatial_view,
                        "mask_transfer": "identity",
                    }
                )
                yield half
                completed += 1
                if progress_callback is not None and (
                    completed % 128 == 0 or completed == total
                ):
                    progress_callback(completed, total)
                native_row: PlanRow = native_by_context[record.context_id]
                native_mask: torch.Tensor = (
                    F.interpolate(
                        mask[:, None].float(),
                        size=(native_row.grid_height, native_row.grid_width),
                        mode="area",
                    )[:, 0]
                    > 0
                )  # (L, gh_native, gw_native)
                native: dict[str, object] = dict(half)
                native.update(
                    {
                        "example_id": native_row.example_id,
                        "spatial_view": native_row.spatial_view,
                        "spatial_mask": native_mask.numpy(),
                        "spatial_provenance": {
                            **spatial,
                            "spatial_view": native_row.spatial_view,
                            "geometry_json": native_row.geometry_json,
                            "geometry_sha256": native_row.geometry_sha256,
                            "shape": [
                                native_row.cube_count,
                                native_row.grid_height,
                                native_row.grid_width,
                            ],
                            "mask_transfer": "area_overlap_positive",
                        },
                        "clock_provenance": {
                            **cast(dict[str, JsonValue], half["clock_provenance"]),
                            "fitted_frame_size": [
                                native_row.fit_height,
                                native_row.fit_width,
                            ],
                        },
                    }
                )
                yield native
                completed += 1
                if progress_callback is not None and (
                    completed % 128 == 0 or completed == total
                ):
                    progress_callback(completed, total)
            if observed != selected_ids:
                raise RuntimeError("selected half-view score coverage differs")
            return
        observed_examples: set[str] = set()
        clocks: dict[
            str,
            tuple[
                tuple[int, ...],
                tuple[float, ...],
                int,
                float,
                float,
                str,
                str,
            ],
        ] = {}
        for record in iter_scores(completion, expected_example_ids):
            if record.example_id in observed_examples:
                raise RuntimeError("spatial cache repeats an example")
            observed_examples.add(record.example_id)
            signature: tuple[
                tuple[int, ...],
                tuple[float, ...],
                int,
                float,
                float,
                str,
                str,
            ] = (
                record.frame_indices,
                record.timestamps_seconds,
                record.source_frame_count,
                record.source_fps,
                record.duration_seconds,
                record.decoder_identity,
                record.library_identity,
            )
            previous: (
                tuple[
                    tuple[int, ...],
                    tuple[float, ...],
                    int,
                    float,
                    float,
                    str,
                    str,
                ]
                | None
            ) = clocks.setdefault(record.context_id, signature)
            if previous != signature:
                raise RuntimeError("spatial views use different temporal clocks")
            completed += 1
            yield _join_record(
                roster_by_id[record.context_id],
                record,
                completion,
                m62_manifest_sha256=m62_manifest_sha256,
            )
            if progress_callback is not None and (
                completed % 128 == 0 or completed == total
            ):
                progress_callback(completed, total)
        if observed_examples != expected_example_ids:
            raise RuntimeError("spatial cache example coverage differs")


def load_build_input_from_artifacts(
    *,
    roster_dir: Path,
    roster_manifest_sha256: str,
    spatial_completion_path: Path,
    spatial_completion_file_sha256: str,
    spatial_completion_sha256: str,
    selection_completion_path: Path | None = None,
    selection_completion_file_sha256: str | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[BuildInput, Path]:
    """Authenticate both inputs and return a single-pass exact join.

    Args:
        roster_dir (Path): Published M6.3.2 roster bundle.
        roster_manifest_sha256 (str): Trusted roster-manifest digest.
        spatial_completion_path (Path): M6.3.3.1 completion file.
        spatial_completion_file_sha256 (str): Trusted completion-file digest.
        spatial_completion_sha256 (str): Trusted semantic completion digest.
        selection_completion_path (Path | None): Optional M6.3.3.2 completion.
        selection_completion_file_sha256 (str | None): Exact selection-file digest.
        progress_callback (Callable[[int, int], None] | None): Optional row progress.

    Returns:
        tuple[BuildInput, Path]: Joined stream and roster manifest path.

    Raises:
        RuntimeError: Upstream identity, coverage, or exact join differs.
    """
    manifest: dict[str, object]
    table: pa.Table
    manifest, table = load_roster(
        roster_dir, expected_manifest_sha256=roster_manifest_sha256
    )
    if (selection_completion_path is None) != (
        selection_completion_file_sha256 is None
    ):
        raise RuntimeError(
            "selection completion and its digest must be supplied together"
        )
    selection: SelectionCompletion | None = None
    completion: SpatialCompletion
    if selection_completion_path is None:
        completion = load_completion(
            spatial_completion_path,
            expected_file_sha256=spatial_completion_file_sha256,
            expected_completion_sha256=spatial_completion_sha256,
        )
    else:
        from m6332 import load_selection

        selected_completion: SelectionCompletion = load_selection(
            selection_completion_path,
            expected_file_sha256=cast(str, selection_completion_file_sha256),
        )
        selection = selected_completion
        completion = selected_completion.plan.scores
        if (
            completion.path != spatial_completion_path.resolve()
            or completion.file_sha256 != spatial_completion_file_sha256
            or completion.completion_sha256 != spatial_completion_sha256
        ):
            raise RuntimeError("selected masks belong to a different spatial cache")
    if completion.roster_manifest_sha256 != roster_manifest_sha256:
        raise RuntimeError("spatial cache belongs to a different M6.3.2 roster")
    if completion.plan.manifest.get("scoring") != {
        "dtype": "float32",
        "spatial_pooling": "none",
        "temporal_pooling": "adjacent_pair_raw_logit_mean",
    }:
        raise RuntimeError("spatial cache uses a different scoring contract")
    rows: list[dict[str, object]] = cast(list[dict[str, object]], table.to_pylist())
    active_views: tuple[str, str] = _active_views(manifest)
    active_view_set: set[str] = set(active_views)
    for row in rows:
        row_views: set[str] = set(_views(row))
        if not row_views <= active_view_set or active_views[1] not in row_views:
            raise RuntimeError("roster rows differ from their view policy")
    roster_by_id: dict[str, dict[str, object]] = {
        cast(str, row["context_id"]): row for row in rows
    }
    if not rows or len(roster_by_id) != len(rows):
        raise RuntimeError("M6.3.2 roster is empty or repeats a context")
    m62_manifest_sha256: str
    m62_snapshot_complete: bool
    m62_manifest_sha256, m62_snapshot_complete = _snapshot_identity(manifest)
    plan_rows: tuple[PlanRow, ...] = completion.plan.rows
    expected_example_ids: set[str] = set()
    plan_views: dict[str, set[str]] = {context_id: set() for context_id in roster_by_id}
    for plan_row in plan_rows:
        example_id: str = plan_row.example_id
        context_id: str = plan_row.context_id
        spatial_view: str = plan_row.spatial_view
        if (
            context_id not in roster_by_id
            or spatial_view not in SPATIAL_VIEWS
            or example_id in expected_example_ids
        ):
            raise RuntimeError("spatial cache dual-geometry inventory differs")
        expected_example_ids.add(example_id)
        plan_views[context_id].add(spatial_view)
    required_views: set[str] = set(SPATIAL_VIEWS)
    if selection is not None and all(
        views == {"qwen_nearest32_half"} for views in plan_views.values()
    ):
        required_views = {"qwen_nearest32_half"}
    if len(expected_example_ids) != len(required_views) * len(rows) or any(
        views != required_views for views in plan_views.values()
    ):
        raise RuntimeError(
            "spatial cache must contain both geometries per context, "
            "or half-only selected-mask inputs"
        )
    exclusions: tuple[str, ...] = ()
    if selection is not None:
        half_ids: set[str] = {
            row.example_id
            for row in plan_rows
            if row.spatial_view == "qwen_nearest32_half"
        }
        if (
            {row.example_id for row in selection.plan.rows} != half_ids
            or set(selection.results) != set(roster_by_id)
            or selection.plan.roster_rows != roster_by_id
        ):
            raise RuntimeError("selection must cover the complete bound roster")
        exclusions = tuple(
            row.context_id
            for row in selection.plan.rows
            if selection.results[row.context_id]["outcome"] == "no_success"
        )
    roster_manifest_path: Path = (roster_dir / "manifest.json").resolve()
    upstream: dict[str, AuthenticatedInput] = {
        "m632_roster": AuthenticatedInput(roster_manifest_path, roster_manifest_sha256),
        "m6331_completion": AuthenticatedInput(completion.path, completion.file_sha256),
    }
    if selection is not None:
        upstream["m6332_completion"] = AuthenticatedInput(
            selection.path, selection.file_sha256
        )
    return (
        BuildInput(
            upstream=upstream,
            spatial_completion_sha256=completion.completion_sha256,
            m62_snapshot_manifest_sha256=m62_manifest_sha256,
            m62_snapshot_complete=m62_snapshot_complete,
            active_views=active_views,
            base_context_count=len(rows),
            contexts=_SourceContexts(
                completion,
                selection,
                roster_by_id,
                m62_manifest_sha256,
                exclusions,
                progress_callback,
            ),
            selection_completion_sha256=(
                selection.completion_sha256 if selection is not None else None
            ),
            excluded_context_ids=exclusions,
        ),
        roster_manifest_path,
    )
