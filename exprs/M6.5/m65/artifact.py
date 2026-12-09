# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Source-bound mask plans, atomic per-sample results, and a thin completion index."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import cast, Protocol

import torch
from m633.clock import FrameClock, frames_to_cubes, outward_frame_mask, TemporalRange
from m6331.artifact import PlanRow, tensor_sha256
from m6332.artifact import (
    _answer_evidence,
    _assign,
    _validate_answer_evidence,
    load_plan as load_selection_plan,
    SelectionPlan,
)
from m634.features import FrozenFeatureStore
from m634.hash_utils import file_sha256
from m634.labels import LabelView, load_label_view, TrainingLabel
from m634.plan import load_run_plan_payload
from m634.publication import publish_create_only_json
from m721.inference.state import QwenObservation
from safetensors.torch import save_file

from .selection import Candidate, make_candidates, SCORE_WEIGHTED_POLICY, SweepResult

# M6.3 artifacts remain read-only inputs; M6.5 publishes separate wire contracts.
PLAN_SCHEMA: str = "m65-mask-plan-v1"
RESULT_SCHEMA: str = "m65-mask-result-v1"
COMPLETION_SCHEMA: str = "m65-mask-completion-v1"


class MaskPlan(Protocol):
    """Physical inputs shared by cached and freshly decoded mask generation.

    Attributes:
        root (Path): Separate output directory.
        manifest_sha256 (str): Authenticated plan bytes.
        payload (dict[str, object]): Source and teacher bindings.
        rows (tuple[PlanRow, ...]): Planned physical examples.
    """

    @property
    def root(self) -> Path:
        """Return the output root.

        Returns:
            Path: Separate mask output directory.
        """
        ...

    @property
    def manifest_sha256(self) -> str:
        """Return the authenticated plan digest.

        Returns:
            str: Plan-file SHA-256.
        """
        ...

    @property
    def payload(self) -> dict[str, object]:
        """Return source and teacher bindings.

        Returns:
            dict[str, object]: Authenticated execution metadata.
        """
        ...

    @property
    def rows(self) -> tuple[PlanRow, ...]:
        """Return physical work assignments.

        Returns:
            tuple[PlanRow, ...]: Exact examples to generate.
        """
        ...

    @property
    def roster_rows(self) -> Mapping[str, Mapping[str, object]]:
        """Return exact questions, choices, and gold answers.

        Returns:
            Mapping[str, Mapping[str, object]]: Context-indexed question metadata.
        """
        ...


@dataclass(frozen=True)
class TemporalOverrideLabel(TrainingLabel):
    """Expose V2 frame targets as well as the existing cube-level interface.

    Attributes:
        frame_temporal (torch.Tensor): Outward-projected frame target ``(F,)``.
    """

    frame_temporal: torch.Tensor


@dataclass(frozen=True)
class TemporalOverrideLabelView(LabelView):
    """Replace V1 time targets without changing physical feature identities.

    Attributes:
        temporal_ranges (dict[str, tuple[TemporalRange, ...]]): Accepted V2 ranges.
    """

    temporal_ranges: dict[str, tuple[TemporalRange, ...]]

    def __getitem__(self, index: int) -> TemporalOverrideLabel:
        """Project V2 ranges on the original sampled clock, never union with V1.

        Args:
            index (int): Selected V2 view position.
        Returns:
            TemporalOverrideLabel: Original spatial targets with new time/joint targets.
        """
        original: TrainingLabel = super().__getitem__(index)
        # Only timestamps are consumed by outward_frame_mask; retaining the
        # authenticated clock fields documents which physical frames they describe.
        provenance: dict[str, object] = cast(
            dict[str, object],
            self.bundle.rows[self.source_indices[index]]["clock_provenance"],
        )
        clock: FrameClock = FrameClock(
            cast(str, provenance.get("media_sha256", "")),
            cast(str, provenance.get("decoder_identity", "")),
            cast(str, provenance.get("library_identity", "")),
            cast(int, provenance["source_frame_count"]),
            float(cast(float, provenance["source_fps"])),
            tuple(cast(list[int], provenance.get("sampled_source_frame_indices", []))),
            # Project before the model's FP32 cast: nearby boundaries must use
            # the same exact decoder clock as original M6.3 label generation.
            tuple(cast(list[float], provenance["timestamps_seconds"])),
        )
        frames: tuple[bool, ...] = outward_frame_mask(
            clock, self.temporal_ranges[original.example_id]
        )
        temporal: torch.Tensor = torch.tensor(frames_to_cubes(frames))  # (C,)
        return TemporalOverrideLabel(
            original.example_id,
            original.context_id,
            original.spatial_view,
            temporal,
            original.spatial,
            original.spatial & temporal[:, None],
            original.valid_patches,
            original.frame_timestamps,
            original.video_duration,
            torch.tensor(frames),  # (F,)
        )


def temporal_override_view(
    labels: LabelView, overrides: Mapping[str, object], selected: tuple[str, ...]
) -> TemporalOverrideLabelView:
    """Bind accepted V2 ranges to exactly the selected original geometries.

    Args:
        labels (LabelView): Original authenticated physical label view.
        overrides (Mapping[str, object]): Example IDs to half-open interval pairs.
        selected (tuple[str, ...]): Exact V2 population.
    Returns:
        TemporalOverrideLabelView: Restricted lazy view retaining cache provenance.
    Raises:
        RuntimeError: Coverage, range bounds, or original geometry differs.
    """
    if set(overrides) != set(selected):
        raise RuntimeError("V2 temporal overrides must cover exactly the population")
    indices: tuple[int, ...] = tuple(
        index for index, key in enumerate(labels.example_ids) if key in overrides
    )
    ranges: dict[str, tuple[TemporalRange, ...]] = {}
    for index in indices:
        key: str = labels.example_ids[index]
        provenance: dict[str, object] = cast(
            dict[str, object],
            labels.bundle.rows[labels.source_indices[index]]["clock_provenance"],
        )
        duration: float = float(cast(float, provenance["duration_seconds"]))
        intervals: object = overrides[key]
        if not isinstance(intervals, list) or not intervals:
            raise RuntimeError("V2 temporal ranges must be nonempty")
        parsed: list[TemporalRange] = []
        for pair in intervals:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(
                    type(value) not in (int, float) or not math.isfinite(value)
                    for value in pair
                )
                or not 0 <= pair[0] < pair[1] <= duration
            ):
                raise RuntimeError("V2 temporal range lies outside the video")
            parsed.append(
                TemporalRange(float(pair[0]), float(pair[1]), str(len(parsed)))
            )
        ranges[key] = tuple(parsed)
    return TemporalOverrideLabelView(
        labels.bundle,
        tuple(labels.source_indices[index] for index in indices),
        tuple(labels.example_ids[index] for index in indices),
        labels.view,
        labels.masses,
        labels.manifest_sha256,
        labels.roster_manifest_sha256,
        ranges,
    )


def read_bound_json(path: Path, expected_sha256: str) -> dict[str, object]:
    """Read a regular JSON object only after its exact bytes authenticate.

    Args:
        path (Path): Absolute non-symlink metadata file.
        expected_sha256 (str): Externally pinned file digest.

    Returns:
        dict[str, object]: Authenticated JSON object.

    Raises:
        RuntimeError: Path, digest, or JSON object differs.
    """
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise RuntimeError(f"missing or unsafe metadata: {path}")
    if file_sha256(path) != expected_sha256:
        raise RuntimeError(f"metadata digest differs: {path}")
    value: object = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise RuntimeError(f"metadata must be a JSON object: {path}")
    return cast(dict[str, object], value)


def binding(payload: Mapping[str, object], name: str) -> dict[str, object]:
    """Return one explicit path/digest binding from a plan.

    Args:
        payload (Mapping[str, object]): Authenticated plan metadata.
        name (str): Required binding field.

    Returns:
        dict[str, object]: Validated absolute-path binding.

    Raises:
        RuntimeError: Binding or absolute path is missing.
    """
    value: object = payload.get(name)
    if not isinstance(value, dict) or not isinstance(value.get("path"), str):
        raise RuntimeError(f"plan lacks {name} path binding")
    if not Path(value["path"]).is_absolute():
        raise RuntimeError(f"plan {name} path must be absolute")
    return cast(dict[str, object], value)


@dataclass(frozen=True)
class SweepPlan:
    """One immutable half-resolution population and its independent assignments.

    Attributes:
        root (Path): M6.5 output directory, never an M6.3 input directory.
        manifest_sha256 (str): Exact mask-plan digest.
        payload (dict[str, object]): Checkpoint, input, and source bindings.
        selection (SelectionPlan): Existing geometry, clock, and question metadata.
        labels (LabelView): Original half-resolution targets and temporal ranges.
        rows (tuple[PlanRow, ...]): Selected examples balanced across workers.
    """

    root: Path
    manifest_sha256: str
    payload: dict[str, object]
    selection: SelectionPlan
    labels: LabelView
    rows: tuple[PlanRow, ...]

    @property
    def roster_rows(self) -> Mapping[str, Mapping[str, object]]:
        """Expose question metadata without requiring a cached-score selection.

        Returns:
            Mapping[str, Mapping[str, object]]: Original authenticated roster.
        """
        return self.selection.roster_rows

    @property
    def worker_count(self) -> int:
        """Return the number of independent one-GPU assignments.

        Returns:
            int: Published worker count.
        """
        return cast(int, self.payload["workers"])

    def worker_rows(self, part_id: int) -> tuple[PlanRow, ...]:
        """Return one bounded worker's exact examples.

        Args:
            part_id (int): Zero-based worker index.

        Returns:
            tuple[PlanRow, ...]: Assigned examples, possibly empty.

        Raises:
            ValueError: Worker index is outside the plan.
        """
        if not 0 <= part_id < self.worker_count:
            raise ValueError("worker index is outside the mask plan")
        return tuple(row for row in self.rows if row.part_id == part_id)


def load_plan(root: Path, expected_manifest_sha256: str) -> SweepPlan:
    """Authenticate original inputs and reproduce the selected assignments.

    Args:
        root (Path): Published M6.5 mask output directory.
        expected_manifest_sha256 (str): Externally pinned mask-plan bytes.

    Returns:
        SweepPlan: Authenticated geometry and original-label view.

    Raises:
        RuntimeError: Plan, input identity, population, or geometry differs.
    """
    payload: dict[str, object] = read_bound_json(
        root / "plan.json", expected_manifest_sha256
    )
    if payload.get("schema_version") != PLAN_SCHEMA:
        raise RuntimeError("not an M6.5 mask plan")
    parent: dict[str, object] = binding(payload, "parent_run_plan")
    recipe: dict[str, object] = load_run_plan_payload(
        Path(cast(str, parent["path"])), expected_sha256=cast(str, parent["sha256"])
    )
    if (
        recipe.get("ablation") is None
        or cast(dict[str, object], recipe["ablation"]).get("version") != "V2s_no_temp"
    ):
        raise RuntimeError("M6.5 requires the V2s no-temporal recipe")
    original: dict[str, object] = binding(payload, "parent_labels")
    labels: LabelView = load_label_view(
        Path(cast(str, original["path"])),
        expected_manifest_sha256=cast(str, original["sha256"]),
        view=cast(str, original["view"]),
    )
    upstream: dict[str, object] = binding(payload, "selection_plan")
    if (
        file_sha256(Path(cast(str, upstream["path"])) / "plan.json")
        != upstream["sha256"]
    ):
        raise RuntimeError("original selection plan digest differs")
    selection: SelectionPlan = load_selection_plan(Path(cast(str, upstream["path"])))
    selected: tuple[str, ...] = tuple(cast(list[str], payload["example_ids"]))
    if (
        not selected
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(labels.example_ids)
    ):
        raise RuntimeError("mask plan population differs from the half-resolution view")
    lookup: dict[str, PlanRow] = {row.example_id: row for row in selection.rows}
    if not set(selected) <= set(lookup) or any(
        lookup[key].spatial_view != "qwen_nearest32_half" for key in selected
    ):
        raise RuntimeError("mask plan lacks exact half-resolution geometry")
    if "temporal_override" in payload:
        snapshot: dict[str, object] = binding(payload, "temporal_snapshot")
        read_bound_json(
            Path(cast(str, snapshot["path"])) / "manifest.json",
            cast(str, snapshot["sha256"]),
        )
        labels = temporal_override_view(
            labels, cast(dict[str, object], payload["temporal_override"]), selected
        )
    workers: int = cast(int, payload["workers"])
    if type(workers) is not int or workers < 1:
        raise RuntimeError("mask worker count must be positive")
    rows: tuple[PlanRow, ...] = _assign(tuple(lookup[key] for key in selected), workers)
    return SweepPlan(root, expected_manifest_sha256, payload, selection, labels, rows)


def load_feature_store(payload: Mapping[str, object], kind: str) -> FrozenFeatureStore:
    """Reuse original authenticated prefix caches without rebinding their labels.

    Args:
        payload (Mapping[str, object]): M6.5 mask or training plan.
        kind (str): Vision or text cache role.

    Returns:
        FrozenFeatureStore: Original cache loader with original provenance.

    Raises:
        RuntimeError: Cache binding or original identity differs.
        ValueError: Cache role is unsupported.
    """
    if kind not in ("vision", "text"):
        raise ValueError("unknown cache role")
    cache: dict[str, object] = binding(payload, f"{kind}_cache")
    root: Path = Path(cast(str, cache["path"]))
    manifest: dict[str, object] = read_bound_json(
        root / "manifest.json", cast(str, cache["sha256"])
    )
    return FrozenFeatureStore(
        root,
        expected_manifest_sha256=cast(str, cache["sha256"]),
        expected_dataset_snapshot_sha256=cast(str, manifest["dataset_snapshot_sha256"]),
        expected_roster_manifest_sha256=cast(str, manifest["roster_manifest_sha256"]),
        expected_labels_manifest_sha256=cast(
            str, binding(payload, "parent_labels")["sha256"]
        ),
        expected_m41_contract_sha256=cast(
            str, binding(payload, "source_export")["contract_sha256"]
        ),
        kind=kind,
        expected_vision_prefix_depth=6 if kind == "vision" else None,
    )


def result_dir(plan: MaskPlan, row: PlanRow) -> Path:
    """Resolve an example to a traversal-safe, deterministic output directory.

    Args:
        plan (SweepPlan): Owning immutable plan.
        row (PlanRow): Assigned example.

    Returns:
        Path: Separate M6.5 sample directory.
    """
    return plan.root / "samples" / hashlib.sha256(row.example_id.encode()).hexdigest()


def load_result(plan: MaskPlan, row: PlanRow) -> dict[str, object] | None:
    """Reuse only an atomically published result bound to this exact mask plan.

    Args:
        plan (SweepPlan): Owning immutable plan.
        row (PlanRow): Expected example identity and geometry.

    Returns:
        dict[str, object] | None: Authenticated result, or missing work.

    Raises:
        RuntimeError: Published result provenance or tensor bytes differ.
    """
    directory: Path = result_dir(plan, row)
    path: Path = directory / "result.json"
    if not directory.exists():
        return None
    payload: dict[str, object] = json.loads(path.read_text())
    if (
        directory.is_symlink()
        or path.is_symlink()
        or payload.get("schema_version") != RESULT_SCHEMA
        or payload.get("plan_sha256") != plan.manifest_sha256
        or payload.get("example_id") != row.example_id
        or payload.get("geometry_sha256") != row.geometry_sha256
        or file_sha256(directory / "tensors.safetensors")
        != payload.get("tensors_sha256")
    ):
        raise RuntimeError("saved M6.5 sample differs from its plan")
    attempts: list[dict[str, object]] = cast(
        list[dict[str, object]], payload["attempts"]
    )
    candidates: list[dict[str, object]] = cast(
        list[dict[str, object]], payload["candidates"]
    )
    selected: object = payload.get("selected")
    success: bool = bool(attempts) and attempts[-1].get("correct") is True
    score_weighted: bool = plan.payload.get("mask_policy") == SCORE_WEIGHTED_POLICY
    if (
        not attempts
        or len(attempts) > len(candidates)
        or any(attempt.get("correct") for attempt in attempts[:-1])
        or payload.get("outcome") != ("success" if success else "no_success")
        or selected != (candidates[len(attempts) - 1] if success else None)
        or payload.get("supervise_temporal")
        != (
            success
            and (
                score_weighted
                or cast(dict[str, object], selected)["branch"] == "temporal"
            )
        )
        or payload.get("mask_policy") != plan.payload.get("mask_policy")
        or (not success and len(attempts) != len(candidates))
    ):
        raise RuntimeError("saved M6.5 result outcome or stopping differs")
    gold: str = cast(str, plan.roster_rows[row.context_id]["gold_label"])
    for attempt, candidate in zip(attempts, candidates):
        if any(
            attempt.get(key) != value for key, value in candidate.items()
        ) or attempt.get("correct") != (attempt.get("answer") == gold):
            raise RuntimeError("saved M6.5 attempt differs from its candidate")
    return payload


def candidate_metadata(candidate: Candidate) -> dict[str, object]:
    """Serialize candidate cost without duplicating its mask tensors.

    Args:
        candidate (Candidate): Precomputed fine-tier candidate.

    Returns:
        dict[str, object]: Branch, spatial budget, and exact retained cost.
    """
    return {
        "branch": candidate.branch,
        "keep_fraction": candidate.keep_fraction,
        "fine_kept_tokens": candidate.fine_kept_tokens,
        "keep_ratio": candidate.keep_ratio,
        **(
            {"score_cutoff": candidate.score_cutoff}
            if candidate.score_cutoff is not None
            else {}
        ),
    }


def publish_result(
    plan: MaskPlan,
    row: PlanRow,
    logits: torch.Tensor,
    result: SweepResult,
    *,
    temporal_mask: torch.Tensor | None,
    observations: Sequence[QwenObservation | dict[str, object]],
    prompt_sha256: str,
    coarse_tokens: int,
    clock_provenance: dict[str, object] | None = None,
) -> Path:
    """Atomically save teacher logits, selected targets, and existing Qwen evidence.

    Args:
        plan (SweepPlan): Immutable owning mask plan.
        row (PlanRow): Exact question/geometry identity.
        logits (torch.Tensor): CPU FP32 teacher logits ``(C,H,W)``.
        result (SweepResult): Cost-ordered evaluated prefix and optional winner.
        temporal_mask (torch.Tensor | None): Muse cube mask ``(C,)`` when localized.
        observations (Sequence[QwenObservation | dict[str, object]]): Fresh or
            authenticated serialized Qwen evidence, one per attempt.
        prompt_sha256 (str): Prepared Qwen question digest.
        coarse_tokens (int): Always-retained coarse-token count.
        clock_provenance (dict[str, object] | None): Exact decoded clock for fresh
            geometry, omitted when the original plan already binds its clock.

    Returns:
        Path: Published sample JSON path.

    Raises:
        RuntimeError: Candidate ordering, stopping, or evidence is inconsistent.
    """
    score_weighted: bool = plan.payload.get("mask_policy") == SCORE_WEIGHTED_POLICY
    expected: tuple[Candidate, ...] = make_candidates(
        logits, temporal_mask, score_weighted=score_weighted
    )
    attempted: tuple[Candidate, ...] = tuple(
        attempt.candidate for attempt in result.attempts
    )
    if (
        logits.dtype != torch.float32
        or tuple(logits.shape) != (row.cube_count, row.grid_height, row.grid_width)
        or tuple(candidate_metadata(c) for c in result.candidates)
        != tuple(candidate_metadata(c) for c in expected)
        or len(observations) != len(attempted)
        or not attempted
        or tuple(candidate_metadata(c) for c in attempted)
        != tuple(candidate_metadata(c) for c in expected[: len(attempted)])
        or any(attempt.correct for attempt in result.attempts[:-1])
        or (result.winner is None) != (not result.attempts[-1].correct)
        or (result.winner is None and len(attempted) != len(expected))
    ):
        raise RuntimeError("result is not the cheapest-first verified prefix")
    labels: tuple[str, ...] = tuple(
        cast(list[str], plan.roster_rows[row.context_id]["choice_labels"])
    )
    gold: str = cast(str, plan.roster_rows[row.context_id]["gold_label"])
    attempts: list[dict[str, object]] = []
    for attempt, observation in zip(result.attempts, observations, strict=True):
        evidence: dict[str, object] = (
            dict(_answer_evidence(observation, labels, gold))
            if isinstance(observation, QwenObservation)
            else dict(observation)
        )
        if (
            evidence["selected_label"] != attempt.answer
            or evidence["correct"] != attempt.correct
            or attempt.correct != (attempt.answer == gold)
        ):
            raise RuntimeError("Qwen evidence differs from candidate correctness")
        value: dict[str, object] = {
            **evidence,
            **candidate_metadata(attempt.candidate),
            "answer": attempt.answer,
            "correct": attempt.correct,
            "context_id": row.context_id,
            "fine_dense_tokens": row.cube_count * row.grid_height * row.grid_width,
            "coarse_tokens": coarse_tokens,
            "total_tokens": attempt.candidate.fine_kept_tokens + coarse_tokens,
            "kl_dense_to_mask": None,
        }
        _validate_answer_evidence(
            value,
            labels,
            gold,
            row.context_id,
            row.cube_count * row.grid_height * row.grid_width,
            coarse_tokens,
        )
        attempts.append(value)
    winner: Candidate | None = result.winner
    tensors: dict[str, torch.Tensor] = {
        "teacher_logits": logits.contiguous()
    }  # (C,H,W)
    if temporal_mask is not None:
        tensors["temporal"] = temporal_mask.contiguous()  # (C,)
    if winner is not None:
        if score_weighted and winner.branch == "spatial":
            tensors["temporal"] = torch.ones(row.cube_count, dtype=torch.bool)  # (C,)
        tensors["spatial"] = winner.spatial_mask.contiguous()  # (C,H,W)
        # Spatial candidates intentionally share their S/J mask object. The
        # safetensors writer requires independent storage for separate keys.
        tensors["joint"] = winner.mask.clone().contiguous()  # (C,H,W)
        selected: Candidate = expected[len(attempted) - 1]
        if (
            candidate_metadata(winner) != candidate_metadata(selected)
            or not torch.equal(winner.spatial_mask, selected.spatial_mask)
            or not torch.equal(winner.mask, selected.mask)
        ):
            raise RuntimeError("winning targets differ from selected spatial k")
    parent: Path = plan.root / "samples"
    parent.mkdir(parents=True, exist_ok=True)
    destination: Path = result_dir(plan, row)
    if load_result(plan, row) is not None:
        return destination / "result.json"
    with tempfile.TemporaryDirectory(prefix=".sample_", dir=parent) as temporary:
        staging: Path = Path(temporary) / "published"
        staging.mkdir()
        tensor_file: Path = staging / "tensors.safetensors"
        save_file(tensors, str(tensor_file))
        metadata: dict[str, object] = {
            "schema_version": RESULT_SCHEMA,
            "plan_sha256": plan.manifest_sha256,
            "example_id": row.example_id,
            "context_id": row.context_id,
            "geometry_sha256": row.geometry_sha256,
            "grid_shape": [row.cube_count, row.grid_height, row.grid_width],
            "teacher_logits_sha256": tensor_sha256(logits),
            "tensors_sha256": file_sha256(tensor_file),
            "outcome": "success" if winner is not None else "no_success",
            "selected": candidate_metadata(winner) if winner is not None else None,
            "supervise_temporal": winner is not None
            and (score_weighted or winner.branch == "temporal"),
            "temporal_positive_count": (
                int(tensors["temporal"].sum()) if "temporal" in tensors else None
            ),
            "candidates": [candidate_metadata(c) for c in result.candidates],
            "attempts": attempts,
            "prompt_sha256": prompt_sha256,
            "coarse_tokens": coarse_tokens,
            **(
                {
                    "mask_policy": SCORE_WEIGHTED_POLICY,
                    "spatial_positive_count": (
                        int(winner.spatial_mask.sum()) if winner is not None else None
                    ),
                }
                if score_weighted
                else {}
            ),
        }
        if clock_provenance is not None:
            metadata["clock_provenance"] = clock_provenance
        publish_create_only_json(staging / "result.json", metadata, label="M6.5 sample")
        os.replace(staging, destination)
    return destination / "result.json"


def finalize(plan: MaskPlan) -> Path:
    """Publish a small index only after every planned example has a valid result.

    Args:
        plan (SweepPlan): Completed immutable mask plan.

    Returns:
        Path: Completion manifest; failed Qwen examples are recorded but excluded.

    Raises:
        RuntimeError: Any planned sample is missing or corrupted.
    """

    def verify_row(row: PlanRow) -> dict[str, object]:
        """Authenticate one sample without materializing its analysis logits.

        Args:
            row (PlanRow): Planned question and geometry.

        Returns:
            dict[str, object]: Small completion-index entry.

        Raises:
            RuntimeError: The sample is missing or corrupted.
        """
        result: dict[str, object] | None = load_result(plan, row)
        if result is None:
            raise RuntimeError(f"mask result is not ready: {row.example_id}")
        return {
            "example_id": row.example_id,
            "path": str(result_dir(plan, row) / "result.json"),
            "sha256": file_sha256(result_dir(plan, row) / "result.json"),
            "success": result["outcome"] == "success",
            "supervise_temporal": result["supervise_temporal"],
            "selected": result["selected"],
        }

    # Hashing independent files is I/O-bound; ordered map preserves the exact
    # completion identity without a serial scan or a second scheduler graph.
    with ThreadPoolExecutor(max_workers=16) as pool:
        results: list[dict[str, object]] = list(pool.map(verify_row, plan.rows))
    path: Path = plan.root / "completion.json"
    publish_create_only_json(
        path,
        {
            "schema_version": COMPLETION_SCHEMA,
            "plan_sha256": plan.manifest_sha256,
            "parent_labels": plan.payload["parent_labels"],
            "results": results,
        },
        label="M6.5 mask completion",
    )
    return path
