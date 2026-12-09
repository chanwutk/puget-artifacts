# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reuse M6.3 video/Qwen execution with fresh cached-teacher mask ranking."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import logging
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, cast, NamedTuple

import torch
from m6331 import PlanRow
from m6331.artifact import tensor_sha256
from m634.features import FrozenFeatures, FrozenFeatureStore
from m634.labels import TrainingLabel
from m634.spatial_only import SpatialOnlyOutput, SpatialOnlyPruner
from m721.inference.context import stage_media
from m721.inference.state import QwenObservation
from m721.plan.types import MediaLocator
from safetensors import safe_open
from stove.progress import report
from stove.temporal_pruner import (
    EveryLayerAddbackPruner,
    JointPrunerOutput,
    TemporalPrunerBatch,
)

from .artifact import (
    candidate_metadata,
    load_plan,
    load_result,
    publish_result,
    result_dir,
    SweepPlan,
)
from .selection import Candidate, make_candidates, select_mask, SweepResult


class ClockMetadata(NamedTuple):
    """Only the old score metadata consumed by the shared exact-index decoder.

    Attributes:
        source_fps (float): Authenticated decoder-average FPS.
        timestamps_seconds (tuple[float, ...]): Exact sampled-frame clock.
        frame_indices (tuple[int, ...]): Source frame indices.
        grid_shape (tuple[int, int, int]): Fine cube-grid geometry.
        media_sha256 (str): Authenticated video byte digest.
    """

    source_fps: float
    timestamps_seconds: tuple[float, ...]
    frame_indices: tuple[int, ...]
    grid_shape: tuple[int, int, int]
    media_sha256: str


def load_reuse_plan(plan: SweepPlan) -> SweepPlan | None:
    """Authenticate an old sweep with the same teacher and physical inputs.

    Args:
        plan (SweepPlan): New temporal-label sweep.
    Returns:
        SweepPlan | None: Bound old sweep, or no reuse request.
    Raises:
        RuntimeError: Teacher, original labels, geometry or Qwen protocol differs.
    """
    payload: dict[str, object] = getattr(plan, "payload", {})
    binding: dict[str, str] | None = cast(
        dict[str, str] | None, payload.get("reuse_plan")
    )
    if binding is None:
        return None
    previous: SweepPlan = load_plan(Path(binding["path"]), binding["sha256"])
    checkpoint: dict[str, object] = cast(dict[str, object], payload["checkpoint"])
    old_checkpoint: dict[str, object] = cast(
        dict[str, object], previous.payload["checkpoint"]
    )
    if checkpoint["model_sha256"] != old_checkpoint["model_sha256"] or any(
        payload[key] != previous.payload[key]
        for key in ("source_export", "selection_plan", "parent_labels")
    ):
        raise RuntimeError("reuse must preserve the spatial teacher and input protocol")
    return previous


def reuse_evidence(
    previous: SweepPlan, row: PlanRow, old_row: PlanRow
) -> tuple[torch.Tensor, dict[str, dict[str, object]], dict[str, object]] | None:
    """Reconstruct exact old tested masks, never transfer an old winning branch.

    Args:
        previous (SweepPlan): Authenticated old sweep with unchanged inputs.
        row (PlanRow): New sample with the same question and geometry.
        old_row (PlanRow): Matching row from the indexed old population.
    Returns:
        tuple[torch.Tensor, dict[str, dict[str, object]], dict[str, object]] | None:
            CPU logits ``(C,H,W)``, evidence by exact mask hash, old metadata;
            None when that old sample is not published.
    Raises:
        RuntimeError: Geometry, logits or reconstructed candidate inventory differs.
    """
    if (
        old_row.geometry_sha256 != row.geometry_sha256
        or old_row.question != row.question
        or old_row.context_id != row.context_id
    ):
        raise RuntimeError("reuse sample question or geometry differs")
    metadata: dict[str, object] | None = load_result(previous, old_row)
    if metadata is None:
        return None
    directory: Path = result_dir(previous, old_row)
    with safe_open(
        directory / "tensors.safetensors", framework="pt", device="cpu"
    ) as reader:
        logits: torch.Tensor = reader.get_tensor("teacher_logits")  # (C,H,W)
        temporal: torch.Tensor | None = (  # (C,), if the old sweep used time.
            reader.get_tensor("temporal") if "temporal" in reader.keys() else None
        )
    if (
        logits.dtype != torch.float32
        or tuple(logits.shape) != (row.cube_count, row.grid_height, row.grid_width)
        or tensor_sha256(logits) != metadata["teacher_logits_sha256"]
    ):
        raise RuntimeError("reused teacher logits differ")
    candidates: tuple[Candidate, ...] = make_candidates(logits, temporal)
    if [candidate_metadata(candidate) for candidate in candidates] != metadata[
        "candidates"
    ]:
        raise RuntimeError("reconstructed old masks differ from the saved sweep")
    attempts: list[dict[str, object]] = cast(
        list[dict[str, object]], metadata["attempts"]
    )
    evidence: dict[str, dict[str, object]] = {}
    excluded: set[str] = {
        *candidate_metadata(candidates[0]),
        "total_tokens",
        "kl_dense_to_mask",
    }
    for candidate, attempt in zip(candidates, attempts):
        key: str = tensor_sha256(candidate.mask)
        evidence[key] = {
            **{name: value for name, value in attempt.items() if name not in excluded},
            "reused_from": str(directory / "result.json"),
        }
    return logits, evidence, metadata


def legacy_runtime_module() -> ModuleType:
    """Import the existing standalone Qwen worker under a unique module name.

    Returns:
        ModuleType: Existing Qwen runtime and exact-index decoder implementation.

    Raises:
        ImportError: The neighboring worker cannot be loaded.
    """
    name: str = "_m65_m6332_worker_reuse"
    if name not in sys.modules:
        path: Path = (
            Path(__file__).resolve().parents[2]
            / "M6.3.3.2_spatial_mask_selection"
            / "run.py"
        )
        spec: importlib.machinery.ModuleSpec | None = (
            importlib.util.spec_from_file_location(name, path)
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import Qwen worker: {path}")
        module: ModuleType = importlib.util.module_from_spec(spec)
        # dataclass resolves annotations through sys.modules during import.
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def score_teacher(
    model: SpatialOnlyPruner | EveryLayerAddbackPruner,
    vision: FrozenFeatures,
    text: FrozenFeatures,
    label: TrainingLabel | torch.Tensor,
    row: PlanRow,
    device: torch.device,
) -> torch.Tensor:
    """Rank from the teacher's deployment logits using original frozen prefixes.

    Args:
        model (SpatialOnlyPruner | EveryLayerAddbackPruner): Restored spatial
            teacher or single-head temporal joint teacher in eval mode.
        vision (FrozenFeatures): CPU prefix-six states ``(F,P,768)`` and mask.
        text (FrozenFeatures): CPU prefix-23 states ``(T,1152)`` and mask.
        label (TrainingLabel | torch.Tensor): Original label or decoded frame
            timestamps ``(F,)`` for a fresh question without cached labels.
        row (PlanRow): Matching Qwen fine-grid dimensions.
        device (torch.device): Worker CUDA device; CPU is only for unit tests.

    Returns:
        torch.Tensor: Fresh contiguous CPU FP32 raw logits ``(C,H,W)``.

    Raises:
        RuntimeError: Cache geometry, frame clock, or padding violates V2s.
    """
    timestamps: torch.Tensor = (  # (F,)
        label if isinstance(label, torch.Tensor) else label.frame_timestamps
    )
    expected: tuple[int, int] = (
        len(row.frame_indices),
        row.grid_height * row.grid_width,
    )
    if (
        vision.hidden.shape[:2] != expected
        or vision.mask.shape != expected
        or timestamps.numel() != expected[0]
        or not bool(vision.mask.all())
    ):
        raise RuntimeError("teacher cache violates half-view geometry/no-padding")
    batch: TemporalPrunerBatch = TemporalPrunerBatch(
        vision_inputs=vision.hidden.unsqueeze(0).to(device),  # (1,F,P,768)
        text_inputs=text.hidden.unsqueeze(0).to(device),  # (1,T,1152)
        patch_mask=vision.mask.unsqueeze(0).to(device),  # (1,F,P)
        frame_timestamps=timestamps.unsqueeze(0).to(device),  # (1,F)
        text_attention_mask=text.mask.unsqueeze(0).to(device),  # (1,T)
    )
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        output: SpatialOnlyOutput | JointPrunerOutput = model(batch)
        logits: (
            torch.Tensor
        ) = (  # (1,C,P), including temporal conditioning when present.
            output.joint_logits
            if isinstance(output, JointPrunerOutput)
            else output.spatial_logits
        )
    return (
        logits.reshape(row.cube_count, row.grid_height, row.grid_width)
        .float()
        .cpu()
        .contiguous()
    )


def execute_worker(
    plan: SweepPlan,
    *,
    part_id: int,
    runtime: Any = None,
    model: SpatialOnlyPruner | None = None,
    vision_store: FrozenFeatureStore | None = None,
    text_store: FrozenFeatureStore | None = None,
    device: torch.device,
    staging_root: Path,
    logger: logging.Logger,
    get_runtime: Callable[[], Any] | None = None,
    get_teacher: (
        Callable[[], tuple[SpatialOnlyPruner, FrozenFeatureStore, FrozenFeatureStore]]
        | None
    ) = None,
) -> int:
    """Stage archive-local videos and atomically publish first-correct masks.

    The runtime is dynamically imported from M6.3's standalone run.py, hence
    its Any annotation. Each question is preprocessed once; coarse embeddings
    and decoded frames additionally survive across questions on the same video.
    Optional old M6.5 results supply logits and evidence keyed by exact tested
    mask. Models, archive staging and decoding remain lazy until a cache miss.

    Args:
        plan (SweepPlan): Authenticated filtered half-view work assignment.
        part_id (int): Zero-based independent worker index.
        runtime (Any): Existing M6.3 QwenRuntime, injected in CPU checks.
        model (SpatialOnlyPruner | None): Optional injected spatial teacher.
        vision_store (FrozenFeatureStore | None): Optional original vision cache.
        text_store (FrozenFeatureStore | None): Optional original text cache.
        device (torch.device): Worker-local device.
        staging_root (Path): Node-local parent for owned temporary directories.
        logger (logging.Logger): File-backed progress logger.
        get_runtime (Callable[[], Any] | None): Load Qwen on the first mask miss.
        get_teacher (Callable | None): Load teacher and caches on the first score miss.

    Returns:
        int: Assigned sample count, including matching resume hits.

    Raises:
        RuntimeError: Input identities, geometry, or publication differ.
    """
    rows: tuple[PlanRow, ...] = plan.worker_rows(part_id)
    previous: SweepPlan | None = load_reuse_plan(plan)
    previous_rows: dict[str, PlanRow] = (
        {row.example_id: row for row in previous.rows} if previous is not None else {}
    )
    memoize: bool = previous is not None or "temporal_snapshot" in getattr(
        plan, "payload", {}
    )
    pending: tuple[PlanRow, ...] = tuple(
        row for row in rows if load_result(plan, row) is None
    )
    completed: int = len(rows) - len(pending)
    report(
        100.0 * completed / len(rows) if rows else 100.0,
        progress_total=(completed, len(rows)),
    )
    label_indices: dict[str, int] = {
        example_id: index for index, example_id in enumerate(plan.labels.example_ids)
    }
    by_source: dict[str, list[PlanRow]] = {}
    for row in pending:
        by_source.setdefault(row.source_group, []).append(row)
    staging_root.mkdir(parents=True, exist_ok=True)
    legacy: ModuleType = legacy_runtime_module()
    for source_rows in by_source.values():
        by_media: dict[str, list[PlanRow]] = {}
        locators: dict[str, MediaLocator] = {}
        for row in source_rows:
            by_media.setdefault(row.media_sha256, []).append(row)
            locators.setdefault(
                row.media_sha256, MediaLocator(**json.loads(row.media_locator_json))
            )
        with tempfile.TemporaryDirectory(prefix="m65_media_", dir=staging_root) as tmp:
            staged: dict[str, Path] | None = None
            for media_sha256, media_rows in by_media.items():
                # Dynamic M6.3 decoder/coarse types stay local to the imported
                # module. Cache only one physical video's geometry variants.
                frame_cache: dict[
                    tuple[tuple[int, ...], int, int, str], tuple[Any, Any, Any]
                ] = {}
                for row in media_rows:
                    roster: Mapping[str, object] = plan.selection.roster_rows[
                        row.context_id
                    ]
                    label: TrainingLabel = plan.labels[label_indices[row.example_id]]
                    reused: (
                        tuple[
                            torch.Tensor,
                            dict[str, dict[str, object]],
                            dict[str, object],
                        ]
                        | None
                    ) = (
                        reuse_evidence(previous, row, previous_rows[row.example_id])
                        if previous is not None
                        else None
                    )
                    evidence: dict[str, QwenObservation | dict[str, object]] = {}
                    old_metadata: dict[str, object] | None = None
                    logits: torch.Tensor  # (C,H,W)
                    if reused is not None:
                        logits, old_evidence, old_metadata = reused
                        evidence.update(old_evidence)
                    else:
                        if model is None:
                            assert get_teacher is not None
                            model, vision_store, text_store = get_teacher()
                        assert vision_store is not None and text_store is not None
                        logits = score_teacher(
                            model,
                            vision_store.get(row.example_id),
                            text_store.get(row.example_id),
                            label,
                            row,
                            device,
                        )
                    metadata: dict[str, object] = plan.selection.score_metadata[
                        row.example_id
                    ]
                    clock_metadata: ClockMetadata = ClockMetadata(
                        float(cast(float, metadata["source_fps"])),
                        tuple(cast(Sequence[float], metadata["timestamps_seconds"])),
                        tuple(cast(Sequence[int], metadata["frame_indices"])),
                        (row.cube_count, row.grid_height, row.grid_width),
                        row.media_sha256,
                    )
                    expected_timestamps: torch.Tensor = torch.tensor(  # (F,)
                        clock_metadata.timestamps_seconds,
                        dtype=label.frame_timestamps.dtype,
                    )
                    if not torch.equal(label.frame_timestamps, expected_timestamps):
                        raise RuntimeError(
                            "teacher label clock differs from sampled video"
                        )
                    key: tuple[tuple[int, ...], int, int, str] = (
                        row.frame_indices,
                        row.fit_height,
                        row.fit_width,
                        row.fit_interpolation,
                    )
                    prompt: Any = None
                    coarse: Any = None
                    observations: list[QwenObservation | dict[str, object]] = []

                    def evaluate(mask: torch.Tensor) -> str:
                        """Evaluate one precomputed CPU fine mask ``(C,H,W)``.

                        Args:
                            mask (torch.Tensor): Candidate fine mask.

                        Returns:
                            str: Restricted-choice winning label.
                        """
                        nonlocal runtime, staged, prompt, coarse
                        digest: str = tensor_sha256(mask)
                        observation: QwenObservation | dict[str, object] | None = (
                            evidence.get(digest) if memoize else None
                        )
                        if observation is None:
                            if runtime is None:
                                assert get_runtime is not None
                                runtime = get_runtime()
                            if prompt is None:
                                if staged is None:
                                    staged = stage_media(locators, Path(tmp))
                                assert staged is not None
                                cached: tuple[Any, Any, Any] | None = frame_cache.get(
                                    key
                                )
                                if cached is None:
                                    frames, clock = legacy._decode_video(
                                        row, clock_metadata, staged[media_sha256]
                                    )
                                else:
                                    frames, clock, _coarse = cached
                                prompt = runtime.prepare(row, roster, frames, clock)
                                coarse = (
                                    runtime.prepare_coarse(prompt, frames)
                                    if cached is None
                                    else cached[2]
                                )
                                if cached is None:
                                    frame_cache[key] = (frames, clock, coarse)
                                if old_metadata is not None and (
                                    prompt.prompt_sha256
                                    != old_metadata["prompt_sha256"]
                                    or coarse.token_count
                                    != old_metadata["coarse_tokens"]
                                ):
                                    raise RuntimeError(
                                        "reused Qwen prompt/coarse protocol differs"
                                    )
                            observation = runtime.answer(
                                prompt, mask, coarse, row, roster
                            )
                            evidence[digest] = observation
                        assert observation is not None
                        observations.append(observation)
                        return (
                            cast(str, observation["selected_label"])
                            if isinstance(observation, dict)
                            else observation.selected_label
                        )

                    temporal: torch.Tensor | None = (  # (C,), or no temporal branch.
                        label.temporal.to(dtype=torch.bool)
                        if roster["temporal_target_policy"] == "range_projected"
                        else None
                    )
                    result: SweepResult = select_mask(
                        logits, evaluate, cast(str, roster["gold_label"]), temporal
                    )
                    destination: Path = publish_result(
                        plan,
                        row,
                        logits,
                        result,
                        temporal_mask=temporal,
                        observations=observations,
                        prompt_sha256=(
                            prompt.prompt_sha256
                            if prompt is not None
                            else cast(
                                str,
                                cast(dict[str, object], old_metadata)["prompt_sha256"],
                            )
                        ),
                        coarse_tokens=(
                            coarse.token_count
                            if coarse is not None
                            else cast(
                                int,
                                cast(dict[str, object], old_metadata)["coarse_tokens"],
                            )
                        ),
                    )
                    completed += 1
                    logger.info(
                        "context=%s winner=%s attempts=%d result=%s",
                        row.context_id,
                        None if result.winner is None else result.winner.branch,
                        len(result.attempts),
                        destination,
                    )
                    report(
                        100.0 * completed / len(rows),
                        progress_total=(completed, len(rows)),
                    )
                frame_cache.clear()
    return completed
