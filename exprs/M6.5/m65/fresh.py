# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Verify half-view masks with an authenticated spatial teacher and Qwen."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast, NamedTuple, TYPE_CHECKING

import torch
from eval.models.multires.backends.m41.preprocess import (
    resize_uint8_bilinear,
    vision_inputs_from_uint8,
)
from m633.clock import (
    FrameClock,
    frames_to_cubes,
    outward_frame_mask,
    PROJECTION_VERSION,
    PTS_PROJECTION_VERSION,
    TemporalRange,
)
from m6331 import PlanRow
from m6331.scoring import fit_frames
from m634.candidate import load_frozen_vision_prefix
from m634.features import FrozenFeatures
from m634.hash_utils import file_sha256
from m634.runtime import (
    authenticated_checkpoint_identity,
    require_checkpoint_model_state,
)
from m634.spatial_only import load_spatial_only_pruner, SpatialOnlyPruner
from m721.inference.context import stage_media
from m721.inference.state import QwenObservation
from m721.plan.types import MediaLocator
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from stove.progress import report
from stove.pruner import (
    NaFlexVisionEncoder,
    NaFlexVisionInputs,
    Siglip2TextEncoder,
    Siglip2TextPrefix,
    TextFeatures,
    tokenize_prompt,
)
from stove.pruner._model import encode_chunked_text
from stove.temporal_pruner import EveryLayerAddbackPruner
from stove.video_utils.frame_indices import decode_frame_indices, DecodedFrameIndexVideo

from .artifact import binding, load_result, publish_result, read_bound_json
from .selection import SCORE_WEIGHTED_POLICY, select_mask, SweepResult
from .training import extend_joint_teacher, load_spatial_teacher, VerifiedTrainingModule
from .worker import legacy_runtime_module, score_teacher

if TYPE_CHECKING:
    from m631.source import LoadedM49Source


@dataclass(frozen=True)
class FreshPlan:
    """Carry fresh physical inputs without pretending to own a cached LabelView.

    Attributes:
        root (Path): Separate fresh-wave output root.
        manifest_sha256 (str): Exact compact plan digest.
        payload (dict[str, object]): Teacher and source input bindings.
        roster_rows (dict[str, dict[str, object]]): Question/choice metadata.
        rows (tuple[PlanRow, ...]): Physical geometry with independent assignments.
    """

    root: Path
    manifest_sha256: str
    payload: dict[str, object]
    roster_rows: dict[str, dict[str, object]]
    rows: tuple[PlanRow, ...]

    def worker_rows(self, part_id: int) -> tuple[PlanRow, ...]:
        """Return one independent GPU's rows.

        Args:
            part_id (int): Zero-based assignment index.
        Returns:
            tuple[PlanRow, ...]: Assigned examples.
        Raises:
            ValueError: Assignment lies outside the compact plan.
        """
        if not 0 <= part_id < cast(int, self.payload["workers"]):
            raise ValueError("fresh worker index is outside the plan")
        return tuple(row for row in self.rows if row.part_id == part_id)


def _pruner_logits(
    plan: FreshPlan,
) -> tuple[Path, dict[str, str]] | None:
    """Authenticate an optional complete validation-logit inventory.

    Args:
        plan (FreshPlan): Fresh mask plan optionally bound to saved logits.

    Returns:
        tuple[Path, dict[str, str]] | None: Logit root and per-file metadata,
            or ``None`` for the existing live-teacher path.

    Raises:
        RuntimeError: The binding, manifest, or example coverage differs.
    """
    if "pruner_logits" not in plan.payload:
        return None
    source: dict[str, object] = binding(plan.payload, "pruner_logits")
    digest: object = source.get("sha256")
    if not isinstance(digest, str):
        raise RuntimeError("plan pruner_logits binding lacks manifest digest")
    root: Path = Path(cast(str, source["path"]))
    manifest: dict[str, object] = read_bound_json(root / "manifest.json", digest)
    example_ids: object = manifest.get("example_ids")
    metadata: object = manifest.get("metadata")
    expected: set[str] = {row.example_id for row in plan.rows}
    if (
        manifest.get("schema_version") != "m65-pruner-logits-v1"
        or manifest.get("logits_dtype") != "float32"
        or not isinstance(example_ids, list)
        or any(not isinstance(value, str) for value in example_ids)
        or len(example_ids) != len(set(example_ids))
        or manifest.get("sample_count") != len(example_ids)
        or set(example_ids) != expected
        or not isinstance(metadata, dict)
        or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in metadata.items()
        )
    ):
        raise RuntimeError("saved pruner-logit manifest or coverage differs")
    return root, cast(dict[str, str], metadata)


def _load_pruner_logits(
    source: tuple[Path, dict[str, str]], row: PlanRow
) -> torch.Tensor:
    """Load one authenticated unpadded spatial-only or joint-logit grid.

    Args:
        source (tuple[Path, dict[str, str]]): Authenticated root and metadata.
        row (PlanRow): Expected validation example and geometry.

    Returns:
        torch.Tensor: The deployed head's logits reshaped to ``(C,H,W)`` on CPU.

    Raises:
        RuntimeError: File identity, tensors, dtype, geometry, or validity differs.
    """
    root, metadata = source
    logit_name: str = (
        "spatial_logits"
        if metadata.get("objective") == "spatial_only"
        else "joint_logits"
    )
    path: Path = (
        root / f"{hashlib.sha256(row.example_id.encode()).hexdigest()}.safetensors"
    )
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"missing or unsafe saved pruner logits: {path}")
    with safe_open(path, framework="pt", device="cpu") as reader:
        if reader.metadata() != {**metadata, "example_id": row.example_id} or not {
            logit_name,
            "patch_mask",
            "valid_cube_mask",
        }.issubset(reader.keys()):
            raise RuntimeError(
                "saved pruner-logit identity or required tensor inventory differs"
            )
        logits: torch.Tensor = reader.get_tensor(logit_name)  # (C,P)
        patch_mask: torch.Tensor = reader.get_tensor("patch_mask")  # (C,P)
        cube_mask: torch.Tensor = reader.get_tensor("valid_cube_mask")  # (C,)
    patches: int = row.grid_height * row.grid_width
    if (
        logits.dtype != torch.float32
        or patch_mask.dtype != torch.bool
        or cube_mask.dtype != torch.bool
        or logits.shape != (row.cube_count, patches)
        or patch_mask.shape != logits.shape
        or cube_mask.shape != (row.cube_count,)
        or not bool(patch_mask.all())
        or not bool(cube_mask.all())
    ):
        raise RuntimeError("saved pruner logits must be exact and fully unpadded")
    return logits.reshape(row.cube_count, row.grid_height, row.grid_width)


def load_fresh_plan(root: Path, digest: str) -> FreshPlan:
    """Authenticate the compact roster and its half-view geometry.

    Genuine nonlocalized replay omits temporal_override rather than inventing
    Muse ranges. All other plans still require exact override coverage.

    Args:
        root (Path): Fresh-wave output root.
        digest (str): Pinned plan JSON digest.
    Returns:
        FreshPlan: Physical inputs, never a fabricated label/cache view.
    Raises:
        RuntimeError: Schema, assignment, coverage or geometry is invalid.
    """
    payload: dict[str, object] = read_bound_json(root / "plan.json", digest)
    records: list[dict[str, Any]] = cast(list[dict[str, Any]], payload["rows"])
    rows: tuple[PlanRow, ...] = tuple(
        PlanRow(**{**record, "frame_indices": tuple(record["frame_indices"])})
        for record in records
    )
    roster: dict[str, dict[str, object]] = cast(
        dict[str, dict[str, object]], payload["roster_rows"]
    )
    overrides: dict[str, object] | None = cast(
        dict[str, object] | None, payload.get("temporal_override")
    )
    workers: int = cast(int, payload["workers"])
    self_calibration: bool = payload.get("self_calibration") is True
    if self_calibration:
        if overrides is not None or "pruner_logits" not in payload:
            raise RuntimeError(
                "fresh self-calibration requires saved logits and no temporal override"
            )
    elif "pruner_logits" in payload:
        raise RuntimeError("saved pruner logits require fresh self-calibration mode")
    elif overrides is None:
        if payload.get("nonlocalized_replay") is not True or any(
            roster.get(row.context_id, {}).get("muse_category")
            not in {"no_temporal", "other_temporal"}
            or roster[row.context_id].get("temporal_target_policy") != "all_cubes"
            for row in rows
        ):
            raise RuntimeError("fresh replay requires genuine nonlocalized rows")
    elif set(overrides) != {row.example_id for row in rows}:
        raise RuntimeError("fresh temporal overrides differ from planned coverage")
    if (
        payload["schema_version"] != "m65-fresh-mask-plan-v1"
        or workers < 1
        or len({row.example_id for row in rows}) != len(rows)
        or any(
            row.context_id not in roster
            or not 0 <= row.part_id < workers
            or row.spatial_view != "qwen_nearest32_half"
            or row.cube_count * 2 != len(row.frame_indices)
            or row.fit_height != row.grid_height * 32
            or row.fit_width != row.grid_width * 32
            or row.fit_interpolation != "pil_bicubic"
            for row in rows
        )
    ):
        raise RuntimeError("fresh mask plan identity or half geometry differs")
    plan: FreshPlan = FreshPlan(root, digest, payload, roster, rows)
    _pruner_logits(plan)
    return plan


class FreshTeacher(NamedTuple):
    """Own the trained pruner and optional uncached frozen prefixes.

    Attributes:
        model (SpatialOnlyPruner | EveryLayerAddbackPruner): Trained spatial or
            joint-only temporal teacher, including both live tower tails.
        vision (NaFlexVisionEncoder | None): Frozen prefix; absent with cached inputs.
        text (Siglip2TextPrefix | None): Frozen prefix; absent with cached inputs.
        tokenizer (object | None): Matched tokenizer; absent with cached inputs.
    """

    model: SpatialOnlyPruner | EveryLayerAddbackPruner
    vision: NaFlexVisionEncoder | None
    text: Siglip2TextPrefix | None
    tokenizer: object | None


def load_joint_teacher(
    plan: FreshPlan, device: torch.device
) -> EveryLayerAddbackPruner:
    """Restore the exact native single-head M6.7 checkpoint, including temporal state.

    Reuse M6.7's native construction and Trainer wrapper namespace for strict
    restoration. The returned inference model owns only live pruner/tower tails;
    no loss, auxiliary head or frozen-prefix computation is used during scoring.

    Args:
        plan (FreshPlan): Mask plan with an explicit teacher_run_plan binding.
        device (torch.device): Worker-local inference device.
    Returns:
        EveryLayerAddbackPruner: Frozen eval-mode joint-only temporal teacher.
    Raises:
        RuntimeError: Teacher recipe, completed checkpoint, bytes or keys differ.
    """
    parent: dict[str, object] = binding(plan.payload, "teacher_run_plan")
    training: dict[str, object] = read_bound_json(
        Path(cast(str, parent["path"])), cast(str, parent["sha256"])
    )
    checkpoint: dict[str, object] = binding(plan.payload, "checkpoint")
    source: dict[str, object] = binding(plan.payload, "source_export")
    initialization: dict[str, object] = binding(training, "initialization")
    if (
        training.get("schema_version") != "m65-training-plan-v1"
        or training.get("experiment") != "M6.7"
        or training.get("objective") != "joint_only"
        or cast(dict[str, object], training["model"]).get("temporal_summary_axis")
        != "frame"
        or initialization.get("model") != "M4.9"
        or initialization.get("contract_sha256") != source["contract_sha256"]
        or binding(training, "source_export") != source
        or checkpoint["run_plan_sha256"] != parent["sha256"]
    ):
        raise RuntimeError("joint mask teacher must be the bound native M6.7 frame run")
    directory: Path = Path(cast(str, checkpoint["path"]))
    identity: dict[str, object] | None = authenticated_checkpoint_identity(
        directory, run_plan_sha256=cast(str, parent["sha256"])
    )
    model_path: Path = directory / "model.safetensors"
    if (
        identity is None
        or identity.get("epoch") != checkpoint["epoch"]
        or not directory.parent.samefile(Path(cast(str, training["output_dir"])))
        or model_path.is_symlink()
        or file_sha256(model_path) != checkpoint["model_sha256"]
    ):
        raise RuntimeError(
            "joint mask teacher checkpoint identity or model bytes differ"
        )
    # This is the same native branch as M6.5 train.py::_training_module for M6.7.
    module: VerifiedTrainingModule = VerifiedTrainingModule(
        extend_joint_teacher(
            load_spatial_only_pruner(
                Path(cast(str, initialization["path"])),
                expected_contract_sha256=cast(str, source["contract_sha256"]),
                device=torch.device("cpu"),
                vision_prefix_depth=6,
                assume_no_patch_padding=True,
            )
        ),
        pos_weights={"joint": 1.0},
        activation_checkpointing=False,
        joint_only=True,
    )
    require_checkpoint_model_state(directory, module)
    state: dict[str, torch.Tensor] = load_file(
        model_path, device="cpu"
    )  # native model.* tensors
    module.load_state_dict(state, strict=True)
    model: EveryLayerAddbackPruner = module.model
    del state, module
    return model.to(device=device, dtype=torch.float32).requires_grad_(False).eval()


def load_teacher(
    plan: FreshPlan, device: torch.device, *, cached: bool = False
) -> FreshTeacher:
    """Load authenticated modules once, without running a full source model.

    Args:
        plan (FreshPlan): Pinned spatial checkpoint and original source export.
        device (torch.device): Worker-local GPU.
        cached (bool): Skip frozen towers/tokenizer when prefix caches are supplied.
    Returns:
        FreshTeacher: Eval-mode teacher and frozen prefixes.
    """
    from m631.source import load_source_export

    checkpoint: dict[str, Any] = cast(dict[str, Any], plan.payload["checkpoint"])
    source: dict[str, Any] = cast(dict[str, Any], plan.payload["source_export"])
    model: SpatialOnlyPruner | EveryLayerAddbackPruner = (
        load_joint_teacher(plan, device)
        if "teacher_run_plan" in plan.payload
        else load_spatial_teacher(
            Path(checkpoint["path"]),
            expected_run_plan_sha256=checkpoint["run_plan_sha256"],
            expected_model_sha256=checkpoint["model_sha256"],
            m41_export_dir=Path(source["path"]),
            expected_contract_sha256=source["contract_sha256"],
            device=device,
        )
    )
    model.eval()
    if cached:
        return FreshTeacher(model, None, None, None)
    vision: NaFlexVisionEncoder = load_frozen_vision_prefix(
        Path(source["path"]),
        expected_contract_sha256=source["contract_sha256"],
        device=device,
    )
    loaded: LoadedM49Source = load_source_export(
        Path(source["path"]), expected_contract_sha256=source["contract_sha256"]
    )
    text: Siglip2TextPrefix = Siglip2TextPrefix(
        cast(Siglip2TextEncoder, loaded.model.text_encoder)
    )
    tokenizer: object = loaded.tokenizer
    del loaded
    text.requires_grad_(False).eval().to(device=device, dtype=torch.float32)
    return FreshTeacher(model, vision, text, tokenizer)


def vision_prefix(
    teacher: FreshTeacher, fitted: torch.Tensor, device: torch.device
) -> FrozenFeatures:
    """Match the half-view cache's uint8 resize and eight-frame prefix batching.

    Args:
        teacher (FreshTeacher): Original frozen six-block vision prefix.
        fitted (torch.Tensor): CPU uint8 full fitted frames ``(F,H,W,3)``.
        device (torch.device): Worker-local GPU.
    Returns:
        FrozenFeatures: Transient CPU FP32 states ``(F,P,768)`` and all-real mask.
    """
    assert teacher.vision is not None
    pixels: torch.Tensor = (
        fitted.permute(0, 3, 1, 2).contiguous().to(device)
    )  # (F,3,H,W)
    half: torch.Tensor = resize_uint8_bilinear(
        pixels, (fitted.shape[1] // 2, fitted.shape[2] // 2)
    )  # (F,3,H/2,W/2)
    chunks: list[torch.Tensor] = []  # Each prefix residual is (F_chunk,P,768).
    # Match precompute.py's eight-frame chunks without importing its generic
    # module name: M4.1 and M6.3 both have a standalone precompute.py.
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        for chunk in half.split(8):
            inputs: NaFlexVisionInputs = cast(
                NaFlexVisionInputs, vision_inputs_from_uint8(chunk, "naflex")
            )
            chunks.append(teacher.vision(inputs).hidden.float().cpu())
    hidden: torch.Tensor = torch.cat(chunks, dim=0)  # (F,P,768)
    return FrozenFeatures(hidden, torch.ones(hidden.shape[:2], dtype=torch.bool))


def text_prefix(
    teacher: FreshTeacher, question: str, device: torch.device
) -> FrozenFeatures:
    """Match cached independent text chunks, preserving EOS and FP32 residuals.

    Args:
        teacher (FreshTeacher): Original frozen text prefix and tokenizer.
        question (str): Complete source question with ordered choices.
        device (torch.device): Worker-local GPU.
    Returns:
        FrozenFeatures: Transient CPU states ``(T,1152)`` and valid-token mask.
    """
    assert teacher.text is not None and teacher.tokenizer is not None
    ids, mask = tokenize_prompt(teacher.tokenizer, question)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        encoded: TextFeatures = encode_chunked_text(
            teacher.text, ids.unsqueeze(0).to(device), mask.unsqueeze(0).to(device)
        )
    return FrozenFeatures(
        encoded.hidden[0].float().cpu(), encoded.attention_mask[0].cpu()
    )


def _sampled_frame_clock(
    plan: FreshPlan, row: PlanRow, decoded: DecodedFrameIndexVideo
) -> FrameClock:
    """Preserve a bound training clock or use the existing runtime clock policy.

    Args:
        plan (FreshPlan): May bind exact per-example clock_provenance.
        row (PlanRow): Expected physical media and sampled source indices.
        decoded (DecodedFrameIndexVideo): Actual pixel/index decoder observations.
    Returns:
        FrameClock: Exact RoPE/temporal-projection clock and saved provenance.
    Raises:
        RuntimeError: Bound clock no longer describes the decoded sampled frames.
    """
    clocks: dict[str, dict[str, object]] | None = cast(
        dict[str, dict[str, object]] | None, plan.payload.get("clock_provenance")
    )
    if clocks is not None:
        saved: dict[str, object] = clocks[row.example_id]
        indices: tuple[int, ...] = tuple(
            cast(list[int], saved["sampled_source_frame_indices"])
        )
        timestamps: tuple[float, ...] = tuple(
            cast(list[float], saved["timestamps_seconds"])
        )
        if (
            saved["media_sha256"] != row.media_sha256
            or saved["source_frame_count"] != decoded.source_frame_count
            or decoded.source_frame_count != row.source_frame_count
            or indices != row.frame_indices
            or len(timestamps) != len(indices)
        ):
            raise RuntimeError(
                "bound training clock differs from decoded frame indices/count"
            )
        return FrameClock(
            row.media_sha256,
            cast(str, saved["decoder_identity"]),
            cast(str, saved["library_identity"]),
            decoded.source_frame_count,
            cast(float, saved["source_fps"]),
            indices,
            timestamps,
            cast(str, saved["projection_version"]),
        )
    timestamps = decoded.timestamps_seconds or tuple(
        index / decoded.source_fps for index in row.frame_indices
    )
    library: str = "decord" if decoded.timestamps_seconds is not None else "av"
    return FrameClock(
        row.media_sha256,
        decoded.decoder_identity,
        f"{library}:{importlib.metadata.version(library)}",
        decoded.source_frame_count,
        decoded.source_fps,
        row.frame_indices,
        timestamps,
        (
            PTS_PROJECTION_VERSION
            if decoded.timestamps_seconds is not None
            else PROJECTION_VERSION
        ),
    )


def execute_fresh(
    plan: FreshPlan,
    part_id: int,
    device: torch.device,
    staging_root: Path,
    logger: logging.Logger,
    *,
    get_teacher: Callable[[], FreshTeacher] | None = None,
    get_runtime: Callable[[], Any] | None = None,
    get_features: (
        Callable[[str, FrozenFeatures | None], tuple[FrozenFeatures, FrozenFeatures]]
        | None
    ) = None,
    progress_offset: int = 0,
    progress_total: int | None = None,
) -> int:
    """Decode once per video geometry and verify cheapest masks with one Qwen load.

    Args:
        plan (FreshPlan): Authenticated fresh assignments.
        part_id (int): Independent GPU's assignment.
        device (torch.device): Worker-local GPU; CPU only in checks.
        staging_root (Path): Owned local temporary directory.
        logger (logging.Logger): File-backed progress logger.
        get_teacher (Callable[[], FreshTeacher] | None): Optional test injection.
        get_runtime (Callable[[], Any] | None): Optional dynamic runtime injection.
        get_features (Callable | None): Read original prefixes by example ID,
            reusing the current video's vision features when provided. Neither
            frozen tower is loaded or executed when this callback is supplied.
        progress_offset (int): Completed rows in earlier groups of this job.
        progress_total (int | None): Total rows across job groups; defaults to
            this assignment's count.
    Returns:
        int: Assigned count including authenticated resume hits.
    """
    rows: tuple[PlanRow, ...] = plan.worker_rows(part_id)
    pending: tuple[PlanRow, ...] = tuple(
        row for row in rows if load_result(plan, row) is None
    )
    completed: int = len(rows) - len(pending)
    total: int = len(rows) if progress_total is None else progress_total
    report(
        100 * (progress_offset + completed) / total if total else 100,
        progress_total=(progress_offset + completed, total),
    )
    if not pending:
        return completed
    pruner_logits: tuple[Path, dict[str, str]] | None = _pruner_logits(plan)
    teacher: FreshTeacher | None = None
    if pruner_logits is None:
        teacher = (
            get_teacher()
            if get_teacher is not None
            else load_teacher(plan, device, cached=get_features is not None)
        )
    runtime: Any = (
        get_runtime()
        if get_runtime is not None
        else legacy_runtime_module().load_runtime(device)
    )
    groups: dict[str, list[PlanRow]] = {}
    for row in pending:
        groups.setdefault(row.source_group, []).append(row)
    overrides: Mapping[str, list[list[float]]] | None = cast(
        Mapping[str, list[list[float]]] | None, plan.payload.get("temporal_override")
    )
    for group in groups.values():
        locators: dict[str, MediaLocator] = {
            row.media_sha256: MediaLocator(
                **cast(dict[str, Any], json.loads(row.media_locator_json))
            )
            for row in group
        }
        with tempfile.TemporaryDirectory(prefix="m65_fresh_", dir=staging_root) as tmp:
            staged: dict[str, Path] = stage_media(locators, Path(tmp))
            by_media: dict[str, list[PlanRow]] = {}
            for row in group:
                by_media.setdefault(row.media_sha256, []).append(row)
            for media_rows in by_media.values():
                # Only one physical video's geometry variants stay live at a time.
                cache: dict[tuple[tuple[int, ...], int, int], tuple[Any, ...]] = {}
                for row in media_rows:
                    key: tuple[tuple[int, ...], int, int] = (
                        row.frame_indices,
                        row.fit_height,
                        row.fit_width,
                    )
                    cached: tuple[Any, ...] | None = cache.get(key)
                    cached_features: tuple[FrozenFeatures, FrozenFeatures] | None = (
                        get_features(
                            row.example_id, None if cached is None else cached[2]
                        )
                        if pruner_logits is None and get_features is not None
                        else None
                    )
                    if cached is None:
                        decoded: torch.Tensor  # (F,3,H_native,W_native), CPU uint8.
                        clock: DecodedFrameIndexVideo
                        decoded, clock = decode_frame_indices(
                            staged[row.media_sha256],
                            row.frame_indices,
                            expected_source_frame_count=row.source_frame_count,
                        )
                        if (clock.frame_height, clock.frame_width) != (
                            row.native_height,
                            row.native_width,
                        ):
                            raise RuntimeError(
                                "fresh decoded dimensions differ from the sampled geometry"
                            )
                        fitted: torch.Tensor = fit_frames(
                            decoded,
                            height=row.fit_height,
                            width=row.fit_width,
                            interpolation=row.fit_interpolation,
                        )  # (F,H,W,3)
                        frames: tuple[Image.Image, ...] = tuple(
                            Image.fromarray(frame.numpy()) for frame in fitted
                        )
                        vision: FrozenFeatures | None = (
                            None
                            if pruner_logits is not None
                            else (
                                cached_features[0]
                                if cached_features is not None
                                else vision_prefix(
                                    cast(FreshTeacher, teacher), fitted, device
                                )
                            )
                        )
                    else:
                        frames, clock, vision, coarse = cached
                    roster: Mapping[str, object] = plan.roster_rows[row.context_id]
                    prompt: Any = runtime.prepare(row, roster, frames, clock)
                    coarse: Any = (
                        runtime.prepare_coarse(prompt, frames)
                        if cached is None
                        else cached[3]
                    )
                    cache[key] = (frames, clock, vision, coarse)
                    frame_clock: FrameClock = _sampled_frame_clock(plan, row, clock)
                    timestamps: tuple[float, ...] = frame_clock.timestamps_seconds
                    temporal: torch.Tensor | None = None  # (C,), absent for replay.
                    if overrides is not None:
                        ranges: tuple[TemporalRange, ...] = tuple(
                            TemporalRange(start, end, str(index))
                            for index, (start, end) in enumerate(
                                overrides[row.example_id]
                            )
                        )
                        temporal = torch.tensor(
                            frames_to_cubes(outward_frame_mask(frame_clock, ranges))
                        )  # (C,)
                    if pruner_logits is not None:
                        logits: torch.Tensor = _load_pruner_logits(
                            pruner_logits, row
                        )  # (C,H,W)
                    else:
                        times: torch.Tensor = torch.tensor(
                            timestamps, dtype=torch.float32
                        )  # (F,)
                        live_teacher: FreshTeacher = cast(FreshTeacher, teacher)
                        logits = score_teacher(
                            live_teacher.model,
                            cast(FrozenFeatures, vision),
                            (
                                cached_features[1]
                                if cached_features is not None
                                else text_prefix(live_teacher, row.question, device)
                            ),
                            times,
                            row,
                            device,
                        )  # (C,H,W)
                    observations: list[QwenObservation] = []
                    evidence: dict[str, QwenObservation] = {}

                    def evaluate(mask: torch.Tensor) -> str:
                        """Memoize byte-identical masks without changing candidate order.

                        Args:
                            mask (torch.Tensor): CPU fine mask ``(C,H,W)``.
                        Returns:
                            str: Existing restricted-choice winning label.
                        """
                        from m6331.artifact import tensor_sha256

                        digest: str = tensor_sha256(mask)
                        if digest not in evidence:
                            evidence[digest] = runtime.answer(
                                prompt, mask, coarse, row, roster
                            )
                        observation: QwenObservation = evidence[digest]
                        observations.append(observation)
                        return observation.selected_label

                    result: SweepResult = select_mask(
                        logits,
                        evaluate,
                        cast(str, roster["gold_label"]),
                        temporal,
                        score_weighted=plan.payload.get("mask_policy")
                        == SCORE_WEIGHTED_POLICY,
                    )
                    publish_result(
                        plan,
                        row,
                        logits,
                        result,
                        temporal_mask=temporal,
                        observations=observations,
                        prompt_sha256=prompt.prompt_sha256,
                        coarse_tokens=coarse.token_count,
                        clock_provenance={
                            "media_sha256": row.media_sha256,
                            "source_frame_count": frame_clock.source_frame_count,
                            "source_fps": frame_clock.source_fps,
                            "sampled_source_frame_indices": list(row.frame_indices),
                            "timestamps_seconds": list(timestamps),
                            "decoder_identity": frame_clock.decoder_identity,
                            "library_identity": frame_clock.library_identity,
                            "projection_version": frame_clock.projection_version,
                        },
                    )
                    completed += 1
                    logger.info(
                        "context=%s attempts=%d winner=%s",
                        row.context_id,
                        len(result.attempts),
                        None if result.winner is None else result.winner.branch,
                    )
                    report(
                        100 * (progress_offset + completed) / total,
                        progress_total=(progress_offset + completed, total),
                    )
    return completed
