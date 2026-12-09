#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Generate only missing S1 spatial sweeps using existing prefixes and Qwen.

Every question retains all seven global top-k observations. Select the smaller
budget in the first adjacent correct pair; temporal reasoning never executes.
Shapes use F sampled frames, C=F/2 cubes, and H/W fine-patch grid dimensions.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import logging
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import Any, cast

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exprs/M6.5"))
import m65  # noqa: E402,F401 -- native standalone experiment bootstrap.
import numpy as np  # noqa: E402
import torch  # noqa: E402
from m6331 import PlanRow  # noqa: E402
from m6331.artifact import tensor_sha256  # noqa: E402
from m6332.artifact import _answer_evidence, QWEN_PROTOCOL  # noqa: E402
from m6332.selection import KEEP_FRACTIONS  # noqa: E402
from m634.features import FrozenFeatures, FrozenFeatureStore  # noqa: E402
from m634.hash_utils import file_sha256  # noqa: E402
from m634.json_utils import canonical_json  # noqa: E402
from m634.publication import (  # noqa: E402
    publish_create_only_bytes,
    publish_create_only_json,
)
from m634.spatial_only import load_spatial_only_pruner, SpatialOnlyPruner  # noqa: E402
from m65.artifact import binding, load_feature_store, read_bound_json  # noqa: E402
from m65.selection import Candidate, make_candidates  # noqa: E402
from m65.worker import legacy_runtime_module, score_teacher  # noqa: E402
from m721.inference.context import stage_media  # noqa: E402
from m721.inference.prompt import (  # noqa: E402
    prepare_prompt,
    PreparedPrompt,
    PreparedVideo,
)
from m721.plan.types import MediaLocator  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report  # noqa: E402
from stove.slurm import atomic_write_text, verify_source_snapshot  # noqa: E402
from stove.temporal_pruner._separate_product import (  # noqa: E402
    probability_product_logits,
)
from stove.temporal_pruner._temporal_only import TemporalOnlyPruner  # noqa: E402
from torch import nn  # noqa: E402

# Same verifier, with exact inherited pair timestamps printed in its prompt.
PROTOCOL: dict[str, object] = {
    **QWEN_PROTOCOL,
    "printed_timestamps": "exact_sampled_pair_mean",
    "mask_policy": "spatial_global_topk",
}
# V2 changes only the score source; Qwen and seven-k mask construction stay fixed.
JOINT_PROTOCOL: dict[str, object] = {
    **QWEN_PROTOCOL,
    "printed_timestamps": "exact_sampled_pair_mean",
    "mask_policy": "spatial_temporal_probability_product_global_topk",
}
# Two neighboring entries in this seven-k grid, not a new k+0.1 evaluation.
SELECTION: str = "first_adjacent_correct_pair_keep_smaller"


def _padding_module() -> ModuleType:
    """Reuse M6.11's source-index decoder and clock validation.

    Returns:
        ModuleType: Existing standalone padding worker, without model loading.
    """
    name: str = "m613_padding_reuse"
    if name not in sys.modules:
        spec: ModuleSpec | None = importlib.util.spec_from_file_location(
            name, ROOT / "exprs/M6.11/padding_labels.py"
        )
        assert spec is not None and spec.loader is not None
        module: ModuleType = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _experiment_module(name: str, path: Path) -> ModuleType:
    """Load one standalone experiment module under a collision-free name.

    Args:
        name (str): Unique module registry name.
        path (Path): Python source file to load.
    Returns:
        ModuleType: Loaded module.
    """
    if name not in sys.modules:
        spec: ModuleSpec | None = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module: ModuleType = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _load_joint_model(
    plan: Mapping[str, object], device: torch.device
) -> TemporalOnlyPruner:
    """Restore M6.11 E4 once for cached-summary temporal scoring.

    Args:
        plan (Mapping[str, object]): V2 plan with training-plan/checkpoint bindings.
        device (torch.device): Isolated worker GPU.
    Returns:
        TemporalOnlyPruner: Frozen temporal model in evaluation mode.
    Raises:
        RuntimeError: Training-plan or checkpoint bytes differ from the plan.
    """
    training: dict[str, object] = binding(plan, "temporal_training_plan")
    checkpoint: dict[str, object] = binding(plan, "temporal_checkpoint")
    training_path: Path = Path(cast(str, training["path"]))
    checkpoint_path: Path = Path(cast(str, checkpoint["path"]))
    if (
        file_sha256(training_path) != training["sha256"]
        or file_sha256(checkpoint_path / "model.safetensors")
        != checkpoint["model_sha256"]
    ):
        raise RuntimeError("M6.11 temporal checkpoint identity differs")
    validator: ModuleType = _experiment_module(
        "m613_v2_m611_validator", ROOT / "exprs/M6.11/validate.py"
    )
    restored: nn.Module = validator.restore_module(
        read_bound_json(training_path, cast(str, training["sha256"])), checkpoint_path
    )
    model: TemporalOnlyPruner = cast(
        TemporalOnlyPruner, restored.get_submodule("model")
    )
    return model.to(device).requires_grad_(False).eval()


def _product_grid_logits(spatial: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
    """Combine ``(C,H,W)`` spatial logits with adjacent ``(F,)`` frame logits.

    Args:
        spatial (torch.Tensor): Raw spatial grid logits ``(C,H,W)``.
        frame (torch.Tensor): Raw temporal logits ``(F=2C,)``.
    Returns:
        torch.Tensor: Product logits on the original ``(C,H,W)`` grid.
    """
    cube: torch.Tensor = frame.reshape(-1, 2).mean(-1)  # (C,)
    flattened: torch.Tensor = spatial.flatten(1).unsqueeze(0)  # (1,C,P)
    joint: torch.Tensor = probability_product_logits(  # (1,C,P)
        flattened, cube.reshape(1, -1, 1)
    )
    return joint.reshape_as(spatial)


def _joint_logits(
    plan: Mapping[str, object],
    record: Mapping[str, object],
    model: TemporalOnlyPruner,
    device: torch.device,
) -> torch.Tensor:
    """Multiply saved spatial probabilities by cached-summary temporal scores.

    Args:
        plan (Mapping[str, object]): V2 plan binding both summary-cache roots.
        record (Mapping[str, object]): One exact example and spatial-logit pointer.
        model (TemporalOnlyPruner): Frozen restored M6.11 E4 model.
        device (torch.device): Isolated worker GPU.
    Returns:
        torch.Tensor: CPU FP32 joint logits ``(C,H,W)``.
    Raises:
        RuntimeError: Spatial or summary tensors differ from their planned geometry.
    """
    spatial_ref: Mapping[str, object] = cast(
        Mapping[str, object], record["spatial_logits"]
    )
    spatial_path: Path = Path(cast(str, spatial_ref["path"]))
    expected_sha: object = spatial_ref.get("sha256")
    if expected_sha is not None and file_sha256(spatial_path) != expected_sha:
        raise RuntimeError("saved spatial logits differ from the V2 plan")
    with safe_open(spatial_path, framework="pt", device="cpu") as reader:
        spatial: torch.Tensor = reader.get_tensor(  # (C,H,W), FP32.
            cast(str, spatial_ref["key"])
        )
    entry: Mapping[str, object] = cast(Mapping[str, object], record["example"])
    row: Mapping[str, object] = cast(Mapping[str, object], entry["row"])
    expected_shape: tuple[int, int, int] = (
        cast(int, row["cube_count"]),
        cast(int, row["grid_height"]),
        cast(int, row["grid_width"]),
    )
    if spatial.dtype != torch.float32 or tuple(spatial.shape) != expected_shape:
        raise RuntimeError("saved spatial logits have different geometry")
    cache_ref: Mapping[str, object] = cast(
        Mapping[str, object], record["summary_cache"]
    )
    cache: ModuleType = _experiment_module(
        "m613_v2_summary_cache", ROOT / "exprs/M6.11/summary_cache.py"
    )
    tensors: dict[str, torch.Tensor] = cache.read_record(  # Native unbatched prefixes.
        Path(cast(str, cache_ref["root"])),
        cast(str, record["example_id"]),
        cast(str, cache_ref["binding_sha256"]),
    )
    values: dict[str, torch.Tensor] = {  # Each prefix gains leading B=1.
        name: tensor.unsqueeze(0).to(device) for name, tensor in tensors.items()
    }
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        frame: torch.Tensor = model.forward_summaries(  # (1,F).
            values["summaries"],
            values["text"],
            values["timestamps"],
            values["valid_frame_mask"],
            values["text_mask"],
        ).temporal_logits
        joint: torch.Tensor = _product_grid_logits(
            spatial.to(device), frame
        )  # (C,H,W).
    return joint.cpu()


def sweep_candidates(
    logits: torch.Tensor,
    gold: str,
    evaluate: Callable[[Candidate], Mapping[str, object]],
    *,
    previous: Sequence[Mapping[str, object]] = (),
    on_attempt: Callable[[list[dict[str, object]]], None] | None = None,
) -> tuple[list[dict[str, object]], int | None]:
    """Retain every k observation and select the first two consecutive successes.

    Args:
        logits (torch.Tensor): Finite CPU FP32 teacher logits ``(C,H,W)``.
        gold (str): Correct restricted-choice answer label.
        evaluate (Callable): Native Qwen answer evidence for one spatial candidate.
        previous (Sequence[Mapping]): Matching resumable evaluated prefix.
        on_attempt (Callable | None): Atomically persist the evaluated prefix.
    Returns:
        tuple: All seven attempts and smaller-budget winning index, or None.
    Raises:
        RuntimeError: Saved masks, sweep length or correctness contradict inputs.
    """
    candidates: tuple[Candidate, ...] = make_candidates(logits)
    if len(previous) > len(candidates):
        raise RuntimeError("saved spatial sweep exceeds its seven candidates")
    attempts: list[dict[str, object]] = []
    evidence: dict[str, dict[str, object]] = {}
    for index, candidate in enumerate(candidates):
        packed: np.ndarray = np.packbits(  # ((C*H*W+7)//8,), little-endian.
            candidate.mask.numpy().reshape(-1), bitorder="little"
        )
        metadata: dict[str, object] = {
            "keep_fraction": candidate.keep_fraction,
            "keep_ratio": candidate.keep_ratio,
            "fine_kept_tokens": candidate.fine_kept_tokens,
            "mask_sha256": tensor_sha256(candidate.mask),
            "mask_shape": list(candidate.mask.shape),
            "mask_bits_base64": base64.b64encode(packed.tobytes()).decode("ascii"),
        }
        mask_sha: str = cast(str, metadata["mask_sha256"])
        observation: dict[str, object]
        if index < len(previous):
            old: Mapping[str, object] = previous[index]
            if any(old.get(key) != value for key, value in metadata.items()):
                raise RuntimeError("saved spatial candidate mask changed")
            observation = dict(cast(Mapping[str, object], old["observation"]))
        else:
            observation = evidence.get(mask_sha) or dict(evaluate(candidate))
        if not isinstance(observation.get("selected_label"), str) or observation.get(
            "correct"
        ) is not (observation["selected_label"] == gold):
            raise RuntimeError("spatial Qwen evidence contradicts gold correctness")
        evidence[mask_sha] = observation
        attempts.append({**metadata, "observation": observation})
        if on_attempt is not None:
            on_attempt(attempts)
    selected: int | None = next(
        (
            index
            for index in range(len(attempts) - 1)
            if cast(Mapping[str, object], attempts[index]["observation"])["correct"]
            and cast(Mapping[str, object], attempts[index + 1]["observation"])[
                "correct"
            ]
        ),
        None,
    )
    return attempts, selected


def _sample_directory(output: Path, example_id: str) -> Path:
    """Resolve arbitrary source identifiers outside filesystem path syntax.

    Args:
        output (Path): New M6.13 artifact root.
        example_id (str): Exact geometry-specific source identifier.
    Returns:
        Path: Deterministic independent sample directory.
    """
    return output / "samples" / hashlib.sha256(example_id.encode()).hexdigest()


def _read_progress(
    path: Path, identity: Mapping[str, object]
) -> dict[str, object] | None:
    """Read an atomic result or evaluated prefix bound to the exact inputs.

    Args:
        path (Path): Completed or partial sample record.
        identity (Mapping): Expected input and teacher identity.
    Returns:
        dict | None: Matching saved progress, or absent.
    Raises:
        RuntimeError: Saved progress belongs to another input.
    """
    if not path.exists():
        return None
    saved: dict[str, object] = read_bound_json(path, file_sha256(path))
    if any(saved.get(key) != value for key, value in identity.items()):
        raise RuntimeError("resumed spatial sample has different inputs")
    return saved


def execute_worker(plan: Mapping[str, object], part_id: int) -> int:
    """Run one video-grouped GPU bucket with lazy prefix and per-attempt resume.

    Args:
        plan (Mapping): Authenticated S1 teacher, exact input records and buckets.
        part_id (int): Disjoint balanced bucket index.
    Returns:
        int: Completed assigned examples, including existing matching results.
    Raises:
        RuntimeError: GPU, decoder, cache, prompt or resumable evidence differs.
    """
    if torch.cuda.device_count() != 1:
        raise RuntimeError("spatial mask worker requires one isolated CUDA GPU")
    device: torch.device = torch.device("cuda", 0)
    output: Path = Path(cast(str, plan["output_dir"]))
    joint_mode: bool = plan.get("schema_version") == "m613-v2-joint-plan-v1"
    score_source: dict[str, object] = (
        binding(plan, "temporal_checkpoint")
        if joint_mode
        else binding(plan, "source_export")
    )
    protocol: dict[str, object] = JOINT_PROTOCOL if joint_mode else PROTOCOL
    records: list[dict[str, object]] = cast(list[dict[str, object]], plan["records"])
    indices: list[int] = cast(list[list[int]], plan["buckets"])[part_id]
    pending: list[
        tuple[dict[str, object], PlanRow, dict[str, object], dict[str, object]]
    ] = []
    completed: int = 0
    for index in indices:
        record: dict[str, object] = records[index]
        entry: dict[str, object] = cast(dict[str, object], record["example"])
        row: PlanRow = PlanRow.from_dict(cast(Mapping[str, object], entry["row"]))
        roster: Mapping[str, object] = cast(Mapping[str, object], entry["roster_row"])
        choices: Sequence[str] = cast(Sequence[str], roster["choice_texts"])
        if not choices or any(
            not choice or choice not in row.question for choice in choices
        ):
            # Changing this prompt would also invalidate the frozen text prefix.
            raise RuntimeError(
                "spatial scorer/Qwen prompt must retain all answer choices"
            )
        identity: dict[str, object] = {
            "schema_version": (
                "m613-v2-joint-result-v1"
                if joint_mode
                else "m613-spatial-gap-result-v1"
            ),
            "example_id": row.example_id,
            "context_id": row.context_id,
            "split": record["split"],
            "binding_sha256": hashlib.sha256(
                canonical_json(
                    {
                        "example": entry,
                        "score_source": score_source,
                        "spatial_logits": record.get("spatial_logits"),
                        "summary_cache": record.get("summary_cache"),
                        "qwen": protocol,
                    }
                    if joint_mode
                    else {"example": entry, "teacher": score_source, "qwen": protocol}
                ).encode()
            ).hexdigest(),
        }
        result: dict[str, object] | None = _read_progress(
            _sample_directory(output, row.example_id) / "result.json", identity
        )
        if result is None:
            pending.append((entry, row, identity, record))
        elif result.get("complete") is not True:
            raise RuntimeError("published spatial result is incomplete")
        else:
            completed += 1
    total: int = len(indices)
    report(100 * completed / max(1, total), progress_total=(completed, total))
    if not pending:
        return completed
    padding: ModuleType = _padding_module()
    grouped: dict[
        tuple[object, ...],
        list[tuple[dict[str, object], PlanRow, dict[str, object], dict[str, object]]],
    ] = {}
    for entry, row, identity, record in pending:
        grouped.setdefault(
            (
                row.media_sha256,
                row.frame_indices,
                row.fit_height,
                row.fit_width,
                row.fit_interpolation,
                tuple(
                    cast(
                        Sequence[float],
                        cast(Mapping[str, object], entry["clock_provenance"])[
                            "timestamps_seconds"
                        ],
                    )
                ),
            ),
            [],
        ).append((entry, row, identity, record))
    spatial_model: SpatialOnlyPruner | None = None
    temporal_model: TemporalOnlyPruner | None = None
    if joint_mode:
        temporal_model = _load_joint_model(plan, device)
    else:
        spatial_model = (
            load_spatial_only_pruner(
                Path(cast(str, score_source["path"])),
                expected_contract_sha256=cast(str, score_source["contract_sha256"]),
                device=device,
                vision_prefix_depth=6,
                assume_no_patch_padding=True,
            )
            .requires_grad_(False)
            .eval()
        )
    runtime: Any = legacy_runtime_module().load_runtime(
        device
    )  # Native dynamic Qwen wrapper.
    stores: dict[str, FrozenFeatureStore] = {}
    log: logging.Logger = logging.getLogger("m613.spatial_masks")
    for group in grouped.values():
        entry, first, _identity, _record = group[0]
        clock: Any = padding._clock(first, entry["clock_provenance"])
        example: Any = padding.PaddingExample(entry, first, clock, (), (), False, "")
        locator: MediaLocator = MediaLocator(**json.loads(first.media_locator_json))
        with tempfile.TemporaryDirectory(prefix="m613_spatial_") as temporary:
            staged: dict[str, Path] = stage_media(
                {first.media_sha256: locator}, Path(temporary)
            )
            frames, decoded = padding._decode_geometry(
                example, staged[first.media_sha256]
            )
        prepared_video: PreparedVideo | None = None
        coarse: Any = None  # Native Qwen reusable coarse context.
        vision: FrozenFeatures | None = None
        for entry, row, identity, record in group:
            directory: Path = _sample_directory(output, row.example_id)
            logits_name: str = "joint_logits" if joint_mode else "teacher_logits"
            logits_path: Path = directory / f"{logits_name}.safetensors"
            logit_identity: dict[str, str] = {
                "binding_sha256": cast(str, identity["binding_sha256"]),
                "example_id": row.example_id,
            }
            logits: torch.Tensor  # (C,H,W), FP32 scores in both objectives.
            logits: torch.Tensor  # (C,H,W), CPU FP32.
            if logits_path.exists():
                with safe_open(logits_path, framework="pt", device="cpu") as reader:
                    if reader.metadata() != logit_identity:
                        raise RuntimeError("saved spatial teacher identity changed")
                    logits = reader.get_tensor(logits_name)
            else:
                if joint_mode:
                    assert temporal_model is not None
                    logits = _joint_logits(plan, record, temporal_model, device)
                else:
                    assert spatial_model is not None
                    origin: Mapping[str, object] = cast(
                        Mapping[str, object], entry["cache_source"]
                    )
                    for kind in ("vision", "text"):
                        key: str = cast(str, binding(origin, f"{kind}_cache")["sha256"])
                        if key not in stores:
                            stores[key] = load_feature_store(origin, kind)
                    if vision is None:
                        vision = stores[
                            cast(str, binding(origin, "vision_cache")["sha256"])
                        ].get(row.example_id)
                    text: FrozenFeatures = stores[
                        cast(str, binding(origin, "text_cache")["sha256"])
                    ].get(row.example_id)
                    timestamps: torch.Tensor = torch.tensor(  # (F,), FP32 seconds.
                        cast(Mapping[str, object], entry["clock_provenance"])[
                            "timestamps_seconds"
                        ],
                        dtype=torch.float32,
                    )
                    logits = score_teacher(
                        spatial_model, vision, text, timestamps, row, device
                    )
                publish_create_only_bytes(
                    logits_path,
                    save({logits_name: logits}, metadata=logit_identity),
                    label=f"M6.13 {logits_name.replace('_', ' ')}",
                )
            if logits.dtype != torch.float32 or tuple(logits.shape) != (
                row.cube_count,
                row.grid_height,
                row.grid_width,
            ):
                raise RuntimeError("spatial teacher logits have different geometry")
            roster: Mapping[str, object] = cast(
                Mapping[str, object], entry["roster_row"]
            )
            prompt: PreparedPrompt = prepare_prompt(
                runtime.processor,
                im_end_id=runtime.im_end_id,
                frames=frames,
                question=row.question,
                gold_label=cast(str, roster["gold_label"]),
                choice_labels=cast(Sequence[str], roster["choice_labels"]),
                sample_id=row.context_id,
                source_frame_count=decoded.source_frame_count,
                source_fps=decoded.source_fps,
                frame_indices=row.frame_indices,
                device=device,
                prepared_video=prepared_video,
                frame_timestamps_seconds=clock.timestamps_seconds,
            )
            prepared_video = prompt.prepared_video
            if tuple(prompt.verifier_input.grid_thw[0].tolist()) != (
                row.cube_count,
                2 * row.grid_height,
                2 * row.grid_width,
            ):
                raise RuntimeError("Qwen preprocessing changed the planned fine grid")
            if coarse is None:
                coarse = runtime.prepare_coarse(prompt, frames)
            identity = {
                **identity,
                "prompt_sha256": prompt.prompt_sha256,
                (
                    "mask_logits_sha256" if joint_mode else "teacher_logits_sha256"
                ): tensor_sha256(logits),
            }
            partial: Path = directory / "partial.json"
            previous: dict[str, object] | None = _read_progress(partial, identity)

            def evaluate(candidate: Candidate) -> Mapping[str, object]:
                """Reuse native Qwen answer statistics without extra reference calls.

                Args:
                    candidate (Candidate): Spatial fine mask ``(C,H,W)``.
                Returns:
                    Mapping: Existing correctness, probability and token statistics.
                """
                return _answer_evidence(
                    runtime.answer(prompt, candidate.mask, coarse, row, roster),
                    tuple(cast(Sequence[str], roster["choice_labels"])),
                    cast(str, roster["gold_label"]),
                )

            def save_partial(attempts: list[dict[str, object]]) -> None:
                """Persist every completed candidate before evaluating another.

                Args:
                    attempts (list[dict]): Complete evaluated prefix.
                Returns:
                    None.
                """
                atomic_write_text(
                    partial, canonical_json({**identity, "attempts": attempts}) + "\n"
                )
                log.info(
                    "context=%s k=%s correct=%s",
                    row.context_id,
                    attempts[-1]["keep_fraction"],
                    cast(Mapping[str, object], attempts[-1]["observation"])["correct"],
                )
                report(
                    100 * (completed + 0.9 * len(attempts) / 7) / max(1, total),
                    progress_total=(completed, total),
                )

            attempts, selected = sweep_candidates(
                logits,
                cast(str, roster["gold_label"]),
                evaluate,
                previous=(
                    cast(Sequence[Mapping[str, object]], previous["attempts"])
                    if previous
                    else ()
                ),
                on_attempt=save_partial,
            )
            logits_reference: dict[str, object] = {
                "path": str(logits_path),
                "sha256": file_sha256(logits_path),
            }
            publish_create_only_json(
                directory / "result.json",
                {
                    **identity,
                    "complete": True,
                    "outcome": "success" if selected is not None else "no_stable_pair",
                    "selection_policy": SELECTION,
                    (
                        "mask_logits" if joint_mode else "teacher_logits"
                    ): logits_reference,
                    "grid_shape": list(logits.shape),
                    "attempts": attempts,
                    "selected": selected,
                    "selected_fraction": (
                        attempts[selected]["keep_fraction"]
                        if selected is not None
                        else None
                    ),
                },
                label="M6.13 complete spatial preference sweep",
            )
            completed += 1
            report(100 * completed / max(1, total), progress_total=(completed, total))
    return completed


def main(argv: Sequence[str] | None = None) -> int:
    """Authenticate the source and fixed seven-k plan before GPU execution.

    Args:
        argv (Sequence[str] | None): Explicit arguments or the process command line.
    Returns:
        int: Zero after the assigned bucket completes.
    Raises:
        RuntimeError: Source, sweep, selection or output identity differs.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--part-id", type=int, required=True)
    args: argparse.Namespace = parser.parse_args(argv)
    plan: dict[str, object] = read_bound_json(args.plan, args.plan_sha256)
    schema: object = plan.get("schema_version")
    expected_protocol: dict[str, object] = (
        JOINT_PROTOCOL if schema == "m613-v2-joint-plan-v1" else PROTOCOL
    )
    if (
        schema not in ("m613-spatial-gap-plan-v1", "m613-v2-joint-plan-v1")
        or plan.get("keep_fractions") != list(KEEP_FRACTIONS)
        or plan.get("selection") != SELECTION
        or plan.get("qwen") != expected_protocol
        or not Path(cast(str, plan["output_dir"])).is_absolute()
    ):
        raise RuntimeError("spatial preference plan differs from its fixed protocol")
    verify_source_snapshot(
        ROOT, expected_manifest_sha256=cast(str, plan["source_manifest_sha256"])
    )
    output: Path = Path(cast(str, plan["output_dir"]))
    output.mkdir(parents=True, exist_ok=True)
    setup_logger("m613.spatial_masks", output / "logs" / f"part_{args.part_id:03d}.log")
    execute_worker(plan, args.part_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
