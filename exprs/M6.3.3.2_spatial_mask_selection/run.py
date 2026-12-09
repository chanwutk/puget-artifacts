#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Plan, select, or aggregate Qwen-verified spatial masks from cached scores."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from PIL import Image

# These neighboring experiments expose standalone packages rather than installs.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
SCRIPT_DIR: Path = Path(__file__).resolve().parent
for import_root in (
    REPO_ROOT,
    SCRIPT_DIR,
    REPO_ROOT / "exprs" / "M2.4_rl_budget_accuracy",
    REPO_ROOT / "exprs" / "M6.3.3.1_spatial_label_cache",
    REPO_ROOT / "exprs" / "M7.2.1_dpo_masks",
):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m242.verifier import CoarseContext, LocalVerifier  # noqa: E402
from m6331 import iter_scores, PlanRow, SpatialScoreRecord  # noqa: E402
from m6331.scoring import fit_frames  # noqa: E402
from m6332 import (  # noqa: E402
    finalize,
    load_plan,
    load_result,
    publish_plan,
    publish_result,
    select_mask,
    SelectionPlan,
    SweepResult,
)
from m721.contract import CONTRACT  # noqa: E402
from m721.inference.context import stage_media  # noqa: E402
from m721.inference.prompt import prepare_prompt, PreparedPrompt  # noqa: E402
from m721.inference.qwen import QwenLabeler  # noqa: E402
from m721.inference.state import QwenObservation  # noqa: E402
from m721.plan.types import MediaLocator  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.paths import logs_dir  # noqa: E402
from stove.progress import job_ref, report  # noqa: E402
from stove.video_utils.frame_indices import (  # noqa: E402
    decode_frame_indices,
    DecodedFrameIndexVideo,
)
from training.data.distill_dataset import _configure_processor_noop  # noqa: E402


@dataclass(frozen=True)
class QwenRuntime:
    """One frozen Qwen model and processor reused throughout a GPU worker.

    Attributes:
        device (torch.device): Worker-local CUDA device.
        processor (Any): Dynamically resolved Hugging Face multimodal processor.
        im_end_id (int): Chat-terminal token ID.
        labeler (QwenLabeler): M7.2.1 restricted-choice scoring adapter.
    """

    device: torch.device
    processor: Any
    im_end_id: int
    labeler: QwenLabeler

    def prepare(
        self,
        row: PlanRow,
        roster_row: Mapping[str, object],
        frames: tuple[Image.Image, ...],
        clock: DecodedFrameIndexVideo,
    ) -> PreparedPrompt:
        """Prepare one question once, keeping its pixels for every k attempt.

        Args:
            row (PlanRow): Exact half-view geometry and source indices.
            roster_row (Mapping[str, object]): Authenticated question and choices.
            frames (tuple[Image.Image, ...]): Shared fitted RGB frames.
            clock (DecodedFrameIndexVideo): Authenticated decoder clock.

        Returns:
            PreparedPrompt: Device tensors and choice IDs reused across masks.

        Raises:
            RuntimeError: Qwen preprocessing changes the planned fine grid.
        """
        prompt: PreparedPrompt = prepare_prompt(
            self.processor,
            im_end_id=self.im_end_id,
            frames=frames,
            question=row.question,
            gold_label=cast(str, roster_row["gold_label"]),
            choice_labels=cast(Sequence[str], roster_row["choice_labels"]),
            sample_id=row.context_id,
            source_frame_count=clock.source_frame_count,
            source_fps=clock.source_fps,
            frame_indices=row.frame_indices,
            device=self.device,
        )
        expected_grid: tuple[int, int, int] = (
            row.cube_count,
            2 * row.grid_height,
            2 * row.grid_width,
        )
        actual_grid: tuple[int, ...] = tuple(
            int(value) for value in prompt.verifier_input.grid_thw[0].tolist()
        )
        if actual_grid != expected_grid:
            raise RuntimeError(f"Qwen grid {actual_grid} differs from {expected_grid}")
        return prompt

    def prepare_coarse(
        self, prompt: PreparedPrompt, frames: tuple[Image.Image, ...]
    ) -> CoarseContext:
        """Encode the always-kept m=2 tier once for each frame geometry.

        Args:
            prompt (PreparedPrompt): Any question using these frames.
            frames (tuple[Image.Image, ...]): Shared fitted video frames.

        Returns:
            CoarseContext: Encoded coarse tokens reusable across questions/k.
        """
        return self.labeler.prepare_coarse(prompt.verifier_input, frames)

    def answer(
        self,
        prompt: PreparedPrompt,
        mask: torch.Tensor,
        coarse: CoarseContext,
        row: PlanRow,
        roster_row: Mapping[str, object],
    ) -> QwenObservation:
        """Return existing MCQA evidence for one fine mask without another pass.

        Args:
            prompt (PreparedPrompt): Question tensors reused across k.
            mask (torch.Tensor): CPU Boolean fine mask ``(L,gh,gw)``.
            coarse (CoarseContext): Always-kept m=2 tokens.
            row (PlanRow): Exact context identity.
            roster_row (Mapping[str, object]): Gold and ordered choice labels.

        Returns:
            QwenObservation: Winning choice and already computed answer statistics.
        """
        return self.labeler.observe(
            prompt.verifier_input,
            mask.to(self.device),
            coarse,
            evaluation_id=row.example_id,
            option_labels=tuple(cast(Sequence[str], roster_row["choice_labels"])),
            option_token_ids=prompt.option_token_ids,
            gold_label=cast(str, roster_row["gold_label"]),
        )


def load_runtime(device: torch.device) -> QwenRuntime:
    """Load pinned Qwen3.5-9B once without loading any spatial teacher.

    Args:
        device (torch.device): The worker's SLURM CUDA device.

    Returns:
        QwenRuntime: Frozen, eval-mode Qwen with the existing multires packer.

    Raises:
        RuntimeError: CUDA, the local pinned model, or processor is unavailable.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("M6.3.3.2 selection requires a SLURM CUDA allocation")
    torch.cuda.set_device(device)
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    # Match M7.2.1 loading and answer scoring, without constructing M4.1.
    # https://huggingface.co/docs/transformers/main_classes/model#transformers.PreTrainedModel.from_pretrained
    processor: Any = AutoProcessor.from_pretrained(
        CONTRACT.qwen_model_id,
        revision=CONTRACT.qwen_revision,
        local_files_only=True,
    )
    _configure_processor_noop(processor, max_frames_hint=CONTRACT.max_frames)
    qwen: Any = Qwen3_5ForConditionalGeneration.from_pretrained(
        CONTRACT.qwen_model_id,
        revision=CONTRACT.qwen_revision,
        torch_dtype=torch.bfloat16,
        attn_implementation=CONTRACT.attention_implementation,
        local_files_only=True,
    )
    qwen_module: torch.nn.Module = cast(torch.nn.Module, qwen)
    qwen = qwen_module.to(device)
    qwen.requires_grad_(False)
    qwen.eval()
    qwen.config.use_cache = False
    qwen.config.text_config.use_cache = False
    im_end_id: object = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if type(im_end_id) is not int or im_end_id < 0:
        raise RuntimeError("Qwen processor lacks the chat-terminal token")
    verifier: LocalVerifier = LocalVerifier(
        qwen,
        int(qwen.config.video_token_id),
        max_visual_tokens=CONTRACT.max_visual_tokens,
        video_processor=processor.video_processor,
    )
    return QwenRuntime(
        device,
        processor,
        cast(int, im_end_id),
        QwenLabeler(verifier, processor.tokenizer),
    )


def _decode_video(
    row: PlanRow, score: SpatialScoreRecord, media_path: Path
) -> tuple[tuple[Image.Image, ...], DecodedFrameIndexVideo]:
    """Decode exact cached frame indices and reproduce the full fitted pixels.

    Args:
        row (PlanRow): Source identity and full-resolution Qwen geometry.
        score (SpatialScoreRecord): Teacher's authenticated frame/FPS metadata.
        media_path (Path): Authenticated local video staged by ``stage_media``.

    Returns:
        tuple[tuple[Image.Image, ...], DecodedFrameIndexVideo]: Fitted frames
        and the exact-index decoder clock.

    Raises:
        RuntimeError: Media geometry or clock differs from the cached scores.
    """
    decoded: torch.Tensor  # (F,3,H_native,W_native), CPU uint8
    clock: DecodedFrameIndexVideo
    decoded, clock = decode_frame_indices(
        media_path,
        row.frame_indices,
        expected_source_frame_count=row.source_frame_count,
    )
    timestamps: tuple[float, ...] = clock.timestamps_seconds or tuple(
        index / clock.source_fps for index in row.frame_indices
    )
    if (
        clock.source_frame_count != row.source_frame_count
        or (clock.frame_height, clock.frame_width)
        != (row.native_height, row.native_width)
        or not math.isclose(clock.source_fps, score.source_fps, rel_tol=1e-9)
        or timestamps != score.timestamps_seconds
        or score.frame_indices != row.frame_indices
        or score.grid_shape != (row.cube_count, row.grid_height, row.grid_width)
        or score.media_sha256 != row.media_sha256
    ):
        raise RuntimeError("decoded frame geometry/clock differs from cached scores")
    fitted: torch.Tensor = fit_frames(  # (F,H_fit,W_fit,3), CPU uint8
        decoded,
        height=row.fit_height,
        width=row.fit_width,
        interpolation=row.fit_interpolation,
    )
    frames: tuple[Image.Image, ...] = tuple(
        Image.fromarray(frame.numpy(), mode="RGB") for frame in fitted
    )
    return frames, clock


def execute_worker(
    plan: SelectionPlan,
    *,
    part_id: int,
    runtime: QwenRuntime,
    staging_root: Path,
    logger: logging.Logger,
) -> int:
    """Stage each archive once and persist first-success masks per sample.

    Args:
        plan (SelectionPlan): Authenticated immutable selection plan.
        part_id (int): Zero-based independent worker assignment.
        runtime (QwenRuntime): Frozen GPU model, injected by focused CPU tests.
        staging_root (Path): Caller-owned node-local temporary parent directory.
        logger (logging.Logger): File-backed worker logger.

    Returns:
        int: Number of assigned samples, including authenticated resume hits.

    Raises:
        RuntimeError: Source metadata, geometry, or score coverage differs.
    """
    rows: tuple[PlanRow, ...] = plan.worker_rows(part_id)
    pending: tuple[PlanRow, ...] = tuple(
        row
        for row in rows
        if load_result(plan, row, require_answer_evidence=True) is None
    )
    completed: int = len(rows) - len(pending)
    report(100.0 * completed / len(rows), progress_total=(completed, len(rows)))
    by_source: dict[str, list[PlanRow]] = {}
    for row in pending:
        by_source.setdefault(row.source_group, []).append(row)
    staging_root.mkdir(parents=True, exist_ok=True)
    for source_rows in by_source.values():
        rows_by_media: dict[str, list[PlanRow]] = {}
        locators: dict[str, MediaLocator] = {}
        for row in source_rows:
            rows_by_media.setdefault(row.media_sha256, []).append(row)
            locators.setdefault(
                row.media_sha256, MediaLocator(**json.loads(row.media_locator_json))
            )
        scores: dict[str, SpatialScoreRecord] = {
            score.example_id: score
            for score in iter_scores(
                plan.scores, (row.example_id for row in source_rows)
            )
        }
        # TemporaryDirectory owns only this archive's staged files, so resume
        # or exceptions never remove a caller-supplied broad staging directory.
        with tempfile.TemporaryDirectory(
            prefix="m6332_media_", dir=staging_root
        ) as tmp:
            staged: dict[str, Path] = stage_media(locators, Path(tmp))
            for media_sha256, media_rows in rows_by_media.items():
                frame_cache: dict[
                    tuple[tuple[int, ...], int, int, str],
                    tuple[
                        tuple[Image.Image, ...], DecodedFrameIndexVideo, CoarseContext
                    ],
                ] = {}
                for row in media_rows:
                    score: SpatialScoreRecord = scores[row.example_id]
                    roster_row: dict[str, object] = plan.roster_rows[row.context_id]
                    key: tuple[tuple[int, ...], int, int, str] = (
                        row.frame_indices,
                        row.fit_height,
                        row.fit_width,
                        row.fit_interpolation,
                    )
                    cached: (
                        tuple[
                            tuple[Image.Image, ...],
                            DecodedFrameIndexVideo,
                            CoarseContext,
                        ]
                        | None
                    ) = frame_cache.get(key)
                    if cached is None:
                        frames: tuple[Image.Image, ...]
                        clock: DecodedFrameIndexVideo
                        frames, clock = _decode_video(row, score, staged[media_sha256])
                    else:
                        frames, clock, _coarse = cached
                    prompt: PreparedPrompt = runtime.prepare(
                        row, roster_row, frames, clock
                    )
                    coarse: CoarseContext = (
                        runtime.prepare_coarse(prompt, frames)
                        if cached is None
                        else cached[2]
                    )
                    if cached is None:
                        frame_cache[key] = (frames, clock, coarse)

                    observations: list[QwenObservation] = []

                    def evaluate(mask: torch.Tensor) -> str:
                        """Score this question's next exact fine mask.

                        Args:
                            mask (torch.Tensor): CPU Boolean grid ``(L,gh,gw)``.

                        Returns:
                            str: Restricted-choice winning answer.
                        """
                        observation: QwenObservation = runtime.answer(
                            prompt, mask, coarse, row, roster_row
                        )
                        observations.append(observation)
                        return observation.selected_label

                    result: SweepResult = select_mask(
                        score.logits, evaluate, cast(str, roster_row["gold_label"])
                    )
                    destination: Path = publish_result(
                        plan,
                        row,
                        score,
                        result,
                        coarse_tokens=coarse.token_count,
                        prompt_sha256=prompt.prompt_sha256,
                        observations=observations,
                        decoder_clock=clock,
                    )
                    completed += 1
                    logger.info(
                        "selected context=%s fraction=%s attempts=%d result=%s",
                        row.context_id,
                        result.selected_fraction,
                        len(result.attempts),
                        destination,
                    )
                    report(
                        100.0 * completed / len(rows),
                        progress_total=(completed, len(rows)),
                    )
                # Encoded coarse context and fitted frames never outlive a video.
                frame_cache.clear()
    return completed


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the thin CPU controls and independent GPU worker invocation.

    Args:
        argv (Sequence[str] | None): Optional explicit argument vector.

    Returns:
        argparse.Namespace: Parsed command-specific arguments.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    commands: argparse._SubParsersAction[argparse.ArgumentParser] = (
        parser.add_subparsers(dest="command", required=True)
    )
    for command in ("plan", "worker", "finalize"):
        child: argparse.ArgumentParser = commands.add_parser(command)
        child.add_argument("--root", type=Path, required=True)
        child.add_argument("--log-file", type=Path)
        if command == "plan":
            child.add_argument("--spatial-completion", type=Path, required=True)
            child.add_argument("--spatial-completion-file-sha256")
            child.add_argument("--spatial-completion-sha256")
            child.add_argument("--spatial-plan-manifest-sha256")
            child.add_argument("--workers", type=int, required=True)
            child.add_argument("--max-contexts", type=int)
            child.add_argument("--source-snapshot-manifest-sha256", required=True)
        elif command == "worker":
            child.add_argument("--part-id", type=int, required=True)
            child.add_argument("--staging-root", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute one control-plane action or one restart-safe GPU worker.

    Args:
        argv (Sequence[str] | None): Optional explicit argument vector.

    Returns:
        int: Zero after valid publication or matching completed-work reuse.
    """
    args: argparse.Namespace = _parse_args(argv)
    log_file: Path = args.log_file or logs_dir("M6.3.3.2_spatial_mask_selection") / (
        f"{args.command}_{args.part_id if args.command == 'worker' else 'main'}_{job_ref()}.log"
    )
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = setup_logger("m6332", log_file, mode="a")
    if args.command == "plan":
        report(0.0)
        plan: SelectionPlan = publish_plan(
            args.root,
            spatial_completion_path=args.spatial_completion,
            spatial_completion_file_sha256=args.spatial_completion_file_sha256,
            spatial_completion_sha256=args.spatial_completion_sha256,
            spatial_plan_manifest_sha256=args.spatial_plan_manifest_sha256,
            workers=args.workers,
            max_contexts=args.max_contexts,
            source_snapshot_manifest_sha256=args.source_snapshot_manifest_sha256,
        )
        logger.info(
            "selection plan=%s contexts=%d workers=%d",
            plan.root,
            len(plan.rows),
            plan.worker_count,
        )
        report(100.0, progress_total=(len(plan.rows), len(plan.rows)))
    elif args.command == "finalize":
        report(0.0)
        path: Path
        file_sha256: str
        completion_sha256: str
        path, file_sha256, completion_sha256 = finalize(load_plan(args.root))
        logger.info(
            "completion=%s file_sha256=%s semantic_sha256=%s",
            path,
            file_sha256,
            completion_sha256,
        )
        report(100.0)
    else:
        plan = load_plan(args.root)
        rows: tuple[PlanRow, ...] = plan.worker_rows(args.part_id)
        if all(
            load_result(plan, row, require_answer_evidence=True) is not None
            for row in rows
        ):
            logger.info(
                "reused complete worker %d contexts=%d", args.part_id, len(rows)
            )
            report(100.0, progress_total=(len(rows), len(rows)))
            return 0
        staging_value: str | None = os.environ.get("SLURM_TMPDIR")
        if args.staging_root is None and staging_value is None:
            raise RuntimeError("worker requires --staging-root or SLURM_TMPDIR")
        staging_root: Path = args.staging_root or Path(cast(str, staging_value))
        if not staging_root.is_absolute() or staging_root.is_symlink():
            raise RuntimeError("worker staging root must be absolute and non-symlink")
        device: torch.device = torch.device(
            "cuda", int(os.environ.get("LOCAL_RANK", "0"))
        )
        report(0.0, progress_total=(0, len(rows)))
        runtime: QwenRuntime = load_runtime(device)
        execute_worker(
            plan,
            part_id=args.part_id,
            runtime=runtime,
            staging_root=staging_root,
            logger=logger,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
