# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Exact-index decoding and authenticated M4.1/M4.9 teacher scoring."""

from __future__ import annotations

import importlib.metadata
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import cast, Protocol

import numpy as np
import torch
from PIL import Image

from .artifact import JsonValue, PlanRow, ProducedScore, SpatialPlan

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
M242_ROOT: Path = REPO_ROOT / "exprs" / "M2.4_rl_budget_accuracy"
if str(M242_ROOT) not in sys.path:
    sys.path.insert(0, str(M242_ROOT))

from eval.models.multires.backends.m49.backend import M49PrunerBackend  # noqa: E402
from eval.models.multires.tile_geom import pool_frame_pairs  # noqa: E402
from stove.pruner import (  # noqa: E402
    M41_BATCHING_CONTRACT,
    M41_OVERLAY_GEOMETRY_CONTRACT,
    QueryStates,
)
from stove.video_utils.frame_indices import (  # noqa: E402
    decode_frame_indices,
    DecodedFrameIndexVideo,
)


class SpatialScorer(Protocol):
    """Callable surface of an authenticated whole-frame NaFlex teacher."""

    def __call__(
        self,
        frames_uint8_thwc: torch.Tensor,
        prompt: str,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Return adjacent-pair raw-logit means shaped ``(L,gh,gw)``.

        Args:
            frames_uint8_thwc (torch.Tensor): CPU uint8 fitted frames ``(F,H,W,3)``.
            prompt (str): Current question.
            grid_thw (torch.Tensor): Qwen raw grid shaped ``(1,3)``.

        Returns:
            torch.Tensor: FP32 raw-logit cube grid.
        """
        ...

    def score_native_patch16_grid(
        self,
        frames_uint8_thwc: torch.Tensor,
        prompt: str,
        patch_grid_height: int,
        patch_grid_width: int,
    ) -> torch.Tensor:
        """Return native-grid adjacent-pair means without spatial pooling.

        Args:
            frames_uint8_thwc (torch.Tensor): Final native frames ``(F,H,W,3)``.
            prompt (str): Current question.
            patch_grid_height (int): Final Patch16 rows.
            patch_grid_width (int): Final Patch16 columns.

        Returns:
            torch.Tensor: FP32 raw-logit cube grid.
        """
        ...


class M49SpatialScorer(M49PrunerBackend):
    """Reuse the M4.9 deployment loader and native Qwen-grid scoring path.

    The backend receives itself as its timer/device host; scoring is not a
    throughput benchmark, so its inherited timer calls are no-ops.

    Attributes:
        _device (torch.device): Sole CUDA scoring device.
    """

    def __init__(self, teacher: dict[str, JsonValue], device: torch.device) -> None:
        """Load the exact model and tokenizer without constructing Qwen.

        Args:
            teacher (dict[str, JsonValue]): Authenticated M4.9 input binding.
            device (torch.device): Sole CUDA scoring device.
        """
        self._device: torch.device = device
        super().__init__(
            self,
            m49_checkpoint=cast(str, teacher["checkpoint"]),
            m49_checkpoint_marker_sha256=cast(str, teacher["checkpoint_marker_sha256"]),
            m49_policy_sha256=cast(str, teacher["policy_sha256"]),
            m49_training_plan_sha256=cast(str, teacher["training_plan_sha256"]),
            m49_stage=cast(int, teacher["stage"]),
            m49_epoch=cast(int, teacher["best_epoch"]),
            m49_design_name=cast(str, teacher["design_name"]),
            m49_base_revision=cast(str, teacher["base_revision"]),
            m49_so400m_revision=cast(str, teacher["so400m_revision"]),
            m49_score_batch_size=8,
            m49_geometry_contract=M41_OVERLAY_GEOMETRY_CONTRACT,
            m49_batching_contract=M41_BATCHING_CONTRACT,
        )

    def timer(self, key: str) -> nullcontext[None]:
        """Provide the deployment backend's required timer interface.

        Args:
            key (str): Unrecorded deployment timer key.

        Returns:
            nullcontext[None]: No-op context.
        """
        return nullcontext()

    def __call__(
        self,
        frames_uint8_thwc: torch.Tensor,
        prompt: str,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Score nearest32 frames once and average their aligned frame pairs.

        Args:
            frames_uint8_thwc (torch.Tensor): CPU uint8 frames ``(F,H,W,3)``.
            prompt (str): Raw question, without Qwen choices or instructions.
            grid_thw (torch.Tensor): Raw Qwen grid ``(1,3)``.

        Returns:
            torch.Tensor: FP32 raw logits ``(F/2,gh,gw)``.
        """
        frames: torch.Tensor = frames_uint8_thwc.permute(0, 3, 1, 2).to(
            self._device, non_blocking=True
        )  # (F,3,H,W)
        query: QueryStates = self._encode_prompt(prompt)
        gh: int = int(grid_thw[0, 1]) // 2
        gw: int = int(grid_thw[0, 2]) // 2
        per_frame: torch.Tensor = self._score_native_naflex(
            frames, 32 * gh, 32 * gw, gh, gw, query
        )  # (F,gh,gw)
        return pool_frame_pairs(per_frame, frame_pool="mean")

    def score_native_patch16_grid(
        self,
        frames_uint8_thwc: torch.Tensor,
        prompt: str,
        patch_grid_height: int,
        patch_grid_width: int,
    ) -> torch.Tensor:
        """Reject native scoring: v2 transfers the Qwen-verified small mask.

        Args:
            frames_uint8_thwc (torch.Tensor): Unused native frames ``(F,H,W,3)``.
            prompt (str): Unused question.
            patch_grid_height (int): Unused native grid height.
            patch_grid_width (int): Unused native grid width.

        Raises:
            ValueError: Native views must not be independently scored in v2.
        """
        raise ValueError("M4.9 labels score Qwen-half only; transfer native masks")


def load_scorer(plan: SpatialPlan, device: torch.device) -> SpatialScorer:
    """Load the teacher explicitly bound by the score plan.

    Args:
        plan (SpatialPlan): Authenticated score plan.
        device (torch.device): Sole CUDA device.

    Returns:
        SpatialScorer: Frozen M4.1 or M4.9 teacher.
    """
    inputs: dict[str, JsonValue] = cast(dict[str, JsonValue], plan.manifest["inputs"])
    if "m49" in inputs:
        return M49SpatialScorer(cast(dict[str, JsonValue], inputs["m49"]), device)
    return load_m41_scorer(plan, device)


def load_m41_scorer(plan: SpatialPlan, device: torch.device) -> SpatialScorer:
    """Load the exact inference-only best-AP M4.1 policy.

    Args:
        plan (SpatialPlan): Authenticated score plan.
        device (torch.device): Sole CUDA device.

    Returns:
        SpatialScorer: Eval-mode policy with dropout/checkpointing disabled.

    Raises:
        RuntimeError: CUDA or plan identity is unavailable.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("M6.3.3.1 scoring requires CUDA")
    torch.cuda.set_device(device)
    from m242.config import (
        M41_NAFLEX_FRAME_POOL,
        M41_NAFLEX_GEOMETRY_CONTRACT,
        M41_NAFLEX_HEAD_SCOPE,
    )
    from m242.m41_naflex_policy import M41NaFlexPolicy

    inputs: JsonValue | None = plan.manifest.get("inputs")
    m41_value: JsonValue | None = (
        inputs.get("m41") if isinstance(inputs, dict) else None
    )
    if not isinstance(m41_value, dict):
        raise RuntimeError("score plan lacks its M4.1 input")
    m41: dict[str, JsonValue] = m41_value
    export_dir: JsonValue | None = m41.get("export_dir")
    contract_sha256: JsonValue | None = m41.get("contract_sha256")
    if not isinstance(export_dir, str) or not isinstance(contract_sha256, str):
        raise RuntimeError("score plan M4.1 input is malformed")
    policy: M41NaFlexPolicy = M41NaFlexPolicy(
        device,
        m41_export_dir=Path(export_dir),
        m41_expected_contract_sha256=contract_sha256,
        run_contract_sha256=plan.manifest_sha256,
        m41_geometry_contract=M41_NAFLEX_GEOMETRY_CONTRACT,
        m41_frame_batch_size=8,
        m41_expected_route="naflex",
        m41_expected_vision_position_mode="pretrained",
        m41_head_scope=M41_NAFLEX_HEAD_SCOPE,
        m41_frame_pool=M41_NAFLEX_FRAME_POOL,
        m41_activation_checkpointing=False,
        pruner_dropout=0.0,
    )
    policy.requires_grad_(False)
    policy.eval()
    return cast(SpatialScorer, policy)


def fit_frames(
    frames_nchw: torch.Tensor,
    *,
    height: int,
    width: int,
    interpolation: str,
) -> torch.Tensor:
    """Resize exact decoded frames with one explicit Pillow convention.

    Args:
        frames_nchw (torch.Tensor): CPU uint8 source frames ``(F,3,H,W)``.
        height (int): Fitted frame height.
        width (int): Fitted frame width.
        interpolation (str): ``pil_bicubic`` or ``pil_bilinear``.

    Returns:
        torch.Tensor: Contiguous CPU uint8 fitted frames ``(F,height,width,3)``.

    Raises:
        ValueError: Input tensor, target size, or interpolation is invalid.
    """
    if (
        frames_nchw.device.type != "cpu"
        or frames_nchw.dtype != torch.uint8
        or frames_nchw.ndim != 4
        or int(frames_nchw.shape[1]) != 3
        or height <= 0
        or width <= 0
        or interpolation not in {"pil_bicubic", "pil_bilinear"}
    ):
        raise ValueError(
            "frame fitting requires CPU uint8 (F,3,H,W), a size, and a kernel"
        )
    resample: Image.Resampling = (
        Image.Resampling.BICUBIC
        if interpolation == "pil_bicubic"
        else Image.Resampling.BILINEAR
    )
    fitted: list[np.ndarray] = []
    for frame in frames_nchw:
        array: np.ndarray = frame.permute(1, 2, 0).contiguous().numpy()  # (H,W,3)
        image: Image.Image = Image.fromarray(array, mode="RGB")
        resized: Image.Image = image.resize((width, height), resample=resample)
        fitted.append(np.asarray(resized, dtype=np.uint8))
    return torch.from_numpy(np.stack(fitted, axis=0).copy()).contiguous()


def score_media_rows(
    rows: Sequence[PlanRow],
    media_path: Path,
    scorer: SpatialScorer,
) -> tuple[ProducedScore, ...]:
    """Decode shared exact frames and score every question for one video.

    Args:
        rows (Sequence[PlanRow]): Same-locator plan rows in output order.
        media_path (Path): Authenticated loose or staged video.
        scorer (SpatialScorer): Loaded best-AP M4.1 policy.

    Returns:
        tuple[ProducedScore, ...]: Scores in input order.

    Raises:
        RuntimeError: Media identity, clock, geometry, or scorer output differs.
    """
    if not rows:
        raise ValueError("media scoring requires at least one context")
    media_digests: set[str] = {row.media_sha256 for row in rows}
    if len(media_digests) != 1:
        raise RuntimeError("one media scoring group names different bytes")
    decoded_cache: dict[
        tuple[int, ...],
        tuple[torch.Tensor, DecodedFrameIndexVideo],
    ] = {}
    frame_cache: dict[
        tuple[tuple[int, ...], int, int, str],
        tuple[torch.Tensor, DecodedFrameIndexVideo],
    ] = {}
    outputs: list[ProducedScore] = []
    for row in rows:
        key: tuple[tuple[int, ...], int, int, str] = (
            row.frame_indices,
            row.fit_height,
            row.fit_width,
            row.fit_interpolation,
        )
        cached: tuple[torch.Tensor, DecodedFrameIndexVideo] | None = frame_cache.get(
            key
        )
        if cached is None:
            decoded_entry: tuple[torch.Tensor, DecodedFrameIndexVideo] | None = (
                decoded_cache.get(row.frame_indices)
            )
            if decoded_entry is None:
                decoded: torch.Tensor  # (F,3,H_native,W_native)
                clock: DecodedFrameIndexVideo
                decoded, clock = decode_frame_indices(
                    media_path,
                    row.frame_indices,
                    expected_source_frame_count=row.source_frame_count,
                )
                decoded_entry = (decoded, clock)
                decoded_cache[row.frame_indices] = decoded_entry
            decoded, clock = decoded_entry
            if (
                clock.source_frame_count != row.source_frame_count
                or clock.frame_height != row.native_height
                or clock.frame_width != row.native_width
            ):
                raise RuntimeError("decoded video identity differs from the plan")
            frames: torch.Tensor = fit_frames(  # (F,H_fit,W_fit,3)
                decoded,
                height=row.fit_height,
                width=row.fit_width,
                interpolation=row.fit_interpolation,
            )
            cached = (frames, clock)
            frame_cache[key] = cached
        frames, clock = cached
        timestamps: tuple[float, ...] = clock.timestamps_seconds or tuple(
            frame_index / clock.source_fps for frame_index in row.frame_indices
        )
        if timestamps[-1] > row.duration_seconds + 1.0 / clock.source_fps + 5e-6:
            raise RuntimeError("sampled timestamp materially exceeds roster duration")
        with torch.inference_mode():
            if row.spatial_view == "qwen_nearest32_half":
                grid_thw: torch.Tensor = torch.tensor(  # (1,3)
                    [[row.cube_count, 2 * row.grid_height, 2 * row.grid_width]],
                    dtype=torch.long,
                )
                device_logits: torch.Tensor = scorer(
                    frames,
                    row.question,
                    grid_thw,
                )  # (L,gh,gw)
            else:
                device_logits = scorer.score_native_patch16_grid(
                    frames,
                    row.question,
                    row.grid_height,
                    row.grid_width,
                )  # (L,gh,gw)
        logits: torch.Tensor = (  # (L,gh,gw), CPU FP32
            device_logits.detach().to(device="cpu", dtype=torch.float32).contiguous()
        )
        expected_shape: tuple[int, int, int] = (
            row.cube_count,
            row.grid_height,
            row.grid_width,
        )
        if tuple(logits.shape) != expected_shape or not bool(
            torch.isfinite(logits).all().item()
        ):
            raise RuntimeError("teacher score output geometry or values differ")
        outputs.append(
            ProducedScore(
                example_id=row.example_id,
                logits=logits,
                source_fps=clock.source_fps,
                decoder_identity=clock.decoder_identity,
                library_identity=(
                    f"decord-{importlib.metadata.version('decord')}"
                    if clock.timestamps_seconds is not None
                    else f"av-{importlib.metadata.version('av')}"
                ),
                timestamps_seconds=clock.timestamps_seconds,
            )
        )
    return tuple(outputs)


__all__: list[str] = [
    "SpatialScorer",
    "fit_frames",
    "load_m41_scorer",
    "load_scorer",
    "score_media_rows",
]
