#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Export complete pruner logits or native Scout scores on Qwen benchmark geometry.

No Qwen model, Qwen processor, gate, top-k selection, or context clamp runs.
F = sampled frames, T = F/2, gh/gw = Qwen fine merged-grid dimensions. The
native NaFlex scorer uses one Patch16 token per 32x32 source-frame group.
Semantic Scout exports its exact adjacent-frame MAX attention sums, not logits;
``cube_logits`` is a compatibility alias used only for raw-score order statistics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast, NamedTuple, TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

# Standalone execution uses the existing experiment-owned checksum helper.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
for import_root in (
    REPO_ROOT,
    REPO_ROOT / "third_party/dycoke",
    Path(__file__).resolve().parent,
):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from eval.models._video_decode import (  # noqa: E402
    decode_video_at_resolution,
    DecodeGeometry,
    probe_native_hw,
    resolve_decode_geometry,
)
from eval.models.multires.geom import coarse_scale_spec, ScaleSpec  # noqa: E402
from eval.models.multires.tile_geom import pool_frame_pairs  # noqa: E402
from m636.contract import file_sha256  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report_safe  # noqa: E402
from stove.pruner import NaFlexVisionInputs, QueryStates  # noqa: E402
from stove.slurm import atomic_write_text, verify_source_snapshot  # noqa: E402
from stove.temporal_pruner._scorer_fusion import ScorerFusionPruner  # noqa: E402
from stove.temporal_pruner._separate_product import (  # noqa: E402
    probability_product_logits,
    SeparateProductPruner,
)

if TYPE_CHECKING:
    from eval.models.multires.backends.m49.backend import M49PrunerBackend
    from eval.models.multires.backends.m63.backend import (
        M63TemporalPrunerBackend,
        TemporalInferencePruner,
    )
    from eval.models.multires.backends.vista_scout.backend import VistaScoutBackend

# Changing the wire format requires a new producer identity.
SCHEMA: str = "m636-pruner-patch-logits-v1"


class DecodedSample(NamedTuple):
    """Frames and the exact clock returned by the shared benchmark decoder.

    Attributes:
        frames (list[Image.Image]): F fitted nearest32 RGB frames.
        frame_indices (NDArray[np.int64]): Source indices, shaped (F,).
        source_fps (float): Decoder FPS, including converted TVQA's 3 FPS.
        total_source_frames (int): Source frame population before sampling.
        native_hw (tuple[int, int]): Source dimensions before nearest32 fitting.
        source_kind (str): Video file or historical 3-FPS frame-directory MP4.
    """

    frames: list[Image.Image]
    frame_indices: NDArray[np.int64]
    source_fps: float
    total_source_frames: int
    native_hw: tuple[int, int]
    source_kind: str


class PrunerHost:
    """Supply only the device and no-op timer required by the existing backend.

    Attributes:
        _device (torch.device): The job's single visible CUDA device.
        _m63_video_metadata (object): Unused protocol slot; temporal export
            supplies its exact decoder clock directly to the model batch.
        backend (M49PrunerBackend | M63TemporalPrunerBackend | VistaScoutBackend):
            Authenticated spatial/temporal model or native Semantic Scout.
    """

    _m63_video_metadata: object

    def __init__(self, fields: dict[str, str]) -> None:
        """Load the original benchmark model exactly once without loading Qwen.

        Args:
            fields (dict[str, str]): Normalized benchmark model arguments.

        Returns:
            None.

        Raises:
            RuntimeError: CUDA isolation or Flash enforcement differs.
            ValueError: The arguments request a different scoring protocol.
        """
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError(
                "patch-logit export requires exactly one visible CUDA GPU"
            )
        if os.environ.get("STOVE_ENFORCE_FA", "1") != "1":
            raise RuntimeError("patch-logit export requires STOVE_ENFORCE_FA=1")
        if fields.get("pruner") == "m49" and (
            any(
                fields.get(key) != value
                for key, value in {
                    "pruner": "m49",
                    "gate_mode": "topk",
                    "keep_ratio": "1.0",
                    "coarse_m": "2",
                    "coarse_in_budget": "false",
                    "scorer_compile": "false",
                }.items()
            )
            or float(fields.get("gate_threshold", "0")) != 0
        ):
            raise ValueError(
                "export requires eager native M49 scoring and free coarse_m=2"
            )
        self._device: torch.device = torch.device("cuda", 0)
        self._m63_video_metadata = None
        if fields.get("pruner") == "m49":
            from eval.models.multires.backends.m49.backend import M49PrunerBackend

            # Model arguments are a heterogeneous constructor boundary: checkpoint
            # paths/digests are strings; the three declared integer knobs are ints.
            arguments: dict[str, Any] = {
                key: (
                    int(value)
                    if key in {"m49_stage", "m49_epoch", "m49_score_batch_size"}
                    else value
                )
                for key, value in fields.items()
                if key.startswith("m49_")
            }
            self.backend: (
                M49PrunerBackend | M63TemporalPrunerBackend | VistaScoutBackend
            ) = M49PrunerBackend(
                self,
                **arguments,
                gate_mode="topk",
                keep_ratio=1.0,
                gate_threshold=0.0,
                coarse_m=2,
                coarse_in_budget=False,
            )
        elif fields.get("pruner") == "m63":
            from eval.models.multires.backends.m63.backend import (
                M63TemporalPrunerBackend,
            )

            if (
                any(
                    fields.get(key) != value
                    for key, value in {
                        "gate_mode": "topk",
                        "keep_ratio": "1.0",
                        "coarse_m": "2",
                        "coarse_in_budget": "false",
                        "scorer_compile": "false",
                    }.items()
                )
                or float(fields.get("gate_threshold", "0")) != 0
            ):
                raise ValueError(
                    "export requires eager native M63 scoring and free coarse_m=2"
                )
            arguments = {
                key: int(value) if key == "m41_score_batch_size" else value
                for key, value in fields.items()
                if key.startswith(("m41_", "m63_"))
            }
            self.backend = M63TemporalPrunerBackend(
                self,
                **arguments,
                gate_mode="topk",
                keep_ratio=1.0,
                coarse_m=2,
                coarse_in_budget=False,
            )
        elif fields.get("pruner") == "vista_scout":
            from eval.models.multires.backends.vista_scout.backend import (
                VistaScoutBackend,
            )

            if any(
                fields.get(key) != value
                for key, value in {
                    "scorer_compile": "false",
                    "coarse_m": "2",
                    "coarse_in_budget": "false",
                    "scout_attn": "fa2",
                    "scout_use_fast": "true",
                }.items()
            ):
                raise ValueError(
                    "Scout export requires native FA2/fast processing and free coarse2"
                )
            self.backend = VistaScoutBackend(
                self,
                keep_ratio=1.0,
                coarse_m=2,
                coarse_in_budget=False,
                scout_path=fields["scout_path"],
                scout_revision=fields["scout_revision"],
                scout_chunk=int(fields["scout_chunk"]),
                scout_attn=fields["scout_attn"],
                scout_use_fast=True,
            )
        else:
            raise ValueError("export supports m49, m63 or native vista_scout")

    @staticmethod
    def timer(key: str) -> nullcontext[None]:
        """Keep native timing hooks disabled; this export is not a TTFT benchmark.

        Args:
            key (str): Ignored native timing key.

        Returns:
            nullcontext[None]: No-op timing context.
        """
        return nullcontext()


class VideoInputCache:
    """Retain one decoded video and only its question-independent raw inputs.

    Attributes:
        video_path (str | None): Original path of the resident video.
        decoded (DecodedSample | None): Resident RGB frames and exact decoder clock.
        vision (NaFlexVisionInputs | None): Prepared raw pixels, masks, and grid.
        scout_pixels (tuple | None): Exact native uint8 NHWC frames and FP32
            normalized Scout chunks for the one resident video.
    """

    def __init__(self) -> None:
        """Start with no resident video or prepared tensors.

        Returns:
            None.
        """
        self.video_path: str | None = None
        self.decoded: DecodedSample | None = None
        self.vision: NaFlexVisionInputs | None = None
        self.scout_pixels: tuple[torch.Tensor, tuple[torch.Tensor, ...]] | None = None

    def clear(self) -> None:
        """Release the previous video's frames and tensors before replacement.

        Returns:
            None.
        """
        self.video_path = None
        self.decoded = None
        self.vision = None
        self.scout_pixels = None

    def get(
        self, sample: dict[str, Any], fields: dict[str, str]
    ) -> tuple[DecodedSample, float]:
        """Decode only when a question moves to another original video path.

        Workfiles have one model and one decode policy; per-question expected
        geometry is still checked by ``export_one`` after every cache lookup.

        Args:
            sample (dict[str, Any]): Exact question with its original video path.
            fields (dict[str, str]): Workfile-wide benchmark decode policy.

        Returns:
            tuple[DecodedSample, float]: Resident video and this request's decode time.
        """
        video_path: str = sample["video_path"]
        if self.video_path == video_path and self.decoded is not None:
            return self.decoded, 0.0
        self.clear()
        started: float = time.perf_counter()
        decoded: DecodedSample = decode_sample(sample, fields)
        decode_seconds: float = time.perf_counter() - started
        self.video_path = video_path
        self.decoded = decoded
        return decoded, decode_seconds


def sample_identity(
    work: dict[str, Any], sample: dict[str, Any], source: str
) -> dict[str, Any]:
    """Bind one export to its exact source, model arguments, and benchmark request.

    Args:
        work (dict[str, Any]): Heterogeneous authenticated JSON work document.
        sample (dict[str, Any]): Original benchmark request and provenance.
        source (str): Authenticated source manifest SHA-256.

    Returns:
        dict[str, Any]: Stable identity independent of job partitioning.
    """
    return {
        "schema": SCHEMA,
        "model": work["model"],
        "model_args_sha256": work["model_args_sha256"],
        "source_manifest_sha256": source,
        "sample": sample,
    }


def sample_path(output: Path, sample: dict[str, Any]) -> Path:
    """Locate a sample by its full request digest without trusting path components.

    Args:
        output (Path): Model-specific external artifact root.
        sample (dict[str, Any]): Heterogeneous exact benchmark request.

    Returns:
        Path: JSON completion path next to its same-stem NPZ payload.
    """
    digest: str = hashlib.sha256(
        json.dumps(sample, sort_keys=True).encode()
    ).hexdigest()
    return output / "samples" / digest[:2] / f"{digest}.json"


def is_complete(path: Path, identity: dict[str, Any]) -> bool:
    """Skip only an identity-matching receipt with an intact NPZ payload.

    Args:
        path (Path): Per-sample completion JSON.
        identity (dict[str, Any]): Expected source/model/request identity.

    Returns:
        bool: True only when the completed payload is authenticated.

    Raises:
        ValueError: An existing receipt belongs to another export identity.
    """
    if not path.is_file():
        return False
    receipt: dict[str, Any] = json.loads(path.read_text())
    if receipt["identity"] != identity:
        raise ValueError(f"existing sample identity differs: {path}")
    payload_path: Path = path.with_suffix(".npz")
    return payload_path.is_file() and file_sha256(payload_path) == receipt["npz_sha256"]


def decode_sample(sample: dict[str, Any], fields: dict[str, str]) -> DecodedSample:
    """Reuse the exact benchmark decode, including TVQA's historical conversion.

    Args:
        sample (dict[str, Any]): Request containing the original video path.
        fields (dict[str, str]): Frame policy, source cap, and nearest32 geometry.

    Returns:
        DecodedSample: Fitted frames and the actual source-index clock.

    Raises:
        ValueError: Geometry is absent or decoded frames violate the saved request.
    """
    video_path: Path = Path(sample["video_path"])
    temporary_video: Path | None = None
    source_kind: str = "video_file"
    try:
        if video_path.is_dir():
            from eval.models._base import _frame_dir_to_mp4

            # The benchmark converts TVQA JPEGs before decode. Direct directory
            # decode would use 24 FPS and produce different sampled frames.
            temporary_video = Path(_frame_dir_to_mp4(str(video_path), framerate=3))
            video_path = temporary_video
            source_kind = "frame_directory_mp4_3fps"
        native_hw: tuple[int, int] = probe_native_hw(str(video_path))
        geometry: DecodeGeometry = resolve_decode_geometry(
            fields.get("resolution"),
            fields.get("geometry_mode"),
            source_cap=fields.get("source_cap"),
            where="patch_logit_export",
        )
        target_hw: tuple[int, int] | None = geometry.resolution_hw
        if geometry.geometry_fn is not None:
            target_hw = geometry.geometry_fn(*native_hw)
        if target_hw is None:
            raise ValueError("export requires explicit benchmark decode geometry")
        frames, metadata = decode_video_at_resolution(
            str(video_path),
            int(fields["max_frames_num"]),
            target_hw,
            fps=float(fields["fps"]) if "fps" in fields else None,
            frame_floor=int(fields.get("frame_floor", "2")),
            frame_divisor=int(fields.get("frame_divisor", "2")),
            decode_resize_mode=fields.get("decode_resize_mode"),
        )
        indices: NDArray[np.int64] = np.asarray(
            metadata.frames_indices, dtype=np.int64
        )  # (F,)
        if not frames or len(frames) % 2 or len(indices) != len(frames):
            raise ValueError(
                "decoded source indices must match a positive even frame count"
            )
        return DecodedSample(
            frames,
            indices,
            float(metadata.fps),
            int(metadata.total_num_frames),
            native_hw,
            source_kind,
        )
    finally:
        # Delete only the exact file returned by the shared temporary converter.
        if temporary_video is not None:
            temporary_video.unlink(missing_ok=True)


def export_payload(
    frame_logits: torch.Tensor,
    decoded: DecodedSample,
    *,
    cube_logits: torch.Tensor | None = None,
) -> dict[str, NDArray[Any]]:
    """Preserve all FP32 frame logits and authoritative deployment cube logits.

    Args:
        frame_logits (torch.Tensor): Finite raw logits, shaped (F, gh, gw).
        decoded (DecodedSample): Matching F source indices and source FPS.
        cube_logits (torch.Tensor | None): Optional model-produced cube logits
            shaped (F/2, gh, gw). M4.9 omits these and uses its exact FP32 mean.

    Returns:
        dict[str, NDArray[Any]]: FP32 frame/cube logits and timestamps, int64 indices.

    Raises:
        ValueError: Logits are malformed, nonfinite, or disagree with the frames.
    """
    if frame_logits.ndim != 3 or frame_logits.shape[0] != len(decoded.frames):
        raise ValueError("frame logits must match decoded (F, gh, gw)")
    raw: torch.Tensor = frame_logits.detach().float()  # (F, gh, gw)
    cubes: torch.Tensor = (
        pool_frame_pairs(raw, frame_pool="mean")
        if cube_logits is None
        else cube_logits.detach().float()
    )  # (T, gh, gw)
    if tuple(cubes.shape) != (len(decoded.frames) // 2, *raw.shape[1:]):
        raise ValueError("cube logits must match decoded (F/2, gh, gw)")
    frame_values: NDArray[np.float32] = raw.cpu().numpy()  # (F, gh, gw)
    cube_values: NDArray[np.float32] = cubes.cpu().numpy()  # (T, gh, gw)
    if not np.isfinite(frame_values).all() or not np.isfinite(cube_values).all():
        raise ValueError("raw frame and cube logits must be finite")
    timestamps: NDArray[np.float32] = np.asarray(  # (F,)
        decoded.frame_indices, dtype=np.float32
    ) / np.float32(decoded.source_fps)
    return {
        "frame_logits": frame_values,
        "cube_logits": cube_values,
        "frame_indices": decoded.frame_indices,
        "frame_timestamps": timestamps,
    }


def score_temporal(
    backend: M63TemporalPrunerBackend,
    decoded: DecodedSample,
    prompt: str,
    *,
    prepared_vision: NaFlexVisionInputs | None = None,
    separate_readouts: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the deployed M6.3 path and retain both sides of cube pooling.

    Args:
        backend (M63TemporalPrunerBackend): Loaded temporal deployment backend.
        decoded (DecodedSample): Exact benchmark frames and decoder clock.
        prompt (str): Full host-formatted question and choices, as in M4.9.
        prepared_vision (NaFlexVisionInputs | None): Exact cached raw vision inputs
            from this backend; question-dependent model states are recomputed.
        separate_readouts (dict[str, torch.Tensor] | None): Optional M6.10
            export sink for independent spatial ``(F,gh,gw)`` and temporal
            ``(F,)`` raw frame logits, without another model forward.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Raw frame-patch logits ``(F,gh,gw)``
        and authoritative model cube logits ``(F/2,gh,gw)``. For M6.10, frame
        products are diagnostic only: independently average S/T logits before
        multiplying probabilities to obtain the authoritative cube output.

    Raises:
        RuntimeError: The joint head does not run exactly once or either output
            differs from the Qwen-aligned grid.
    """
    from stove.temporal_pruner import JointPrunerOutput

    frame_count: int = len(decoded.frames)
    height: int = decoded.frames[0].height
    width: int = decoded.frames[0].width
    grid_t: int = frame_count // 2
    grid_height: int = height // 32
    grid_width: int = width // 32
    host: PrunerHost = cast(PrunerHost, backend.host)
    host._m63_video_metadata = SimpleNamespace(
        frames_indices=decoded.frame_indices.tolist(),
        fps=decoded.source_fps,
    )
    base_inputs: dict[str, torch.Tensor] = {
        "video_grid_thw": torch.tensor(  # (1,3)
            [[grid_t, height // 16, width // 16]], dtype=torch.int64
        )
    }
    captured: list[torch.Tensor] = []
    temporal_readouts: list[torch.Tensor] = []
    outputs: list[JointPrunerOutput] = []
    model: TemporalInferencePruner | SeparateProductPruner = backend._temporal_pruner
    scorer_fusion: bool = isinstance(model, (ScorerFusionPruner, SeparateProductPruner))

    def capture_frame_logits(
        module: torch.nn.Module,
        inputs: tuple[object, ...],
        output: torch.Tensor,
    ) -> None:
        """Copy raw head output before the model's adjacent-frame reduction.

        Args:
            module (torch.nn.Module): Joint score head; unused.
            inputs (tuple[object, ...]): Original/refined patch inputs; unused.
            output (torch.Tensor): Raw frame-patch logits ``(1,F,P)``.

        Returns:
            None.
        """
        del module, inputs
        raw: torch.Tensor = output.squeeze(-1) if scorer_fusion else output  # (1,F,P)
        captured.append(raw.detach().float())

    def capture_joint_output(
        module: torch.nn.Module,
        inputs: tuple[object, ...],
        output: JointPrunerOutput,
    ) -> None:
        """Retain the model's BF16 adjacent-frame reduction.

        Args:
            module (torch.nn.Module): Temporal pruner; unused.
            inputs (tuple[object, ...]): Temporal batch; unused.
            output (JointPrunerOutput): Authoritative deployed output.

        Returns:
            None.
        """
        del module, inputs
        outputs.append(output)

    def capture_temporal_readout(
        module: torch.nn.Module,
        inputs: tuple[object, ...],
        output: torch.Tensor,
    ) -> None:
        """Retain M6.10's auxiliary head without rerunning temporal reasoning.

        Args:
            module (torch.nn.Module): Unused temporal head.
            inputs (tuple[object, ...]): Unused frame hidden states.
            output (torch.Tensor): Independent frame logits ``(1,F)``.

        Returns:
            None.
        """
        del module, inputs
        temporal_readouts.append(output.detach().float())

    # Scorer fusion deploys the inherited output linear after temporal correction;
    # its output has one final score axis, unlike the original joint-head API.
    frame_head: torch.nn.Module
    temporal_handle: torch.utils.hooks.RemovableHandle | None = None
    if isinstance(model, SeparateProductPruner):
        frame_head = model.source.spatial_head.output_projection
        temporal_handle = model.source.temporal_head.register_forward_hook(
            capture_temporal_readout
        )
    elif isinstance(model, ScorerFusionPruner):
        frame_head = model.spatial_head.output_projection
    else:
        frame_head = model.joint_head
    frame_handle: torch.utils.hooks.RemovableHandle = frame_head.register_forward_hook(
        capture_frame_logits
    )
    output_handle: torch.utils.hooks.RemovableHandle = (
        backend._temporal_pruner.register_forward_hook(capture_joint_output)
    )
    try:
        if prepared_vision is None:
            backend.plan_scales(decoded.frames, prompt, base_inputs)
        else:
            backend.plan_scales(
                decoded.frames,
                prompt,
                base_inputs,
                prepared_vision=prepared_vision,
            )
    finally:
        frame_handle.remove()
        output_handle.remove()
        if temporal_handle is not None:
            temporal_handle.remove()
    expected_frame_shape: tuple[int, int, int] = (
        1,
        frame_count,
        grid_height * grid_width,
    )
    expected_cube_shape: tuple[int, int, int] = (
        1,
        grid_t,
        grid_height * grid_width,
    )
    if (
        len(captured) != 1
        or len(outputs) != 1
        or tuple(captured[0].shape) != expected_frame_shape
    ):
        raise RuntimeError("M6.3 joint head did not produce the Qwen frame grid once")
    output: JointPrunerOutput = outputs[0]
    if (
        tuple(output.joint_logits.shape) != expected_cube_shape
        or not bool(output.valid_cube_mask.all())
        or not bool(output.patch_mask.all())
    ):
        raise RuntimeError("M6.3 joint logits differ from the Qwen cube grid")
    if isinstance(model, SeparateProductPruner):
        if len(temporal_readouts) != 1 or tuple(temporal_readouts[0].shape) != (
            1,
            frame_count,
        ):
            raise RuntimeError("M6.10 temporal head did not produce frame logits once")
        if separate_readouts is not None:
            separate_readouts["spatial_frame_logits"] = captured[0][0].reshape(
                frame_count, grid_height, grid_width
            )  # (F,gh,gw)
            separate_readouts["temporal_frame_logits"] = temporal_readouts[0][0]  # (F,)
        captured[0] = probability_product_logits(
            captured[0], temporal_readouts[0].unsqueeze(-1), model.temporal_floor
        )  # (1,F,P), diagnostic frame products; cubes come from model.forward.
    return (
        captured[0][0].reshape(frame_count, grid_height, grid_width),
        output.joint_logits[0]
        .detach()
        .float()
        .reshape(grid_t, grid_height, grid_width),
    )


def publish_sample(
    path: Path, payload: dict[str, NDArray[Any]], receipt: dict[str, Any]
) -> None:
    """Publish an uncompressed NPZ first, then its authenticated completion JSON.

    Args:
        path (Path): Per-sample JSON completion destination.
        payload (dict[str, NDArray[Any]]): Frame/cube logits and sampled clock arrays.
        receipt (dict[str, Any]): Identity, geometry, and calibration-only timings.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor: int
    temporary_name: str
    descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, suffix=".npz.tmp")
    temporary: Path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            # Fixed array keys only; NumPy's stub also permits scalar options.
            np.savez(stream, **payload)  # pyright: ignore[reportArgumentType]
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path.with_suffix(".npz"))
        complete_receipt: dict[str, Any] = {
            **receipt,
            "npz_sha256": file_sha256(path.with_suffix(".npz")),
        }
        atomic_write_text(path, json.dumps(complete_receipt))
    finally:
        temporary.unlink(missing_ok=True)


def export_one(
    host: PrunerHost,
    fields: dict[str, str],
    sample: dict[str, Any],
    destination: Path,
    identity: dict[str, Any],
    work_sha256: str,
    model_args: str,
    *,
    video_cache: VideoInputCache | None = None,
) -> dict[str, Any]:
    """Score and publish one question with optional single-video input reuse.

    Only the cache can retain video inputs after this call. Question-dependent
    tensors remain local, and the outer job clears the cache after failures.

    Args:
        host (PrunerHost): Job-wide authenticated CUDA pruner.
        fields (dict[str, str]): Exact benchmark decode arguments.
        sample (dict[str, Any]): Heterogeneous benchmark request and geometry.
        destination (Path): Per-sample JSON completion path.
        identity (dict[str, Any]): Authenticated source/model/request identity.
        work_sha256 (str): Producing workfile digest, retained as provenance.
        model_args (str): Normalized original benchmark model arguments.
        video_cache (VideoInputCache | None): Optional one-video input holder.

    Returns:
        dict[str, Any]: Published geometry and calibration-only operation times.

    Raises:
        ValueError: Saved geometry differs from the decoded full fine grid.
    """
    from eval.models.multires.backends.m41.preprocess import stage_rgb_frames

    started: float = time.perf_counter()
    decoded: DecodedSample
    decode_seconds: float
    if video_cache is None:
        decoded = decode_sample(sample, fields)
        decode_seconds = time.perf_counter() - started
    else:
        decoded, decode_seconds = video_cache.get(sample, fields)
    height: int = decoded.frames[0].height
    width: int = decoded.frames[0].width
    grid_t: int = len(decoded.frames) // 2
    gh: int = height // 32
    gw: int = width // 32
    shape: list[int] = [grid_t, gh, gw]
    coarse: ScaleSpec = coarse_scale_spec(height, width, 2, gh, gw)
    coarse_tokens: int = grid_t * coarse.scale_grid[0] * coarse.scale_grid[1]
    for name, actual in {
        "expected_frames": len(decoded.frames),
        "expected_cube_elements": grid_t * gh * gw,
        "expected_coarse_tokens": coarse_tokens,
        "expected_cube_shape": shape,
    }.items():
        if name in sample and sample[name] != actual:
            raise ValueError(
                f"saved benchmark geometry differs: {name}={sample[name]} actual={actual}"
            )
    started = time.perf_counter()
    scout_preprocess_seconds: float = 0.0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        if fields["pruner"] == "m63":
            from eval.models.multires.backends.m63.backend import (
                M63TemporalPrunerBackend,
            )

            temporal_backend: M63TemporalPrunerBackend = cast(
                M63TemporalPrunerBackend, host.backend
            )
            if video_cache is not None and video_cache.vision is None:
                video_cache.vision = temporal_backend.prepare_vision_inputs(
                    decoded.frames
                )
            separate_readouts: dict[str, torch.Tensor] = {}
            frame_logits, cube_logits = score_temporal(
                temporal_backend,
                decoded,
                sample["prompt"],
                prepared_vision=video_cache.vision if video_cache is not None else None,
                separate_readouts=separate_readouts,
            )
            payload: dict[str, NDArray[Any]] = export_payload(
                frame_logits,
                decoded,
                cube_logits=cube_logits,
            )
            for name, tensor in separate_readouts.items():
                payload[name] = tensor.cpu().numpy()  # (F,gh,gw) or (F,)
        elif fields["pruner"] == "vista_scout":
            from eval.models.multires.backends.vista_scout.backend import (
                VistaScoutBackend,
            )
            from eval.models.vista.semantic_scout import score_semantic_scout

            scout_backend: VistaScoutBackend = cast(VistaScoutBackend, host.backend)
            base_inputs: dict[str, torch.Tensor] = {
                "video_grid_thw": torch.tensor([[grid_t, 2 * gh, 2 * gw]])  # (1,3)
            }
            prepared_scout: tuple[torch.Tensor, tuple[torch.Tensor, ...]] | None = (
                video_cache.scout_pixels if video_cache is not None else None
            )
            if prepared_scout is None:
                preprocess_started: float = time.perf_counter()
                prepared_scout = scout_backend.prepare_pixels(
                    decoded.frames, base_inputs
                )
                scout_preprocess_seconds = time.perf_counter() - preprocess_started
                if video_cache is not None:
                    video_cache.scout_pixels = prepared_scout
            uploaded, chunks = prepared_scout
            scores, effective_chunk = score_semantic_scout(
                scout_backend._scout,
                uploaded,
                sample["prompt"],
                base_inputs["video_grid_thw"][0],
                chunk_size=scout_backend._scout_chunk,
                prepared_pixels=chunks,
            )
            cube_scores: NDArray[np.float32] = (
                scores.reshape(shape).detach().float().cpu().numpy()
            )  # (T,gh,gw)
            if not np.isfinite(cube_scores).all():
                raise ValueError("native Scout scores must be finite")
            # Scout returns SUM(query attention), not probabilities/logits. Preserve
            # it exactly; cube_logits is only a legacy order-statistic wire alias.
            payload = {
                "cube_scores": cube_scores,
                "cube_logits": cube_scores,
                "frame_indices": decoded.frame_indices,
                "frame_timestamps": decoded.frame_indices.astype(np.float32)
                / np.float32(decoded.source_fps),  # (F,)
            }
        else:
            from eval.models.multires.backends.m49.backend import M49PrunerBackend

            spatial_backend: M49PrunerBackend = cast(M49PrunerBackend, host.backend)
            queries: QueryStates = spatial_backend._encode_prompt(sample["prompt"])
            pixels: torch.Tensor = stage_rgb_frames(
                decoded.frames, host._device
            )  # (F,3,H,W)
            frame_logits = spatial_backend._score_native_naflex(  # (F,gh,gw)
                pixels,
                height,
                width,
                gh,
                gw,
                queries,
            )
            payload = export_payload(frame_logits, decoded)
    # Blocking CPU export completes CUDA work without per-layer CUDA events.
    score_seconds: float = time.perf_counter() - started
    receipt: dict[str, Any] = {
        "identity": identity,
        "work_sha256": work_sha256,
        "model_args": model_args,
        "cube_shape": shape,
        "frame_shape": [len(decoded.frames), gh, gw],
        "logit_dtype": "float32",
        "frame_order": "source index ascending",
        "frame_pool": "mean",
        "source_fps": decoded.source_fps,
        "source_kind": decoded.source_kind,
        "total_source_frames": decoded.total_source_frames,
        "native_hw": list(decoded.native_hw),
        "qwen_frame_hw": [height, width],
        "pruner_frame_hw": [height // 2, width // 2],
        "coarse_grid": list(coarse.scale_grid),
        "coarse_tokens": coarse_tokens,
        "dense_fine_tokens": grid_t * gh * gw,
        "coarse_in_budget": False,
        "gate_semantics": "cube_logits > raw_logit_threshold; coarse always kept",
        "timestamp_semantics": "float32(source_frame_indices) / float32(source_fps)",
        "calibration_decode_seconds": decode_seconds,
        "calibration_score_seconds": score_seconds,
    }
    if fields.get("m63_architecture") == "separate_product":
        receipt["frame_pool"] = "mean_spatial_temporal_logits_then_probability_product"
        receipt["frame_logit_semantics"] = (
            "diagnostic probability product before pooling"
        )
        temporal_floor: float = float(fields.get("m63_temporal_floor", "0"))
        if temporal_floor:
            receipt["temporal_floor"] = temporal_floor
            receipt["frame_logit_semantics"] = (
                "diagnostic spatial * (floor + (1-floor) * temporal) before pooling"
            )
    if fields["pruner"] == "vista_scout":
        receipt.update(
            frame_pool="vista_adjacent_frame_max",
            score_semantics="max_heads_sum_queries_drop_cls_adjacent_frame_max",
            cube_logits_semantics="legacy alias of raw native Scout cube_scores",
            gate_semantics="cube_scores > raw_score_threshold; coarse always kept",
            pruner_frame_hw=[14 * gh, 14 * gw],
            scout_chunk_effective=effective_chunk,
            calibration_preprocess_seconds=scout_preprocess_seconds,
        )
    started = time.perf_counter()
    publish_sample(destination, payload, receipt)
    receipt["calibration_write_seconds"] = time.perf_counter() - started
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    """Authenticate one GPU job, score each request once, and resume per sample.

    Args:
        argv (Sequence[str] | None): Optional explicit command-line arguments.

    Returns:
        int: Zero only when every assigned sample has completed successfully.

    Raises:
        ValueError: Work/source identity or external output location differs.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--work-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    args: argparse.Namespace = parser.parse_args(argv)
    verify_source_snapshot(
        REPO_ROOT, expected_manifest_sha256=args.source_manifest_sha256
    )
    if file_sha256(args.work) != args.work_sha256:
        raise ValueError("export work SHA-256 differs")
    work: dict[str, Any] = json.loads(args.work.read_text())
    model_args: str = work["model_args"]
    if hashlib.sha256(model_args.encode()).hexdigest() != work["model_args_sha256"]:
        raise ValueError("model argument SHA-256 differs")
    output: Path = args.output.resolve()
    if not args.output.is_absolute() or output.is_relative_to(REPO_ROOT):
        raise ValueError(
            "export output must be absolute and outside the source snapshot"
        )
    fields: dict[str, str] = dict(item.split("=", 1) for item in model_args.split(","))
    samples: list[dict[str, Any]] = work["samples"]
    journal: Path = output / "_jobs" / args.work_sha256
    log: logging.Logger = setup_logger(
        "patch_logits", journal.with_suffix(".log"), mode="a"
    )
    report_safe(0.0, progress_total=(0, len(samples)))
    loading_started: float = time.perf_counter()
    host: PrunerHost = PrunerHost(fields)
    log.info(
        "model=%s samples=%d load_seconds=%.3f",
        work["model"],
        len(samples),
        time.perf_counter() - loading_started,
    )
    failures: list[dict[str, Any]] = []
    completed: int = 0
    video_cache: VideoInputCache = VideoInputCache()
    for position, sample in enumerate(samples, 1):
        destination: Path = sample_path(output, sample)
        identity: dict[str, Any] = sample_identity(
            work, sample, args.source_manifest_sha256
        )
        try:
            if not is_complete(destination, identity):
                receipt: dict[str, Any] = export_one(
                    host,
                    fields,
                    sample,
                    destination,
                    identity,
                    args.work_sha256,
                    model_args,
                    video_cache=video_cache,
                )
                log.info(
                    "sample=%s:%s:%s frames=%d cube_shape=%s decode=%.3f score=%.3f write=%.3f",
                    sample["dataset"],
                    sample["task"],
                    sample["doc_id"],
                    receipt["frame_shape"][0],
                    receipt["cube_shape"],
                    receipt["calibration_decode_seconds"],
                    receipt["calibration_score_seconds"],
                    receipt["calibration_write_seconds"],
                )
            completed += 1
        except Exception as error:
            video_cache.clear()
            log.exception("sample failed: %s", sample)
            failures.append({"sample": sample, "error": repr(error)})
        report_safe(
            100.0 * position / len(samples), progress_total=(position, len(samples))
        )
    video_cache.clear()
    atomic_write_text(
        journal.with_suffix(".json"),
        json.dumps(
            {
                "schema": SCHEMA,
                "work_sha256": args.work_sha256,
                "source_manifest_sha256": args.source_manifest_sha256,
                "model": work["model"],
                "completed": completed,
                "total": len(samples),
                "failures": failures,
            }
        ),
    )
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
