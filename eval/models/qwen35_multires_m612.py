# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Native Qwen3.5 wrapper with M6.12 temporal-only plus frozen V8 spatial scoring.

The inherited native evaluator keeps its ordinary sampling, question/choices,
Qwen pixels, packing and timing. Only the selected RGB frames are additionally
retained before Pillow's Qwen fit, so V8 receives a single direct GPU stretch.
Raw scores are published create-only beside the existing per-slice timing log.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
from PIL import Image

from eval.models._base import _parse_bool
from eval.models._video_decode import (
    _resize_decoded_frames,
    decode_video_at_resolution,
    NATIVE_PIL_BICUBIC_RESIZE,
    probe_native_hw,
)
from eval.models.multires.backends.m612.backend import M612Backend, PruningReadouts
from eval.models.multires.backends.m63.backend import _sha256
from eval.models.qwen35_multires_m331 import Qwen35MultiResM331

# Reuse the native benchmark's race-safe publisher from the executing snapshot.
_PUBLICATION_SOURCE: str = str(
    Path(__file__).resolve().parents[2] / "exprs/M6.3.4_relevance_training"
)
if _PUBLICATION_SOURCE not in sys.path:
    sys.path.insert(0, _PUBLICATION_SOURCE)
from m634.publication import (  # noqa: E402
    publish_create_only_bytes,
    publish_create_only_json,
)


def _publish_readouts(
    readouts: PruningReadouts, output_dir: Path, *, task: str, doc_id: str
) -> Path:
    """Persist one raw-score NPZ and immutable input-bound receipt, or reuse it.

    Args:
        readouts (PruningReadouts): Current sample's original FP32 scores and masks.
        output_dir (Path): Campaign-local pruning_logits directory.
        task (str): Existing native evaluator task identity.
        doc_id (str): Existing native evaluator document identity.
    Returns:
        Path: Authenticated NPZ path, suitable for the sample's timing record.
    Raises:
        RuntimeError: A prior receipt/artifact is unsafe, changed or input-conflicting.
        OSError: Create-only publication fails.
    """
    identity: dict[str, object] = dict(readouts.identity, task=task, doc_id=doc_id)
    encoded_identity: bytes = json.dumps(
        identity, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    sample_key: str = hashlib.sha256(encoded_identity).hexdigest()
    npz_path: Path = output_dir / sample_key[:2] / f"{sample_key}.npz"
    receipt_path: Path = npz_path.with_suffix(".json")
    if receipt_path.exists() or receipt_path.is_symlink():
        if receipt_path.is_symlink() or not receipt_path.is_file():
            raise RuntimeError(f"M6.12 raw-score receipt is unsafe: {receipt_path}")
        if npz_path.is_symlink() or not npz_path.is_file():
            raise RuntimeError(
                f"M6.12 raw-score artifact is missing or unsafe: {npz_path}"
            )
        receipt: object = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (
            not isinstance(receipt, dict)
            or receipt.get("identity") != identity
            or receipt.get("sample_key") != sample_key
            or receipt.get("npz_sha256") != _sha256(npz_path)
        ):
            raise RuntimeError(
                f"M6.12 raw-score receipt or artifact differs: {receipt_path}"
            )
        return npz_path
    # Export existing readouts only; no producer/model forward runs in this hook.
    buffer: io.BytesIO = io.BytesIO()
    np.savez(
        buffer,
        spatial_frame_logits=readouts.spatial_frame_logits.detach()
        .float()
        .cpu()
        .numpy(),
        temporal_frame_logits=readouts.temporal_frame_logits.detach()
        .float()
        .cpu()
        .numpy(),
        joint_cube_logits=readouts.joint_cube_logits.detach().float().cpu().numpy(),
        frame_timestamps=readouts.timestamps.detach().float().cpu().numpy(),
        frame_indices=np.asarray(identity["frame_indices"], dtype=np.int64),  # (F,)
        keep_mask=readouts.keep_mask.detach().bool().cpu().numpy(),
    )
    payload: bytes = buffer.getvalue()
    publish_create_only_bytes(npz_path, payload, label="M6.12 raw pruning logits")
    published_receipt: dict[str, object] = {
        "identity": identity,
        "sample_key": sample_key,
        "npz_sha256": hashlib.sha256(payload).hexdigest(),
    }
    publish_create_only_json(
        receipt_path, published_receipt, label="M6.12 raw pruning logits receipt"
    )
    return npz_path


class Qwen35MultiResM612(Qwen35MultiResM331):
    """Retain native sampled RGB while preserving the ordinary Qwen evaluation.

    Attributes:
        _m612_raw_frames (list[Image.Image]): Current sample before the Qwen fit.
        _m612_video_metadata (object): Exact shared decoder indices and source FPS.
        _backend (M612Backend): Authenticated native V8 plus M6.12 deployment.
    """

    def _init_model(
        self,
        *,
        pruner: str = "m612",
        m612_checkpoint: str | None = None,
        m612_checkpoint_sha256: str = "",
        m612_v8_checkpoint: str,
        m612_v8_checkpoint_sha256: str,
        m612_tile_chunk: int = 32,
        m612_temporal_floor: float = 0.0,
        m612_spatial_only: bool = False,
        gate_mode: str = "topk",
        gate_threshold: float = 0.0,
        keep_ratio: float = 0.2,
        coarse_m: int = 2,
        coarse_in_budget: bool = False,
        scorer_compile: bool = False,
        decode_resize_mode: str = NATIVE_PIL_BICUBIC_RESIZE,
        **kwargs: Any,
    ) -> None:
        """Load ordinary Qwen once, then install the authenticated native backend.

        Args:
            pruner (str): Public identity, exactly ``m612``.
            m612_checkpoint (str | None): Temporal-only HF checkpoint, omitted
                for the exact frozen V8 spatial-only baseline.
            m612_checkpoint_sha256 (str): Temporal digest, absent for baseline.
            m612_v8_checkpoint (str): Frozen full V8 Stage-3 trainable.pt.
            m612_v8_checkpoint_sha256 (str): Frozen V8 checkpoint digest.
            m612_tile_chunk (int): Positive maximum tiles per batch; defaults32.
            m612_temporal_floor (float): Exactly zero, matching M6.11 V1.
            m612_spatial_only (bool): Skip the temporal model entirely and use
                original V8 spatial logits with identical geometry and budgets.
            gate_mode (str): Stable global topk or strict threshold.
            gate_threshold (float): Finite cutoff; top-k requires zero.
            keep_ratio (float): Fine-grid top-k budget fraction.
            coarse_m (int): Free always-kept coarse tier, exactly two.
            coarse_in_budget (bool): Must be false.
            scorer_compile (bool): Must be false; this measurement remains eager.
            decode_resize_mode (str): Existing native Pillow bicubic contract.
            **kwargs (Any): Heterogeneous ordinary Qwen/HF model arguments.
        Returns:
            None.
        Raises:
            ValueError: Requested identity, compilation or pixel contract differs.
            RuntimeError: Checkpoint identity or native CUDA deployment differs.
        """
        if pruner != "m612" or _parse_bool(scorer_compile):
            raise ValueError(
                "M6.12 deployment requires pruner=m612 and eager execution"
            )
        if decode_resize_mode != NATIVE_PIL_BICUBIC_RESIZE:
            raise ValueError(
                "M6.12 requires the native Pillow bicubic Qwen pixel contract"
            )
        parsed_coarse_in_budget: bool = _parse_bool(coarse_in_budget)
        super()._init_model(
            pruner="none",
            gate_mode=gate_mode,
            gate_threshold=float(gate_threshold),
            keep_ratio=float(keep_ratio),
            coarse_m=int(coarse_m),
            coarse_in_budget=parsed_coarse_in_budget,
            scorer_compile=False,
            decode_resize_mode=decode_resize_mode,
            **kwargs,
        )
        self._m612_raw_frames: list[Image.Image] = []
        self._m612_video_metadata: object = None
        self._backend: M612Backend = M612Backend(
            self,
            m612_checkpoint=m612_checkpoint,
            m612_checkpoint_sha256=m612_checkpoint_sha256,
            m612_v8_checkpoint=m612_v8_checkpoint,
            m612_v8_checkpoint_sha256=m612_v8_checkpoint_sha256,
            m612_tile_chunk=int(m612_tile_chunk),
            m612_temporal_floor=float(m612_temporal_floor),
            m612_spatial_only=_parse_bool(m612_spatial_only),
            gate_mode=gate_mode,
            gate_threshold=float(gate_threshold),
            keep_ratio=float(keep_ratio),
            coarse_m=int(coarse_m),
            coarse_in_budget=parsed_coarse_in_budget,
        )
        self.pruner_kind = "m612"

    def _decode(self, video_path: str) -> tuple[list[Image.Image], Any]:
        """Retain raw RGB selected by the existing decoder, then apply Qwen's fit.

        LMMS's inherited frame-directory-to-MP4 conversion occurs before this
        method, unchanged. The shared decoder still owns exact frame selection,
        damaged-video fallbacks and source-clock metadata.

        Args:
            video_path (str): Existing native evaluator video path.
        Returns:
            tuple[list[Image.Image], Any]: Ordinary fitted RGB and HF metadata;
                Any reflects the shared decoder's dynamic HF metadata boundary.
        Raises:
            RuntimeError: No file-backed exact decoder clock is available.
        """
        self._m612_raw_frames = []
        self._m612_video_metadata = None
        self._backend.last_readouts = None
        native_hw: tuple[int, int] = probe_native_hw(video_path)
        target_hw: tuple[int, int]
        if self._dense_visual_token_cap is not None:
            target_hw = self._dense_decode_target(video_path)
        elif self._resolution is not None:
            target_hw = self._resolution
        else:
            target_hw = self._decode_target(*native_hw)
        raw_frames: list[Image.Image]
        metadata: Any  # Shared transformers VideoMetadata varies across environments.
        raw_frames, metadata = decode_video_at_resolution(
            video_path,
            self.max_frames_num,
            native_hw,
            fps=self._frame_policy.fps,
            frame_floor=self._frame_policy.frame_floor,
            frame_divisor=self._frame_policy.divisor,
            decode_resize_mode=NATIVE_PIL_BICUBIC_RESIZE,
        )
        if metadata is None:
            raise RuntimeError("M6.12 requires file-backed exact decoder metadata")
        fitted: list[Image.Image] = _resize_decoded_frames(
            raw_frames, target_hw, decode_resize_mode=self._decode_resize_mode
        )
        # Only output dimensions change; retain the exact indices, FPS and duration
        # used by both temporal scoring and Qwen's timestamped chat template.
        metadata.height = target_hw[0]
        metadata.width = target_hw[1]
        self._m612_raw_frames = raw_frames
        self._m612_video_metadata = metadata
        return fitted, metadata

    def _on_timing_recorded(self, doc_id: Any, timing: dict[str, Any]) -> None:
        """Publish current raw logits and release all sample-only retained state.

        Args:
            doc_id (Any): Native LMMS document identity, heterogeneous across tasks.
            timing (dict[str, Any]): Existing heterogeneous canonical timing record.
        Returns:
            None.
        Raises:
            RuntimeError: Existing raw-score artifacts conflict or are unsafe.
        """
        backend: M612Backend = cast(M612Backend, self._backend)
        readouts: PruningReadouts | None = backend.last_readouts
        try:
            if readouts is not None and self.timings_log_path:
                timing_path: Path = Path(self.timings_log_path)
                artifact: Path = _publish_readouts(
                    readouts,
                    timing_path.parent.parent / "pruning_logits",
                    task=str(timing.get("task", getattr(self, "_current_task", ""))),
                    doc_id=str(doc_id),
                )
                timing["m612_pruning_logits_path"] = str(artifact)
                timing["m612_pruning_logits_sha256"] = _sha256(artifact)
            super()._on_timing_recorded(doc_id, timing)
        finally:
            backend.last_readouts = None
            self._m612_raw_frames = []
            self._m612_video_metadata = None
