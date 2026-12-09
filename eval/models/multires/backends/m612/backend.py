# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Deploy authenticated M6.12 temporal-only weights beside frozen V8 spatial scores.

The V8 producer sees sampled native RGB, stretched directly to a 256-pixel tile
canvas derived from Qwen's fitted geometry. Spatial raw logits are area-mapped
to Qwen's grid before adjacent frames are averaged. Temporal raw logits are
averaged independently, then combined with M6.11 V1's floor-zero probability
product. F denotes frames, C=F/2 cubes, Nt tiles/frame, and H=768 channels.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from collections.abc import Callable
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import cast, NamedTuple, Protocol

import torch
from PIL import Image
from safetensors.torch import load_file
from stove.temporal_pruner._separate_product import probability_product_logits
from stove.temporal_pruner._temporal_only import TemporalFrameOutput
from torch import nn

from eval.models.multires.backends.m41.backend import (
    _stable_grouped_topk,
    M41BackendHost,
    M41PrunerBackend,
)
from eval.models.multires.backends.m63.backend import _frame_timestamps, _sha256
from eval.models.multires.context_clamp import clamp_keep_to_context, ClampResult
from eval.models.multires.geom import coarse_scale_spec, ScaleSpec
from eval.models.multires.tile_geom import (
    map_stretched_tile_logits_to_qwen_grid,
    pool_frame_pairs,
    tile_fit_target,
    TILE_PX,
)

# Resolve experiment code inside the executing source snapshot, not the checkout.
_M612_SOURCE: Path = Path(__file__).resolve().parents[5] / "exprs/M6.12"


class M612BackendHost(M41BackendHost, Protocol):
    """Typed decoder state consumed by the native M6.12 backend.

    Attributes:
        _m612_raw_frames (list[Image.Image]): Same sampled RGB frames, before fit.
        _m612_video_metadata (object): Shared decoder indices and source FPS.
    """

    _m612_raw_frames: list[Image.Image]
    _m612_video_metadata: object


class _FrozenFeatures(Protocol):
    """Typing boundary for the experiment-owned frozen V8 producer."""

    def encode_frames(
        self, frames: list[Image.Image], target_hw: tuple[int, int], tile_chunk: int
    ) -> tuple[torch.Tensor, int]:
        """Encode native RGB on the tile canvas.

        Args:
            frames (list[Image.Image]): Selected native RGB frames.
            target_hw (tuple[int, int]): Qwen fitted height and width.
            tile_chunk (int): Maximum tiles per batch.
        Returns:
            tuple[torch.Tensor, int]: BF16 features ``(F*Nt,64,H)`` and Nt.
        """
        ...

    def score(
        self, features: torch.Tensor, frame_count: int, prompt: str, tile_chunk: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute spatial scores and cached-compatible temporal inputs once.

        Args:
            features (torch.Tensor): BF16 vision groups ``(F*Nt,64,H)``.
            frame_count (int): Number of sampled frames.
            prompt (str): Full host question and answer choices.
            tile_chunk (int): Maximum tiles per batch.
        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                Summaries ``(8,F,H)``, text ``(T,1152)``, mask ``(T,)`` and
                FP32 spatial tile logits ``(F*Nt,64)``.
        """
        ...

    def score_spatial(
        self, features: torch.Tensor, prompt: str, tile_chunk: int
    ) -> torch.Tensor:
        """Return original V8 logits without collecting temporal inputs.

        Args:
            features (torch.Tensor): Native groups ``(F*Nt,64,H)``.
            prompt (str): Full benchmark question and answer choices.
            tile_chunk (int): Maximum spatial tiles per batch.
        Returns:
            torch.Tensor: FP32 tile logits ``(F*Nt,64)``.
        """
        ...


class PruningReadouts(NamedTuple):
    """One sample's unmodified raw scores, retained only until its timing hook.

    Attributes:
        spatial_frame_logits (torch.Tensor): FP32 area-mapped logits ``(F,gh,gw)``.
        temporal_frame_logits (torch.Tensor): FP32 unpooled logits ``(F,)``;
            empty ``(0,)`` for the frozen spatial-only baseline.
        joint_cube_logits (torch.Tensor): FP32 floor-zero product ``(C,gh,gw)``.
        timestamps (torch.Tensor): Exact decoder-clock seconds ``(F,)``.
        keep_mask (torch.Tensor): Final context-clamped selection ``(C,gh,gw)``.
        identity (dict[str, object]): JSON-compatible prompt/model/geometry binding.
    """

    spatial_frame_logits: torch.Tensor  # (F,gh,gw)
    temporal_frame_logits: torch.Tensor  # (F,)
    joint_cube_logits: torch.Tensor  # (C,gh,gw)
    timestamps: torch.Tensor  # (F,)
    keep_mask: torch.Tensor  # (C,gh,gw)
    identity: dict[str, object]


def _experiment_module(name: str) -> ModuleType:
    """Load an experiment module from the executing snapshot without path shadowing.

    Args:
        name (str): Module basename, either ``model`` or ``features``.
    Returns:
        ModuleType: Loaded experiment module.
    Raises:
        ImportError: The source module cannot be loaded.
    """
    module_name: str = f"_stove_m612_deployment_{name}"
    cached: ModuleType | None = sys.modules.get(module_name)
    if cached is not None:
        return cached
    spec: ModuleSpec | None = importlib.util.spec_from_file_location(
        module_name, _M612_SOURCE / f"{name}.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"M6.12 source module is unavailable: {name}")
    module: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def _load_temporal_state(
    model: nn.Module, checkpoint: Path, *, expected_sha256: str
) -> None:
    """Strictly restore M6.12's temporal-only HF Trainer namespace.

    Args:
        model (nn.Module): Exact experiment ``build_model`` result.
        checkpoint (Path): Epoch directory or its model.safetensors file.
        expected_sha256 (str): Authenticated model-file digest.
    Returns:
        None.
    Raises:
        RuntimeError: The file digest, namespace or complete tensor coverage differs.
    """
    model_path: Path = (
        checkpoint / "model.safetensors" if checkpoint.is_dir() else checkpoint
    )
    if _sha256(model_path) != expected_sha256:
        raise RuntimeError("M6.12 temporal checkpoint SHA-256 differs")
    wrapped: dict[str, torch.Tensor] = load_file(model_path, device="cpu")
    if not wrapped or any(not name.startswith("model.") for name in wrapped):
        raise RuntimeError("M6.12 Trainer checkpoint lacks its model namespace")
    state: dict[str, torch.Tensor] = {
        name.removeprefix("model."): tensor for name, tensor in wrapped.items()
    }
    # There are no frozen spatial weights to fill or M6.11 key rewrites here.
    model.load_state_dict(state, strict=True)


class M612Backend(M41PrunerBackend):
    """Reuse native grid validation/selection without loading an M4.1 scorer.

    Attributes:
        host (M612BackendHost): Qwen host retaining raw sampled RGB and metadata.
        _features (_FrozenFeatures): Authenticated frozen full V8 producer.
        _temporal_pruner (nn.Module | None): Restored FP32 M6.12 temporal model,
            absent for the frozen spatial-only baseline.
        _spatial_only (bool): Skip temporal initialization and inference entirely.
        last_readouts (PruningReadouts | None): Current sample's raw scores only.
        _last_context_clamp (ClampResult | None): Native context-budget accounting.
        keep_ratio (float): Native whole-video fine-grid top-k fraction.
    """

    def __init__(
        self,
        host: M612BackendHost,
        *,
        m612_checkpoint: str | Path | None = None,
        m612_checkpoint_sha256: str = "",
        m612_v8_checkpoint: str | Path,
        m612_v8_checkpoint_sha256: str,
        m612_tile_chunk: int = 32,
        m612_temporal_floor: float = 0.0,
        m612_spatial_only: bool = False,
        gate_mode: str = "topk",
        gate_threshold: float = 0.0,
        keep_ratio: float = 0.2,
        coarse_m: int = 2,
        coarse_in_budget: bool = False,
    ) -> None:
        """Authenticate both independent weight sources and freeze evaluation models.

        Args:
            host (M612BackendHost): Native Qwen wrapper and selected-frame state.
            m612_checkpoint (str | Path | None): Selected temporal HF checkpoint;
                omitted for the frozen spatial-only baseline.
            m612_checkpoint_sha256 (str): Temporal model digest, absent for baseline.
            m612_v8_checkpoint (str | Path): Frozen V8 Stage-3 trainable.pt.
            m612_v8_checkpoint_sha256 (str): Exact V8 checkpoint digest.
            m612_tile_chunk (int): Positive maximum tiles per batch; defaults32.
            m612_temporal_floor (float): Exactly zero, preserving M6.11 V1.
            m612_spatial_only (bool): Use original V8 scores alone; no temporal
                model or checkpoint is loaded or executed.
            gate_mode (str): Stable global ``topk`` or strict ``threshold``.
            gate_threshold (float): Finite cutoff; top-k requires zero.
            keep_ratio (float): Fine-grid top-k fraction in (0,1].
            coarse_m (int): Always-kept coarse tier, exactly two.
            coarse_in_budget (bool): Must remain false.
        Returns:
            None.
        Raises:
            ValueError: The eager floor-zero native deployment policy differs.
            RuntimeError: CUDA or authenticated source/state coverage is unavailable.
        """
        if (
            coarse_m != 2
            or coarse_in_budget
            or m612_temporal_floor != 0.0
            or m612_tile_chunk <= 0
            or gate_mode not in {"threshold", "topk"}
            or not 0.0 < keep_ratio <= 1.0
            or not math.isfinite(gate_threshold)
            or (gate_mode == "topk" and gate_threshold != 0.0)
        ):
            raise ValueError(
                "M6.12 requires floor-zero eager scoring and free coarse_m=2"
            )
        self.host: M612BackendHost = host
        self._device: torch.device = torch.device(host._device)
        if self._device.type != "cuda":
            raise RuntimeError("M6.12 native deployment requires CUDA")
        self.keep_ratio: float = keep_ratio
        self._gate_mode: str = gate_mode
        self._gate_threshold: float = gate_threshold
        self._tile_chunk: int = m612_tile_chunk
        self._spatial_only: bool = m612_spatial_only
        self._last_context_clamp: ClampResult | None = None
        self.last_readouts: PruningReadouts | None = None
        self._temporal_sha256: str = m612_checkpoint_sha256
        self._v8_sha256: str = m612_v8_checkpoint_sha256
        v8_path: Path = Path(m612_v8_checkpoint)
        if _sha256(v8_path) != self._v8_sha256:
            raise RuntimeError("M6.12 frozen V8 checkpoint SHA-256 differs")
        self._temporal_pruner: nn.Module | None = None
        if self._spatial_only:
            if m612_checkpoint or m612_checkpoint_sha256:
                raise ValueError("spatial-only V8 must not bind a temporal checkpoint")
        else:
            if not m612_checkpoint or not m612_checkpoint_sha256:
                raise ValueError("M6.12 temporal deployment requires its checkpoint")
            model_module: ModuleType = _experiment_module("model")
            builder: Callable[[Path], nn.Module] = cast(
                Callable[[Path], nn.Module], model_module.build_model
            )
            candidate: nn.Module = builder(v8_path)
            _load_temporal_state(
                candidate, Path(m612_checkpoint), expected_sha256=self._temporal_sha256
            )
            self._temporal_pruner = (
                candidate.to(self._device, dtype=torch.float32)
                .requires_grad_(False)
                .eval()
            )
        # Authenticate temporal bytes/coverage before building either GPU tower.
        feature_module: ModuleType = _experiment_module("features")
        feature_loader: Callable[[Path, torch.device], _FrozenFeatures] = cast(
            Callable[[Path, torch.device], _FrozenFeatures],
            feature_module.FrozenV8Features.load,
        )
        self._features: _FrozenFeatures = feature_loader(v8_path, self._device)

    def num_scales(self) -> int:
        """Return the unchanged native coarse-plus-fine scale count.

        Returns:
            int: Exactly two.
        """
        return 2

    def plan_scales(
        self,
        frames: list[Image.Image],
        prompt: str,
        base_inputs: object,
        *,
        question: str | None = None,
    ) -> list[ScaleSpec]:
        """Score the exact selected RGB/clock and reuse native M6.11 V1 packing.

        Args:
            frames (list[Image.Image]): Qwen-fitted frames in sampled order.
            prompt (str): Unchanged full host question and answer choices.
            base_inputs (object): Processor outputs defining the dense Qwen grid.
            question (str | None): Optional raw question, bound for artifact identity.
        Returns:
            list[ScaleSpec]: Free coarse_m=2 followed by context-clamped fine grid.
        Raises:
            RuntimeError: Raw frames, decoder clock or scorer geometry differs.
        """
        self.last_readouts = None
        grid_t: int
        gh: int
        gw: int
        proc_h: int
        proc_w: int
        grid_t, gh, gw, proc_h, proc_w = self._base_geom(base_inputs)
        self._validate_frames(frames, grid_t=grid_t, proc_h=proc_h, proc_w=proc_w)
        raw_frames: list[Image.Image] = self.host._m612_raw_frames
        if not raw_frames or len(raw_frames) != len(frames):
            raise RuntimeError(
                "M6.12 requires the same selected raw RGB frames as Qwen"
            )
        native_hw: tuple[int, int] = (raw_frames[0].height, raw_frames[0].width)
        if any(
            frame.mode != "RGB" or frame.size != native_hw[::-1] for frame in raw_frames
        ):
            raise RuntimeError("M6.12 raw RGB geometry must be uniform")
        score_hw: tuple[int, int] = tile_fit_target(proc_h, proc_w, "stretch")
        timestamps: torch.Tensor = _frame_timestamps(  # (1,F)
            self.host._m612_video_metadata, len(frames), self._device
        )
        with self.host.timer("prune_ms"), self.host.timer("prune_total_ms"):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                with self.host.timer("m612_vision_ms"):
                    features, tiles_per_frame = self._features.encode_frames(
                        raw_frames, (proc_h, proc_w), self._tile_chunk
                    )  # (F*Nt,64,H), Nt
                with self.host.timer("m612_spatial_ms"):
                    tile_logits: torch.Tensor  # (F*Nt,64)
                    if self._spatial_only:
                        tile_logits = self._features.score_spatial(
                            features, prompt, self._tile_chunk
                        )
                    else:
                        summaries, text, text_mask, tile_logits = self._features.score(
                            features, len(frames), prompt, self._tile_chunk
                        )  # (8,F,H), (T,1152), (T,), (F*Nt,64)
                del features
                if tiles_per_frame != (score_hw[0] // TILE_PX) * (
                    score_hw[1] // TILE_PX
                ) or tile_logits.shape != (len(frames) * tiles_per_frame, 64):
                    raise RuntimeError(
                        "M6.12 V8 output differs from its stretch tile grid"
                    )
                temporal: torch.Tensor = torch.empty(  # (0,) when absent
                    0, device=self._device, dtype=torch.float32
                )
                if not self._spatial_only:
                    valid_frames: torch.Tensor = torch.ones(  # (1,F)
                        (1, len(frames)), device=self._device, dtype=torch.bool
                    )
                    with self.host.timer("m612_temporal_ms"):
                        output: TemporalFrameOutput = cast(
                            nn.Module, self._temporal_pruner
                        )(
                            summaries.unsqueeze(0),
                            text.unsqueeze(0),
                            timestamps,
                            valid_frames,
                            text_mask.unsqueeze(0),
                        )
                    temporal = output.temporal_logits[0].float()  # (F,)
                    if temporal.shape != (
                        len(frames),
                    ) or output.valid_frame_mask.shape != (1, len(frames)):
                        raise RuntimeError(
                            "M6.12 temporal output differs from selected frames"
                        )
                # Area-overlap uses matmul: explicitly leave BF16 autocast so
                # raw logits are accumulated in FP32, as the native mapper intends.
                with self.host.timer("m612_score_map_ms"), torch.autocast(
                    "cuda", enabled=False
                ):
                    spatial: torch.Tensor = map_stretched_tile_logits_to_qwen_grid(
                        tile_logits.float().reshape(len(frames), tiles_per_frame, 64),
                        tile_rows=score_hw[0] // TILE_PX,
                        tile_columns=score_hw[1] // TILE_PX,
                        score_h=score_hw[0],
                        score_w=score_hw[1],
                        gh=gh,
                        gw=gw,
                    )  # (F,gh,gw)
                    # Average each raw readout independently BEFORE multiplying
                    # probabilities, exactly as SeparateProductPruner floor0.
                    spatial_cubes: torch.Tensor = pool_frame_pairs(
                        spatial, frame_pool="mean"
                    )  # (C,gh,gw)
                    joint: torch.Tensor = spatial_cubes  # (C,gh,gw), FP32
                    if not self._spatial_only:
                        temporal_cubes: torch.Tensor = temporal.reshape(grid_t, 2).mean(
                            dim=1
                        )  # (C,)
                        joint = probability_product_logits(
                            spatial_cubes,
                            temporal_cubes[:, None, None],
                            temporal_floor=0.0,
                        )  # (C,gh,gw), FP32
        coarse: ScaleSpec = coarse_scale_spec(proc_h, proc_w, 2, gh, gw)
        keep: torch.Tensor = (  # (C,gh,gw)
            _stable_grouped_topk(joint, self.keep_ratio, 0)
            if self._gate_mode == "topk"
            else joint > self._gate_threshold
        )
        clamp: ClampResult = clamp_keep_to_context(
            joint,
            keep,
            coarse_tokens=grid_t * coarse.scale_grid[0] * coarse.scale_grid[1],
        )
        self._last_context_clamp = clamp
        identity: dict[str, object] = {
            "schema_version": "m612-native-pruning-logits-v1",
            "temporal_checkpoint_sha256": self._temporal_sha256,
            "v8_checkpoint_sha256": self._v8_sha256,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "question_sha256": hashlib.sha256(
                (prompt if question is None else question).encode("utf-8")
            ).hexdigest(),
            "frame_indices": getattr(self.host._m612_video_metadata, "frames_indices"),
            "source_fps": getattr(self.host._m612_video_metadata, "fps"),
            "native_hw": list(native_hw),
            "qwen_hw": [proc_h, proc_w],
            "score_hw": list(score_hw),
            "spatial_shape": list(spatial.shape),
            "temporal_shape": list(temporal.shape),
            "joint_shape": list(joint.shape),
            "gate_mode": self._gate_mode,
            "gate_threshold": self._gate_threshold,
            "keep_ratio": self.keep_ratio,
            "temporal_floor": 0.0,
            "tile_chunk": self._tile_chunk,
        }
        if self._spatial_only:
            identity.update(
                schema_version="m18-native-spatial-pruning-logits-v1",
                temporal_checkpoint_sha256=None,
                temporal_floor=None,
                spatial_only=True,
            )
        self.last_readouts = PruningReadouts(
            spatial, temporal, joint, timestamps[0], clamp.mask, identity
        )
        fine: ScaleSpec = ScaleSpec(
            resize_ops=None,
            keep=clamp.mask,
            all_kept=False,
            scale_grid=(gh, gw),
            finest=(gh, gw),
            scores=None,
        )
        return [coarse, fine]
