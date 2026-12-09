# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Deploy one trained M6.3 temporal pruner on Qwen-aligned frame pairs.

This is intentionally a thin specialization of the audited M4.1 native-NaFlex
backend.  It reuses that backend's authenticated export loading and GPU image
preprocessing, then replaces spatial-only scoring with the trained M6.3 joint
head. Fine patches use strict positive logits by default, or M4.1's stable
whole-video top-k for budget sweeps. The always-kept ``m=2`` tier is independent.
"""

from __future__ import annotations

import hashlib
import math
import re
import sys
from pathlib import Path
from typing import cast, Protocol

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from stove.pruner import NAFLEX_MAX_PATCHES, NaFlexVisionInputs, Pruner, tokenize_prompt
from stove.pruner._blocks import ScoreHead
from stove.temporal_pruner import (
    AddbackCadence,
    build_m41_inference_pruner,
    EveryLayerAddbackPruner,
    JointPrunerOutput,
    OneTimeAddbackPruner,
    SpatialEncoding,
    TemporalPrunerBatch,
)
from stove.temporal_pruner._m41 import (
    _split_text_encoder,
    M41PatchScoreHead,
    M41SpatialPrunerAdapter,
    M41TemporalPromptEncoder,
)
from stove.temporal_pruner._model import _TemporalPrunerBase
from stove.temporal_pruner._scorer_fusion import (
    ScorerFusionPruner,
    ScorerFusionTrainingPruner,
)
from stove.temporal_pruner._separate_product import (
    FrameRelevanceOutput,
    SeparateProductPruner,
)

from eval.models.multires.backends.m41.backend import (
    _stable_grouped_topk,
    M41_BATCHING_CONTRACT,
    M41_GEOMETRY_CONTRACT,
    M41BackendHost,
    M41PrunerBackend,
)
from eval.models.multires.backends.m41.preprocess import (
    resize_uint8_bilinear,
    stage_rgb_frames,
    vision_inputs_from_uint8,
)
from eval.models.multires.context_clamp import clamp_keep_to_context, ClampResult
from eval.models.multires.geom import coarse_scale_spec, ScaleSpec

# Final Stage-3 best-AP native-NaFlex export consumed by M6.3.1 and M6.3.4.
M63_M41_CONTRACT_SHA256: str = (
    "6ec45f0546f095b9f3aa7a67314de845d051e64a9e46635f743d5aac786ba732"
)


class M63BackendHost(M41BackendHost, Protocol):
    """Qwen host fields consumed only by M6.3 temporal deployment.

    Attributes:
        _m63_video_metadata (object): Exact decoder metadata for the current clip.
    """

    _m63_video_metadata: object


TemporalInferencePruner = (
    OneTimeAddbackPruner | EveryLayerAddbackPruner | ScorerFusionPruner
)


def _sha256(path: Path) -> str:
    """Hash one regular file.

    Args:
        path (Path): File to authenticate.

    Returns:
        str: Lowercase SHA-256 digest.

    Raises:
        RuntimeError: The path is absent or indirect.
    """
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"M6.3 checkpoint is missing or indirect: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# M6.4 V3 trains only the cached vision suffix and names it
# adapter.vision_tail.layers.{0,1}; those modules are deep copies of source
# vision blocks six and seven (exprs/M6.4.3_dpo_training/m643/runtime.py
# VisionTail.__init__), so they load onto the inference tower's layers 6/7.
_V3_VISION_TAIL_LAYER: re.Pattern[str] = re.compile(
    r"^adapter\.vision_tail\.layers\.([01])\."
)


def _rename_v3_vision_tail(
    state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Map M6.4 V3 vision-tail names onto the inference tower's layer names.

    ``adapter.vision_tail.layers.{0,1}.<rest>`` becomes
    ``adapter.vision_encoder.layers.{6,7}.<rest>``. M6.3 checkpoints carry no
    such key, so for them this returns an equal dict with identical ordering.

    Args:
        state (dict[str, torch.Tensor]): Prefix-stripped checkpoint tensors.

    Returns:
        dict[str, torch.Tensor]: Same tensors under inference-tower names.

    Raises:
        RuntimeError: A renamed key would overwrite a vision-encoder key that
            the checkpoint already carries, silently dropping one tensor.
    """
    renamed: dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        # count=1: only the anchored layer prefix is rewritten, never a
        # coincidental occurrence later in the parameter path.
        target: str = _V3_VISION_TAIL_LAYER.sub(
            lambda match: f"adapter.vision_encoder.layers.{int(match.group(1)) + 6}.",
            name,
            count=1,
        )
        if target != name and target in state:
            raise RuntimeError(
                f"M6.4 V3 vision-tail rename collides with an existing key: {target}"
            )
        renamed[target] = tensor
    return renamed


def _load_trained_state(
    model: TemporalInferencePruner,
    checkpoint: Path,
    *,
    expected_sha256: str,
) -> None:
    """Overlay one HF Trainer checkpoint onto a fresh best-AP candidate.

    Legacy training caches the whole vision tower and text prefix, leaving
    their parameters absent. Vision-tail training includes exactly the complete
    original vision layers at indices six/seven (blocks seven/eight); embeddings
    and frozen blocks must remain
    absent. Missing frozen parameters retain the authenticated source values
    constructed by :func:`build_m41_inference_pruner`.

    An M6.4 V3 checkpoint names that same vision tail
    ``adapter.vision_tail.layers.{0,1}``, so those keys are renamed onto layers
    six/seven before coverage is checked; M6.3 checkpoints carry no such key and
    are therefore left exactly as before.

    Auxiliary spatial/temporal heads are optional training-only state. Scorer
    fusion instead deploys its inherited spatial head. Its training-shaped
    model also restores the temporal readout for M6.10's separate scores;
    the original joint-only model still excludes it. Frozen tower prefixes
    retain authenticated source weights while restoring both live suffixes.

    Args:
        model (TemporalInferencePruner): Fresh architecture-specific candidate.
        checkpoint (Path): HF checkpoint directory or ``model.safetensors``.
        expected_sha256 (str): Exact model-file digest from M6.3.5.

    Returns:
        None.

    Raises:
        RuntimeError: Bytes, key prefixes, or strict tensor coverage differ, or
            a V3 vision-tail key collides with a vision-encoder key.
    """
    model_path: Path = (
        checkpoint / "model.safetensors" if checkpoint.is_dir() else checkpoint
    )
    if _sha256(model_path) != expected_sha256:
        raise RuntimeError("M6.3 checkpoint SHA-256 differs")
    wrapped_state: dict[str, torch.Tensor] = load_file(model_path, device="cpu")
    if not wrapped_state or any(
        not name.startswith("model.") for name in wrapped_state
    ):
        raise RuntimeError("M6.3 Trainer checkpoint lacks the model namespace")
    # V5q retains the every-layer architecture but adds learned pooling keys.
    # Configure once at restoration, never inside the scoring hot path.
    if isinstance(model, EveryLayerAddbackPruner) and any(
        name.startswith("model.summary_poolers.") for name in wrapped_state
    ):
        model.enable_attention_summaries()
    auxiliary_prefixes: tuple[str, ...]
    if isinstance(model, ScorerFusionTrainingPruner):
        auxiliary_prefixes = ()
    elif isinstance(model, ScorerFusionPruner):
        auxiliary_prefixes = ("model.temporal_head.",)
    else:
        auxiliary_prefixes = ("model.spatial_head.", "model.temporal_head.")
    state: dict[str, torch.Tensor] = {
        name.removeprefix("model."): tensor
        for name, tensor in wrapped_state.items()
        if not name.startswith(auxiliary_prefixes)
    }
    state = _rename_v3_vision_tail(state)
    expected_missing: set[str] = {
        name
        for name in model.state_dict()
        if name.startswith(("adapter.vision_encoder.", "adapter.text_encoder."))
    }
    present_vision: set[str] = {
        name for name in state if name.startswith("adapter.vision_encoder.")
    }
    if present_vision:
        expected_tail: set[str] = {
            name
            for name in expected_missing
            if name.startswith(
                ("adapter.vision_encoder.layers.6.", "adapter.vision_encoder.layers.7.")
            )
        }
        if present_vision != expected_tail:
            raise RuntimeError("M6.3 checkpoint vision tail tensor coverage differs")
        expected_missing.difference_update(present_vision)
    incompatible: torch.nn.modules.module._IncompatibleKeys = model.load_state_dict(
        state,
        strict=False,
    )
    if (
        set(incompatible.missing_keys) != expected_missing
        or incompatible.unexpected_keys
    ):
        raise RuntimeError(
            "M6.3 checkpoint tensor coverage differs: "
            f"missing={incompatible.missing_keys[:3]} "
            f"unexpected={incompatible.unexpected_keys[:3]}"
        )


class _ScorerFusionAdapter(M41SpatialPrunerAdapter):
    """Preserve the training cache's BF16 boundary after the full vision tower."""

    def encode_vision(self, batch: TemporalPrunerBatch) -> SpatialEncoding:
        """Run the raw-input tower, then apply the existing block-eight cache cast.

        Args:
            batch (TemporalPrunerBatch): Full raw-patch inputs and frame geometry.

        Returns:
            SpatialEncoding: Shared original/refined states ``(B,F,P,H)`` in BF16.
        """
        encoded: SpatialEncoding = super().encode_vision(batch)
        hidden: torch.Tensor = encoded.original_patches.to(torch.bfloat16)  # (B,F,P,H)
        return SpatialEncoding(hidden, hidden)


def _build_scorer_fusion_pruner(
    source: Pruner,
    checkpoint: Path,
    *,
    restore_temporal_head: bool = False,
) -> ScorerFusionPruner:
    """Build the exact mean/q model around full raw-input source towers.

    Training retains only vision blocks seven/eight and cached text inputs.
    Deployment keeps complete authenticated towers, then overlays those trained
    suffixes. Learned summary keys distinguish q checkpoints without a new
    deployment flag; strict tensor coverage rejects an incompatible model.

    Args:
        source (Pruner): Authenticated spatial source with full towers.
        checkpoint (Path): Completed HF checkpoint directory or model file.
        restore_temporal_head (bool): Construct the training-shaped model for
            M6.10's trained frame readout; default keeps joint-only deployment.

    Returns:
        ScorerFusionPruner: Mean/q model before trained-state restoration,
            including the auxiliary temporal head when explicitly requested.

    Raises:
        ValueError: The source does not satisfy the inherited adapter contract.
    """
    text_prefix, text_tail = _split_text_encoder(source)
    adapter: M41SpatialPrunerAdapter = _ScorerFusionAdapter(source, text_prefix)
    adapter.assume_no_patch_padding = True
    model_class: type[ScorerFusionPruner] = (
        ScorerFusionTrainingPruner if restore_temporal_head else ScorerFusionPruner
    )
    model: ScorerFusionPruner = model_class(
        adapter=adapter,
        temporal_prompt=M41TemporalPromptEncoder(adapter.head),
        spatial_head=M41PatchScoreHead(cast(ScoreHead, source.head.score_head)),
        text_tail=text_tail,
        hidden_size=adapter.hidden_size,
        depth=adapter.depth,
    )
    model_path: Path = (
        checkpoint / "model.safetensors" if checkpoint.is_dir() else checkpoint
    )
    with safe_open(model_path, framework="pt", device="cpu") as stored:
        if any(name.startswith("model.summary_poolers.") for name in stored.keys()):
            model.enable_attention_summaries()
    return model


def _frame_timestamps(
    metadata: object, frame_count: int, device: torch.device
) -> torch.Tensor:
    """Convert exact decoder indices and source FPS to physical seconds.

    Args:
        metadata (object): Transformers ``VideoMetadata`` from shared decoding.
        frame_count (int): Number of decoded frames presented to the pruner.
        device (torch.device): Scoring device.

    Returns:
        torch.Tensor: Decoder-clock seconds shaped ``(1, F)``.

    Raises:
        RuntimeError: Metadata lacks the exact sampled indices or source FPS.
    """
    indices_value: object = getattr(metadata, "frames_indices", None)
    fps_value: object = getattr(metadata, "fps", None)
    if (
        not isinstance(indices_value, list)
        or len(indices_value) != frame_count
        or any(
            isinstance(index, bool) or not isinstance(index, int)
            for index in indices_value
        )
        or isinstance(fps_value, bool)
        or not isinstance(fps_value, (int, float))
        or float(fps_value) <= 0.0
    ):
        raise RuntimeError("M6.3 requires exact decoder frame indices and source FPS")
    indices: torch.Tensor = torch.tensor(  # (F,)
        indices_value,
        dtype=torch.float32,
        device=device,
    )
    return (indices / float(fps_value)).unsqueeze(0)  # (1,F)


def _strict_joint_keep_grid(
    output: JointPrunerOutput,
    *,
    grid_t: int,
    grid_height: int,
    grid_width: int,
    gate_threshold: float = 0.0,
) -> torch.Tensor:
    """Apply the deployed raw-logit boundary on the exact Qwen cube grid.

    Args:
        output (JointPrunerOutput): Joint-only temporal-pruner output.
        grid_t (int): Qwen temporal cube count.
        grid_height (int): Qwen merged-group rows.
        grid_width (int): Qwen merged-group columns.
        gate_threshold (float): Strict FP32 raw-logit cutoff; zero is the default.

    Returns:
        torch.Tensor: Boolean keep grid shaped ``(grid_t, grid_height, grid_width)``.

    Raises:
        RuntimeError: Joint logits do not match Qwen's cube-patch grid.
    """
    logits: torch.Tensor = output.joint_logits[0].float()  # (L,P)
    expected: tuple[int, int] = (grid_t, grid_height * grid_width)
    if tuple(logits.shape) != expected:
        raise RuntimeError(
            "M6.3 joint logits differ from Qwen grid: "
            f"{tuple(logits.shape)} != {expected}"
        )
    keep: torch.Tensor = (  # (L,P)
        (logits > gate_threshold)
        & output.patch_mask[0]
        & output.valid_cube_mask[0].unsqueeze(-1)
    )
    return keep.reshape(grid_t, grid_height, grid_width)


def _topk_joint_keep_grid(
    output: JointPrunerOutput,
    *,
    grid_t: int,
    grid_height: int,
    grid_width: int,
    keep_ratio: float,
) -> torch.Tensor:
    """Rank joint logits globally with M4.1's exact budget and tie convention.

    Args:
        output (JointPrunerOutput): Joint logits on the dense Qwen cube grid.
        grid_t (int): Temporal cube count.
        grid_height (int): Merged-group rows.
        grid_width (int): Merged-group columns.
        keep_ratio (float): Fine-grid fraction; coarse tokens are outside it.

    Returns:
        torch.Tensor: Boolean mask shaped ``(grid_t, grid_height, grid_width)``.
    """
    logits: torch.Tensor = output.joint_logits[0].float()  # (L,P)
    valid: torch.Tensor = output.patch_mask[0] & output.valid_cube_mask[  # (L,P)
        0
    ].unsqueeze(-1)
    ranked: torch.Tensor = logits.masked_fill(~valid, -torch.inf).reshape(  # (L,gh,gw)
        grid_t, grid_height, grid_width
    )
    return _stable_grouped_topk(ranked, keep_ratio, 0) & valid.reshape_as(ranked)


class M63TemporalPrunerBackend(M41PrunerBackend):
    """Run one trained temporal architecture and select its joint mask.

    Attributes:
        _temporal_pruner (TemporalTrainingPruner): Strictly loaded eager model.
    """

    def __init__(
        self,
        host: M63BackendHost,
        *,
        m41_export: str | Path,
        m41_contract_sha256: str,
        m63_checkpoint: str | Path,
        m63_checkpoint_sha256: str,
        m63_architecture: str,
        m41_score_batch_size: int,
        m63_source_kind: str = "m41",
        m63_temporal_floor: float = 0.0,
        m63_temporal_logit_threshold: float | None = None,
        m41_geometry_contract: str = M41_GEOMETRY_CONTRACT,
        m41_batching_contract: str = M41_BATCHING_CONTRACT,
        gate_mode: str = "threshold",
        gate_threshold: float = 0.0,
        keep_ratio: float = 0.2,
        coarse_m: int = 2,
        coarse_in_budget: bool = False,
    ) -> None:
        """Load the best-AP source, construct the candidate, and overlay training.

        Args:
            host (M63BackendHost): Qwen wrapper and current decoder metadata.
            m41_export (str | Path): Exact best-AP M4.1 export.
            m41_contract_sha256 (str): Exact export contract digest.
            m63_checkpoint (str | Path): Selected HF checkpoint directory/file.
            m63_checkpoint_sha256 (str): Exact checkpoint model digest.
            m63_architecture (str): Add-back cadence, ``scorer_fusion``, or
                M6.10's ``separate_product``;
                mean/q summaries are inferred from authenticated tensor keys.
            m41_score_batch_size (int): Retained M4.1 deployment batch contract.
            m63_source_kind (str): Authenticated M4.1 or M4.9 text-SO400M source.
            m63_temporal_floor (float): Separate-product multiplier floor in [0,1].
                Zero preserves M6.10 V1; nonzero requires ``separate_product``.
            m63_temporal_logit_threshold (float | None): Optional inclusive raw
                frame-logit cutoff for hard temporal gating. Spatial selection
                uses spatial scores alone over the original full video; then
                each original frame pair survives if either frame passes.
            m41_geometry_contract (str): Exact GPU preprocessing contract.
            m41_batching_contract (str): Exact surveyed batching contract.
            gate_mode (str): Strict ``threshold`` default or stable global ``topk``.
            gate_threshold (float): Finite raw-logit cutoff; top-k requires zero.
            keep_ratio (float): Fine-grid fraction used only in top-k mode.
            coarse_m (int): Always-kept coarse tier; exactly two.
            coarse_in_budget (bool): Must remain false.

        Returns:
            None.

        Raises:
            ValueError: Deployment policy differs from hard-dev ``m=2``.
            RuntimeError: Source or trained checkpoint identity differs.
        """
        if m63_source_kind not in {"m41", "m49_text_so400m"}:
            raise ValueError("unsupported M6.3 source architecture")
        if m63_source_kind == "m41" and m41_contract_sha256 != M63_M41_CONTRACT_SHA256:
            raise RuntimeError("M6.3 deployment requires the final best-AP M4.1 export")
        if coarse_m != 2 or coarse_in_budget:
            raise ValueError("M6.3 hard-dev requires free always-kept coarse_m=2")
        parsed_temporal_floor: float = float(m63_temporal_floor)
        if not 0.0 <= parsed_temporal_floor <= 1.0 or (
            parsed_temporal_floor != 0.0 and m63_architecture != "separate_product"
        ):
            raise ValueError("m63_temporal_floor requires separate_product and [0,1]")
        self._temporal_logit_threshold: float | None = (
            None
            if m63_temporal_logit_threshold is None
            else float(m63_temporal_logit_threshold)
        )
        if self._temporal_logit_threshold is not None and (
            not math.isfinite(self._temporal_logit_threshold)
            or m63_architecture != "separate_product"
            or parsed_temporal_floor != 0.0
        ):
            raise ValueError(
                "hard temporal gating requires separate_product, a finite "
                "temporal logit threshold, and temporal_floor=0"
            )
        parsed_gate_threshold: float = float(gate_threshold)
        if not math.isfinite(parsed_gate_threshold):
            raise ValueError("M6.3 gate_threshold must be finite")
        if gate_mode == "topk" and parsed_gate_threshold != 0.0:
            raise ValueError("M6.3 top-k requires gate_threshold=0")
        cadence: AddbackCadence | None = None
        if m63_architecture not in {"scorer_fusion", "separate_product"}:
            try:
                cadence = AddbackCadence(m63_architecture)
            except ValueError as error:
                raise ValueError(
                    f"unsupported M6.3 architecture: {m63_architecture}"
                ) from error
        if m63_source_kind == "m41":
            super().__init__(
                host,
                m41_export=m41_export,
                m41_contract_sha256=m41_contract_sha256,
                m41_geometry_contract=m41_geometry_contract,
                m41_batching_contract=m41_batching_contract,
                m41_score_batch_size=m41_score_batch_size,
                gate_mode=gate_mode,
                keep_ratio=keep_ratio,
                gate_threshold=parsed_gate_threshold,
                coarse_m=coarse_m,
                coarse_in_budget=coarse_in_budget,
            )
        else:
            # The wider M4.9 text tower is an authenticated source wrapper,
            # not a legacy M4.1 export. Reuse the training source loader.
            source_root: str = str(
                Path(__file__).resolve().parents[5] / "exprs/M6.3.1_weight_transfer"
            )
            if source_root not in sys.path:
                sys.path.insert(0, source_root)
            from m631.source import load_source_export, LoadedM49Source

            if (
                m41_geometry_contract != M41_GEOMETRY_CONTRACT
                or m41_batching_contract != M41_BATCHING_CONTRACT
                or m41_score_batch_size <= 0
                or gate_mode not in {"threshold", "topk"}
                or not 0.0 <= keep_ratio <= 1.0
            ):
                raise ValueError("M6.3 deployment geometry or policy differs")
            loaded: LoadedM49Source = load_source_export(
                Path(m41_export), expected_contract_sha256=m41_contract_sha256
            )
            if loaded.identity.source_kind != m63_source_kind:
                raise RuntimeError("M6.3 source architecture differs")
            self.host = host
            self._device = torch.device(host._device)
            if self._device.type != "cuda":
                raise RuntimeError("M6.3 deployment requires CUDA")
            self.keep_ratio = keep_ratio
            self._gate_mode = gate_mode
            self._gate_threshold: float = parsed_gate_threshold
            self._route = "naflex"
            self._pruner = loaded.model
            self._tokenizer = loaded.tokenizer
            self._last_context_clamp = None
        if self._route != "naflex":
            raise RuntimeError("M6.3 deployment requires native whole-frame NaFlex")
        candidate: TemporalInferencePruner = (
            _build_scorer_fusion_pruner(
                self._pruner,
                Path(m63_checkpoint),
                restore_temporal_head=m63_architecture == "separate_product",
            )
            if m63_architecture in {"scorer_fusion", "separate_product"}
            else build_m41_inference_pruner(self._pruner, cast(AddbackCadence, cadence))
        )
        # _validate_frames requires uniform 32-aligned Qwen frames; the native
        # half-res packer creates exactly H/16*W/16 real patches, never padding.
        # Enable unmasked spatial PSA without a per-layer GPU mask reduction.
        candidate.adapter.assume_no_patch_padding = True
        _load_trained_state(
            candidate,
            Path(m63_checkpoint),
            expected_sha256=m63_checkpoint_sha256,
        )
        candidate.to(self._device, dtype=torch.float32)
        candidate.requires_grad_(False)
        candidate.eval()
        # Restore against M6.9's original namespace before wrapping its two
        # trained readouts. Existing scorer-fusion deployment is unchanged.
        self._temporal_pruner: TemporalInferencePruner | SeparateProductPruner = (
            SeparateProductPruner(
                cast(ScorerFusionTrainingPruner, candidate), parsed_temporal_floor
            )
            if m63_architecture == "separate_product"
            else candidate
        )
        # The fresh candidate owns independent tower copies; release the source
        # model retained by M41PrunerBackend before the first sample.
        del self._pruner

    def num_scales(self) -> int:
        """Return the fixed coarse-plus-fine scale count.

        Returns:
            int: Exactly two.
        """
        return 2

    def prepare_vision_inputs(self, frames: list[Image.Image]) -> NaFlexVisionInputs:
        """Prepare the native NaFlex pixels independently of the question.

        Args:
            frames (list[Image.Image]): Positive even, uniform 32-aligned RGB frames.

        Returns:
            NaFlexVisionInputs: Exact FP32 half-resolution patches ``(F,P,768)``.

        Raises:
            RuntimeError: Frames violate the native grid or authenticated patch cap.
        """
        if not frames:
            raise RuntimeError("M6.3 requires a nonempty frame sequence")
        proc_h: int = frames[0].height
        proc_w: int = frames[0].width
        self._validate_frames(
            frames, grid_t=len(frames) // 2, proc_h=proc_h, proc_w=proc_w
        )
        if (proc_h // 32) * (proc_w // 32) > NAFLEX_MAX_PATCHES:
            raise RuntimeError(
                "M6.3 native NaFlex grid exceeds its authenticated patch cap"
            )
        with self.host.timer("m41_vision_h2d_ms"):
            device_frames: torch.Tensor = stage_rgb_frames(
                frames, self._device
            )  # (F,3,H,W)
        with self.host.timer("m41_frame_prep_ms"):
            half_frames: torch.Tensor = resize_uint8_bilinear(
                device_frames,
                (proc_h // 2, proc_w // 2),
            )  # (F,3,H/2,W/2)
            return cast(
                NaFlexVisionInputs,
                vision_inputs_from_uint8(half_frames, "naflex"),
            )

    def plan_scales(
        self,
        frames: list[Image.Image],
        prompt: str,
        base_inputs: object,
        *,
        question: str | None = None,
        prepared_vision: NaFlexVisionInputs | None = None,
    ) -> list[ScaleSpec]:
        """Score Qwen frame-pair cubes and emit coarse then selected fine mask.

        Args:
            frames (list[Image.Image]): Exact decoded Qwen frames.
            prompt (str): Full host-formatted question and choices, as in M4.9.
            base_inputs (object): Qwen processor outputs defining its native grid.
            question (str | None): Unused raw question; retained for the host API.
            prepared_vision (NaFlexVisionInputs | None): Optional exact result of
                ``prepare_vision_inputs`` for these frames; contains no text states.
                Reuse it unchanged on this backend's device. Its FP32 pixels,
                all-valid mask, and spatial grid must belong to these frames.

        Returns:
            list[ScaleSpec]: Always-kept ``m=2`` coarse scale and pruned fine scale.

        Raises:
            RuntimeError: Decoder clock or Qwen/NaFlex geometry differs, or the
                always-kept coarse tier alone exceeds the shared context budget.
        """
        del question  # Match M4.9's full host-formatted prompt conditioning.
        grid_t: int
        gh: int
        gw: int
        proc_h: int
        proc_w: int
        grid_t, gh, gw, proc_h, proc_w = self._base_geom(base_inputs)
        self._validate_frames(frames, grid_t=grid_t, proc_h=proc_h, proc_w=proc_w)
        if gh * gw > NAFLEX_MAX_PATCHES:
            raise RuntimeError(
                "M6.3 native NaFlex grid exceeds its authenticated patch cap: "
                f"{gh}x{gw}>{NAFLEX_MAX_PATCHES}"
            )
        coarse: ScaleSpec = coarse_scale_spec(proc_h, proc_w, 2, gh, gw)
        if self._gate_mode == "topk" and self.keep_ratio == 0.0:
            # K=0 is a coarse-only baseline: preserve the empty fine tier so
            # shared token accounting still distinguishes coarse from fine.
            self._last_context_clamp = None
            return [
                coarse,
                ScaleSpec(
                    resize_ops=None,
                    keep=torch.zeros(
                        (grid_t, gh, gw), dtype=torch.bool, device=self._device
                    ),
                    all_kept=False,
                    scale_grid=(gh, gw),
                    finest=(gh, gw),
                    scores=None,
                ),
            ]
        token_ids_cpu: torch.Tensor
        token_mask_cpu: torch.Tensor
        token_ids_cpu, token_mask_cpu = tokenize_prompt(self._tokenizer, prompt)
        with self.host.timer("prune_ms"), self.host.timer("prune_total_ms"):
            vision: NaFlexVisionInputs = (
                self.prepare_vision_inputs(frames)
                if prepared_vision is None
                else prepared_vision
            )
            timestamps: torch.Tensor = _frame_timestamps(
                cast(M63BackendHost, self.host)._m63_video_metadata,
                len(frames),
                self._device,
            )  # (1,F)
            batch: TemporalPrunerBatch = TemporalPrunerBatch(
                vision_inputs=vision.pixel_values.unsqueeze(0),  # (1,F,P,768)
                text_inputs=token_ids_cpu.unsqueeze(0).to(self._device),  # (1,C,64)
                patch_mask=vision.pixel_attention_mask.unsqueeze(0),  # (1,F,P)
                frame_timestamps=timestamps,
                spatial_shapes=vision.spatial_shapes.unsqueeze(0),  # (1,F,2)
                text_attention_mask=token_mask_cpu.unsqueeze(0).to(self._device),
            )
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                output: JointPrunerOutput
                temporal_keep: torch.Tensor | None = None  # (1,L)
                if self._temporal_logit_threshold is None:
                    output = self._temporal_pruner(batch)
                else:
                    # One model pass, with the same two trained readouts. Do NOT
                    # multiply S*T or hide rejected cubes before spatial top-k:
                    # either would change ranking/refill the original budget.
                    readouts: FrameRelevanceOutput = cast(
                        SeparateProductPruner, self._temporal_pruner
                    ).frame_logits(batch)
                    spatial_logits: torch.Tensor  # (1,L,P)
                    valid_patches: torch.Tensor  # (1,L,P)
                    spatial_logits, valid_patches = (
                        _TemporalPrunerBase._pool_patch_logits(
                            readouts.spatial_logits, batch.patch_mask
                        )
                    )
                    output = JointPrunerOutput(
                        spatial_logits, valid_patches.any(-1), valid_patches
                    )
                    # sigmoid is monotone: compare the calibrated raw logits
                    # directly to preserve inclusive ties without rounding.
                    temporal_keep = (
                        (
                            readouts.temporal_logits.float()
                            >= self._temporal_logit_threshold
                        )
                        .reshape(1, grid_t, 2)
                        .any(-1)
                    )
        keep: torch.Tensor  # (L,gh,gw)
        if self._gate_mode == "threshold":
            keep = _strict_joint_keep_grid(
                output,
                grid_t=grid_t,
                grid_height=gh,
                grid_width=gw,
                gate_threshold=self._gate_threshold,
            )
        else:
            keep = _topk_joint_keep_grid(
                output,
                grid_t=grid_t,
                grid_height=gh,
                grid_width=gw,
                keep_ratio=self.keep_ratio,
            )
        if temporal_keep is not None:
            keep = keep & temporal_keep[0, :, None, None]
        # Match M4.1/M4.9 and dataset-wide calibration: both gate modes apply
        # the same visual-context cap, preserving the always-kept coarse tier.
        clamp: ClampResult = clamp_keep_to_context(
            output.joint_logits[0].float().reshape(grid_t, gh, gw),
            keep,
            coarse_tokens=grid_t * coarse.scale_grid[0] * coarse.scale_grid[1],
        )
        self._last_context_clamp = clamp
        keep = clamp.mask
        fine: ScaleSpec = ScaleSpec(
            resize_ops=None,
            keep=keep,
            all_kept=False,
            scale_grid=(gh, gw),
            finest=(gh, gw),
            scores=None,
        )
        return [coarse, fine]
