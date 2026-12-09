# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Trainable route-aware M4.1 policy adapter for M2.4.

The M4.1 deployment backend is intentionally inference-only.  This module
shares its canonical tensor preprocessing while keeping the two frozen SigLIP2
towers outside the registered :class:`torch.nn.Module` tree.  Consequently DDP,
the optimizer, and Accelerate checkpoints see exactly one trainable
``M41HeadStage`` while the authenticated export remains an immutable base.

Shape legend: F = decoded frames; L = Qwen temporal cubes (F = 2L); gh/gw =
Qwen merged-group rows/columns; Nt = source tiles per frame; P = patches per
model image.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import torch
from eval.models.multires.backends.m41.preprocess import (
    resize_uint8_bilinear,
    tile_frames_uint8,
    vision_inputs_from_uint8,
)
from eval.models.multires.geom import QWEN_GROUP_PX
from eval.models.multires.tile_geom import (
    build_global_tile_geometry,
    GROUPS_PER_TILE,
    map_stretched_tile_logits_to_qwen_grid,
    pool_frame_pairs,
    tile_fit_target,
    TILE_PX,
)
from stove.pruner import (
    canonical_contract_sha256,
    encode_chunked_text,
    file_sha256,
    GLOBAL_TILE_GEOMETRY_CONTRACT,
    GlobalTileGeometry,
    head_state_sha256,
    inspect_m41_policy_overlay,
    load_authenticated_m41_head_overlay,
    load_m41_head_overlay,
    load_pruner_export,
    LoadedPrunerExport,
    M41_OVERLAY_GEOMETRY_CONTRACT,
    M41_POLICY_OVERLAY_SCHEMA_VERSION,
    M41PolicyOverlayMetadata,
    NAFLEX_MAX_PATCHES,
    preprocessing_contract,
    preprocessing_digest,
    Pruner,
    PrunerHead,
    PrunerInputRoute,
    QueryStates,
    require_sha256 as _require_sha256,
    save_m41_head_overlay,
    TextFeatures,
    tokenize_prompt,
    VisionFeatures,
    VisionInputs,
    VisionPositionMode,
)
from stove.qformer import set_qformer_dropout
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
    CheckpointImpl,
)

from m242.actor import TrainableMaskPolicy

# Preserve the experiment module's original public name while owning the wire
# identity in the neutral codec shared with deployment.
M41_GEOMETRY_CONTRACT: str = M41_OVERLAY_GEOMETRY_CONTRACT
_M41_HEAD_SCOPE: str = "head"
_M41_FRAME_POOL: str = "mean"
_RAW_LOGIT_CONTRACT: str = "raw row-major patch logits; sigmoid is caller-owned"


class M41HeadStage(nn.Module):
    """Register only the trainable M4.1 head used by M2.4.

    Attributes:
        head (PrunerHead): Query, patch, and score modules optimized by M2.4.
    """

    def __init__(self, head: PrunerHead) -> None:
        """Attach the head without registering either frozen tower.

        Args:
            head (PrunerHead): Head restored from the authenticated export.

        Returns:
            None.
        """
        super().__init__()
        self.head: PrunerHead = head

    def encode_query(self, text_features: TextFeatures) -> QueryStates:
        """Encode prompt features through the trainable query path.

        Args:
            text_features (TextFeatures): Frozen text-tower features.

        Returns:
            QueryStates: Per-layer prompt-query states.
        """
        return self.head.encode_query(text_features)

    def score_from_query(
        self,
        vision_features: VisionFeatures,
        query_states: QueryStates,
    ) -> torch.Tensor:
        """Score frozen visual features through the trainable patch path.

        Args:
            vision_features (VisionFeatures): Frozen vision-tower features.
            query_states (QueryStates): Trainable prompt-query states.

        Returns:
            torch.Tensor: Raw patch logits shaped ``(B, P)``.
        """
        return self.head.score_from_query(vision_features, query_states)

    def forward(
        self,
        vision_features: VisionFeatures,
        text_features: TextFeatures,
    ) -> torch.Tensor:
        """Score one feature batch through the complete trainable head.

        Args:
            vision_features (VisionFeatures): Frozen vision-tower features.
            text_features (TextFeatures): Frozen text-tower features.

        Returns:
            torch.Tensor: Raw patch logits shaped ``(B, P)``.
        """
        query_states: QueryStates = self.encode_query(text_features)
        return self.score_from_query(vision_features, query_states)


def _required_mapping(value: object, *, field: str) -> Mapping[str, object]:
    """Narrow an authenticated export field to a mapping.

    Args:
        value (object): Candidate parsed JSON value.
        field (str): Field name used in diagnostics.

    Returns:
        Mapping[str, object]: Validated mapping.

    Raises:
        RuntimeError: The field is not a mapping.
    """
    if not isinstance(value, Mapping):
        raise RuntimeError(f"M4.1 export {field} must be a mapping")
    return cast(Mapping[str, object], value)


def _validate_export(
    loaded: LoadedPrunerExport,
    *,
    expected_route: PrunerInputRoute,
    expected_position_mode: VisionPositionMode,
) -> None:
    """Require one authenticated route and positional-encoding contract.

    Args:
        loaded (LoadedPrunerExport): Authenticated M4.1 export.
        expected_route (PrunerInputRoute): Exact requested preprocessing route.
        expected_position_mode (VisionPositionMode): Exact requested position
            policy.

    Returns:
        None.

    Raises:
        RuntimeError: The export route, architecture, labels, position policy,
            or preprocessing identity differs from the requested cell.
    """
    provenance: Mapping[str, object] = _required_mapping(
        loaded.contract.get("provenance"), field="provenance"
    )
    actual_route: object = provenance.get("route")
    if actual_route != expected_route:
        raise RuntimeError(
            f"M2.4 M4.1 export route mismatch: {actual_route!r} != {expected_route!r}"
        )
    expected_backbone: str = "patch32" if expected_route == "patch32" else "naflex"
    actual_backbone: object = loaded.model.config.backbone
    if actual_backbone != expected_backbone:
        raise RuntimeError(
            "M2.4 M4.1 export route/backbone mismatch: "
            f"route={expected_route!r}, backbone={actual_backbone!r}"
        )
    actual_position_mode: object = loaded.model.config.vision_position_mode
    if actual_position_mode != expected_position_mode:
        raise RuntimeError(
            "M2.4 M4.1 export position-mode mismatch: "
            f"{actual_position_mode!r} != {expected_position_mode!r}"
        )
    architecture: Mapping[str, object] = _required_mapping(
        loaded.contract.get("architecture"), field="architecture"
    )
    architecture_position: object = architecture.get("vision_position_mode")
    provenance_position: object = provenance.get("vision_position_mode")
    if expected_position_mode == "pretrained":
        # Original-schema exports deliberately omit this defaulted field. An
        # explicit value belongs to a different export contract family.
        if (
            "vision_position_mode" in architecture
            or "vision_position_mode" in provenance
        ):
            raise RuntimeError(
                "M4.1 pretrained-position export must omit explicit position fields"
            )
    elif (
        architecture_position != expected_position_mode
        or provenance_position != expected_position_mode
    ):
        raise RuntimeError(
            "M4.1 export contract position-mode mismatch: "
            f"architecture={architecture_position!r}, "
            f"provenance={provenance_position!r}, "
            f"expected={expected_position_mode!r}"
        )
    labels: Mapping[str, object] = _required_mapping(
        loaded.contract.get("label_semantics"), field="label_semantics"
    )
    if labels.get("output") != _RAW_LOGIT_CONTRACT:
        raise RuntimeError("M4.1 export must provide raw row-major patch logits")
    preprocessing: Mapping[str, object] = _required_mapping(
        loaded.contract.get("preprocessing"), field="preprocessing"
    )
    if preprocessing.get("contract") != preprocessing_contract(
        expected_route
    ) or preprocessing.get("digest") != preprocessing_digest(expected_route):
        raise RuntimeError(
            f"M4.1 export does not match {expected_route!r} preprocessing"
        )
    if (
        expected_position_mode == "global"
        and preprocessing.get("global_tile_geometry") != GLOBAL_TILE_GEOMETRY_CONTRACT
    ):
        raise RuntimeError(
            "M4.1 global-position export lacks its tile-geometry input contract"
        )


def _apply_head_activation_checkpointing(head: PrunerHead) -> int:
    """Apply the M4.1 checkpoint policy to trainable head patch blocks.

    Args:
        head (PrunerHead): Trainable M4.1 head before DDP wrapping.

    Returns:
        int: Number of patch blocks wrapped.

    Raises:
        RuntimeError: The exported head does not expose a module-list patch path.
    """
    patch_blocks: object = getattr(head, "patch_blocks", None)
    if not isinstance(patch_blocks, nn.ModuleList):
        raise RuntimeError("M4.1 head must expose ModuleList patch_blocks")
    block: nn.Module
    for index, block in enumerate(patch_blocks):
        patch_blocks[index] = checkpoint_wrapper(
            block,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
            preserve_rng_state=True,
        )
    return len(patch_blocks)


def _load_export_tokenizer(tokenizer_dir: Path) -> object:
    """Load the export-local matched SigLIP2 tokenizer without networking.

    Args:
        tokenizer_dir (Path): Authenticated tokenizer asset directory.

    Returns:
        object: Concrete Hugging Face tokenizer selected from local metadata.
    """
    # AutoTokenizer chooses the concrete SigLIP2/Gemma tokenizer recorded by
    # the export. `local_files_only` is load-bearing: the export identity must
    # never be combined with mutable cache or network assets.
    # https://huggingface.co/docs/transformers/main_classes/tokenizer#transformers.AutoTokenizer.from_pretrained
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)


class M41NaFlexPolicy(TrainableMaskPolicy):
    """Train an M4.1 head over frozen route-matched visual features.

    Only :attr:`head_stage` is registered as a child module.  The vision and
    text encoders are deliberately stored as ordinary unregistered attributes,
    remain in eval mode, and execute under :func:`torch.no_grad`.  This keeps
    DDP and optimizer discovery scoped to the head while preserving gradients
    through the head's query and patch paths.

    Attributes:
        head_stage (M41HeadStage): Sole registered, trainable module.
        m41_export_dir (Path): Authenticated immutable base export.
        m41_expected_contract_sha256 (str): Pinned base export digest.
        m41_geometry_contract (str): Exact deployment geometry identity.
        m41_frame_batch_size (int): Maximum model images in one scorer forward;
            an image is one frame for native NaFlex and one tile otherwise.
        m41_expected_route (PrunerInputRoute): Authenticated preprocessing route.
        m41_expected_vision_position_mode (VisionPositionMode): Authenticated
            positional-encoding policy.
        pruner_dropout (float): Head dropout probability.
        run_contract_sha256 (str): Exact M2.4 run identity stamped in overlays.
        activation_checkpointed_blocks (int): Wrapped head block count.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        m41_export_dir: str | Path,
        m41_expected_contract_sha256: str,
        run_contract_sha256: str,
        m41_geometry_contract: str = M41_GEOMETRY_CONTRACT,
        m41_frame_batch_size: int,
        m41_expected_route: PrunerInputRoute = "naflex",
        m41_expected_vision_position_mode: VisionPositionMode = "pretrained",
        m41_head_scope: str = _M41_HEAD_SCOPE,
        m41_frame_pool: str = _M41_FRAME_POOL,
        m41_activation_checkpointing: bool = True,
        pruner_dropout: float = 0.2,
    ) -> None:
        """Load and split one authenticated route-specific M4.1 export.

        Args:
            device (torch.device): Rank-local policy device.
            m41_export_dir (str | Path): Self-contained M4.1 export directory.
            m41_expected_contract_sha256 (str): Required export contract digest.
            run_contract_sha256 (str): Canonical M2.4 training-contract digest.
            m41_geometry_contract (str): Required deployment geometry revision.
            m41_frame_batch_size (int): Positive model-image scoring batch cap.
                Tiled routes count tiles; native NaFlex counts whole frames.
            m41_expected_route (PrunerInputRoute): Required authenticated route.
            m41_expected_vision_position_mode (VisionPositionMode): Required
                positional-encoding policy.
            m41_head_scope (str): Trainable scope, fixed to ``head``.
            m41_frame_pool (str): Temporal pooling, fixed to ``mean``.
            m41_activation_checkpointing (bool): Wrap native patch blocks with
                the M4.1 non-reentrant checkpoint policy.
            pruner_dropout (float): Head dropout probability in ``[0, 1]``.

        Returns:
            None.

        Raises:
            ValueError: A public configuration value is unsupported.
            RuntimeError: The export is unauthenticated or incompatible.
        """
        super().__init__()
        if m41_geometry_contract != M41_GEOMETRY_CONTRACT:
            raise ValueError(
                "unsupported M4.1 geometry contract: "
                f"{m41_geometry_contract!r}; expected {M41_GEOMETRY_CONTRACT!r}"
            )
        if m41_head_scope != _M41_HEAD_SCOPE:
            raise ValueError("M2.4 M4.1 training supports head scope only")
        if m41_frame_pool != _M41_FRAME_POOL:
            raise ValueError("M2.4 M4.1 training requires mean frame pooling")
        if m41_expected_route not in ("patch32", "naflex_128", "naflex"):
            raise ValueError(
                "m41_expected_route must be 'patch32', 'naflex_128', or 'naflex'"
            )
        if m41_expected_vision_position_mode not in (
            "pretrained",
            "none",
            "global",
        ):
            raise ValueError(
                "m41_expected_vision_position_mode must be 'pretrained', "
                "'none', or 'global'"
            )
        if (
            m41_expected_route == "naflex"
            and m41_expected_vision_position_mode == "global"
        ):
            raise ValueError(
                "whole-frame native NaFlex does not use tiled global positions"
            )
        if (
            isinstance(m41_frame_batch_size, bool)
            or not isinstance(m41_frame_batch_size, int)
            or m41_frame_batch_size <= 0
        ):
            raise ValueError("m41_frame_batch_size must be a positive integer")
        if not isinstance(m41_activation_checkpointing, bool):
            raise ValueError("m41_activation_checkpointing must be boolean")
        base_digest: str = _require_sha256(
            m41_expected_contract_sha256,
            field="m41_expected_contract_sha256",
        )
        run_digest: str = _require_sha256(
            run_contract_sha256,
            field="run_contract_sha256",
        )
        if not 0.0 <= pruner_dropout <= 1.0:
            raise ValueError("pruner_dropout must be in [0, 1]")

        export_dir: Path = Path(m41_export_dir).expanduser()
        loaded: LoadedPrunerExport = load_pruner_export(
            export_dir,
            expected_contract_sha256=base_digest,
        )
        _validate_export(
            loaded,
            expected_route=m41_expected_route,
            expected_position_mode=m41_expected_vision_position_mode,
        )
        model: Pruner = loaded.model.to(device)
        model.requires_grad_(False)
        model.eval()
        vision_encoder: nn.Module = model.vision_encoder
        text_encoder: nn.Module = model.text_encoder
        head: PrunerHead = model.head
        head.requires_grad_(True)
        dropout_sites: int = set_qformer_dropout(head, pruner_dropout)
        if dropout_sites <= 0:
            raise RuntimeError("M4.1 head exposes no configurable dropout sites")
        checkpointed_blocks: int = (
            _apply_head_activation_checkpointing(head)
            if m41_activation_checkpointing
            else 0
        )

        # This one assignment deliberately registers the complete trainable
        # surface. Bypass nn.Module.__setattr__ for both frozen towers so DDP,
        # state_dict(), optimizer discovery, and .train() cannot absorb them.
        self.head_stage: M41HeadStage = M41HeadStage(head)
        object.__setattr__(self, "_vision_encoder", vision_encoder)
        object.__setattr__(self, "_text_encoder", text_encoder)
        object.__setattr__(
            self, "_tokenizer", _load_export_tokenizer(loaded.tokenizer_dir)
        )
        self.m41_export_dir: Path = export_dir
        self.m41_expected_contract_sha256: str = base_digest
        self.run_contract_sha256: str = run_digest
        self.m41_geometry_contract: str = m41_geometry_contract
        self.m41_frame_batch_size: int = m41_frame_batch_size
        self.m41_expected_route: PrunerInputRoute = m41_expected_route
        self.m41_expected_vision_position_mode: VisionPositionMode = (
            m41_expected_vision_position_mode
        )
        self.pruner_dropout: float = float(pruner_dropout)
        self.activation_checkpointed_blocks: int = checkpointed_blocks
        self._device: torch.device = torch.device(device)
        # ``load_pruner_export`` correctly returns an eval model. Re-enable
        # dropout only for the newly registered head; the unregistered towers
        # remain in eval mode through this class's backend-aware override.
        self.train()

    @property
    def vision_encoder(self) -> nn.Module:
        """Return the frozen unregistered vision encoder.

        Returns:
            nn.Module: Frozen eval-mode route-matched vision tower.
        """
        return cast(nn.Module, object.__getattribute__(self, "_vision_encoder"))

    @property
    def text_encoder(self) -> nn.Module:
        """Return the frozen unregistered text encoder.

        Returns:
            nn.Module: Frozen eval-mode matched SigLIP2 text tower.
        """
        return cast(nn.Module, object.__getattribute__(self, "_text_encoder"))

    @property
    def tokenizer(self) -> object:
        """Return the authenticated export-local tokenizer.

        Returns:
            object: Hugging Face tokenizer paired with the frozen text tower.
        """
        return object.__getattribute__(self, "_tokenizer")

    def train(self, mode: bool = True) -> M41NaFlexPolicy:
        """Set head mode while keeping both unregistered towers in eval mode.

        Args:
            mode (bool): Whether to enable head training behavior.

        Returns:
            M41NaFlexPolicy: This policy for ordinary module chaining.
        """
        super().train(mode)
        self.vision_encoder.eval()
        self.text_encoder.eval()
        return self

    def _geometry(
        self,
        frames_uint8_thwc: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        """Validate Qwen alignment and derive route-independent geometry.

        Args:
            frames_uint8_thwc (torch.Tensor): Canonical frames ``(F,H,W,3)``.
            grid_thw (torch.Tensor): Qwen raw patch grid ``(1,3)``.

        Returns:
            tuple[int, int, int, int, int]: F, L, gh, gw, and P.

        Raises:
            ValueError: Tensor rank, dtype, count, or geometry is inconsistent.
            RuntimeError: A native-NaFlex grid exceeds 3,600 patches.
        """
        if (
            frames_uint8_thwc.ndim != 4
            or int(frames_uint8_thwc.shape[-1]) != 3
            or frames_uint8_thwc.dtype != torch.uint8
        ):
            raise ValueError("M4.1 policy frames must be uint8 (F,H,W,3)")
        if grid_thw.ndim != 2 or tuple(grid_thw.shape) != (1, 3):
            raise ValueError("M4.1 policy grid_thw must have shape (1,3)")
        if grid_thw.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise ValueError("M4.1 policy grid_thw must use an integer dtype")
        grid_t: int = int(grid_thw[0, 0].item())
        grid_h: int = int(grid_thw[0, 1].item())
        grid_w: int = int(grid_thw[0, 2].item())
        if grid_t <= 0 or grid_h <= 0 or grid_w <= 0:
            raise ValueError("M4.1 policy grid_thw values must be positive")
        if grid_h % 2 or grid_w % 2:
            raise ValueError("M4.1 policy Qwen spatial patch grid must be even")
        frame_count: int = int(frames_uint8_thwc.shape[0])
        if frame_count != 2 * grid_t:
            raise ValueError(
                "M4.1 every-frame scoring requires F=2*grid_t; "
                f"got F={frame_count}, grid_t={grid_t}"
            )
        gh: int = grid_h // 2
        gw: int = grid_w // 2
        patch_count: int = gh * gw
        if self.m41_expected_route == "naflex" and patch_count > NAFLEX_MAX_PATCHES:
            raise RuntimeError(
                "native NaFlex fixed half-resolution grid exceeds the export's "
                f"{NAFLEX_MAX_PATCHES}-patch limit: {gh}x{gw}={patch_count}; "
                "the policy will not resize again to satisfy the cap"
            )
        proc_h: int = gh * QWEN_GROUP_PX
        proc_w: int = gw * QWEN_GROUP_PX
        frame_h: int = int(frames_uint8_thwc.shape[1])
        frame_w: int = int(frames_uint8_thwc.shape[2])
        if (frame_h, frame_w) != (proc_h, proc_w):
            raise ValueError(
                "M4.1 policy frame geometry differs from Qwen's base grid: "
                f"frames={frame_h}x{frame_w}, expected={proc_h}x{proc_w}"
            )
        return frame_count, grid_t, gh, gw, patch_count

    def _encode_prompt(self, prompt: str) -> QueryStates:
        """Encode raw prompt text once, then run the trainable query path.

        Args:
            prompt (str): Complete unmodified M2.4 scorer prompt.

        Returns:
            QueryStates: Live head query states reused by all frame batches.
        """
        token_ids_cpu: torch.Tensor
        token_mask_cpu: torch.Tensor
        token_ids_cpu, token_mask_cpu = tokenize_prompt(self.tokenizer, prompt)
        input_ids: torch.Tensor = token_ids_cpu.unsqueeze(0).to(  # (1, C, 64)
            self._device,
            non_blocking=True,
        )
        attention_mask: torch.Tensor = token_mask_cpu.unsqueeze(0).to(  # (1, C, 64)
            self._device,
            non_blocking=True,
        )
        with torch.no_grad():
            text_value: TextFeatures = encode_chunked_text(
                self.text_encoder,
                input_ids,
                attention_mask,
            )
        return self.head_stage.encode_query(text_value)

    def _score_prepared_images(
        self,
        images_uint8_nchw: torch.Tensor,
        *,
        route: PrunerInputRoute,
        patch_count: int,
        query_states: QueryStates,
        global_tile_geometry: GlobalTileGeometry | None = None,
    ) -> torch.Tensor:
        """Prepare and score one route-matched batch of model images.

        Args:
            images_uint8_nchw (torch.Tensor): Device-resident RGB images shaped
                ``(B,3,H,W)``. Tiled routes supply individual 256-pixel tiles;
                native NaFlex supplies complete half-resolution frames.
            route (PrunerInputRoute): Authenticated preprocessing route.
            patch_count (int): Expected output patches per model image.
            query_states (QueryStates): Shared live prompt-query states.
            global_tile_geometry (GlobalTileGeometry | None): Canvas-relative
                tile locations, supplied only to global-position tiled exports.

        Returns:
            torch.Tensor: FP32 raw logits shaped ``(B,patch_count)``.

        Raises:
            RuntimeError: The frozen tower or head violates its shape contract.
            ValueError: Global geometry does not match the image batch.
        """
        image_count: int = int(images_uint8_nchw.shape[0])
        if (
            global_tile_geometry is not None
            and int(global_tile_geometry.tile_grid_shapes.shape[0]) != image_count
        ):
            raise ValueError("global tile geometry batch must match image batch")
        chunks: list[torch.Tensor] = []
        for start in range(0, image_count, self.m41_frame_batch_size):
            stop: int = min(start + self.m41_frame_batch_size, image_count)
            image_chunk: torch.Tensor = images_uint8_nchw[start:stop]  # (Bc,3,H,W)
            chunk_geometry: GlobalTileGeometry | None
            if global_tile_geometry is None:
                chunk_geometry = None
            else:
                chunk_geometry = GlobalTileGeometry(
                    tile_grid_shapes=global_tile_geometry.tile_grid_shapes[start:stop],
                    tile_indices=global_tile_geometry.tile_indices[start:stop],
                )
            vision_inputs: VisionInputs = vision_inputs_from_uint8(
                image_chunk,
                route,
                global_tile_geometry=chunk_geometry,
            )
            with torch.no_grad():
                vision_value: object = self.vision_encoder(vision_inputs)
            if not isinstance(vision_value, VisionFeatures):
                raise TypeError("M4.1 vision encoder must return VisionFeatures")
            chunk_logits: torch.Tensor = self.head_stage.score_from_query(  # (Bc,P)
                vision_value,
                query_states,
            ).float()
            expected_shape: tuple[int, int] = (stop - start, patch_count)
            if tuple(chunk_logits.shape) != expected_shape:
                raise RuntimeError(
                    f"{route} output shape mismatch: got {tuple(chunk_logits.shape)}, "
                    f"expected {expected_shape}"
                )
            chunks.append(chunk_logits)
        return torch.cat(chunks, dim=0)  # (B, patch_count)

    def _score_native_frame_batch(
        self,
        frames_uint8_thwc: torch.Tensor,
        *,
        score_h: int,
        score_w: int,
        patch_count: int,
        query_states: QueryStates,
    ) -> torch.Tensor:
        """Upload, halve, pack, encode, and score one bounded frame batch.

        Args:
            frames_uint8_thwc (torch.Tensor): Canonical frames ``(B,H,W,3)``.
            score_h (int): Half-resolution scorer height.
            score_w (int): Half-resolution scorer width.
            patch_count (int): Expected native Patch16 tokens per frame.
            query_states (QueryStates): Shared live prompt-query states.

        Returns:
            torch.Tensor: FP32 raw logits shaped ``(B,P)``.

        Raises:
            RuntimeError: The frozen tower or head violates its shape contract.
        """
        # Match the canonical deployment route: interpolation runs in FP32
        # before the model's BF16 autocast region, then quantizes to uint8.
        with torch.autocast(device_type=self._device.type, enabled=False):
            device_frames: torch.Tensor = (  # (B, 3, H, W) uint8
                frames_uint8_thwc.permute(0, 3, 1, 2)
                .contiguous()
                .to(self._device, non_blocking=True)
            )
            half_frames: torch.Tensor = resize_uint8_bilinear(  # (B,3,H/2,W/2)
                device_frames,
                (score_h, score_w),
            )
        return self._score_prepared_images(
            half_frames,
            route="naflex",
            patch_count=patch_count,
            query_states=query_states,
        )

    def _score_aligned_native_frame_batch(
        self,
        frames_uint8_thwc: torch.Tensor,
        *,
        patch_count: int,
        query_states: QueryStates,
    ) -> torch.Tensor:
        """Upload and score already-final Patch16-aligned native frames.

        Args:
            frames_uint8_thwc (torch.Tensor): Final RGB frames ``(B,H,W,3)``.
            patch_count (int): Exact Patch16 token count per frame.
            query_states (QueryStates): Shared live prompt-query states.

        Returns:
            torch.Tensor: FP32 raw logits shaped ``(B,P)``.
        """
        device_frames: torch.Tensor = (  # (B,3,H,W) uint8
            frames_uint8_thwc.permute(0, 3, 1, 2)
            .contiguous()
            .to(self._device, non_blocking=True)
        )
        return self._score_prepared_images(
            device_frames,
            route="naflex",
            patch_count=patch_count,
            query_states=query_states,
        )

    def score_native_patch16_grid(
        self,
        frames_uint8_thwc: torch.Tensor,
        prompt: str,
        patch_grid_height: int,
        patch_grid_width: int,
    ) -> torch.Tensor:
        """Score already-resized native frames without spatial pooling.

        This explicit geometry entry point is for self-distillation at the
        M4.0 native-capped resolution. It leaves :meth:`forward` and its Qwen
        nearest32-then-half path unchanged, while still sharing the exact
        authenticated NaFlex tower, head, prompt path, and adjacent-pair mean.

        Args:
            frames_uint8_thwc (torch.Tensor): CPU uint8 final frames
                ``(F,16*gh,16*gw,3)``.
            prompt (str): Raw scorer prompt.
            patch_grid_height (int): Final Patch16 grid rows ``gh``.
            patch_grid_width (int): Final Patch16 grid columns ``gw``.

        Returns:
            torch.Tensor: Live FP32 raw logits shaped ``(F/2,gh,gw)``.

        Raises:
            ValueError: Route, tensor, frame count, or geometry is invalid.
            RuntimeError: The requested grid exceeds the export patch cap.
        """
        if self.m41_expected_route != "naflex":
            raise ValueError("explicit Patch16-grid scoring requires native NaFlex")
        if (
            frames_uint8_thwc.ndim != 4
            or int(frames_uint8_thwc.shape[-1]) != 3
            or frames_uint8_thwc.dtype != torch.uint8
            or patch_grid_height <= 0
            or patch_grid_width <= 0
        ):
            raise ValueError("native Patch16 scoring requires uint8 (F,H,W,3) frames")
        frame_count: int = int(frames_uint8_thwc.shape[0])
        if frame_count <= 0 or frame_count % 2:
            raise ValueError("native Patch16 scoring requires a positive even F")
        patch_count: int = patch_grid_height * patch_grid_width
        if patch_count > NAFLEX_MAX_PATCHES:
            raise RuntimeError(
                "native NaFlex explicit grid exceeds the export's "
                f"{NAFLEX_MAX_PATCHES}-patch limit"
            )
        expected_frame_size: tuple[int, int] = (
            16 * patch_grid_height,
            16 * patch_grid_width,
        )
        if tuple(frames_uint8_thwc.shape[1:3]) != expected_frame_size:
            raise ValueError("native Patch16 frames differ from the explicit grid")
        chunks: list[torch.Tensor] = []
        with torch.autocast(
            device_type=self._device.type,
            dtype=torch.bfloat16,
            enabled=self._device.type == "cuda",
        ):
            query_states: QueryStates = self._encode_prompt(prompt)
            for start in range(0, frame_count, self.m41_frame_batch_size):
                stop: int = min(start + self.m41_frame_batch_size, frame_count)
                chunks.append(
                    self._score_aligned_native_frame_batch(
                        frames_uint8_thwc[start:stop],
                        patch_count=patch_count,
                        query_states=query_states,
                    )
                )
            per_frame_logits: torch.Tensor = torch.cat(chunks, dim=0).reshape(
                frame_count,
                patch_grid_height,
                patch_grid_width,
            )
        return pool_frame_pairs(per_frame_logits, frame_pool="mean")

    def _score_tiled_frame_batch(
        self,
        frames_uint8_thwc: torch.Tensor,
        *,
        proc_h: int,
        proc_w: int,
        gh: int,
        gw: int,
        query_states: QueryStates,
    ) -> torch.Tensor:
        """Stretch, tile, score, and area-map a bounded frame batch.

        The operation order and shared primitives are the M4.2 deployment
        contract: nearest32 frames are stretched upward to 256-pixel multiples,
        split frame-major and row-major, optionally annotated with full-canvas
        global position geometry, and mapped back to Qwen's native grid.

        Args:
            frames_uint8_thwc (torch.Tensor): Canonical frames ``(B,H,W,3)``.
            proc_h (int): Qwen nearest32 frame height.
            proc_w (int): Qwen nearest32 frame width.
            gh (int): Qwen merged-group rows.
            gw (int): Qwen merged-group columns.
            query_states (QueryStates): Shared live prompt-query states.

        Returns:
            torch.Tensor: FP32 raw logits shaped ``(B,gh,gw)``.

        Raises:
            RuntimeError: A tiled export emits other than 64 logits per tile.
        """
        route: PrunerInputRoute = self.m41_expected_route
        if route not in ("patch32", "naflex_128"):
            raise RuntimeError(f"route {route!r} is not a tiled M4.1 route")
        score_h: int
        score_w: int
        score_h, score_w = tile_fit_target(proc_h, proc_w, "stretch", TILE_PX)
        tile_rows: int = score_h // TILE_PX
        tile_columns: int = score_w // TILE_PX
        tiles_per_frame: int = tile_rows * tile_columns
        frame_count: int = int(frames_uint8_thwc.shape[0])
        with torch.autocast(device_type=self._device.type, enabled=False):
            device_frames: torch.Tensor = (  # (B,3,H,W) uint8
                frames_uint8_thwc.permute(0, 3, 1, 2)
                .contiguous()
                .to(self._device, non_blocking=True)
            )
            stretched_frames: torch.Tensor = resize_uint8_bilinear(  # (B,3,Hs,Ws)
                device_frames,
                (score_h, score_w),
            )
            tiles: torch.Tensor = tile_frames_uint8(  # (B*Nt,3,256,256)
                stretched_frames,
                tile_px=TILE_PX,
            )
        global_geometry: GlobalTileGeometry | None = None
        if self.m41_expected_vision_position_mode == "global":
            global_geometry = build_global_tile_geometry(
                frame_count,
                tile_rows,
                tile_columns,
                device=tiles.device,
            )
        tile_logits: torch.Tensor = self._score_prepared_images(  # (B*Nt,64)
            tiles,
            route=route,
            patch_count=GROUPS_PER_TILE,
            query_states=query_states,
            global_tile_geometry=global_geometry,
        )
        per_frame_tiles: torch.Tensor = tile_logits.reshape(  # (B,Nt,64)
            frame_count,
            tiles_per_frame,
            GROUPS_PER_TILE,
        )
        return map_stretched_tile_logits_to_qwen_grid(
            per_frame_tiles,
            tile_rows=tile_rows,
            tile_columns=tile_columns,
            score_h=score_h,
            score_w=score_w,
            gh=gh,
            gw=gw,
        )

    def forward(
        self,
        frames_uint8_thwc: torch.Tensor | list[Any],
        prompt: str,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Return live route-matched logits for one M2.4 video context.

        The input remains a uint8 THWC tensor until each bounded frame chunk is
        uploaded. Native NaFlex halves complete frames and packs Patch16
        features. Tiled routes stretch to 256-pixel multiples, score row-major
        Patch32 or NaFlex-128 tiles, then area-map the stitched plane back to
        Qwen's grid. Adjacent frame logits are averaged into Qwen cubes.

        Args:
            frames_uint8_thwc (torch.Tensor | list[Any]): Canonical uint8 RGB
                tensor ``(F,H,W,3)``. PIL lists are rejected because this
                backend's preprocessing contract is GPU tensor-native.
            prompt (str): Raw scorer prompt passed unchanged to the export-local
                tokenizer's fixed 64-by-16 no-truncation chunker.
            grid_thw (torch.Tensor): Qwen raw patch grid ``(1,3)``.

        Returns:
            torch.Tensor: Live FP32 raw logits shaped ``(L,gh,gw)``.

        Raises:
            ValueError: Frame or Qwen geometry is inconsistent.
            RuntimeError: A route-specific geometry or model contract is violated.
        """
        if not isinstance(frames_uint8_thwc, torch.Tensor):
            raise ValueError("M4.1 policy requires canonical uint8 THWC tensor frames")
        frame_count: int
        grid_t: int
        gh: int
        gw: int
        patch_count: int
        frame_count, grid_t, gh, gw, patch_count = self._geometry(
            frames_uint8_thwc,
            grid_thw,
        )
        score_h: int = gh * 16
        score_w: int = gw * 16
        chunks: list[torch.Tensor] = []
        with torch.autocast(
            device_type=self._device.type,
            dtype=torch.bfloat16,
            enabled=self._device.type == "cuda",
        ):
            query_states: QueryStates = self._encode_prompt(prompt)
            if self.m41_expected_route == "naflex":
                for start in range(0, frame_count, self.m41_frame_batch_size):
                    stop: int = min(start + self.m41_frame_batch_size, frame_count)
                    frame_chunk: torch.Tensor = frames_uint8_thwc[  # (B,H,W,3)
                        start:stop
                    ]
                    chunks.append(
                        self._score_native_frame_batch(
                            frame_chunk,
                            score_h=score_h,
                            score_w=score_w,
                            patch_count=patch_count,
                            query_states=query_states,
                        )
                    )
                per_frame_flat: torch.Tensor = torch.cat(chunks, dim=0)  # (F,P)
                per_frame_logits: torch.Tensor = per_frame_flat.reshape(  # (F,gh,gw)
                    frame_count,
                    gh,
                    gw,
                )
            else:
                stretched_h: int
                stretched_w: int
                stretched_h, stretched_w = tile_fit_target(
                    int(frames_uint8_thwc.shape[1]),
                    int(frames_uint8_thwc.shape[2]),
                    "stretch",
                    TILE_PX,
                )
                tiles_per_frame: int = (stretched_h // TILE_PX) * (
                    stretched_w // TILE_PX
                )
                # Keep the peak model-image batch within the configured cap.
                # One complete frame remains the minimum geometry unit because
                # its tile scores are stitched together before cube pooling.
                frame_batch_size: int = max(
                    1,
                    self.m41_frame_batch_size // tiles_per_frame,
                )
                for start in range(0, frame_count, frame_batch_size):
                    stop = min(start + frame_batch_size, frame_count)
                    frame_chunk = frames_uint8_thwc[start:stop]  # (B,H,W,3)
                    chunks.append(
                        self._score_tiled_frame_batch(
                            frame_chunk,
                            proc_h=int(frames_uint8_thwc.shape[1]),
                            proc_w=int(frames_uint8_thwc.shape[2]),
                            gh=gh,
                            gw=gw,
                            query_states=query_states,
                        )
                    )
                per_frame_logits = torch.cat(chunks, dim=0)  # (F,gh,gw)
        pooled: torch.Tensor = pool_frame_pairs(  # (L, gh, gw)
            per_frame_logits,
            frame_pool="mean",
        )
        if tuple(pooled.shape) != (grid_t, gh, gw):
            raise RuntimeError("M4.1 pair pooling produced an invalid cube grid")
        return pooled

    def save_trainable(self, path: str | Path, *, full: bool = True) -> None:
        """Save an authenticated head-only overlay for standalone deployment.

        ``full`` is retained for call compatibility with ``MaskPolicy`` and the
        existing trainer.  M4.1 always stores a head overlay: the immutable base
        is named and authenticated by its export-contract digest.

        Args:
            path (str | Path): Destination ``policy.pt`` path.
            full (bool): Compatibility flag; both values save the same overlay.

        Returns:
            None.

        Raises:
            ValueError: ``full`` is not boolean.
            OSError: The overlay cannot be atomically written.
            RuntimeError: The head state is invalid.
        """
        if not isinstance(full, bool):
            raise ValueError("full must be boolean")
        save_m41_head_overlay(
            self.head_stage.head,
            path,
            base_export_contract_sha256=self.m41_expected_contract_sha256,
            run_contract_sha256=self.run_contract_sha256,
            pruner_dropout=self.pruner_dropout,
        )

    def load_trainable(
        self,
        path: str | Path,
        *,
        expected_run_contract_sha256: str | None = None,
        expected_file_sha256: str | None = None,
    ) -> M41PolicyOverlayMetadata:
        """Strictly restore one head overlay over this authenticated base.

        Args:
            path (str | Path): Source ``policy.pt`` path.
            expected_run_contract_sha256 (str | None): Optional explicit run
                identity. Omission verifies against this policy's constructor
                identity, so ordinary resume and validation remain fail closed.
            expected_file_sha256 (str | None): Optional exact serialized-file
                digest. When provided, hash before and after deserialization so
                validation cannot stamp bytes different from those it loaded.

        Returns:
            M41PolicyOverlayMetadata: Verified overlay metadata.

        Raises:
            RuntimeError: Identity, digest, or tensor topology differs.
            ValueError: An expected digest is malformed.
        """
        expected_run: str = (
            self.run_contract_sha256
            if expected_run_contract_sha256 is None
            else expected_run_contract_sha256
        )
        if expected_file_sha256 is not None:
            return load_authenticated_m41_head_overlay(
                self.head_stage.head,
                path,
                expected_file_sha256=expected_file_sha256,
                expected_base_export_contract_sha256=(
                    self.m41_expected_contract_sha256
                ),
                expected_run_contract_sha256=expected_run,
                expected_pruner_dropout=self.pruner_dropout,
            )
        return load_m41_head_overlay(
            self.head_stage.head,
            path,
            expected_base_export_contract_sha256=(self.m41_expected_contract_sha256),
            expected_run_contract_sha256=expected_run,
            expected_pruner_dropout=self.pruner_dropout,
        )


__all__: list[str] = [
    "M41_GEOMETRY_CONTRACT",
    "M41_POLICY_OVERLAY_SCHEMA_VERSION",
    "M41HeadStage",
    "M41NaFlexPolicy",
    "M41PolicyOverlayMetadata",
    "canonical_contract_sha256",
    "file_sha256",
    "head_state_sha256",
    "inspect_m41_policy_overlay",
    "load_m41_head_overlay",
    "save_m41_head_overlay",
]
