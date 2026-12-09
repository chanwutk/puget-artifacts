# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Direct M4.1 pruner backend for the Qwen3.5 multi-resolution wrapper.

The M4.1 exports contain the clean :mod:`stove.pruner` implementation rather
than the older M1.8 scorer used by :class:`QformerBackend`.  This backend keeps
that distinction explicit: it verifies and loads one self-contained export,
scores every decoded frame, averages adjacent frame logits into Qwen temporal
cubes, and returns one finest-resolution :class:`ScaleSpec`.

Decoded RGB frames are uploaded once as uint8. Patch32 and NaFlex-128 then
stretch each complete frame on the GPU to a whole number of 256-pixel tiles
before scoring non-overlapping tiles. A Patch32 tile directly produces an
8-by-8 score grid; NaFlex-128 first downsizes that tile on the GPU to 128 by
128 and produces the same grid with Patch16. The stitched score field is mapped
back to Qwen's native 32-pixel group grid with exact area-overlap interpolation.
Native NaFlex instead receives one GPU-downsampled half-resolution whole frame.
Its Patch16 scores then correspond one-to-one with Qwen's 32-pixel groups, so
no score-plane resampling or spatial score pooling is needed. There is no
CPU/Pillow deployment-preprocessing fallback.

Shape legend: F = decoded frames; L = Qwen temporal cubes (F = 2L); gh/gw =
Qwen merged-group rows/columns; Nt = tiles per frame; P = NaFlex patch count.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import AbstractContextManager
from pathlib import Path
from typing import cast, Protocol

import torch
from PIL import Image
from stove.pruner import (
    GLOBAL_TILE_GEOMETRY_CONTRACT,
    GlobalTileGeometry,
    load_authenticated_m41_head_overlay,
    load_pruner_export,
    LoadedPrunerExport,
    M41_BATCHING_CONTRACT,
    M41_OVERLAY_GEOMETRY_CONTRACT,
    NAFLEX_MAX_PATCHES,
    Patch32VisionInputs,
    preprocessing_contract,
    preprocessing_digest,
    Pruner,
    PrunerInputRoute,
    QueryStates,
    TextFeatures,
    tokenize_prompt,
    VisionFeatures,
    VisionInputs,
)
from stove.topk import stable_frame_global_topk, stable_grouped_topk

from eval.models.multires.backends.common.base import MultiResBackend
from eval.models.multires.backends.m41.preprocess import (
    resize_uint8_bilinear,
    stage_rgb_frames,
    tile_frames_uint8,
    vision_inputs_from_uint8,
)
from eval.models.multires.context_clamp import clamp_keep_to_context, ClampResult
from eval.models.multires.geom import coarse_scale_spec, QWEN_GROUP_PX, ScaleSpec
from eval.models.multires.tile_geom import (
    build_global_tile_geometry,
    GROUPS_PER_TILE,
    map_stretched_tile_logits_to_qwen_grid,
    pool_frame_pairs,
    resample_score_plane as resample_score_plane,
    tile_fit_target,
    TILE_PX,
)

# Public deployment-geometry identity. Benchmark launchers pin this value in
# model_args so results produced by either retired CPU implementation
# (overlap/capped-native or stretch/half-native) cannot satisfy a skip guard for
# this canonical GPU-first implementation.
M41_GEOMETRY_CONTRACT: str = M41_OVERLAY_GEOMETRY_CONTRACT

# M4.1 exports promise raw row-major logits; selection must never silently run
# on probabilities or on an export with different output semantics.
_RAW_LOGIT_CONTRACT: str = "raw row-major patch logits; sigmoid is caller-owned"

# Overlay metadata records the training-time dropout even though deployment is
# in eval mode.  Keep the two producers explicit so an M7.2.3 head cannot be
# mislabeled as the older M2.4 policy merely to pass the loader.
_OVERLAY_DROPOUT_BY_SOURCE: dict[str, float] = {"m2.4": 0.2, "m7.2.3": 0.0}


def _overlay_dropout(source: str) -> float:
    """Return the required overlay dropout for one training source.

    Args:
        source (str): Explicit ``m2.4`` or ``m7.2.3`` producer identity.

    Returns:
        float: Dropout value that authenticated overlay metadata must record.

    Raises:
        ValueError: If the source is unsupported.
    """
    try:
        return _OVERLAY_DROPOUT_BY_SOURCE[source]
    except KeyError as error:
        raise ValueError(
            "m41_policy_overlay_source must be 'm2.4' or 'm7.2.3'"
        ) from error


def _stable_frame_topk(logits: torch.Tensor, keep_ratio: float) -> torch.Tensor:
    """Select globally with the M4.1 row-major tie-break contract.

    Args:
        logits (torch.Tensor): Raw logits with arbitrary shape.
        keep_ratio (float): Fraction of flattened entries to retain.

    Returns:
        torch.Tensor: Boolean keep mask with the same shape as ``logits``.
    """
    return stable_frame_global_topk(logits, keep_ratio)


def _stable_grouped_topk(
    logits: torch.Tensor,
    keep_ratio: float,
    window: int,
) -> torch.Tensor:
    """Apply stable M4.1 top-k globally or in temporal windows.

    Args:
        logits (torch.Tensor): Cube logits shaped ``(L, gh, gw)``.
        keep_ratio (float): Fraction retained independently in each window.
        window (int): Cubes per window; non-positive or at least ``L`` means
            one whole-video selection.

    Returns:
        torch.Tensor: Boolean keep mask shaped ``(L, gh, gw)``.

    Raises:
        ValueError: ``logits`` has no cube dimension.
    """
    if logits.ndim < 1 or int(logits.shape[0]) < 1:
        raise ValueError("M4.1 grouped top-k requires at least one cube")
    return stable_grouped_topk(logits, keep_ratio, window)


class M41BackendHost(Protocol):
    """Minimal Qwen wrapper interface consumed by :class:`M41PrunerBackend`.

    Attributes:
        _device (torch.device): Device shared by Qwen and the direct pruner.
    """

    _device: torch.device

    def timer(self, key: str) -> AbstractContextManager[None]:
        """Return the wrapper's accumulating timing context.

        Args:
            key (str): Timing metric name.

        Returns:
            AbstractContextManager[None]: Context measuring one pipeline span.
        """
        ...


def _required_mapping(value: object, *, field: str) -> Mapping[str, object]:
    """Narrow one authenticated contract field to a mapping.

    Args:
        value (object): Parsed JSON value.
        field (str): Human-readable field name for an error.

    Returns:
        Mapping[str, object]: The narrowed mapping.

    Raises:
        RuntimeError: The field is not a mapping.
    """
    if not isinstance(value, Mapping):
        raise RuntimeError(f"M4.1 export {field} must be a mapping")
    return cast(Mapping[str, object], value)


def _export_route(loaded: LoadedPrunerExport) -> PrunerInputRoute:
    """Read and cross-check the exact deployment route from an export.

    ``architecture.backbone`` cannot distinguish native NaFlex from
    NaFlex-128, so the route is intentionally taken from authenticated
    provenance and then checked against the reconstructed model.

    Args:
        loaded (LoadedPrunerExport): Authenticated self-contained export.

    Returns:
        PrunerInputRoute: Exact Patch32, native-NaFlex, or NaFlex-128 route.

    Raises:
        RuntimeError: Route, backbone, or label semantics are unsupported or
            mutually inconsistent.
    """
    provenance: Mapping[str, object] = _required_mapping(
        loaded.contract.get("provenance"), field="provenance"
    )
    route_value: object = provenance.get("route")
    if route_value not in ("patch32", "naflex", "naflex_128"):
        raise RuntimeError(f"unsupported M4.1 export route: {route_value!r}")
    route: PrunerInputRoute = cast(PrunerInputRoute, route_value)

    expected_backbone: str = "patch32" if route == "patch32" else "naflex"
    if loaded.model.config.backbone != expected_backbone:
        raise RuntimeError(
            "M4.1 export route/backbone mismatch: "
            f"route={route!r}, backbone={loaded.model.config.backbone!r}"
        )

    label_semantics: Mapping[str, object] = _required_mapping(
        loaded.contract.get("label_semantics"), field="label_semantics"
    )
    if label_semantics.get("output") != _RAW_LOGIT_CONTRACT:
        raise RuntimeError(
            "M4.1 export does not provide the expected raw row-major patch logits"
        )

    # This export field authenticates the preprocessing used to train the
    # checkpoint. Deployment preprocessing is independently pinned by
    # M41_GEOMETRY_CONTRACT because the canonical GPU interpolation is close to,
    # but not byte-identical with, the historical Pillow implementation.
    preprocessing: Mapping[str, object] = _required_mapping(
        loaded.contract.get("preprocessing"), field="preprocessing"
    )
    if preprocessing.get("contract") != preprocessing_contract(
        route
    ) or preprocessing.get("digest") != preprocessing_digest(route):
        raise RuntimeError(
            f"M4.1 export preprocessing does not match the {route!r} route"
        )
    if (
        loaded.model.config.vision_position_mode == "global"
        and preprocessing.get("global_tile_geometry") != GLOBAL_TILE_GEOMETRY_CONTRACT
    ):
        raise RuntimeError(
            "M4.1 global-position export lacks its tile-geometry input contract"
        )
    return route


def _require_vision_inputs_on_device(
    inputs: VisionInputs,
    device: torch.device,
) -> None:
    """Reject inputs that bypass the canonical GPU preprocessing path.

    The M4.1 deployment backend no longer accepts host-collated images. Raw
    RGB frames are uploaded once, and every resize, tile, normalization, and
    NaFlex-pack operation produces tensors directly on the scoring device.

    Args:
        inputs (VisionInputs): Typed vision inputs prepared by the GPU path.
        device (torch.device): Required scoring device.

    Returns:
        None.

    Raises:
        RuntimeError: Any model input tensor is not resident on ``device``.
    """
    tensors: tuple[torch.Tensor, ...]
    if isinstance(inputs, Patch32VisionInputs):
        tensors = (inputs.pixel_values,)
    else:
        tensors = (
            inputs.pixel_values,
            inputs.pixel_attention_mask,
            inputs.spatial_shapes,
        )
    geometry: GlobalTileGeometry | None = inputs.global_tile_geometry
    if geometry is not None:
        tensors = tensors + (geometry.tile_grid_shapes, geometry.tile_indices)
    mismatched: tuple[torch.device, ...] = tuple(
        tensor.device for tensor in tensors if tensor.device != device
    )
    if mismatched:
        raise RuntimeError(
            "M4.1 vision inputs must be prepared on the scoring device; "
            f"expected {device}, got {mismatched}"
        )


def _map_stretched_tiles_to_qwen_grid(
    per_frame_tiles: torch.Tensor,
    *,
    n_th: int,
    n_tw: int,
    score_h: int,
    score_w: int,
    gh: int,
    gw: int,
) -> torch.Tensor:
    """Stitch an exact stretched tile grid and map it onto Qwen's grid.

    M4.1's deployed tiled routes support only the stretch policy: both scorer
    axes are whole multiples of 256, tiles are non-overlapping, and each tile
    contributes one contiguous 8-by-8 score block.  The final area-overlap
    interpolation reverses the full-frame stretch in score space.

    Args:
        per_frame_tiles (torch.Tensor): Raw logits shaped ``(F,Nt,64)``.
        n_th (int): Tile rows.
        n_tw (int): Tile columns.
        score_h (int): Height after optional short-edge resize.
        score_w (int): Width after optional short-edge resize.
        gh (int): Qwen merged-group rows.
        gw (int): Qwen merged-group columns.

    Returns:
        torch.Tensor: FP32 logits shaped ``(F,gh,gw)``.

    Raises:
        RuntimeError: Tile counts or stretched dimensions disagree.
    """
    return map_stretched_tile_logits_to_qwen_grid(
        per_frame_tiles,
        tile_rows=n_th,
        tile_columns=n_tw,
        score_h=score_h,
        score_w=score_w,
        gh=gh,
        gw=gw,
    )


class M41PrunerBackend(MultiResBackend):
    """Score Qwen's finest grid with one authenticated M4.1 pruner export.

    Attributes:
        host (M41BackendHost): Qwen wrapper supplying device and timers.
        keep_ratio (float): Fraction of all video groups retained by top-k.
        _keep_window (int): Temporal selection-window size; zero is frame-global.
        _gate_mode (str): Stable whole-video ``topk`` or strict ``threshold``.
        _gate_threshold (float): Finite raw-logit boundary used by threshold
            selection; zero preserves the trained operating point.
        _coarse_m (int): Zero for finest-only or an even tile-relative coarse
            scale size. Coarse tokens ride on top of the fine policy budget.
        _score_batch_size (int): Surveyed fixed maximum number of images or
            tiles per pruner forward.
        _batching_contract (str): Pinned fixed-batch deployment semantics.
        _geometry_contract (str): Pinned backend-owned image/grid semantics.
        _route (PrunerInputRoute): Exact preprocessing route from provenance.
        _pruner (Pruner): Loaded direct pruner in eager inference mode.
        _tokenizer (object): Export-local matched SigLIP2 tokenizer.
        _last_context_clamp (ClampResult | None): Latest context-budget outcome.
    """

    def __init__(
        self,
        host: M41BackendHost,
        *,
        m41_export: str | Path,
        m41_contract_sha256: str | None = None,
        m41_geometry_contract: str | None = None,
        m41_batching_contract: str | None = None,
        keep_ratio: float = 0.2,
        keep_window: int = 0,
        m41_score_batch_size: int | None = None,
        m41_policy_overlay: str | Path | None = None,
        m41_policy_overlay_sha256: str | None = None,
        m41_run_contract_sha256: str | None = None,
        m41_policy_overlay_source: str = "m2.4",
        gate_mode: str = "topk",
        gate_threshold: float = 0.0,
        coarse_m: int = 0,
        coarse_in_budget: bool = False,
    ) -> None:
        """Load one export and configure fixed eager inference behavior.

        Args:
            host (M41BackendHost): Qwen wrapper supplying device and timers.
            m41_export (str | Path): Self-contained M4.1 export directory.
            m41_contract_sha256 (str | None): Optional exact authenticated
                export-contract digest pinned by the benchmark manifest.
            m41_geometry_contract (str | None): Required exact deployment-
                geometry revision. Only :data:`M41_GEOMETRY_CONTRACT` is
                supported; omission is rejected so legacy model-argument strings
                cannot silently acquire new semantics.
            m41_batching_contract (str | None): Required exact fixed-batch
                deployment revision. Only :data:`M41_BATCHING_CONTRACT` is
                supported.
            keep_ratio (float): Frame-global fraction of Qwen groups to retain.
            keep_window (int): Optional number of cubes per top-k window. Zero
                selects across the complete video.
            m41_score_batch_size (int | None): Required positive surveyed
                maximum frame/tile images per scoring forward. One prompt query
                is broadcast to every fixed-size batch.
            m41_policy_overlay (str | Path | None): Optional head-only policy
                overlay applied over the authenticated base export.
            m41_policy_overlay_sha256 (str | None): Required full-file digest
                whenever ``m41_policy_overlay`` is supplied.
            m41_run_contract_sha256 (str | None): Required producing-run
                contract digest whenever an overlay is supplied.
            m41_policy_overlay_source (str): Explicit overlay producer. M2.4
                requires dropout metadata 0.2; M7.2.3 requires 0.0.
            gate_mode (str): ``topk`` (the historical default) or ``threshold``.
                Threshold mode applies to the authenticated export head, with
                an optional authenticated overlay replacing that head.
            gate_threshold (float): Finite raw-logit boundary. Threshold mode
                uses the strict predicate ``raw_logit > gate_threshold``;
                top-k requires the default zero value because it ignores the
                boundary.
            coarse_m (int): Zero for finest-only; otherwise an even tile-relative
                coarse-grid size in ``[2, 16]``.
            coarse_in_budget (bool): Must remain false. The trained fine
                decisions are preserved and coarse tokens are charged on top.

        Returns:
            None.

        Raises:
            ValueError: Geometry, batching, or selection arguments are invalid.
            RuntimeError: CUDA is unavailable for this backend, or the export
                contract is invalid or unsupported.
        """
        super().__init__(host)
        if not 0.0 < float(keep_ratio) <= 1.0:
            raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")
        if int(keep_window) < 0:
            raise ValueError(f"keep_window must be non-negative, got {keep_window}")
        if gate_mode not in ("topk", "threshold"):
            raise ValueError(
                f"M4.1 gate_mode must be topk|threshold, got {gate_mode!r}"
            )
        parsed_gate_threshold: float = float(gate_threshold)
        if not math.isfinite(parsed_gate_threshold):
            raise ValueError("M4.1 gate_threshold must be finite")
        if gate_mode == "topk" and parsed_gate_threshold != 0.0:
            raise ValueError("M4.1 top-k requires gate_threshold=0")
        overlay_values: tuple[object | None, ...] = (
            m41_policy_overlay,
            m41_policy_overlay_sha256,
            m41_run_contract_sha256,
        )
        if any(value is not None for value in overlay_values) and not all(
            value is not None for value in overlay_values
        ):
            raise ValueError(
                "M4.1 overlay deployment requires path, overlay SHA-256, and "
                "run-contract SHA-256 together"
            )
        has_overlay: bool = m41_policy_overlay is not None
        if has_overlay and gate_mode == "topk" and int(keep_window) != 0:
            raise ValueError(
                "an M4.1 policy overlay using top-k requires keep_window=0 "
                "for one stable whole-video selection"
            )
        overlay_dropout: float = _overlay_dropout(m41_policy_overlay_source)
        if not has_overlay and m41_policy_overlay_source != "m2.4":
            raise ValueError(
                "m41_policy_overlay_source is meaningful only with an overlay"
            )
        if isinstance(coarse_m, bool) or (
            int(coarse_m) != 0
            and (int(coarse_m) % 2 != 0 or not 2 <= int(coarse_m) <= 16)
        ):
            raise ValueError("M4.1 coarse_m must be 0, or an even value in [2, 16]")
        if bool(coarse_in_budget):
            raise ValueError(
                "M4.1 coarse tokens ride on top of the trained fine policy; "
                "coarse_in_budget must be false"
            )
        if m41_geometry_contract != M41_GEOMETRY_CONTRACT:
            raise ValueError(
                "unsupported M4.1 deployment geometry contract: "
                f"{m41_geometry_contract!r}; expected {M41_GEOMETRY_CONTRACT!r}"
            )
        if m41_batching_contract != M41_BATCHING_CONTRACT:
            raise ValueError(
                "unsupported M4.1 deployment batching contract: "
                f"{m41_batching_contract!r}; expected {M41_BATCHING_CONTRACT!r}"
            )
        try:
            score_batch_size: int = int(m41_score_batch_size)  # type: ignore[arg-type]
        except (TypeError, ValueError) as error:
            raise ValueError(
                "m41_score_batch_size must be a positive integer, got "
                f"{m41_score_batch_size!r}"
            ) from error
        if score_batch_size <= 0:
            raise ValueError(
                f"m41_score_batch_size must be positive, got {m41_score_batch_size!r}"
            )

        self.host: M41BackendHost = host
        self.keep_ratio: float = float(keep_ratio)
        self._keep_window: int = int(keep_window)
        self._gate_mode: str = gate_mode
        self._gate_threshold: float = parsed_gate_threshold
        self._coarse_m: int = int(coarse_m)
        self._score_batch_size: int = score_batch_size
        self._geometry_contract: str = M41_GEOMETRY_CONTRACT
        self._batching_contract: str = M41_BATCHING_CONTRACT
        self._device: torch.device = torch.device(host._device)
        if self._device.type != "cuda":
            raise RuntimeError(
                "the canonical M4.1 deployment backend requires CUDA; "
                "CPU image preprocessing is no longer supported"
            )

        export_path: Path = Path(m41_export).expanduser()
        loaded: LoadedPrunerExport = load_pruner_export(
            export_path,
            expected_contract_sha256=m41_contract_sha256,
        )
        self._route: PrunerInputRoute = _export_route(loaded)
        self._pruner: Pruner = loaded.model.to(self._device)
        if m41_policy_overlay is not None:
            assert m41_policy_overlay_sha256 is not None
            assert m41_run_contract_sha256 is not None
            if m41_contract_sha256 is None:
                raise ValueError(
                    "m41_contract_sha256 is required when loading a policy overlay"
                )
            load_authenticated_m41_head_overlay(
                self._pruner.head,
                m41_policy_overlay,
                expected_file_sha256=m41_policy_overlay_sha256,
                expected_base_export_contract_sha256=m41_contract_sha256,
                expected_run_contract_sha256=m41_run_contract_sha256,
                expected_pruner_dropout=overlay_dropout,
            )
        self._pruner.requires_grad_(False)
        self._pruner.eval()

        # AutoTokenizer selects the exported SigLIP/SigLIP2 tokenizer class.
        # local_files_only is load-bearing: an authenticated export must remain
        # standalone and must not silently consult a mutable cache or network.
        # https://huggingface.co/docs/transformers/main_classes/tokenizer#transformers.AutoTokenizer.from_pretrained
        from transformers import AutoTokenizer

        self._tokenizer: object = AutoTokenizer.from_pretrained(
            str(loaded.tokenizer_dir), local_files_only=True
        )
        self._last_context_clamp: ClampResult | None = None

    def num_scales(self) -> int:
        """Return the single finest scale emitted by this backend.

        Returns:
            int: Always one.
        """
        return 2 if self._coarse_m else 1

    def _encode_prompt(self, prompt: str) -> QueryStates:
        """Encode one prompt once for reuse across every image chunk.

        Args:
            prompt (str): Complete sample prompt.

        Returns:
            QueryStates: Per-layer prompt query states with batch size one.
        """
        token_ids_cpu, token_mask_cpu = tokenize_prompt(self._tokenizer, prompt)
        batched_token_ids_cpu: torch.Tensor = token_ids_cpu.unsqueeze(0)  # (1, C, 64)
        batched_token_mask_cpu: torch.Tensor = token_mask_cpu.unsqueeze(0)  # (1, C, 64)
        with self.host.timer("m41_text_h2d_ms"):
            input_ids: torch.Tensor = batched_token_ids_cpu.to(  # (1, C, 64)
                self._device, non_blocking=True
            )
            attention_mask: torch.Tensor = batched_token_mask_cpu.to(  # (1, C, 64)
                self._device, non_blocking=True
            )
        with self.host.timer("m41_text_ms"):
            with (
                torch.inference_mode(),
                torch.autocast(
                    device_type=self._device.type,
                    dtype=torch.bfloat16,
                    enabled=self._device.type == "cuda",
                ),
            ):
                text_features: TextFeatures = self._pruner.encode_text(
                    input_ids, attention_mask
                )
                query_states: QueryStates = self._pruner.encode_query(text_features)
        return query_states

    def _score_vision_batch(
        self,
        inputs: VisionInputs,
        query_states: QueryStates,
    ) -> torch.Tensor:
        """Encode and score one device-resident vision chunk.

        Args:
            inputs (VisionInputs): Typed GPU image batch matching the export
                route.
            query_states (QueryStates): Singleton prompt query to broadcast.

        Returns:
            torch.Tensor: FP32 raw logits shaped ``(B, P)``.

        Raises:
            RuntimeError: Inputs are off-device or the pruner returns a
                non-matrix score tensor.
        """
        _require_vision_inputs_on_device(inputs, self._device)
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=self._device.type,
                dtype=torch.bfloat16,
                enabled=self._device.type == "cuda",
            ),
        ):
            with self.host.timer("m41_vision_ms"):
                vision_features: VisionFeatures = self._pruner.encode_vision(inputs)
            with self.host.timer("m41_head_ms"):
                batch_logits: torch.Tensor = self._pruner.score_from_query(  # (B, P)
                    vision_features, query_states
                ).float()
        if batch_logits.ndim != 2:
            raise RuntimeError(
                f"M4.1 pruner must return (B, P) logits, got {tuple(batch_logits.shape)}"
            )
        return batch_logits

    def _score_uint8_images(
        self,
        images: torch.Tensor,
        route: PrunerInputRoute,
        query_states: QueryStates,
        *,
        prep_timer_key: str,
        global_tile_geometry: GlobalTileGeometry | None = None,
    ) -> torch.Tensor:
        """Prepare and score resident uint8 images in bounded chunks.

        This is the only deployment path into the M4.1 vision tower. The raw
        frames have already crossed H2D once; normalization, optional
        NaFlex-128 resize, NaFlex patch packing, masks, and shapes are produced
        on the scoring device for each bounded model batch.

        Args:
            images (torch.Tensor): Resident uint8 images shaped ``(B,3,H,W)``.
            route (PrunerInputRoute): Patch32 or NaFlex collation contract.
            query_states (QueryStates): Singleton prompt query to broadcast.
            prep_timer_key (str): Accumulating GPU preprocessing timer.
            global_tile_geometry (GlobalTileGeometry | None): Optional global
                transformed-canvas geometry parallel to ``images``.

        Returns:
            torch.Tensor: Concatenated FP32 logits shaped ``(B,P)``.

        Raises:
            ValueError: The image batch is empty or malformed.
            RuntimeError: Chunks produce inconsistent patch widths.
        """
        if images.ndim != 4 or int(images.shape[0]) < 1:
            raise ValueError(
                "M4.1 uint8 image batch must have shape (B,3,H,W) with B>0"
            )
        if images.dtype != torch.uint8 or images.device != self._device:
            raise ValueError(
                "M4.1 images must be resident uint8 tensors on the scoring "
                f"device {self._device}; got dtype={images.dtype}, "
                f"device={images.device}"
            )
        chunks: list[torch.Tensor] = []
        image_count: int = int(images.shape[0])
        if (
            global_tile_geometry is not None
            and int(global_tile_geometry.tile_grid_shapes.shape[0]) != image_count
        ):
            raise ValueError(
                "global tile geometry batch must match the uint8 image batch"
            )
        # The configured value is a fixed, surveyed H200 cap. Smaller samples
        # naturally form one smaller batch; larger samples are split without an
        # adaptive retry or a full-sample sentinel.
        batch_size: int = min(self._score_batch_size, image_count)
        record_metric: object = getattr(self.host, "_record_metric", None)
        if callable(record_metric):
            record_metric("m41_score_batch_size", float(self._score_batch_size))
            record_metric("m41_score_effective_batch_size", float(batch_size))
            record_metric("m41_score_image_count", float(image_count))
        # Keep one outer autocast scope alive across every bounded chunk.  The
        # model export stores FP32 weights, and autocast's weight-cast cache is
        # scoped to the outermost context.  Re-entering it independently for
        # dozens of 16-image chunks discarded and rebuilt those BF16 casts on
        # every forward; this outer scope preserves identical autocast math
        # while avoiding repeated conversion.  _score_vision_batch retains its
        # local scope so it remains safe when called directly.
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=self._device.type,
                dtype=torch.bfloat16,
                enabled=self._device.type == "cuda",
            ),
        ):
            for start in range(0, image_count, batch_size):
                image_chunk: torch.Tensor = images[  # (Bc, 3, H, W) uint8
                    start : start + batch_size
                ]
                with self.host.timer(prep_timer_key):
                    if global_tile_geometry is None:
                        inputs: VisionInputs = vision_inputs_from_uint8(
                            image_chunk,
                            route,
                        )
                    else:
                        chunk_geometry: GlobalTileGeometry = GlobalTileGeometry(
                            tile_grid_shapes=global_tile_geometry.tile_grid_shapes[
                                start : start + batch_size
                            ],
                            tile_indices=global_tile_geometry.tile_indices[
                                start : start + batch_size
                            ],
                        )
                        inputs = vision_inputs_from_uint8(
                            image_chunk,
                            route,
                            global_tile_geometry=chunk_geometry,
                        )
                logits: torch.Tensor = self._score_vision_batch(  # (B_chunk, P)
                    inputs, query_states
                )
                chunks.append(logits)
        try:
            return torch.cat(chunks, dim=0)  # (F_or_tiles, P)
        except RuntimeError as error:
            raise RuntimeError(
                "M4.1 GPU image chunks produced incompatible patch-logit widths"
            ) from error

    def _score_patch32_tiles(
        self,
        frames: torch.Tensor,
        proc_h: int,
        proc_w: int,
        query_states: QueryStates,
    ) -> torch.Tensor:
        """Score and stitch exact 256-pixel Patch32 tiles for every frame.

        Args:
            frames (torch.Tensor): Resident uint8 frames shaped ``(F,3,H,W)``.
            proc_h (int): Qwen processed frame height.
            proc_w (int): Qwen processed frame width.
            query_states (QueryStates): Singleton prompt query to broadcast.

        Returns:
            torch.Tensor: FP32 per-frame logits shaped ``(F, gh, gw)``.

        Raises:
            RuntimeError: Patch32 emits other than 64 logits per tile.
        """
        gh: int = proc_h // QWEN_GROUP_PX
        gw: int = proc_w // QWEN_GROUP_PX
        return self._score_tiled_route(
            frames,
            proc_h,
            proc_w,
            gh,
            gw,
            "patch32",
            query_states,
        )

    def _score_naflex128_tiles(
        self,
        frames: torch.Tensor,
        proc_h: int,
        proc_w: int,
        query_states: QueryStates,
    ) -> torch.Tensor:
        """Score exact 256-pixel tiles after the pinned 128-pixel downsize.

        Args:
            frames (torch.Tensor): Resident uint8 frames shaped ``(F,3,H,W)``.
            proc_h (int): Qwen processed frame height.
            proc_w (int): Qwen processed frame width.
            query_states (QueryStates): Singleton prompt query to broadcast.

        Returns:
            torch.Tensor: FP32 per-frame logits shaped ``(F, gh, gw)``.

        Raises:
            RuntimeError: NaFlex-128 emits other than 64 logits per tile.
        """
        gh: int = proc_h // QWEN_GROUP_PX
        gw: int = proc_w // QWEN_GROUP_PX
        return self._score_tiled_route(
            frames,
            proc_h,
            proc_w,
            gh,
            gw,
            "naflex_128",
            query_states,
        )

    def _score_tiled_route(
        self,
        frames: torch.Tensor,
        proc_h: int,
        proc_w: int,
        gh: int,
        gw: int,
        route: PrunerInputRoute,
        query_states: QueryStates,
    ) -> torch.Tensor:
        """Stretch, tile, score, and area-map one fixed-grid route.

        Args:
            frames (torch.Tensor): Resident uint8 frames shaped ``(F,3,H,W)``.
            proc_h (int): Qwen processed frame height.
            proc_w (int): Qwen processed frame width.
            gh (int): Qwen merged-group rows.
            gw (int): Qwen merged-group columns.
            route (PrunerInputRoute): ``patch32`` or ``naflex_128``.
            query_states (QueryStates): Singleton prompt query to broadcast.

        Returns:
            torch.Tensor: FP32 per-frame logits shaped ``(F,gh,gw)``.

        Raises:
            ValueError: A non-tiled route is supplied.
            RuntimeError: The model does not emit 64 logits per tile.
        """
        if route not in ("patch32", "naflex_128"):
            raise ValueError(f"route {route!r} is not a tiled M4.1 route")

        score_h: int
        score_w: int
        score_h, score_w = tile_fit_target(proc_h, proc_w, "stretch", TILE_PX)
        n_th: int = score_h // TILE_PX
        n_tw: int = score_w // TILE_PX
        with self.host.timer("m41_tile_prep_ms"):
            stretched_frames: torch.Tensor = resize_uint8_bilinear(  # (F,3,Hs,Ws)
                frames,
                (score_h, score_w),
            )
            tiles: torch.Tensor = tile_frames_uint8(  # (F*Nt,3,256,256)
                stretched_frames,
                tile_px=TILE_PX,
            )

        model_config: object = getattr(getattr(self, "_pruner", None), "config", None)
        position_mode: object = getattr(
            model_config,
            "vision_position_mode",
            "pretrained",
        )
        if position_mode == "global":
            frame_count: int = int(frames.shape[0])
            global_geometry: GlobalTileGeometry | None = build_global_tile_geometry(
                frame_count,
                n_th,
                n_tw,
                device=tiles.device,
            )
        else:
            global_geometry = None

        tile_logits: torch.Tensor
        if global_geometry is None:
            # Preserve the historical call shape for local/pretrained and
            # positionless exports, including downstream test seams.
            tile_logits = self._score_uint8_images(  # (F*Nt, 64)
                tiles,
                route,
                query_states,
                prep_timer_key="m41_tile_prep_ms",
            )
        else:
            tile_logits = self._score_uint8_images(  # (F*Nt, 64)
                tiles,
                route,
                query_states,
                prep_timer_key="m41_tile_prep_ms",
                global_tile_geometry=global_geometry,
            )
        if int(tile_logits.shape[1]) != GROUPS_PER_TILE:
            raise RuntimeError(
                f"{route} export must emit 64 logits per source tile; "
                f"got {int(tile_logits.shape[1])}"
            )
        per_frame_tiles: torch.Tensor = tile_logits.reshape(  # (F, Nt, 64)
            int(frames.shape[0]), n_th * n_tw, GROUPS_PER_TILE
        )
        return _map_stretched_tiles_to_qwen_grid(
            per_frame_tiles,
            n_th=n_th,
            n_tw=n_tw,
            score_h=score_h,
            score_w=score_w,
            gh=gh,
            gw=gw,
        )

    def _score_native_naflex(
        self,
        frames: torch.Tensor,
        proc_h: int,
        proc_w: int,
        gh: int,
        gw: int,
        query_states: QueryStates,
    ) -> torch.Tensor:
        """Halve each complete frame and directly score Qwen's group grid.

        Args:
            frames (torch.Tensor): Resident uint8 frames shaped ``(F,3,H,W)``.
            proc_h (int): Qwen processed frame height.
            proc_w (int): Qwen processed frame width.
            gh (int): Qwen merged-group rows.
            gw (int): Qwen merged-group columns.
            query_states (QueryStates): Singleton prompt query to broadcast.

        Returns:
            torch.Tensor: FP32 per-frame logits shaped ``(F, gh, gw)``.

        Raises:
            RuntimeError: Backend geometry or model output is inconsistent.
        """
        if proc_h != gh * QWEN_GROUP_PX or proc_w != gw * QWEN_GROUP_PX:
            raise RuntimeError(
                "native NaFlex Qwen geometry is inconsistent: "
                f"frame={proc_h}x{proc_w}, groups={gh}x{gw}"
            )
        score_h: int = proc_h // 2
        score_w: int = proc_w // 2
        expected_patches: int = gh * gw
        if expected_patches > NAFLEX_MAX_PATCHES:
            raise RuntimeError(
                "native NaFlex fixed half-resolution grid exceeds the export's "
                f"{NAFLEX_MAX_PATCHES}-patch limit: {gh}x{gw}={expected_patches}; "
                "the backend will not resize again to satisfy the cap"
            )

        with self.host.timer("m41_frame_prep_ms"):
            half_frames: torch.Tensor = resize_uint8_bilinear(  # (F,3,H/2,W/2)
                frames,
                (score_h, score_w),
            )

        flat_logits: torch.Tensor = self._score_uint8_images(  # (F, P)
            half_frames,
            "naflex",
            query_states,
            prep_timer_key="m41_frame_prep_ms",
        )
        if int(flat_logits.shape[1]) != expected_patches:
            raise RuntimeError(
                "native NaFlex output does not directly match Qwen's group grid: "
                f"got {int(flat_logits.shape[1])}, expected {expected_patches}"
            )
        # One Patch16 token over the half-resolution frame covers exactly one
        # 32x32 Qwen group in the nearest32 source frame. Preserve row-major
        # logits exactly: spatial interpolation or 2x2 score pooling would alter
        # a grid that is already aligned.
        return flat_logits.reshape(int(frames.shape[0]), gh, gw)  # (F, gh, gw)

    def _validate_frames(
        self,
        frames: list[Image.Image],
        *,
        grid_t: int,
        proc_h: int,
        proc_w: int,
    ) -> None:
        """Require frame order and geometry to agree with Qwen's base build.

        Args:
            frames (list[Image.Image]): Decoded RGB frames.
            grid_t (int): Qwen temporal cube count.
            proc_h (int): Qwen processed frame height.
            proc_w (int): Qwen processed frame width.

        Returns:
            None.

        Raises:
            RuntimeError: Frame count, mode, size, or group alignment differs.
        """
        if len(frames) != 2 * grid_t:
            raise RuntimeError(
                f"M4.1 every-frame scoring needs 2*grid_t frames; "
                f"got len(frames)={len(frames)}, grid_t={grid_t}"
            )
        if proc_h % QWEN_GROUP_PX or proc_w % QWEN_GROUP_PX:
            raise RuntimeError(
                f"Qwen processed size must be 32-aligned, got {proc_h}x{proc_w}"
            )
        for frame in frames:
            if frame.mode != "RGB":
                raise RuntimeError(
                    f"M4.1 preprocessing requires RGB frames, got {frame.mode!r}"
                )
            if frame.size != (proc_w, proc_h):
                raise RuntimeError(
                    "decoded frame geometry differs from Qwen's base grid: "
                    f"frame={frame.size[::-1]}, base={(proc_h, proc_w)}"
                )

    def plan_scales(
        self,
        frames: list[Image.Image],
        prompt: str,
        base_inputs: object,
        *,
        question: str | None = None,
    ) -> list[ScaleSpec]:
        """Score every frame, mean pairs, select globally, and emit one scale.

        Args:
            frames (list[Image.Image]): Decoded Qwen input frames in temporal order.
            prompt (str): Complete scorer-conditioning prompt.
            base_inputs (object): Qwen processor mapping containing
                ``video_grid_thw``.

        Returns:
            list[ScaleSpec]: Fine pruning decision, optionally preceded by the
            contract-selected always-kept coarse scale.

        Raises:
            RuntimeError: Frame geometry or score geometry violates the shared
                Qwen/pruner contract.
        """
        del question  # M4.1 keeps its established host-formatted prompt contract.
        grid_t: int
        gh: int
        gw: int
        proc_h: int
        proc_w: int
        grid_t, gh, gw, proc_h, proc_w = self._base_geom(base_inputs)
        self._validate_frames(
            frames,
            grid_t=grid_t,
            proc_h=proc_h,
            proc_w=proc_w,
        )

        with self.host.timer("prune_ms"):
            with self.host.timer("prune_total_ms"):
                query_states: QueryStates = self._encode_prompt(prompt)
                # Canonical M4.1 deployment stages the decoded RGB frames once.
                # All route-specific resize, tiling, normalization, and NaFlex
                # packing happens from this resident uint8 tensor; there is no
                # CPU image-preparation fallback.
                with self.host.timer("m41_vision_h2d_ms"):
                    device_frames: torch.Tensor = stage_rgb_frames(  # (F,3,H,W)
                        frames,
                        self._device,
                    )
                if self._route == "patch32":
                    per_frame_logits: torch.Tensor = (
                        self._score_patch32_tiles(  # (F,gh,gw)
                            device_frames, proc_h, proc_w, query_states
                        )
                    )
                elif self._route == "naflex_128":
                    per_frame_logits = self._score_naflex128_tiles(
                        device_frames, proc_h, proc_w, query_states
                    )  # (F, gh, gw)
                else:
                    per_frame_logits = self._score_native_naflex(
                        device_frames, proc_h, proc_w, gh, gw, query_states
                    )  # (F, gh, gw)

                expected_frame_shape: tuple[int, int, int] = (len(frames), gh, gw)
                if tuple(per_frame_logits.shape) != expected_frame_shape:
                    raise RuntimeError(
                        "M4.1 per-frame scores do not match Qwen's finest grid: "
                        f"got {tuple(per_frame_logits.shape)}, "
                        f"expected {expected_frame_shape}"
                    )
                logits: torch.Tensor = pool_frame_pairs(  # (L, gh, gw)
                    per_frame_logits, frame_pool="mean"
                )

        ranked_logits: torch.Tensor = logits.detach()  # (L, gh, gw)
        gate_mode: str = getattr(self, "_gate_mode", "topk")
        if gate_mode == "threshold":
            # Strictly match m242.policy.deterministic_mask. Equality is dropped;
            # applying sigmoid first would be mathematically redundant and can
            # perturb boundary behavior in reduced precision.
            gate_threshold: float = float(getattr(self, "_gate_threshold", 0.0))
            keep_grid: torch.Tensor = ranked_logits > gate_threshold  # (L, gh, gw) bool
        else:
            keep_grid = _stable_grouped_topk(  # (L, gh, gw) bool
                ranked_logits,
                self.keep_ratio,
                self._keep_window,
            )
        coarse_m: int = int(getattr(self, "_coarse_m", 0))
        coarse_spec: ScaleSpec | None = (
            coarse_scale_spec(proc_h, proc_w, coarse_m, gh, gw) if coarse_m else None
        )
        coarse_tokens: int = (
            grid_t * coarse_spec.scale_grid[0] * coarse_spec.scale_grid[1]
            if coarse_spec is not None
            else 0
        )
        clamp: ClampResult = clamp_keep_to_context(
            ranked_logits,
            keep_grid,
            coarse_tokens=coarse_tokens,
        )
        self._last_context_clamp = clamp
        fine_spec: ScaleSpec = ScaleSpec(
            resize_ops=None,
            keep=clamp.mask,
            all_kept=False,
            scale_grid=(gh, gw),
            finest=(gh, gw),
            scores=None,
        )
        return [fine_spec] if coarse_spec is None else [coarse_spec, fine_spec]
