"""Qwen3.5-VL multi-resolution input adapter (M1.4.0).

Feeds a coarse+fine pruned video stream through the standard Qwen3.5-VL
backbone. The *which patches to keep* decision comes from a pluggable
pruner backend (``eval/models/multires/backends/<backend>/backend.py``):

  * ``qformer`` (default) -- the trained M1.8 SigLIP2 scorer. It is
    single-scale (scores only the finest ``(gh, gw)`` merged grid), so
    the backend pairs its pruned fine scale with an always-kept coarse
    4x4 whole-frame scale (16 global tokens/cube). The fine selection is
    wired with a straight-through (STE) score gate -- identity in forward
    (inference unperturbed), gradient-ready for a future joint SFT.
  * ``qformer_finest`` -- the SAME M1.8 scorer but emitting ONLY the pruned
    fine ``(gh, gw)`` scale (no coarse 4x4). With ``blackout=true`` the
    non-selected patches' pixels are zeroed + dense-encoded + kept as
    content-free tokens (no attention mask) instead of pruned -- the leak-free
    "remove information, keep positions" probe (M1.4.4). Siblings ``noise=true``
    / ``dim=true`` change only the pixel fill (fixed noise vector / x0.1 soft
    occlusion); ``blackout_embed=true`` (blackout-2, v0) instead occludes at the
    PATCH-EMBEDDING level -- pixels untouched, but the patch_embed output rows of
    the non-selected patches are zeroed (= blackout minus the conv bias), and
    ``dim_embed=true`` (dim-2) is the same embedding-level occlusion but MULTIPLIES
    those rows by 0.1 instead of zeroing them, and ``dim_embed_black=true`` (dim-3)
    blends them toward the true-black-patch embedding (0.1*row + 0.9*black) instead
    of toward zero. With
    ``gate_mode=leaky`` (M2.1.3) it instead keeps ALL fine tokens and
    multiplies each by the training ``LeakyGateEstimator`` gate
    (``sigmoid(logit)`` above the top-K threshold, ``leaky_alpha*sigmoid(logit)``
    below) -- applied at inference too, so the eval reproduces the training
    leaky forward (used to validate that gate vs plain prune vs no prune).
  * ``m41`` -- a clean, direct ``stove.pruner`` backend for the three M4.1
    Patch32 / NaFlex / NaFlex-128 exports. It scores every decoded frame,
    arithmetic-means adjacent raw-logit pairs into Qwen cubes, and emits one
    pruned finest scale. The fixed-resolution routes use 256-pixel deployment
    tiles; native NaFlex scores each whole frame without tiling.
  * ``vista_scout`` / ``vista_scout_finest`` -- Vista-LLM's BLIP-2 Semantic
    Scout as a score-only backend. The former uses the shared coarse tier; the
    latter is finest-only. Both use this adapter's fixed-K selection, sparse
    Qwen vision path, packer, MRoPE, and generation rather than Vista's dynamic
    budgeter, DPC completion, or post-ViT splice.
  * ``autogaze`` -- the out-of-process AutoGaze daemon, multi-scale tile
    masks {2,4,7,14} (non-differentiable).
  * ``manual`` -- M1.8.2 object-permanence probe: a hand-authored keep grid
    (finest-only, no scorer) that removes a SPECIFIC object's patches over a
    chosen frame range -- the same token-drop the pruner does, decided by hand.
    The mask is set per-sample via ``backend.set_mask(...)`` (see
    ``eval/models/multires/manual_mask.py`` and ``exprs/M1.8.2_object_permanence``).

A backend returns a list of :class:`~eval.models.multires.geom.ScaleSpec` --
the per-scale pruner *decision* only (a resize recipe + a keep mask), no
encoding. This wrapper owns the shared encode -- per-scale resize ->
build_inputs (or reuse base pixels) -> frozen ViT -> merge
(:meth:`_encode_specs`) -- then the shared packer: order tokens coarse->fine
per cube, assign MRoPE ``(t, h, w)`` via the **coverage-center** scheme (a
coarse patch gets the center of the fine-grid region it covers), add a
zero-init per-scale embedding, rebuild the per-cube ``<|video_pad|>`` layout,
and splice. So the only backend-specific code is the pruner itself.

Pure-geometry helpers live in ``multires/geom.py`` (unit-tested on CPU);
the resize / patchify / backend pieces in the sibling ``multires`` modules.
See the "Adapter design" section of ``exprs/M1.4.0_input_adapt/REPORT.md``.

Shape legend:
  L        = number of cubes (frame pairs); grid_t == L
  gh/gw    = frame's finest merged grid = (grid_h//2, grid_w//2)
  N        = total packed multi-res tokens
  S'       = rebuilt sequence length; llm_hidden = LLM hidden dim
"""

# The ``int(...)`` / ``float(...)`` / ``str(...)`` coercions in this file are
# deliberate, even where a declared type says they are redundant: ``_init_model``
# takes model_args from lmms-eval's arg-string parser, which yields bool / int /
# float / str depending on how the value happens to look (``keep_ratio=1`` is an
# int, ``keep_ratio=0.2`` a float), and the numpy-facing helpers can be handed
# ``np.int64`` where an ``int`` is declared.
# pyrefly: ignore-errors[unnecessary-type-conversion]

from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import (
    Any,
    Callable,
    NamedTuple,
    Optional,
    TYPE_CHECKING,
    TypedDict,
    TypeGuard,
)
from unittest.mock import patch

import numpy as np
import torch
from loguru import logger as eval_logger
from PIL import Image as _PILImage
from stove.keep_mask import pack_keep_mask

# Model / processor classes stay lazily imported inside ``_init_model``; this is
# just the container they return, needed at runtime by ``_build_inputs``.
from transformers.feature_extraction_utils import BatchFeature
from transformers.modeling_outputs import CausalLMOutputWithPast

if TYPE_CHECKING:
    from transformers.generation.utils import GenerateDecoderOnlyOutput

from eval.models._base import _parse_bool, EvalModel
from eval.models._video_decode import (
    decode_video_at_resolution,
    FRAME_DIR_ASSUMED_FPS,
    FramePolicy,
    NATIVE_PIL_BICUBIC_RESIZE,
    open_video_reader,
    parse_resolution_arg,
    planned_frame_count,
    resolve_decode_geometry,
    resolve_decode_resize_mode,
    resolve_frame_policy,
)
from eval.models.multires.backends import (
    DEFAULT_EVAL_FRAME_POOL,
    make_backend,
    MultiResBackend,
)
from eval.models.multires.encode import encode_scales, EncodeContext, needs_frame_pixels
from eval.models.multires.geom import (
    DenseVisualGeometry,
    fit_dense_visual_token_cap,
    GeomModule,
    ScaleBundle,
    ScaleSpec,
)
from eval.models.multires.loader import load_geom
from eval.models.multires.pack import (
    gather_merged_by_order,
    PackedScales,
    plan_and_gather,
)
from eval.models.multires.patchify import frames_to_gpu

# =====================================================================
# Base processor inputs (the subset the adapter consumes)
# =====================================================================


class Qwen35VideoInputs(TypedDict):
    """The processor outputs ``_build_inputs`` returns, moved to the model device.

    ``apply_chat_template(return_dict=True, return_tensors="pt")`` returns a
    transformers ``BatchFeature`` (a ``dict`` subclass) carrying more keys than
    this -- notably ``attention_mask``, which the adapter ignores (it builds its
    own all-ones mask). Only these three keys are read downstream, so the return
    is typed as exactly them. (Because the runtime object is a ``BatchFeature``,
    ``_build_inputs`` does its own device move -- callers must not ``.to()`` the
    bundle; a ``TypedDict`` has no ``.to()``.)
    """

    input_ids: "torch.Tensor"  # (1, S) prompt ids incl. <|video_pad|> slots
    pixel_values_videos: "torch.Tensor"  # (P_full, 1536) raw patch features
    video_grid_thw: "torch.Tensor"  # (1, 3) [grid_t, grid_h, grid_w] @ base res


def is_qwen35_video_inputs(obj: object) -> TypeGuard[Qwen35VideoInputs]:
    """Runtime check that a processor build carries the three keys we consume.

    A ``TypedDict`` has no runtime identity to ``isinstance`` against, so this
    is how the untyped HF build gets narrowed without a blind ``cast``: a
    missing key fails at the boundary instead of as a ``KeyError`` inside
    ``_pack``. Extra keys (``attention_mask``, ...) are fine -- the TypedDict is
    the subset read downstream, not the whole payload.

    Args:
        obj (object): candidate processor output, typically a ``BatchFeature``.

    Returns:
        TypeGuard[Qwen35VideoInputs]: True iff ``obj`` is a mapping whose
        ``input_ids`` / ``pixel_values_videos`` / ``video_grid_thw`` are all
        tensors.
    """
    if not isinstance(obj, Mapping):
        return False
    return all(
        isinstance(obj.get(k), torch.Tensor)
        for k in ("input_ids", "pixel_values_videos", "video_grid_thw")
    )


def _smart_resize_hw(
    h: "int", w: "int", max_pixels: "int", factor: "int" = 32
) -> "tuple[int, int]":
    """Qwen-style resize target: round ``(h, w)`` to multiples of ``factor``,
    scaled down (aspect preserved) to fit ``max_pixels``. Used only when
    ``resolution`` is unset -- decode to ~the pixel budget the base processor
    would pick, so the base build stays a near no-op. ``factor=32`` = Qwen3.5
    patch_size(16) * merge_size(2). Returns ``(H, W)``."""
    import math

    h_bar: "int" = max(factor, int(round(h / factor)) * factor)
    w_bar: "int" = max(factor, int(round(w / factor)) * factor)
    if h_bar * w_bar > max_pixels:
        beta: "float" = math.sqrt((h * w) / max_pixels)
        h_bar = max(factor, int(math.floor(h / beta / factor)) * factor)
        w_bar = max(factor, int(math.floor(w / beta / factor)) * factor)
    return h_bar, w_bar


# ``gather_merged_by_order`` now lives in ``multires/pack.py`` (M2.4 v6 Phase 4)
# so the training path can call the SAME function instead of copying it. It is
# re-exported here (imported above, listed in ``__all__``) because out-of-tree
# callers and tests import it from this module -- there must stay exactly ONE
# definition.
__all__: "list[str]" = [
    "gather_merged_by_order",
    "is_qwen35_video_inputs",
    "MultiResTokenMetrics",
    "Qwen35MultiRes",
    "Qwen35VideoInputs",
    "scale_token_metrics",
    "ScaleEmbedding",
]


# =====================================================================
# Per-tier token accounting (M2.4 v6)
# =====================================================================


class MultiResTokenMetrics(NamedTuple):
    """Packed-stream token counts split by tier, plus the budget-axis keep.

    Attributes:
        fine (int): Tokens emitted by the FINEST scale (the pruned tier).
        coarse (int): Tokens emitted by every scale below the finest -- the
            always-kept coarse tier(s). ``0`` for a finest-only stream.
        total (int): ``fine + coarse``; equals the packed stream length ``N``.
        keep_ratio_budget (float): ``total / (L * (gh*gw + coarse_cells))`` --
            what fraction of the DENSE multi-scale grid actually got spent.
    """

    fine: int
    coarse: int
    total: int
    keep_ratio_budget: float


def scale_token_metrics(
    scale_ids: np.ndarray,  # (N,) int scale index per packed token
    scale_grids: np.ndarray,  # (S, 2) int; per scale (Rk, Ck), coarse -> fine
    *,
    grid_t: int,
    gh: int,
    gw: int,
) -> MultiResTokenMetrics:
    """Split a packed multi-res stream's token count by tier.

    ``merger_out_tokens_count`` (the only count this wrapper used to emit)
    CONFLATES the coarse and fine tiers, so an ``m=2`` cell cannot be plotted
    at matched tokens against a finest-only one -- which is the entire point of
    v6's m=2 arm (PLAN_v6.md 3.4: the coarse tokens "are genuinely kept and
    genuinely spent", so they belong in the numerator of the token axis but not
    in the reward's). This is the split.

    The finest scale is LAST: backends emit specs coarse->fine (see
    ``backends.QformerBackend.plan_scales``, which returns
    ``[coarse_spec, fine_spec]``), and ``encode_scales`` preserves that order
    into ``ScaleBundle.scale_grids``. Everything before the last index is
    always-kept context, so summing them generalises to the 4-scale AutoGaze
    backend without special-casing the 2-scale qformer one.

    Pure numpy on purpose -- no torch, no ``self`` -- so the arithmetic is
    testable without importing this module's lmms-eval dependency chain.

    Args:
        scale_ids (np.ndarray): ``(N,)`` scale index per packed token
            (``MultiResPlan.scale_ids``, i.e. ``PackedScales.order[:, 0]``).
        scale_grids (np.ndarray): ``(S, 2)`` per-scale whole-frame merged grid,
            coarse->fine (``ScaleBundle.scale_grids``). Its length is ``S``,
            which is what ``minlength`` needs so an EMPTY tier still counts 0
            rather than shortening the histogram.
        grid_t (int): Number of cubes ``L``.
        gh (int): Dense finest merged rows per frame (``grid_h // 2``).
        gw (int): Dense finest merged cols per frame (``grid_w // 2``).

    Returns:
        MultiResTokenMetrics: Per-tier counts and the dense-relative keep.

    Raises:
        ValueError: If ``scale_grids`` is empty -- there is then no finest
            scale, so "fine vs coarse" is undefined and a silent 0 would be
            indistinguishable from a fully-pruned stream.
    """
    num_scales: int = int(len(scale_grids))
    if num_scales < 1:
        raise ValueError("scale_token_metrics needs at least one scale")
    counts: np.ndarray = np.bincount(  # (S,)
        np.asarray(scale_ids, dtype=np.int64).reshape(-1), minlength=num_scales
    )
    fine: int = int(counts[-1])
    coarse: int = int(counts[:-1].sum())
    # Denominator = the DENSE multi-scale grid: every finest cell plus every
    # coarse cell, per cube. Deliberately NOT `total`-relative and not
    # fine-only -- reporting fine-only would credit the m=2 arm for accuracy
    # bought with tokens it never paid for (PLAN_v6.md 3.4).
    coarse_cells: int = int(sum(int(r) * int(c) for r, c in scale_grids[:-1]))
    dense_per_cube: int = int(gh) * int(gw) + coarse_cells
    denom: int = int(grid_t) * dense_per_cube
    return MultiResTokenMetrics(
        fine=fine,
        coarse=coarse,
        total=int(counts.sum()),
        keep_ratio_budget=(float(counts.sum()) / float(denom)) if denom > 0 else 0.0,
    )


# =====================================================================
# Scale embedding (zero-init learned granularity handle)
# =====================================================================


class ScaleEmbedding(torch.nn.Module):
    """Per-scale additive embedding on the LLM token dim. Zero-init so the
    training-free baseline is unchanged; trainable for SFT."""

    def __init__(
        self, num_scales: "int", hidden: "int", device: "Any", dtype: "Any"
    ) -> "None":
        super().__init__()
        # emb: (num_scales, llm_hidden)
        self.emb: "torch.nn.Parameter" = torch.nn.Parameter(
            torch.zeros(num_scales, hidden, device=device, dtype=dtype)
        )

    def forward(
        self,
        tokens: "torch.Tensor",  # (N, llm_hidden)
        scale_ids: "torch.Tensor",  # (N,) scale index per token
    ) -> "torch.Tensor":  # (N, llm_hidden)
        return tokens + self.emb[scale_ids]


def _leaky_gate_vector(
    order: "np.ndarray",  # (N, 2) int -- (scale_id, row) per packed token
    scores_list: "list[Optional[torch.Tensor]]",  # per scale: (Kg,) gate or None
    device: "torch.device",
    dtype: "torch.dtype",
) -> "torch.Tensor":
    """Build the (N,) dense leaky gate aligned to the ``plan.order`` token sequence.

    The M2.1.3 leaky arm carries a per-token gate in ``bundle.scores_list`` (one
    ``(Kg,)`` tensor per gated scale, ``None`` for ungated scales). The packed
    stream orders tokens by ``plan.order`` (``(N, 2)`` of ``(scale_id, row)``), so
    the applied gate must satisfy ``gate[i] == scores_list[order[i,0]][order[i,1]]``
    (1.0 for an ungated scale). Vectorized per scale (a masked gather) rather than
    a per-token Python loop, since the dense stream can be tens of thousands of
    tokens. Factored out of :meth:`Qwen35MultiRes._pack` so the alignment is
    unit-testable without a GPU model (see tests/eval/models/test_leaky_inference_gate.py).

    Args:
        order (np.ndarray): ``(N, 2)`` int array of ``(scale_id, row)`` per token.
        scores_list (list[Optional[torch.Tensor]]): per-scale ``(Kg,)`` gate values
            (or ``None`` for an ungated scale).
        device (torch.device): device for the output gate.
        dtype (torch.dtype): dtype for the output gate.

    Returns:
        torch.Tensor: ``(N,)`` gate, ``gate[i] = scores_list[order[i,0]][order[i,1]]``
        (or ``1.0`` where that scale's scores are ``None``).
    """
    order_lt: "torch.Tensor" = torch.as_tensor(order, device=device)  # (N, 2) int
    gate: "torch.Tensor" = torch.ones(len(order), device=device, dtype=dtype)  # (N,)
    for s_id, lsc in enumerate(scores_list):
        if lsc is None:
            continue  # ungated scale -> gate stays 1.0
        lmask: "torch.Tensor" = order_lt[:, 0] == s_id  # (N,) bool
        gate[lmask] = lsc[order_lt[lmask, 1]].to(dtype)
    return gate


class _M41RuntimeConfig(NamedTuple):
    """Parsed and authenticated M4.1 deployment configuration.

    Attributes:
        export (str | None): Self-contained pruner export path.
        contract_sha256 (str | None): Export-contract digest.
        geometry_contract (str | None): Deployment geometry identity.
        batching_contract (str | None): Deployment batching identity.
        score_batch_size (int | None): Positive fixed scorer batch size.
        batch_survey_sha256 (str | None): Digest of the batch-size survey.
        policy_overlay (str | None): Authenticated head-overlay path.
        policy_overlay_sha256 (str | None): Digest of the complete overlay file.
        run_contract_sha256 (str | None): Producing-run contract identity.
        policy_overlay_source (str): Explicit M2.4 or M7.2.3 producer.
    """

    export: str | None
    contract_sha256: str | None
    geometry_contract: str | None
    batching_contract: str | None
    score_batch_size: int | None
    batch_survey_sha256: str | None
    policy_overlay: str | None
    policy_overlay_sha256: str | None
    run_contract_sha256: str | None
    policy_overlay_source: str


def _reject_retired_m41_options(extra_options: Mapping[str, Any]) -> None:
    """Reject retired M4.1 options before processing other model arguments.

    Args:
        extra_options (Mapping[str, Any]): Unrecognized wrapper options.

    Returns:
        None.

    Raises:
        ValueError: If the retired adaptive chunk-size option is present.
    """
    if "m41_score_chunk_size" in extra_options:
        raise ValueError(
            "m41_score_chunk_size is retired; use the positive fixed "
            "m41_score_batch_size with the authenticated batching contract"
        )


def _resolve_m41_runtime_config(
    *,
    pruner_kind: str,
    export: str | None,
    contract_sha256: str | None,
    geometry_contract: str | None,
    batching_contract: str | None,
    score_batch_size: int | None,
    batch_survey_sha256: str | None,
    policy_overlay: str | None,
    policy_overlay_sha256: str | None,
    run_contract_sha256: str | None,
    policy_overlay_source: str,
    gate_mode: str,
    gate_threshold: float,
    keep_window: int,
    frame_pool: str,
    coarse_in_budget: bool,
    scorer_compile: bool,
) -> _M41RuntimeConfig:
    """Parse and validate the clean-pruner deployment configuration.

    Args:
        pruner_kind (str): Selected backend kind.
        export (str | None): Self-contained pruner export path.
        contract_sha256 (str | None): Export-contract digest.
        geometry_contract (str | None): Deployment geometry identity.
        batching_contract (str | None): Deployment batching identity.
        score_batch_size (int | None): Requested fixed scorer batch size.
        batch_survey_sha256 (str | None): Digest of its batch-size survey.
        policy_overlay (str | None): Optional authenticated head-overlay path.
        policy_overlay_sha256 (str | None): Expected complete overlay digest.
        run_contract_sha256 (str | None): Expected producing-run digest.
        policy_overlay_source (str): Explicit M2.4 or M7.2.3 producer.
        gate_mode (str): Fine-token selection mode.
        gate_threshold (float): Finite raw-logit threshold. Top-k requires zero.
        keep_window (int): Top-k temporal window. An authenticated overlay
            requires zero so selection spans the whole video.
        frame_pool (str): Adjacent-frame logit pooling identity.
        coarse_in_budget (bool): Whether coarse tokens replace fine selections.
        scorer_compile (bool): Whether scorer graph compilation was requested.

    Returns:
        _M41RuntimeConfig: Parsed configuration, validated when ``m41`` is active.

    Raises:
        ValueError: If the batch size, contract, or survey digest is invalid.
    """
    try:
        parsed_batch_size: int | None = (
            None if score_batch_size is None else int(score_batch_size)
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"m41_score_batch_size must be a positive integer, got {score_batch_size!r}"
        ) from error

    if pruner_kind == "m41":
        from eval.models.multires.backends.m41.backend import M41_BATCHING_CONTRACT

        if batching_contract != M41_BATCHING_CONTRACT:
            raise ValueError(
                "unsupported M4.1 deployment batching contract: "
                f"{batching_contract!r}; expected {M41_BATCHING_CONTRACT!r}"
            )
        if parsed_batch_size is None or parsed_batch_size <= 0:
            raise ValueError(
                "m41_score_batch_size must be positive for pruner=m41, got "
                f"{score_batch_size!r}"
            )
        if (
            not isinstance(batch_survey_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", batch_survey_sha256) is None
        ):
            raise ValueError(
                "m41_batch_survey_sha256 must be exactly 64 lowercase "
                "hexadecimal characters for pruner=m41"
            )
        if gate_mode not in {"topk", "threshold"}:
            raise ValueError("M4.1 gate_mode must be topk or threshold")
        if not math.isfinite(float(gate_threshold)):
            raise ValueError("M4.1 gate_threshold must be finite")
        if gate_mode == "topk" and float(gate_threshold) != 0.0:
            raise ValueError("M4.1 top-k requires gate_threshold=0")
        overlay_values: tuple[str | None, ...] = (
            policy_overlay,
            policy_overlay_sha256,
            run_contract_sha256,
        )
        if any(value is not None for value in overlay_values) and not all(
            value is not None for value in overlay_values
        ):
            raise ValueError(
                "M4.1 overlay deployment requires m41_policy_overlay, "
                "m41_policy_overlay_sha256, and m41_run_contract_sha256 together"
            )
        if policy_overlay is not None:
            assert policy_overlay_sha256 is not None
            assert run_contract_sha256 is not None
            for field, digest in (
                ("m41_policy_overlay_sha256", policy_overlay_sha256),
                ("m41_run_contract_sha256", run_contract_sha256),
            ):
                if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                    raise ValueError(
                        f"{field} must be exactly 64 lowercase hexadecimal characters"
                    )
            if gate_mode == "topk" and int(keep_window) != 0:
                raise ValueError(
                    "an authenticated M4.1 overlay using top-k requires "
                    "keep_window=0 for one stable whole-video selection"
                )
            if frame_pool != "mean":
                raise ValueError("M4.1 overlay deployment requires frame_pool=mean")
            if policy_overlay_source not in {"m2.4", "m7.2.3"}:
                raise ValueError("m41_policy_overlay_source must be 'm2.4' or 'm7.2.3'")
        elif policy_overlay_source != "m2.4":
            raise ValueError(
                "m41_policy_overlay_source is meaningful only with an overlay"
            )
        if coarse_in_budget:
            raise ValueError(
                "M4.1 coarse tokens must ride on top of the trained fine policy"
            )
        if scorer_compile:
            raise ValueError("M4.1 benchmark deployment is pinned to eager execution")
    return _M41RuntimeConfig(
        export=export,
        contract_sha256=contract_sha256,
        geometry_contract=geometry_contract,
        batching_contract=batching_contract,
        score_batch_size=parsed_batch_size,
        batch_survey_sha256=batch_survey_sha256,
        policy_overlay=policy_overlay,
        policy_overlay_sha256=policy_overlay_sha256,
        run_contract_sha256=run_contract_sha256,
        policy_overlay_source=policy_overlay_source,
    )


# =====================================================================
# Wrapper
# =====================================================================


class Qwen35MultiRes(EvalModel):
    """Qwen3.5-VL ingesting a pluggable multi-resolution pruned stream."""

    def _init_model(
        self,
        pretrained: "str" = "Qwen/Qwen3.5-4B",
        pretrained_revision: Optional[str] = None,
        max_frames_num: "int" = 128,
        max_pixels: "int" = 200704,
        pruner: "str" = "qformer",
        keep_ratio: "float" = 0.2,
        keep_window: int = 0,
        gazing_ratio: "float" = 0.2,
        qformer_checkpoint: "Optional[str]" = None,
        m41_export: Optional[str] = None,
        m41_contract_sha256: Optional[str] = None,
        m41_geometry_contract: Optional[str] = None,
        m41_batching_contract: Optional[str] = None,
        m41_score_batch_size: Optional[int] = None,
        m41_batch_survey_sha256: Optional[str] = None,
        m41_policy_overlay: Optional[str] = None,
        m41_policy_overlay_sha256: Optional[str] = None,
        m41_run_contract_sha256: Optional[str] = None,
        m41_policy_overlay_source: str = "m2.4",
        m44_policy_root: str | None = None,
        m44_policy_manifest_sha256: str | None = None,
        m44_method: str | None = None,
        score_every_frame: "Optional[bool]" = None,
        frame_pool: "str" = DEFAULT_EVAL_FRAME_POOL,
        tile_fit: "str" = "overlap",
        coarse_m: "int" = 0,
        coarse_in_budget: "bool" = False,
        prompt_mode: "str" = "real",
        text_window_policy: str = "truncate",
        text_chunk_max_content_tokens: int = 252,
        record_keep_mask: "bool" = False,
        tile_debias: "str" = "none",
        score_mode: "str" = "qformer",
        blackout: "bool" = False,
        noise: "bool" = False,
        dim: "bool" = False,
        blackout_embed: "bool" = False,
        dim_embed: "bool" = False,
        dim_embed_black: "bool" = False,
        gate_mode: "str" = "none",
        gate_threshold: "float" = 0.0,
        leaky_alpha: "float" = 0.1,
        leaky_beta: "float" = 1.0,
        autogaze_model_id: "str" = "nvidia/AutoGaze",
        scout_path: str = "zy125885/Vista-LLM-BLIP2",
        scout_revision: str | None = "b82e5b270c96a3e77aa38bfd04a7dbf20892f693",
        scout_chunk: int = 64,
        scout_attn: str = "fa2",
        scout_use_fast: bool = True,
        system_prompt: "Optional[str]" = None,
        enable_thinking: "bool" = False,
        gpu_patchify: "bool" = True,
        resolution: "Optional[str]" = None,
        geometry_mode: "Optional[str]" = None,
        fps: "Optional[float]" = None,
        frame_floor: "Optional[int]" = None,
        frame_divisor: "Optional[int]" = None,
        source_cap: "Optional[str]" = None,
        dense_visual_token_cap: Optional[int] = None,
        decode_resize_mode: Optional[str] = None,
        cython: "bool" = True,
        cython_module: Optional[str] = None,
        cython_module_sha256: Optional[str] = None,
        measure_ttft: "bool" = False,
        # M3.3.1 runtime-only scorer knobs. Declared as REAL named params, not
        # left to **kwargs: an undeclared model_arg is silently swallowed here
        # while STILL naming the results directory, so the cell would look
        # configured and run the default.
        scorer_channels_last: "bool" = False,
        scorer_compile: "bool" = False,
        **kwargs: Any,
    ) -> "None":
        from transformers import (
            AutoProcessor,
            Qwen3_5ForConditionalGeneration,
            Qwen3VLProcessor,
        )

        assert self._batch_size == 1, "Multi-res wrapper supports batch_size=1 only."
        _reject_retired_m41_options(kwargs)
        self.system_prompt: "Optional[str]" = system_prompt
        self.enable_thinking: "bool" = _parse_bool(enable_thinking)
        self.max_frames_num: "int" = int(max_frames_num)
        self.max_pixels: "int" = int(max_pixels)
        self.pruner_kind: "str" = str(pruner)
        self.keep_ratio: "float" = float(keep_ratio)
        # M1.4.0 keep-budget granularity axis (qformer only): cubes per top-K
        # window. 0 (default) = whole-video frame-global top-K (unchanged); 16 =
        # per-16-cube (32-frame) windows. model_args pass strings, so coerce.
        self._keep_window: int = int(keep_window)
        self.gazing_ratio: "float" = float(gazing_ratio)
        self._scout_path: str = str(scout_path)
        self._scout_revision: str | None = (
            None if scout_revision is None else str(scout_revision)
        )
        self._scout_chunk: int = int(scout_chunk)
        self._scout_attn: str = str(scout_attn)
        self._scout_use_fast: bool = _parse_bool(scout_use_fast)
        # M4.2 clean-pruner deployment. The export is self-contained (weights,
        # tokenizer, processor, and an authenticated contract). The explicit
        # deployment-geometry and batching identities prevent results from the
        # retired geometry and chunk-size paths being reused. The surveyed batch
        # digest makes the fixed positive cap auditable from model_args.
        # Before M2.4, the direct M4.1 backend was always stable top-k and the
        # wrapper's generic ``none`` default was never forwarded. Preserve that
        # public default while making the trained overlay's threshold explicit.
        resolved_gate_mode: str = (
            "topk"
            if self.pruner_kind == "m41" and str(gate_mode) == "none"
            else str(gate_mode)
        )
        m41_config: _M41RuntimeConfig = _resolve_m41_runtime_config(
            pruner_kind=self.pruner_kind,
            export=m41_export,
            contract_sha256=m41_contract_sha256,
            geometry_contract=m41_geometry_contract,
            batching_contract=m41_batching_contract,
            score_batch_size=m41_score_batch_size,
            batch_survey_sha256=m41_batch_survey_sha256,
            policy_overlay=m41_policy_overlay,
            policy_overlay_sha256=m41_policy_overlay_sha256,
            run_contract_sha256=m41_run_contract_sha256,
            policy_overlay_source=str(m41_policy_overlay_source),
            gate_mode=resolved_gate_mode,
            gate_threshold=float(gate_threshold),
            keep_window=self._keep_window,
            frame_pool=str(frame_pool),
            coarse_in_budget=_parse_bool(coarse_in_budget),
            scorer_compile=_parse_bool(scorer_compile),
        )
        self._m41_export: Optional[str] = m41_config.export
        self._m41_contract_sha256: Optional[str] = m41_config.contract_sha256
        self._m41_geometry_contract: Optional[str] = m41_config.geometry_contract
        self._m41_batching_contract: Optional[str] = m41_config.batching_contract
        self._m41_score_batch_size: Optional[int] = m41_config.score_batch_size
        self._m41_batch_survey_sha256: Optional[str] = m41_config.batch_survey_sha256
        self._m41_policy_overlay: Optional[str] = m41_config.policy_overlay
        self._m41_policy_overlay_sha256: Optional[str] = (
            m41_config.policy_overlay_sha256
        )
        self._m41_run_contract_sha256: Optional[str] = m41_config.run_contract_sha256
        self._m41_policy_overlay_source: str = m41_config.policy_overlay_source
        # M1.4.0 axis 1 (qformer only): score both frames of each cube + max-pool
        # per merged-group -- the correct setting for the single-frame v8 head.
        # None (omitted) is forwarded as None so the qformer backend derives it from
        # the checkpoint's head version (v8 -> True; native 2-frame heads -> False,
        # which ignore it). model_args pass strings, so coerce a provided value via
        # _parse_bool. False = legacy leader-only scoring.
        self._score_every_frame: "Optional[bool]" = (
            None if score_every_frame is None else _parse_bool(score_every_frame)
        )
        # M1.4.6 (qformer kinds only): raw-logit reduction over the two frames of
        # each cube when score_every_frame is on -- "max", "mean", or the
        # equal-weight "max_mean" hybrid (the EVAL default; see
        # multires.backends.DEFAULT_EVAL_FRAME_POOL for why the training-side
        # default deliberately differs). Validated in the backend.
        self._frame_pool: "str" = str(frame_pool)
        # M1.4.6 (qformer kinds only): how the SCORER covers a frame whose side
        # is not a whole number of 256-px tiles -- "overlap" (default, shipped
        # behaviour) or "stretch" (exact tiling + area-resample back). Validated
        # in the scorer. Orthogonal to coarse_m: the coarse scale is resized by
        # the wrapper and never passes through the tiler.
        self._tile_fit: "str" = str(tile_fit)
        # M1.4.6 (pruner=qformer only): tile-proportional coarse scale. 0
        # (default) keeps the legacy fixed 4x4 / 128x128 coarse grid, so every
        # pre-M1.4.6 model_args string is byte-identical. An even m in [2, 16]
        # sizes the coarse grid as (m//2)*ceil(side/256) merged groups per axis.
        # model_args arrive as strings -> coerce.
        self._coarse_m: "int" = int(coarse_m)
        # M1.4.6 (pruner=qformer only): subtract the always-kept coarse tokens
        # from the keep_ratio budget instead of letting them ride free, so the
        # finest / m=2 / m=4 arms emit an identical total token count.
        self._coarse_in_budget: "bool" = _parse_bool(coarse_in_budget)
        # M1.4.0 qformer prompt-conditioning ablation (qformer only): the text
        # query the SigLIP2 scorer sees -- "real" (sample prompt, default),
        # "vista_question" (bare dataset question), "empty" (""), or
        # "generic" (a fixed task-agnostic prompt). See
        # multires/backends/qformer/backend.py QFORMER_PROMPT_MODES.
        self._prompt_mode: "str" = str(prompt_mode)
        # Runtime-only SigLIP text handling. The deployed truncation behavior
        # remains the default; chunking reuses the same v8 checkpoint weights.
        self._text_window_policy: str = str(text_window_policy)
        self._text_chunk_max_content_tokens: int = int(text_chunk_max_content_tokens)
        # Persist the finest-scale keep mask into each sample's timing row, in
        # the same two fields the prune wrapper family already writes. OFF by
        # default because it adds ~1-30 KB per sample to the timings JSONL,
        # which is dead weight across a full sweep; turn it on for the handful
        # of samples a visualization actually needs.
        self._record_keep_mask: "bool" = _parse_bool(record_keep_mask)
        # M3.3 tile-seam remedy, passed through to the qformer backend. "none"
        # (default) is byte-identical to every pre-M3.3 model_args string.
        self._tile_debias: "str" = str(tile_debias)
        # M3.3 control arm: "random" replaces the scorer's logits with seeded
        # random ones and changes nothing else. Default keeps every pre-M3.3
        # model_args string on byte-identical code.
        self._score_mode: "str" = str(score_mode)
        # M1.4.4 (qformer_finest only): BLACKOUT instead of prune -- zero the
        # non-selected patches' pixels + dense-encode + keep ALL tokens with no
        # attention mask (the leak-free info-removal probe). Default off -> the
        # normal prune path, so every existing backend/config is unaffected.
        self._blackout: "bool" = _parse_bool(blackout)
        # M1.4.4 noise arm (qformer_finest only): sibling of blackout -- fill the
        # non-selected patches' pixels with a fixed deterministic NOISE vector
        # instead of zeroing them, then dense-encode + keep ALL tokens (no
        # attention mask). Mutually exclusive with blackout (guarded in the
        # backend). Default off -> the normal prune path is unaffected.
        self._noise: "bool" = _parse_bool(noise)
        # M1.4.4 dim arm (qformer_finest only): sibling of blackout/noise -- MULTIPLY
        # the non-selected patches' pixels by 0.1 (soft occlusion, retains 10% of the
        # content) instead of overwriting them. Mutually exclusive with blackout/noise
        # (guarded in the backend). Default off.
        self._dim: "bool" = _parse_bool(dim)
        # M1.4.4 blackout-2 arm (qformer_finest only): sibling of blackout, but
        # occlude at the PATCH-EMBEDDING level -- run patch_embed on the full grid,
        # then ZERO the non-selected patches' output embeddings (v0). Differs from
        # pixel blackout by exactly the patch_embed conv bias b = patch_embed(0).
        # Mutually exclusive with blackout/noise/dim (guarded in the backend).
        # Default off -> the normal prune path is unaffected.
        self._blackout_embed: "bool" = _parse_bool(blackout_embed)
        # M1.4.4 dim-2 arm (qformer_finest only): sibling of blackout_embed, but
        # MULTIPLY the non-selected patches' patch_embed OUTPUT by _DIM_FACTOR (0.1)
        # instead of zeroing it (soft occlusion at the embedding level). Since
        # patch_embed is affine, this scales the conv bias too. Mutually exclusive
        # with the other occlusion arms (guarded in the backend). Default off.
        self._dim_embed: "bool" = _parse_bool(dim_embed)
        # M1.4.4 dim-3 arm (qformer_finest only): sibling of dim_embed, but BLEND
        # each dropped patch's patch_embed OUTPUT toward the TRUE-BLACK-patch
        # embedding (0.1*row + 0.9*patch_embed(true_black)) instead of toward the
        # zero vector. Mutually exclusive with the other occlusion arms. Default off.
        self._dim_embed_black: "bool" = _parse_bool(dim_embed_black)
        # M2.1.3 dense LEAKY soft-gate at inference (qformer_finest only): "leaky"
        # keeps ALL fine tokens and multiplies each by the LeakyGateEstimator gate
        # (above thr -> sigmoid(logit); below -> leaky_alpha*sigmoid(logit)), so
        # inference reproduces the training forward; "none" (default) is the
        # classic hard-prune path -- unchanged. See _pack + backends.py.
        self._gate_mode: "str" = resolved_gate_mode
        # Deploy-time gate threshold in LOGIT space; 0.0 == the trained operating
        # point (sigmoid > 0.5), so omitting it is byte-identical to before.
        # Authenticated overlays may sweep this finite threshold, or use stable
        # whole-video top-k while leaving the otherwise ignored threshold at zero.
        # float() is load-bearing: lmms-eval's arg parser yields an int for
        # ``gate_threshold=0`` and the backend compares it against a tensor.
        # Validated in the backend, which rejects a nonzero value under a
        # non-threshold gate rather than silently ignoring it.
        self._gate_threshold: "float" = float(gate_threshold)
        self._leaky_alpha: "float" = float(leaky_alpha)
        # Kept-gate interpolation: beta=1 preserves raw scores, beta=0 raises kept
        # tokens to full magnitude.
        self._leaky_beta: "float" = float(leaky_beta)
        # Inclusive TTFT: time a 1-token generate, then reuse its prompt cache
        # and raw logits for one answer. Discard the probe token; native HF
        # decoding selects it again under the answer's generation settings.
        # OFF by default; the normal path times prefill/decode with hooks.
        self._measure_ttft: "bool" = _parse_bool(measure_ttft)
        # M3.3.1 runtime-only scorer knobs (no weight change). channels_last
        # flips the SigLIP2 patch_embed Conv2d to NHWC; scorer_compile wraps
        # encode_image in torch.compile(dynamic=True). NEITHER is guaranteed
        # output-preserving -- both perturb bf16 reduction order upstream of a
        # hard top-k, so they are gated on keep-set/answer parity, not assumed.
        self._scorer_channels_last: "bool" = _parse_bool(scorer_channels_last)
        self._scorer_compile: "bool" = _parse_bool(scorer_compile)
        # Packing-helper implementation: pure-Python reference (multires/geom.py)
        # vs compiled Cython twin (multires/c/geom). Explicit choice -- NO silent
        # fallback, since a slow path would corrupt the throughput numbers.
        # A caller may pin a precompiled external module by absolute path and
        # SHA-256.  That is the immutable-snapshot-safe production path: queued
        # jobs never need to write a build lock or binary into their source tree.
        # Without an external module, cython=True retains the interactive
        # build-in-place behavior.  A build/load failure is always fatal.
        self._use_cython: "bool" = _parse_bool(cython)
        cython_module_path: Optional[Path] = (
            Path(cython_module) if cython_module is not None else None
        )
        self._geom: GeomModule = load_geom(
            self._use_cython,
            module_path=cython_module_path,
            expected_sha256=cython_module_sha256,
        )
        eval_logger.info(
            f"[geom] using {'cython' if self._use_cython else 'python'} packing helpers"
        )
        # GPU-patchify (M1.4.0 Step 2): move the per-scale resize + processor
        # patchify onto the GPU (see multires/patchify). ON by default -- AP-neutral
        # on full VideoMME (autogaze -0.11 pts, qformer neutral) for ~5x/~31x
        # encode speedup. Disable via model_args gpu_patchify=False or
        # STOVE_GPU_PATCHIFY=0. Changes encode numerics slightly (GPU bilinear
        # != PIL bilinear) -> tolerance, not char-identical (see
        # tests/eval/models/multires/test_patchify_equivalence.py).
        self.gpu_patchify: "bool" = _parse_bool(gpu_patchify)
        _ovr_gp: "Optional[str]" = os.environ.get("STOVE_GPU_PATCHIFY")
        if _ovr_gp is not None:
            self.gpu_patchify = _parse_bool(_ovr_gp)

        _ovr_px: "Optional[str]" = os.environ.get("STOVE_OVERRIDE_MAX_PIXELS")
        if _ovr_px:
            self.max_pixels = int(_ovr_px)
        _ovr_nf: "Optional[str]" = os.environ.get("STOVE_OVERRIDE_MAX_FRAMES")
        if _ovr_nf:
            self.max_frames_num = int(_ovr_nf)

        # Fixed decode resolution (M1.4.0 Step 3). When set ("WxH", matching the
        # sweep's RES_LABEL e.g. "1280x768"), _decode decord-resizes EVERY video
        # to exactly this (H, W) -- a controlled input variable for a fair
        # runtime comparison -- and max_pixels is overridden to H*W. When unset,
        # _decode falls back to smart_resize(source, max_pixels). Either way the
        # frames are resolution-bounded, so the encode stages them to GPU once
        # (uint8) and reuses across scales. Orthogonal to gpu_patchify (the CPU
        # path just resizes the same bounded PIL frames). Both dims must be
        # multiples of 32 (Qwen patchify grid).
        # Decode sizing, shared with qwen35_4b and the prune wrapper. Note
        # geometry_mode MUST be a named parameter on _init_model: this
        # signature ends in **kwargs and never inspects it, so an unsupported
        # key is swallowed silently -- which is how this wrapper ignored
        # geometry_mode entirely until 2026-08-08 while still emitting a
        # correct-looking regime tag.
        _geo = resolve_decode_geometry(
            resolution,
            geometry_mode,
            where="qwen35_multires",
            source_cap=source_cap,
        )
        self._resolution: "Optional[tuple[int, int]]" = _geo.resolution_hw
        self._geometry_mode: "Optional[str]" = _geo.geometry_mode
        self._geometry_fn: "Optional[Callable[[int, int], tuple[int, int]]]" = (
            _geo.geometry_fn
        )
        if _geo.max_pixels is not None:
            self.max_pixels = _geo.max_pixels
        self._dense_visual_token_cap: int | None = (
            None if dense_visual_token_cap is None else int(dense_visual_token_cap)
        )
        self._dense_source_cap_hw: tuple[int, int] | None = None
        if self._dense_visual_token_cap is not None:
            if (
                isinstance(dense_visual_token_cap, bool)
                or self._dense_visual_token_cap <= 0
            ):
                raise ValueError("dense_visual_token_cap must be a positive integer")
            if _geo.geometry_mode != "nearest32" or source_cap is None:
                raise ValueError(
                    "dense_visual_token_cap requires geometry_mode=nearest32 "
                    "and an explicit source_cap"
                )
            if self._coarse_m <= 0:
                raise ValueError(
                    "dense_visual_token_cap requires an explicit positive coarse_m"
                )
            if fps is None:
                raise ValueError(
                    "dense_visual_token_cap requires a duration-derived fps policy"
                )
            self._dense_source_cap_hw = parse_resolution_arg(str(source_cap))

        # M2.4/M4.1 explicitly uses native decode -> Pillow BICUBIC, matching
        # the training dataset's one canonical resize. ``None`` keeps every
        # historical multires/M18 job on decord's decode-time resize path.
        self._decode_resize_mode: Optional[str] = resolve_decode_resize_mode(
            decode_resize_mode,
            where="qwen35_multires",
        )
        if (
            self.pruner_kind == "m41"
            and self._decode_resize_mode != NATIVE_PIL_BICUBIC_RESIZE
        ):
            raise ValueError(
                "pruner=m41 requires "
                f"decode_resize_mode={NATIVE_PIL_BICUBIC_RESIZE}; its policy "
                "was trained on native Decord RGB followed by Pillow BICUBIC"
            )

        # Frame policy (M2.4 v6), shared with the other two Qwen wrappers.
        # `fps` and `frame_floor` MUST be named parameters here for the SAME
        # reason `geometry_mode` must: this signature ends in **kwargs and never
        # inspects it, so an unsupported key is swallowed silently while the
        # emitted model_args string (and hence the result directory name) still
        # advertises the policy. Default `fps=None` reproduces the historical
        # `min(total, max_frames_num)` selection bit-for-bit.
        self._frame_policy: "FramePolicy" = resolve_frame_policy(
            fps,
            frame_floor,
            cap=self.max_frames_num,
            where="qwen35_multires",
            frame_divisor=frame_divisor,
        )

        # Keep the model and processor on one authenticated Hugging Face
        # revision.  Omit the keyword entirely when no revision is requested
        # so existing model_args retain transformers' current default behavior.
        # ``Any`` is deliberate here: these are shared dynamic kwargs for two
        # distinct transformers ``from_pretrained`` signatures.
        pretrained_source_kwargs: dict[str, Any] = {}
        if pretrained_revision is not None:
            pretrained_source_kwargs["revision"] = str(pretrained_revision)

        eval_logger.info(
            f"Loading Qwen3.5 model: {pretrained}"
            + (
                f" (revision {pretrained_source_kwargs['revision']})"
                if pretrained_source_kwargs
                else ""
            )
        )
        t0: "float" = time.time()
        # flash_attention_2 for both the LLM and the vision tower. The
        # multires encode path (encode_kept_patches / encode_all_patches)
        # runs the ViT blocks in cu_seqlens-packed form -- exactly the case
        # FA2 is built for -- and the LLM prefill over the packed multi-res
        # tokens benefits on the high-frame/high-res cells.
        self._model: Qwen3_5ForConditionalGeneration = (
            Qwen3_5ForConditionalGeneration.from_pretrained(
                pretrained,
                torch_dtype=torch.bfloat16,
                device_map=str(self._device),
                attn_implementation="flash_attention_2",
                **pretrained_source_kwargs,
            )
        )
        self._model.eval()
        eval_logger.info(f"Model loaded in {time.time() - t0:.1f}s")

        # Fail fast if the fastest execution kernels (cuDNN / FA2 / fla /
        # causal-conv1d) aren't active -- a silent slow fallback (esp. the
        # linear-attn torch path) would degrade the runtime benchmark. Opt out
        # via STOVE_ALLOW_SLOW_IMPL (see eval/perf_preflight.py).
        from eval.perf_preflight import assert_fast_impls

        assert_fast_impls(self._model, label="qwen35_multires")

        # AutoProcessor dispatches qwen3_5 -> Qwen3VLProcessor (there is no
        # ``Qwen3_5Processor``), and from_pretrained is unannotated.
        self._processor: Qwen3VLProcessor = AutoProcessor.from_pretrained(
            pretrained,
            **pretrained_source_kwargs,
        )
        if hasattr(self._processor, "video_processor"):
            self._processor.video_processor.do_sample_frames = False
        # Per-channel normalize stats for the M1.4.4 noise arm's in-gamut clamp
        # (noise_pixels): the video processor rescales pixels to [0,1] then
        # normalizes with these, so the noise fill is clamped to the valid pixel
        # range derived from them. Prefer the video processor (it produced
        # pixel_values_videos); fall back to the image processor, then to the
        # OpenAI-CLIP defaults Qwen3.5-VL normalizes with.
        proc_for_stats: "Any" = getattr(
            self._processor, "video_processor", None
        ) or getattr(self._processor, "image_processor", None)
        clip_mean: "list[float]" = [0.48145466, 0.4578275, 0.40821073]
        clip_std: "list[float]" = [0.26862954, 0.26130258, 0.27577711]
        self._img_mean: "list[float]" = [
            float(x) for x in getattr(proc_for_stats, "image_mean", None) or clip_mean
        ]
        self._img_std: "list[float]" = [
            float(x) for x in getattr(proc_for_stats, "image_std", None) or clip_std
        ]
        self._video_token_id: "int" = self._model.config.video_token_id
        # LLM hidden dim (== merged-token dim == embedding dim). The
        # composite Qwen3_5Config has no top-level ``hidden_size``, hence
        # reading it off the embedding matrix -- whose type is only ``Module``,
        # so narrow before indexing ``.weight``.
        input_embed: torch.nn.Module = self._model.model.get_input_embeddings()
        assert isinstance(input_embed, torch.nn.Embedding), (
            "expected an nn.Embedding input embedding to read the LLM hidden "
            f"dim from, got {type(input_embed).__name__}"
        )
        self._llm_hidden: "int" = int(input_embed.weight.shape[1])

        # Pluggable pruner backend (qformer / autogaze). It holds a
        # reference back to this wrapper for the shared Qwen encode path.
        self._backend: "MultiResBackend" = make_backend(
            self.pruner_kind,
            self,
            keep_ratio=self.keep_ratio,
            keep_window=self._keep_window,
            gazing_ratio=self.gazing_ratio,
            qformer_checkpoint=qformer_checkpoint,
            m41_export=self._m41_export,
            m41_contract_sha256=self._m41_contract_sha256,
            m41_geometry_contract=self._m41_geometry_contract,
            m41_batching_contract=self._m41_batching_contract,
            m41_score_batch_size=self._m41_score_batch_size,
            m41_policy_overlay=self._m41_policy_overlay,
            m41_policy_overlay_sha256=self._m41_policy_overlay_sha256,
            m41_run_contract_sha256=self._m41_run_contract_sha256,
            m41_policy_overlay_source=self._m41_policy_overlay_source,
            m44_policy_root=m44_policy_root,
            m44_policy_manifest_sha256=m44_policy_manifest_sha256,
            m44_method=m44_method,
            score_every_frame=self._score_every_frame,
            frame_pool=self._frame_pool,
            tile_fit=self._tile_fit,
            tile_debias=self._tile_debias,
            score_mode=self._score_mode,
            coarse_m=self._coarse_m,
            coarse_in_budget=self._coarse_in_budget,
            prompt_mode=self._prompt_mode,
            text_window_policy=self._text_window_policy,
            text_chunk_max_content_tokens=self._text_chunk_max_content_tokens,
            blackout=self._blackout,
            noise=self._noise,
            dim=self._dim,
            blackout_embed=self._blackout_embed,
            dim_embed=self._dim_embed,
            dim_embed_black=self._dim_embed_black,
            gate_mode=self._gate_mode,
            gate_threshold=self._gate_threshold,
            leaky_alpha=self._leaky_alpha,
            leaky_beta=self._leaky_beta,
            autogaze_model_id=autogaze_model_id,
            scout_path=self._scout_path,
            scout_revision=self._scout_revision,
            scout_chunk=self._scout_chunk,
            scout_attn=self._scout_attn,
            scout_use_fast=self._scout_use_fast,
            scorer_channels_last=self._scorer_channels_last,
            scorer_compile=self._scorer_compile,
        )
        # Lazily sized once we know the scale count (after first encode).
        self._scale_embed: "Optional[ScaleEmbedding]" = None

        # Optional per-sample timing persistence (mirrors the prune wrapper).
        self.timings_log_path: "Optional[str]" = os.environ.get("STOVE_TIMINGS_LOG")
        if self.timings_log_path:
            Path(self.timings_log_path).parent.mkdir(parents=True, exist_ok=True)

    @property
    def max_length(self) -> "int":
        return getattr(self._model.config, "max_position_embeddings", 32768)

    def _record_metric(self, key: str, value: float) -> None:
        """Record one non-timing scalar into this sample's timing row.

        The prune wrapper reaches its equivalent through ``_TimerProxy.record``
        (``qwen35_prune/_wrapper_base.py``), but that proxy exists only there --
        ``EvalModel.timer`` is a bare context manager with no ``.record``, and
        this wrapper hands ``self.timer`` straight to the backends. So the
        write goes to ``_current_timing`` directly, exactly as
        ``merger_out_tokens_count`` already does. ``_base.generate_until``
        copies that dict verbatim into the per-doc row (and salvages it even
        when inference then fails), so anything written here reaches
        ``$STOVE_TIMINGS_LOG``.

        Args:
            key (str): Metric name as it will appear in the timings row.
            value (float): The value; assigned, not accumulated (one write per
                doc, and the dict is reset per doc).

        Returns:
            None.
        """
        self._current_timing[key] = value

    def _persist_keep_mask(self, bundle: "ScaleBundle") -> "None":
        """Record the finest-scale keep mask into this sample's timing row.

        Writes ``group_alive_shape`` / ``group_alive_packed_hex`` -- the same
        two fields ``qwen35_prune/_wrapper_base.py`` writes and
        ``stove.keep_mask.unpack_keep_mask`` reads -- so one decoder serves both
        wrapper families.

        Only the FINEST scale is recorded, because it is the only scored and
        gated one. The coarse tier is whole-frame, never scored and never gated
        (``coarse_scale_spec``), so it carries no decision to visualize; its
        grid is recorded separately as ``coarse_grid_shape`` precisely so a
        reader cannot mistake a pruned finest patch for a region the model never
        saw -- the coarse tier still covers it at low resolution.

        Args:
            bundle (ScaleBundle): The encoded per-scale bundle; ``alive_list``
                runs coarse to fine, so the finest scale is the last entry.

        Returns:
            None.
        """
        finest: "np.ndarray" = np.asarray(bundle.alive_list[-1])  # (L, Rk, Ck) bool
        shape, packed_hex = pack_keep_mask(finest)
        self._current_timing["group_alive_shape"] = shape
        self._current_timing["group_alive_packed_hex"] = packed_hex
        if len(bundle.alive_list) > 1:
            coarse: "np.ndarray" = np.asarray(bundle.alive_list[0])  # (L, R0, C0)
            self._current_timing["coarse_grid_shape"] = [int(d) for d in coarse.shape]

    def _on_timing_recorded(self, doc_id: "Any", timing: "dict[str, Any]") -> "None":
        if not self.timings_log_path:
            return
        try:
            with open(self.timings_log_path, self.timings_log_mode()) as f:
                f.write(json.dumps(timing, default=str) + "\n")
        except Exception as e:
            eval_logger.warning(f"Failed to persist timing: {e}")

    def _finalize_timing(self) -> None:
        """Derive packing overhead after the shared timing hooks are flushed.

        Returns:
            None.
        """
        # pack_overhead_ms = whole _pack minus the raw gaze round-trip
        # (prune_total_ms) -- i.e. tiling + per-scale encode + plan + gather
        # + splice. keep_total leaves pack_total_ms reportable; allow_negative
        # surfaces any measurement-scope mistake instead of hiding it.
        self._derive_residual(
            "pack_overhead_ms",
            "pack_total_ms",
            ("prune_total_ms",),
            keep_total=True,
            allow_negative=True,
        )

    # ------------------------------------------------------------------

    def _decode_target(self, src_h: "int", src_w: "int") -> "tuple[int, int]":
        """(H, W) to decode each video to.

        Precedence matches the prune wrapper: a per-video ``geometry_mode``
        first, then a fixed ``resolution``, else ``smart_resize(source,
        max_pixels)`` so the base build stays a no-op.
        """
        if self._geometry_fn is not None:
            return self._geometry_fn(src_h, src_w)
        if self._resolution is not None:
            return self._resolution
        return _smart_resize_hw(src_h, src_w, self.max_pixels)

    def _dense_decode_target(self, video_path: str) -> tuple[int, int]:
        """Fit spatial geometry from the duration-planned frame count.

        Args:
            video_path (str): Video file or frame directory to probe.

        Returns:
            tuple[int, int]: Budget-fitting ``(height, width)``.

        Raises:
            ValueError: If the source is empty or cannot form an even frame set.
        """
        source_height: int
        source_width: int
        total_frames: int
        source_fps: float
        if os.path.isdir(video_path):
            names: list[str] = sorted(
                name
                for name in os.listdir(video_path)
                if name.lower().endswith((".jpg", ".jpeg", ".png"))
            )
            if not names:
                raise ValueError(f"frame directory has no images: {video_path}")
            with _PILImage.open(os.path.join(video_path, names[0])) as image:
                source_height, source_width = int(image.height), int(image.width)
            total_frames = len(names)
            source_fps = FRAME_DIR_ASSUMED_FPS
        else:
            reader: Any = open_video_reader(video_path)
            total_frames = len(reader)
            if total_frames <= 0:
                raise ValueError(f"video has no frames: {video_path}")
            first_frame: Any = reader[0]
            source_height = int(first_frame.shape[0])
            source_width = int(first_frame.shape[1])
            source_fps = float(reader.get_avg_fps()) or 24.0
        planned_fps: float | None = self._frame_policy.fps
        if planned_fps is None:
            raise RuntimeError("dense visual-token geometry requires fps")
        frame_count: int = planned_frame_count(
            total_frames,
            source_fps,
            fps=planned_fps,
            cap=self.max_frames_num,
            floor=self._frame_policy.frame_floor,
            divisor=self._frame_policy.divisor,
        )
        if self._dense_visual_token_cap is None or self._dense_source_cap_hw is None:
            raise RuntimeError("dense visual-token geometry is not configured")
        cap_height: int
        cap_width: int
        cap_height, cap_width = self._dense_source_cap_hw
        fitted: DenseVisualGeometry = fit_dense_visual_token_cap(
            frame_count,
            source_height,
            source_width,
            coarse_m=self._coarse_m,
            max_visual_tokens=self._dense_visual_token_cap,
            max_height=cap_height,
            max_width=cap_width,
        )
        return fitted.height, fitted.width

    def _decode(self, video_path: "str") -> "tuple[list[_PILImage.Image], Any]":
        """Decode to ``self._decode_target(...)`` via the shared decode
        mechanics in ``_video_decode`` (also used by ``Qwen35_4B`` when its
        own ``resolution`` arg is set, so both wrappers stretch to the SAME
        target pixel size -- see that module's docstring).

        WHICH frames are decoded comes from ``self._frame_policy``: ``fps=None``
        (default) keeps ``min(total, max_frames_num)`` uniformly spaced, and an
        ``fps=`` model arg switches to the duration-derived policy that m242
        training uses."""
        target_hw: "tuple[int, int]"
        if self._dense_visual_token_cap is not None:
            target_hw = self._dense_decode_target(video_path)
        elif os.path.isdir(video_path):
            if self._resolution is not None:
                target_hw = self._resolution
            else:
                # Cheap probe: peek at the first frame file's native size.
                first: "str" = sorted(
                    f
                    for f in os.listdir(video_path)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                )[0]
                with _PILImage.open(os.path.join(video_path, first)) as probe_img:
                    target_hw = self._decode_target(probe_img.height, probe_img.width)
        else:
            if self._resolution is not None:
                target_hw = self._resolution
            else:
                # Use the shared constructor for the native-size probe too.  A
                # direct VideoReader import here used to bypass both the webm
                # single-thread workaround and the bounded damaged-EOF budget.
                probe: Any = open_video_reader(video_path)
                target_hw = self._decode_target(
                    int(probe[0].shape[0]), int(probe[0].shape[1])
                )
                del probe
        return decode_video_at_resolution(
            video_path,
            self.max_frames_num,
            target_hw,
            fps=self._frame_policy.fps,
            frame_floor=self._frame_policy.frame_floor,
            frame_divisor=self._frame_policy.divisor,
            decode_resize_mode=self._decode_resize_mode,
        )

    def _build_inputs(
        self,
        pil_frames: list[_PILImage.Image],
        prompt: str,
        video_metadata: Any = None,
        longest_edge: int | None = None,
    ) -> "Qwen35VideoInputs":
        """apply_chat_template; ``longest_edge`` overrides the video
        processor's pixel cap for this call (restored after). The result is
        moved to the model device before returning."""
        vp: "Any" = getattr(self._processor, "video_processor", None)
        saved: "Any" = None
        if vp is not None and longest_edge is not None:
            saved = vp.size.get("longest_edge")
            vp.size["longest_edge"] = int(longest_edge)
        try:
            user_content: "list[dict[str, Any]]" = [
                {"type": "video", "video": pil_frames},
                {"type": "text", "text": prompt},
            ]
            messages: "list[dict[str, Any]]" = []
            if self.system_prompt is not None:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": user_content})
            processor_kwargs: "dict[str, Any]" = {"do_sample_frames": False}
            if video_metadata is not None:
                processor_kwargs["video_metadata"] = video_metadata
            # apply_chat_template -> BatchFeature (dict subclass); HF's ``str``
            # return annotation only holds for ``tokenize=False``, so check it.
            # Move to the model device here so callers get an on-device
            # Qwen35VideoInputs and never .to() the whole bundle themselves.
            built: object = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=self.enable_thinking,
                processor_kwargs=processor_kwargs,
            )
            assert isinstance(built, BatchFeature), (
                "apply_chat_template(tokenize=True, return_dict=True) should "
                f"return a BatchFeature, got {type(built).__name__}"
            )
            moved = built.to(self._device)
            assert is_qwen35_video_inputs(moved), (
                "processor build is missing a tensor this adapter consumes; "
                f"got keys {sorted(built.keys())}"
            )
            return moved
        finally:
            if vp is not None and longest_edge is not None:
                vp.size["longest_edge"] = saved

    def _encode_specs(
        self,
        frames: "list[_PILImage.Image] | torch.Tensor",  # PIL list OR resident uint8 (T,3,H,W)
        base_inputs: "Qwen35VideoInputs",
        specs: "list[ScaleSpec]",
    ) -> "ScaleBundle":
        """Thin adapter over :func:`eval.models.multires.encode.encode_scales`.

        The per-scale resize -> build -> ViT -> merge body was hoisted into
        ``multires/encode.py`` (M2.4 v6 Phase 4) so the training path can call
        the SAME code instead of copying it -- and so that logic is importable
        (and CPU-testable) without this module's ``lmms_eval``/``sqlitedict``
        dependency chain. All this method still owns is wiring ``self.*`` into
        an :class:`EncodeContext`.

        Args:
            frames (list[PIL.Image.Image] | torch.Tensor): PIL frames (CPU path)
                or the resident ``(T, 3, H, W)`` uint8 GPU tensor ``_pack``
                staged once (``gpu_patchify``).
            base_inputs (Qwen35VideoInputs): the base processor build, whose
                pixels any ``resize_ops=None`` scale reuses verbatim.
            specs (list[ScaleSpec]): the backend's per-scale pruner decisions.

        Returns:
            ScaleBundle: the encoded per-scale bundle the packer consumes.
        """
        ctx: "EncodeContext" = EncodeContext(
            visual=self._model.model.visual,
            device=self._device,
            model_dtype=self._model.dtype,
            llm_hidden=self._llm_hidden,
            gpu_patchify=self.gpu_patchify,
            video_processor=self._processor.video_processor,
            img_mean=self._img_mean,
            img_std=self._img_std,
            timer=self.timer,
            build_inputs=self._build_inputs_for_encode,
        )
        return encode_scales(
            ctx,
            frames,
            base_inputs["pixel_values_videos"],
            base_inputs["video_grid_thw"],
            specs,
        )

    def _build_inputs_for_encode(
        self,
        resized: "list[_PILImage.Image]",
        longest_edge: "int",
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """CPU-patchify rebuild hook handed to :class:`EncodeContext`.

        ``encode_scales`` can't call ``_build_inputs`` itself (it must not
        import this module), so the CPU path (``gpu_patchify=False``) reaches
        back through this adapter. The prompt is the same placeholder ``"x"``
        the pre-hoist code used -- only the video pixels are consumed, so the
        text is irrelevant, and keeping it identical preserves the token
        budget ``longest_edge`` was computed against.

        Args:
            resized (list[PIL.Image.Image]): this scale's resized frames.
            longest_edge (int): per-call override of the video processor's
                pixel cap (restored by ``_build_inputs``).

        Returns:
            tuple[torch.Tensor, torch.Tensor]: ``(pixel_values_videos,
            video_grid_thw)`` -- ``(P_full, 1536)`` and ``(1, 3)``.
        """
        inp: Qwen35VideoInputs = self._build_inputs(
            resized, "x", longest_edge=longest_edge
        )
        return inp["pixel_values_videos"], inp["video_grid_thw"]

    def _pack(
        self,
        frames: "list[_PILImage.Image]",
        prompt: "str",
        base_inputs: "Qwen35VideoInputs",
    ) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]":
        """Run backend encode + shared packer -> (inputs_embeds, attn, pos_ids,
        input_ids, token_count)."""
        video_grid_thw: "torch.Tensor" = base_inputs["video_grid_thw"]  # (1, 3)
        grid_t: "int" = int(video_grid_thw[0, 0])
        grid_h: "int" = int(video_grid_thw[0, 1])
        grid_w: "int" = int(video_grid_thw[0, 2])
        gh, gw = grid_h // 2, grid_w // 2

        # 1. Backend: pruner decision only -> per-scale specs (no encoding).
        #    The backend still consumes the PIL frames (gaze tiling / scoring).
        raw_question_value: object = getattr(self, "_current_doc", {}).get("question")
        raw_question: str | None = (
            raw_question_value if isinstance(raw_question_value, str) else None
        )
        specs: "list[ScaleSpec]" = self._backend.plan_scales(
            frames,
            prompt,
            base_inputs,
            question=raw_question,
        )
        # 1b. Realized merged-group keep-ratio of the PRUNED (finest) tier --
        #     the benchmark Pareto x-axis, and the one number that lets this
        #     wrapper's cells be laid over the prune wrapper's.
        #
        #     Deliberately the SAME quantity and the same expression as
        #     ``qwen35_prune/methods/siglip2_tile.py``'s
        #     ``pruner_keep_ratio_groups`` (``merged_keep.float().mean()``): for
        #     the qformer backend ``specs[-1].keep`` IS the ``keep_grid`` that
        #     method records, so the two wrappers' keep axes agree by
        #     construction rather than by coincidence.
        #
        #     This remains in the wrapper because every score backend now shares
        #     the same metric definition over its returned finest ScaleSpec.
        #
        #     Emitted only when the finest scale carries a real keep mask:
        #     ``keep=None`` means an all-kept stream (the leaky gate arm, the
        #     ``none`` backend), where a keep-ratio of 1.0 would be a
        #     meaningless row on the Pareto axis.
        fine_keep: "Optional[np.ndarray | torch.Tensor]" = specs[-1].keep
        if fine_keep is not None:
            self._record_metric(
                "pruner_keep_ratio_groups",
                float(torch.as_tensor(fine_keep).float().mean().item()),
            )
        # 2. Stage the (resolution-bounded) frames to GPU ONCE as uint8 only
        #    when at least one scale must rebuild pixels at a different size.
        #    A native scale (resize_ops=None) reuses base_inputs' already-on-GPU
        #    pixel_values_videos, so uploading the raw RGB frames for an
        #    all-native plan is dead work.  M4.1 emits exactly that plan; before
        #    this guard it paid roughly 70--83 ms/sample for an unused tensor.
        #    Keep the empty timer span so timing rows retain a stable stage_ms
        #    field.  The CPU path (gpu_patchify=False) always keeps PIL frames.
        consumes_frames: bool = needs_frame_pixels(specs)
        with self.timer("stage_ms"):
            enc_frames: "list[_PILImage.Image] | torch.Tensor" = (
                frames_to_gpu(frames, self._device, dtype=torch.uint8)
                if self.gpu_patchify and consumes_frames
                else frames
            )
        # 3. Shared encode + merge per scale (frozen ViT) -> ScaleBundle.
        bundle: "ScaleBundle" = self._encode_specs(enc_frames, base_inputs, specs)

        if self._record_keep_mask:
            self._persist_keep_mask(bundle)

        if self._scale_embed is None:
            self._scale_embed = ScaleEmbedding(
                len(bundle.scale_grids),
                self._llm_hidden,
                self._device,
                self._model.dtype,
            )

        # 4. plan token order (coverage-center, coarse->fine) + gather the
        #    stream + rebuild the ids / MRoPE positions. Hoisted verbatim into
        #    multires/pack.py (M2.4 v6 Phase 4) so the training path calls the
        #    same code; what stays below is only the eval-specific gates, the
        #    (identity) scale embedding, and the splice.
        packed: "PackedScales" = plan_and_gather(
            self._geom,
            bundle,
            base_inputs["input_ids"][0],  # (S_base,)
            grid_t=grid_t,
            gh=gh,
            gw=gw,
            video_token_id=self._video_token_id,
            llm_hidden=self._llm_hidden,
            device=self._device,
            # Dataset-wide fine-only thresholds can legitimately keep nothing.
            # Preserve that mask: evaluate the remaining text, never force a patch.
            allow_empty_video=self.pruner_kind == "m49" and self._coarse_m == 0,
        )
        order: "np.ndarray" = packed.order  # (N, 2) int
        gathered: "torch.Tensor" = packed.gathered  # (N, llm_hidden)

        # 4b. Per-tier token accounting (M2.4 v6). ``merger_out_tokens_count``
        #     (recorded by _timed_inference) is the SUM over tiers, so on its
        #     own an m=2 cell cannot be placed on a matched-token axis against a
        #     finest-only one -- which is what the m=2 arm exists to measure.
        #     ``order[:, 0]`` is element-identical to ``MultiResPlan.scale_ids``
        #     (geom.plan_multires_tokens appends the same ``s`` to both), and it
        #     is already a numpy array on the host -- using it avoids the
        #     device->host sync that reading ``packed.scale_ids`` would cost on
        #     every sample.
        tier: MultiResTokenMetrics = scale_token_metrics(
            order[:, 0],
            bundle.scale_grids,
            grid_t=grid_t,
            gh=gh,
            gw=gw,
        )
        self._record_metric("mr_fine_tokens_count", tier.fine)
        self._record_metric("mr_coarse_tokens_count", tier.coarse)
        self._record_metric("mr_total_tokens_count", tier.total)
        self._record_metric("mr_keep_ratio_budget", tier.keep_ratio_budget)

        # Context clamp, if this sample went through a clamp check at all. The
        # counts above are POST-clamp -- i.e. what was actually packed -- so
        # without these a clamped sample is indistinguishable from a genuinely
        # cheaper one.
        #
        # Recorded on the fixed-k path TOO, since M3.3 v2: the clamp is no
        # longer threshold-only. A clamped fixed-k sample packs a keep BELOW its
        # rung label, so these three are what let the report plot the rung at
        # the keep it really packed -- or drop it -- instead of trusting `k`.
        # Absent only on the occlusion arms, which are exempt because they pack
        # the full dense grid and the mask picks what to occlude, not what to
        # keep (the backend sets the record to None there).
        _clamp = getattr(self._backend, "_last_context_clamp", None)
        if _clamp is not None:
            self._record_metric("mr_context_clamped", float(_clamp.clamped))
            self._record_metric("mr_kept_before_clamp", float(_clamp.kept_before))
            self._record_metric("mr_tokens_before_clamp", float(_clamp.tokens_before))

        # M2.1.3 dense gated arm (leaky / leaky2): multiply every merged token by
        # the real per-token gate carried in ``scores_list`` (leaky: kept x
        # sigmoid(logit); leaky2: kept x 1.0; both drop x alpha*sigmoid). Applied at
        # INFERENCE too -- unlike the STE gate, which is identity in the forward and
        # skipped when grad is off. Vectorized per scale over ``plan.order`` (gated
        # modes are finest-only -> one scale), so gate[i] == scores_list[s][row].
        if self._gate_mode in ("leaky", "leaky2"):
            leaky_gate: "torch.Tensor" = _leaky_gate_vector(  # (N,)
                order, bundle.scores_list, gathered.device, gathered.dtype
            )
            gathered = gathered * leaky_gate[:, None]
        # STE score gate (fine scale only). Identity in forward, so skip
        # entirely when grad is off (inference) -- the gate would be 1.0.
        elif torch.is_grad_enabled():
            ones: "torch.Tensor" = torch.ones(
                (), device=gathered.device, dtype=gathered.dtype
            )
            gate_vals: "list[torch.Tensor]" = []
            for s, row in order:
                sc: "Optional[torch.Tensor]" = bundle.scores_list[s]
                if sc is None:
                    gate_vals.append(ones)
                else:
                    g: "torch.Tensor" = sc[row]
                    gate_vals.append((1.0 + g - g.detach()).to(gathered.dtype))
            gate: "torch.Tensor" = torch.stack(gate_vals)  # (N,)
            gathered = gathered * gate[:, None]

        # Per-scale additive embedding. DELIBERATELY NOT hoisted into
        # multires/pack.py: ScaleEmbedding is zero-init, is never loaded from a
        # checkpoint and is never trained (nothing in training/ or exprs/ ever
        # touches ``_scale_embed``), so ``x + 0`` is an EXACT identity. The
        # training path skips it on purpose -- keeping it here documents that
        # the two paths differ by a provable no-op, not by an omission.
        assert self._scale_embed is not None  # set above; narrows Optional
        gathered = self._scale_embed(gathered, packed.scale_ids)  # (N, llm_hidden)

        new_ids_t: "torch.Tensor" = packed.input_ids  # (1, S')
        pos_ids: "torch.Tensor" = packed.position_ids  # (3, 1, S')

        # 5. embed + splice.
        attn: "torch.Tensor" = torch.ones_like(new_ids_t)  # (1, S')
        inputs_embeds: "torch.Tensor" = self._model.model.get_input_embeddings()(
            new_ids_t
        )  # (1, S', llm_hidden)
        inputs_embeds = inputs_embeds.to(gathered.dtype)
        video_slot: "torch.Tensor" = new_ids_t == self._video_token_id  # (1, S') bool
        full_mask: "torch.Tensor" = video_slot.unsqueeze(-1).expand_as(
            inputs_embeds
        )  # (1, S', llm_hidden) bool
        inputs_embeds = inputs_embeds.masked_scatter(
            full_mask, gathered.to(inputs_embeds.dtype)
        )
        return inputs_embeds, attn, pos_ids, new_ids_t, gathered.shape[0]

    @torch.inference_mode()
    def _timed_inference(
        self, video_path: str, prompt: str, gen_kwargs: dict[str, Any]
    ) -> str:
        """Generate one answer, optionally reusing the isolated TTFT prefill.

        The cached path requires batch size one, one beam, caching enabled,
        and HF 5.10's prompt-only hybrid cache. The probe token is discarded.

        Args:
            video_path (str): Video to decode and prune.
            prompt (str): Full benchmark prompt, including choices.
            gen_kwargs (dict[str, Any]): Native answer-generation settings.

        Returns:
            str: Single decoded answer.

        Raises:
            AssertionError: The probe cache includes generated tokens or its
                raw logits are unavailable.
        """
        with self.timer("decode_ms"):
            pil_frames, video_metadata = self._decode(video_path)
        with self.timer("preprocess_video_ms"):
            base_inputs: Qwen35VideoInputs = self._build_inputs(
                pil_frames,
                prompt,
                video_metadata,
                longest_edge=self.max_pixels * self.max_frames_num,
            )

        # inputs_embeds: (1, S', llm_hidden); attn: (1, S'); pos_ids: (3, 1, S')
        with self.timer("pack_total_ms"):
            (
                inputs_embeds,
                attn,
                pos_ids,
                _ids,
                n_tok,
            ) = self._pack(pil_frames, prompt, base_inputs)
        # Kept for continuity with every earlier sweep: this is the TOTAL over
        # tiers (== mr_total_tokens_count). The coarse/fine split and the
        # dense-relative keep are recorded separately in _pack.
        self._current_timing["merger_out_tokens_count"] = int(n_tok)

        max_new_tokens: int = gen_kwargs.get(
            "max_new_tokens", self.max_new_tokens_default
        )
        if self.enable_thinking:
            max_new_tokens = 1024
        do_sample: bool = gen_kwargs.get("do_sample", False)
        temperature: float = gen_kwargs.get("temperature", 0)
        if temperature == 0:
            do_sample = False

        # Keep the packed prompt and decoding settings identical across calls.
        gen_common: dict[str, Any] = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attn,
            "position_ids": pos_ids,
            "do_sample": do_sample,
            "num_beams": gen_kwargs.get("num_beams", 1),
            # Sampling-only (HF warns if temperature rides along with
            # do_sample=False).
            **({"temperature": temperature} if do_sample else {}),
        }

        generated: torch.Tensor  # (1, T_out)
        if self._measure_ttft:
            with self.timer("generate_ttft_ms"):
                # HF returns the prompt-only cache: the emitted token has not
                # been fed back into either KV or linear-attention state.
                # https://huggingface.co/docs/transformers/main_classes/text_generation
                # pyrefly: ignore[bad-argument-type]
                probe: GenerateDecoderOnlyOutput = (
                    self._model.generate(  # pyright: ignore[reportAttributeAccessIssue]
                        max_new_tokens=1,
                        return_dict_in_generate=True,
                        output_logits=True,
                        **gen_common,
                    )
                )
            assert probe.past_key_values is not None
            assert (
                probe.past_key_values.get_seq_length() == inputs_embeds.shape[1]
            ), "TTFT cache must contain the prompt only"
            assert probe.logits is not None and len(probe.logits) == 1
            raw_logits: torch.Tensor = probe.logits[0]  # (1, vocab_size)
            cached_output: CausalLMOutputWithPast = CausalLMOutputWithPast(
                # (1, 1, vocab_size); HF's dtype alias confuses pyright.
                logits=raw_logits[:, None, :],  # pyright: ignore[reportArgumentType]
                past_key_values=probe.past_key_values,
            )
            self._current_timing["prefill_ms"] = self._current_timing[
                "generate_ttft_ms"
            ]
            # Immediate EOS requires no decode forward.
            self._current_timing["answer_ms"] = 0.0
            if self.enable_timing:
                self.install_timed_hooks(self._model.model.language_model, "answer_ms")
            # HF has no public input for saved prefill logits. Override only
            # this hook; native generation handles EOS/positions/token budgets,
            # and patch restores the method even if generation fails.
            with patch.object(self._model, "_prefill", return_value=cached_output):
                with self.timer("generate_total_ms"):
                    # pyrefly: ignore[bad-argument-type]
                    generated = self._model.generate(  # pyright: ignore[reportAttributeAccessIssue]
                        past_key_values=probe.past_key_values,
                        max_new_tokens=max_new_tokens,
                        **gen_common,
                    )
        else:
            if self.enable_timing:
                self.install_prefill_answer_split_hooks(
                    self._model.model.language_model
                )
            with self.timer("generate_total_ms"):
                # pyrefly: ignore[bad-argument-type]
                generated = (
                    self._model.generate(  # pyright: ignore[reportAttributeAccessIssue]
                        max_new_tokens=max_new_tokens, **gen_common
                    )
                )

        # The shared generate_until finally flushes/removes all timing hooks.

        # The answer call returns IDs, unlike the structured TTFT probe.
        assert isinstance(
            generated, torch.Tensor
        ), f"expected generate() to return a tensor, got {type(generated).__name__}"
        generated_ids: torch.Tensor = generated  # (1, T_out)
        # Decode-step count = tokens - 1 (the first comes from the prefill), so
        # answer_ms / (n - 1) is ms-per-token. Without it answer_ms cannot be
        # compared across samples, since output length varies 3x on MVBench.
        self._record_metric("answer_tokens_count", float(generated_ids.shape[1]))
        # Stamp the runtime knobs into EVERY per-document row so a loader
        # branches on data rather than on a cell-name convention -- and so an
        # accidentally-blended results directory stays recoverable. No `_ms` /
        # `_count` suffix: _log_timing force-formats those.
        self._record_metric("scorer_channels_last", float(self._scorer_channels_last))
        self._record_metric("scorer_compile", float(self._scorer_compile))
        text_output: str = self._processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
        if self.enable_thinking:
            _, sep, remainder = text_output.partition("</think>")
            if sep:
                text_output = remainder.strip()
        return text_output

    def forward_train(
        self,
        pil_frames: "list[_PILImage.Image]",
        prompt: "str",
        *,
        labels: "Optional[torch.Tensor]" = None,  # (1, S') CE targets or None
        video_metadata: "Optional[Any]" = None,
    ) -> "Any":
        """Backprop-capable forward for SFT (design-for-training hook).

        Visual encode runs frozen (no_grad inside the backend); the qformer
        scoring, STE gate, LLM embedding, and scale embedding carry gradient.
        Returns the HF model output.
        """
        with torch.no_grad():
            base_inputs: "Qwen35VideoInputs" = self._build_inputs(
                pil_frames,
                prompt,
                video_metadata,
                longest_edge=self.max_pixels * self.max_frames_num,
            )
        inputs_embeds, attn, pos_ids, _ids, _n = self._pack(
            pil_frames, prompt, base_inputs
        )
        return self._model(
            inputs_embeds=inputs_embeds,
            attention_mask=attn,
            position_ids=pos_ids,
            labels=labels,
        )
