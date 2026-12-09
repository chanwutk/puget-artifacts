# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""SigLIP2-tile pruner: M1.8 v3+ trained pruner driving Qwen3.5-VL.

The M1.9 inference adapter. Loads a trained M1.8 SigLIP2-base-patch32-256
scorer checkpoint (qformer v3/v4/v5/v6 family), tiles each cube-leader
video frame into 256x256 windows, scores all tile groups jointly with
a text-aware QFormer head, and emits a frame-global top-K keep mask
that plugs into the Qwen3.5-VL prune wrapper exactly like the existing
``fastsam_meanpad`` / ``autogaze`` / ``trim_clip`` pruners.

Geometry (matches M1.8 v3+ training-time layout):
  - SigLIP2-base-patch32-256 native input: 256x256 RGB per tile.
  - SigLIP2-base-patch32-256 native output: 8x8 = 64 patch tokens
    (NO 2x2 spatial pool downstream -- this is the "v3+" choice in M1.8;
    SigLIP1 base-patch16-256 would emit 16x16 then pool to 8x8).
  - Qwen3.5-VL patch_size=16, spatial_merge_size=2 -> 1 merged-group
    = 32 px on a side.
  - 256 px / 32 px = 8 merged-groups per tile side. One SigLIP2 patch
    output -> one Qwen merged-group, by construction.

Pipeline per ``prune()``:
  1. Compute the smart-resized cube-leader frame dims from grid_thw
     (the same pixels Qwen will see post-processor).
  2. PIL-resize each cube-leader frame to those dims (bicubic).
  3. Right/bottom pad with zeros to the next multiple of 256.
  4. Tile into 256x256 windows; stack ALL leader x tile combinations
     into a single (B, 3, 256, 256) batch.
  5. M18Scorer.encode_image -> (B, 64, 768) per-tile group features.
  6. M18Scorer.encode_text -> (1, 64*C, 1152) text hidden state, where
     C=1 for legacy truncation and C is the real chunk count for either
     chunked policy (or (1, 768) pooled for base-cosine variants).
  7. M18Scorer.forward(group_feats, text_hidden_pre_proj) -> (B, 64)
     per-tile logits.
  8. Crop pad-tile outputs, reshape back to a (L, gh_groups, gw_groups)
     merged-group logits grid where L = grid_t (one leader per cube).
  9. Frame-global top-K: flatten ALL leader x group logits, keep the
     top K = ceil(keep_ratio * total_alive_groups). Information-dense
     regions can claim more budget than uniformly low-score regions.
 10. Broadcast merged-group keeps -> raw-patch keeps (2x repeat per
     spatial axis), then OR-share with the cube partner -> flat
     (grid_t * grid_h * grid_w,) bool mask.

Cube-partner (``f1``) automatically shares the leader's (``f0``)
decision, exactly mirroring the AutoGaze convention.

Why a separate method file rather than subclassing M1.5's QFormerPruner:
  - M1.5 hardcodes Qwen's vision tower (1024d) as the patch encoder
    and has no checkpoint-loading path -- it's forward-only with
    random Q-Former weights. M1.9 uses SigLIP2 (768d) end-to-end and
    loads trained M1.8 checkpoints.
  - Tiling at 256 px (M1.9) vs 448 px (M1.5/autogaze): different
    geometry, different cu_seqlens layout. Cleaner to start fresh.

References:
  - M1.8 design + checkpoint format: exprs/M1.8_pruner_train/DESIGN.md
  - M18Scorer API: exprs/M1.8_pruner_train/model.py:161 (class def),
    :334 (build_vision), :390 (build_text), :420 (encode_image),
    :460 (encode_text), :808 (load_trainable)
  - PrunerMerger contract: eval/models/qwen35_prune/methods/_base.py
  - Shared merge helper: eval/models/qwen35_prune/_group_keep.py
"""

from __future__ import annotations

from typing import Any, Callable, cast, Optional

import torch
import torch.utils.checkpoint  # per-chunk QFormer-scorer checkpointing (hi-res training)
from loguru import logger as eval_logger
from stove.m18_scorer import (
    C2_NUM_ITERS,
    CROSS_CUBE_VERSIONS,
    M18Scorer,
    M18ScorerConfig,
    SIGLIP_TEXT_CHUNK_DEFAULT_CONTENT,
    SiglipTextWindowPolicy,
    TEMPORAL_W_FUTURE,
    TEMPORAL_W_PAST,
)

# Single source of truth for the native-2-frame head set (v11..v17): heads that
# fuse both cube frames themselves and thus IGNORE ``score_every_frame``. Shared so
# the flag's default can be derived from the head version everywhere. See
# ``stove/pruner_heads.py``.
from stove.pruner_heads import NATIVE_2FRAME_HEADS

# ``frame_global_topk`` lives in the dependency-free ``stove.topk`` module so the
# M2.1 differentiable-top-K estimators can reuse it without importing this file's
# M18Scorer / transformers chain. Aliased to its original private name so existing
# importers (this module + the multi-res backend) stay unchanged.
from stove.topk import frame_global_topk as _frame_global_topk
from torch.nn.attention import sdpa_kernel, SDPBackend

from eval.models.multires.tile_geom import (
    batched_resize_and_tile,
    FramePool,
    GROUPS_PER_TILE,
    pair_cube_frames,
    pool_frame_pairs,
    QWEN_GROUP_PX,
    resample_score_plane,
    stitch_tile_logits,
    tile_fit_target,
    TILE_PX,
    TileFit,
)
from eval.models.qwen35_prune._group_keep import (
    group_aligned_merge,
    keep_per_patch_from_group_mask,
)

# Qwen-side geometry constants. The tile-side geometry (256px tiling, overlap
# placement, per-tile stitch, cube-pair raw-logit pool) lives in
# ``eval/models/multires/tile_geom.py`` (CPU-unit-tested without M18Scorer).
_QWEN_PATCH_PX = 16  # Qwen3.5-VL raw patch side
_QWEN_MERGE = 2  # Qwen3.5-VL spatial_merge_size


def _smart_resize_frame_dims(
    grid_h: int,
    grid_w: int,
    *,
    patch_px: int = _QWEN_PATCH_PX,
) -> tuple[int, int]:
    """Resolve the (H, W) Qwen's processor smart-resized the frame to.

    Qwen patch_size=16; ``grid_h * patch_size = H_resized``. We use
    this to PIL-resize the raw cube-leader frame to match Qwen's
    processor output, so the pruner's per-tile merged-group grid
    aligns with Qwen's ``grid_h x grid_w`` 1:1.
    """
    return (grid_h * patch_px, grid_w * patch_px)


def _merged_to_raw_patch_mask(
    merged_keep: torch.Tensor,
    grid_t: int,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """Flatten (L, gh, gw) merged-group keeps to the flat
    merge-group-contiguous per-patch keep mask.

    Mirrors AutoGaze's convention (see
    ``eval/models/qwen35_prune/methods/autogaze.py``): each merged-group
    decision expands to its ms*ms raw patches, but flattened
    merge-group-contiguous (via ``keep_per_patch_from_group_mask``), NOT a
    2D raster upsample -- Qwen patchify emits each merge group's patches
    as consecutive rows. Cube partner (f1) shares the leader's (f0)
    decision automatically because L == grid_t (one leader per cube).

    Returns:
        ``(grid_t * gh * gw * ms*ms,)`` bool, flat merge-group-contiguous
        (already 1-D; the caller's ``.reshape(-1)`` is a no-op).
    """
    L, gh, gw = merged_keep.shape
    assert L == grid_t, f"L={L} but grid_t={grid_t} (one leader per cube)"
    assert gh * _QWEN_MERGE == grid_h, (
        f"gh={gh} * {_QWEN_MERGE} != grid_h={grid_h}; pruner output"
        f" doesn't tile evenly into Qwen's merged-group grid."
    )
    assert gw * _QWEN_MERGE == grid_w, (
        f"gw={gw} * {_QWEN_MERGE} != grid_w={grid_w}; pruner output"
        f" doesn't tile evenly into Qwen's merged-group grid."
    )
    # Flatten merge-group-contiguous (NOT a 2D raster upsample): Qwen
    # patchify emits each merge group's patches as consecutive rows. See
    # keep_per_patch_from_group_mask / group_aligned_merge.
    return keep_per_patch_from_group_mask(merged_keep)


def _apply_gate(
    leader_logits: torch.Tensor,
    *,
    gate_mode: str,
    keep_ratio: float,
) -> torch.Tensor:
    """Turn per-merged-group leader logits into a boolean keep mask.

    Two deployment gates share this scorer:

    * ``"topk"`` -- frame-global top-K at ``keep_ratio`` (a fixed budget); the
      deployed baseline path (``stove.topk.frame_global_topk``).
    * ``"threshold"`` -- the M2.4-faithful adaptive gate: keep a merged group
      where its leader logit is positive. Element-identical to
      ``m242.policy.deterministic_mask`` (``logits > 0``) but kept inline so
      ``eval`` does not depend on the experiment package; its realized
      keep-ratio is data-dependent (the whole point of the learned budget).

    Args:
        leader_logits (torch.Tensor): ``(L, gh, gw)`` per-merged-group logits.
        gate_mode (str): ``"topk"`` or ``"threshold"``.
        keep_ratio (float): Kept fraction for ``"topk"``; ignored for
            ``"threshold"``.

    Returns:
        torch.Tensor: ``(L, gh, gw)`` boolean keep mask (``True`` keeps a group).

    Raises:
        ValueError: If ``gate_mode`` is not ``"topk"`` or ``"threshold"``.
    """
    if gate_mode == "threshold":
        return leader_logits > 0.0
    if gate_mode == "topk":
        return _frame_global_topk(leader_logits, keep_ratio)
    raise ValueError(
        f"unsupported gate_mode={gate_mode!r}; expected 'topk' or 'threshold'"
    )


def _patch_embed_weight(scorer: M18Scorer) -> "Optional[torch.Tensor]":
    """Locate the SigLIP2 patch_embed Conv2d weight -- the scorer's only 4D param.

    Split out so the ``channels_last`` conversion can be VERIFIED against the
    live tensor rather than assumed from the call having returned. Returns
    ``None`` (rather than raising) so the caller owns the error message and
    this stays usable from a test that merely wants to inspect the layout.

    Args:
        scorer (M18Scorer): A scorer whose ``build_vision()`` has already run.

    Returns:
        Optional[torch.Tensor]: The ``(out, in, kH, kW)`` conv weight, or
        ``None`` if the tower is unbuilt or its layout changed.
    """
    emb: "Any" = getattr(scorer, "vision_embeddings", None)
    conv: "Any" = getattr(emb, "patch_embedding", None) if emb is not None else None
    weight: "Any" = getattr(conv, "weight", None) if conv is not None else None
    if isinstance(weight, torch.Tensor) and weight.dim() == 4:
        return weight
    return None


class Siglip2TilePruner:
    """M1.8 v3+ trained pruner driving Qwen3.5-VL inference.

    See module docstring for the full pipeline. Constructor loads the
    M1.8 checkpoint once; ``prune()`` reuses the loaded scorer for
    every sample. ``merge()`` is the shared group-aligned merger
    (every alive 2x2 spatial group is fully kept because keep
    decisions land on merged-group boundaries, so mean-pad is a no-op).
    """

    name = "siglip2_tile"

    def __init__(
        self,
        *,
        device: torch.device,
        checkpoint_path: str,
        siglip_vision_id: str = "google/siglip2-base-patch32-256",
        siglip_text_id: str = "google/siglip-so400m-patch14-384",
        num_visual_layers: int = 8,
        num_qformer_layers: int = 8,
        num_learned_queries: int = 64,
        enable_patch_self_attn: bool = True,
        qformer_version: str = "v3",
        temporal_w_past: int = TEMPORAL_W_PAST,
        temporal_w_future: int = TEMPORAL_W_FUTURE,
        c2_num_iters: int = C2_NUM_ITERS,
        scorer_arch: str = "qformer",
        keep_ratio: float = 0.20,
        gate_mode: str = "topk",
        score_every_frame: bool = True,
        frame_pool: FramePool = "max",
        tile_fit: TileFit = "overlap",
        text_window_policy: SiglipTextWindowPolicy = "chunk64",
        # DEFAULT, not the hard limit. M2.4 v6 raised
        # SIGLIP_TEXT_CHUNK_MAX_CONTENT 252 -> 630 (10 chunks); defaulting to it
        # here would have silently re-scored every eval cell that does not pass
        # the arg -- including a mid-flight benchmark sweep -- at a prompt cap
        # its checkpoint never trained under. Deploy-time caps must be opted
        # into explicitly, so this stays pinned at the pre-v6 4-chunk value.
        text_chunk_max_content_tokens: int = SIGLIP_TEXT_CHUNK_DEFAULT_CONTENT,
        dtype: str = "bfloat16",
        attn_implementation: "Optional[str]" = "flash_attention_2",
        # M3.3.1 runtime-only knobs. Both default OFF so every pre-existing
        # cell reaches byte-identical code; neither changes a weight.
        channels_last: bool = False,
        compile_scorer: bool = False,
    ) -> None:
        """Instantiate the scorer and load M1.8 trainable weights.

        Args:
            device: where the scorer (and the per-frame tile batches)
                live. Typically the same CUDA device the Qwen wrapper
                is using; the pruner is small (~96M params with PSA)
                and shares the GPU comfortably.
            checkpoint_path: path to M1.8 ``stage3/best.pt`` (or any
                ``trainable.pt`` saved by ``M18Scorer.save_trainable``).
                The config inside MUST match the constructor args
                passed here -- M18Scorer._check_arch_compatible raises
                on mismatch.
            siglip_vision_id, siglip_text_id, num_visual_layers,
            num_qformer_layers, num_learned_queries,
            enable_patch_self_attn, qformer_version, scorer_arch:
                M1.8 architecture knobs. Defaults match the most likely
                "best v3+" candidate from the M1.8 sweep
                (siglip2-8-pa-v3). Override at instantiation time if
                the actually-selected checkpoint is a different variant
                (the submit script will pin this at submit time).
            temporal_w_past, temporal_w_future, c2_num_iters:
                Cross-cube temporal-window knobs for the v14/v15/v16 scorers
                (window backward/forward in cubes, and the v15 C2 residual
                iteration count). Defaults mirror the ``M18ScorerConfig``
                constants (8/0/8). Threaded into the scorer config so a
                non-default window (e.g. the re-converted window-4 checkpoints)
                is passed through and matches the arch-compat guard; inert for
                non-temporal versions.
            keep_ratio: fraction of merged-groups to keep frame-globally.
                Locked to 0.20 for M1.4 step 1. Used only by the ``"topk"`` gate.
            gate_mode: keep/drop gate. ``"topk"`` (default) = fixed frame-global
                top-K at ``keep_ratio`` (the baseline path); ``"threshold"`` =
                the M2.4-faithful adaptive gate (keep where the merged-group
                leader logit > 0), a data-dependent keep-ratio.
            score_every_frame: Whether to score both frames in each Qwen cube.
                When false, only the even-indexed cube leader is scored.
            frame_pool: Raw-logit reduction for both-frame scoring: ``"max"``,
                ``"mean"``, or the equal-weight ``"max_mean"`` hybrid.
                Defaults to ``"max"`` and is ignored for leader-only scoring.
            text_window_policy: SigLIP prompt handling policy. ``"truncate"``
                preserves the deployed fixed-64-token path; ``"chunk64"`` and
                ``"chunk64_stride32"`` retain longer prompts as independent
                64-position windows.
            text_chunk_max_content_tokens: Maximum untruncated SigLIP content
                tokens accepted by either chunked policy.
            dtype: scorer dtype string ("bfloat16" recommended; matches
                Qwen's wrapper dtype, avoiding cast overhead at the
                vision-encoder boundary).
            attn_implementation: HF ``attn_implementation`` override
                passed to ``SiglipVisionModel`` / ``SiglipTextModel``.
                Defaults to ``"flash_attention_2"`` -- inference-only,
                so this is the right knob to force flash even if the
                trained checkpoint was produced under SDPA. When the
                ``flash_attn`` wheel isn't importable in the env,
                ``M18Scorer._load_siglip`` transparently falls back to
                HF's default (SDPA), so this is safe to leave enabled.
                Pass ``None`` to keep HF's default.
            channels_last: convert the scorer's 4D parameters to
                ``torch.channels_last``. That is exactly ONE tensor -- the
                SigLIP2 ``patch_embed`` Conv2d weight, the only 4D parameter
                in ``M18Scorer``; every other op is Linear/attention over
                ``(B, N, D)`` sequences, which is layout-agnostic
                (``exprs/M1.8.1_compile_throughput/REPORT.md:255-257``). The
                tile batch is left NCHW on purpose: PyTorch picks the NHWC
                kernel on an OR of input/weight layout
                (``ATen/native/ConvUtils.h:330-348``), so the conv transposes
                the input internally at sub-millisecond cost, and building the
                batch NHWC upstream instead measured ~46% SLOWER in
                ``tile_geom`` -- a regression landing in
                ``siglip2_tile_prep_ms``, which is 3.5x the band this helps.
                **NOT guaranteed output-preserving:** cuDNN's NHWC bf16 conv
                accumulates the 3072-element reduction in a different order,
                and that perturbation reaches a hard ``torch.topk``
                (``stove/topk.py:130``), so a rank-K/rank-K+1 tie can flip one
                merged group in or out. Same causal chain as the Vista scout's
                FA2 switch (``eval/models/vista/_scout_attn.py:31-36``) -- gate
                accuracy, do not assume it.
            compile_scorer: wrap ``M18Scorer.encode_image`` in
                ``torch.compile(dynamic=True)``. Scoped to the vision tower
                deliberately: M1.8.1 recorded ``compile_failed`` on all 8
                per-module cells (``No available kernel`` from
                ``aten::_native_multi_head_attention`` inside ``PatchSelfAttn``),
                and the eval path is stricter still because ``_score_all``
                wraps scoring in ``sdpa_kernel(FLASH_ATTENTION)``.
                ``dynamic=True`` is required, not optional: the tile batch
                ``B = n_score * n_th * n_tw`` varies per document, so static
                compilation would recompile per distinct shape. Cost is
                ~14 s of warmup on the FIRST document of each process, which
                lands inside the timed loop -- see the class docstring.
        """
        self._device = device
        self._dtype = getattr(torch, dtype)
        self._keep_ratio = float(keep_ratio)
        # Keep/drop gate. "topk" = fixed frame-global top-K at keep_ratio (the
        # deployed baseline path). "threshold" = the M2.4-faithful adaptive gate
        # (keep where the merged-group leader logit > 0), a data-dependent keep.
        if gate_mode not in ("topk", "threshold"):
            raise ValueError(
                f"unsupported gate_mode={gate_mode!r}; expected 'topk' or 'threshold'"
            )
        self._gate_mode: str = gate_mode
        # Score both frames of each cube + raw-logit pair pooling (M1.4.0 axis 1)
        # -- the correct project-wide setting for single-frame heads (v8). Passing
        # score_every_frame=False is the legacy leader-only path (the cube partner
        # inherits the leader's decision), a known non-apples-to-apples mode kept
        # only for ablation; native 2-frame heads (v11..v17) ignore this. Read by
        # prune() -> _score_leaders.
        self._score_every_frame = bool(score_every_frame)
        if frame_pool not in ("max", "mean", "max_mean"):
            raise ValueError(
                f"unsupported frame_pool={frame_pool!r}; expected max, mean, or max_mean"
            )
        self._frame_pool: FramePool = frame_pool
        # M1.4.6: how a frame whose side is not a whole number of 256-px tiles is
        # covered. "overlap" (default) is the shipped behaviour and keeps every
        # existing cell byte-identical; "stretch" resizes up to exact tiling and
        # area-resamples the logits back. Validated here, before the heavy scorer
        # build, so a bad model_arg fails at load rather than mid-slice.
        tile_fit_target(TILE_PX, TILE_PX, tile_fit)
        self._tile_fit: TileFit = tile_fit

        cfg = M18ScorerConfig(
            siglip_vision_id=siglip_vision_id,
            siglip_text_id=siglip_text_id,
            num_visual_layers=num_visual_layers,
            num_qformer_layers=num_qformer_layers,
            num_learned_queries=num_learned_queries,
            enable_patch_self_attn=enable_patch_self_attn,
            qformer_version=qformer_version,
            temporal_w_past=int(temporal_w_past),
            temporal_w_future=int(temporal_w_future),
            c2_num_iters=int(c2_num_iters),
            scorer_arch=scorer_arch,
            text_window_policy=text_window_policy,
            text_chunk_max_content_tokens=int(text_chunk_max_content_tokens),
            attn_implementation=attn_implementation,
        )
        eval_logger.info(
            f"[siglip2_tile] building M18Scorer "
            f"(vision={siglip_vision_id}, layers={num_visual_layers}, "
            f"qformer={qformer_version}, psa={enable_patch_self_attn}, "
            f"text_window_policy={text_window_policy!r}, "
            f"text_chunk_cap={text_chunk_max_content_tokens})"
        )
        self._scorer = M18Scorer(cfg, device=device, dtype=self._dtype)
        # Build both encoders lazily-but-eagerly here so the first
        # prune() doesn't pay the SigLIP-load latency mid-eval.
        self._scorer.build_vision()
        self._scorer.build_text()
        eval_logger.info(f"[siglip2_tile] loading trainable from {checkpoint_path}")
        self._scorer.load_trainable(checkpoint_path)
        self._scorer.eval()

        # ---- Runtime-only knobs (M3.3.1). Neither changes a weight VALUE. ----
        # Order matters: after load_trainable, because load_state_dict copies
        # into the destination's existing strides -- converting first then
        # loading would silently undo nothing, but converting AFTER is the
        # unambiguous spot and survives the later .to(device, dtype) since that
        # defaults to preserve_format.
        self._channels_last: bool = bool(channels_last)
        if self._channels_last:
            # Convert the ONE tensor rather than calling
            # ``self._scorer.to(memory_format=...)``: the module-wide call
            # walks every parameter to no effect (all others are 2D), and this
            # names the exact tensor the docstring claims is affected. This is
            # what Module.to does internally for 4D params anyway.
            conv_w: "Optional[torch.Tensor]" = _patch_embed_weight(self._scorer)
            if conv_w is not None:
                conv_w.data = conv_w.data.contiguous(memory_format=torch.channels_last)
            # Verify, do not trust. A silent no-op here is the worst failure
            # mode available: the cell is named channels_last, the results
            # directory says channels_last, and the number that comes back is
            # "the optimization did not help" -- indistinguishable from "the
            # optimization never ran". Assert on the LIVE weight instead.
            if conv_w is None:
                raise RuntimeError(
                    "channels_last=True but the SigLIP2 patch_embed Conv2d could "
                    "not be located on the scorer (expected "
                    "scorer.vision_embeddings.patch_embedding.weight); the tower "
                    "layout changed and the conversion cannot be confirmed"
                )
            if not conv_w.is_contiguous(memory_format=torch.channels_last):
                raise RuntimeError(
                    "channels_last=True but the patch_embed Conv2d weight is "
                    f"still {tuple(conv_w.stride())}-strided (not NHWC); the "
                    "conversion silently did not apply"
                )
            eval_logger.info(
                "[siglip2_tile] channels_last ON and VERIFIED on the live "
                f"patch_embed weight {tuple(conv_w.shape)} "
                f"stride={tuple(conv_w.stride())} (the only 4D param; all "
                "others are 2D and unaffected)"
            )

        # Route the vision call through a handle so the compiled and eager
        # paths share ONE call site -- an `if` at the call site would be a
        # per-document branch inside the timed band.
        self._compile_scorer: bool = bool(compile_scorer)
        self._encode_image: "Callable[[torch.Tensor], torch.Tensor]" = (
            self._scorer.encode_image
        )
        if self._compile_scorer:
            # dynamic=True: B varies per document (frames x tile grid), so the
            # default static path would recompile on each distinct shape and
            # charge every recompile to whichever document triggered it.
            self._encode_image = torch.compile(self._scorer.encode_image, dynamic=True)
            eval_logger.info(
                "[siglip2_tile] torch.compile ON for encode_image "
                "(dynamic=True; ~14s warmup on this process's first document)"
            )

        # Cache: prompt → (text hidden state, optional Q-Former mask). Many
        # VideoMME slices repeat the same MCQA prompt template across
        # samples (different videos, same question stem), so caching
        # keeps text encoder forward count low. Legacy truncation stores ``None``
        # for the mask so its historical all-64-positions-valid behavior stays
        # byte-identical; chunk policies carry the scorer-provided mask.
        self._text_cache: dict[
            str,
            tuple[torch.Tensor, Optional[torch.Tensor]],
        ] = {}

    # ------------------------------------------------------------------
    # Phase 1: prune
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def prune(
        self,
        *,
        pil_frames,
        prompt: str,
        grid_thw: torch.Tensor,
        pixel_values: torch.Tensor,
        device: torch.device,
        timer,
    ) -> torch.BoolTensor:
        """Run M1.8 pruner on cube-leader frames; return flat per-patch keep.

        See module docstring for the full pipeline; per-step timing
        sub-buckets are emitted via ``timer`` so the wrapper's
        ``prune_ms`` decomposes into ``tile_ms / vision_ms /
        text_ms / score_ms / topk_ms`` for runtime analysis.
        """
        del pixel_values  # unused; we operate on raw PIL frames

        grid_t = int(grid_thw[0, 0].item())
        grid_h = int(grid_thw[0, 1].item())
        grid_w = int(grid_thw[0, 2].item())

        # Steps 1-8: per-merged-group logits (L, gh_groups, gw_groups).
        leader_logits_stack = self._score_leaders(
            pil_frames=pil_frames,
            prompt=prompt,
            grid_thw=grid_thw,
            timer=timer,
            score_every_frame=self._score_every_frame,
            frame_pool=self._frame_pool,
        )

        # ---- 9. Gate: fixed top-K (baselines) or the M2.4-faithful adaptive
        #          logit>0 threshold (trained-policy deployment). ----
        with timer("siglip2_tile_topk_ms"):
            merged_keep = _apply_gate(
                leader_logits_stack,
                gate_mode=self._gate_mode,
                keep_ratio=self._keep_ratio,
            )
        # Realized merged-group keep-ratio -> the benchmark Pareto x-axis (mean
        # over docs in STOVE_TIMINGS_LOG). Same definition as the m242 validator's
        # hard_mask.float().mean(); one prune() call per doc so this is per-doc.
        timer.record(
            "pruner_keep_ratio_groups",
            float(merged_keep.float().mean().item()),
        )

        # ---- 10. Merged-group -> flat merge-group-contiguous per-patch keep
        #          mask (already 1-D; the reshape below is a safety no-op). ----
        raw_patch_mask = _merged_to_raw_patch_mask(
            merged_keep,
            grid_t,
            grid_h,
            grid_w,
        )
        return cast(
            "torch.BoolTensor",
            raw_patch_mask.reshape(-1).contiguous().to(device),
        )

    def _score_tiles(
        self,
        group_feats: torch.Tensor,
        text_hidden_b: torch.Tensor,
        text_attn_b: Optional[torch.Tensor],
        cube_grid: Optional[tuple[int, int]] = None,
        tile_chunk: Optional[int] = None,
    ) -> torch.Tensor:
        """QFormer scorer over one tile (chunk): ``(c, 64, 768) -> (c, 64)``.

        Factored out so a chunk of tiles can be grad-checkpointed (hi-res
        training). Per-tile independent, so chunking + concatenating is
        bit-identical to scoring the full batch at once -- EXCEPT for the
        cross-cube temporal versions (v14/v15/v16), whose temporal attention
        spans the whole cube axis; those never chunk (``_score_all`` forces one
        batch) and pass ``cube_grid`` so the scorer can factor the batch.

        Args:
            group_feats (torch.Tensor): (c, 64, 768) per-tile vision features.
            text_hidden_b (torch.Tensor): (c, L_text, 1152) text hidden,
                expanded to the chunk's tile count.
            text_attn_b (Optional[torch.Tensor]): Optional ``(c, L_text)``
                Q-Former validity mask. ``None`` preserves legacy truncation.
            cube_grid (Optional[tuple[int, int]]): ``(n_cubes, tiles_per_frame)``
                cube-axis factorization for the cross-cube temporal versions;
                ``None`` (default) for every other version (temporal short-circuits).
            tile_chunk (Optional[int]): Tiles per chunk for a cross-cube scorer's
                INTERNAL merge+backbone pass. The outer loop here cannot chunk a
                cross-cube head, but the backbone underneath is per-tile
                independent, so the scorer chunks it itself. Runtime-only memory
                policy; changes no result.

        Returns:
            torch.Tensor: (c, 64) per-tile logits.
        """
        return self._scorer(
            group_feats=group_feats,
            text_hidden_pre_proj=text_hidden_b,
            text_attn=text_attn_b,
            cube_grid=cube_grid,
            tile_chunk=tile_chunk,
        )

    def _score_all(
        self,
        *,
        frames,
        prompt: str,
        grid_h: int,
        grid_w: int,
        timer,
        use_text_cache: bool = True,
        score_chunk_size: Optional[int] = None,
        cube: bool = False,
    ) -> torch.Tensor:
        """Score frames; return ``(n, gh, gw)`` logits (per-frame or per-cube).

        Runs steps 1-8 of the pruner pipeline (resize+tile, vision encode,
        text encode, QFormer head, stitch) with no frame-selection or
        frame-pair pooling -- caller is responsible for both.

        ``cube`` (v11/v12 two-frame scorer): when True, ``frames`` must be the
        FULL, frame-major list of ``2*n_cubes`` frames; after the vision encode
        each cube's two frames are paired on a frame axis -> ``(n_cubes*T, 2, N,
        D)`` and fed to the cube-native scorer (``ScoreHead2`` fuses them), so
        the returned plane has ``n == n_cubes`` (one row per cube), not
        ``len(frames)``. When False (default, v1..v10) it is the legacy
        per-frame path and ``n == len(frames)`` (byte-identical to before).

        No ``inference_mode`` here -- the caller owns the grad context.

        Args:
            frames: PIL images to score (any count; the caller picks leaders /
                all-frames before calling).
            prompt: MCQA prompt string fed to the SigLIP text tower.
            grid_h: Qwen processor grid height (raw patches, not groups).
            grid_w: Qwen processor grid width (raw patches, not groups).
            timer: timing context-manager factory.
            use_text_cache: when True (default, inference), the per-prompt
                text hidden state is cached and detached. Pass False when
                training the SigLIP text tower so gradients flow through.
            score_chunk_size: tiles per QFormer-scoring chunk (hi-res training
                memory relief). ``None``/0/>=B = one batch (byte-identical to
                the pre-chunking path). When set + under grad, each chunk is
                grad-checkpointed; bit-exact since scoring is per-tile independent.

        Returns:
            ``(n, gh_groups, gw_groups)`` float logits where
            ``n == len(frames)``, ``gh_groups = grid_h // 2``,
            ``gw_groups = grid_w // 2``.
        """
        n_score: int = len(frames)

        # ---- 1-4. Resize + tile every scored frame; one batch. ----
        # target_hw is Qwen's grid -- what the LLM consumes and what the logits
        # must ultimately be on. score_hw is what the SCORER sees, which differs
        # only under tile_fit="stretch" (rounded up to whole tiles so the tiling
        # is exact). They are equal under "overlap", and also under "stretch"
        # when the frame is already tile-aligned, which is why the 256-aligned
        # resolutions stay byte-identical.
        target_hw = _smart_resize_frame_dims(grid_h, grid_w)
        score_hw = tile_fit_target(*target_hw, self._tile_fit)
        with timer("siglip2_tile_prep_ms"):
            # (n_score*n_th*n_tw, 3, T, T), frame-major then row-major per frame.
            tile_batch, n_th, n_tw = batched_resize_and_tile(
                frames,
                score_hw,
                device=self._device,
                dtype=self._dtype,
                # Splits the H2D copy out as siglip2_tile_upload_ms, NESTED
                # inside this siglip2_tile_prep_ms band (a breakdown of it, not
                # an addition). Vista reports the same copy separately as
                # scout_upload_ms, so the split keeps the two comparable.
                timer=timer,
            )

        # ---- 5. Vision encoder over the full tile batch. ----
        with timer("siglip2_tile_vision_ms"):
            # (B, 64, 768) per-tile group features.
            group_feats = self._encode_image(tile_batch)

        # ---- 5b. (v11/v12 cube) pair each cube's two frames on a frame axis. ----
        # group_feats is frame-major; pair_cube_frames regroups it so tile t of
        # cube c holds (f0, f1) -> (n_cubes*T, 2, 64, 768). The cube-native scorer
        # (ScoreHead2) then fuses the 2 frames into one logit per patch.
        n_stitch: int = n_score
        # Cross-cube temporal versions (v14/v15/v16) need the cube-axis
        # factorization AND the full sequence in one batch (their temporal
        # attention spans the cube axis, so a tile chunk would split a cube's
        # history). Per-cube-independent cube heads (v11/v12/v13) and v1..v10 keep
        # cube_grid=None and may still chunk.
        cube_grid: Optional[tuple[int, int]] = None
        if cube:
            assert (
                n_score % 2 == 0
            ), f"cube scoring needs an even frame count (2 per cube); got {n_score}"
            n_cubes: int = n_score // 2
            group_feats = pair_cube_frames(group_feats, n_cubes, n_th * n_tw)
            n_stitch = n_cubes
            if self._scorer.config.qformer_version in CROSS_CUBE_VERSIONS:
                cube_grid = (n_cubes, n_th * n_tw)

        # ---- 6. Text encoder (cached per-prompt at inference). ----
        with timer("siglip2_tile_text_ms"):
            if not use_text_cache:
                # Training the text tower (M2.1): encode fresh, NO detach / NO
                # cache, so gradient flows through the SigLIP text encoder to
                # the pruner scores.
                text_hidden, encoded_attn = self._scorer.encode_text([prompt])
                text_attn: Optional[torch.Tensor] = (
                    encoded_attn if self._scorer.uses_text_attention_mask else None
                )
            elif prompt not in self._text_cache:
                text_hidden, encoded_attn = self._scorer.encode_text([prompt])
                text_attn = (
                    encoded_attn if self._scorer.uses_text_attention_mask else None
                )
                # Detach + clone so the inference_mode tensor doesn't
                # poison subsequent autograd-attached uses (we are
                # forward-only here, but cheap insurance).
                cached_hidden: torch.Tensor = text_hidden.detach().clone()
                cached_attn: Optional[torch.Tensor] = (
                    text_attn.detach().clone() if text_attn is not None else None
                )
                self._text_cache[prompt] = (cached_hidden, cached_attn)
                text_hidden, text_attn = self._text_cache[prompt]
            else:
                text_hidden, text_attn = self._text_cache[prompt]
            B: int = group_feats.shape[0]

        # ---- 7. Scoring head -> per-tile (B, 64) logits. ----
        # sdpa_kernel(FLASH_ATTENTION): the QFormer attention modules use plain
        # nn.MultiheadAttention. Flash is faster than the mem-efficient / math
        # fallbacks and works in both cu12 and cu13 envs without the
        # ``flash_attn`` package, and we deliberately keep ONE uniform engine for
        # both text-window policies. Flash rejects any explicit attn_mask, so this
        # relies on the scorer only ever presenting maskless attention here: the
        # truncate path passes no mask, and the chunk64 path is single-prompt
        # (batch 1) in every caller (M2.4, M2.1.2 v21d), so its mask is all-valid
        # -- InstructionSelfAttn elides that no-op mask to None (flash) and RAISES
        # on a real padded mask (batched cross-prompt dummy windows), which no
        # production caller produces. This does NOT affect the HF SigLIP encoders
        # above (they're already on FA2 via ``attn_implementation``).
        #
        # Tile chunking (hi-res training): at 512f/1080p B = n_frames*n_tiles is
        # ~7-10k, and the TRAINABLE QFormer's activation graph over all tiles OOMs
        # one H200 (~91 GiB, measured). When ``score_chunk_size`` is set AND we're
        # under grad, score the tiles in chunks and grad-checkpoint each so only
        # one chunk's activations are live at a time. Per-tile independent => the
        # concatenated logits are bit-identical to the single-batch path.
        # ``score_chunk_size`` None/0/>=B => one batch => byte-identical to before
        # (inference / eval / low-res training unchanged). Text is expanded per
        # chunk from the once-encoded ``text_hidden``.
        chunk: int = score_chunk_size if score_chunk_size else B
        inner_tile_chunk: Optional[int] = None
        if cube_grid is not None:
            # Cross-cube temporal: the whole cube axis must be present in one
            # forward, so the OUTER loop never chunks (a tile chunk cannot attend
            # across chunks). But that only binds the temporal sublayer -- merge +
            # the Q-Former backbone are per-tile independent, and at v5 native
            # geometry their retained graph over all ~12.5k tiles is what OOMs the
            # card (137 GiB, in the group FFN, before the temporal head even runs).
            # So hand the requested chunk size DOWN and let the scorer chunk its
            # own backbone, which is what v13 -- same backbone, chunked out here --
            # already does successfully.
            chunk = B
            inner_tile_chunk = score_chunk_size
        use_score_ckpt: bool = torch.is_grad_enabled() and 0 < chunk < B
        with timer("siglip2_tile_score_ms"):
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                if chunk >= B:
                    # Single-batch path (default) -- byte-identical to pre-chunking.
                    text_attn_b: Optional[torch.Tensor] = (
                        text_attn.expand(B, -1) if text_attn is not None else None
                    )
                    per_tile_logits = self._score_tiles(
                        group_feats,
                        text_hidden.expand(B, -1, -1),
                        text_attn_b,
                        cube_grid=cube_grid,
                        tile_chunk=inner_tile_chunk,
                    )  # (B, 64)
                else:
                    logit_chunks: list[torch.Tensor] = []
                    for lo in range(0, B, chunk):
                        gf = group_feats[lo : lo + chunk]  # (c, 64, 768)
                        th = text_hidden.expand(  # (c, L_text, 1152)
                            gf.shape[0], -1, -1
                        )
                        ta: Optional[torch.Tensor] = (
                            text_attn.expand(gf.shape[0], -1)
                            if text_attn is not None
                            else None
                        )  # (c, L_text) or None
                        if use_score_ckpt:
                            lc: torch.Tensor = cast(
                                "torch.Tensor",
                                torch.utils.checkpoint.checkpoint(
                                    self._score_tiles,
                                    gf,
                                    th,
                                    ta,
                                    use_reentrant=False,
                                ),
                            )
                        else:
                            lc = self._score_tiles(gf, th, ta)
                        logit_chunks.append(lc)  # each (c, 64)
                    per_tile_logits = torch.cat(logit_chunks, dim=0)  # (B, 64)

        # ---- 8. Stitch per-tile -> per-frame merged-group plane. ----
        # (n_score, n_th*n_tw, 64) -> batched overlap-crop stitch in one call
        # (all frames share the same tile geometry). Stitching is done on the
        # SCORER's grid; under "stretch" that is coarser-aligned than Qwen's.
        per_frame_tiles = per_tile_logits.view(n_stitch, n_th * n_tw, GROUPS_PER_TILE)
        valid_h_px, valid_w_px = score_hw
        plane = stitch_tile_logits(
            per_frame_tiles, n_th, n_tw, valid_h_px, valid_w_px
        )  # (n_score, score_gh, score_gw)

        # ---- 9. Map the scorer's grid back onto Qwen's. ----
        # A no-op (returns `plane` itself) whenever the two agree, so "overlap"
        # and the tile-aligned resolutions are untouched. Placed HERE, before
        # cube pooling, on purpose: the Bernoulli action in GRPO is sampled per
        # OUTPUT cell, so the frame-pair routing should be decided on the same
        # quantity that gets sampled and ranked. See RESAMPLE.md.
        return resample_score_plane(
            plane, target_hw[0] // QWEN_GROUP_PX, target_hw[1] // QWEN_GROUP_PX
        )  # (n_score, gh, gw)

    def _score_leaders(
        self,
        *,
        pil_frames,
        prompt: str,
        grid_thw: torch.Tensor,
        timer,
        score_every_frame: bool = True,
        frame_pool: Optional[FramePool] = None,
        use_text_cache: bool = True,
        score_chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        """Steps 1-8 of :meth:`prune`: score every merged-group.

        Selects which frames to score (leaders only or all), delegates the
        actual scoring pipeline to :meth:`_score_all`, then pools cube pairs
        when ``score_every_frame`` is True. Returns the **pre-top-k**
        logits so callers can either hard-select (``prune``) or keep them
        differentiable (the multi-res qformer backend).

        ``score_every_frame`` (M1.4.0 axis 1): when True (the default and the
        correct project-wide setting for single-frame heads), BOTH frames of each
        cube are scored and their per-group raw logits are reduced with
        ``frame_pool`` -- doubles the SigLIP2 vision batch. When False (the legacy
        leader-only "M1.9" path, ablation-only), only the cube-leader
        (even-indexed) frame is scored and the cube partner inherits its decision.
        Native 2-frame heads (v11..v17) ignore this and fuse both frames natively.

        ``frame_pool`` overrides the constructor setting for this call. ``None``
        inherits ``self._frame_pool``; the default constructor setting is max.

        ``use_text_cache`` (M2.1): passed through to :meth:`_score_all`.
        Pass ``False`` when training the SigLIP text tower.

        No ``inference_mode`` here -- the caller owns the grad context
        (``prune`` wraps this in ``inference_mode``; the training-capable
        multi-res forward runs it under grad).

        Returns:
            ``(L, gh_groups, gw_groups)`` float logits, L == grid_t,
            ``gh_groups = grid_h//2``, ``gw_groups = grid_w//2``.
        """
        grid_t: int = int(grid_thw[0, 0].item())
        grid_h: int = int(grid_thw[0, 1].item())
        grid_w: int = int(grid_thw[0, 2].item())
        resolved_frame_pool: FramePool = (
            self._frame_pool if frame_pool is None else frame_pool
        )

        # v11/v12/v13 are cube-native: score BOTH frames of each cube jointly and
        # let the cube scorer fuse them into one logit per patch -- instead of
        # scoring frames separately and late-pooling (pool_frame_pairs). v11/v12
        # fuse LATE (ScoreHead2); v13 fuses EARLY (LinearFrameMerge before the
        # Q-Former). This is the whole point of the cube heads (real 2-frame cubes).
        # ``score_every_frame``/``frame_pool`` are moot here (the scorer does the
        # fusion), so they're ignored; we always feed the full frame-major 2*grid_t
        # list. v1..v10 fall through unchanged.
        if self._scorer.config.qformer_version in NATIVE_2FRAME_HEADS:
            frames_all = list(pil_frames)
            assert len(frames_all) == 2 * grid_t, (
                f"len(frames)={len(frames_all)} != 2*grid_t={2 * grid_t} "
                "(cube scoring needs both frames of every cube)"
            )
            return self._score_all(
                frames=frames_all,
                prompt=prompt,
                grid_h=grid_h,
                grid_w=grid_w,
                timer=timer,
                use_text_cache=use_text_cache,
                score_chunk_size=score_chunk_size,
                cube=True,
            )  # (grid_t, gh, gw) -- ScoreHead2 fuses each cube; no pool_frame_pairs

        # Qwen pairs (f0, f1), (f2, f3), ... into cubes. Leader-only scores just
        # the even-indexed frames (partner inherits via broadcast); every-frame
        # scores all 2*grid_t frames and pools each pair below.
        if score_every_frame:
            frames_to_score = list(pil_frames)
            assert len(frames_to_score) == 2 * grid_t, (
                f"len(frames)={len(frames_to_score)} != 2*grid_t={2 * grid_t} "
                "(every-frame scoring needs both frames of every cube)"
            )
        else:
            frames_to_score = pil_frames[::2]
            assert len(frames_to_score) == grid_t, (
                f"len(leaders)={len(frames_to_score)} != grid_t={grid_t} "
                "(processor's frame pairing diverged from raw-decode order?)"
            )

        stacked = self._score_all(
            frames=frames_to_score,
            prompt=prompt,
            grid_h=grid_h,
            grid_w=grid_w,
            timer=timer,
            use_text_cache=use_text_cache,
            score_chunk_size=score_chunk_size,
        )  # (n_score, gh, gw)

        if score_every_frame:
            # (2*grid_t, gh, gw) -> (grid_t, gh, gw): configured raw-logit pair pool.
            stacked = pool_frame_pairs(stacked, frame_pool=resolved_frame_pool)
        return stacked

    # ------------------------------------------------------------------
    # Phase 2: merge
    # ------------------------------------------------------------------

    def merge(
        self,
        *,
        kept_hidden: torch.Tensor,
        keep_per_patch: torch.BoolTensor,
        grid_thw: torch.Tensor,
        visual_module: torch.nn.Module,
        timer,
    ) -> tuple:
        """Shared group-aligned merge.

        Every alive 2x2 spatial group is fully kept (the M1.9 keep mask
        is broadcast from merged-group decisions, so groups are either
        fully kept or fully dropped). Mean-pad is a no-op in that
        regime, so we just call the shared helper.
        """
        del timer  # no sub-buckets in merge for this method
        return group_aligned_merge(kept_hidden, keep_per_patch, grid_thw, visual_module)
