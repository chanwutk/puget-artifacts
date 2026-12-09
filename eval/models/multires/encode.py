# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared per-scale encode + merge for the multi-res adapter (M2.4 v6 Phase 4).

This is the *encode half* of what used to be ``Qwen35MultiRes._encode_specs``,
lifted out of the eval-only lmms-eval wrapper so the **training** path
(``exprs/M2.4_rl_budget_accuracy``) can CALL it instead of growing a second
copy. The wrapper is now a ~10-line adapter that builds an
:class:`EncodeContext` and delegates here.

Why a free function + a context object rather than a mixin: the wrapper
(``eval/models/qwen35_multires.py``) imports ``eval/models/_base.py`` ->
``lmms_eval`` -> ``sqlitedict``, which may be absent in a minimal CPU-only
environment, so
nothing reachable from that module can be imported (let alone unit-tested)
without a full eval env. **This module deliberately imports neither
``_base``, ``lmms_eval``, nor ``qwen35_multires``** -- only torch / numpy /
PIL and the sibling ``multires`` + ``qwen35_prune`` helpers -- so the encode
logic is importable and testable on a CPU-only box. Keep it that way.

The behaviour is a verbatim move: the per-scale loop, the ``resize_ops is
None`` base-pixel reuse, the GPU-patchify vs CPU branch, the ``all_kept``
dense fast path vs the sparse kept-patch path, the occlusion arms, the merge,
and the sub-timer accumulation are unchanged, so eval output stays
byte-identical (gated by ``tests/eval/models/multires/test_equivalence.py``,
which needs a GPU).

Shape legend:
  T        = decoded frames; L = cubes (frame pairs); grid_t == L
  S        = number of scales (coarse -> fine)
  Rk/Ck    = scale k's whole-frame merged-group grid
  P_full   = total raw patches at a scale (grid_t*grid_h*grid_w)
  K        = kept raw patches; Kg = kept merged tokens
  vit_hidden = ViT hidden dim; llm_hidden = LLM/merger hidden dim
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Any, Callable, cast, NamedTuple, Optional

import numpy as np
import torch
from PIL import Image as _PILImage

from eval.models.multires.geom import ScaleBundle, ScaleSpec
from eval.models.multires.patchify import build_pixels_gpu_chunked
from eval.models.multires.resize import apply_resize_ops
from eval.models.qwen35_prune._group_keep import (
    _DIM_FACTOR,
    _nonselected_mask,
    blackout_pixels,
    dim_pixels,
    merge_alive_groups,
    merge_all_groups,
    noise_pixels,
)
from eval.models.qwen35_prune._vision_encoder import (
    black_patch_embedding,
    encode_all_patches,
    encode_kept_patches,
)

# A ``key -> context manager`` timer factory. The eval wrapper passes its
# cuda-synced ``EvalModel.timer``; the training path passes :func:`null_timer`.
TimerFactory = Callable[[str], AbstractContextManager[None]]

# CPU-patchify rebuild hook: ``(resized_frames, longest_edge) ->
# (pixel_values_videos, video_grid_thw)``. Only the CPU path (``gpu_patchify=
# False``) needs it, and only the eval wrapper can supply it (it owns the
# chat-template / processor call), so it is optional on the context.
BuildInputsFn = Callable[
    [list[_PILImage.Image], int], "tuple[torch.Tensor, torch.Tensor]"
]


def null_timer(key: str) -> AbstractContextManager[None]:
    """No-op :data:`TimerFactory` -- the default for non-eval callers.

    The training path has no ``_current_timing`` dict to accumulate into and
    must not pay for the ``cuda.synchronize()`` the eval timer does on every
    enter/exit, so it passes this instead.

    Args:
        key (str): timing bucket name, ignored.

    Returns:
        AbstractContextManager[None]: a context manager that does nothing.
    """
    del key  # accepted for signature compatibility with EvalModel.timer
    return nullcontext()


def needs_frame_pixels(specs: list[ScaleSpec]) -> bool:
    """Return whether any scale must rebuild pixels from decoded frames.

    Native scales reuse the processor's base pixel tensor and never consume the
    separate decoded-frame argument.  Keeping this predicate shared between the
    caller's staging decision and :func:`encode_scales` prevents those two
    contracts from drifting.

    Args:
        specs (list[ScaleSpec]): Ordered scale decisions for one sample.

    Returns:
        bool: ``True`` when at least one scale has resize operations.
    """
    return any(spec.resize_ops is not None for spec in specs)


class EncodeContext(NamedTuple):
    """Everything :func:`encode_scales` needs from its host, bundled.

    Exists so the encode loop is free of the lmms-eval wrapper: the eval
    wrapper fills this from ``self``, the training runner fills it from its own
    model/handles. Field-by-field this is exactly the set of ``self.*`` lookups
    the original ``Qwen35MultiRes._encode_specs`` made.

    Attributes:
        visual (Any): the Qwen3.5 vision tower (``model.model.visual``). Typed
            ``Any``: it is a dynamically-loaded HF module whose concrete class
            (``Qwen3_5VisionModel``) is not importable without transformers,
            and only its ``dtype`` / submodules are touched here.
        device (torch.device): device every tensor is built/moved onto.
        model_dtype (torch.dtype): the LLM's dtype -- used only for the
            zero-token merged placeholder, which must match what the packer
            would have gotten from a real merge.
        llm_hidden (int): LLM hidden dim (== merged-token dim).
        gpu_patchify (bool): True -> per-scale resize+patchify run on the GPU
            from a resident uint8 tensor; False -> the PIL/CPU processor path.
            Must agree with the type of ``frames`` whenever a scale consumes
            decoded frames; all-native plans reuse base pixels instead.
        video_processor (Any): the Qwen video processor (``processor.
            video_processor``), driven directly by the GPU patchify path.
            ``Any`` for the same reason as ``visual``.
        img_mean (list[float]): per-channel normalize mean, for the noise arm's
            in-gamut clamp and the dim-3 true-black patch embedding.
        img_std (list[float]): per-channel normalize std, same use.
        timer (TimerFactory): sub-timer factory; :func:`null_timer` by default.
        build_inputs (Optional[BuildInputsFn]): CPU-path rebuild hook; required
            iff ``gpu_patchify`` is False and some scale has ``resize_ops``.
    """

    visual: Any
    device: torch.device
    model_dtype: torch.dtype
    llm_hidden: int
    gpu_patchify: bool
    video_processor: Any
    img_mean: list[float]
    img_std: list[float]
    timer: TimerFactory = null_timer
    build_inputs: Optional[BuildInputsFn] = None


def encode_scales(
    ctx: EncodeContext,
    frames: (
        list[_PILImage.Image] | torch.Tensor
    ),  # PIL list OR resident uint8 (T,3,H,W)
    base_pixel_values: torch.Tensor,  # (P_full, 1536) base-resolution raw patches
    base_grid_thw: torch.Tensor,  # (1, 3) [grid_t, grid_h, grid_w] @ base res
    specs: list[ScaleSpec],
) -> ScaleBundle:
    """Shared per-scale encode + merge (frozen ViT) -- identical for every
    backend. Consumes the backend's per-scale ``ScaleSpec`` (resize recipe +
    keep mask) and returns the encoded ``ScaleBundle`` the packer expects.

    Per scale: resize (op-list) -> ``build_inputs`` (or reuse base pixels
    when ``resize_ops is None``) -> encode (dense fast path if ``all_kept``,
    else sparse kept-patch) -> merge. Sub-timers (resize / buildinputs / vit
    / merge) accumulate across scales and sum to ``encode_video_ms``; the
    pruner's own gaze/score + any daemon IPC stay in the backend's prune
    timers.

    When any scale has resize operations, ``frames`` is a resident
    ``(T,3,H,W)`` uint8 GPU tensor under ``ctx.gpu_patchify`` (the caller staged
    it once) or a PIL list on the CPU path.  An all-native plan never reads
    ``frames`` and may therefore keep the original PIL list even when GPU
    patchify is enabled.

    The whole loop runs under ``torch.no_grad()``: the vision tower is frozen
    in every arm (eval AND the M2.x training recipes -- only the pruner scores
    carry gradient, and those are produced by the backend before this call).

    Args:
        ctx (EncodeContext): host handles (vision tower, device, processor,
            timers, ...). See :class:`EncodeContext`.
        frames (list[PIL.Image.Image] | torch.Tensor): PIL frames or a resident
            ``(T, 3, H, W)`` uint8 GPU tensor. Type follows ``gpu_patchify``
            only when a scale rebuilds pixels; all-native plans ignore it.
        base_pixel_values (torch.Tensor): ``(P_full, 1536)`` base-resolution raw
            patch features from the standard processor -- reused verbatim by any
            scale whose ``resize_ops`` is ``None``.
        base_grid_thw (torch.Tensor): ``(1, 3)`` base ``[grid_t, grid_h,
            grid_w]``, paired with ``base_pixel_values``.
        specs (list[ScaleSpec]): per-scale pruner decisions, coarse -> fine.

    Returns:
        ScaleBundle: parallel per-scale merged tokens / alive masks / grids /
        coverage-center targets / gate scores, ready for
        ``pack.plan_and_gather``.

    Raises:
        AssertionError: If a rebuilt scale needs ``frames`` whose type disagrees
            with ``ctx.gpu_patchify``, if a rebuilt scale's grid doesn't match
            its ``scale_grid``, if a non-``all_kept`` spec carries no keep mask,
            or if the CPU path is taken without ``ctx.build_inputs``.
    """
    # A flag/staging desync would silently mis-encode any rebuilt scale (PIL
    # frames fed to the GPU patchify path, or a resident tensor handed to PIL
    # resize), so fail loudly when frames are actually consumed.  All-native
    # plans reuse ``base_pixel_values`` and never read ``frames``; accepting the
    # original PIL list there lets the caller skip a dead raw-frame GPU upload.
    consumes_frames: bool = needs_frame_pixels(specs)
    if consumes_frames:
        assert (
            isinstance(frames, torch.Tensor) == ctx.gpu_patchify
        ), f"frames is {type(frames).__name__} but gpu_patchify={ctx.gpu_patchify}"
    visual: Any = ctx.visual
    base_pix: torch.Tensor = base_pixel_values.to(ctx.device)  # (P_full, 1536)
    base_grid: torch.Tensor = base_grid_thw  # (1, 3)

    merged_list: list[torch.Tensor] = []
    alive_list: list[np.ndarray] = []
    n_scales: int = len(specs)
    # Filled by index below (not appended) so ScaleBundle carries real
    # arrays straight out of this function -- no list-of-tuples ->
    # np.array conversion needed downstream in the packer.
    scale_grids: np.ndarray = np.empty((n_scales, 2), dtype=np.int64)  # (S, 2)
    finest_list: np.ndarray = np.empty((n_scales, 2), dtype=np.int64)  # (S, 2)
    scores_list: list[Optional[torch.Tensor]] = []

    # GPU-patchify: per-scale resize + patchify run on the GPU. `frames` is
    # the resident uint8 tensor staged once by the caller (bounded by `resolution`
    # / smart_resize, so it fits -- unlike a source-res 4K stage which was
    # ~22.5 GB float32 at 4K x 512f). build_pixels_gpu_chunked still streams
    # in chunks so the per-scale float intermediate stays chunk-sized.
    with torch.no_grad(), ctx.timer("encode_video_ms"):
        for i, s in enumerate(specs):
            Rk, Ck = s.scale_grid  # this scale's whole-frame merged grid
            # --- pixels: reuse base (resize_ops=None) or resize+build ---
            if s.resize_ops is None:
                px: torch.Tensor = base_pix  # (P_full, 1536)
                grid: torch.Tensor = base_grid  # (1, 3)
            elif ctx.gpu_patchify:
                # GPU resize+patchify from the resident uint8 tensor staged
                # once by the caller: build_pixels_gpu_chunked slices+casts each
                # chunk (no per-scale re-upload) then resizes+patchifies.
                # frames is resolution-bounded, so the resident tensor fits.
                with ctx.timer("buildinputs_ms"):
                    # timer=ctx.timer splits buildinputs into stage/resize/
                    # patchify sub-timers (cuda-synced) for the report.
                    px, grid = build_pixels_gpu_chunked(
                        frames,
                        s.resize_ops,
                        ctx.video_processor,
                        ctx.device,
                        timer=ctx.timer,
                    )
                ghr, gwr = int(grid[0, 1]), int(grid[0, 2])
                assert (ghr, gwr) == (
                    Rk * 2,
                    Ck * 2,
                ), f"scale grid {(ghr, gwr)} != {(Rk * 2, Ck * 2)}"
            else:
                # CPU path: the top-level assert guarantees frames is a PIL
                # list here (not gpu_patchify); narrow for the type checker.
                pil_frames: list[_PILImage.Image] = cast(
                    "list[_PILImage.Image]", frames
                )
                assert ctx.build_inputs is not None, (
                    "gpu_patchify=False needs EncodeContext.build_inputs "
                    "(the processor rebuild hook) to realize a resized scale"
                )
                with ctx.timer("resize_ms"):
                    resized: list[_PILImage.Image] = [
                        apply_resize_ops(f, s.resize_ops) for f in pil_frames
                    ]
                    rw, rh = resized[0].size  # (w, h)
                    le: int = len(resized) * rw * rh + 1
                with ctx.timer("buildinputs_ms"):
                    # (P_full, 1536), (1, 3) -- the host's processor rebuild.
                    raw_px, grid = ctx.build_inputs(resized, le)
                # .to(device) stays OUTSIDE the buildinputs timer, exactly as in
                # the pre-hoist wrapper (the host already returns on-device
                # tensors, so it is a no-op -- but the timing scope must match).
                px = raw_px.to(ctx.device)
                ghr, gwr = int(grid[0, 1]), int(grid[0, 2])
                assert (ghr, gwr) == (
                    Rk * 2,
                    Ck * 2,
                ), f"scale grid {(ghr, gwr)} != {(Rk * 2, Ck * 2)}"
            # --- encode + merge ---
            if s.all_kept:
                with ctx.timer("vit_ms"):
                    hidden: torch.Tensor = encode_all_patches(  # (P, vit_hidden)
                        visual,
                        px.type(visual.dtype),
                        grid,
                    )
                with ctx.timer("merge_ms"):
                    merged: torch.Tensor = merge_all_groups(hidden, grid, visual)
                gt: int = int(grid[0, 0])
                alive: np.ndarray = np.ones((gt, Rk, Ck), dtype=bool)  # (L, Rk, Ck)
            else:
                assert s.keep is not None  # not all_kept -> keep present
                # keep is either a GPU bool tensor (qformer keeps it on-device --
                # no round-trip) or numpy (AutoGaze's out-of-process daemon returns
                # numpy). as_tensor is a no-op for the former and copies the latter
                # H2D; the single GPU->CPU hop the CPU/Cython packer needs happens
                # once below via alive_t.cpu().numpy().
                alive_t: torch.Tensor = torch.as_tensor(  # (L, Rk, Ck) bool
                    s.keep, dtype=torch.bool, device=ctx.device
                )
                if (
                    s.blackout
                    or s.noise
                    or s.dim
                    or s.blackout_embed
                    or s.dim_embed
                    or s.dim_embed_black
                ):
                    # OCCLUSION arms (M1.4.4): occlude the non-selected patches,
                    # then dense-encode the whole grid and KEEP every native token
                    # (no pruning, no attention mask). The non-selected become
                    # content-free tokens at their native slots; alive_t marks
                    # which pixels SURVIVE. Removes information with NO linear-attn
                    # leak (nothing is attention-masked). alive = all-True so the
                    # packer keeps the full native grid.
                    #   * blackout (mask_pixels): zero the input pixels -> the
                    #     patch enters the ViT as the conv bias b = patch_embed(0).
                    #   * noise: a fixed deterministic pixel vector (all dropped
                    #     patches identical) -> content-free random texture.
                    #   * dim: multiply pixels by 0.1 -> soft occlusion (10% kept).
                    #   * blackout_embed (blackout-2, v0) / dim_embed (dim-2) /
                    #     dim_embed_black (dim-3): occlude at the PATCH-EMBEDDING
                    #     level -- pixels untouched, but the patch_embed OUTPUT
                    #     rows of the non-selected patches are scaled by
                    #     embed_factor (0 -> exact 0 = blackout MINUS the conv
                    #     bias; 0.1 -> attenuate to 10%), and for dim-3 blended
                    #     toward the true-black-patch embedding. See
                    #     encode_all_patches.
                    if s.blackout_embed or s.dim_embed or s.dim_embed_black:
                        # Pixels are NOT modified here; the encoder scales the
                        # patch_embed output rows for the non-selected patches.
                        keep_rp_bo: torch.Tensor = _nonselected_mask(
                            px, alive_t
                        )  # (P_full,) bool
                        # blackout-2 uses factor 0; dim-2/dim-3 use _DIM_FACTOR.
                        embed_factor: float = 0.0 if s.blackout_embed else _DIM_FACTOR
                        # dim-3: blend dropped rows toward the true-black-patch
                        # embedding (computed once per encode from the processor's
                        # normalize stats) instead of toward the zero vector.
                        embed_black: Optional[torch.Tensor] = (  # (vit_hidden,)
                            black_patch_embedding(visual, ctx.img_mean, ctx.img_std)
                            if s.dim_embed_black
                            else None
                        )
                        with ctx.timer("vit_ms"):
                            hidden = encode_all_patches(
                                visual,
                                px.type(visual.dtype),
                                grid,
                                embed_keep=keep_rp_bo,
                                embed_factor=embed_factor,
                                embed_black=embed_black,
                            )
                    else:
                        px_bo: torch.Tensor  # (P, 1536)
                        if s.dim:
                            px_bo = dim_pixels(px, alive_t)
                        elif s.noise:
                            px_bo = noise_pixels(px, alive_t, ctx.img_mean, ctx.img_std)
                        else:
                            px_bo = blackout_pixels(px, alive_t)
                        with ctx.timer("vit_ms"):
                            hidden = encode_all_patches(
                                visual, px_bo.type(visual.dtype), grid
                            )
                    with ctx.timer("merge_ms"):
                        merged = merge_all_groups(hidden, grid, visual)
                    gt = int(grid[0, 0])
                    alive = np.ones((gt, Rk, Ck), dtype=bool)  # keep all tokens
                elif not bool(alive_t.any()):
                    # Fully-unselected scale: the sparse ViT can't run on 0
                    # kept tokens (cu_seqlens / rotary reshape to length 0).
                    merged = torch.zeros(  # (0, llm_hidden)
                        0,
                        ctx.llm_hidden,
                        device=ctx.device,
                        dtype=ctx.model_dtype,
                    )
                    # alive_t (not s.keep) -> works whether keep is a GPU tensor
                    # or numpy (np.asarray would choke on a CUDA tensor).
                    alive = alive_t.cpu().numpy()  # (L, Rk, Ck)
                else:
                    # (P_full,) bool. Qwen's own patchify (video_processing_
                    # qwen3_vl.py) emits raw patches in merge-group-contiguous
                    # flat order -- (t, gh, gw, ms_h, ms_w), i.e. each 2x2
                    # group's 4 sub-patches are 4 CONSECUTIVE rows -- not
                    # raster (t, grid_h, grid_w) order. So broadcasting a
                    # (grid_t, gh, gw) group mask to the raw-patch mask is a
                    # flat repeat, NOT a 2D raster upsample (repeat_interleave
                    # on dim=-2/-1 assumes the wrong layout and silently keeps
                    # the wrong raw patches -- see the 2026-07-05 fix in
                    # tests/eval/models/qwen35_prune/test_group_keep_equivalence.py).
                    keep_rp: torch.Tensor = alive_t.reshape(-1).repeat_interleave(4)
                    with ctx.timer("vit_ms"):
                        hidden = encode_kept_patches(  # (K, vit_hidden)
                            visual,
                            px.type(visual.dtype),
                            grid,
                            cast("torch.BoolTensor", keep_rp),
                        )
                    with ctx.timer("merge_ms"):
                        merged, _ = merge_alive_groups(hidden, alive_t, visual)
                    alive = alive_t.cpu().numpy()  # (L, Rk, Ck)
            merged_list.append(merged)
            alive_list.append(alive)
            scale_grids[i] = (Rk, Ck)
            finest_list[i] = s.finest
            scores_list.append(s.scores)

    return ScaleBundle(
        scale_grids=scale_grids,
        merged_list=merged_list,
        alive_list=alive_list,
        finest_list=finest_list,
        scores_list=scores_list,
    )
