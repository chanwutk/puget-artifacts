# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""GPU patchify for the multi-res encode loop (M1.4.0 Step 2).

The shared wrapper's per-scale encode (``Qwen35MultiRes._encode_specs``) spends
80-98% of its time in a single-threaded **CPU** path: a Python per-frame PIL
resize loop (``apply_resize_ops``) + the Qwen video processor rebuild
(``_build_inputs``). The actual GPU work (ViT + merge) is 2-17%.

This module moves resize + patchify onto the GPU:

  * :func:`frames_to_gpu`      -- PIL frames -> one ``(T, 3, H, W)`` GPU tensor
    in the [0, 255] domain (the domain the processor rescales from).
  * :func:`apply_resize_ops_gpu` -- the GPU twin of
    ``_multires_geom.apply_resize_ops``: ``F.interpolate`` (bilinear, antialias
    to match PIL as closely as possible) for ``resize`` and ``F.pad`` (black,
    top-left) for ``pad``. This is the ONLY step that differs numerically from
    the CPU path (torch bilinear != PIL bilinear -> tolerance, not bitwise).
  * :func:`build_pixels_gpu`   -- drives the **same** ``Qwen3VLVideoProcessor``
    with ``do_resize=False`` on the on-device tensor, so its convert_rgb +
    rescale + normalize + patchify (the delicate ``view``/``permute``/``reshape``
    layout) run unchanged on the GPU. Given identical input frames this is
    bit-identical to the CPU processor -- only the resize above drifts.

So we reuse the processor's exact patchify rather than reimplementing it. The
tolerance is confined to :func:`apply_resize_ops_gpu`.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image as _PILImage


def frames_to_gpu(
    pil_frames: "list[_PILImage.Image]", device: "Any", dtype: "Any" = torch.float32
) -> "torch.Tensor":  # (T, 3, H, W) in `dtype`, values in [0, 255]
    """Stack PIL frames into one GPU tensor in the raw [0, 255] domain.

    The processor's ``do_rescale`` (1/255) + ``do_normalize`` expect raw pixel
    values, so we keep [0, 255] here and let the processor rescale. RGB is
    forced so channel count matches (processor called with do_convert_rgb=False).

    ``dtype`` (default float32): pass ``torch.uint8`` to stage a compact resident
    tensor (~4x smaller) that the encode loop reuses across scales, casting each
    chunk to float only at resize time -- the ``resolution`` fast path. uint8 is
    lossless here (values are already 0-255 ints); the cast to float matches the
    old float32 stage bit-for-bit.
    """
    arr: "np.ndarray" = np.stack(  # (T, H, W, 3) uint8
        [np.asarray(f.convert("RGB"), dtype=np.uint8) for f in pil_frames]
    )
    t: "torch.Tensor" = torch.from_numpy(arr).to(device)  # (T, H, W, 3) uint8
    return t.permute(0, 3, 1, 2).contiguous().to(dtype)  # (T, 3, H, W) [0,255]


def apply_resize_ops_gpu(
    frames: "torch.Tensor",  # (T, 3, H, W) float [0,255]
    ops: "list[tuple[str, tuple[int, int]]]",
    pil_parity: "bool" = True,
) -> "torch.Tensor":  # (T, 3, H', W') float [0,255]
    """GPU twin of ``_multires_geom.apply_resize_ops``.

    ``("resize", (w, h))`` -> ``F.interpolate`` bilinear+antialias to ``(h, w)``;
    ``("pad", (w, h))`` -> black pad to ``(h, w)`` top-left (no-op if same size).
    antialias=True approximates PIL's bilinear-with-area-averaging on downscale
    (the common case here).

    ``pil_parity`` (default): round+clamp to the uint8 domain after each resize,
    matching PIL, which returns a uint8 image per op. Without it the GPU path
    stays float, so over a multi-resize recipe (e.g. AutoGaze's
    resize->pad->resize x4 scales) the *missing* intermediate uint8 rounding
    compounds into a visibly larger drift vs the CPU reference. Rounding per op
    keeps the GPU output within ~1 uint8 level of PIL.
    """
    x: "torch.Tensor" = frames  # (T, 3, H, W)
    for kind, (w, h) in ops:
        if kind == "resize":
            x = F.interpolate(
                x, size=(h, w), mode="bilinear", align_corners=False, antialias=True
            )
            if pil_parity:
                x = x.round().clamp_(0.0, 255.0)  # mimic PIL's per-op uint8 output
        elif kind == "pad":
            _, _, cur_h, cur_w = x.shape
            if (w, h) == (cur_w, cur_h):
                continue
            # F.pad last-dim-first: (left_W, right_W, top_H, bottom_H); black=0
            # in the [0,255] domain (matches the PIL new(mode,(w,h),color=0) pad).
            x = F.pad(x, (0, w - cur_w, 0, h - cur_h), value=0.0)
        else:
            raise ValueError(f"unknown resize op {kind!r} (want 'resize' | 'pad')")
    return x


def build_pixels_gpu(
    frames: "torch.Tensor",  # (T, 3, H, W) float [0,255], on GPU
    video_processor: "Any",
    device: "Any",
    px_out: "Optional[torch.Tensor]" = None,  # (P_total, feat) preallocated buffer
    patch_offset: "int" = 0,  # row in px_out to write this chunk's patches at
) -> "tuple[torch.Tensor, torch.Tensor]":
    """Patchify pre-resized on-device frames via the Qwen video processor.

    ``do_resize=False`` so the processor's own smart_resize is skipped (we did
    the resize in :func:`apply_resize_ops_gpu`); everything else (rescale,
    normalize, the patch view/permute/reshape) runs unchanged on ``device``.

    ``px_out`` (optional): a preallocated ``(P_total, feat)`` GPU buffer. When
    given, this chunk's ``P_c`` patches are copied **in place** into
    ``px_out[patch_offset : patch_offset + P_c]`` (a GPU->GPU copy) and the
    returned ``pixel_values`` is a *view* into that buffer -- so the chunked
    driver accumulates every chunk into one on-GPU tensor with **no host round
    trip**. (The processor still allocates its own per-chunk output internally;
    we copy that into the shared buffer -- there's no processor API to write
    straight into ours.) When ``None`` (default) the fresh processor output is
    returned -- the pure primitive contract used by tests / direct callers.

    Returns ``(pixel_values_videos, video_grid_thw)`` on ``device``.
    """
    out: "Any" = video_processor(
        videos=[frames],
        do_resize=False,
        do_convert_rgb=False,  # frames already RGB
        return_tensors="pt",
        device=device,
    )
    # The processor's device= kwarg moves pixel_values, but video_grid_thw (a
    # small metadata tensor) can stay on CPU -> a device mismatch downstream
    # (pos_embed indexing). Force both onto `device` (idempotent for pixels).
    grid: "torch.Tensor" = out["video_grid_thw"].to(device)  # (1, 3)
    pv: "torch.Tensor" = out["pixel_values_videos"].to(device)  # (P_c, feat)
    if px_out is not None:
        n: "int" = pv.shape[0]
        px_out[patch_offset : patch_offset + n].copy_(pv)  # GPU->GPU, no host bounce
        pv = px_out[patch_offset : patch_offset + n]  # view into the shared buffer
    return pv, grid


def build_pixels_gpu_chunked(
    frames: "list[_PILImage.Image] | torch.Tensor",
    ops: "list[tuple[str, tuple[int, int]]]",
    video_processor: "Any",
    device: "Any",
    chunk: "int" = 64,
    pil_parity: "bool" = True,
    timer: "Any" = None,
) -> "tuple[torch.Tensor, torch.Tensor]":
    """Streamed GPU resize+patchify: the memory-safe driver for the multi-res
    encode loop.

    ``frames`` is either a ``list[PIL.Image]`` (staged to GPU per chunk -- the
    ``resolution=None`` path where the source is only ever chunk-resident) or an
    already-resident ``(T, 3, H, W)`` uint8 GPU tensor (the ``resolution`` fast
    path: the caller staged the resolution-bounded frames ONCE, so here we just
    slice + cast each chunk, no re-upload). Same output either way.

    The naive path (:func:`frames_to_gpu` on ALL frames, then one
    :func:`apply_resize_ops_gpu` + :func:`build_pixels_gpu`) stages a dense
    ``(T, 3, H, W)`` float32 tensor on the GPU -- **~22.5 GB at 2560x1536 x 512
    frames** -- which raised the encode-side peak and CUDA-OOM'd the heaviest
    cells (qf_k04 / ag_g01 / ag_g02 at 4K x 512f, which fit on the CPU path).

    This processes frames in ``chunk``-sized batches: each chunk goes
    PIL -> GPU -> resize -> patchify independently. The output ``pixel_values``
    is **preallocated once on the GPU** and each chunk's patches are written into
    its slice in place (via :func:`build_pixels_gpu`'s ``px_out``), so the GPU
    only ever holds ONE chunk of raw+resized frames plus the output tensor it has
    to hold anyway -- no host round-trip. (An earlier version bounced each
    chunk's ``pixel_values`` to CPU and ``torch.cat`` + ``.to(device)`` at the
    end purely to cap the loop's peak, then moved the whole thing back to the GPU
    regardless; for the multi-scale AutoGaze recipes that GPU->host->GPU shuttle
    of large per-scale ``pixel_values`` dominated ``buildinputs_ms``.) The
    raw/resized frames are still chunked, so the row-11 OOM fix is preserved:
    peak = output ``px`` + one chunk's raw+resized working set.

    **Numerically identical** to the un-chunked GPU path: Qwen patchify pairs
    consecutive frames ``(f0, f1)`` (``temporal_patch_size=2``) and is otherwise
    per-frame independent, so with an even ``chunk`` the concatenated
    ``pixel_values`` is bit-identical to processing all frames at once. ``chunk``
    is forced even for exactly this reason.

    ``timer`` (optional): a ``key -> contextmanager`` callable (the eval
    wrapper passes its cuda-synced ``self.timer``). When given, the three
    internal steps accumulate into ``stage_ms`` / ``resize_ms`` / ``patchify_ms``
    (which sum to the caller's ``buildinputs_ms``), so the report can attribute
    the build cost. Defaults to a no-op, keeping the primitive timing-free.

    Returns ``(pixel_values_videos, video_grid_thw)`` on ``device`` -- the same
    contract as :func:`build_pixels_gpu`.
    """
    chunk = chunk - (chunk % 2) or 2  # even so (f0,f1) cube pairs never split
    # Optional per-step sub-timers (the eval wrapper injects its cuda-synced
    # ``self.timer``): split the build into stage (PIL->numpy->GPU of the
    # full-res source) / resize (GPU) / patchify (Qwen processor) so the report
    # can attribute ``buildinputs_ms``. Defaults to a no-op contextmanager so
    # the pure primitive stays timing-free for direct/test callers.
    _t: "Any" = (lambda _key: nullcontext()) if timer is None else timer
    resident: "bool" = isinstance(frames, torch.Tensor)  # pre-staged uint8 tensor?
    n_frames: "int" = frames.shape[0] if resident else len(frames)
    # Output buffer, preallocated on GPU on the first chunk (its feat dim, dtype,
    # and the constant (grid_h, grid_w) come from that chunk) and filled in place
    # per chunk -- no per-chunk .to("cpu") + final cat/.to(device).
    px: "Optional[torch.Tensor]" = None  # (P_total, feat) once allocated
    off: "int" = 0  # next free patch row in px
    grid_h: "int" = 0  # constant across chunks (same resize target every chunk)
    grid_w: "int" = 0
    for start in range(0, n_frames, chunk):
        with _t("stage_ms"):  # resident: slice+cast (cheap); PIL: upload the chunk
            if resident:
                fc: "torch.Tensor" = frames[start : start + chunk].float()  # (c,3,H,W)
            else:
                fc = frames_to_gpu(frames[start : start + chunk], device)  # (c,3,H,W)
        with _t("resize_ms"):  # GPU resize/pad to this scale's target dims
            rc: "torch.Tensor" = apply_resize_ops_gpu(
                fc, ops, pil_parity
            )  # (c,3,Hs,Ws)
        with _t("patchify_ms"):  # Qwen processor patchify (do_resize=False)
            if px is None:
                # First chunk: build fresh to learn (grid_h, grid_w, feat, dtype),
                # preallocate the whole output, then copy this chunk into it.
                pc: "torch.Tensor"  # (P_c, feat)
                gc: "torch.Tensor"  # (1, 3)
                pc, gc = build_pixels_gpu(rc, video_processor, device)
                grid_h, grid_w = int(gc[0, 1]), int(gc[0, 2])
                p_total: "int" = (
                    (n_frames // 2) * grid_h * grid_w
                )  # temporal_patch_size=2
                px = torch.empty(  # (P_total, feat) on GPU
                    p_total, pc.shape[1], device=device, dtype=pc.dtype
                )
                px[off : off + pc.shape[0]].copy_(pc)
                off += pc.shape[0]
                del pc
            else:
                # Later chunks: patchify writes straight into px (GPU->GPU copy).
                _, gc = build_pixels_gpu(
                    rc, video_processor, device, px_out=px, patch_offset=off
                )
                off += int(gc[0, 0]) * grid_h * grid_w  # grid_t * grid_h * grid_w
        del fc, rc
    assert px is not None and off == px.shape[0], (
        f"filled {off} patches != preallocated "
        f"{None if px is None else px.shape[0]}"
    )
    grid: "torch.Tensor" = torch.tensor(  # (1, 3): [grid_t, grid_h, grid_w]
        [[n_frames // 2, grid_h, grid_w]], dtype=torch.long, device=device
    )
    return px, grid
