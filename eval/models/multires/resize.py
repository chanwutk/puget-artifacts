# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from PIL import Image as _PILImage


def resize_pad_leader(
    frame: "_PILImage.Image",
    proc_w: "int",
    proc_h: "int",
    pad_w: "int",
    pad_h: "int",
) -> "_PILImage.Image":
    """Resize a frame to the Qwen processor pixel size, then black-pad to
    a multiple of the 448-px tile (top-left aligned)."""
    img: "_PILImage.Image" = frame.resize(
        (proc_w, proc_h), resample=_PILImage.Resampling.BILINEAR
    )
    if (pad_w, pad_h) == (proc_w, proc_h):
        return img
    canvas: "_PILImage.Image" = _PILImage.new(img.mode, (pad_w, pad_h), color=0)
    canvas.paste(img, (0, 0))
    return canvas


def apply_resize_ops(
    frame: "_PILImage.Image",
    ops: "list[tuple[str, tuple[int, int]]]",
) -> "_PILImage.Image":
    """Apply a ``ScaleSpec.resize_ops`` recipe to one frame.

    The generic form of :func:`resize_pad_leader` that the shared multi-res
    encode loop runs per scale. Ops applied in order:
      * ``("resize", (w, h))`` -- bilinear resize to ``(w, h)``.
      * ``("pad", (w, h))`` -- black canvas ``(w, h)``, paste top-left; a pad to
        the current size is a no-op (matches ``resize_pad_leader``).

    So ``resize_pad_leader(f, pw, ph, PW, PH).resize((sw, sh))`` is exactly
    ``apply_resize_ops(f, [("resize", (pw, ph)), ("pad", (PW, PH)),
    ("resize", (sw, sh))])`` -- output-identical (same bilinear + black
    top-left pad).
    """
    img: "_PILImage.Image" = frame
    for kind, (w, h) in ops:
        if kind == "resize":
            img = img.resize((w, h), resample=_PILImage.Resampling.BILINEAR)
        elif kind == "pad":
            if (w, h) == img.size:
                continue
            canvas: "_PILImage.Image" = _PILImage.new(img.mode, (w, h), color=0)
            canvas.paste(img, (0, 0))
            img = canvas
        else:
            raise ValueError(f"unknown resize op {kind!r} (want 'resize' | 'pad')")
    return img
