# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticate the exact ordered RGB evidence seen by temporal policies."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence

from PIL import Image

# Domain-separate this digest from ordinary file hashes and future encodings.
_DECODED_RGB_DOMAIN: bytes = b"m4.4-decoded-rgb-v1\0"


def decoded_rgb_sha256(frames: Sequence[Image.Image]) -> str:
    """Hash ordered decoded RGB pixels with unambiguous shape boundaries.

    The digest intentionally covers the evidence after video decoding rather
    than the source container bytes. This catches decoder, frame-selection,
    frame-directory conversion, and media drift while remaining independent of
    temporary MP4 filenames.

    Args:
        frames (Sequence[Image.Image]): Nonempty ordered RGB PIL frames.

    Returns:
        str: Lowercase SHA-256 over the schema, count, shapes, and pixel bytes.

    Raises:
        TypeError: If an element is not a PIL image.
        ValueError: If the sequence is empty or a frame is not RGB.
    """
    if not frames:
        raise ValueError("decoded RGB evidence must contain at least one frame")
    digest: hashlib._Hash = hashlib.sha256()  # type: ignore[attr-defined]
    digest.update(_DECODED_RGB_DOMAIN)
    digest.update(struct.pack(">Q", len(frames)))
    for index, frame in enumerate(frames):
        if not isinstance(frame, Image.Image):
            raise TypeError(f"frame {index} is not a PIL image")
        if frame.mode != "RGB":
            raise ValueError(f"frame {index} must use RGB mode, got {frame.mode!r}")
        width: int
        height: int
        width, height = frame.size
        pixels: bytes = frame.tobytes()
        digest.update(struct.pack(">QQQ", width, height, len(pixels)))
        digest.update(pixels)
    return str(digest.hexdigest())


__all__: list[str] = ["decoded_rgb_sha256"]
