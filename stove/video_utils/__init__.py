# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Video decoding utilities that reproduce the HF processor's file->input path exactly.

The public entry point is :func:`stove.video_utils.decode.decode`, a controlled video
decoder whose (frames, metadata) output, fed into ``processor.apply_chat_template``, yields
**byte-identical** model input to passing the video FILE path directly -- see that module's
docstring for the why + the reverse-engineered Qwen3VL contract.

:mod:`stove.video_utils.decode_decord` is a FASTER, "similar-not-identical" sibling that does frame
selection + resize inside decord (same ``_sample_indices`` + ``VideoMetadata``; only the decoded
pixels differ). Import it explicitly (``from stove.video_utils import decode_decord``) -- it is not
re-exported here because its ``decode`` / ``decode_with_geometry`` names collide with this module's.
"""

from __future__ import annotations

from stove.video_utils.decode import decode, decode_with_geometry, probe_native_hw

__all__ = ["decode", "decode_with_geometry", "probe_native_hw"]
