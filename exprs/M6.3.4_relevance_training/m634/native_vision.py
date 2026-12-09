# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Native-frame loading and the same frozen block-six boundary as the cache."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import cast, TYPE_CHECKING

import torch
from eval.models.multires.backends.m41.preprocess import vision_inputs_from_uint8
from PIL import Image
from stove.pruner import NaFlexVisionEncoder, NaFlexVisionInputs
from training.data.distill_dataset import _pruner_frames_uint8

from .cache import cache_payload_identity, CachePayloadIdentity
from .hash_utils import file_sha256
from .labels import LabelView

if TYPE_CHECKING:
    from precompute import _Context


def _load_producer() -> ModuleType:
    """Import this experiment's producer, not M4.1's same-named entrypoint.

    Returns:
        ModuleType: Exact neighboring cache producer under a unique module name.

    Raises:
        ImportError: The neighboring producer cannot be imported.
    """
    name: str = "m634._cache_producer"
    if name not in sys.modules:
        path: Path = Path(__file__).resolve().parents[1] / "precompute.py"
        spec: ModuleSpec | None = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load cache producer: {path}")
        module: ModuleType = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# Both standalone experiments define precompute.py. Never depend on sys.path
# ordering or overwrite the other experiment's module in sys.modules.
_producer: ModuleType = _load_producer()
_contexts: Callable[..., tuple[_Context, ...]] = _producer._contexts
_decode_frames_from_path: Callable[[_Context, Path], tuple[Image.Image, ...]] = (
    _producer._decode_frames_from_path
)
_M41_FRAME_BATCH_SIZE: int = _producer._M41_FRAME_BATCH_SIZE


class NativeVideoStore:
    """Read authenticated native frames from loose videos retained by the cache.

    Attributes:
        contexts (dict[str, _Context]): Native examples with exact source clocks.
        media_root (Path): SHA-named source videos, not feature tensors.
        identities (dict[str, CachePayloadIdentity]): Sources verified this process.
    """

    def __init__(self, labels: LabelView, roster_dir: Path, media_root: Path) -> None:
        """Bind native examples to the same roster used by half-res caching.

        Args:
            labels (LabelView): Authenticated mixed-view training labels.
            roster_dir (Path): Exact roster bound by the hybrid run plan.
            media_root (Path): Producer-owned loose video directory.

        Returns:
            None.
        """
        self.contexts: dict[str, _Context] = {
            context.example_id: context
            for context in _contexts(
                labels.bundle, roster_dir, labels.roster_manifest_sha256, labels.view
            )
            if context.spatial_view == "naflex_native_capped"
        }
        self.media_root: Path = media_root
        self.identities: dict[str, CachePayloadIdentity] = {}

    def get(self, example_id: str) -> torch.Tensor:
        """Decode exact selected frames and reproduce the producer's native resize.

        Hash each source once per loader process; cheap file-identity checks
        detect subsequent replacement. Loose files avoid decompressing a source
        tar archive for every shuffled question.

        Args:
            example_id (str): Native-view label identity.

        Returns:
            torch.Tensor: CPU uint8 frames ``(F,3,H,W)``, fitted to Patch16.

        Raises:
            RuntimeError: Source bytes, clock, or geometry differ from the roster.
        """
        context: _Context = self.contexts[example_id]
        source: Path = self.media_root / f"{context.media_sha256}.video"
        identity: CachePayloadIdentity = cache_payload_identity(source)
        expected_size: int | None = (
            context.media.file_size_bytes
            if context.media.kind == "file"
            else context.media.member_size_bytes
        )
        if identity.size_bytes != expected_size:
            raise RuntimeError(f"native video size differs: {source}")
        previous: CachePayloadIdentity | None = self.identities.get(
            context.media_sha256
        )
        if previous is None:
            if file_sha256(source) != context.media_sha256:
                raise RuntimeError(f"native video SHA-256 differs: {source}")
            self.identities[context.media_sha256] = identity
        elif identity != previous:
            raise RuntimeError(f"native video changed after verification: {source}")
        decoded: tuple[Image.Image, ...] = _decode_frames_from_path(context, source)
        height: int = context.fitted_frame_size[0]
        width: int = context.fitted_frame_size[1]
        fitted: list[Image.Image] = [
            frame.resize((width, height), Image.Resampling.BILINEAR)
            for frame in decoded
        ]
        frames: torch.Tensor = _pruner_frames_uint8(fitted, None)  # (F,H,W,3)
        if cache_payload_identity(source) != identity:
            raise RuntimeError(f"native video changed during decode: {source}")
        return frames.permute(0, 3, 1, 2).contiguous()  # (F,3,H,W)


def encode_native_vision(
    prefix: NaFlexVisionEncoder, frames: torch.Tensor
) -> torch.Tensor:
    """Run frozen blocks one through six with the cache producer's precision.

    Use ``no_grad``, not ``inference_mode``: the FP32 residual must remain a
    normal tensor because the trainable vision tail saves it for backward.
    Prefix weights live outside Trainer's model, optimizer, and checkpoints.

    Args:
        prefix (NaFlexVisionEncoder): Frozen, eval-mode block-six encoder.
        frames (torch.Tensor): Device uint8 frames ``(1,F,3,H,W)``.

    Returns:
        torch.Tensor: FP32 block-six residuals ``(1,F,P,H_hidden)``.

    Requirements:
        Microbatch is one; native frames are all-real Patch16 multiples. Prefix
        parameters are FP32 and share the input device. No torch.compile.
    """
    hidden: list[torch.Tensor] = []  # Each chunk: (F_chunk,P,H_hidden).
    with torch.no_grad(), torch.autocast(frames.device.type, dtype=torch.bfloat16):
        for chunk in frames[0].split(_M41_FRAME_BATCH_SIZE):
            inputs: NaFlexVisionInputs = cast(
                NaFlexVisionInputs, vision_inputs_from_uint8(chunk, "naflex")
            )
            hidden.append(prefix(inputs).hidden)
    return torch.cat(hidden, dim=0).unsqueeze(0)  # (1,F,P,H_hidden)
