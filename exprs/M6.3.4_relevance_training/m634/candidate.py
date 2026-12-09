# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticated M6.3.1 candidate loading with frozen-cache tower boundary."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import cast

import torch
from safetensors.torch import load_file
from stove.pruner import load_pruner_export, LoadedPrunerExport
from stove.pruner._backbones import NaFlexVisionEncoder, NaFlexVisionTail
from stove.temporal_pruner import (
    AddbackCadence,
    build_m41_temporal_pruner,
    EncodedText,
    EveryLayerAddbackTrainingPruner,
    M41SpatialPrunerAdapter,
    OneTimeAddbackTrainingPruner,
    SpatialEncoding,
    TemporalPrunerBatch,
)
from stove.temporal_pruner._m41 import M41SpatialCore
from torch import nn

from .schema import Architecture, SourceKind

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
M631_ROOT: Path = REPO_ROOT / "exprs" / "M6.3.1_weight_transfer"
if str(M631_ROOT) not in sys.path:
    sys.path.insert(0, str(M631_ROOT))
from m631 import (  # noqa: E402
    authenticate_published_candidate,
    M41_CONTRACT_SHA256,
    M41_WEIGHTS_SHA256,
    SourceIdentity,
)
from m631.source import LoadedM49Source  # noqa: E402


class CachedM41SpatialPrunerAdapter(M41SpatialPrunerAdapter):
    """Reuse M4.1 spatial blocks with cached prefixes and optional live vision.

    This adapter preserves every transfer-compatible module name. Only
    ``encode_vision`` and ``encode_text`` change: their batch tensors are
    authenticated cache outputs, never raw tower inputs. The default vision
    cache is post-block-eight BF16. The opt-in block-six cache is FP32; original
    blocks seven/eight run once before the historical BF16 boundary. Frozen text
    residuals are also FP32. Prompt/query and patch/Q-Former paths stay live.

    Attributes:
        vision_encoder (nn.Module): Inert identity or original live vision tail.
        text_encoder (nn.Module): Inert identity for the cached text prefix.
        head (M41SpatialCore): Inherited trainable spatial prompt/patch core.
        vision_prefix_depth (int): Frozen cache cut, six or eight.
        hidden_size (int): Inherited spatial width, 768 in production.
        depth (int): Inherited spatial-core depth.
        assume_no_patch_padding (bool): Authenticated unmasked spatial PSA flag.
    """

    def __init__(
        self, source: M41SpatialPrunerAdapter, *, vision_prefix_depth: int = 8
    ) -> None:
        """Share one strictly loaded adapter's registered modules.

        Args:
            source (M41SpatialPrunerAdapter): Loaded M6.3.1 adapter.
            vision_prefix_depth (int): Keyword-only frozen cache depth; eight
                preserves v1, while six keeps original blocks seven/eight live.

        Returns:
            None.

        Raises:
            ValueError: The requested cache cut is unsupported.
            TypeError: The six-block path lacks the original NaFlex encoder.
        """
        nn.Module.__init__(self)
        if vision_prefix_depth not in (6, 8):
            raise ValueError("vision prefix depth must be six or eight")
        # Frozen outputs are authenticated inputs: retain only an opted-in live
        # suffix, never the multi-GB embeddings/prefix weights.
        self.vision_encoder: nn.Module = nn.Identity()
        if vision_prefix_depth == 6:
            if not isinstance(source.vision_encoder, NaFlexVisionEncoder):
                raise TypeError("live vision tail requires the original NaFlex encoder")
            self.vision_encoder = NaFlexVisionTail(source.vision_encoder)
        self.text_encoder: nn.Module = nn.Identity()
        self.head: M41SpatialCore = source.head
        self.vision_prefix_depth: int = vision_prefix_depth
        self.hidden_size: int = source.hidden_size
        self.depth: int = source.depth
        self.assume_no_patch_padding: bool = source.assume_no_patch_padding

    def encode_vision(self, batch: TemporalPrunerBatch) -> SpatialEncoding:
        """Complete cached vision once for both original/refined patch streams.

        Args:
            batch (TemporalPrunerBatch): Cached patches plus exact patch mask.

        Returns:
            SpatialEncoding: Shared BF16 original/initial refined features.

        Requirements:
            ``vision_inputs`` is authenticated with shape ``(B,F,P,768)``;
            block-eight caches are BF16 and block-six prefix caches are FP32,
            matching ``patch_mask`` on ``(B,F,P)``. Every padded patch vector
            is exact zero, and the cache tensor and mask share one device.
            The six-block live path requires real patches in every frame; the
            CPU collator authenticates the production all-real-patch fast path.

        """
        hidden: torch.Tensor = batch.vision_inputs  # (B,F,P,768)
        if isinstance(self.vision_encoder, NaFlexVisionTail):
            live_hidden: torch.Tensor = self.vision_encoder(  # (B*F,P,H)
                hidden.flatten(0, 1), batch.patch_mask.flatten(0, 1)
            )
            # Match the old fully frozen block-eight cache boundary exactly;
            # storing the block-six residual in BF16 would round too early.
            hidden = live_hidden.reshape_as(hidden).to(torch.bfloat16)  # (B,F,P,H)
        return SpatialEncoding(original_patches=hidden, refined_patches=hidden)

    def train(self, mode: bool = True) -> CachedM41SpatialPrunerAdapter:
        """Train the retained vision tail while keeping inert cache towers frozen.

        Args:
            mode (bool): Whether live adapter paths enter training mode.

        Returns:
            CachedM41SpatialPrunerAdapter: This adapter after applying the mode.
        """
        nn.Module.train(self, mode)
        self.text_encoder.eval()
        if self.vision_prefix_depth == 8:
            self.vision_encoder.eval()
        return self

    def encode_text(self, batch: TemporalPrunerBatch) -> EncodedText:
        """Interpret ``text_inputs`` as cached frozen-prefix features.

        Args:
            batch (TemporalPrunerBatch): Cached text features and token mask.

        Returns:
            EncodedText: Frozen prefix states and exact real-token mask.

        Requirements:
            ``text_inputs`` is authenticated FP32 with shape ``(B,T,H_text)``;
            H_text is 768 for v1 and 1152 for text-SO400M.
            ``text_attention_mask`` is present, boolean, and shaped ``(B,T)``.
            Every padded token vector is exact zero, and both tensors share one
            device. The model-owned text tail consumes these states exactly
            once before either question-query path.

        """
        hidden: torch.Tensor = batch.text_inputs  # (B,T,H_text)
        mask: torch.Tensor = cast(torch.Tensor, batch.text_attention_mask)  # (B,T)
        return EncodedText(hidden=hidden, attention_mask=mask)


def load_initialized_candidate(
    candidate_dir: Path,
    *,
    expected_directory_sha256: str,
    m41_export_dir: Path,
    expected_m41_contract_sha256: str,
    architecture: Architecture,
    device: torch.device,
    assume_no_patch_padding: bool = False,
    source_kind: SourceKind = "m41",
    vision_prefix_depth: int = 8,
) -> OneTimeAddbackTrainingPruner | EveryLayerAddbackTrainingPruner:
    """Authenticate, construct, strictly load, and cache-adapt one candidate.

    Args:
        candidate_dir (Path): Immutable M6.3.1 initialized export.
        expected_directory_sha256 (str): Exact M6.3.1 directory identity.
        m41_export_dir (Path): M4.1 export or authenticated M4.9 source wrapper;
            the legacy argument name preserves existing launch files.
        expected_m41_contract_sha256 (str): Exact source wrapper/contract digest.
        architecture (Architecture): Expected add-back cadence.
        device (torch.device): Runtime device.
        assume_no_patch_padding (bool): Enable Flash spatial self-attention;
            callers must verify all-real patches in the CPU collator.
        source_kind (SourceKind): Inherited architecture; defaults to v1.
        vision_prefix_depth (int): Frozen vision cache cut. Eight preserves the
            original path; six trains the inherited final two vision blocks.

    Returns:
        OneTimeAddbackTrainingPruner | EveryLayerAddbackTrainingPruner: Strict
            cache-adapted training model.

    Raises:
        RuntimeError: Artifact identity, schema, source, or completion differs.
        ValueError: The requested vision cache depth is unsupported.
    """
    if vision_prefix_depth not in (6, 8):
        raise ValueError("vision prefix depth must be six or eight")
    source_identity: SourceIdentity | None = None
    loaded_source: LoadedPrunerExport | LoadedM49Source
    if source_kind == "m41":
        if expected_m41_contract_sha256 != M41_CONTRACT_SHA256:
            raise RuntimeError("M4.1 contract differs from the fixed M6.3.1 source")
        loaded_source = load_pruner_export(
            m41_export_dir,
            expected_contract_sha256=expected_m41_contract_sha256,
        )
    elif source_kind == "m49_text_so400m":
        from m631.source import load_source_export

        loaded_m49: LoadedM49Source = load_source_export(
            m41_export_dir,
            expected_contract_sha256=expected_m41_contract_sha256,
        )
        if loaded_m49.identity.source_kind != source_kind:
            raise RuntimeError("initialized candidate source architecture differs")
        loaded_source = loaded_m49
        source_identity = loaded_m49.identity
        del loaded_m49
    else:
        raise RuntimeError("unsupported initialized candidate source")
    cadence: AddbackCadence = AddbackCadence(architecture)
    model: OneTimeAddbackTrainingPruner | EveryLayerAddbackTrainingPruner = (
        build_m41_temporal_pruner(loaded_source.model, cadence)
    )
    authenticate_published_candidate(
        candidate_dir,
        candidate=architecture,
        expected_directory_sha256=expected_directory_sha256,
        expected_source_contract_sha256=expected_m41_contract_sha256,
        expected_source_weights_sha256=(
            source_identity.weights_sha256
            if source_identity is not None
            else M41_WEIGHTS_SHA256
        ),
        expected_source_tensor_count=len(loaded_source.model.state_dict()),
        source=source_identity,
    )
    model_path: Path = candidate_dir / "model.safetensors"
    # Load into the CPU model on CPU.  Loading the complete initialized export
    # onto CUDA first would retain every frozen tower tensor on device while
    # ``load_state_dict`` copied it back to CPU, then allocate the live
    # tower-free candidate on CUDA a second time below.
    state: dict[str, torch.Tensor] = load_file(model_path, device="cpu")
    model.load_state_dict(state, strict=True)
    base: M41SpatialPrunerAdapter = cast(M41SpatialPrunerAdapter, model.adapter)
    model.adapter = CachedM41SpatialPrunerAdapter(
        base, vision_prefix_depth=vision_prefix_depth
    )
    model.adapter.assume_no_patch_padding = assume_no_patch_padding
    # Release the strict-load payload and both full tower-owning source models
    # before the one intentional device transfer of the cached candidate.
    del state
    del base
    del loaded_source
    model.adapter.vision_encoder.requires_grad_(vision_prefix_depth == 6)
    model.adapter.vision_encoder.train(vision_prefix_depth == 6)
    model.adapter.text_encoder.requires_grad_(False)
    model.adapter.text_encoder.eval()
    prepare_candidate_for_training(model, device=device)
    return model


def prepare_candidate_for_training(model: nn.Module, *, device: torch.device) -> None:
    """Move a candidate while retaining an FP32 AdamW optimization surface.

    M6.3 follows M4.1: vision cache activations and autocast kernels are BF16,
    while the internal text-prefix residual, parameters, gradients, AdamW
    moments, and checkpoints remain FP32. A
    blanket BF16 module cast makes the inherited ``5e-6`` updates smaller than
    one representable step near common initial values such as ``1.0`` and
    ``0.5``.  Converting here also normalizes inherited BF16 export parameters
    and newly allocated FP32 temporal parameters to one auditable dtype.

    Args:
        model (nn.Module): Strictly loaded candidate to prepare in place.
        device (torch.device): Runtime training device.

    Returns:
        None.

    Raises:
        RuntimeError: A trainable floating parameter is not FP32 after transfer.
    """
    model.to(device=device, dtype=torch.float32)
    non_fp32: list[str] = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and parameter.is_floating_point()
        and parameter.dtype != torch.float32
    ]
    if non_fp32:
        raise RuntimeError(
            f"training candidate has non-FP32 trainable parameters: {non_fp32}"
        )


def load_frozen_vision_prefix(
    export_dir: Path,
    *,
    expected_contract_sha256: str,
    device: torch.device,
) -> NaFlexVisionEncoder:
    """Load source blocks one through six separately from trainable checkpoints.

    The same authenticated M4.9/M4.1 source also produced the half-res cache.
    Load on CPU and discard unused source modules before moving the prefix to
    CUDA. This is a startup-only load, not another full-model forward pass.

    Args:
        export_dir (Path): Source export bound by the run plan.
        expected_contract_sha256 (str): Exact source contract digest.
        device (torch.device): Rank-local training device.

    Returns:
        NaFlexVisionEncoder: Frozen FP32, eval-mode block-six encoder.

    Raises:
        RuntimeError: Source does not have the expected eight-block NaFlex tower.
    """
    from m631.source import load_source_export

    loaded: LoadedM49Source = load_source_export(
        export_dir, expected_contract_sha256=expected_contract_sha256
    )
    prefix: nn.Module = loaded.model.vision_encoder
    if (
        not isinstance(prefix, NaFlexVisionEncoder)
        or prefix.depth != 8
        or len(prefix.layers) != 8
        or prefix.post_layernorm is not None
    ):
        raise RuntimeError(
            "native online vision requires the eight-block NaFlex source"
        )
    prefix.layers = prefix.layers[:6]
    prefix.depth = 6
    prefix.requires_grad_(False)
    prefix.eval()
    del loaded
    prefix.to(device=device, dtype=torch.float32)
    return prefix
