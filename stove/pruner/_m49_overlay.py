# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticate M4.9 DPO heads and live vision/text suffixes for deployment."""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast
from uuid import uuid4

import torch
from torch import nn

from ._backbones import (
    NaFlexVisionEncoder,
    NaFlexVisionTail,
    Siglip2TextEncoder,
    Siglip2TextTail,
)
from ._m41_overlay import (
    _canonical_head_state,
    file_sha256,
    head_state_sha256,
    inspect_m41_policy_overlay,
    load_authenticated_m41_head_overlay,
    M41_OVERLAY_GEOMETRY_CONTRACT,
    M41_POLICY_OVERLAY_SCHEMA_VERSION,
    M41PolicyOverlayMetadata,
    require_sha256,
)
from ._model import Pruner

# New payloads include every optimized subtree, never the frozen prefixes.
M49_POLICY_OVERLAY_SCHEMA_VERSION: str = "m723-m49-head-tails-overlay-v1"
# Preserve original vision indices and the text tail's local four-block indices.
_STATE_KEY: re.Pattern[str] = re.compile(
    r"(?:head\..+|vision_tail\.layers\.[67]\..+|"
    r"text_tail\.layers\.[0-3]\..+|text_tail\.final_layer_norm\.(?:weight|bias))"
)


@dataclass(frozen=True)
class M49PolicyOverlayMetadata:
    """Bind one complete head-and-tails policy to its pretrained AP winner.

    Attributes:
        schema_version (str): Exact head-and-tails payload schema.
        base_selection_sha256 (str): Authenticated pretrained best-AP selection.
        run_contract_sha256 (str): Producing DPO run-plan identity.
        geometry_contract (str): Unchanged half-resolution geometry.
        frame_pool (str): Exact frame-pair reduction, arithmetic mean.
        pruner_dropout (float): Training head dropout, exactly zero.
        vision_prefix_depth (int): Frozen cached vision cut, six.
        text_prefix_depth (int): Frozen SO400M text cut, twenty-three.
        text_total_depth (int): Full SO400M text depth, twenty-seven.
        policy_state_sha256 (str): Canonical digest of all optimized tensors.
    """

    schema_version: str
    base_selection_sha256: str
    run_contract_sha256: str
    geometry_contract: str
    frame_pool: str
    pruner_dropout: float
    vision_prefix_depth: int
    text_prefix_depth: int
    text_total_depth: int
    policy_state_sha256: str

    @property
    def base_export_contract_sha256(self) -> str:
        """Expose the base identity under the historical validation field name.

        Returns:
            str: Pretrained selection identity.
        """
        return self.base_selection_sha256

    @property
    def head_state_sha256(self) -> str:
        """Expose the complete policy digest under the historical result field.

        Returns:
            str: Digest covering the head and both live suffixes.
        """
        return self.policy_state_sha256


def _scope(head: nn.Module, vision_tail: nn.Module, text_tail: nn.Module) -> nn.Module:
    """Compose the three live subtrees without copying their tensors.

    Args:
        head (nn.Module): Pruner head.
        vision_tail (nn.Module): Vision blocks six and seven.
        text_tail (nn.Module): Four text blocks and final normalization.

    Returns:
        nn.Module: Canonically named complete optimized scope.
    """
    scope: nn.Module = nn.Module()
    scope.add_module("head", head)
    scope.add_module("vision_tail", vision_tail)
    scope.add_module("text_tail", text_tail)
    return scope


def _validate_state(state: dict[str, torch.Tensor]) -> None:
    """Reject frozen prefixes, unsupported dtypes, and absent live components.

    Args:
        state (dict[str, torch.Tensor]): Canonical optimized tensor mapping.

    Returns:
        None.

    Raises:
        RuntimeError: Tensor inventory, dtype, or layout violates the recipe.
    """
    required: tuple[str, ...] = (
        "head.",
        "vision_tail.layers.6.",
        "vision_tail.layers.7.",
        "text_tail.layers.0.",
        "text_tail.layers.1.",
        "text_tail.layers.2.",
        "text_tail.layers.3.",
        "text_tail.final_layer_norm.",
    )
    if any(not any(name.startswith(prefix) for name in state) for prefix in required):
        raise RuntimeError("M4.9 overlay lacks a required head or tail component")
    if any(
        _STATE_KEY.fullmatch(name) is None
        or tensor.dtype != torch.float32
        or tensor.layout != torch.strided
        for name, tensor in state.items()
    ):
        raise RuntimeError("M4.9 overlay tensor scope, dtype, or layout differs")


def _read(
    path: Path, value: object | None = None
) -> tuple[M49PolicyOverlayMetadata, dict[str, torch.Tensor]]:
    """Read and authenticate one head-and-tails payload.

    Args:
        path (Path): Regular overlay file.
        value (object | None): Already decoded payload, avoiding duplicate reads.

    Returns:
        tuple[M49PolicyOverlayMetadata, dict[str, torch.Tensor]]: Identity and
        canonical optimized states; tensor shapes depend on their parameter names.

    Raises:
        RuntimeError: Payload, recipe, or tensor digest differs.
    """
    if value is None:
        value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, dict) or set(value) != {"metadata", "policy_state"}:
        raise RuntimeError("M4.9 overlay payload fields differ")
    raw: object = value["metadata"]
    if not isinstance(raw, dict) or set(raw) != set(
        M49PolicyOverlayMetadata.__dataclass_fields__
    ):
        raise RuntimeError("M4.9 overlay metadata fields differ")
    try:
        metadata: M49PolicyOverlayMetadata = M49PolicyOverlayMetadata(
            **raw  # pyright: ignore[reportArgumentType]
        )
        if any(
            not isinstance(digest, str)
            for digest in (
                metadata.base_selection_sha256,
                metadata.run_contract_sha256,
                metadata.policy_state_sha256,
            )
        ):
            raise ValueError("overlay digests must be strings")
        require_sha256(metadata.base_selection_sha256, field="base_selection_sha256")
        require_sha256(metadata.run_contract_sha256, field="run_contract_sha256")
        require_sha256(metadata.policy_state_sha256, field="policy_state_sha256")
    except (TypeError, ValueError) as error:
        raise RuntimeError("M4.9 overlay identities differ") from error
    if (
        metadata.schema_version != M49_POLICY_OVERLAY_SCHEMA_VERSION
        or metadata.geometry_contract != M41_OVERLAY_GEOMETRY_CONTRACT
        or metadata.frame_pool != "mean"
        or isinstance(metadata.pruner_dropout, bool)
        or metadata.pruner_dropout != 0.0
        or type(metadata.vision_prefix_depth) is not int
        or metadata.vision_prefix_depth != 6
        or type(metadata.text_prefix_depth) is not int
        or metadata.text_prefix_depth != 23
        or type(metadata.text_total_depth) is not int
        or metadata.text_total_depth != 27
    ):
        raise RuntimeError("M4.9 overlay head-and-tails recipe differs")
    raw_state: object = value["policy_state"]
    if not isinstance(raw_state, dict) or any(
        not isinstance(name, str) or not isinstance(tensor, torch.Tensor)
        for name, tensor in raw_state.items()
    ):
        raise RuntimeError("M4.9 overlay state must map names to tensors")
    state: dict[str, torch.Tensor] = cast(dict[str, torch.Tensor], raw_state)
    _validate_state(state)
    if head_state_sha256(state) != metadata.policy_state_sha256:
        raise RuntimeError("M4.9 overlay policy-state digest differs")
    return metadata, state


def inspect_m49_policy_overlay(
    path: str | Path,
) -> M49PolicyOverlayMetadata | M41PolicyOverlayMetadata:
    """Authenticate current head-and-tails or historical head-only overlays.

    Args:
        path (str | Path): Overlay file.

    Returns:
        M49PolicyOverlayMetadata | M41PolicyOverlayMetadata: Verified identity.

    Raises:
        RuntimeError: Overlay format or its authenticated state is invalid.
    """
    requested: Path = Path(path)
    if requested.is_symlink() or not requested.is_file():
        raise RuntimeError("M4.9 overlay must be a regular non-symlink file")
    value: object = torch.load(requested, map_location="cpu", weights_only=True)
    if isinstance(value, dict) and isinstance(value.get("metadata"), dict):
        if value["metadata"].get("schema_version") == M41_POLICY_OVERLAY_SCHEMA_VERSION:
            return inspect_m41_policy_overlay(requested)
    metadata: M49PolicyOverlayMetadata
    metadata, _state = _read(requested, value)
    return metadata


def save_m49_policy_overlay(
    head: nn.Module,
    vision_tail: nn.Module,
    text_tail: nn.Module,
    path: str | Path,
    *,
    base_selection_sha256: str,
    run_contract_sha256: str,
) -> M49PolicyOverlayMetadata:
    """Atomically publish every optimized subtree with authenticated metadata.

    Args:
        head (nn.Module): Live pruner head, possibly checkpoint wrapped.
        vision_tail (nn.Module): Live original vision blocks six and seven.
        text_tail (nn.Module): Four live SO400M text blocks and final norm.
        path (str | Path): Overlay destination.
        base_selection_sha256 (str): Exact pretrained AP selection identity.
        run_contract_sha256 (str): Producing DPO run-plan identity.

    Returns:
        M49PolicyOverlayMetadata: Published complete policy identity.

    Raises:
        ValueError: Expected identities are malformed.
        RuntimeError: The optimized scope or dtype violates the recipe.
        OSError: Atomic publication fails.
    """
    scope: nn.Module = _scope(head, vision_tail, text_tail)
    if any(
        (isinstance(module, nn.Dropout) and module.p != 0.0)
        or (
            isinstance(getattr(module, "dropout", None), (float, int))
            and getattr(module, "dropout") != 0.0
        )
        for module in scope.modules()
    ):
        raise RuntimeError("M4.9 overlay policy dropout must be zero")
    state: dict[str, torch.Tensor] = _canonical_head_state(scope)
    _validate_state(state)
    metadata: M49PolicyOverlayMetadata = M49PolicyOverlayMetadata(
        M49_POLICY_OVERLAY_SCHEMA_VERSION,
        require_sha256(base_selection_sha256, field="base_selection_sha256"),
        require_sha256(run_contract_sha256, field="run_contract_sha256"),
        M41_OVERLAY_GEOMETRY_CONTRACT,
        "mean",
        0.0,
        6,
        23,
        27,
        head_state_sha256(state),
    )
    destination: Path = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        torch.save({"metadata": asdict(metadata), "policy_state": state}, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return metadata


def load_authenticated_m49_policy_overlay(
    model: Pruner,
    path: str | Path,
    *,
    expected_file_sha256: str,
    expected_base_selection_sha256: str,
    expected_run_contract_sha256: str,
) -> M49PolicyOverlayMetadata | M41PolicyOverlayMetadata:
    """Apply the complete optimized scope to a raw reconstructed M4.9 model.

    Historical head-only overlays retain their original strict loader. New
    payloads authenticate their cuts and complete live key/shape/dtype coverage
    before loading any tensors, preserving all cached-prefix weights.

    Args:
        model (Pruner): Raw full-tower M4.9 model initialized from Stage-1.
        path (str | Path): Absolute regular overlay path.
        expected_file_sha256 (str): Exact payload file identity.
        expected_base_selection_sha256 (str): Pretrained best-AP selection.
        expected_run_contract_sha256 (str): Producing DPO plan identity.

    Returns:
        M49PolicyOverlayMetadata | M41PolicyOverlayMetadata: Applied identity.

    Raises:
        RuntimeError: File identity, topology, recipe, or dtype differs.
        ValueError: An expected identity is malformed.
    """
    requested: Path = Path(path)
    if not requested.is_absolute() or requested.is_symlink() or not requested.is_file():
        raise RuntimeError("M4.9 overlay must be an absolute regular non-symlink file")
    require_sha256(expected_file_sha256, field="expected_file_sha256")
    require_sha256(
        expected_base_selection_sha256, field="expected_base_selection_sha256"
    )
    require_sha256(expected_run_contract_sha256, field="expected_run_contract_sha256")
    if file_sha256(requested) != expected_file_sha256:
        raise RuntimeError("M4.9 overlay SHA-256 mismatch")
    value: object = torch.load(requested, map_location="cpu", weights_only=True)
    if (
        isinstance(value, dict)
        and isinstance(value.get("metadata"), dict)
        and value["metadata"].get("schema_version") == M41_POLICY_OVERLAY_SCHEMA_VERSION
    ):
        return load_authenticated_m41_head_overlay(
            model.head,
            requested,
            expected_file_sha256=expected_file_sha256,
            expected_base_export_contract_sha256=expected_base_selection_sha256,
            expected_run_contract_sha256=expected_run_contract_sha256,
            expected_pruner_dropout=0.0,
        )
    metadata: M49PolicyOverlayMetadata
    state: dict[str, torch.Tensor]
    metadata, state = _read(requested, value)
    if metadata.base_selection_sha256 != expected_base_selection_sha256:
        raise RuntimeError("M4.9 overlay base selection mismatch")
    if metadata.run_contract_sha256 != expected_run_contract_sha256:
        raise RuntimeError("M4.9 overlay run contract mismatch")
    if not isinstance(model.vision_encoder, NaFlexVisionEncoder) or not isinstance(
        model.text_encoder, Siglip2TextEncoder
    ):
        raise RuntimeError("M4.9 overlay requires full native vision and text encoders")
    text_layers: object = getattr(model.text_encoder.encoder, "layers", None)
    if not isinstance(text_layers, nn.ModuleList) or len(text_layers) != 27:
        raise RuntimeError("M4.9 overlay requires the full 27-layer SO400M text tower")
    scope: nn.Module = _scope(
        model.head,
        NaFlexVisionTail(model.vision_encoder),
        Siglip2TextTail(model.text_encoder),
    )
    live: dict[str, torch.Tensor] = _canonical_head_state(scope)
    if set(state) != set(live):
        raise RuntimeError("M4.9 overlay tensor keys mismatch")
    if any(
        state[name].shape != tensor.shape or state[name].dtype != tensor.dtype
        for name, tensor in live.items()
    ):
        raise RuntimeError("M4.9 overlay tensor metadata mismatch")
    if file_sha256(requested) != expected_file_sha256:
        raise RuntimeError("M4.9 overlay changed while being loaded")
    scope.load_state_dict(state, strict=True)
    return metadata
