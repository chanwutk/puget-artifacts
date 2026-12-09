# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticated wire format for M4.1 head-only policy overlays.

The codec is deliberately independent of both the M2.4 trainer and the
multi-resolution inference wrapper.  Training and deployment therefore share
one exact metadata, tensor-digest, save, and load implementation without
creating an experiment-to-eval import cycle.
"""

from __future__ import annotations

import hmac
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import cast, Protocol
from uuid import uuid4

import torch
from torch import nn

# Standalone head overlays cannot be mistaken for an M1.8 checkpoint or a
# complete M4.1 export.
M41_POLICY_OVERLAY_SCHEMA_VERSION: str = "m2.4-m41-naflex-head-overlay-v1"
# Geometry is part of the overlay wire identity, so its value belongs beside
# the codec rather than in either of its training/deployment consumers.
M41_OVERLAY_GEOMETRY_CONTRACT: str = "gpu_stretch256_half_v2"
# Fixed-batch scoring is part of the M4.1 deployment identity. Keep this in the
# neutral pruner contract module so experiment launchers never import the eval
# backend merely to discover the wire value.
M41_BATCHING_CONTRACT: str = "h200_surveyed_fixed_v1"
_M41_BACKEND: str = "m41_naflex"
_M41_HEAD_SCOPE: str = "head"
_M41_FRAME_POOL: str = "mean"
_SHA256_HEX_LENGTH: int = 64
_SHA256_RE: re.Pattern[str] = re.compile(r"[0-9a-f]{64}")


class _Sha256Digest(Protocol):
    """Describe the two hashlib operations used by streaming digest helpers."""

    def update(self, data: bytes, /) -> None:
        """Incorporate bytes into the digest.

        Args:
            data (bytes): Next byte span.

        Returns:
            None.
        """
        ...

    def hexdigest(self) -> str:
        """Return the finalized lowercase hexadecimal digest.

        Returns:
            str: SHA-256 hexadecimal digest.
        """
        ...


@dataclass(frozen=True, slots=True)
class M41PolicyOverlayMetadata:
    """Describe the immutable identity of one M4.1 head overlay.

    Attributes:
        schema_version (str): Versioned overlay wire format.
        backend (str): Explicit ``m41_naflex`` backend identity.
        base_export_contract_sha256 (str): Authenticated immutable base export.
        run_contract_sha256 (str): Canonical training-contract digest.
        geometry_contract (str): Whole-frame deployment geometry revision.
        head_scope (str): Trainable component; fixed to ``head``.
        frame_pool (str): Temporal reduction; fixed to arithmetic ``mean``.
        pruner_dropout (float): Live head dropout probability used in training.
        head_state_sha256 (str): Canonical name/shape/dtype/content digest.
    """

    schema_version: str
    backend: str
    base_export_contract_sha256: str
    run_contract_sha256: str
    geometry_contract: str
    head_scope: str
    frame_pool: str
    pruner_dropout: float
    head_state_sha256: str


def canonical_contract_sha256(contract: Mapping[str, object]) -> str:
    """Hash a JSON training contract with stable compact serialization.

    Args:
        contract (Mapping[str, object]): JSON-compatible training contract.

    Returns:
        str: Lowercase SHA-256 hexadecimal digest.

    Raises:
        TypeError: The contract contains a non-JSON value.
        ValueError: The contract contains NaN or infinity.
    """
    encoded: bytes = json.dumps(
        contract,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def file_sha256(path: str | Path) -> str:
    """Hash a file without reading the complete payload into memory.

    Args:
        path (str | Path): File to hash.

    Returns:
        str: Lowercase SHA-256 hexadecimal digest.

    Raises:
        OSError: The file cannot be read.
    """
    digest: _Sha256Digest = sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk: bytes = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def require_sha256(value: str, *, field: str) -> str:
    """Validate one lowercase SHA-256 identity.

    Args:
        value (str): Candidate hexadecimal digest.
        field (str): Field name used in diagnostics.

    Returns:
        str: Validated digest.

    Raises:
        ValueError: The value is not 64 lowercase hexadecimal characters.
    """
    if len(value) != _SHA256_HEX_LENGTH or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


def _canonical_state_name(name: str) -> str:
    """Remove activation-checkpoint wrapper segments from a tensor name.

    Args:
        name (str): Raw state-dictionary key.

    Returns:
        str: Stable public key for the underlying head module.
    """
    canonical: str = name.replace("._checkpoint_wrapped_module.", ".")
    return canonical.removeprefix("_checkpoint_wrapped_module.")


def _canonical_head_state(head: nn.Module) -> dict[str, torch.Tensor]:
    """Copy a head state dictionary to canonical CPU tensors.

    Args:
        head (nn.Module): Live possibly checkpoint-wrapped head.

    Returns:
        dict[str, torch.Tensor]: Canonically named detached CPU tensors.

    Raises:
        RuntimeError: Wrapper removal creates a duplicate public key.
    """
    state: dict[str, torch.Tensor] = {}
    raw_name: str
    raw_tensor: torch.Tensor
    for raw_name, raw_tensor in head.state_dict().items():
        name: str = _canonical_state_name(raw_name)
        if name in state:
            raise RuntimeError(f"duplicate canonical head tensor: {name}")
        state[name] = raw_tensor.detach().cpu().contiguous()
    if not state:
        raise RuntimeError("M4.1 head state must not be empty")
    return state


def head_state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Hash canonical head tensors by name, dtype, shape, and content.

    Args:
        state (Mapping[str, torch.Tensor]): Canonically named dense tensors.

    Returns:
        str: Lowercase SHA-256 hexadecimal digest.

    Raises:
        RuntimeError: A tensor is sparse or a name is invalid.
    """
    digest: _Sha256Digest = sha256()
    name: str
    tensor: torch.Tensor
    for name, tensor in sorted(state.items()):
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise RuntimeError("head state must map strings to tensors")
        if tensor.layout != torch.strided:
            raise RuntimeError("head overlay supports dense strided tensors only")
        contiguous: torch.Tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(contiguous.dtype).encode("utf-8"))
        digest.update(str(tuple(contiguous.shape)).encode("utf-8"))
        digest.update(contiguous.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _metadata_payload(metadata: M41PolicyOverlayMetadata) -> dict[str, object]:
    """Convert overlay metadata to a torch-serialization-safe mapping.

    Args:
        metadata (M41PolicyOverlayMetadata): Validated metadata.

    Returns:
        dict[str, object]: Primitive metadata payload.
    """
    return {
        "schema_version": metadata.schema_version,
        "backend": metadata.backend,
        "base_export_contract_sha256": metadata.base_export_contract_sha256,
        "run_contract_sha256": metadata.run_contract_sha256,
        "geometry_contract": metadata.geometry_contract,
        "head_scope": metadata.head_scope,
        "frame_pool": metadata.frame_pool,
        "pruner_dropout": metadata.pruner_dropout,
        "head_state_sha256": metadata.head_state_sha256,
    }


def _parse_metadata(value: object) -> M41PolicyOverlayMetadata:
    """Parse and strictly validate overlay metadata.

    Args:
        value (object): Candidate serialized mapping.

    Returns:
        M41PolicyOverlayMetadata: Validated immutable identity.

    Raises:
        RuntimeError: Fields, values, or identities are invalid.
    """
    expected_fields: set[str] = {
        "schema_version",
        "backend",
        "base_export_contract_sha256",
        "run_contract_sha256",
        "geometry_contract",
        "head_scope",
        "frame_pool",
        "pruner_dropout",
        "head_state_sha256",
    }
    if not isinstance(value, dict) or set(value) != expected_fields:
        raise RuntimeError("M4.1 policy overlay metadata fields are invalid")
    raw: dict[object, object] = cast(dict[object, object], value)
    dropout: object = raw["pruner_dropout"]
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
        raise RuntimeError("M4.1 policy overlay dropout is invalid")
    try:
        metadata: M41PolicyOverlayMetadata = M41PolicyOverlayMetadata(
            schema_version=str(raw["schema_version"]),
            backend=str(raw["backend"]),
            base_export_contract_sha256=require_sha256(
                str(raw["base_export_contract_sha256"]),
                field="base_export_contract_sha256",
            ),
            run_contract_sha256=require_sha256(
                str(raw["run_contract_sha256"]), field="run_contract_sha256"
            ),
            geometry_contract=str(raw["geometry_contract"]),
            head_scope=str(raw["head_scope"]),
            frame_pool=str(raw["frame_pool"]),
            pruner_dropout=float(dropout),
            head_state_sha256=require_sha256(
                str(raw["head_state_sha256"]), field="head_state_sha256"
            ),
        )
    except ValueError as error:
        raise RuntimeError("M4.1 policy overlay digest is invalid") from error
    if (
        metadata.schema_version != M41_POLICY_OVERLAY_SCHEMA_VERSION
        or metadata.backend != _M41_BACKEND
        or metadata.geometry_contract != M41_OVERLAY_GEOMETRY_CONTRACT
        or metadata.head_scope != _M41_HEAD_SCOPE
        or metadata.frame_pool != _M41_FRAME_POOL
        or not 0.0 <= metadata.pruner_dropout <= 1.0
    ):
        raise RuntimeError("M4.1 policy overlay contract is unsupported")
    return metadata


def _read_overlay(
    path: str | Path,
) -> tuple[M41PolicyOverlayMetadata, dict[str, torch.Tensor]]:
    """Read and authenticate one head-overlay payload.

    Args:
        path (str | Path): Serialized ``policy.pt`` path.

    Returns:
        tuple[M41PolicyOverlayMetadata, dict[str, torch.Tensor]]: Metadata and
        canonical head tensors.

    Raises:
        RuntimeError: The payload is unreadable, malformed, or tampered.
    """
    overlay_path: Path = Path(path)
    try:
        value: object = torch.load(overlay_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            f"cannot load M4.1 policy overlay: {overlay_path}"
        ) from error
    if not isinstance(value, dict) or set(value) != {"metadata", "head_state"}:
        raise RuntimeError("M4.1 policy overlay payload fields are invalid")
    payload: dict[object, object] = cast(dict[object, object], value)
    metadata: M41PolicyOverlayMetadata = _parse_metadata(payload["metadata"])
    raw_state: object = payload["head_state"]
    if not isinstance(raw_state, dict):
        raise RuntimeError("M4.1 policy overlay head_state must be a mapping")
    state: dict[str, torch.Tensor] = {}
    raw_name: object
    raw_tensor: object
    for raw_name, raw_tensor in raw_state.items():
        if not isinstance(raw_name, str) or not isinstance(raw_tensor, torch.Tensor):
            raise RuntimeError("M4.1 head_state must map strings to tensors")
        name: str = _canonical_state_name(raw_name)
        if name in state:
            raise RuntimeError(f"duplicate canonical head tensor: {name}")
        state[name] = raw_tensor.detach().cpu().contiguous()
    if head_state_sha256(state) != metadata.head_state_sha256:
        raise RuntimeError("M4.1 policy overlay head-state digest mismatch")
    return metadata, state


def inspect_m41_policy_overlay(path: str | Path) -> M41PolicyOverlayMetadata:
    """Authenticate an overlay and return its immutable metadata.

    Args:
        path (str | Path): Serialized ``policy.pt`` path.

    Returns:
        M41PolicyOverlayMetadata: Verified overlay metadata.

    Raises:
        RuntimeError: The payload is invalid or its tensor digest mismatches.
    """
    metadata: M41PolicyOverlayMetadata
    metadata, _state = _read_overlay(path)
    return metadata


def save_m41_head_overlay(
    head: nn.Module,
    path: str | Path,
    *,
    base_export_contract_sha256: str,
    run_contract_sha256: str,
    pruner_dropout: float,
) -> M41PolicyOverlayMetadata:
    """Atomically save a canonical, authenticated M4.1 head overlay.

    Args:
        head (nn.Module): Live possibly activation-checkpointed head.
        path (str | Path): Destination ``policy.pt`` path.
        base_export_contract_sha256 (str): Immutable base export digest.
        run_contract_sha256 (str): Canonical training-contract digest.
        pruner_dropout (float): Configured head dropout probability.

    Returns:
        M41PolicyOverlayMetadata: Metadata written beside the tensor mapping.

    Raises:
        ValueError: A digest or dropout setting is invalid.
        OSError: The payload cannot be written atomically.
        RuntimeError: The live head state is invalid.
    """
    base_digest: str = require_sha256(
        base_export_contract_sha256, field="base_export_contract_sha256"
    )
    run_digest: str = require_sha256(run_contract_sha256, field="run_contract_sha256")
    if not 0.0 <= pruner_dropout <= 1.0:
        raise ValueError("pruner_dropout must be in [0, 1]")
    state: dict[str, torch.Tensor] = _canonical_head_state(head)
    metadata: M41PolicyOverlayMetadata = M41PolicyOverlayMetadata(
        schema_version=M41_POLICY_OVERLAY_SCHEMA_VERSION,
        backend=_M41_BACKEND,
        base_export_contract_sha256=base_digest,
        run_contract_sha256=run_digest,
        geometry_contract=M41_OVERLAY_GEOMETRY_CONTRACT,
        head_scope=_M41_HEAD_SCOPE,
        frame_pool=_M41_FRAME_POOL,
        pruner_dropout=float(pruner_dropout),
        head_state_sha256=head_state_sha256(state),
    )
    output_path: Path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = output_path.with_name(
        f".{output_path.name}.{os.getpid()}.{uuid4().hex}.tmp"
    )
    try:
        torch.save(
            {"metadata": _metadata_payload(metadata), "head_state": state},
            temporary,
        )
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return metadata


def load_m41_head_overlay(
    head: nn.Module,
    path: str | Path,
    *,
    expected_base_export_contract_sha256: str,
    expected_run_contract_sha256: str | None = None,
    expected_pruner_dropout: float | None = None,
) -> M41PolicyOverlayMetadata:
    """Authenticate and strictly apply an M4.1 head overlay.

    Args:
        head (nn.Module): Live possibly activation-checkpointed head.
        path (str | Path): Serialized ``policy.pt`` path.
        expected_base_export_contract_sha256 (str): Required base export digest.
        expected_run_contract_sha256 (str | None): Optional required training
            identity. Omit only when the caller pins an external contract.
        expected_pruner_dropout (float | None): Optional exact dropout setting.

    Returns:
        M41PolicyOverlayMetadata: Verified applied overlay identity.

    Raises:
        RuntimeError: Identity or tensor topology does not exactly match.
        ValueError: An expected digest is malformed.
    """
    base_digest: str = require_sha256(
        expected_base_export_contract_sha256,
        field="expected_base_export_contract_sha256",
    )
    run_digest: str | None = (
        require_sha256(
            expected_run_contract_sha256,
            field="expected_run_contract_sha256",
        )
        if expected_run_contract_sha256 is not None
        else None
    )
    metadata: M41PolicyOverlayMetadata
    state: dict[str, torch.Tensor]
    metadata, state = _read_overlay(path)
    if metadata.base_export_contract_sha256 != base_digest:
        raise RuntimeError("M4.1 policy overlay base-export identity mismatch")
    if run_digest is not None and metadata.run_contract_sha256 != run_digest:
        raise RuntimeError("M4.1 policy overlay run-contract identity mismatch")
    if (
        expected_pruner_dropout is not None
        and metadata.pruner_dropout != expected_pruner_dropout
    ):
        raise RuntimeError("M4.1 policy overlay dropout mismatch")

    live_by_canonical: dict[str, tuple[str, torch.Tensor]] = {}
    raw_name: str
    live_tensor: torch.Tensor
    for raw_name, live_tensor in head.state_dict().items():
        name: str = _canonical_state_name(raw_name)
        if name in live_by_canonical:
            raise RuntimeError(f"duplicate canonical live head tensor: {name}")
        live_by_canonical[name] = (raw_name, live_tensor)
    if set(state) != set(live_by_canonical):
        missing: list[str] = sorted(set(live_by_canonical) - set(state))
        unexpected: list[str] = sorted(set(state) - set(live_by_canonical))
        raise RuntimeError(
            "M4.1 policy overlay tensor keys mismatch: "
            f"missing={missing}, unexpected={unexpected}"
        )
    incompatible: list[str] = [
        name
        for name, (_live_name, target) in live_by_canonical.items()
        if state[name].shape != target.shape or state[name].dtype != target.dtype
    ]
    if incompatible:
        raise RuntimeError(
            f"M4.1 policy overlay tensor metadata mismatch: {sorted(incompatible)}"
        )
    remapped: dict[str, torch.Tensor] = {
        live_name: state[name]
        for name, (live_name, _target) in live_by_canonical.items()
    }
    head.load_state_dict(remapped, strict=True)
    return metadata


def load_authenticated_m41_head_overlay(
    head: nn.Module,
    path: str | Path,
    *,
    expected_file_sha256: str,
    expected_base_export_contract_sha256: str,
    expected_run_contract_sha256: str,
    expected_pruner_dropout: float | None = None,
) -> M41PolicyOverlayMetadata:
    """Authenticate an overlay file identity and apply its head tensors.

    The complete file is hashed both before and after deserialization. This
    binds result identity to exact bytes and detects replacement while the
    payload is being opened.

    Args:
        head (nn.Module): Live head receiving the overlay tensors.
        path (str | Path): Absolute regular non-symlink overlay path.
        expected_file_sha256 (str): Digest of the complete serialized file.
        expected_base_export_contract_sha256 (str): Required base export.
        expected_run_contract_sha256 (str): Required training run identity.
        expected_pruner_dropout (float | None): Optional exact training dropout.

    Returns:
        M41PolicyOverlayMetadata: Verified applied overlay identity.

    Raises:
        RuntimeError: The path, file digest, metadata, or tensors mismatch.
        ValueError: An embedded expected identity is malformed.
    """
    requested: Path = Path(path).expanduser()
    if not requested.is_absolute():
        raise RuntimeError(f"M4.1 policy overlay path must be absolute: {path}")
    if requested.is_symlink():
        raise RuntimeError(f"M4.1 policy overlay must not be a symlink: {requested}")
    try:
        resolved: Path = requested.resolve(strict=True)
    except OSError as error:
        raise RuntimeError(f"M4.1 policy overlay is unreadable: {requested}") from error
    if not resolved.is_file():
        raise RuntimeError(f"M4.1 policy overlay is not a regular file: {resolved}")
    if _SHA256_RE.fullmatch(expected_file_sha256) is None:
        raise RuntimeError(
            "expected_file_sha256 must be exactly 64 lowercase hexadecimal "
            "characters"
        )
    before: str = file_sha256(resolved)
    if not hmac.compare_digest(before, expected_file_sha256):
        raise RuntimeError(
            "M4.1 policy overlay SHA-256 mismatch: "
            f"expected {expected_file_sha256}, got {before}"
        )
    metadata: M41PolicyOverlayMetadata = load_m41_head_overlay(
        head,
        resolved,
        expected_base_export_contract_sha256=expected_base_export_contract_sha256,
        expected_run_contract_sha256=expected_run_contract_sha256,
        expected_pruner_dropout=expected_pruner_dropout,
    )
    after: str = file_sha256(resolved)
    if not hmac.compare_digest(before, after):
        raise RuntimeError("M4.1 policy overlay changed while it was being loaded")
    return metadata


__all__: list[str] = [
    "M41_OVERLAY_GEOMETRY_CONTRACT",
    "M41_POLICY_OVERLAY_SCHEMA_VERSION",
    "M41PolicyOverlayMetadata",
    "canonical_contract_sha256",
    "file_sha256",
    "head_state_sha256",
    "inspect_m41_policy_overlay",
    "load_authenticated_m41_head_overlay",
    "load_m41_head_overlay",
    "require_sha256",
    "save_m41_head_overlay",
]
