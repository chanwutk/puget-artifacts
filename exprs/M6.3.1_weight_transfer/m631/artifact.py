# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Publish and authenticate the two initialized candidate directories."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast, TypeAlias

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from .route import CandidateName, TransferResult, verify_common_state
from .source import sha256_file, SourceIdentity

JsonValue: TypeAlias = (
    None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
)

# These payloads define candidate identity. ``complete.json`` binds their digest.
_IDENTITY_FILES: tuple[str, ...] = (
    "model.safetensors",
    "config.json",
    "transfer_manifest.json",
    "equivalence.json",
)


@dataclass(frozen=True)
class AuthenticatedCandidate:
    """Identity and provenance of one authenticated initialized candidate.

    Attributes:
        directory_sha256 (str): Digest over all immutable payload files.
        manifest (dict[str, JsonValue]): Parsed transfer manifest.
    """

    directory_sha256: str
    manifest: dict[str, JsonValue]


def _json_bytes(payload: dict[str, JsonValue]) -> bytes:
    """Encode one code-owned JSON object canonically.

    Args:
        payload (dict[str, JsonValue]): JSON-compatible object.

    Returns:
        bytes: Compact sorted UTF-8 JSON with one trailing newline.
    """
    return (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _write_json(path: Path, payload: dict[str, JsonValue]) -> None:
    """Write JSON inside a private staging directory.

    Args:
        path (Path): Destination file.
        payload (dict[str, JsonValue]): JSON-compatible object.

    Returns:
        None.
    """
    path.write_bytes(_json_bytes(payload))


def directory_identity(path: Path) -> str:
    """Hash the fixed payload names and exact bytes.

    Args:
        path (Path): Candidate directory.

    Returns:
        str: Canonical directory digest.

    Raises:
        FileNotFoundError: A payload is absent.
        RuntimeError: A payload is a symlink.
    """
    digest: Any = hashlib.sha256()  # hashlib exposes no public hash protocol.
    for name in _IDENTITY_FILES:
        file_path: Path = path / name
        if file_path.is_symlink():
            raise RuntimeError(f"candidate payload is indirect: {file_path}")
        if not file_path.is_file():
            raise FileNotFoundError(file_path)
        digest.update(name.encode() + b"\0")
        with file_path.open("rb") as stream:
            while chunk := stream.read(8 * 1024 * 1024):
                digest.update(chunk)
    return cast(str, digest.hexdigest())


def candidate_config(
    candidate: CandidateName, source: SourceIdentity | None = None
) -> dict[str, JsonValue]:
    """Return the architecture record stored beside the weights.

    Args:
        candidate (CandidateName): Add-back cadence.
        source (SourceIdentity | None): Optional wider M4.9 source metadata.

    Returns:
        dict[str, JsonValue]: Fixed candidate configuration.
    """
    config: dict[str, JsonValue] = {
        "schema": "m6.3.1-initialized-candidate-v4",
        "candidate": candidate,
        "hidden_size": 768,
        "depth": 8,
        "spatial_query_count": 16,
        "temporal_query_count": 16,
        "text_prefix_depth": 8,
        "text_tail_depth": 4,
        "text_tail_initialization": "inherited_m41",
        "text_tail_shared_by_query_paths": True,
        "temporal_prompt": "independent_m41_copy",
        "temporal_heads": 12,
        "temporal_head_size": 64,
        "position_knots": 128,
        "timestamp_rope_base": 10_000,
        "temporal_summary_axis": "frame",
        "temporal_cube_reduction": "mean_frame_logits",
        "dropout_probability": 0.1,
        "gate_count": 1 if candidate == "one_time_addback" else 8,
        "output_logits": ["spatial", "temporal", "joint"],
    }
    if source is not None and source.source_kind != "m41":
        config.update(
            {
                "source_kind": source.source_kind,
                "text_layer_count": source.text_layer_count,
                "text_hidden_size": source.text_hidden_size,
                "text_prefix_depth": source.text_layer_count - 4,
                "text_tail_initialization": "inherited_m49",
                "temporal_prompt": "independent_m49_copy",
            }
        )
    return config


def equivalence_report(
    *, tensor: dict[str, object], functional: dict[str, object]
) -> dict[str, JsonValue]:
    """Combine the exhaustive tensor and representative logit checks.

    Args:
        tensor (dict[str, object]): Transfer-route report.
        functional (dict[str, object]): Zero-gate identity report.

    Returns:
        dict[str, JsonValue]: Compact passing evidence.

    Raises:
        ValueError: Either check failed.
    """
    if tensor.get("passed") is not True or functional.get("passed") is not True:
        raise ValueError("transfer checks must pass before publication")
    return {
        "schema": "m6.3.1-equivalence-v2",
        "passed": True,
        "tensor": cast(dict[str, JsonValue], tensor),
        "functional": cast(dict[str, JsonValue], functional),
    }


def _evidence_matches(value: object, candidate: str) -> bool:
    """Return whether published evidence records both required checks.

    Args:
        value (object): Parsed equivalence payload.
        candidate (str): Expected cadence.

    Returns:
        bool: Whether tensor transfer and zero-gate identity passed.
    """
    if not isinstance(value, dict) or value.get("passed") is not True:
        return False
    tensor: object = value.get("tensor")
    functional: object = value.get("functional")
    return (
        value.get("schema") == "m6.3.1-equivalence-v2"
        and isinstance(tensor, dict)
        and tensor.get("passed") is True
        and isinstance(functional, dict)
        and functional.get("passed") is True
        and functional.get("candidate") == candidate
        and functional.get("exact_spatial_logits") is True
        and functional.get("exact_zero_gate_joint_logits") is True
    )


def _manifest(
    *,
    candidate: CandidateName,
    source: SourceIdentity,
    transfer: TransferResult,
    model_sha256: str,
) -> dict[str, JsonValue]:
    """Build the minimal transfer manifest.

    Args:
        candidate (CandidateName): Add-back cadence.
        source (SourceIdentity): Authenticated source identity.
        transfer (TransferResult): Audited candidate state.
        model_sha256 (str): Serialized weight digest.

    Returns:
        dict[str, JsonValue]: Transfer manifest v3.
    """
    manifest: dict[str, JsonValue] = {
        "schema": "m6.3.1-transfer-manifest-v3",
        "candidate": candidate,
        "run_seed": transfer.run_seed,
        "source_contract_sha256": source.contract_sha256,
        "source_weights_sha256": source.weights_sha256,
        "source_tensor_count": source.tensor_count,
        "target_tensor_count": len(transfer.state),
        "model_safetensors_sha256": model_sha256,
    }
    if source.source_kind != "m41":
        manifest["source_kind"] = source.source_kind
        manifest["source_provenance"] = cast(
            dict[str, JsonValue], source.source_provenance
        )
    return manifest


def authenticate_published_candidate(
    export_dir: Path,
    *,
    candidate: str,
    expected_directory_sha256: str | None,
    expected_source_contract_sha256: str,
    expected_source_weights_sha256: str,
    expected_source_tensor_count: int | None = None,
    source: SourceIdentity | None = None,
) -> AuthenticatedCandidate:
    """Authenticate the payload bytes and fixed transfer provenance.

    The model loader separately performs the architecture-specific strict
    state-dict check. This boundary intentionally does not revalidate every
    JSON scalar emitted by this same program.

    Args:
        export_dir (Path): Published candidate directory.
        candidate (str): Expected add-back cadence.
        expected_directory_sha256 (str | None): Optional pinned directory hash.
        expected_source_contract_sha256 (str): Pinned M4.1 contract digest.
        expected_source_weights_sha256 (str): Pinned M4.1 weight digest.
        expected_source_tensor_count (int | None): Optional source tensor count.
        source (SourceIdentity | None): Wider teacher metadata for v2 config checks.

    Returns:
        AuthenticatedCandidate: Authenticated identity and manifest.

    Raises:
        RuntimeError: Required identity or provenance differs.
    """
    if candidate not in {"one_time_addback", "every_layer_addback"}:
        raise RuntimeError(f"unsupported candidate: {candidate}")
    if export_dir.is_symlink() or not export_dir.is_dir():
        raise RuntimeError("candidate export directory is missing or indirect")
    try:
        identity: str = directory_identity(export_dir)
        complete: object = json.loads(
            (export_dir / "complete.json").read_text(encoding="utf-8")
        )
        config: object = json.loads(
            (export_dir / "config.json").read_text(encoding="utf-8")
        )
        manifest_value: object = json.loads(
            (export_dir / "transfer_manifest.json").read_text(encoding="utf-8")
        )
        evidence: object = json.loads(
            (export_dir / "equivalence.json").read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError("candidate export is incomplete") from error
    if expected_directory_sha256 is not None and identity != expected_directory_sha256:
        raise RuntimeError("candidate directory digest mismatch")
    expected_complete: dict[str, JsonValue] = {
        "schema": "m6.3.1-complete-v1",
        "candidate": candidate,
        "directory_sha256": identity,
    }
    if complete != expected_complete:
        raise RuntimeError("candidate completion identity mismatch")
    if config != candidate_config(cast(CandidateName, candidate), source):
        raise RuntimeError("candidate config mismatch")
    if not isinstance(manifest_value, dict):
        raise RuntimeError("candidate transfer manifest is malformed")
    manifest: dict[str, JsonValue] = cast(dict[str, JsonValue], manifest_value)
    weights_path: Path = export_dir / "model.safetensors"
    expected_manifest: dict[str, JsonValue] = {
        "schema": "m6.3.1-transfer-manifest-v3",
        "candidate": candidate,
        "run_seed": 0,
        "source_contract_sha256": expected_source_contract_sha256,
        "source_weights_sha256": expected_source_weights_sha256,
        "source_tensor_count": manifest.get("source_tensor_count"),
        "target_tensor_count": manifest.get("target_tensor_count"),
        "model_safetensors_sha256": sha256_file(weights_path),
    }
    if source is not None and source.source_kind != "m41":
        expected_manifest["source_kind"] = source.source_kind
        expected_manifest["source_provenance"] = cast(
            dict[str, JsonValue], source.source_provenance
        )
    if manifest != expected_manifest:
        raise RuntimeError("candidate transfer manifest mismatch")
    source_count: JsonValue = manifest["source_tensor_count"]
    target_count: JsonValue = manifest["target_tensor_count"]
    if (
        type(source_count) is not int
        or cast(int, source_count) <= 0
        or type(target_count) is not int
        or cast(int, target_count) <= 0
        or (
            expected_source_tensor_count is not None
            and source_count != expected_source_tensor_count
        )
    ):
        raise RuntimeError("candidate tensor counts are invalid")
    with safe_open(weights_path, framework="pt", device="cpu") as reader:
        if len(reader.keys()) != target_count:
            raise RuntimeError("candidate tensor count differs from weights")
    if not _evidence_matches(evidence, candidate):
        raise RuntimeError("candidate transfer checks did not pass")
    tensor: object = cast(dict[str, object], evidence).get("tensor")
    if not isinstance(tensor, dict) or (
        tensor.get("source_route_count") != source_count
        or tensor.get("target_tensor_count") != target_count
        or not isinstance(tensor.get("inherited_target_count"), int)
        or not isinstance(tensor.get("new_target_count"), int)
        or cast(int, tensor["inherited_target_count"])
        + cast(int, tensor["new_target_count"])
        != target_count
    ):
        raise RuntimeError("candidate transfer evidence is inconsistent")
    return AuthenticatedCandidate(identity, manifest)


def publish_candidate(
    output_dir: Path,
    *,
    candidate: CandidateName,
    source: SourceIdentity,
    transfer: TransferResult,
    equivalence: dict[str, JsonValue],
) -> str:
    """Atomically publish one candidate, or reuse the identical result.

    Args:
        output_dir (Path): Final immutable directory.
        candidate (CandidateName): Add-back cadence.
        source (SourceIdentity): Authenticated M4.1 identity.
        transfer (TransferResult): Audited initialized state.
        equivalence (dict[str, JsonValue]): Passing transfer checks.

    Returns:
        str: Candidate directory digest.

    Raises:
        RuntimeError: Existing output is partial or different.
        ValueError: Transfer evidence did not pass.
    """
    if not _evidence_matches(equivalence, candidate):
        raise ValueError("publication requires passing transfer checks")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    restart: str = os.environ.get("SLURM_RESTART_COUNT", "0")
    stage: Path = output_dir.with_name(
        f".{output_dir.name}.incomplete.{os.getpid()}.r{restart}"
    )
    stage.mkdir()
    try:
        cpu_state: dict[str, torch.Tensor] = {
            name: value.detach().cpu().contiguous()  # Same shape as source value.
            for name, value in transfer.state.items()
        }
        save_file(cpu_state, stage / "model.safetensors")
        model_sha256: str = sha256_file(stage / "model.safetensors")
        _write_json(stage / "config.json", candidate_config(candidate, source))
        _write_json(
            stage / "transfer_manifest.json",
            _manifest(
                candidate=candidate,
                source=source,
                transfer=transfer,
                model_sha256=model_sha256,
            ),
        )
        _write_json(stage / "equivalence.json", equivalence)
        identity: str = directory_identity(stage)
        _write_json(
            stage / "complete.json",
            {
                "schema": "m6.3.1-complete-v1",
                "candidate": candidate,
                "directory_sha256": identity,
            },
        )
        staged: AuthenticatedCandidate = authenticate_published_candidate(
            stage,
            candidate=candidate,
            expected_directory_sha256=identity,
            expected_source_contract_sha256=source.contract_sha256,
            expected_source_weights_sha256=source.weights_sha256,
            expected_source_tensor_count=source.tensor_count,
            source=source,
        )
        if output_dir.exists() or output_dir.is_symlink():
            existing: AuthenticatedCandidate = authenticate_published_candidate(
                output_dir,
                candidate=candidate,
                expected_directory_sha256=None,
                expected_source_contract_sha256=source.contract_sha256,
                expected_source_weights_sha256=source.weights_sha256,
                expected_source_tensor_count=source.tensor_count,
                source=source,
            )
            if existing.manifest != staged.manifest:
                raise RuntimeError("existing candidate differs from transfer")
            return existing.directory_sha256
        os.replace(stage, output_dir)
        return identity
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def publish_both(
    output_root: Path,
    *,
    source: SourceIdentity,
    one_time: TransferResult,
    every_layer: TransferResult,
    one_time_equivalence: dict[str, JsonValue],
    every_layer_equivalence: dict[str, JsonValue],
) -> dict[str, str]:
    """Publish the two independently atomic candidate directories.

    Args:
        output_root (Path): Parent directory.
        source (SourceIdentity): Common M4.1 identity.
        one_time (TransferResult): One-time transfer.
        every_layer (TransferResult): Every-layer transfer.
        one_time_equivalence (dict[str, JsonValue]): One-time evidence.
        every_layer_equivalence (dict[str, JsonValue]): Every-layer evidence.

    Returns:
        dict[str, str]: Candidate names mapped to directory digests.
    """
    verify_common_state(one_time, every_layer)
    return {
        "one_time_addback": publish_candidate(
            output_root / "one_time_addback",
            candidate="one_time_addback",
            source=source,
            transfer=one_time,
            equivalence=one_time_equivalence,
        ),
        "every_layer_addback": publish_candidate(
            output_root / "every_layer_addback",
            candidate="every_layer_addback",
            source=source,
            transfer=every_layer,
            equivalence=every_layer_equivalence,
        ),
    }


def load_published_candidate(
    export_dir: Path,
    *,
    candidate: str,
    source: SourceIdentity,
    model: nn.Module,
) -> str:
    """Authenticate and strictly load one initialized candidate.

    Args:
        export_dir (Path): Published candidate directory.
        candidate (str): Expected cadence.
        source (SourceIdentity): Expected M4.1 identity.
        model (nn.Module): Candidate architecture to populate.

    Returns:
        str: Authenticated directory digest.

    Raises:
        RuntimeError: Identity or strict state loading fails.
    """
    authenticated: AuthenticatedCandidate = authenticate_published_candidate(
        export_dir,
        candidate=candidate,
        expected_directory_sha256=None,
        expected_source_contract_sha256=source.contract_sha256,
        expected_source_weights_sha256=source.weights_sha256,
        expected_source_tensor_count=source.tensor_count,
        source=source,
    )
    state: dict[str, torch.Tensor] = load_file(
        export_dir / "model.safetensors", device="cpu"
    )
    model.load_state_dict(state, strict=True)
    return authenticated.directory_sha256
