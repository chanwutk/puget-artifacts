# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Self-contained, fail-closed exports for the clean M4.1 pruner.

The training checkpoints intentionally store stage deltas, while deployment
exports must survive an empty Hugging Face cache.  This module therefore saves
every model tensor together with the raw matched HF configuration and local
tokenizer/image-processor assets, verifies every byte before construction, and
instantiates HF modules from configuration constructors rather than
``from_pretrained``.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import cast, Protocol, TypeAlias
from uuid import uuid4

import torch
from safetensors import safe_open
from safetensors.torch import load_model, save_model
from torch import nn

from ._backbones import (
    NAFLEX_MODEL_ID,
    NaFlexVisionEncoder,
    PATCH32_MODEL_ID,
    Patch32VisionEncoder,
    Siglip2TextEncoder,
)
from ._blocks import PrunerHead
from ._model import Pruner
from ._types import BackboneKind, PrunerConfig, VisionPositionMode

# The public/default schema remains byte-compatible with already submitted
# position-enabled export jobs. Version 1 implicitly means pretrained vision
# positions and therefore must not gain a new architecture field.
EXPORT_SCHEMA_VERSION: str = "m4.1-pruner-export-v1"

# Positionless exports introduced the explicit position-policy axis in v2.
_POSITIONLESS_EXPORT_SCHEMA_VERSION: str = "m4.1-pruner-export-v2"

# Global canvas-relative positions require geometry-bearing inference inputs.
GLOBAL_EXPORT_SCHEMA_VERSION: str = "m4.1-pruner-export-v3"
_SUPPORTED_EXPORT_SCHEMAS: frozenset[str] = frozenset(
    {
        EXPORT_SCHEMA_VERSION,
        _POSITIONLESS_EXPORT_SCHEMA_VERSION,
        GLOBAL_EXPORT_SCHEMA_VERSION,
    }
)

# Fixed artifact names make exports inspectable without model-specific code.
_CONTRACT_NAME: str = "contract.json"
_COMPLETE_NAME: str = "complete.json"
_WEIGHTS_NAME: str = "model.safetensors"
_HF_CONFIG_NAME: str = "hf_config/config.json"

JsonScalar: TypeAlias = None | bool | int | float | str
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


class SavePretrained(Protocol):
    """Describe tokenizer/processor objects that can materialize local assets."""

    def save_pretrained(self, save_directory: str | Path) -> object:
        """Write all assets needed by a local-only future load.

        Args:
            save_directory (str | Path): Destination asset directory.

        Returns:
            object: Library-specific save result, which is ignored.
        """


AssetSource: TypeAlias = Path | SavePretrained
HfConfigSource: TypeAlias = Path | Mapping[str, object] | object
ExportValidator: TypeAlias = Callable[["LoadedPrunerExport"], None]


@dataclass(frozen=True, slots=True)
class LoadedPrunerExport:
    """Hold one verified model and its colocated preprocessing assets.

    Attributes:
        model (Pruner): Fully reconstructed pruner with exact exported weights.
        contract (dict[str, JsonValue]): Validated export contract.
        contract_sha256 (str): Digest callers can pin in downstream contracts.
        tokenizer_dir (Path): Local-only tokenizer asset directory.
        processor_dir (Path): Local-only image-processor asset directory.
    """

    model: Pruner
    contract: dict[str, JsonValue]
    contract_sha256: str
    tokenizer_dir: Path
    processor_dir: Path


def _normalize_json(
    value: object,
    *,
    location: str,
    allow_integer_keys: bool = False,
) -> JsonValue:
    """Convert a JSON-like value to a strict, deterministic representation.

    Args:
        value (object): Candidate JSON value.
        location (str): Human-readable field path for failures.
        allow_integer_keys (bool): Whether to encode integer mapping keys as
            their decimal JSON object-key strings. This is reserved for
            in-memory Hugging Face configs such as ``id2label``.

    Returns:
        JsonValue: Recursively normalized JSON value.

    Raises:
        TypeError: A value or mapping key is not JSON compatible.
        ValueError: A floating-point value is non-finite.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{location} contains a non-finite float")
        return value
    if isinstance(value, Mapping):
        normalized_mapping: dict[str, JsonValue] = {}
        raw_key: object
        raw_value: object
        for raw_key, raw_value in value.items():
            normalized_key: str
            if isinstance(raw_key, str):
                normalized_key = raw_key
            elif allow_integer_keys and type(raw_key) is int:
                normalized_key = str(raw_key)
            else:
                raise TypeError(f"{location} contains a non-string mapping key")
            if normalized_key in normalized_mapping:
                raise TypeError(
                    f"{location} contains mapping keys that normalize to the "
                    f"same JSON key: {normalized_key!r}"
                )
            normalized_mapping[normalized_key] = _normalize_json(
                raw_value,
                location=f"{location}.{normalized_key}",
                allow_integer_keys=allow_integer_keys,
            )
        return normalized_mapping
    if isinstance(value, (list, tuple)):
        return [
            _normalize_json(
                item,
                location=f"{location}[{index}]",
                allow_integer_keys=allow_integer_keys,
            )
            for index, item in enumerate(value)
        ]
    raise TypeError(f"{location} is not JSON compatible: {type(value).__name__}")


def _json_mapping(
    value: object,
    *,
    location: str,
    allow_integer_keys: bool = False,
) -> dict[str, JsonValue]:
    """Normalize and require a JSON object.

    Args:
        value (object): Candidate mapping.
        location (str): Human-readable field path.
        allow_integer_keys (bool): Whether integer mapping keys may be encoded
            as decimal strings.

    Returns:
        dict[str, JsonValue]: Normalized object.

    Raises:
        TypeError: The candidate is not a JSON-compatible mapping.
        ValueError: A nested floating-point value is non-finite.
    """
    normalized: JsonValue = _normalize_json(
        value,
        location=location,
        allow_integer_keys=allow_integer_keys,
    )
    if not isinstance(normalized, dict):
        raise TypeError(f"{location} must be a JSON object")
    return normalized


def _canonical_json_bytes(value: Mapping[str, JsonValue]) -> bytes:
    """Encode a contract deterministically and compactly.

    Args:
        value (Mapping[str, JsonValue]): JSON object to encode.

    Returns:
        bytes: UTF-8 canonical JSON followed by one newline.
    """
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode("utf-8")


def _write_json(path: Path, value: Mapping[str, JsonValue]) -> None:
    """Write one compact JSON file inside a private staging directory.

    Args:
        path (Path): Destination file.
        value (Mapping[str, JsonValue]): JSON object to encode.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical_json_bytes(value))


def _sha256_file(path: Path) -> str:
    """Hash one file without loading it fully into memory.

    Args:
        path (Path): Regular file to hash.

    Returns:
        str: Lowercase SHA-256 hexadecimal digest.
    """
    digest = sha256()
    with path.open("rb") as handle:
        while True:
            chunk: bytes = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, *, location: str) -> dict[str, JsonValue]:
    """Read one strict JSON object.

    Args:
        path (Path): JSON file.
        location (str): Description used in errors.

    Returns:
        dict[str, JsonValue]: Parsed and normalized object.

    Raises:
        RuntimeError: The file is absent, malformed, or not a JSON object.
    """
    try:
        decoded: object = json.loads(path.read_text(encoding="utf-8"))
        return _json_mapping(decoded, location=location)
    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
    ) as error:
        raise RuntimeError(f"invalid {location}: {path}") from error


def _hf_config_payload(source: HfConfigSource) -> dict[str, JsonValue]:
    """Extract a complete composite SigLIP configuration without networking.

    Args:
        source (HfConfigSource): A config JSON path/directory, mapping, or HF
            configuration object exposing ``to_dict``.

    Returns:
        dict[str, JsonValue]: Normalized composite configuration.

    Raises:
        RuntimeError: A path lacks a readable ``config.json``.
        TypeError: The object cannot provide a JSON configuration.
        ValueError: A floating-point configuration value is non-finite.
    """
    if isinstance(source, Path):
        config_path: Path = source / "config.json" if source.is_dir() else source
        return _read_json(config_path, location="Hugging Face config")
    if isinstance(source, Mapping):
        return _json_mapping(
            source,
            location="hf_config",
            allow_integer_keys=True,
        )
    to_dict: object = getattr(source, "to_dict", None)
    if not callable(to_dict):
        raise TypeError("hf_config must be a path, mapping, or expose to_dict()")
    raw: object = to_dict()
    return _json_mapping(
        raw,
        location="hf_config",
        allow_integer_keys=True,
    )


def _looks_like_model_weights(path: Path) -> bool:
    """Identify accidental full-model files in an asset-only input tree.

    Args:
        path (Path): Relative asset path.

    Returns:
        bool: Whether the path is a common Hugging Face weight artifact.
    """
    name: str = path.name
    return (
        name.endswith(".safetensors")
        or name.startswith("pytorch_model")
        or name.startswith("tf_model")
        or name.startswith("flax_model")
    )


def _copy_asset_source(source: AssetSource, destination: Path, *, kind: str) -> None:
    """Materialize tokenizer or processor assets without model weights.

    Args:
        source (AssetSource): Saved local asset directory or object exposing
            ``save_pretrained``.
        destination (Path): New directory inside the export staging tree.
        kind (str): ``tokenizer`` or ``processor`` for diagnostics.

    Returns:
        None.

    Raises:
        RuntimeError: The source is absent, empty, contains model weights, or
            fails to materialize ordinary files.
        TypeError: The source is neither a path nor saveable object.
    """
    if isinstance(source, Path):
        if not source.is_dir():
            raise RuntimeError(f"{kind} asset directory is missing: {source}")
        source_files: list[Path] = sorted(
            path for path in source.rglob("*") if path.is_file()
        )
        if not source_files:
            raise RuntimeError(f"{kind} asset directory is empty: {source}")
        relative: Path
        for relative in (path.relative_to(source) for path in source_files):
            if _looks_like_model_weights(relative):
                raise RuntimeError(
                    f"{kind} assets contain model weights ({relative}); pass a "
                    "dedicated save_pretrained asset directory"
                )
        shutil.copytree(source, destination, symlinks=False)
    else:
        saver: object = getattr(source, "save_pretrained", None)
        if not callable(saver):
            raise TypeError(f"{kind} assets must be a Path or expose save_pretrained")
        destination.mkdir(parents=True)
        saver(destination)
    materialized: list[Path] = sorted(
        path for path in destination.rglob("*") if path.is_file()
    )
    if not materialized:
        raise RuntimeError(f"{kind} save_pretrained produced no files")
    if any(path.is_symlink() for path in destination.rglob("*")):
        raise RuntimeError(f"{kind} export assets must not contain symbolic links")
    relative_path: Path
    for relative_path in (path.relative_to(destination) for path in materialized):
        if _looks_like_model_weights(relative_path):
            raise RuntimeError(f"{kind} save produced unexpected model weights")


def _architecture(model: Pruner) -> dict[str, JsonValue]:
    """Derive the immutable architecture contract from the module itself.

    Args:
        model (Pruner): Complete model to export.

    Returns:
        dict[str, JsonValue]: Canonical architecture object.

    Raises:
        RuntimeError: Model submodules disagree with ``PrunerConfig``.
    """
    config: PrunerConfig = model.config
    vision_depth_value: object = getattr(model.vision_encoder, "depth", None)
    if vision_depth_value != config.vision_depth:
        raise RuntimeError("vision encoder depth disagrees with PrunerConfig")
    position_mode_value: object = getattr(model.vision_encoder, "position_mode", None)
    if position_mode_value != config.vision_position_mode:
        raise RuntimeError("vision position mode disagrees with PrunerConfig")
    if (
        model.head.depth != config.qformer_depth
        or model.head.num_queries != config.num_queries
        or model.head.use_psa != config.use_psa
    ):
        raise RuntimeError("pruner head disagrees with PrunerConfig")
    hidden_size: int = int(model.head.learned_queries.shape[-1])
    architecture: dict[str, JsonValue] = {
        **cast(dict[str, JsonValue], asdict(config)),
        "hidden_size": hidden_size,
        "model_id": (
            PATCH32_MODEL_ID if config.backbone == "patch32" else NAFLEX_MODEL_ID
        ),
    }
    if config.vision_position_mode == "pretrained":
        # This omission is the exact historical v1 wire representation.
        del architecture["vision_position_mode"]
    return architecture


def _export_schema_version(model: Pruner) -> str:
    """Return the canonical schema for a model's vision-position policy.

    Args:
        model (Pruner): Complete model being exported.

    Returns:
        str: Version 1 for historical pretrained positions, version 2 for no
        positions, or version 3 for global canvas-relative positions.
    """
    if model.config.vision_position_mode == "pretrained":
        return EXPORT_SCHEMA_VERSION
    if model.config.vision_position_mode == "none":
        return _POSITIONLESS_EXPORT_SCHEMA_VERSION
    return GLOBAL_EXPORT_SCHEMA_VERSION


def _validate_revision(revision: str) -> None:
    """Require an immutable lowercase Hugging Face commit identifier.

    Args:
        revision (str): Candidate source revision.

    Returns:
        None.

    Raises:
        ValueError: The revision is not a forty-character hexadecimal commit.
    """
    if len(revision) != 40 or any(
        character not in "0123456789abcdef" for character in revision
    ):
        raise ValueError("revision must be a 40-character lowercase commit SHA")


def _validate_fp32_state(model: Pruner) -> None:
    """Require complete, materialized FP32 floating-point model storage.

    Args:
        model (Pruner): Candidate final Stage-3 model.

    Returns:
        None.

    Raises:
        RuntimeError: State is empty, meta-backed, or stores floating tensors
            below FP32 precision.
    """
    state: Mapping[str, torch.Tensor] = model.state_dict()
    if not state:
        raise RuntimeError("cannot export a pruner with empty model state")
    name: str
    tensor: torch.Tensor
    for name, tensor in state.items():
        if tensor.device.type == "meta":
            raise RuntimeError(f"cannot export meta tensor {name!r}")
        if torch.is_floating_point(tensor) and tensor.dtype != torch.float32:
            raise RuntimeError(
                f"published pruner tensors must use FP32 storage; {name!r} is "
                f"{tensor.dtype}"
            )


def _required_int(mapping: Mapping[str, JsonValue], name: str, *, location: str) -> int:
    """Read a non-boolean integer field from a JSON mapping.

    Args:
        mapping (Mapping[str, JsonValue]): Source object.
        name (str): Field name.
        location (str): Human-readable parent path.

    Returns:
        int: Field value.

    Raises:
        RuntimeError: The field is absent or not an integer.
    """
    value: JsonValue | None = mapping.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"{location}.{name} must be an integer")
    return value


def _required_str(mapping: Mapping[str, JsonValue], name: str, *, location: str) -> str:
    """Read a nonempty string field from a JSON mapping.

    Args:
        mapping (Mapping[str, JsonValue]): Source object.
        name (str): Field name.
        location (str): Human-readable parent path.

    Returns:
        str: Field value.

    Raises:
        RuntimeError: The field is absent or empty.
    """
    value: JsonValue | None = mapping.get(name)
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"{location}.{name} must be a nonempty string")
    return value


def _required_mapping(
    mapping: Mapping[str, JsonValue],
    name: str,
    *,
    location: str,
) -> dict[str, JsonValue]:
    """Read an object field from a JSON mapping.

    Args:
        mapping (Mapping[str, JsonValue]): Source object.
        name (str): Field name.
        location (str): Human-readable parent path.

    Returns:
        dict[str, JsonValue]: Object field.

    Raises:
        RuntimeError: The field is absent or not an object.
    """
    value: JsonValue | None = mapping.get(name)
    if not isinstance(value, dict):
        raise RuntimeError(f"{location}.{name} must be an object")
    return value


def _validate_hf_config(
    hf_config: Mapping[str, JsonValue],
    architecture: Mapping[str, JsonValue],
) -> None:
    """Cross-check the exported HF config against the pruner architecture.

    Args:
        hf_config (Mapping[str, JsonValue]): Composite SigLIP config.
        architecture (Mapping[str, JsonValue]): Derived pruner architecture.

    Returns:
        None.

    Raises:
        RuntimeError: Family, width, depth, or patch geometry is incompatible.
    """
    backbone: str = _required_str(architecture, "backbone", location="architecture")
    expected_model_type: str = "siglip" if backbone == "patch32" else "siglip2"
    model_type: str = _required_str(hf_config, "model_type", location="hf_config")
    if model_type != expected_model_type:
        raise RuntimeError(f"HF model_type {model_type!r} does not match {backbone!r}")
    # Published HF composite configs intentionally omit values equal to family
    # defaults (the NaFlex file omits even ``patch_size``).  Resolve through the
    # local configuration constructor before validating rather than mistaking a
    # compact upstream config for an incomplete export.
    try:
        if backbone == "patch32":
            from transformers import SiglipConfig

            resolved: object = SiglipConfig.from_dict(dict(hf_config))
        else:
            from transformers import Siglip2Config

            resolved = Siglip2Config.from_dict(dict(hf_config))
        raw_vision: object = getattr(resolved, "vision_config")
        raw_text: object = getattr(resolved, "text_config")
    except (AttributeError, TypeError, ValueError) as error:
        raise RuntimeError("cannot resolve exported Hugging Face config") from error
    hidden_size: int = _required_int(
        architecture,
        "hidden_size",
        location="architecture",
    )
    for name, component in (
        ("vision_config", raw_vision),
        ("text_config", raw_text),
    ):
        component_hidden: object = getattr(component, "hidden_size", None)
        component_layers: object = getattr(component, "num_hidden_layers", None)
        if (
            isinstance(component_hidden, bool)
            or not isinstance(component_hidden, int)
            or component_hidden != hidden_size
        ):
            raise RuntimeError(f"{name}.hidden_size disagrees with the pruner head")
        if (
            isinstance(component_layers, bool)
            or not isinstance(component_layers, int)
            or component_layers != 12
        ):
            raise RuntimeError(f"{name} must describe exactly 12 pretrained layers")
    expected_patch_size: int = 32 if backbone == "patch32" else 16
    patch_size: object = getattr(raw_vision, "patch_size", None)
    normalized_patch_size: tuple[int, ...]
    if isinstance(patch_size, int) and not isinstance(patch_size, bool):
        normalized_patch_size = (patch_size, patch_size)
    elif (
        isinstance(patch_size, list)
        and len(patch_size) == 2
        and all(
            isinstance(item, int) and not isinstance(item, bool) for item in patch_size
        )
    ):
        normalized_patch_size = tuple(cast(list[int], patch_size))
    else:
        raise RuntimeError("vision_config.patch_size must be an integer or pair")
    if normalized_patch_size != (expected_patch_size, expected_patch_size):
        raise RuntimeError("HF patch size does not match the selected backbone")
    if backbone == "patch32":
        image_size: object = getattr(raw_vision, "image_size", None)
        normalized_image_size: tuple[int, ...]
        if isinstance(image_size, int) and not isinstance(image_size, bool):
            normalized_image_size = (image_size, image_size)
        elif (
            isinstance(image_size, list)
            and len(image_size) == 2
            and all(
                isinstance(item, int) and not isinstance(item, bool)
                for item in image_size
            )
        ):
            normalized_image_size = tuple(cast(list[int], image_size))
        else:
            raise RuntimeError("vision_config.image_size must be an integer or pair")
        if normalized_image_size != (256, 256):
            raise RuntimeError("Patch32 HF image size must be 256 by 256")


def _artifact_records(root: Path) -> list[dict[str, JsonValue]]:
    """Describe all payload files currently in an export staging tree.

    Args:
        root (Path): Export root before contract/completion publication.

    Returns:
        list[dict[str, JsonValue]]: Stable path/digest/size records.
    """
    records: list[dict[str, JsonValue]] = []
    path: Path
    for path in sorted(
        candidate for candidate in root.rglob("*") if candidate.is_file()
    ):
        relative: str = path.relative_to(root).as_posix()
        if relative in {_CONTRACT_NAME, _COMPLETE_NAME}:
            continue
        records.append(
            {
                "path": relative,
                "sha256": _sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
        )
    return records


def _verify_artifacts(
    root: Path,
    raw_records: JsonValue | None,
) -> set[str]:
    """Require a byte-exact, symlink-free match to the artifact inventory.

    Args:
        root (Path): Export directory.
        raw_records (JsonValue | None): Contract artifact list.

    Returns:
        set[str]: Exact verified relative artifact paths.

    Raises:
        RuntimeError: Records, files, sizes, digests, or paths disagree.
    """
    if not isinstance(raw_records, list) or not raw_records:
        raise RuntimeError("contract.artifacts must be a nonempty list")
    expected_paths: set[str] = set()
    raw_record: JsonValue
    for raw_record in raw_records:
        if not isinstance(raw_record, dict) or set(raw_record) != {
            "path",
            "sha256",
            "size_bytes",
        }:
            raise RuntimeError("every artifact record must have path/sha256/size_bytes")
        relative_text: str = _required_str(raw_record, "path", location="artifact")
        digest: str = _required_str(raw_record, "sha256", location="artifact")
        size_bytes: int = _required_int(raw_record, "size_bytes", location="artifact")
        pure: PurePosixPath = PurePosixPath(relative_text)
        if pure.is_absolute() or ".." in pure.parts or relative_text in expected_paths:
            raise RuntimeError(f"unsafe or duplicate artifact path: {relative_text!r}")
        if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise RuntimeError(f"invalid artifact digest for {relative_text}")
        expected_paths.add(relative_text)
        path: Path = root.joinpath(*pure.parts)
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(
                f"artifact is missing or not a regular file: {relative_text}"
            )
        if path.stat().st_size != size_bytes or _sha256_file(path) != digest:
            raise RuntimeError(f"artifact digest/size mismatch: {relative_text}")
    actual_paths: set[str] = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and path.relative_to(root).as_posix() not in {_CONTRACT_NAME, _COMPLETE_NAME}
    }
    if actual_paths != expected_paths:
        missing: list[str] = sorted(expected_paths - actual_paths)
        extra: list[str] = sorted(actual_paths - expected_paths)
        raise RuntimeError(
            f"artifact inventory mismatch: missing={missing}, extra={extra}"
        )
    return expected_paths


def _validate_safetensor_fp32(path: Path) -> None:
    """Reject lower-precision floating storage before loading can upcast it.

    Args:
        path (Path): Verified model safetensors file.

    Returns:
        None.

    Raises:
        RuntimeError: The file has no tensors or stores a non-FP32 floating
            tensor.
    """
    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            keys: list[str] = list(handle.keys())
            if not keys:
                raise RuntimeError("model safetensors contains no tensors")
            name: str
            for name in keys:
                dtype_name: str = str(handle.get_slice(name).get_dtype())
                if dtype_name.startswith("F") or dtype_name.startswith("BF"):
                    if dtype_name != "F32":
                        raise RuntimeError(
                            f"exported floating tensor {name!r} uses {dtype_name}, not F32"
                        )
    except (OSError, ValueError) as error:
        raise RuntimeError(f"invalid model safetensors: {path}") from error


def _parse_architecture(contract: Mapping[str, JsonValue]) -> PrunerConfig:
    """Build the validated public architecture config from a contract.

    Args:
        contract (Mapping[str, JsonValue]): Parsed export contract.

    Returns:
        PrunerConfig: Validated model choices.

    Raises:
        RuntimeError: Architecture fields are missing or malformed.
    """
    architecture: dict[str, JsonValue] = _required_mapping(
        contract,
        "architecture",
        location="contract",
    )
    schema_version: str = _required_str(
        contract,
        "schema_version",
        location="contract",
    )
    expected_fields: set[str] = {
        "backbone",
        "vision_depth",
        "num_queries",
        "use_psa",
        "qformer_depth",
        "hidden_size",
        "model_id",
    }
    if schema_version in {
        _POSITIONLESS_EXPORT_SCHEMA_VERSION,
        GLOBAL_EXPORT_SCHEMA_VERSION,
    }:
        expected_fields.add("vision_position_mode")
    elif schema_version != EXPORT_SCHEMA_VERSION:
        raise RuntimeError("unsupported export architecture schema")
    if set(architecture) != expected_fields:
        raise RuntimeError("architecture has missing or unexpected fields")
    backbone: str = _required_str(architecture, "backbone", location="architecture")
    use_psa_value: JsonValue | None = architecture.get("use_psa")
    if not isinstance(use_psa_value, bool):
        raise RuntimeError("architecture.use_psa must be a boolean")
    position_mode: str = (
        "pretrained"
        if schema_version == EXPORT_SCHEMA_VERSION
        else _required_str(
            architecture, "vision_position_mode", location="architecture"
        )
    )
    if (
        schema_version == _POSITIONLESS_EXPORT_SCHEMA_VERSION
        and position_mode != "none"
    ):
        raise RuntimeError("version-two exports require positionless vision")
    if schema_version == GLOBAL_EXPORT_SCHEMA_VERSION and position_mode != "global":
        raise RuntimeError("version-three exports require global vision positions")
    try:
        return PrunerConfig(
            backbone=cast(BackboneKind, backbone),
            vision_depth=_required_int(
                architecture,
                "vision_depth",
                location="architecture",
            ),
            num_queries=_required_int(
                architecture,
                "num_queries",
                location="architecture",
            ),
            use_psa=use_psa_value,
            qformer_depth=_required_int(
                architecture,
                "qformer_depth",
                location="architecture",
            ),
            vision_position_mode=cast(VisionPositionMode, position_mode),
        )
    except (TypeError, ValueError) as error:
        raise RuntimeError("invalid exported PrunerConfig") from error


def _construct_pruner(
    config: PrunerConfig,
    hf_config: Mapping[str, JsonValue],
) -> Pruner:
    """Construct raw HF towers locally from config and then truncate them.

    This deliberately never invokes ``from_pretrained`` or ``Auto*`` APIs, so
    model reconstruction cannot consult a cache or network.  Exact trained
    tensors are applied only after the complete structure exists.

    Args:
        config (PrunerConfig): Exported pruner architecture.
        hf_config (Mapping[str, JsonValue]): Exported composite HF config.

    Returns:
        Pruner: Fresh uninitialized-equivalent structure ready for weights.
    """
    if config.backbone == "patch32":
        from transformers import (
            SiglipConfig,
            SiglipTextConfig,
            SiglipTextModel,
            SiglipVisionConfig,
            SiglipVisionModel,
        )

        composite: SiglipConfig = SiglipConfig.from_dict(dict(hf_config))
        vision_config: SiglipVisionConfig = cast(
            SiglipVisionConfig, composite.vision_config
        )
        text_config: SiglipTextConfig = cast(SiglipTextConfig, composite.text_config)
        raw_vision: nn.Module = SiglipVisionModel(vision_config)
        raw_text: nn.Module = SiglipTextModel(text_config)
        vision_encoder: nn.Module = Patch32VisionEncoder(
            raw_vision,
            config.vision_depth,
            position_mode=config.vision_position_mode,
        )
    else:
        from transformers import (
            Siglip2Config,
            Siglip2TextConfig,
            Siglip2TextModel,
            Siglip2VisionConfig,
            Siglip2VisionModel,
        )
        from transformers.masking_utils import create_bidirectional_mask

        composite_2: Siglip2Config = Siglip2Config.from_dict(dict(hf_config))
        vision_config_2: Siglip2VisionConfig = cast(
            Siglip2VisionConfig, composite_2.vision_config
        )
        text_config_2: Siglip2TextConfig = cast(
            Siglip2TextConfig, composite_2.text_config
        )
        raw_vision = Siglip2VisionModel(vision_config_2)
        raw_text = Siglip2TextModel(text_config_2)

        def build_mask(
            hidden: torch.Tensor,
            valid: torch.Tensor,
        ) -> torch.Tensor | None:
            """Build the installed HF tower's bidirectional NaFlex mask."""
            mask_value: object = create_bidirectional_mask(
                config=vision_config_2,
                inputs_embeds=hidden,
                attention_mask=valid,
            )
            if mask_value is None or isinstance(mask_value, torch.Tensor):
                return mask_value
            return cast(torch.Tensor, mask_value)

        vision_encoder = NaFlexVisionEncoder(
            raw_vision,
            config.vision_depth,
            mask_builder=build_mask,
            position_mode=config.vision_position_mode,
        )
    text_encoder: Siglip2TextEncoder = Siglip2TextEncoder(raw_text)
    head: PrunerHead = PrunerHead(
        num_queries=config.num_queries,
        depth=config.qformer_depth,
        use_psa=config.use_psa,
    )
    return Pruner(
        config,
        vision_encoder=vision_encoder,
        text_encoder=text_encoder,
        head=head,
    )


def _assert_state_equal(expected: Pruner, actual: Pruner) -> None:
    """Require every round-tripped model tensor to match bit-for-bit.

    Args:
        expected (Pruner): Source model.
        actual (Pruner): Freshly loaded model.

    Returns:
        None.

    Raises:
        RuntimeError: State keys, shapes, dtypes, or values differ.
    """
    expected_state: Mapping[str, torch.Tensor] = expected.state_dict()
    actual_state: Mapping[str, torch.Tensor] = actual.state_dict()
    if set(expected_state) != set(actual_state):
        raise RuntimeError("fresh-loader round trip changed model state keys")
    name: str
    expected_tensor: torch.Tensor
    for name, expected_tensor in expected_state.items():
        actual_tensor: torch.Tensor = actual_state[name]
        if (
            expected_tensor.shape != actual_tensor.shape
            or expected_tensor.dtype != actual_tensor.dtype
            or not torch.equal(
                expected_tensor.detach().cpu(), actual_tensor.detach().cpu()
            )
        ):
            raise RuntimeError(f"fresh-loader round trip changed tensor {name!r}")


def export_pruner(
    output_dir: Path,
    model: Pruner,
    *,
    hf_config: HfConfigSource,
    tokenizer_assets: AssetSource,
    processor_assets: AssetSource,
    revision: str,
    preprocessing: Mapping[str, object],
    label_semantics: Mapping[str, object],
    provenance: Mapping[str, object],
    validation: ExportValidator | None = None,
) -> Path:
    """Atomically publish one complete, locally reloadable pruner export.

    Args:
        output_dir (Path): New final export directory; it must not exist.
        model (Pruner): Complete selected Stage-3 model in FP32 storage.
        hf_config (HfConfigSource): Composite matched SigLIP configuration.
        tokenizer_assets (AssetSource): Local saved asset directory or tokenizer
            exposing ``save_pretrained``.
        processor_assets (AssetSource): Local saved asset directory or image
            processor exposing ``save_pretrained``.
        revision (str): Immutable source Hugging Face revision.
        preprocessing (Mapping[str, object]): External input/normalization contract.
        label_semantics (Mapping[str, object]): Patch-target interpretation.
        provenance (Mapping[str, object]): M4.0/run/checkpoint identities.
        validation (ExportValidator | None): Optional deterministic-logit check
            invoked on the fresh local-only loader result before publication.

    Returns:
        Path: Atomically published export directory.

    Raises:
        RuntimeError: Inputs conflict, publication exists, or round trip fails.
        TypeError: Contract content or assets are not serializable/saveable.
        ValueError: Revision or JSON content is invalid.
    """
    if output_dir.exists():
        raise RuntimeError(f"final export already exists: {output_dir}")
    _validate_revision(revision)
    hf_payload: dict[str, JsonValue] = _hf_config_payload(hf_config)
    architecture: dict[str, JsonValue] = _architecture(model)
    schema_version: str = _export_schema_version(model)
    _validate_fp32_state(model)
    _validate_hf_config(hf_payload, architecture)
    preprocessing_payload: dict[str, JsonValue] = _json_mapping(
        preprocessing,
        location="preprocessing",
    )
    labels_payload: dict[str, JsonValue] = _json_mapping(
        label_semantics,
        location="label_semantics",
    )
    provenance_payload: dict[str, JsonValue] = _json_mapping(
        provenance,
        location="provenance",
    )
    if not preprocessing_payload or not labels_payload or not provenance_payload:
        raise ValueError(
            "preprocessing, label_semantics, and provenance must be nonempty"
        )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging: Path = output_dir.parent / (
        f".{output_dir.name}.{os.environ.get('SLURM_RESTART_COUNT', '0')}."
        f"{uuid4().hex}.incomplete"
    )
    staging.mkdir()
    published: bool = False
    try:
        weights_path: Path = staging / _WEIGHTS_NAME
        save_model(
            model,
            str(weights_path),
            metadata={"format": "pt", "schema": schema_version},
        )
        _write_json(staging / _HF_CONFIG_NAME, hf_payload)
        _copy_asset_source(tokenizer_assets, staging / "tokenizer", kind="tokenizer")
        _copy_asset_source(processor_assets, staging / "processor", kind="processor")
        artifacts: list[dict[str, JsonValue]] = _artifact_records(staging)
        artifact_values: list[JsonValue] = [
            cast(JsonValue, artifact) for artifact in artifacts
        ]
        contract: dict[str, JsonValue] = {
            "schema_version": schema_version,
            "architecture": architecture,
            "hf": {
                "model_id": architecture["model_id"],
                "revision": revision,
                "config_path": _HF_CONFIG_NAME,
            },
            "preprocessing": preprocessing_payload,
            "label_semantics": labels_payload,
            "provenance": provenance_payload,
            "artifacts": artifact_values,
        }
        contract_path: Path = staging / _CONTRACT_NAME
        _write_json(contract_path, contract)
        contract_digest: str = _sha256_file(contract_path)
        _write_json(
            staging / _COMPLETE_NAME,
            {
                "schema_version": schema_version,
                "contract_sha256": contract_digest,
            },
        )

        loaded: LoadedPrunerExport = load_pruner_export(
            staging,
            expected_contract_sha256=contract_digest,
        )
        _assert_state_equal(model, loaded.model)
        if validation is not None:
            validation(loaded)
        os.replace(staging, output_dir)
        published = True
        return output_dir
    finally:
        if not published and staging.exists():
            shutil.rmtree(staging)


def load_pruner_export(
    export_dir: Path,
    *,
    expected_contract_sha256: str | None = None,
    expected_preprocessing: Mapping[str, object] | None = None,
    expected_label_semantics: Mapping[str, object] | None = None,
    expected_provenance: Mapping[str, object] | None = None,
) -> LoadedPrunerExport:
    """Verify and load a self-contained pruner without cache or network access.

    Args:
        export_dir (Path): Published or validation-staging export directory.
        expected_contract_sha256 (str | None): Optional exact contract pin.
        expected_preprocessing (Mapping[str, object] | None): Optional exact
            external-input contract expected by the caller.
        expected_label_semantics (Mapping[str, object] | None): Optional exact
            patch-label contract expected by the caller.
        expected_provenance (Mapping[str, object] | None): Optional exact
            training/data provenance expected by the caller.

    Returns:
        LoadedPrunerExport: Verified model, contract, and local asset paths.

    Raises:
        RuntimeError: Completion, digests, contracts, configs, or model tensors
            are absent, malformed, incompatible, or corrupt.
    """
    if not export_dir.is_dir() or export_dir.is_symlink():
        raise RuntimeError(f"export directory is missing or unsafe: {export_dir}")
    completion: dict[str, JsonValue] = _read_json(
        export_dir / _COMPLETE_NAME,
        location="export completion marker",
    )
    if set(completion) != {"schema_version", "contract_sha256"}:
        raise RuntimeError("export completion marker has unexpected fields")
    completion_schema: str = _required_str(
        completion,
        "schema_version",
        location="complete",
    )
    if completion_schema not in _SUPPORTED_EXPORT_SCHEMAS:
        raise RuntimeError("unsupported export completion schema")
    recorded_contract_digest: str = _required_str(
        completion,
        "contract_sha256",
        location="complete",
    )
    if expected_contract_sha256 is not None and (
        recorded_contract_digest != expected_contract_sha256
    ):
        raise RuntimeError("export contract digest does not match caller pin")
    contract_path: Path = export_dir / _CONTRACT_NAME
    if not contract_path.is_file() or contract_path.is_symlink():
        raise RuntimeError(f"export contract is missing or unsafe: {contract_path}")
    if _sha256_file(contract_path) != recorded_contract_digest:
        raise RuntimeError("export contract digest mismatch")
    contract: dict[str, JsonValue] = _read_json(
        contract_path,
        location="export contract",
    )
    required_contract_fields: set[str] = {
        "schema_version",
        "architecture",
        "hf",
        "preprocessing",
        "label_semantics",
        "provenance",
        "artifacts",
    }
    if set(contract) != required_contract_fields:
        raise RuntimeError("export contract has missing or unexpected fields")
    contract_schema: str = _required_str(
        contract,
        "schema_version",
        location="contract",
    )
    if contract_schema not in _SUPPORTED_EXPORT_SCHEMAS:
        raise RuntimeError("unsupported export contract schema")
    if contract_schema != completion_schema:
        raise RuntimeError("completion and contract schemas disagree")
    verified_paths: set[str] = _verify_artifacts(
        export_dir,
        contract.get("artifacts"),
    )
    required_payloads: set[str] = {_WEIGHTS_NAME, _HF_CONFIG_NAME}
    if not required_payloads.issubset(verified_paths):
        raise RuntimeError("export lacks required model/config artifacts")
    if not any(path.startswith("tokenizer/") for path in verified_paths):
        raise RuntimeError("export lacks tokenizer assets")
    if not any(path.startswith("processor/") for path in verified_paths):
        raise RuntimeError("export lacks processor assets")

    for field_name, expected_value in (
        ("preprocessing", expected_preprocessing),
        ("label_semantics", expected_label_semantics),
        ("provenance", expected_provenance),
    ):
        if expected_value is not None:
            normalized_expected: dict[str, JsonValue] = _json_mapping(
                expected_value,
                location=f"expected_{field_name}",
            )
            if contract.get(field_name) != normalized_expected:
                raise RuntimeError(
                    f"export {field_name} does not match caller contract"
                )
    for field_name in ("preprocessing", "label_semantics", "provenance"):
        semantic_mapping: dict[str, JsonValue] = _required_mapping(
            contract,
            field_name,
            location="contract",
        )
        if not semantic_mapping:
            raise RuntimeError(f"export {field_name} must be nonempty")

    architecture: dict[str, JsonValue] = _required_mapping(
        contract,
        "architecture",
        location="contract",
    )
    config: PrunerConfig = _parse_architecture(contract)
    expected_model_id: str = (
        PATCH32_MODEL_ID if config.backbone == "patch32" else NAFLEX_MODEL_ID
    )
    if architecture.get("model_id") != expected_model_id:
        raise RuntimeError("architecture model_id does not match backbone")
    hf_contract: dict[str, JsonValue] = _required_mapping(
        contract,
        "hf",
        location="contract",
    )
    if set(hf_contract) != {"model_id", "revision", "config_path"}:
        raise RuntimeError("HF contract has missing or unexpected fields")
    if hf_contract.get("model_id") != expected_model_id:
        raise RuntimeError("HF model_id does not match architecture")
    revision: str = _required_str(hf_contract, "revision", location="hf")
    try:
        _validate_revision(revision)
    except ValueError as error:
        raise RuntimeError("HF revision is not an immutable commit SHA") from error
    config_relative: str = _required_str(hf_contract, "config_path", location="hf")
    if config_relative != _HF_CONFIG_NAME:
        raise RuntimeError("HF config path is not the fixed export path")
    hf_payload: dict[str, JsonValue] = _read_json(
        export_dir / _HF_CONFIG_NAME,
        location="exported Hugging Face config",
    )
    _validate_hf_config(hf_payload, architecture)

    _validate_safetensor_fp32(export_dir / _WEIGHTS_NAME)
    model: Pruner = _construct_pruner(config, hf_payload)
    try:
        missing: list[str]
        unexpected: list[str]
        missing, unexpected = load_model(
            model,
            export_dir / _WEIGHTS_NAME,
            strict=True,
            device="cpu",
        )
        if missing or unexpected:
            raise RuntimeError(
                f"model state mismatch: missing={missing}, unexpected={unexpected}"
            )
    except (OSError, ValueError, RuntimeError) as error:
        raise RuntimeError("cannot load exact exported pruner tensors") from error
    model.eval()
    return LoadedPrunerExport(
        model=model,
        contract=contract,
        contract_sha256=recorded_contract_digest,
        tokenizer_dir=export_dir / "tokenizer",
        processor_dir=export_dir / "processor",
    )
