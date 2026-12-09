# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Publish frozen M6.11 mean summaries and full text without changing precision.

Each record has an immutable safetensors file and a completion receipt. The
producer supplies a digest covering the example, sampled clock/geometry,
question/choices and frozen checkpoint. Shapes use eight layers, F frames,
768 summary channels, T text tokens and 1152 text channels.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import cast

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "exprs/M6.3.4_relevance_training"))

import torch  # noqa: E402
from m634.hash_utils import file_sha256  # noqa: E402
from m634.json_utils import canonical_json  # noqa: E402
from m634.publication import (  # noqa: E402
    publish_create_only_bytes,
    publish_create_only_json,
)
from safetensors.torch import load, save  # noqa: E402

# Receipts are the completion boundary; a tensor file alone is unfinished.
RECORD_SCHEMA: str = "m611-summary-record-v1"
# One small manifest binds ordered roster receipts, not a second tensor scan.
MANIFEST_SCHEMA: str = "m611-summary-cache-v1"
# Preserve production residual precision, especially the final text LayerNorm.
DTYPES: dict[str, torch.dtype] = {
    "summaries": torch.bfloat16,
    "text": torch.float32,
    "timestamps": torch.float32,
    "valid_frame_mask": torch.bool,
    "text_mask": torch.bool,
}


def record_paths(root: Path, example_id: str) -> tuple[Path, Path]:
    """Resolve bounded filename components without interpreting example IDs as paths.

    Args:
        root (Path): Independent cache root.
        example_id (str): Exact roster example identifier.
    Returns:
        tuple[Path, Path]: Safetensors path and adjacent JSON completion receipt.
    Raises:
        ValueError: The example identifier is empty.
        RuntimeError: A cache directory is a symlink or not a directory.
    """
    if not example_id:
        raise ValueError("summary cache requires an example ID")
    name: str = hashlib.sha256(example_id.encode()).hexdigest()
    directory: Path = root / "records" / name[:2]
    for parent in (root, root / "records", directory):
        if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
            raise RuntimeError(f"unsafe summary cache directory: {parent}")
    return directory / f"{name}.safetensors", directory / f"{name}.json"


def _identity(example_id: str, binding_sha256: str) -> dict[str, str]:
    """Bind one producer-authenticated example to its frozen computation.

    Args:
        example_id (str): Exact roster example identifier.
        binding_sha256 (str): Digest of clock, geometry, prompt and checkpoint.
    Returns:
        dict[str, str]: Record identity stored in the receipt and tensor metadata.
    Raises:
        ValueError: The binding digest is not lowercase SHA-256.
    """
    if len(binding_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in binding_sha256
    ):
        raise ValueError("summary binding must be a lowercase SHA-256")
    return {
        "schema_version": RECORD_SCHEMA,
        "example_id": example_id,
        "binding_sha256": binding_sha256,
    }


def _require_tensors(tensors: Mapping[str, torch.Tensor]) -> None:
    """Check the storage boundary, not the model's hot tensor path.

    Args:
        tensors (Mapping[str, torch.Tensor]): Unbatched CPU cache tensors.
    Returns:
        None.
    Raises:
        RuntimeError: Keys, native dtypes, shapes or no-padding contract differ.
    """
    if set(tensors) != set(DTYPES) or any(
        tensor.dtype != DTYPES[name] or tensor.device.type != "cpu"
        for name, tensor in tensors.items()
    ):
        raise RuntimeError("summary cache tensor keys/device/native dtypes differ")
    summaries: torch.Tensor = tensors["summaries"]  # (8,F,768)
    text: torch.Tensor = tensors["text"]  # (T,1152)
    if (
        summaries.ndim != 3
        or summaries.shape[0] != 8
        or summaries.shape[2] != 768
        or not 0 < summaries.shape[1] <= 512
        or summaries.shape[1] % 2
        or text.ndim != 2
        or text.shape[1] != 1152
        or not 0 < text.shape[0] <= 1024
        or tensors["timestamps"].shape != (summaries.shape[1],)
        or tensors["valid_frame_mask"].shape != (summaries.shape[1],)
        or tensors["text_mask"].shape != (text.shape[0],)
        or not tensors["valid_frame_mask"].all()
        or not tensors["text_mask"].all()
    ):
        raise RuntimeError("summary cache frame/text geometry or validity differs")


def write_record(
    root: Path,
    example_id: str,
    binding_sha256: str,
    summaries: torch.Tensor,
    text: torch.Tensor,
    timestamps: torch.Tensor,
    valid_frame_mask: torch.Tensor,
    text_mask: torch.Tensor,
) -> Path:
    """Publish native-precision tensors, then their create-only completion receipt.

    Args:
        root (Path): Independent cache root.
        example_id (str): Exact roster example identifier.
        binding_sha256 (str): Producer digest covering all frozen input identity.
        summaries (torch.Tensor): Eight mean taps, BF16 ``(8,F,768)``.
        text (torch.Tensor): Frozen tail/final-normalized FP32 ``(T,1152)``.
        timestamps (torch.Tensor): Model-clock FP32 seconds ``(F,)``.
        valid_frame_mask (torch.Tensor): All-real frames, bool ``(F,)``.
        text_mask (torch.Tensor): Original valid tokens, bool ``(T,)``.
    Returns:
        Path: JSON receipt; repeating identical work does not rewrite either file.
    Raises:
        RuntimeError: An existing output conflicts or the tensor contract differs.
        ValueError: The example/binding identity is invalid.
        OSError: Immutable publication fails.
    """
    tensor_path: Path
    receipt_path: Path
    tensor_path, receipt_path = record_paths(root, example_id)
    identity: dict[str, str] = _identity(example_id, binding_sha256)
    tensors: dict[str, torch.Tensor] = {  # Shapes are documented in Args above.
        name: tensor.detach().cpu().contiguous()
        for name, tensor in (
            ("summaries", summaries),
            ("text", text),
            ("timestamps", timestamps),
            ("valid_frame_mask", valid_frame_mask),
            ("text_mask", text_mask),
        )
    }
    _require_tensors(tensors)
    # A single metadata entry avoids unordered metadata changing replay bytes.
    payload: bytes = save(tensors, metadata={"identity": canonical_json(identity)})
    publish_create_only_bytes(tensor_path, payload, label="M6.11 summary tensors")
    publish_create_only_json(
        receipt_path,
        {**identity, "tensor_sha256": hashlib.sha256(payload).hexdigest()},
        label="M6.11 summary receipt",
    )
    return receipt_path


def _read_receipt(root: Path, example_id: str, binding_sha256: str) -> dict[str, str]:
    """Read a completed record identity without scanning its feature tensors.

    Args:
        root (Path): Independent cache root.
        example_id (str): Exact roster example identifier.
        binding_sha256 (str): Expected frozen input/checkpoint binding.
    Returns:
        dict[str, str]: Authenticated identity fields and recorded tensor digest.
    Raises:
        RuntimeError: The receipt or tensor file is unsafe or identity differs.
        OSError: The completion receipt cannot be read.
    """
    tensor_path: Path
    receipt_path: Path
    tensor_path, receipt_path = record_paths(root, example_id)
    identity: dict[str, str] = _identity(example_id, binding_sha256)
    if any(
        path.is_symlink() or not path.is_file() for path in (tensor_path, receipt_path)
    ):
        raise RuntimeError(f"summary record is incomplete or unsafe: {example_id}")
    value: object = json.loads(receipt_path.read_bytes())
    if (
        not isinstance(value, dict)
        or set(value) != {*identity, "tensor_sha256"}
        or any(value.get(key) != expected for key, expected in identity.items())
        or not isinstance(value.get("tensor_sha256"), str)
    ):
        raise RuntimeError(f"summary record identity differs: {example_id}")
    receipt: dict[str, str] = cast(dict[str, str], value)
    _identity(example_id, receipt["tensor_sha256"])
    return receipt


def read_record(
    root: Path,
    example_id: str,
    binding_sha256: str,
    *,
    expected_tensor_sha256: str | None = None,
) -> dict[str, torch.Tensor]:
    """Read authenticated frozen tensors once, preserving their native dtypes.

    Args:
        root (Path): Independent cache root.
        example_id (str): Exact roster example identifier.
        binding_sha256 (str): Expected frozen input/checkpoint binding.
        expected_tensor_sha256 (str | None): Optional tensor digest pinned from
            the authenticated manifest receipt when the dataset was created.
    Returns:
        dict[str, torch.Tensor]: CPU summaries/text/clock/masks; no batch dimension.
    Raises:
        RuntimeError: Completion, identity, content or tensor contracts differ.
        OSError: Tensor or receipt bytes cannot be read.
    """
    receipt: dict[str, str] = _read_receipt(root, example_id, binding_sha256)
    if (
        expected_tensor_sha256 is not None
        and receipt["tensor_sha256"] != expected_tensor_sha256
    ):
        raise RuntimeError(f"summary record pinned tensor digest differs: {example_id}")
    tensor_path: Path = record_paths(root, example_id)[0]
    payload: bytes = tensor_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != receipt["tensor_sha256"]:
        raise RuntimeError(f"summary record tensor digest differs: {example_id}")
    tensors: dict[str, torch.Tensor] = load(payload)  # Shapes match DTYPES boundary.
    _require_tensors(tensors)
    return tensors


def aggregate_manifest(
    root: Path,
    records: Sequence[tuple[str, str]],
    *,
    inventory: Mapping[str, str],
    checkpoint: Mapping[str, object],
) -> Path:
    """Bind selected ordered receipts with a thin, create-only cache manifest.

    Args:
        root (Path): Cache root; the manifest's parent defines record paths.
        records (Sequence[tuple[str, str]]): Exact selected (example ID, binding SHA).
        inventory (Mapping[str, str]): Producing selected-roster path and SHA-256.
        checkpoint (Mapping[str, object]): Frozen E10 identity including model_sha256.
    Returns:
        Path: Completed manifest.json; no feature tensor rescan is performed.
    Raises:
        RuntimeError: A selected record is unfinished, foreign or duplicated.
        ValueError: Required roster/checkpoint bindings are absent or malformed.
        OSError: Receipt reads or immutable manifest publication fails.
    """
    if (
        set(inventory) != {"path", "sha256"}
        or not Path(inventory["path"]).is_absolute()
        or not isinstance(checkpoint.get("model_sha256"), str)
    ):
        raise ValueError("summary manifest requires roster and frozen model bindings")
    _identity("inventory", inventory["sha256"])
    _identity("checkpoint", cast(str, checkpoint["model_sha256"]))
    if not records or len({example_id for example_id, _ in records}) != len(records):
        raise RuntimeError("summary manifest roster is empty or has duplicate examples")

    def entry(record: tuple[str, str]) -> dict[str, str]:
        """Authenticate one tiny completion receipt without reading feature tensors.

        Args:
            record (tuple[str, str]): Exact example ID and frozen input binding.
        Returns:
            dict[str, str]: Ordered manifest entry.
        Raises:
            RuntimeError: The receipt is missing or its frozen identity differs.
            OSError: The receipt cannot be read.
        """
        example_id, binding_sha256 = record
        _read_receipt(root, example_id, binding_sha256)
        receipt_path: Path = record_paths(root, example_id)[1]
        return {
            "example_id": example_id,
            "binding_sha256": binding_sha256,
            "path": str(receipt_path.relative_to(root)),
            "sha256": file_sha256(receipt_path),
        }

    # These independent Lustre metadata reads are I/O-bound. map retains the
    # caller's roster order and propagates errors before any final publication.
    entries: list[dict[str, str]]
    with ThreadPoolExecutor(max_workers=32) as executor:
        entries = list(executor.map(entry, records))
    manifest: Path = root / "manifest.json"
    publish_create_only_json(
        manifest,
        {
            "schema_version": MANIFEST_SCHEMA,
            "inventory": dict(inventory),
            "checkpoint": dict(checkpoint),
            "records": entries,
        },
        label="M6.11 summary-cache manifest",
    )
    return manifest
