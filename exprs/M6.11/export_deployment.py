# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Export M6.11's temporal-only wrapper into the existing native model namespace.

The create-only provenance receipt is published last and marks completion.
Downstream plans must wait for export success and verify that receipt.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

# Standalone experiment entrypoints reuse the existing artifact helpers.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "exprs/M6.3.4_relevance_training"))

import torch  # noqa: E402
from m634.hash_utils import file_sha256  # noqa: E402
from m634.publication import fsync_directory, publish_create_only_json  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from stove.pruner._m41_overlay import require_sha256  # noqa: E402


def export_deployment(
    checkpoint: Path, *, expected_sha256: str, output_dir: Path
) -> str:
    """Authenticate and rename every tensor without changing its value or dtype.

    Args:
        checkpoint (Path): Completed checkpoint directory or model.safetensors.
        expected_sha256 (str): Original model-file digest from epoch validation.
        output_dir (Path): Create-only destination for weights and provenance.

    Returns:
        str: Published deployment model's SHA-256 digest.

    Raises:
        ValueError: The expected digest is not a lowercase SHA-256 string.
        RuntimeError: Input bytes, tensor namespace, or output parent is unsafe.
        FileExistsError: The output already exists, including a concurrent winner.
        OSError: Staging or create-only publication fails; no receipt means incomplete.
    """
    expected: str = require_sha256(expected_sha256, field="checkpoint_sha256")
    original: Path = (
        checkpoint / "model.safetensors" if checkpoint.is_dir() else checkpoint
    )
    if original.is_symlink() or not original.is_file():
        raise RuntimeError(f"checkpoint model is missing or indirect: {original}")
    if file_sha256(original) != expected:
        raise RuntimeError("original checkpoint SHA-256 differs")
    state: dict[str, torch.Tensor] = load_file(  # Original per-parameter shapes.
        original, device="cpu"
    )
    if not state or any(not name.startswith("model.source.") for name in state):
        raise RuntimeError("M6.11 checkpoint requires every key under model.source.")
    renamed: dict[str, torch.Tensor] = {  # Same per-parameter shapes and storage.
        "model." + name.removeprefix("model.source."): tensor
        for name, tensor in state.items()
    }
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"deployment output already exists: {output_dir}")
    if output_dir.parent.is_symlink():
        raise RuntimeError(f"deployment output parent is indirect: {output_dir.parent}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}.incomplete-", dir=output_dir.parent
    ) as temporary:
        weights: Path = Path(temporary) / "model.safetensors"
        save_file(renamed, str(weights), metadata={"format": "pt"})
        derived_sha256: str = file_sha256(weights)
        # Recheck the input before publishing evidence for the loaded tensors.
        if file_sha256(original) != expected:
            raise RuntimeError("original checkpoint changed during export")
        with weights.open("rb") as stream:
            os.fsync(stream.fileno())
        # A same-filesystem hard link atomically publishes complete weights and
        # refuses to replace any existing destination, including a concurrent one.
        os.link(weights, output_dir / "model.safetensors")
        fsync_directory(output_dir)
        # Publish the receipt only after the complete weight file is durable.
        publish_create_only_json(
            output_dir / "provenance.json",
            {
                "schema_version": "m611-native-deployment-export-v1",
                "original": {"path": str(original.resolve()), "sha256": expected},
                "derived": {"path": "model.safetensors", "sha256": derived_sha256},
                "namespace": {"from": "model.source.", "to": "model."},
                "tensor_count": len(renamed),
            },
            label="M6.11 deployment provenance",
        )
        fsync_directory(output_dir)
        fsync_directory(output_dir.parent)
    return derived_sha256


def main(argv: Sequence[str] | None = None) -> int:
    """Run the one-time exporter without submitting or changing an allocation.

    Args:
        argv (Sequence[str] | None): Explicit command arguments, or process argv.

    Returns:
        int: Zero after publishing the new deployment directory.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args: argparse.Namespace = parser.parse_args(argv)
    export_deployment(
        args.checkpoint,
        expected_sha256=args.checkpoint_sha256,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
