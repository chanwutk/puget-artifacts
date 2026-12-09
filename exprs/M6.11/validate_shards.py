# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shard an original M6.11 validator without changing its model or result schema.

Each GPU runs the original producer's ``validate_dataset`` on modulo rows.
The CPU reducer republishes those native rows and invokes the same function
with every row already saved, preserving its exact canonical-order reduction.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
import os
import sys
from collections.abc import Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast, Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    import torch

# The new source supplies orchestration only; all model/data imports are old.
ROOT: Path = Path(__file__).resolve().parents[2]


class NativeDataset(Protocol):
    """Describe only the original validator's dataset interface.

    Attributes:
        source (SimpleNamespace): Original source with example identities.
        targets (tuple[torch.Tensor, ...]): Original per-example frame labels.
    """

    source: SimpleNamespace
    targets: tuple[torch.Tensor, ...]  # Each (F_i,).

    def __len__(self) -> int:
        """Return the original population size.

        Returns:
            int: Number of examples.
        """
        ...

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Load one original cached input.

        Args:
            index (int): Original inventory position.
        Returns:
            dict[str, torch.Tensor]: Unbatched native inputs.
        """
        ...


class ShardDataset:
    """Expose a modulo subset to the unchanged original validator.

    Attributes:
        dataset (NativeDataset): Authenticated full population.
        indices (tuple[int, ...]): Disjoint original positions for this worker.
        source (SimpleNamespace): Subset identity interface expected natively.
        targets (tuple[torch.Tensor, ...]): Unmodified frame targets.
        example_ids (tuple[str, ...]): Subset IDs, also compatible with newer readers.
        is_temporal (tuple[bool, ...]): Original localized/replay flags.
    """

    def __init__(self, dataset: NativeDataset, count: int, index: int) -> None:
        """Select rows without changing features, clocks or supervision.

        Args:
            dataset (NativeDataset): Full original dataset.
            count (int): Positive number of disjoint shards.
            index (int): This shard's zero-based index.
        Returns:
            None.
        Raises:
            ValueError: Shard geometry is invalid.
        """
        if count < 1 or not 0 <= index < count:
            raise ValueError("require num-shards > 0 and a valid shard-index")
        self.dataset: NativeDataset = dataset
        self.indices: tuple[int, ...] = tuple(range(index, len(dataset), count))
        self.example_ids: tuple[str, ...] = tuple(
            dataset.source.labels.example_ids[position] for position in self.indices
        )
        self.is_temporal: tuple[bool, ...] = tuple(
            dataset.source.labels.is_temporal[position] for position in self.indices
        )
        self.source: SimpleNamespace = SimpleNamespace(
            labels=SimpleNamespace(
                example_ids=self.example_ids, is_temporal=self.is_temporal
            )
        )
        self.targets: tuple[torch.Tensor, ...] = tuple(  # Each (F_i,).
            dataset.targets[position] for position in self.indices
        )

    def __len__(self) -> int:
        """Return this worker's actual sample count.

        Returns:
            int: Subset size; no padding or repeated examples.
        """
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Delegate cache loading to the original dataset.

        Args:
            index (int): Position within this shard.
        Returns:
            dict[str, torch.Tensor]: Exact original inputs.
        """
        return self.dataset[self.indices[index]]


def shard_output(output: Path, epoch: int, count: int, index: int) -> Path:
    """Choose a separate resumable output for one modulo shard.

    Args:
        output (Path): Original canonical epoch-result path.
        epoch (int): Original epoch number, including zero.
        count (int): Fixed shard count.
        index (int): Zero-based shard index.
    Returns:
        Path: Shard result with its own adjacent native sample directory.
    """
    return (
        output.parent
        / "_shards"
        / f"epoch_{epoch:03d}"
        / (f"shard_{index:04d}_of_{count:04d}.json")
    )


def sample_path(output: Path, example_id: str) -> Path:
    """Use the original validator's hashed per-example filename.

    Args:
        output (Path): Native epoch or shard result path.
        example_id (str): Original inventory identity.
    Returns:
        Path: Native per-example JSON.
    """
    return output.with_suffix(".samples") / (
        hashlib.sha256(example_id.encode()).hexdigest() + ".json"
    )


def read_row(
    native: ModuleType,
    path: Path,
    dataset: NativeDataset,
    index: int,
    metadata: dict[str, str],
) -> dict[str, object]:
    """Authenticate a native saved row against its exact frame supervision.

    Args:
        native (ModuleType): Original producer validator.
        path (Path): Published sample path.
        dataset (NativeDataset): Full authenticated dataset.
        index (int): Original inventory position.
        metadata (dict[str, str]): Original checkpoint/source metadata.
    Returns:
        dict[str, object]: Unmodified native row.
    Raises:
        RuntimeError: Identity, supervision or loss differs.
        FileNotFoundError: The sample has not finished.
    """
    target: torch.Tensor = dataset.targets[index]  # (F_i,).
    expected: dict[str, object] = {
        "metadata": {
            **metadata,
            "example_id": dataset.source.labels.example_ids[index],
        },
        "frame_count": target.numel(),
        "positive_frames": int(target.sum()),
        "localized": dataset.source.labels.is_temporal[index],
    }
    row: dict[str, object] = native.read_bound_json(path, native.file_sha256(path))
    loss: object = row.get("temporal_loss")
    if any(row.get(key) != value for key, value in expected.items()) or (
        isinstance(loss, bool)
        or not isinstance(loss, (float, int))
        or not math.isfinite(loss)
        or loss < 0
    ):
        raise RuntimeError("saved validation shard row differs from original input")
    return row


def reduce_shards(
    native: ModuleType,
    dataset: NativeDataset,
    output: Path,
    metadata: dict[str, str],
    count: int,
) -> dict[str, object]:
    """Require every shard, then run the exact original CPU-only reduction.

    Args:
        native (ModuleType): Original producer validator.
        dataset (NativeDataset): Full original inventory in canonical order.
        output (Path): Original watcher-owned epoch result destination.
        metadata (dict[str, str]): Unchanged original validation identity.
        count (int): Fixed number of modulo shards.
    Returns:
        dict[str, object]: Exact original validation result.
    Raises:
        RuntimeError: Any shard result, population or sample identity differs.
        FileNotFoundError: A shard or sample is unfinished.
    """
    import torch

    if count < 1:
        raise ValueError("num-shards must be positive")
    epoch: int = int(metadata["epoch"])
    rows: list[dict[str, object] | None] = [None] * len(dataset)
    for rank in range(count):
        path: Path = shard_output(output, epoch, count, rank)
        result: dict[str, object] = native.read_bound_json(
            path, native.file_sha256(path)
        )
        shard: ShardDataset = ShardDataset(dataset, count, rank)
        views: dict[str, dict[str, object]] = cast(
            dict[str, dict[str, object]], result.get("views", {})
        )
        if (
            result.get("schema_version") != native.RESULT_SCHEMA
            or result.get("metadata") != metadata
            or views.get("all", {}).get("sample_count", 0) != len(shard)
        ):
            raise RuntimeError("validation shard result identity or count differs")
        for index in shard.indices:
            rows[index] = read_row(
                native,
                sample_path(path, dataset.source.labels.example_ids[index]),
                dataset,
                index,
                metadata,
            )
    # Publish only after all shards authenticate; an incomplete reduction writes
    # no canonical result and never falls through to a model forward.
    for index, row in enumerate(rows):
        assert row is not None
        native.publish_create_only_json(
            sample_path(output, dataset.source.labels.example_ids[index]),
            row,
            label="M6.11 sample validation",
        )
    return native.validate_dataset(
        None, dataset, output, metadata, device=torch.device("cpu")
    )


def load_original(args: argparse.Namespace) -> ModuleType:
    """Authenticate both sources before importing only the original model code.

    Args:
        args (argparse.Namespace): Runtime and original producer source bindings.
    Returns:
        ModuleType: Original producer's unmodified validator.
    Raises:
        RuntimeError: Source authentication or import fails.
    """
    sys.path.insert(0, str(ROOT))
    from stove.slurm import verify_source_snapshot

    verify_source_snapshot(
        ROOT,
        expected_manifest_sha256=args.source_manifest_sha256,
        verify_contents=False,
    )
    verify_source_snapshot(
        args.producer_snapshot,
        expected_manifest_sha256=args.producer_manifest_sha256,
        verify_contents=False,
    )
    # Runtime authentication imports no model modules. Drop that small namespace
    # so the original validator's stove imports cannot resolve to new code.
    for name in tuple(sys.modules):
        if name == "stove" or name.startswith("stove."):
            del sys.modules[name]
    sys.path.insert(0, str(args.producer_snapshot))
    spec: ModuleSpec | None = importlib.util.spec_from_file_location(
        "m611_original_sharded_validator",
        args.producer_snapshot / "exprs/M6.11/validate.py",
    )
    assert spec is not None and spec.loader is not None
    native: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = native
    spec.loader.exec_module(native)
    return native


def main(argv: Sequence[str] | None = None) -> int:
    """Run one native modulo shard or reduce finished shards without a GPU.

    Args:
        argv (Sequence[str] | None): Explicit arguments or process command line.
    Returns:
        int: Zero after native validation or canonical aggregation completes.
    Raises:
        RuntimeError: Source, original plan/checkpoint or CUDA contract differs.
        ValueError: Shard geometry is invalid.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    for name in ("training-plan", "marker", "output", "log-file", "producer-snapshot"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in (
        "training-plan-sha256",
        "source-manifest-sha256",
        "producer-manifest-sha256",
    ):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--reduce-only", action="store_true")
    args: argparse.Namespace = parser.parse_args(argv)
    if args.num_shards < 1 or (
        not args.reduce_only
        and (args.shard_index is None or not 0 <= args.shard_index < args.num_shards)
    ):
        raise ValueError("require positive num-shards and a valid worker shard-index")
    native: ModuleType = load_original(args)
    import torch

    preparation: ModuleType = native._entrypoint(
        "m611_original_sharded_prepare",
        args.producer_snapshot / "exprs/M6.11/prepare.py",
    )
    plan: dict[str, object] = native.read_bound_json(
        args.training_plan, args.training_plan_sha256
    )
    preparation.verify_training_plan(plan)
    epoch, step, checkpoint = native.legacy._ready_marker(
        args.marker, args.training_plan_sha256
    )
    if (
        epoch != args.epoch
        or checkpoint.resolve().parent != Path(cast(str, plan["output_dir"])).resolve()
    ):
        raise RuntimeError("ready checkpoint differs from original epoch/run")
    validation: dict[str, object] = native.binding(plan, "validation_data")
    metadata: dict[str, str] = {
        "epoch": str(epoch),
        "step": str(step),
        "pooling": cast(str, plan["pooling"]),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_model_sha256": native.file_sha256(checkpoint / "model.safetensors"),
        "run_plan_sha256": args.training_plan_sha256,
        "validation_inventory_sha256": cast(str, validation["sha256"]),
        "validation_source_manifest_sha256": args.producer_manifest_sha256,
    }
    dataset: NativeDataset = preparation.load_temporal_dataset(plan, "validation")
    if args.reduce_only:
        reduce_shards(native, dataset, args.output, metadata, args.num_shards)
        return 0
    if os.environ.get("STOVE_ENFORCE_FA", "1") != "1" or (
        not torch.cuda.is_available() or torch.cuda.device_count() != 1
    ):
        raise RuntimeError("validation shard requires one isolated CUDA GPU and Flash")
    index: int = args.shard_index
    shard: ShardDataset = ShardDataset(dataset, args.num_shards, index)
    output: Path = shard_output(args.output, epoch, args.num_shards, index)
    native.setup_logger("m611.validate_shards", args.log_file)
    # Resume the original serial validator's already-published rows, if any.
    for position in shard.indices:
        existing: Path = sample_path(
            args.output, dataset.source.labels.example_ids[position]
        )
        if existing.exists():
            native.publish_create_only_json(
                sample_path(output, dataset.source.labels.example_ids[position]),
                read_row(native, existing, dataset, position, metadata),
                label="M6.11 sample validation",
            )
    device: torch.device = torch.device("cuda:0")
    module: torch.nn.Module = native.restore_module(plan, checkpoint).to(device)
    native.validate_dataset(module, shard, output, metadata, device=device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
