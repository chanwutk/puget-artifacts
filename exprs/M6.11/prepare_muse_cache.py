# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reuse existing S1 mean records with the exact original-Muse frame targets.

Only small labels/receipts are read or published. No frozen model runs and no
feature tensors are copied. The original labels and Qwen-verified labels remain
separate experiments despite sharing their checkpoint-independent cache inputs.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import cast, Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from data import TemporalDataset

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import prepare_v2 as preparation  # noqa: E402
from m633.clock import frames_to_cubes, TemporalRange  # noqa: E402
from m634.hash_utils import file_sha256  # noqa: E402
from m634.loss import ClassMass  # noqa: E402
from m634.publication import publish_create_only_json  # noqa: E402
from m65.artifact import binding, read_bound_json  # noqa: E402
from m65.data import (  # noqa: E402
    DATA_SCHEMA,
    RoutedFeatureStore,
    UnifiedDataset,
    UnifiedLabelView,
)
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report_safe  # noqa: E402
from summary_cache import _read_receipt, MANIFEST_SCHEMA, record_paths  # noqa: E402
from v2_data import LABEL_SCHEMA  # noqa: E402


def original_labels(
    plan: Mapping[str, object],
    original_binding: Mapping[str, str],
    split: Literal["train", "validation"],
) -> dict[str, object]:
    """Project raw Muse targets with the same reader and exact clock as the old run.

    Args:
        plan (Mapping[str, object]): Authenticated original-Muse V1 mean plan.
        original_binding (Mapping[str, str]): Historical plan path and digest.
        split (Literal["train", "validation"]): Unchanged original membership.
    Returns:
        dict[str, object]: Complete frame labels, including original replay.
    Raises:
        RuntimeError: Original count or class mass changes.
        ValueError: A localized row lacks valid original Muse intervals.
    """
    data: ModuleType = preparation.sibling("data")
    inventory_binding: dict[str, object] = binding(
        plan, "data" if split == "train" else "validation_data"
    )
    inventory: dict[str, object] = read_bound_json(
        Path(cast(str, inventory_binding["path"])),
        cast(str, inventory_binding["sha256"]),
    )
    if (
        inventory.get("schema_version") != DATA_SCHEMA
        or inventory.get("split") != split
    ):
        raise RuntimeError("original-Muse inventory schema or split differs")
    exports: dict[str, object] = cast(dict[str, object], plan["muse_exports"])
    llava: dict[str, str] = cast(dict[str, str], exports["llava"])
    video: list[dict[str, str]] = cast(list[dict[str, str]], exports["videomarathon"])
    ranges: dict[str, tuple[TemporalRange, ...]] = data.load_muse_ranges(
        (Path(llava["path"]), llava["sha256"]),
        tuple((Path(row["path"]), row["sha256"]) for row in video),
    )
    # TemporalDataset's constructor needs only labels. Empty feature routes ensure
    # this target-only CPU preparation never opens the unused prefix stores.
    source_labels: UnifiedLabelView = UnifiedLabelView(
        inventory,
        cast(str, inventory_binding["sha256"]),
        tuple(cast(list[dict[str, object]], inventory["examples"])),
        (),
        {},
        (),
    )
    source: UnifiedDataset = UnifiedDataset(
        source_labels,
        RoutedFeatureStore({}, {}),
        RoutedFeatureStore({}, {}),
    )
    dataset: TemporalDataset = data.TemporalDataset(source, ranges)
    records: list[dict[str, object]] = []
    for entry, example_id, localized, target in zip(
        dataset.source.labels.examples,
        dataset.example_ids,
        dataset.is_temporal,
        dataset.targets,
        strict=True,
    ):
        row: dict[str, object] = cast(dict[str, object], entry["row"])
        provenance: dict[str, object] = cast(
            dict[str, object], entry["clock_provenance"]
        )
        frames: list[bool] = target.tolist()
        records.append(
            {
                "example_id": example_id,
                "context_id": row["context_id"],
                "is_temporal": localized,
                "frame_mask": frames,
                "cube_mask": list(frames_to_cubes(frames)),
                "timestamps_seconds": provenance["timestamps_seconds"],
            }
        )
    count_key: str = "sample_count" if split == "train" else "validation_sample_count"
    if len(records) != plan[count_key]:
        raise RuntimeError("original-Muse label membership changed")
    payload: dict[str, object] = {
        "schema_version": LABEL_SCHEMA,
        "data_variant": "original_muse",
        "split": split,
        "inventory": binding(plan, "data" if split == "train" else "validation_data"),
        "original_training_plan": dict(original_binding),
        "muse_exports": plan["muse_exports"],
        "records": records,
        "sample_count": len(records),
        "discarded": [],
        "discarded_example_ids": [],
    }
    if split == "train":
        mass: ClassMass = dataset.class_mass()
        values: dict[str, float] = {
            "positive": mass.positive,
            "negative": mass.negative,
            "pos_weight": mass.pos_weight,
        }
        expected: dict[str, float] = cast(
            dict[str, dict[str, float]], plan["class_masses"]
        )["temporal"]
        if any(
            not math.isclose(values[key], expected[key], rel_tol=1e-12)
            for key in values
        ):
            raise RuntimeError("original-Muse frame targets changed class mass")
        payload["class_masses"] = {"temporal": values}
    return payload


def rebind_summary_manifest(
    cache_control: Mapping[str, object],
    labels: Mapping[str, object],
    labels_binding: Mapping[str, str],
    output: Path,
    *,
    workers: int = 32,
) -> Path:
    """Authenticate every original receipt and publish a thin target-rebinding manifest.

    Args:
        cache_control (Mapping[str, object]): Existing S1 summary producer control.
        labels (Mapping[str, object]): Original-Muse labels, never Qwen selections.
        labels_binding (Mapping[str, str]): New frame-label path and exact digest.
        output (Path): New thin manifest; existing cache metadata stays immutable.
        workers (int): Bounded metadata-I/O threads, default 32.
    Returns:
        Path: Authenticated original-target manifest pointing at existing records.
    Raises:
        RuntimeError: Split/input/checkpoint/receipt differs or any record is missing.
        ValueError: Worker count is not positive.
    """
    if workers < 1:
        raise ValueError("receipt verification requires positive workers")
    if (
        cache_control.get("model_version") != "V1"
        or cache_control.get("split") != labels["split"]
        or binding(cache_control, "inventory") != binding(labels, "inventory")
    ):
        raise RuntimeError("original-Muse labels and S1 cache inputs differ")
    producer: ModuleType = preparation.sibling("cache_v2")
    source_records: tuple[dict[str, object], ...] = producer.cache_records(
        cache_control
    )
    targets: dict[str, dict[str, object]] = {
        cast(str, row["example_id"]): row
        for row in cast(list[dict[str, object]], labels["records"])
    }
    if {row["example_id"] for row in source_records} != set(targets):
        raise RuntimeError("original-Muse and produced-summary coverage differ")
    root: Path = Path(cast(str, cache_control["output_dir"]))

    def receipt(record: dict[str, object]) -> dict[str, str]:
        """Check one tiny receipt and both regular-file identities, never tensor bytes.

        Args:
            record (dict[str, object]): Original physical cache input.
        Returns:
            dict[str, str]: Pinned manifest entry, or missing example ID.
        Raises:
            RuntimeError: Representation binding or sampled timestamps differ.
        """
        example_id: str = cast(str, record["example_id"])
        if record["timestamps_seconds"] != targets[example_id]["timestamps_seconds"]:
            raise RuntimeError(f"original-Muse and cached clocks differ: {example_id}")
        tensor_path: Path
        receipt_path: Path
        tensor_path, receipt_path = record_paths(root, example_id)
        if not tensor_path.exists() or not receipt_path.exists():
            return {"missing_example_id": example_id}
        digest: str = producer.cache_binding(cache_control, record)
        _read_receipt(root, example_id, digest)
        return {
            "example_id": example_id,
            "binding_sha256": digest,
            "path": str(receipt_path.relative_to(root)),
            "sha256": file_sha256(receipt_path),
        }

    entries: list[dict[str, str]]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        entries = list(executor.map(receipt, source_records))
    missing: list[str] = [
        row["missing_example_id"] for row in entries if "missing_example_id" in row
    ]
    if missing:
        publish_create_only_json(
            output.with_name(f"{output.stem}.missing.json"),
            {"record_root": str(root), "example_ids": missing},
            label="M6.11 original-Muse missing summaries",
        )
        raise RuntimeError(
            f"original-Muse summary records missing: {len(missing)}; see {output.stem}.missing.json"
        )
    publish_create_only_json(
        output,
        {
            "schema_version": MANIFEST_SCHEMA,
            "inventory": dict(labels_binding),
            "checkpoint": preparation.frozen_cache_binding(cache_control),
            "record_root": str(root),
            "records": entries,
        },
        label="M6.11 original-Muse summary manifest",
    )
    return output


def prepare(
    original_plan_path: Path,
    original_plan_sha256: str,
    cached_plan_path: Path,
    cached_plan_sha256: str,
    output_dir: Path,
    *,
    workers: int = 32,
) -> Path:
    """Reuse S1 representations without dropping any original-Muse training row.

    Args:
        original_plan_path (Path): Historical original-Muse mean training control.
        original_plan_sha256 (str): Exact original control digest.
        cached_plan_path (Path): Completed Qwen-correct S1 cached training control.
        cached_plan_sha256 (str): Exact cached control digest.
        output_dir (Path): New label/manifest/base-plan root, separate from caches.
        workers (int): Bounded metadata verifier threads, default 32.
    Returns:
        Path: Cached original-Muse base plan, retaining the old five-epoch recipe.
    Raises:
        RuntimeError: Original run, cache provenance or complete coverage differs.
    """
    original: dict[str, object] = read_bound_json(
        original_plan_path, original_plan_sha256
    )
    cached: dict[str, object] = read_bound_json(cached_plan_path, cached_plan_sha256)
    if (
        original.get("model_version") != "V1"
        or original.get("objective") != "original_muse_frame_bce"
        or original.get("pooling") != "mean"
        or cached.get("model_version") != "V1"
        or "summary_cache" not in cached
        or binding(original, "source_export") != binding(cached, "source_export")
    ):
        raise RuntimeError("original-Muse mean and reusable S1 summary plans differ")
    output_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, object] = dict(original)
    result.update(
        {
            "schema_version": "m611-training-plan-v2",
            "data_variant": "original_muse",
            "frozen_weights": binding(cached, "frozen_weights"),
            "original_training_plan": {
                "path": str(original_plan_path),
                "sha256": original_plan_sha256,
            },
            "output_dir": str(output_dir / "unused-base-training"),
        }
    )
    generation: dict[str, dict[str, object]] = cast(
        dict[str, dict[str, object]], cached["cache_generation"]
    )
    for index, split in enumerate(("train", "validation")):
        report_safe(50 * index, progress_total=(index, 2))
        labels: dict[str, object] = original_labels(
            original,
            {"path": str(original_plan_path), "sha256": original_plan_sha256},
            split,
        )
        labels_path: Path = output_dir / f"{split}.labels.json"
        publish_create_only_json(
            labels_path, labels, label="M6.11 original-Muse labels"
        )
        labels_binding: dict[str, str] = {
            "path": str(labels_path),
            "sha256": file_sha256(labels_path),
        }
        manifest: Path = rebind_summary_manifest(
            generation[split],
            labels,
            labels_binding,
            output_dir / f"{split}.summary.manifest.json",
            workers=workers,
        )
        result["data" if split == "train" else "validation_data"] = labels_binding
        result["summary_cache" if split == "train" else "validation_summary_cache"] = {
            "path": str(manifest),
            "sha256": file_sha256(manifest),
        }
    path: Path = output_dir / "original_muse.cached.plan.json"
    publish_create_only_json(path, result, label="M6.11 cached original-Muse base plan")
    publish_create_only_json(
        output_dir / "bindings.json",
        {"path": str(path), "sha256": file_sha256(path)},
        label="M6.11 original-Muse cache preparation binding",
    )
    report_safe(100.0, progress_total=(2, 2))
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Prepare small original-target metadata without GPU or scheduler operations.

    Args:
        argv (Sequence[str] | None): CLI arguments, or process arguments.
    Returns:
        int: Zero after publishing complete original-label/cache metadata.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    for name in ("original-plan", "cached-plan"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args: argparse.Namespace = parser.parse_args(argv)
    logger: logging.Logger = setup_logger(
        "m611.original_cache", args.output_dir / "prepare.log", mode="a"
    )
    path: Path = prepare(
        args.original_plan,
        args.original_plan_sha256,
        args.cached_plan,
        args.cached_plan_sha256,
        args.output_dir,
        workers=args.workers,
    )
    logger.info("published cached original-Muse targets: %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
