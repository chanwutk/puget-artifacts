#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build disjoint M6.13 V2 joint-mask plans from already-published artifacts."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exprs/M6.5"))
import duckdb  # noqa: E402
import m65  # noqa: E402,F401 -- existing artifact helpers need this bootstrap.
from m6332.artifact import QWEN_PROTOCOL  # noqa: E402
from m6332.selection import KEEP_FRACTIONS  # noqa: E402
from m634.hash_utils import file_sha256  # noqa: E402
from m634.json_utils import canonical_json  # noqa: E402
from m634.publication import publish_create_only_json  # noqa: E402
from m65.artifact import read_bound_json  # noqa: E402

# V2 keeps the V1 seven-k verifier and changes only the score tensor.
PROTOCOL: dict[str, object] = {
    **QWEN_PROTOCOL,
    "printed_timestamps": "exact_sampled_pair_mean",
    "mask_policy": "spatial_temporal_probability_product_global_topk",
}
# Select the smaller mask in the first neighboring successful pair.
SELECTION: str = "first_adjacent_correct_pair_keep_smaller"


def _parse_binding(value: str) -> dict[str, str]:
    """Parse one ``PATH:SHA256`` argument without confusing path separators.

    Args:
        value (str): Absolute path followed by its SHA-256.
    Returns:
        dict[str, str]: Path/digest binding.
    Raises:
        argparse.ArgumentTypeError: Value is malformed.
    """
    path, separator, digest = value.rpartition(":")
    if (
        not separator
        or not Path(path).is_absolute()
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise argparse.ArgumentTypeError("binding must be ABSOLUTE_PATH:SHA256")
    return {"path": path, "sha256": digest}


def _parse_allocation(value: str) -> tuple[str, int, int, int, int]:
    """Parse one existing allocation's equal per-GPU resource contract.

    Args:
        value (str): ``JID:NODES:GPUS_PER_NODE:CPUS_PER_GPU:MEM_GIB_PER_GPU``.
    Returns:
        tuple[str, int, int, int, int]: Parsed allocation fields.
    Raises:
        argparse.ArgumentTypeError: Field count or resources are invalid.
    """
    fields: list[str] = value.split(":")
    if len(fields) != 5:
        raise argparse.ArgumentTypeError("allocation needs five colon fields")
    jid: str = fields[0]
    try:
        resources: tuple[int, int, int, int] = (
            int(fields[1]),
            int(fields[2]),
            int(fields[3]),
            int(fields[4]),
        )
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "allocation resources must be integers"
        ) from error
    if not jid.isdigit() or any(resource < 1 for resource in resources):
        raise argparse.ArgumentTypeError("allocation fields must be positive")
    return jid, *resources


def _records(binding: Mapping[str, str], split: str) -> list[dict[str, object]]:
    """Project only fields needed by joint scoring and Qwen from a large roster.

    Args:
        binding (Mapping[str, str]): Exact M6.11 Qwen-correct labels file.
        split (str): Train or validation label.
    Returns:
        list[dict[str, object]]: Compact ordered records with original example IDs.
    Raises:
        RuntimeError: Input digest or record identity differs.
    """
    path: Path = Path(binding["path"])
    if file_sha256(path) != binding["sha256"]:
        raise RuntimeError(f"V2 roster digest differs: {path}")
    projection: str = (
        "STRUCT(example_id VARCHAR,context_id VARCHAR,example STRUCT("
        "row JSON,roster_row JSON,clock_provenance JSON))[]"
    )
    with duckdb.connect(config={"threads": 2, "memory_limit": "16GB"}) as connection:
        rows: list[tuple[str, str, str, str, str]] = connection.execute(
            "SELECT r.example_id,r.context_id,r.example.row,r.example.roster_row,"
            "r.example.clock_provenance FROM read_json(?,columns={records: ?},"
            "maximum_object_size=?),UNNEST(records) AS item(r) ORDER BY r.example_id",
            [str(path), projection, max(1048576, path.stat().st_size)],
        ).fetchall()
    records: list[dict[str, object]] = []
    for example_id, context_id, row, roster, clock in rows:
        decoded_row: dict[str, object] = json.loads(row)
        if decoded_row.get("example_id") != example_id:
            raise RuntimeError("V2 roster example identity differs")
        records.append(
            {
                "example_id": example_id,
                "context_id": context_id,
                "split": split,
                "example": {
                    "row": decoded_row,
                    "roster_row": json.loads(roster),
                    "clock_provenance": json.loads(clock),
                },
            }
        )
    return records


def _summary_index(
    binding: Mapping[str, str], *, expected_inventory: Mapping[str, str] | None = None
) -> tuple[Path, dict[str, str]]:
    """Authenticate one summary manifest and index example-to-input bindings.

    Args:
        binding (Mapping[str, str]): Summary-cache manifest path and digest.
        expected_inventory (Mapping[str, str] | None): Exact selected labels, when bound.
    Returns:
        tuple[Path, dict[str, str]]: Cache root and per-example binding SHA.
    Raises:
        RuntimeError: Schema, selected-label binding, root or membership differs.
    """
    path: Path = Path(binding["path"])
    manifest: dict[str, object] = read_bound_json(path, binding["sha256"])
    if manifest.get("schema_version") != "m611-summary-cache-v1" or (
        expected_inventory is not None
        and manifest.get("inventory") != dict(expected_inventory)
    ):
        raise RuntimeError("V2 summary cache schema or selected-label binding differs")
    record_root: object = manifest.get("record_root")
    if record_root is not None and (
        not isinstance(record_root, str)
        or not Path(record_root).is_absolute()
        or Path(record_root).is_symlink()
        or not Path(record_root).is_dir()
    ):
        raise RuntimeError("V2 summary cache record root is missing or unsafe")
    rows: Sequence[Mapping[str, object]] = cast(
        Sequence[Mapping[str, object]], manifest["records"]
    )
    index: dict[str, str] = {
        cast(str, row["example_id"]): cast(str, row["binding_sha256"]) for row in rows
    }
    if len(index) != len(rows):
        raise RuntimeError("V2 summary cache contains duplicate examples")
    return Path(record_root) if isinstance(record_root, str) else path.parent, index


def _spatial_index(spatial_root: Path) -> dict[str, dict[str, str]]:
    """Index all reused and newly-generated V1 spatial logits.

    Args:
        spatial_root (Path): Published M6.13 V1 work-input directory.
    Returns:
        dict[str, dict[str, str]]: Example-to-safetensors path/key/digest.
    Raises:
        RuntimeError: Reuse sources or generated gap outputs are incomplete.
    """
    reuse_path: Path = spatial_root / "reuse.json"
    reuse: dict[str, object] = read_bound_json(reuse_path, file_sha256(reuse_path))
    sources_binding: Mapping[str, object] = cast(Mapping[str, object], reuse["sources"])
    sources: dict[str, object] = read_bound_json(
        Path(cast(str, sources_binding["path"])),
        cast(str, sources_binding["sha256"]),
    )
    source_by_path: dict[str, Mapping[str, object]] = {
        cast(str, source["path"]): source
        for source in cast(Sequence[Mapping[str, object]], sources["sources"])
    }
    result: dict[str, dict[str, str]] = {}
    reused: Sequence[Mapping[str, object]] = cast(
        Sequence[Mapping[str, object]], reuse["records"]
    )
    for row in reused:
        example_id: str = cast(str, row["example_id"])
        if example_id in result:
            raise RuntimeError(
                f"V2 spatial logits contain duplicate examples: {example_id}"
            )
        shard: str = cast(str, row["shard_dir"])
        source: Mapping[str, object] = source_by_path[shard]
        result[example_id] = {
            "path": str(Path(shard) / "reference_scores.safetensors"),
            "key": cast(str, row["reference_scores_key"]),
            "sha256": cast(
                str,
                cast(Mapping[str, object], source["files"])[
                    "reference_scores.safetensors"
                ],
            ),
        }
    spatial_plan: Path = spatial_root / "spatial.plan.json"
    plan: dict[str, object] = read_bound_json(spatial_plan, file_sha256(spatial_plan))
    output: Path = Path(cast(str, plan["output_dir"]))
    for row in cast(Sequence[Mapping[str, object]], plan["records"]):
        example_id: str = cast(str, row["example_id"])
        if example_id in result:
            raise RuntimeError(
                f"V2 spatial logits contain duplicate examples: {example_id}"
            )
        sample: Path = (
            output / "samples" / hashlib.sha256(example_id.encode()).hexdigest()
        )
        completed: dict[str, object] = read_bound_json(
            sample / "result.json", file_sha256(sample / "result.json")
        )
        expected_binding: str = hashlib.sha256(
            canonical_json(
                {
                    "example": row["example"],
                    "teacher": plan["source_export"],
                    "qwen": plan["qwen"],
                }
            ).encode()
        ).hexdigest()
        if (
            completed.get("schema_version") != "m613-spatial-gap-result-v1"
            or completed.get("complete") is not True
            or completed.get("example_id") != example_id
            or completed.get("context_id") != row["context_id"]
            or completed.get("split") != row["split"]
            or completed.get("binding_sha256") != expected_binding
        ):
            raise RuntimeError(
                f"V2 spatial gap result differs from its plan: {example_id}"
            )
        teacher: Mapping[str, object] = cast(
            Mapping[str, object], completed["teacher_logits"]
        )
        result[example_id] = {
            "path": cast(str, teacher["path"]),
            "key": "teacher_logits",
            "sha256": cast(str, teacher["sha256"]),
        }
    return result


def _buckets(records: Sequence[Mapping[str, object]], count: int) -> list[list[int]]:
    """Balance whole videos by seven Qwen calls times fine-token geometry.

    Args:
        records (Sequence[Mapping[str, object]]): Complete compact V2 population.
        count (int): One bucket per available isolated GPU.
    Returns:
        list[list[int]]: Disjoint record indices; videos never split.
    Raises:
        ValueError: No GPU buckets are available.
    """
    if count < 1:
        raise ValueError("joint scoring requires at least one GPU bucket")
    groups: dict[str, list[int]] = {}
    costs: dict[str, int] = {}
    for index, record in enumerate(records):
        row: Mapping[str, object] = cast(
            Mapping[str, object],
            cast(Mapping[str, object], record["example"])["row"],
        )
        video: str = cast(str, row["media_sha256"])
        groups.setdefault(video, []).append(index)
        costs[video] = costs.get(video, 0) + 7 * cast(int, row["cube_count"]) * cast(
            int, row["grid_height"]
        ) * cast(int, row["grid_width"])
    buckets: list[list[int]] = [[] for _ in range(count)]
    queue: list[tuple[int, int]] = [(0, index) for index in range(count)]
    heapq.heapify(queue)
    for video in sorted(groups, key=lambda value: (-costs[value], value)):
        cost, bucket = heapq.heappop(queue)
        buckets[bucket].extend(groups[video])
        heapq.heappush(queue, (cost + costs[video], bucket))
    return buckets


def prepare(args: argparse.Namespace) -> Path:
    """Publish one V2 part per GPU and bind each existing allocation to it.

    Args:
        args (argparse.Namespace): Fully parsed authenticated input bindings.
    Returns:
        Path: Thin index binding all part and allocation plans.
    Raises:
        RuntimeError: Existing masks/caches do not cover the exact roster once.
    """
    allocations: list[tuple[str, int, int, int, int]] = args.allocation
    if len({jid for jid, *_ in allocations}) != len(allocations):
        raise ValueError("joint scoring allocation IDs must be unique")
    part_count: int = sum(nodes * gpus for _, nodes, gpus, _, _ in allocations)
    records: list[dict[str, object]] = []
    cache_indices: dict[str, tuple[Path, dict[str, str]]] = {}
    for split, labels, cache_manifest in (
        ("train", args.train_labels, args.train_cache),
        ("validation", args.validation_labels, args.validation_cache),
    ):
        selected: list[dict[str, object]] = _records(labels, split)
        cache_indices[split] = _summary_index(cache_manifest, expected_inventory=labels)
        records.extend(selected)
    spatial: dict[str, dict[str, str]] = _spatial_index(args.spatial_root)
    for record in records:
        example_id: str = cast(str, record["example_id"])
        split: str = cast(str, record["split"])
        cache_root, cache = cache_indices[split]
        if example_id not in spatial or example_id not in cache:
            raise RuntimeError(f"V2 score/cache coverage is incomplete: {example_id}")
        record["spatial_logits"] = spatial[example_id]
        record["summary_cache"] = {
            "root": str(cache_root),
            "binding_sha256": cache[example_id],
        }
    if len(records) != len({cast(str, row["example_id"]) for row in records}):
        raise RuntimeError("V2 train/validation roster contains duplicate examples")
    buckets: list[list[int]] = _buckets(records, part_count)
    args.output_root.mkdir(parents=True, exist_ok=True)
    master: Path = args.output_root / "joint.plan.json"
    publish_create_only_json(
        master,
        {
            "schema_version": "m613-v2-joint-plan-v1",
            "source_manifest_sha256": args.worker_source_manifest_sha256,
            "keep_fractions": list(KEEP_FRACTIONS),
            "qwen": PROTOCOL,
            "selection": SELECTION,
            "temporal_training_plan": args.temporal_training_plan,
            "temporal_checkpoint": {
                "path": str(args.temporal_checkpoint),
                "sha256": file_sha256(args.temporal_checkpoint / "model.safetensors"),
                "model_sha256": file_sha256(
                    args.temporal_checkpoint / "model.safetensors"
                ),
            },
            "output_dir": str(args.result_root),
            "records": records,
            "buckets": buckets,
        },
        label="M6.13 V2 joint-mask plan",
    )
    master_binding: dict[str, str] = {
        "path": str(master),
        "sha256": file_sha256(master),
    }
    cursor: int = 0
    allocation_bindings: dict[str, dict[str, str]] = {}
    for jid, nodes, gpus, cpus, memory in allocations:
        slots: int = nodes * gpus
        part_ids: range = range(cursor, cursor + slots)
        cursor += slots
        allocation: Path = args.output_root / "allocations" / jid / "plan.json"
        allocation.parent.mkdir(parents=True, exist_ok=True)
        publish_create_only_json(
            allocation,
            {
                "schema_version": "m611-generation-allocation-v1",
                "output_dir": str(
                    args.result_root / "allocations" / jid / args.output_root.name
                ),
                "worker_source": {
                    "path": str(args.worker_source),
                    "sha256": args.worker_source_manifest_sha256,
                },
                "nodes": nodes,
                "gpus_per_node": gpus,
                "cpus_per_gpu": cpus,
                "memory_gib_per_gpu": memory,
                "interpreters": {
                    "mask": args.python,
                    "cache": args.python,
                },
                "entrypoints": {"mask": "exprs/M6.13/spatial_masks.py"},
                "work": [
                    {"role": "mask", "plan": master_binding, "part_id": part_id}
                    for part_id in part_ids
                ],
            },
            label="M6.13 V2 allocation assignment",
        )
        allocation_bindings[jid] = {
            "path": str(allocation),
            "sha256": file_sha256(allocation),
        }
    index: Path = args.output_root / "index.json"
    publish_create_only_json(
        index,
        {
            "schema_version": "m613-v2-joint-index-v1",
            "sample_count": len(records),
            "part_count": part_count,
            "plan": master_binding,
            "allocations": allocation_bindings,
        },
        label="M6.13 V2 joint-mask index",
    )
    return index


def main(argv: Sequence[str] | None = None) -> int:
    """Parse exact artifact/allocation bindings and publish V2 control files.

    Args:
        argv (Sequence[str] | None): Explicit arguments or process command line.
    Returns:
        int: Zero after immutable plan publication.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "train-labels",
        "validation-labels",
        "train-cache",
        "validation-cache",
        "temporal-training-plan",
    ):
        parser.add_argument(f"--{name}", type=_parse_binding, required=True)
    for name in (
        "spatial-root",
        "temporal-checkpoint",
        "worker-source",
        "output-root",
        "result-root",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--worker-source-manifest-sha256", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument(
        "--allocation", action="append", type=_parse_allocation, required=True
    )
    args: argparse.Namespace = parser.parse_args(argv)
    # Both helpers expect a binding object; keep argparse's explicit path+digest.
    prepare(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
