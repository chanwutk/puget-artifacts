#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Merge complete spatial preferences with unchanged Qwen-correct frame labels.

Only selected packed masks are copied. All seven Qwen observations and raw
teacher logits remain referenced in their original immutable artifacts.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import cast

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exprs/M6.5"))
import duckdb  # noqa: E402
import m65  # noqa: E402,F401 -- native experiment bootstrap.
import numpy as np  # noqa: E402
import torch  # noqa: E402
from m6332.artifact import decode_mask  # noqa: E402
from m6332.selection import KEEP_FRACTIONS  # noqa: E402
from m634.hash_utils import file_sha256  # noqa: E402
from m634.json_utils import canonical_json  # noqa: E402
from m634.publication import publish_create_only_json  # noqa: E402
from m65.artifact import binding, read_bound_json  # noqa: E402
from m721.artifact.rows import packed_mask_sha256  # noqa: E402
from stove.logging import setup_logger  # noqa: E402

# Frame and spatial targets remain independent; no joint-mask target is created.
LABEL_SCHEMA: str = "m613-independent-preference-labels-v1"
# Production source labels contain one large JSON object with a records array.
TEMPORAL_COLUMNS: dict[str, str] = {
    "inventory": "JSON",
    "records": "STRUCT(example_id VARCHAR,context_id VARCHAR,is_temporal BOOLEAN,"
    "frame_mask BOOLEAN[],cube_mask BOOLEAN[],timestamps_seconds DOUBLE[],"
    "padding_seconds DOUBLE,result JSON)[]",
}


def normalize_m7_mask(
    packed: bytes, shape: Sequence[int], expected_sha256: str
) -> dict[str, object]:
    """Convert native big-bit-order M7 masks to the existing little-endian codec.

    Args:
        packed (bytes): Native M7.2 C-order packed Boolean cells.
        shape (Sequence[int]): Three-dimensional cube/patch grid.
        expected_sha256 (str): Authenticated native packed-mask identity.
    Returns:
        dict[str, object]: Portable mask_shape/mask_bits_base64 target.
    Raises:
        RuntimeError: Packed content, length or trailing padding differs.
    """
    dimensions: tuple[int, int, int] = cast(tuple[int, int, int], tuple(shape))
    count: int = math.prod(dimensions)
    if (
        len(dimensions) != 3
        or len(packed) != (count + 7) // 8
        or packed_mask_sha256(dimensions, packed) != expected_sha256
    ):
        raise RuntimeError("reused M7 spatial mask identity differs")
    bits: np.ndarray = np.unpackbits(
        np.frombuffer(packed, dtype=np.uint8), bitorder="big"
    )  # (8*N,)
    if bool(bits[count:].any()):
        raise RuntimeError("reused M7 spatial mask has nonzero trailing padding")
    normalized: np.ndarray = np.packbits(
        bits[:count], bitorder="little"
    )  # ((C*H*W+7)//8,)
    return {
        "mask_shape": list(dimensions),
        "mask_bits_base64": base64.b64encode(normalized.tobytes()).decode("ascii"),
    }


def read_temporal(
    path: Path, sha256: str
) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    """Project only frame targets, clocks and the original feature-inventory binding.

    Args:
        path (Path): Existing M6.11 selected Qwen-correct labels.
        sha256 (str): Exact bound label bytes.
    Returns:
        tuple: Original inventory binding and ID-indexed compact temporal records.
    Raises:
        RuntimeError: Label bytes or physical IDs differ.
    """
    if file_sha256(path) != sha256:
        raise RuntimeError(f"temporal label bytes differ: {path}")
    with duckdb.connect(config={"threads": 2, "memory_limit": "12GB"}) as connection:
        connection.execute(
            "CREATE TEMP TABLE label_input AS SELECT * FROM read_json(?,columns=?,maximum_object_size=?)",
            [str(path), TEMPORAL_COLUMNS, max(1048576, path.stat().st_size)],
        )
        inventory_row: tuple[str] | None = connection.execute(
            "SELECT inventory FROM label_input"
        ).fetchone()
        assert inventory_row is not None
        records: list[tuple[str]] = connection.execute(
            "SELECT to_json(r) FROM label_input,UNNEST(records) AS item(r)"
        ).fetchall()
    targets: dict[str, dict[str, object]] = {}
    for (encoded,) in records:
        row: dict[str, object] = json.loads(encoded)
        example_id: str = cast(str, row["example_id"])
        if example_id in targets:
            raise RuntimeError("temporal label inventory repeats an example")
        targets[example_id] = row
    return json.loads(inventory_row[0]), targets


def reused_preferences(
    reuse_path: Path, reuse_sha256: str
) -> dict[str, dict[str, object]]:
    """Resolve selected reused masks with projected Parquet reads and bound hashes.

    Args:
        reuse_path (Path): Prepared all-seven coverage/selection index.
        reuse_sha256 (str): Authenticated selection index bytes.
    Returns:
        dict[str, dict[str, object]]: Successful masks and raw-logit/evidence pointers.
    Raises:
        RuntimeError: Reused payload coverage or a selected native mask differs.
    """
    reuse: dict[str, object] = read_bound_json(reuse_path, reuse_sha256)
    source_binding: dict[str, object] = binding(reuse, "sources")
    metadata: dict[str, object] = read_bound_json(
        Path(cast(str, source_binding["path"])), cast(str, source_binding["sha256"])
    )
    sources: dict[str, dict[str, object]] = {
        cast(str, source["path"]): source
        for source in cast(list[dict[str, object]], metadata["sources"])
    }
    selected: list[dict[str, object]] = [
        row
        for row in cast(list[dict[str, object]], reuse["records"])
        if row["outcome"] == "success"
    ]
    rows_by_id: dict[str, dict[str, object]] = {
        cast(str, row["example_id"]): row for row in selected
    }
    filenames: list[str] = [
        str(Path(directory) / "evaluations.parquet")
        for directory in sorted({cast(str, row["shard_dir"]) for row in selected})
    ]
    preferences: dict[str, dict[str, object]] = {}
    if not selected:
        return preferences
    with duckdb.connect(config={"threads": 4, "memory_limit": "8GB"}) as connection:
        result: duckdb.DuckDBPyConnection = connection.execute(
            "SELECT r.example_id,e.packed_mask,e.mask_shape,e.mask_sha256 "
            "FROM read_parquet(?,filename=true) e JOIN (SELECT r.* FROM read_json(?,columns={records:"
            "'STRUCT(example_id VARCHAR,context_id VARCHAR,shard_dir VARCHAR,evaluation_id VARCHAR,outcome VARCHAR)[]'},"
            "maximum_object_size=?),UNNEST(records) AS item(r)) r "
            "ON e.context_id=r.context_id AND e.evaluation_id=r.evaluation_id "
            "AND regexp_replace(e.filename,'/[^/]+$','')=r.shard_dir WHERE r.outcome='success'",
            [filenames, str(reuse_path), max(1048576, reuse_path.stat().st_size)],
        )
        observations: list[tuple[str, bytes, list[int], str]] = result.fetchall()
    for example_id, packed, shape, digest in observations:
        selected_row: dict[str, object] = rows_by_id[example_id]
        if example_id in preferences or digest != selected_row["mask_sha256"]:
            raise RuntimeError(
                "reused selection payload duplicates or changes an example"
            )
        source: dict[str, object] = sources[cast(str, selected_row["shard_dir"])]
        files: Mapping[str, str] = cast(Mapping[str, str], source["files"])
        directory: Path = Path(cast(str, source["path"]))
        preferences[example_id] = {
            "spatial": normalize_m7_mask(packed, shape, digest),
            "selected_fraction": selected_row["selected_fraction"],
            "spatial_evidence": {
                "kind": "m721",
                "manifest": source["manifest"],
                "evaluation_id": selected_row["evaluation_id"],
                "mask_sha256": digest,
            },
            "teacher_logits": {
                "path": str(directory / "reference_scores.safetensors"),
                "sha256": files["reference_scores.safetensors"],
                "tensor_key": selected_row["reference_scores_key"],
            },
        }
    if set(preferences) != set(rows_by_id):
        raise RuntimeError("reused spatial evidence does not cover its selected IDs")
    return preferences


def new_preference(
    plan: Mapping[str, object], record: Mapping[str, object]
) -> tuple[str, dict[str, object] | None, dict[str, object]]:
    """Authenticate one completed new sweep and keep its first stable pair.

    Args:
        plan (Mapping): Current missing-only spatial plan.
        record (Mapping): One planned exact input identity.
    Returns:
        tuple: Example ID, successful packed target or None, and result binding.
    Raises:
        RuntimeError: A planned result is absent/incomplete or contradicts selection.
    """
    example_id: str = cast(str, record["example_id"])
    path: Path = (
        Path(cast(str, plan["output_dir"]))
        / "samples"
        / hashlib.sha256(example_id.encode()).hexdigest()
        / "result.json"
    )
    if not path.is_file():
        raise RuntimeError(f"spatial build is incomplete: {example_id}")
    digest: str = file_sha256(path)
    result: dict[str, object] = read_bound_json(path, digest)
    expected: str = hashlib.sha256(
        canonical_json(
            {
                "example": record["example"],
                "teacher": plan["source_export"],
                "qwen": plan["qwen"],
            }
        ).encode()
    ).hexdigest()
    if (
        result.get("complete") is not True
        or result.get("example_id") != example_id
        or result.get("context_id") != record["context_id"]
        or result.get("split") != record["split"]
        or result.get("binding_sha256") != expected
    ):
        raise RuntimeError("completed spatial sweep has different inputs")
    attempts: list[dict[str, object]] = cast(
        list[dict[str, object]], result["attempts"]
    )
    if [attempt["keep_fraction"] for attempt in attempts] != list(KEEP_FRACTIONS):
        raise RuntimeError("completed spatial sweep does not retain all seven ks")
    selected: int | None = next(
        (
            index
            for index in range(6)
            if cast(Mapping[str, object], attempts[index]["observation"])["correct"]
            and cast(Mapping[str, object], attempts[index + 1]["observation"])[
                "correct"
            ]
        ),
        None,
    )
    if result["selected"] != selected or result["outcome"] != (
        "success" if selected is not None else "no_stable_pair"
    ):
        raise RuntimeError("completed spatial sweep selected a different adjacent pair")
    evidence: dict[str, object] = {"path": str(path), "sha256": digest}
    if selected is None:
        return example_id, None, evidence
    attempt: dict[str, object] = attempts[selected]
    decode_mask(attempt)  # Validate the native little-endian target at publication.
    return (
        example_id,
        {
            "spatial": {
                "mask_shape": attempt["mask_shape"],
                "mask_bits_base64": attempt["mask_bits_base64"],
            },
            "selected_fraction": attempt["keep_fraction"],
            "spatial_evidence": {
                "kind": "m613",
                "result": evidence,
                "selected": selected,
            },
            "teacher_logits": result["teacher_logits"],
        },
        evidence,
    )


def class_masses(
    records: Sequence[Mapping[str, object]],
) -> dict[str, dict[str, float]]:
    """Compute both sample-normalized class weights on the retained population.

    Args:
        records (Sequence[Mapping]): Independent selected spatial/frame targets.
    Returns:
        dict[str, dict[str, float]]: Positive/negative mass and BCE pos_weight.
    Raises:
        RuntimeError: Either objective lacks positive or negative training targets.
    """
    spatial: list[float] = []
    temporal: list[float] = []
    for row in records:
        mask: torch.Tensor = decode_mask(
            cast(Mapping[str, object], row["spatial"])
        )  # (C,H,W), bool CPU.
        spatial.append(int(mask.sum()) / mask.numel())
        frames: list[bool] = cast(list[bool], row["frame_mask"])
        temporal.append(sum(frames) / len(frames))
    masses: dict[str, dict[str, float]] = {}
    for name, fractions in (("spatial", spatial), ("temporal", temporal)):
        positive: float = math.fsum(fractions)
        negative: float = math.fsum(1.0 - fraction for fraction in fractions)
        if min(positive, negative) <= 0:
            raise RuntimeError(f"selected {name} training lacks a target class")
        masses[name] = {
            "positive": positive,
            "negative": negative,
            "pos_weight": negative / positive,
        }
    return masses


def finalize(
    plan_path: Path, plan_sha256: str, output_root: Path
) -> dict[str, dict[str, str]]:
    """Publish independent labels after the complete reused/new spatial build.

    Args:
        plan_path (Path): Missing-only spatial plan with current temporal bindings.
        plan_sha256 (str): Authenticated plan bytes.
        output_root (Path): Separate compute- or login-writable label destination.
    Returns:
        dict[str, dict[str, str]]: Train/validation label path/SHA bindings.
    Raises:
        RuntimeError: Missing evidence, targets or final population differs.
    """
    plan: dict[str, object] = read_bound_json(plan_path, plan_sha256)
    reuse_binding: dict[str, object] = binding(plan, "reuse")
    reuse: dict[str, object] = read_bound_json(
        Path(cast(str, reuse_binding["path"])), cast(str, reuse_binding["sha256"])
    )
    preferences: dict[str, dict[str, object]] = reused_preferences(
        Path(cast(str, reuse_binding["path"])), cast(str, reuse_binding["sha256"])
    )
    discarded_evidence: dict[str, object] = {
        cast(str, row["example_id"]): {
            "kind": "m721",
            "shard_dir": row["shard_dir"],
            "reuse": reuse_binding,
        }
        for row in cast(list[dict[str, object]], reuse["records"])
        if row["outcome"] != "success"
    }
    with ThreadPoolExecutor(max_workers=8) as pool:
        for example_id, preference, evidence in pool.map(
            lambda record: new_preference(plan, record),
            cast(list[dict[str, object]], plan["records"]),
        ):
            if preference is None:
                discarded_evidence[example_id] = evidence
            else:
                preferences[example_id] = preference
    results: dict[str, dict[str, str]] = {}
    inputs: Mapping[str, Mapping[str, object]] = cast(
        Mapping[str, Mapping[str, object]], plan["input_bindings"]
    )
    for split, source in inputs.items():
        inventory, temporal = read_temporal(
            Path(cast(str, source["path"])), cast(str, source["sha256"])
        )
        records: list[dict[str, object]] = []
        discarded: list[dict[str, object]] = []
        for example_id, target in sorted(temporal.items()):
            if example_id not in preferences:
                if example_id not in discarded_evidence:
                    raise RuntimeError(f"spatial build lacks an example: {example_id}")
                discarded.append(
                    {
                        "example_id": example_id,
                        "reason": "no_stable_spatial_pair",
                        "evidence": discarded_evidence[example_id],
                    }
                )
                continue
            spatial_target: Mapping[str, object] = cast(
                Mapping[str, object], preferences[example_id]["spatial"]
            )
            mask_shape: list[int] = cast(list[int], spatial_target["mask_shape"])
            frames: list[bool] = cast(list[bool], target["frame_mask"])
            if mask_shape[0] * 2 != len(frames):
                raise RuntimeError(
                    "spatial/frame label clocks have different frame counts"
                )
            records.append({**target, **preferences[example_id]})
        target_counts: Mapping[str, int] = cast(
            Mapping[str, int], plan["target_counts"]
        )
        if len(records) + len(discarded) != target_counts[split]:
            raise RuntimeError("final labels change the temporal roster membership")
        payload: dict[str, object] = {
            "schema_version": LABEL_SCHEMA,
            "split": split,
            "inventory": inventory,
            "source_export": plan["source_export"],
            "temporal_labels": dict(source),
            "spatial_plan": {"path": str(plan_path), "sha256": plan_sha256},
            "records": records,
            "sample_count": len(records),
            "discarded": discarded,
        }
        if split == "train":
            payload["class_masses"] = class_masses(records)
        output: Path = output_root / f"{split}.labels.json"
        publish_create_only_json(
            output, payload, label="M6.13 independent preference labels"
        )
        results[split] = {"path": str(output), "sha256": file_sha256(output)}
    return results


def main(argv: Sequence[str] | None = None) -> int:
    """Finalize the bound mask build without GPU execution or job submission.

    Args:
        argv (Sequence[str] | None): Explicit CLI arguments or process arguments.
    Returns:
        int: Zero after train/validation publication.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args: argparse.Namespace = parser.parse_args(argv)
    args.output_root.mkdir(parents=True, exist_ok=True)
    log: logging.Logger = setup_logger(
        "m613.finalize", args.output_root / "finalize.log"
    )
    result: dict[str, dict[str, str]] = finalize(
        args.plan, args.plan_sha256, args.output_root
    )
    log.info("Final independent label bindings: %s", canonical_json(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
