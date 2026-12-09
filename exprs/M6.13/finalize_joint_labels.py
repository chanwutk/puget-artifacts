#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Publish compact M6.13 V2 joint labels from completed per-sample sweeps."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import cast, TYPE_CHECKING

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exprs/M6.5"))
import duckdb  # noqa: E402
import m65  # noqa: E402,F401 -- shared artifact bootstrap.
from m6332.artifact import decode_mask  # noqa: E402
from m6332.selection import KEEP_FRACTIONS  # noqa: E402
from m634.hash_utils import file_sha256  # noqa: E402
from m634.json_utils import canonical_json  # noqa: E402
from m634.publication import publish_create_only_json  # noqa: E402
from m65.artifact import binding, read_bound_json  # noqa: E402

if TYPE_CHECKING:
    import torch

# Final V2 labels contain only selected joint targets and authenticated evidence.
LABEL_SCHEMA: str = "m613-joint-preference-labels-v2"
# Preserve exact JSON identities while avoiding unrelated plan fields.
PLAN_COLUMNS: dict[str, str] = {
    "schema_version": "VARCHAR",
    "output_dir": "VARCHAR",
    "temporal_training_plan": "JSON",
    "temporal_checkpoint": "JSON",
    "qwen": "JSON",
    "records": "STRUCT(context_id VARCHAR,example JSON,example_id VARCHAR,"
    "split VARCHAR,spatial_logits JSON,summary_cache JSON)[]",
}


def _planned_records(
    plan_path: Path,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Project only training fields from the large mask-generation plan.

    Args:
        plan_path (Path): Authenticated V2 mask plan.
    Returns:
        tuple: Root metadata and compact sample records.
    """
    with duckdb.connect(
        config={"threads": 2, "memory_limit": "12GB", "preserve_insertion_order": False}
    ) as connection:
        connection.execute(
            "CREATE TEMP TABLE p AS SELECT * FROM read_json(?,columns=?,maximum_object_size=?)",
            [str(plan_path), PLAN_COLUMNS, max(1_048_576, plan_path.stat().st_size)],
        )
        root_row: tuple[str, str, str, str, str] | None = connection.execute(
            "SELECT schema_version,output_dir,temporal_training_plan,temporal_checkpoint,qwen FROM p"
        ).fetchone()
        assert root_row is not None
        rows: list[tuple[str]] = connection.execute(
            "SELECT to_json(r) FROM p,UNNEST(records) AS item(r)"
        ).fetchall()
    metadata: dict[str, object] = {
        "schema_version": root_row[0],
        "output_dir": root_row[1],
        "temporal_training_plan": json.loads(root_row[2]),
    }
    records: list[dict[str, object]] = [json.loads(row[0]) for row in rows]
    for record in records:
        record["binding_sha256"] = hashlib.sha256(
            canonical_json(
                {
                    "example": record["example"],
                    "score_source": json.loads(root_row[3]),
                    "spatial_logits": record["spatial_logits"],
                    "summary_cache": record["summary_cache"],
                    "qwen": json.loads(root_row[4]),
                }
            ).encode()
        ).hexdigest()
    return metadata, records


def _result(
    output_dir: Path, record: Mapping[str, object]
) -> tuple[str, str, dict[str, object] | None]:
    """Authenticate one terminal sweep result and return its selected target.

    Args:
        output_dir (Path): V2 per-sample result root.
        record (Mapping[str, object]): Compact planned identity and timestamps.
    Returns:
        tuple: Split, example ID and retained label, or ``None`` on discard.
    Raises:
        RuntimeError: Terminal evidence contradicts the plan or selection rule.
    """
    example_id: str = cast(str, record["example_id"])
    path: Path = (
        output_dir
        / "samples"
        / hashlib.sha256(example_id.encode()).hexdigest()
        / "result.json"
    )
    digest: str = file_sha256(path)
    result: dict[str, object] = read_bound_json(path, digest)
    attempts: list[dict[str, object]] = cast(
        list[dict[str, object]], result["attempts"]
    )
    selected: int | None = cast(int | None, result["selected"])
    if (
        result.get("schema_version") != "m613-v2-joint-result-v1"
        or result.get("complete") is not True
        or result.get("example_id") != example_id
        or result.get("context_id") != record["context_id"]
        or result.get("split") != record["split"]
        or result.get("binding_sha256") != record["binding_sha256"]
        or result.get("selection_policy") != "first_adjacent_correct_pair_keep_smaller"
    ):
        raise RuntimeError(f"joint result differs from its plan: {example_id}")
    if (
        not attempts
        or len(attempts) > len(KEEP_FRACTIONS)
        or [attempt.get("keep_fraction") for attempt in attempts]
        != list(KEEP_FRACTIONS[: len(attempts)])
    ):
        raise RuntimeError(f"joint ordered sweep differs: {example_id}")
    expected_selected: int | None = next(
        (
            index
            for index in range(len(attempts) - 1)
            if cast(Mapping[str, object], attempts[index]["observation"]).get("correct")
            is True
            and cast(Mapping[str, object], attempts[index + 1]["observation"]).get(
                "correct"
            )
            is True
        ),
        None,
    )
    if selected != expected_selected:
        raise RuntimeError(f"joint stable pair differs: {example_id}")
    if selected is None:
        if result.get("outcome") != "no_stable_pair" or len(attempts) != len(
            KEEP_FRACTIONS
        ):
            raise RuntimeError(f"joint discard differs: {example_id}")
        return cast(str, record["split"]), example_id, None
    if (
        result.get("outcome") != "success"
        or selected < 0
        or selected + 1 >= len(attempts)
        or not cast(Mapping[str, object], attempts[selected]["observation"])["correct"]
        or not cast(Mapping[str, object], attempts[selected + 1]["observation"])[
            "correct"
        ]
    ):
        raise RuntimeError(f"joint stable pair differs: {example_id}")
    # Historical V2 workers stopped at the first pair; full sweeps remain valid.
    if len(attempts) < len(KEEP_FRACTIONS) and selected + 2 != len(attempts):
        raise RuntimeError(f"joint terminal prefix differs: {example_id}")
    selected_attempt: dict[str, object] = attempts[selected]
    decode_mask(selected_attempt)
    timestamps: list[float] = cast(
        list[float],
        cast(
            Mapping[str, object],
            cast(Mapping[str, object], record["example"])["clock_provenance"],
        )["timestamps_seconds"],
    )
    shape: list[int] = cast(list[int], selected_attempt["mask_shape"])
    if len(shape) != 3 or len(timestamps) != shape[0] * 2:
        raise RuntimeError(f"joint mask clock differs: {example_id}")
    return (
        cast(str, record["split"]),
        example_id,
        {
            "example_id": example_id,
            "context_id": record["context_id"],
            "joint": {
                "mask_shape": shape,
                "mask_bits_base64": selected_attempt["mask_bits_base64"],
            },
            "timestamps_seconds": timestamps,
            "selected_fraction": selected_attempt["keep_fraction"],
            "evidence": {"path": str(path), "sha256": digest, "selected": selected},
        },
    )


def _mass(records: Sequence[Mapping[str, object]]) -> dict[str, float]:
    """Compute sample-normalized joint class mass.

    Args:
        records (Sequence[Mapping]): Selected joint labels.
    Returns:
        dict[str, float]: Positive, negative and positive-class weight.
    Raises:
        RuntimeError: Either class is absent.
    """
    fractions: list[float] = []
    for row in records:
        mask: torch.Tensor = decode_mask(  # (C,H,W), boolean selected mask.
            cast(Mapping[str, object], row["joint"])
        )
        fractions.append(int(mask.sum()) / mask.numel())
    positive: float = math.fsum(fractions)
    negative: float = math.fsum(1.0 - fraction for fraction in fractions)
    if min(positive, negative) <= 0:
        raise RuntimeError("joint labels lack a target class")
    return {
        "positive": positive,
        "negative": negative,
        "pos_weight": negative / positive,
    }


def finalize(plan_path: Path, plan_sha256: str, output_root: Path) -> None:
    """Publish train and validation V2 labels.

    Args:
        plan_path (Path): Complete V2 mask-generation plan.
        plan_sha256 (str): Exact plan digest.
        output_root (Path): Create-only compact-label destination.
    Returns:
        None.
    Raises:
        RuntimeError: Plan, evidence, inventory or retained population differs.
    """
    if file_sha256(plan_path) != plan_sha256:
        raise RuntimeError("V2 mask plan bytes differ")
    metadata, planned = _planned_records(plan_path)
    if metadata["schema_version"] != "m613-v2-joint-plan-v1":
        raise RuntimeError("V2 mask plan schema differs")
    identifiers: list[str] = [cast(str, row["example_id"]) for row in planned]
    if len(set(identifiers)) != len(identifiers) or any(
        row["split"] not in ("train", "validation") for row in planned
    ):
        raise RuntimeError("V2 mask plan membership differs")
    temporal_binding: dict[str, object] = cast(
        dict[str, object], metadata["temporal_training_plan"]
    )
    temporal_plan: dict[str, object] = read_bound_json(
        Path(cast(str, temporal_binding["path"])), cast(str, temporal_binding["sha256"])
    )
    output_dir: Path = Path(cast(str, metadata["output_dir"]))
    with ThreadPoolExecutor(max_workers=32) as pool:
        completed: list[tuple[str, str, dict[str, object] | None]] = list(
            pool.map(partial(_result, output_dir), planned)
        )
    by_split: dict[str, list[dict[str, object]]] = {"train": [], "validation": []}
    for split, _, label in completed:
        if label is not None:
            by_split[split].append(label)
    output_root.mkdir(parents=True, exist_ok=True)
    for split, rows in by_split.items():
        rows.sort(key=lambda row: cast(str, row["example_id"]))
        inventory_name: str = "data" if split == "train" else "validation_data"
        payload: dict[str, object] = {
            "schema_version": LABEL_SCHEMA,
            "split": split,
            "sample_count": len(rows),
            "discarded_count": sum(
                1 for s, _, label in completed if s == split and label is None
            ),
            "class_masses": {"joint": _mass(rows)},
            "source_export": binding(temporal_plan, "source_export"),
            "inventory": binding(temporal_plan, inventory_name),
            "mask_plan": {"path": str(plan_path), "sha256": plan_sha256},
            "records": rows,
        }
        publish_create_only_json(
            output_root / f"{split}.labels.json",
            payload,
            label=f"M6.13 V2 {split} labels",
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Parse finalization arguments and publish labels.

    Args:
        argv (Sequence[str] | None): Explicit CLI arguments.
    Returns:
        int: Zero after both splits are published.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args: argparse.Namespace = parser.parse_args(argv)
    finalize(args.plan, args.plan_sha256, args.output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
