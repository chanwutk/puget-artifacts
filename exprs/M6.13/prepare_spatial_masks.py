#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reuse authenticated S1 all-k sweeps and plan only missing spatial labels.

DuckDB projects IDs and geometry from the large temporal inventories. Only gap
entries are materialized as Python JSON; existing logits and masks stay in M7.2.
"""

from __future__ import annotations

import argparse
import heapq
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exprs/M6.5"))
import duckdb  # noqa: E402
import m65  # noqa: E402,F401 -- standalone experiment bootstrap.
from m6332.artifact import QWEN_PROTOCOL  # noqa: E402
from m6332.selection import KEEP_FRACTIONS  # noqa: E402
from m634.hash_utils import file_sha256  # noqa: E402
from m634.publication import publish_create_only_json  # noqa: E402
from m65.artifact import binding, read_bound_json  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.paths import artifacts_root  # noqa: E402

# These three published boundary17 runs contain all seven requested logical ks.
M7_RUNS: tuple[str, ...] = (
    "m63_as_is_v2_m49_boundary17_2042054",
    "train_l_m49_s1_ap_boundary17",
    "validation_ext_m49_s1_ap_boundary17",
)
# Teacher policy and verifier identities shared by the reusable M7.2 runs.
SCORER_REVISION: str = (
    "e66a3edfecfeaa8a38b07245bbee9fea7faf5b0d318d92917140581744c32623"
)
EVALUATION_CONTRACT: str = (
    "c427bb54895757f55fdfc53d339bd13ca7a9a229e3dd8be61b18c0dbb93eb7f5"
)
# Parse only fields needed for membership and physical clock/grid matching.
ROW_PROJECTION: str = (
    "STRUCT(example_id VARCHAR,context_id VARCHAR,example STRUCT(row STRUCT("
    "frame_indices BIGINT[],cube_count INTEGER,grid_height INTEGER,"
    "grid_width INTEGER)))[]"
)


def published_sources(runs: Sequence[Path]) -> list[dict[str, object]]:
    """Bind published shard manifests without rehashing multi-terabyte tensors.

    Args:
        runs (Sequence[Path]): Ordered reusable boundary17 run directories.
    Returns:
        list[dict[str, object]]: Manifest bindings and their existing file digests.
    Raises:
        RuntimeError: A manifest differs from its completion or teacher protocol.
    """
    sources: list[dict[str, object]] = []
    for priority, run in enumerate(runs):
        completion: Path = run / "completion.json"
        paths: list[tuple[Path, str]]
        if completion.exists():
            metadata: dict[str, object] = read_bound_json(
                completion, file_sha256(completion)
            )
            records: list[dict[str, object]] = cast(
                list[dict[str, object]], metadata["records"]
            )
            paths = [
                (
                    run / cast(str, record["relative_path"]) / "manifest.json",
                    cast(str, record["manifest_sha256"]),
                )
                for record in records
            ]
        else:
            # The broad train run publishes atomic shards before its final index.
            paths = [
                (path, file_sha256(path))
                for path in sorted((run / "shards").glob("*/manifest.json"))
            ]
        for path, digest in paths:
            manifest: dict[str, object] = read_bound_json(path, digest)
            contract: Mapping[str, object] = cast(
                Mapping[str, object], manifest["contract"]
            )
            expected: dict[str, object] = {
                "candidate_profile": "boundary17",
                "coarse_m": 2,
                "scorer_model_id": "M4.9-text-so400m-stage1-best-ap",
                "scorer_revision": SCORER_REVISION,
                "evaluation_contract_sha256": EVALUATION_CONTRACT,
                "qwen_model_id": "Qwen/Qwen3.5-9B",
            }
            if any(contract.get(key) != value for key, value in expected.items()):
                raise RuntimeError(f"reusable shard has different protocol: {path}")
            sources.append(
                {
                    "path": str(path.parent),
                    "priority": priority,
                    "manifest": {"path": str(path), "sha256": digest},
                    "files": manifest["files"],
                    "contract": dict(contract),
                }
            )
    return sources


def read_targets(
    connection: duckdb.DuckDBPyConnection,
    labels: Mapping[str, Mapping[str, object]],
) -> None:
    """Authenticate both temporal rosters and retain only matching keys in SQL.

    Args:
        connection (duckdb.DuckDBPyConnection): Bounded preparation database.
        labels (Mapping): Split-indexed exact temporal label path/digest bindings.
    Returns:
        None.
    Raises:
        RuntimeError: A label digest or geometry-specific identifier is duplicated.
    """
    connection.execute(
        "CREATE TABLE targets(example_id VARCHAR,context_id VARCHAR,split VARCHAR,"
        "frame_indices BIGINT[],fine_grid_shape INTEGER[])"
    )
    for split, source in labels.items():
        path: Path = Path(cast(str, source["path"]))
        if file_sha256(path) != source["sha256"]:
            raise RuntimeError(f"temporal roster digest differs: {path}")
        connection.execute(
            "INSERT INTO targets SELECT r.example_id,r.context_id,?,"
            "r.example.row.frame_indices,[r.example.row.cube_count,"
            "r.example.row.grid_height,r.example.row.grid_width] "
            "FROM read_json(?,columns={records: ?},maximum_object_size=?),"
            "UNNEST(records) AS item(r)",
            [split, str(path), ROW_PROJECTION, max(1048576, path.stat().st_size)],
        )
    duplicates_row: tuple[int] | None = connection.execute(
        "SELECT count(*)-count(DISTINCT example_id) FROM targets"
    ).fetchone()
    assert duplicates_row is not None
    if duplicates_row[0]:
        raise RuntimeError("temporal roster duplicates a physical example")


def match_reused(
    connection: duckdb.DuckDBPyConnection, sources: Sequence[Mapping[str, object]]
) -> list[dict[str, object]]:
    """Select exact all-seven evidence and its earliest adjacent correct pair.

    Logical candidates may share an evaluation ID when their Boolean masks match.
    Count logical ks, never distinct physical evaluations. Payloads stay on disk.

    Args:
        connection (duckdb.DuckDBPyConnection): Database containing targets.
        sources (Sequence[Mapping]): Authenticated ordered shard references.
    Returns:
        list[dict[str, object]]: Reused IDs, selected k/evaluation and shard pointer.
    """
    connection.execute(
        "CREATE TABLE source_priority(shard_dir VARCHAR,priority INTEGER)"
    )
    connection.executemany(
        "INSERT INTO source_priority VALUES (?,?)",
        [(source["path"], source["priority"]) for source in sources],
    )
    filenames: dict[str, list[str]] = {
        name: [
            str(Path(cast(str, source["path"])) / f"{name}.parquet")
            for source in sources
        ]
        for name in ("contexts", "candidates", "evaluations")
    }
    # No packed masks or hidden states enter this projected query.
    connection.execute(
        "CREATE TEMP TABLE observations AS SELECT c.context_id,"
        "regexp_replace(c.filename,'/[^/]+$','') AS shard_dir,"
        "CASE WHEN c.family='dense' THEN 1.0 ELSE c.parameter_float END AS k,"
        "e.evaluation_id,e.correct,e.mask_sha256,e.fine_kept_tokens,e.fine_dense_tokens "
        "FROM read_parquet(?,filename=true) c JOIN read_parquet(?,filename=true) e "
        "ON c.context_id=e.context_id AND c.evaluation_id=e.evaluation_id "
        "AND regexp_replace(c.filename,'/[^/]+$','')=regexp_replace(e.filename,'/[^/]+$','') "
        "WHERE c.family='dense' OR (c.family='topk' AND "
        "c.parameter_float IN (0.1,0.2,0.3,0.4,0.6,0.8))",
        [filenames["candidates"], filenames["evaluations"]],
    )
    connection.execute(
        "CREATE TEMP TABLE reused AS WITH complete AS ("
        "SELECT context_id,shard_dir FROM observations GROUP BY ALL "
        "HAVING count(DISTINCT k)=7), matches AS ("
        "SELECT t.*,complete.shard_dir,p.priority,c.reference_scores_key,c.prompt_sha256 "
        "FROM targets t JOIN read_parquet(?,filename=true) c "
        "ON t.context_id=c.context_id AND t.frame_indices=c.frame_indices "
        "AND t.fine_grid_shape=c.fine_grid_shape JOIN complete "
        "ON complete.context_id=c.context_id "
        "AND complete.shard_dir=regexp_replace(c.filename,'/[^/]+$','') "
        "JOIN source_priority p USING(shard_dir)) "
        "SELECT * FROM matches QUALIFY row_number() OVER ("
        "PARTITION BY example_id ORDER BY priority,shard_dir)=1",
        [filenames["contexts"]],
    )
    result: duckdb.DuckDBPyConnection = connection.execute(
        "WITH adjacent AS (SELECT o.*,lead(correct) OVER ("
        "PARTITION BY o.context_id,o.shard_dir ORDER BY k) AS next_correct "
        "FROM observations o JOIN reused r USING(context_id,shard_dir)), winners AS ("
        "SELECT * FROM adjacent WHERE correct AND next_correct QUALIFY "
        "row_number() OVER (PARTITION BY context_id,shard_dir ORDER BY k)=1) "
        "SELECT r.example_id,r.context_id,r.split,r.shard_dir,r.reference_scores_key,"
        "r.prompt_sha256,w.k AS selected_fraction,w.evaluation_id,w.mask_sha256,"
        "w.fine_kept_tokens,w.fine_dense_tokens "
        "FROM reused r LEFT JOIN winners w USING(context_id,shard_dir) "
        "ORDER BY r.split,r.example_id"
    )
    columns: list[str] = [column[0] for column in result.description]
    rows: list[dict[str, object]] = [
        dict(zip(columns, row, strict=True)) for row in result.fetchall()
    ]
    for row in rows:
        row["outcome"] = (
            "success" if row["selected_fraction"] is not None else "no_stable_pair"
        )
    return rows


def gap_records(
    connection: duckdb.DuckDBPyConnection,
    labels: Mapping[str, Mapping[str, object]],
) -> list[dict[str, object]]:
    """Materialize original full inventory entries only for uncovered examples.

    Args:
        connection (duckdb.DuckDBPyConnection): Targets and chosen reuse table.
        labels (Mapping): Authenticated split-indexed source label bindings.
    Returns:
        list[dict[str, object]]: Gap entries preserving native cache and video inputs.
    """
    records: list[dict[str, object]] = []
    for split, source in labels.items():
        rows: list[tuple[str, str, str]] = connection.execute(
            "SELECT r.example_id,r.context_id,r.example FROM read_json(?,"
            "columns={records:'STRUCT(example_id VARCHAR,context_id VARCHAR,example JSON)[]'},"
            "maximum_object_size=?), UNNEST(records) AS item(r) "
            "WHERE r.example_id NOT IN (SELECT example_id FROM reused) "
            "ORDER BY r.example_id",
            [
                source["path"],
                max(1048576, Path(cast(str, source["path"])).stat().st_size),
            ],
        ).fetchall()
        records.extend(
            {
                "example_id": example_id,
                "context_id": context_id,
                "split": split,
                "example": json.loads(example),
            }
            for example_id, context_id, example in rows
        )
    return records


def video_buckets(
    records: Sequence[Mapping[str, object]], count: int
) -> tuple[list[list[int]], list[dict[str, int]]]:
    """Balance whole-video groups by seven-call frame/patch work estimates.

    Args:
        records (Sequence[Mapping]): Gap rows with full physical geometry.
        count (int): Positive number of independent one-GPU work buckets.
    Returns:
        tuple: Disjoint indices and per-bucket sample/video/cost metadata.
    Raises:
        ValueError: Bucket count is not positive.
    """
    if count < 1:
        raise ValueError("bucket count must be positive")
    groups: dict[str, list[int]] = {}
    costs: dict[str, int] = {}
    for index, record in enumerate(records):
        entry: Mapping[str, object] = cast(Mapping[str, object], record["example"])
        row: Mapping[str, object] = cast(Mapping[str, object], entry["row"])
        video: str = cast(str, row["media_sha256"])
        groups.setdefault(video, []).append(index)
        costs[video] = costs.get(video, 0) + (
            7
            * cast(int, row["cube_count"])
            * cast(int, row["grid_height"])
            * cast(int, row["grid_width"])
        )
    buckets: list[list[int]] = [[] for _ in range(count)]
    metadata: list[dict[str, int]] = [
        {"part_id": index, "n_examples": 0, "n_videos": 0, "cost": 0}
        for index in range(count)
    ]
    queue: list[tuple[int, int]] = [(0, index) for index in range(count)]
    heapq.heapify(queue)
    for video in sorted(groups, key=lambda key: (-costs[key], key)):
        accumulated, index = heapq.heappop(queue)
        buckets[index].extend(groups[video])
        metadata[index]["n_examples"] += len(groups[video])
        metadata[index]["n_videos"] += 1
        metadata[index]["cost"] += costs[video]
        heapq.heappush(queue, (accumulated + costs[video], index))
    return buckets, metadata


def prepare(
    temporal_plan: Path,
    temporal_plan_sha256: str,
    output_root: Path,
    result_root: Path,
    source_manifest_sha256: str,
    *,
    buckets: int = 272,
    runs: Sequence[Path] | None = None,
    expected_gaps: Mapping[str, int] | None = None,
) -> Path:
    """Publish the separate gap plan, reuse index and immutable source references.

    Args:
        temporal_plan (Path): Existing Qwen-correct M6.11 training plan.
        temporal_plan_sha256 (str): Exact externally pinned plan bytes.
        output_root (Path): Login-writable configured work-input directory.
        result_root (Path): Compute-writable M6.13 GPU output directory.
        source_manifest_sha256 (str): Source snapshot the worker will execute.
        buckets (int): Number of whole-video GPU assignments; default 272.
        runs (Sequence[Path] | None): Override reusable run paths for CPU fixtures.
        expected_gaps (Mapping[str, int] | None): Optional exact expected gap counts.
    Returns:
        Path: Published worker plan.
    Raises:
        RuntimeError: Input counts, teacher identity or expected coverage changes.
    """
    plan: dict[str, object] = read_bound_json(temporal_plan, temporal_plan_sha256)
    labels: dict[str, dict[str, object]] = {
        "train": binding(plan, "data"),
        "validation": binding(plan, "validation_data"),
    }
    selected_runs: Sequence[Path] = (
        runs
        if runs is not None
        else tuple(
            artifacts_root() / "M7.2.1_dpo_masks/results/runs" / name
            for name in M7_RUNS
        )
    )
    sources: list[dict[str, object]] = published_sources(selected_runs)
    with duckdb.connect(config={"threads": 2, "memory_limit": "12GB"}) as connection:
        read_targets(connection, labels)
        counts: dict[str, int] = dict(
            connection.execute(
                "SELECT split,count(*) FROM targets GROUP BY split"
            ).fetchall()
        )
        expected: dict[str, object] = {
            "train": plan["sample_count"],
            "validation": plan["validation_sample_count"],
        }
        if counts != expected:
            raise RuntimeError("selected temporal roster count differs from its plan")
        reused: list[dict[str, object]] = match_reused(connection, sources)
        records: list[dict[str, object]] = gap_records(connection, labels)
    gap_counts: dict[str, int] = {
        split: sum(record["split"] == split for record in records) for split in labels
    }
    if expected_gaps is not None and gap_counts != dict(expected_gaps):
        raise RuntimeError(f"spatial gap coverage changed: {gap_counts}")
    assignments, estimates = video_buckets(records, buckets)
    sources_path: Path = output_root / "reused_sources.json"
    publish_create_only_json(
        sources_path, {"sources": sources}, label="M6.13 shard bindings"
    )
    reuse_path: Path = output_root / "reuse.json"
    publish_create_only_json(
        reuse_path,
        {
            "schema_version": "m613-spatial-reuse-v1",
            "selection": "first_adjacent_correct_pair_keep_smaller",
            "keep_fractions": list(KEEP_FRACTIONS),
            "sources": {"path": str(sources_path), "sha256": file_sha256(sources_path)},
            "records": reused,
        },
        label="M6.13 existing spatial evidence",
    )
    output: Path = output_root / "spatial.plan.json"
    publish_create_only_json(
        output,
        {
            "schema_version": "m613-spatial-gap-plan-v1",
            "temporal_plan": {
                "path": str(temporal_plan),
                "sha256": temporal_plan_sha256,
            },
            "input_bindings": labels,
            "source_export": binding(plan, "source_export"),
            "source_manifest_sha256": source_manifest_sha256,
            "keep_fractions": list(KEEP_FRACTIONS),
            "qwen": {
                **QWEN_PROTOCOL,
                "printed_timestamps": "exact_sampled_pair_mean",
                "mask_policy": "spatial_global_topk",
            },
            "selection": "first_adjacent_correct_pair_keep_smaller",
            "output_dir": str(result_root),
            "reuse": {"path": str(reuse_path), "sha256": file_sha256(reuse_path)},
            "target_counts": counts,
            "gap_counts": gap_counts,
            "records": records,
            "buckets": assignments,
            "bucket_estimates": estimates,
        },
        label="M6.13 missing spatial sweep plan",
    )
    logging.getLogger("m613.prepare").info(
        "Prepared %s: reused=%d gaps=%s buckets=%d sha256=%s",
        output,
        len(reused),
        gap_counts,
        buckets,
        file_sha256(output),
    )
    return output


def main(argv: Sequence[str] | None = None) -> int:
    """Prepare fixed current-roster spatial gaps without submitting GPU jobs.

    Args:
        argv (Sequence[str] | None): Explicit CLI arguments or process command line.
    Returns:
        int: Zero after create-only plan publication.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temporal-plan", type=Path, required=True)
    parser.add_argument("--temporal-plan-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--buckets", type=int, default=272)
    args: argparse.Namespace = parser.parse_args(argv)
    args.output_root.mkdir(parents=True, exist_ok=True)
    setup_logger("m613.prepare", args.output_root / "prepare.log")
    prepare(
        args.temporal_plan,
        args.temporal_plan_sha256,
        args.output_root,
        args.result_root,
        args.source_manifest_sha256,
        buckets=args.buckets,
        expected_gaps={"train": 10418, "validation": 534},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
