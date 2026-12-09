# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Read M6.2 v3 run state into Arrow tables for ``REPORT.md``.

``run_v3.py`` keeps one SQLite shard per worker process and merges the shards
only after every worker exits, so a live run is reported by reading each
shard directly. Every shard is opened read-only (``mode=ro``), so no
database content is ever modified. Opening a finished WAL-mode shard can
still leave empty ``-wal`` and ``-shm`` side files next to it; SQLite treats
those as normal. The notebook does all aggregation in DuckDB SQL over the
three tables returned here:

- ``load_plan``: one row per planned sample (worker, key, route category),
  rebuilt with the runner's own input and partition functions.
- ``load_run``: one row per worker-DB sample row, plus one row per API call
  of every succeeded sample.

``review_strata`` reads the same shards to pick a small stratified sample of
full audit records for the ``review_v3.py`` video page.
"""

from __future__ import annotations

import datetime
import json
import sqlite3
from pathlib import Path
from typing import NamedTuple

import pyarrow as pa
from distill_utils.common import JsonObject, sha256_bytes, sha256_file
from distill_utils.contracts import Route, Sample
from distill_utils.inputs import load_samples, partition_samples, worker_key_indices

# Category label for any question whose M4.3 route found a timestamp anchor;
# those run first and use the timestamp-aware localization prompt.
TIMESTAMP_CATEGORY: str = "timestamp_anchored"

# Label kinds of a succeeded sample, in report order. REPORT.md's ``finished``
# view computes the same kinds in SQL; ``label_kind`` is the Python form.
LABEL_KINDS: tuple[str, ...] = (
    "necessity-verified",
    "sufficiency-only",
    "rejected",
    "dropped",
    "ambiguous",
)

# One row per planned sample of a run.
PLAN_SCHEMA: pa.Schema = pa.schema(
    [
        ("run", pa.string()),
        ("sample_id", pa.string()),
        ("ordinal", pa.int64()),
        ("worker", pa.int64()),
        ("key_fingerprint", pa.string()),
        ("video_key", pa.string()),
        ("category", pa.string()),
    ]
)

# One row per worker-DB sample row. The result-derived columns are null
# unless the sample succeeded; gate columns describe the last proposal.
SAMPLE_SCHEMA: pa.Schema = pa.schema(
    [
        ("run", pa.string()),
        ("worker", pa.int64()),
        ("sample_id", pa.string()),
        ("category", pa.string()),
        ("status", pa.string()),
        ("outcome", pa.string()),
        ("reason", pa.string()),
        ("key_fingerprint", pa.string()),
        ("updated_at", pa.float64()),
        ("error", pa.string()),
        ("validation_mode", pa.string()),
        ("necessity_verified", pa.bool_()),
        ("video_seconds", pa.float64()),
        ("candidate", pa.int64()),
        ("n_proposals", pa.int64()),
        ("n_calls", pa.int64()),
        ("n_ranges", pa.int64()),
        ("selected_seconds", pa.float64()),
        ("question_only_correct", pa.int64()),
        ("full_video_correct", pa.int64()),
        ("development_passed", pa.bool_()),
        ("development_selected_votes", pa.int64()),
        ("development_complement_votes", pa.int64()),
        ("confirmation_passed", pa.bool_()),
        ("confirmation_selected_votes", pa.int64()),
        ("confirmation_complement_votes", pa.int64()),
    ]
)

# One row per API call recorded in a succeeded sample's audit record.
CALL_SCHEMA: pa.Schema = pa.schema(
    [
        ("run", pa.string()),
        ("sample_id", pa.string()),
        ("stage", pa.string()),
        ("reasoning_effort", pa.string()),
        ("candidate", pa.int64()),
        ("has_media", pa.bool_()),
        ("input_tokens", pa.int64()),
        ("cached_tokens", pa.int64()),
        ("output_tokens", pa.int64()),
        ("elapsed_seconds", pa.float64()),
    ]
)


class RunTables(NamedTuple):
    """Arrow tables read from one run's worker shards.

    Attributes:
        samples (pa.Table): One row per sample row (``SAMPLE_SCHEMA``).
        calls (pa.Table): One row per call of a succeeded sample
            (``CALL_SCHEMA``).
    """

    samples: pa.Table
    calls: pa.Table


class Stratum(NamedTuple):
    """Review picks for one label kind and route category.

    Attributes:
        kind (str): Label kind, one of ``LABEL_KINDS``.
        category (str): Route category from ``route_category``.
        available (int): Succeeded samples in the stratum.
        results (list[JsonObject]): The picked samples' full audit records.
    """

    kind: str
    category: str
    available: int
    results: list[JsonObject]


def read_contract(run_dir: Path) -> JsonObject:
    """Read a run's immutable ``run_v3.json`` contract.

    Args:
        run_dir (Path): v3 run output directory.

    Returns:
        JsonObject: Parsed contract.
    """
    return json.loads((run_dir / "run_v3.json").read_text(encoding="utf-8"))


def run_started_at(run_dir: Path) -> float:
    """Return when the run's controller first started, as epoch seconds.

    The controller's first log line reads
    ``YYYY-MM-DD HH:MM:SS,mmm controller attempt=1/10 start`` in host-local
    time.

    Args:
        run_dir (Path): v3 run output directory.

    Returns:
        float: Start time in epoch seconds.

    Raises:
        ValueError: If the log is empty or its first line has no timestamp.
    """
    with (run_dir / "controller.log").open("r", encoding="utf-8") as handle:
        first: str = handle.readline()
    # A naive datetime is interpreted in host-local time, like the log.
    stamp: datetime.datetime = datetime.datetime.strptime(
        first[:23], "%Y-%m-%d %H:%M:%S,%f"
    )
    return stamp.timestamp()


def route_category(route: Route | JsonObject) -> str:
    """Name a route's reporting category.

    Args:
        route (Route | JsonObject): A parsed route or its stored JSON form.

    Returns:
        str: ``TIMESTAMP_CATEGORY`` when the route has timestamp anchors,
            otherwise the M4.3 category.
    """
    if isinstance(route, Route):
        return TIMESTAMP_CATEGORY if route.timestamp_anchors else route.category
    return TIMESTAMP_CATEGORY if route["timestamp_anchors"] else str(route["category"])


def label_kind(outcome: str, validation_mode: str | None) -> str:
    """Name a succeeded sample's label kind.

    An accepted sample is necessity-verified when the complement was tested
    (``selected_and_complement``); otherwise question-only already answered
    it, and only selected-footage sufficiency was verified.

    Args:
        outcome (str): The sample's terminal outcome.
        validation_mode (str | None): The audit record's validation mode.

    Returns:
        str: One of ``LABEL_KINDS``.

    Raises:
        ValueError: If the outcome is not a known terminal outcome.
    """
    if outcome == "accepted":
        if validation_mode == "selected_and_complement":
            return "necessity-verified"
        return "sufficiency-only"
    if outcome in ("rejected", "dropped", "ambiguous"):
        return outcome
    raise ValueError(f"unknown outcome {outcome!r}")


def shard_paths(run_dir: Path) -> list[Path]:
    """List a run's worker shards in worker order.

    Args:
        run_dir (Path): v3 run output directory.

    Returns:
        list[Path]: ``workers/worker_NNN.sqlite3`` paths, sorted.
    """
    return sorted((run_dir / "workers").glob("worker_*.sqlite3"))


def open_shard(path: Path) -> sqlite3.Connection:
    """Open one worker shard read-only.

    ``mode=ro`` never creates or writes the database; the timeout waits out
    a worker's brief write lock instead of failing. ``as_uri()``
    percent-encodes the path, so '?', '#', or '%' in a directory name cannot
    be misread as URI syntax.

    Args:
        path (Path): Worker shard path.

    Returns:
        sqlite3.Connection: Read-only connection; the caller closes it.
    """
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=30.0)


def existing_run_shards(run_dir: Path) -> list[Path]:
    """List a run's shards, refusing a directory that is not a v3 run.

    The review CLIs write their pages into ``run_dir``, so a mistyped path
    (for example the artifacts root) must fail instead of producing an empty
    page there.

    Args:
        run_dir (Path): v3 run output directory, live or finished.

    Returns:
        list[Path]: Worker shards in worker order (empty before any worker
            starts).

    Raises:
        FileNotFoundError: If ``run_dir`` has no ``workers/`` directory.
    """
    if not (run_dir / "workers").is_dir():
        raise FileNotFoundError(f"{run_dir} is not a v3 run directory (no workers/)")
    return shard_paths(run_dir)


def fetch_result(path: Path, sample_id: str) -> JsonObject:
    """Read one succeeded sample's full audit record from its shard.

    Args:
        path (Path): Worker shard holding the sample.
        sample_id (str): Sample to read.

    Returns:
        JsonObject: The parsed ``result_json``.

    Raises:
        ValueError: If the sample is no longer succeeded in that shard.
    """
    connection: sqlite3.Connection = open_shard(path)
    try:
        row: tuple[str] | None = connection.execute(
            "SELECT result_json FROM samples WHERE sample_id=? AND status='succeeded'",
            (sample_id,),
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        raise ValueError(f"{sample_id} is no longer succeeded in {path}")
    return json.loads(row[0])


def load_plan(run: str, run_dir: Path, manifest: Path, routes: Path) -> pa.Table:
    """Rebuild which worker and key own every planned sample of a run.

    The runner's own ``load_samples`` and ``partition_samples`` rebuild the
    exact shards, after the input hashes are checked against the contract.

    Args:
        run (str): Run label stored in the ``run`` column.
        run_dir (Path): v3 run output directory.
        manifest (Path): MCQ manifest the run was launched with.
        routes (Path): M4.3 routes file the run was launched with.

    Returns:
        pa.Table: One ``PLAN_SCHEMA`` row per planned sample.

    Raises:
        ValueError: If an input file no longer matches the run contract.
    """
    contract: JsonObject = read_contract(run_dir)
    for name, path in (("manifest", manifest), ("routes", routes)):
        if sha256_file(path) != contract[f"{name}_sha256"]:
            raise ValueError(f"{name} {path} does not match {run_dir} run_v3.json")
    processes: int = int(contract["processes"])
    fingerprints: list[str] = list(contract["key_fingerprints"])
    # Runs launched before weighted keys existed record no mapping; they used
    # the round-robin default.
    key_indices: list[int] = contract.get("worker_key_indices") or worker_key_indices(
        processes, len(fingerprints), None
    )
    samples: list[Sample] = load_samples(manifest, routes)[: int(contract["count"])]
    rows: list[dict[str, object]] = []
    for worker, shard in enumerate(partition_samples(samples, processes)):
        for ordinal, sample in shard:
            rows.append(
                {
                    "run": run,
                    "sample_id": sample.sample_id,
                    "ordinal": ordinal,
                    "worker": worker,
                    "key_fingerprint": fingerprints[key_indices[worker]],
                    "video_key": sample.video_key,
                    "category": route_category(sample.route),
                }
            )
    return pa.Table.from_pylist(rows, schema=PLAN_SCHEMA)


def vote_count(gate: JsonObject | None, field: str) -> int | None:
    """Count the votes a gate collected on one side.

    Args:
        gate (JsonObject | None): A proposal's development or confirmation
            record, or None when the proposal never reached that gate.
        field (str): ``selected_votes`` or ``complement_votes``.

    Returns:
        int | None: Vote count; 0 for a side the gate skipped (the complement
            of a question-only-answerable sample); None without a gate.
    """
    if gate is None:
        return None
    return len(gate.get(field) or [])


def summarize_result(result: JsonObject) -> dict[str, object]:
    """Flatten one succeeded sample's audit record into report columns.

    Args:
        result (JsonObject): The sample's ``result_json``.

    Returns:
        dict[str, object]: Values for the result-derived ``SAMPLE_SCHEMA``
            columns.
    """
    ranges: list[JsonObject] = result.get("final_ranges") or []
    proposals: list[JsonObject] = result["proposals"]
    # A dropped sample has no proposals; an unparseable last proposal has no
    # gate results. Both leave the gate columns null.
    last: JsonObject = proposals[-1] if proposals else {}
    development: JsonObject | None = last.get("development")
    confirmation: JsonObject | None = last.get("confirmation")
    return {
        "validation_mode": result["validation_mode"],
        "necessity_verified": bool(result["necessity_verified"]),
        "video_seconds": float(result["video_duration_seconds"]),
        "candidate": result.get("candidate"),
        "n_proposals": len(proposals),
        "n_calls": len(result["calls"]),
        "n_ranges": len(ranges),
        "selected_seconds": (
            sum(item["end_seconds"] - item["start_seconds"] for item in ranges)
            if ranges
            else None
        ),
        "question_only_correct": sum(result["question_only_votes"]),
        "full_video_correct": sum(result["full_video_votes"]),
        "development_passed": development["passed"] if development else None,
        "development_selected_votes": vote_count(development, "selected_votes"),
        "development_complement_votes": vote_count(development, "complement_votes"),
        "confirmation_passed": confirmation["passed"] if confirmation else None,
        "confirmation_selected_votes": vote_count(confirmation, "selected_votes"),
        "confirmation_complement_votes": vote_count(confirmation, "complement_votes"),
    }


def call_rows(run: str, sample_id: str, result: JsonObject) -> list[dict[str, object]]:
    """Extract one row per API call from a succeeded sample's audit record.

    Args:
        run (str): Run label.
        sample_id (str): Sample the calls belong to.
        result (JsonObject): The sample's ``result_json``.

    Returns:
        list[dict[str, object]]: ``CALL_SCHEMA`` rows.
    """
    return [
        {
            "run": run,
            "sample_id": sample_id,
            "stage": call["stage"],
            "reasoning_effort": call["reasoning_effort"],
            "candidate": call["candidate"],
            "has_media": call["media_sha256"] is not None,
            "input_tokens": call["input_tokens"],
            "cached_tokens": call["cached_tokens"],
            "output_tokens": call["output_tokens"],
            "elapsed_seconds": call["elapsed_seconds"],
        }
        for call in result["calls"]
    ]


def load_run(run: str, run_dir: Path) -> RunTables:
    """Read every worker shard of a live or finished run, read-only.

    Args:
        run (str): Run label stored in the ``run`` column.
        run_dir (Path): v3 run output directory.

    Returns:
        RunTables: Sample rows and call rows.
    """
    samples: list[dict[str, object]] = []
    calls: list[dict[str, object]] = []
    for path in shard_paths(run_dir):
        worker: int = int(path.stem.removeprefix("worker_"))
        connection: sqlite3.Connection = open_shard(path)
        try:
            query: sqlite3.Cursor = connection.execute(
                "SELECT sample_id,route_json,status,outcome,reason,key_fingerprint,"
                "updated_at,error,result_json FROM samples"
            )
            for row in query:
                sample_id: str = row[0]
                record: dict[str, object] = {
                    "run": run,
                    "worker": worker,
                    "sample_id": sample_id,
                    "category": route_category(json.loads(row[1])),
                    "status": row[2],
                    "outcome": row[3],
                    "reason": row[4],
                    "key_fingerprint": row[5],
                    "updated_at": row[6],
                    "error": row[7],
                }
                if row[8] is not None:
                    result: JsonObject = json.loads(row[8])
                    record.update(summarize_result(result))
                    calls.extend(call_rows(run, sample_id, result))
                samples.append(record)
        finally:
            connection.close()
    return RunTables(
        pa.Table.from_pylist(samples, schema=SAMPLE_SCHEMA),
        pa.Table.from_pylist(calls, schema=CALL_SCHEMA),
    )


def review_strata(run_dir: Path, per_stratum: int) -> list[Stratum]:
    """Pick a deterministic stratified sample of succeeded samples to review.

    Strata are label kind x route category. Within a stratum, samples are
    ordered by the SHA-256 of their ``sample_id`` (a fixed pseudo-random
    order) and the first ``per_stratum`` are kept. The first pass returns only
    small values to Python, though SQLite still parses each succeeded record
    to extract its validation mode; full audit records (hundreds of KB each)
    are loaded only for the picked samples. Failed and running rows are never
    read.

    Args:
        run_dir (Path): v3 run output directory, live or finished.
        per_stratum (int): Maximum samples kept per stratum.

    Returns:
        list[Stratum]: Strata in ``LABEL_KINDS`` order, then by category.

    Raises:
        ValueError: If ``per_stratum`` is below 1, an outcome is unknown, or
            a picked sample disappears between the two passes.
        FileNotFoundError: If ``run_dir`` is not a v3 run directory.
    """
    if per_stratum < 1:
        raise ValueError(f"per_stratum must be at least 1, got {per_stratum}")
    # (kind, category) -> [(sha256 of sample_id, sample_id, shard path)]
    members: dict[tuple[str, str], list[tuple[str, str, Path]]] = {}
    for path in existing_run_shards(run_dir):
        connection: sqlite3.Connection = open_shard(path)
        try:
            query: sqlite3.Cursor = connection.execute(
                "SELECT sample_id,outcome,route_json,"
                "json_extract(result_json,'$.validation_mode') "
                "FROM samples WHERE status='succeeded'"
            )
            for sample_id, outcome, route, mode in query:
                stratum: tuple[str, str] = (
                    label_kind(outcome, mode),
                    route_category(json.loads(route)),
                )
                digest: str = sha256_bytes(sample_id.encode("utf-8"))
                members.setdefault(stratum, []).append((digest, sample_id, path))
        finally:
            connection.close()
    strata: list[Stratum] = []
    for kind, category in sorted(
        members, key=lambda item: (LABEL_KINDS.index(item[0]), item[1])
    ):
        entries: list[tuple[str, str, Path]] = members[(kind, category)]
        results: list[JsonObject] = [
            fetch_result(path, sample_id)
            for _digest, sample_id, path in sorted(entries)[:per_stratum]
        ]
        strata.append(Stratum(kind, category, len(entries), results))
    return strata
