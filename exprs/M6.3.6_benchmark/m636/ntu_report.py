# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticate NTU backfills and add them to existing 19-task report points."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
from m496.report import install_observations, Inventory

from m636.contract import file_sha256


def ntu_summaries(plan_path: Path, plan_sha256: str, membership: Path) -> pa.Table:
    """Read completed NTU cells using their original model and file identities.

    Args:
        plan_path (Path): Pinned NTU backfill plan with original result references.
        plan_sha256 (str): Expected plan byte digest.
        membership (Path): Existing hard-dev manifest used by the native decoder.

    Returns:
        pa.Table: Native 200-question accuracy, token and TTFT summaries per cell.

    Raises:
        ValueError: Plan, model, completion, artifact or question coverage differs.
    """
    from stove.paths import results_dir

    if file_sha256(plan_path) != plan_sha256:
        raise ValueError("NTU backfill plan differs")
    # The producer's wire plan contains heterogeneous model and artifact metadata.
    plan: dict[str, Any] = json.loads(plan_path.read_bytes())
    root: Path = results_dir("M6.3.6_benchmark") / "ntu_backfill_20261024"
    cells: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    for cell in plan["cells"]:
        directory: Path = root / cell["name"]
        marker: Path = directory / "completion.json"
        if not marker.exists():
            continue  # Native M7.2 already contains NTU; it has no separate backfill.
        reference: Path = Path(cell["existing_result"])
        if file_sha256(reference) != cell["existing_result_sha256"]:
            raise ValueError(f"NTU original result differs: {reference}")
        original: dict[str, Any] = json.loads(reference.read_bytes())
        completion: dict[str, Any] = json.loads(marker.read_bytes())
        if (
            completion["questions"] != 200
            or completion["model"] != cell["model"]
            or completion["model_args"] != cell["model_args"]
            or original["config"]["model_args"] != cell["model_args"]
        ):
            raise ValueError(f"NTU checkpoint or protocol differs: {directory}")
        design, ratio = cell["name"].rsplit("_k", 1)
        metadata: dict[str, Any] = {
            "design": design,
            "stage": 1,
            "benchmark": "mvbench",
            "keep_ratio": float(ratio.replace("p", ".")),
            "model_args": cell["model_args"],
        }
        cells.append(metadata)
        if len(completion["files"]) != 2:
            raise ValueError(
                f"NTU requires one result and one timing file: {directory}"
            )
        for name, digest in completion["files"].items():
            path: Path = directory / name
            if (
                not path.resolve().is_relative_to(directory.resolve())
                or file_sha256(path) != digest
            ):
                raise ValueError(f"NTU artifact differs: {path}")
            files.append(
                {
                    **metadata,
                    "slice_id": 0,
                    "kind": "timing" if name == "timings.jsonl" else "result",
                    "filename": str(path),
                    "sha256": digest,
                }
            )
    database: duckdb.DuckDBPyConnection = duckdb.connect()
    inventory: Inventory = Inventory(
        pa.Table.from_pylist(cells),
        pa.Table.from_pylist(cells),
        pa.Table.from_pylist(files),
    )
    install_observations(database, inventory, membership, full_inputs=True)
    if database.sql("""SELECT 1 FROM raw_results r JOIN files f USING(filename)
        WHERE json_extract_string(r.json,'$.config.model_args') IS DISTINCT FROM f.model_args
        UNION ALL SELECT 1 FROM full_timings GROUP BY design,keep_ratio,task,doc_id
        HAVING count(*)<>1
    """).fetchone() is not None:
        raise ValueError("NTU raw model arguments or timing identities differ")
    if database.sql("""SELECT 1 FROM full_scores
        GROUP BY design,keep_ratio HAVING count(*)<>200 OR count(DISTINCT doc_id)<>200
        OR min(doc_id)<>0 OR max(doc_id)<>199
        OR bool_or(task<>'mvbench_fine_grained_pose' OR correct IS NULL)
    """).fetchone() is not None:
        raise ValueError("NTU backfill question identities differ")
    return database.sql(
        """SELECT s.design,s.benchmark,s.keep_ratio,count(*) AS questions,
        avg(100.0*s.correct::INTEGER) AS accuracy_pct,
        avg(t.tokens) FILTER(WHERE t.error IS NULL AND t.timing_error IS NULL AND t.tokens>0) AS mean_visual_tokens,
        count(t.tokens) FILTER(WHERE t.error IS NULL AND t.timing_error IS NULL AND t.tokens>0) AS token_rows,
        avg(CASE WHEN s.design='vista' AND isfinite(t.probe_ms) AND t.probe_ms>0 THEN t.probe_ms/1000
            ELSE recorded_ttft(t.pack_ms,t.stage_ms,t.pixel_upload_ms,t.probe_ms) END)
            FILTER(WHERE t.error IS NULL AND t.timing_error IS NULL) AS mean_ttft_seconds,
        count(CASE WHEN s.design='vista' AND isfinite(t.probe_ms) AND t.probe_ms>0 THEN t.probe_ms/1000
            ELSE recorded_ttft(t.pack_ms,t.stage_ms,t.pixel_upload_ms,t.probe_ms) END)
            FILTER(WHERE t.error IS NULL AND t.timing_error IS NULL) AS ttft_rows
        FROM full_scores s LEFT JOIN full_timings t
        USING(design,stage,benchmark,keep_ratio,slice_id,task,doc_id) GROUP BY ALL
    """
    ).to_arrow_table()


def include_ntu(points: pa.Table, extra: pa.Table) -> pa.Table:
    """Extend native 3,800-question points with authenticated 200-question NTU.

    Args:
        points (pa.Table): Existing label/benchmark/k, question/score and cost fields.
        extra (pa.Table): NTU summaries mapped to the same label/benchmark/k keys.

    Returns:
        pa.Table: Existing columns, with matching full-population metrics replaced.

    Raises:
        ValueError: Keys repeat or a matching base point already includes NTU.
    """
    database: duckdb.DuckDBPyConnection = duckdb.connect()
    database.register("points", points)
    database.register("extra", extra)
    if database.sql("""SELECT 1 FROM extra GROUP BY label,benchmark,keep_ratio
        HAVING count(*)<>1 OR min(questions)<>200
        UNION ALL SELECT 1 FROM points p JOIN extra e USING(label,benchmark,keep_ratio)
        WHERE p.questions<>3800 OR p.benchmark<>'mvbench'
    """).fetchone() is not None:
        raise ValueError("NTU overlay requires unique 200 + 3,800 question populations")
    replacements: list[str] = [
        "coalesce(p.questions+e.questions,p.questions) AS questions",
        """CASE WHEN e.questions IS NULL THEN p.accuracy_pct ELSE
            (p.accuracy_pct*p.questions+e.accuracy_pct*e.questions)/(p.questions+e.questions) END AS accuracy_pct""",
    ]
    # Token-only and TTFT-only charts keep their existing column interface.
    for mean, count in (
        ("mean_visual_tokens", "token_rows"),
        ("mean_ttft_seconds", "ttft_rows"),
    ):
        if mean not in points.column_names:
            continue
        replacements.extend(
            [
                f"""CASE WHEN e.questions IS NULL THEN p.{mean} ELSE
                (coalesce(p.{mean}*p.{count},0)+coalesce(e.{mean}*e.{count},0))
                /nullif(coalesce(p.{count},0)+coalesce(e.{count},0),0) END AS {mean}""",
                f"CASE WHEN e.questions IS NULL THEN p.{count} ELSE coalesce(p.{count},0)+coalesce(e.{count},0) END AS {count}",
            ]
        )
    return database.sql(f"""SELECT p.* REPLACE({','.join(replacements)})
        FROM points p LEFT JOIN extra e USING(label,benchmark,keep_ratio)
    """).to_arrow_table()
