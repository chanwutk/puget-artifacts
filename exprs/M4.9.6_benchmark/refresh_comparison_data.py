# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Refresh the small comparison snapshot without rendering the slow report.

The existing REPORT_temp calculation cells own raw-file authentication and
question matching. Reuse them once; the focused notebook reads only this JSON.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TYPE_CHECKING

import duckdb
import pyarrow as pa

# Resolve repository imports before loading the existing notebook calculations.
ROOT: Path = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from stove.logging import setup_logger  # noqa: E402

if TYPE_CHECKING:
    from m496.report import Inventory


def native_union_inventory(
    path: Path, expected_sha256: str, *, design: str, epoch: int
) -> Inventory:
    """Read only the authenticated native slices selected by a result union.

    Reused and retried slices can live in different roots. Never glob either
    root: historical partial outputs are not members of this pinned campaign.

    Args:
        path (Path): Explicit full-benchmark result-union manifest.
        expected_sha256 (str): Manifest byte digest pinned in results_config.
        design (str): Keyword-only report model identifier.
        epoch (int): Keyword-only selected checkpoint epoch.

    Returns:
        Inventory: Unique cells and native-authenticated input files.

    Raises:
        AssertionError: Manifest identity, complete slice roster, or pins differ.
        ValueError: Native completion binds altered or mismatched artifacts.
    """
    from m496.report import Inventory
    from m636.deployment import DATASETS, NUM_SLICES
    from m636.report import SLICE
    from run_allocation import Cell, completed, KEEP_RATIOS

    source: bytes = path.read_bytes()
    assert hashlib.sha256(source).hexdigest() == expected_sha256
    # This is a heterogeneous JSON boundary; native completed validates artifacts.
    union: dict[str, Any] = json.loads(source)
    assert union["epoch"] == epoch
    cells: dict[tuple[str, float], dict[str, Any]] = {}
    files: dict[str, dict[str, Any]] = {}
    slices: set[tuple[str, float, int]] = set()
    for row in union["slices"]:
        contract: dict[str, Any] = dict(row["contract"])
        rank: int = contract.pop("slice_id")
        benchmark: str = contract["dataset"]
        ratio: float = contract["keep_ratio"]
        assert (benchmark, ratio, rank) not in slices
        slices.add((benchmark, ratio, rank))
        assert contract["source_manifest_sha256"] == union["producer_manifest_sha256"]
        directory: Path = Path(row["output_dir"])
        contract_path: Path = directory / "run_contract.json"
        assert json.loads(contract_path.read_bytes()) == contract
        cell: Cell = Cell(
            next(spec for spec in DATASETS if spec.dataset == benchmark),
            ratio,
            "",
            directory,
            contract,
        )
        assert completed(cell, rank), f"unfinished native slice: {directory}/{rank}"
        marker: Path = (
            directory / "_success" / f"slice_{rank}_of_{cell.num_slices}.json"
        )
        assert marker == Path(row["success_marker"])
        marker_bytes: bytes = marker.read_bytes()
        payload: dict[str, Any] = json.loads(marker_bytes)
        if "success_marker_sha256" in row:
            assert (
                hashlib.sha256(marker_bytes).hexdigest() == row["success_marker_sha256"]
            )
            assert payload["files"] == row["files"]
        metadata: dict[str, Any] = {
            "design": design,
            "stage": 1,
            "benchmark": benchmark,
            "keep_ratio": ratio,
            "model_args_sha256": contract["model_args_sha256"],
            "source_manifest_sha256": contract["source_manifest_sha256"],
        }
        assert cells.get((benchmark, ratio), metadata) == metadata
        cells[(benchmark, ratio)] = metadata
        for kind, artifact, digest in (
            (
                "contract",
                contract_path,
                hashlib.sha256(contract_path.read_bytes()).hexdigest(),
            ),
            ("marker", marker, hashlib.sha256(marker_bytes).hexdigest()),
            *(
                (
                    "timing" if name.endswith(".jsonl") else "result",
                    directory / name,
                    digest,
                )
                for name, digest in payload["files"].items()
            ),
        ):
            match: re.Match[str] | None = SLICE.search(artifact.name)
            assert (
                kind == "contract" or match is not None and int(match.group(1)) == rank
            )
            files[str(artifact)] = {
                **metadata,
                "slice_id": -1 if kind == "contract" else rank,
                "kind": kind,
                "filename": str(artifact),
                "sha256": digest,
            }
    assert slices == {
        (spec.dataset, ratio, rank)
        for spec in DATASETS
        for ratio in KEEP_RATIOS
        for rank in range(NUM_SLICES)
    }
    assert len(slices) == union["expected_slice_count"]
    return Inventory(
        pa.Table.from_pylist(
            [
                {
                    "design": design,
                    "stage": 1,
                    "epoch": epoch,
                    "checkpoint_model_sha256": union["checkpoint_model_sha256"],
                    "validation_result_sha256": union["validation_result_sha256"],
                    "source_sha256": union["producer_manifest_sha256"],
                    "union_sha256": expected_sha256,
                }
            ]
        ),
        pa.Table.from_pylist(list(cells.values())),
        pa.Table.from_pylist(list(files.values())),
    )


def spatial_full_inventory(
    root: Path,
    pins: dict[str, str],
    *,
    design: str = "text_so400m",
    epoch: int = 13,
    contract_pattern: str = "k_0p*/*/run_contract.json",
    expected_contract_count: int = 16,
) -> Inventory:
    """Read native full spatial cells without inventing completion markers.

    Args:
        root (Path): Existing full spatial benchmark root.
        pins (dict[str, str]): Contract and raw MVBench byte ledgers.
        design (str): Keyword-only report model identifier; defaults to Text S1.
        epoch (int): Keyword-only checkpoint epoch; defaults to 13.
        contract_pattern (str): Keyword-only root-relative contract glob; defaults
            to the original full-S1 directory layout.
        expected_contract_count (int): Keyword-only exact native cell count;
            defaults to four datasets at four budgets.

    Returns:
        Inventory: Authenticated native result and timing files.

    Raises:
        AssertionError: A ledger differs or an available-media slice is unfinished.
    """
    # Reuse the producer's exact completion contract, as REPORT_temp does for V2s.
    from m496.report import Inventory
    from m636.deployment import DATASETS, DatasetSpec
    from run_allocation import Cell, completed

    contracts: list[Path] = sorted(root.glob(contract_pattern))
    ledger: list[tuple[str, str]] = [
        (p.relative_to(root).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest())
        for p in contracts
    ]
    assert len(contracts) == expected_contract_count
    assert (
        hashlib.sha256(
            json.dumps(ledger, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
        == pins["contracts_ledger_sha256"]
    )
    cells: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    mv_ledger: list[tuple[str, str]] = []
    for path in contracts:
        contract: dict[str, Any] = json.loads(path.read_bytes())
        directory: Path = path.parent
        benchmark: str = contract["dataset"]
        spec: DatasetSpec = next(s for s in DATASETS if s.dataset == benchmark)
        cell: Cell = Cell(spec, contract["keep_ratio"], "", directory, contract)
        metadata: dict[str, Any] = {
            "design": design,
            "stage": 1,
            "benchmark": benchmark,
            "keep_ratio": contract["keep_ratio"],
            "model_args_sha256": contract["model_args_sha256"],
        }
        cells.append(metadata)
        files.append(
            {
                **metadata,
                "slice_id": -1,
                "kind": "contract",
                "filename": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        paths: set[Path] = set()
        for rank in range(cell.num_slices):
            marker: Path = (
                directory / "_success" / f"slice_{rank}_of_{cell.num_slices}.json"
            )
            if completed(cell, rank):
                paths.update(
                    directory / name
                    for name in json.loads(marker.read_bytes())["files"]
                )
                files.append(
                    {
                        **metadata,
                        "slice_id": rank,
                        "kind": "marker",
                        "filename": str(marker),
                        "sha256": hashlib.sha256(marker.read_bytes()).hexdigest(),
                    }
                )
            else:
                assert (
                    benchmark == "mvbench"
                ), f"unfinished full spatial slice: {marker}"
        if benchmark == "mvbench":
            # Pin the entire native corpus, including completed NTU runs or
            # historical missing-media failures; callers choose the population.
            paths.update(directory.glob(f"*/*/*_slice_*_of_{cell.num_slices}.json"))
            paths.update(directory.glob(f"timings/slice_*_of_{cell.num_slices}.jsonl"))
        for artifact in sorted(paths):
            match: re.Match[str] | None = re.search(
                rf"slice_(\d+)_of_{cell.num_slices}\.(?:json|jsonl)$", artifact.name
            )
            assert match is not None
            digest: str = hashlib.sha256(artifact.read_bytes()).hexdigest()
            files.append(
                {
                    **metadata,
                    "slice_id": int(match.group(1)),
                    "kind": "timing" if artifact.suffix == ".jsonl" else "result",
                    "filename": str(artifact),
                    "sha256": digest,
                }
            )
            if benchmark == "mvbench":
                mv_ledger.append((artifact.relative_to(root).as_posix(), digest))
    assert (
        hashlib.sha256(
            json.dumps(
                sorted(mv_ledger), separators=(",", ":"), ensure_ascii=False
            ).encode()
        ).hexdigest()
        == pins["mvbench_ledger_sha256"]
    )
    return Inventory(
        pa.table({"design": [design], "stage": [1], "epoch": [epoch]}),
        pa.Table.from_pylist(cells),
        pa.Table.from_pylist(files),
    )


def main() -> None:
    """Publish authenticated hard-dev/full points for the focused notebook.

    Returns:
        None.

    Raises:
        AssertionError: Source changed during refresh or score coverage differs.
    """
    import jupytext

    os.chdir(ROOT)
    source: Path = ROOT / "REPORT_temp.md"
    source_bytes: bytes = source.read_bytes()
    # Notebook globals genuinely contain heterogeneous framework and JSON objects.
    state: dict[str, Any] = {}
    log: logging.Logger = setup_logger(
        "comparison_refresh", ROOT / "_scratch/comparison_refresh.log"
    )
    for cell in jupytext.read(source).cells:
        if cell.cell_type == "code" and not cell.source.lstrip().startswith(
            ("display(", "show_table(")
        ):
            exec(compile(cell.source, str(source), "exec"), state)
    assert source.read_bytes() == source_bytes, "REPORT_temp changed during refresh"
    con: duckdb.DuckDBPyConnection = state["connection"]
    old: duckdb.DuckDBPyConnection = state["old_database"]
    from m496.report import install_observations
    from stove.paths import results_dir

    spatial_pins: dict[str, str] = state["config"]["spatial_full"]
    assert state["spatial_inventory"].runs["selection_sha256"].to_pylist() == [
        spatial_pins["selection_sha256"]
    ]
    spatial_inventory: Inventory = spatial_full_inventory(
        results_dir("M6.3.6_benchmark") / spatial_pins["root"], spatial_pins
    )
    spatial: duckdb.DuckDBPyConnection = duckdb.connect()
    install_observations(
        spatial, spatial_inventory, state["member_path"], full_inputs=True
    )
    spatial.register(
        "full_reference_members",
        con.sql("SELECT * FROM full_reference_members").to_arrow_table(),
    )
    spatial.register(
        "available_full_members",
        con.sql("SELECT * FROM available_full_members").to_arrow_table(),
    )
    for table in ("full_scores", "full_timings"):
        assert spatial.sql(f"""SELECT 1 FROM {table}
            GROUP BY design,stage,benchmark,keep_ratio,task,doc_id HAVING count(*)<>1
        """).fetchone() is None
    assert spatial.sql("""SELECT 1 FROM full_scores s LEFT JOIN full_reference_members m
        USING(benchmark,task,doc_id) WHERE m.doc_id IS NULL OR s.correct IS NULL
          OR s.doc_hash IS DISTINCT FROM m.doc_hash OR s.prompt_hash IS DISTINCT FROM m.prompt_hash
          OR s.target_hash IS DISTINCT FROM m.target_hash LIMIT 1
    """).fetchone() is None
    assert (
        spatial.sql(
            """SELECT 1 FROM raw_results r JOIN files f USING(filename)
        WHERE sha256(json_extract_string(r.json,'$.config.model_args')) IS DISTINCT FROM f.model_args_sha256
          OR regexp_extract(json_extract_string(r.json,'$.config.model_args'),
             '(?:^|,)m49_selection_sha256=([^,]+)',1) IS DISTINCT FROM $selection
    """,
            params={"selection": spatial_pins["selection_sha256"]},
        ).fetchone()
        is None
    )
    spatial_points: pa.Table = spatial.sql("""SELECT 'full' AS scope,
        'SPruner · Text S1 best AP' AS label,s.benchmark,s.keep_ratio,count(*) AS questions,
        avg(100.0*coalesce(s.correct,false)::INTEGER) AS accuracy_pct,
        avg(t.tokens) FILTER(WHERE t.error IS NULL AND t.timing_error IS NULL AND t.tokens>0) AS mean_visual_tokens,
        count(t.tokens) FILTER(WHERE t.error IS NULL AND t.timing_error IS NULL AND t.tokens>0) AS token_rows,
        avg(recorded_ttft(t.pack_ms,t.stage_ms,t.pixel_upload_ms,t.probe_ms))
            FILTER(WHERE t.error IS NULL AND t.timing_error IS NULL) AS mean_ttft_seconds,
        count(recorded_ttft(t.pack_ms,t.stage_ms,t.pixel_upload_ms,t.probe_ms))
            FILTER(WHERE t.error IS NULL AND t.timing_error IS NULL) AS ttft_rows
        FROM full_scores s JOIN available_full_members USING(benchmark,task,doc_id)
        LEFT JOIN full_timings t USING(design,stage,benchmark,keep_ratio,slice_id,task,doc_id)
        GROUP BY ALL
    """).to_arrow_table()
    con.register("spatial_full_points", spatial_points)
    assert (
        con.sql(
            """SELECT count(*)=16 AND bool_and(p.questions=e.n) FROM spatial_full_points p
        JOIN (SELECT benchmark,count(*) AS n FROM available_full_members GROUP BY benchmark) e USING(benchmark)
    """
        ).fetchone()
        == (True,)
    )
    state["input_ledger"].update(
        {row["filename"]: row["sha256"] for row in spatial_inventory.files.to_pylist()}
    )
    old.register(
        "supported_rows",
        state["old_full_database"].sql("SELECT * FROM old_full_rows").to_arrow_table(),
    )
    # This existing table contains both V2 and historical-pruner timing rows.
    old.register(
        "supported_timings",
        state["old_full_database"].sql("SELECT * FROM timings").to_arrow_table(),
    )
    old_points: pa.Table = old.sql("""
        SELECT 'hard-dev' AS scope,design,benchmark,keep_ratio,count(*) AS questions,
               avg(100.0*CASE WHEN tokens IS NULL THEN false ELSE coalesce(correct,false) END::INTEGER)
                   AS accuracy_pct,
               avg(tokens) AS mean_visual_tokens,count(tokens) AS token_rows,
               avg(ttft_seconds) AS mean_ttft_seconds,count(ttft_seconds) AS ttft_rows
        FROM observations GROUP BY ALL
        UNION ALL
        SELECT 'full',s.design,s.benchmark,s.keep_ratio,count(*),
               avg(100.0*s.effective_correct::INTEGER),avg(s.tokens),count(s.tokens),
               avg(recorded_ttft(t.pack_ms,t.stage_ms,t.pixel_upload_ms,t.probe_ms))
                   FILTER(WHERE t.error IS NULL AND t.timing_error IS NULL),
               count(recorded_ttft(t.pack_ms,t.stage_ms,t.pixel_upload_ms,t.probe_ms))
                   FILTER(WHERE t.error IS NULL AND t.timing_error IS NULL)
        FROM supported_rows s LEFT JOIN supported_timings t
        USING(design,stage,benchmark,keep_ratio,slice_id,task,doc_id) GROUP BY ALL
    """).to_arrow_table()
    assert old_points.num_rows == 80
    con.register("old_snapshot_points", old_points)
    con.register("half_full_ttft", state["half_full_ttft"])
    con.register(
        "full_v2s_tokens",
        state["full_database"].sql("""
        SELECT benchmark,keep_ratio,mean_visual_tokens,available AS token_rows
        FROM full_plot_cells WHERE design='m63_v2s'
    """).to_arrow_table(),
    )
    points: pa.Table = con.sql(
        """
        WITH combined AS (
            SELECT 'hard-dev' AS scope,label,benchmark,keep_ratio,questions,accuracy_pct,
                   mean_visual_tokens,token_rows,mean_ttft_seconds,ttft_rows
            FROM comparison_points WHERE label IN ($temporal,'M4.9 Text S1 · best AP')
            UNION ALL
            SELECT scope,CASE design WHEN 'm63_v2' THEN 'TPruner · V2 E3'
                   WHEN 'm33_pre' THEN 'M3.3 Pretrained' ELSE 'M3.3 GRPO' END,
                   benchmark,keep_ratio,questions,accuracy_pct,mean_visual_tokens,token_rows,
                   mean_ttft_seconds,ttft_rows FROM old_snapshot_points
            UNION ALL
            SELECT 'hard-dev',label,benchmark,keep_ratio,questions,accuracy_pct,
                   mean_visual_tokens,token_rows,mean_ttft_seconds,ttft_rows
            FROM chart_points WHERE label IN ('VistaLLM','AutoGaze G1')
            UNION ALL
            SELECT 'full',p.label,p.benchmark,p.keep_ratio,p.questions,p.accuracy_pct,
                   t.mean_visual_tokens,t.token_rows,p.mean_ttft_seconds,p.ttft_rows
            FROM half_full_ttft p JOIN full_v2s_tokens t USING(benchmark,keep_ratio)
            UNION ALL
            SELECT 'full',label,benchmark,keep_ratio,questions,accuracy_pct,NULL,NULL,
                   mean_ttft_seconds,ttft_rows
            FROM complete_full_external WHERE label IN ('VistaLLM','AutoGaze G1')
            UNION ALL SELECT * FROM spatial_full_points
        )
        SELECT * REPLACE(CASE label WHEN $temporal THEN 'TPruner · V2s E4'
            WHEN 'M4.9 Text S1 · best AP' THEN 'SPruner · Text S1 best AP'
            ELSE label END AS label) FROM combined ORDER BY scope,label,benchmark,keep_ratio
    """,
        params={"temporal": state["v2s_label"]},
    ).to_arrow_table()
    con.register("snapshot_points", points)
    assert con.sql("""SELECT 1 FROM snapshot_points
        GROUP BY scope,label,benchmark,keep_ratio HAVING count(*)<>1
    """).fetchone() is None
    # Keep the original common-19-task calculations reproducible, then extend
    # only models with a verified matching NTU run to their native 4,000 rows.
    from m636.ntu_report import include_ntu

    con.register("ntu", state["ntu"])
    extra: pa.Table = con.sql("""SELECT * EXCLUDE(design), CASE design
        WHEN 'm49_s1' THEN 'SPruner · Text S1 best AP'
        WHEN 'v2s' THEN 'TPruner · V2s E4' ELSE 'VistaLLM' END AS label
        FROM ntu WHERE design IN ('m49_s1','v2s','vista')
    """).to_arrow_table()
    updated_full: pa.Table = include_ntu(
        con.sql("SELECT * FROM snapshot_points WHERE scope='full'").to_arrow_table(),
        extra,
    )
    points = pa.concat_tables(
        [
            updated_full,
            con.sql(
                "SELECT * FROM snapshot_points WHERE scope<>'full'"
            ).to_arrow_table(),
        ]
    )
    output: Path = ROOT / "comparison_data/v2s_e4.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_report_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "raw_input_ledger": {
            "input files": len(state["input_ledger"]),
            "byte-ledger SHA-256": hashlib.sha256(
                json.dumps(sorted(state["input_ledger"].items())).encode()
            ).hexdigest(),
        },
        "temporal_checkpoint_sha256": state["v2s_config"]["checkpoint_model_sha256"],
        "temporal_v2_contract_sha256": state["config"]["temporal_v2"][
            "contract_sha256"
        ],
        "hard_dev_sha256": state["config"]["hard_dev"]["sha256"],
        "points": points.to_pylist(),
    }
    staged: Path = output.with_suffix(".tmp")
    staged.write_text(
        json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n"
    )
    os.replace(staged, output)
    log.info(
        "Published %s: %d points, sha256=%s",
        output,
        points.num_rows,
        hashlib.sha256(output.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
