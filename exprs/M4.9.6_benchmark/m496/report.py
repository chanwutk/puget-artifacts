# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Read authenticated benchmark slices; aggregate their documents with DuckDB."""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import cast, NamedTuple

import duckdb
import pyarrow as pa

# Use the same owning validator as the launcher/finalizer, not M4.7's sibling.
REPO_ROOT: Path = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "exprs/M4.8_best_ap_hard_dev"))
from harddev_artifact import file_sha256, validate_completion  # noqa: E402

from m496.deployment import (  # noqa: E402
    DATASETS,
    MODEL_NAME,
    NUM_SLICES,
    operating_points,
    SelectedModel,
    slice_contract,
)
from m496.plan import BenchmarkPlan, load_plan  # noqa: E402


class Campaign(NamedTuple):
    """Pin one stage's benchmark plan, including an explicitly unlaunched stage.

    Attributes:
        design (str): Base or text-only tower arm.
        stage (int): One-based training stage.
        plan (Path): Controller-local benchmark plan.
        sha256 (str | None): Expected semantic digest; None means not launched.
    """

    design: str
    stage: int
    plan: Path
    sha256: str | None


class Inventory(NamedTuple):
    """Snapshot the input files without writing to live controller state.

    Attributes:
        runs (pa.Table): Stage winners and plan identities.
        cells (pa.Table): Requested stage/dataset/k roster, including empty cells.
        files (pa.Table): Exact marker, result, and timing files and byte digests.
    """

    runs: pa.Table
    cells: pa.Table
    files: pa.Table


def discover(campaigns: list[Campaign]) -> Inventory:
    """Authenticate published slices and capture only their associated timings.

    Timing JSONL is not covered by the evaluator's success marker: its own
    digest is recorded here, and SQL subsequently checks identity and coverage.
    Missing markers are ordinary live-sweep incompleteness, not failures.

    Args:
        campaigns (list[Campaign]): Explicit pinned report scope.

    Returns:
        Inventory: Immutable file-discovery snapshot for SQL analysis.

    Raises:
        ValueError: A plan, selection, marker, or bound result differs.
    """
    runs: list[dict[str, str | int | float | None]] = []
    cells: list[dict[str, str | int | float]] = []
    files: list[dict[str, str | int | float]] = []
    for campaign in campaigns:
        for point in operating_points():
            for spec in DATASETS:
                cells.append(
                    {
                        "design": campaign.design,
                        "stage": campaign.stage,
                        "benchmark": spec.dataset,
                        "keep_ratio": point.value,
                    }
                )
        if campaign.sha256 is None:
            if campaign.plan.exists():
                raise ValueError(
                    f"new stage needs an explicit report pin: {campaign.plan}"
                )
            runs.append(
                {
                    "design": campaign.design,
                    "stage": campaign.stage,
                    "epoch": None,
                    "validation_ap": None,
                    "plan_sha256": None,
                    "source_sha256": None,
                    "selection_sha256": None,
                }
            )
            continue
        plan: BenchmarkPlan = load_plan(campaign.plan, campaign.sha256)
        if len(plan.selections) != 1:
            raise ValueError("report expects an isolated stage plan")
        selected: SelectedModel = plan.selections[0].selected_model()
        if (
            selected.design_name != campaign.design
            or selected.selection.stage != campaign.stage
        ):
            raise ValueError("report campaign differs from selected model")
        runs.append(
            {
                "design": campaign.design,
                "stage": campaign.stage,
                "epoch": selected.selection.best_epoch,
                "validation_ap": selected.selection.best_macro_ap,
                "plan_sha256": plan.sha256,
                "source_sha256": plan.source_manifest_sha256,
                "selection_sha256": selected.selection_sha256,
            }
        )
        for point in operating_points():
            for spec in DATASETS:
                directory: Path = (
                    plan.output_root / campaign.design / point.tag / spec.dataset
                )
                contract: dict[str, object] = slice_contract(
                    selected,
                    spec,
                    point,
                    benchmark_plan_sha256=plan.sha256,
                    benchmark_source_sha256=plan.source_manifest_sha256,
                )
                for slice_id in range(NUM_SLICES):
                    marker: Path = (
                        directory
                        / "_success"
                        / f"slice_{slice_id}_of_{NUM_SLICES}.json"
                    )
                    if not marker.exists() and not marker.is_symlink():
                        continue
                    bound: dict[str, str] = validate_completion(
                        directory,
                        contract=contract,
                        task=spec.task,
                        slice_id=slice_id,
                        num_slices=NUM_SLICES,
                        expected_model=MODEL_NAME,
                    )
                    paths: list[tuple[str, Path, str]] = [
                        ("marker", marker, file_sha256(marker)),
                        *(
                            ("result", directory / name, digest)
                            for name, digest in bound.items()
                        ),
                    ]
                    timing: Path = (
                        directory
                        / "timings"
                        / f"slice_{slice_id}_of_{NUM_SLICES}.jsonl"
                    )
                    if timing.exists() or timing.is_symlink():
                        paths.append(("timing", timing, file_sha256(timing)))
                    for kind, path, digest in paths:
                        files.append(
                            {
                                "design": campaign.design,
                                "stage": campaign.stage,
                                "benchmark": spec.dataset,
                                "keep_ratio": point.value,
                                "slice_id": slice_id,
                                "kind": kind,
                                "filename": str(path),
                                "sha256": digest,
                            }
                        )
    return Inventory(
        pa.Table.from_pylist(runs),
        pa.Table.from_pylist(cells),
        pa.Table.from_pylist(files),
    )


def install_observations(
    connection: duckdb.DuckDBPyConnection,
    inventory: Inventory,
    membership: Path,
    *,
    full_inputs: bool = False,
    pixel_upload_field: str | None = "m41_vision_h2d_ms",
) -> None:
    """Join native scores, tokens and post-upload TTFT by document identity.

    M4.9 inherits M4.1's nested pixel-upload timer. TTFT keeps required
    pruning/encoding work but excludes that upload and the wrapper upload;
    neither video decode/preprocessing nor answer decoding is in this axis.

    Args:
        connection (duckdb.DuckDBPyConnection): Report-local database.
        inventory (Inventory): Authenticated discovery snapshot with result files.
        membership (Path): Digest-checked hard-dev-v2 manifest.
        full_inputs (bool): Project authenticated full-data inputs onto members,
            retaining full_scores/full_timings for separate full-data charts.
            Defaults to False: hard-dev producers must not emit extra rows.
        pixel_upload_field (str | None): Recorded scorer upload timer; M3.3 uses
            siglip2_tile_upload_ms instead of the default M4.1 timer. None
            explicitly retains uninstrumented nested pixel preparation/upload
            in TTFT, as required for fresh V8/M6.12 results; it is not a
            measurement of zero upload cost. Named but missing timers stay NULL.

    Returns:
        None.

    Raises:
        ValueError: Identities, hashes, scores, or timing rows are inconsistent.
    """
    connection.register("runs", inventory.runs)
    connection.register("cells", inventory.cells)
    connection.register("files", inventory.files)
    result_files: list[str] = [
        cast(str, row[0])
        for row in connection.sql(
            "SELECT filename FROM files WHERE kind='result'"
        ).fetchall()
    ]
    timing_files: list[str] = [
        cast(str, row[0])
        for row in connection.sql(
            "SELECT filename FROM files WHERE kind='timing'"
        ).fetchall()
    ]
    # read_json_objects preserves heterogeneous task metrics as JSON, rather
    # than inferring a different nested struct for every MVBench subtask.
    for table, paths in (("raw_results", result_files), ("raw_timings", timing_files)):
        connection.execute(f"CREATE TABLE {table} (filename VARCHAR, json JSON)")
        if paths:
            connection.execute(
                f"""INSERT INTO {table}
                SELECT filename, json FROM read_json_objects(
                    $paths, format='auto', filename=true)""",
                {"paths": paths},
            )
    connection.execute(
        """CREATE TABLE members AS
        SELECT json_extract_string(j.value, '$.benchmark') AS benchmark,
               json_extract_string(j.value, '$.subtask') AS task,
               json_extract_string(j.value, '$.doc_id')::INTEGER AS doc_id,
               json_extract_string(j.value, '$.doc_hash') AS doc_hash,
               json_extract_string(j.value, '$.prompt_hash') AS prompt_hash,
               json_extract_string(j.value, '$.target_hash') AS target_hash
        FROM read_json_objects($path) r, json_each(r.json, '$.rows') j""",
        {"path": str(membership)},
    )
    connection.execute(
        """
        CREATE TABLE scores AS
        SELECT f.design, f.stage, f.keep_ratio, f.benchmark, f.slice_id,
               json_extract_string(r.json, '$.task') AS task,
               json_extract_string(j.value, '$.doc_id')::INTEGER AS doc_id,
               json_extract_string(j.value, '$.doc_hash') AS doc_hash,
               json_extract_string(j.value, '$.prompt_hash') AS prompt_hash,
               json_extract_string(j.value, '$.target_hash') AS target_hash,
               CASE f.benchmark
                 WHEN 'videomme' THEN
                   coalesce(upper(trim(json_extract_string(j.value, '$.videomme_percetion_score.pred_answer'))),'')
                   = upper(trim(json_extract_string(j.value, '$.videomme_percetion_score.answer')))
                 WHEN 'longvideobench' THEN
                   coalesce(upper(trim(json_extract_string(j.value, '$.lvb_acc.parsed_pred'))),'')
                   = upper(trim(json_extract_string(j.value, '$.lvb_acc.answer')))
                 WHEN 'hlvid' THEN json_extract_string(j.value, '$.hlvid_accuracy.correct')::INTEGER=1
                 WHEN 'mvbench' THEN json_extract_string(j.value, '$.mvbench_accuracy.score')::INTEGER=1
               END AS correct
        FROM raw_results r JOIN files f USING (filename), json_each(r.json, '$.logs') j;
        CREATE TABLE timings AS
        SELECT f.design, f.stage, f.keep_ratio, f.benchmark, f.slice_id,
               r.json AS details,
               json_extract_string(r.json, '$.task') AS task,
               json_extract_string(r.json, '$.doc_id')::INTEGER AS doc_id,
               try_cast(json_extract_string(r.json, '$.mr_total_tokens_count') AS DOUBLE) AS tokens,
               try_cast(json_extract_string(r.json, '$.mr_fine_tokens_count') AS DOUBLE) AS fine_tokens,
               try_cast(json_extract_string(r.json, '$.mr_coarse_tokens_count') AS DOUBLE) AS coarse_tokens,
               try_cast(json_extract_string(r.json, '$.mr_context_clamped') AS DOUBLE) AS context_clamped,
               try_cast(json_extract_string(r.json, '$.pack_total_ms') AS DOUBLE) AS pack_ms,
               try_cast(json_extract_string(r.json, '$.stage_ms') AS DOUBLE) AS stage_ms,
               coalesce(try_cast(json_extract_string(r.json, $upload_path) AS DOUBLE),
                        $untracked_upload_ms) AS pixel_upload_ms,
               try_cast(json_extract_string(r.json, '$.generate_ttft_ms') AS DOUBLE) AS probe_ms,
               try_cast(json_extract_string(r.json, '$.scorer_compile') AS DOUBLE) AS scorer_compile,
               json_extract_string(r.json, '$.error') AS error,
               json_extract_string(r.json, '$.timing_error') AS timing_error
        FROM raw_timings r JOIN files f USING (filename);
    """,
        {
            "upload_path": (
                None if pixel_upload_field is None else f"$.{pixel_upload_field}"
            ),
            "untracked_upload_ms": 0.0 if pixel_upload_field is None else None,
        },
    )
    if full_inputs:
        connection.execute("""
            ALTER TABLE scores RENAME TO full_scores;
            ALTER TABLE timings RENAME TO full_timings;
            CREATE VIEW scores AS SELECT s.* FROM full_scores s
                SEMI JOIN members USING (benchmark,task,doc_id);
            CREATE VIEW timings AS SELECT t.* FROM full_timings t
                SEMI JOIN members USING (benchmark,task,doc_id);
        """)
    validate_observations(connection)
    connection.execute("""
        CREATE MACRO recorded_ttft(pack_ms, stage_ms, pixel_upload_ms, probe_ms) AS
            CASE WHEN isfinite(pack_ms) AND pack_ms>=0
                       AND isfinite(stage_ms) AND stage_ms>=0
                       AND isfinite(pixel_upload_ms) AND pixel_upload_ms>=0
                       AND isfinite(probe_ms) AND probe_ms>0
                       AND stage_ms+pixel_upload_ms<=pack_ms
                       AND isfinite(pack_ms-stage_ms-pixel_upload_ms+probe_ms)
                       AND pack_ms-stage_ms-pixel_upload_ms+probe_ms>0
                 THEN (pack_ms-stage_ms-pixel_upload_ms+probe_ms)/1000 END;
        CREATE VIEW observations AS
        SELECT s.*, CASE WHEN t.error IS NULL AND t.timing_error IS NULL AND t.tokens>0
                         THEN t.tokens END AS tokens,
               t.fine_tokens, t.coarse_tokens, t.context_clamped,
               CASE WHEN t.error IS NULL AND t.timing_error IS NULL
                    THEN recorded_ttft(t.pack_ms,t.stage_ms,t.pixel_upload_ms,t.probe_ms) END AS ttft_seconds,
               t.scorer_compile
        FROM scores s LEFT JOIN timings t
        USING (design, stage, keep_ratio, benchmark, slice_id, task, doc_id);
        CREATE VIEW coverage AS
        WITH finished AS (
            SELECT design, stage, keep_ratio, benchmark, count(*) AS slices
            FROM files WHERE kind='marker' GROUP BY ALL
        ), documents AS (
            SELECT design, stage, keep_ratio, benchmark, count(*) AS scored,
                   count(tokens) AS tokened, avg(100.0*correct::INTEGER) AS accuracy_pct,
                   avg(tokens) AS mean_visual_tokens, avg(fine_tokens) AS mean_fine_tokens,
                   avg(coarse_tokens) AS mean_coarse_tokens,
                   count(ttft_seconds) AS ttfted, avg(ttft_seconds) AS mean_ttft_seconds,
                   sum(context_clamped) AS clamped_rows
            FROM observations GROUP BY ALL
        ), expected AS (SELECT benchmark, count(*) AS selected FROM members GROUP BY benchmark)
        SELECT c.*, e.selected, coalesce(f.slices,0) AS slices,
               coalesce(d.scored,0) AS scored, coalesce(d.tokened,0) AS tokened,
               coalesce(f.slices=16 AND d.scored=e.selected AND d.tokened=e.selected, false) AS complete,
               coalesce(d.ttfted,0) AS ttfted,
               coalesce(f.slices=16 AND d.scored=e.selected AND d.ttfted=e.selected, false) AS ttft_complete,
               d.mean_ttft_seconds,
               d.accuracy_pct, d.mean_visual_tokens, d.mean_fine_tokens,
               d.mean_coarse_tokens, d.clamped_rows
        FROM cells c JOIN expected e USING (benchmark)
        LEFT JOIN finished f USING (design, stage, keep_ratio, benchmark)
        LEFT JOIN documents d USING (design, stage, keep_ratio, benchmark);
    """)


def install_historical_timings(
    connection: duckdb.DuckDBPyConnection, membership: Path
) -> None:
    """Read the original timing files for the already-pinned baseline points.

    Reuse owning M4.2 path resolution and M4.8 corpus authentication. M3.3
    has no frozen timing-byte ledger; capture its current digests explicitly.
    Numerical filtering, validation and aggregation remain in DuckDB.

    Args:
        connection (duckdb.DuckDBPyConnection): Database with baselines, members
            and the recorded_ttft macro installed.
        membership (Path): Digest-checked manifest containing the M4.2 ledger.

    Returns:
        None.

    Raises:
        ValueError: Timing provenance, identities or baseline token means differ.
    """
    # These are the same owning adapters used to produce the pinned CSV.
    sys.path.insert(0, str(REPO_ROOT / "exprs/M5.3_hard_dev_v2"))
    sys.path.insert(0, str(REPO_ROOT / "exprs/M4.7_m41_tiled_rl_ablation"))
    from harddev_sources_m48 import (
        _corpus_identity,
        CAMPAIGN,
        COARSE_CAMPAIGN,
        COARSE_TIMING_CORPUS,
        NATIVE_CAMPAIGN,
        NATIVE_COARSE_CAMPAIGN,
        NATIVE_COARSE_TIMING_CORPUS,
        NATIVE_TIMING_CORPUS,
        TIMING_CORPUS,
    )
    from source_panel import _cell_root, BuildConfig, load_config
    from stove.paths import results_dir

    config: BuildConfig = load_config(
        REPO_ROOT / "exprs/M5.3_hard_dev_v2/results_config.yaml"
    )
    raw: dict[str, object] = json.loads(membership.read_text())
    authentication: dict[str, object] = cast(dict[str, object], raw["authentication"])
    ledger: dict[str, object] = cast(
        dict[str, object], authentication["m4_results_and_timings"]
    )
    pins: dict[str, str] = {
        str(item["path"]): str(item["sha256"])
        for item in cast(list[dict[str, object]], ledger["files"])
        if item["kind"] == "timing"
    }
    m42_root: Path = results_dir("M4.2_pruner_mvbench") / "bench"
    m48_root: Path = results_dir("M4.8_best_ap_hard_dev")
    campaigns: dict[tuple[str, bool], tuple[str, tuple[int, int, str]]] = {
        ("m48_best_ap_native", False): (NATIVE_CAMPAIGN, NATIVE_TIMING_CORPUS),
        ("m48_best_ap_native", True): (
            NATIVE_COARSE_CAMPAIGN,
            NATIVE_COARSE_TIMING_CORPUS,
        ),
        ("m48_best_ap", False): (CAMPAIGN, TIMING_CORPUS),
        ("m48_best_ap", True): (COARSE_CAMPAIGN, COARSE_TIMING_CORPUS),
    }
    for campaign, expected in campaigns.values():
        root: Path = m48_root / campaign
        paths: list[Path] = sorted(root.glob("*/*/timings/slice_*_of_16.jsonl"))
        if _corpus_identity(root, paths) != expected:
            raise ValueError(f"historical timing corpus differs: {root}")
    files: list[dict[str, str | float]] = []
    for label, source, cell, benchmark, keep_ratio in connection.sql(
        "SELECT label,source,cell,benchmark,keep_ratio FROM baselines"
    ).fetchall():
        task: str = (
            "longvideobench_val_v" if benchmark == "longvideobench" else str(benchmark)
        )
        if source == "M4.2":
            directory: Path = _cell_root(
                config,
                m42_root,
                str(cell).rsplit("_k", 1)[0],
                str(benchmark),
                float(keep_ratio),
            )
        elif source == "M3.3":
            directory = results_dir("M3.3_benchmarks") / "v3" / str(cell) / task
        else:
            campaign, _ = campaigns[(str(source), "_m2_" in str(cell))]
            directory = m48_root / campaign / str(cell) / str(benchmark)
        for slice_id in range(NUM_SLICES):
            path: Path = (
                directory / "timings" / f"slice_{slice_id}_of_{NUM_SLICES}.jsonl"
            )
            digest: str = file_sha256(path)
            if (
                source == "M4.2"
                and pins.get(path.relative_to(m42_root).as_posix()) != digest
            ):
                raise ValueError(f"historical timing ledger differs: {path}")
            files.append(
                {
                    "label": str(label),
                    "source": str(source),
                    "benchmark": str(benchmark),
                    "keep_ratio": float(keep_ratio),
                    "filename": str(path),
                    "sha256": digest,
                }
            )
    connection.register("historical_timing_files", pa.Table.from_pylist(files))
    connection.execute(
        """
        CREATE TABLE historical_timings AS
        WITH extracted AS (
            SELECT f.label,f.benchmark,f.keep_ratio,
                   r.json AS details,
                   json_extract_string(r.json,'$.task') AS task,
                   json_extract_string(r.json,'$.doc_id')::INTEGER AS doc_id,
                   try_cast(json_extract_string(r.json,'$.mr_total_tokens_count') AS DOUBLE) AS tokens,
                   try_cast(json_extract_string(r.json,'$.pack_total_ms') AS DOUBLE) AS pack_ms,
                   try_cast(json_extract_string(r.json,'$.stage_ms') AS DOUBLE) AS stage_ms,
                   try_cast(json_extract_string(r.json,
                       CASE WHEN f.source='M3.3' THEN '$.siglip2_tile_upload_ms'
                            ELSE '$.m41_vision_h2d_ms' END) AS DOUBLE) AS pixel_upload_ms,
                   try_cast(json_extract_string(r.json,'$.generate_ttft_ms') AS DOUBLE) AS probe_ms,
                   try_cast(json_extract_string(r.json,'$.scorer_compile') AS DOUBLE) AS scorer_compile,
                   json_extract_string(r.json,'$.error') AS error,
                   json_extract_string(r.json,'$.timing_error') AS timing_error
            FROM read_json_objects($paths,format='auto',filename=true) r
            JOIN historical_timing_files f USING (filename)
        )
        SELECT t.*, CASE WHEN error IS NULL AND timing_error IS NULL
                        THEN recorded_ttft(pack_ms,stage_ms,pixel_upload_ms,probe_ms) END AS ttft_seconds
        FROM extracted t JOIN members USING (benchmark,task,doc_id);
    """,
        {"paths": [str(item["filename"]) for item in files]},
    )
    # DuckDB permits prepared parameters only in the final SQL statement.
    connection.execute("""
        CREATE VIEW historical_ttft AS
        SELECT label,benchmark,keep_ratio,count(ttft_seconds) AS ttft_rows,
               avg(ttft_seconds) AS mean_ttft_seconds,
               count(*) FILTER (WHERE error IS NULL AND timing_error IS NULL AND tokens>0) AS token_rows,
               avg(tokens) FILTER (WHERE error IS NULL AND timing_error IS NULL AND tokens>0) AS mean_visual_tokens
        FROM historical_timings GROUP BY ALL;
    """)
    if connection.sql(
        """SELECT 1 FROM historical_timings
        GROUP BY label,benchmark,keep_ratio,task,doc_id HAVING count(*)>1 LIMIT 1"""
    ).fetchone():
        raise ValueError("duplicate historical timing identity")
    if connection.sql(
        """SELECT 1 FROM baselines b LEFT JOIN historical_ttft t
        USING (label,benchmark,keep_ratio)
        WHERE t.ttft_rows IS NULL OR b.token_rows<>t.token_rows
           OR abs(b.mean_visual_tokens-t.mean_visual_tokens)>0.000001 LIMIT 1"""
    ).fetchone():
        raise ValueError(
            "historical timing population or token mean differs from pinned CSV"
        )


def validate_observations(connection: duckdb.DuckDBPyConnection) -> None:
    """Reject duplicate/MVBench-colliding identities and mismatched content.

    Args:
        connection (duckdb.DuckDBPyConnection): Database containing scores,
            timings, and members with the schemas installed above.

    Returns:
        None.

    Raises:
        ValueError: An identity repeats, differs, or lacks a native score.
    """
    for table in ("scores", "timings"):
        duplicate: tuple[object, ...] | None = connection.sql(f"""
            SELECT 1 FROM {table}
            GROUP BY design, stage, keep_ratio, benchmark, task, doc_id
            HAVING count(*)>1 LIMIT 1""").fetchone()
        if duplicate is not None:
            raise ValueError(f"duplicate document identity in {table}")
    mismatch: tuple[object, ...] | None = connection.sql("""
        SELECT 1 FROM scores s LEFT JOIN members m USING (benchmark, task, doc_id)
        WHERE m.doc_id IS NULL OR s.correct IS NULL
           OR s.doc_hash IS DISTINCT FROM m.doc_hash
           OR s.prompt_hash IS DISTINCT FROM m.prompt_hash
           OR s.target_hash IS DISTINCT FROM m.target_hash LIMIT 1""").fetchone()
    if mismatch is not None:
        raise ValueError("score membership, native metric, or content hash differs")
    extra: tuple[object, ...] | None = connection.sql(
        """
        SELECT 1 FROM timings ANTI JOIN scores
        USING (design, stage, keep_ratio, benchmark, slice_id, task, doc_id) LIMIT 1"""
    ).fetchone()
    if extra is not None:
        raise ValueError("timing identity has no matching authenticated result")


def install_first_token_flops(
    connection: duckdb.DuckDBPyConnection, membership: Path
) -> None:
    """Calculate per-question model arithmetic using saved counts and prompts.

    Reconstruct only source headers and tokenization, never pixels or weights.
    SQL checks the reconstructed dense geometry against recorded scorer and
    selection counts before invoking the shared first-token estimator.

    Args:
        connection (duckdb.DuckDBPyConnection): Database with authenticated
            results, historical timings, members and complete curves installed.
        membership (Path): Digest-checked manifest containing media geometry.

    Returns:
        None.

    Raises:
        ValueError: Prompts, geometry or recorded counts cannot be reconciled.
        OSError: A source header or pinned local tokenizer is unavailable.
    """
    from eval.m42_prompt_tokens import (
        count_m41_text_chunks,
        count_qwen35_nonvisual_tokens,
        sampled_multires_cube_timestamps,
    )
    from stove.paths import datasets_root
    from stove.video_geometry import cap_source_hw, nearest32_target
    from transformers import AutoTokenizer, PreTrainedTokenizerBase

    connection.execute("""
        CREATE TABLE flops_prompts AS
        SELECT f.benchmark,json_extract_string(r.json,'$.task') AS task,
               json_extract_string(j.value,'$.doc_id')::INTEGER AS doc_id,
               min(json_extract_string(j.value,'$.arguments[0]')) AS prompt,
               count(DISTINCT json_extract_string(j.value,'$.arguments[0]')) AS variants
        FROM raw_results r JOIN files f USING(filename),json_each(r.json,'$.logs') j
        WHERE f.design='base' AND f.stage=1 GROUP BY ALL;
    """)
    if connection.sql("""SELECT 1 FROM members m LEFT JOIN flops_prompts p
        USING(benchmark,task,doc_id)
        WHERE p.prompt IS NULL OR p.variants<>1 OR sha256(p.prompt)<>m.prompt_hash
        LIMIT 1""").fetchone():
        raise ValueError(
            "FLOPs require the exact authenticated prompt for every member"
        )

    # Tokenizer-only loading is CPU work. Immutable revisions also select the
    # exact chat template: https://huggingface.co/docs/transformers/chat_templating
    pins: dict[str, tuple[str, str]] = {
        "qwen": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
        "base": (
            "google/siglip2-base-patch16-naflex",
            "b53b807d3a2d5e2b3911292f2d69e5341cdc064c",
        ),
        "text": (
            "google/siglip2-so400m-patch16-naflex",
            "cc24074f717b612951c2dead130904ab9b65a81e",
        ),
        "m18": (
            "google/siglip-so400m-patch14-384",
            "9fdffc58afc957d1a03a25b10dba0329ab15c2a3",
        ),
    }
    tokenizers: dict[str, PreTrainedTokenizerBase] = {
        name: AutoTokenizer.from_pretrained(
            model, revision=revision, local_files_only=True
        )
        for name, (model, revision) in pins.items()
    }
    connection.register(
        "flops_tokenizer_pins",
        pa.Table.from_pylist(
            [
                {"name": name, "model": model, "revision": revision}
                for name, (model, revision) in pins.items()
            ]
        ),
    )
    rows: list[dict[str, str | int]] = []
    source_rows: list[tuple[object, ...]] = connection.execute(
        """
        SELECT p.benchmark,p.task,p.doc_id,p.prompt,
               json_extract_string(j.value,'$.media_path') AS media_path,
               json_extract_string(j.value,'$.height')::INTEGER AS height,
               json_extract_string(j.value,'$.width')::INTEGER AS width
        FROM read_json_objects($path) r,json_each(r.json,'$.rows') j
        JOIN flops_prompts p ON p.benchmark=json_extract_string(j.value,'$.benchmark')
            AND p.task=json_extract_string(j.value,'$.subtask')
            AND p.doc_id=json_extract_string(j.value,'$.doc_id')::INTEGER
        ORDER BY p.benchmark,p.task,p.doc_id
    """,
        {"path": str(membership)},
    ).fetchall()
    for benchmark, task, doc_id, prompt, media_path, height, width in source_rows:
        timestamps: tuple[float, ...] = sampled_multires_cube_timestamps(
            str(datasets_root() / str(media_path))
        )
        source_h: int = int(cast(int, height))
        source_w: int = int(cast(int, width))
        if benchmark == "hlvid":
            source_h, source_w = cap_source_hw(source_h, source_w, 1440, 2560)
        proc_h, proc_w = nearest32_target(source_h, source_w)
        prompt_text: str = str(prompt)
        m18_chunks: int = count_m41_text_chunks(tokenizers["m18"], prompt_text)
        if m18_chunks > 10:
            raise ValueError("M3.3 prompt exceeds its 630-content-token contract")
        rows.append(
            {
                "benchmark": str(benchmark),
                "task": str(task),
                "doc_id": int(cast(int, doc_id)),
                "frame_count": 2 * len(timestamps),
                "cube_count": len(timestamps),
                "dense_per_cube": (proc_h // 32) * (proc_w // 32),
                "tiles_per_frame": ((proc_h + 255) // 256) * ((proc_w + 255) // 256),
                "base_chunks": count_m41_text_chunks(tokenizers["base"], prompt_text),
                "text_chunks": count_m41_text_chunks(tokenizers["text"], prompt_text),
                "m18_chunks": m18_chunks,
                "nonvisual_tokens": count_qwen35_nonvisual_tokens(
                    tokenizers["qwen"], prompt_text, timestamps
                ),
            }
        )
    connection.register("flops_prompt_inputs", pa.Table.from_pylist(rows))
    connection.execute("""
        CREATE TABLE flops_inputs AS
        WITH recorded AS (
            SELECT label,benchmark,keep_ratio,task,doc_id,details,tokens
            FROM historical_timings WHERE error IS NULL AND timing_error IS NULL AND tokens>0
            UNION ALL
            SELECT 'M4.9 '||CASE design WHEN 'base' THEN 'Base' ELSE 'Text' END||' S'||stage,
                   benchmark,keep_ratio,task,doc_id,details,tokens
            FROM timings WHERE error IS NULL AND timing_error IS NULL AND tokens>0
        )
        SELECT r.*,p.* EXCLUDE(benchmark,task,doc_id),
               CASE WHEN starts_with(label,'M3.3') THEN 'm18'
                    WHEN starts_with(label,'M4.1 tiled') THEN 'naflex_128'
                    ELSE 'naflex' END AS route,
               try_cast(json_extract_string(details,'$.mr_fine_tokens_count') AS BIGINT) AS fine_tokens,
               try_cast(json_extract_string(details,'$.mr_coarse_tokens_count') AS BIGINT) AS coarse_tokens,
               try_cast(json_extract_string(details,'$.m41_score_image_count') AS BIGINT) AS scorer_images,
               try_cast(json_extract_string(details,'$.pruner_keep_ratio_groups') AS DOUBLE) AS fine_ratio
        FROM recorded r JOIN flops_prompt_inputs p USING(benchmark,task,doc_id)
        JOIN curves USING(label,benchmark,keep_ratio);
    """)
    validate_flops_inputs(connection)
    connection.create_function(
        "first_token_components",
        _first_token_components,
        [
            "VARCHAR",
            "BOOLEAN",
            "BIGINT",
            "BIGINT",
            "BIGINT",
            "BIGINT",
            "BIGINT",
            "BIGINT",
            "BIGINT",
        ],
        "DOUBLE[]",
    )
    connection.execute("""
        CREATE TABLE first_token_samples AS
        SELECT * EXCLUDE(details),first_token_components(
            route,starts_with(label,'M4.9 Text'),frame_count,tiles_per_frame,dense_per_cube,
            CASE WHEN route='m18' THEN m18_chunks
                 WHEN starts_with(label,'M4.9 Text') THEN text_chunks ELSE base_chunks END,
            fine_tokens,coarse_tokens,nonvisual_tokens) AS components
        FROM flops_inputs;
        CREATE VIEW first_token_cells AS
        SELECT label,benchmark,keep_ratio,count(*) AS flops_rows,
               avg(components[1])/1e12 AS pruner_tflops,
               avg(components[2])/1e12 AS vision_tflops_lower,
               avg(components[3])/1e12 AS vision_tflops_upper,
               avg(components[4])/1e12 AS merger_tflops,
               avg(components[5])/1e12 AS prefill_tflops,
               avg(components[1]+components[2]+components[4]+components[5])/1e12 AS mean_tflops_lower,
               avg(components[1]+components[3]+components[4]+components[5])/1e12 AS mean_tflops_upper
        FROM first_token_samples GROUP BY ALL;
        CREATE VIEW flops_curves AS
        SELECT q.*,f.* EXCLUDE(label,benchmark,keep_ratio)
        FROM curves q JOIN first_token_cells f USING(label,benchmark,keep_ratio)
        WHERE f.flops_rows=q.token_rows;
    """)


def validate_flops_inputs(connection: duckdb.DuckDBPyConnection) -> None:
    """Reject geometry/count mismatches before calculating arithmetic.

    Args:
        connection (duckdb.DuckDBPyConnection): Database with flops_inputs.

    Returns:
        None.

    Raises:
        ValueError: Recorded components or reconstructed geometry differ.
    """
    mismatch: tuple[object, ...] | None = connection.sql("""
        SELECT label,benchmark,task,doc_id FROM flops_inputs
        WHERE fine_tokens IS NULL OR coarse_tokens IS NULL OR fine_tokens<0 OR coarse_tokens<0
           OR tokens<>fine_tokens+coarse_tokens OR fine_tokens>cube_count*dense_per_cube
           OR coarse_tokens NOT IN (0,cube_count*tiles_per_frame)
           OR (route<>'m18' AND scorer_images IS DISTINCT FROM
               CASE route WHEN 'naflex' THEN frame_count ELSE frame_count*tiles_per_frame END)
           OR fine_ratio IS NULL OR NOT isfinite(fine_ratio) OR fine_ratio<=0
           -- The recorded mask mean is float32; compare ratios directly so
           -- inversion does not amplify rounding into a false geometry error.
           OR abs(fine_tokens/(cube_count*dense_per_cube)-fine_ratio)>1e-7
        LIMIT 1
    """).fetchone()
    if mismatch is not None:
        raise ValueError(f"FLOPs geometry or recorded counts differ: {mismatch}")


@lru_cache(maxsize=65536)
def _first_token_components(
    route: str,
    so400m_text: bool,
    frame_count: int,
    tiles_per_frame: int,
    dense_per_cube: int,
    text_chunks: int,
    fine_tokens: int,
    coarse_tokens: int,
    nonvisual_tokens: int,
) -> list[float]:
    """Expose the shared estimator's four components to DuckDB.

    Args:
        route (str): m18, naflex_128 or naflex deployed scorer route.
        so400m_text (bool): Use the larger NaFlex text tower for M4.9 Text.
        frame_count (int): Even number of scored frames.
        tiles_per_frame (int): Independent 256-pixel tile count.
        dense_per_cube (int): Full merged spatial grid size.
        text_chunks (int): Number of padded 64-token scorer chunks.
        fine_tokens (int): Retained post-clamp fine tokens.
        coarse_tokens (int): Retained coarse tokens across the clip.
        nonvisual_tokens (int): Exact Qwen prompt and timestamp tokens.

    Returns:
        list[float]: Pruner, lower/upper vision, merger and prefill FLOPs.
    """
    from eval.m41_flops import estimate_m41_scorer_flops
    from eval.m42_ttft_flops import (
        estimate_m18_v13_scorer_flops,
        estimate_m41_prompt_flops,
        estimate_multires_first_token_flops,
        M42FirstTokenFlops,
    )

    visual: float
    text: float
    if route == "m18":
        visual, text = estimate_m18_v13_scorer_flops(
            frame_count=frame_count,
            tiles_per_frame=tiles_per_frame,
            text_chunks=text_chunks,
        )
    else:
        visual = estimate_m41_scorer_flops(
            route,
            sequence_count=(
                frame_count if route == "naflex" else frame_count * tiles_per_frame
            ),
            patches_per_sequence=dense_per_cube if route == "naflex" else 64,
        ).total
        text = estimate_m41_prompt_flops(
            text_chunks, text_tower="so400m" if so400m_text else "base"
        )
    estimate: M42FirstTokenFlops = estimate_multires_first_token_flops(
        scorer_visual_flops=visual,
        scorer_text_flops=text,
        fine_visual_tokens=fine_tokens,
        coarse_tokens_per_cube=coarse_tokens // (frame_count // 2),
        cube_count=frame_count // 2,
        dense_fine_tokens_per_cube=dense_per_cube,
        nonvisual_tokens=nonvisual_tokens,
    )
    return [
        estimate.lower_component("pruner"),
        estimate.lower_component("vision"),
        estimate.upper_component("vision"),
        estimate.lower_component("merger"),
        estimate.lower_component("prefill"),
    ]
