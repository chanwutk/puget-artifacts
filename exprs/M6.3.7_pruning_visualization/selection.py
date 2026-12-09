#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Select comparable V2/V2s benchmark examples without inventing confidence.

The benchmark saved greedy answers and token counts, but neither gold-answer
probabilities nor keep masks. DuckDB joins the original sample/timing evidence
and chooses the same correct/incorrect examples at both fine-token budgets.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import logging
import re
import shlex
import sys
from _hashlib import HASH
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb

# Direct execution must resolve the shared repository helpers.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
# Controller-local input manifests may live in the experiment's ignored scratch.
SCRATCH_ROOT: Path = Path(__file__).resolve().parent / "_scratch"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "exprs/M6.3.2_relevance_roster"))

from m632.schema import TEMPORAL_ONLY_CATEGORIES  # noqa: E402
from stove.datasets.llava_video_178k import question_stem  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.paths import datasets_root, results_dir  # noqa: E402
from stove.slurm import atomic_write_text  # noqa: E402

# These are the full-data comparisons, rather than historical hard-dev runs.
CAMPAIGNS: dict[str, str] = {
    "V2": "full_v2_allocation_2042054/epoch_003_independent",
    "V2s": "full_v2s_comparison_20261020/v2s_best_after_e4",
}
# Interpret k=2/4 as the benchmark's 20%/40% fine-token budgets.
KEEP_RATIOS: tuple[float, ...] = (0.2, 0.4)
# Native task names determine both sample shards and their scoring schema.
TASKS: dict[str, str] = {
    "videomme": "videomme",
    "longvideobench": "longvideobench_val_v",
    "mvbench": "mvbench",
    "hlvid": "hlvid",
}
# JSON evidence is heterogeneous and is retained intact across the artifact boundary.
JSONRecord = dict[str, Any]


def _load_temporal_labels(
    con: duckdb.DuckDBPyConnection, directory: Path
) -> list[dict[str, str]]:
    """Authenticate existing Qwen labels and load the strict temporal pool.

    Args:
        con (duckdb.DuckDBPyConnection): Selection's evidence connection.
        directory (Path): M4.3 v9 question-only label shard directory.

    Returns:
        list[dict[str, str]]: Exact label and manifest byte identities.

    Raises:
        RuntimeError: Labels are missing, changed, or have duplicate identities.
    """
    paths: list[Path] = sorted(directory.glob("shard_*.parquet"))
    if not paths:
        raise RuntimeError(f"temporal label shards are missing: {directory}")
    sources: list[dict[str, str]] = []
    for path in paths:
        manifest_path: Path = path.with_suffix(".manifest.json")
        manifest: JSONRecord = json.loads(manifest_path.read_text())
        value: HASH = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                value.update(chunk)
        if (
            manifest["prompt_version"] != "m43-qwen-temporal-operation-v9"
            or manifest["thinking_mode"] != "off"
            or manifest["output"]["filename"] != path.name
            or manifest["output"]["sha256"] != value.hexdigest()
        ):
            raise RuntimeError(f"temporal classifier identity differs: {path}")
        sources.append(
            {
                "path": str(path),
                "sha256": value.hexdigest(),
                "manifest_path": str(manifest_path),
                "manifest_sha256": hashlib.sha256(
                    manifest_path.read_bytes()
                ).hexdigest(),
            }
        )
    con.create_function("question_stem", question_stem, ["VARCHAR"], "VARCHAR")
    con.execute(
        """
        CREATE TABLE temporal_labels AS
        WITH questions AS (
            SELECT DISTINCT question_stem(raw_sample->'doc'->>'question') AS question
            FROM evidence WHERE dataset <> 'hlvid'
        )
        SELECT q.filename AS source_path, q.question_hash, q.question,
            primary_category AS category, subtype, to_json(q) AS raw_label
        FROM read_parquet(?, filename=true) AS q
        JOIN questions AS s ON q.question_hash = sha256(s.question)
            AND q.question = s.question
        WHERE valid AND evidence_valid AND NOT truncated
            AND primary_category IN (SELECT unnest(?))
            AND q.question_hash = sha256(q.question)
        """,
        [[str(path) for path in paths], sorted(TEMPORAL_ONLY_CATEGORIES)],
    )
    if con.execute(
        "SELECT question_hash FROM temporal_labels GROUP BY ALL HAVING COUNT(*) > 1 LIMIT 1"
    ).fetchone():
        raise RuntimeError("duplicate temporal question label identity")
    return sources


def resolve_video(dataset: str, task: str, doc: JSONRecord) -> Path:
    """Resolve native benchmark media from configured dataset mounts.

    Args:
        dataset (str): One of the four benchmark dataset names.
        task (str): Exact native task, including the MVBench subtask.
        doc (JSONRecord): Original benchmark document.

    Returns:
        Path: Existing file or native MVBench frame directory.

    Raises:
        ValueError: The dataset or MVBench subtask is unknown.
        FileNotFoundError: The exact native benchmark media is missing.
    """
    root: Path = datasets_root()
    path: Path
    if dataset == "videomme":
        path = root / "videomme" / "data" / f"{doc['videoID']}.mp4"
    elif dataset == "longvideobench":
        path = root / "longvideobench" / "videos" / doc["video_path"]
    elif dataset == "hlvid":
        path = root / "stove" / "hlvid" / "videos" / doc["video_path"]
    elif dataset == "mvbench":
        # Reuse the native task's folder map without importing the evaluator or
        # its model registrations merely to resolve a filename.
        source: Path = REPO_ROOT / "third_party/dycoke/lmms_eval/tasks/mvbench/utils.py"
        tree: ast.Module = ast.parse(source.read_text())
        folders: dict[str, str] = next(
            ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "DATA_LIST"
                for target in node.targets
            )
        )
        subtask: str = task.removeprefix("mvbench_")
        if subtask not in folders:
            raise ValueError(f"unknown MVBench subtask: {task}")
        path = root / "mvbench" / "video" / folders[subtask] / doc["video"]
        if not path.exists():
            path = (
                root
                / "mvbench"
                / "video"
                / "data0613"
                / folders[subtask]
                / doc["video"]
            )
    else:
        raise ValueError(f"unknown dataset: {dataset}")
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _load_rows(
    con: duckdb.DuckDBPyConnection,
    model: str,
    dataset: str,
    keep_ratio: float,
    directory: Path,
) -> None:
    """Load original sample and timing records through their native SQL schema.

    Args:
        con (duckdb.DuckDBPyConnection): Connection owning the evidence table.
        model (str): Human-readable checkpoint family.
        dataset (str): Native scoring-schema selector.
        keep_ratio (float): Fine-token budget.
        directory (Path): Dataset/budget artifact directory.

    Returns:
        None.

    Raises:
        RuntimeError: Samples exist without their matching timing evidence.
    """
    samples: list[str] = [
        str(path)
        for path in sorted((directory / TASKS[dataset]).glob("*/*_slice_*json"))
    ]
    timings: list[str] = [
        str(path) for path in sorted((directory / "timings").glob("slice_*jsonl"))
    ]
    if not samples:
        return
    if not timings:
        raise RuntimeError(f"sample shards have no timing evidence: {directory}")
    metric: str = {
        "videomme": "videomme_percetion_score",
        "longvideobench": "lvb_acc",
        "mvbench": "mvbench_accuracy",
        "hlvid": "hlvid_accuracy",
    }[dataset]
    pred: str = {
        "videomme": "pred_answer",
        "longvideobench": "parsed_pred",
        "mvbench": "pred_answer",
        "hlvid": "pred",
    }[dataset]
    gold: str = {
        "videomme": "answer",
        "longvideobench": "answer",
        "mvbench": "gt_answer",
        "hlvid": "gt",
    }[dataset]
    con.execute(
        f"""
        INSERT INTO evidence
        WITH samples AS (
            SELECT filename AS sample_path, model_args, row AS raw_sample,
                (row->>'doc_id')::INTEGER AS doc_id,
                row->'arguments'->>3 AS task,
                row->'{metric}'->>'{pred}' AS answer,
                row->'{metric}'->>'{gold}' AS gold
            FROM read_json_auto(?, columns={{logs: 'JSON[]', model_args: 'VARCHAR'}},
                filename=true, maximum_object_size=134217728), UNNEST(logs) AS u(row)
        ), timings AS (
            SELECT filename AS timing_path, to_json(t) AS raw_timing,
                t.doc_id, t.task, t.mr_fine_tokens_count AS fine_tokens
            FROM read_json_auto(?, filename=true, union_by_name=true) AS t
        )
        SELECT ?, ?, ?, s.task, s.doc_id, s.answer, s.gold,
            s.answer = s.gold AS correct, s.model_args,
            s.sample_path, s.raw_sample, t.timing_path, t.raw_timing, t.fine_tokens
        FROM samples AS s JOIN timings AS t USING(task, doc_id)
        """,
        [samples, timings, model, dataset, keep_ratio],
    )


def _missing_args(
    campaign: Path, dataset: str, keep_ratio: float
) -> tuple[str | None, JSONRecord | None]:
    """Recover submitted model arguments while keeping missing answers absent.

    Args:
        campaign (Path): V2s campaign root with original submitted scripts.
        dataset (str): Missing benchmark dataset.
        keep_ratio (float): Requested fine-token budget.

    Returns:
        tuple[str | None, JSONRecord | None]: Contract-authenticated arguments
        and their original contract, or two None values if unavailable.

    Raises:
        RuntimeError: A submitted script differs from its saved argument digest.
    """
    script: Path = campaign / "control" / f"{dataset}_k{keep_ratio:g}.gen.slurm"
    contract_path: Path = (
        campaign
        / f"k_{str(keep_ratio).replace('.', 'p')}"
        / dataset
        / "run_contract.json"
    )
    if not script.is_file() or not contract_path.is_file():
        return None, None
    contract: JSONRecord = json.loads(contract_path.read_text())
    for line in script.read_text().splitlines():
        if line.startswith("python exprs/M6.3.6_benchmark/run_full_slice.py "):
            argv: list[str] = shlex.split(line)
            arguments: str = argv[argv.index("--model-args") + 1]
            if (
                hashlib.sha256(arguments.encode()).hexdigest()
                != contract["model_args_sha256"]
            ):
                raise RuntimeError(f"submitted model arguments differ: {script}")
            return arguments, contract
    raise RuntimeError(f"missing original full-benchmark command: {script}")


def _model_evidence(
    row: JSONRecord,
    prefix: str,
    fallback_args: str | None = None,
    contract: JSONRecord | None = None,
) -> JSONRecord:
    """Retain answer, checkpoint identity and exact source records for one model.

    Args:
        row (JSONRecord): Selected joined DuckDB row.
        prefix (str): V2 or V2s field prefix.
        fallback_args (str | None): Submitted arguments when an answer is absent.
        contract (JSONRecord | None): Original missing-answer launch contract.

    Returns:
        JSONRecord: Explicitly labelled available or unavailable model evidence.
    """
    arguments: str | None = row[f"{prefix}_model_args"] or fallback_args
    settings: dict[str, str] = (
        dict(part.split("=", 1) for part in arguments.split(",")) if arguments else {}
    )
    sample: JSONRecord | None = (
        json.loads(row[f"{prefix}_raw_sample"]) if row[f"{prefix}_raw_sample"] else None
    )
    timing: JSONRecord | None = (
        json.loads(row[f"{prefix}_raw_timing"]) if row[f"{prefix}_raw_timing"] else None
    )
    return {
        "available": sample is not None,
        "unavailable_reason": (
            None
            if sample
            else "V2s benchmark response has not been published for this sample."
        ),
        "answer": row[f"{prefix}_answer"],
        "response": row[f"{prefix}_answer"],
        "gold": row["gold"],
        "correct": row[f"{prefix}_correct"],
        "gold_probability": None,
        "confidence_note": "Gold-answer probability was not saved by this benchmark.",
        "model_args": arguments,
        "model_identity": {
            "model_name": "qwen35_multires_m63",
            "checkpoint": settings.get("m63_checkpoint"),
            "checkpoint_sha256": settings.get("m63_checkpoint_sha256"),
            "architecture": settings.get("m63_architecture"),
        },
        "sample_path": row[f"{prefix}_sample_path"],
        "timing_path": row[f"{prefix}_timing_path"],
        "raw_sample": sample,
        "raw_timing": timing,
        "run_contract": contract,
        "keep_mask_available": bool(timing and timing.get("group_alive_packed_hex")),
        "frame_clock": timing.get("frame_timestamps") if timing else None,
        "grid_shape": timing.get("group_alive_shape") if timing else None,
    }


def build_selection(
    output: Path,
    *,
    artifact_root: Path | None = None,
    temporal_labels: Path | None = None,
) -> JSONRecord:
    """Write sixteen comparable benchmark cases with intact raw evidence.

    Args:
        output (Path): Absolute artifact path or experiment-local scratch manifest.
        artifact_root (Path | None): M6.3.6 results root; defaults to configured artifacts.
        temporal_labels (Path | None): Existing M4.3 v9 labels; defaults to configured artifacts.

    Returns:
        JSONRecord: Selected manifest, also atomically written to output.

    Raises:
        ValueError: Output is not absolute or targets tracked source directories.
        RuntimeError: Evidence has duplicate identities or lacks a requested category.
        FileNotFoundError: Selected media is absent.
    """
    if not output.is_absolute() or (
        output.resolve().is_relative_to(REPO_ROOT.resolve())
        and not output.resolve().is_relative_to(SCRATCH_ROOT.resolve())
    ):
        raise ValueError(
            "selection manifests need an absolute artifact or experiment scratch path"
        )
    root: Path = (
        artifact_root if artifact_root is not None else results_dir("M6.3.6_benchmark")
    )
    con: duckdb.DuckDBPyConnection = duckdb.connect()
    con.execute(
        "CREATE TABLE evidence(model VARCHAR, dataset VARCHAR, keep_ratio DOUBLE, task VARCHAR, doc_id INTEGER, answer VARCHAR, gold VARCHAR, correct BOOLEAN, model_args VARCHAR, sample_path VARCHAR, raw_sample JSON, timing_path VARCHAR, raw_timing JSON, fine_tokens DOUBLE)"
    )
    for model, campaign in CAMPAIGNS.items():
        for dataset in TASKS:
            for keep_ratio in KEEP_RATIOS:
                _load_rows(
                    con,
                    model,
                    dataset,
                    keep_ratio,
                    root
                    / campaign
                    / f"k_{str(keep_ratio).replace('.', 'p')}"
                    / dataset,
                )
    duplicate: tuple[Any, ...] | None = con.execute(
        "SELECT model, dataset, keep_ratio, task, doc_id FROM evidence GROUP BY ALL HAVING COUNT(*) > 1 LIMIT 1"
    ).fetchone()
    if duplicate:
        raise RuntimeError(f"duplicate benchmark sample/timing identity: {duplicate}")
    label_sources: list[dict[str, str]] = _load_temporal_labels(
        con,
        (
            temporal_labels
            if temporal_labels is not None
            else results_dir("M4.3_temporal_pruning")
            / "qwen35_9b_v1/full_v9_labels_thinking_off"
        ),
    )
    records: list[JSONRecord] = con.execute("""
        WITH paired AS (
            SELECT v.dataset, v.keep_ratio, v.task, v.doc_id, v.gold, v.fine_tokens,
                v.answer AS V2_answer, v.correct AS V2_correct,
                v.model_args AS V2_model_args, v.sample_path AS V2_sample_path,
                v.raw_sample AS V2_raw_sample, v.timing_path AS V2_timing_path,
                v.raw_timing AS V2_raw_timing,
                s.answer AS V2s_answer, s.correct AS V2s_correct,
                s.model_args AS V2s_model_args, s.sample_path AS V2s_sample_path,
                s.raw_sample AS V2s_raw_sample, s.timing_path AS V2s_timing_path,
                s.raw_timing AS V2s_raw_timing,
                l.category AS temporal_category, l.subtype AS temporal_subtype,
                l.question_hash AS temporal_question_hash,
                l.source_path AS temporal_source_path,
                l.raw_label AS temporal_raw_label
            FROM evidence AS v LEFT JOIN evidence AS s
                ON s.model = 'V2s' AND v.dataset = s.dataset
                AND v.keep_ratio = s.keep_ratio AND v.task = s.task
                AND v.doc_id = s.doc_id AND v.gold = s.gold
                AND (v.raw_sample->>'prompt_hash') = (s.raw_sample->>'prompt_hash')
            LEFT JOIN temporal_labels AS l
                ON v.dataset <> 'hlvid'
                AND l.question_hash = sha256(question_stem(v.raw_sample->'doc'->>'question'))
                AND l.question = question_stem(v.raw_sample->'doc'->>'question')
            WHERE v.model = 'V2' AND v.correct IS NOT NULL
                AND v.task <> 'mvbench_episodic_reasoning'
                AND (v.dataset = 'hlvid' OR l.question_hash IS NOT NULL)
        ), bases AS (
            SELECT dataset, task, doc_id, V2_correct,
                COUNT(V2s_answer) AS paired_count, AVG(fine_tokens) AS mean_tokens
            FROM paired GROUP BY ALL
            HAVING COUNT(DISTINCT keep_ratio) = 2
        ), chosen AS (
            SELECT * FROM bases
            QUALIFY ROW_NUMBER() OVER(PARTITION BY dataset, V2_correct
                ORDER BY paired_count DESC, mean_tokens, task, doc_id) = 1
        )
        SELECT p.* FROM paired AS p JOIN chosen AS c
            USING(dataset, task, doc_id, V2_correct)
        ORDER BY dataset, keep_ratio, V2_correct DESC
        """).to_arrow_table().to_pylist()
    con.close()
    if len(records) != len(TASKS) * len(KEEP_RATIOS) * 2:
        raise RuntimeError(
            f"missing paired-budget correct/incorrect categories: selected {len(records)} of 16"
        )
    samples: list[JSONRecord] = []
    for row in records:
        dataset: str = row["dataset"]
        keep_ratio: float = row["keep_ratio"]
        raw_sample: JSONRecord = json.loads(row["V2_raw_sample"])
        doc: JSONRecord = raw_sample["doc"]
        video: Path = resolve_video(dataset, row["task"], doc)
        fallback_args: str | None = None
        contract: JSONRecord | None = None
        if row["V2s_raw_sample"] is None:
            fallback_args, contract = _missing_args(
                root / CAMPAIGNS["V2s"], dataset, keep_ratio
            )
        options: list[str] = [
            str(value) for value in doc.get("options", doc.get("candidates", []))
        ]
        if not options and dataset == "longvideobench":
            options = [
                str(doc[f"option{index}"])
                for index in range(8)
                if f"option{index}" in doc and doc[f"option{index}"]
            ]
        if not options and dataset == "hlvid":
            options = re.findall(r"^[A-Z]\. .+$", str(doc["question"]), re.MULTILINE)
        category: str = (
            "correct (confidence unavailable)" if row["V2_correct"] else "incorrect"
        )
        samples.append(
            {
                "id": f"{dataset}_k{round(keep_ratio * 10)}_{'correct' if row['V2_correct'] else 'incorrect'}",
                "dataset": dataset,
                "task": row["task"],
                "doc_id": row["doc_id"],
                "keep_ratio": keep_ratio,
                "k": round(keep_ratio * 10),
                "category": category,
                "primary_model": "V2",
                "question": doc["question"],
                "prompt": raw_sample["arguments"][0],
                "options": options,
                "gold": row["gold"],
                "video_path": str(video),
                "video_doc": doc,
                "temporal": {
                    "restricted": dataset != "hlvid",
                    "category": row["temporal_category"],
                    "subtype": row["temporal_subtype"],
                    "question_hash": row["temporal_question_hash"],
                    "source_path": row["temporal_source_path"],
                    "raw_label": (
                        json.loads(row["temporal_raw_label"])
                        if row["temporal_raw_label"]
                        else None
                    ),
                },
                "models": {
                    "V2": _model_evidence(row, "V2"),
                    "V2s": _model_evidence(row, "V2s", fallback_args, contract),
                },
            }
        )
    manifest: JSONRecord = {
        "schema_version": "m637-pruning-selection-v2",
        "benchmark_root": str(root),
        "campaigns": CAMPAIGNS,
        "keep_ratios": KEEP_RATIOS,
        "requested_case_count": 24,
        "case_count": len(samples),
        "selection_policy": "Restrict VideoMME, LongVideoBench and MVBench to valid Qwen v9 question-only labels in M6.3's strict temporal-only categories; HLVid is exempt. V2 correctness agrees at both budgets; reuse each base example at k=2 and k=4. Prefer paired V2s responses and fewer fine tokens, then task/doc_id. Confidence is unavailable, so low-confidence cases are discarded.",
        "temporal_pool": {
            "classifier": "m43-qwen-temporal-operation-v9",
            "categories": sorted(TEMPORAL_ONLY_CATEGORIES),
            "exempt_datasets": ["hlvid"],
            "label_sources": label_sources,
        },
        "notes": [
            "VideoMME, LongVideoBench and MVBench examples come only from the existing strict temporal pool: timestamp, relative segment, or event relationship. HLVid is exempt because it has no temporal questions.",
            "Temporal labels are the existing valid Qwen3.5-9B question-only classifications. Their classifier confidence is not Qwen's gold-answer probability.",
        ],
        "skipped": [
            {
                "category": "correct with low confidence",
                "reason": "The full benchmarks saved no gold-answer probabilities, so this category is skipped.",
            }
        ],
        "mask_note": "Benchmarks saved no patch keep masks. Pruning overlays must replay the authenticated pruner and be labelled as CPU replay.",
        "samples": samples,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(output, json.dumps(manifest))
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    """Write the requested benchmark selection without loading any model.

    Args:
        argv (Sequence[str] | None): Explicit CLI tokens or the process arguments.

    Returns:
        int: Zero after writing validated selection evidence.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--temporal-labels", type=Path)
    args: argparse.Namespace = parser.parse_args(argv)
    manifest: JSONRecord = build_selection(
        args.output,
        artifact_root=args.artifact_root,
        temporal_labels=args.temporal_labels,
    )
    log: logging.Logger = setup_logger(
        "m637_selection", args.output.with_suffix(".log")
    )
    log.info(
        "Selected %s cases with original benchmark evidence", manifest["case_count"]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
