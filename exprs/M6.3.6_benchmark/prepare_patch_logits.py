# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Prepare balanced, authenticated one-GPU exports of full-benchmark patch logits."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import logging
import math
import os
import shlex
import sys
from pathlib import Path
from typing import Any, NamedTuple

import duckdb
import pyarrow as pa
import yaml

# Reuse native result authentication, exact media resolution, and submission.
ROOT: Path = Path(__file__).resolve().parent
REPO: Path = ROOT.parents[1]
for directory in (
    REPO,
    ROOT,
    REPO / "exprs/M4.9.6_benchmark",
    REPO / "exprs/M6.3.7_pruning_visualization",
):
    sys.path.insert(0, str(directory))
from m496.report import Inventory  # noqa: E402
from refresh_comparison_data import spatial_full_inventory  # noqa: E402
from selection import resolve_video  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.paths import logs_dir  # noqa: E402
from stove.slurm import (  # noqa: E402
    atomic_write_text,
    render_run_step,
    render_sbatch_header,
    SourceSnapshot,
    submit_independent_with_provenance,
    verify_source_snapshot,
)

# Native populations include all twenty MVBench leaves, including NTU.
COUNTS: dict[str, int] = {
    "videomme": 2700,
    "longvideobench": 1337,
    "mvbench": 4000,
    "hlvid": 268,
}
# These are the two already benchmarked exact models, not inferred new winners.
MODELS: dict[str, str] = {
    "M4.9 Text S1 best AP · V3s E0": "m49_s1",
    "M6.3 V3s no-temp E10": "v3s_e10",
}
# These are every field consumed by the exporter's native decode path.
DECODE_FIELDS: tuple[str, ...] = (
    "resolution",
    "geometry_mode",
    "source_cap",
    "max_frames_num",
    "fps",
    "frame_floor",
    "frame_divisor",
    "decode_resize_mode",
)


class TimingCost(NamedTuple):
    """Separate authenticated native decode and per-question pruner costs.

    Attributes:
        decode_minutes (float): One native media decode duration.
        score_minutes (float): One question's native ``prune_total_ms`` duration.
    """

    decode_minutes: float
    score_minutes: float


def normalize_arguments(arguments: str) -> str:
    """Remove only mask-selection settings, leaving model and geometry unchanged.

    Args:
        arguments (str): Original benchmark model arguments.
    Returns:
        str: Arguments retaining every checkpoint, geometry and batching pin.
    """
    values: dict[str, str] = dict(part.split("=", 1) for part in arguments.split(","))
    values.update(gate_mode="topk", keep_ratio="1.0", gate_threshold="0")
    return ",".join(f"{key}={value}" for key, value in values.items())


def balanced_batches(
    samples: list[dict[str, Any]], cost_scale: float = 1.0
) -> list[list[dict[str, Any]]]:
    """Balance longest samples first around 48 minutes, including model loading.

    Args:
        samples (list[dict[str, Any]]): Heterogeneous JSON sample records.
        cost_scale (float): Measured smoke adjustment to old decode/pruner costs.
    Returns:
        list[list[dict[str, Any]]]: Disjoint exhaustive cost-balanced jobs.
    Raises:
        ValueError: A sample alone exceeds the one-hour job's safety budget.
    """
    total: float = sum(sample["forecast_minutes"] * cost_scale for sample in samples)
    count: int = max(1, round(total / 46.5))
    while True:
        batches: list[list[dict[str, Any]]] = [[] for _ in range(count)]
        heap: list[tuple[float, int]] = [(1.5, index) for index in range(count)]
        for sample in sorted(
            samples, key=lambda row: row["forecast_minutes"], reverse=True
        ):
            cost: float = sample["forecast_minutes"] * cost_scale
            if cost + 1.5 > 55:
                raise ValueError(
                    "one sample exceeds the 55-minute forecast safety budget"
                )
            load, index = heapq.heappop(heap)
            batches[index].append(sample)
            heapq.heappush(heap, (load + cost, index))
        if max(load for load, _ in heap) <= 55:
            return [batch for batch in batches if batch]
        count += 1


def native_timing_costs(
    samples: list[dict[str, Any]],
) -> dict[tuple[str, str, int], TimingCost]:
    """Read the roster's pinned native timing components once per unique file.

    Args:
        samples (list[dict[str, Any]]): Original records retaining timing pins.

    Returns:
        dict[tuple[str, str, int], TimingCost]: Costs by file, task, and document.

    Raises:
        ValueError: A timing digest, record, or original forecast differs.
    """
    digests: dict[str, str] = {}
    for sample in samples:
        filename: str = sample["timing_file"]
        digest: str = sample["timing_sha256"]
        if filename in digests and digests[filename] != digest:
            raise ValueError(f"conflicting timing digests: {filename}")
        digests[filename] = digest
    for filename, digest in digests.items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"native timing digest differs: {filename}")
    costs: dict[tuple[str, str, int], TimingCost] = {}
    if not digests:
        return costs
    with duckdb.connect() as database:
        rows: list[tuple[str, str, int, float, float]] = database.execute(
            """
            SELECT filename, json_extract_string(json,'$.task'),
                json_extract_string(json,'$.doc_id')::BIGINT,
                json_extract_string(json,'$.decode_ms')::DOUBLE / 60000,
                json_extract_string(json,'$.prune_total_ms')::DOUBLE / 60000
            FROM read_json_objects($timings,filename=true)
            """,
            {"timings": sorted(digests)},
        ).fetchall()
    for filename, task, doc_id, decode, score in rows:
        key: tuple[str, str, int] = filename, task, doc_id
        if (
            key in costs
            or decode is None
            or score is None
            or not math.isfinite(decode)
            or not math.isfinite(score)
            or decode < 0
            or score < 0
            or decode + score <= 0
        ):
            raise ValueError(f"invalid or duplicate native timing: {key}")
        costs[key] = TimingCost(decode, score)
    for sample in samples:
        key = sample["timing_file"], sample["task"], sample["doc_id"]
        cost: TimingCost | None = costs.get(key)
        if cost is None or not math.isclose(
            cost.decode_minutes + cost.score_minutes,
            sample["forecast_minutes"],
            rel_tol=1e-9,
            abs_tol=1e-10,
        ):
            raise ValueError(f"native timing differs from original forecast: {key}")
    return costs


def video_groups(samples: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Keep same-video questions with identical decode geometry contiguous.

    Args:
        samples (list[dict[str, Any]]): Exact benchmark records, never modified.

    Returns:
        list[list[dict[str, Any]]]: Stable model/dataset/video/geometry groups,
        with original questions sorted by task and document ID within each group.
    """
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for sample in sorted(samples, key=lambda row: (row["task"], row["doc_id"])):
        fields: dict[str, str] = dict(
            part.split("=", 1) for part in sample["original_model_args"].split(",")
        )
        key: tuple[str, ...] = (
            sample["model"],
            sample["dataset"],
            sample["video_path"],
            *(fields.get(field, "") for field in DECODE_FIELDS),
            str(sample["expected_frames"]),
            str(sample["expected_coarse_tokens"]),
            str(sample["expected_cube_elements"]),
        )
        grouped.setdefault(key, []).append(sample)
    return [grouped[key] for key in sorted(grouped)]


def grouped_forecast_minutes(
    samples: list[dict[str, Any]],
    costs: dict[tuple[str, str, int], TimingCost],
    cost_scale: float = 1.0,
) -> float:
    """Charge one measured decode per video and native scoring per question.

    Args:
        samples (list[dict[str, Any]]): Exact benchmark records in one job.
        costs (dict[tuple[str, str, int], TimingCost]): Authenticated timings.
        cost_scale (float): Existing measured smoke adjustment, default 1.0.

    Returns:
        float: Forecast minutes including the existing 1.5-minute model load.

    Raises:
        ValueError: The measured cost adjustment is not finite and positive.
    """
    if not math.isfinite(cost_scale) or cost_scale <= 0:
        raise ValueError("cost scale must be finite and positive")
    total: float = 0.0
    for group in video_groups(samples):
        observed: list[TimingCost] = [
            costs[sample["timing_file"], sample["task"], sample["doc_id"]]
            for sample in group
        ]
        # Decode jitter must not become an unmeasured speedup assumption: retain
        # the slowest observed decode, and every measured per-question score.
        total += max(cost.decode_minutes for cost in observed) + sum(
            cost.score_minutes for cost in observed
        )
    return 1.5 + total * cost_scale


def video_grouped_batches(
    samples: list[dict[str, Any]],
    costs: dict[tuple[str, str, int], TimingCost],
    cost_scale: float = 1.0,
) -> list[list[dict[str, Any]]]:
    """Balance indivisible video groups using the existing longest-first heap.

    Args:
        samples (list[dict[str, Any]]): Exact original questions and provenance.
        costs (dict[tuple[str, str, int], TimingCost]): Authenticated timings.
        cost_scale (float): Existing measured smoke adjustment, default 1.0.

    Returns:
        list[list[dict[str, Any]]]: Exhaustive jobs with contiguous video groups.

    Raises:
        ValueError: A video group alone exceeds the 55-minute safety budget.
    """
    groups: list[dict[str, Any]] = [
        {
            "samples": group,
            "forecast_minutes": grouped_forecast_minutes(group, costs) - 1.5,
        }
        for group in video_groups(samples)
    ]
    if any(group["forecast_minutes"] * cost_scale + 1.5 > 55 for group in groups):
        raise ValueError("one video group exceeds the 55-minute forecast safety budget")
    return [
        [sample for group in batch for sample in group["samples"]]
        for batch in balanced_batches(groups, cost_scale)
    ]


def clone_method_samples(
    samples: list[dict[str, Any]], methods: dict[str, dict[str, str]]
) -> list[dict[str, Any]]:
    """Clone the canonical M4.9 roster for externally supplied pruners.

    Args:
        samples (list[dict[str, Any]]): Authenticated two-model benchmark roster.
        methods (dict[str, dict[str, str]]): Full model arguments by model and
            ``other``/``hlvid`` benchmark group.
    Returns:
        list[dict[str, Any]]: One unchanged benchmark population per method,
        except for its model key and model arguments.
    Raises:
        AssertionError: The canonical population or method map is malformed.
    """
    canonical: list[dict[str, Any]] = [
        sample for sample in samples if sample["model"] == "m49_s1"
    ]
    assert len(canonical) == sum(COUNTS.values())
    expanded: list[dict[str, Any]] = []
    for model, arguments in methods.items():
        assert (
            isinstance(model, str)
            and model
            and all(character.isalnum() or character in "_-" for character in model)
        )
        assert isinstance(arguments, dict)
        assert set(arguments) == {"other", "hlvid"}
        assert all(isinstance(value, str) and value for value in arguments.values())
        for sample in canonical:
            clone: dict[str, Any] = sample.copy()
            clone["model"] = model
            clone["original_model_args"] = arguments[
                "hlvid" if sample["dataset"] == "hlvid" else "other"
            ]
            expanded.append(clone)
    return expanded


def load_samples(
    config_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Authenticate original full benchmark rows, prompts and matching timings.

    Args:
        config_path (Path): Existing threshold report's pinned campaign inputs.
    Returns:
        tuple[list[dict[str, Any]], list[dict[str, Any]]]: Samples and input ledger.
    Raises:
        AssertionError: Native bytes, models, populations or cross-model rows differ.
    """
    config: dict[str, Any] = yaml.safe_load(config_path.read_text())
    campaigns: list[dict[str, Any]] = [
        campaign
        for campaign in config["campaigns"]
        if campaign["model"] in MODELS and campaign["point"] == "max_f1"
    ]
    assert len(campaigns) == 2 and {campaign["epoch"] for campaign in campaigns} == {
        0,
        10,
    }
    samples: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []
    with duckdb.connect() as database:
        for campaign in campaigns:
            inventory: Inventory = spatial_full_inventory(
                Path(campaign["root"]),
                campaign,
                design=MODELS[campaign["model"]],
                epoch=campaign["epoch"],
                contract_pattern="*/run_contract.json",
                expected_contract_count=4,
            )
            database.register("files", inventory.files)
            files: list[dict[str, Any]] = inventory.files.to_pylist()
            ledger.extend(files)
            results: list[str] = [
                row["filename"] for row in files if row["kind"] == "result"
            ]
            timings: list[str] = [
                row["filename"] for row in files if row["kind"] == "timing"
            ]
            rows: list[tuple[Any, ...]] = database.execute(
                """
                WITH records AS (
                    SELECT f.benchmark AS dataset, json_extract_string(r.json,'$.task') AS task,
                        json_extract_string(j.value,'$.doc_id')::BIGINT AS doc_id,
                        json_extract_string(j.value,'$.arguments[0]') AS prompt,
                        json_extract_string(j.value,'$.doc_hash') AS doc_hash,
                        json_extract_string(j.value,'$.prompt_hash') AS prompt_hash,
                        json_extract_string(j.value,'$.target_hash') AS target_hash,
                        json_extract(j.value,'$.doc')::VARCHAR AS doc_json,
                        json_extract_string(r.json,'$.config.model_args') AS arguments,
                        f.model_args_sha256 AS arguments_sha256,
                        f.filename AS result_file, f.sha256 AS result_sha256
                    FROM read_json_objects($results,filename=true) r JOIN files f USING(filename),
                        json_each(r.json,'$.logs') j
                ), timing AS (
                    SELECT json_extract_string(r.json,'$.task') AS task,
                        json_extract_string(r.json,'$.doc_id')::BIGINT AS doc_id,
                        (json_extract_string(r.json,'$.decode_ms')::DOUBLE+
                         json_extract_string(r.json,'$.prune_total_ms')::DOUBLE)/60000 AS minutes,
                        json_extract_string(r.json,'$.m41_score_image_count')::BIGINT AS frames,
                        json_extract_string(r.json,'$.mr_coarse_tokens_count')::BIGINT AS coarse,
                        round(json_extract_string(r.json,'$.mr_fine_tokens_count')::DOUBLE /
                            nullif(json_extract_string(r.json,'$.pruner_keep_ratio_groups')::DOUBLE,0))::BIGINT AS elements,
                        f.filename AS timing_file, f.sha256 AS timing_sha256
                    FROM read_json_objects($timings,filename=true) r JOIN files f USING(filename)
                ) SELECT records.*,minutes,frames,coarse,elements,timing_file,timing_sha256
                    FROM records JOIN timing USING(task,doc_id) ORDER BY dataset,task,doc_id
                """,
                {"results": results, "timings": timings},
            ).fetchall()
            for (
                dataset,
                task,
                doc_id,
                prompt,
                doc_hash,
                prompt_hash,
                target_hash,
                doc_json,
                arguments,
                arguments_sha256,
                result_file,
                result_sha256,
                minutes,
                frames,
                coarse,
                elements,
                timing_file,
                timing_sha256,
            ) in rows:
                assert (
                    hashlib.sha256(arguments.encode()).hexdigest() == arguments_sha256
                )
                settings: dict[str, str] = dict(
                    part.split("=", 1) for part in arguments.split(",")
                )
                assert settings[campaign["argument_key"]] == campaign["argument_digest"]
                assert (
                    settings["scorer_compile"] == "false"
                    and math.isfinite(minutes)
                    and minutes > 0
                )
                doc: dict[str, Any] = json.loads(doc_json)
                samples.append(
                    {
                        "model": MODELS[campaign["model"]],
                        "dataset": dataset,
                        "task": task,
                        "doc_id": doc_id,
                        "prompt": prompt,
                        "doc_hash": doc_hash,
                        "prompt_hash": prompt_hash,
                        "target_hash": target_hash,
                        "doc": doc,
                        "video_path": str(resolve_video(dataset, task, doc)),
                        "expected_frames": frames,
                        "expected_coarse_tokens": coarse,
                        "expected_cube_elements": elements,
                        "forecast_minutes": minutes,
                        "original_model_args": arguments,
                        "result_file": result_file,
                        "result_sha256": result_sha256,
                        "timing_file": timing_file,
                        "timing_sha256": timing_sha256,
                    }
                )
        # Native documents have heterogeneous schemas (including int/string IDs).
        # Coverage validation needs only these flat, consistently typed fields.
        database.register(
            "samples",
            pa.table(
                {
                    field: [sample[field] for sample in samples]
                    for field in (
                        "model",
                        "dataset",
                        "task",
                        "doc_id",
                        "doc_hash",
                        "prompt_hash",
                        "target_hash",
                        "prompt",
                        "expected_frames",
                        "expected_coarse_tokens",
                    )
                }
            ),
        )
        assert (
            database.execute(
                "SELECT 1 FROM samples GROUP BY model,dataset,task,doc_id HAVING count(*)<>1 LIMIT 1"
            ).fetchone()
            is None
        )
        assert database.execute(
            "SELECT count(*)=16610 AND bool_and(expected_frames>0 AND expected_frames%2=0) FROM samples"
        ).fetchone() == (True,)
        assert (
            database.execute(
                "SELECT 1 FROM samples GROUP BY dataset,task,doc_id HAVING count(*)<>2 OR count(DISTINCT (doc_hash,prompt_hash,target_hash,prompt,expected_frames,expected_coarse_tokens))<>1 LIMIT 1"
            ).fetchone()
            is None
        )
        for model in MODELS.values():
            assert (
                dict(
                    database.execute(
                        "SELECT dataset,count(*) FROM samples WHERE model=? GROUP BY dataset",
                        [model],
                    ).fetchall()
                )
                == COUNTS
            )
        # Zero-fine gates provide no ratio; the paired model supplies the same grid.
        grids: dict[tuple[str, int], int] = {
            (sample["task"], sample["doc_id"]): sample["expected_cube_elements"]
            for sample in samples
            if sample["expected_cube_elements"] is not None
        }
        for sample in samples:
            sample["expected_cube_elements"] = grids[sample["task"], sample["doc_id"]]
    return samples, ledger


def main() -> None:
    """Publish immutable work files and optionally submit independent score jobs.

    Returns:
        None.
    Raises:
        AssertionError: Input or authenticated source identities differ.
        RuntimeError: Existing output bookkeeping or SLURM submission differs.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO / "exprs/M4.9.6_benchmark/results_config_threshold.yaml",
    )
    parser.add_argument("--cost-scale", type=float, default=1.0)
    parser.add_argument("--hlvid-cost-scale", type=float)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--roster-sha256")
    parser.add_argument("--methods", type=Path)
    parser.add_argument("--methods-sha256")
    parser.add_argument("--datasets", nargs="+", choices=COUNTS, default=list(COUNTS))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--submit", action="store_true")
    args: argparse.Namespace = parser.parse_args()
    assert args.cost_scale > 0 and math.isfinite(args.cost_scale)
    hlvid_cost_scale: float = (
        args.cost_scale if args.hlvid_cost_scale is None else args.hlvid_cost_scale
    )
    assert hlvid_cost_scale > 0 and math.isfinite(hlvid_cost_scale)
    assert (args.methods is None) == (args.methods_sha256 is None)
    assert args.methods is None or args.roster is not None
    source: SourceSnapshot = verify_source_snapshot(
        args.source, expected_manifest_sha256=args.source_manifest_sha256
    )
    args.control.mkdir(parents=True, exist_ok=True)
    if (args.control / "benchmark_jids.txt").exists() or (
        args.control / "benchmark_jids.txt.source.json"
    ).exists():
        raise RuntimeError(
            "submission bookkeeping already exists; preserve queued work files"
        )
    log: logging.Logger = setup_logger(
        "patch_logits_plan", args.control / "prepare.log"
    )
    if args.roster is not None:
        roster_bytes: bytes = args.roster.read_bytes()
        assert hashlib.sha256(roster_bytes).hexdigest() == args.roster_sha256
        roster: dict[str, Any] = json.loads(roster_bytes)
        assert (
            roster["config_sha256"]
            == hashlib.sha256(args.config.read_bytes()).hexdigest()
        )
        samples, ledger = roster["samples"], roster["input_files"]
    else:
        samples, ledger = load_samples(args.config)
        roster_content: str = json.dumps(
            {
                "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                "samples": samples,
                "input_files": ledger,
            },
            ensure_ascii=False,
        )
        atomic_write_text(args.control / "roster.json", roster_content)
        (args.control / "roster.json").chmod(0o444)
        atomic_write_text(
            args.control / "roster.sha256",
            hashlib.sha256(roster_content.encode()).hexdigest(),
        )
    methods_identity: dict[str, str] | None = None
    models: list[str] = list(MODELS.values())
    if args.methods is not None:
        methods_bytes: bytes = args.methods.read_bytes()
        assert hashlib.sha256(methods_bytes).hexdigest() == args.methods_sha256
        methods_raw: Any = json.loads(methods_bytes)
        assert isinstance(methods_raw, dict) and methods_raw
        methods: dict[str, dict[str, str]] = methods_raw
        samples = clone_method_samples(samples, methods)
        models = list(methods)
        methods_identity = {
            "path": str(args.methods),
            "sha256": args.methods_sha256,
        }
    # Clone/authenticate the canonical full roster before selecting datasets.
    samples = [sample for sample in samples if sample["dataset"] in args.datasets]
    timing_costs: dict[tuple[str, str, int], TimingCost] = native_timing_costs(samples)
    scripts: list[Path] = []
    forecasts: list[dict[str, Any]] = []
    # Source authentication rejects runtime inputs referenced inside the checkout.
    work_root: Path = (
        source.path.parent / "_work_inputs" / source.manifest_sha256 / args.control.name
    )
    work_root.mkdir(parents=True, exist_ok=True)
    for model in models:
        for hlvid in (False, True):
            group: list[dict[str, Any]] = [
                sample
                for sample in samples
                if sample["model"] == model and (sample["dataset"] == "hlvid") == hlvid
            ]
            if not group:
                continue
            normalized: set[str] = {
                normalize_arguments(sample["original_model_args"]) for sample in group
            }
            assert len(normalized) == 1
            if args.smoke:
                selected: dict[tuple[str, int], dict[str, Any]] = {}
                for dataset in {sample["dataset"] for sample in group}:
                    candidate: dict[str, Any] = next(
                        sample for sample in group if sample["dataset"] == dataset
                    )
                    selected[candidate["task"], candidate["doc_id"]] = candidate
                for possible in (
                    next(
                        (
                            sample
                            for sample in group
                            if Path(sample["video_path"]).is_dir()
                        ),
                        None,
                    ),
                    next(
                        (
                            sample
                            for sample in group
                            if "ntu" in sample["video_path"].lower()
                        ),
                        None,
                    ),
                    max(group, key=lambda sample: sample["expected_cube_elements"]),
                ):
                    if possible is not None:
                        selected[possible["task"], possible["doc_id"]] = possible
                batches: list[list[dict[str, Any]]] = [
                    [
                        sample
                        for selected_group in video_groups(list(selected.values()))
                        for sample in selected_group
                    ]
                ]
            else:
                batches = video_grouped_batches(
                    group, timing_costs, hlvid_cost_scale if hlvid else args.cost_scale
                )
            for index, batch in enumerate(batches):
                name: str = (
                    f"m636_{'smk' if args.smoke else 'logits'}_{model}_{'hl' if hlvid else 'other'}_{index:03d}"
                )
                work: Path = work_root / f"{name}.json"
                arguments: str = next(iter(normalized))
                payload: dict[str, Any] = {
                    "model": model,
                    "model_args": arguments,
                    "model_args_sha256": hashlib.sha256(arguments.encode()).hexdigest(),
                    "source_manifest_sha256": args.source_manifest_sha256,
                    "samples": batch,
                }
                content: str = json.dumps(payload, ensure_ascii=False)
                atomic_write_text(work, content)
                work.chmod(0o444)
                digest: str = hashlib.sha256(content.encode()).hexdigest()
                forecast: float = grouped_forecast_minutes(
                    batch, timing_costs, hlvid_cost_scale if hlvid else args.cost_scale
                )
                forecasts.append(
                    {
                        "name": name,
                        "work": str(work),
                        "work_sha256": digest,
                        "samples": len(batch),
                        "forecast_minutes": forecast,
                    }
                )
                command: list[str] = [
                    "python",
                    str(source.path / "exprs/M6.3.6_benchmark/export_patch_logits.py"),
                    "--work",
                    str(work),
                    "--work-sha256",
                    digest,
                    "--output",
                    str(args.output / model),
                    "--source-manifest-sha256",
                    args.source_manifest_sha256,
                ]
                logs: Path = logs_dir("M6.3.6_benchmark")
                script: Path = args.control / f"{name}.gen.slurm"
                header: str = render_sbatch_header(
                    job_name=name,
                    cpus_per_task=16,
                    mem="128G",
                    time="00:15:00" if args.smoke else "01:00:00",
                    output=str(logs / f"{name}_%j.out"),
                    error=str(logs / f"{name}_%j.err"),
                    qos="h200_shared",
                    gres="gpu:1",
                    trailing_lines=(
                        "#SBATCH --nice=0",
                        "#SBATCH --requeue",
                        "#SBATCH --open-mode=append",
                    ),
                )
                text: str = (
                    header
                    + "\n\n"
                    + render_run_step(
                        "stove-m21", str(source.path), source_snapshot=source
                    )
                    + "\nexport HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false STOVE_ENFORCE_FA=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 DECORD_EOF_RETRY_MAX=20480 PYTHONUNBUFFERED=1\nunset STOVE_PROGRESS_SUFFIX\n"
                    # Pin Python too: activation alone can leave an inherited PATH.
                    + shlex.join(
                        [
                            str(
                                Path(os.environ["STOVE_CONDA_PYTHON"]).parents[2]
                                / "stove-m21/bin/python"
                            ),
                            *command[1:],
                        ]
                    )
                    + "\n"
                )
                atomic_write_text(script, text)
                script.chmod(0o444)
                scripts.append(script)
    inventory: dict[str, Any] = {
        "schema_version": "m636-patch-logit-plan-v1",
        "source": {
            "path": str(source.path),
            "manifest_sha256": args.source_manifest_sha256,
        },
        "config": {
            "path": str(args.config),
            "sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        },
        "output": str(args.output),
        "cost_scale": args.cost_scale,
        "hlvid_cost_scale": hlvid_cost_scale,
        "forecast_cost_basis": "max native decode per video geometry + native prune per question",
        "methods": methods_identity,
        "datasets": args.datasets,
        "smoke": args.smoke,
        "input_files": ledger,
        "jobs": forecasts,
    }
    atomic_write_text(
        args.control / "inventory.json", json.dumps(inventory, ensure_ascii=False)
    )
    log.info(
        "Prepared %d one-GPU jobs; %d samples; forecasts %.2f–%.2f minutes",
        len(scripts),
        sum(job["samples"] for job in forecasts),
        min(job["forecast_minutes"] for job in forecasts),
        max(job["forecast_minutes"] for job in forecasts),
    )
    if args.submit:
        submit_independent_with_provenance(
            scripts,
            project_root=source.path,
            repository_root=REPO,
            jid_manifest=args.control / "benchmark_jids.txt",
        )


if __name__ == "__main__":
    main()
