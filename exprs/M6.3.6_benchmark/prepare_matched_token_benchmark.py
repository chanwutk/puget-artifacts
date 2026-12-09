# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Submit dataset-wide matched-token thresholds through the native full evaluator.

Only planning changes: the existing one-GPU worker owns inference, sampling,
sample-level resume, progress, timings and authenticated result publication.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import logging
import math
import os
import shlex
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import duckdb
import yaml

# Reuse the exact native inventory, argument normalizer, and publication helpers.
ROOT: Path = Path(__file__).resolve().parent
REPO: Path = ROOT.parents[1]
for directory in (REPO, ROOT):
    sys.path.insert(0, str(directory))
import prepare_patch_logits as prior  # noqa: E402
import run_full_slice as worker  # noqa: E402
from m634.publication import publish_create_only_bytes  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.slurm import (  # noqa: E402
    atomic_write_text,
    render_run_step,
    render_sbatch_header,
    SourceSnapshot,
    submit_independent_with_provenance,
    verify_source_snapshot,
)

# Coarse tokens remain fully retained and outside all these fine-token budgets.
TARGETS: dict[str, tuple[float, ...]] = {
    dataset: (0.1, 0.2, 0.3) if dataset == "hlvid" else (0.2, 0.3, 0.4)
    for dataset in prior.COUNTS
}
# Reserve initialization and evaluator setup when balancing measured sample costs.
LOAD_MINUTES: float = 1.5
# A little forecast headroom is preferable to truncating a one-hour worker.
MAX_MINUTES: float = 52.0
# Both per-frame models use V3s E10's full-data geometry, whose authenticated
# four-threshold timings are the closest available sizing proxy.
TIMING_PROXIES: dict[str, str] = {
    "semantic_scout": "v3s_e10",
    "m66_v4_e8": "v3s_e10",
    "m66_v5": "v3s_e10",
    "m66_v5q": "v3s_e10",
    "m67_v3_e10": "v3s_e10",
    "m68_mean": "v3s_e10",
    "m68_q": "v3s_e10",
    "m69_frozen": "v3s_e10",
    "m69_v5q": "v3s_e10",
}


def timing_model(model: str) -> str:
    """Resolve the authenticated timing campaign used to size one model.

    Args:
        model (str): Selected calibration model key.
    Returns:
        str: Existing full-benchmark model key supplying timing observations.
    """
    return TIMING_PROXIES.get(model, model)


def load_observations(
    config: Path,
    models: tuple[str, ...] = tuple(prior.MODELS.values()),
) -> tuple[dict[tuple[str, str, int], list[tuple[int, float]]], list[dict[str, Any]]]:
    """Authenticate historical full-Qwen timings at four thresholds per proxy.

    Args:
        config (Path): Pinned existing threshold campaign YAML.
        models (tuple[str, ...]): Selected calibration model keys.
    Returns:
        tuple: Per-sample (fine tokens, total minutes) and authenticated file ledger.
    Raises:
        ValueError: A native timing is duplicate, failed, missing or non-finite.
    """
    # Heterogeneous native manifests intentionally retain their existing JSON types.
    document: dict[str, Any] = yaml.safe_load(config.read_text())
    observations: dict[tuple[str, str, int], list[tuple[int, float]]] = defaultdict(
        list
    )
    ledger: list[dict[str, Any]] = []
    timing_models: set[str] = {timing_model(model) for model in models}
    if not timing_models.issubset(prior.MODELS.values()):
        raise ValueError("selected model has no authenticated timing proxy")
    campaigns: list[dict[str, Any]] = [
        row
        for row in document["campaigns"]
        if prior.MODELS.get(row["model"]) in timing_models
        and row["point"] in {"recall90", "p33", "p66", "max_f1"}
    ]
    if len(campaigns) != 4 * len(timing_models):
        raise ValueError("expected four complete native threshold campaigns per model")
    with duckdb.connect() as database:
        for campaign in campaigns:
            inventory: prior.Inventory = prior.spatial_full_inventory(
                Path(campaign["root"]),
                campaign,
                design=prior.MODELS[campaign["model"]],
                epoch=campaign["epoch"],
                contract_pattern="*/run_contract.json",
                expected_contract_count=4,
            )
            files: list[dict[str, Any]] = inventory.files.to_pylist()
            ledger.extend(files)
            timings: list[str] = [
                row["filename"] for row in files if row["kind"] == "timing"
            ]
            rows: list[tuple[Any, ...]] = database.execute(
                """
                SELECT json_extract_string(json,'$.task'),
                    json_extract_string(json,'$.doc_id')::BIGINT,
                    json_extract_string(json,'$.mr_fine_tokens_count')::BIGINT,
                    json_extract_string(json,'$.total_ms')::DOUBLE/60000.0,
                    coalesce(json_extract_string(json,'$.error'),'')<>'' OR
                    coalesce(json_extract_string(json,'$.timing_error'),'')<>''
                FROM read_json_objects($timings)
                """,
                {"timings": timings},
            ).fetchall()
            seen: set[tuple[str, int]] = set()
            for task, doc_id, tokens, minutes, failed in rows:
                key: tuple[str, int] = (task, doc_id)
                if (
                    key in seen
                    or failed
                    or tokens < 0
                    or not math.isfinite(minutes)
                    or minutes <= 0
                ):
                    raise ValueError(
                        f"invalid native timing: {campaign['model']} {key}"
                    )
                seen.add(key)
                observations[prior.MODELS[campaign["model"]], task, doc_id].append(
                    (tokens, minutes)
                )
    if len(observations) != sum(prior.COUNTS.values()) * len(timing_models) or any(
        len(rows) != 4 for rows in observations.values()
    ):
        raise ValueError("historical timings do not cover each full 8,305-sample proxy")
    return dict(observations), ledger


def forecast_minutes(observations: list[tuple[int, float]], kept_tokens: int) -> float:
    """Interpolate native end-to-end sample time by its actual retained fine count.

    Args:
        observations (list[tuple[int, float]]): Historical fine counts and total minutes.
        kept_tokens (int): This sample's post-context-clamp fine count.
    Returns:
        float: Forecast including decode, pruning, packing and both Qwen passes.
    """
    # Merge tied counts conservatively; noisy shared-filesystem decode timings
    # must not imply that keeping more tokens makes an unseen sample cheaper.
    grouped: dict[int, float] = {}
    for count, minutes in observations:
        grouped[count] = max(grouped.get(count, 0.0), minutes)
    counts: list[int] = sorted(grouped)
    times: list[float] = []
    for count in counts:
        times.append(max(grouped[count], times[-1] if times else 0.0))
    index: int = bisect.bisect_left(counts, kept_tokens)
    if index == 0 or len(counts) == 1:
        return times[0]
    left: int = min(index - 1, len(counts) - 2)
    fraction: float = (kept_tokens - counts[left]) / (counts[left + 1] - counts[left])
    return times[left] + fraction * (times[left + 1] - times[left])


def modulo_slices(samples: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Choose native modulo partitions near 48 minutes without changing membership.

    Args:
        samples (list[dict[str, Any]]): Native task/doc IDs and sample forecast minutes.
    Returns:
        list[list[dict[str, Any]]]: Exhaustive independent full-data modulo slices.
    Raises:
        ValueError: A sample exceeds the safety budget or a leaf would become empty.
    """
    if any(row["forecast_minutes"] + LOAD_MINUTES > MAX_MINUTES for row in samples):
        raise ValueError("one sample exceeds the forecast safety budget")
    count: int = max(1, round(sum(row["forecast_minutes"] for row in samples) / 46.5))
    minimum_leaf: int = min(Counter(row["task"] for row in samples).values())
    while count <= minimum_leaf:
        batches: list[list[dict[str, Any]]] = [[] for _ in range(count)]
        for sample in samples:
            batches[sample["doc_id"] % count].append(sample)
        if (
            max(
                LOAD_MINUTES + sum(row["forecast_minutes"] for row in batch)
                for batch in batches
            )
            <= MAX_MINUTES
        ):
            return batches
        count += 1
    raise ValueError("one-hour partitions would leave an empty native task leaf")


def deploy_arguments(arguments: str, threshold: float, input_root: Path) -> str:
    """Stage a pinned M4.9 overlay when present and set the raw cutoff.

    Args:
        arguments (str): Original native benchmark arguments.
        threshold (float): Strict raw FP32 logit cutoff, not a probability.
        input_root (Path): External, create-only input directory.
    Returns:
        str: Exact existing geometry/model arguments with threshold selection.
    Raises:
        ValueError: Model type or overlay bytes differ from their checkpoint pin.
    """
    settings: dict[str, str] = dict(part.split("=", 1) for part in arguments.split(","))
    pruner: str | None = settings.get("pruner")
    if pruner == "m49":
        overlay: Path = Path(settings["m49_policy_overlay"])
        digest: str = settings["m49_policy_overlay_sha256"]
        destination: Path = input_root / f"{digest}.pt"
        if not destination.exists():
            payload: bytes = overlay.read_bytes()
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError("native policy overlay bytes differ")
            publish_create_only_bytes(
                destination, payload, label="native policy overlay"
            )
            destination.chmod(0o444)
        elif worker.full.file_sha256(destination) != digest:
            raise ValueError("staged policy overlay bytes differ")
        settings["m49_policy_overlay"] = str(destination)
    elif pruner == "m63":
        # Old score exports used these identical backend defaults. Declare
        # them explicitly at the required Qwen-wrapper constructor boundary.
        settings.setdefault("m41_geometry_contract", "gpu_stretch256_half_v2")
        settings.setdefault("m41_batching_contract", "h200_surveyed_fixed_v1")
    elif pruner != "vista_scout":
        raise ValueError(
            "matched-token benchmark requires M4.9, M6.3 or Semantic Scout"
        )
    settings.update(
        gate_mode="threshold", keep_ratio="1.0", gate_threshold=repr(threshold)
    )
    return ",".join(f"{key}={value}" for key, value in settings.items())


def evaluator_model_name(arguments: str) -> str:
    """Choose the native evaluator wrapper for deployed pruner arguments.

    Args:
        arguments (str): Full comma-separated model arguments.
    Returns:
        str: Existing lmms-eval wrapper name.
    Raises:
        ValueError: The pruner family is unsupported.
    """
    pruner: str | None = dict(part.split("=", 1) for part in arguments.split(",")).get(
        "pruner"
    )
    if pruner == "vista_scout":
        return "qwen35_multires_m331"
    if pruner not in {"m49", "m63"}:
        raise ValueError(
            "matched-token benchmark requires M4.9, M6.3 or Semantic Scout"
        )
    return f"qwen35_multires_{pruner}"


def selected_calibration_rows(
    calibration: dict[str, Any],
    models: tuple[str, ...],
    targets: dict[str, tuple[float, ...]] = TARGETS,
) -> list[dict[str, Any]]:
    """Select exactly the requested dataset budgets for every selected model.

    Args:
        calibration (dict[str, Any]): Calibrated threshold document.
        models (tuple[str, ...]): Unique model keys requested for deployment.
        targets (dict[str, tuple[float, ...]]): Dataset budgets; original defaults.
    Returns:
        list[dict[str, Any]]: Exact calibration rows for every requested budget.
    Raises:
        ValueError: Schema, model selection, or target coverage differs.
    """
    if not models or len(set(models)) != len(models):
        raise ValueError("selected models must be unique and non-empty")
    rows: list[dict[str, Any]] = [
        row
        for row in calibration["rows"]
        if row["model"] in models
        and row["dataset"] in targets
        and row["target_keep_ratio"] in targets[row["dataset"]]
    ]
    expected: set[tuple[str, str, float]] = {
        (model, dataset, ratio)
        for model in models
        for dataset, ratios in targets.items()
        for ratio in ratios
    }
    if (
        calibration["schema"] != "m636-dataset-keep-thresholds-v1"
        or len(rows) != len(expected)
        or {(row["model"], row["dataset"], row["target_keep_ratio"]) for row in rows}
        != expected
    ):
        raise ValueError("calibration does not cover every requested budget")
    return rows


def render_job(
    source: SourceSnapshot, name: str, command: list[str], logs: Path
) -> str:
    """Render one source-bound H200 job using the existing complete benchmark worker.

    Args:
        source (SourceSnapshot): Authenticated immutable implementation.
        name (str): Descriptive model/dataset/budget/slice job name.
        command (list[str]): Native one-slice worker argv.
        logs (Path): External per-job log directory.
    Returns:
        str: One-GPU, one-hour, requeue-safe SLURM script.
    """
    header: str = render_sbatch_header(
        job_name=name,
        cpus_per_task=16,
        mem="128G",
        time="01:00:00",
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
    return (
        header
        + "\n\n"
        + render_run_step("stove-m21", str(source.path), source_snapshot=source)
        + (
            "\nexport HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false "
            "STOVE_ENFORCE_FA=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 "
            "DECORD_EOF_RETRY_MAX=20480 PYTHONUNBUFFERED=1\nunset STOVE_PROGRESS_SUFFIX\n"
        )
        # Login-profile PATH can retain another active Conda interpreter.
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


def main() -> None:
    """Authenticate calibration and native timing inputs, then queue independent slices.

    Returns:
        None.
    Raises:
        ValueError: Calibration, roster, source, population or model identity differs.
        RuntimeError: Submission bookkeeping already exists.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--calibration-sha256", required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--roster-sha256", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=list(prior.MODELS.values()))
    parser.add_argument(
        "--datasets", nargs="+", choices=list(TARGETS), default=list(TARGETS)
    )
    parser.add_argument("--keep-ratios", nargs="+", type=float)
    parser.add_argument(
        "--timing-scale",
        type=float,
        default=1.0,
        help="Measured runtime / historical forecast; defaults to unchanged sizing.",
    )
    parser.add_argument("--submit", action="store_true")
    args: argparse.Namespace = parser.parse_args()
    models: tuple[str, ...] = tuple(args.models)
    targets: dict[str, tuple[float, ...]] = {
        dataset: tuple(args.keep_ratios) if args.keep_ratios else TARGETS[dataset]
        for dataset in args.datasets
    }
    if not math.isfinite(args.timing_scale) or args.timing_scale <= 0:
        raise ValueError("timing scale must be positive and finite")
    source: SourceSnapshot = verify_source_snapshot(
        args.source, expected_manifest_sha256=args.source_manifest_sha256
    )
    for path, digest in (
        (args.calibration, args.calibration_sha256),
        (args.roster, args.roster_sha256),
        (args.config, args.config_sha256),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"pinned planning input differs: {path}")
    if (args.control / "benchmark_jids.txt").exists() or (
        args.control / "benchmark_jids.txt.source.json"
    ).exists():
        raise RuntimeError(
            "submission bookkeeping already exists; preserve accepted jobs"
        )
    if not args.output.is_absolute() or args.output.resolve().is_relative_to(
        REPO.resolve()
    ):
        raise ValueError("benchmark output must be absolute and outside the checkout")
    calibration: dict[str, Any] = json.loads(args.calibration.read_text())
    roster: dict[str, Any] = json.loads(args.roster.read_text())
    calibration_rows: list[dict[str, Any]] = selected_calibration_rows(
        calibration, models, targets
    )
    # Submit the memory-heavy HLVid jobs before the allocation-friendly backlog.
    calibration_rows.sort(key=lambda row: row["dataset"] != "hlvid")
    counts_path: Path = Path(calibration["sample_counts"]["path"])
    if worker.full.file_sha256(counts_path) != calibration["sample_counts"]["sha256"]:
        raise ValueError("calibrated per-sample counts differ")
    observations, ledger = load_observations(args.config, models)
    with duckdb.connect() as database:
        all_count_rows: list[dict[str, Any]] = (
            database.execute("SELECT * FROM read_json_auto(?)", [str(counts_path)])
            .to_arrow_table()
            .to_pylist()
        )
    count_rows: list[dict[str, Any]] = [
        row
        for row in all_count_rows
        if row["model"] in models
        and row["dataset"] in targets
        and row["target_keep_ratio"] in targets[row["dataset"]]
    ]
    counts: dict[tuple[str, str, int, float], dict[str, Any]] = {
        (row["model"], row["task"], row["doc_id"], row["target_keep_ratio"]): row
        for row in count_rows
    }
    expected_counts: int = len(models) * sum(
        prior.COUNTS[dataset] * len(ratios) for dataset, ratios in targets.items()
    )
    if len(counts) != expected_counts or len(count_rows) != len(counts):
        raise ValueError("calibration sidecar does not cover every selected request")
    args.control.mkdir(parents=True, exist_ok=True)
    log: logging.Logger = setup_logger(
        "matched_token_plan", args.control / "prepare.log"
    )
    scripts: list[Path] = []
    campaigns: list[dict[str, Any]] = []
    jobs: list[dict[str, Any]] = []
    input_root: Path = (
        source.path.parent / "_work_inputs" / source.manifest_sha256 / args.control.name
    )
    for row in calibration_rows:
        model: str = row["model"]
        dataset: str = row["dataset"]
        ratio: float = row["target_keep_ratio"]
        samples: list[dict[str, Any]] = [
            dict(sample)
            for sample in roster["samples"]
            if sample["model"] == model and sample["dataset"] == dataset
        ]
        if len(samples) != prior.COUNTS[dataset] or len(samples) != row["samples"]:
            raise ValueError("calibration and native roster populations differ")
        original: set[str] = {sample["original_model_args"] for sample in samples}
        if (
            len(original) != 1
            or hashlib.sha256(
                prior.normalize_arguments(next(iter(original))).encode()
            ).hexdigest()
            != row["model_args_sha256"]
        ):
            raise ValueError("calibration and native model arguments differ")
        for sample in samples:
            measured: dict[str, Any] = counts[
                model, sample["task"], sample["doc_id"], ratio
            ]
            if (
                measured["dataset"] != dataset
                or measured["total_tokens"] != sample["expected_cube_elements"]
            ):
                raise ValueError("calibration and native sample grids differ")
            sample["forecast_minutes"] = args.timing_scale * forecast_minutes(
                observations[timing_model(model), sample["task"], sample["doc_id"]],
                measured["kept_tokens"],
            )
        batches: list[list[dict[str, Any]]] = modulo_slices(samples)
        threshold: float = row["raw_logit_threshold"]
        if not math.isfinite(threshold):
            raise ValueError("raw threshold must be finite")
        arguments: str = deploy_arguments(next(iter(original)), threshold, input_root)
        campaign: str = f"{model}_{dataset}_k{round(ratio * 100):03d}"
        output: Path = args.output / campaign
        spec: worker.full.DatasetSpec = next(
            spec for spec in worker.full.DATASETS if spec.dataset == dataset
        )
        campaigns.append(
            {
                **row,
                "name": campaign,
                "output": str(output),
                "num_slices": len(batches),
                "model_args": arguments,
                "model_args_sha256": hashlib.sha256(arguments.encode()).hexdigest(),
            }
        )
        for index, batch in enumerate(batches):
            name: str = f"m636_match_{campaign}_s{index:03d}"
            command: list[str] = [
                "python",
                str(source.path / "exprs/M6.3.6_benchmark/run_matched_token_slice.py"),
                "--model-name",
                evaluator_model_name(arguments),
                "--model-args",
                arguments,
                "--dataset",
                dataset,
                "--task",
                spec.task,
                "--slice-id",
                str(index),
                "--num-slices",
                str(len(batches)),
                "--output-dir",
                str(output),
                "--source-manifest-sha256",
                source.manifest_sha256,
            ]
            # Login hosts may mount the artifact storage read-only. The native
            # worker creates its per-cell directories on compute; SLURM uses
            # existing global logs.
            logs: Path = prior.logs_dir("M6.3.6_benchmark")
            script: Path = args.control / f"{name}.gen.slurm"
            content: str = render_job(source, name, command, logs)
            atomic_write_text(script, content)
            script.chmod(0o444)
            scripts.append(script)
            jobs.append(
                {
                    "name": name,
                    "campaign": campaign,
                    "script": str(script),
                    "script_sha256": hashlib.sha256(content.encode()).hexdigest(),
                    "command": command,
                    "output": str(output),
                    "slice_id": index,
                    "num_slices": len(batches),
                    "samples": len(batch),
                    "forecast_minutes": LOAD_MINUTES
                    + sum(sample["forecast_minutes"] for sample in batch),
                    "success": str(
                        output / "_success" / f"slice_{index}_of_{len(batches)}.json"
                    ),
                }
            )
    inventory: dict[str, Any] = {
        "schema_version": "m636-matched-token-benchmark-v1",
        "source": {"path": str(source.path), "manifest_sha256": source.manifest_sha256},
        "calibration": {
            "path": str(args.calibration),
            "sha256": args.calibration_sha256,
        },
        "roster": {"path": str(args.roster), "sha256": args.roster_sha256},
        "config": {"path": str(args.config), "sha256": args.config_sha256},
        "output": str(args.output),
        "models": list(models),
        "targets": targets,
        "timing_scale": args.timing_scale,
        "timing_proxies": {model: timing_model(model) for model in models},
        "input_files": ledger,
        "forecast": "per-sample native total_ms interpolated by post-clamp fine-token count",
        "campaigns": campaigns,
        "jobs": jobs,
    }
    atomic_write_text(
        args.control / "inventory.json", json.dumps(inventory, ensure_ascii=False)
    )
    log.info(
        "Prepared %d one-GPU jobs; %d samples; %.2f–%.2f minutes forecast",
        len(jobs),
        sum(job["samples"] for job in jobs),
        min(job["forecast_minutes"] for job in jobs),
        max(job["forecast_minutes"] for job in jobs),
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
