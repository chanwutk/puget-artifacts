#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Generate M7.2 masks on independent GPUs inside a reusable allocation.

The allocation is held by an external controller (for example an interactive
salloc session). This launcher finishes its work and exits; it never changes
or ends the allocation. Existing shard/video
publication supplies restart safety, with models loaded once per GPU.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast, TYPE_CHECKING, TypedDict

EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
for import_root in (REPO_ROOT, EXPERIMENT_DIR):
    sys.path.insert(0, str(import_root))

from m721.contract import sha256_file  # noqa: E402
from m721.plan import (  # noqa: E402
    build_run_plan, load_roster_selection, load_run_plan, load_timing_rate,
    publish_run_plan, RosterSelection, RunPlan, ShardPlan, TimingRate,
)
from stove.logging import setup_logger  # noqa: E402
from stove.progress import progress_path, report  # noqa: E402

if TYPE_CHECKING:
    import torch
    from m721.inference.qwen import RuntimeModels


class Config(TypedDict):
    """Fixed, hash-bound input paths and existing allocation topology."""

    m63_roster_dir: str
    m63_manifest_sha256: str
    m720_roster_dir: str
    m720_manifest_sha256: str
    roster_dir: str
    plan_dir: str
    run_root: str
    log_dir: str
    timing_file: str
    timing_file_sha256: str
    worker_python: str
    nodes: int
    gpus_per_node: int
    cpus_per_worker: int


def load_config(path: Path, digest: str) -> Config:
    """Authenticate exact configuration bytes before consuming any paths.

    Args:
        path (Path): Published external JSON configuration.
        digest (str): Expected byte digest.

    Returns:
        Config: Validated fixed settings.

    Raises:
        ValueError: Digest, schema, path, or resource count differs.
    """
    if path.is_symlink() or sha256_file(path) != digest:
        raise ValueError("allocation config digest differs")
    value: object = json.loads(path.read_text())
    if not isinstance(value, dict) or set(value) != set(Config.__annotations__):
        raise ValueError("allocation config fields differ")
    integer_keys: tuple[str, ...] = ("nodes", "gpus_per_node", "cpus_per_worker")
    for key, item in value.items():
        if key in integer_keys:
            if type(item) is not int or item <= 0:
                raise ValueError(f"invalid positive resource count: {key}")
        elif not isinstance(item, str) or not item:
            raise ValueError(f"invalid config text: {key}")
        elif key.endswith("sha256") and (
            len(item) != 64 or any(character not in "0123456789abcdef" for character in item)
        ):
            raise ValueError(f"invalid SHA-256: {key}")
        elif not key.endswith("sha256") and not Path(item).is_absolute():
            raise ValueError(f"config path must be absolute: {key}")
    return cast(Config, value)


def prepare(config: Config) -> RunPlan:
    """Project the roster and publish a timing-sized production plan.

    Args:
        config (Config): Authenticated membership inputs and new destinations.

    Returns:
        RunPlan: Authenticated plan with exact M6.3 training membership.
    """
    from project_m63_roster import project_roster
    from m720.artifact import RosterBundle

    roster: RosterBundle = project_roster(
        Path(config["m63_roster_dir"]), config["m63_manifest_sha256"],
        Path(config["m720_roster_dir"]), config["m720_manifest_sha256"],
        Path(config["roster_dir"]),
    )
    selection: RosterSelection = load_roster_selection(
        roster.path, tier="train_l", expected_manifest_sha256=roster.manifest_sha256
    )
    timing: TimingRate = load_timing_rate(Path(config["timing_file"]), config["timing_file_sha256"])
    plan: RunPlan = build_run_plan(selection, run_kind="production", timing_rate=timing)
    return publish_run_plan(Path(config["plan_dir"]), plan)


def step_command(config_path: Path, digest: str, config: Config, plan_sha: str) -> list[str]:
    """Build an explicit one-GPU-per-worker step covering every allocated node.

    Args:
        config_path (Path): Hash-bound settings outside source.
        digest (str): Configuration byte digest.
        config (Config): Requested existing topology.
        plan_sha (str): Parent-authenticated generated plan digest.

    Returns:
        list[str]: Distributed srun argv; it targets a step, never the allocation.
    """
    return [
        "srun", f"--nodes={config['nodes']}",
        f"--ntasks={config['nodes'] * config['gpus_per_node']}",
        f"--ntasks-per-node={config['gpus_per_node']}",
        f"--cpus-per-task={config['cpus_per_worker']}",
        "--gpus-per-task=1", "--gpu-bind=single:1", "--exact",
        "--kill-on-bad-exit=0", config["worker_python"], str(Path(__file__).resolve()),
        "--config", str(config_path), "--expected-config-sha256", digest,
        "--worker", "--expected-plan-sha256", plan_sha,
    ]


def worker(config: Config, plan_sha: str, rank: int, log: logging.Logger) -> int:
    """Finish a deterministic shard stride with one persistent model runtime.

    Args:
        config (Config): Authenticated paths and topology.
        plan_sha (str): Expected run identity.
        rank (int): Original SLURM worker index.
        log (logging.Logger): Per-worker append-only logger.

    Returns:
        int: Zero when assigned shards succeed, one when any shard fails.
    """
    import torch
    # The existing worker installs its dependent M2.4 experiment import root.
    from m721.inference.run_shard import (
        artifact_contract, DEFAULT_OPERATIONS, run_loaded_shard, WorkerOperations,
        WorkerOutcome,
    )
    from m721.inference.qwen import load_runtime_models, RuntimeModels

    world: int = config["nodes"] * config["gpus_per_node"]
    if not 0 <= rank < world or torch.cuda.device_count() != 1:
        raise ValueError("worker must have one assigned GPU and a valid rank")
    os.environ.update(RANK="0", LOCAL_RANK="0", SLURM_PROCID="0")
    suffix: str = os.environ.get("STOVE_PROGRESS_SUFFIX", "")
    os.environ["STOVE_PROGRESS_SUFFIX"] = f"{suffix}.mask_rank{rank:02d}"
    plan: RunPlan = load_run_plan(Path(config["plan_dir"]), plan_sha)
    assigned: tuple[ShardPlan, ...] = plan.shards[rank::world]
    total: int = sum(shard.video_count for shard in assigned)
    completed: int = 0
    models: RuntimeModels | None = None

    def load_models(device: torch.device) -> RuntimeModels:
        """Load this worker's models lazily once, preserving no-model skip guards.

        Args:
            device (torch.device): Assigned GPU.

        Returns:
            RuntimeModels: Persistent frozen pruner/Qwen runtime.
        """
        nonlocal models
        if models is None:
            models = load_runtime_models(device)
        return models

    def progress(done: int, count: int) -> None:
        """Publish whole-worker video progress through the shared helper.

        Args:
            done (int): Videos completed in the active shard.
            count (int): Videos in the active shard.

        Returns:
            None.
        """
        report(100.0 * (completed + done) / max(total, 1),
               progress_total=(completed + done, total))

    operations: WorkerOperations = replace(DEFAULT_OPERATIONS, load_models=load_models, progress=progress)
    failed: list[int] = []
    progress(0, 0)
    log.info("rank=%d host=%s cuda=%s shards=%d videos=%d profile=boundary17",
             rank, os.environ.get("HOSTNAME"), os.environ.get("CUDA_VISIBLE_DEVICES"),
             len(assigned), total)
    for shard in assigned:
        log.info("starting shard=%d contexts=%d", shard.shard_index, shard.context_count)
        try:
            with tempfile.TemporaryDirectory(prefix="m721-mask-", dir="/tmp") as staging:
                outcome: WorkerOutcome = run_loaded_shard(
                    shard, contract=artifact_contract(plan_sha, shard, candidate_profile="boundary17"),
                    run_root=Path(config["run_root"]), staging_root=Path(staging),
                    staging_token=f"{os.environ['SLURM_JOB_ID']}_{os.environ.get('STOVE_ALLOCATION_REQUEST_ID', 'local')}_r{os.environ.get('SLURM_RESTART_COUNT', '0')}_{rank}_{shard.shard_index}",
                    device=torch.device("cuda:0"), operations=operations,
                    prefix_cache_root=Path(config["run_root"]) / "prefix_cache",
                )
            completed += shard.video_count
            log.info("published shard=%d path=%s", shard.shard_index, outcome.final_path)
        except Exception:
            # One bad shard must not stop the other GPUs. Failures remain visible
            # and resumable; no silent CUDA-OOM resource/geometry changes occur.
            log.exception("failed shard=%d", shard.shard_index)
            failed.append(shard.shard_index)
    log.info("finished rank=%d failed_shards=%s", rank, failed)
    return int(bool(failed))


def main(argv: Sequence[str] | None = None) -> int:
    """Launch mask workers and return control to the persistent controller.

    Args:
        argv (Sequence[str] | None): Optional explicit CLI arguments.

    Returns:
        int: Workload exit status; the allocation stays alive on every outcome.

    Raises:
        ValueError: Configuration or allocation topology does not match.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--expected-plan-sha256")
    args: argparse.Namespace = parser.parse_args(argv)
    config: Config = load_config(args.config, args.expected_config_sha256)
    rank: int = int(os.environ["SLURM_PROCID"]) if args.worker else 0
    role: str = f"rank{rank:02d}" if args.worker else "launcher"
    log_dir: Path = Path(config["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    log: logging.Logger = setup_logger("m721.allocation", log_dir / f"{role}.log", mode="a")
    if args.worker:
        if args.expected_plan_sha256 is None:
            raise ValueError("worker requires an expected plan digest")
        return worker(config, args.expected_plan_sha256, rank, log)
    if int(os.environ.get("SLURM_NNODES", "0")) != config["nodes"]:
        raise ValueError("launcher topology differs from the existing allocation")
    log.info("preparing separate M6.3-membership mask run")
    plan: RunPlan = prepare(config)
    plan_sha: str = plan.sha256()
    log.info("prepared contexts=%d videos=%d shards=%d plan_sha256=%s",
             plan.context_count, plan.video_count, len(plan.shards), plan_sha)
    total: int = plan.video_count
    report(0.0, progress_total=(0, total))
    parent_progress: Path = progress_path()
    process: subprocess.Popen[bytes] = subprocess.Popen(
        step_command(args.config, args.expected_config_sha256, config, plan_sha),
        env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
    )
    while process.poll() is None:
        completed: int = 0
        for index in range(config["nodes"] * config["gpus_per_node"]):
            child: Path = parent_progress.with_name(
                parent_progress.name.removesuffix(".progress") + f".mask_rank{index:02d}.progress.count"
            )
            if child.is_file():
                raw: str = child.read_text()
                done, count = (int(part) for part in raw.split("/"))
                if not 0 <= done <= count:
                    raise ValueError("worker progress count differs")
                completed += done
        report(100.0 * completed / total, progress_total=(completed, total))
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
    if process.returncode:
        log.error("mask workers failed exit_code=%d; allocation retained", process.returncode)
        return process.returncode
    from m721.artifact.completion import main as finalize

    return finalize([
        "--plan-dir", config["plan_dir"], "--expected-plan-sha256", plan_sha,
        "--run-root", config["run_root"], "--output", str(Path(config["run_root"]) / "completion.json"),
        "--candidate-profile", "boundary17", "--staging-token", os.environ["SLURM_JOB_ID"],
        "--log-file", str(log_dir / "completion.log"),
    ])


if __name__ == "__main__":
    raise SystemExit(main())
