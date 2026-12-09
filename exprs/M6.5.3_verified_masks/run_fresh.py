# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run compact fresh mask plans on isolated GPUs of an existing allocation."""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import cast

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "exprs/M6.5"))
import _bootstrap  # noqa: E402,F401 -- neighboring package setup.
from m634.features import FrozenFeatures, FrozenFeatureStore
from m634.publication import publish_create_only_json
from m65.artifact import finalize, load_feature_store, read_bound_json
from m65.fresh import execute_fresh, FreshPlan, load_fresh_plan
from stove.logging import setup_logger
from stove.paths import logs_dir, progress_dir
from stove.progress import job_ref, report
from stove.slurm import verify_source_snapshot


def cached_features(
    plan: FreshPlan, part: int
) -> (
    Callable[[str, FrozenFeatures | None], tuple[FrozenFeatures, FrozenFeatures]] | None
):
    """Route a worker's inputs to the original authenticated cache origins.

    Args:
        plan (FreshPlan): Mask plan with an optional pinned feature inventory.
        part (int): Independent worker assignment.
    Returns:
        Callable | None: Vision/text prefix reader, or raw-video prefix mode.
    """
    if plan.payload.get("self_calibration") is True:
        return None
    inventory: dict[str, str] | None = cast(
        dict[str, str] | None, plan.payload.get("feature_inventory")
    )
    if inventory is None:
        return None
    payload: dict[str, object] = read_bound_json(
        Path(inventory["path"]), inventory["sha256"]
    )
    selected: set[str] = {row.example_id for row in plan.worker_rows(part)}
    stores: dict[tuple[str, str], FrozenFeatureStore] = {}
    routes: dict[str, tuple[FrozenFeatureStore, FrozenFeatureStore]] = {}
    for example in cast(list[dict[str, object]], payload["examples"]):
        identity: str = cast(dict[str, str], example["row"])["example_id"]
        if identity not in selected:
            continue
        source: dict[str, object] = cast(dict[str, object], example["cache_source"])
        pair: list[FrozenFeatureStore] = []
        for kind in ("vision", "text"):
            key: tuple[str, str] = (
                kind,
                cast(dict[str, str], source[f"{kind}_cache"])["sha256"],
            )
            if key not in stores:
                stores[key] = load_feature_store(source, kind)
            pair.append(stores[key])
        routes[identity] = (pair[0], pair[1])
    if set(routes) != selected:
        raise RuntimeError("mask inputs lack complete original feature-cache coverage")

    def get(
        identity: str, previous_vision: FrozenFeatures | None = None
    ) -> tuple[FrozenFeatures, FrozenFeatures]:
        """Read unchanged frozen prefixes for one geometry-specific example.

        Args:
            identity (str): Bound example ID.
            previous_vision (FrozenFeatures | None): Already-loaded same-video geometry.
        Returns:
            tuple[FrozenFeatures, FrozenFeatures]: Vision and text prefixes.
        """
        vision, text = routes[identity]
        return (
            vision.get(identity) if previous_vision is None else previous_vision,
            text.get(identity),
        )

    return get


def step_command(
    root: Path, digest: str, source_sha: str, nodes: int, cpus: int, offset: int = 0
) -> list[str]:
    """Build one exact allocation-local, one-GPU-per-worker phase.

    Args:
        root (Path): Compact fresh plan root.
        digest (str): Exact plan digest.
        source_sha (str): Authenticated executing source identity.
        nodes (int): Existing allocated nodes, each with eight H200 GPUs.
        cpus (int): CPUs per independent worker.
        offset (int): First global assignment owned by this allocation.
    Returns:
        list[str]: Explicit srun argv, never another sbatch submission.
    """
    return [
        "srun",
        f"--nodes={nodes}",
        f"--ntasks={nodes * 8}",
        "--ntasks-per-node=8",
        f"--cpus-per-task={cpus}",
        "--gpus-per-task=1",
        "--gpu-bind=single:1",
        "--cpu-bind=cores",
        "--exact",
        "--kill-on-bad-exit=1",
        sys.executable,
        str(Path(__file__).resolve()),
        "worker",
        "--root",
        str(root),
        "--plan-sha256",
        digest,
        "--source-manifest-sha256",
        source_sha,
        "--cpus-per-task",
        str(cpus),
        "--worker-offset",
        str(offset),
    ]


def main() -> int:
    """Run assigned workers or sequential fresh splits, preserving the allocation.

    Returns:
        int: Workload status; never terminates the persistent controller.
    Raises:
        RuntimeError: Source, GPU isolation or existing node topology differs.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("launch", "worker", "finalize"))
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--plan-sha256", action="append", required=True)
    parser.add_argument("--plan-file", type=Path, action="append")
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--nodes", type=int, default=3)
    parser.add_argument("--cpus-per-task", type=int, default=8)
    parser.add_argument("--worker-offset", type=int, default=0)
    args: argparse.Namespace = parser.parse_args()
    if len(args.root) != len(args.plan_sha256):
        parser.error("each root requires one exact plan digest")
    if args.worker_offset < 0:
        parser.error("worker offset must be nonnegative")
    verify_source_snapshot(
        ROOT,
        expected_manifest_sha256=args.source_manifest_sha256,
        verify_contents=False,
    )
    if args.plan_file is not None:
        if args.command != "launch" or len(args.plan_file) != len(args.root):
            parser.error("home control files require one file per launch root")
        for control, root, digest in zip(
            args.plan_file, args.root, args.plan_sha256, strict=True
        ):
            payload: dict[str, object] = read_bound_json(control, digest)
            if payload["source_manifest_sha256"] != args.source_manifest_sha256:
                raise RuntimeError("prepared fresh plan source differs")
            publish_create_only_json(
                root / "plan.json", payload, label="fresh mask plan"
            )
    if args.command == "worker":
        import torch

        part: int = int(os.environ["SLURM_PROCID"]) + args.worker_offset
        if len(args.root) != 1 or torch.cuda.device_count() != 1:
            raise RuntimeError("fresh worker requires one plan and one isolated GPU")
        prefix: str = os.environ.get("STOVE_PROGRESS_SUFFIX", "")
        os.environ.update(
            RANK="0",
            LOCAL_RANK="0",
            SLURM_PROCID="0",
            OMP_NUM_THREADS=str(args.cpus_per_task),
            MKL_NUM_THREADS=str(args.cpus_per_task),
            STOVE_PROGRESS_SUFFIX=f"{prefix}.fresh.part{part:03d}",
        )
        plan: FreshPlan = load_fresh_plan(args.root[0], args.plan_sha256[0])
        log_path: Path = logs_dir("M6.5.3_verified_masks") / f"fresh_{job_ref()}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger: logging.Logger = setup_logger("m65.fresh", log_path, mode="a")
        with tempfile.TemporaryDirectory(
            prefix="m65_fresh_worker_", dir=os.environ.get("SLURM_TMPDIR")
        ) as staging:
            execute_fresh(
                plan,
                part,
                torch.device("cuda", 0),
                Path(staging),
                logger,
                get_features=cached_features(plan, part),
            )
        return 0
    if args.command == "launch" and int(os.environ["SLURM_NNODES"]) != args.nodes:
        raise RuntimeError("fresh launcher must use the existing allocation topology")
    plans: list[FreshPlan] = [
        load_fresh_plan(root, digest)
        for root, digest in zip(args.root, args.plan_sha256, strict=True)
    ]
    counts: list[int] = [
        (
            sum(
                args.worker_offset <= row.part_id < args.worker_offset + args.nodes * 8
                for row in plan.rows
            )
            if args.command == "launch"
            else len(plan.rows)
        )
        for plan in plans
    ]
    total: int = sum(counts)
    completed: int = 0
    report(0, progress_total=(0, total))
    for number, (root, digest) in enumerate(
        zip(args.root, args.plan_sha256, strict=True)
    ):
        plan = plans[number]
        if args.command == "launch":
            if args.worker_offset + args.nodes * 8 > plan.payload["workers"]:
                raise RuntimeError("fresh plan assignment differs from allocated GPUs")
            environment: dict[str, str] = dict(os.environ)
            for key in (
                "SLURM_OVERLAP",
                "SLURM_OVERCOMMIT",
                "SLURM_GPUS_PER_NODE",
                "SLURM_GPUS",
                "SLURM_TRES_PER_NODE",
                "SLURM_TRES_PER_TASK",
                "SLURM_GRES",
                "SLURM_STEP_GRES",
                "CUDA_VISIBLE_DEVICES",
                "PYTHONPATH",
            ):
                environment.pop(key, None)
            environment["STOVE_PROGRESS_SUFFIX"] = (
                f"{environment.get('STOVE_PROGRESS_SUFFIX', '')}.split{number}"
            )
            process: subprocess.Popen[bytes] = subprocess.Popen(
                step_command(
                    root,
                    digest,
                    args.source_manifest_sha256,
                    args.nodes,
                    args.cpus_per_task,
                    args.worker_offset,
                ),
                env=environment,
            )
            while True:
                try:
                    code: int = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    done: int = 0
                    for part in range(
                        args.worker_offset, args.worker_offset + args.nodes * 8
                    ):
                        count: Path = progress_dir() / (
                            f"{job_ref()}.split{number}.fresh.part{part:03d}"
                            ".progress.count"
                        )
                        if count.is_file():
                            done += int(count.read_text().split("/", 1)[0])
                    report(
                        100 * (completed + done) / total,
                        progress_total=(completed + done, total),
                    )
            if code:
                return code
        # Split allocations finish their own assignments independently. Run the
        # existing finalize command once both portions finish; no cross-job gate.
        if args.command == "finalize" or plan.payload["workers"] == args.nodes * 8:
            finalize(plan)
        completed += counts[number]
        report(
            100 * completed / total,
            progress_total=(completed, total),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
