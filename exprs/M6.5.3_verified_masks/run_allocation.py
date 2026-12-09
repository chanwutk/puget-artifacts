#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Fan out disjoint M6.5 mask parts inside an existing reusable GPU allocation."""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "M6.5"))
import _bootstrap  # noqa: E402,F401 -- shared experiment bootstrap.
from m634.hash_utils import file_sha256
from m65.artifact import load_plan, read_bound_json
from stove.logging import setup_logger
from stove.paths import logs_dir
from stove.progress import job_ref, report
from stove.slurm import SourceSnapshot, verify_source_snapshot

# Two existing allocations own disjoint 24/16 parts of the same global plans.
WORKERS: int = 40
# Both reserved node shapes have eight H200s; srun binds one GPU per task.
GPUS_PER_NODE: int = 8
# All executed Python files are inside the authenticated source snapshot.
SCRIPT_DIR: Path = Path(__file__).resolve().parent
SOURCE_ROOT: Path = SCRIPT_DIR.parents[1]


def prepare_plans(
    args: argparse.Namespace, snapshot: SourceSnapshot
) -> tuple[tuple[str, Path, str], ...]:
    """Create both global plans or authenticate their original checkpoint on resume.

    Args:
        args (argparse.Namespace): Bound parent, original split inputs, and outputs.
        snapshot (SourceSnapshot): Authenticated executing source identity.

    Returns:
        tuple[tuple[str, Path, str], ...]: Validation then training roots/digests.

    Raises:
        RuntimeError: A published plan belongs to another launch or source.
        subprocess.CalledProcessError: Existing plan preparation fails.
    """
    parent: dict[str, object] = read_bound_json(
        args.parent_prepared, args.parent_prepared_sha256
    )
    plans: list[tuple[str, Path, str]] = []
    for split in ("validation", "train"):
        root: Path = args.output_root / split
        path: Path = root / "plan.json"
        selection_root: Path = getattr(args, f"{split}_selection_root")
        selection_sha256: str = getattr(args, f"{split}_selection_plan_sha256")
        if path.exists():
            # Never reinterpret the teacher checkpoint after a later validation
            # arrives. Resume the original pinned plan, with unchanged inputs.
            payload: dict[str, object] = load_plan(root, file_sha256(path)).payload
            expected: dict[str, object] = {
                "split": split,
                "workers": WORKERS,
                "source_manifest_sha256": snapshot.manifest_sha256,
                "parent_run_plan": {
                    "path": parent["run_plan"],
                    "sha256": parent["run_plan_sha256"],
                },
                "selection_plan": {
                    "path": str(selection_root),
                    "sha256": selection_sha256,
                },
            }
            if any(payload.get(key) != value for key, value in expected.items()):
                raise RuntimeError("existing mask plan differs from allocation inputs")
        else:
            environment: dict[str, str] = dict(os.environ)
            environment["STOVE_PROGRESS_SUFFIX"] = (
                f"{environment.get('STOVE_PROGRESS_SUFFIX', '')}.prepare.{split}"
            )
            subprocess.run(
                (
                    sys.executable,
                    str(SCRIPT_DIR / "prepare.py"),
                    "masks",
                    "--parent-prepared",
                    str(args.parent_prepared),
                    "--parent-prepared-sha256",
                    args.parent_prepared_sha256,
                    "--selection-root",
                    str(selection_root),
                    "--selection-plan-sha256",
                    selection_sha256,
                    "--split",
                    split,
                    "--workers",
                    str(WORKERS),
                    "--output-root",
                    str(root),
                    "--source-manifest",
                    str(snapshot.manifest_path),
                ),
                env=environment,
                check=True,
            )
        plans.append((split, root, file_sha256(path)))
    return tuple(plans)


def step_command(
    args: argparse.Namespace, split: str, root: Path, plan_sha256: str
) -> tuple[str, ...]:
    """Build one explicit one-GPU-per-task phase without submitting another job.

    Args:
        args (argparse.Namespace): Existing allocation topology and part offset.
        split (str): Validation or training phase.
        root (Path): Global mask-plan root for this phase.
        plan_sha256 (str): Exact mask-plan digest.

    Returns:
        tuple[str, ...]: Shell-free srun command over this allocation's GPUs.
    """
    return (
        "srun",
        f"--nodes={args.nodes}",
        f"--ntasks={args.nodes * GPUS_PER_NODE}",
        f"--ntasks-per-node={GPUS_PER_NODE}",
        f"--cpus-per-task={args.cpus_per_task}",
        "--gpus-per-task=1",
        "--gpu-bind=single:1",
        "--cpu-bind=cores",
        "--exact",
        "--kill-on-bad-exit=1",
        sys.executable,
        str(Path(__file__).resolve()),
        "task",
        "--root",
        str(root),
        "--plan-sha256",
        plan_sha256,
        "--split",
        split,
        "--part-offset",
        str(args.part_offset),
        "--part-count",
        str(args.nodes * GPUS_PER_NODE),
        "--cpus-per-task",
        str(args.cpus_per_task),
        "--source-manifest-sha256",
        args.source_manifest_sha256,
    )


def run_task(args: argparse.Namespace) -> int:
    """Run one existing mask worker with its own visible GPU and progress identity.

    Args:
        args (argparse.Namespace): Phase plan and bounded global part assignment.

    Returns:
        int: Existing worker's exit code, propagated to the phase launcher.

    Raises:
        RuntimeError: srun exposes the wrong GPU count or invalid worker rank.
    """
    import torch

    ordinal: int = int(os.environ["SLURM_PROCID"])
    part: int = args.part_offset + ordinal
    if not 0 <= ordinal < args.part_count or not 0 <= part < WORKERS:
        raise RuntimeError("allocation worker rank is outside its global mask parts")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("mask worker must see exactly one srun-bound GPU")
    environment: dict[str, str] = dict(os.environ)
    # These are independent single-GPU programs, not DDP ranks. Preserve the
    # actual rank above, then enable each child's own progress writer/GPU zero.
    suffix: str = environment.get("STOVE_PROGRESS_SUFFIX", "")
    environment.update(
        RANK="0",
        LOCAL_RANK="0",
        SLURM_PROCID="0",
        OMP_NUM_THREADS=str(args.cpus_per_task),
        MKL_NUM_THREADS=str(args.cpus_per_task),
        STOVE_PROGRESS_SUFFIX=f"{suffix}.{args.split}.part{part:03d}",
    )
    with tempfile.TemporaryDirectory(
        prefix=f"m653_part{part:03d}_", dir=os.environ.get("SLURM_TMPDIR")
    ) as staging:
        return subprocess.run(
            (
                sys.executable,
                str(SCRIPT_DIR / "run.py"),
                "worker",
                "--root",
                str(args.root),
                "--plan-sha256",
                args.plan_sha256,
                "--part-id",
                str(part),
                "--staging-root",
                staging,
            ),
            env=environment,
            check=False,
        ).returncode


def main(argv: Sequence[str] | None = None) -> int:
    """Prepare shared plans and execute validation then train without finalizing early.

    Args:
        argv (Sequence[str] | None): Explicit arguments, otherwise process argv.

    Returns:
        int: First failed phase's code, or zero after both phases complete.

    Raises:
        RuntimeError: Source identity or existing allocation topology differs.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    commands: argparse._SubParsersAction[argparse.ArgumentParser] = (
        parser.add_subparsers(dest="command", required=True)
    )
    launch: argparse.ArgumentParser = commands.add_parser("launch")
    launch.add_argument("--parent-prepared", type=Path, required=True)
    launch.add_argument("--parent-prepared-sha256", required=True)
    for split in ("train", "validation"):
        launch.add_argument(f"--{split}-selection-root", type=Path, required=True)
        launch.add_argument(f"--{split}-selection-plan-sha256", required=True)
    launch.add_argument("--output-root", type=Path, required=True)
    launch.add_argument("--nodes", type=int, required=True)
    task: argparse.ArgumentParser = commands.add_parser("task")
    task.add_argument("--root", type=Path, required=True)
    task.add_argument("--plan-sha256", required=True)
    task.add_argument("--split", choices=("validation", "train"), required=True)
    task.add_argument("--part-count", type=int, required=True)
    for child in (launch, task):
        child.add_argument("--part-offset", type=int, required=True)
        child.add_argument("--cpus-per-task", type=int, required=True)
        child.add_argument("--source-manifest-sha256", required=True)
    args: argparse.Namespace = parser.parse_args(argv)
    snapshot: SourceSnapshot = verify_source_snapshot(
        SOURCE_ROOT,
        expected_manifest_sha256=args.source_manifest_sha256,
        verify_contents=False,
    )
    if args.command == "task":
        return run_task(args)
    if (
        args.nodes not in (2, 3)
        or args.part_offset != (0 if args.nodes == 3 else 24)
        or args.cpus_per_task < 1
        or int(os.environ["SLURM_NNODES"]) != args.nodes
    ):
        raise RuntimeError("mask allocation must own disjoint 24/16-GPU global parts")
    log_file: Path = logs_dir("M6.5.3_verified_masks") / f"allocation_{job_ref()}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = setup_logger("m65_allocation", log_file, mode="a")
    report(0.0)
    plans: tuple[tuple[str, Path, str], ...] = prepare_plans(args, snapshot)
    # Preparation reports completion for its own short operation. Reset before
    # GPU work, then weight completed phases by global example counts. Exact
    # assigned-row progress remains in each independent part's progress file.
    weights: tuple[int, ...] = tuple(
        len(cast(list[str], read_bound_json(root / "plan.json", digest)["example_ids"]))
        for _, root, digest in plans
    )
    completed: int = 0
    report(0.0)
    for (split, root, digest), weight in zip(plans, weights, strict=True):
        logger.info(
            "starting split=%s parts=%d..%d root=%s",
            split,
            args.part_offset,
            args.part_offset + args.nodes * GPUS_PER_NODE - 1,
            root,
        )
        code: int = subprocess.run(
            step_command(args, split, root, digest), check=False
        ).returncode
        if code:
            logger.error("failed split=%s exit=%d", split, code)
            return code
        completed += weight
        report(100.0 * completed / sum(weights))
        logger.info("completed split=%s", split)
    # The other allocation still owns remaining parts: finalization is a
    # separate thin operation only after all forty global workers finish.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
