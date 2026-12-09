#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Launch one M4.9.4 torchrun agent per allocated SLURM node."""

from __future__ import annotations

import argparse
import logging
import os
import socket
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path


def distributed_command(
    *,
    nodes: int,
    gpus_per_node: int,
    rendezvous_endpoint: str,
    job_id: str,
    plan: Path,
    stage: int,
    target_epoch: int | None = None,
    all_epochs: bool = False,
    output_root: Path,
    plan_sha256: str | None = None,
) -> tuple[str, ...]:
    """Build the shell-free srun/torchrun command.

    Args:
        nodes (int): Allocated nodes and torchrun agents.
        gpus_per_node (int): Workers per agent.
        rendezvous_endpoint (str): Rank-zero ``host:port`` endpoint.
        job_id (str): Numeric rendezvous identity.
        plan (Path): Frozen training plan.
        stage (int): One-based stage.
        target_epoch (int | None): Exact epoch transition, unless all_epochs.
        all_epochs (bool): Train all remaining epochs in this allocation.
        output_root (Path): External all-stage output root.
        plan_sha256 (str | None): Optional queued-job plan identity.

    Returns:
        tuple[str, ...]: Complete scheduler command.
    """
    if nodes <= 0 or not 1 <= gpus_per_node <= 8:
        raise ValueError("nodes must be positive and gpus_per_node must be 1-8")
    if not job_id.isdecimal() or not rendezvous_endpoint:
        raise ValueError("job ID and rendezvous endpoint must be valid")
    if all_epochs == (target_epoch is not None):
        raise ValueError("exactly one of all_epochs and target_epoch is required")
    worker_parts: list[str] = [
        sys.executable,
        (
            "exprs/M4.9.4_pretraining/train_stage.py"
            if all_epochs
            else "exprs/M4.9.4_pretraining/train_epoch.py"
        ),
        "--plan",
        str(plan),
    ]
    if plan_sha256 is not None:
        worker_parts.extend(("--plan-sha256", plan_sha256))
    worker_parts.extend(
        (
            "--stage",
            str(stage),
            "--output-root",
            str(output_root),
        )
    )
    if target_epoch is not None:
        worker_parts.extend(("--target-epoch", str(target_epoch)))
    worker: tuple[str, ...] = tuple(worker_parts)
    return (
        "srun",
        f"--nodes={nodes}",
        f"--ntasks={nodes}",
        "--ntasks-per-node=1",
        "--kill-on-bad-exit=1",
        "torchrun",
        f"--nnodes={nodes}",
        f"--nproc-per-node={gpus_per_node}",
        "--max-restarts=0",
        "--rdzv-backend=c10d",
        f"--rdzv-id={job_id}",
        f"--rdzv-endpoint={rendezvous_endpoint}",
        "--no-python",
        *worker,
    )


def _parser() -> argparse.ArgumentParser:
    """Build allocation-internal launcher arguments.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    mode: argparse._MutuallyExclusiveGroup = parser.add_mutually_exclusive_group(
        required=True
    )
    mode.add_argument("--target-epoch", type=int)
    mode.add_argument("--all-epochs", action="store_true")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--gpus-per-node", type=int, required=True)
    return parser


def run(args: argparse.Namespace) -> int:
    """Validate the allocation and execute one distributed transition.

    Args:
        args (argparse.Namespace): Parsed launcher arguments.

    Returns:
        int: Scheduler step exit status.
    """
    nodes: int = args.nodes
    allocated_nodes: str = os.environ.get("SLURM_NNODES", "")
    if allocated_nodes != str(nodes):
        raise RuntimeError("allocated node count differs from launcher request")
    job_id: str = os.environ.get("SLURM_JOB_ID", "")
    if not job_id.isdecimal():
        raise RuntimeError("distributed launch requires numeric SLURM_JOB_ID")
    master_host: str = socket.gethostname().strip()
    if not master_host:
        raise RuntimeError("launch node has no hostname")
    command: tuple[str, ...] = distributed_command(
        nodes=nodes,
        gpus_per_node=args.gpus_per_node,
        rendezvous_endpoint=f"{master_host}:{10_000 + int(job_id) % 50_000}",
        job_id=job_id,
        plan=args.plan.resolve(strict=True),
        plan_sha256=args.plan_sha256,
        stage=args.stage,
        target_epoch=args.target_epoch,
        all_epochs=args.all_epochs,
        output_root=args.output_root.resolve(strict=False),
    )
    completed: subprocess.CompletedProcess[bytes] = subprocess.run(command, check=False)
    return int(completed.returncode)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and launch training.

    Args:
        argv (Sequence[str] | None): Optional explicit arguments.

    Returns:
        int: Scheduler step exit status.
    """
    logging.basicConfig(level=logging.INFO)
    return run(_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
