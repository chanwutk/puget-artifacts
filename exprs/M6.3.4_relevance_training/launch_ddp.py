#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Launch one torchrun worker group per SLURM node through c10d rendezvous."""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import _bootstrap  # noqa: F401  # Adds the repository root for direct execution.


def accumulation_steps(nodes: int, gpus_per_node: int, microbatch: int) -> int:
    """Derive integral accumulation for frozen effective batch 32.

    Args:
        nodes (int): Positive SLURM node count.
        gpus_per_node (int): GPUs per node, capped by the eight-GPU node shape.
        microbatch (int): Positive per-rank microbatch.

    Returns:
        int: Integral gradient-accumulation count.

    Raises:
        ValueError: Topology is invalid or cannot yield effective batch 32.
    """
    denominator: int = nodes * gpus_per_node * microbatch
    if nodes <= 0 or not 1 <= gpus_per_node <= 8 or microbatch <= 0 or 32 % denominator:
        raise ValueError("DDP topology does not yield integral effective batch 32")
    return 32 // denominator


def distributed_command(
    *,
    nodes: int,
    gpus_per_node: int,
    rendezvous_endpoint: str,
    job_id: str,
    train_args: Sequence[str],
) -> tuple[str, ...]:
    """Build one shell-free allocation-level srun/torchrun command.

    Args:
        nodes (int): Allocated node count and number of torchrun agents.
        gpus_per_node (int): Workers started by each agent, capped at eight.
        rendezvous_endpoint (str): Rank-zero ``host:port`` endpoint.
        job_id (str): Numeric SLURM job and rendezvous identity.
        train_args (Sequence[str]): Arguments forwarded to ``train.py``.

    Returns:
        tuple[str, ...]: Complete scheduler command without a nested shell.

    Raises:
        ValueError: Topology, endpoint, or job identity is invalid.
    """
    if nodes <= 0 or not 1 <= gpus_per_node <= 8:
        raise ValueError("DDP topology is invalid")
    if not job_id.isdecimal() or not rendezvous_endpoint:
        raise ValueError("DDP rendezvous identity is invalid")
    worker: tuple[str, ...] = (
        sys.executable,
        "exprs/M6.3.4_relevance_training/train.py",
        *train_args,
    )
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


def main(argv: Sequence[str] | None = None) -> int:
    """Validate the allocation and launch one torchrun agent per node.

    Args:
        argv (Sequence[str] | None): Optional argument vector.

    Returns:
        int: Allocation-level scheduler step exit status.

    Raises:
        RuntimeError: Allocation, run-plan, or requested topology differs.
        ValueError: Requested topology or rendezvous identity is invalid.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--gpus-per-node", type=int, required=True)
    parser.add_argument("train_args", nargs=argparse.REMAINDER)
    args: argparse.Namespace = parser.parse_args(argv)
    if int(os.environ["SLURM_NNODES"]) != args.nodes:
        raise RuntimeError("allocated SLURM nodes differ from authenticated topology")
    forwarded: list[str] = (
        args.train_args[1:] if args.train_args[:1] == ["--"] else args.train_args
    )
    try:
        plan_path: Path = Path(forwarded[forwarded.index("--run-plan") + 1])
        plan_value: object = json.loads(plan_path.read_text(encoding="utf-8"))
        geometry: object = (
            plan_value.get("geometry") if isinstance(plan_value, dict) else None
        )
    except (ValueError, IndexError, OSError, json.JSONDecodeError) as error:
        raise RuntimeError("torchrun launch requires a readable run plan") from error
    if (
        not isinstance(geometry, dict)
        or geometry.get("nodes") != args.nodes
        or geometry.get("gpus_per_node") != args.gpus_per_node
        or geometry.get("world_size") != args.nodes * args.gpus_per_node
    ):
        raise RuntimeError("launcher topology differs from authenticated run plan")
    job_id: str = os.environ.get("SLURM_JOB_ID", "")
    if not job_id.isdecimal():
        raise RuntimeError("distributed launch requires a numeric SLURM job ID")
    host: str = socket.gethostname().strip()
    if not host:
        raise RuntimeError("the SLURM launch node has no hostname")
    command: tuple[str, ...] = distributed_command(
        nodes=args.nodes,
        gpus_per_node=args.gpus_per_node,
        rendezvous_endpoint=f"{host}:{10_000 + int(job_id) % 50_000}",
        job_id=job_id,
        train_args=forwarded,
    )
    logging.getLogger("m634.launch_ddp").info(
        "launching nodes=%d gpus_per_node=%d world_size=%d",
        args.nodes,
        args.gpus_per_node,
        args.nodes * args.gpus_per_node,
    )
    completed: subprocess.CompletedProcess[bytes] = subprocess.run(
        command,
        check=False,
    )
    return int(completed.returncode)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    raise SystemExit(main())
