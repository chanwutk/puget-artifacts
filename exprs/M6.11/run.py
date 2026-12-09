#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run authenticated M6.11 training inside an existing allocation.

The allocation controller owns SLURM lifetime. This entrypoint only launches
DDP and delegates optimization, device placement and full-state resume to HF.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
import os
import socket
import subprocess
import sys
from collections.abc import Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import cast, TYPE_CHECKING

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "exprs/M6.5"))
import m65  # noqa: E402,F401 -- exposes existing shared experiment packages.
import torch  # noqa: E402
from m634.json_utils import canonical_json  # noqa: E402
from m634.loss import ClassMass  # noqa: E402
from m65.artifact import binding, read_bound_json  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report  # noqa: E402
from stove.slurm import atomic_write_text, verify_source_snapshot  # noqa: E402
from transformers import TrainingArguments  # noqa: E402

if TYPE_CHECKING:
    from data import TemporalDataset


def _module(path: Path, name: str) -> ModuleType:
    """Import standalone experiment files without generic train/prepare collisions.

    Args:
        path (Path): Python source file in the authenticated checkout.
        name (str): Unique module name for this entrypoint.
    Returns:
        ModuleType: Loaded sibling or shared experiment module.
    Raises:
        ImportError: The requested file cannot be loaded as Python source.
    """
    spec: ModuleSpec | None = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _geometry(
    plan: dict[str, object], *, smoke_steps: int, distributed: bool
) -> dict[str, int]:
    """Keep batch48 in production and isolate optional single-GPU smoke work.

    Args:
        plan (dict[str, object]): Authenticated production run plan.
        smoke_steps (int): Positive only for isolated smoke output.
        distributed (bool): Whether this process is the allocation-level launcher.
    Returns:
        dict[str, int]: Three-node production geometry or single-rank smoke geometry.
    """
    if smoke_steps and not distributed and os.environ.get("WORLD_SIZE", "1") == "1":
        return {
            "nodes": 1,
            "gpus_per_node": 1,
            "world_size": 1,
            "microbatch_per_rank": 1,
            "gradient_accumulation": 1,
            "effective_batch": 1,
        }
    return cast(dict[str, int], plan["geometry"])


def _launch(
    plan: dict[str, object], args: argparse.Namespace, geometry: dict[str, int]
) -> int:
    """Start one torchrun agent per allocated node and propagate its exit status.

    Args:
        plan (dict[str, object]): Authenticated run metadata.
        args (argparse.Namespace): Plan identity and optional smoke step count.
        geometry (dict[str, int]): Expected SLURM nodes and local workers.
    Returns:
        int: Child workload status; the enclosing allocation stays controller-owned.
    Raises:
        RuntimeError: The existing allocation has a different node count.
    """
    del plan
    if int(os.environ["SLURM_NNODES"]) != geometry["nodes"]:
        raise RuntimeError("allocated nodes differ from the M6.11 plan")
    job_id: str = os.environ["SLURM_JOB_ID"]
    launcher: ModuleType = _module(
        REPO_ROOT / "exprs/M6.3.4_relevance_training/launch_ddp.py",
        "m611_ddp_launcher",
    )
    command: list[str] = list(
        launcher.distributed_command(
            nodes=geometry["nodes"],
            gpus_per_node=geometry["gpus_per_node"],
            rendezvous_endpoint=f"{socket.gethostname()}:{10_000 + int(job_id) % 50_000}",
            job_id=job_id,
            train_args=(
                "--plan",
                str(args.plan),
                "--plan-sha256",
                args.plan_sha256,
                "--smoke-steps",
                str(args.smoke_steps),
            ),
        )
    )
    command[command.index("exprs/M6.3.4_relevance_training/train.py")] = (
        "exprs/M6.11/run.py"
    )
    index: int = command.index("torchrun")
    command[index : index + 1] = [sys.executable, "-m", "torch.distributed.run"]
    return subprocess.run(command, check=False).returncode


def _train(
    plan: dict[str, object], args: argparse.Namespace, geometry: dict[str, int]
) -> int:
    """Load raw Muse supervision and reuse the existing HF temporal-only runner.

    Args:
        plan (dict[str, object]): Source, cache, class-mass and recipe bindings.
        args (argparse.Namespace): Authenticated plan identity and smoke step count.
        geometry (dict[str, int]): Expected runtime topology and accumulation.
    Returns:
        int: Zero after full training or an isolated smoke.
    Raises:
        RuntimeError: CUDA/Flash, label masses, completion or checkpoint identity differs.
    """
    shared: ModuleType = _module(
        REPO_ROOT / "exprs/M6.3.4_relevance_training/train.py", "m611_shared_training"
    )
    output_dir: Path = Path(cast(str, plan["output_dir"]))
    identity: str = args.plan_sha256
    if args.smoke_steps:
        identity = hashlib.sha256(
            canonical_json(
                {
                    "plan_sha256": identity,
                    "smoke_steps": args.smoke_steps,
                    "world_size": geometry["world_size"],
                }
            ).encode()
        ).hexdigest()
        output_dir /= f"gpu_smoke_{args.smoke_steps}_ws{geometry['world_size']}"
    if shared._skip_completed_training(output_dir, run_plan_sha256=identity):
        report(100.0)
        return 0
    if os.environ.get("STOVE_ENFORCE_FA", "1") != "1":
        raise RuntimeError("M6.11 training requires Flash attention enforcement")
    shared._require_distributed_cuda_device(
        expected_world_size=geometry["world_size"],
        expected_nodes=geometry["nodes"],
        expected_gpus_per_node=geometry["gpus_per_node"],
    )
    prepare: ModuleType = _module(
        Path(__file__).with_name("prepare.py"), "m611_prepare"
    )
    training: ModuleType = prepare.training
    dataset: TemporalDataset = prepare.load_temporal_dataset(plan, "train")
    declared: dict[str, float] = cast(
        dict[str, dict[str, float]], plan["class_masses"]
    )["temporal"]
    mass: ClassMass = dataset.class_mass()
    actual: dict[str, float] = {
        "positive": mass.positive,
        "negative": mass.negative,
        "pos_weight": mass.pos_weight,
    }
    if any(
        not math.isclose(actual[key], declared[key], rel_tol=1e-10, abs_tol=1e-8)
        for key in actual
    ):
        raise RuntimeError("M6.11 class weights differ from the selected frame labels")
    export: dict[str, object] = binding(plan, "source_export")
    module_type: type[torch.nn.Module] = (
        training.CachedTemporalTrainingModule
        if "summary_cache" in plan
        else training.TemporalTrainingModule
    )
    model_arguments: dict[str, object] = (
        {"checkpoint": binding(plan, "checkpoint")} if "checkpoint" in plan else {}
    )
    module: torch.nn.Module = module_type(
        training.build_model(
            Path(cast(str, export["path"])),
            expected_contract_sha256=cast(str, export["contract_sha256"]),
            pooling=plan["pooling"],
            seed=plan["seed"],
            **model_arguments,
        ),
        pos_weight=declared["pos_weight"],
    )
    recipe: dict[str, float] = cast(dict[str, float], plan["training"])
    arguments: TrainingArguments = training.training_arguments(
        output_dir,
        gradient_accumulation_steps=geometry["gradient_accumulation"],
        learning_rate=recipe["learning_rate"],
        epochs=recipe["epochs"],
        warmup_ratio=recipe["warmup_ratio"],
        seed=plan["seed"],
    )
    if args.smoke_steps:
        arguments.max_steps = args.smoke_steps
        arguments.logging_nan_inf_filter = False
    trainer, callback = training.build_trainer(
        module, dataset, arguments, run_plan_sha256=identity
    )
    callback.validation_ready = not bool(args.smoke_steps)
    if trainer.is_world_process_zero():
        output_dir.mkdir(parents=True, exist_ok=True)
        setup_logger("m611.train", output_dir / "train.log", mode="a").info(
            "%s pooling=%s samples=%d world_size=%d effective_batch=%d",
            plan["model_version"],
            plan["pooling"],
            len(dataset),
            geometry["world_size"],
            geometry["effective_batch"],
        )
    training.run_training(trainer, callback)
    if args.smoke_steps and any(
        not math.isfinite(float(row["loss"]))
        for row in trainer.state.log_history
        if "loss" in row
    ):
        raise RuntimeError("M6.11 GPU smoke produced non-finite loss")
    if (
        trainer.is_world_process_zero()
        and trainer.state.global_step >= trainer.state.max_steps
    ):
        atomic_write_text(
            output_dir / "training_complete.json",
            canonical_json(
                {
                    "schema_version": "m634-training-complete-v1",
                    "run_plan_sha256": identity,
                    "global_step": trainer.state.global_step,
                    "max_steps": trainer.state.max_steps,
                }
            )
            + "\n",
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Authenticate before launching DDP or entering a GPU training worker.

    Args:
        argv (Sequence[str] | None): Explicit CLI arguments, otherwise process argv.
    Returns:
        int: Workload exit status; never submits or modifies a SLURM allocation.
    Raises:
        RuntimeError: Plan, executing snapshot or requested environment differs.
        ValueError: The isolated smoke step count is negative.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=0)
    args: argparse.Namespace = parser.parse_args(argv)
    if args.smoke_steps < 0:
        raise ValueError("smoke steps must be nonnegative")
    plan: dict[str, object] = read_bound_json(args.plan, args.plan_sha256)
    prepare: ModuleType = _module(
        Path(__file__).with_name("prepare.py"), "m611_prepare"
    )
    prepare.verify_training_plan(plan)
    execution: dict[str, object] = binding(plan, "execution_source")
    if Path(cast(str, execution["path"])).resolve() != REPO_ROOT:
        raise RuntimeError("M6.11 must execute from its declared source snapshot")
    verify_source_snapshot(
        REPO_ROOT,
        expected_manifest_sha256=cast(str, execution["sha256"]),
        verify_contents=False,
    )
    geometry: dict[str, int] = _geometry(
        plan, smoke_steps=args.smoke_steps, distributed=args.distributed
    )
    return (
        _launch(plan, args, geometry)
        if args.distributed
        else _train(plan, args, geometry)
    )


if __name__ == "__main__":
    raise SystemExit(main())
