#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Render and submit one authenticated M4.9.4 training-epoch job."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
M491_ROOT: Path = REPO_ROOT / "exprs/M4.9.1_model_designs"
M494_ROOT: Path = REPO_ROOT / "exprs/M4.9.4_pretraining"
for import_root in (REPO_ROOT, M491_ROOT, M494_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m494.plan import load_training_plan, TrainingPlan  # noqa: E402
from stove.paths import logs_dir  # noqa: E402
from stove.slurm import (  # noqa: E402
    atomic_write_text,
    render_run_step,
    render_sbatch_header,
    SourceSnapshot,
)

EXPERIMENT: str = "M4.9.4_pretraining"
CONDA_ENV: str = "stove-m41"


def _qos(qos: str, world_size: int) -> str:
    """Resolve the requested queue without exceeding the dev user cap.

    Args:
        qos (str): Explicit queue or ``auto``.
        world_size (int): Total requested GPUs.

    Returns:
        str: Concrete QoS.

    Raises:
        ValueError: Requested queue is unsupported or exceeds dev GPU limits.
    """
    selected: str = qos
    if qos == "auto":
        selected = "h200_high"
        if world_size == 16:
            # Native allocated TRES are totals; per-node GPU requests undercount.
            try:
                completed: subprocess.CompletedProcess[str] = subprocess.run(
                    [
                        "squeue",
                        "--noheader",
                        "--user",
                        str(os.getuid()),
                        "--qos",
                        "h200_dev",
                        "--states",
                        "PENDING,RUNNING,COMPLETING",
                        "--Format=jobid:24,tres-alloc:200",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if not completed.stdout.strip():
                    selected = "h200_dev"
            except (OSError, subprocess.SubprocessError):
                pass  # Failed quota discovery safely falls back to high.
    if selected not in {"h200_dev", "h200_high", "h200_shared"}:
        raise ValueError(
            "training QoS must be auto, h200_dev, h200_high, or h200_shared"
        )
    if selected == "h200_dev" and world_size > 16:
        raise ValueError("h200_dev cannot run more than 16 GPUs per user")
    return selected


def _transport_setup(
    source: SourceSnapshot,
    *,
    nodes: int,
    setup_relative_path: str | None,
    setup_sha256: str | None,
) -> tuple[str, ...]:
    """Return the verified transport setup or fail closed for multi-node jobs.

    Trainer does not configure cluster transport. Compute-node EFA/OFI-NCCL
    availability must be verified and its setup pinned before production
    rendering; a source hash alone cannot establish that the transport works.

    Args:
        source (SourceSnapshot): Authenticated read-only source snapshot.
        nodes (int): Requested node count.
        setup_relative_path (str | None): Snapshot-relative EFA setup file.
        setup_sha256 (str | None): Exact setup-file SHA-256.

    Returns:
        tuple[str, ...]: Runtime transport setup lines.

    Raises:
        RuntimeError: More than one node is requested without pinned EFA setup.
    """
    if nodes == 1:
        return ()
    if setup_relative_path is None or setup_sha256 is None:
        raise RuntimeError(
            "multi-node M4.9.4 requires a source-bound EFA setup file and digest"
        )
    if re.fullmatch(r"[0-9a-f]{64}", setup_sha256) is None:
        raise ValueError("EFA setup digest must be lowercase SHA-256")
    relative: Path = Path(setup_relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("EFA setup path must be snapshot-relative")
    setup: Path = source.path / relative
    if setup.is_symlink() or not setup.is_file():
        raise ValueError("EFA setup must be a regular file in the source snapshot")
    from m491.artifact import file_sha256

    if file_sha256(setup) != setup_sha256:
        raise ValueError("EFA setup file digest differs")
    quoted_setup: str = shlex.quote(str(setup))
    setup_lines: tuple[str, ...] = tuple(setup.read_text(encoding="utf-8").splitlines())
    return (
        f"test \"$(sha256sum {quoted_setup} | cut -d' ' -f1)\" = {setup_sha256}",
        *setup_lines,
    )


def render_train_epoch(
    *,
    plan_path: Path,
    plan_sha256: str,
    stage: int,
    target_epoch: int | None,
    output_root: Path,
    source: SourceSnapshot,
    script_path: Path,
    nodes: int = 2,
    gpus_per_node: int = 8,
    qos: str = "auto",
    walltime: str = "04:00:00",
    efa_setup_relative_path: str | None = None,
    efa_setup_sha256: str | None = None,
) -> Path:
    """Render one immutable-source epoch script without submitting it.

    Args:
        plan_path (Path): External immutable training plan.
        plan_sha256 (str): Expected plan self-digest.
        stage (int): One-based stage.
        target_epoch (int | None): Exact epoch transition; None trains all epochs.
        output_root (Path): External all-stage output root.
        source (SourceSnapshot): Authenticated read-only source snapshot.
        script_path (Path): Controller-local generated script destination.
        nodes (int): H200 node count.
        gpus_per_node (int): GPUs and workers per node.
        qos (str): Explicit QoS or ``auto``.
        walltime (str): SLURM wall time.
        efa_setup_relative_path (str | None): Snapshot-relative EFA setup file.
        efa_setup_sha256 (str | None): Exact EFA setup-file digest.

    Returns:
        Path: Rendered source-bound script.

    Raises:
        RuntimeError: EFA is unavailable for a multi-node request.
        ValueError: Plan, topology, or path identity differs.
    """
    plan: TrainingPlan = load_training_plan(plan_path)
    if plan.plan_sha256 != plan_sha256:
        raise ValueError("training plan digest differs from controller pin")
    if stage not in {1, 2, 3} or (
        target_epoch is not None and not 0 <= target_epoch <= plan.recipe.max_epochs
    ):
        raise ValueError("stage or target epoch is invalid")
    if nodes <= 0 or not 1 <= gpus_per_node <= 8:
        raise ValueError("nodes must be positive and gpus_per_node must be 1-8")
    world_size: int = nodes * gpus_per_node
    if world_size != plan.world_size:
        raise ValueError("SLURM topology differs from the frozen plan world size")
    transport: tuple[str, ...] = _transport_setup(
        source,
        nodes=nodes,
        setup_relative_path=efa_setup_relative_path,
        setup_sha256=efa_setup_sha256,
    )
    if not output_root.is_absolute() or not script_path.is_absolute():
        raise ValueError("output and generated-script paths must be absolute")
    selected_qos: str = _qos(qos, world_size)
    log_root: Path = logs_dir(EXPERIMENT)
    suffix: str = f"_e{target_epoch:03d}" if target_epoch is not None else "_all_epochs"
    model_name: str = plan.design_name.replace("_so400m", "400m")
    job_epoch: str = f"_e{target_epoch:03d}" if target_epoch is not None else ""
    header: str = render_sbatch_header(
        job_name=f"m49_{model_name}_s{stage}{job_epoch}_train",
        qos=selected_qos,
        nodes=nodes,
        ntasks=nodes,
        gres=f"gpu:{gpus_per_node}",
        cpus_per_task=16 * gpus_per_node,
        mem=f"{max(128, 64 * gpus_per_node)}G",
        time=walltime,
        output=str(log_root / f"train_s{stage}{suffix}_%j.out"),
        error=str(log_root / f"train_s{stage}{suffix}_%j.err"),
        trailing_lines=(
            "#SBATCH --ntasks-per-node=1",
            "#SBATCH --requeue",
            "#SBATCH --open-mode=append",
            f"# M494_PLAN_SHA256={plan_sha256}",
            f"# M494_WORLD_SIZE={world_size}",
        ),
    )
    preamble: str = render_run_step(CONDA_ENV, str(source.path), source_snapshot=source)
    command: tuple[str, ...] = (
        "python",
        "exprs/M4.9.4_pretraining/launch_ddp.py",
        "--plan",
        str(plan_path),
        "--plan-sha256",
        plan_sha256,
        "--stage",
        str(stage),
        *(
            ("--target-epoch", str(target_epoch))
            if target_epoch is not None
            else ("--all-epochs",)
        ),
        "--output-root",
        str(output_root),
        "--nodes",
        str(nodes),
        "--gpus-per-node",
        str(gpus_per_node),
    )
    runtime: tuple[str, ...] = (
        *transport,
        "export HF_HUB_OFFLINE=1",
        "export TRANSFORMERS_OFFLINE=1",
        "export TOKENIZERS_PARALLELISM=false",
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "export TORCHDYNAMO_DISABLE=1",
        "export NCCL_DEBUG=INFO",
        "export NCCL_DEBUG_SUBSYS=INIT,NET",
        shlex.join(
            ("python", "exprs/M4.9.4_pretraining/m494/retry.py", "--", *command)
            if target_epoch is None
            else command
        ),
    )
    text: str = (
        "\n\n".join((header, "set -euo pipefail", preamble, "\n".join(runtime))) + "\n"
    )
    script_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(script_path, text)
    return script_path


def render_train_stage(
    *,
    plan_path: Path,
    plan_sha256: str,
    stage: int,
    output_root: Path,
    source: SourceSnapshot,
    script_path: Path,
    nodes: int = 2,
    gpus_per_node: int = 8,
    qos: str = "auto",
    walltime: str = "12:00:00",
    efa_setup_relative_path: str | None = None,
    efa_setup_sha256: str | None = None,
) -> Path:
    """Render one restart-safe all-epoch stage allocation using shared guards.

    Args:
        plan_path (Path): External immutable training plan.
        plan_sha256 (str): Expected plan self-digest.
        stage (int): One-based stage.
        output_root (Path): External all-stage checkpoint root.
        source (SourceSnapshot): Authenticated read-only source snapshot.
        script_path (Path): Generated script destination.
        nodes (int): Node count, default two.
        gpus_per_node (int): Workers per node, default eight.
        qos (str): Explicit queue or auto, which safely discovers dev quota.
        walltime (str): Stage allocation time, default twelve hours.
        efa_setup_relative_path (str | None): Snapshot-relative pinned EFA setup.
        efa_setup_sha256 (str | None): Exact EFA setup digest.

    Returns:
        Path: Rendered source-bound script; nothing is submitted.
    """
    return render_train_epoch(
        plan_path=plan_path,
        plan_sha256=plan_sha256,
        stage=stage,
        target_epoch=None,
        output_root=output_root,
        source=source,
        script_path=script_path,
        nodes=nodes,
        gpus_per_node=gpus_per_node,
        qos=qos,
        walltime=walltime,
        efa_setup_relative_path=efa_setup_relative_path,
        efa_setup_sha256=efa_setup_sha256,
    )


def render_calibration(
    *,
    plan_path: Path,
    plan_sha256: str,
    stage: int,
    output: Path,
    source: SourceSnapshot,
    script_path: Path,
    qos: str = "h200_dev",
    time: str = "02:00:00",
) -> Path:
    """Render one source-authenticated single-GPU calibration job.

    Args:
        plan_path (Path): External immutable draft training plan.
        plan_sha256 (str): Expected plan self-digest.
        stage (int): One-based training stage.
        output (Path): External microbatch-contract destination.
        source (SourceSnapshot): Authenticated read-only source snapshot.
        script_path (Path): Controller-local generated script destination.
        qos (str): Explicit QoS or ``auto``; defaults to ``h200_dev``.
        time (str): SLURM wall time.

    Returns:
        Path: Rendered source-bound script.

    Raises:
        ValueError: Plan, stage, queue, or path identity differs.
    """
    plan: TrainingPlan = load_training_plan(plan_path)
    if plan.plan_sha256 != plan_sha256:
        raise ValueError("training plan digest differs from calibration pin")
    if stage not in {1, 2, 3}:
        raise ValueError("calibration stage must be 1, 2, or 3")
    if not output.is_absolute() or not script_path.is_absolute():
        raise ValueError("calibration output and script paths must be absolute")
    resolved_output: Path = output.resolve()
    if any(
        resolved_output.is_relative_to(root.resolve())
        for root in (source.path, REPO_ROOT)
    ):
        raise ValueError("calibration output must be outside source trees")

    log_root: Path = logs_dir(EXPERIMENT)
    selected_qos: str = _qos(qos, 1)
    header: str = render_sbatch_header(
        job_name=f"m494_cal_{plan.design_name}_s{stage}",
        qos=selected_qos,
        nodes=1,
        ntasks=1,
        gres="gpu:1",
        cpus_per_task=16,
        mem="128G",
        time=time,
        output=str(log_root / f"calibrate_{plan.design_name}_s{stage}_%j.out"),
        error=str(log_root / f"calibrate_{plan.design_name}_s{stage}_%j.err"),
        trailing_lines=(
            "#SBATCH --requeue",
            "#SBATCH --open-mode=append",
            f"# M494_PLAN_SHA256={plan_sha256}",
        ),
    )
    preamble: str = render_run_step(CONDA_ENV, str(source.path), source_snapshot=source)
    command: tuple[str, ...] = (
        "python",
        "exprs/M4.9.4_pretraining/calibrate.py",
        "--plan",
        str(plan_path),
        "--plan-sha256",
        plan_sha256,
        "--stage",
        str(stage),
        "--output",
        str(output),
    )
    runtime: tuple[str, ...] = (
        "export HF_HUB_OFFLINE=1",
        "export TRANSFORMERS_OFFLINE=1",
        "export TOKENIZERS_PARALLELISM=false",
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "export TORCHDYNAMO_DISABLE=1",
        shlex.join(command),
    )
    text: str = (
        "\n\n".join((header, "set -euo pipefail", preamble, "\n".join(runtime))) + "\n"
    )
    script_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(script_path, text)
    return script_path
