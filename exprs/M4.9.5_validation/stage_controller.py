#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Launch long stages with independent validation, AP gates, and benchmarks."""

from __future__ import annotations

import argparse
import logging
import os
import re
import runpy
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import cast, Literal

HERE: Path = Path(__file__).resolve().parent
ROOT: Path = HERE.parents[1]
for dependency in (
    ROOT,
    HERE,
    ROOT / "exprs/M4.9.1_model_designs",
    ROOT / "exprs/M4.9.4_pretraining",
):
    if str(dependency) not in sys.path:
        sys.path.insert(0, str(dependency))

from m491.artifact import (  # noqa: E402
    file_sha256,
    load_authenticated_json,
    publish_json,
    write_json,
)
from m494.plan import load_training_plan, TrainingPlan  # noqa: E402
from m495.contract import (  # noqa: E402
    authenticate_selection_payload,
    load_result,
    load_selection,
    ValidationResult,
)
from m495.controller import (  # noqa: E402
    _checkpoint_ready,
    contiguous_results,
    finalize_selection,
    StageLayout,
)
from m495.jobs import render_validation_finalizer, render_validation_shard  # noqa: E402
from m495.plan import load_plan, ValidationPlan  # noqa: E402
from m495.selection import select_prefix, SelectionState  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.paths import logs_dir, progress_dir, results_dir  # noqa: E402
from stove.progress import report  # noqa: E402
from stove.slurm import (  # noqa: E402
    atomic_write_text,
    AuthenticatedScriptBatch,
    DirectoryBootstrap,
    preflight_authenticated_scripts,
    prepare_source_snapshot,
    render_directory_bootstrap,
    render_run_step,
    render_sbatch_header,
    SourceSnapshot,
    submission_bookkeeping_lock,
    verify_source_snapshot,
)

# Reuse the receipt/intent implementation without importing a generic module name.
LEGACY: dict[str, object] = runpy.run_path(
    str(HERE / "controller.py"), run_name="m495_epoch_compatibility"
)
register_job: Callable[..., str] = cast(Callable[..., str], LEGACY["register_job"])
job_record: Callable[[Path, str], dict[str, object]] = cast(
    Callable[[Path, str], dict[str, object]], LEGACY["_job_record"]
)
fail_on_failed_jobs: Callable[[tuple[str, ...]], None] = cast(
    Callable[[tuple[str, ...]], None], LEGACY["_fail_on_failed_jobs"]
)
authenticate_calibrations: Callable[[TrainingPlan], None] = cast(
    Callable[[TrainingPlan], None], LEGACY["authenticate_calibrations"]
)
# Terminal states distinguish an intentional early-stop cancellation from failure.
FAILED_STATES: frozenset[str] = frozenset(cast(set[str], LEGACY["FAILURE_STATES"]))
LAUNCH_SCHEMA: str = "m495-stage-role-launch-v1"
STOP_SCHEMA: str = "m495-stage-stop-v1"
# Allocation grouping changes execution, not the immutable logical shard plan.
DISPATCH_SCHEMA: str = "m495-epoch-dispatch-v1"


def layout(
    args: argparse.Namespace, plan: TrainingPlan, validation: ValidationPlan
) -> StageLayout:
    """Resolve the active stage's immutable checkpoint/result boundaries.

    Args:
        args (argparse.Namespace): Stage paths and number.
        plan (TrainingPlan): Authenticated training recipe.
        validation (ValidationPlan): Authenticated validation population.

    Returns:
        StageLayout: Active stage artifact boundaries.
    """
    return StageLayout(
        args.stage,
        plan.sha256,
        validation.sha256,
        args.output_root / f"stage{args.stage}",
        args.result_root / f"stage{args.stage}",
    )


def ready_epochs(stage: StageLayout, max_epochs: int) -> tuple[int, ...]:
    """Find only atomically published checkpoints, never in-flight staging dirs.

    Args:
        stage (StageLayout): Active stage boundaries.
        max_epochs (int): Fixed training horizon.

    Returns:
        tuple[int, ...]: Contiguous published epochs starting at zero.

    Raises:
        ValueError: A published checkpoint has another identity or a gap.
    """
    epochs: list[int] = []
    for epoch in range(max_epochs + 1):
        checkpoint: Path = stage.checkpoint(epoch)
        if checkpoint.is_symlink():
            raise ValueError("checkpoint directory must not be a symlink")
        if not _checkpoint_ready(checkpoint):
            continue
        marker: dict[str, object] = load_authenticated_json(
            checkpoint / "checkpoint.json"
        )
        if (
            marker.get("training_plan_sha256") != stage.training_plan_sha256
            or marker.get("stage") != stage.stage
            or marker.get("epoch") != epoch
            or marker.get("resumable") is not True
        ):
            raise ValueError(f"published epoch {epoch} has another training identity")
        epochs.append(epoch)
    if tuple(epochs) != tuple(range(len(epochs))):
        raise ValueError("published checkpoints must be contiguous from epoch zero")
    return tuple(epochs)


def scheduler_state(jid: str) -> str:
    """Read live state first so historical preemptions do not look like failures.

    Args:
        jid (str): Positive numeric SLURM job ID.

    Returns:
        str: Live/final state, or UNKNOWN during accounting propagation.

    Raises:
        ValueError: Job ID is malformed.
        subprocess.CalledProcessError: Scheduler query fails.
    """
    if re.fullmatch(r"[1-9][0-9]*", jid) is None:
        raise ValueError("job ID must be positive and numeric")
    live: subprocess.CompletedProcess[str] = subprocess.run(
        ["squeue", "-h", "-j", jid, "-o", "%A|%T"],
        capture_output=True,
        text=True,
        check=False,
    )
    # Finished jobs age out of squeue before validation has necessarily drained.
    # Only that expected miss falls back; scheduler outages remain fatal.
    if live.returncode and "invalid job id specified" not in live.stderr.lower():
        live.check_returncode()
    accounting: subprocess.CompletedProcess[str] | None = None
    if live.returncode or not live.stdout.strip():
        accounting = subprocess.run(
            ["sacct", "-n", "-X", "-j", jid, "--parsable2", "--format=JobIDRaw,State"],
            capture_output=True,
            text=True,
            check=True,
        )
    output: str = live.stdout if accounting is None else accounting.stdout
    for line in output.splitlines():
        fields: list[str] = line.strip().split("|")
        if len(fields) >= 2 and fields[0] == jid:
            return fields[1].split()[0].split("+")[0]
    return "UNKNOWN"


def training_job(
    args: argparse.Namespace,
    source: SourceSnapshot,
    *,
    role: Literal["train", "watch"] = "train",
) -> str:
    """Authenticate a stage trainer or its matching validation watcher receipt.

    Args:
        args (argparse.Namespace): Controller root and active stage.
        source (SourceSnapshot): Common immutable source.
        role (Literal["train", "watch"]): Role to resolve; defaults to trainer.

    Returns:
        str: Receipt-bound stage job ID.

    Raises:
        RuntimeError: Receipt belongs to another snapshot.
        ValueError: Recovery receipt key or source pin is malformed.
    """
    key: str | None = getattr(args, "training_job_key", None)
    digest: str | None = getattr(args, "training_job_source_manifest_sha256", None)
    if (key is None) != (digest is None) or (
        key is not None
        and (
            Path(key).name != key
            or not key.startswith(f"s{args.stage}_train_")
            or re.fullmatch(r"[0-9a-f]{64}", digest or "") is None
        )
    ):
        raise ValueError("recovery requires a safe stage training key and source pin")
    watcher_key: str | None = getattr(args, "watcher_job_key", None)
    watcher_digest: str | None = getattr(
        args, "watcher_job_source_manifest_sha256", None
    )
    if role == "watch" and (
        (watcher_key is None) != (watcher_digest is None)
        or (
            watcher_key is not None
            and (
                Path(watcher_key).name != watcher_key
                or not watcher_key.startswith(f"s{args.stage}_watch_")
                or re.fullmatch(r"[0-9a-f]{64}", watcher_digest or "") is None
            )
        )
    ):
        raise ValueError(
            "watcher override requires a safe stage watcher key and source pin"
        )
    # A patched replacement may use new code while existing validation jobs
    # retain the original graph snapshot. Its accepted receipt is explicitly pinned.
    selected_key: str = (
        key.replace(f"s{args.stage}_train_", f"s{args.stage}_{role}_", 1)
        if key is not None
        else f"s{args.stage}_{role}"
    )
    if role == "watch" and watcher_key is not None:
        selected_key = watcher_key
        digest = watcher_digest
    record: dict[str, object] = job_record(args.control_root, selected_key)
    if record.get("source_manifest_sha256") != (digest or source.manifest_sha256):
        raise RuntimeError("stage training receipt belongs to another source snapshot")
    return cast(str, record["jid"])


@lru_cache(maxsize=8)
def _dispatch_source(path: Path, digest: str) -> SourceSnapshot:
    """Authenticate an older grouped dispatch's pinned worker source once.

    Args:
        path (Path): Immutable worker snapshot root.
        digest (str): Manifest digest frozen before any epoch submission.

    Returns:
        SourceSnapshot: Authenticated prior worker snapshot.
    """
    return verify_source_snapshot(path, expected_manifest_sha256=digest)


def stop_request(stage: StageLayout, jid: str) -> dict[str, object] | None:
    """Authenticate the durable explanation for an intentional cancellation.

    Args:
        stage (StageLayout): Current stage identities.
        jid (str): Exact supervised training job.

    Returns:
        dict[str, object] | None: Matching request or None if absent.

    Raises:
        ValueError: Request binds another run, stage, or training job.
    """
    path: Path = stage.checkpoint_root / "stop_request.json"
    if not path.exists():
        return None
    request: dict[str, object] = load_authenticated_json(path)
    expected: dict[str, object] = {
        "schema_version": STOP_SCHEMA,
        "training_plan_sha256": stage.training_plan_sha256,
        "validation_plan_sha256": stage.validation_plan_sha256,
        "stage": stage.stage,
        "training_jid": jid,
        "early_stop_metric": "macro_ap",
    }
    if any(request.get(key) != value for key, value in expected.items()):
        raise ValueError("early-stop request belongs to another supervised run")
    epoch: object = request.get("stop_epoch")
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
        raise ValueError("stop request epoch is malformed")
    if request.get("validation_result_sha256") != file_sha256(stage.result(epoch)):
        raise ValueError("early-stop result identity changed")
    return request


def training_finished(stage: StageLayout, jid: str) -> bool:
    """Accept successful completion or receipt-bound intentional cancellation.

    Args:
        stage (StageLayout): Current stage identities.
        jid (str): Supervised training job ID.

    Returns:
        bool: Whether no more checkpoints can be published by this job.

    Raises:
        RuntimeError: Training failed or was cancelled without an AP stop request.
    """
    status: str = scheduler_state(jid)
    if status == "CANCELLED" and stop_request(stage, jid) is not None:
        return True
    if status in FAILED_STATES:
        raise RuntimeError(f"stage training job {jid} is {status}; no automatic retry")
    return status == "COMPLETED"


def ensure_validation(
    args: argparse.Namespace,
    plan: TrainingPlan,
    validation: ValidationPlan,
    source: SourceSnapshot,
    epoch: int,
) -> tuple[str, ...]:
    """Submit each shard/finalizer once as soon as its checkpoint is published.

    Existing receipts, including pending/running jobs, are recovered by the
    shared intent/receipt helper. Failed or ambiguous work is never duplicated.

    Args:
        args (argparse.Namespace): Active stage and controller paths.
        plan (TrainingPlan): Authenticated training recipe.
        validation (ValidationPlan): Population and shard count.
        source (SourceSnapshot): Common immutable source.
        epoch (int): Published checkpoint epoch.

    Returns:
        tuple[str, ...]: All shard JIDs and the CPU finalizer JID, or no jobs
            when the epoch already has a valid final result.
    """
    stage: StageLayout = layout(args, plan, validation)
    if stage.result(epoch).exists():
        # The full result prefix validator rejects swapped checkpoint/plan IDs.
        result: ValidationResult = load_result(stage.result(epoch))
        if (
            result.training_plan_sha256 != plan.sha256
            or result.validation_plan_sha256 != validation.sha256
            or result.stage != args.stage
            or result.epoch != epoch
            or Path(result.checkpoint) != stage.checkpoint(epoch)
        ):
            raise ValueError("existing validation result belongs to another epoch")
        return ()
    prefix: str = f"s{args.stage}_e{epoch:03d}"
    generated: Path = args.control_root / "generated"
    dispatch_path: Path = args.control_root / "dispatch" / f"{prefix}.json"
    legacy_keys: tuple[str, ...] = (
        *(f"{prefix}_val_{shard:03d}" for shard in range(validation.num_shards)),
        f"{prefix}_finalize",
    )
    if not dispatch_path.exists() and any(
        (args.control_root / directory / f"{key}{suffix}").exists()
        for key in legacy_keys
        for directory, suffix in (
            ("jobs", ".json"),
            ("intents", ".json"),
            ("generated", ".gen.slurm"),
        )
    ):
        # A complete old fan-out is already authenticated. Do not regenerate its
        # immutable submitted bytes using a new worker or a shorter time limit.
        if not all(
            (args.control_root / "jobs" / f"{key}.json").is_file()
            for key in legacy_keys
        ):
            raise RuntimeError(
                "partial legacy validation dispatch; reconcile before switching watchers"
            )
        records: tuple[dict[str, object], ...] = tuple(
            job_record(args.control_root, key) for key in legacy_keys
        )
        legacy_jids: tuple[str, ...] = tuple(
            cast(str, record["jid"]) for record in records
        )
        if any(
            record.get("key") != key
            or record.get("source_manifest_sha256") != source.manifest_sha256
            or record.get("afterok_jids")
            != (list(legacy_jids[:-1]) if index == len(records) - 1 else [])
            for index, (key, record) in enumerate(zip(legacy_keys, records))
        ):
            raise RuntimeError("legacy validation dispatch identity differs")
        return legacy_jids
    worker_source: SourceSnapshot = getattr(args, "worker_source", source)
    group_size: int = 2 if validation.num_shards == 32 else 1
    identity: dict[str, object] = {
        "schema_version": DISPATCH_SCHEMA,
        "training_plan_sha256": plan.sha256,
        "validation_plan_sha256": validation.sha256,
        "graph_source_manifest_sha256": source.manifest_sha256,
        "stage": args.stage,
        "epoch": epoch,
        "checkpoint": str(stage.checkpoint(epoch)),
        "result_root": str(stage.result_root),
    }
    if dispatch_path.exists():
        dispatch: dict[str, object] = load_authenticated_json(dispatch_path)
        if any(dispatch.get(key) != value for key, value in identity.items()) or set(
            dispatch
        ) != {
            *identity,
            "shards_per_job",
            "worker_source_snapshot",
            "worker_source_manifest_sha256",
            "sha256",
        }:
            raise RuntimeError("validation epoch dispatch identity differs")
        if (
            isinstance(dispatch.get("shards_per_job"), bool)
            or dispatch.get("shards_per_job") != group_size
        ):
            raise RuntimeError("validation epoch allocation grouping differs")
        worker_path: object = dispatch.get("worker_source_snapshot")
        worker_digest: object = dispatch.get("worker_source_manifest_sha256")
        if (
            not isinstance(worker_path, str)
            or not Path(worker_path).is_absolute()
            or not isinstance(worker_digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", worker_digest) is None
        ):
            raise ValueError("validation epoch worker source pin is malformed")
        if (
            Path(worker_path) != worker_source.path
            or worker_digest != worker_source.manifest_sha256
        ):
            worker_source = (
                source
                if Path(worker_path) == source.path
                and worker_digest == source.manifest_sha256
                else _dispatch_source(Path(worker_path), worker_digest)
            )
    else:
        publish_json(
            dispatch_path,
            {
                **identity,
                "shards_per_job": group_size,
                "worker_source_snapshot": str(worker_source.path),
                "worker_source_manifest_sha256": worker_source.manifest_sha256,
            },
        )
    shard_jids: list[str] = []
    manifests: tuple[Path, ...] = tuple(
        stage.result_root / f"epoch_{epoch:03d}" / f"shard_{shard:03d}" / "shard.json"
        for shard in range(validation.num_shards)
    )
    for shard in range(0, validation.num_shards, group_size):
        directory: Path = (
            stage.result_root / f"epoch_{epoch:03d}" / f"shard_{shard:03d}"
        )
        script: Path = render_validation_shard(
            plan_path=args.validation_plan,
            plan_sha256=validation.sha256,
            stage=args.stage,
            epoch=epoch,
            checkpoint=stage.checkpoint(epoch),
            shard_id=shard,
            shard_ids=(shard, shard + 1) if group_size == 2 else None,
            output_dir=directory,
            validation_source_sha256=worker_source.manifest_sha256,
            source=worker_source,
            script_path=generated / f"{prefix}_val_{shard:03d}.gen.slurm",
        )
        shard_jids.append(
            register_job(
                f"{prefix}_val_{shard:03d}",
                script=script,
                afterok_jids=(),
                control_root=args.control_root,
                source=worker_source,
            )
        )
    script: Path = render_validation_finalizer(
        plan_path=args.validation_plan,
        plan_sha256=validation.sha256,
        stage=args.stage,
        epoch=epoch,
        shard_manifests=manifests,
        output=stage.result(epoch),
        source=worker_source,
        script_path=generated / f"{prefix}_finalize.gen.slurm",
    )
    finalizer: str = register_job(
        f"{prefix}_finalize",
        script=script,
        afterok_jids=tuple(shard_jids),
        control_root=args.control_root,
        source=worker_source,
    )
    return (*shard_jids, finalizer)


def poll_watcher(
    args: argparse.Namespace,
    plan: TrainingPlan,
    validation: ValidationPlan,
    source: SourceSnapshot,
) -> bool:
    """Fan out every newly landed checkpoint without holding training back.

    Args:
        args (argparse.Namespace): Frozen watcher arguments.
        plan (TrainingPlan): Authenticated recipe.
        validation (ValidationPlan): Held-out protocol.
        source (SourceSnapshot): Shared source.

    Returns:
        bool: True only after training ends and every published epoch validates.
    """
    stage: StageLayout = layout(args, plan, validation)
    jid: str = training_job(args, source)
    finished: bool = training_finished(stage, jid)
    epochs: tuple[int, ...] = ready_epochs(stage, plan.recipe.max_epochs)
    jobs: list[str] = []
    for epoch in epochs:
        jobs.extend(ensure_validation(args, plan, validation, source, epoch))
    if jobs:
        fail_on_failed_jobs(tuple(jobs))
    results: tuple[ValidationResult, ...] = contiguous_results(stage)
    report(
        100.0 * len(results) / (plan.recipe.max_epochs + 1),
        progress_total=(len(results), plan.recipe.max_epochs + 1),
    )
    if finished and epochs and len(results) == len(epochs):
        publish_json(
            args.control_root / f"s{args.stage}_watch_complete.json",
            {
                "training_plan_sha256": plan.sha256,
                "validation_plan_sha256": validation.sha256,
                "source_manifest_sha256": source.manifest_sha256,
                "training_jid": jid,
                "stage": args.stage,
                "last_epoch": epochs[-1],
            },
        )
        return True
    return False


def request_training_stop(
    args: argparse.Namespace,
    plan: TrainingPlan,
    validation: ValidationPlan,
    source: SourceSnapshot,
    state: SelectionState,
) -> None:
    """Record the AP decision before cancelling only its running stage job.

    Args:
        args (argparse.Namespace): Current stage/controller arguments.
        plan (TrainingPlan): Frozen recipe.
        validation (ValidationPlan): Frozen validation protocol.
        source (SourceSnapshot): Authenticated source.
        state (SelectionState): Chronological first AP stopping decision.

    Returns:
        None.

    Raises:
        ValueError: No patience decision exists.
        RuntimeError: Training failed or its name differs from the authenticated role.
        subprocess.CalledProcessError: A scheduler query or cancellation fails.
    """
    if state.stop_reason != "patience" or state.stop_epoch is None:
        raise ValueError("only a validated AP-patience decision cancels training")
    stage: StageLayout = layout(args, plan, validation)
    jid: str = training_job(args, source)
    publish_json(
        stage.checkpoint_root / "stop_request.json",
        {
            "schema_version": STOP_SCHEMA,
            "training_plan_sha256": plan.sha256,
            "validation_plan_sha256": validation.sha256,
            "stage": args.stage,
            "training_jid": jid,
            "early_stop_metric": "macro_ap",
            "stop_epoch": state.stop_epoch,
            "validation_result_sha256": file_sha256(stage.result(state.stop_epoch)),
        },
    )
    # Late validation may decide to stop after the trainer has already finished.
    # Keep the AP decision, but let the completed stage drain and select normally.
    if training_finished(stage, jid):
        return
    description: subprocess.CompletedProcess[str] = subprocess.run(
        ["squeue", "-h", "-j", jid, "-o", "%A|%T|%j"],
        capture_output=True,
        text=True,
        check=False,
    )
    if description.returncode:
        # The job can also finish and age out between the two scheduler queries.
        if (
            "invalid job id specified" in description.stderr.lower()
            and training_finished(stage, jid)
        ):
            return
        description.check_returncode()
    model_name: str = plan.design_name.replace("_so400m", "400m")
    # Accept the original name for already-submitted, receipt-authenticated jobs.
    expected_names: frozenset[str] = frozenset(
        (
            f"m49_{model_name}_s{args.stage}_train",
            f"m494_s{args.stage}_all_epochs",
        )
    )
    for line in description.stdout.splitlines():
        fields: list[str] = line.split("|")
        if len(fields) == 3 and fields[0] == jid and fields[1] == "RUNNING":
            if fields[2] not in expected_names:
                raise RuntimeError(
                    "early-stop target is not the authenticated stage job"
                )
            subprocess.run(["scancel", "--state=RUNNING", jid], check=True)


def poll_summarizer(
    args: argparse.Namespace,
    plan: TrainingPlan,
    validation: ValidationPlan,
    source: SourceSnapshot,
) -> bool:
    """Track AP/BCE, stop training, and select only after all validation drains.

    Args:
        args (argparse.Namespace): Current summarizer arguments.
        plan (TrainingPlan): Frozen recipe and AP patience.
        validation (ValidationPlan): Exact validation population.
        source (SourceSnapshot): Common source.

    Returns:
        bool: True when the final best-AP stage handoff has been published.
    """
    stage: StageLayout = layout(args, plan, validation)
    if stage.selection.exists():
        authenticate_selection_payload(
            load_selection(
                stage.selection,
                expected_training_plan_sha256=plan.sha256,
                expected_validation_plan_sha256=validation.sha256,
                expected_stage=args.stage,
            )
        )
        return True
    watcher: str = training_job(args, source, role="watch")
    fail_on_failed_jobs((watcher,))
    results: tuple[ValidationResult, ...] = contiguous_results(stage)
    if not results:
        training_finished(stage, training_job(args, source))
        return False
    state: SelectionState = select_prefix(
        results,
        max_epochs=plan.recipe.max_epochs,
        patience=plan.recipe.patience,
        allow_late_results=True,
    )
    write_json(
        stage.checkpoint_root / "validation_summary.json",
        {
            "training_plan_sha256": plan.sha256,
            "validation_plan_sha256": validation.sha256,
            "stage": args.stage,
            "early_stop_metric": "macro_ap",
            **asdict(state),
        },
    )
    if state.stop_reason == "patience":
        request_training_stop(args, plan, validation, source, state)
    jid: str = training_job(args, source)
    finished: bool = training_finished(stage, jid)
    report(
        100.0 * len(results) / (plan.recipe.max_epochs + 1),
        progress_total=(len(results), plan.recipe.max_epochs + 1),
    )
    if not finished:
        return False
    epochs: tuple[int, ...] = ready_epochs(stage, plan.recipe.max_epochs)
    if not epochs or len(results) != len(epochs):
        return False
    marker: Path = args.control_root / f"s{args.stage}_watch_complete.json"
    if not marker.exists():
        return False
    completion: dict[str, object] = load_authenticated_json(marker)
    expected: dict[str, object] = {
        "training_plan_sha256": plan.sha256,
        "validation_plan_sha256": validation.sha256,
        "source_manifest_sha256": source.manifest_sha256,
        "stage": args.stage,
        "training_jid": jid,
        "last_epoch": epochs[-1],
    }
    if any(completion.get(key) != value for key, value in expected.items()):
        raise ValueError("watcher completion does not cover this entire stage")
    finalize_selection(
        stage,
        max_epochs=plan.recipe.max_epochs,
        patience=plan.recipe.patience,
        allow_late_results=True,
    )
    return True


def render_role(
    args: argparse.Namespace, source: SourceSnapshot, role: str, stage: int
) -> Path:
    """Render one zero-GPU role with a source-bound data-only launch spec.

    Args:
        args (argparse.Namespace): Authenticated external plans and stage paths.
        source (SourceSnapshot): Common immutable source.
        role (str): watch or summarize.
        stage (int): One-based stage.

    Returns:
        Path: Authenticated generated CPU script.

    Raises:
        ValueError: Role is not supported.
    """
    if role not in {"watch", "summarize"}:
        raise ValueError("unsupported stage CPU role")
    plan: TrainingPlan = load_training_plan(
        args.training_plan, args.training_plan_sha256
    )
    model_name: str = plan.design_name.replace("_so400m", "400m")
    argv: list[str] = [role, "--stage", str(stage)]
    values: dict[str, object] = {
        "training-plan": args.training_plan,
        "training-plan-sha256": args.training_plan_sha256,
        "validation-plan": args.validation_plan,
        "validation-plan-sha256": args.validation_plan_sha256,
        "output-root": args.output_root,
        "result-root": args.result_root,
        "control-root": args.control_root,
        "source-snapshot": source.path,
        "source-manifest-sha256": source.manifest_sha256,
        "poll-seconds": args.poll_seconds,
        "max-polls": args.max_polls,
    }
    for flag, value in values.items():
        argv.extend((f"--{flag}", str(value)))
    spec: Path = args.training_plan.with_name(
        f"{args.training_plan.stem}.s{stage}.{role}.json"
    )
    identity: dict[str, object] = publish_json(
        spec, {"schema_version": LAUNCH_SCHEMA, "argv": argv}
    )
    logs: Path = logs_dir("M4.9.5_validation")
    header: str = render_sbatch_header(
        job_name=f"m49_{model_name}_s{stage}_val{role}",
        qos="h200_shared",
        nodes=1,
        ntasks=1,
        cpus_per_task=2,
        mem="16G",
        time="7-00:00:00",
        output=str(logs / f"stage{stage}_{role}_%j.out"),
        error=str(logs / f"stage{stage}_{role}_%j.err"),
        trailing_lines=("#SBATCH --requeue", "#SBATCH --open-mode=append"),
    )
    command: str = shlex.join(
        (
            "python",
            "exprs/M4.9.4_pretraining/m494/retry.py",
            "--",
            "python",
            "exprs/M4.9.5_validation/stage_controller.py",
            "bound",
            "--launch-spec",
            str(spec),
            "--launch-spec-sha256",
            str(identity["sha256"]),
        )
    )
    script: Path = args.control_root / "generated" / f"s{stage}_{role}.gen.slurm"
    script.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        script,
        header
        + "\n\nset -euo pipefail\n"
        + render_run_step("stove-m41", str(source.path), source_snapshot=source)
        + "\n"
        + command
        + "\n",
    )
    return script


def launch(
    args: argparse.Namespace, plan: TrainingPlan, source: SourceSnapshot
) -> None:
    """Queue training, validation, and an independent benchmark for each stage.

    Args:
        args (argparse.Namespace): Frozen launch paths, optional benchmark roots,
            topology and QoS.
        plan (TrainingPlan): Authenticated training plan.
        source (SourceSnapshot): Verified source shared by every graph node.

    Returns:
        None.

    Raises:
        RuntimeError: Scripts do not share the common authenticated source.
    """
    renderer: Callable[..., Path] = cast(
        Callable[..., Path],
        runpy.run_path(
            str(ROOT / "exprs/M4.9.4_pretraining/gen_slurm.py"),
            run_name="m494_stage_renderer",
        )["render_train_stage"],
    )
    benchmark_renderer: Callable[..., Path] = cast(
        Callable[..., Path],
        runpy.run_path(
            str(ROOT / "exprs/M4.9.6_benchmark/gen_slurm.py"),
            run_name="m496_stage_renderer",
        )["render_launcher"],
    )
    benchmark_output: Path = (
        args.benchmark_output_root.expanduser().resolve()
        if getattr(args, "benchmark_output_root", None) is not None
        else results_dir("M4.9.6_benchmark")
        / args.output_root.parent.name
        / plan.design_name
    )
    benchmark_control: Path = (
        args.benchmark_control_root.expanduser().resolve()
        if getattr(args, "benchmark_control_root", None) is not None
        else args.control_root / "benchmark"
    )
    scripts: dict[tuple[int, str], Path] = {}
    for stage in (1, 2, 3):
        scripts[(stage, "train")] = renderer(
            plan_path=args.training_plan,
            plan_sha256=plan.sha256,
            stage=stage,
            output_root=args.output_root,
            source=source,
            script_path=args.control_root / "generated" / f"s{stage}_train.gen.slurm",
            nodes=args.nodes,
            gpus_per_node=args.gpus_per_node,
            qos=args.training_qos,
            walltime=args.training_walltime or args.training_walltimes[stage - 1],
            efa_setup_relative_path=args.efa_setup_relative_path,
            efa_setup_sha256=args.efa_setup_sha256,
        )
        for role in ("watch", "summarize"):
            scripts[(stage, role)] = render_role(args, source, role, stage)
        # The eventual selection is authenticated by the one-shot launcher when
        # its summarizer dependency completes; it need not exist at submission.
        scripts[(stage, "benchmark")] = benchmark_renderer(
            source=source,
            training_plan_path=args.training_plan,
            training_plan_sha256=plan.sha256,
            selection_path=args.output_root / f"stage{stage}" / "selection.json",
            stage=stage,
            output_root=benchmark_output / f"stage{stage}",
            control_root=benchmark_control / f"stage{stage}",
            script_path=args.control_root
            / "generated"
            / f"s{stage}_benchmark.gen.slurm",
        )
    if not args.submit:
        return
    bootstrap: DirectoryBootstrap = render_directory_bootstrap(
        repository_root=ROOT,
        scratch=args.control_root,
        source_snapshot=source,
        directories=(
            args.output_root,
            args.result_root,
            benchmark_output,
            logs_dir("M4.9.4_pretraining"),
            logs_dir("M4.9.5_validation"),
            logs_dir("M4.9.6_benchmark"),
            progress_dir(),
        ),
        tag="m495stage",
        namespace="m495stage",
    )
    batch: AuthenticatedScriptBatch = preflight_authenticated_scripts(
        (bootstrap.script, *scripts.values()), repository_root=ROOT
    )
    if (
        batch.source_snapshot.manifest_sha256 != source.manifest_sha256
        or batch.source_snapshot.path != source.path
    ):
        raise RuntimeError("stage graph scripts bind different snapshots")
    digests: dict[Path, str] = {
        (ROOT / identity.script).resolve(): identity.script_sha256
        for identity in batch.script_identities
    }
    with submission_bookkeeping_lock(args.control_root / "launch"):
        previous: str = register_job(
            "bootstrap",
            script=bootstrap.script,
            afterok_jids=(),
            control_root=args.control_root,
            source=source,
            expected_script_sha256=digests[bootstrap.script.resolve()],
        )
        for stage in (1, 2, 3):
            train: str = register_job(
                f"s{stage}_train",
                script=scripts[(stage, "train")],
                afterok_jids=(
                    (previous, *getattr(args, "initial_afterok", ()))
                    if stage == 1
                    else (previous,)
                ),
                control_root=args.control_root,
                source=source,
                expected_script_sha256=digests[scripts[(stage, "train")].resolve()],
            )
            register_job(
                f"s{stage}_watch",
                script=scripts[(stage, "watch")],
                afterok_jids=(train,),
                dependency_type="after",
                control_root=args.control_root,
                source=source,
                expected_script_sha256=digests[scripts[(stage, "watch")].resolve()],
            )
            previous = register_job(
                f"s{stage}_summarize",
                script=scripts[(stage, "summarize")],
                afterok_jids=(train,),
                dependency_type="after",
                control_root=args.control_root,
                source=source,
                expected_script_sha256=digests[scripts[(stage, "summarize")].resolve()],
            )
            # Keep the next trainer's edge on the summary, so benchmarking can
            # overlap later training and cannot block its AP-selected handoff.
            register_job(
                f"s{stage}_benchmark",
                script=scripts[(stage, "benchmark")],
                afterok_jids=(previous,),
                control_root=args.control_root,
                source=source,
                expected_script_sha256=digests[scripts[(stage, "benchmark")].resolve()],
            )


def parser() -> argparse.ArgumentParser:
    """Build the explicit stage launch/watch/summarize command contract.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    result: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    commands: argparse._SubParsersAction[argparse.ArgumentParser] = (
        result.add_subparsers(dest="command", required=True)
    )
    bound: argparse.ArgumentParser = commands.add_parser("bound")
    bound.add_argument("--launch-spec", type=Path, required=True)
    bound.add_argument("--launch-spec-sha256", required=True)
    for command in ("launch", "watch", "summarize"):
        child: argparse.ArgumentParser = commands.add_parser(command)
        child.add_argument("--training-plan", type=Path, required=True)
        child.add_argument("--training-plan-sha256")
        child.add_argument("--validation-plan", type=Path, required=True)
        child.add_argument("--validation-plan-sha256")
        child.add_argument("--output-root", type=Path, required=True)
        child.add_argument("--result-root", type=Path, required=True)
        child.add_argument("--control-root", type=Path, required=True)
        child.add_argument("--source-snapshot", type=Path)
        child.add_argument("--source-manifest-sha256")
        child.add_argument("--poll-seconds", type=float, default=60.0)
        child.add_argument("--max-polls", type=int, default=10080)
        if command == "launch":
            child.add_argument(
                "--benchmark-output-root",
                type=Path,
                help="Per-design benchmark parent; each stage appends stageN.",
            )
            child.add_argument(
                "--benchmark-control-root",
                type=Path,
                help="Per-design benchmark journals; defaults to CONTROL_ROOT/benchmark.",
            )
            child.add_argument("--nodes", type=int, default=2)
            child.add_argument("--gpus-per-node", type=int, default=8)
            child.add_argument(
                "--training-qos",
                default="auto",
                choices=("auto", "h200_dev", "h200_high", "h200_shared"),
            )
            timing: argparse._MutuallyExclusiveGroup = (
                child.add_mutually_exclusive_group()
            )
            timing.add_argument(
                "--training-walltime", help="Uniform time limit for all three stages."
            )
            timing.add_argument(
                "--training-walltimes",
                nargs=3,
                metavar=("STAGE1", "STAGE2", "STAGE3"),
                default=("09:00:00", "12:00:00", "12:00:00"),
                help="Per-stage limits; defaults to 9/12/12 hours for fresh runs.",
            )
            child.add_argument(
                "--initial-afterok-jid",
                dest="initial_afterok",
                action="append",
                default=[],
                help="Additional successful completion barrier for preserved legacy work.",
            )
            child.add_argument("--efa-setup-relative-path")
            child.add_argument("--efa-setup-sha256")
            child.add_argument("--submit", action="store_true")
        else:
            child.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
            child.add_argument("--training-job-key")
            child.add_argument("--training-job-source-manifest-sha256")
            child.add_argument("--watcher-job-key")
            child.add_argument("--watcher-job-source-manifest-sha256")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Execute one stage CPU role or render/submit the complete dependency graph.

    Args:
        argv (Sequence[str] | None): Optional explicit command-line arguments.

    Returns:
        int: Zero only after preview/submission or completed role work.

    Raises:
        ValueError: Inputs, source identity, or bounded poll configuration differ.
        RuntimeError: A supervised job fails or the polling window expires.
    """
    args: argparse.Namespace = parser().parse_args(argv)
    if args.command == "bound":
        spec: dict[str, object] = load_authenticated_json(
            args.launch_spec, args.launch_spec_sha256
        )
        values: object = spec.get("argv")
        if (
            set(spec) != {"schema_version", "argv", "sha256"}
            or spec.get("schema_version") != LAUNCH_SCHEMA
            or not isinstance(values, list)
            or not values
            or values[0] not in {"watch", "summarize"}
            or any(not isinstance(value, str) or "\x00" in value for value in values)
        ):
            raise ValueError(
                "launch spec must contain only a supported CPU-role invocation"
            )
        return main(cast(list[str], values))
    for field in (
        "training_plan",
        "validation_plan",
        "output_root",
        "result_root",
        "control_root",
    ):
        setattr(args, field, getattr(args, field).expanduser().resolve())
    plan: TrainingPlan = load_training_plan(
        args.training_plan, args.training_plan_sha256
    )
    validation: ValidationPlan = load_plan(
        args.validation_plan, args.validation_plan_sha256
    )
    args.training_plan_sha256 = plan.sha256
    args.validation_plan_sha256 = validation.sha256
    if validation.training_plan.authenticate() != args.training_plan:
        raise ValueError("validation binds another training plan")
    if args.max_polls <= 0 or not 0.0 < args.poll_seconds <= 60.0:
        raise ValueError("poll count must be positive and interval must be in (0,60]")
    source: SourceSnapshot = (
        verify_source_snapshot(
            args.source_snapshot, expected_manifest_sha256=args.source_manifest_sha256
        )
        if args.source_snapshot is not None
        else prepare_source_snapshot(ROOT)
    )
    publish_json(
        args.control_root / "stage_pipeline_binding.json",
        {
            "training_plan_sha256": plan.sha256,
            "validation_plan_sha256": validation.sha256,
            "source_manifest_sha256": source.manifest_sha256,
            "output_root": str(args.output_root),
            "result_root": str(args.result_root),
            "early_stop_metric": "macro_ap",
            "pipeline": "asynchronous-long-stage-v1",
        },
    )
    if args.command == "launch":
        initial: list[str] = args.initial_afterok
        if len(initial) != len(set(initial)) or any(
            re.fullmatch(r"[1-9][0-9]*", jid) is None for jid in initial
        ):
            raise ValueError("initial dependencies must be unique positive job IDs")
        authenticate_calibrations(plan)
        launch(args, plan, source)
        return 0
    if args.command == "watch" and validation.num_shards == 32:
        # Recovery retains the original graph identity but grouped workers must
        # execute this patched, immutable snapshot rather than the old worker.
        args.worker_source = verify_source_snapshot(ROOT)
    logger: logging.Logger = setup_logger(
        f"m495.stage{args.stage}.{args.command}",
        logs_dir("M4.9.5_validation")
        / f"stage{args.stage}_{args.command}_{os.environ.get('SLURM_JOB_ID', 'local')}.log",
        mode="a",
    )
    report(0.0)
    for _ in range(args.max_polls):
        with submission_bookkeeping_lock(
            args.control_root / f"s{args.stage}_{args.command}"
        ):
            complete: bool = (
                poll_watcher(args, plan, validation, source)
                if args.command == "watch"
                else poll_summarizer(args, plan, validation, source)
            )
        if complete:
            report(100.0)
            logger.info("stage CPU role completed")
            return 0
        time.sleep(args.poll_seconds)
    raise RuntimeError(
        "stage CPU role polling window expired; resume the same bound job"
    )


if __name__ == "__main__":
    raise SystemExit(main())
