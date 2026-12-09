#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Submit train/validation fan-outs and AP-gated stage handoffs for one model."""

from __future__ import annotations

import argparse
import logging
import runpy
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast, Literal

EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
for dependency in (
    REPO_ROOT,
    EXPERIMENT_DIR,
    REPO_ROOT / "exprs/M4.9.1_model_designs",
    REPO_ROOT / "exprs/M4.9.2_training_roster",
    REPO_ROOT / "exprs/M4.9.3_feature_cache",
    REPO_ROOT / "exprs/M4.9.4_pretraining",
):
    if str(dependency) not in sys.path:
        sys.path.insert(0, str(dependency))

from m491.artifact import (  # noqa: E402
    file_sha256,
    load_authenticated_json,
    publish_json,
    read_json,
)
from m494 import load_training_plan, TrainingPlan  # noqa: E402
from m494.microbatch import load_microbatch_contract, MicrobatchContract  # noqa: E402
from m495 import load_selection, ValidationResult  # noqa: E402
from m495.controller import (  # noqa: E402
    contiguous_results,
    ControllerAction,
    finalize_selection,
    next_action,
    StageLayout,
)
from m495.dependencies import (  # noqa: E402
    EpochJobs,
    finalizer_afterok,
    next_epoch_train_afterok,
    next_stage_afterok,
    shard_afterok,
)
from m495.jobs import render_validation_finalizer, render_validation_shard  # noqa: E402
from m495.plan import load_plan, ValidationPlan  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.paths import logs_dir, progress_dir  # noqa: E402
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
    source_submission_receipt_path,
    SourceSnapshot,
    submission_bookkeeping_lock,
    submit_authenticated_script,
    SubmittedScript,
    verify_source_snapshot,
    write_jids,
    write_source_submission_receipt,
)

# Controllers and reducers need only CPUs; every validation GPU stays on shared.
CONDA_ENV: str = "stove-m41"
FAILURE_STATES: frozenset[str] = frozenset(
    {
        "BOOT_FAIL",
        "CANCELLED",
        "DEADLINE",
        "FAILED",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "PREEMPTED",
        "REVOKED",
        "TIMEOUT",
    }
)
# Immutable wire schema for the data-only watcher launch boundary.
WATCH_LAUNCH_SCHEMA: str = "m495-watch-launch-v1"


def register_job(
    key: str,
    *,
    script: Path,
    afterok_jids: tuple[str, ...],
    control_root: Path,
    source: SourceSnapshot,
    expected_script_sha256: str | None = None,
    dependency_type: Literal["afterok", "after"] = "afterok",
) -> str:
    """Submit once, journaling intent before submission and each accepted JID.

    An intent without a completed receipt is deliberately not retried: a
    process can die after SLURM accepts a job but before its reply is recorded.
    Reconciliation is safer than silently submitting a duplicate allocation.

    Args:
        key (str): Controller-local job name without path separators.
        script (Path): Source-bound generated script.
        afterok_jids (tuple[str, ...]): Exact dependency fan-in.
        control_root (Path): Durable experiment scratch directory.
        source (SourceSnapshot): Already verified common immutable source.
        expected_script_sha256 (str | None): Optional preflighted exact script
            digest which must still match at submission.
        dependency_type (Literal["afterok", "after"]): Completion or start edge.

    Returns:
        str: Newly accepted or previously authenticated job ID.

    Raises:
        RuntimeError: Bookkeeping is ambiguous or differs from the request.
        ValueError: A key or dependency is invalid.
    """
    if not key or Path(key).name != key or key in {".", ".."}:
        raise ValueError("job key must be a single safe filename")
    if dependency_type not in {"afterok", "after"}:
        raise ValueError("unsupported dependency type")
    if len(set(afterok_jids)) != len(afterok_jids) or any(
        not jid.isdigit() or int(jid) <= 0 for jid in afterok_jids
    ):
        raise ValueError("dependencies must be unique positive job IDs")
    script_sha256: str = file_sha256(script)
    if expected_script_sha256 is not None and script_sha256 != expected_script_sha256:
        raise RuntimeError(f"generated script changed after preflight: {script}")
    identity: dict[str, object] = {
        "key": key,
        "rendered_script": str(script.resolve()),
        "rendered_script_sha256": script_sha256,
        "source_manifest_sha256": source.manifest_sha256,
        "afterok_jids": list(afterok_jids),
    }
    # Preserve old receipts verbatim; only start-dependent CPU roles add this key.
    if dependency_type != "afterok":
        identity["dependency_type"] = dependency_type
    record_path: Path = control_root / "jobs" / f"{key}.json"
    if record_path.exists():
        recorded: dict[str, object] = _job_record(control_root, key)
        if any(recorded.get(field) != value for field, value in identity.items()):
            raise RuntimeError(f"accepted job identity differs: {key}")
        jid: object = recorded.get("jid")
        if not isinstance(jid, str) or not jid.isdigit() or int(jid) <= 0:
            raise RuntimeError(f"accepted job has an invalid JID: {key}")
        return jid
    intent: Path = control_root / "intents" / f"{key}.json"
    if intent.exists():
        raise RuntimeError(
            f"unresolved submission intent {intent}; reconcile SLURM before retrying"
        )
    publish_json(intent, identity)
    options: tuple[str, ...] = (
        (f"--dependency={dependency_type}:{':'.join(afterok_jids)}",)
        if afterok_jids
        else ()
    )
    accepted: SubmittedScript = submit_authenticated_script(
        script,
        sbatch_options=options,
        project_root=source.path,
        repository_root=REPO_ROOT,
        expected_source_snapshot=source,
        expected_script_sha256=expected_script_sha256,
    )
    manifest: Path = control_root / "jids" / f"{key}_jids.txt"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    write_jids(manifest, (accepted.jid,))
    write_source_submission_receipt(manifest, source, (accepted,))
    publish_json(
        record_path,
        {
            **identity,
            "jid": accepted.jid,
            "submitted_script": accepted.script,
            "submitted_script_sha256": accepted.script_sha256,
            "jid_manifest": str(manifest),
        },
    )
    return accepted.jid


def _job_record(control_root: Path, key: str) -> dict[str, object]:
    """Cross-check an accepted job against its companion source/JID receipt.

    Args:
        control_root (Path): Controller journal root.
        key (str): Previously registered job key.

    Returns:
        dict[str, object]: Authenticated job and exact submitted-script identity.

    Raises:
        RuntimeError: The accepted-job receipt is missing or malformed.
    """
    path: Path = control_root / "jobs" / f"{key}.json"
    if not path.is_file():
        raise RuntimeError(f"missing accepted-job receipt: {path}")
    record: dict[str, object] = load_authenticated_json(path)
    value: object = record.get("jid")
    if not isinstance(value, str) or not value.isdigit() or int(value) <= 0:
        raise RuntimeError(f"invalid accepted-job JID: {path}")
    manifest_value: object = record.get("jid_manifest")
    if not isinstance(manifest_value, str):
        raise RuntimeError(f"missing source/JID receipt identity: {path}")
    manifest: Path = Path(manifest_value)
    receipt: Path = source_submission_receipt_path(manifest)
    if (
        not manifest.is_file()
        or manifest.is_symlink()
        or not receipt.is_file()
        or receipt.is_symlink()
    ):
        raise RuntimeError(f"missing source/JID companion receipt: {path}")
    payload: dict[str, object] = read_json(receipt)
    source: object = payload.get("source_snapshot")
    if (
        manifest.read_text(encoding="utf-8").split() != [value]
        or not isinstance(source, dict)
        or source.get("manifest_sha256") != record.get("source_manifest_sha256")
        or payload.get("submissions")
        != [
            {
                "jid": value,
                "script": record.get("submitted_script"),
                "script_sha256": record.get("submitted_script_sha256"),
            }
        ]
    ):
        raise RuntimeError(f"accepted source/JID companion receipt differs: {path}")
    return record


def _jid(control_root: Path, key: str) -> str:
    """Read a source-authenticated job needed by a later dependency barrier.

    Args:
        control_root (Path): Controller journal root.
        key (str): Previously registered job key.

    Returns:
        str: Positive numeric SLURM JID.
    """
    return cast(str, _job_record(control_root, key)["jid"])


def epoch_jobs(
    control_root: Path, stage: int, epoch: int, num_shards: int
) -> EpochJobs:
    """Reconstruct a complete accepted graph from individual durable receipts.

    Args:
        control_root (Path): Controller scratch root.
        stage (int): One-based stage.
        epoch (int): Zero-based candidate epoch.
        num_shards (int): Frozen validation shard count.

    Returns:
        EpochJobs: Train, all shard, and finalizer JIDs.
    """
    prefix: str = f"s{stage}_e{epoch:03d}"
    return EpochJobs(
        epoch,
        _jid(control_root, f"{prefix}_train"),
        tuple(_jid(control_root, f"{prefix}_val_{i:03d}") for i in range(num_shards)),
        _jid(control_root, f"{prefix}_finalize"),
    )


def _layout(
    args: argparse.Namespace, plan: TrainingPlan, validation: ValidationPlan, stage: int
) -> StageLayout:
    """Resolve matching checkpoint and result boundaries for a stage.

    Args:
        args (argparse.Namespace): Controller arguments.
        plan (TrainingPlan): Authenticated training plan.
        validation (ValidationPlan): Authenticated validation plan.
        stage (int): One-based stage.

    Returns:
        StageLayout: Exact stage artifact paths and identities.
    """
    return StageLayout(
        stage,
        plan.sha256,
        validation.sha256,
        args.output_root / f"stage{stage}",
        args.result_root / f"stage{stage}",
    )


def authenticate_calibrations(plan: TrainingPlan) -> None:
    """Reject placeholders or stale calibration before submitting any allocation.

    Args:
        plan (TrainingPlan): Authenticated final all-stage training plan.

    Returns:
        None.

    Raises:
        ValueError: Any stage lacks an exact matching distributed contract.
    """
    runtime: tuple[str, str, str, int] | None = None
    for stage in (1, 2, 3):
        contract: MicrobatchContract = load_microbatch_contract(
            plan.microbatch_contract(stage).authenticate()
        )
        if (
            contract.stage != stage
            or contract.identity.design_name != plan.design_name
            or contract.identity.world_size != plan.world_size
            or contract.identity.effective_batch != plan.recipe.effective_batch
            or contract.identity.training_inputs_sha256
            != plan.calibration_inputs_sha256(stage)
            or contract.requested_patch_cap != 3600
            or contract.selected_patch_cap != 3600
        ):
            raise ValueError(f"stage {stage} calibration differs from full M4.9 recipe")
        observed_runtime: tuple[str, str, str, int] = (
            contract.identity.torch_version,
            contract.identity.cuda_version,
            contract.identity.device_name,
            contract.identity.device_total_memory_bytes,
        )
        if runtime is not None and observed_runtime != runtime:
            raise ValueError("stage calibrations use different accelerator runtimes")
        runtime = observed_runtime


def _selection_script(
    args: argparse.Namespace, stage: int, source: SourceSnapshot
) -> Path:
    """Render the CPU AP-selection barrier downstream of every stage finalizer.

    Args:
        args (argparse.Namespace): Controller arguments.
        stage (int): Stage whose result prefix is terminal.
        source (SourceSnapshot): Shared immutable source.

    Returns:
        Path: Source-authenticated CPU selection script.
    """
    path: Path = args.control_root / "generated" / f"stage{stage}_select.gen.slurm"
    logs: Path = args.result_root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    header: str = render_sbatch_header(
        job_name=f"m495_s{stage}_select",
        qos="h200_shared",
        nodes=1,
        ntasks=1,
        cpus_per_task=2,
        mem="8G",
        time="00:30:00",
        output=str(logs / f"stage{stage}_select_%j.out"),
        error=str(logs / f"stage{stage}_select_%j.err"),
        trailing_lines=("#SBATCH --requeue", "#SBATCH --open-mode=append"),
    )
    command: str = shlex.join(
        (
            "python",
            "exprs/M4.9.5_validation/controller.py",
            "select",
            "--training-plan",
            str(args.training_plan),
            "--training-plan-sha256",
            args.training_plan_sha256,
            "--validation-plan",
            str(args.validation_plan),
            "--validation-plan-sha256",
            args.validation_plan_sha256,
            "--output-root",
            str(args.output_root),
            "--result-root",
            str(args.result_root),
            "--stage",
            str(stage),
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path,
        header
        + "\n\nset -euo pipefail\n"
        + render_run_step(CONDA_ENV, str(source.path), source_snapshot=source)
        + "\n"
        + command
        + "\n",
    )
    return path


def _watch_argv(args: argparse.Namespace, source: SourceSnapshot) -> tuple[str, ...]:
    """Freeze the existing watch invocation as authenticated JSON data.

    Args:
        args (argparse.Namespace): Complete watch/launch arguments.
        source (SourceSnapshot): Verified immutable source.

    Returns:
        tuple[str, ...]: Parser-ready argv beginning with the fixed ``watch``
            subcommand.
    """
    values: tuple[tuple[str, object], ...] = (
        ("training-plan", args.training_plan),
        ("training-plan-sha256", args.training_plan_sha256),
        ("validation-plan", args.validation_plan),
        ("validation-plan-sha256", args.validation_plan_sha256),
        ("output-root", args.output_root),
        ("result-root", args.result_root),
        ("control-root", args.control_root),
        ("source-snapshot", source.path),
        ("source-manifest-sha256", source.manifest_sha256),
        ("nodes", args.nodes),
        ("gpus-per-node", args.gpus_per_node),
        ("training-qos", args.training_qos),
        ("log-file", args.log_file),
        ("poll-seconds", args.poll_seconds),
        ("max-polls", args.max_polls),
    )
    command: list[str] = ["watch"]
    for flag, value in values:
        command.extend((f"--{flag}", str(value)))
    if args.efa_setup_relative_path is not None:
        command.extend(
            (
                "--efa-setup-relative-path",
                str(args.efa_setup_relative_path),
                "--efa-setup-sha256",
                str(args.efa_setup_sha256),
            )
        )
    return tuple(command)


def _watch_spec_path(training_plan: Path) -> Path:
    """Place the immutable watcher launch spec beside its external plan.

    Args:
        training_plan (Path): External authenticated training plan.

    Returns:
        Path: Adjacent immutable watcher launch-spec path.
    """
    return training_plan.with_name(f"{training_plan.stem}.watch.json")


def _publish_watch_spec(
    args: argparse.Namespace, source: SourceSnapshot
) -> tuple[Path, str]:
    """Idempotently publish the parser-only watcher launch spec.

    Args:
        args (argparse.Namespace): Complete watch/launch arguments.
        source (SourceSnapshot): Verified immutable source.

    Returns:
        tuple[Path, str]: Absolute spec path and authenticated semantic digest.
    """
    path: Path = _watch_spec_path(args.training_plan).expanduser().resolve()
    published: dict[str, object] = publish_json(
        path,
        {
            "schema_version": WATCH_LAUNCH_SCHEMA,
            "argv": list(_watch_argv(args, source)),
        },
    )
    digest: object = published.get("sha256")
    if not isinstance(digest, str):
        raise ValueError(f"watch launch spec lacks an authenticated digest: {path}")
    return path, digest


def _load_watch_spec(path: Path, expected_sha256: str) -> tuple[str, ...]:
    """Authenticate and validate a data-only watcher invocation.

    Args:
        path (Path): External immutable launch-spec path.
        expected_sha256 (str): Expected semantic digest baked into the job.

    Returns:
        tuple[str, ...]: Strictly watch-only argv for the existing parser.

    Raises:
        ValueError: The digest, schema, keys, or watch argv is invalid.
    """
    payload: dict[str, object] = load_authenticated_json(
        path, expected_sha256=expected_sha256
    )
    if set(payload) != {"schema_version", "argv", "sha256"}:
        raise ValueError(f"watch launch spec has unexpected fields: {path}")
    if payload.get("schema_version") != WATCH_LAUNCH_SCHEMA:
        raise ValueError(f"unsupported watch launch schema: {path}")
    value: object = payload.get("argv")
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or "\x00" in item for item in value)
        or value[0] != "watch"
    ):
        raise ValueError(
            f"watch launch spec must contain watch-only string argv: {path}"
        )
    return tuple(value)


def render_controller(args: argparse.Namespace, source: SourceSnapshot) -> Path:
    """Render a CPU watcher whose child jobs share one authenticated snapshot.

    Args:
        args (argparse.Namespace): Complete watch/launch arguments.
        source (SourceSnapshot): Verified immutable source.

    Returns:
        Path: Source-bound watcher script under controller scratch.
    """
    path: Path = args.control_root / "generated" / "watcher.gen.slurm"
    header: str = render_sbatch_header(
        job_name="m495_watcher",
        qos="h200_shared",
        nodes=1,
        ntasks=1,
        cpus_per_task=2,
        mem="16G",
        time="7-00:00:00",
        output=str(logs_dir("M4.9.5_validation") / "watcher_%j.out"),
        error=str(logs_dir("M4.9.5_validation") / "watcher_%j.err"),
        trailing_lines=("#SBATCH --requeue", "#SBATCH --open-mode=append"),
    )
    launch_spec: Path
    launch_spec_sha256: str
    launch_spec, launch_spec_sha256 = _publish_watch_spec(args, source)
    command: tuple[str, ...] = (
        "python",
        "exprs/M4.9.5_validation/controller.py",
        "watch-bound",
        "--launch-spec",
        str(launch_spec),
        "--launch-spec-sha256",
        launch_spec_sha256,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path,
        header
        + "\n\nset -euo pipefail\n"
        + render_run_step(CONDA_ENV, str(source.path), source_snapshot=source)
        + "\n"
        + shlex.join(command)
        + "\n",
    )
    return path


def ensure_epoch_graph(
    args: argparse.Namespace,
    plan: TrainingPlan,
    validation: ValidationPlan,
    source: SourceSnapshot,
    stage: int,
    epoch: int,
    train_afterok: tuple[str, ...],
) -> EpochJobs:
    """Submit or recover one complete train → shards → finalizer dependency graph.

    Args:
        args (argparse.Namespace): Frozen controller arguments.
        plan (TrainingPlan): Authenticated training plan.
        validation (ValidationPlan): Authenticated validation plan.
        source (SourceSnapshot): Common immutable source.
        stage (int): One-based stage.
        epoch (int): Exact candidate epoch.
        train_afterok (tuple[str, ...]): Prior AP/final-selection barrier.

    Returns:
        EpochJobs: Individually journaled accepted jobs.
    """
    # Unique runpy name avoids collisions among experiment-local gen_slurm.py files.
    renderer: Callable[..., Path] = cast(
        Callable[..., Path],
        runpy.run_path(
            str(REPO_ROOT / "exprs/M4.9.4_pretraining/gen_slurm.py"),
            run_name="m494_slurm_renderer",
        )["render_train_epoch"],
    )
    prefix: str = f"s{stage}_e{epoch:03d}"
    generated: Path = args.control_root / "generated"
    train_script: Path = renderer(
        plan_path=args.training_plan,
        plan_sha256=plan.sha256,
        stage=stage,
        target_epoch=epoch,
        output_root=args.output_root,
        source=source,
        script_path=generated / f"{prefix}_train.gen.slurm",
        nodes=args.nodes,
        gpus_per_node=args.gpus_per_node,
        qos=args.training_qos,
        efa_setup_relative_path=args.efa_setup_relative_path,
        efa_setup_sha256=args.efa_setup_sha256,
    )
    train_jid: str = register_job(
        f"{prefix}_train",
        script=train_script,
        afterok_jids=train_afterok,
        control_root=args.control_root,
        source=source,
    )
    layout: StageLayout = _layout(args, plan, validation, stage)
    shard_jids: list[str] = []
    shard_manifests: list[Path] = []
    for shard in range(validation.num_shards):
        directory: Path = (
            layout.result_root / f"epoch_{epoch:03d}" / f"shard_{shard:03d}"
        )
        shard_script: Path = render_validation_shard(
            plan_path=args.validation_plan,
            plan_sha256=validation.sha256,
            stage=stage,
            epoch=epoch,
            checkpoint=layout.checkpoint(epoch),
            shard_id=shard,
            output_dir=directory,
            validation_source_sha256=source.manifest_sha256,
            source=source,
            script_path=generated / f"{prefix}_val_{shard:03d}.gen.slurm",
        )
        shard_jids.append(
            register_job(
                f"{prefix}_val_{shard:03d}",
                script=shard_script,
                afterok_jids=shard_afterok(train_jid),
                control_root=args.control_root,
                source=source,
            )
        )
        shard_manifests.append(directory / "shard.json")
    finalizer_script: Path = render_validation_finalizer(
        plan_path=args.validation_plan,
        plan_sha256=validation.sha256,
        stage=stage,
        epoch=epoch,
        shard_manifests=tuple(shard_manifests),
        output=layout.result(epoch),
        source=source,
        script_path=generated / f"{prefix}_finalize.gen.slurm",
    )
    finalizer_jid: str = register_job(
        f"{prefix}_finalize",
        script=finalizer_script,
        afterok_jids=finalizer_afterok(tuple(shard_jids)),
        control_root=args.control_root,
        source=source,
    )
    return EpochJobs(epoch, train_jid, tuple(shard_jids), finalizer_jid)


def _fail_on_failed_jobs(jids: tuple[str, ...]) -> None:
    """Surface scheduler failures without changing measured execution or resubmitting.

    Args:
        jids (tuple[str, ...]): Accepted graph or selection-barrier job IDs.

    Returns:
        None.

    Raises:
        RuntimeError: An accepted graph job failed or was cancelled.
    """
    result: subprocess.CompletedProcess[str] = subprocess.run(
        [
            "sacct",
            "-n",
            "-X",
            "-j",
            ",".join(jids),
            "--format",
            "JobIDRaw,State",
            "--parsable2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return  # Temporary accounting unavailability is not permission to retry.
    failed: dict[str, str] = {}
    for line in result.stdout.splitlines():
        fields: list[str] = line.split("|")
        if len(fields) < 2 or not fields[1].strip():
            continue
        state: str = fields[1].strip().split()[0].split("+")[0]
        if state in FAILURE_STATES:
            failed[fields[0]] = state
    if not failed:
        return
    live: subprocess.CompletedProcess[str] = subprocess.run(
        ["squeue", "-h", "-j", ",".join(failed), "-o", "%A"],
        capture_output=True,
        text=True,
        check=False,
    )
    if live.returncode != 0:
        return  # An accounting failure cannot distinguish a requeue from final failure.
    live_jids: set[str] = set(live.stdout.split())
    for jid, state in failed.items():
        if jid not in live_jids:
            raise RuntimeError(f"job {jid} is {state}; no automatic resubmission")


def poll_once(
    args: argparse.Namespace,
    plan: TrainingPlan,
    validation: ValidationPlan,
    source: SourceSnapshot,
    logger: logging.Logger,
) -> bool:
    """Advance only the first unfinished supervised stage by one safe graph transition.

    Args:
        args (argparse.Namespace): Frozen controller arguments.
        plan (TrainingPlan): Authenticated training plan.
        validation (ValidationPlan): Authenticated validation plan.
        source (SourceSnapshot): Shared immutable source.
        logger (logging.Logger): File-backed controller logger.

    Returns:
        bool: True only after all three authenticated selections exist.
    """
    for stage in (1, 2, 3):
        layout: StageLayout = _layout(args, plan, validation, stage)
        action: ControllerAction = next_action(
            layout, max_epochs=plan.recipe.max_epochs, patience=plan.recipe.patience
        )
        if layout.selection.is_file():
            load_selection(
                layout.selection,
                expected_training_plan_sha256=plan.sha256,
                expected_validation_plan_sha256=validation.sha256,
                expected_stage=stage,
            )
            _jid(args.control_root, f"s{stage}_select")
            continue
        results: tuple[ValidationResult, ...] = contiguous_results(layout)
        history: tuple[EpochJobs, ...] = tuple(
            epoch_jobs(args.control_root, stage, item.epoch, validation.num_shards)
            for item in results
        )
        if action.kind == "complete":
            selection_jid: str = register_job(
                f"s{stage}_select",
                script=_selection_script(args, stage, source),
                afterok_jids=next_stage_afterok(history),
                control_root=args.control_root,
                source=source,
            )
            logger.info(
                "stage=%d terminal; AP selection barrier=%s", stage, selection_jid
            )
            _fail_on_failed_jobs((selection_jid,))
            return False
        dependencies: tuple[str, ...] = ()
        if action.epoch > 0:
            dependencies = next_epoch_train_afterok(history[-1])
        elif stage > 1:
            previous: StageLayout = _layout(args, plan, validation, stage - 1)
            prior_results: tuple[ValidationResult, ...] = contiguous_results(previous)
            prior_history: tuple[EpochJobs, ...] = tuple(
                epoch_jobs(
                    args.control_root, stage - 1, item.epoch, validation.num_shards
                )
                for item in prior_results
            )
            dependencies = (
                *next_stage_afterok(prior_history),
                _jid(args.control_root, f"s{stage - 1}_select"),
            )
        current: EpochJobs = ensure_epoch_graph(
            args, plan, validation, source, stage, action.epoch, dependencies
        )
        _fail_on_failed_jobs(
            (current.train_jid, *current.shard_jids, current.finalizer_jid)
        )
        logger.info("stage=%d epoch=%d graph=%s", stage, action.epoch, current)
        return False
    return True


def _parser() -> argparse.ArgumentParser:
    """Build CPU watch and stage-selection commands.

    Returns:
        argparse.ArgumentParser: Configured CLI parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    subcommands: argparse._SubParsersAction[argparse.ArgumentParser] = (
        parser.add_subparsers(dest="command", required=True)
    )
    bound: argparse.ArgumentParser = subcommands.add_parser("watch-bound")
    bound.add_argument("--launch-spec", type=Path, required=True)
    bound.add_argument("--launch-spec-sha256", required=True)
    for command in ("watch", "select", "launch"):
        child: argparse.ArgumentParser = subcommands.add_parser(command)
        child.add_argument("--training-plan", type=Path, required=True)
        child.add_argument("--training-plan-sha256", required=command == "watch")
        child.add_argument("--validation-plan", type=Path, required=True)
        child.add_argument("--validation-plan-sha256", required=command == "watch")
        child.add_argument("--output-root", type=Path, required=True)
        child.add_argument("--result-root", type=Path, required=True)
        if command == "select":
            child.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
        else:
            child.add_argument("--control-root", type=Path, required=True)
            child.add_argument(
                "--source-snapshot", type=Path, required=command == "watch"
            )
            child.add_argument("--source-manifest-sha256", required=command == "watch")
            child.add_argument("--nodes", type=int, default=2)
            child.add_argument("--gpus-per-node", type=int, default=8)
            child.add_argument(
                "--training-qos",
                choices=("auto", "h200_dev", "h200_high"),
                default="auto",
            )
            child.add_argument("--poll-seconds", type=float, default=60.0)
            child.add_argument("--efa-setup-relative-path", type=Path)
            child.add_argument("--efa-setup-sha256")
            child.add_argument("--max-polls", type=int, default=10080)
            child.add_argument("--log-file", type=Path, required=True)
            if command == "launch":
                child.add_argument("--submit", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the AP barrier or bounded restart-safe watcher.

    Args:
        argv (Sequence[str] | None): Optional explicit CLI arguments.

    Returns:
        int: Zero only after selection/all-stage completion.

    Raises:
        RuntimeError: A job failed, provenance differs, or polling expires.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    if args.command == "watch-bound":
        bound_argv: tuple[str, ...] = _load_watch_spec(
            args.launch_spec.expanduser().resolve(), args.launch_spec_sha256
        )
        return main(bound_argv)
    plan: TrainingPlan = load_training_plan(
        args.training_plan, expected_sha256=args.training_plan_sha256
    )
    validation: ValidationPlan = load_plan(
        args.validation_plan, expected_sha256=args.validation_plan_sha256
    )
    args.training_plan_sha256 = plan.sha256
    args.validation_plan_sha256 = validation.sha256
    if validation.training_plan.authenticate() != args.training_plan.resolve():
        raise ValueError("validation plan binds another training plan path")
    for field in ("training_plan", "validation_plan", "output_root", "result_root"):
        setattr(args, field, getattr(args, field).expanduser().resolve())
    if args.command == "select":
        finalize_selection(
            _layout(args, plan, validation, args.stage),
            max_epochs=plan.recipe.max_epochs,
            patience=plan.recipe.patience,
        )
        report(100.0)
        return 0
    if args.nodes * args.gpus_per_node != plan.world_size:
        raise ValueError("controller allocation differs from training plan world size")
    authenticate_calibrations(plan)
    if args.max_polls <= 0 or not 0.0 < args.poll_seconds <= 60.0:
        raise ValueError("poll count must be positive; poll interval must be in (0,60]")
    args.control_root = args.control_root.expanduser().resolve()
    args.log_file = args.log_file.expanduser().resolve()
    source: SourceSnapshot = (
        verify_source_snapshot(
            args.source_snapshot, expected_manifest_sha256=args.source_manifest_sha256
        )
        if args.source_snapshot is not None
        else prepare_source_snapshot(REPO_ROOT)
    )
    if args.command == "launch":
        # Fail before submitting even a bootstrap when the requested transport
        # or allocation cannot render. No missing EFA fallback is inferred.
        renderer: Callable[..., Path] = cast(
            Callable[..., Path],
            runpy.run_path(
                str(REPO_ROOT / "exprs/M4.9.4_pretraining/gen_slurm.py"),
                run_name="m494_slurm_preflight",
            )["render_train_epoch"],
        )
        training_preflight: Path = renderer(
            plan_path=args.training_plan,
            plan_sha256=plan.sha256,
            stage=1,
            target_epoch=0,
            output_root=args.output_root,
            source=source,
            script_path=args.control_root / "generated" / "train_preflight.gen.slurm",
            nodes=args.nodes,
            gpus_per_node=args.gpus_per_node,
            qos=args.training_qos,
            efa_setup_relative_path=args.efa_setup_relative_path,
            efa_setup_sha256=args.efa_setup_sha256,
        )
        script: Path = render_controller(args, source)
        if not args.submit:
            return 0
        bootstrap: DirectoryBootstrap = render_directory_bootstrap(
            repository_root=REPO_ROOT,
            scratch=args.control_root,
            source_snapshot=source,
            directories=(
                args.output_root,
                args.result_root,
                args.result_root / "logs",
                args.log_file.parent,
                logs_dir("M4.9.4_pretraining"),
                logs_dir("M4.9.5_validation"),
                progress_dir(),
            ),
            tag="m495",
            namespace="m495",
        )
        batch: AuthenticatedScriptBatch = preflight_authenticated_scripts(
            (training_preflight, bootstrap.script, script), repository_root=REPO_ROOT
        )
        if (
            batch.source_snapshot.path != source.path
            or batch.source_snapshot.manifest_sha256 != source.manifest_sha256
        ):
            raise RuntimeError("launch scripts bind another authenticated source")
        bootstrap_sha256: str = batch.script_identities[1].script_sha256
        watcher_sha256: str = batch.script_identities[2].script_sha256
        with submission_bookkeeping_lock(args.control_root / "controller"):
            bootstrap_jid: str = register_job(
                "bootstrap",
                script=bootstrap.script,
                afterok_jids=(),
                control_root=args.control_root,
                source=source,
                expected_script_sha256=bootstrap_sha256,
            )
            register_job(
                "watcher",
                script=script,
                afterok_jids=(bootstrap_jid,),
                control_root=args.control_root,
                source=source,
                expected_script_sha256=watcher_sha256,
            )
        return 0
    logger: logging.Logger = setup_logger("m495.controller", args.log_file)
    binding: dict[str, object] = {
        "training_plan_sha256": plan.sha256,
        "validation_plan_sha256": validation.sha256,
        "source_manifest_sha256": source.manifest_sha256,
        "output_root": str(args.output_root),
        "result_root": str(args.result_root),
        "nodes": args.nodes,
        "gpus_per_node": args.gpus_per_node,
        "training_qos": args.training_qos,
        "efa_setup_relative_path": (
            str(args.efa_setup_relative_path) if args.efa_setup_relative_path else None
        ),
        "efa_setup_sha256": args.efa_setup_sha256,
    }
    report(0.0)
    for _poll in range(args.max_polls):
        with submission_bookkeeping_lock(args.control_root / "controller"):
            publish_json(args.control_root / "binding.json", binding)
            complete: bool = poll_once(args, plan, validation, source, logger)
            selected_stages: int = sum(
                (args.output_root / f"stage{stage}" / "selection.json").is_file()
                for stage in (1, 2, 3)
            )
            report(100.0 * selected_stages / 3, progress_total=(selected_stages, 3))
        if complete:
            report(100.0)
            return 0
        time.sleep(args.poll_seconds)
    raise RuntimeError("watcher polling window expired; resume with the same arguments")


if __name__ == "__main__":
    raise SystemExit(main())
