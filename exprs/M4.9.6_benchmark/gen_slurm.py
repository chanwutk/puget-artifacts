#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Render or submit one source-authenticated M4.9 stage/model launcher."""

from __future__ import annotations

import argparse
import logging
import re
import shlex
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

# Entrypoints may also be loaded by the full training graph through runpy.
EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
for module_root in (
    REPO_ROOT,
    EXPERIMENT_DIR,
    REPO_ROOT / "exprs/M4.9.1_model_designs",
    REPO_ROOT / "exprs/M4.9.4_pretraining",
    REPO_ROOT / "exprs/M4.9.5_validation",
    REPO_ROOT / "exprs/M4.1_pruner_pretrain",
):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from m494 import load_training_plan, TrainingPlan  # noqa: E402
from m496 import load_selected_model  # noqa: E402
from m496.graph import _registered_jids, _write_script, NICE  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.paths import logs_dir, progress_dir  # noqa: E402
from stove.slurm import (  # noqa: E402
    AuthenticatedScriptBatch,
    capture_script_identity,
    DirectoryBootstrap,
    preflight_authenticated_scripts,
    prepare_source_snapshot,
    render_directory_bootstrap,
    render_run_step,
    render_sbatch_header,
    ScriptIdentity,
    source_submission_receipt_path,
    SourceSnapshot,
    submission_bookkeeping_lock,
    submit_authenticated_script,
    SubmittedScript,
    verify_source_snapshot,
    write_jids,
    write_source_submission_receipt,
)

# Launcher and children retain the existing shared-queue eager recipe.
EXPERIMENT: str = "M4.9.6_benchmark"
CONDA_ENV: str = "stove-m21"
QOS: str = "h200_shared"


def render_launcher(
    *,
    source: SourceSnapshot,
    training_plan_path: Path,
    training_plan_sha256: str,
    selection_path: Path,
    stage: int,
    output_root: Path,
    control_root: Path,
    script_path: Path,
) -> Path:
    """Render one immutable-source CPU launcher without reading its selection.

    Args:
        source (SourceSnapshot): Authenticated execution source.
        training_plan_path (Path): Immutable all-stage plan.
        training_plan_sha256 (str): Expected semantic training plan digest.
        selection_path (Path): Eventual terminal stage selection.
        stage (int): One-based stage.
        output_root (Path): Unique external stage/model results.
        control_root (Path): Unique durable plan and child receipts.
        script_path (Path): Generated script destination.

    Returns:
        Path: Rendered source-bound script.

    Raises:
        ValueError: Paths, stage, or training plan identity differs.
        RuntimeError: An existing generated script has different bytes.
    """
    paths: tuple[Path, ...] = (
        training_plan_path,
        selection_path,
        output_root,
        control_root,
        script_path,
    )
    if any(not path.is_absolute() for path in paths):
        raise ValueError("launcher artifact paths must be absolute")
    if isinstance(stage, bool) or stage not in {1, 2, 3}:
        raise ValueError("launcher stage must be one, two, or three")
    training: TrainingPlan = load_training_plan(
        training_plan_path, training_plan_sha256
    )
    tag: str = f"{training.design_name}_s{stage}"
    header: str = render_sbatch_header(
        job_name=f"m496_launch_{tag}",
        partition="h200",
        qos=QOS,
        nodes=1,
        ntasks=1,
        gres=None,
        cpus_per_task=2,
        mem="16G",
        time="00:30:00",
        output=str(logs_dir(EXPERIMENT) / f"launch_{tag}_%j.out"),
        error=str(logs_dir(EXPERIMENT) / f"launch_{tag}_%j.err"),
        trailing_lines=(
            "#SBATCH --requeue",
            "#SBATCH --open-mode=append",
            f"#SBATCH --nice={NICE}",
        ),
    )
    command: tuple[str, ...] = (
        "python",
        "exprs/M4.9.6_benchmark/controller.py",
        "--training-plan",
        str(training_plan_path),
        "--training-plan-sha256",
        training.sha256,
        "--selection",
        str(selection_path),
        "--stage",
        str(stage),
        "--source-snapshot",
        str(source.path),
        "--source-manifest-sha256",
        source.manifest_sha256,
        "--output-root",
        str(output_root),
        "--control-root",
        str(control_root),
        "--log-file",
        str(output_root / "logs" / "launcher.log"),
    )
    text: str = (
        header
        + "\n\n"
        + render_run_step(CONDA_ENV, str(source.path), source_snapshot=source)
        + "\n\nset -euo pipefail\nexport PYTHONUNBUFFERED=1\n"
        + shlex.join(command)
        + "\n"
    )
    _write_script(script_path, text)
    return script_path


def submit_launcher(
    script: Path,
    *,
    source: SourceSnapshot,
    jid_manifest: Path,
    preflight: AuthenticatedScriptBatch | None = None,
) -> SubmittedScript:
    """Submit or reuse one launcher/bootstrap with atomic accepted-job receipts.

    Args:
        script (Path): Exact source-bound script.
        source (SourceSnapshot): Expected execution source.
        jid_manifest (Path): Durable JID/receipt root.
        preflight (AuthenticatedScriptBatch | None): Common graph preflight.

    Returns:
        SubmittedScript: Newly accepted or authenticated existing job.

    Raises:
        RuntimeError: Partial intent or source/script identity differs.
    """
    with submission_bookkeeping_lock(jid_manifest):
        recovered: tuple[str, ...] | None = _registered_jids(
            jid_manifest,
            expected_scripts=(script,),
            source=source,
        )
        if recovered is not None:
            return SubmittedScript(
                recovered[0],
                *capture_script_identity(script, repository_root=source.path),
            )
        batch: AuthenticatedScriptBatch = preflight or preflight_authenticated_scripts(
            (script,),
            repository_root=source.path,
        )
        if batch.source_snapshot != source:
            raise RuntimeError("launcher script binds a different source snapshot")
        identity: ScriptIdentity = capture_script_identity(
            script, repository_root=source.path
        )
        if identity not in batch.script_identities:
            raise RuntimeError("launcher script changed after common preflight")
        # A lost scheduler reply leaves intent behind and cannot duplicate a job.
        write_source_submission_receipt(jid_manifest, source, ())
        submitted: SubmittedScript = submit_authenticated_script(
            script,
            # The shared bootstrap renderer has no niceness argument. Pin its
            # submission too; inherited SBATCH_* controls are stripped safely.
            sbatch_options=(f"--nice={NICE}",),
            project_root=source.path,
            repository_root=source.path,
            expected_source_snapshot=source,
            expected_script_sha256=identity.script_sha256,
            verify_contents=False,
        )
        write_source_submission_receipt(jid_manifest, source, (submitted,))
        write_jids(jid_manifest, (submitted.jid,))
        return submitted


def _completed_summarizer(jid: str) -> None:
    """Require native accounting evidence before omitting an aged dependency.

    Args:
        jid (str): Explicit summarizer job ID supplied by the operator.

    Returns:
        None.

    Raises:
        ValueError: The JID is not numeric.
        RuntimeError: Accounting does not prove exact successful completion.
    """
    if re.fullmatch(r"[1-9][0-9]*", jid) is None:
        raise ValueError("summarizer JID must be numeric")
    accounted: subprocess.CompletedProcess[str] = subprocess.run(
        [
            "sacct",
            "-n",
            "-X",
            "-j",
            jid,
            "--format=JobIDRaw,State,ExitCode",
            "--parsable2",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    rows: list[list[str]] = [
        line.strip().split("|")
        for line in accounted.stdout.splitlines()
        if line.strip()
    ]
    if accounted.returncode != 0 or not any(
        row[:3] == [jid, "COMPLETED", "0:0"] for row in rows
    ):
        raise RuntimeError(
            "summarizer accounting does not prove COMPLETED with exit 0:0"
        )


def _parser() -> argparse.ArgumentParser:
    """Build the standalone launcher submission CLI.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-plan", type=Path, required=True)
    parser.add_argument("--training-plan-sha256")
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--afterok-jid", action="append", default=[])
    parser.add_argument("--completed-summarizer-jid")
    parser.add_argument("--source-snapshot", type=Path)
    parser.add_argument("--source-manifest-sha256")
    parser.add_argument("--submit", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Render or submit one launcher behind its own validation summarizer.

    Args:
        argv (Sequence[str] | None): Optional explicit arguments.

    Returns:
        int: Zero after rendering or accepted submission.

    Raises:
        ValueError: Dependency, source pin, or absolute paths are missing.
        RuntimeError: Submission cannot safely recover existing bookkeeping.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    if any(
        not path.is_absolute()
        for path in (
            args.training_plan,
            args.selection,
            args.output_root,
            args.control_root,
        )
    ):
        raise ValueError("launcher artifact paths must be absolute")
    if bool(args.source_snapshot) != bool(args.source_manifest_sha256):
        raise ValueError(
            "source snapshot and manifest SHA-256 must be supplied together"
        )
    if not args.source_snapshot and not args.submit:
        raise ValueError("preview requires an authenticated source snapshot")
    training: TrainingPlan = load_training_plan(
        args.training_plan, args.training_plan_sha256
    )
    dependencies: tuple[str, ...] = tuple(dict.fromkeys(args.afterok_jid))
    if any(re.fullmatch(r"[1-9][0-9]*", jid) is None for jid in dependencies):
        raise ValueError("afterok JIDs must be numeric")
    if not dependencies:
        if not args.completed_summarizer_jid:
            raise ValueError(
                "supply --afterok-jid or authenticated --completed-summarizer-jid evidence"
            )
        load_selected_model(
            args.selection,
            expected_training_plan_sha256=training.sha256,
            design_name=training.design_name,
            base_revision=training.base_revision,
            so400m_revision=training.so400m_revision,
            expected_stage=args.stage,
        )
        _completed_summarizer(args.completed_summarizer_jid)
    source: SourceSnapshot = (
        verify_source_snapshot(
            args.source_snapshot, expected_manifest_sha256=args.source_manifest_sha256
        )
        if args.source_snapshot
        else prepare_source_snapshot(REPO_ROOT)
    )
    # Control roots must be unique per stage/model and login writable.
    with submission_bookkeeping_lock(args.control_root / "submit.transaction"):
        logger: logging.Logger = setup_logger(
            "m496.gen_slurm", args.control_root / "submission.log", mode="a"
        )
        script: Path = args.control_root / "launcher.gen.slurm"
        launcher_manifest: Path = args.control_root / "launcher.jids.txt"
        receipt: Path = source_submission_receipt_path(launcher_manifest)
        if (
            launcher_manifest.exists()
            or launcher_manifest.is_symlink()
            or receipt.exists()
            or receipt.is_symlink()
        ):
            # Refuse partial launcher intent before submitting even a bootstrap.
            _registered_jids(
                launcher_manifest, expected_scripts=(script,), source=source
            )
        # Render to a separate deterministic path; the submitted path includes
        # exact dependency bytes and is never overwritten on retry.
        base_script: Path = render_launcher(
            source=source,
            training_plan_path=args.training_plan,
            training_plan_sha256=training.sha256,
            selection_path=args.selection,
            stage=args.stage,
            output_root=args.output_root,
            control_root=args.control_root,
            script_path=args.control_root / "launcher.base.gen.slurm",
        )
        bootstrap: DirectoryBootstrap = render_directory_bootstrap(
            repository_root=REPO_ROOT,
            scratch=args.control_root,
            source_snapshot=source,
            directories=(logs_dir(EXPERIMENT), progress_dir(), args.output_root),
            tag=f"m496_{training.design_name}_s{args.stage}",
            namespace=EXPERIMENT,
            qos=QOS,
        )
        # Authenticate both scripts before the first scheduler mutation.
        preflight: AuthenticatedScriptBatch = preflight_authenticated_scripts(
            (bootstrap.script, base_script),
            repository_root=source.path,
        )
        if not args.submit:
            return 0
        bootstrap_job: SubmittedScript = submit_launcher(
            bootstrap.script,
            source=source,
            jid_manifest=bootstrap.jid_manifest,
            preflight=preflight,
        )
        all_dependencies: tuple[str, ...] = (*dependencies, bootstrap_job.jid)
        dependency_line: str = "#SBATCH --dependency=afterok:" + ":".join(
            all_dependencies
        )
        script_text: str = base_script.read_text(encoding="utf-8")
        _write_script(
            script, script_text.replace("\n\n", "\n" + dependency_line + "\n\n", 1)
        )
        accepted: SubmittedScript = submit_launcher(
            script,
            source=source,
            jid_manifest=launcher_manifest,
        )
        logger.info(
            "launcher jid=%s stage=%d design=%s",
            accepted.jid,
            args.stage,
            training.design_name,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
