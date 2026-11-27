#!/usr/bin/env python3
"""Submit full-data benchmarks now, or once V2s epoch-four validation completes.

Reuse the existing selection, deployment, evaluator and submission boundaries.
The waiting mode is a zero-GPU SLURM workload, independent of the Codex session.
"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import sys
import time
from collections.abc import Sequence
from pathlib import Path

# Direct entrypoints need the existing experiment packages on their import path.
EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
for module_root in (
    REPO_ROOT,
    EXPERIMENT_DIR,
    REPO_ROOT / "exprs/M4.9.6_benchmark",
    REPO_ROOT / "exprs/M6.3.5_validation",
):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from m496.deployment import (  # noqa: E402
    model_args as baseline_args,
    OperatingPoint,
    SelectedModel,
)
from m496.plan import load_plan as load_baseline_plan, SelectionBinding  # noqa: E402
from m635 import load_plan, load_result, ValidationPlan, ValidationResult  # noqa: E402
from m636.deployment import (  # noqa: E402
    canonical_json,
    DATASETS,
    DatasetSpec,
    DeploymentInput,
    file_sha256,
    load_deployment_input,
    model_args,
)
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report_safe as report  # noqa: E402
from stove.slurm import (  # noqa: E402
    atomic_write_text,
    IndependentSubmissionResult,
    render_run_step,
    render_sbatch_header,
    SourceSnapshot,
    submit_independent_with_provenance,
    verify_source_snapshot,
)

# Measured full V2 E3 timings: about 1.0--1.8 hours per group, not hard-dev sizes.
GROUP_SIZES: dict[str, int] = {
    "videomme": 1,
    "longvideobench": 2,
    "mvbench": 8,
    "hlvid": 2,
}
# Match the previously compared fine-token budgets; coarse m=2 is outside them.
KEEP_RATIOS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4)
# Preserve full-data modulo membership across both compared models.
NUM_SLICES: int = 16


def choose_best(plan: ValidationPlan, minimum_epoch: int) -> ValidationResult | None:
    """Select the best completed loss only after the requested epoch validates.

    Args:
        plan (ValidationPlan): Authenticated V2s validation population and run.
        minimum_epoch (int): Epoch that must have a ready marker and result.

    Returns:
        ValidationResult | None: Best completed epoch, or None while waiting.

    Raises:
        ValueError: A result mixes runs, populations or checkpoint markers.
    """
    if not (plan.training_run / "ready" / f"epoch_{minimum_epoch:03d}.json").is_file():
        return None
    if not (plan.result_root / f"epoch_{minimum_epoch:03d}.json").is_file():
        return None
    results: list[ValidationResult] = []
    for epoch in range(plan.expected_epochs + 1):
        path: Path = plan.result_root / f"epoch_{epoch:03d}.json"
        if not path.is_file():
            if epoch <= minimum_epoch:
                return None
            continue
        result: ValidationResult = load_result(path)
        marker: dict[str, object] = json.loads(
            (plan.training_run / "ready" / f"epoch_{epoch:03d}.json").read_text()
        )
        # Benchmark selection needs the completed model identity, not Trainer's
        # optimizer/RNG resume machinery (which would import both model stacks).
        checkpoint: Path = Path(result.checkpoint)
        identity: dict[str, object] = json.loads(
            (checkpoint / "m634_checkpoint.json").read_text()
        )
        if (
            result.epoch != epoch
            or result.run_plan_sha256 != plan.run_plan_sha256
            or result.validation_plan_sha256 != plan.plan_sha256
            or marker.get("schema_version")
            not in {"m634-epoch-ready-v1", "m634-epoch-ready-v2"}
            or marker.get("run_plan_sha256") != plan.run_plan_sha256
            or marker.get("epoch") != epoch
            or marker.get("step") != result.step
            or marker.get("checkpoint") != result.checkpoint
            or identity.get("schema_version") != "m634-hf-checkpoint-v2"
            or identity.get("run_plan_sha256") != plan.run_plan_sha256
            or identity.get("epoch") != epoch
            or identity.get("step") != result.step
            or checkpoint.is_symlink()
        ):
            raise ValueError(f"epoch {epoch} validation/ready identity differs")
        results.append(result)
    identities: set[tuple[str, int, int]] = {
        (
            r.validation_source_manifest_sha256,
            r.all_view.sample_count,
            r.temporal_view.sample_count,
        )
        for r in results
    }
    if len(identities) != 1:
        raise ValueError("validation results mix source or population identities")
    # Include initialization, as in the previous manual V2 best-loss selection.
    return min(
        results,
        key=lambda r: (r.all_view.combined_loss, r.all_view.joint_loss, r.epoch),
    )


def render_worker(
    source: SourceSnapshot,
    *,
    model_name: str,
    arguments: str,
    dataset: str,
    task: str,
    keep_ratio: float,
    output: Path,
    group_size: int,
) -> str:
    """Render a grouped one-GPU job without changing full-data membership.

    Args:
        source (SourceSnapshot): Authenticated immutable worker implementation.
        model_name (str): M4.9 spatial or M6.3 temporal evaluator wrapper.
        arguments (str): Exact authenticated model arguments.
        dataset (str): Output namespace.
        task (str): Native evaluator task or task group.
        keep_ratio (float): Fine-token retention budget.
        output (Path): Isolated dataset/budget result root.
        group_size (int): Sequential slices sharing one loaded model.

    Returns:
        str: Source-bound SLURM array, with a 2.5-hour safety limit.
    """
    output.mkdir(parents=True, exist_ok=True)
    logs: Path = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    command: list[str] = [
        "python",
        "exprs/M6.3.6_benchmark/run_full_slice.py",
        "--model-name",
        model_name,
        "--model-args",
        arguments,
        "--dataset",
        dataset,
        "--task",
        task,
        "--num-slices",
        str(NUM_SLICES),
        "--slices-per-job",
        str(group_size),
        "--output-dir",
        str(output),
        "--source-manifest-sha256",
        source.manifest_sha256,
    ]
    return "\n\n".join(
        (
            render_sbatch_header(
                job_name=f"m636_full_{'s1' if model_name.endswith('m49') else 'v2s'}_{dataset}_k{keep_ratio:g}",
                qos="h200_mrs_2_high",
                nodes=1,
                ntasks=1,
                gres="gpu:1",
                cpus_per_task=16,
                mem="128G",
                time="02:30:00",
                array=f"0-{NUM_SLICES - group_size}:{group_size}",
                output=str(logs / "full_%A_%a.out"),
                error=str(logs / "full_%A_%a.err"),
                trailing_lines=(
                    "#SBATCH --requeue",
                    "#SBATCH --open-mode=append",
                    "#SBATCH --nice=0",
                ),
            ),
            render_run_step("stove-m21", str(source.path), source_snapshot=source),
            "set -euo pipefail\nexport PYTHONUNBUFFERED=1\n"
            + shlex.join(command)
            + ' --slice-id "${SLURM_ARRAY_TASK_ID}"\n',
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Authenticate a campaign and submit it once; waiting uses no GPUs.

    Args:
        argv (Sequence[str] | None): Explicit CLI tokens, or process arguments.

    Returns:
        int: Zero after all sixteen arrays are accepted, or for an existing receipt.

    Raises:
        RuntimeError: Waiting expires, source changes or submission is incomplete.
        ValueError: Selection or validation identity differs.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    mode: argparse._MutuallyExclusiveGroup = parser.add_mutually_exclusive_group(
        required=True
    )
    mode.add_argument("--baseline-plan", type=Path)
    mode.add_argument("--validation-plan", type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--source-snapshot", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--checkout-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--await-epoch", type=int, default=4)
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--max-polls", type=int, default=2016)
    args: argparse.Namespace = parser.parse_args(argv)
    source: SourceSnapshot = verify_source_snapshot(
        args.source_snapshot,
        expected_manifest_sha256=args.source_manifest_sha256,
    )
    control: Path = args.control_root
    control.mkdir(parents=True, exist_ok=True)
    request: str = canonical_json(
        {
            "plan": str(args.baseline_plan or args.validation_plan),
            "plan_sha256": args.plan_sha256,
            "source_manifest_sha256": source.manifest_sha256,
            "output_root": str(args.output_root),
            "await_epoch": args.await_epoch,
            "groups": GROUP_SIZES,
            "keep_ratios": KEEP_RATIOS,
        }
    )
    identity: Path = control / "campaign_request.json"
    manifest: Path = control / "full.jids.txt"
    receipt_path: Path = manifest.with_name(manifest.name + ".source.json")
    if (manifest.exists() or receipt_path.exists()) and not identity.is_file():
        raise ValueError("existing submission has no campaign request identity")
    if identity.exists() and identity.read_text().strip() != request:
        raise ValueError("campaign control directory belongs to a different request")
    atomic_write_text(identity, request)
    # Never blindly repeat a possibly accepted submission after a crash/requeue.
    if manifest.exists() or manifest.with_name(manifest.name + ".source.json").exists():
        receipt: dict[str, object] = json.loads(
            manifest.with_name(manifest.name + ".source.json").read_text()
        )
        submissions: object = receipt.get("submissions")
        source_receipt: object = receipt.get("source_snapshot")
        receipt_jids: list[str] = (
            [str(row.get("jid")) for row in submissions if isinstance(row, dict)]
            if isinstance(submissions, list)
            else []
        )
        if (
            not isinstance(submissions, list)
            or len(submissions) != 16
            or not manifest.is_file()
            or not isinstance(source_receipt, dict)
            or source_receipt.get("manifest_sha256") != source.manifest_sha256
            or manifest.read_text().replace(",", " ").split() != receipt_jids
        ):
            raise RuntimeError(
                "partial/ambiguous campaign receipt requires reconciliation"
            )
        return 0
    logger: logging.Logger = setup_logger(
        "m636.full.campaign", args.output_root / "campaign.log", mode="a"
    )
    arguments_by_cell: dict[tuple[str, float], str] = {}
    model_name: str
    selected_record: dict[str, object]
    if args.baseline_plan is not None:
        binding: SelectionBinding = load_baseline_plan(
            args.baseline_plan, expected_sha256=args.plan_sha256
        ).selections[0]
        selected: SelectedModel = binding.selected_model()
        if binding.design_name != "text_so400m" or binding.stage != 1:
            raise ValueError("baseline must be M4.9 text Stage-1 best AP")
        model_name = "qwen35_multires_m49"
        selected_record = {
            "selection": str(binding.selection_path),
            "selection_sha256": binding.selection_sha256,
        }
        for ratio in KEEP_RATIOS:
            for spec in DATASETS:
                arguments_by_cell[spec.dataset, ratio] = baseline_args(
                    selected,
                    spec.dataset,
                    OperatingPoint(f"topk_r{round(ratio * 100):03d}", "topk", ratio),
                )
    else:
        plan: ValidationPlan = load_plan(
            args.validation_plan, expected_sha256=args.plan_sha256
        )
        best: ValidationResult | None = None
        for poll in range(args.max_polls):
            best = choose_best(plan, args.await_epoch)
            if best is not None:
                break
            logger.info(
                "waiting for epoch %d ready and validated; poll=%d",
                args.await_epoch,
                poll,
            )
            report(0.0)
            time.sleep(args.poll_seconds)
        if best is None:
            raise RuntimeError("epoch-four benchmark readiness window expired")
        result_path: Path = plan.result_root / f"epoch_{best.epoch:03d}.json"
        deployment: DeploymentInput = load_deployment_input(
            result_path,
            expected_validation_sha256=file_sha256(result_path),
            checkpoint=Path(best.checkpoint),
            expected_checkpoint_sha256=best.checkpoint_model_sha256,
        )
        model_name = "qwen35_multires_m63"
        selected_record = {
            "epoch": best.epoch,
            "combined_loss": best.all_view.combined_loss,
            "validation_result": str(result_path),
            "validation_result_sha256": file_sha256(result_path),
        }
        for ratio in KEEP_RATIOS:
            for spec in DATASETS:
                arguments_by_cell[spec.dataset, ratio] = (
                    model_args(deployment, spec.dataset)
                    + f",m63_source_kind=m49_text_so400m,gate_mode=topk,keep_ratio={ratio:g}"
                )
    atomic_write_text(control / "selected.json", canonical_json(selected_record))
    scripts: list[Path] = []
    for (dataset, ratio), arguments in arguments_by_cell.items():
        spec: DatasetSpec = next(spec for spec in DATASETS if spec.dataset == dataset)
        script: Path = control / f"{dataset}_k{ratio:g}.gen.slurm"
        text: str = render_worker(
            source,
            model_name=model_name,
            arguments=arguments,
            dataset=dataset,
            task=spec.task,
            keep_ratio=ratio,
            output=args.output_root / f"k_{str(ratio).replace('.', 'p')}" / dataset,
            group_size=GROUP_SIZES[dataset],
        )
        if script.exists() and script.read_text() != text:
            raise RuntimeError("existing campaign script identity differs")
        atomic_write_text(script, text)
        scripts.append(script)
    submission: IndependentSubmissionResult = submit_independent_with_provenance(
        scripts,
        project_root=source.path,
        repository_root=args.checkout_root,
        jid_manifest=manifest,
    )
    if len(submission.submissions) != len(scripts):
        raise RuntimeError("not every full-benchmark array was accepted")
    logger.info(
        "submitted %d arrays (136 GPU tasks): %s", len(scripts), selected_record
    )
    report(100.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
