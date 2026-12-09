#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Train one authenticated M6.3 relevance candidate without evaluation."""

from __future__ import annotations

# ruff: noqa: E402 -- direct-script bootstrap precedes repository imports.

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import sys
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import cast

import pyarrow as pa
import pyarrow.parquet as pq
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from m634.calibration import calibration_slice
from m634.candidate import load_frozen_vision_prefix, load_initialized_candidate
from m634.features import FrozenFeatureStore
from m634.hash_utils import file_sha256
from m634.json_utils import canonical_json
from m634.labels import LabelView, load_label_view
from m634.loss import ClassMass, require_matching_mass
from m634.native_vision import NativeVideoStore
from m634.optimizer import build_parameter_groups, create_adamw, OptimizerPeaks
from m634.pilot import (
    load_pilot_gate,
    publish_pilot_completion,
    require_pilot_gate_matches_plan,
)
from m634.plan import (
    load_run_plan_payload,
    online_vision_roster_dir_from_plan,
    source_kind_from_plan,
    V2_FIXED_PEAKS,
    V2_VISION_TAIL_LEARNING_RATE,
    vision_prefix_depth_from_plan,
)
from m634.protocols import PILOT_OPTIMIZER_STEPS, UNBUCKETED_MICROBATCH_PER_RANK_CAP
from m634.runtime import (
    authenticated_checkpoint_identity,
    AuthenticatedCheckpointCallback,
    CalibrationTraceCallback,
    CHECKPOINT_STEPS,
    collate_relevance,
    DDP_FIND_UNUSED_PARAMETERS,
    ProgressCallback,
    RelevanceDataset,
    RelevanceTrainer,
    RelevanceTrainingModule,
    require_checkpoint_model_state,
    select_resume_checkpoint,
    WallclockCheckpointCallback,
)
from m634.schema import (
    Architecture,
    ARCHITECTURES,
    HEAD_NAMES,
    HeadName,
    SourceKind,
    ViewName,
)
from m634.source import execution_source_update
from m634.spatial_only import (
    load_spatial_only_pruner,
    SpatialOnlyPruner,
    SpatialOnlyTrainingModule,
)
from stove.logging import setup_logger
from stove.progress import report
from stove.pruner import NaFlexVisionEncoder
from stove.slurm import atomic_write_text
from stove.temporal_pruner import (
    EveryLayerAddbackTrainingPruner,
    OneTimeAddbackTrainingPruner,
)
from torch.utils.data import Dataset, Subset
from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse exact artifact paths and their pinned run plan.

    Args:
        argv (Sequence[str] | None): Optional argument vector.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-plan", type=Path, required=True)
    parser.add_argument("--run-plan-sha256", required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--m41-export-dir", type=Path, required=True)
    parser.add_argument("--m41-contract-sha256", required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--vision-cache", type=Path, required=True)
    parser.add_argument("--text-cache", type=Path, required=True)
    parser.add_argument("--calibration-protocol", type=Path)
    parser.add_argument("--calibration-decision", type=Path)
    parser.add_argument("--smoke-artifact", type=Path)
    parser.add_argument("--pilot-gate", type=Path)
    parser.add_argument("--pilot-gate-sha256")
    parser.add_argument("--source-snapshot-manifest", type=Path, required=True)
    parser.add_argument("--software-environment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", choices=("auto", "never"), default="auto")
    parser.add_argument(
        "--assume-no-patch-padding",
        action="store_true",
        help="Enforce unmasked Flash spatial self-attention; check patches on CPU.",
    )
    parser.add_argument(
        "--segment-seconds",
        type=int,
        default=0,
        help="Production training budget for this allocation; zero runs to completion.",
    )
    parser.add_argument(
        "--execution-mode",
        choices=("production", "calibration", "pilot"),
        default="production",
    )
    return parser.parse_args(argv)


def _skip_completed_training(output_dir: Path, *, run_plan_sha256: str) -> bool:
    """Authenticate a terminal marker before paying model/cache setup costs.

    Args:
        output_dir (Path): This run's existing Trainer output root.
        run_plan_sha256 (str): Exact same run-plan identity used for every segment.

    Returns:
        bool: Whether a complete, same-run final export already exists.

    Raises:
        RuntimeError: A present completion marker or its terminal save conflicts.
    """
    marker: Path = output_dir / "training_complete.json"
    if not marker.exists() and not marker.is_symlink():
        return False
    if marker.is_symlink() or not marker.is_file():
        raise RuntimeError("training completion marker is unsafe")
    try:
        value: object = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError("training completion marker is malformed") from error
    if not isinstance(value, dict):
        raise RuntimeError("training completion marker is malformed")
    step: object = value.get("global_step")
    if (
        value.get("schema_version") != "m634-training-complete-v1"
        or value.get("run_plan_sha256") != run_plan_sha256
        or not isinstance(step, int)
        or isinstance(step, bool)
        or step <= 0
        or step != value.get("max_steps")
    ):
        raise RuntimeError("training completion marker differs from the run")
    checkpoint: Path = output_dir / f"checkpoint-{step}"
    identity: dict[str, object] | None = authenticated_checkpoint_identity(
        checkpoint, run_plan_sha256=run_plan_sha256
    )
    final_model: Path = output_dir / "final" / "model.safetensors"
    if (
        identity is None
        or final_model.is_symlink()
        or not final_model.is_file()
        or json.loads((checkpoint / "trainer_state.json").read_text()).get("max_steps")
        != step
    ):
        raise RuntimeError("training completion lacks its terminal checkpoint/export")
    return True


def _mapping(value: object, field: str) -> dict[str, object]:
    """Narrow one run-plan mapping.

    Args:
        value (object): Candidate value.
        field (str): Diagnostic name.

    Returns:
        dict[str, object]: Narrowed mapping.

    Raises:
        RuntimeError: The value is not a mapping.
    """
    if not isinstance(value, dict):
        raise RuntimeError(f"run-plan {field} must be an object")
    return cast(dict[str, object], value)


def _string(value: object, field: str) -> str:
    """Narrow one nonempty string.

    Args:
        value (object): Candidate value.
        field (str): Diagnostic name.

    Returns:
        str: Narrowed value.

    Raises:
        RuntimeError: The value is absent or not a string.
    """
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"run-plan {field} must be a nonempty string")
    return value


def _integer(value: object, field: str) -> int:
    """Narrow one strict integer.

    Args:
        value (object): Candidate value.
        field (str): Diagnostic name.

    Returns:
        int: Narrowed value.

    Raises:
        RuntimeError: The value is not an integer.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"run-plan {field} must be an integer")
    return value


def _number(value: object, field: str) -> float:
    """Narrow one finite number.

    Args:
        value (object): Candidate value.
        field (str): Diagnostic name.

    Returns:
        float: Narrowed value.

    Raises:
        RuntimeError: The value is not finite and numeric.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"run-plan {field} must be numeric")
    result: float = float(value)
    if not math.isfinite(result):
        raise RuntimeError(f"run-plan {field} must be finite")
    return result


def _authenticate_file(path: Path, expected_sha256: str, name: str) -> None:
    """Authenticate one immutable input file.

    Args:
        path (Path): Input path.
        expected_sha256 (str): Expected byte digest.
        name (str): Diagnostic name.

    Returns:
        None.

    Raises:
        RuntimeError: The file is unsafe, missing, or changed.
    """
    if path.is_symlink() or not path.is_file() or file_sha256(path) != expected_sha256:
        raise RuntimeError(f"{name} provenance differs from the run plan")


def _require_execution_mode(status: str, execution_mode: str) -> None:
    """Bind the public CLI mode to the plan lifecycle.

    Args:
        status (str): Run-plan status.
        execution_mode (str): Requested execution mode.

    Returns:
        None.

    Raises:
        RuntimeError: Mode and plan lifecycle disagree.
    """
    expected: str = status if status in {"calibration", "pilot"} else "production"
    if status not in {"calibration", "pilot", "speculative", "endorsed", "fixed"} or (
        execution_mode != expected
    ):
        raise RuntimeError("execution mode differs from run-plan lifecycle")


def _is_spatial_only_plan(plan: dict[str, object]) -> bool:
    """Require the explicit no-temporal model and spatial-objective pairing.

    Args:
        plan (dict[str, object]): Authenticated immutable run plan.

    Returns:
        bool: Whether a V2_no_temp or V2s_no_temp opt-in is present.

    Raises:
        RuntimeError: Architecture, objective, provenance, or V2 rates differ.
    """
    request: dict[str, object] = _mapping(plan.get("request"), "request")
    architecture: str = _string(request.get("architecture"), "architecture")
    ablation: object = plan.get("ablation")
    tagged: bool = isinstance(ablation, dict) and (
        ablation.get("version") in ("V2_no_temp", "V2s_no_temp")
        or ablation.get("objective") == "spatial_only"
    )
    if architecture != "m49_spatial" and not tagged:
        if architecture not in ARCHITECTURES:
            raise RuntimeError("unsupported training architecture")
        return False
    marker: dict[str, object] = _mapping(ablation, "spatial-only ablation")
    parent: str = _string(marker.get("parent_run_plan_sha256"), "parent run plan")
    if (
        architecture != "m49_spatial"
        or set(marker) != {"version", "objective", "parent_run_plan_sha256"}
        or marker.get("version") not in ("V2_no_temp", "V2s_no_temp")
        or marker.get("objective") != "spatial_only"
        or len(parent) != 64
        or any(character not in "0123456789abcdef" for character in parent)
        or plan.get("status") != "fixed"
        or plan.get("view") != "all_as_is"
        or source_kind_from_plan(plan) != "m49_text_so400m"
        or vision_prefix_depth_from_plan(plan) != 6
    ):
        raise RuntimeError(
            "spatial-only architecture/objective differs from a V2 no-temp ablation"
        )
    optimizer: dict[str, object] = _mapping(plan.get("optimizer"), "optimizer")
    if any(
        _number(optimizer.get(name), name) != expected
        for name, expected in (
            ("inherited_peak", V2_FIXED_PEAKS.inherited),
            ("new_path_peak", V2_FIXED_PEAKS.new_path),
            ("text_tail_peak", V2_FIXED_PEAKS.text_tail),
            ("vision_tail_peak", V2_VISION_TAIL_LEARNING_RATE),
        )
    ):
        raise RuntimeError("spatial-only optimizer rates differ from V2")
    return True


def _require_pilot_gate(
    args: argparse.Namespace,
    plan: dict[str, object],
) -> None:
    """Require both successful pilots before full all-data production.

    Args:
        args (argparse.Namespace): Runtime artifact arguments.
        plan (dict[str, object]): Authenticated run plan.

    Returns:
        None.

    Raises:
        RuntimeError: A required gate is absent, changed, or from another plan.
    """
    path: Path | None = args.pilot_gate
    digest: str | None = args.pilot_gate_sha256
    required: bool = (
        plan.get("status") in {"speculative", "endorsed"}
        and plan.get("view") == "all_as_is"
    )
    if not required:
        if path is not None or digest is not None:
            raise RuntimeError("only all_as_is production consumes a pilot gate")
        return
    if path is None or digest is None:
        raise RuntimeError("all_as_is production requires both completed pilots")
    gate: dict[str, object] = load_pilot_gate(path, expected_sha256=digest)
    require_pilot_gate_matches_plan(gate, plan)


def _require_distributed_cuda_device(
    *,
    expected_world_size: int,
    expected_nodes: int,
    expected_gpus_per_node: int,
) -> torch.device:
    """Check allocation geometry before loading model weights.

    Args:
        expected_world_size (int): Planned global process count.
        expected_nodes (int): Planned SLURM node count.
        expected_gpus_per_node (int): Planned local GPU count.

    Returns:
        torch.device: This process's CUDA device.

    Raises:
        RuntimeError: Allocation and plan geometry disagree.
    """
    observed: tuple[int, int, int] = (
        int(os.environ.get("WORLD_SIZE", "1")),
        int(os.environ.get("SLURM_NNODES", "1")),
        int(os.environ.get("LOCAL_WORLD_SIZE", "1")),
    )
    if observed != (expected_world_size, expected_nodes, expected_gpus_per_node):
        raise RuntimeError("runtime topology differs from the run plan")
    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() != expected_gpus_per_node
    ):
        raise RuntimeError("visible CUDA devices differ from the run plan")
    local_rank: int = int(os.environ.get("LOCAL_RANK", "0"))
    if not 0 <= local_rank < expected_gpus_per_node:
        raise RuntimeError("LOCAL_RANK is outside the local process range")
    device: torch.device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    return device


def _row_digest(labels: LabelView) -> str:
    """Hash the exact selected example order.

    Args:
        labels (LabelView): Loaded exact view.

    Returns:
        str: Canonical ordered-row digest.
    """
    return hashlib.sha256(
        canonical_json(list(labels.example_ids)).encode("utf-8")
    ).hexdigest()


def _require_planned_view_masses(
    labels: LabelView,
    planned_masses: dict[str, object],
) -> dict[HeadName, ClassMass]:
    """Recompute count-derived masses and match the manifest and run plan.

    The authenticated Parquet rows store a four-cell contingency table and
    cube geometry for every example.  Those scalars are sufficient to recover
    all three sample-normalized masses without decoding any packed mask.

    Args:
        labels (LabelView): Authenticated selected view and manifest masses.
        planned_masses (dict[str, object]): Run-plan class-mass mapping.

    Returns:
        dict[HeadName, ClassMass]: Exact masses recomputed from selected rows.

    Raises:
        RuntimeError: Stored counts are inconsistent, or a mass differs from
            the authenticated manifest or run plan.
    """
    summary: pa.Table = pq.read_table(
        labels.bundle.rows.path,
        columns=["cube_count", "grid_height", "grid_width", "contingency"],
    )
    source_indices: pa.Array = pa.array(labels.source_indices, type=pa.int64())
    selected: pa.Table = summary.take(source_indices)
    if selected.num_rows != len(labels):
        raise RuntimeError("selected label summary count differs")

    fractions: dict[HeadName, list[float]] = {head: [] for head in HEAD_NAMES}
    raw_rows: list[dict[str, object]] = cast(
        list[dict[str, object]], selected.to_pylist()
    )
    for raw in raw_rows:
        cube_count: object = raw.get("cube_count")
        grid_height: object = raw.get("grid_height")
        grid_width: object = raw.get("grid_width")
        contingency_value: object = raw.get("contingency")
        geometry_values: tuple[object, object, object] = (
            cube_count,
            grid_height,
            grid_width,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in geometry_values
        ):
            raise RuntimeError("stored label geometry is malformed")
        if (
            not isinstance(contingency_value, list)
            or len(contingency_value) != 4
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in contingency_value
            )
        ):
            raise RuntimeError("stored label contingency is malformed")
        cubes: int = cast(int, cube_count)
        cells_per_cube: int = cast(int, grid_height) * cast(int, grid_width)
        cell_count: int = cubes * cells_per_cube
        contingency: list[int] = cast(list[int], contingency_value)
        if sum(contingency) != cell_count:
            raise RuntimeError("stored label contingency differs from geometry")
        temporal_positive_cells: int = contingency[2] + contingency[3]
        if temporal_positive_cells % cells_per_cube != 0:
            raise RuntimeError("stored temporal contingency splits a cube")
        fractions["spatial"].append((contingency[1] + contingency[3]) / cell_count)
        fractions["temporal"].append(temporal_positive_cells / cell_count)
        fractions["joint"].append(contingency[3] / cell_count)

    masses: dict[HeadName, ClassMass] = {}
    try:
        for head in HEAD_NAMES:
            values: list[float] = fractions[head]
            masses[head] = ClassMass(
                math.fsum(values),
                math.fsum(1.0 - value for value in values),
            )
            require_matching_mass(masses[head], labels.masses[head], atol=0.0)
    except ValueError as error:
        raise RuntimeError("row-derived class mass differs from manifest") from error

    for head in HEAD_NAMES:
        planned_value: dict[str, object] = _mapping(planned_masses.get(head), head)
        planned: ClassMass = ClassMass(
            _number(planned_value.get("positive"), f"{head} positive mass"),
            _number(planned_value.get("negative"), f"{head} negative mass"),
        )
        try:
            require_matching_mass(masses[head], planned, atol=0.0)
        except ValueError as error:
            raise RuntimeError(f"runtime {head} mass differs from plan") from error
    return masses


def _prune_stale_rolling_checkpoints(
    output_dir: Path,
    *,
    run_plan_sha256: str,
) -> None:
    """Keep every epoch checkpoint and only the latest rolling checkpoint.

    Args:
        output_dir (Path): Hugging Face Trainer output root.
        run_plan_sha256 (str): Exact current run identity.

    Returns:
        None.

    Raises:
        RuntimeError: A same-run tombstone is not a real directory.

    Requirements:
        Only rank zero calls this after the current checkpoint has received its
        completion marker. Foreign, partial, and malformed checkpoint
        directories are left untouched. A stale authenticated checkpoint is
        first renamed in the same directory, so resume discovery can never see
        a checkpoint while recursive deletion is in progress.
    """
    tombstone_prefix: str = f".m634-prune-{run_plan_sha256}-"
    for tombstone in output_dir.glob(f"{tombstone_prefix}checkpoint-*"):
        if tombstone.is_symlink() or not tombstone.is_dir():
            raise RuntimeError("checkpoint prune tombstone is unsafe")
        shutil.rmtree(tombstone)
    rolling: list[tuple[int, Path]] = []
    for checkpoint in output_dir.glob("checkpoint-*"):
        identity: dict[str, object] | None = authenticated_checkpoint_identity(
            checkpoint,
            run_plan_sha256=run_plan_sha256,
        )
        if identity is not None and identity.get("epoch") is None:
            rolling.append((cast(int, identity["step"]), checkpoint))
    for _, checkpoint in sorted(rolling)[:-1]:
        tombstone: Path = checkpoint.with_name(tombstone_prefix + checkpoint.name)
        os.replace(checkpoint, tombstone)
        shutil.rmtree(tombstone)


def _pilot_recovery_identity(
    output_dir: Path,
    *,
    run_plan_sha256: str,
) -> dict[str, object]:
    """Return the latest authenticated checkpoint retained by a pilot.

    Trainer may save at the 520-step stop in addition to the ordinary step-300
    recovery point. Retention intentionally keeps only the latest rolling save,
    so finalization must discover that save rather than assume step 300 remains.

    Args:
        output_dir (Path): Pilot Trainer output root.
        run_plan_sha256 (str): Exact pilot run-plan digest.

    Returns:
        dict[str, object]: Authenticated latest checkpoint identity.

    Raises:
        RuntimeError: No complete same-run checkpoint remains.
    """
    checkpoint: Path | None = select_resume_checkpoint(
        output_dir,
        run_plan_sha256=run_plan_sha256,
    )
    if checkpoint is None:
        raise RuntimeError("pilot lacks an authenticated recovery checkpoint")
    identity: dict[str, object] | None = authenticated_checkpoint_identity(
        checkpoint,
        run_plan_sha256=run_plan_sha256,
    )
    if identity is None:
        raise RuntimeError("pilot lacks its authenticated recovery checkpoint")
    return identity


class _RetainingCheckpointCallback(AuthenticatedCheckpointCallback):
    """Authenticate saves, then bound rolling-checkpoint storage.

    Attributes:
        output_dir (Path): Trainer output root inherited from the base callback.
        run_plan_sha256 (str): Exact run identity inherited from the base callback.
        validation_ready (bool): Whether epoch markers may be published.
    """

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Publish the save identity before pruning stale rolling saves.

        Args:
            args (TrainingArguments): Trainer arguments.
            state (TrainerState): Current Trainer state.
            control (TrainerControl): Trainer control.
            **kwargs (object): Hugging Face callback values.

        Returns:
            None.
        """
        super().on_save(args, state, control, **kwargs)
        if state.is_world_process_zero:
            _prune_stale_rolling_checkpoints(
                self.output_dir,
                run_plan_sha256=self.run_plan_sha256,
            )


def main(argv: Sequence[str] | None = None) -> int:
    """Authenticate artifacts and delegate training to Hugging Face Trainer.

    Args:
        argv (Sequence[str] | None): Optional argument vector.

    Returns:
        int: Zero after training completes.

    Raises:
        RuntimeError: An essential artifact, topology, or plan binding differs.
    """
    args: argparse.Namespace = _parse_args(argv)
    if args.segment_seconds < 0 or (
        args.segment_seconds and args.execution_mode != "production"
    ):
        raise RuntimeError("only production accepts a nonnegative segment budget")
    plan: dict[str, object] = load_run_plan_payload(
        args.run_plan,
        expected_sha256=args.run_plan_sha256,
    )
    spatial_only: bool = _is_spatial_only_plan(plan)
    request: dict[str, object] = _mapping(plan.get("request"), "request")
    inputs: dict[str, object] = _mapping(plan.get("inputs"), "inputs")
    caches: dict[str, object] = _mapping(plan.get("caches"), "caches")
    geometry: dict[str, object] = _mapping(plan.get("geometry"), "geometry")
    optimizer_plan: dict[str, object] = _mapping(plan.get("optimizer"), "optimizer")
    source_kind: SourceKind = source_kind_from_plan(plan)
    vision_prefix_depth: int = vision_prefix_depth_from_plan(plan)
    online_roster_dir: Path | None = online_vision_roster_dir_from_plan(plan)
    if online_roster_dir is not None and not args.assume_no_patch_padding:
        raise RuntimeError("hybrid native vision requires the no-padding training path")
    reproducibility: dict[str, object] = _mapping(
        plan.get("reproducibility"), "reproducibility"
    )
    status: str = _string(plan.get("status"), "status")
    _require_execution_mode(status, str(args.execution_mode))
    if status == "fixed":
        if any(
            value is not None
            for value in (
                args.calibration_protocol,
                args.smoke_artifact,
                args.calibration_decision,
                inputs.get("calibration_protocol_sha256"),
                inputs.get("smoke_artifact_sha256"),
                inputs.get("calibration_decision_sha256"),
            )
        ):
            raise RuntimeError("fixed production must not bind diagnostic artifacts")
    else:
        if args.calibration_protocol is None:
            raise RuntimeError("calibrated workflow requires a calibration protocol")
        _authenticate_file(
            args.calibration_protocol,
            _string(inputs.get("calibration_protocol_sha256"), "protocol digest"),
            "calibration protocol",
        )
    _authenticate_file(
        args.source_snapshot_manifest,
        _string(
            reproducibility.get("source_snapshot_manifest_sha256"),
            "source snapshot digest",
        ),
        "source snapshot",
    )
    source_update: dict[str, str] | None = execution_source_update(
        _string(
            reproducibility.get("source_snapshot_manifest_sha256"),
            "source snapshot digest",
        )
    )
    if spatial_only and source_update is not None:
        raise RuntimeError(
            "no-temp training requires its own freshly bound source plan"
        )
    _authenticate_file(
        args.software_environment,
        _string(
            reproducibility.get("software_environment_sha256"),
            "software environment digest",
        ),
        "software environment",
    )
    if args.execution_mode == "production" and _skip_completed_training(
        args.output_dir, run_plan_sha256=args.run_plan_sha256
    ):
        setup_logger("m634.train", args.output_dir / "train.log", mode="a").info(
            "training already complete; allocation is a no-op"
        )
        report(100.0)
        return 0
    _require_pilot_gate(args, plan)
    if status in {"pilot", "endorsed"}:
        decisions: tuple[tuple[Path | None, str, str], ...] = (
            (
                args.calibration_decision,
                "calibration_decision_sha256",
                "calibration decision",
            ),
            (args.smoke_artifact, "smoke_artifact_sha256", "smoke artifact"),
        )
        for path, field, name in decisions:
            if path is None:
                raise RuntimeError(f"endorsed plan requires {name}")
            _authenticate_file(path, _string(inputs.get(field), field), name)
    architecture: Architecture = cast(
        Architecture,
        _string(request.get("architecture"), "architecture"),
    )
    view: ViewName = cast(ViewName, _string(plan.get("view"), "view"))
    world_size: int = _integer(geometry.get("world_size"), "world_size")
    nodes: int = _integer(geometry.get("nodes"), "nodes")
    gpus_per_node: int = _integer(geometry.get("gpus_per_node"), "gpus_per_node")
    microbatch: int = _integer(
        geometry.get("microbatch_per_rank"), "microbatch_per_rank"
    )
    if microbatch != UNBUCKETED_MICROBATCH_PER_RANK_CAP:
        raise RuntimeError("run-plan microbatch differs from the unbucketed cap")
    device: torch.device = _require_distributed_cuda_device(
        expected_world_size=world_size,
        expected_nodes=nodes,
        expected_gpus_per_node=gpus_per_node,
    )
    candidate: (
        OneTimeAddbackTrainingPruner
        | EveryLayerAddbackTrainingPruner
        | SpatialOnlyPruner
    ) = (
        load_spatial_only_pruner(
            args.m41_export_dir,
            expected_contract_sha256=args.m41_contract_sha256,
            device=device,
            vision_prefix_depth=vision_prefix_depth,
            assume_no_patch_padding=args.assume_no_patch_padding,
        )
        if spatial_only
        else load_initialized_candidate(
            args.candidate_dir,
            expected_directory_sha256=_string(
                inputs.get("candidate_directory_sha256"), "candidate digest"
            ),
            m41_export_dir=args.m41_export_dir,
            expected_m41_contract_sha256=args.m41_contract_sha256,
            architecture=architecture,
            device=device,
            assume_no_patch_padding=args.assume_no_patch_padding,
            source_kind=source_kind,
            vision_prefix_depth=vision_prefix_depth,
        )
    )
    labels: LabelView = load_label_view(
        args.labels_dir,
        expected_manifest_sha256=_string(
            inputs.get("labels_manifest_sha256"), "labels digest"
        ),
        view=view,
    )
    if (
        spatial_only
        and _mapping(plan["ablation"], "ablation")["version"] == "V2s_no_temp"
        and any(
            labels.bundle.rows.spatial_views[index] != "qwen_nearest32_half"
            for index in labels.source_indices
        )
    ):
        raise RuntimeError("V2s_no_temp requires only the V2s half-resolution rows")
    if _row_digest(labels) != _string(
        inputs.get("view_rows_sha256"), "view rows digest"
    ):
        raise RuntimeError("selected label order differs from the run plan")
    population_sha256: str = _string(
        caches.get("population_sha256"), "cache population digest"
    )
    vision: FrozenFeatureStore = FrozenFeatureStore(
        args.vision_cache,
        expected_manifest_sha256=_string(
            caches.get("vision_manifest_sha256"), "vision cache digest"
        ),
        expected_dataset_snapshot_sha256=population_sha256,
        expected_roster_manifest_sha256=labels.roster_manifest_sha256,
        expected_labels_manifest_sha256=labels.manifest_sha256,
        expected_m41_contract_sha256=args.m41_contract_sha256,
        kind="vision",
        expected_vision_prefix_depth=vision_prefix_depth,
    )
    text: FrozenFeatureStore = FrozenFeatureStore(
        args.text_cache,
        expected_manifest_sha256=_string(
            caches.get("text_manifest_sha256"), "text cache digest"
        ),
        expected_dataset_snapshot_sha256=population_sha256,
        expected_roster_manifest_sha256=labels.roster_manifest_sha256,
        expected_labels_manifest_sha256=labels.manifest_sha256,
        expected_m41_contract_sha256=args.m41_contract_sha256,
        kind="text",
    )
    if (vision.manifest.get("vision_half_res_only") is True) != (
        online_roster_dir is not None
    ):
        raise RuntimeError("vision cache policy differs from the run plan")
    native_vision: NativeVideoStore | None = None
    online_vision_prefix: NaFlexVisionEncoder | None = None
    if online_roster_dir is not None and any(
        labels.bundle.rows.spatial_views[index] == "naflex_native_capped"
        for index in labels.source_indices
    ):
        if vision.manifest.get("online_vision_roster_dir") != str(online_roster_dir):
            raise RuntimeError("native vision roster path differs from the cache")
        native_vision = NativeVideoStore(
            labels, online_roster_dir, args.vision_cache / "media"
        )
        online_vision_prefix = load_frozen_vision_prefix(
            args.m41_export_dir,
            expected_contract_sha256=args.m41_contract_sha256,
            device=device,
        )
    dataset: RelevanceDataset = RelevanceDataset(
        labels, vision, text, native_vision=native_vision
    )
    trainer_dataset: Dataset[dict[str, torch.Tensor]] = dataset
    max_steps: int = -1
    if args.execution_mode == "calibration":
        indices: tuple[int, ...]
        digest: str
        indices, digest = calibration_slice(
            labels.example_ids,
            seed=_integer(plan.get("seed"), "seed"),
        )
        if digest != _string(
            plan.get("calibration_slice_sha256"), "calibration slice digest"
        ):
            raise RuntimeError("calibration slice differs from the run plan")
        trainer_dataset = cast(
            Dataset[dict[str, torch.Tensor]],
            Subset(dataset, indices),
        )
        max_steps = 16
    elif args.execution_mode == "pilot":
        max_steps = _integer(plan.get("optimizer_steps"), "optimizer_steps")
        if max_steps != PILOT_OPTIMIZER_STEPS:
            raise RuntimeError("pilot stopping condition differs from the contract")
    planned_masses: dict[str, object] = _mapping(
        plan.get("class_masses"), "class_masses"
    )
    masses: dict[HeadName, ClassMass] = _require_planned_view_masses(
        labels,
        planned_masses,
    )
    module: RelevanceTrainingModule | SpatialOnlyTrainingModule = (
        SpatialOnlyTrainingModule(
            cast(SpatialOnlyPruner, candidate),
            pos_weight=masses["spatial"].pos_weight,
            activation_checkpointing=True,
        )
        if spatial_only
        else RelevanceTrainingModule(
            cast(
                OneTimeAddbackTrainingPruner | EveryLayerAddbackTrainingPruner,
                candidate,
            ),
            pos_weights={head: mass.pos_weight for head, mass in masses.items()},
            activation_checkpointing=True,
        )
    )
    peaks: OptimizerPeaks = OptimizerPeaks(
        _number(optimizer_plan.get("inherited_peak"), "inherited peak"),
        _number(optimizer_plan.get("new_path_peak"), "new-path peak"),
        _number(optimizer_plan.get("text_tail_peak"), "text-tail peak"),
        vision_tail=(
            _number(optimizer_plan.get("vision_tail_peak"), "vision-tail peak")
            if vision_prefix_depth == 6
            else None
        ),
    )
    optimizer: torch.optim.AdamW = create_adamw(build_parameter_groups(module, peaks))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = setup_logger(
        "m634.train", args.output_dir / "train.log", mode="a"
    )
    if source_update is not None and int(os.environ.get("RANK", "0")) == 0:
        source_digest: str = source_update["execution_source_manifest_sha256"]
        atomic_write_text(
            args.output_dir / f"source_update_{source_digest}.json",
            canonical_json(source_update) + "\n",
        )
        logger.info("cache-loader source update: %s", canonical_json(source_update))
    save_strategy: str = "steps" if args.execution_mode == "pilot" else "no"
    training_args: TrainingArguments = TrainingArguments(
        output_dir=str(args.output_dir),
        do_train=True,
        do_eval=False,
        eval_strategy="no",
        per_device_train_batch_size=microbatch,
        gradient_accumulation_steps=_integer(
            geometry.get("gradient_accumulation"), "gradient_accumulation"
        ),
        num_train_epochs=_number(plan.get("epochs"), "epochs"),
        max_steps=max_steps,
        learning_rate=peaks.new_path,
        lr_scheduler_type="linear",
        warmup_ratio=0.05,
        max_grad_norm=1.0,
        bf16=True,
        tf32=True,
        seed=_integer(plan.get("seed"), "seed"),
        data_seed=_integer(plan.get("seed"), "seed"),
        save_strategy=save_strategy,
        save_steps=CHECKPOINT_STEPS,
        logging_strategy="steps",
        logging_steps=1,
        report_to="none",
        remove_unused_columns=False,
        dataloader_drop_last=False,
        ddp_find_unused_parameters=DDP_FIND_UNUSED_PARAMETERS,
    )
    callbacks: list[TrainerCallback] = [ProgressCallback()]
    checkpoint_callback: _RetainingCheckpointCallback | None = None
    if args.execution_mode in {"pilot", "production"}:
        checkpoint_callback = _RetainingCheckpointCallback(
            args.output_dir,
            run_plan_sha256=args.run_plan_sha256,
            validation_ready=(
                args.execution_mode == "production" and status in {"endorsed", "fixed"}
            ),
        )
        callbacks.append(checkpoint_callback)
        if args.execution_mode == "production":
            callbacks.append(
                WallclockCheckpointCallback(segment_seconds=args.segment_seconds)
            )
    else:
        rank: int = int(os.environ.get("RANK", "0"))
        callbacks.append(
            CalibrationTraceCallback(
                args.output_dir / f"calibration_trace_rank{rank:04d}.json",
                architecture=architecture,
                multiplier=peaks.new_path / 5e-5,
                context={
                    "run_plan_sha256": args.run_plan_sha256,
                    "view": view,
                    "calibration_slice_sha256": plan.get("calibration_slice_sha256"),
                    "geometry": geometry,
                    "candidate_directory_sha256": inputs.get(
                        "candidate_directory_sha256"
                    ),
                    "labels_manifest_sha256": inputs.get("labels_manifest_sha256"),
                    "calibration_protocol_sha256": inputs.get(
                        "calibration_protocol_sha256"
                    ),
                    "source_snapshot_manifest_sha256": reproducibility.get(
                        "source_snapshot_manifest_sha256"
                    ),
                    "software_environment_sha256": reproducibility.get(
                        "software_environment_sha256"
                    ),
                    "m41_contract_sha256": args.m41_contract_sha256,
                },
                rank=rank,
                world_size=world_size,
            )
        )
    trainer: RelevanceTrainer = RelevanceTrainer(
        online_vision_prefix=online_vision_prefix,
        model=module,
        args=training_args,
        train_dataset=trainer_dataset,
        data_collator=partial(
            collate_relevance,
            assume_no_patch_padding=args.assume_no_patch_padding,
        ),
        callbacks=callbacks,
        optimizers=(optimizer, None),
    )
    resume: str | None = None
    if args.resume == "auto":
        selected: Path | None = select_resume_checkpoint(
            args.output_dir,
            run_plan_sha256=args.run_plan_sha256,
        )
        if selected is not None:
            require_checkpoint_model_state(selected, module)
            resume = str(selected)
    sample_count: int = len(dataset) if args.execution_mode != "calibration" else 512
    logger.info(
        "training mode=%s architecture=%s view=%s samples=%d resume=%s segment_seconds=%d source=%s",
        args.execution_mode,
        architecture,
        view,
        sample_count,
        resume,
        args.segment_seconds,
        os.environ.get("STOVE_SOURCE_ROOT"),
    )
    if (
        checkpoint_callback is not None
        and checkpoint_callback.validation_ready
        and resume is None
    ):
        trainer.publish_initial_checkpoint(checkpoint_callback)
    trainer.train(resume_from_checkpoint=resume)
    # Every rank must observe the completion marker before afterok can release
    # the next allocation; on_save's first barrier precedes rank-zero publication.
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
    if trainer.state.global_step < trainer.state.max_steps:
        latest: Path | None = select_resume_checkpoint(
            args.output_dir, run_plan_sha256=args.run_plan_sha256
        )
        partial_identity: dict[str, object] | None = (
            authenticated_checkpoint_identity(
                latest, run_plan_sha256=args.run_plan_sha256
            )
            if latest is not None
            else None
        )
        if (
            args.segment_seconds == 0
            or partial_identity is None
            or partial_identity["step"] != trainer.state.global_step
        ):
            raise RuntimeError("partial training lacks a published resume checkpoint")
        logger.info(
            "training segment complete steps=%d/%d resume_checkpoint=%s",
            trainer.state.global_step,
            trainer.state.max_steps,
            latest,
        )
        return 0
    if args.execution_mode == "production":
        trainer.save_model(str(args.output_dir / "final"))
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        if trainer.is_world_process_zero():
            atomic_write_text(
                args.output_dir / "training_complete.json",
                canonical_json(
                    {
                        "schema_version": "m634-training-complete-v1",
                        "run_plan_sha256": args.run_plan_sha256,
                        "global_step": trainer.state.global_step,
                        "max_steps": trainer.state.max_steps,
                    }
                )
                + "\n",
            )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
    elif args.execution_mode == "pilot":
        identity: dict[str, object] = _pilot_recovery_identity(
            args.output_dir,
            run_plan_sha256=args.run_plan_sha256,
        )
        if trainer.is_world_process_zero():
            publish_pilot_completion(
                args.output_dir / "pilot_completion.json",
                plan,
                run_plan_sha256=args.run_plan_sha256,
                global_step=trainer.state.global_step,
                recovery_checkpoint=identity,
            )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
    logger.info("training complete steps=%d", trainer.state.global_step)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
