# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Frozen M4.9 fixed-k hard-dev deployment boundary."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Literal, NamedTuple

from stove.paths import artifacts_root
from stove.pruner import M41_BATCHING_CONTRACT, M41_OVERLAY_GEOMETRY_CONTRACT

EXPERIMENT_DIR: Path = Path(__file__).resolve().parents[1]
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
M495_ROOT: Path = REPO_ROOT / "exprs/M4.9.5_validation"
for module_root in (REPO_ROOT, M495_ROOT):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from m495 import (  # noqa: E402
    authenticate_selection_payload,
    load_selection,
    StageSelection,
)
from m495.contract import file_sha256  # noqa: E402

MODEL_NAME: str = "qwen35_multires_m49"
SLICE_SCHEMA: str = "m496-hard-dev-slice-v1"
NUM_SLICES: int = 16
QWEN_REVISION: str = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
# Exact ABI-compatible geometry extension used by the frozen M4.8 protocol.
CYTHON_SHA256: str = "b508507ff52e632b239316d224e01dab4e43f5181aa80324e34c55c0baebd8b5"
# Reuse the existing artifact; immutable source snapshots cannot build in place.
CYTHON_RELATIVE: Path = Path(
    "M2.4_rl_budget_accuracy/results/cython/"
    "geom-8957e1d97c16ada244fe58e8836661af831f66397326c0c2c05460a245f5b7a6-"
    "9924e51994be63d82b7b3b9f37ff62fd4cca750fe8fd694238a16276a7f7971a/"
    "geom.cpython-311-x86_64-linux-gnu.so"
)
SHA256_PATTERN: re.Pattern[str] = re.compile(r"[0-9a-f]{64}")


class DatasetSpec(NamedTuple):
    """One hard-dev dataset and native evaluator task.

    Attributes:
        dataset (str): Stable output namespace.
        task (str): Native task or group.
    """

    dataset: str
    task: str


DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec("videomme", "videomme"),
    DatasetSpec("longvideobench", "longvideobench_val_v"),
    DatasetSpec("mvbench", "mvbench"),
    DatasetSpec("hlvid", "hlvid"),
)


class OperatingPoint(NamedTuple):
    """One deployment-time mask rule.

    Attributes:
        tag (str): Stable result namespace.
        mode (Literal["topk", "threshold"]): Selection rule.
        value (float): Fine-token ratio or sigmoid threshold.
    """

    tag: str
    mode: Literal["topk", "threshold"]
    value: float


FIXED_K_POINTS: tuple[OperatingPoint, ...] = tuple(
    OperatingPoint(f"topk_r{round(ratio * 100):03d}", "topk", ratio)
    for ratio in (0.1, 0.2, 0.3, 0.4)
)
# Authenticate historical r050 artifacts without scheduling more r050 work.
_RETIRED_K_POINT: OperatingPoint = OperatingPoint("topk_r050", "topk", 0.5)
THRESHOLD_POINT: OperatingPoint = OperatingPoint("threshold_p050", "threshold", 0.5)


def operating_points(*, include_threshold: bool = False) -> tuple[OperatingPoint, ...]:
    """Return the required four fixed-k points and optional diagnostic threshold.

    Args:
        include_threshold (bool): Include threshold 0.5 after fixed-k points.

    Returns:
        tuple[OperatingPoint, ...]: Frozen operating points.
    """
    return FIXED_K_POINTS + ((THRESHOLD_POINT,) if include_threshold else ())


class SelectedModel(NamedTuple):
    """Authenticated stage winner and architecture mode.

    Attributes:
        selection (StageSelection): Exact best-AP handoff.
        selection_sha256 (str): Selection self-digest.
        design_name (str): Frozen M4.9 architecture arm.
        base_revision (str): Immutable base tower revision.
        so400m_revision (str): Immutable SO400M tower revision.
    """

    selection: StageSelection
    selection_sha256: str
    design_name: str
    base_revision: str
    so400m_revision: str


def load_selected_model(
    selection_path: Path,
    *,
    expected_training_plan_sha256: str,
    design_name: str,
    base_revision: str,
    so400m_revision: str,
    expected_stage: int = 3,
) -> SelectedModel:
    """Authenticate the terminal best-AP winner used by every benchmark slice.

    Args:
        selection_path (Path): ``stageN/selection.json``.
        expected_training_plan_sha256 (str): Exact all-stage plan identity.
        design_name (str): One M4.9 design name.
        base_revision (str): Immutable base tower revision.
        so400m_revision (str): Immutable SO400M tower revision.
        expected_stage (int): One-based stage, default three for older callers.

    Returns:
        SelectedModel: Fully bound deployment input.

    Raises:
        ValueError: Provenance, architecture, or checkpoint bytes differ.
    """
    if design_name not in {"base", "text_so400m", "both_so400m", "wide_so400m"}:
        raise ValueError("unsupported M4.9 design")
    if any(
        re.fullmatch(r"[0-9a-f]{40}", revision) is None
        for revision in (base_revision, so400m_revision)
    ):
        raise ValueError("M4.9 tower revisions must be immutable commits")
    selection: StageSelection = load_selection(
        selection_path,
        expected_training_plan_sha256=expected_training_plan_sha256,
        expected_stage=expected_stage,
    )
    authenticate_selection_payload(selection)
    return SelectedModel(
        selection, selection.sha256, design_name, base_revision, so400m_revision
    )


def model_args(
    value: SelectedModel,
    dataset: str,
    point: OperatingPoint,
) -> str:
    """Build isolated M4.9 evaluator arguments without changing model bytes.

    Args:
        value (SelectedModel): Authenticated selected model.
        dataset (str): One frozen hard-dev dataset.
        point (OperatingPoint): Fixed-k, historical r050, or optional threshold rule.

    Returns:
        str: Complete comma-separated evaluator model arguments.

    Raises:
        ValueError: Dataset, point, or pinned geometry artifact is invalid.
        RuntimeError: The artifact root is not configured.
        OSError: The geometry artifact cannot be read.
    """
    if dataset not in {spec.dataset for spec in DATASETS}:
        raise ValueError("unsupported hard-dev dataset")
    if point not in (*operating_points(include_threshold=True), _RETIRED_K_POINT):
        raise ValueError("unsupported operating point")
    cython_module: Path = artifacts_root() / CYTHON_RELATIVE
    if (
        not cython_module.is_absolute()
        or cython_module.is_symlink()
        or not cython_module.is_file()
    ):
        raise ValueError(
            "hard-dev Cython geometry helper must be an absolute regular file"
        )
    if file_sha256(cython_module) != CYTHON_SHA256:
        raise ValueError("hard-dev Cython geometry helper digest differs")
    parts: list[str] = [
        "pretrained=Qwen/Qwen3.5-9B",
        f"pretrained_revision={QWEN_REVISION}",
        "max_frames_num=512",
        "geometry_mode=nearest32",
        "decode_resize_mode=native_pil_bicubic",
    ]
    if dataset == "hlvid":
        parts.append("source_cap=2560x1440")
    parts.extend(
        (
            "max_pixels=1099511627776",
            "fps=1",
            "frame_floor=64",
            "frame_divisor=2",
            "measure_ttft=true",
            "scorer_compile=false",
            "cython=true",
            f"cython_module={cython_module}",
            f"cython_module_sha256={CYTHON_SHA256}",
            "pruner=m49",
            f"m49_checkpoint={value.selection.checkpoint}",
            f"m49_checkpoint_marker_sha256={value.selection.checkpoint_marker_sha256}",
            f"m49_policy_sha256={value.selection.policy_sha256}",
            f"m49_training_plan_sha256={value.selection.training_plan_sha256}",
            f"m49_stage={value.selection.stage}",
            f"m49_epoch={value.selection.best_epoch}",
            f"m49_design_name={value.design_name}",
            f"m49_base_revision={value.base_revision}",
            f"m49_so400m_revision={value.so400m_revision}",
            "m49_score_batch_size=512",
            f"m49_geometry_contract={M41_OVERLAY_GEOMETRY_CONTRACT}",
            f"m49_batching_contract={M41_BATCHING_CONTRACT}",
            f"m49_selection_sha256={value.selection_sha256}",
            f"gate_mode={point.mode}",
            f"keep_ratio={point.value if point.mode == 'topk' else 0.0}",
            f"gate_threshold={point.value if point.mode == 'threshold' else 0.0}",
            "coarse_m=2",
            "coarse_in_budget=false",
        )
    )
    return ",".join(parts)


def slice_contract(
    value: SelectedModel,
    spec: DatasetSpec,
    point: OperatingPoint,
    *,
    benchmark_plan_sha256: str,
    benchmark_source_sha256: str,
) -> dict[str, object]:
    """Build the immutable marker identity shared by a 16-slice array.

    Args:
        value (SelectedModel): Authenticated selected model.
        spec (DatasetSpec): Dataset/task pair.
        point (OperatingPoint): Deployment rule.
        benchmark_plan_sha256 (str): Exact benchmark plan identity.
        benchmark_source_sha256 (str): Exact immutable source manifest.

    Returns:
        dict[str, object]: Slice-independent completion contract.

    Raises:
        ValueError: Benchmark identity or deployment input is invalid.
        RuntimeError: The artifact root is not configured.
        OSError: The geometry artifact cannot be read.
    """
    for digest in (benchmark_plan_sha256, benchmark_source_sha256):
        if SHA256_PATTERN.fullmatch(digest) is None:
            raise ValueError("benchmark identity must be lowercase SHA-256")
    arguments: str = model_args(value, spec.dataset, point)
    return {
        "schema_version": SLICE_SCHEMA,
        "dataset": spec.dataset,
        "task": spec.task,
        "num_slices": NUM_SLICES,
        "operating_point": {"tag": point.tag, "mode": point.mode, "value": point.value},
        "selection_sha256": value.selection_sha256,
        "training_plan_sha256": value.selection.training_plan_sha256,
        "checkpoint_marker_sha256": value.selection.checkpoint_marker_sha256,
        "policy_sha256": value.selection.policy_sha256,
        "design_name": value.design_name,
        "stage": value.selection.stage,
        "benchmark_plan_sha256": benchmark_plan_sha256,
        "benchmark_source_sha256": benchmark_source_sha256,
        "model_args_sha256": hashlib.sha256(arguments.encode("utf-8")).hexdigest(),
    }
