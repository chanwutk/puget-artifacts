# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Frozen M6.3 hard-dev deployment arguments and slice identities."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import cast, NamedTuple

EXPERIMENT_DIR: Path = Path(__file__).resolve().parents[1]
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
M634_ROOT: Path = REPO_ROOT / "exprs/M6.3.4_relevance_training"
M635_ROOT: Path = REPO_ROOT / "exprs/M6.3.5_validation"
for module_root in (REPO_ROOT, M634_ROOT, M635_ROOT):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from m634.plan import load_run_plan_payload  # noqa: E402
from m635 import load_plan, load_result, ValidationPlan, ValidationResult  # noqa: E402
from stove.paths import artifacts_root  # noqa: E402

from .contract import file_sha256  # noqa: E402
from .plan import HardDevPlan  # noqa: E402

MODEL_NAME: str = "qwen35_multires_m63"
SLICE_SCHEMA_VERSION: str = "m636-hard-dev-slice-v1"
NUM_SLICES: int = 16
QWEN_REVISION: str = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
CYTHON_SHA256: str = "b508507ff52e632b239316d224e01dab4e43f5181aa80324e34c55c0baebd8b5"
# The M6.4.3 V3 run publishes no M6.3.5 validation record, so its own
# epoch-ready marker, native checkpoint record, and training plan are the
# authenticating artifacts. Each schema string is pinned here.
M643_READY_SCHEMA_VERSION: str = "m643-epoch-ready-v1"
M723_CHECKPOINT_SCHEMA_VERSION: str = "m723-native-dpo-checkpoint-v3"
M643_TRAINING_SCHEMA_VERSION: str = "m643-training-v3"
M643_SOURCE_KIND: str = "m49_text_so400m"
ARCHITECTURES: frozenset[str] = frozenset({"one_time_addback", "every_layer_addback"})
CYTHON_RELATIVE: Path = Path(
    "M2.4_rl_budget_accuracy/results/cython/"
    "geom-8957e1d97c16ada244fe58e8836661af831f66397326c0c2c05460a245f5b7a6-"
    "9924e51994be63d82b7b3b9f37ff62fd4cca750fe8fd694238a16276a7f7971a/"
    "geom.cpython-311-x86_64-linux-gnu.so"
)


class DatasetSpec(NamedTuple):
    """One hard-dev dataset and native lmms-eval task.

    Attributes:
        dataset (str): Stable output namespace.
        task (str): Native lmms-eval task or group.
    """

    dataset: str
    task: str


DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec("videomme", "videomme"),
    DatasetSpec("longvideobench", "longvideobench_val_v"),
    DatasetSpec("mvbench", "mvbench"),
    DatasetSpec("hlvid", "hlvid"),
)


class DeploymentInput(NamedTuple):
    """Authenticated inputs shared by every slice of one selected epoch.

    Attributes:
        epoch (int): Selected training epoch.
        architecture (str): Add-back cadence from the run plan.
        run_plan_sha256 (str): Exact M6.3.4 run identity.
        validation_result_sha256 (str): Exact M6.3.5 result bytes.
        checkpoint (Path): Selected HF checkpoint directory.
        checkpoint_model_sha256 (str): Exact model weight bytes.
        m41_export (Path): Final best-AP M4.1 export.
        m41_contract_sha256 (str): Exact source-export contract.
    """

    epoch: int
    architecture: str
    run_plan_sha256: str
    validation_result_sha256: str
    checkpoint: Path
    checkpoint_model_sha256: str
    m41_export: Path
    m41_contract_sha256: str


def load_deployment_input(
    validation_result_path: Path,
    *,
    expected_validation_sha256: str,
    checkpoint: Path,
    expected_checkpoint_sha256: str,
) -> DeploymentInput:
    """Resolve architecture and best-AP source through M6.3.5 provenance.

    Args:
        validation_result_path (Path): Selected validation result.
        expected_validation_sha256 (str): Exact result-file digest.
        checkpoint (Path): Checkpoint supplied by the watcher.
        expected_checkpoint_sha256 (str): Exact checkpoint model digest.

    Returns:
        DeploymentInput: Fully bound deployment inputs.

    Raises:
        RuntimeError: Validation, checkpoint, or run-plan provenance differs.
    """
    if file_sha256(validation_result_path) != expected_validation_sha256:
        raise RuntimeError("selected validation result bytes differ")
    result: ValidationResult = load_result(validation_result_path)
    if (
        Path(result.checkpoint) != checkpoint
        or result.checkpoint_model_sha256 != expected_checkpoint_sha256
        or file_sha256(checkpoint / "model.safetensors") != expected_checkpoint_sha256
    ):
        raise RuntimeError("selected validation checkpoint identity differs")
    validation_plan: ValidationPlan = load_plan(
        Path(result.validation_plan),
        expected_sha256=result.validation_plan_sha256,
    )
    run_plan: dict[str, object] = load_run_plan_payload(
        validation_plan.run_plan,
        expected_sha256=result.run_plan_sha256,
    )
    request_value: object = run_plan.get("request")
    if not isinstance(request_value, dict):
        raise RuntimeError("training run plan lacks its request")
    request: dict[str, object] = cast(dict[str, object], request_value)
    architecture: object = request.get("architecture")
    if architecture not in {"one_time_addback", "every_layer_addback"}:
        raise RuntimeError("training run plan has an unsupported architecture")
    return DeploymentInput(
        epoch=result.epoch,
        architecture=cast(str, architecture),
        run_plan_sha256=result.run_plan_sha256,
        validation_result_sha256=expected_validation_sha256,
        checkpoint=checkpoint,
        checkpoint_model_sha256=expected_checkpoint_sha256,
        m41_export=validation_plan.m41_export_dir,
        m41_contract_sha256=validation_plan.m41_contract_sha256,
    )


def _load_json_object(path: Path, *, what: str) -> dict[str, object]:
    """Parse one authenticating record as a JSON object.

    Args:
        path (Path): Record to read as UTF-8 JSON.
        what (str): Human-readable record name used in the failure message.

    Returns:
        dict[str, object]: Parsed top-level mapping.

    Raises:
        RuntimeError: The payload is not a JSON object.
    """
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RuntimeError(f"{what} is not a JSON object: {path}")
    return cast(dict[str, object], raw)


def _require_int(
    payload: dict[str, object], key: str, *, minimum: int, what: str
) -> int:
    """Read one bounded integer at the JSON boundary.

    Args:
        payload (dict[str, object]): Parsed record.
        key (str): Field name to read.
        minimum (int): Smallest accepted value.
        what (str): Human-readable record name used in the failure message.

    Returns:
        int: Validated integer value.

    Raises:
        RuntimeError: The field is absent, not a real int, or below ``minimum``.
    """
    value: object = payload.get(key)
    # bool is an int subclass, so a JSON ``true`` would otherwise pass as 1.
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise RuntimeError(f"{what} field {key!r} is not an integer >= {minimum}")
    return value


def _require_str(payload: dict[str, object], key: str, *, what: str) -> str:
    """Read one required string at the JSON boundary.

    Args:
        payload (dict[str, object]): Parsed record.
        key (str): Field name to read.
        what (str): Human-readable record name used in the failure message.

    Returns:
        str: Validated string value.

    Raises:
        RuntimeError: The field is absent or not a string.
    """
    value: object = payload.get(key)
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"{what} field {key!r} is not a non-empty string")
    return value


def _require_digest(path: Path, expected: str, *, what: str) -> None:
    """Authenticate one regular file's exact bytes.

    Args:
        path (Path): File that must exist as a non-symlink regular file.
        expected (str): Exact expected SHA-256 digest.
        what (str): Human-readable file name used in the failure message.

    Returns:
        None.

    Raises:
        RuntimeError: The path is not a regular file or its bytes differ.
    """
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"{what} is not a regular file: {path}")
    if file_sha256(path) != expected:
        raise RuntimeError(f"{what} bytes differ: {path}")


def load_m64_deployment_input(
    ready_marker: Path,
    *,
    expected_ready_sha256: str,
    expected_run_plan_sha256: str,
    expected_checkpoint_sha256: str,
) -> DeploymentInput:
    """Authenticate an M6.4.3 V3 epoch through the artifacts that run publishes.

    The V3 run has no M6.3.5 validation record, so the epoch-ready marker is
    the authenticating record: it is cross-checked against the checkpoint's own
    ``m723_checkpoint.json`` and against the training plan it names, and every
    digest must match the caller's pinned expectations.

    The marker's own bytes are pinned too. Epoch and step live only in the
    marker and in the ``m723_checkpoint.json`` beside the weights, so without
    this pin an edit to both would relabel epoch-1 weights as another epoch
    while every weight and source digest still matched. This mirrors
    :func:`load_deployment_input`, which pins its M6.3.5 record the same way.

    Args:
        ready_marker (Path): ``ready/epoch_NNN.json`` published by the V3 run.
        expected_ready_sha256 (str): Exact epoch-ready marker digest.
        expected_run_plan_sha256 (str): Exact training-plan digest.
        expected_checkpoint_sha256 (str): Exact ``model.safetensors`` digest.

    Returns:
        DeploymentInput: Fully bound deployment inputs for this epoch.

    Raises:
        RuntimeError: Any marker, checkpoint, or training-plan identity differs.
    """
    _require_digest(ready_marker, expected_ready_sha256, what="M6.4.3 ready marker")
    marker: dict[str, object] = _load_json_object(
        ready_marker, what="M6.4.3 ready marker"
    )
    if marker.get("schema_version") != M643_READY_SCHEMA_VERSION:
        raise RuntimeError("M6.4.3 ready marker schema version differs")
    epoch: int = _require_int(marker, "epoch", minimum=1, what="M6.4.3 ready marker")
    step: int = _require_int(marker, "step", minimum=0, what="M6.4.3 ready marker")
    if marker.get("run_plan_sha256") != expected_run_plan_sha256:
        raise RuntimeError("M6.4.3 ready marker run-plan identity differs")

    # The marker's paths are used literally: /lustre-storage/... and /datasets/...
    # are bind mounts of the same Lustre filesystem, so rewriting them is wrong.
    checkpoint: Path = Path(
        _require_str(marker, "checkpoint", what="M6.4.3 ready marker")
    )
    if checkpoint.is_symlink() or not checkpoint.is_dir():
        raise RuntimeError(f"M6.4.3 ready checkpoint is not a directory: {checkpoint}")
    _require_digest(
        checkpoint / "model.safetensors",
        expected_checkpoint_sha256,
        what="M6.4.3 checkpoint weights",
    )

    # The checkpoint's own native record must agree with the marker that names it.
    record: dict[str, object] = _load_json_object(
        checkpoint / "m723_checkpoint.json", what="M6.4.3 checkpoint record"
    )
    if record.get("schema_version") != M723_CHECKPOINT_SCHEMA_VERSION:
        raise RuntimeError("M6.4.3 checkpoint record schema version differs")
    if (
        _require_int(record, "epoch_ready", minimum=1, what="M6.4.3 checkpoint record")
        != epoch
        or _require_int(
            record, "global_step", minimum=0, what="M6.4.3 checkpoint record"
        )
        != step
    ):
        raise RuntimeError("M6.4.3 checkpoint record epoch or step differs")
    if record.get("plan_sha256") != expected_run_plan_sha256:
        raise RuntimeError("M6.4.3 checkpoint record run-plan identity differs")
    files: object = record.get("files")
    if (
        not isinstance(files, dict)
        or cast(dict[str, object], files).get("model.safetensors")
        != expected_checkpoint_sha256
    ):
        raise RuntimeError("M6.4.3 checkpoint record weight identity differs")

    plan_path: Path = Path(
        _require_str(marker, "training_plan", what="M6.4.3 ready marker")
    )
    _require_digest(plan_path, expected_run_plan_sha256, what="M6.4.3 training plan")
    plan: dict[str, object] = _load_json_object(plan_path, what="M6.4.3 training plan")
    if plan.get("schema_version") != M643_TRAINING_SCHEMA_VERSION:
        raise RuntimeError("M6.4.3 training plan schema version differs")
    if plan.get("source_kind") != M643_SOURCE_KIND:
        raise RuntimeError("M6.4.3 training plan source kind differs")
    architecture: str = _require_str(plan, "architecture", what="M6.4.3 training plan")
    if architecture not in ARCHITECTURES:
        raise RuntimeError("M6.4.3 training plan has an unsupported architecture")
    return DeploymentInput(
        epoch=epoch,
        architecture=architecture,
        run_plan_sha256=expected_run_plan_sha256,
        # No M6.3.5 result exists for this run; the pinned ready marker is the
        # record, so its caller-supplied digest is what slices record.
        validation_result_sha256=expected_ready_sha256,
        checkpoint=checkpoint,
        checkpoint_model_sha256=expected_checkpoint_sha256,
        m41_export=Path(_require_str(plan, "source_dir", what="M6.4.3 training plan")),
        m41_contract_sha256=_require_str(
            plan, "source_contract_sha256", what="M6.4.3 training plan"
        ),
    )


def model_args(value: DeploymentInput, dataset: str) -> str:
    """Build the eager M4.8-shaped deployment arguments for one dataset.

    Args:
        value (DeploymentInput): Authenticated selected checkpoint and source.
        dataset (str): One of the four hard-dev dataset namespaces.

    Returns:
        str: Complete comma-separated lmms-eval model arguments.

    Raises:
        RuntimeError: The frozen Cython helper differs.
        ValueError: Dataset is unsupported.
    """
    if dataset not in {spec.dataset for spec in DATASETS}:
        raise ValueError(f"unsupported hard-dev dataset: {dataset}")
    cython_module: Path = artifacts_root() / CYTHON_RELATIVE
    if file_sha256(cython_module) != CYTHON_SHA256:
        raise RuntimeError("hard-dev Cython geometry helper differs")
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
            "pruner=m63",
            f"m63_checkpoint={value.checkpoint}",
            f"m63_checkpoint_sha256={value.checkpoint_model_sha256}",
            f"m63_architecture={value.architecture}",
            f"m41_export={value.m41_export}",
            f"m41_contract_sha256={value.m41_contract_sha256}",
            "m41_geometry_contract=gpu_stretch256_half_v2",
            "m41_batching_contract=h200_surveyed_fixed_v1",
            "m41_score_batch_size=512",
            "coarse_m=2",
            "coarse_in_budget=false",
        )
    )
    return ",".join(parts)


def slice_contract(
    value: DeploymentInput,
    spec: DatasetSpec,
    *,
    benchmark_plan: HardDevPlan,
    benchmark_source_sha256: str,
) -> dict[str, object]:
    """Return the exact marker identity shared by one dataset's 16 slices.

    Args:
        value (DeploymentInput): Selected checkpoint identity.
        spec (DatasetSpec): Dataset and native task.
        benchmark_plan (HardDevPlan): Frozen hard-dev protocol.
        benchmark_source_sha256 (str): Exact source snapshot manifest.

    Returns:
        dict[str, object]: Canonical slice-independent marker fields.
    """
    arguments: str = model_args(value, spec.dataset)
    return {
        "schema_version": SLICE_SCHEMA_VERSION,
        "dataset": spec.dataset,
        "task": spec.task,
        "num_slices": NUM_SLICES,
        "epoch": value.epoch,
        "architecture": value.architecture,
        "run_plan_sha256": value.run_plan_sha256,
        "validation_result_sha256": value.validation_result_sha256,
        "checkpoint_model_sha256": value.checkpoint_model_sha256,
        "benchmark_plan_sha256": benchmark_plan.plan_sha256,
        "benchmark_source_manifest_sha256": benchmark_source_sha256,
        "hard_dev": "v2-900",
        "coarse_m": 2,
        "coarse_in_budget": False,
        "model_args_sha256": hashlib.sha256(arguments.encode("utf-8")).hexdigest(),
    }


def canonical_json(value: object) -> str:
    """Serialize one code-owned JSON value canonically.

    Args:
        value (object): JSON-compatible value.

    Returns:
        str: Compact deterministic JSON.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
