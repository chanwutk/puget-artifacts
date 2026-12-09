#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run the full four-dataset M6.3 top-k benchmark in an existing allocation.

Sixteen independent GPU workers reuse one Qwen/pruner pair across every cell.
The existing evaluator owns prompts, modulo slicing, scores and raw responses;
completed cells are authenticated before a restarted worker skips them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import cast, NamedTuple, TYPE_CHECKING
from unittest.mock import patch

import yaml

# Direct execution and importlib-based CPU tests share the same import roots.
EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
for module_root in (
    REPO_ROOT,
    EXPERIMENT_DIR,
    REPO_ROOT / "exprs/M4.8_best_ap_hard_dev",
):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from eval.models._nvila_config import load_autogaze_config  # noqa: E402
from harddev_artifact import _require_nonblank_response  # noqa: E402
from m636.contract import file_sha256  # noqa: E402
from m636.deployment import (  # noqa: E402
    canonical_json,
    DATASETS,
    DatasetSpec,
    DeploymentInput,
    load_deployment_input,
    model_args,
    MODEL_NAME,
    NUM_SLICES,
)
from m636.sample_resume import resume_samples  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report_safe  # noqa: E402
from stove.slurm import (  # noqa: E402
    atomic_write_text,
    SourceSnapshot,
    verify_source_snapshot,
)

if TYPE_CHECKING:
    from eval.models.nvila_hd_video import NvilaHdVideo
    from eval.models.qwen35_multires_m63 import Qwen35MultiResM63
    from eval.models.vista_qwen25vl import VistaQwen25VL
    from eval.models.vista_qwen35_native import VistaQwen35Native

# Preserve the completed M6.3/M4.9.6 budget sweep, with compile disabled.
KEEP_RATIOS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4)
# Every result is full-data modulo slicing, never the hard-development subset.
SCHEMA: str = "m636-full-allocation-v1"

# Native measurement and raw Decord totals for the four clips lacking one block.
# The sampler separately rounds these totals down to even usable counts.
NVILA_MODEL_NAME: str = "nvila_hd_video"
# Faithful in-forward Vista surgery, matching the M3.3 baseline.
VISTA_MODEL_NAME: str = "vista_qwen35_native"
# The HLVid wrapper changes only cube-aligned vision batching, not native surgery.
VISTA_MODEL_NAMES: tuple[str, ...] = (
    VISTA_MODEL_NAME,
    "vista_qwen35_4b_hlvid",
    "vista_qwen25vl",
)
NVILA_GPU_TTFT_SCOPE: str = "visual_tokens_to_first_token"
NVILA_INPUT_ERROR_POLICY: str = "mvbench-four-strict-short-clips-v1"
# Other corpora have no authenticated identities that excuse a decode failure.
NVILA_NO_SHORT_INPUT_ERROR_POLICY: str = "no-authenticated-strict-short-clips-v1"
# Scalar tile task-loss operating points evaluated for NVILA.
NVILA_TASK_LOSSES: tuple[float, ...] = (0.7, 2.8, 0.175)
# Existing full native split sizes, also used by matched-token calibration.
NVILA_SINGLE_TASK_COUNTS: dict[str, int] = {
    "videomme": 2700,
    "longvideobench": 1337,
    "hlvid": 268,
}
NVILA_SHORT_CLIPS: dict[tuple[str, int], int] = {
    ("mvbench_action_antonym", 36): 11,
    ("mvbench_action_antonym", 81): 15,
    ("mvbench_action_antonym", 105): 15,
    ("mvbench_action_antonym", 148): 5,
}
NVILA_SHORT_ERROR: re.Pattern[str] = re.compile(
    r"clip has only (\d+) frames \((\d+) usable\), which cannot fill one "
    r"16-frame block \(decode_at_resolution\); a legal frame count does not "
    r"exist for this clip under this policy"
)


def nvila_task_counts(
    dataset: DatasetSpec, *, source_root: Path = REPO_ROOT
) -> dict[str, int]:
    """Return the exact native full-population task inventory and document counts.

    MVBench's twenty-leaf group is read from the authenticated producer source,
    so a missing NTU task cannot silently reduce the benchmark population.

    Args:
        dataset (DatasetSpec): Supported native dataset and task/group pair.
        source_root (Path): Pinned producer source; defaults to this source root.

    Returns:
        dict[str, int]: Split-local document count for every required leaf task.

    Raises:
        ValueError: Dataset mapping or the complete MVBench task roster differs.
    """
    if dataset not in DATASETS:
        raise ValueError("NVILA requires a supported native dataset/task mapping")
    if dataset.dataset != "mvbench":
        return {dataset.task: NVILA_SINGLE_TASK_COUNTS[dataset.dataset]}
    group_path: Path = (
        source_root / "third_party/dycoke/lmms_eval/tasks/mvbench/mvbench.yaml"
    )
    group: dict[str, object] = _object(
        yaml.safe_load(group_path.read_text()), "MVBench group"
    )
    tasks: object = group.get("task")
    if (
        not isinstance(tasks, list)
        or len(tasks) != 20
        or any(not isinstance(task, str) for task in tasks)
        or len(set(tasks)) != 20
        or "mvbench_fine_grained_pose" not in tasks
    ):
        raise ValueError("NVILA requires all twenty MVBench leaves including NTU")
    return {task: 200 for task in cast(list[str], tasks)}


def _nvila_response_is_blank(
    row: dict[str, object],
    context: str,
    dataset: DatasetSpec = DatasetSpec("mvbench", "mvbench"),
) -> bool:
    """Validate native scores while retaining every blank answer in the population.

    LongVideoBench randomly parses an unrecognized response into a choice. Its
    native parsed value is retained here; gather explicitly scores blanks wrong.

    Args:
        row (dict[str, object]): Native per-question evaluator log.
        context (str): Task/document identity for diagnostics.
        dataset (DatasetSpec): Native metric schema; defaults to MVBench.

    Returns:
        bool: Whether the raw and filtered answer are both blank.

    Raises:
        ValueError: Answer shape, native score or evaluator error fields differ.
    """
    filtered: object = row.get("filtered_resps")
    raw: object = row.get("resps")
    if (
        not isinstance(filtered, list)
        or len(filtered) != 1
        or not isinstance(filtered[0], str)
        or not isinstance(raw, list)
        or len(raw) != 1
        or not isinstance(raw[0], list)
        or raw[0] != filtered
    ):
        raise ValueError(f"{context} has malformed native responses")
    blank: bool = not filtered[0].strip()
    if dataset.dataset in ("mvbench", "hlvid"):
        metric_name: str = (
            "mvbench_accuracy" if dataset.dataset == "mvbench" else "hlvid_accuracy"
        )
        score_name: str = "score" if dataset.dataset == "mvbench" else "correct"
        score: object = _object(row.get(metric_name), metric_name).get(score_name)
        if (
            isinstance(score, bool)
            or not isinstance(score, int)
            or score not in (0, 1)
            or (blank and score != 0)
        ):
            raise ValueError(f"{context} has an invalid native {dataset.dataset} score")
    elif dataset.dataset in ("videomme", "longvideobench"):
        metric_name = (
            "videomme_percetion_score" if dataset.dataset == "videomme" else "lvb_acc"
        )
        metric: dict[str, object] = _object(row.get(metric_name), metric_name)
        predicted: object = metric.get(
            "pred_answer" if dataset.dataset == "videomme" else "parsed_pred"
        )
        answer: object = metric.get("answer")
        choices: str = "ABCD" if dataset.dataset == "videomme" else "ABCDE"
        if (
            not isinstance(answer, str)
            or len(answer) != 1
            or answer not in choices
            or not isinstance(predicted, str)
            or predicted not in ("", *choices)
            or (blank and dataset.dataset == "videomme" and predicted != "")
        ):
            raise ValueError(f"{context} has invalid native parsed answer fields")
    else:
        raise ValueError("NVILA native metric schema is unsupported")
    for field in ("error", "errors", "exception", "traceback"):
        if row.get(field) not in (None, "", [], {}):
            raise ValueError(f"{context} carries evaluator error field {field}")
    return blank


def _qwen_response_is_blank(
    row: dict[str, object], context: str, dataset: DatasetSpec
) -> bool:
    """Accept a genuine blank generation only when native scoring marks it wrong.

    Args:
        row (dict[str, object]): Native per-question evaluator log.
        context (str): Task/document identity for diagnostics.
        dataset (DatasetSpec): Native metric schema.

    Returns:
        bool: Whether the validated response is blank.

    Raises:
        ValueError: Response shape, native score, or evaluator errors differ.
    """
    filtered: object = row.get("filtered_resps")
    if (
        isinstance(filtered, list)
        and len(filtered) == 1
        and isinstance(filtered[0], str)
        and filtered[0].strip()
    ):
        _require_nonblank_response(row, context)
        return False
    return _nvila_response_is_blank(row, context, dataset)


def _validate_nvila_timing(
    record: dict[str, object], identity: tuple[str, int], blank: bool
) -> None:
    """Require native GPU scopes or an exact known strict-short input failure.

    Args:
        record (dict[str, object]): Finalized native timing row.
        identity (tuple[str, int]): Original task-qualified document identity.
        blank (bool): Whether this question's saved native response is blank.

    Returns:
        None.

    Raises:
        ValueError: Unknown inference errors, CUDA OOM, invalid timings or scopes.
    """
    if (
        record.get("measure_ttft") is not True
        or record.get("autogaze_generate_only") is not True
        or record.get("torch_compile") is not False
        or record.get("decode_resize_mode") != "native_pil_bicubic"
        or record.get("gpu_ttft_scope") != NVILA_GPU_TTFT_SCOPE
    ):
        raise ValueError("NVILA timing measurement scope differs")
    if "error" in record:
        error: object = record["error"]
        match: re.Match[str] | None = (
            NVILA_SHORT_ERROR.fullmatch(error) if isinstance(error, str) else None
        )
        count: int | None = NVILA_SHORT_CLIPS.get(identity)
        if (
            not blank
            or count is None
            or match is None
            or int(match[1]) != count
            or int(match[2]) != count - count % 2
            or record.get("timing_error")
            != "Expected one projected visual-feature return; observed 0"
            or record.get("visual_tokens_timer_arms_count") != 0
            or record.get("gaze_forward_calls_count") != 0
            or "gpu_ttft_ms" in record
        ):
            raise ValueError(
                "NVILA inference error is not an authenticated strict-short clip "
                f"for {identity}: {error}"
            )
        return
    if "timing_error" in record or record.get("visual_tokens_timer_arms_count") != 1:
        raise ValueError("NVILA timing is incomplete or error-bearing")
    calls: object = record.get("gaze_forward_calls_count")
    if isinstance(calls, bool) or not isinstance(calls, int) or calls <= 0:
        raise ValueError("NVILA configured gaze did not run")
    stages: dict[str, float] = {}
    for key in (
        "gaze_gpu_ms",
        "vision_gpu_ms",
        "project_ms",
        "visual_tokens_ttft_ms",
        "generate_ttft_ms",
        "gpu_ttft_ms",
    ):
        value: object = record.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"NVILA required GPU timing is invalid: {key}")
        stages[key] = float(value)
    if stages["gaze_gpu_ms"] == 0 or not math.isclose(
        stages["gpu_ttft_ms"],
        sum(
            stages[key]
            for key in (
                "gaze_gpu_ms",
                "vision_gpu_ms",
                "project_ms",
                "visual_tokens_ttft_ms",
            )
        ),
        rel_tol=1e-9,
        abs_tol=1e-6,
    ):
        raise ValueError("NVILA GPU TTFT aggregate differs from its recorded stages")


class Cell(NamedTuple):
    """One dataset/budget cell bound to a selected checkpoint.

    Attributes:
        dataset (DatasetSpec): Native dataset and evaluator task.
        keep_ratio (float): Global top-k fraction; unused for threshold gating.
        arguments (str): Exact model arguments saved with raw results.
        output (Path): Isolated cell result directory.
        contract (dict[str, object]): Source and measurement identity.
    """

    dataset: DatasetSpec
    keep_ratio: float
    arguments: str
    output: Path
    contract: dict[str, object]

    @property
    def model_name(self) -> str:
        """Return the requested wrapper, preserving the original M6.3 default.

        Returns:
            str: Registered evaluator model name.
        """
        return cast(str, self.contract.get("model_name", MODEL_NAME))

    @property
    def num_slices(self) -> int:
        """Return the contract-bound full-data shard count.

        Returns:
            int: Number of independent modulo shards, originally sixteen.
        """
        return cast(int, self.contract.get("num_slices", NUM_SLICES))


def cells(
    deployment: DeploymentInput, output: Path, source_sha256: str
) -> tuple[Cell, ...]:
    """Bind the existing deployment protocol to the full four-by-four matrix.

    Args:
        deployment (DeploymentInput): Authenticated selected validation result.
        output (Path): Absolute, isolated benchmark root.
        source_sha256 (str): Authenticated worker source manifest digest.

    Returns:
        tuple[Cell, ...]: Sixteen dataset/budget cells.

    Raises:
        ValueError: The output is relative or architecture is not every-layer.
    """
    if not output.is_absolute() or deployment.architecture != "every_layer_addback":
        raise ValueError(
            "full v2 benchmark requires absolute output and every-layer model"
        )
    # Shared Lustre uses legitimate mount aliases such as /datasets. Normalize
    # the destination before testing source containment, rather than rejecting
    # every symlink in its parents.
    output = output.resolve()
    source_root: Path = REPO_ROOT.resolve()
    if output == source_root or source_root in output.parents:
        raise ValueError("benchmark outputs must be outside the source snapshot")
    requests: list[Cell] = []
    for ratio in KEEP_RATIOS:
        for dataset in DATASETS:
            arguments: str = ",".join(
                (
                    model_args(deployment, dataset.dataset),
                    "m63_source_kind=m49_text_so400m",
                    "gate_mode=topk",
                    f"keep_ratio={ratio:g}",
                )
            )
            contract: dict[str, object] = {
                "schema_version": SCHEMA,
                "population": "full",
                "dataset": dataset.dataset,
                "task": dataset.task,
                "num_slices": NUM_SLICES,
                "keep_ratio": ratio,
                "epoch": deployment.epoch,
                "run_plan_sha256": deployment.run_plan_sha256,
                "validation_result_sha256": deployment.validation_result_sha256,
                "checkpoint_model_sha256": deployment.checkpoint_model_sha256,
                "source_manifest_sha256": source_sha256,
                "model_args_sha256": hashlib.sha256(arguments.encode()).hexdigest(),
            }
            requests.append(
                Cell(
                    dataset,
                    ratio,
                    arguments,
                    output / f"k_{str(ratio).replace('.', 'p')}" / dataset.dataset,
                    contract,
                )
            )
    return tuple(requests)


def _object(value: object, field: str) -> dict[str, object]:
    """Validate a parsed JSON object at an artifact boundary.

    Args:
        value (object): Decoded JSON value.
        field (str): Diagnostic field description.

    Returns:
        dict[str, object]: Validated string-keyed mapping.

    Raises:
        ValueError: The value is not a JSON object.
    """
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{field} must be a JSON object")
    return cast(dict[str, object], value)


def _marker(cell: Cell, rank: int) -> Path:
    """Locate one independent worker's authenticated completion.

    Args:
        cell (Cell): Requested matrix cell.
        rank (int): Zero-based full-dataset slice.

    Returns:
        Path: Atomic completion marker.
    """
    return cell.output / "_success" / f"slice_{rank}_of_{cell.num_slices}.json"


def completed(cell: Cell, rank: int) -> bool:
    """Skip only exact source-bound cells whose recorded artifacts still match.

    Args:
        cell (Cell): Requested matrix cell.
        rank (int): Zero-based full-dataset slice.

    Returns:
        bool: True for authenticated success, False before completion.

    Raises:
        ValueError: A marker is indirect, mismatched, or binds altered outputs.
    """
    marker: Path = _marker(cell, rank)
    if not marker.exists() and not marker.is_symlink():
        return False
    if marker.is_symlink() or not marker.is_file():
        raise ValueError(f"indirect completion marker: {marker}")
    payload: dict[str, object] = _object(json.loads(marker.read_text()), str(marker))
    expected: dict[str, object] = {**cell.contract, "slice_id": rank}
    if payload.get("contract") != expected:
        raise ValueError(f"completion contract differs: {marker}")
    files: dict[str, object] = _object(payload.get("files"), "completion files")
    if not files:
        raise ValueError("completion has no result artifacts")
    for name, digest in files.items():
        relative: Path = Path(name)
        path: Path = cell.output / relative
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or path.is_symlink()
            or not path.is_file()
            or file_sha256(path) != digest
        ):
            raise ValueError(f"completion artifact differs: {path}")
    return True


def publish_cell(cell: Cell, rank: int, timing: Path) -> None:
    """Require all original task documents in the modulo slice before success.

    Args:
        cell (Cell): Requested full-data deployment cell.
        rank (int): Zero-based modulo slice.
        timing (Path): Per-cell raw timing/statistics JSONL from the wrapper.

    Returns:
        None.

    Raises:
        ValueError: Coverage, model identity, or response success differs.
    """
    outputs: list[Path] = sorted(
        cell.output.rglob(f"*_slice_{rank}_of_{cell.num_slices}.json")
    )
    observed_tasks: set[str] = set()
    expected_timings: set[tuple[str, int]] = set()
    nvila: bool = cell.model_name == NVILA_MODEL_NAME
    blank_answers: dict[tuple[str, int], bool] = {}
    expected_tasks: set[str] | None = None
    native_counts: dict[str, int] = {}
    if nvila:
        native_counts = nvila_task_counts(cell.dataset)
        error_policy: str = (
            NVILA_INPUT_ERROR_POLICY
            if cell.dataset.dataset == "mvbench"
            else NVILA_NO_SHORT_INPUT_ERROR_POLICY
        )
        task_loss: object = cell.contract.get("task_loss_requirement_tile")
        authorized_losses: tuple[float, ...] = NVILA_TASK_LOSSES
        settings: dict[str, str] = dict(
            part.split("=", 1) for part in cell.arguments.split(",")
        )
        if settings.get("geometry_mode") == "nvila224" or (
            settings.get("geometry_mode") == "nvila392" and "long_edge" in settings
        ):
            # Delay this import because the slice entrypoint imports this worker.
            # Reuse its exact author contract before allowing configured loss 0.6.
            from run_full_slice import _validate_nvila_settings

            try:
                _validate_nvila_settings(settings, cell.dataset, source_root=REPO_ROOT)
            except ValueError as error:
                raise ValueError(
                    "NVILA publication requires its explicit measurement contract"
                ) from error
            authorized_losses = (
                load_autogaze_config(
                    REPO_ROOT / "autogaze_config.yml", cell.dataset.dataset
                ).loss,
            )
        if (
            cell.contract.get("nvila_input_error_policy") != error_policy
            or cell.contract.get("gpu_ttft_scope") != NVILA_GPU_TTFT_SCOPE
            or cell.contract.get("torch_compile") is not False
            or isinstance(task_loss, bool)
            or not isinstance(task_loss, (int, float))
            or task_loss not in authorized_losses
        ):
            raise ValueError(
                "NVILA publication requires its explicit measurement contract"
            )
    files: dict[str, str] = {}
    for path in outputs:
        if path.is_symlink():
            raise ValueError(f"indirect result file: {path}")
        payload: dict[str, object] = _object(json.loads(path.read_text()), str(path))
        leaf: str = str(payload.get("task"))
        configs: dict[str, object] = _object(payload.get("configs"), "result configs")
        leaf_tasks: set[str] = set(configs)
        if nvila and leaf_tasks != set(native_counts):
            raise ValueError("NVILA native full-population task coverage differs")
        if expected_tasks is not None and leaf_tasks != expected_tasks:
            raise ValueError("result task inventories differ")
        expected_tasks = leaf_tasks
        if (
            leaf in observed_tasks
            or payload.get("model") != cell.model_name
            or payload.get("model_args") != cell.arguments
            or payload.get("slice_id") != rank
            or payload.get("num_slices") != cell.num_slices
            or payload.get("hard_dev") is not None
        ):
            raise ValueError(f"full-data result identity differs: {path}")
        sample_counts: dict[str, object] = _object(
            payload.get("n-samples"), "sample counts"
        )
        original: object = _object(sample_counts.get(leaf), "leaf sample count").get(
            "original"
        )
        logs: object = payload.get("logs")
        if (
            isinstance(original, bool)
            or not isinstance(original, int)
            or original <= 0
            or (nvila and original != native_counts.get(leaf))
            or not isinstance(logs, list)
        ):
            raise ValueError(f"invalid original task size or logs: {path}")
        doc_ids: list[int] = []
        for row_value in logs:
            row: dict[str, object] = _object(row_value, "raw sample")
            doc_id: object = row.get("doc_id")
            if isinstance(doc_id, bool) or not isinstance(doc_id, int):
                raise ValueError(f"invalid original document ID: {path}")
            doc_ids.append(doc_id)
            if nvila:
                blank_answers[(leaf, doc_id)] = _nvila_response_is_blank(
                    row, f"{leaf}/{doc_id}", cell.dataset
                )
            else:
                _qwen_response_is_blank(row, f"{leaf}/{doc_id}", cell.dataset)
            expected_timings.add((leaf, doc_id))
        if doc_ids != list(range(rank, original, cell.num_slices)):
            raise ValueError(f"full-data modulo coverage differs: {path}")
        observed_tasks.add(leaf)
        # Source/result JSON is code-owned; compact only after coverage passes.
        atomic_write_text(path, canonical_json(payload))
        files[str(path.relative_to(cell.output))] = file_sha256(path)
    if not outputs or observed_tasks != expected_tasks:
        raise ValueError("full-data result leaf coverage is incomplete")
    if timing.is_symlink() or not timing.is_file():
        raise ValueError("completed cell has no raw timing/statistics artifact")
    timing_ids: list[tuple[str, int]] = []
    with timing.open() as stream:
        for line in stream:
            record: dict[str, object] = _object(json.loads(line), "timing record")
            timing_doc: object = record.get("doc_id")
            timing_task: object = record.get("task")
            if (
                isinstance(timing_doc, bool)
                or not isinstance(timing_doc, int)
                or not isinstance(timing_task, str)
                or (not nvila and (record.get("error") or record.get("timing_error")))
            ):
                raise ValueError("timing/statistics record is invalid or error-bearing")
            if nvila:
                identity: tuple[str, int] = (timing_task, timing_doc)
                if identity not in blank_answers:
                    raise ValueError(
                        "NVILA timing identity is absent from native results"
                    )
                _validate_nvila_timing(record, identity, blank_answers[identity])
            timing_ids.append((timing_task, timing_doc))
    if set(timing_ids) != expected_timings or len(timing_ids) != len(expected_timings):
        raise ValueError("timing/statistics coverage differs from raw result samples")
    files[str(timing.relative_to(cell.output))] = file_sha256(timing)
    atomic_write_text(
        _marker(cell, rank),
        canonical_json(
            {"contract": {**cell.contract, "slice_id": rank}, "files": files}
        ),
    )


def evaluator_args(cell: Cell, rank: int) -> argparse.Namespace:
    """Use the normal full-data evaluator path with no caps or allowlists.

    Args:
        cell (Cell): Native task and exact deployment arguments.
        rank (int): Zero-based modulo slice.

    Returns:
        argparse.Namespace: Existing eval.run input with explicit eager defaults.
    """
    return argparse.Namespace(
        model=cell.model_name,
        model_args=cell.arguments,
        tasks=cell.dataset.task,
        slice_id=rank,
        num_slices=cell.num_slices,
        hard_dev=None,
        total_samples=None,
        limit=None,
        batch_size="1",
        max_batch_size=None,
        device="cuda:0",
        output_path=str(cell.output),
        num_fewshot=None,
        gen_kwargs="",
        verbosity="INFO",
        predict_only=False,
        include_path=None,
        seed=[0, 1234, 1234, 1234],
    )


def _reuse_model(
    model: Qwen35MultiResM63 | NvilaHdVideo | VistaQwen35Native | VistaQwen25VL,
    expected_args: str,
    model_args: str,
    additional_config: dict[str, object],
) -> Qwen35MultiResM63 | NvilaHdVideo | VistaQwen35Native | VistaQwen25VL:
    """Return the retained wrapper instead of reconstructing its GPU models.

    Args:
        model (Qwen35MultiResM63 | NvilaHdVideo | VistaQwen35Native | VistaQwen25VL): Loaded wrapper.
        expected_args (str): Current cell's recorded deployment arguments.
        model_args (str): Arguments supplied by the existing evaluator.
        additional_config (dict[str, object]): Evaluator batch/device settings.

    Returns:
        Qwen35MultiResM63 | NvilaHdVideo | VistaQwen35Native | VistaQwen25VL: The same GPU model.

    Raises:
        ValueError: Evaluator identity or batch/device settings changed.
    """
    if model_args != expected_args or additional_config != {
        "batch_size": "1",
        "device": "cuda:0",
    }:
        raise ValueError("retained model evaluator arguments differ")
    return model


def configure_model(
    model: Qwen35MultiResM63 | NvilaHdVideo | VistaQwen35Native | VistaQwen25VL,
    cell: Cell,
    rank: int,
) -> Path:
    """Change only the requested gate, source cap and per-cell timing sink.

    Args:
        model (Qwen35MultiResM63 | NvilaHdVideo | VistaQwen35Native | VistaQwen25VL): Loaded wrapper.
        cell (Cell): Current dataset/budget cell.
        rank (int): Independent full-data slice index.

    Returns:
        Path: Current cell's raw timing JSONL path.

    Raises:
        ValueError: A retained native Vista wrapper changes its retention ratio.
    """
    if cell.model_name == NVILA_MODEL_NAME:
        # Native input/gaze settings are fixed at construction; reset only output state.
        model.timings.clear()
        model.task_dict.clear()
        timing: Path = (
            cell.output / "timings" / f"slice_{rank}_of_{cell.num_slices}.jsonl"
        )
        timing.parent.mkdir(parents=True, exist_ok=True)
        native: NvilaHdVideo = cast("NvilaHdVideo", model)
        native._timings_log_path = str(timing)
        native._timings_log_started = False
        return timing
    if cell.model_name in VISTA_MODEL_NAMES:
        vista: VistaQwen35Native | VistaQwen25VL = cast(
            "VistaQwen35Native | VistaQwen25VL", model
        )
        if vista._retention_ratio != cell.keep_ratio:
            raise ValueError("retained native Vista model must keep its original ratio")
        vista.timings.clear()
        vista.task_dict.clear()
        timing = cell.output / "timings" / f"slice_{rank}_of_{cell.num_slices}.jsonl"
        # The inherited native Qwen sink always appends; replay replaces a
        # stale partial file with the original answer/timing pairs exactly once.
        atomic_write_text(timing, "")
        if cell.model_name == "vista_qwen25vl":
            original: VistaQwen25VL = cast("VistaQwen25VL", vista)
            original._timings_log_path = str(timing)
            original._timings_log_started = False
        else:
            cast("VistaQwen35Native", vista).timings_log_path = str(timing)
        return timing
    model = cast("Qwen35MultiResM63", model)
    from eval.models._video_decode import DecodeGeometry, resolve_decode_geometry
    from eval.models.multires.backends.m41.backend import M41PrunerBackend

    geometry: DecodeGeometry = resolve_decode_geometry(
        None,
        "nearest32",
        where="m636.full",
        source_cap="2560x1440" if cell.dataset.dataset == "hlvid" else None,
    )
    model._resolution = geometry.resolution_hw
    model._geometry_mode = geometry.geometry_mode
    model._geometry_fn = geometry.geometry_fn
    backend: M41PrunerBackend = cast(M41PrunerBackend, model._backend)
    model.keep_ratio = backend.keep_ratio = cell.keep_ratio
    model._gate_mode = backend._gate_mode = cast(
        str, cell.contract.get("gate_mode", "topk")
    )
    model._gate_threshold = backend._gate_threshold = float(
        cast(float, cell.contract.get("gate_threshold", 0.0))
    )
    model.timings.clear()
    model.task_dict.clear()
    timing = cell.output / "timings" / f"slice_{rank}_of_{cell.num_slices}.jsonl"
    timing.parent.mkdir(parents=True, exist_ok=True)
    model.timings_log_path = str(timing)
    model._timings_log_started = False
    return timing


def worker(
    requests: tuple[Cell, ...],
    rank: int,
    *,
    log_root: Path | None = None,
    slice_ids: tuple[int, ...] | None = None,
) -> int:
    """Run all unfinished cells with one lazily loaded GPU model.

    Args:
        requests (tuple[Cell, ...]): Complete full-data matrix for this worker.
        rank (int): Actual allocation rank, each owning one modulo slice.
        log_root (Path | None): Optional isolated logs root for standalone shards;
            single-shard sample progress uses the caller's job reference, while
            grouped progress also updates that reference between shards.
        slice_ids (tuple[int, ...] | None): Optional grouped modulo shards sharing
            this GPU model; None preserves the single-rank allocation worker.

    Returns:
        int: Zero when all cells authenticate; one when any cell fails.

    Raises:
        ValueError: Rank or environment enables a different data/compile regime.
    """
    ranks: tuple[int, ...] = (rank,) if slice_ids is None else slice_ids
    if not ranks or any(not 0 <= value < requests[0].num_slices for value in ranks):
        raise ValueError("benchmark worker rank differs from the full-data shard count")
    work: tuple[tuple[Cell, int], ...] = tuple(
        (cell, shard) for shard in ranks for cell in requests
    )
    standalone_single: bool = log_root is not None and len(work) == 1
    if any(
        name.startswith("STOVE_OVERRIDE_")
        or name in {"STOVE_DOC_ID_ALLOWLIST", "STOVE_TASK_DOC_ALLOWLIST"}
        for name in os.environ
    ):
        raise ValueError("full benchmark cannot inherit dataset/model overrides")
    # These are independent models. Prevent Accelerate and progress from treating
    # the srun workers as a distributed model or suppressing nonzero GPU workers.
    os.environ.pop("LOCAL_RANK", None)
    os.environ.update(
        RANK="0",
        WORLD_SIZE="1",
        LOCAL_WORLD_SIZE="1",
        SLURM_PROCID="0",
        STOVE_ENFORCE_FA="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    suffix: str = os.environ.get("STOVE_PROGRESS_SUFFIX", "")
    # One standalone evaluator is the sole writer: retain its caller's key so
    # the dashboard sees per-sample progress rather than only whole-cell updates.
    if not standalone_single:
        os.environ["STOVE_PROGRESS_SUFFIX"] = (
            f"{suffix}.full_{rank:02d}" if suffix else f"full_{rank:02d}"
        )
    logs: Path = (
        log_root if log_root is not None else requests[0].output.parents[1] / "logs"
    )
    logs.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = setup_logger(
        f"m636.full.worker{rank}",
        logs / f"worker_{rank:02d}.log",
        mode="a",
    )
    model: (
        Qwen35MultiResM63 | NvilaHdVideo | VistaQwen35Native | VistaQwen25VL | None
    ) = None
    failures: int = 0
    for index, (cell, rank) in enumerate(work):
        try:
            if completed(cell, rank):
                logger.info(
                    "skip authenticated %s k=%g slice=%d",
                    cell.dataset.dataset,
                    cell.keep_ratio,
                    rank,
                )
                continue
            from eval.__main__ import run
            from eval.models import register_custom_models
            from lmms_eval import evaluator

            if model is None:
                register_custom_models()
                model = cast(
                    "Qwen35MultiResM63 | NvilaHdVideo | VistaQwen35Native | VistaQwen25VL",
                    evaluator.get_model(cell.model_name).create_from_arg_string(
                        cell.arguments, {"batch_size": "1", "device": "cuda:0"}
                    ),
                )
                logger.info("loaded %s once for rank %d", cell.model_name, rank)
            timing: Path = configure_model(model, cell, rank)
            factory: SimpleNamespace = SimpleNamespace(
                create_from_arg_string=partial(_reuse_model, model, cell.arguments)
            )
            if not standalone_single:
                os.environ["STOVE_PROGRESS_SUFFIX"] = (
                    f"{suffix}.full_{rank:02d}.{cell.dataset.dataset}_k{cell.keep_ratio:g}"
                    if suffix
                    else f"full_{rank:02d}.{cell.dataset.dataset}_k{cell.keep_ratio:g}"
                )
            # Vendored simple_evaluate always calls get_model even for LM objects;
            # retain its exact task/evaluation path with a process-local factory.
            with patch.object(evaluator, "get_model", return_value=factory):
                with (logs / f"worker_{rank:02d}_stdout.log").open("a") as stdout:
                    with redirect_stdout(stdout):
                        with resume_samples(
                            model,
                            cell.output
                            / "_sample_resume"
                            / f"slice_{rank}_of_{cell.num_slices}",
                            {**cell.contract, "slice_id": rank},
                        ):
                            run(evaluator_args(cell, rank))
            publish_cell(cell, rank, timing)
            logger.info(
                "completed %s k=%g slice=%d",
                cell.dataset.dataset,
                cell.keep_ratio,
                rank,
            )
        except Exception:
            failures += 1
            logger.exception(
                "failed %s k=%g slice=%d; sibling cells continue",
                cell.dataset.dataset,
                cell.keep_ratio,
                rank,
            )
        finally:
            if not standalone_single:
                os.environ["STOVE_PROGRESS_SUFFIX"] = (
                    suffix
                    if log_root is not None
                    else f"{suffix}.full_{rank:02d}" if suffix else f"full_{rank:02d}"
                )
            report_safe(
                100.0 * (index + 1 - failures) / len(work),
                progress_total=(index + 1 - failures, len(work)),
            )
    return int(failures != 0)


def consolidate_cell(cell: Cell) -> None:
    """Consolidate only the complete exact shard inventory bound by native markers.

    Native task aggregators retain their historical semantics. In particular,
    MVBench's native aggregate excludes blank answers; reports must recompute
    all-question accuracy from the preserved per-question scores.

    Args:
        cell (Cell): One complete native full-benchmark cell.

    Returns:
        None.

    Raises:
        ValueError: Completion, shard inventory or output paths differ.
    """
    from eval.consolidate.__main__ import consolidate

    if not all(completed(cell, rank) for rank in range(cell.num_slices)):
        raise ValueError("consolidation requires every authenticated cell slice")
    authenticated_shards: set[Path] = set()
    for rank in range(cell.num_slices):
        marker_payload: dict[str, object] = _object(
            json.loads(_marker(cell, rank).read_text()), "completion"
        )
        marker_files: dict[str, object] = _object(
            marker_payload.get("files"), "completion files"
        )
        authenticated_shards.update(
            cell.output / name
            for name in marker_files
            if Path(name).match(f"*_slice_*_of_{cell.num_slices}.json")
        )
    # eval.run nests shards under task/model-args; the shared
    # consolidator discovers only immediate children. Keep every
    # authenticated shard in place and copy only the new aggregate.
    shards: set[Path] = set(cell.output.rglob(f"*_slice_*_of_{cell.num_slices}.json"))
    if shards != authenticated_shards:
        raise ValueError(
            "consolidation shard inventory differs from authenticated markers"
        )
    shard_parents: set[Path] = {path.parent for path in shards}
    if len(shard_parents) != 1:
        raise ValueError("full benchmark requires one actual shard directory per cell")
    shard_parent: Path = next(iter(shard_parents))
    if (
        shard_parent.resolve() != shard_parent
        or (shard_parent / "results.json").is_symlink()
    ):
        raise ValueError("indirect consolidation directory or result destination")
    consolidate(argparse.Namespace(results_dir=str(shard_parent), include_path=None))
    if shard_parent != cell.output:
        atomic_write_text(
            cell.output / "results.json",
            canonical_json(json.loads((shard_parent / "results.json").read_text())),
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Authenticate a chosen epoch and run its benchmark without submitting jobs.

    Args:
        argv (Sequence[str] | None): Explicit arguments, or CLI arguments.

    Returns:
        int: Zero after all sixteen workers and native score consolidation.

    Raises:
        ValueError: The allocation, selected architecture, or output differs.
        subprocess.CalledProcessError: An independent worker failed.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-model-sha256", required=True)
    parser.add_argument("--validation-result", type=Path, required=True)
    parser.add_argument("--validation-result-sha256", required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument(
        "--producer-snapshot",
        type=Path,
        help="Authenticate this original producer and only consolidate existing results; launch no GPU workers.",
    )
    args: argparse.Namespace = parser.parse_args(argv)
    if args.producer_snapshot is not None and args.worker:
        raise ValueError("producer-snapshot postprocessing cannot be a GPU worker")
    if args.producer_snapshot is None and (
        not os.environ.get("SLURM_JOB_ID", "").isdigit()
        or int(os.environ.get("SLURM_NNODES", "0")) != 2
    ):
        raise ValueError("benchmark must run inside the existing two-node allocation")
    runtime: SourceSnapshot = verify_source_snapshot(
        REPO_ROOT, expected_manifest_sha256=str(args.source_manifest_sha256)
    )
    producer: SourceSnapshot = (
        verify_source_snapshot(args.producer_snapshot)
        if args.producer_snapshot is not None
        else runtime
    )
    args.output_dir = args.output_dir.resolve()
    deployment: DeploymentInput = load_deployment_input(
        args.validation_result,
        expected_validation_sha256=args.validation_result_sha256,
        checkpoint=args.checkpoint,
        expected_checkpoint_sha256=args.checkpoint_model_sha256,
    )
    requests: tuple[Cell, ...] = cells(
        deployment, args.output_dir, producer.manifest_sha256
    )
    if args.worker:
        return worker(requests, int(os.environ.get("SLURM_PROCID", "-1")))
    output: Path = cast(Path, args.output_dir)
    identity: Path = output / "run_contract.json"
    serialized: str = canonical_json([cell.contract for cell in requests])
    if identity.is_symlink() or (
        identity.exists() and identity.read_text().strip() != serialized
    ):
        raise ValueError("benchmark output root belongs to a different request")
    if args.producer_snapshot is not None:
        if not identity.is_file():
            raise ValueError(
                "postprocessing requires the original producer run contract"
            )
    else:
        atomic_write_text(identity, serialized)
    logs: Path = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = setup_logger(
        "m636.full.allocation", logs / "allocation.log", mode="a"
    )
    report_safe(0.0, progress_total=(0, NUM_SLICES * len(requests)))
    arguments: list[str] = list(argv) if argv is not None else sys.argv[1:]
    command: list[str] = [
        "srun",
        "--nodes=2",
        "--ntasks=16",
        "--ntasks-per-node=8",
        "--cpus-per-task=4",
        "--gpus-per-task=1",
        "--gpu-bind=single:1",
        "--exact",
        "--kill-on-bad-exit=0",
        f"--output={logs}/step_%j_%t.out",
        f"--error={logs}/step_%j_%t.err",
        sys.executable,
        str(Path(__file__).resolve()),
        *arguments,
        "--worker",
    ]
    logger.info(
        "selected epoch %d producer=%s aggregation_runtime=%s postprocess_only=%s",
        deployment.epoch,
        producer.manifest_sha256,
        runtime.manifest_sha256,
        args.producer_snapshot is not None,
    )
    # Poll only our result markers to update the allocation's aggregate bar.
    # A worker failure never interrupts sibling workers or the allocation.
    if args.producer_snapshot is None:
        process: subprocess.Popen[bytes] = subprocess.Popen(command)
        while process.poll() is None:
            done: int = sum(
                _marker(cell, rank).is_file()
                for cell in requests
                for rank in range(NUM_SLICES)
            )
            report_safe(
                100.0 * done / (NUM_SLICES * len(requests)),
                progress_total=(done, NUM_SLICES * len(requests)),
            )
            time.sleep(30)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
    missing_cells: list[str] = []
    with (logs / "consolidate.log").open("a") as stdout:
        with redirect_stdout(stdout):
            for cell in requests:
                if not all(completed(cell, rank) for rank in range(NUM_SLICES)):
                    missing_cells.append(
                        f"{cell.dataset.dataset} k={cell.keep_ratio:g}"
                    )
                    continue
                consolidate_cell(cell)
    if missing_cells:
        logger.error("missing authenticated cells: %s", ", ".join(missing_cells))
        raise ValueError(
            "full benchmark is missing authenticated cells: " + ", ".join(missing_cells)
        )
    atomic_write_text(
        output / "completion.json",
        canonical_json(
            {
                "schema_version": SCHEMA,
                "population": "full",
                "producer_source_manifest_sha256": producer.manifest_sha256,
                "aggregation_source_manifest_sha256": runtime.manifest_sha256,
                "contracts": [cell.contract for cell in requests],
                "results": {
                    str(
                        (cell.output / "results.json").relative_to(output)
                    ): file_sha256(cell.output / "results.json")
                    for cell in requests
                },
            }
        ),
    )
    report_safe(
        100.0, progress_total=(NUM_SLICES * len(requests), NUM_SLICES * len(requests))
    )
    logger.info("completed full four-dataset benchmark for epoch %d", deployment.epoch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
