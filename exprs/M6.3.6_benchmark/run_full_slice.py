#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run one full-benchmark slice group on one GPU with a single retained model.

Reuse the existing full-data worker and authenticated completion publisher.
The normal wrappers authenticate checkpoint contracts and save their raw
responses, pruning statistics, and operation timings. No jobs are submitted.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
from collections.abc import Sequence
from pathlib import Path

# Existing full-allocation code owns direct-script import roots and codecs.
import run_allocation as full
import yaml

# Import the experiment-owned publication helper only after full's bootstrap.
REPO_ROOT: Path = full.REPO_ROOT
from eval.models._nvila_config import (  # noqa: E402
    load_autogaze_config,
    NvilaAuthorConfig,
)
from m634.publication import publish_create_only_json  # noqa: E402
from stove.progress import report_safe  # noqa: E402
from stove.slurm import verify_source_snapshot  # noqa: E402

# Qwen retains its historical protocol; native baselines have explicit contracts.
MODEL_NAMES: tuple[str, ...] = (
    "qwen35_multires_m331",
    "qwen35_multires_m49",
    "qwen35_multires_m63",
    "qwen35_multires_m612",
    full.NVILA_MODEL_NAME,
    *full.VISTA_MODEL_NAMES,
)


def nvila_tile_schedule(dataset: str) -> str:
    """Load the committed dataset's sixteen authorized tile-gazing ratios.

    Semicolons preserve the schedule within comma-separated evaluator arguments.

    Args:
        dataset (str): Native dataset key in the committed ratio file.

    Returns:
        str: Canonical semicolon-separated sixteen-value schedule.

    Raises:
        ValueError: The dataset or committed schedule is missing or invalid.
    """
    document: object = yaml.safe_load((REPO_ROOT / "autogaze_ratios.yml").read_text())
    if not isinstance(document, dict) or not isinstance(document.get(dataset), str):
        raise ValueError("NVILA tile schedule requires a committed dataset entry")
    ratios: list[float] = [float(value) for value in document[dataset].split(",")]
    if len(ratios) != 16 or any(
        not math.isfinite(value) or not 0 < value <= 1 for value in ratios
    ):
        raise ValueError("NVILA tile schedule requires sixteen finite ratios in (0,1]")
    return ";".join(f"{value:g}" for value in ratios)


def _validate_nvila_settings(
    settings: dict[str, str],
    dataset: full.DatasetSpec,
    *,
    source_root: Path = REPO_ROOT,
) -> None:
    """Require the authorized native inference-only measurement settings.

    Args:
        settings (dict[str, str]): Exact parsed native model arguments.
        dataset (DatasetSpec): Requested benchmark population.
        source_root (Path): Pinned producer containing the author configuration.

    Returns:
        None.

    Raises:
        ValueError: The population, geometry, gaze policy or measurement differs.
    """
    expected: dict[str, str] = {
        "pretrained": "nvidia/NVILA-8B-HD-Video",
        "geometry_mode": "nvila392",
        "decode_resize_mode": "native_pil_bicubic",
        "frame_floor": "64",
        "frame_divisor": "16",
        "num_video_frames": "512",
        "num_video_frames_thumbnail": "64",
        "autogaze_generate_only": "true",
        "measure_ttft": "true",
        "attn_implementation_autogaze": "flash_attention_2",
    }
    author_config: NvilaAuthorConfig | None = None
    author_nvila392: bool = (
        settings.get("geometry_mode") == "nvila392" and "long_edge" in settings
    )
    if settings.get("geometry_mode") == "nvila224" or author_nvila392:
        author_config = load_autogaze_config(
            source_root / "autogaze_config.yml", dataset.dataset
        )
        expected.update(
            geometry_mode="nvila392" if author_nvila392 else "nvila224",
            num_video_frames=str(author_config.num_frames),
            long_edge=str(
                author_config.resolution * 392 // 448
                if author_nvila392
                else author_config.resolution
            ),
        )
        if author_nvila392:
            if author_config.resolution % 448:
                raise ValueError("NVILA author392 resolution must be a multiple of 448")
            expected["frame_floor"] = str(author_config.num_frames)
    elif "long_edge" in settings:
        raise ValueError(
            "NVILA long_edge requires author-config nvila224 or nvila392 geometry"
        )
    if dataset not in full.DATASETS or any(
        settings.get(name) != value for name, value in expected.items()
    ):
        raise ValueError(
            "NVILA requires the authorized full benchmark measurement protocol"
        )
    tile_ratio: str = settings.get("gazing_ratio_tile", "nan")
    authorized_tile_ratio: bool
    authorized_losses: tuple[float, ...]
    if author_config is not None:
        authorized_tile_ratio = tile_ratio == author_config.gazing_ratio
        authorized_losses = (author_config.loss,)
    else:
        authorized_tile_ratio = (
            tile_ratio == nvila_tile_schedule(dataset.dataset)
            if ";" in tile_ratio
            else float(tile_ratio) == 1.0
        )
        authorized_losses = full.NVILA_TASK_LOSSES
    if (
        float(settings.get("fps", "nan")) != 1.0
        or float(settings.get("task_loss_requirement_tile", "nan"))
        not in authorized_losses
        or not authorized_tile_ratio
        or float(settings.get("gazing_ratio_thumbnail", "nan")) != 1.0
        or settings.get("task_loss_requirement_thumbnail", "").lower() != "none"
        or "source_cap" in settings
        or settings.get("enable_timing", "true").lower() != "true"
        or settings.get("fake_gaze_all_finest", "false").lower() != "false"
        or settings.get("autogaze_model_id", "nvidia/AutoGaze") != "nvidia/AutoGaze"
    ):
        raise ValueError("NVILA gaze policy, source geometry or eager timing differs")
    # Capacity probes may change either native minibatch ceiling independently.
    batch_sizes: tuple[str, str] = (
        settings.get("max_batch_size_autogaze", "128"),
        settings.get("max_batch_size_siglip", "32"),
    )
    if any(not value.isdecimal() or int(value) <= 0 for value in batch_sizes):
        raise ValueError("NVILA native batch sizes must be positive integers")


def make_cell(args: argparse.Namespace) -> full.Cell:
    """Bind the caller's exact eager full-data model and modulo-shard contract.

    Args:
        args (argparse.Namespace): Explicit wrapper, dataset, budget and shard inputs.
            Only ``qwen35_multires_m49`` with ``pruner=m49`` permits fine-only
            ``coarse_m=0``; other Qwen requests retain the free coarse tier.

    Returns:
        Cell: Existing worker request with a standalone model/count identity.

    Raises:
        ValueError: Task, output, slice geometry, or native measurement protocol differs.
    """
    dataset: full.DatasetSpec = full.DatasetSpec(args.dataset, args.task)
    if dataset not in full.DATASETS or args.model_name not in MODEL_NAMES:
        raise ValueError("full benchmark requires a supported native task and wrapper")
    if (
        args.num_slices <= 0
        or not 0 <= args.slice_id < args.num_slices
        or args.slices_per_job <= 0
        or args.slice_id + args.slices_per_job > args.num_slices
    ):
        raise ValueError("slice group differs from the full-data modulo partition")
    settings: dict[str, str] = dict(
        part.split("=", 1) for part in args.model_args.split(",")
    )
    nvila: bool = args.model_name == full.NVILA_MODEL_NAME
    vista: bool = args.model_name in full.VISTA_MODEL_NAMES
    expected: dict[str, str] = {
        "coarse_m": "2",
        "coarse_in_budget": "false",
        "scorer_compile": "false",
    }
    if (
        args.model_name == "qwen35_multires_m49"
        and settings.get("pruner") == "m49"
        and settings.get("coarse_m") == "0"
    ):
        expected["coarse_m"] = "0"
    if (
        not nvila
        and not vista
        and any(settings.get(name) != value for name, value in expected.items())
    ):
        raise ValueError(
            "full benchmark requires eager execution and coarse_m=2 outside budget; "
            "only the M4.9 wrapper with pruner=m49 permits fine-only coarse_m=0"
        )
    gate_mode: str = settings.get("gate_mode", "")
    gate_threshold: float = 0.0
    keep_ratio: float = 1.0
    if nvila:
        source_root: Path = getattr(args, "source_root", None) or REPO_ROOT
        _validate_nvila_settings(settings, dataset, source_root=source_root)
    elif vista:
        # Same native recipe; the original host uses patch14 x merge2 geometry.
        expected = {
            "geometry_mode": "nearest32",
            "frame_floor": "64",
            "max_frames_num": "512",
            "pretrained": "Qwen/Qwen3.5-9B",
            "scout_use_fast": "true",
            "scout_attn": "fa2",
            "measure_ttft": "true",
        }
        if args.model_name == "vista_qwen25vl":
            expected.update(
                geometry_mode="nearest28",
                pretrained="Qwen/Qwen2.5-VL-7B-Instruct",
                pretrained_revision="cc594898137f460bfe9f0759e9844b3ce807cfb5",
                serialize_scout="false",
            )
        hlvid_vista: bool = args.model_name == "vista_qwen35_4b_hlvid"
        if hlvid_vista:
            expected["source_cap"] = "2560x1440"
        if (
            (dataset.dataset == "hlvid") != hlvid_vista
            or settings.keys() != expected.keys() | {"fps", "retention_ratio"}
            or any(settings.get(name) != value for name, value in expected.items())
            or float(settings.get("fps", "nan")) != 1.0
        ):
            raise ValueError(
                "full benchmark requires the exact M3.3 native Vista recipe"
            )
        keep_ratio = float(settings["retention_ratio"])
        if keep_ratio not in (*full.KEEP_RATIOS, 0.5, 0.6, 0.7, 0.8, 0.9):
            raise ValueError(
                "native Vista retention_ratio must be 0.1 through 0.9 in 0.1 steps"
            )
    elif gate_mode == "topk":
        keep_ratio = float(settings["keep_ratio"])
        if keep_ratio not in (
            0.0,
            0.05,
            0.1,
            0.15,
            0.2,
            0.25,
            0.3,
            0.35,
            0.4,
            0.45,
            0.5,
            0.55,
            0.6,
            0.65,
            0.7,
            0.75,
            0.8,
            0.9,
        ):
            raise ValueError("full benchmark keep_ratio is outside the requested sweep")
    elif gate_mode == "threshold":
        # Cell retains a ratio for the existing worker interface, but threshold
        # gating does not use it: actual token retention comes from raw timings.
        keep_ratio = 1.0
        gate_threshold = float(settings.get("gate_threshold", "0"))
        if not math.isfinite(gate_threshold):
            raise ValueError("full benchmark gate_threshold must be a finite raw logit")
    else:
        raise ValueError("full benchmark requires topk or a raw-logit threshold")
    output: Path = args.output_dir
    if not output.is_absolute() or output.resolve().is_relative_to(REPO_ROOT.resolve()):
        raise ValueError(
            "full benchmark output must be absolute and outside the source snapshot"
        )
    contract: dict[str, object] = {
        "schema_version": "m636-full-slice-v1",
        "population": "full",
        "dataset": args.dataset,
        "task": args.task,
        "model_name": args.model_name,
        "model_args_sha256": hashlib.sha256(args.model_args.encode()).hexdigest(),
        "source_manifest_sha256": args.source_manifest_sha256,
        "num_slices": args.num_slices,
        "keep_ratio": keep_ratio,
    }
    if nvila:
        contract.update(
            nvila_input_error_policy=(
                full.NVILA_INPUT_ERROR_POLICY
                if dataset.dataset == "mvbench"
                else full.NVILA_NO_SHORT_INPUT_ERROR_POLICY
            ),
            gpu_ttft_scope=full.NVILA_GPU_TTFT_SCOPE,
            task_loss_requirement_tile=float(settings["task_loss_requirement_tile"]),
            torch_compile=False,
        )
    elif gate_mode == "threshold":
        # Keep historical top-k contracts byte-compatible with completed sweeps.
        contract.update(gate_mode=gate_mode, gate_threshold=gate_threshold)
    return full.Cell(dataset, keep_ratio, args.model_args, output.resolve(), contract)


def main(argv: Sequence[str] | None = None) -> int:
    """Authenticate the source and run grouped slices inside an existing GPU job.

    Args:
        argv (Sequence[str] | None): Optional explicit CLI arguments.

    Returns:
        int: Zero only when every grouped slice has authenticated completion.

    Raises:
        ValueError: Source, model, job, data partition, or output identity differs.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", choices=MODEL_NAMES, required=True)
    parser.add_argument("--model-args", required=True)
    parser.add_argument(
        "--dataset",
        choices=tuple(spec.dataset for spec in full.DATASETS),
        required=True,
    )
    parser.add_argument("--task", required=True)
    parser.add_argument("--slice-id", type=int, required=True)
    parser.add_argument("--num-slices", type=int, required=True)
    parser.add_argument("--slices-per-job", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    args: argparse.Namespace = parser.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID", "").isdigit():
        raise ValueError("GPU full-benchmark work must run through SLURM")
    report_safe(0.0, progress_total=(0, args.slices_per_job))
    verify_source_snapshot(
        REPO_ROOT, expected_manifest_sha256=args.source_manifest_sha256
    )
    cell: full.Cell = make_cell(args)
    publish_create_only_json(
        cell.output / "run_contract.json",
        cell.contract,
        label="full benchmark contract",
    )
    slice_ids: tuple[int, ...] = tuple(
        range(args.slice_id, args.slice_id + args.slices_per_job)
    )
    return full.worker(
        (cell,), args.slice_id, log_root=cell.output / "logs", slice_ids=slice_ids
    )


if __name__ == "__main__":
    raise SystemExit(main())
