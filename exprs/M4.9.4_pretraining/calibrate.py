#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Size one M4.9 model/stage on one GPU before distributed training."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import torch
from accelerate import Accelerator
from torch import nn
from torch.nn.parallel import DistributedDataParallel

EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
for import_root in (
    EXPERIMENT_DIR,
    REPO_ROOT / "exprs/M4.9.1_model_designs",
    REPO_ROOT / "exprs/M4.9.2_training_roster",
    REPO_ROOT / "exprs/M4.9.3_feature_cache",
    REPO_ROOT / "exprs/M4.1_pruner_pretrain",
    REPO_ROOT,
):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m41.batching import bucket_boundaries, SmokeObservation  # noqa: E402
from m41.checkpoint import capture_rng_state, restore_rng_state  # noqa: E402
from m41.config import (  # noqa: E402
    BackboneRoute,
    M40_NATIVE_MULTISCALE_SCHEMA_VERSION,
    Stage,
    TrainingConfig,
)
from m41.data import (  # noqa: E402
    ArrowRouteDataset,
    CollatedBatch,
    CorpusManifest,
    load_corpus_manifest,
)
from m41.stages import (  # noqa: E402
    apply_activation_checkpointing_policy,
    build_optimizer,
    compose_stage,
    OptimizerBundle,
    StageModule,
)
from m41.training import (  # noqa: E402
    _move_batch,
    _run_certification_optimizer_windows,
    DistributedContext,
    finalize_distributed,
    seed_process,
    select_certification_representative,
)
from m491.model import load_model, load_tokenizer, M49Pruner  # noqa: E402
from m492 import open_dataset, TrainingRoster  # noqa: E402
from m493 import CacheBatchFactory, FeatureCacheReader  # noqa: E402
from m494.microbatch import (  # noqa: E402
    CalibrationIdentity,
    load_microbatch_contract,
    MEMORY_CALIBRATION_DETAIL,
    MicrobatchContract,
)
from m494.plan import load_training_plan, TrainingPlan  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report_safe  # noqa: E402


def _load_training_helpers() -> ModuleType:
    """Load the sibling generic-named script without claiming ``train_epoch``.

    Returns:
        ModuleType: Dynamically loaded helper module.
    """
    path: Path = EXPERIMENT_DIR / "train_epoch.py"
    spec: ModuleSpec | None = importlib.util.spec_from_file_location(
        "m494_calibration_helpers", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load M4.9.4 training helpers")
    module: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules["m494_calibration_helpers"] = module
    spec.loader.exec_module(module)
    return module


_TRAINING_HELPERS: ModuleType = _load_training_helpers()


def _parser() -> argparse.ArgumentParser:
    """Build the one-cell calibration CLI.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _batch_profiles(
    primary: int, text_primary: int, ragged: int | None, microbatch: int
) -> tuple[tuple[int, ...], ...]:
    """Cover dense, maximum-text, and padded real batches without duplicates.

    Args:
        primary (int): Largest-patch, longest-text-at-that-patch row.
        text_primary (int): Longest-text row in the active bucket.
        ragged (int | None): Smaller-patch row in the same bucket, if any.
        microbatch (int): Physical rank-local batch size.

    Returns:
        tuple[tuple[int, ...], ...]: Deterministic logical row-index profiles.
    """
    profiles: list[tuple[int, ...]] = [(primary,) * microbatch]
    if text_primary != primary:
        profiles.append(
            (text_primary,)
            if microbatch == 1
            else (primary,) + (text_primary,) * (microbatch - 1)
        )
    if ragged is not None and microbatch >= 2:
        profiles.append(
            (primary, text_primary, ragged) + (primary,) * (microbatch - 3)
            if microbatch >= 3
            else (primary, ragged)
        )
    return tuple(dict.fromkeys(profiles))


def _text_lengths(dataset: ArrowRouteDataset, factory: CacheBatchFactory) -> list[int]:
    """Read token-length metadata without decoding every Arrow route sample.

    Args:
        dataset (ArrowRouteDataset): Real repeat-expanded training stream.
        factory (CacheBatchFactory): Factory retaining the authenticated text cache.

    Returns:
        list[int]: Token counts aligned to the logical training stream.

    Raises:
        RuntimeError: The text cache or length alignment is missing.
    """
    if factory.text_cache is None:
        raise RuntimeError("calibration requires text-cache length metadata")
    keys: list[str] = dataset.table.column("base_example_id").to_pylist()
    repeats: list[int] = dataset.table.column("repeat_count").to_pylist()
    lengths: list[int] = []
    for key, repeat in zip(keys, repeats, strict=True):
        lengths.extend(
            [factory.text_cache.valid_length(key)]
            * (repeat if dataset.split == "train" else 1)
        )
    if len(lengths) != len(dataset) or any(length <= 0 for length in lengths):
        raise RuntimeError("calibration text lengths differ from the training stream")
    return lengths


def _measure_single_gpu(
    *,
    identity: CalibrationIdentity,
    raw_module: StageModule,
    prepared_module: nn.Module,
    stage: Stage,
    dataset: ArrowRouteDataset,
    factory: CacheBatchFactory,
    pos_weight: float,
    context: DistributedContext,
    plan: TrainingPlan,
    logger: logging.Logger,
) -> MicrobatchContract:
    """Measure useful local batches with one-rank DDP and 20% headroom.

    A fresh reducer per trial avoids reusing a DDP reducer after CUDA OOM.
    Only CUDA allocation failure or the memory ceiling selects a smaller batch;
    data, checkpoint, kernel, or other failures remain fatal.

    Args:
        identity (CalibrationIdentity): M4.9 calibration provenance.
        raw_module (StageModule): Unwrapped stage module.
        prepared_module (nn.Module): Accelerate BF16-prepared local module.
        stage (Stage): Active stage.
        dataset (ArrowRouteDataset): Training stream.
        factory (CacheBatchFactory): Exact production batch factory.
        pos_weight (float): Authenticated weighted-BCE positive weight.
        context (DistributedContext): Actual one-rank CUDA process group.
        plan (TrainingPlan): Fixed optimization recipe.
        logger (logging.Logger): File logger for shapes and memory observations.

    Returns:
        MicrobatchContract: One-GPU memory policy for the planned training world.

    Raises:
        RuntimeError: Measurement is not one-rank CUDA or even batch one fails.
    """
    if (
        not context.distributed
        or context.device.type != "cuda"
        or context.world_size != 1
        or identity.measured_world_size != 1
    ):
        raise RuntimeError("memory sizing requires an actual one-rank CUDA group")
    per_rank_limit: int = plan.recipe.effective_batch // plan.world_size
    # World-one loss scaling 1/local_batch equals production world/global_batch.
    local_config: TrainingConfig = replace(plan.recipe, effective_batch=per_rank_limit)
    candidates: tuple[int, ...] = tuple(
        value
        for value in (64, 32, 16, 8, 4, 2, 1)
        if value <= per_rank_limit and per_rank_limit % value == 0
    )
    selected: dict[int, int] = {}
    counts: Sequence[int] = dataset.patch_counts
    lengths: list[int] = _text_lengths(dataset, factory)
    boundaries: tuple[int, ...] = bucket_boundaries(3600)
    initial_state: dict[str, torch.Tensor] = {
        name: tensor.detach().cpu().clone()
        for name, tensor in raw_module.state_dict().items()
    }  # Each value has the corresponding parameter/buffer shape.
    initial_rng: dict[str, object] = capture_rng_state(context.device)
    observations: list[SmokeObservation] = []
    try:
        lower: int = 0
        for bucket_index, boundary in enumerate(boundaries):
            primary: int = select_certification_representative(
                patch_counts=counts,
                dataset=dataset,
                factory=factory,
                selected_patch_cap=3600,
                bucket_boundary=boundary,
            ).index
            active: list[int] = [
                index for index, count in enumerate(counts) if lower < count <= boundary
            ]
            text_primary: int = max(
                active,
                key=lambda index: (lengths[index], counts[index], -index),
                default=primary,
            )
            ragged: int | None = max(
                (index for index in active if counts[index] < counts[primary]),
                key=lambda index: (counts[index], lengths[index], -index),
                default=None,
            )
            for microbatch in candidates:
                peak: int = 0
                passed: bool = True
                detail: str = MEMORY_CALIBRATION_DETAIL
                for profile in _batch_profiles(
                    primary, text_primary, ragged, microbatch
                ):
                    raw_module.load_state_dict(initial_state, strict=True)
                    raw_module.zero_grad(set_to_none=True)
                    restore_rng_state(initial_rng, context.device)
                    torch.cuda.empty_cache()
                    module: DistributedDataParallel | None = None
                    bundle: OptimizerBundle | None = None
                    batch: CollatedBatch | None = None
                    try:
                        module = DistributedDataParallel(
                            prepared_module,
                            device_ids=[context.local_rank],
                            output_device=context.local_rank,
                            find_unused_parameters=True,
                            broadcast_buffers=False,
                        )
                        bundle = build_optimizer(
                            raw_module,
                            stage=stage,
                            planned_updates=3,
                            config=local_config,
                        )
                        torch.cuda.reset_peak_memory_stats(context.device)
                        batch = _move_batch(
                            factory.build([dataset[index] for index in profile]),
                            context.device,
                        )
                        module.train()
                        _run_certification_optimizer_windows(
                            module,
                            raw_module=raw_module,
                            stage=stage,
                            batch=batch,
                            optimizer_bundle=bundle,
                            pos_weight=pos_weight,
                            context=context,
                            config=local_config,
                            chunks_per_rank=per_rank_limit // microbatch,
                        )
                        torch.cuda.synchronize(context.device)
                        allocator_peak: int = int(
                            torch.cuda.max_memory_reserved(context.device)
                        )
                        reserved: int = int(torch.cuda.memory_reserved(context.device))
                        # CUDA's native free-memory query includes allocations
                        # outside PyTorch (context/NCCL), without an NVML dependency.
                        free_bytes, total_bytes = torch.cuda.mem_get_info(
                            context.device
                        )
                        device_used: int = int(total_bytes - free_bytes)
                        external: int = max(0, device_used - reserved)
                        peak = max(peak, allocator_peak + external)
                        logger.info(
                            "bucket=%s microbatch=%s profile=%s allocator_peak=%s "
                            "external_bytes=%s combined_peak=%s",
                            boundary,
                            microbatch,
                            profile,
                            allocator_peak,
                            external,
                            peak,
                        )
                        if peak > int(0.8 * identity.device_total_memory_bytes):
                            passed = False
                            detail = "peak HBM exceeded 80%"
                    except torch.OutOfMemoryError:
                        # Expected only in this explicit memory search, not training.
                        passed = False
                        detail = "CUDA allocation OOM"
                    finally:
                        raw_module.zero_grad(set_to_none=True)
                        del batch, bundle, module
                        torch.cuda.empty_cache()
                    if not passed:
                        break
                observation: SmokeObservation = SmokeObservation(
                    patch_cap=3600,
                    bucket_boundary=boundary,
                    microbatch=microbatch,
                    passed=passed,
                    peak_reserved_bytes=peak or None,
                    device_capacity_bytes=identity.device_total_memory_bytes,
                    detail=detail,
                )
                observations.append(observation)
                logger.info("memory sizing: %s", observation)
                if passed:
                    selected[boundary] = microbatch
                    logger.info(
                        "planned accumulation chunks=%s", per_rank_limit // microbatch
                    )
                    break
            if boundary not in selected:
                raise RuntimeError(
                    f"even microbatch one exceeds memory budget: {boundary}"
                )
            lower = boundary
            report_safe(
                100.0 * (bucket_index + 1) / len(boundaries),
                progress_total=(bucket_index + 1, len(boundaries)),
            )
    finally:
        raw_module.load_state_dict(initial_state, strict=True)
        raw_module.zero_grad(set_to_none=True)
        restore_rng_state(initial_rng, context.device)
    return MicrobatchContract(
        identity=identity,
        requested_patch_cap=3600,
        selected_patch_cap=3600,
        bucket_microbatches=selected,
        observations=tuple(observations),
    )


def _initialize_single_gpu(store: Path) -> DistributedContext:
    """Initialize an explicit NCCL group even though only one GPU is used.

    Args:
        store (Path): New local rendezvous file inside a temporary directory.

    Returns:
        DistributedContext: Actual world-one CUDA topology.
    """
    device: torch.device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.distributed.init_process_group(
        "nccl", init_method=f"file://{store}", rank=0, world_size=1, device_id=device
    )
    return DistributedContext(0, 0, 1, device, True)


def _run(args: argparse.Namespace) -> None:
    """Measure and publish one real model/stage contract.

    The input may be a draft plan with placeholder microbatch files. Contract
    identity excludes those files, so the final rebuilt plan can pin all three
    measured outputs without creating an identity cycle.

    Args:
        args (argparse.Namespace): Parsed calibration request.

    Returns:
        None.
    """
    plan: TrainingPlan = load_training_plan(
        args.plan, getattr(args, "plan_sha256", None)
    )
    stage: Stage = Stage(args.stage)
    output: Path = args.output.expanduser().resolve()
    if output == REPO_ROOT or output.is_relative_to(REPO_ROOT):
        raise ValueError("calibration output must live outside the repository")
    output.parent.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = setup_logger(
        "m494-calibration",
        output.parent / f"calibrate_{plan.design_name}_stage{int(stage)}.log",
        mode="a",
    )
    if (
        int(os.environ.get("WORLD_SIZE", "1")) != 1
        or not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
    ):
        raise RuntimeError("calibration requires exactly one CUDA GPU under SLURM")
    if plan.recipe.effective_batch % plan.world_size != 0:
        raise ValueError("planned world size must divide the global effective batch")
    # CUDA's device-properties extension has no stable public annotation.
    properties: Any = torch.cuda.get_device_properties(0)
    identity: CalibrationIdentity = CalibrationIdentity(
        training_inputs_sha256=plan.calibration_inputs_sha256(int(stage)),
        design_name=plan.design_name,
        stage=int(stage),
        world_size=plan.world_size,
        measured_world_size=1,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda or "unknown",
        device_name=properties.name,
        device_total_memory_bytes=properties.total_memory,
        effective_batch=plan.recipe.effective_batch,
    )
    if output.exists():
        existing: MicrobatchContract = load_microbatch_contract(output)
        if (
            existing.identity != identity
            or existing.requested_patch_cap != 3600
            or existing.selected_patch_cap != 3600
        ):
            raise ValueError("existing calibration has different inputs or runtime")
        logger.info("matching single-GPU calibration already complete")
        report_safe(100.0)
        return
    report_safe(0.0)
    store: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory(
        prefix="m494_calibration_"
    )
    initialized_context: DistributedContext | None = None
    try:
        context: DistributedContext = _initialize_single_gpu(
            Path(store.name) / "rendezvous"
        )
        initialized_context = context
        seed_process(plan.recipe.seed, context.rank, context.device)
        roster: TrainingRoster = _TRAINING_HELPERS._load_roster(plan)
        dataset: ArrowRouteDataset = open_dataset(roster, "train")
        model: M49Pruner = load_model(
            plan.design_name,
            so400m_revision=plan.so400m_revision,
            base_revision=plan.base_revision,
        )
        module: StageModule = compose_stage(model, stage)
        apply_activation_checkpointing_policy(module, route="naflex", stage=stage)
        module.to(context.device)
        # Accelerate supplies Trainer's BF16 forward wrapping. World-one
        # Accelerate does not add DDP, so each trial wraps it explicitly below.
        accelerator: Accelerator = Accelerator(mixed_precision="bf16")
        wrapped: nn.Module = accelerator.prepare_model(module)
        if isinstance(wrapped, DistributedDataParallel):
            raise RuntimeError("run calibration directly with Python, not torchrun")
        vision_cache: FeatureCacheReader | None = None
        if stage is Stage.HEAD:
            vision_cache = _TRAINING_HELPERS._load_cache(
                Path(plan.train_vision_cache_completion.path),
                plan.train_vision_cache_completion.sha256,
            )
        # Stage 3 still builds live text, but cached length metadata selects
        # its worst real shapes without repeatedly tokenizing the full roster.
        text_cache: FeatureCacheReader = _TRAINING_HELPERS._load_cache(
            Path(plan.train_text_cache_completion.path),
            plan.train_text_cache_completion.sha256,
        )
        tokenizer: object | None = None
        if stage is Stage.FULL:
            tokenizer = load_tokenizer(
                plan.design_name,
                so400m_revision=plan.so400m_revision,
                base_revision=plan.base_revision,
            )
        corpus_info: object = roster.manifest.get("corpus")
        if not isinstance(corpus_info, dict) or not isinstance(
            corpus_info.get("root"), str
        ):
            raise RuntimeError("roster corpus root is malformed")
        corpus: CorpusManifest = load_corpus_manifest(
            Path(cast(str, corpus_info["root"])),
            required_schema=M40_NATIVE_MULTISCALE_SCHEMA_VERSION,
        )
        factory: CacheBatchFactory = CacheBatchFactory(
            stage=stage,
            route=BackboneRoute.NAFLEX,
            corpus=corpus,
            tokenizer=tokenizer,
            vision_cache=vision_cache,
            text_cache=text_cache,
        )
        contract: MicrobatchContract = _measure_single_gpu(
            identity=identity,
            raw_module=module,
            prepared_module=wrapped,
            stage=stage,
            dataset=dataset,
            factory=factory,
            pos_weight=_TRAINING_HELPERS._class_pos_weight(roster),
            context=context,
            plan=plan,
            logger=logger,
        )
        contract.write(output)
        report_safe(100.0, progress_total=(6, 6))
    finally:
        if initialized_context is not None:
            finalize_distributed(initialized_context)
        store.cleanup()


def main(argv: Sequence[str] | None = None) -> int:
    """Parse and execute one single-GPU memory calibration.

    Args:
        argv (Sequence[str] | None): Optional explicit arguments.

    Returns:
        int: Zero after publication.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    _run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
