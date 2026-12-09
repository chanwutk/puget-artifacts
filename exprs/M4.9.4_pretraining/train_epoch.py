#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Train or initialize exactly one M4.9.4 stage epoch without validation."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as dist
from accelerate import PartialState

EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
DEPENDENCY_ROOTS: tuple[Path, ...] = (
    EXPERIMENT_DIR,
    REPO_ROOT / "exprs/M4.9.1_model_designs",
    REPO_ROOT / "exprs/M4.9.2_training_roster",
    REPO_ROOT / "exprs/M4.9.3_feature_cache",
    REPO_ROOT / "exprs/M4.9.5_validation",
    REPO_ROOT / "exprs/M4.1_pruner_pretrain",
    REPO_ROOT / "exprs/M2.4_rl_budget_accuracy",
    REPO_ROOT,
)
for import_root in DEPENDENCY_ROOTS:
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m41.batching import epoch_update_windows  # noqa: E402
from m41.checkpoint import capture_rng_state, restore_rng_state  # noqa: E402
from m41.config import (  # noqa: E402
    BackboneRoute,
    M40_NATIVE_MULTISCALE_SCHEMA_VERSION,
    Stage,
)
from m41.data import (  # noqa: E402
    ArrowRouteDataset,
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
    _raise_on_distributed_error,
    DistributedContext,
    finalize_distributed,
    seed_process,
    synchronize_distributed,
)
from m491.artifact import read_json  # noqa: E402
from m491.model import load_model, load_tokenizer, M49Pruner  # noqa: E402
from m492 import load_roster, open_dataset, TrainingRoster  # noqa: E402
from m493 import (  # noqa: E402
    CacheBatchFactory,
    CachePlan,
    FeatureCacheReader,
    load_completion,
)
from m494.checkpoint import (  # noqa: E402
    checkpoint_dir,
    CheckpointIdentity,
    latest_stage_checkpoint,
    load_checkpoint_policy,
    load_epoch_checkpoint,
    save_epoch_checkpoint_distributed,
    verify_checkpoint_payload_integrity,
)
from m494.microbatch import (  # noqa: E402
    load_microbatch_contract,
    MicrobatchContract,
    require_microbatch_execution_contract,
)
from m494.plan import load_training_plan, TrainingPlan  # noqa: E402
from m494.step_checkpoint import prune_step_checkpoints  # noqa: E402
from m494.trainer import run_epoch  # noqa: E402
from m495 import (  # noqa: E402
    authenticate_selection_payload,
    load_selection,
    StageSelection,
)
from stove.progress import report_safe  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    """Build the explicit one-epoch command-line contract.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--target-epoch", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser


def _initialize_distributed(expected_world_size: int) -> DistributedContext:
    """Let Accelerate initialize the source-pinned torchrun topology.

    Args:
        expected_world_size (int): World size frozen by the plan.

    Returns:
        DistributedContext: M4.1-kernel-compatible topology.

    Raises:
        RuntimeError: Runtime and plan world sizes differ or CUDA is absent.
    """
    world_size: int = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != expected_world_size:
        raise RuntimeError(
            f"runtime world size {world_size} differs from plan {expected_world_size}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("M4.9.4 training requires CUDA under SLURM")
    # PartialState is shared with Trainer's Accelerator. It selects the local
    # device and initializes NCCL; Trainer later owns the DDP model wrapper.
    state: PartialState = PartialState()
    device: torch.device | None = state.device
    if (
        state.num_processes != expected_world_size
        or device is None
        or device.type != "cuda"
        or (expected_world_size > 1 and state.backend != "nccl")
    ):
        raise RuntimeError("Accelerate topology differs from the CUDA training plan")
    return DistributedContext(
        state.process_index,
        state.local_process_index,
        state.num_processes,
        device,
        state.use_distributed,
    )


def _semantic_digest(path: Path, field: str) -> str:
    """Read one semantic digest from an exact-file-pinned JSON artifact.

    Args:
        path (Path): Authenticated JSON path.
        field (str): Digest field name.

    Returns:
        str: Semantic digest.

    Raises:
        ValueError: The field is absent or not a string.
    """
    value: object = read_json(path).get(field)
    if not isinstance(value, str):
        raise ValueError(f"{path} lacks string field {field}")
    return value


def _load_roster(plan: TrainingPlan) -> TrainingRoster:
    """Authenticate the training roster pinned by the plan.

    Args:
        plan (TrainingPlan): Authenticated training plan.

    Returns:
        TrainingRoster: Exact roster and split files.
    """
    manifest: Path = plan.roster_manifest.authenticate()
    return load_roster(
        manifest.parent,
        expected_manifest_file_sha256=plan.roster_manifest.sha256,
        expected_semantic_sha256=_semantic_digest(manifest, "sha256"),
    )


def _load_cache(identity_path: Path, identity_sha256: str) -> FeatureCacheReader:
    """Authenticate and open one generic-width cache completion.

    Args:
        identity_path (Path): Cache ``completion.json`` path.
        identity_sha256 (str): Exact completion file digest.

    Returns:
        FeatureCacheReader: Lazy authenticated reader.
    """
    cache_plan: CachePlan = load_completion(
        identity_path,
        expected_file_sha256=identity_sha256,
        expected_completion_sha256=_semantic_digest(identity_path, "sha256"),
    )
    return FeatureCacheReader(cache_plan)


def _class_pos_weight(roster: TrainingRoster) -> float:
    """Compute M4.1's repeat-weighted, sample-normalized BCE weight.

    Args:
        roster (TrainingRoster): Authenticated roster.

    Returns:
        float: Negative mass divided by positive mass.

    """
    return roster.pos_weight


def _gather_rng(context: DistributedContext) -> dict[int, Mapping[str, object]]:
    """Gather exact rank-local RNG streams onto every rank.

    Args:
        context (DistributedContext): Runtime topology.

    Returns:
        dict[int, Mapping[str, object]]: Complete rank-indexed RNG states.
    """
    local: Mapping[str, object] = capture_rng_state(context.device)
    if not context.distributed:
        return {0: local}
    gathered: list[Mapping[str, object] | None] = [None] * context.world_size
    dist.all_gather_object(gathered, local)
    return {
        rank: cast(Mapping[str, object], state) for rank, state in enumerate(gathered)
    }


def _promote(
    module: StageModule,
    *,
    target_stage: Stage,
    source_checkpoint: Path,
) -> None:
    """Promote exactly head, then head plus vision, into a fresh next stage.

    Args:
        module (StageModule): Fresh target-stage composition.
        target_stage (Stage): Stage two or three.
        source_checkpoint (Path): Authenticated AP-winning predecessor.

    Returns:
        None.

    Raises:
        ValueError: Stage one is requested.
        RuntimeError: Tensor names, shapes, or dtypes differ.
    """
    if target_stage is Stage.HEAD:
        raise ValueError("stage one has no predecessor")
    source: dict[str, torch.Tensor] = load_checkpoint_policy(source_checkpoint)
    target: dict[str, torch.Tensor] = dict(module.state_dict())
    candidates: dict[str, torch.Tensor] = {}
    if target_stage is Stage.VISION_HEAD:
        required: set[str] = {name for name in target if name.startswith("head.")}
        candidates = {
            name: tensor for name, tensor in source.items() if name.startswith("head.")
        }
    else:
        required = {
            name
            for name in target
            if name.startswith("pruner.head.")
            or name.startswith("pruner.vision_encoder.")
        }
        for name, tensor in source.items():
            if name.startswith("head.") or name.startswith("vision_encoder."):
                candidates[f"pruner.{name}"] = tensor
    if set(candidates) != required:
        raise RuntimeError("predecessor promotion tensor names differ")
    for name in required:
        source_tensor: torch.Tensor = candidates[name]  # Same shape as target[name].
        target_tensor: torch.Tensor = target[name]  # Target parameter shape.
        if (
            source_tensor.shape != target_tensor.shape
            or source_tensor.dtype != target_tensor.dtype
        ):
            raise RuntimeError(f"predecessor promotion tensor differs: {name}")
        target[name] = source_tensor
    module.load_state_dict(target, strict=True)


def _load_predecessor(
    output_root: Path,
    *,
    plan: TrainingPlan,
    target_stage: Stage,
    module: StageModule,
) -> str:
    """Authenticate the finalized AP winner and promote its allowed modules.

    Args:
        output_root (Path): All-stage output root.
        plan (TrainingPlan): Authenticated training plan.
        target_stage (Stage): Stage two or three.
        module (StageModule): Fresh target composition.

    Returns:
        str: Self-digest of the predecessor selection.

    Raises:
        RuntimeError: Selection bytes disagree with checkpoint payloads.
    """
    prior_stage: int = int(target_stage) - 1
    selection: StageSelection = load_selection(
        output_root / f"stage{prior_stage}" / "selection.json",
        expected_training_plan_sha256=plan.plan_sha256,
        expected_stage=prior_stage,
    )
    authenticate_selection_payload(selection)
    selected: Path = Path(selection.checkpoint)
    verify_checkpoint_payload_integrity(
        selected,
        expected_plan_sha256=plan.plan_sha256,
        expected_stage=prior_stage,
        expected_epoch=selection.best_epoch,
    )
    _promote(module, target_stage=target_stage, source_checkpoint=selected)
    return selection.sha256


def _run(args: argparse.Namespace) -> None:
    """Execute one epoch or all remaining epochs with shared initialized state.

    Args:
        args (argparse.Namespace): Parsed CLI arguments.

    Returns:
        None.
    """
    plan: TrainingPlan = load_training_plan(args.plan, args.plan_sha256)
    stage: Stage = Stage(args.stage)
    all_epochs: bool = bool(getattr(args, "all_epochs", False))
    target_epoch: int = plan.recipe.max_epochs if all_epochs else args.target_epoch
    output_root: Path = args.output_root.expanduser().resolve()
    if (
        isinstance(target_epoch, bool)
        or not 0 <= target_epoch <= plan.recipe.max_epochs
    ):
        raise ValueError("target epoch must be in [0, max_epochs]")
    destination: Path = checkpoint_dir(output_root, int(stage), target_epoch)
    if destination.exists():
        verify_checkpoint_payload_integrity(
            destination,
            expected_plan_sha256=plan.plan_sha256,
            expected_stage=int(stage),
            expected_epoch=target_epoch,
        )
        return
    latest: Path | None = (
        latest_stage_checkpoint(output_root, plan=plan, stage=int(stage))
        if all_epochs
        else None
    )
    previous_epoch: int = target_epoch - 1
    if all_epochs:
        previous_epoch = (
            int(latest.name.removeprefix("epoch_")) if latest is not None else -1
        )
    context: DistributedContext = _initialize_distributed(plan.world_size)
    try:
        seed_process(plan.recipe.seed, context.rank, context.device)
        roster: TrainingRoster = _load_roster(plan)
        dataset: ArrowRouteDataset = open_dataset(roster, "train")
        contract: MicrobatchContract = load_microbatch_contract(
            plan.microbatch_contract(int(stage)).authenticate()
        )
        require_microbatch_execution_contract(
            contract,
            training_inputs_sha256=plan.calibration_inputs_sha256(int(stage)),
            design_name=plan.design_name,
            stage=int(stage),
            world_size=plan.world_size,
            effective_batch=plan.recipe.effective_batch,
            device=context.device,
        )
        model: M49Pruner = load_model(
            plan.design_name,
            so400m_revision=plan.so400m_revision,
            base_revision=plan.base_revision,
        )
        module: StageModule = compose_stage(model, stage)
        predecessor_sha256: str | None = None
        if stage is not Stage.HEAD:
            predecessor_sha256 = _load_predecessor(
                output_root, plan=plan, target_stage=stage, module=module
            )
        apply_activation_checkpointing_policy(module, route="naflex", stage=stage)
        module.to(context.device)
        windows: tuple[tuple[int, ...], ...] = epoch_update_windows(
            dataset.patch_counts,
            route=BackboneRoute.NAFLEX,
            selected_patch_cap=contract.selected_patch_cap,
            effective_batch=plan.recipe.effective_batch,
            seed=plan.recipe.seed,
            epoch=1,
        )
        updates_per_epoch: int = len(windows)
        optimizer: OptimizerBundle = build_optimizer(
            module,
            stage=stage,
            planned_updates=updates_per_epoch * plan.recipe.max_epochs,
            config=plan.recipe,
        )
        if previous_epoch >= 0:
            previous: Path = checkpoint_dir(output_root, int(stage), previous_epoch)
            marker: dict[str, Any] = load_epoch_checkpoint(
                previous,
                plan=plan,
                stage=int(stage),
                epoch=previous_epoch,
                model=module,
                optimizer=optimizer.optimizer,
                scheduler=optimizer.scheduler,
                rank=context.rank,
                device=context.device,
                restore_rng_state_fn=restore_rng_state,
            )
            if marker.get("predecessor_selection_sha256") != predecessor_sha256:
                raise RuntimeError("same-stage predecessor selection digest differs")
        if target_epoch > 0:
            vision_cache: FeatureCacheReader | None = None
            if stage is Stage.HEAD:
                vision_cache = _load_cache(
                    Path(plan.train_vision_cache_completion.path),
                    plan.train_vision_cache_completion.sha256,
                )
            text_cache: FeatureCacheReader | None = None
            if stage in {Stage.HEAD, Stage.VISION_HEAD}:
                text_cache = _load_cache(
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
        for current_epoch in range(previous_epoch + 1, target_epoch + 1):
            if current_epoch > 0:
                completed_updates: int = run_epoch(
                    module,
                    stage=stage,
                    route=BackboneRoute.NAFLEX,
                    dataset=dataset,
                    factory=factory,
                    microbatch_contract=contract,
                    optimizer_bundle=optimizer,
                    pos_weight=_class_pos_weight(roster),
                    context=context,
                    config=plan.recipe,
                    epoch=current_epoch,
                    completed_updates_before_epoch=(current_epoch - 1)
                    * updates_per_epoch,
                    total_planned_updates=updates_per_epoch * plan.recipe.max_epochs,
                    output_dir=output_root / f"stage{int(stage)}" / "trainer",
                    stage_progress=all_epochs,
                    training_plan_sha256=plan.plan_sha256 if all_epochs else None,
                )
                if completed_updates != updates_per_epoch:
                    raise RuntimeError(
                        "one-epoch runner completed an unexpected update count"
                    )
            rng_by_rank: dict[int, Mapping[str, object]] = _gather_rng(context)
            save_epoch_checkpoint_distributed(
                output_root,
                identity=CheckpointIdentity(
                    training_plan_sha256=plan.plan_sha256,
                    stage=int(stage),
                    epoch=current_epoch,
                    sampler_epoch=current_epoch + 1,
                    optimizer_updates=current_epoch * updates_per_epoch,
                    updates_per_epoch=updates_per_epoch,
                    world_size=plan.world_size,
                    predecessor_selection_sha256=predecessor_sha256,
                ),
                model=module,
                optimizer=optimizer.optimizer,
                scheduler=optimizer.scheduler,
                rng_by_rank=rng_by_rank,
                rank=context.rank,
                distributed=context.distributed,
            )
            synchronize_distributed(context)
            cleanup_error: str | None = None
            if all_epochs and current_epoch > 0 and context.is_main:
                try:
                    prune_step_checkpoints(
                        output_root
                        / f"stage{int(stage)}"
                        / "trainer"
                        / f"epoch_{current_epoch:03d}"
                    )
                except Exception as error:
                    cleanup_error = f"{type(error).__name__}: {error}"
            _raise_on_distributed_error(
                context,
                operation="checkpoint",
                phase="native cleanup",
                local_error=cleanup_error,
            )
            logging.info("published stage %s epoch %s", int(stage), current_epoch)
    finally:
        finalize_distributed(context)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, log failures, and run exactly one transition.

    Args:
        argv (Sequence[str] | None): Optional explicit arguments.

    Returns:
        int: Zero after an authenticated no-op or publication.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    output_root: Path = args.output_root.expanduser().resolve()
    log_dir: Path = output_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    rank: int = int(os.environ.get("RANK", "0"))
    logging.basicConfig(
        filename=log_dir
        / f"train_stage{args.stage}_epoch{args.target_epoch:03d}_rank{rank}.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.info("starting one-epoch training transition")
    report_safe(0.0)
    _run(args)
    report_safe(100.0)
    logging.info("completed one-epoch training transition")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
