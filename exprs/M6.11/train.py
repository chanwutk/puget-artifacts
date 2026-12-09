# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Train only frame relevance with M6.3's HF/cache/checkpoint infrastructure.

The caller supplies an authenticated M4.9 Text S1 export, dataset and run-plan
identity. This module neither submits jobs nor changes an existing experiment.
"""

from __future__ import annotations

import math
import sys
from functools import partial
from pathlib import Path
from typing import cast, Literal, Mapping

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "exprs/M6.5"))
import m65  # noqa: E402,F401 -- existing experiment dependency bootstrap.
import torch  # noqa: E402
from m634.loss import sample_normalized_weighted_bce  # noqa: E402
from m634.optimizer import (  # noqa: E402
    AdamWParameterGroup,
    build_parameter_groups,
    create_adamw,
    OptimizerPeaks,
)
from m634.runtime import (  # noqa: E402
    AuthenticatedCheckpointCallback,
    collate_relevance,
    ProgressCallback,
    RelevanceTrainer,
    require_checkpoint_model_state,
    select_resume_checkpoint,
    WallclockCheckpointCallback,
)
from m634.spatial_only import load_spatial_only_pruner, SpatialOnlyPruner  # noqa: E402
from m65.training import load_spatial_teacher  # noqa: E402
from stove.temporal_pruner import TemporalPrunerBatch  # noqa: E402
from stove.temporal_pruner._m41 import M41TemporalPromptEncoder  # noqa: E402
from stove.temporal_pruner._scorer_fusion import (  # noqa: E402
    ScorerFusionTrainingPruner,
)
from stove.temporal_pruner._temporal_only import (  # noqa: E402
    TemporalFrameOutput,
    TemporalOnlyPruner,
)
from torch import nn  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402
from transformers import set_seed, TrainingArguments  # noqa: E402

# Confirmed temporal-only recipe; mean and attention variants share it.
LEARNING_RATE: float = 1e-5
EPOCHS: float = 5.0
WARMUP_RATIO: float = 0.1


def build_model(
    source_export: Path,
    *,
    expected_contract_sha256: str,
    pooling: Literal["mean", "attention"] = "mean",
    seed: int = 0,
    checkpoint: Mapping[str, object] | None = None,
) -> TemporalOnlyPruner:
    """Restore S1 or full E10 spatial weights, then initialize temporal-only work.

    Args:
        source_export (Path): Authenticated original M4.9 Text S1 export.
        expected_contract_sha256 (str): Pinned export-contract digest.
        pooling (Literal["mean", "attention"]): Per-layer frame summary variant.
        seed (int): Same temporal initialization seed for both pooling variants.
        checkpoint (Mapping[str, object] | None): V2's authenticated E10 spatial
            adapter/scorer and trained tower tails; None keeps original V1 S1.
    Returns:
        TemporalOnlyPruner: CPU model; HF owns device placement and autocast.
    Raises:
        ValueError: Pooling or the source export is incompatible.
    """
    if pooling not in ("mean", "attention"):
        raise ValueError("pooling must be mean or attention")
    set_seed(seed)
    spatial: SpatialOnlyPruner
    if checkpoint is None:
        spatial = load_spatial_only_pruner(
            source_export,
            expected_contract_sha256=expected_contract_sha256,
            device=torch.device("cpu"),
            vision_prefix_depth=6,
            assume_no_patch_padding=True,
        )
    else:
        spatial = load_spatial_teacher(
            Path(cast(str, checkpoint["path"])),
            expected_run_plan_sha256=cast(str, checkpoint["run_plan_sha256"]),
            expected_model_sha256=cast(str, checkpoint["model_sha256"]),
            m41_export_dir=source_export,
            expected_contract_sha256=expected_contract_sha256,
            device=torch.device("cpu"),
        )
    source: ScorerFusionTrainingPruner = ScorerFusionTrainingPruner(
        adapter=spatial.adapter,
        text_tail=spatial.text_tail,
        spatial_head=spatial.spatial_head,
        temporal_prompt=M41TemporalPromptEncoder(spatial.adapter.head),
        hidden_size=spatial.adapter.hidden_size,
        depth=spatial.adapter.depth,
    )
    # Construct shared temporal weights first, so attention probes do not change
    # the initial head/attention weights relative to the mean-pooling ablation.
    if pooling == "attention":
        source.enable_attention_summaries()
    return TemporalOnlyPruner(source)


class TemporalTrainingModule(nn.Module):
    """Apply one sample-normalized frame BCE without any patch scorer execution.

    Attributes:
        model (TemporalOnlyPruner): Frozen spatial backbone plus temporal predictor.
        pos_weight (float): Training-derived, sample-normalized class weight.
    """

    def __init__(
        self,
        model: TemporalOnlyPruner,
        *,
        pos_weight: float,
        activation_checkpointing: bool = True,
    ) -> None:
        """Bind frame supervision and optionally checkpoint active temporal work.

        Args:
            model (TemporalOnlyPruner): Newly initialized temporal-only model.
            pos_weight (float): Positive finite BCE weight from the training set.
            activation_checkpointing (bool): Recompute only trainable components.
        Returns:
            None.
        Raises:
            ValueError: The positive class weight is invalid.
        """
        super().__init__()
        if not math.isfinite(pos_weight) or pos_weight <= 0:
            raise ValueError("pos_weight must be positive and finite")
        self.model: TemporalOnlyPruner = model
        self.pos_weight: float = pos_weight
        if activation_checkpointing:
            model.enable_activation_checkpointing()

    def forward(self, **inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Supervise exact sampled frames, not selected-mask or OR-pooled cube labels.

        Args:
            **inputs (torch.Tensor): Cached model tensors and target_frame_muse.
        Returns:
            dict[str, torch.Tensor]: Scalar temporal loss for HF Trainer.
        Requirements:
            The CPU data adapter supplies original Muse targets (B,F), matching
            sampled timestamps. Every sample has a valid frame. Device placement,
            no-padding cache geometry and binary targets are caller-owned.
        """
        output: TemporalFrameOutput = self.model(
            TemporalPrunerBatch(
                vision_inputs=inputs["vision"],
                text_inputs=inputs["text"],
                patch_mask=inputs["patch_mask"],
                frame_timestamps=inputs["timestamps"],
                text_attention_mask=inputs["text_mask"],
            )
        )
        loss: torch.Tensor = sample_normalized_weighted_bce(  # ()
            output.temporal_logits,
            inputs["target_frame_muse"],
            output.valid_frame_mask,
            pos_weight=self.pos_weight,
        ).mean()
        return {"loss": loss}


class CachedTemporalTrainingModule(TemporalTrainingModule):
    """Reuse the full state dict/optimizer while bypassing frozen spatial execution.

    Attributes:
        model (TemporalOnlyPruner): Frozen E10 state and active temporal predictor.
        pos_weight (float): Training weight from selected V2 frame targets.
    """

    def forward(self, **inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Calculate frame BCE from frozen means and verified frame labels.

        Args:
            **inputs (torch.Tensor): Unpadded summary/text tensors and frame target.
        Returns:
            dict[str, torch.Tensor]: Scalar frame BCE for HF Trainer.
        Requirements:
            Producers authenticate E10, question/choices, geometry, timestamps
            and native dtypes. Targets are requested frames, not tested cube ORs.
        """
        output: TemporalFrameOutput = self.model.forward_summaries(
            inputs["summaries"],
            inputs["text"],
            inputs["timestamps"],
            inputs["valid_frame_mask"],
            inputs["text_mask"],
        )
        loss: torch.Tensor = sample_normalized_weighted_bce(  # ()
            output.temporal_logits,
            inputs["target_frame_muse"],
            output.valid_frame_mask,
            pos_weight=self.pos_weight,
        ).mean()
        return {"loss": loss}


def collate_summaries(
    samples: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Add a batch dimension as views, never allocate a padded summary canvas.

    Args:
        samples (list[dict[str, torch.Tensor]]): One unpadded cached example.
    Returns:
        dict[str, torch.Tensor]: Batch-first cache tensors and frame targets.
    Raises:
        ValueError: Microbatch differs from the fixed one-video contract.
    """
    if len(samples) != 1:
        raise ValueError("M6.11 summary training requires microbatch one")
    return {name: tensor.unsqueeze(0) for name, tensor in samples[0].items()}


def parameter_groups(
    module: TemporalTrainingModule, *, learning_rate: float = LEARNING_RATE
) -> list[AdamWParameterGroup]:
    """Reuse HF decay rules with a single LR for active temporal parameters.

    Args:
        module (TemporalTrainingModule): Frozen original and active temporal model.
        learning_rate (float): Peak temporal/probe/head LR; defaults to 1e-5.
    Returns:
        list[AdamWParameterGroup]: No frozen tensors; queries/probes/norm/bias decay0.
    """
    groups: list[AdamWParameterGroup] = build_parameter_groups(
        module.model.source,
        OptimizerPeaks(learning_rate, learning_rate),
    )
    for group in groups:
        group["param_names"] = tuple(
            f"model.source.{name}" for name in group["param_names"]
        )
    return groups


def training_arguments(
    output_dir: Path,
    *,
    gradient_accumulation_steps: int,
    learning_rate: float = LEARNING_RATE,
    epochs: float = EPOCHS,
    warmup_ratio: float = WARMUP_RATIO,
    seed: int = 0,
) -> TrainingArguments:
    """Use native BF16 HF scheduling/DDP; the launch decides the global batch.

    Args:
        output_dir (Path): Independent mean or attention run output directory.
        gradient_accumulation_steps (int): Effective batch = ranks times this value.
        learning_rate (float): Peak temporal learning rate; defaults to 1e-5.
        epochs (float): Total epochs; defaults to five.
        warmup_ratio (float): Warmup fraction; defaults to ten percent.
        seed (int): Shared data/model seed for both variants.
    Returns:
        TrainingArguments: BF16, no compile, microbatch1, linear decay and clipping.
    """
    return TrainingArguments(
        output_dir=str(output_dir),
        do_train=True,
        do_eval=False,
        eval_strategy="no",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        lr_scheduler_type="linear",
        warmup_ratio=warmup_ratio,
        max_grad_norm=1.0,
        bf16=True,
        tf32=True,
        seed=seed,
        data_seed=seed,
        save_strategy="no",  # Existing epoch and 15-minute callbacks save HF state.
        logging_steps=1,
        report_to="none",
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
    )


def build_trainer(
    module: TemporalTrainingModule,
    dataset: Dataset[dict[str, torch.Tensor]],
    args: TrainingArguments,
    *,
    run_plan_sha256: str,
    segment_seconds: int = 0,
) -> tuple[RelevanceTrainer, AuthenticatedCheckpointCallback]:
    """Reuse full HF optimizer/RNG checkpoints, epoch-ready markers and progress.

    Args:
        module (TemporalTrainingModule): Complete model with its frame BCE wrapper.
        dataset (Dataset[dict[str, torch.Tensor]]): Authenticated temporal dataset.
        args (TrainingArguments): The variant's output, seed, LR and DDP settings.
        run_plan_sha256 (str): Pinned model/data/recipe identity for safe resume.
        segment_seconds (int): Optional timed stop after a resumable optimizer step.
    Returns:
        tuple[RelevanceTrainer, AuthenticatedCheckpointCallback]: HF trainer and
            its initial/epoch checkpoint publisher.
    Raises:
        ValueError: Output directory or the microbatch-one input contract differs.
    """
    if args.output_dir is None or args.per_device_train_batch_size != 1:
        raise ValueError("M6.11 requires an output directory and microbatch one")
    callback: AuthenticatedCheckpointCallback = AuthenticatedCheckpointCallback(
        Path(args.output_dir),
        run_plan_sha256=run_plan_sha256,
        validation_ready=True,
    )
    trainer: RelevanceTrainer = RelevanceTrainer(
        model=module,
        args=args,
        train_dataset=dataset,
        data_collator=(
            collate_summaries
            if isinstance(module, CachedTemporalTrainingModule)
            else partial(collate_relevance, assume_no_patch_padding=True)
        ),
        callbacks=[
            ProgressCallback(),
            callback,
            WallclockCheckpointCallback(segment_seconds=segment_seconds),
        ],
        optimizers=(
            create_adamw(parameter_groups(module, learning_rate=args.learning_rate)),
            None,
        ),
    )
    return trainer, callback


def run_training(
    trainer: RelevanceTrainer, callback: AuthenticatedCheckpointCallback
) -> None:
    """Automatically restore the latest authenticated full checkpoint or save E0.

    Args:
        trainer (RelevanceTrainer): Already configured HF/DDP trainer.
        callback (AuthenticatedCheckpointCallback): Matching run identity/publisher.
    Returns:
        None.
    Raises:
        RuntimeError: A prior checkpoint belongs to another run or model shape.
    """
    resume: Path | None = select_resume_checkpoint(
        callback.output_dir, run_plan_sha256=callback.run_plan_sha256
    )
    if resume is None:
        trainer.publish_initial_checkpoint(callback)
    else:
        require_checkpoint_model_state(resume, trainer.model)
    # HF restores optimizer, scheduler, RNG, distributed sampler and step position:
    # https://huggingface.co/docs/transformers/main_classes/trainer#transformers.Trainer.train
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    if trainer.state.global_step >= trainer.state.max_steps:
        trainer.save_model(str(callback.output_dir / "final"))
