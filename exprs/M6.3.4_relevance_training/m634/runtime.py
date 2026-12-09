# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Cached-feature dataset and thin Hugging Face training integration."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as dist
from safetensors import safe_open, SafetensorError
from stove.progress import report
from stove.pruner import NaFlexVisionEncoder
from stove.slurm import atomic_write_text
from stove.temporal_pruner import (
    enable_temporal_pruner_activation_checkpointing,
    EveryLayerAddbackPruner,
    OneTimeAddbackTrainingPruner,
    TemporalPrunerBatch,
    TrainingPrunerOutput,
)
from torch import nn
from torch.utils.data import Dataset
from transformers import Trainer, TrainerCallback, TrainerControl, TrainerState
from transformers.training_args import TrainingArguments

from .features import FrozenFeatures, FrozenFeatureStore
from .json_utils import canonical_json
from .labels import LabelView, TrainingLabel
from .loss import three_head_loss
from .native_vision import encode_native_vision, NativeVideoStore
from .protocols import MAX_SMOKE_FRAMES, MAX_SMOKE_PATCHES
from .schema import HEAD_NAMES, HeadName
from .spatial_only import SpatialOnlyTrainingModule

# Trainer uses this only because M4.1's final prompt text FFN is structural but
# intentionally absent from every output loss.
DDP_FIND_UNUSED_PARAMETERS: bool = True

# Pilots retain their historical step-300 recovery point. Production instead
# uses wall-clock rolling saves plus every completed epoch boundary.
CHECKPOINT_STEPS: int = 300

# Wall-clock production saves stay near 15 minutes even when video shapes vary.
CHECKPOINT_SECONDS: int = 900


class RelevanceDataset(Dataset[dict[str, torch.Tensor]]):
    """Join one label view to authenticated frozen feature stores.

    Attributes:
        labels (LabelView): Exact selected label rows.
        vision (FrozenFeatureStore): Frozen vision features.
        text (FrozenFeatureStore): Frozen text features.
        native_vision (NativeVideoStore | None): Native frames for hybrid training.
    """

    def __init__(
        self,
        labels: LabelView,
        vision: FrozenFeatureStore,
        text: FrozenFeatureStore,
        *,
        native_vision: NativeVideoStore | None = None,
    ) -> None:
        """Bind the three lazy stores.

        Args:
            labels (LabelView): Exact authenticated training view.
            vision (FrozenFeatureStore): Frozen vision outputs.
            text (FrozenFeatureStore): Frozen text outputs.
            native_vision (NativeVideoStore | None): Native reader; None retains
                full-vision-cache loading for existing runs and validation.

        Returns:
            None.
        """
        self.labels: LabelView = labels
        self.vision: FrozenFeatureStore = vision
        self.text: FrozenFeatureStore = text
        self.native_vision: NativeVideoStore | None = native_vision

    def __len__(self) -> int:
        """Return the number of selected examples.

        Returns:
            int: Label-view size.
        """
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Load one label, cached text, and cached features or native frames.

        Args:
            index (int): Selected row index.

        Returns:
            dict[str, torch.Tensor]: Unpadded model inputs and three targets.

        Requirements:
            Cache provenance guarantees matching vision/label geometry and
            complete context coverage.
        """
        label: TrainingLabel = self.labels[index]
        text: FrozenFeatures = self.text.get(label.example_id)
        frames: int = label.frame_timestamps.shape[0]
        cubes: int = label.temporal.shape[0]
        patches: int = label.spatial.shape[1]
        if (
            frames != 2 * cubes
            or frames > MAX_SMOKE_FRAMES
            or patches > MAX_SMOKE_PATCHES
            or label.spatial.shape != (cubes, patches)
            or label.joint.shape != (cubes, patches)
            or label.valid_patches.shape != (cubes, patches)
        ):
            raise RuntimeError(
                f"cached vision and label geometry differ for {label.example_id}"
            )
        output: dict[str, torch.Tensor] = {
            "text": text.hidden,
            "text_mask": text.mask,
            "timestamps": label.frame_timestamps,
            "target_spatial": label.spatial,
            "target_temporal": label.temporal,
            "target_joint": label.joint,
            "valid_patches": label.valid_patches,
        }
        if (
            self.native_vision is not None
            and label.spatial_view == "naflex_native_capped"
        ):
            native: torch.Tensor = self.native_vision.get(label.example_id)  # (F,3,H,W)
            if native.shape[0] != frames or (
                native.shape[-2] // 16 * (native.shape[-1] // 16) != patches
            ):
                raise RuntimeError(
                    f"native frame and label geometry differ: {label.example_id}"
                )
            output["native_frames"] = native
            output["patch_mask"] = torch.ones((frames, patches), dtype=torch.bool)
        else:
            vision: FrozenFeatures = self.vision.get(label.example_id)
            if vision.hidden.shape[:2] != (frames, patches) or vision.mask.shape != (
                frames,
                patches,
            ):
                raise RuntimeError(
                    f"cached vision and label geometry differ: {label.example_id}"
                )
            output["vision"] = vision.hidden
            output["patch_mask"] = vision.mask
        return output


def _pad_tensor(
    source: torch.Tensor,
    shape: tuple[int, ...],
    *,
    value: float | bool = 0,
) -> torch.Tensor:
    """Copy one tensor into a leading-aligned padded canvas.

    Args:
        source (torch.Tensor): Unpadded tensor.
        shape (tuple[int, ...]): Output shape of equal rank.
        value (float | bool): Padding value.

    Returns:
        torch.Tensor: Padded tensor.
    """
    output: torch.Tensor = torch.full(shape, value, dtype=source.dtype)
    slices: tuple[slice, ...] = tuple(slice(0, size) for size in source.shape)
    output[slices] = source
    return output


def collate_relevance(
    samples: Sequence[dict[str, torch.Tensor]],
    *,
    assume_no_patch_padding: bool = False,
) -> dict[str, torch.Tensor]:
    """Batch one sample as views; pad independent axes for larger batches.

    Args:
        samples (Sequence[dict[str, torch.Tensor]]): Nonempty dataset samples.
        assume_no_patch_padding (bool): Reject patch padding on CPU before
            the model's unmasked Flash spatial self-attention path.

    Returns:
        dict[str, torch.Tensor]: Batch-first model and loss tensors.

    Raises:
        ValueError: No samples were supplied.
        RuntimeError: The no-padding contract is violated.
    """
    if not samples:
        raise ValueError("cannot collate an empty relevance batch")
    if len(samples) == 1:
        # The training microbatch is one: no padded canvas or stack copy needed.
        if assume_no_patch_padding and not bool(samples[0]["patch_mask"].all()):
            raise RuntimeError("unpadded spatial attention received padded patches")
        return {name: tensor.unsqueeze(0) for name, tensor in samples[0].items()}
    if any("native_frames" in sample for sample in samples):
        raise RuntimeError("native online vision requires microbatch one")
    frame_count: int = max(sample["vision"].shape[0] for sample in samples)
    patch_count: int = max(sample["vision"].shape[1] for sample in samples)
    text_count: int = max(sample["text"].shape[0] for sample in samples)
    text_width: int = samples[0]["text"].shape[-1]
    cube_count: int = max(sample["target_temporal"].shape[0] for sample in samples)
    if assume_no_patch_padding and any(
        sample["patch_mask"].shape != (frame_count, patch_count)
        or not bool(sample["patch_mask"].all())
        for sample in samples
    ):
        raise RuntimeError("unpadded spatial attention received padded patches")
    return {
        "vision": torch.stack(
            [
                _pad_tensor(sample["vision"], (frame_count, patch_count, 768))
                for sample in samples
            ]
        ),  # (B,F,P,768)
        "patch_mask": torch.stack(
            [
                _pad_tensor(sample["patch_mask"], (frame_count, patch_count))
                for sample in samples
            ]
        ),  # (B,F,P)
        "text": torch.stack(
            [
                _pad_tensor(sample["text"], (text_count, text_width))
                for sample in samples
            ]
        ),  # (B,T,H_text): 768 for v1, 1152 for v2.
        "text_mask": torch.stack(
            [_pad_tensor(sample["text_mask"], (text_count,)) for sample in samples]
        ),  # (B,T)
        "timestamps": torch.stack(
            [_pad_tensor(sample["timestamps"], (frame_count,)) for sample in samples]
        ),  # (B,F)
        "target_spatial": torch.stack(
            [
                _pad_tensor(sample["target_spatial"], (cube_count, patch_count))
                for sample in samples
            ]
        ),  # (B,C,P)
        "target_temporal": torch.stack(
            [
                _pad_tensor(sample["target_temporal"], (cube_count,))
                for sample in samples
            ]
        ),  # (B,C)
        "target_joint": torch.stack(
            [
                _pad_tensor(sample["target_joint"], (cube_count, patch_count))
                for sample in samples
            ]
        ),  # (B,C,P)
        "valid_patches": torch.stack(
            [
                _pad_tensor(sample["valid_patches"], (cube_count, patch_count))
                for sample in samples
            ]
        ),  # (B,C,P)
    }


class RelevanceTrainingModule(nn.Module):
    """Training pruner plus the exact three-head relevance objective.

    Attributes:
        model (OneTimeAddbackTrainingPruner | EveryLayerAddbackPruner):
            Three-head candidate or the single-head temporal deployment model.
        pos_weights (dict[HeadName, float]): Frozen per-head class weights.
    """

    def __init__(
        self,
        model: OneTimeAddbackTrainingPruner | EveryLayerAddbackPruner,
        *,
        pos_weights: Mapping[HeadName, float],
        activation_checkpointing: bool = True,
    ) -> None:
        """Bind the candidate and one view's class weights.

        Args:
            model (OneTimeAddbackTrainingPruner | EveryLayerAddbackPruner):
                Strictly loaded candidate; inference requires a joint-only wrapper.
            pos_weights (Mapping[HeadName, float]): Three weights, or joint alone
                for the concrete inference model.
            activation_checkpointing (bool): Recompute expensive blocks in backward.

        Returns:
            None.

        Raises:
            ValueError: The head inventory differs.
        """
        super().__init__()
        expected_heads: set[HeadName] = (
            {"joint"} if type(model) is EveryLayerAddbackPruner else set(HEAD_NAMES)
        )
        if set(pos_weights) != expected_heads:
            raise ValueError("training module weights differ from its score heads")
        self.model: OneTimeAddbackTrainingPruner | EveryLayerAddbackPruner = model
        if activation_checkpointing:
            enable_temporal_pruner_activation_checkpointing(model)
        self.pos_weights: dict[HeadName, float] = dict(pos_weights)
        self._metric_steps: int = 0
        self._metric_loss: float = 0.0
        self._metric_heads: dict[HeadName, float] = {head: 0.0 for head in HEAD_NAMES}

    def _candidate_forward(
        self,
        vision: torch.Tensor,
        text: torch.Tensor,
        patch_mask: torch.Tensor,
        timestamps: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the training candidate and unpack all supervised outputs.

        Args:
            vision (torch.Tensor): Cached vision states ``(B,F,P,768)``.
            text (torch.Tensor): Cached prefix states ``(B,T,H_text)``; H_text
                is 768 for v1 and 1152 for SO400M.
            patch_mask (torch.Tensor): Real patches ``(B,F,P)``.
            timestamps (torch.Tensor): Frame seconds ``(B,F)``.
            text_mask (torch.Tensor): Real text tokens ``(B,T)``.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                Spatial, temporal, and joint logits plus cube masks.
        """
        # This method belongs to the documented three-head forward only; the
        # single-head verified wrapper calls its model's inference path instead.
        output: TrainingPrunerOutput = cast(
            TrainingPrunerOutput,
            self.model(
                TemporalPrunerBatch(
                    vision_inputs=vision,
                    text_inputs=text,
                    patch_mask=patch_mask,
                    frame_timestamps=timestamps,
                    text_attention_mask=text_mask,
                )
            ),
        )
        return (
            output.spatial_logits,
            output.temporal_logits,
            output.joint_logits,
            output.valid_cube_mask,
            output.patch_mask,
        )

    def _record_metrics(
        self,
        total: torch.Tensor,
        heads: Mapping[HeadName, torch.Tensor],
    ) -> None:
        """Accumulate detached microbatch diagnostics until Trainer logs.

        Args:
            total (torch.Tensor): Equal-weight total loss.
            heads (Mapping[HeadName, torch.Tensor]): Per-head losses.

        Returns:
            None.
        """
        self._metric_steps += 1
        self._metric_loss += float(total.detach().cpu())
        for head in HEAD_NAMES:
            self._metric_heads[head] += float(heads[head].detach().cpu())

    def step_metrics(self, *, reset: bool = False) -> dict[str, float]:
        """Return mean pending head diagnostics.

        Args:
            reset (bool): Clear the current logging window after reading it.

        Returns:
            dict[str, float]: Total and three per-head losses, or an empty mapping.
        """
        if self._metric_steps == 0:
            return {}
        denominator: float = float(self._metric_steps)
        result: dict[str, float] = {
            "loss_three_head": self._metric_loss / denominator,
            **{
                f"loss_{head}": self._metric_heads[head] / denominator
                for head in HEAD_NAMES
            },
        }
        if reset:
            self._metric_steps = 0
            self._metric_loss = 0.0
            self._metric_heads = {head: 0.0 for head in HEAD_NAMES}
        return result

    def forward(self, **inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute one sample-normalized, equal-weight three-head loss.

        Args:
            **inputs (torch.Tensor): Output of :func:`collate_relevance`.

        Returns:
            dict[str, torch.Tensor]: Hugging Face Trainer loss output.

        Requirements:
            Cache and label provenance establish compatible tensor geometry.
            Trainer owns distributed sampling, accumulation, DDP averaging,
            autocast, and gradient clipping.
        """
        spatial, temporal, joint, cube_mask, cube_patch_mask = self._candidate_forward(
            inputs["vision"],
            inputs["text"],
            inputs["patch_mask"],
            inputs["timestamps"],
            inputs["text_mask"],
        )
        patch_valid: torch.Tensor = inputs["valid_patches"] & cube_patch_mask  # (B,C,P)
        logits: dict[HeadName, torch.Tensor] = {
            "spatial": spatial,
            "temporal": temporal,
            "joint": joint,
        }
        targets: dict[HeadName, torch.Tensor] = {
            "spatial": inputs["target_spatial"],
            "temporal": inputs["target_temporal"],
            "joint": inputs["target_joint"],
        }
        masks: dict[HeadName, torch.Tensor] = {
            "spatial": patch_valid,
            "temporal": cube_mask,
            "joint": patch_valid,
        }
        total: torch.Tensor
        heads: dict[HeadName, torch.Tensor]
        total, heads = three_head_loss(logits, targets, masks, self.pos_weights)
        self._record_metrics(total, heads)
        return {"loss": total}


class RelevanceTrainer(Trainer):
    """Complete native prefixes and log head losses through Hugging Face Trainer.

    Attributes:
        online_vision_prefix (NaFlexVisionEncoder | None): Frozen native encoder
            outside the trainable model, optimizer, and checkpoint state.
    """

    def __init__(
        self,
        *args: Any,
        online_vision_prefix: NaFlexVisionEncoder | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize Trainer without its optional loss-kwargs scaling path.

        The model accepts arbitrary tensor names for the custom collator, but it
        does not consume Hugging Face's ``num_items_in_batch`` loss denominator.

        Args:
            *args (Any): Positional Hugging Face Trainer arguments.
            online_vision_prefix (NaFlexVisionEncoder | None): Frozen native-only
                block-six encoder. Kept outside the trainable model/checkpoints.
            **kwargs (Any): Keyword Hugging Face Trainer arguments.

        Returns:
            None.
        """
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False
        self.online_vision_prefix: NaFlexVisionEncoder | None = online_vision_prefix

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Complete only native vision prefixes before HF's usual model loss.

        Args:
            model (nn.Module): HF/DDP-wrapped training module.
            inputs (dict[str, torch.Tensor]): Device inputs from the collator.
            return_outputs (bool): Whether HF requests the model output too.
            num_items_in_batch (torch.Tensor | None): Unused HF loss denominator.

        Returns:
            torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]: HF loss
                and optional unchanged model output.

        Raises:
            RuntimeError: Native frames were supplied without a frozen prefix.
        """
        if "native_frames" in inputs:
            if self.online_vision_prefix is None:
                raise RuntimeError("native frames require the frozen vision prefix")
            inputs["vision"] = encode_native_vision(
                self.online_vision_prefix, inputs.pop("native_frames")
            )
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)

    def _save_checkpoint(self, model: nn.Module, trial: Any) -> None:
        """Time HF's existing full optimizer, model, scheduler, and RNG save.

        Args:
            model (nn.Module): Model supplied by Hugging Face Trainer.
            trial (Any): HF's heterogeneous optional hyperparameter-search trial.

        Returns:
            None.
        """
        started: float = time.monotonic()
        super()._save_checkpoint(model, trial)
        if self.is_world_process_zero():
            logging.getLogger("m634.train").info(
                "checkpoint write complete step=%d seconds=%.3f",
                self.state.global_step,
                time.monotonic() - started,
            )

    def publish_initial_checkpoint(
        self, callback: AuthenticatedCheckpointCallback
    ) -> Path:
        """Publish the whole initial model for epoch-zero validation.

        This is a validation-only checkpoint, not an optimizer resume point.
        Public HF model/state save APIs retain every trainable head and the
        shared text tail without introducing a second training loop.

        Args:
            callback (AuthenticatedCheckpointCallback): Current run identity
                and epoch-ready publisher.

        Returns:
            Path: Authenticated ``checkpoint-0`` directory.

        Raises:
            RuntimeError: Training already started or an existing initial
                checkpoint belongs to another run.
        """
        if self.state.global_step != 0:
            raise RuntimeError("initial checkpoint must precede optimizer steps")
        checkpoint: Path = callback.output_dir / "checkpoint-0"
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        if checkpoint.exists():
            identity: dict[str, object] | None = authenticated_checkpoint_identity(
                checkpoint, run_plan_sha256=callback.run_plan_sha256
            )
            if identity is None or identity.get("initial_state") is not True:
                raise RuntimeError("initial checkpoint identity differs")
            if self.is_world_process_zero():
                callback._publish_ready(checkpoint, epoch=0, step=0)
            return checkpoint

        restart: str = os.environ.get("SLURM_RESTART_COUNT", "0")
        stage: Path = callback.output_dir / f".checkpoint-0.r{restart}.incomplete"
        # save_model is HF's supported full-module serialization boundary:
        # https://huggingface.co/docs/transformers/main_classes/trainer#transformers.Trainer.save_model
        self.save_model(str(stage))
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        if self.is_world_process_zero():
            self.state.epoch = 0.0
            self.state.save_to_json(str(stage / "trainer_state.json"))
            _write_exact(
                stage / "m634_checkpoint.json",
                {
                    "schema_version": "m634-hf-checkpoint-v2",
                    "run_plan_sha256": callback.run_plan_sha256,
                    "step": 0,
                    "epoch": 0,
                    "world_size": int(self.args.world_size),
                    "initial_state": True,
                },
                label="initial checkpoint identity",
            )
            os.replace(stage, checkpoint)
            callback._publish_ready(checkpoint, epoch=0, step=0)
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        return checkpoint

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """Inject pending head losses and delegate persistence/reporting to HF.

        Args:
            logs (dict[str, float]): Hugging Face metrics for this logging event.
            start_time (float | None): Optional training start timestamp.

        Returns:
            None.
        """
        output: dict[str, float] = dict(logs)
        if "loss" in logs and isinstance(
            self.model, (RelevanceTrainingModule, SpatialOnlyTrainingModule)
        ):
            output.update(self.model.step_metrics(reset=True))
        super().log(output, start_time)


class ProgressCallback(TrainerCallback):
    """Publish rank-zero SLURM progress at optimizer-step boundaries."""

    @staticmethod
    def _report(state: TrainerState) -> None:
        """Publish one current step/total pair.

        Args:
            state (TrainerState): Current Trainer state.

        Returns:
            None.
        """
        total: int = max(1, state.max_steps)
        report(
            100.0 * state.global_step / total,
            progress_total=(state.global_step, total),
        )

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Publish fresh or restored progress.

        Args:
            args (TrainingArguments): Trainer arguments.
            state (TrainerState): Trainer state.
            control (TrainerControl): Trainer control.
            **kwargs (object): Unused callback values.

        Returns:
            None.
        """
        del args, control, kwargs
        self._report(state)

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Publish optimizer-step progress.

        Args:
            args (TrainingArguments): Trainer arguments.
            state (TrainerState): Trainer state.
            control (TrainerControl): Trainer control.
            **kwargs (object): Unused callback values.

        Returns:
            None.
        """
        del args, control, kwargs
        self._report(state)

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Publish actual progress; a short allocation may stop mid-run.

        Args:
            args (TrainingArguments): Trainer arguments.
            state (TrainerState): Trainer state.
            control (TrainerControl): Trainer control.
            **kwargs (object): Unused callback values.

        Returns:
            None.
        """
        del args, control, kwargs
        self._report(state)


class WallclockCheckpointCallback(TrainerCallback):
    """Save periodically and stop one allocation without shortening the run.

    HF keeps the full-run scheduler, optimizer, RNG, and data-skip state. Only
    rank zero checks its clock; one scalar broadcast keeps DDP ranks in lockstep.

    Attributes:
        segment_seconds (int): Allocation's training budget; zero disables it.
        started (float): Monotonic start of the current allocation's training.
        last_saved (float): Monotonic completion time of its last checkpoint.
        decision (torch.Tensor): Reused scalar save/stop decision ``()``.
    """

    def __init__(self, *, segment_seconds: int = 0) -> None:
        """Bind the optional allocation training budget.

        Args:
            segment_seconds (int): Nonnegative budget; zero means no timed stop.

        Returns:
            None.

        Raises:
            ValueError: The budget is negative.
        """
        if segment_seconds < 0:
            raise ValueError("segment_seconds must be nonnegative")
        self.segment_seconds: int = segment_seconds
        self.started: float = 0.0
        self.last_saved: float = 0.0
        self.decision: torch.Tensor = torch.zeros((), dtype=torch.int32)  # ()

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Start the allocation clock after setup and HF resume preparation.

        Args:
            args (TrainingArguments): Current process device.
            state (TrainerState): Restored full-run state.
            control (TrainerControl): Mutable Trainer control.
            **kwargs (object): Unused callback values.

        Returns:
            None.
        """
        del state, control, kwargs
        self.started = self.last_saved = time.monotonic()
        self.decision = torch.zeros((), dtype=torch.int32, device=args.device)  # ()

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Request an ordinary HF save and, if due, end this allocation.

        Args:
            args (TrainingArguments): Trainer arguments.
            state (TrainerState): State after one complete optimizer update.
            control (TrainerControl): Mutable Trainer save/stop controls.
            **kwargs (object): Unused callback values.

        Returns:
            None.
        """
        del args, kwargs
        if state.is_world_process_zero:
            now: float = time.monotonic()
            stop: bool = (
                self.segment_seconds > 0 and now - self.started >= self.segment_seconds
            )
            save: bool = (
                stop
                or now - self.last_saved >= CHECKPOINT_SECONDS
                or state.global_step >= state.max_steps
            )
            self.decision.fill_(2 if stop else int(save))
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(self.decision, src=0)
        decision: int = int(self.decision.item())
        control.should_save |= decision > 0
        control.should_training_stop |= decision == 2

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Start the next interval after the checkpoint has been published.

        Args:
            args (TrainingArguments): Trainer arguments.
            state (TrainerState): Trainer state.
            control (TrainerControl): Mutable Trainer controls.
            **kwargs (object): Unused callback values.

        Returns:
            None.
        """
        del args, state, control, kwargs
        self.last_saved = time.monotonic()


def _write_exact(path: Path, payload: Mapping[str, object], *, label: str) -> None:
    """Atomically write canonical JSON while rejecting conflicting reuse.

    Args:
        path (Path): Destination artifact.
        payload (Mapping[str, object]): JSON-compatible content.
        label (str): Diagnostic name.

    Returns:
        None.

    Raises:
        RuntimeError: Existing bytes differ.
    """
    text: str = canonical_json(dict(payload)) + "\n"
    if path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file() or path.read_text() != text:
            raise RuntimeError(f"existing {label} conflicts: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, text)


class AuthenticatedCheckpointCallback(TrainerCallback):
    """Add a run identity and epoch-ready markers to standard HF checkpoints.

    Attributes:
        output_dir (Path): Trainer output root.
        run_plan_sha256 (str): Exact run identity.
        validation_ready (bool): Whether epoch markers may be published.
        last_saved_step (int): Step saved during this allocation, initially -1.
    """

    def __init__(
        self,
        output_dir: Path,
        *,
        run_plan_sha256: str,
        validation_ready: bool,
    ) -> None:
        """Bind the output root and current run identity.

        Args:
            output_dir (Path): Trainer output root.
            run_plan_sha256 (str): Exact run-plan digest.
            validation_ready (bool): Whether completed epochs are consumable.

        Returns:
            None.
        """
        self.output_dir: Path = output_dir
        self.run_plan_sha256: str = run_plan_sha256
        self.validation_ready: bool = validation_ready
        self.last_saved_step: int = -1

    @staticmethod
    def _completed_epoch(state: TrainerState) -> int | None:
        """Return an integer completed epoch when the save is on its boundary.

        Args:
            state (TrainerState): Current Trainer state.

        Returns:
            int | None: Completed epoch (zero is initialization), or ``None``.
        """
        if state.epoch is None or not math.isclose(state.epoch, round(state.epoch)):
            return None
        return int(round(state.epoch))

    def _publish_ready(
        self,
        checkpoint: Path,
        *,
        epoch: int,
        step: int,
    ) -> None:
        """Publish one marker bound to a completed standard checkpoint.

        Args:
            checkpoint (Path): Authenticated checkpoint directory.
            epoch (int): Completed epoch; zero denotes initialization.
            step (int): Optimizer step.

        Returns:
            None.
        """
        _write_exact(
            self.output_dir / "ready" / f"epoch_{epoch:03d}.json",
            {
                "schema_version": "m634-epoch-ready-v1",
                "checkpoint": str(checkpoint.resolve()),
                "epoch": epoch,
                "step": step,
                "run_plan_sha256": self.run_plan_sha256,
            },
            label="epoch-ready marker",
        )

    def on_epoch_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Save actual epoch boundaries, not HF's partial-epoch stop callback.

        Args:
            args (TrainingArguments): Trainer arguments.
            state (TrainerState): Trainer state.
            control (TrainerControl): Mutable Trainer control.
            **kwargs (object): Unused callback values.

        Returns:
            None.
        """
        del args, kwargs
        if (
            self._completed_epoch(state) is not None
            and self.last_saved_step != state.global_step
        ):
            control.should_save = True

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Mark a standard HF checkpoint complete after every rank saved RNG.

        Args:
            args (TrainingArguments): Trainer arguments.
            state (TrainerState): Trainer state.
            control (TrainerControl): Trainer control.
            **kwargs (object): Unused callback values.

        Returns:
            None.

        Raises:
            RuntimeError: The standard checkpoint is missing or conflicts.
        """
        del control, kwargs
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        self.last_saved_step = state.global_step
        if not state.is_world_process_zero:
            return
        checkpoint: Path = self.output_dir / f"checkpoint-{state.global_step}"
        if not checkpoint.is_dir():
            raise RuntimeError("Hugging Face checkpoint directory is missing")
        epoch: int | None = self._completed_epoch(state)
        _write_exact(
            checkpoint / "m634_checkpoint.json",
            {
                "schema_version": "m634-hf-checkpoint-v2",
                "run_plan_sha256": self.run_plan_sha256,
                "step": state.global_step,
                "epoch": epoch,
                "world_size": int(args.world_size),
            },
            label="checkpoint identity",
        )
        if self.validation_ready and epoch is not None:
            self._publish_ready(checkpoint, epoch=epoch, step=state.global_step)

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Repair only missing epoch markers after a safe resume.

        Args:
            args (TrainingArguments): Trainer arguments.
            state (TrainerState): Restored Trainer state.
            control (TrainerControl): Trainer control.
            **kwargs (object): Unused callback values.

        Returns:
            None.
        """
        del args, control, kwargs
        if not self.validation_ready or not state.is_world_process_zero:
            return
        for checkpoint in sorted(self.output_dir.glob("checkpoint-*")):
            identity: dict[str, object] | None = authenticated_checkpoint_identity(
                checkpoint,
                run_plan_sha256=self.run_plan_sha256,
            )
            if identity is not None and isinstance(identity.get("epoch"), int):
                self._publish_ready(
                    checkpoint,
                    epoch=cast(int, identity["epoch"]),
                    step=cast(int, identity["step"]),
                )


class CalibrationTraceCallback(TrainerCallback):
    """Record the small set of diagnostics used to choose a stable LR."""

    def __init__(
        self,
        path: Path,
        *,
        architecture: str,
        multiplier: float,
        context: Mapping[str, object],
        rank: int,
        world_size: int,
    ) -> None:
        """Bind one disposable calibration trace.

        Args:
            path (Path): Trace destination.
            architecture (str): Add-back cadence.
            multiplier (float): Linked LR multiplier.
            context (Mapping[str, object]): Input and topology provenance.
            rank (int): Global process rank.
            world_size (int): Global process count.

        Returns:
            None.
        """
        self.path: Path = path
        self.architecture: str = architecture
        self.multiplier: float = multiplier
        self.context: dict[str, object] = dict(context)
        self.rank: int = rank
        self.world_size: int = world_size
        self.records: list[dict[str, object]] = []
        self.gradient_norms: dict[str, float] = {}
        self.step_start: float = time.monotonic()

    def on_step_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Start one optimizer-step timer.

        Args:
            args (TrainingArguments): Trainer arguments.
            state (TrainerState): Trainer state.
            control (TrainerControl): Trainer control.
            **kwargs (object): Unused callback values.

        Returns:
            None.
        """
        del args, state, control, kwargs
        self.step_start = time.monotonic()

    def on_pre_optimizer_step(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Measure post-clipping gradient reachability by optimizer group.

        Args:
            args (TrainingArguments): Trainer arguments.
            state (TrainerState): Trainer state.
            control (TrainerControl): Trainer control.
            **kwargs (object): Callback values containing the optimizer.

        Returns:
            None.
        """
        del args, state, control
        optimizer: torch.optim.Optimizer = cast(
            torch.optim.Optimizer, kwargs["optimizer"]
        )
        norms: dict[str, float] = {}
        for group in optimizer.param_groups:
            role: str = str(group.get("lr_role", "unknown"))
            decay: str = "decay" if float(group["weight_decay"]) else "no_decay"
            name: str = f"{role}_{decay}"
            squared: float = 0.0
            for parameter in cast(list[nn.Parameter], group["params"]):
                if parameter.grad is not None:
                    squared += float(parameter.grad.detach().float().square().sum())
            norms[name] = math.sqrt(squared)
        self.gradient_norms = norms

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Append one compact finite/loss/gradient trace.

        Args:
            args (TrainingArguments): Trainer arguments.
            state (TrainerState): Trainer state.
            control (TrainerControl): Trainer control.
            **kwargs (object): Callback values containing the model.

        Returns:
            None.
        """
        del args, control
        model: RelevanceTrainingModule = cast(RelevanceTrainingModule, kwargs["model"])
        metrics: dict[str, float] = model.step_metrics()
        numerical: tuple[float, ...] = (
            *metrics.values(),
            *self.gradient_norms.values(),
        )
        self.records.append(
            {
                "step": state.global_step,
                "loss": metrics.get("loss_three_head", float("nan")),
                "head_losses": {
                    head: metrics.get(f"loss_{head}", float("nan"))
                    for head in HEAD_NAMES
                },
                "gradient_norms": self.gradient_norms,
                "finite": all(math.isfinite(value) for value in numerical),
                "peak_memory_bytes": (
                    torch.cuda.max_memory_allocated()
                    if torch.cuda.is_available()
                    else 0
                ),
                "step_seconds": max(time.monotonic() - self.step_start, 1e-12),
            }
        )
        _write_exact_or_replace(
            self.path,
            {
                "schema_version": "m634-calibration-trace-v2",
                "architecture": self.architecture,
                "multiplier": self.multiplier,
                "context": self.context,
                "rank": self.rank,
                "world_size": self.world_size,
                "traces": self.records,
            },
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()


def _write_exact_or_replace(path: Path, payload: Mapping[str, object]) -> None:
    """Atomically replace one mutable-in-run trace artifact.

    Args:
        path (Path): Trace destination.
        payload (Mapping[str, object]): Complete trace to date.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, canonical_json(dict(payload)) + "\n")


def require_checkpoint_model_state(
    checkpoint_dir: Path,
    module: nn.Module,
) -> None:
    """Require checkpoint safetensors to match the live module exactly.

    Hugging Face Trainer resumes ordinary PyTorch modules with a non-strict
    ``load_state_dict`` call. Authenticate the complete key and shape inventory
    before handing a selected checkpoint to Trainer so newly trainable state,
    especially the shared SigLIP2 text tail, cannot be silently skipped.

    Args:
        checkpoint_dir (Path): Selected ``checkpoint-<step>`` directory.
        module (nn.Module): Live relevance module that Trainer will resume.

    Returns:
        None.

    Raises:
        RuntimeError: The safetensors file is missing, unsafe, malformed, or its
            key/shape inventory differs from ``module.state_dict()``.
    """
    model_path: Path = checkpoint_dir / "model.safetensors"
    if model_path.is_symlink() or not model_path.is_file():
        raise RuntimeError("selected checkpoint lacks safe model.safetensors")

    expected_state: Mapping[str, torch.Tensor] = module.state_dict()
    expected_shapes: dict[str, tuple[int, ...]] = {
        name: tuple(tensor.shape) for name, tensor in expected_state.items()
    }
    try:
        with safe_open(model_path, framework="pt", device="cpu") as reader:
            observed_keys: set[str] = set(reader.keys())
            expected_keys: set[str] = set(expected_shapes)
            if observed_keys != expected_keys:
                missing: list[str] = sorted(expected_keys - observed_keys)
                extra: list[str] = sorted(observed_keys - expected_keys)
                raise RuntimeError(
                    "checkpoint model state key inventory differs: "
                    f"missing={missing[:3]} extra={extra[:3]}"
                )
            for name in sorted(expected_keys):
                observed_shape: tuple[int, ...] = tuple(
                    reader.get_slice(name).get_shape()
                )
                expected_shape: tuple[int, ...] = expected_shapes[name]
                if observed_shape != expected_shape:
                    raise RuntimeError(
                        "checkpoint model tensor shape differs: "
                        f"{name} expected={expected_shape} observed={observed_shape}"
                    )
    except (OSError, SafetensorError) as error:
        raise RuntimeError(
            "selected checkpoint model.safetensors is malformed"
        ) from error


def authenticated_checkpoint_identity(
    checkpoint_dir: Path,
    *,
    run_plan_sha256: str | None = None,
) -> dict[str, object] | None:
    """Authenticate a standard HF checkpoint after its completion marker.

    The marker is written only after Trainer's save callback runs on every rank.
    Unmarked directories are therefore treated as interrupted saves.

    Args:
        checkpoint_dir (Path): Candidate ``checkpoint-<step>`` directory.
        run_plan_sha256 (str | None): Optional exact run identity.

    Returns:
        dict[str, object] | None: Marker payload, or ``None`` when incomplete or
            malformed.
    """
    match: re.Match[str] | None = re.fullmatch(
        r"checkpoint-([0-9]+)", checkpoint_dir.name
    )
    identity_path: Path = checkpoint_dir / "m634_checkpoint.json"
    state_path: Path = checkpoint_dir / "trainer_state.json"
    if (
        match is None
        or checkpoint_dir.is_symlink()
        or not checkpoint_dir.is_dir()
        or identity_path.is_symlink()
        or state_path.is_symlink()
        or not identity_path.is_file()
        or not state_path.is_file()
    ):
        return None
    try:
        identity_value: object = json.loads(identity_path.read_text(encoding="utf-8"))
        state_value: object = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(identity_value, dict) or not isinstance(state_value, dict):
        return None
    step: int = int(match.group(1))
    world_size: object = identity_value.get("world_size")
    epoch: object = identity_value.get("epoch")
    if (
        identity_value.get("schema_version") != "m634-hf-checkpoint-v2"
        or identity_value.get("step") != step
        or state_value.get("global_step") != step
        or not isinstance(world_size, int)
        or isinstance(world_size, bool)
        or world_size <= 0
        or (
            epoch is not None
            and (not isinstance(epoch, int) or isinstance(epoch, bool))
        )
        or (
            run_plan_sha256 is not None
            and identity_value.get("run_plan_sha256") != run_plan_sha256
        )
    ):
        return None
    if step == 0:
        model_path: Path = checkpoint_dir / "model.safetensors"
        return (
            cast(dict[str, object], identity_value)
            if epoch == 0
            and identity_value.get("initial_state") is True
            and model_path.is_file()
            and not model_path.is_symlink()
            else None
        )
    required: tuple[str, ...] = (
        "optimizer.pt",
        "scheduler.pt",
        "trainer_state.json",
    )
    if any(
        (checkpoint_dir / name).is_symlink() or not (checkpoint_dir / name).is_file()
        for name in required
    ):
        return None
    model_paths: tuple[Path, ...] = (
        checkpoint_dir / "model.safetensors",
        checkpoint_dir / "pytorch_model.bin",
    )
    if not any(path.is_file() and not path.is_symlink() for path in model_paths):
        return None
    expected_rng: tuple[str, ...] = (
        ("rng_state.pth",)
        if world_size == 1
        else tuple(f"rng_state_{rank}.pth" for rank in range(world_size))
    )
    if any(
        (checkpoint_dir / name).is_symlink() or not (checkpoint_dir / name).is_file()
        for name in expected_rng
    ):
        return None
    return cast(dict[str, object], identity_value)


def require_modern_checkpoint_layout(root: Path) -> None:
    """Reject the incompatible checkpoint layout used by earlier M6.3.4 runs.

    Args:
        root (Path): Trainer output root, which may not exist for a fresh run.

    Returns:
        None.

    Raises:
        RuntimeError: Legacy epoch/rolling directories or a v1 marker exist.
    """
    if not root.exists():
        return
    for child in root.iterdir():
        if not (child.is_dir() or child.is_symlink()):
            continue
        marker: Path = child / "m634_checkpoint.json"
        legacy_name: bool = child.name.startswith(("epoch_", "rolling_step_"))
        legacy_marker: bool = False
        if marker.is_file() and not marker.is_symlink():
            try:
                value: object = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                value = None
            legacy_marker = (
                isinstance(value, dict)
                and value.get("schema_version") == "m634-hf-checkpoint-v1"
            )
        if legacy_name or legacy_marker:
            raise RuntimeError(
                f"legacy M6.3.4 checkpoint layout is incompatible: {child}"
            )


def select_resume_checkpoint(
    root: Path,
    *,
    run_plan_sha256: str,
) -> Path | None:
    """Select the latest completed checkpoint for exactly one run plan.

    Args:
        root (Path): Trainer output root.
        run_plan_sha256 (str): Exact current run identity.

    Returns:
        Path | None: Highest valid checkpoint step, if any.

    Raises:
        RuntimeError: A marked checkpoint is foreign or malformed.
    """
    if not root.exists():
        return None
    require_modern_checkpoint_layout(root)
    candidates: list[tuple[int, Path]] = []
    for checkpoint in root.glob("checkpoint-*"):
        marker: Path = checkpoint / "m634_checkpoint.json"
        if not marker.exists() and not marker.is_symlink():
            continue
        identity: dict[str, object] | None = authenticated_checkpoint_identity(
            checkpoint,
            run_plan_sha256=run_plan_sha256,
        )
        if identity is None:
            raise RuntimeError(
                f"marked checkpoint is foreign or incomplete: {checkpoint}"
            )
        # checkpoint-0 is the frozen initial model, not an optimizer/RNG save.
        if identity["step"] != 0:
            candidates.append((cast(int, identity["step"]), checkpoint))
    return max(candidates)[1] if candidates else None
