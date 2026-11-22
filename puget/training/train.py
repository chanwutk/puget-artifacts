"""Run one of the paper's objectives over prepared, prebatched tensor records."""

from __future__ import annotations

import argparse
import math
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments, set_seed

from ._preference import SpatialTemporalPruner
from puget.model.common._types import TextFeatures, VisionFeatures
from puget.model.spatial._model import build_head
from puget.model.temporal._only import TemporalOnlyPruner
from puget.runtime import flash_attention
from puget.model._branches import build_source

from .cache import CachedSpatialAdapter
from .optimizer import build_parameter_groups, OptimizerPeaks
from .steps import (
    CachedTemporalTrainingModule,
    HeadStage,
    SpatialTrainingModule,
    TemporalTrainingModule,
    TowerCachedTemporalTrainingModule,
    TrainingModule,
    _no_decay_parameter_ids,
)


class PreparedBatches(Dataset):
    """Read tensor-only batches; frame and patch dimensions can differ by file."""

    def __init__(self, directory: Path):
        if (directory / ".incomplete").exists():
            raise ValueError(f"Prepared batch generation did not complete in {directory}")
        self.paths = sorted(directory.glob("*.pt"))
        if not self.paths:
            raise ValueError(f"No prepared .pt batches in {directory}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return torch.load(self.paths[index], weights_only=True, map_location="cpu")


def _single_batch(items, *, stage, temporal_input):
    if len(items) != 1:
        raise ValueError("Expected one prepared batch per Trainer item")
    batch = items[0]
    masks = {2: ("valid_frame_mask", "text_mask"), 3: ("patch_mask",)}.get(stage, ())
    if stage == 2 and temporal_input != "summaries":
        masks += ("patch_mask",)
    if stage == 2 and temporal_input == "raw":
        masks = tuple(name for name in masks if name != "text_mask")
        if "spatial_shapes" not in batch:
            raise ValueError("Raw stage 2 requires NaFlex spatial_shapes")
    if stage == 3:
        text, text_mask = batch["text"], batch["text_mask"]
        if (text.ndim != 3 or text.shape[0] != 1 or text_mask.shape != text.shape[:2]
                or not 64 <= text.shape[1] <= 1024 or text.shape[1] % 64):
            raise ValueError("Stage 3 requires the original 64-token text-prefix chunks")
    for name in masks:
        mask = batch[name]
        if mask.device.type != "cpu" or mask.dtype != torch.bool or not bool(mask.all()):
            raise ValueError(f"Stage {stage} requires an all-valid CPU {name}")
    if stage in (2, 3) and (batch["timestamps"].ndim != 2
                            or batch["timestamps"].shape[0] != 1
                            or batch["timestamps"].shape[1] < 2
                            or batch["timestamps"].shape[1] % 2):
        raise ValueError(f"Stage {stage} requires one video with complete frame pairs")
    return batch


class _SpatialBatchModule(SpatialTrainingModule):
    def forward(self, vision, patch_mask, spatial_shapes, text, text_mask, target_spatial):
        return super().forward(VisionFeatures(vision, patch_mask, spatial_shapes),
                               TextFeatures(text, text_mask), target_spatial)


def build_training(stage, *, spatial_weight=None, temporal_weight=None, initial=None,
                   temporal_input="summaries"):
    for weight in (spatial_weight, temporal_weight):
        if weight is not None and (not math.isfinite(weight) or weight <= 0):
            raise ValueError("Positive-class weights must be finite and positive")
    if stage == 1:
        if spatial_weight is None:
            raise ValueError("Stage 1 requires the spatial positive weight")
        head = HeadStage(build_head())
        module = _SpatialBatchModule(head, pos_weight=spatial_weight)
        excluded = _no_decay_parameter_ids(head)
        decay, no_decay = [], []
        for param in head.parameters():
            (no_decay if id(param) in excluded else decay).append(param)
        return module, [{"params": decay, "weight_decay": .01},
                        {"params": no_decay, "weight_decay": 0.}], 7.5e-5, 20, .05, "cosine"
    from .initial import spatial_start, temporal_start

    if stage == 2:
        if temporal_weight is None:
            raise ValueError("Stage 2 requires the temporal positive weight")
        source = build_source(spatial_start(initial))
        module_type = {
            "raw": TemporalTrainingModule,
            "towers": TowerCachedTemporalTrainingModule,
            "summaries": CachedTemporalTrainingModule,
        }[temporal_input]
        if temporal_input != "raw":
            source.adapter = CachedSpatialAdapter(source.adapter, vision_prefix_depth=6)
            source.adapter.requires_grad_(False)
        module = module_type(TemporalOnlyPruner(source), pos_weight=temporal_weight)
        groups = build_parameter_groups(source, OptimizerPeaks(1e-5, 1e-5))
        return module, groups, 1e-5, 5, .10, "linear"
    if stage != 3 or spatial_weight is None or temporal_weight is None:
        raise ValueError("Stage 3 requires both spatial and temporal positive weights")
    source = temporal_start(initial)
    source.adapter = CachedSpatialAdapter(source.adapter, vision_prefix_depth=6)
    source.adapter.assume_no_patch_padding = True
    module = TrainingModule(SpatialTemporalPruner(source),
                            pos_weights={"spatial": spatial_weight, "temporal": temporal_weight})
    groups = build_parameter_groups(source, OptimizerPeaks(5e-7, 1e-6))
    return module, groups, 5e-7, 5, .10, "linear"


class _PreparedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        return (outputs["loss"], outputs) if return_outputs else outputs["loss"]

    def log(self, logs, start_time=None):
        if "loss" in logs and isinstance(self.model, TrainingModule):
            logs = {**logs, **self.model.step_metrics()}
        super().log(logs, start_time)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=int, choices=(1, 2, 3))
    parser.add_argument("--batches", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--initial", type=Path, help="Checkpoint from the previous stage or a local model export")
    parser.add_argument("--temporal-input", choices=("raw", "towers", "summaries"),
                        help="Stage 2: raw patches/token IDs, complete tower features, or frozen summaries")
    parser.add_argument("--spatial-pos-weight", type=float)
    parser.add_argument("--temporal-pos-weight", type=float)
    parser.add_argument("--gradient-accumulation", type=int, required=True)
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()
    if args.temporal_input is not None and args.stage != 2:
        parser.error("--temporal-input is specific to stage 2")
    temporal_input = args.temporal_input or "summaries"
    if args.gradient_accumulation < 1:
        parser.error("--gradient-accumulation must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("--output must be new or empty")
    batches = PreparedBatches(args.batches)
    set_seed(0)
    module, groups, lr, epochs, warmup, schedule = build_training(
        args.stage, spatial_weight=args.spatial_pos_weight, temporal_weight=args.temporal_pos_weight,
        initial=args.initial, temporal_input=temporal_input)
    use_cuda = torch.cuda.is_available()
    settings = TrainingArguments(
        output_dir=str(args.output), per_device_train_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation, num_train_epochs=epochs,
        max_steps=args.max_steps, learning_rate=lr, warmup_ratio=warmup, lr_scheduler_type=schedule,
        use_cpu=not use_cuda, bf16=use_cuda or args.stage != 1, tf32=True if use_cuda else None,
        max_grad_norm=1.0, save_strategy="epoch", report_to="none", remove_unused_columns=False,
        ddp_find_unused_parameters=False,
    )
    optimizer = torch.optim.AdamW(groups, lr=lr, fused=use_cuda)
    trainer = _PreparedTrainer(model=module, args=settings, train_dataset=batches,
                               data_collator=partial(_single_batch, stage=args.stage, temporal_input=temporal_input),
                               optimizers=(optimizer, None))
    # These objectives normalize by sample, and do not consume HF item counts.
    trainer.model_accepts_loss_kwargs = False
    with flash_attention():
        trainer.train()


if __name__ == "__main__":
    main()
