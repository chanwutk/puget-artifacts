"""Evaluate saved Puget checkpoints on a held-out prepared split."""

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from puget.checkpoints import checkpoint_sha256
from puget.model.common._types import TextFeatures, VisionFeatures
from puget.runtime import flash_attention

from .train import PreparedBatches, _single_batch, build_training


def patch_ap(scores, labels):
    labels = labels.to(torch.bool)
    positives = labels.sum().item()
    if not positives:
        return None
    order = scores.argsort(descending=True)
    scores, labels = scores[order], labels[order]
    group_ends = torch.cat((scores[:-1] != scores[1:], scores.new_ones(1, dtype=torch.bool)))
    ends = group_ends.nonzero().flatten()
    tp = labels.cumsum(0)[ends].double()
    return ((tp.diff(prepend=tp.new_zeros(1)) / positives) * (tp / (ends + 1))).sum().item()


def metrics(module, batches, stage, temporal_input, device):
    losses, average_precisions = [], []
    for record in batches:
        record = _single_batch([record], stage=stage, temporal_input=temporal_input)
        inputs = {name: tensor.to(device) for name, tensor in record.items()}
        losses.append(module(**inputs)["loss"].item())
        if stage == 1:
            scores = module.model(
                VisionFeatures(inputs["vision"], inputs["patch_mask"], inputs["spatial_shapes"]),
                TextFeatures(inputs["text"], inputs["text_mask"]),
            )
            for score, target, mask in zip(scores, inputs["target_spatial"], inputs["patch_mask"], strict=True):
                ap = patch_ap(score[mask], target[mask])
                if ap is not None:
                    average_precisions.append(ap)
    result = {"loss": math.fsum(losses) / len(losses), "samples": len(losses)}
    if stage == 1:
        if not average_precisions:
            raise ValueError("The spatial validation set has no positive patches")
        result["macro_ap"] = math.fsum(average_precisions) / len(average_precisions)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=int, choices=(1, 2, 3),
                        help="1 for spatial pretraining, 2 for temporal pretraining, 3 for preference training")
    parser.add_argument("--batches", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--temporal-input", choices=("raw", "towers", "summaries"), default="summaries")
    parser.add_argument("--spatial-pos-weight", type=float)
    parser.add_argument("--temporal-pos-weight", type=float)
    args = parser.parse_args()
    if args.stage == 1 and args.initial is not None:
        parser.error("--initial applies to temporal pretraining and preference training")
    batches = PreparedBatches(args.batches)
    module, *_ = build_training(
        args.stage, spatial_weight=args.spatial_pos_weight, temporal_weight=args.temporal_pos_weight,
        initial=args.initial, temporal_input=args.temporal_input,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module.to(device).eval()
    records = []
    autocast = (torch.autocast(device.type, dtype=torch.bfloat16)
                if device.type == "cuda" or args.stage != 1 else nullcontext())
    with torch.inference_mode(), flash_attention(), autocast:
        for path in sorted(args.run.glob("checkpoint-*")):
            trainer_state = path / "trainer_state.json"
            weights = path / "model.safetensors"
            if not trainer_state.is_file() or not weights.is_file():
                continue
            state = json.loads(trainer_state.read_text())
            module.load_state_dict(load_file(weights, device="cpu"), strict=True)
            records.append({
                **metrics(module, batches, args.stage, args.temporal_input, device),
                "epoch": state["epoch"], "step": state["global_step"],
                "checkpoint": os.path.relpath(path.resolve(), args.output.resolve().parent),
                "model_sha256": checkpoint_sha256(weights),
            })
    if not records:
        raise ValueError(f"No completed checkpoints in {args.run}")
    with args.output.open("x") as stream:
        json.dump({"stage": args.stage, "checkpoints": records}, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
