"""Generate spatial and temporal preference labels with a sparse video verifier."""

import argparse
from importlib import import_module
import json
from pathlib import Path

import torch

from puget.checkpoints import load_pruner
from puget.model.common._video import TemporalPrunerBatch
from puget.topk import stable_frame_global_topk

from .batches import json_rows, project_ranges, rgb_frames, video_inputs
from .replay import accepted_ranges

KEEP_FRACTIONS = (.1, .2, .3, .4, .6, .8, 1.)
PADDING_SECONDS = (2, 8, 32, 128, 512, 2048, 8192)


def first_stable(correct):
    return next((i for i, (small, large) in enumerate(zip(correct, correct[1:])) if small and large), None)


def temporal_masks(times, ranges, duration):
    for padding in PADDING_SECONDS:
        padded = [{"start_seconds": max(0, r["start_seconds"] - padding),
                   "end_seconds": min(duration, r["end_seconds"] + padding)} for r in ranges]
        frame_mask = torch.tensor(project_ranges(times, padded))
        cube_mask = frame_mask.reshape(-1, 2).any(dim=1)
        yield frame_mask, cube_mask
        if cube_mask.all():
            break


def score_masks(row, pruner, tokenizer, ranges, verify, device):
    rgb = rgb_frames(row)
    batch = video_inputs(row, tokenizer, ranges, device, need_targets=False, frames=rgb)
    grid = tuple(row["grid"])
    frames = len(row["timestamps"])
    inputs = TemporalPrunerBatch(
        batch["vision"], batch["text"], batch["patch_mask"], batch["timestamps"],
        batch["spatial_shapes"], batch["text_mask"],
    ).to(device)
    logits = pruner.frame_logits(inputs).spatial_logits.float().reshape(frames // 2, 2, *grid).mean(1)
    logits = logits.cpu()
    evidence = {}
    expected_shape = (frames // 2, *grid)

    def correct(mask):
        if tuple(mask.shape) != expected_shape:
            raise ValueError("Verifier mask differs from the fine video grid")
        key = mask.contiguous().numpy().tobytes()
        if key not in evidence:
            evidence[key] = verify(row=row, frames=rgb, fine_mask=mask, coarse_m=2)
        return evidence[key] == row["answer"]

    if row.get("localized", True):
        intervals = row.get("ranges")
        if intervals is None:
            intervals = ranges[row["sample_id"]]
        temporal = next((requested for requested, cubes in temporal_masks(
            row["timestamps"], intervals, row["duration_seconds"],
        ) if correct(cubes[:, None, None].expand(expected_shape))), None)
        if temporal is None:
            return None
    else:
        temporal = torch.ones(frames, dtype=torch.bool)

    masks = [stable_frame_global_topk(logits, ratio) for ratio in KEEP_FRACTIONS]
    winner = first_stable([correct(mask) for mask in masks])
    if winner is None:
        return None
    return {**row, "target_spatial": masks[winner].flatten(1).tolist(),
            "target_frame_temporal": temporal.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--ranges", type=Path)
    parser.add_argument("--spatial-weights", type=Path)
    parser.add_argument("--verifier", help="Override the built-in Qwen verifier with module:callable")
    parser.add_argument("--attention", choices=("sdpa", "flash_attention_2"), default="sdpa")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.verifier:
        module, name = args.verifier.split(":", 1)
        verifier = getattr(import_module(module), name)
    else:
        from puget.verification.qwen import QwenVerifier

        verifier = QwenVerifier(device, attention=args.attention)
    pruner, tokenizer = load_pruner("spatial", local_dir=args.spatial_weights, device=device)
    ranges = accepted_ranges(args.ranges) if args.ranges else {}
    with torch.inference_mode(), args.output.open("x") as stream:
        for row in json_rows(args.roster):
            record = score_masks(row, pruner, tokenizer, ranges, verifier, device)
            if record is not None:
                stream.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
