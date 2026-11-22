"""Cache the complete frozen towers for stage 2 from raw tensor batches."""

import argparse
from pathlib import Path

import torch

from puget.model._branches import build_source
from puget.model.common._video import TemporalPrunerBatch
from puget.runtime import flash_attention

from .initial import spatial_start
from .train import PreparedBatches, _single_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial", type=Path)
    args = parser.parse_args()
    batches = PreparedBatches(args.batches)
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("--output must be new or empty")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_source(spatial_start(args.initial)).to(device).eval()
    args.output.mkdir(parents=True, exist_ok=True)
    pending = args.output / ".incomplete"
    pending.touch(exist_ok=False)
    with torch.inference_mode(), flash_attention(), torch.autocast(device.type, dtype=torch.bfloat16):
        for index, path in enumerate(batches.paths):
            record = _single_batch([batches[index]], stage=2, temporal_input="raw")
            batch = TemporalPrunerBatch(
                record["vision"], record["text"], record["patch_mask"], record["timestamps"],
                spatial_shapes=record["spatial_shapes"], text_attention_mask=record["text_mask"],
            ).to(device)
            vision, text = model.encode_tower_outputs(batch)
            hidden = text.hidden[:, text.attention_mask[0]].contiguous().cpu()
            cached = {
                "vision": vision.original_patches.cpu(),
                "text": hidden,
                "text_mask": torch.ones(hidden.shape[:2], dtype=torch.bool),
                **{key: record[key] for key in (
                    "patch_mask", "timestamps", "valid_frame_mask", "target_frame_muse"
                )},
            }
            temporary = args.output / path.with_suffix(".tmp").name
            torch.save(cached, temporary)
            temporary.rename(args.output / path.name)
    pending.unlink()


if __name__ == "__main__":
    main()
