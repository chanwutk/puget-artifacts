"""Prepare spatial and video training batches from local, portable data."""

import argparse
from contextlib import nullcontext
import math
import json
from pathlib import Path
from bisect import bisect_left, bisect_right

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from puget._pretrained import load_model, load_tokenizer
from puget.model._preprocess import collate_vision, normalized_image_tensor, tokenize_prompt
from puget.model.common._types import NaFlexVisionInputs
from puget.model.towers._text import Siglip2TextPrefix
from puget.runtime import flash_attention

from .replay import accepted_ranges


def spatial_rows(corpus, split):
    import duckdb
    from puget.data.spatial.publish import verify_manifest

    verify_manifest(corpus)
    name = "val" if split == "validation" else "train"
    with duckdb.connect() as connection:
        batches = connection.execute("""
            SELECT v.*, p.image_root_key, p.image_relative_path, p.prompt_text
            FROM read_parquet(?) v JOIN read_parquet(?) p USING (base_example_id)
            WHERE v.view_kind IN ('naflex_downscale', 'naflex_no_downscale')
            ORDER BY v.sample_id
        """, [str(corpus / "views" / "naflex" / name / "part-*.parquet"),
              str(corpus / "prompts" / name / "part-*.parquet")]).to_arrow_reader(1024)
        for batch in batches:
            yield from batch.to_pylist()


def json_rows(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def spatial_inputs(rows, image_roots, split, tokenizer, model, device):
    from puget.data.spatial.identity import canonical_rgb, physical_pixel_digest

    for row in rows:
        relative = Path(row["image_relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Expected a source-relative RGB image path")
        rgb = canonical_rgb(Path(image_roots[row["image_root_key"]]) / relative)
        if physical_pixel_digest(rgb) != row["physical_id"]:
            raise ValueError(f"Source image changed for {row['sample_id']}")
        image = Image.fromarray(rgb).resize(
            (row["resize_width"], row["resize_height"]), Image.Resampling.BILINEAR
        )
        if row["crop_top"] is not None:
            image = image.crop(tuple(row[f"crop_{edge}"] for edge in ("left", "top", "right", "bottom")))
        if image.size != (16 * row["grid_width"], 16 * row["grid_height"]):
            raise ValueError(f"Patch geometry differs for {row['sample_id']}")
        pixels = collate_vision([normalized_image_tensor(image)])
        ids, text_mask = tokenize_prompt(tokenizer, row["prompt_text"])
        vision = model.encode_vision(NaFlexVisionInputs(
            pixels.pixel_values.to(device), pixels.pixel_attention_mask.to(device), pixels.spatial_shapes.to(device)
        ))
        text = model.encode_text(ids[None].to(device), text_mask[None].to(device))
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        batch = {
            "vision": vision.hidden.to(dtype).cpu(), "patch_mask": pixels.pixel_attention_mask,
            "spatial_shapes": pixels.spatial_shapes, "text": text.hidden.to(dtype).cpu(),
            "text_mask": text.attention_mask.cpu(), "target_spatial": torch.tensor([row["labels"]], dtype=torch.bool),
        }
        if batch["target_spatial"].shape != batch["patch_mask"].shape:
            raise ValueError(f"Patch targets differ from the view for {row['sample_id']}")
        for _ in range(row["repeat_count"] if split == "train" else 1):
            yield batch


def project_ranges(times, ranges):
    """Label sampled frames bracketing each half-open interval, including equal PTS."""
    if not times or any(not np.isfinite(t) or t < 0 for t in times) or times != sorted(times):
        raise ValueError("Expected ordered, finite, nonnegative timestamps")
    if not ranges:
        raise ValueError("Expected at least one evidence interval")
    positive = [False] * len(times)
    for interval in ranges:
        start, end = interval["start_seconds"], interval["end_seconds"]
        if not (np.isfinite(start) and np.isfinite(end) and 0 <= start < end):
            raise ValueError("Invalid temporal evidence interval")
        left = max(0, bisect_right(times, start) - 1)
        right = max(left, min(len(times) - 1, bisect_left(times, end)))
        left, right = bisect_left(times, times[left]), bisect_right(times, times[right])
        positive[left:right] = [True] * (right - left)
    return positive


def rgb_frames(row):
    path = Path(row["video"] if "video" in row else row["frames"])
    if "frames" in row:
        return np.load(path, allow_pickle=False)
    from decord import VideoReader, cpu

    with path.open("rb") as source:
        reader = VideoReader(source, ctx=cpu(0), num_threads=1)
        return reader.get_batch(row["frame_indices"]).asnumpy()


def video_inputs(row, tokenizer, ranges, device, *, need_targets=True, frames=None):
    times = row["timestamps"]
    grid_height, grid_width = row["grid"]
    if len(times) < 2 or len(times) % 2 or times[0] < 0 or times != sorted(times) or not np.isfinite(times).all():
        raise ValueError(f"Expected ordered timestamps in complete frame pairs for {row['sample_id']}")
    if frames is None:
        frames = rgb_frames(row)
    if frames.ndim != 4 or frames.dtype != np.uint8 or frames.shape[0] != len(times) or frames.shape[3] != 3:
        raise ValueError(f"Decoded RGB frames differ from the roster for {row['sample_id']}")
    fitted = np.stack([
        np.asarray(Image.fromarray(frame).resize((32 * grid_width, 32 * grid_height), Image.Resampling.BICUBIC))
        for frame in frames
    ])
    pixels = torch.from_numpy(fitted).permute(0, 3, 1, 2).float().to(device)
    pixels = F.interpolate(pixels, size=(16 * grid_height, 16 * grid_width),
                           mode="bilinear", align_corners=False, antialias=True).round().clamp_(0, 255)
    pixels = pixels.div_(255.0).sub_(0.5).div_(0.5).cpu()
    vision = collate_vision(list(pixels))
    ids, mask = tokenize_prompt(tokenizer, row["question"])
    batch = {
        "vision": vision.pixel_values[None], "patch_mask": vision.pixel_attention_mask[None],
        "spatial_shapes": vision.spatial_shapes[None], "text": ids[None], "text_mask": mask[None],
        "timestamps": torch.tensor([times], dtype=torch.float32),
        "valid_frame_mask": torch.ones((1, len(times)), dtype=torch.bool),
    }
    if not need_targets:
        return batch
    if row.get("localized", True):
        windows = row.get("ranges")
        if windows is None:
            windows = ranges[row["sample_id"]]
        target = project_ranges(times, windows)
    else:
        target = [True] * len(times)
    batch["target_frame_muse"] = torch.tensor([target], dtype=torch.bool)
    return batch


def preference_inputs(batch, row, model, device):
    vision = model.encode_vision(NaFlexVisionInputs(
        batch["vision"][0].to(device), batch["patch_mask"][0].to(device),
        batch["spatial_shapes"][0].to(device),
    ))
    text = model.encode_text(batch["text"].to(device), batch["text_mask"].to(device))
    spatial = torch.tensor([row["target_spatial"]], dtype=torch.bool)
    temporal = torch.tensor([row["target_frame_temporal"]], dtype=torch.bool)
    frames, patches = batch["patch_mask"].shape[1:]
    if spatial.shape != (1, frames // 2, patches) or temporal.shape != (1, frames):
        raise ValueError(f"Preference targets do not match the sampled geometry for {row['sample_id']}")
    return {"vision": vision.hidden.float()[None].cpu(), "patch_mask": batch["patch_mask"],
            "text": text.hidden.float().cpu(), "text_mask": text.attention_mask.cpu(),
            "timestamps": batch["timestamps"], "target_spatial": spatial, "target_frame_temporal": temporal}


def materialize(records, output):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)
    count, fractions = 0, {}
    for count, sample in enumerate(records, start=1):
        for name, value in sample.items():
            if name.startswith("target_"):
                fractions.setdefault(name, []).append(value.double().mean().item())
        torch.save(sample, output / f"{count:08}.pt")
    if not count:
        raise ValueError("Input contains no samples for this split")
    class_mass = {}
    for name, values in fractions.items():
        positive, negative = math.fsum(values), math.fsum(1 - value for value in values)
        class_mass[name] = {"positive": positive, "negative": negative,
                            "pos_weight": negative / positive if positive else None}
    (output / "batches.json").write_text(json.dumps({"samples": count, "class_mass": class_mass}, indent=2) + "\n")
    marker.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("spatial", "raw", "preference"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus", type=Path, help="Spatial corpus built with the data CLI")
    source.add_argument("--roster", type=Path, help="Portable JSONL of selected video rows")
    parser.add_argument("--image-roots", type=Path, help="Spatial image root mapping")
    parser.add_argument("--ranges", type=Path, help="Pinned temporal range snapshot")
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.corpus and args.mode != "spatial":
        parser.error("--corpus applies to spatial inputs")
    if args.mode == "spatial" and (args.corpus is None or args.image_roots is None):
        parser.error("Spatial inputs require --corpus and --image-roots")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with torch.inference_mode(), flash_attention(), autocast:
        if args.mode == "spatial":
            rows = spatial_rows(args.corpus, args.split)
            roots = json.loads(args.image_roots.read_text())
            model = load_model().to(device).eval()
            records = spatial_inputs(rows, roots, args.split, tokenizer, model, device)
        else:
            rows = (row for row in json_rows(args.roster) if row["split"] == args.split)
            ranges = accepted_ranges(args.ranges) if args.ranges else {}
            if args.mode == "preference":
                model = load_model()
                model.vision_encoder.layers = model.vision_encoder.layers[:6]
                model.text_encoder = Siglip2TextPrefix(model.text_encoder)
                model.to(device).eval()
                records = (preference_inputs(video_inputs(row, tokenizer, ranges, device, need_targets=False), row, model, device)
                           for row in rows)
            else:
                records = (video_inputs(row, tokenizer, ranges, device) for row in rows)
        materialize(records, args.output)


if __name__ == "__main__":
    main()
