"""Materialize clean-trainer inputs from authenticated experiment plans."""

import argparse
from collections import defaultdict
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .replay import accepted_ranges
from .run import digest, verify_checkout


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def bound_json(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Digest differs for {path}")
    return json.loads(path.read_text())


def raw_inputs(expr, plan, split, ranges_root, media_map, device, inventory_path=None):
    import numpy as np
    import torch

    from puget._pretrained import load_tokenizer
    from puget.model._preprocess import tokenize_prompt

    padding = load_module(expr / "M6.11/padding_labels.py", "reproduction_padding")
    preprocessing = load_module(
        expr / "M6.3.4_relevance_training/precompute.py", "reproduction_precompute"
    )
    inventory_ref = plan["data" if split == "train" else "validation_data"]
    inventory = bound_json(inventory_path or Path(inventory_ref["path"]), inventory_ref["sha256"])
    if inventory["schema_version"] != "m65-unified-data-v1" or inventory["split"] != split:
        raise ValueError("Expected the plan's half-resolution inventory for this split")
    data = load_module(expr / "M6.11/data.py", "reproduction_temporal_data")
    if ranges_root:
        ranges = {
            key: tuple(padding.TemporalRange(r["start_seconds"], r["end_seconds"], str(i))
                       for i, r in enumerate(windows))
            for key, windows in accepted_ranges(ranges_root).items()
        }
    else:
        exports = plan["muse_exports"]
        llava = exports["llava"]
        ranges = data.load_muse_ranges(
            (Path(llava["path"]), llava["sha256"]),
            [(Path(item["path"]), item["sha256"]) for item in exports["videomarathon"]],
        )
    groups = defaultdict(list)
    identities = set()
    for index, entry in enumerate(inventory["examples"]):
        row = entry["row"]
        if row["example_id"] in identities:
            raise ValueError(f"Repeated example {row['example_id']}")
        identities.add(row["example_id"])
        context_id = row["context_id"]
        # Native plans key the original Muse intervals by context ID. A recorded
        # source ID also handles inventories with an explicit roster join.
        if entry.get("is_temporal", True) and context_id not in ranges:
            source_id = entry["roster_row"].get("muse_source_sample_id")
            if source_id in ranges:
                ranges[context_id] = ranges[source_id]
        example = padding.make_example(entry, ranges)
        if example.is_temporal and not data.timestamps_fit_duration(
            tuple(r.end_seconds for r in example.ranges),
            example.row.duration_seconds, example.clock.source_fps,
        ):
            raise ValueError(f"Muse range exceeds the expected source duration for {context_id}")
        groups[example.row.source_group].append((index, example))
    tokenizer = load_tokenizer()
    replacements = json.loads(media_map.read_text()) if media_map else {}
    for examples in groups.values():
        locators = {}
        for _, example in examples:
            row = example.row
            locator = padding.MediaLocator(**json.loads(row.media_locator_json))
            fields = ("archive_path", "archive_index_path") if locator.kind == "tar_member" else ("file_path",)
            mapped = {
                field: replacements[path]
                for field in fields if (path := getattr(locator, field)) in replacements
            }
            locator = replace(locator, **mapped)
            locators[row.media_sha256] = locator
        with TemporaryDirectory(prefix="puget-selected-") as temporary:
            paths = padding.stage_media(locators, Path(temporary))
            geometries = defaultdict(list)
            for index, example in examples:
                row = example.row
                key = (row.media_sha256, row.geometry_sha256, row.frame_indices, example.clock)
                geometries[key].append((index, example))
            for group in geometries.values():
                first = group[0][1]
                row = first.row
                frames, _ = padding._decode_geometry(first, paths[row.media_sha256], fit=False)
                size = (row.grid_height * 16, row.grid_width * 16)
                fitted = [frame.resize((row.fit_width, row.fit_height),
                                       resample=preprocessing.Image.Resampling.BICUBIC)
                          for frame in frames]
                chunks = []
                for start in range(0, len(fitted), preprocessing._M41_FRAME_BATCH_SIZE):
                    chunk = fitted[start:start + preprocessing._M41_FRAME_BATCH_SIZE]
                    pixels = torch.from_numpy(np.stack(chunk)).permute(0, 3, 1, 2).contiguous().to(device)
                    resized = preprocessing.resize_uint8_bilinear(pixels, size)
                    inputs = preprocessing.vision_inputs_from_uint8(resized, "naflex")
                    chunks.append((inputs.pixel_values.cpu(), inputs.pixel_attention_mask.cpu(),
                                   inputs.spatial_shapes.cpu()))
                patches, mask, shapes = (torch.cat(features) for features in zip(*chunks, strict=True))
                for index, example in group:
                    ids, text_mask = tokenize_prompt(tokenizer, example.row.question)
                    times = example.clock.timestamps_seconds
                    targets = (padding.outward_frame_mask(example.clock, example.ranges)
                               if example.is_temporal else (True,) * len(times))
                    yield index, {
                        "vision": patches,
                        "patch_mask": mask,
                        "spatial_shapes": shapes,
                        "text": ids,
                        "text_mask": text_mask,
                        "timestamps": torch.tensor(times, dtype=torch.float32),
                        "valid_frame_mask": torch.ones(len(times), dtype=torch.bool),
                        "target_frame_muse": torch.tensor(targets, dtype=torch.bool),
                    }


def spatial_batches(expr, plan_path, plan_sha):
    import torch

    work = expr / "M4.9.4_pretraining"
    sys.path.insert(0, str(work))
    worker = load_module(work / "train_epoch.py", "reproduction_spatial_epoch")
    from m41.data import collate_cached_text, collate_cached_vision

    plan = worker.load_training_plan(plan_path, plan_sha)
    if plan.design_name != "text_so400m":
        raise ValueError("Expected the published SO400M text design")
    roster = worker._load_roster(plan)
    dataset = worker.open_dataset(roster, "train")
    vision_cache = plan.train_vision_cache_completion
    text_cache = plan.train_text_cache_completion
    vision_cache = worker._load_cache(Path(vision_cache.path), vision_cache.sha256)
    text_cache = worker._load_cache(Path(text_cache.path), text_cache.sha256)
    for sample in dataset:
        vision = collate_cached_vision([sample], vision_cache)
        text = collate_cached_text([sample], text_cache)
        yield {
            "vision": vision.hidden[0],
            "patch_mask": vision.attention_mask[0],
            "spatial_shapes": vision.spatial_shapes[0],
            "text": text.hidden[0],
            "text_mask": text.attention_mask[0],
            "target_spatial": torch.tensor(sample.labels, dtype=torch.bool),
        }


def native_batches(expr, plan, split, mode):
    if mode == "preference":
        module = load_module(expr / "M6.13/data.py", "reproduction_preference_data")
        if plan.get("objective") != "independent_spatial_temporal_bce":
            raise ValueError("Expected independent preference labels")
        return module.load_dataset(plan, split)
    module = load_module(expr / "M6.11/prepare.py", "reproduction_temporal_prepare")
    if "summary_cache" not in plan or plan.get("data_variant") != "original_muse":
        raise ValueError("Expected an original-Muse summary plan")
    return module.load_temporal_dataset(plan, split)


def materialize(records, output):
    import torch

    targets = {}
    count = 0
    for count, (index, sample) in enumerate(records, start=1):
        for name, values in sample.items():
            if name.startswith("target_"):
                pos, neg = targets.get(name, (0.0, 0.0))
                mean = values.double().mean().item()
                targets[name] = (pos + mean, neg + (1.0 - mean))
        temporary = output / f"{index:08}.tmp"
        torch.save({name: values.unsqueeze(0) for name, values in sample.items()}, temporary)
        temporary.rename(temporary.with_suffix(".pt"))
    if not count or not targets:
        raise ValueError("No supervised rows")
    return {"samples": count, "class_mass": {
        name: {"positive": pos, "negative": neg, "pos_weight": neg / pos if pos else None}
        for name, (pos, neg) in targets.items()
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("spatial", "raw", "summaries", "preference"))
    parser.add_argument("--expr", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan", type=Path)
    source.add_argument("--labels", type=Path, help="Final label file for the preference split")
    parser.add_argument("--sha256", "--plan-sha256", dest="sha256", required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--inventory", type=Path, help="Relocated copy of the exact inventory from the plan")
    parser.add_argument("--ranges", type=Path, help="Verified local Hugging Face core snapshot")
    parser.add_argument("--media-map", type=Path, help="JSON mapping archived paths to local paths")
    parser.add_argument("--resize-device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode != "raw" and (args.inventory or args.ranges or args.media_map):
        parser.error("--inventory, --ranges, and --media-map apply to raw input only")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("--output must be empty or absent")
    expr = args.expr.resolve(strict=True)
    verify_checkout(expr)
    sys.path[:0] = [str(expr), str(expr / "exprs/M6.3.4_relevance_training")]
    if args.labels:
        if args.mode != "preference":
            parser.error("--labels applies to preference batches only")
        module = load_module(expr / "exprs/M6.13/data.py", "reproduction_preference_data")
        records = module.PreferenceDataset(args.labels, args.sha256)
        if records.source.labels.payload["split"] != args.split:
            raise ValueError("Preference labels belong to a different split")
    elif args.mode == "spatial":
        if args.split != "train":
            parser.error("Use the original spatial validation worker for held-out AP")
        records = spatial_batches(expr / "exprs", args.plan, args.sha256)
    elif args.mode == "raw":
        plan = bound_json(args.plan, args.sha256)
        if (plan.get("model_version"), plan.get("pooling"), plan.get("objective")) != (
            "V1", "mean", "original_muse_frame_bce"
        ) or "summary_cache" in plan:
            parser.error("Raw input requires the V1 original-Muse mean plan")
        records = raw_inputs(expr / "exprs", plan, args.split, args.ranges,
                             args.media_map, args.resize_device, args.inventory)
    else:
        plan = bound_json(args.plan, args.sha256)
        records = native_batches(expr / "exprs", plan, args.split, args.mode)
    args.output.mkdir(exist_ok=True, parents=True)
    pending = args.output / ".incomplete"
    pending.touch(exist_ok=False)
    report = materialize(records if args.mode == "raw" else enumerate(records), args.output)
    report.update({"source_sha256": args.sha256, "split": args.split, "mode": args.mode})
    (args.output / "batches.json").write_text(json.dumps(report, indent=2) + "\n")
    pending.unlink()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
