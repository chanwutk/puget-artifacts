"""Materialize legacy roster metadata and exact sampled RGB as portable Puget data."""

import argparse
import base64
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from ..paths import LEGACY_SOURCE
from .batches import bound_json, load_module
from .run import verify_checkout


def convert_video(inventory, output, mapping, preferences):
    source = LEGACY_SOURCE / "exprs"
    padding = load_module(source / "M6.11/padding_labels.py", "portable_padding")
    groups = defaultdict(list)
    for index, entry in enumerate(inventory["examples"]):
        row = padding.PlanRow.from_dict(entry["row"])
        if preferences is None or row.example_id in preferences:
            groups[row.source_group].append((index, entry, row))
    records, decoded = {}, {}
    for group in groups.values():
        locators = {}
        for _, _, row in group:
            locator = padding.MediaLocator(**json.loads(row.media_locator_json))
            fields = ("archive_path", "archive_index_path") if locator.kind == "tar_member" else ("file_path",)
            locators[row.media_sha256] = replace(locator, **{
                key: mapping.get(getattr(locator, key), getattr(locator, key)) for key in fields
            })
        with TemporaryDirectory(prefix="puget-portable-") as temporary:
            media = padding.stage_media(locators, Path(temporary))
            for index, entry, row in group:
                clock = padding._clock(row, entry["clock_provenance"])
                key = row.media_sha256, row.frame_indices, clock.decoder_identity
                if key not in decoded:
                    frames, _ = padding._decode_geometry(
                        SimpleNamespace(row=row, clock=clock), media[row.media_sha256], fit=False,
                    )
                    name = hashlib.sha256(repr(key).encode()).hexdigest()
                    path = output / f"{name}.npy"
                    with path.open("xb") as stream:
                        np.save(stream, np.stack([np.asarray(frame) for frame in frames]), allow_pickle=False)
                    decoded[key] = str(path.resolve())
                roster = entry["roster_row"]
                record = {
                    "sample_id": roster.get("muse_source_sample_id", row.context_id),
                    "example_id": row.example_id,
                    "split": inventory["split"], "frames": decoded[key],
                    "timestamps": list(clock.timestamps_seconds),
                    "grid": [row.grid_height, row.grid_width], "question": row.question,
                    "choices": dict(zip(roster["choice_labels"], roster["choice_texts"], strict=True)),
                    "answer": roster["gold_label"], "duration_seconds": row.duration_seconds,
                    "localized": entry.get("is_temporal", True),
                }
                if preferences is not None:
                    label = preferences[row.example_id]
                    mask = label["spatial"]
                    dims = mask["mask_shape"]
                    packed = np.frombuffer(base64.b64decode(mask["mask_bits_base64"], validate=True), dtype=np.uint8)
                    array = np.unpackbits(packed, bitorder="little", count=int(np.prod(dims))).reshape(dims[0], -1)
                    record.update(target_spatial=array.astype(bool).tolist(),
                                  target_frame_temporal=label["frame_mask"])
                records[index] = record
    if preferences is not None and len(preferences) != len(records):
        raise ValueError("Preference targets do not match the inventory")
    return (records[index] for index in sorted(records))


def convert_spatial(root, checksum, output):
    import pyarrow.parquet as pq

    module = load_module(LEGACY_SOURCE / "exprs/M4.9.2_training_roster/m492/artifact.py",
                         "portable_spatial_roster")
    roster = module.load_roster(root, expected_manifest_file_sha256=checksum)
    output.mkdir(parents=True)
    with (output / "roster.jsonl").open("x") as stream:
        for split in ("train", "val"):
            source = pq.ParquetFile(roster.root / f"{split}.parquet")
            for batch in source.iter_batches():
                for row in batch.to_pylist():
                    row["split"] = "validation" if split == "val" else split
                    stream.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inventory", type=Path)
    source.add_argument("--spatial-roster", type=Path)
    parser.add_argument("--inventory-sha256", required=True,
                        help="File SHA-256 of the video inventory or spatial roster manifest")
    parser.add_argument("--preference-labels", type=Path)
    parser.add_argument("--preference-labels-sha256")
    parser.add_argument("--media-map", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_checkout(LEGACY_SOURCE)
    if args.spatial_roster:
        if args.preference_labels or args.preference_labels_sha256 or args.media_map:
            parser.error("Preference labels and media maps are for video inventories")
        convert_spatial(args.spatial_roster, args.inventory_sha256, args.output)
        return

    inventory = bound_json(args.inventory, args.inventory_sha256)
    mapping = json.loads(args.media_map.read_text()) if args.media_map else {}
    if bool(args.preference_labels) != bool(args.preference_labels_sha256):
        parser.error("Supply both the preference labels and their digest")
    preferences = None
    if args.preference_labels:
        labels = bound_json(args.preference_labels, args.preference_labels_sha256)
        if labels["inventory"]["sha256"] != args.inventory_sha256:
            parser.error("Preference labels refer to a different inventory")
        preferences = {row["example_id"]: row for row in labels["records"]}
    args.output.mkdir(parents=True)
    rows = convert_video(inventory, args.output, mapping, preferences)
    with (args.output / "roster.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
