"""Rebuild temporal-training question membership from the published data."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re

from .queries import llava_records
from .replay import accepted_range_rows, rows

PAPER_TOTAL = 74_798 + 4_475
VALIDATION_QUESTIONS = 4_475
REPLAY_HASH_PREFIX = b"m632-no-temporal-balance-v1\0"

SOURCE_FIELDS = (
    "dataset", "source_file", "source_record_id", "source_record_index",
    "video_id", "video_source", "video_archive",
)


def temporal_questions(snapshot):
    for row in accepted_range_rows(snapshot, extra=SOURCE_FIELDS):
        yield {
            **{field: row[field] for field in SOURCE_FIELDS},
            "sample_id": row["sample_id"], "localized": True, "ranges": row["training_ranges"],
        }


def spatial_questions(categories, llava, excluded, count):
    eligible = {
        row["sample_id"]: row["category"]
        for row in rows(categories, columns=["sample_id", "category"])
        if row["category"] in {"other_temporal", "no_temporal"} and row["sample_id"] not in excluded
    }
    candidates = []
    for sample, source_file, index, record in llava_records(llava):
        if sample in eligible:
            candidates.append({
                "dataset": "llava_video_178k", "sample_id": sample, "localized": False,
                "source_file": source_file, "source_record_id": record["id"],
                "source_record_index": index, "video_id": record["video"],
            })
    if len(candidates) < count:
        raise ValueError(f"Found {len(candidates)} spatial replay questions for {count} requested")

    def rank(row):
        sample = row["sample_id"]
        # Reuse the original ordering rule with the published question ID.
        return eligible[sample] != "other_temporal", sha256(REPLAY_HASH_PREFIX + sample.encode()).digest(), sample

    return sorted(candidates, key=rank)[:count]


def video_identity(row):
    path = PurePosixPath(row["video_id"])
    folders = {part.casefold() for part in path.parts[:-1]}
    stem = path.stem
    if "ego4d" in folders:
        return "ego4d", stem.lower()
    if folders & {"nextqa", "nextvideo"}:
        return "nextqa", stem
    if "perception_test" in folders and (match := re.fullmatch(r"(?:perceptiontest_)?video_(\d+)", stem)):
        return "perception_test", match[1]
    if "charades" in folders:
        return "charades", stem
    if folders & {"activitynet", "panda", "liwei_youtube_videos", "ytb"}:
        key = re.sub(r"^(?:ytb_|v_)(?=[A-Za-z0-9_-]{11}$)", "", stem)
        if re.fullmatch(r"[A-Za-z0-9_-]{11}", key):
            return "youtube", key
    if "youcook2" in folders:
        keys = {part for part in path.parts[:-1] if re.fullmatch(r"[A-Za-z0-9_-]{11}", part)}
        if len(keys) == 1:
            return "youtube", keys.pop()
    return row["dataset"], path.as_posix()


def split_questions(questions, validation_count):
    ordered = sorted(questions, key=lambda row: (row["dataset"], row["sample_id"]))
    ids = [(row["dataset"], row["sample_id"]) for row in ordered]
    if len(set(ids)) != len(ordered):
        raise ValueError("Roster contains duplicate questions")
    identities = [video_identity(row) for row in ordered]
    counts = Counter(identities)
    if len(counts) < 2 or not 0 < validation_count < len(ordered):
        raise ValueError("Splitting requires at least two videos and a validation target inside the roster size")

    def rank(identity):
        payload = json.dumps(["0", "validation_all", *identity], separators=(",", ":"))
        return sha256(payload.encode()).digest(), identity

    videos = sorted(counts, key=rank)
    cumulative = [0]
    for video in videos:
        cumulative.append(cumulative[-1] + counts[video])
    cutoff = min(range(1, len(videos)), key=lambda n: (abs(cumulative[n] - validation_count), cumulative[n]))
    validation = set(videos[:cutoff])
    return [
        {**row, "split": "validation" if identity in validation else "train"}
        for row, identity in zip(ordered, identities, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranges", required=True, type=Path)
    parser.add_argument("--categories", required=True, type=Path)
    parser.add_argument("--llava-qa", required=True, type=Path)
    parser.add_argument("--spatial-count", type=int, help="Defaults to filling the paper's combined question count")
    parser.add_argument("--validation-count", type=int, default=VALIDATION_QUESTIONS)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    temporal = list(temporal_questions(args.ranges))
    spatial_count = PAPER_TOTAL - len(temporal) if args.spatial_count is None else args.spatial_count
    if spatial_count < 0:
        parser.error("Spatial question count must be nonnegative")
    selected = temporal + spatial_questions(
        args.categories, args.llava_qa, {row["sample_id"] for row in temporal}, spatial_count,
    )
    roster = split_questions(selected, args.validation_count)
    with args.output.open("x") as stream:
        for row in roster:
            stream.write(json.dumps(row) + "\n")
    counts = Counter((row["split"], row["dataset"], row["localized"]) for row in roster)
    for (split, dataset, localized), count in sorted(counts.items()):
        label = "temporal labels" if localized else "spatial replay"
        print(f"{split} {dataset} {label}: {count}")


if __name__ == "__main__":
    main()
