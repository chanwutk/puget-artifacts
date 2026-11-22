"""Read the pinned category and temporal-range tables with their file receipts."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .run import digest


def rows(root, *, columns=None):
    import pyarrow.parquet as pq

    manifest = json.loads((root / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe archive member {name}")
        if relative.suffix == ".parquet":
            path = root / relative
            if digest(path) != expected:
                raise ValueError(f"Checksum differs for {path}")
            for batch in pq.ParquetFile(path).iter_batches(columns=columns):
                yield from batch.to_pylist()


def accepted_range_rows(root, *, extra=()):
    fields = ["sample_id", "training_label", "question_only_answerable", "training_ranges"]
    seen = set()
    for row in rows(root, columns=[*fields, *extra]):
        if row["training_label"] == "accepted" and row["question_only_answerable"] is False:
            key = row["sample_id"]
            if not row["training_ranges"] or key in seen:
                raise ValueError(f"Invalid or duplicate accepted range record {key}")
            seen.add(key)
            yield row


def accepted_ranges(root):
    return {row["sample_id"]: row["training_ranges"] for row in accepted_range_rows(root)}


def route_rows(root, questions):
    by_id = {}
    with questions.open() as source:
        for line in source:
            row = json.loads(line)
            key = row["sample_id"]
            if key in by_id:
                raise ValueError(f"Repeated question ID {key}")
            by_id[key] = row["question"]
    seen = set()
    for route in rows(root):
        key = route["sample_id"]
        if key not in by_id:
            continue
        seen.add(key)
        question = by_id[key]
        if hashlib.sha256(question.encode()).hexdigest() != route["question_sha256"]:
            raise ValueError(f"Question digest differs for {key}")
        yield {
            **{name: route[name] for name in (
                "sample_id", "status", "category", "subtype", "question_sha256"
            )},
            "question": question,
            "evidence_json": route["evidence"],
            "timestamp_anchors_json": route["timestamp_anchors"],
        }
    if missing := by_id.keys() - seen:
        raise ValueError(f"No archived route for {len(missing)} questions, including {min(missing)}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("categories", "ranges"))
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--questions", type=Path, help="Question JSONL for full category replay")
    args = parser.parse_args()
    if args.questions:
        if args.kind != "categories":
            parser.error("--questions requires the full categories snapshot")
        records = route_rows(args.snapshot, args.questions)
    elif args.kind == "categories":
        records = rows(args.snapshot)
    else:
        records = ({"sample_id": key, "training_ranges": ranges}
                   for key, ranges in accepted_ranges(args.snapshot).items())
    for record in records:
        sys.stdout.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
