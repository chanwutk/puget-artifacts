"""Plan every spatial preference candidate when previous sweeps are unavailable."""

import argparse
import json
from pathlib import Path
import sys

from .batches import bound_json, load_module
from .run import digest, verify_checkout


def no_reuse(connection, sources):
    if sources:
        raise ValueError("Fresh spatial generation cannot take prior sweeps")
    connection.execute("CREATE TEMP TABLE reused(example_id VARCHAR)")
    return []


def bind_padding_labels(inputs, output):
    plan = {}
    teacher = None
    for split, (path, checksum) in inputs.items():
        labels = bound_json(path, checksum)
        if labels.get("schema_version") != "m611-selected-frame-labels-v2" or labels["split"] != split:
            raise ValueError(f"Different label schema or split in {path}")
        inventory_ref = labels["inventory"]
        inventory = bound_json(Path(inventory_ref["path"]), inventory_ref["sha256"])
        candidate = inventory["source_export"]
        if teacher is not None and teacher != candidate:
            raise ValueError("Train and validation inventories use different spatial teachers")
        teacher = candidate
        if split == "train":
            plan.update(data={"path": str(path), "sha256": checksum}, sample_count=labels["sample_count"])
        else:
            plan.update(validation_data={"path": str(path), "sha256": checksum},
                        validation_sample_count=labels["sample_count"])
    plan["source_export"] = teacher
    output.mkdir(parents=True, exist_ok=True)
    path = output / "padding-labels.plan.json"
    payload = json.dumps(plan, indent=2, sort_keys=True) + "\n"
    try:
        with path.open("x") as stream:
            stream.write(payload)
    except FileExistsError:
        if path.read_text() != payload:
            raise ValueError(f"Existing label bindings differ at {path}") from None
    return path, digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expr", type=Path, required=True)
    parser.add_argument("--temporal-plan", type=Path)
    parser.add_argument("--temporal-plan-sha256")
    for split in ("train", "validation"):
        parser.add_argument(f"--{split}-labels", type=Path)
        parser.add_argument(f"--{split}-labels-sha256")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--buckets", type=int, default=272)
    args = parser.parse_args()
    expr = args.expr.resolve(strict=True)
    verify_checkout(expr)
    sys.path.insert(0, str(expr))
    original = load_module(expr / "exprs/M6.13/prepare_spatial_masks.py", "reproduction_spatial_plan")
    # The upstream SQL requires at least one Parquet shard. Keep its plan format
    # and assignment logic and supply the empty join for a fresh sweep.
    original.match_reused = no_reuse
    if args.temporal_plan:
        if not args.temporal_plan_sha256 or args.train_labels or args.validation_labels:
            parser.error("Pass a plan and its SHA-256, or both finalized label files and their SHA-256 values")
        temporal_plan = args.temporal_plan.resolve()
        temporal_sha = args.temporal_plan_sha256
    else:
        inputs = {}
        for split in ("train", "validation"):
            labels = getattr(args, f"{split}_labels")
            sha = getattr(args, f"{split}_labels_sha256")
            if labels is None or not sha:
                parser.error(f"Pass --{split}-labels and --{split}-labels-sha256")
            inputs[split] = (labels.resolve(), sha)
        temporal_plan, temporal_sha = bind_padding_labels(inputs, args.output_root.resolve())

    path = original.prepare(
        temporal_plan, temporal_sha, args.output_root.resolve(),
        args.result_root.resolve(), args.source_manifest_sha256, buckets=args.buckets, runs=(),
    )
    print(path, digest(path))


if __name__ == "__main__":
    main()
