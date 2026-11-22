"""Stage a native experiment checkpoint locally, by path or validation metric."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from .batches import load_module
from .run import digest, STEPS, verify_checkout


VIDEO_METRICS = {
    "temporal": ("m611-validation-result-v1", "temporal_loss", "original_muse_frame_bce"),
    "preference": ("m613-validation-result-v1", "loss", "independent_spatial_temporal_bce"),
}


def best_video_checkpoint(stage, plan_path, results):
    schema, metric, objective = VIDEO_METRICS[stage]
    plan_sha = digest(plan_path)
    plan = json.loads(plan_path.read_text())
    if plan["objective"] != objective:
        raise ValueError(f"Training plan objective differs from {stage}")
    run_dir = Path(plan["output_dir"]).resolve()
    candidates = {}
    for path in sorted(results.glob("epoch_*.json")):
        result = json.loads(path.read_text())
        metadata, scores = result["metadata"], result["views"]["all"]
        if (result["schema_version"] != schema
                or metadata["run_plan_sha256"] != plan_sha
                or metadata["validation_inventory_sha256"] != plan["validation_data"]["sha256"]
                or scores["sample_count"] != plan["validation_sample_count"]):
            raise ValueError(f"Different run or incomplete validation in {path}")
        epoch, step = int(metadata["epoch"]), int(metadata["step"])
        loss = scores[metric]
        checkpoint = Path(metadata["checkpoint"]).resolve()
        if (epoch < 0 or step < 0 or epoch in candidates or not math.isfinite(loss) or loss < 0
                or checkpoint != run_dir / f"checkpoint-{step}"):
            raise ValueError(f"Invalid or duplicate checkpoint validation in {path}")
        candidates[epoch] = loss, checkpoint, metadata["checkpoint_model_sha256"]
    if not candidates:
        raise ValueError(f"No completed validation results in {results}")
    best_epoch = min(candidates, key=lambda epoch: (candidates[epoch][0], epoch))
    _, checkpoint, checksum = candidates[best_epoch]
    return checkpoint, checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("spatial", *VIDEO_METRICS))
    parser.add_argument("--expr", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path,
                        help="Local export directory. Spatial writes to its spatial/ subdirectory.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Native checkpoint directory")
    source.add_argument("--best", type=Path, help="Spatial selection.json or video validation results directory")
    parser.add_argument("--plan", type=Path, help="Original training plan for best video checkpoint selection")
    parser.add_argument("--checkpoint-sha256", help="Model digest for an explicitly selected video checkpoint")
    args = parser.parse_args()
    is_spatial = args.stage == "spatial"
    if bool(args.plan) != bool(args.best and not is_spatial):
        parser.error("--plan is required only when selecting the best video checkpoint")
    if bool(args.checkpoint_sha256) != bool(args.checkpoint and not is_spatial):
        parser.error("--checkpoint-sha256 is required only for an explicit video checkpoint")

    expr = args.expr.resolve(strict=True)
    verify_checkout(expr)
    original = expr / "exprs"
    checkpoint, checksum = args.checkpoint, args.checkpoint_sha256
    if args.best and is_spatial:
        contract = load_module(original / "M4.9.5_validation/m495/contract.py", "spatial_selection")
        selection = contract.load_selection(args.best, expected_stage=1)
        contract.authenticate_selection_payload(selection)
        checkpoint = Path(selection.checkpoint)
    elif args.best:
        checkpoint, checksum = best_video_checkpoint(args.stage, args.plan, args.best)

    if is_spatial:
        marker = json.loads((checkpoint / "checkpoint.json").read_text())
        if marker["stage"] != 1:
            parser.error("Spatial export requires a stage 1 checkpoint")
        script = original / STEPS["spatial-export"]
        flags = ["--checkpoint", str(checkpoint.resolve()), "--design", "text_so400m",
                 "--repo", "puget/spatial", "--staging", str(args.output.resolve())]
    else:
        script = original / "M6.11/export_deployment.py"
        flags = ["--checkpoint", str(checkpoint.resolve()), "--checkpoint-sha256", checksum,
                 "--output-dir", str(args.output.resolve())]
    print(f"Exporting {checkpoint}", flush=True)
    subprocess.run([sys.executable, str(script), *flags], check=True)


if __name__ == "__main__":
    main()
