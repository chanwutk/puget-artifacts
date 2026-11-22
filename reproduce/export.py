"""Export Puget weights from a Trainer checkpoint or a validation report."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors.torch import load_file, save_file

from puget.checkpoints import TRANSFER_FORMAT, checkpoint_sha256, video_weights

STAGES = {"spatial": (1, "macro_ap"), "temporal": (2, "loss"), "temporal-pft": (3, "loss")}


def best_checkpoint(name, report):
    stage, metric = STAGES[name]
    data = json.loads(report.read_text())
    if data["stage"] != stage or not data["checkpoints"]:
        raise ValueError("Validation report has the wrong stage or no completed checkpoints")
    candidates = data["checkpoints"]
    if any(not math.isfinite(item[metric]) for item in candidates):
        raise ValueError(f"Validation contains a non-finite {metric}")
    direction = -1 if stage == 1 else 1
    best = min(candidates, key=lambda item: (direction * item[metric], item["epoch"], item["step"]))
    path = (report.parent / best["checkpoint"]).resolve()
    return path, best["model_sha256"]


def export_checkpoint(name, checkpoint, output, expected=None):
    weights = checkpoint / "model.safetensors"
    checksum = checkpoint_sha256(weights)
    if expected is not None and checksum != expected:
        raise ValueError("Checkpoint changed since validation")
    state = load_file(weights, device="cpu")
    if name == "spatial":
        if not state or any(not key.startswith("model.head.") for key in state):
            raise ValueError("Expected spatial Trainer weights under model.head")
        state = {key.removeprefix("model."): value for key, value in state.items()}
    else:
        state = video_weights(state)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as staging:
        temporary = Path(staging) / "weights"
        temporary.mkdir()
        model_file = temporary / "model.safetensors"
        save_file(state, model_file, metadata={"format": "pt"})
        config = {"format": TRANSFER_FORMAT, "checkpoint": name, "sha256": checkpoint_sha256(model_file),
                  "source_sha256": checksum}
        (temporary / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        temporary.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--best", type=Path, help="Validation report")
    args = parser.parse_args()
    checkpoint, checksum = best_checkpoint(args.stage, args.best) if args.best else (args.checkpoint, None)
    export_checkpoint(args.stage, checkpoint, args.output, checksum)
    print(f"Exported {checkpoint} to {args.output}")


if __name__ == "__main__":
    main()
