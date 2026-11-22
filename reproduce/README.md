# Reproduce Puget training

The stages use Puget tensor batches and Trainer checkpoints. Run the
commands from the artifacts checkout after installing the package.

```bash
pip install -e .
WORK=/path/to/puget-run
mkdir -p "$WORK"
pos_weight() {
  python -c 'import json,sys; print(json.load(open(sys.argv[1]))["class_mass"][sys.argv[2]]["pos_weight"])' "$1" "$2"
}
```

1. [Spatial pretraining](SPATIAL.md) builds the segmentation corpus, encodes
   each selected view, trains the spatial model, and selects by patch macro-AP.
2. [Temporal pretraining](TEMPORAL.md) stages selected videos, attaches
   temporal targets, and trains with either live or cached frozen towers.
3. [Preference fine-tuning](PREFERENCE.md) prepares verified masks and frozen
   prefixes, trains the two heads, and selects by combined validation loss.

Use a separate prepared validation directory for each training stage.
Validation records the checkpoint digest, and the best-checkpoint export
checks that digest before writing weights. Exact metric ties go to the
earliest epoch. Export writes local Puget weights.

Each stage uses the paper's training defaults. The commands use eight GPUs and
one prepared batch per rank, with 32 accumulation steps for spatial training and
six for temporal and preference training. To change settings, pass
`--config /path/to/training.json` to the training command. For example, on
24 GPUs, `{"gradient_accumulation": 2}` keeps the effective batch at 48 for
temporal or preference training. The JSON overrides only the fields it lists.
In stage 2, `learning_rate` sets the temporal learning rate by default. In
stage 3, set `learning_rate` for the spatial path and
`temporal_learning_rate` for the temporal path.
See [TrainingConfig](../puget/training/train.py) for the supported fields and
stage defaults. Use distinct paths for generated data, training outputs, and
exports.
