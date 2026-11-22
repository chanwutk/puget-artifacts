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

The cleaned trainer uses one prepared batch per rank. Maintain effective
batch 48 for temporal and preference runs. A 24-GPU job uses two accumulation
steps. Use distinct paths for generated data, training outputs, and exports.
