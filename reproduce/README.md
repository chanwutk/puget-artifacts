# Reproduce Puget training

1. [Spatial pretraining](SPATIAL.md) covers the four segmentation sources, corpus
   generation, roster replay, feature caches, training, and AP selection.
2. [Temporal pretraining](TEMPORAL.md) covers the video sources, routing and Muse
   replay, selection, frozen tower caching, and training with or without it.
3. [Preference fine-tuning](PREFERENCE.md) covers Qwen candidate verification,
   independent spatial and temporal targets, and training.

Run all commands from the artifacts checkout. Install the cleaned package with
`pip install -e .`. The `reproduce.run native` commands reuse the original data
builders and Qwen workers at experiment commit
`aaac6a9ecc5ee844d741767637a718d1d36a88b5`. Use the original checkout and its
pinned runtime for those commands, including its video decoder, Qwen model,
source snapshots and access settings. See `environment.yml`, `requirements.dev.txt`
and the individual experiment environments in that checkout. Set `EXPR` to the original
experiment checkout and `WORK` to a directory you choose for reproduction
inputs and outputs. Use absolute paths outside the repos for data, plans and
outputs. The examples define shell variables where they are introduced.

```bash
EXPR=/absolute/path/to/expr
WORK=/absolute/path/to/reproduction
mkdir -p "$WORK"
run() { python -m reproduce.run native --expr "$EXPR" "$@"; }
sha() { python -m reproduce.run sha256 "$1"; }
pos_weight() {
  python -c 'import json,sys; print(json.load(open(sys.argv[1]))["class_mass"][sys.argv[2]]["pos_weight"])' "$1" "$2"
}
```

For original workers that require a source snapshot, choose a directory that
the workers can access.

```bash
python -m reproduce.run snapshot --expr "$EXPR" --output-root /path/to/shared/source-snapshots
# For these workers, use the snapshot path printed by the command.
EXPR=/path/to/printed/source-snapshot
SOURCE_SHA=$(sha "$EXPR/.stove-source-snapshot.json")
```

Initialize the original pinned submodules before creating the snapshot. Use
the original Git checkout path when creating another snapshot.

### Inputs shared by temporal and preference training

```bash
V6_PLAN=/path/to/m6.6-v6-run/control/training.plan.json
MUSE_EXPORTS=/path/to/M6.2_temporal_relevance_data
```

`V6_PLAN` is the original M6.6 V6 training plan that pins the train and
validation inventories reused by both stages. For the historical run, find
it under the original `STOVE_ARTIFACTS` directory at
`M6.6.4_relevance_training/results/v6_videomarathon_temporal_first_20261104/control/training.plan.json`.
`MUSE_EXPORTS` is the parent directory of the five original Muse export
directories. The [temporal guide](TEMPORAL.md) explains when the Hugging Face
range snapshot can supply the labels.

The full source replay depends on the original experiment checkout and its
authenticated experiment plans. The Puget Hub currently has archived category
and range tables. Final spatial and temporal training rosters and preference
labels require the original local artifacts or a separately supplied Hub
snapshot. The commands below keep that distinction because the category and
range tables do not encode the selected train/validation membership.

The cleaned video trainer accepts one unpadded example per rank. Use effective
batch 48 for the paper's temporal and preference recipes. On 24 GPUs use
two accumulation steps. Use the original trainers when matching their launch,
resumption, validation and checkpoint-selection behavior. The cleaned trainer
accepts prepared batches and can resume the pipeline from a selected spatial
or temporal model. Checkpoint epoch selection is a separate validation step.
