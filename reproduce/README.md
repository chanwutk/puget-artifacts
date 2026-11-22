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
and the individual experiment environments in that checkout. Set `EXPR` and
`WORK` to absolute paths. Put datasets, plans and outputs outside both repos.

```bash
export EXPR=/absolute/path/to/expr
export WORK=/absolute/path/to/reproduction
mkdir -p "$WORK"
run() { python -m reproduce.run native --expr "$EXPR" "$@"; }
sha() { python -m reproduce.run sha256 "$1"; }
```

For original workers that require a published source snapshot, run
`python -m reproduce.run snapshot --expr "$EXPR" --output-root "$SHARED_SOURCE_ROOT"`.
Use its printed path as `EXPR` for those workers and the printed digest as
`SOURCE_SHA` in their plans. Use the Git checkout for preparing source
snapshots. Initialize the original pinned submodules first.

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
