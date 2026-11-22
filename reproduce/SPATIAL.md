# Spatial pretraining

The published checkpoint uses base SigLIP2 NaFlex vision, SO400M SigLIP2 text
and the `text_so400m` Stage 1 head. All model tower weights stay frozen
during this stage.

## Source data and labels

Place these licensed source releases under `$SEG` and set `PUGET_DATASETS=$SEG`
and `STOVE_DATASETS=$SEG` for the cleaned and original tools respectively.
Use COCO 2017 train/validation images and instance annotations, LVIS v1 train
and validation annotations over the COCO images, Cityscapes
`leftImg8bit` and `gtFine` train and validation, and BDD100K 10K semantic
segmentation. See `exprs/M4.0_pruner_pretrain_data/REPRODUCE.md` in the
experiment checkout for source digests and the canonical builder environment.

```bash
SEG=/path/to/segmentation-datasets
export PUGET_DATASETS="$SEG" STOVE_DATASETS="$SEG"
python -m nltk.downloader wordnet
python -m puget.data.spatial.cli download-bdd100k --target "$SEG/bdd100k"
python -m puget.data.spatial.cli inventory --search-root "$SEG" --output "$WORK/spatial-inventory.json"
```

**Generate from scratch.** Rebuild the exact corpus recipe with 500,000 training
and 50,000 validation prompts. The corpus builder implements the original
prompt sampling, hard negatives, segmentation projection and dual native NaFlex
views. Use the original builder and environment in the receipt when comparing
the exact canonical manifest byte digest.

```bash
python -m puget.data.spatial.build_neighbors --search-root "$SEG" --output "$WORK/neighbors.json"
python -m puget.data.spatial.cli build --search-root "$SEG" \
  --neighbors "$WORK/neighbors.json" --required-schema m4.0-corpus-v5 \
  --output "$WORK/corpus"
run spatial-roster --corpus-root "$WORK/corpus" --output-root "$WORK/spatial-roster"
```

**Replay a recorded roster.** Use the native `manifest.json`, `train.parquet`
and `val.parquet`. Both Parquets already contain the generated binary patch
labels and repeat counts. The cache and training tools authenticate the roster
and use those labels directly. For a byte-level label regeneration check,
rebuild the native corpus as above and run `spatial-roster` with the recorded
roster as its output root. The builder checks the recorded corpus identity.
A selection-only roster format would need separate source-mask reconstruction.
No such snapshot is currently hosted in Puget.

```bash
python -m reproduce.run download spatial-roster "$WORK/spatial-roster" \
  --repo OWNER/ROSTER_DATASET --revision DATASET_COMMIT_SHA
```

## Cache and train

For the train and validation splits, run `spatial-cache plan`, run all its GPU
`worker` parts, then run `finish`. The vision cache uses design `base` and
the text cache uses `text_so400m`. Use the `sha256` field inside the roster
manifest for `--roster-sha256`. The examples below show the training vision
cache. Use `text_so400m`/24 parts for training text, `base`/16 for validation
vision and `text_so400m`/4 for validation text. Set `CACHE` separately for
each kind and split and prefetch the frozen models at their pinned revisions.

```bash
ROSTER="$WORK/spatial-roster"
ROSTER_SHA=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha256"])' "$ROSTER/manifest.json")
SO400M=cc24074f717b612951c2dead130904ab9b65a81e
CACHE="$WORK/train-vision"
run spatial-cache plan --roster-root "$ROSTER" --roster-sha256 "$ROSTER_SHA" \
  --output-root "$CACHE" --design-name base --kind vision --split train \
  --worker-count 96 --so400m-revision "$SO400M"
# Run one worker per part ID, from 0 through 95.
PART=0
run spatial-cache worker --roster-root "$ROSTER" --roster-sha256 "$ROSTER_SHA" \
  --cache-root "$CACHE" --design-name base --part-id "$PART" \
  --so400m-revision "$SO400M" --log-file "$CACHE/worker-${PART}.log"
run spatial-cache finish --cache-root "$CACHE" --log-file "$CACHE/finish.log"
```

Follow `exprs/M4.9.4_pretraining/README.md` for the draft plan and microbatch
calibration. Use `run spatial-plan` with `--design-name text_so400m`,
`--world-size 16`, the roster manifest, training vision/text completions and
the three contract paths. Use `run spatial-calibrate` for the real GPU
calibration. Build the validation plan from the validation caches with
`run spatial-validation-plan`. Launch the original Stage 1 trainer and AP
watcher using the plan/authenticated source commands in
`exprs/M4.9.5_validation/README.md`.

```bash
PLAN=/path/to/final-spatial-training.plan.json
PLAN_SHA=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha256"])' "$PLAN")
run spatial-train --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --stage 1 --output-root "$WORK/spatial-native"
```

The original recipe uses effective batch 256, a twenty-epoch cosine horizon,
5% warmup and held-out macro-AP patience three.

The cleaned trainer can also consume the authenticated roster and tower
caches through the prepared-batch adapter. This convenience path writes one
file per logical training sample and uses different batching from the exact
original worker. Use its training-only positive weight from
`spatial-batches/batches.json`.

```bash
python -m reproduce.batches spatial --expr "$EXPR" --plan "$PLAN" \
  --plan-sha256 "$PLAN_SHA" --split train --output "$WORK/spatial-batches"
torchrun --nproc-per-node=8 -m puget.training.train --stage 1 \
  --batches "$WORK/spatial-batches" --spatial-pos-weight "$(pos_weight "$WORK/spatial-batches/batches.json" target_spatial)" \
  --gradient-accumulation 32 --output "$WORK/spatial-trained"
```

## Select and export the checkpoint

Choose the checkpoint with the highest held-out patch macro-AP among completed
validation epochs. Break an exact tie by choosing the earlier epoch. For a
checkpoint produced by the cleaned trainer, pass the selected directory to
Stage 2 with `--initial /path/to/selected-spatial-checkpoint`.

The AP watcher writes `stage1/selection.json` under the native training run
directory. Replace the example paths with your checkout and run paths. The
exporter creates a `spatial/` subdirectory under the output path.

```bash
# Export a specific checkpoint.
python -m reproduce.export spatial --expr /path/to/expr \
  --checkpoint /path/to/spatial-run/stage1/epoch_007 \
  --output /path/to/exports/explicit

# Export the checkpoint with the highest validation AP.
python -m reproduce.export spatial --expr /path/to/expr \
  --best /path/to/spatial-run/stage1/selection.json \
  --output /path/to/exports/best
```
