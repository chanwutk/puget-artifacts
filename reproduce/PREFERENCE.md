# Preference fine-tuning

Reproduce M6.13 V1L. Keep the inherited video-disjoint train and validation
populations and exact decoded frames from temporal pretraining. Initialize
training from the selected M6.11 original-Muse mean checkpoint. Use the
frozen M4.9 Stage 1 spatial teacher for generating spatial labels and the
original Qwen3.5-9B verifier with the full coarse tier at `m=2` for both sweeps.

## Temporal preference labels

For localized questions, test symmetric padding of the original Muse ranges
in physical seconds at `2, 8, 32, 128, 512, 2048, 8192`. The worker stops at
the first Qwen-correct candidate and reuses evidence when consecutive
candidates produce the same physical mask. Qwen sees the pairwise OR on fine
cubes. Supervision keeps the requested per-frame label. Replay examples keep
all frames. Use `V6_PLAN` and `MUSE_EXPORTS` from the
[shared setup](README.md#inputs-shared-by-temporal-and-preference-training) and
`SOURCE_SHA` from the source snapshot setup. Run these commands for both
`train` and `validation`, setting `SPLIT` accordingly.

```bash
SPLIT=train
PARTS=32
PAD_PLAN="$WORK/padding-$SPLIT.plan.json"
run padding-plan padding --input "$V6_PLAN" --input-sha256 "$(sha "$V6_PLAN")" \
  --muse-root "$MUSE_EXPORTS" --split "$SPLIT" --parts "$PARTS" \
  --source-manifest-sha256 "$SOURCE_SHA" \
  --output-dir "$WORK/padding-$SPLIT" --out "$PAD_PLAN"
# Run one CUDA worker for each part, from zero through PARTS minus one.
PART=0
run padding-verify --plan "$PAD_PLAN" --plan-sha256 "$(sha "$PAD_PLAN")" --part-id "$PART"
run padding-plan finalize-labels --input "$PAD_PLAN" \
  --input-sha256 "$(sha "$PAD_PLAN")" --out "$WORK/padding-$SPLIT.labels.json"
```

Use the resulting train and validation label files for the spatial phase.
`SOURCE_SHA` is the source snapshot manifest digest expected by the original
workers. If you have the historical M6.11 V1 Qwen-correct plan, you can also
pass it with `--temporal-plan` and `--temporal-plan-sha256`. The spatial sweep
only needs the selected temporal label bindings and original frozen teacher.

## Spatial preference labels

Sweep `0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0` as global top-k fractions of
fine cube patches. In grid order, take the smaller mask from the first
adjacent pair for which Qwen answers both correctly. Discard examples without
a correct adjacent pair. Temporal masking is disabled for this spatial sweep.

```bash
BUCKETS=272
TRAIN_LABELS="$WORK/padding-train.labels.json"
VAL_LABELS="$WORK/padding-validation.labels.json"
python -m reproduce.preference_plan --expr "$EXPR" \
  --train-labels "$TRAIN_LABELS" --train-labels-sha256 "$(sha "$TRAIN_LABELS")" \
  --validation-labels "$VAL_LABELS" --validation-labels-sha256 "$(sha "$VAL_LABELS")" \
  --output-root "$WORK/pref-plans" \
  --result-root "$WORK/pref-evidence" --source-manifest-sha256 "$SOURCE_SHA" \
  --buckets "$BUCKETS"
SPATIAL_PLAN="$WORK/pref-plans/spatial.plan.json"
# Run one CUDA worker per bucket, from zero through BUCKETS minus one.
PART=0
run spatial-preference-verify --plan "$SPATIAL_PLAN" \
  --plan-sha256 "$(sha "$SPATIAL_PLAN")" --part-id "$PART"
run preference-labels --plan "$SPATIAL_PLAN" --plan-sha256 "$(sha "$SPATIAL_PLAN")" \
  --output-root "$WORK/preference-labels"
```

The historical campaign reused authenticated M7.2 sweeps on identical
examples, frames and geometry. If those shards and the historical Qwen-correct plan are available, run
`spatial-preference-plan` with that plan and its checksum to reuse the
same evidence.
The scratch planner schedules every example through the original GPU worker.

## Train

Materialize the prefix-cache inputs and independent labels from the final
train and validation labels. Point the trainer at the cleaned Stage 2
checkpoint or omit `--initial` to initialize from the pinned Hub export.

```bash
LABELS="$WORK/preference-labels/train.labels.json"
python -m reproduce.batches preference --expr "$EXPR" --labels "$LABELS" \
  --sha256 "$(sha "$LABELS")" --split train --output "$WORK/preference-batches"

TEMPORAL_CHECKPOINT=/path/to/selected-temporal-checkpoint
torchrun --nproc-per-node=8 -m puget.training.train --stage 3 \
  --batches "$WORK/preference-batches" --initial "$TEMPORAL_CHECKPOINT" \
  --spatial-pos-weight "$(pos_weight "$WORK/preference-batches/batches.json" target_spatial)" \
  --temporal-pos-weight "$(pos_weight "$WORK/preference-batches/batches.json" target_frame_temporal)" \
  --gradient-accumulation 6 --output "$WORK/preference-trained"
```

Read the independent positive weights from the retained training subset in
`preference-batches/batches.json`. The trainer runs the remaining frozen
tower blocks, trains the two score paths independently, and averages the two
BCEs. The temporal gradient stops at the input from the spatial path.
The spatial/temporal peak LRs are `5e-7` and `1e-6` with five epochs and
10% warmup.

## Select and export the checkpoint

Choose the checkpoint with the lowest held-out combined loss across all
validation questions. Combined loss is the mean of the spatial and temporal
BCEs. Compare completed validation epochs and break an exact tie by choosing
the earlier epoch.

Replace the example paths with your checkout and native run paths. The
`validation_results/` directory contains the completed `epoch_*.json` files
for that run. For a specific checkpoint, copy
`metadata.checkpoint_model_sha256` from that checkpoint's validation result
in place of `MODEL_SHA256_FROM_VALIDATION`.

```bash
# Export a specific checkpoint.
python -m reproduce.export preference --expr /path/to/expr \
  --checkpoint /path/to/preference-run/checkpoint-N \
  --checkpoint-sha256 MODEL_SHA256_FROM_VALIDATION \
  --output /path/to/exports/preference-explicit

# Export the checkpoint with the lowest combined validation loss.
python -m reproduce.export preference --expr /path/to/expr \
  --best /path/to/preference-run/validation_results \
  --plan /path/to/preference-training.plan.json \
  --output /path/to/exports/preference-best
```
