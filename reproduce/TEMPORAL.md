# Temporal pretraining

The published model is M6.11 V1, original-Muse targets, mean spatial frame
summaries, five epochs and peak LR `1e-5`. Initialize from the selected
spatial pretraining checkpoint. The spatial scoring path and both towers
remain frozen. Train against the original requested per-frame targets from
Muse, using outward projection onto the recorded frame clock. The inherited
nonlocalized examples have all-positive frame targets.

## Sources and routing

```bash
python -m reproduce.run download llava-qa "$WORK/llava-qa"
python -m reproduce.run download videomarathon-qa "$WORK/videomarathon-qa"
python -m reproduce.run download categories "$WORK/categories"
python -m reproduce.replay categories "$WORK/categories" > "$WORK/categories.jsonl"
```

For fresh routing, run the original M4.3 router on a JSONL of source
questions with `sample_id`, `question` and an optional video grouping key.
The published routes use the original Muse model and max reasoning.

```bash
QUESTIONS=/path/to/router-input.jsonl
MUSE_KEYS=/path/to/muse-api-keys.txt
run question-types --input "$QUESTIONS" --output-dir "$WORK/m43" \
  --api-key-file "$MUSE_KEYS" --key-count 1 --reasoning-effort max
cp "$WORK/m43/routes.jsonl" "$WORK/routes.jsonl"
```

To skip routing and still run fresh distillation, use the full category
archive, which has timestamp anchors and the question digests. Supply the
identical original input question texts.

```bash
QUESTIONS=/path/to/router-input.jsonl
python -m reproduce.run download categories-full "$WORK/categories-full"
python -m reproduce.replay categories "$WORK/categories-full" \
  --questions "$QUESTIONS" > "$WORK/routes.jsonl"
```

## Distill candidate ranges and select the final roster

**Replay the distilled ranges.**

```bash
python -m reproduce.run download ranges "$WORK/ranges"
python -m reproduce.replay ranges "$WORK/ranges" > "$WORK/video-dependent-ranges.jsonl"
```

The replay includes accepted V2 ranges and filters accepted legacy LLaVA
questions that Muse could answer without the video. The archived Parquet
also retains sample IDs, source references and outcome fields.

**Distill from scratch.** Use the V2 runner and its checked-in prompt bundle
with access to Muse. The LLaVA pass uses the original category tiers and visits
the eligible temporal questions. The VideoMarathon campaign used four
source-specific passes. The local/archive passes prioritize longer source
videos per kind, after excluding earlier passes. Follow
`build_videomarathon_input.py --help` for its mirror, HPC and panda modes.
Use the original source lists, removal lists and metadata from the receipts
in `exprs/M6.2_temporal_relevance_data/HF_DATASETS.md`. Set `MUSE_EXPORTS`
as in the [shared setup](README.md#inputs-shared-by-temporal-and-preference-training).
The HPC example takes source metadata, an earlier VideoMarathon selection
to exclude, and the router output for the selected questions.

```bash
MUSE_KEYS=/path/to/muse-api-keys.txt
LEGACY_ROUTES=/path/to/legacy-llava-routes.jsonl
VIDEO_SOURCES=/path/to/videomarathon-hpc-sources.json
PRIOR_INPUT=/path/to/prior-videomarathon-input.jsonl
VM_ROUTES=/path/to/videomarathon-routes.jsonl
# Use an empty LEGACY_ROUTES file to generate all first-turn MCQA rows.
run question-input --qa-dir "$WORK/llava-qa" --routed "$LEGACY_ROUTES" --output "$WORK/llava-mcqa.jsonl"
run llava-select --run-dir "$WORK/llava-muse" --input "$WORK/llava-mcqa.jsonl" \
  --routes "$WORK/routes.jsonl" --api-key-file "$MUSE_KEYS" \
  --key-count 1 --processes 8 --workers-per-key 8 --tiers temporal
run videomarathon-select --source hpc \
  --parquet "$WORK/videomarathon-qa/data/train-00000-of-00001.parquet" \
  --hpc-sources "$VIDEO_SOURCES" --exclude-input "$PRIOR_INPUT" --output "$WORK/vm-hpc.jsonl"
run videomarathon-distill --run-dir "$WORK/vm-muse" --input "$WORK/vm-hpc.jsonl" \
  --routes "$VM_ROUTES" --api-key-file "$MUSE_KEYS" --key-count 1 \
  --processes 8 --workers-per-key 8
run distillation-export --run-dir "$WORK/llava-muse" \
  --output-dir "$MUSE_EXPORTS/export_v2_20261024_final"
```

For a prepared single part, pass its manifest and routes directly:

```bash
run distill --manifest /path/to/part-manifest.jsonl --routes /path/to/part-routes.jsonl \
  --output-dir "$WORK/muse-part" --api-key-file "$MUSE_KEYS" --key-count 1 --processes 8
```
 Export the four VideoMarathon passes under their original directory names
listed in `HF_DATASETS.md`. Keep the independent exports separate. The
historical early LLaVA parts used an older prompt bundle. The Hub archive
preserves their actual results.

**Select the training rows.** The distillation candidate set is upstream of
the final roster. The published run inherits the M6.6 V6 half-resolution
inventory with exact frame indices, split, and nonlocalized replay rows.
Its LLaVA roster joins accepted ranges, M4.3 routes, M7.2 dense Qwen checks and
benchmark exclusions through `run llava-roster`, `run temporal-roster` and
the original label/inventory workflow. The M6.6 V6 branch adds the four
VideoMarathon exports with their own media resolution, eligibility and
video-disjoint split logic. See `exprs/M6.6/PLAN.md` and
`exprs/M6.3.2_relevance_roster/build_roster.py --help` for the native plan
dependencies, including earlier Qwen completions and source exports. The
published roster cannot be reconstructed from the two Hub core tables alone.

To use a recorded roster, obtain the authenticated V1 mean training plan and
its underlying train and validation inventories. A Hub copy can be retrieved
with `python -m reproduce.run download temporal-roster "$WORK/roster" --repo
OWNER/ROSTER_DATASET --revision DATASET_COMMIT_SHA`. Give the
raw-input adapter `--inventory` to use a relocated inventory with the exact
digest recorded in the plan. Original GPU workers still use the recorded
directory layout.
The original plan is identified in `exprs/M6.11/results_config.yaml` as
`v1_muse_mean_lr1e5`. To make a training plan from the native V6 parent and
the five original Muse export directories, use `V6_PLAN` and `MUSE_EXPORTS`
from the [shared setup](README.md#inputs-shared-by-temporal-and-preference-training):

```bash
run temporal-plan --pooling mean --parent-plan "$V6_PLAN" \
  --parent-plan-sha256 "$(sha "$V6_PLAN")" --muse-root "$MUSE_EXPORTS" \
  --output-dir "$WORK/temporal-native" --out "$WORK/temporal.plan.json"
```

Include the experiment source snapshot and its digest when generating a plan
for the original distributed GPU trainer. The cleaned replay command only
needs the plan's authenticated data references. With a recorded V1 plan,
`--ranges` below bypasses the original Muse export directories.

## Stage only selected videos

Download the QA files first. For the pinned split, supply a JSON mapping from
the archived paths in its inventory to either an absolute local path or a
Hub reference such as
`{"repo":"lmms-lab/LLaVA-Video-178K","file":"0_30_s_academic_v0_1/archive.tar.gz"}`.
Use the actual archive name from the locator and map its recorded
`archive_index_path` to the original local index. The same form works for loose
files at the pinned `GarrickAI/VideoMarathon` revision. Supply the authorized
local files for Ego4D, ActivityNet and compact VideoMarathon copies. For
Panda-10M, make the required local videos available from the original zip
parts. When an original path already exists, it can be used directly.

The inventory path and digest come from the plan's `data` entry for training
or `validation_data` for validation. For training:

```bash
PLAN="$WORK/temporal.plan.json"
TRAIN_INVENTORY=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["data"]["path"])' "$PLAN")
TRAIN_INVENTORY_SHA=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["data"]["sha256"])' "$PLAN")
LOCATIONS=/path/to/media-locations.json
python -m reproduce.media --inventory "$TRAIN_INVENTORY" \
  --inventory-sha256 "$TRAIN_INVENTORY_SHA" --locations "$LOCATIONS" \
  --output "$WORK/media-train"
```

Each loose file is fetched individually. LLaVA files are bundled as
compressed tars, so the needed archives are downloaded and only the selected
members are extracted. Media staging checks the recorded byte identities.
Files encoded differently from the recorded copies cannot substitute for
those exact inputs.

## Train with raw inputs or a complete tower cache

Run the following for train and validation separately. This uses recorded
decoder identities, indices, resize geometry, prompts, timestamps and
splits. Omit `--ranges` to read the original Muse exports bound by the plan.
Omit `--media-map` if recorded media paths are mounted unchanged.

```bash
PLAN="$WORK/temporal.plan.json"
python -m reproduce.batches raw --expr "$EXPR" --plan "$PLAN" \
  --plan-sha256 "$(sha "$PLAN")" --split train --ranges "$WORK/ranges" \
  --media-map "$WORK/media-train/paths.json" --output "$WORK/temporal-raw"

SPATIAL_CHECKPOINT=/path/to/selected-spatial-checkpoint
python -m puget.training.cache_temporal --initial "$SPATIAL_CHECKPOINT" \
  --batches "$WORK/temporal-raw" --output "$WORK/temporal-towers"
```

The cache includes the full output of the eight executed NaFlex vision blocks
and complete SO400M text encoder, including its final normalization. With
`raw`, training reruns both towers. With `towers`, it runs only the spatial
summary and temporal paths. Use the training-only `target_frame_muse`
positive weight from `temporal-raw/batches.json`.

```bash
# Use raw and temporal-raw for live towers, or towers and temporal-towers.
torchrun --nproc-per-node=8 -m puget.training.train --stage 2 \
  --temporal-input towers --batches "$WORK/temporal-towers" \
  --initial "$SPATIAL_CHECKPOINT" --temporal-pos-weight "$(pos_weight "$WORK/temporal-raw/batches.json" target_frame_muse)" \
  --gradient-accumulation 6 --output "$WORK/temporal-trained"
```

To reuse an authenticated original-Muse summary cache, use
`python -m reproduce.batches summaries` with the original-Muse cached plan
and `--temporal-input summaries` in training. The historical run instead
read authenticated frozen prefix caches. Its worker is `run temporal-train
--plan "$PLAN" --plan-sha256 "$(sha "$PLAN")"` with the original distributed
launch and validation setup from `exprs/M6.11/PLAN.md`.

## Select and export the checkpoint

Choose the checkpoint with the lowest held-out frame BCE across all validation
questions. Compare completed validation epochs and break an exact tie by
choosing the earlier epoch. Use the selected cleaned Trainer checkpoint as
`TEMPORAL_CHECKPOINT` for preference fine-tuning.

Replace the example paths with your checkout and native run paths. The
`validation_results/` directory contains the completed `epoch_*.json` files
for that run. For a specific checkpoint, copy
`metadata.checkpoint_model_sha256` from that checkpoint's validation result
in place of `MODEL_SHA256_FROM_VALIDATION`.

```bash
# Export a specific checkpoint.
python -m reproduce.export temporal --expr /path/to/expr \
  --checkpoint /path/to/temporal-run/checkpoint-N \
  --checkpoint-sha256 MODEL_SHA256_FROM_VALIDATION \
  --output /path/to/exports/temporal-explicit

# Export the checkpoint with the lowest frame BCE.
python -m reproduce.export temporal --expr /path/to/expr \
  --best /path/to/temporal-run/validation_results \
  --plan /path/to/temporal-training.plan.json \
  --output /path/to/exports/temporal-best
```
