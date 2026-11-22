# Temporal pretraining

Use the [shared setup](README.md) and the spatial checkpoint exported to
`$WORK/spatial`.

## Download labels and videos

Batch preparation reads accepted Muse ranges from the core snapshot.

```bash
# Download the published question categories.
python -m reproduce.run download categories "$WORK/categories"
# Download the core Muse labels used to build training targets.
python -m reproduce.run download ranges "$WORK/ranges"
```

## Rebuild question membership

If you need a fresh split, rebuild membership with the published categories,
accepted ranges, and LLaVA question files.

```bash
# Download the pinned LLaVA-Video-178K question files.
python -m reproduce.run download llava-qa "$WORK/llava-qa"
# Select labeled and replay questions, then assign a split by video.
python -m reproduce.roster --ranges "$WORK/ranges" --categories "$WORK/categories" \
  --llava-qa "$WORK/llava-qa" --output "$WORK/selected-video-questions.jsonl"
```

## Stage videos

Place the local LLaVA-Video-178K and VideoMarathon videos under the two
roots below, using the relative paths in the selected roster's `video_id`
field. The staging command keeps the selected questions and splits and adds
question text, local video paths, and sampled frame indices and timestamps.

```bash
# Install Decord for video decoding.
pip install -e '.[video]'
# Download the pinned VideoMarathon question files.
python -m reproduce.run download videomarathon-qa "$WORK/videomarathon-qa"
# Set the root of the extracted LLaVA-Video-178K videos.
LLAVA_VIDEOS=/path/to/llava-videos
# Set the root of the VideoMarathon videos.
VIDEOMARATHON_VIDEOS=/path/to/videomarathon-videos
# Add question text and frame metadata to the selected roster.
python -m reproduce.media --roster "$WORK/selected-video-questions.jsonl" \
  --llava-qa "$WORK/llava-qa" --llava-videos "$LLAVA_VIDEOS" \
  --videomarathon-qa "$WORK/videomarathon-qa/data/train-00000-of-00001.parquet" \
  --videomarathon-videos "$VIDEOMARATHON_VIDEOS" --output "$WORK/video-roster.jsonl"
# Use the roster with the published Muse ranges for training.
VIDEO_ROSTER="$WORK/video-roster.jsonl"
```

## Optional Muse distillation

With a Muse API key, `ffmpeg`, and `ffprobe`, you can generate fresh ranges
for the selected questions. The resulting roster keeps accepted
distillations and spatial replay rows in their assigned splits.

```bash
# Point to the file containing the Muse API key.
MUSE_KEY_FILE=/path/to/muse-api-key.txt
# Distill and verify fresh evidence ranges on the selected local videos.
python -m reproduce.temporal_data distill --input "$WORK/video-roster.jsonl" \
  --api-key-file "$MUSE_KEY_FILE" --accepted-only --output "$WORK/muse-video-roster.jsonl"
# Use the roster with the newly accepted ranges for training.
VIDEO_ROSTER="$WORK/muse-video-roster.jsonl"
```

## Cache and train

```bash
# Prepare and cache each split separately.
for split in train validation; do
  # Package sampled frames, question tokens, and projected range targets.
  python -m reproduce.batches raw --roster "$VIDEO_ROSTER" \
    --split "$split" --output "$WORK/temporal-raw-$split"
  # Cache the frozen vision and text tower features.
  python -m puget.training.cache_temporal --initial "$WORK/spatial" \
    --batches "$WORK/temporal-raw-$split" --output "$WORK/temporal-towers-$split"
done

# Read the positive frame weight from the training batches.
TEMPORAL_WEIGHT=$(pos_weight "$WORK/temporal-raw-train/batches.json" target_frame_muse)
# Train the temporal pruner from the spatial export using cached features.
torchrun --nproc-per-node=8 -m puget.training.train --stage 2 \
  --temporal-input towers --batches "$WORK/temporal-towers-train" \
  --initial "$WORK/spatial" --temporal-pos-weight "$TEMPORAL_WEIGHT" \
  --output "$WORK/temporal-run"
# Record held-out frame loss for each saved checkpoint.
python -m puget.training.validate --stage 2 --run "$WORK/temporal-run" \
  --temporal-input towers --batches "$WORK/temporal-towers-validation" \
  --initial "$WORK/spatial" --temporal-pos-weight "$TEMPORAL_WEIGHT" \
  --output "$WORK/temporal-validation.json"
```

To run with live towers, skip caching and use `--temporal-input raw` and
the raw batch directories for training and validation.

Export a specific checkpoint by directory or select by the lowest held-out
frame BCE across all validation questions.

```bash
# Export the specified temporal checkpoint.
python -m reproduce.export temporal --checkpoint /path/to/temporal-run/checkpoint-N \
  --output "$WORK/temporal-explicit"
# Export the checkpoint with the lowest validation frame loss.
python -m reproduce.export temporal --best "$WORK/temporal-validation.json" \
  --output "$WORK/temporal"
```
