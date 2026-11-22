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

The builder uses the 49,704 accepted video-dependent range rows and fills
the paper's combined question count with 29,569 LLaVA replay questions.
It takes `other_temporal` first and hash-ranks the remaining replay
candidates. Pass `--spatial-count` to supply a different replay count.
The split groups questions by video identity and targets 4,475 validation
questions.

This is a fresh reconstruction. The core snapshot omits the old Qwen
filtering, benchmark exclusions, frame clocks, and VideoMarathon route
categories. The reconstruction uses range targets for every accepted
VideoMarathon row, including 157 that had nonlocalized routes.

## Stage videos

Use your train and validation roster to download the selected videos from
LLaVA-Video-178K and VideoMarathon. To use the reconstructed membership,
join it with the source question text and add frame metadata from the
local videos before preparing training batches.

```bash
# Install Decord for video decoding.
pip install -e '.[video]'
# Point to the roster of selected questions and frames.
VIDEO_ROSTER=/path/to/selected-video-roster.jsonl
# Download the referenced videos and write the roster with local video paths.
python -m reproduce.media --roster "$VIDEO_ROSTER" --media "$WORK/videos" \
  --output "$WORK/video-roster.jsonl"
```

Each roster entry needs `sample_id` matching the label record, `split`
(`train` or `validation`), `question`, `frame_indices`, `timestamps` in
seconds, and `grid` as `[height, width]` in patches. Use complete frame
pairs. Set `source.repo` to `lmms-lab/LLaVA-Video-178K` or
`GarrickAI/VideoMarathon` and `source.file` to the path in that repository.
For an archived video, set `source.member` to its path inside the tar.
Use a local `video` path for clips sourced separately, including VideoMarathon
clips outside that repository. Keep each physical video in one split. Set
`localized: false` for replay examples that use all-positive frame targets.

If you generate your own Muse labels, put each question's accepted intervals
in the corresponding entry of `$WORK/video-roster.jsonl` under `ranges` as
a list of objects with `start_seconds` and `end_seconds`. Batch preparation
uses inline ranges when present. Omit `--ranges "$WORK/ranges"` if you
supply all localized labels this way.

## Cache and train

```bash
# Prepare and cache each split separately.
for split in train validation; do
  # Package sampled frames, question tokens, and projected range targets.
  python -m reproduce.batches raw --roster "$WORK/video-roster.jsonl" \
    --ranges "$WORK/ranges" --split "$split" --output "$WORK/temporal-raw-$split"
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
