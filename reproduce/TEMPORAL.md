# Temporal pretraining

Use the [shared setup](README.md). The temporal path trains with the spatial
path and both towers frozen. Training uses original Muse range targets
projected outward onto the recorded frame clock. Nonlocalized replay uses
all-positive frame targets.

## Source data and labels

The pinned dataset commands download LLaVA-Video-178K and VideoMarathon
question files and the Puget category and range snapshots. Use the archived
question categories and accepted Muse intervals to reproduce the targets.

```bash
python -m reproduce.run download llava-qa "$WORK/llava-qa"
python -m reproduce.run download videomarathon-qa "$WORK/videomarathon-qa"
python -m reproduce.run download categories "$WORK/categories"
python -m reproduce.replay categories "$WORK/categories" > "$WORK/categories.jsonl"
python -m reproduce.run download ranges "$WORK/ranges"
python -m reproduce.replay ranges "$WORK/ranges" > "$WORK/accepted-ranges.jsonl"
```

The ranges snapshot supplies the labels. Supply the selected train and
validation video membership separately. Each portable roster line contains:

| Field | Value |
| --- | --- |
| `sample_id` | Question ID matching the archived range table |
| `split` | `train` or `validation` |
| `video`, `frame_indices` | Local video and exact sampled source indices |
| `frames` | Optional uint8 RGB `.npy` of the sampled frames instead of a video and indices |
| `timestamps` | Ordered decoded timestamps in seconds, one per frame, with complete pairs |
| `grid` | Fine patch grid height and width |
| `question` | Text supplied to the pruner |
| `localized` | Whether to use range targets. Defaults to true |
| `ranges` | Optional inline evidence ranges with `start_seconds` and `end_seconds` |

Keep physical videos on one side of the split. The exact paper membership
also requires the selected roster and is not encoded in the category and
range datasets. If you have newly distilled ranges, place them inline and
omit the snapshot argument.

For compressed video decoding install the optional Decord dependency with
`pip install -e '.[video]'`. To fetch only selected files, put a `source`
object in each roster line with `repo` and `file`. Include `member` for a
video inside a tar archive and `sha256` when you have the recorded file
digest. The media command fetches selected loose files or extracts selected
members from the required archives on the pinned Hub revisions.

```bash
VIDEO_ROSTER=/path/to/selected-video-roster.jsonl
python -m reproduce.media --roster "$VIDEO_ROSTER" --media "$WORK/videos" \\
  --output "$WORK/video-roster.jsonl"
```

## Generate fresh Muse labels

The distillation runner uses the packaged question-only router and
localization prompts. Use the downloaded QA files and a media index to build the source-question
JSONL. The media index maps source video IDs to a local `video` path or
`source` locator and optional `duration_seconds` metadata. It also controls
which VideoMarathon videos are available for selection. The selection
command expects `sample_id`, `question`, and `dataset` per row. It keeps
localized temporal LLaVA candidates and selects the longest VideoMarathon
candidates per `kind` or temporal category. Stage the chosen videos with the
media command. For distillation, each row also needs its local `video`,
`choices` (option label to text), and `answer` (the correct option label).
Supply `question_with_choices` when you have the exact teacher prompt text.

```bash
MEDIA_INDEX=/path/to/source-video-index.json
CANDIDATES="$WORK/source-questions.jsonl"
python -m reproduce.queries --llava "$WORK/llava-qa" --media-index "$MEDIA_INDEX" \
  --videomarathon "$WORK/videomarathon-qa/data/train-00000-of-00001.parquet" --output "$CANDIDATES"
MUSE_KEY_FILE=/path/to/muse-api-key.txt
python -m reproduce.temporal_data classify --input "$CANDIDATES" \
  --api-key-file "$MUSE_KEY_FILE" --output "$WORK/question-routes.jsonl"
python -m reproduce.temporal_data select --input "$CANDIDATES" \
  --routes "$WORK/question-routes.jsonl" --per-kind 5000 --output "$WORK/selected-questions.jsonl"
python -m reproduce.media --roster "$WORK/selected-questions.jsonl" \
  --media "$WORK/videos" --output "$WORK/selected-local.jsonl"
python -m reproduce.temporal_data distill --input "$WORK/selected-local.jsonl" \
  --api-key-file "$MUSE_KEY_FILE" --output "$WORK/distilled.jsonl"
```

Fresh calls require access to the Muse endpoint and local `ffmpeg` and
`ffprobe`. To skip classification, use the archived categories as
`--routes`. Use the full category snapshot to replay timestamp anchors.
Accepted distillation rows contain `ranges` for the selected-question
roster. The candidate selection step does not finalize the paper split.

## Cache and train

Generate separate batches for training and validation. These commands use
the staged roster and the recorded Hugging Face range labels. For an
already-local roster, pass it directly to `--roster`.

```bash
for split in train validation; do
  python -m reproduce.batches raw --roster "$WORK/video-roster.jsonl" \\
    --ranges "$WORK/ranges" --split "$split" --output "$WORK/temporal-raw-$split"
  python -m puget.training.cache_temporal --initial "$WORK/spatial" \\
    --batches "$WORK/temporal-raw-$split" --output "$WORK/temporal-towers-$split"
done

TEMPORAL_WEIGHT=$(pos_weight "$WORK/temporal-raw-train/batches.json" target_frame_muse)
torchrun --nproc-per-node=8 -m puget.training.train --stage 2 \\
  --temporal-input towers --batches "$WORK/temporal-towers-train" \\
  --initial "$WORK/spatial" --temporal-pos-weight "$TEMPORAL_WEIGHT" \\
  --gradient-accumulation 6 --output "$WORK/temporal-run"
python -m reproduce.validate --stage 2 --run "$WORK/temporal-run" \\
  --temporal-input towers --batches "$WORK/temporal-towers-validation" \\
  --initial "$WORK/spatial" --temporal-pos-weight "$TEMPORAL_WEIGHT" \\
  --output "$WORK/temporal-validation.json"
```

Use `--temporal-input raw` and the raw batch directories to train and
validate with live towers. The complete frozen tower cache includes the
eight executed NaFlex vision blocks and all SO400M text blocks.

Export a specific checkpoint by directory or select by the lowest held-out
frame BCE across all validation questions.

```bash
python -m reproduce.export temporal --checkpoint /path/to/temporal-run/checkpoint-N \\
  --output "$WORK/temporal-explicit"
python -m reproduce.export temporal --best "$WORK/temporal-validation.json" \\
  --output "$WORK/temporal"
```
