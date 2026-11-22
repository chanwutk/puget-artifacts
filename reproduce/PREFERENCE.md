# Preference fine-tuning

Use the [shared setup](README.md) and the [video roster format](TEMPORAL.md).
Start from the selected temporal checkpoint. Keep the trained spatial teacher
fixed while collecting verification evidence. Preserve the selected frame
indices, timestamps, and train/validation split.

## Preference labels

For localized questions the generator tests the first correct nested
temporal mask using padding of 2, 8, 32, 128, 512, 2048, or 8192 seconds.
Qwen sees the pairwise OR of the requested frame mask. Training retains the
requested frame mask. Nonlocalized replay keeps all frames. The spatial
generator tests global fine-patch budgets `0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0`.
It takes the smaller mask from the first adjacent correct pair and drops
examples that lack a qualifying pair.

Install the verifier dependency with `pip install -e '.[qwen]'`. The built-in
verifier uses pinned Qwen3.5-9B weights. It keeps the full
coarse tier at `m=2` and removes rejected fine patches before the vision
encoder. Provide `answer`, `choices`, and `duration_seconds` in the roster.
Use `question_with_choices` if the `question` field omits the rendered
options. By default the verifier uses SDPA. Pass
`--attention flash_attention_2` when FlashAttention 2 is installed.

To replay verified targets, use a roster containing `target_spatial` (cube
by flattened patch) and `target_frame_temporal` (one boolean per frame).

```bash
# Generate spatial and temporal mask targets verified by Qwen.
python -m reproduce.preferences --roster "$WORK/video-roster.jsonl" \
  --ranges "$WORK/ranges" --spatial-weights "$WORK/spatial" \
  --output "$WORK/preference.jsonl"
```

## Cache, train, and export

The batch preparation command caches the frozen vision prefix through block
six and the frozen text prefix through block 23. The trainer recomputes the
remaining frozen blocks and trains independent patch and frame BCEs.

```bash
# Prepare the training and validation splits separately.
for split in train validation; do
  # Cache the frozen tower prefixes and package the verified mask targets.
  python -m reproduce.batches preference --roster "$WORK/preference.jsonl" \
    --split "$split" --output "$WORK/preference-$split"
done

# Read the positive patch weight from the training batches.
SPATIAL_WEIGHT=$(pos_weight "$WORK/preference-train/batches.json" target_spatial)
# Read the positive frame weight from the training batches.
TEMPORAL_WEIGHT=$(pos_weight "$WORK/preference-train/batches.json" target_frame_temporal)
# Fine-tune both pruner paths from the selected temporal checkpoint.
torchrun --nproc-per-node=8 -m puget.training.train --stage 3 \
  --batches "$WORK/preference-train" --initial "$WORK/temporal" \
  --spatial-pos-weight "$SPATIAL_WEIGHT" --temporal-pos-weight "$TEMPORAL_WEIGHT" \
  --output "$WORK/preference-run"
# Record the combined spatial and temporal validation loss for each checkpoint.
python -m puget.training.validate --stage 3 --run "$WORK/preference-run" \
  --batches "$WORK/preference-validation" --initial "$WORK/temporal" \
  --spatial-pos-weight "$SPATIAL_WEIGHT" --temporal-pos-weight "$TEMPORAL_WEIGHT" \
  --output "$WORK/preference-validation.json"
```

Export a specific checkpoint by directory or select by the lowest held-out
combined loss, the mean of spatial and temporal BCE across validation questions.

```bash
# Export the specified preference checkpoint.
python -m reproduce.export temporal-pft --checkpoint /path/to/preference-run/checkpoint-N \
  --output "$WORK/preference-explicit"
# Export the checkpoint with the lowest combined validation loss.
python -m reproduce.export temporal-pft --best "$WORK/preference-validation.json" \
  --output "$WORK/temporal-pft"
```
