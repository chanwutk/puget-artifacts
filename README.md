# Puget: A Spatiotemporal-Relevance Patch Pruner for High-Throughput Video LLMs

Local release candidate. Review the code, checkpoints, prompts, and data permissions before distribution. The Hub repositories below require authorized access.

## Install

Use Python 3.12 and a PyTorch 2.12 runtime suitable for your accelerator. From this checkout:

```bash
pip install -e .
```

## One pruner, three checkpoints

The pruner architecture lives in `puget.model`. Its SigLIP encoders are in
`towers/_vision.py` and `towers/_text.py`, the scoring paths are in `spatial` and `temporal`, and shared prompt
attention and tensor contracts are in `common`. Input preprocessing is in `model/_preprocess.py`. All three checkpoints use the same spatial path. The first trains and runs only that path. The second trains the temporal path with the spatial path frozen, and the third fine-tunes both. During joint inference, Puget averages each branch's logits across a pair of adjacent frames, then multiplies the spatial and temporal probabilities. The paths have
separate scoring heads. The temporal path reads spatial frame summaries.

| Stage | Checkpoint |
| --- | --- |
| Spatial pretraining | M4.9 Text SO400M, epoch 13 |
| Temporal pretraining | M6.11 V1 original-Muse mean, epoch 4 |
| Preference fine-tuning | M6.13 V1L, epoch 4 |

Load the matching Puget weights and tokenizer with
`from puget.checkpoints import load_pruner`. For example:

```python
from puget.checkpoints import load_pruner

pruner, tokenizer = load_pruner("temporal-pft", device="cuda")
```

Use `spatial`, `temporal`, or `temporal-pft`. The loader accepts the pinned
Hub weights or a local Puget export with `local_dir`.

`PugetPruner` accepts a `TemporalPrunerBatch` of NaFlex input
patches, masks, native grid shapes, chunked question tokens, and decoded frame
timestamps. It returns raw scores and validity masks on the two-frame cube grid.
The loader runs CUDA scoring under BF16 autocast. Build the
batch on CPU, then call `batch.to("cuda")` to check the patch mask before
transfer. Temporal scoring requires unpadded frames and patches. The
spatial-only scorer keeps prompt queries across bounded 512-frame vision
chunks, across frames. The paper's sparse Qwen encoder and
evaluation runner are in `eval/`.

The core model uses PyTorch attention. The loader and training CLI
apply the paper's FlashAttention policy to unmasked calls. Set
`PUGET_ENFORCE_FA=0` to let PyTorch select the backend for those entry points.
Stages 2 and 3 apply activation checkpointing to the trainable layers and
validate unpadded inputs in the CPU collator. Stage 2 supports live towers,
complete frozen tower outputs, or cached frame summaries. Stage 3 reads the frozen vision and text prefixes,
runs the final two vision blocks before the BF16 boundary, and shares the
final text states across both paths. CUDA training uses BF16, TF32, and
fused AdamW. The stage 3 pruner wrapper is in
`training/_preference.py`.

## Reproduce the benchmark results

Use the scripts under `datasets/` to download and extract MVBench, VideoMME,
LongVideoBench, and HLVid into a shared `HF_HOME`. The
[Figure 4 eval guide](reproduce/FIGURE4.md) has the download and extraction
commands, cache layout, sweep settings, and accuracy and TTFT aggregation.

## Reproduce the training pipeline

See the [reproduction guides](reproduce/README.md) for dataset setup, generation
and replay, frozen tower caches, Qwen verification, and training each stage.

## Prepared-batch trainer

The trainer uses the stage-specific modules and losses with
prepared tensor batches. Each `.pt` file is one prebatched, tensor-only
dictionary with these keys:

| Objective | Batch keys |
| --- | --- |
| 1, spatial pretraining | `vision`, `patch_mask`, `spatial_shapes`, `text`, `text_mask`, `target_spatial` |
| 2, summaries | `summaries`, `text`, `timestamps`, `valid_frame_mask`, `text_mask`, `target_frame_muse` |
| 2, raw | `vision` (packed NaFlex pixels), `patch_mask`, `spatial_shapes`, `text` (chunked IDs), `text_mask`, `timestamps`, `valid_frame_mask`, `target_frame_muse` |
| 2, towers | `vision` (complete frozen features), `patch_mask`, `text` (complete frozen features), `text_mask`, `timestamps`, `valid_frame_mask`, `target_frame_muse` |
| 3 | `vision`, `patch_mask`, `text`, `text_mask`, `timestamps`, `target_spatial`, `target_frame_temporal` |

Spatial pretraining uses features from both frozen SigLIP towers. Stage 2 selects its input with
`--temporal-input`. Stage 3 uses block-six vision prefix caches and frozen
text-prefix features in 64-token chunks. Stages 2 and 3 can initialize from
the preceding stage's Trainer checkpoint or a local Puget export via
`--initial`. Omit the argument to load the pinned Hub weights. Compute
positive class weights from the training split.

```bash
python -m puget.training.train --help
```

Use the reproduction guides to prepare held-out batches, evaluate the saved
checkpoints, and export the best model.
