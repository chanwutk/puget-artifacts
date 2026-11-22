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

The [development loader](transfers/README.md) uses the private experiment
checkpoints from the source checkout. The public loader will be added when
the release checkpoints have their own Hub repositories.

`PugetPruner` accepts a `TemporalPrunerBatch` of NaFlex input
patches, masks, native grid shapes, chunked question tokens, and decoded frame
timestamps. It returns raw scores and validity masks on the two-frame cube grid.
The development loader runs CUDA scoring under BF16 autocast. Build the
batch on CPU, then call `batch.to("cuda")` to check the patch mask before
transfer. Temporal scoring requires unpadded frames and patches. The
spatial-only scorer keeps prompt queries across bounded 512-frame vision
chunks, matching the original evaluation backend. The paper's sparse Qwen encoder and
evaluation runner are separate from this package.

The [checkpoint transfer tools](transfers/README.md) convert the existing files
and compare the converted model against the original scorer. Original Hub
download and checkpoint conversion are implemented in `transfers/`.

The core model uses PyTorch attention. The development loader and training CLI
apply the paper's FlashAttention policy to unmasked calls. Set
`STOVE_ENFORCE_FA=0` to let PyTorch select the backend for those entry points.
Stages 2 and 3 apply activation checkpointing to the trainable layers and
validate unpadded caches in the CPU collator. Stage 2 reads compact text and
cached frame summaries. Stage 3 reads the frozen vision and text prefixes,
runs the final two vision blocks before the BF16 boundary, and shares the
final text states across both paths. CUDA training uses BF16, TF32, and
fused AdamW. The stage 3 pruner wrapper is in
`training/_preference.py`.

## Data preparation

**Spatial.** Place the four licensed source datasets under `PUGET_DATASETS`
or supply their parent paths through `--search-root`. The corpus builder uses
the original mask decoding, taxonomy, prompt templates, identities and geometry.
It requires the WordNet data and access to the pinned public SigLIP2 model.

```bash
python -m nltk.downloader wordnet
python -m puget.data.spatial.cli inventory --search-root /path/to/datasets --output runs/inventory.json
python -m puget.data.spatial.build_neighbors --help
python -m puget.data.spatial.cli build --help
```

M4.9 trains from a roster built over this corpus and caches frozen tower outputs.
The exact roster and cache-generation adapters still need to be ported.

**Temporal.** Start with the accepted labels from
`puget/temporal-training-data-core` at a specified revision, or a local
Parquet export. `puget.data.temporal.accepted_rows` preserves the accepted
intervals, and `frame_targets` projects half-open intervals onto sampled video
frames. The original parsing helpers and V2 prompt templates are included for
audit. Source videos must be obtained from their original providers. The Muse
service calls require separate access. Replaying accepted labels also leaves
the stage-specific roster, feature caches, and preference-label generation to
the data preparation pipeline.

## Training

The standalone runner uses the original training modules and losses with
prepared tensor batches. Each `.pt` file is one prebatched, tensor-only
dictionary with these keys:

| Stage | Batch keys |
| --- | --- |
| 1 | `vision`, `patch_mask`, `spatial_shapes`, `text`, `text_mask`, `target_spatial` |
| 2 | `summaries`, `text`, `timestamps`, `valid_frame_mask`, `text_mask`, `target_frame_muse` |
| 3 | `vision`, `patch_mask`, `text`, `text_mask`, `timestamps`, `target_spatial`, `target_frame_temporal` |

Stage 1 takes frozen spatial features. Stage 2 uses frozen spatial frame
summaries and the encoded prompt. Stage 3 uses the original block-six vision
prefix caches and frozen text prefix. Stages 2 and 3 use the development
loader from the source checkout. Stage 3 initializes from the M6.11 checkpoint. Supply positive-class weights computed from the training
split using the included loss helpers.

```bash
python -m puget.training.train --help
```

The runner applies the stage-specific learning rates, schedules, and freezing
rules. The original batching, input cache production, validation-driven
checkpoint selection, and distributed launch recipes are still needed to
reproduce the exact reported training runs. See `SOURCE_MAP.tsv` for source
provenance.
