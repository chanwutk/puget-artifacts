# Spatial pretraining

## Download the segmentation datasets

The [shared setup](README.md) defines `WORK` and the class-weight helper.
This example keeps source data, downloaded archives, and caches under
`WORK`.
<!-- Set `SEG` to a shared dataset directory if you already have the releases. -->

```bash
SEG="$WORK/segmentation-datasets"
ARCHIVES="$SEG/_downloads"
export NLTK_DATA="$WORK/nltk-data"
export HF_HOME="$WORK/huggingface"
mkdir -p "$ARCHIVES" "$SEG/coco" "$SEG/lvis" "$SEG/cityscapes" "$NLTK_DATA"
```

### COCO and LVIS

Download the COCO 2017 train and validation images and instance
annotations. LVIS v1 uses the same COCO images, so download its train and
validation annotations only. [COCO downloads](https://cocodataset.org/#download),
[LVIS v1 annotations](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/datasets/lvis/lvis_dataset_builder.py).

```bash
for archive in train2017.zip val2017.zip; do
  curl -fL "https://images.cocodataset.org/zips/$archive" -o "$ARCHIVES/$archive" &&
    unzip -n "$ARCHIVES/$archive" -d "$SEG/coco" || break
done
curl -fL https://images.cocodataset.org/annotations/annotations_trainval2017.zip \
  -o "$ARCHIVES/annotations_trainval2017.zip" &&
  unzip -n "$ARCHIVES/annotations_trainval2017.zip" -d "$SEG/coco"

for split in train val; do
  archive="lvis_v1_$split.json.zip"
  curl -fL "https://dl.fbaipublicfiles.com/LVIS/$archive" -o "$ARCHIVES/$archive" &&
    unzip -n "$ARCHIVES/$archive" -d "$SEG/lvis" || break
done
```

### Cityscapes

Log in to Cityscapes and download `leftImg8bit_trainvaltest.zip` and
`gtFine_trainvaltest.zip` into `$ARCHIVES`. [Cityscapes downloads](https://www.cityscapes-dataset.com/downloads/).

```bash
unzip -n "$ARCHIVES/leftImg8bit_trainvaltest.zip" -d "$SEG/cityscapes"
unzip -n "$ARCHIVES/gtFine_trainvaltest.zip" -d "$SEG/cityscapes"
```

### BDD100K

The Puget downloader installs BDD100K 10K images and segmentation masks.

```bash
python -m puget.data.spatial.cli download-bdd100k --target "$SEG/bdd100k"
```

### WordNet and inventory

Install WordNet and check that Puget can find all four segmentation datasets.

```bash
python -m nltk.downloader -d "$NLTK_DATA" wordnet
python -m puget.data.spatial.cli inventory --search-root "$SEG" --output "$WORK/spatial-inventory.json"
```

## Generate the spatial corpus

Run the builders after the inventory succeeds.

```bash
python -m puget.data.spatial.build_neighbors --search-root "$SEG" --output "$WORK/neighbors.json"
python -m puget.data.spatial.cli build --search-root "$SEG" \
  --neighbors "$WORK/neighbors.json" --output "$WORK/corpus"
```

The spatial corpus builder selects 500,000 train and 50,000 validation prompts and generates
the downscale and no-downscale NaFlex views. For spatial training, the batch
preparer joins those views with their prompts.
Create an `image-roots.json` file with the keys `coco`, `cityscapes`, and
`bdd100k`. Set each value to the absolute path of the folder where you
extracted that dataset. Pass the file with `--image-roots` so the batch
preparer can find the images and check that their pixels match the images
used to generate the patch labels.

To change corpus generation settings, pass `--config /path/to/corpus.json`
to the builder. For example, `{"train_prompts": 10000, "val_prompts": 1000}`
changes the roster size. See [BuildConfig](../puget/data/spatial/config.py) for
the defaults and supported fields. Use a fresh output directory for a changed
configuration.

Batch preparation uses the frozen SigLIP vision and text towers to compute
features. Spatial pretraining uses those features to train the pruner head.

```bash
IMAGE_ROOTS=/path/to/image-roots.json
for split in train validation; do
  python -m reproduce.batches spatial --corpus "$WORK/corpus" \\
    --image-roots "$IMAGE_ROOTS" --split "$split" --output "$WORK/spatial-$split"
done

SPATIAL_WEIGHT=$(pos_weight "$WORK/spatial-train/batches.json" target_spatial)
GPUS_PER_NODE=8
torchrun --nproc-per-node="$GPUS_PER_NODE" -m puget.training.train --stage 1 \\
  --batches "$WORK/spatial-train" --spatial-pos-weight "$SPATIAL_WEIGHT" \\
  --output "$WORK/spatial-run"
python -m puget.training.validate --stage 1 --run "$WORK/spatial-run" \\
  --batches "$WORK/spatial-validation" --spatial-pos-weight "$SPATIAL_WEIGHT" \\
  --output "$WORK/spatial-validation.json"
```

Set `GPUS_PER_NODE` to the number of GPUs you want to use on one machine.
The spatial recipe uses an effective batch size of 256 views. To keep that
batch size with four GPUs, pass `--config /path/to/training.json` to the
training command and put `{"gradient_accumulation": 64}` in that file.

Export a specific checkpoint by pointing at its directory. For the best
checkpoint, pass the validation report. Spatial selection uses the highest
mean patch AP across held-out views with at least one positive patch.

```bash
python -m reproduce.export spatial --checkpoint /path/to/spatial-run/checkpoint-N \\
  --output "$WORK/spatial-explicit"
python -m reproduce.export spatial --best "$WORK/spatial-validation.json" \\
  --output "$WORK/spatial"
```
