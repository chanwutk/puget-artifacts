# Spatial pretraining

## Download the segmentation datasets

The [shared setup](README.md) defines `WORK` and the class-weight helper.
This example keeps source data, downloaded archives, and caches under
`WORK`.
<!-- Set `SEG` to a shared dataset directory if you already have the releases. -->

```bash
# Set the root for the segmentation datasets.
SEG="$WORK/segmentation-datasets"
# Keep downloaded archives together under the dataset root.
ARCHIVES="$SEG/_downloads"
# Set the location of the WordNet files.
export NLTK_DATA="$WORK/nltk-data"
# Set the Hugging Face cache location.
export HF_HOME="$WORK/huggingface"
# Create the archive, dataset, and WordNet directories.
mkdir -p "$ARCHIVES" "$SEG/coco" "$SEG/lvis" "$SEG/cityscapes" "$NLTK_DATA"
```

### COCO and LVIS

Download the COCO 2017 train and validation images and instance
annotations. LVIS v1 uses the same COCO images, so download its train and
validation annotations only. [COCO downloads](https://cocodataset.org/#download),
[LVIS v1 annotations](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/datasets/lvis/lvis_dataset_builder.py).

```bash
# Process the COCO training and validation image archives.
for archive in train2017.zip val2017.zip; do
  # Download and extract the images for this split.
  curl -fL "https://images.cocodataset.org/zips/$archive" -o "$ARCHIVES/$archive" &&
    unzip -n "$ARCHIVES/$archive" -d "$SEG/coco" || break
done
# Download and extract the COCO instance annotations.
curl -fL https://images.cocodataset.org/annotations/annotations_trainval2017.zip \
  -o "$ARCHIVES/annotations_trainval2017.zip" &&
  unzip -n "$ARCHIVES/annotations_trainval2017.zip" -d "$SEG/coco"

# Process both LVIS annotation splits.
for split in train val; do
  # Set the LVIS annotation archive name for this split.
  archive="lvis_v1_$split.json.zip"
  # Download and extract the annotations for this split.
  curl -fL "https://dl.fbaipublicfiles.com/LVIS/$archive" -o "$ARCHIVES/$archive" &&
    unzip -n "$ARCHIVES/$archive" -d "$SEG/lvis" || break
done
```

### Cityscapes

Log in to Cityscapes and download `leftImg8bit_trainvaltest.zip` and
`gtFine_trainvaltest.zip` into `$ARCHIVES`. [Cityscapes downloads](https://www.cityscapes-dataset.com/downloads/).

```bash
# Extract the Cityscapes RGB images.
unzip -n "$ARCHIVES/leftImg8bit_trainvaltest.zip" -d "$SEG/cityscapes"
# Extract the Cityscapes fine segmentation labels.
unzip -n "$ARCHIVES/gtFine_trainvaltest.zip" -d "$SEG/cityscapes"
```

### BDD100K

The Puget downloader installs BDD100K 10K images and segmentation masks.

```bash
# Install BDD100K 10K images and segmentation masks.
python -m puget.data.spatial.cli download-bdd100k --target "$SEG/bdd100k"
```

### WordNet and inventory

Install WordNet and check that Puget can find all four segmentation datasets.

```bash
# Install the WordNet vocabulary used to build prompts.
python -m nltk.downloader -d "$NLTK_DATA" wordnet
# Check that all four datasets are present and write the inventory.
python -m puget.data.spatial.cli inventory --search-root "$SEG" --output "$WORK/spatial-inventory.json"
```

## Generate the spatial corpus

Run the builders after the inventory succeeds.

```bash
# Build the category-neighbor list used to choose hard negatives.
python -m puget.data.spatial.build_neighbors --search-root "$SEG" --output "$WORK/neighbors.json"
# Generate prompts and patch labels for the spatial corpus.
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
# Point to the JSON map of dataset image roots.
IMAGE_ROOTS=/path/to/image-roots.json
# Prepare the training and validation splits separately.
for split in train validation; do
  # Encode frozen tower features and package the spatial targets.
  python -m reproduce.batches spatial --corpus "$WORK/corpus" \
    --image-roots "$IMAGE_ROOTS" --split "$split" --output "$WORK/spatial-$split"
done

# Read the positive patch weight from the training batches.
SPATIAL_WEIGHT=$(pos_weight "$WORK/spatial-train/batches.json" target_spatial)
# Set the number of GPUs on this machine.
GPUS_PER_NODE=8
# Train the spatial pruner head on the prepared features.
torchrun --nproc-per-node="$GPUS_PER_NODE" -m puget.training.train --stage 1 \
  --batches "$WORK/spatial-train" --spatial-pos-weight "$SPATIAL_WEIGHT" \
  --output "$WORK/spatial-run"
# Score saved checkpoints on held-out batches and record macro AP.
python -m puget.training.validate --stage 1 --run "$WORK/spatial-run" \
  --batches "$WORK/spatial-validation" --spatial-pos-weight "$SPATIAL_WEIGHT" \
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
# Export the specified spatial checkpoint.
python -m reproduce.export spatial --checkpoint /path/to/spatial-run/checkpoint-N \
  --output "$WORK/spatial-explicit"
# Export the checkpoint with the highest validation macro AP.
python -m reproduce.export spatial --best "$WORK/spatial-validation.json" \
  --output "$WORK/spatial"
```
