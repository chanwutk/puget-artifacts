# Checkpoint transfer

Run from the artifact checkout with access to the original experiment checkout
linked at `transfers/expr` and the pinned Puget checkpoints. The converter can also read an original
checkpoint directory supplied with `--source`. For a native M6.11 or M6.13
Trainer checkpoint, supply the trusted `--source-sha256` as well.

For a new run, select the checkpoint from the completed held-out validation
epochs before exporting. Use the highest patch macro-AP for spatial
pretraining, the lowest all-question frame BCE for temporal pretraining, and
the lowest all-question combined loss for preference fine-tuning. Break exact
ties by choosing the earlier epoch. See the [reproduction guides](../reproduce/README.md)
for the commands to export a specific Puget checkpoint or let validation select
it. The example below transfers the pinned paper checkpoint.

```bash
PUGET_ENFORCE_FA=0 STOVE_ENFORCE_FA=0 python -m transfers.transfer temporal \
  --output /path/to/transfer-output/temporal
```

Use `spatial`, `temporal`, or `temporal-pft` to select the checkpoint.
The converter verifies the source digest, writes Safetensors, checks every
retained tensor, then compares separate spatial and temporal logits, final
scores, and masks against the original scorer on deterministic input clips.
The comparisons require identical shapes, dtypes, and tensor bytes.
The output contains the weights, their provenance, and the equivalence report.

Add `--publish` to upload the three files under `cleaned/` on the
`artifacts-v1` branch of the existing private Hub repo. The branch starts
from the paper's pinned revision. The original revisions stay available.
The script checks the remote SHA-256 after uploading.

## Load a development model

From the artifacts checkout, use an account with access to the private Hub
repositories. Run one of these calls to load the corresponding original checkpoint.

```python
from transfers.load import load_pruner

pruner, tokenizer = load_pruner("spatial", device="cuda")       # M4.9
pruner, tokenizer = load_pruner("temporal", device="cuda")      # M6.11
pruner, tokenizer = load_pruner("temporal-pft", device="cuda")  # M6.13
```

Pass `local_dir=Path(...)` to load an original snapshot or a converted output
directory. Pass `revision="artifacts-v1"` to load the prior converted files from
the private Hub branch. For CPU inference, set `PUGET_ENFORCE_FA=0` and use
`device="cpu"`.

See the [migration helpers](legacy/README.md) for converting archived roster and label artifacts.
