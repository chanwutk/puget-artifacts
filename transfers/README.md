# Checkpoint transfer

Run from the artifact checkout with access to the original experiment checkout
and the pinned Puget checkpoints. The converter can also read an original
checkpoint directory supplied with `--source`. For a native M6.11 or M6.13
Trainer checkpoint, supply the trusted `--source-sha256` as well.

```bash
STOVE_ENFORCE_FA=0 python -m transfers.transfer temporal \
  --expr /path/to/expr --output /path/to/transfer-output/temporal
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

`load_pruner(name)` defaults to an immutable converted revision. Pass
`revision="artifacts-v1"` to follow the current private branch tip.
