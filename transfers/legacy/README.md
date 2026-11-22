# Migrate archived experiment runs

These development helpers use the checkout linked at `../expr`. Run them
from the artifacts root with the historical environment when reproducing or
extracting the immutable experiment artifacts.

```bash
python -m transfers.legacy.run native --help
python -m transfers.legacy.batches --help
python -m transfers.legacy.export --help
python -m transfers.legacy.roster --help
```

The last command converts a selected inventory into a portable video JSONL
and exact sampled RGB arrays. Supply the inventory path and its file SHA-256,
optionally the corresponding preference labels and their digest, and a new
output directory. Use `--media-map` to map historical archive, index, and
loose-video paths to their local copies. Prepare each split separately.
The standalone batch preparer reads the resulting `roster.jsonl`; a Puget
range snapshot can supply the temporal intervals by sample ID.

For spatial data, pass `--spatial-roster /path/to/roster --inventory-sha256
MANIFEST_SHA256` to convert the authenticated training and validation Parquets
into one portable `roster.jsonl`.
