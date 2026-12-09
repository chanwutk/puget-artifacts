# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Thin pair-shard artifacts and their run-level completion index."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

# M7.2.1 is a sibling experiment package, so this public boundary owns the
# single path bootstrap needed by both artifact modules.
_M721_ROOT: Final[Path] = Path(__file__).resolve().parents[3] / "M7.2.1_dpo_masks"
if str(_M721_ROOT) not in sys.path:
    sys.path.insert(0, str(_M721_ROOT))

from m722.artifact.completion import (  # noqa: E402
    PairCompletionIndex,
    PairCompletionRecord,
    publish_completion,
    validate_completion,
)
from m722.artifact.shard import (  # noqa: E402
    inspect_shard,
    PAIR_SHARD_MANIFEST_FILENAME,
    PAIRS_FILENAME,
    PairShardManifest,
    publish_shard,
    validate_shard,
    ValidatedPairShard,
)

__all__: list[str] = [
    "PAIRS_FILENAME",
    "PAIR_SHARD_MANIFEST_FILENAME",
    "PairCompletionIndex",
    "PairCompletionRecord",
    "PairShardManifest",
    "ValidatedPairShard",
    "inspect_shard",
    "publish_completion",
    "publish_shard",
    "validate_completion",
    "validate_shard",
]
