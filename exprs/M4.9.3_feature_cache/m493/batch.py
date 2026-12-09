# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Training-kernel adapter for generic-width M4.9 caches."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
M41_ROOT: Path = REPO_ROOT / "exprs" / "M4.1_pruner_pretrain"
if str(M41_ROOT) not in sys.path:
    sys.path.insert(0, str(M41_ROOT))

from m41.training import BatchFactory  # noqa: E402

# M4.1 collation already consumes cache records structurally at any width.
CacheBatchFactory: type[BatchFactory] = BatchFactory
