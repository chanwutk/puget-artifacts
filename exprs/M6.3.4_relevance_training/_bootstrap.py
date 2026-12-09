# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Make repository packages importable for direct experiment entrypoints."""

from __future__ import annotations

import sys
from pathlib import Path

# Production invokes ``python exprs/.../script.py`` from an immutable source
# snapshot.  Python then exposes this experiment directory, but not the
# repository root that owns ``stove`` and ``eval``.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
_repo_root_text: str = str(REPO_ROOT)
if _repo_root_text not in sys.path:
    sys.path.insert(0, _repo_root_text)
