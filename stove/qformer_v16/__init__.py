# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v16 -- temporal-context pre-layer (relevance) pruner (M2.2).

v16 reuses v13's per-cube encoding (``LinearFrameMerge``), the plain v7 backbone, and
v8's ``ScoreHead``, and inserts a single
:class:`~stove.qformer._temporal_context.TemporalContextAttn` layer **after the merge
and before the backbone**: it *enriches* each patch with its same-position temporal
context (``f + gate*out_proj(ctx)``) so the whole relevance backbone scores on
temporally-aware features. This is the *relevance* reframe of the temporal signal
(vs v14/v15's *redundancy*); it can be stacked with v15's C2 head in the future. See
``stove/qformer_v16/_scorer.py`` and ``legacy/exprs/M2.2_temporal_redundancy/REPORT.md``
(v16 section). Zero-init gate => v16 == v13 == v8 (spatial-only) at init.
"""

from __future__ import annotations

from stove.qformer_v16._scorer import QFormerScorerV16

__all__ = [
    "QFormerScorerV16",
]
