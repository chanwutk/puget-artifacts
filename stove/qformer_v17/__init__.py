# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v17 -- interleaved temporal-context (relevance) pruner (M2.2).

v17 reuses v13's per-cube encoding (``LinearFrameMerge``) and v8's ``ScoreHead``, and
swaps the plain v7 backbone for
:class:`~stove.qformer_v17._backbone.QFormerBackboneV17`, which inserts a same-position
cross-cube :class:`~stove.qformer._temporal_context.TemporalContextAttn` sublayer
**before every layer's patch->query cross-attention**. Unlike v16 (a single enrichment
between the vision tower and the Q-Former), v17 refreshes the temporal context at every
depth on the query-conditioned features. Zero-init per-layer gates => v17 == v13 == v8
(spatial-only) at init. See ``stove/qformer_v17/_scorer.py`` and
``legacy/exprs/M2.2_temporal_redundancy/REPORT.md`` (v16/v17 section).
"""

from __future__ import annotations

from stove.qformer_v17._scorer import QFormerScorerV17

__all__ = [
    "QFormerScorerV17",
]
