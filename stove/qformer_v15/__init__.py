# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v15 -- C2 lean cross-cube temporal-redundancy pruner (M2.2).

v15 reuses v13's per-cube encoding (``LinearFrameMerge``), the plain v7 backbone, and
v8's ``ScoreHead``, and adds a single **post-backbone**
:class:`~stove.qformer._temporal_redundancy_c2.TemporalRedundancyC2` head: an iterated
vector-residual that subtracts each patch's redundant content (``f - gate*r``) before
the reused score head. Zero-init gate => v15 == v13 == v8 (spatial-only) at init. See
``stove/qformer_v15/_scorer.py`` and ``legacy/exprs/M2.2_temporal_redundancy/REPORT.md``
(design family "C2").

(v15 previously meant "v14 with the optimized fast forward" -- a measured wash, now
retired. v15 is the distinct C2 design; its checkpoints are NOT interchangeable with
v14.)
"""

from __future__ import annotations

from stove.qformer_v15._scorer import QFormerScorerV15

__all__ = [
    "QFormerScorerV15",
]
