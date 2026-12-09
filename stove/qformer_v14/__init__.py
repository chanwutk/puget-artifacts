# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v14 -- cross-cube temporal-redundancy pruner (M2.2).

v14 wires information across Qwen temporal cubes INSIDE the Q-Former to prune
temporally-redundant patches (same-position feature well-explained by history →
redundant → low keep). It reuses v13's per-cube linear frame-merge and v8's
``ScoreHead``, and inserts a :class:`~stove.qformer._temporal_redundancy.TemporalRedundancyAttn`
sublayer after every PSA (novelty-residual + keep-prob-gated, iterated across
layers). With the temporal gates zero-init, v14 == v13 == v8 (spatial-only) at init
(the M2.2 task's ``alpha=1`` baseline); M2.2 trains the temporal module.

See ``stove/qformer_v14/_scorer.py`` and ``legacy/exprs/M2.2_temporal_redundancy/NOTES.md``.
"""

from __future__ import annotations

from stove.qformer_v14._scorer import QFormerScorerV14

__all__ = [
    "QFormerScorerV14",
]
