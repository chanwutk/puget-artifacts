# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v19 -- training-free temporal-redundancy penalty (M2.2).

v19 is v13 verbatim (``LinearFrameMerge`` -> plain v7 backbone -> v8 ``ScoreHead``,
**identical ``state_dict``**) plus a parameter-free novelty measurement that penalizes
the relevance logit::

    logit = ScoreHead(...) + beta * log(novelty_fraction)

The novelty fraction is an iterated Gram projection onto the span of the prior cubes'
novelty (:mod:`stove.qformer._temporal_novelty_gram`) -- exact least-squares
coefficients, so **no attention, no learned weights, no training**. It runs on a
deployed v8/v13 checkpoint as-is, and every knob (``beta``, ``ridge``, iterations,
window) is inference policy that can be swept by re-running eval. ``beta = 0``
recovers v13 == v8 exactly. See ``stove/qformer_v19/_scorer.py`` and
``legacy/exprs/M2.2_temporal_redundancy/REPORT.md``.
"""

from __future__ import annotations

from stove.qformer_v19._scorer import QFormerScorerV19

__all__ = [
    "QFormerScorerV19",
]
