# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v18 -- C3 cross-cube temporal-redundancy pruner (M2.2).

v18 is :mod:`stove.qformer_v15` (C2) with one change: the redundancy head reads the
attention output as a **direction** and recovers its magnitude by projecting the
residual onto it (matching pursuit), instead of using the softmax-weighted average.
That removes C2's convex-hull limits (cannot scale, cannot sum prior novelties, can
never reach zero) and needs no ridge hyperparameter, since ``||r|| <= ||f||`` by
construction. Same parameter set as v15; a distinct ``qformer_version`` so the two
arms can never be cross-loaded silently. Zero-init gate => v18 == v13 == v8 at init.
See ``stove/qformer_v18/_scorer.py`` and
``legacy/exprs/M2.2_temporal_redundancy/REPORT.md`` (Variant C3).
"""

from __future__ import annotations

from stove.qformer_v18._scorer import QFormerScorerV18

__all__ = [
    "QFormerScorerV18",
]
