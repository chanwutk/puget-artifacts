# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v11 -- two-frame (temporal-cube) head on the v7 backbone.

v11 is the first M1.8 scorer that scores a **Qwen temporal cube** (2 consecutive
frames, ``temporal_patch_size=2``) jointly and emits ONE score per patch cube --
aligning the pruner with how it is attached to Qwen3.5-VL (every merged visual
token spans 2 frames). Earlier versions (v1..v10) score a single frame; the eval
adapter then late-pools both frames' logits (score_every_frame=True, the correct
v8 setting) or, as a legacy ablation, leader-scores only. v11 fuses the
pair inside a new :class:`~stove.qformer._score_head.ScoreHead2`
(``MLP(4D -> D -> 1)`` over ``concat([g0, r0, g1, r1])``), reusing the v7
backbone (``QFormerBackboneV7``) per-frame unchanged.

v11 is a **pre-trained init** for M2.4: ``ScoreHead2.init_from_v8`` ties the two
frame-halves (each ``0.5 * W_v8``) so on IDENTICAL frames it reproduces v8, then
M2.4 unties them on real differing frames. See ``stove/qformer_v11/_scorer.py``.

The ``qformer_version="v11"`` tag keeps v11 checkpoints from being confused with
the single-frame heads (its ``score_head.mlp.0`` is 4D-wide, not 2D). v12
(``stove/qformer_v12``) aliases this class and differs only in the training
recipe (fresh 3-stage vs v11's warm-start-and-continue).
"""

from __future__ import annotations

from stove.qformer_v11._scorer import QFormerScorerV11

__all__ = [
    "QFormerScorerV11",
]
