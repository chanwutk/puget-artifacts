# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v10 -- v8 head (K=16, no PostCrossFFN) at N=12 WITHOUT
the final SigLIP2 ``post_layernorm``.

v10 is architecturally identical to v8 (same v7 scorer class + backbone,
``num_learned_queries=16``). The ONLY difference is upstream in the vision
tower: v8 at N=12 runs the published ``post_layernorm`` after the 12th
encoder layer, whereas v10 taps the raw 12th-layer output
(``include_post_layernorm=False``). This isolates whether that final
LayerNorm is what caps N=12 accuracy -- v8's N=12 barely beats N=8, and
the ablation asks if the norm (which discards each token's mean +
magnitude) is the reason.

No new module code -- v10 reuses v7's scorer + backbone verbatim. K=16 is
set via ``M18ScorerConfig(num_learned_queries=16)`` and ``gen_slurm.py``'s
EXPERIMENTS dict; ``include_post_layernorm`` stays at its default False for
the v10 cells (so the live stage-2/3 forward skips the norm). The
``qformer_version="v10"`` tag keeps checkpoints -- and the no-LN vision
cache ``vision_N12_sg2`` -- from colliding with v8's ``_postln`` lineage.
"""

from stove.qformer_v7 import QFormerBackboneV7, QFormerScorerV7

QFormerScorerV10 = QFormerScorerV7
QFormerBackboneV10 = QFormerBackboneV7


__all__ = [
    "QFormerScorerV10",
    "QFormerBackboneV10",
]
