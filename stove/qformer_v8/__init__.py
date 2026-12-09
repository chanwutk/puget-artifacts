# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v8 -- v7 head with HALF as many learned queries (K=16).

v8 = v7 (= v4 head minus PostCrossFFN) with ``num_learned_queries=16``,
half of v4's 32 and a quarter of v3's 64.

Like v7, v8 keeps the text + query FFNs (``InstructionFFN`` on q_learn,
``TextFFN`` on text) and drops only ``PostCrossFFN``. Pairs with
SigLIP2-base-patch32-256 vision; at ``num_visual_layers=12`` (full
encoder) also runs ``post_layernorm`` (see ``M18Scorer.build_vision``).

No new module code -- v8 reuses v7's scorer + backbone verbatim; the
K=16 is set by the caller via ``M18ScorerConfig(num_learned_queries=16)``
and ``gen_slurm.py``'s EXPERIMENTS dict for the v8 cells. The
``qformer_version="v8"`` tag is what keeps checkpoints from being
silently confused with v7.
"""

from stove.qformer_v7 import QFormerBackboneV7, QFormerScorerV7

QFormerScorerV8 = QFormerScorerV7
QFormerBackboneV8 = QFormerBackboneV7


__all__ = [
    "QFormerScorerV8",
    "QFormerBackboneV8",
]
