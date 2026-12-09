# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v9 -- v8 head (K=16, no PostCrossFFN) paired with the
SigLIP2-base-patch32-256 TEXT tower (matched to the SigLIP2 vision),
instead of the so400m text encoder used by v1-v8.

v9 is architecturally identical to v8 (same v7 scorer class + backbone,
K=16 via ``M18ScorerConfig(num_learned_queries=16)``). The *only*
difference is upstream, in ``M18Scorer``: the text encoder is
``google/siglip2-base-patch32-256`` (768-d, native-family) rather than
``google/siglip-so400m-patch14-384`` (1152-d). Because the text tower is
now 768-d = the vision hidden dim, ``M18Scorer``'s ``text_proj`` is a
square ``Linear(768 -> 768)`` (no dimension bridge), and the siglip2
text/token caches live under a separate ``text_sg2/`` lineage (see
``gen_slurm.py``'s ``_text_cache_root``) so they never collide with the
shared so400m caches.

No new scorer code -- v9 reuses v7's scorer + backbone verbatim; the
``qformer_version="v9"`` tag is what keeps checkpoints + caches from
being silently confused with v8 (identical head, different text tower).
"""

from stove.qformer_v7 import QFormerBackboneV7, QFormerScorerV7

QFormerScorerV9 = QFormerScorerV7
QFormerBackboneV9 = QFormerBackboneV7


__all__ = [
    "QFormerScorerV9",
    "QFormerBackboneV9",
]
