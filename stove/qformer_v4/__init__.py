# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v4 -- v3 head with HALF as many learned queries.

v4 is **architecturally identical to v3** (which itself reuses v2's
BLIP-2-style scorer). The only differentiator is the upstream config:

  * v3: ``num_learned_queries=64`` (default) on SigLIP2-base-patch32-256
        (64 patch tokens, no 2x2 pool).
  * v4: ``num_learned_queries=32`` on the same vision tower.

Halving the queries roughly halves the parameter count of the
``LearnedQueries`` module and cuts the ``instruction_self_attn`` cost
~2x (since q_learn has length 32 instead of 64). It's an ablation on
"do we need 64 queries per image, or is 32 enough to summarize the
prompt-conditioned semantics."

No new module code. ``num_learned_queries`` is a constructor argument
to ``QFormerScorerV2`` already; v4 is configured via
``gen_slurm.py``'s EXPERIMENTS dict + ``M18ScorerConfig``, with the
``qformer_version="v4"`` tag enabling clean checkpoint-vs-arch matching.
"""

from stove.qformer_v2 import QFormerBackboneV2, QFormerScorerV2

# v4 reuses v2/v3's scorer + backbone verbatim. The differentiator is
# ``num_learned_queries=32`` passed by the caller and the SigLIP2 vision
# tower (same as v3), both wired in ``M18Scorer``.
QFormerScorerV4 = QFormerScorerV2
QFormerBackboneV4 = QFormerBackboneV2


__all__ = [
    "QFormerScorerV4",
    "QFormerBackboneV4",
]
