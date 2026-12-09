# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v5 -- v1 backbone (no v2-FFNs) paired with SigLIP2 vision.

v5 strips back to the v1 layer layout (only ``GroupFFN`` at the end --
no ``InstructionFFN``, no ``TextFFN``, no ``PostCrossFFN``) but pairs
it with the v3 vision pipeline (SigLIP2-base-patch32-256, 64 patch
tokens natively, no 2x2 pool).

It's an ablation testing whether the 3 v2-new FFNs (which v3/v4 inherit)
actually help once the vision tower changes to SigLIP2. If v5 matches
or beats v3 at equal N, the BLIP-2-style FFN sites add cost without
contribution under this vision config.

  * v1: 16-patch SigLIP, 2x2 pool, ONE FFN/layer (GroupFFN).
  * v2: 16-patch SigLIP, 2x2 pool, FOUR FFNs/layer (v1 + 3 new).
  * v3: SigLIP2-patch32 native 64 tokens (no pool), FOUR FFNs/layer (= v2 head).
  * v4: same as v3 but ``num_learned_queries=32`` (half v3).
  * v5: SigLIP2-patch32 native 64 tokens (no pool), ONE FFN/layer (= v1 head).

No new module code. The actual scorer + backbone are imported from
``stove.qformer`` (the v1 package) verbatim. This package exists to
provide a stable ``qformer_version="v5"`` arch tag so checkpoints can't
be silently confused with the differently-FFNed v3/v4 ones.
"""

from stove.qformer import QFormerBackbone, QFormerScorer

# v5 reuses v1's scorer + backbone verbatim. The differentiator is the
# upstream vision tower (SigLIP2 patch32, no 2x2 pool), wired in
# ``M18Scorer`` keyed off ``qformer_version="v5"``.
QFormerScorerV5 = QFormerScorer
QFormerBackboneV5 = QFormerBackbone


__all__ = [
    "QFormerScorerV5",
    "QFormerBackboneV5",
]
