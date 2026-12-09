# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v12 -- v11's two-frame head, trained FRESH (reproducibility).

v12 is architecturally identical to v11 (same :class:`QFormerScorerV11` class,
same two-frame :class:`~stove.qformer._score_head.ScoreHead2`, same v7 backbone).
The ONLY difference is the training recipe:

  * **v11** = warm-start from the deployed v8 ``stage3/best.pt`` (tied-half
    ``ScoreHead2.init_from_v8``) + a short continue -> the *quick* pre-trained
    checkpoint for immediate M2.4 use.
  * **v12** = train FRESH, full 3-stage on the seg-oracle data via the 2-frame
    path -> the *reproducible* independent pretrain (should land ~v8 AP).

No new module code -- v12 reuses v11's scorer verbatim. The
``qformer_version="v12"`` tag keeps the fresh-trained checkpoints from colliding
with v11's warm-started lineage. K=16 / PSA / SigLIP2 vision are set by the
caller via ``M18ScorerConfig`` and ``gen_slurm.py``'s EXPERIMENTS dict, exactly
as for v11.
"""

from __future__ import annotations

from stove.qformer_v11 import QFormerScorerV11

QFormerScorerV12 = QFormerScorerV11


__all__ = [
    "QFormerScorerV12",
]
