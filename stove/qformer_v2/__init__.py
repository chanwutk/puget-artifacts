# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v2 -- adds a residual FFN after every attention.

v2 differs from v1 in exactly one place: each ``_QFormerLayerV2``
inserts position-wise FFNs after every attention output, mirroring
the standard BLIP-2 / BERT block convention:

    InstructionSelfAttn -> InstructionFFN(q_learn) + TextFFN(text)
        -> GroupCrossAttn -> [PostCrossFFN -> PatchSelfAttn]?
        -> GroupFFN

Everything else (``LearnedQueries``, ``InstructionSelfAttn``,
``GroupCrossAttn``, ``PatchSelfAttn``, ``GroupFFN``, ``ScoreHead``)
is imported from ``stove.qformer`` unchanged. v2 owns only the
new FFN classes (``_ffn.py``) and the v2 layer/backbone/scorer
(``_backbone.py`` / ``_scorer.py``).

Why this exists: the base Q-Former lacks an FFN after
``instruction_self_attn`` (an M1.10 follow-up); ``_backbone.py``'s
docstring explains the capacity limitation that motivates it.

Public API mirrors ``stove.qformer``:

  * ``QFormerScorerV2`` -- drop-in replacement for ``QFormerScorer``.
  * ``QFormerBackboneV2`` -- head-free v2 backbone.
  * ``InstructionFFN`` / ``TextFFN`` / ``PostCrossFFN`` -- the three
    new FFN call-sites (subclasses of one shared body for clean
    per-site attribution in state_dict / breakdown hooks).
"""

from stove.qformer_v2._backbone import QFormerBackboneV2
from stove.qformer_v2._ffn import InstructionFFN, PostCrossFFN, TextFFN
from stove.qformer_v2._scorer import QFormerScorerV2

__all__ = [
    "QFormerScorerV2",
    "QFormerBackboneV2",
    "InstructionFFN",
    "TextFFN",
    "PostCrossFFN",
]
