# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer split into per-step components.

The DESIGN's per-layer pipeline (``stove/DESIGN.md`` Section 2.4) has
four steps:

  Step 1 (``InstructionSelfAttn``):
    self-attn over concat([Q_learn ; q_text]) -> instruction-aware
    learned queries Q_learn'.

  Step 2 (``GroupCrossAttn``):
    each group asks Q_learn' "do I match any instruction-aware slot?"
    Updates groups with cross-attn outputs.

  Step 3 (``PatchSelfAttn``, optional):
    groups share relevance context via self-attn over themselves.
    Skipped by default in v1 (the perf-only sweep).

  Step 4 (per-layer ``GroupFFN``, plus terminal ``ScoreHead``):
    GroupFFN finishes each Q-Former layer with a residual FFN block.
    ScoreHead is the terminal MLP(concat([z_hat ; z_residual])) +
    sigmoid that produces the per-group score.

``LearnedQueries`` holds the K=32 randomly-initialised parameter that
acts as the "what to look for" slot vocabulary.

Backbone vs scorer split:

  * ``QFormerBackbone`` -- head-free Q-Former: queries + N_q layers.
    Returns ``(groups_out, residual_groups)`` so any downstream head
    (score, classifier, projection, ...) can build on top.

  * ``QFormerScorer``   -- pruning-specific wrapper: ``QFormerBackbone``
    + ``ScoreHead``.  Returns per-group sigmoid scores ``(N,)``.

Splitting these out keeps each step understandable in isolation,
makes ablations (e.g. dropping Step 3, swapping the score head)
trivial to wire, and lets future use cases reuse the backbone for
non-pruning tasks (e.g. relevance classification, multi-modal
fusion).
"""

from stove.qformer._backbone import QFormerBackbone
from stove.qformer._dropout import set_qformer_dropout
from stove.qformer._group_cross_attn import GroupCrossAttn
from stove.qformer._group_ffn import GroupFFN
from stove.qformer._instruction_self_attn import InstructionSelfAttn
from stove.qformer._patch_self_attn import PatchSelfAttn
from stove.qformer._queries import LearnedQueries
from stove.qformer._score_head import ScoreHead
from stove.qformer._scorer import QFormerScorer

__all__ = [
    "LearnedQueries",
    "InstructionSelfAttn",
    "GroupCrossAttn",
    "PatchSelfAttn",
    "GroupFFN",
    "ScoreHead",
    "QFormerBackbone",
    "QFormerScorer",
    "set_qformer_dropout",
]
