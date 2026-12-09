# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v7 -- v4 head with NO PostCrossFFN.

v7 is "v4 minus the post-cross-attention FFN on groups." Specifically:

  v4 layer (= v2/v3 layer, K=32):
    instruction_self_attn -> instruction_ffn + text_ffn
    -> group_cross_attn
    -> if PSA: post_cross_ffn -> patch_self_attn
    -> group_ffn

  v7 layer:
    instruction_self_attn -> instruction_ffn + text_ffn
    -> group_cross_attn
    -> if PSA: patch_self_attn                                (post_cross_ffn REMOVED)
    -> group_ffn

The text + query FFNs (``InstructionFFN`` on q_learn, ``TextFFN`` on
text) are kept exactly as in v2/v3/v4 -- this is the "always enable
FFN after self-attn on text and queries" recipe. The only thing
dropped is the redundant FFN that sits BETWEEN cross-attn and PSA;
the terminal ``GroupFFN`` still follows.

Like v3+, v7 pairs with SigLIP2-base-patch32-256 vision. At
``num_visual_layers == 12`` (= the full SigLIP2-base encoder), v7
also runs the published ``post_layernorm`` after the last layer
(see ``M18Scorer.build_vision`` + ``include_post_layernorm``).

This package only ships the scorer + backbone. v8 is a thin alias
that defaults ``num_learned_queries=16`` (half of v4's 32).
"""

from stove.qformer_v7._backbone import QFormerBackboneV7
from stove.qformer_v7._scorer import QFormerScorerV7

__all__ = [
    "QFormerBackboneV7",
    "QFormerScorerV7",
]
