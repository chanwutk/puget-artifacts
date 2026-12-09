# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Cosine-similarity baseline scorer for the M1.8 pruner task.

Architecture (controlled-experiment ablation against the QFormer
scorer families in stove/qformer and stove/qformer_v2):

  1. SigLIP-base-patch16-256 visual encoder, first ``num_visual_layers``
     layers (or "full" = all 12). Frozen by default.
  2. 2x2 spatial mean-pool over the 16x16 patch grid -> 64 group tokens
     of dim 768 (same group geometry as M1.8 v1/v2).
  3. SigLIP-base text encoder (12 layers, dim 768). Frozen by default.
     Output: the pooler's pooled_output -- ONE 768-d vector per prompt,
     produced by SigLIP's built-in
     ``SiglipMultiheadAttentionPoolingHead``. This is the vector
     SigLIP was contrastively trained to align with image features,
     so cosine(image_token, this_text_token) is the natural similarity.
  4. Text projection ``Linear(768 -> 768)``. TRAINABLE in every stage.
     Initialised as identity so a stage-1 cold start defaults to pure
     SigLIP cosine; training adapts the text representation to the
     task's group-relevance label distribution.
  5. Per-group cosine similarity:
        score_i = cosine(group_token_i, text_proj(text_pooled))
     Returns ``(N_groups=64,)`` raw cosines as the per-group logit.

What's controlled by this baseline:

  * Same vision tower as v1/v2 (SigLIP-base, configurable N layers,
    same 2x2 pool).
  * Same SigLIP-text input pipeline (same tokenizer, same max_len).
  * Same 3-stage warm-start scheme (stage 1: head only; stage 2:
    unfreeze vision; stage 3: unfreeze text).
  * Same BCE-with-pos-weight training loss, same eval metric.

What differs:

  * Scoring head: pure cosine similarity (1 dot-product per group)
    instead of an 8-layer QFormer with 64 learned queries.
  * Trainable head: 590k Linear params (text_proj) instead of
    77M-209M QFormer params.

This isolates the question: how much of v1/v2's lift over zero-shot
SigLIP comes from the QFormer (cross-attention with learned queries)
vs from just contrastive alignment + per-group cosine?
"""

from stove.base_siglip._scorer import SiglipBaseScorer, SiglipBaseScorerConfig

__all__ = ["SiglipBaseScorer", "SiglipBaseScorerConfig"]
