# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v3 -- v2 head, but paired with SigLIP2-patch32 vision.

v3 is **architecturally identical to v2** at the scorer head: the BLIP-2-
style ``QFormerScorerV2`` (with InstructionFFN, TextFFN, PostCrossFFN,
and the ``is_last`` text_ffn skip) is what runs on top. v3 exists as a
distinct package so the **upstream vision pipeline** can differ:

  * v1, v2: SigLIP-base-patch16-256 (256 patches @ 16x16 grid)
    -> 2x2 spatial mean-pool -> 64 group tokens @ 8x8 grid.
  * v3:    SigLIP2-base-patch32-256 (64 patches @ 8x8 grid native)
    -> NO pooling layer. The 64 patch tokens ARE the 64 group tokens.

The model swap (SigLIP-base -> SigLIP2-base) lives in
``M18Scorer`` (``exprs/M1.8_pruner_train/model.py``) keyed off
``qformer_version="v3"``. This package exists to:

  1. Provide a stable, importable symbol (``QFormerScorerV3``) so the
     scorer-arch dispatch in ``M18Scorer`` stays a clean three-way
     lookup: ``{v1: QFormerScorer, v2: QFormerScorerV2, v3:
     QFormerScorerV3}``.
  2. Give checkpoint loaders an unambiguous arch tag in the saved
     config (``qformer_version="v3"``) so a v2 checkpoint can never
     be silently loaded into a v3 experiment (or vice versa).

The actual class is a thin alias for ``QFormerScorerV2`` -- no code
duplication. Hyperparameters that change between v2 and v3 are the
input geometry (``num_learned_queries`` could stay 64; the upstream
vision output is now 64 tokens at hidden_size=768 from SigLIP2-base,
same dim as SigLIP-base).
"""

from stove.qformer_v2 import QFormerBackboneV2, QFormerScorerV2

# v3 reuses v2's scorer + backbone verbatim. The differentiator is the
# upstream vision tower (SigLIP2 patch32, no 2x2 pool), wired in
# ``M18Scorer``.
QFormerScorerV3 = QFormerScorerV2
QFormerBackboneV3 = QFormerBackboneV2


__all__ = [
    "QFormerScorerV3",
    "QFormerBackboneV3",
]
