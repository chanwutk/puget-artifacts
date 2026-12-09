# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v13 -- early (factorized) linear temporal-cube merge.

v13 scores a Qwen temporal cube (2 frames, ``temporal_patch_size=2``) and emits ONE
score per patch cube -- the same goal as v11/v12, but with **early** fusion instead
of v11's late head-fusion. A single :class:`~stove.qformer._frame_merge.LinearFrameMerge`
(``Linear(2D -> D)`` over the two frames, mirroring Qwen's own linear ``Conv3d``
temporal patch-merge) collapses the frames right after the SigLIP vision tower;
then the **verbatim v8 core** (``QFormerBackboneV7`` + v8 :class:`ScoreHead`) runs
ONCE on the fused representation. So the expensive core is frame-agnostic
(byte-identical to v8), the whole temporal structure is isolated in the thin merge,
and v13 costs ~half of v11's Q-Former compute.

With the merge's tied-identity init the merge is the per-frame mean, so v13
reproduces v8 on identical frames (the warm-start / equivalence contract at init)
and blends to the mean on differing frames; M2.4 fine-tunes the merge into a real
linear temporal filter (which -- unlike a convex pool -- can represent differencing
/ motion). The ``qformer_version="v13"`` tag keeps v13 checkpoints distinct (its
scorer state carries the extra ``merge.*`` keys). See ``stove/qformer_v13/_scorer.py``.
"""

from __future__ import annotations

from stove.qformer_v13._scorer import QFormerScorerV13

__all__ = [
    "QFormerScorerV13",
]
