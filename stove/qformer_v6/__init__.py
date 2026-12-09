# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Q-Former scorer v6 -- v3 head + shifted-windowed PSA (Swin-style, wrap).

v6 ablates the Patch-Self-Attention step: instead of global O(N^2)
self-attention over all 64 groups (v3's PSA), v6 partitions the 8x8
grid into 4x4 non-overlapping windows of 16 tokens each and runs
self-attention WITHIN each window only.

To share information across window boundaries, layers alternate
between unshifted and shifted partitions:

  * Even layers (0, 2, ...): windows start at (0,0). 4 windows on 8x8.
  * Odd layers (1, 3, ...):  grid is rolled by (-2,-2) (wrap-around,
    not pad/mask), then partitioned. Tokens that were on the boundary
    in the unshifted partition now meet at the center of a shifted
    window. The roll wraps around the grid edges -- there is no
    pad, no mask -- so corner tokens neighbor opposite-corner tokens
    in the shifted layer. Cheaper than Swin's mask-and-pad recipe and
    has no boundary special-cases.

Cost: O(N * W^2 * d_v) per layer instead of O(N^2 * d_v). At N=64,
W^2=16, this is ~4x fewer attention ops than full PSA.

Like v3/v4/v5, v6 is paired with SigLIP2-base-patch32-256 vision
(64 patch tokens, no 2x2 pool). The windowed PSA only makes sense
when PSA is on; ``enable_patch_self_attn=False`` produces a v3-
equivalent scorer (no PSA at all), so v6 ships -pa variants only.

Architecturally, v6 is a v2-head clone (BLIP-2 FFNs everywhere) with
``PatchSelfAttn`` swapped for ``PatchSelfAttnWindowed4x4Shifted``.
"""

from stove.qformer_v6._backbone import QFormerBackboneV6
from stove.qformer_v6._scorer import QFormerScorerV6

__all__ = [
    "QFormerBackboneV6",
    "QFormerScorerV6",
]
