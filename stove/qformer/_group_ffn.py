# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-layer terminal FFN over groups.

Each Q-Former layer ends with a Transformer-style position-wise FFN
applied to the group features:

  groups <- groups + FFN(LN(groups))

DESIGN doesn't call this out as a separate step -- it's implicit in
the "2 Q-Former layers" specification, mirroring the standard
Transformer block (attention -> FFN, both with residual + pre-LN).
We separate it so the per-layer block in ``QFormerScorer`` is a clean
``[InstructionSelfAttn -> GroupCrossAttn -> (PatchSelfAttn?) ->
GroupFFN]`` chain.

Expansion factor 4x matches SigLIP / BERT / BLIP-2 Q-Former
convention.
"""

import torch
import torch.nn as nn


class GroupFFN(nn.Module):
    """Pre-LN MLP(hidden -> 4*hidden -> hidden) over groups, with residual."""

    def __init__(
        self, hidden_size: int = 768, expansion: int = 4, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(hidden_size)
        # The trailing ``nn.Dropout`` is the residual/output dropout on the FFN
        # sub-layer (applied to mlp(LN(x)) before the residual add in forward).
        # It is APPENDED (not inserted between the Linears) on purpose: the two
        # Linears keep their positional keys ``mlp.0`` / ``mlp.2`` and an
        # nn.Dropout registers no params, so a strict warm-start load of an
        # older (dropout-free) checkpoint still matches key-for-key. Default 0.0
        # => byte-identical; the live probability is set by set_qformer_dropout.
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * expansion),
            nn.GELU(),
            nn.Linear(hidden_size * expansion, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, groups: torch.Tensor) -> torch.Tensor:
        """Return ``groups + MLP(LN(groups))``."""
        return groups + self.mlp(self.layer_norm(groups))
