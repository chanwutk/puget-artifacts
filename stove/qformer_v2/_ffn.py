# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""New FFN modules for qformer_v2.

v1 has exactly one FFN per layer (``GroupFFN``, the terminal MLP on
groups). v2 adds three new FFN sites, all structurally identical to
``GroupFFN`` (pre-LN, residual, 4x hidden expansion, GELU):

  * ``InstructionFFN`` -- on ``q_learn`` after ``InstructionSelfAttn``.
  * ``TextFFN``        -- on ``text``    after ``InstructionSelfAttn``.
  * ``PostCrossFFN``   -- on ``groups``  between ``GroupCrossAttn`` and
                          ``PatchSelfAttn`` (only built when PSA is on;
                          otherwise the terminal ``GroupFFN`` already
                          follows the cross-attn and a dedicated
                          post-cross FFN would be redundant).

We give each call-site its own subclass name (even though the body is
identical) so ``state_dict()`` keys and the ``COMPONENT_BY_CLASS``
mapping in ``bench_breakdown.py`` can attribute time/params per site
unambiguously.

The terminal ``GroupFFN`` is unchanged from v1 -- v2 just re-uses
``stove.qformer._group_ffn.GroupFFN`` directly (see ``_backbone.py``).
"""

import torch
import torch.nn as nn


class _ResidualPreLN_FFN(nn.Module):
    """Pre-LN ``x + MLP(LN(x))`` with 4x hidden expansion and GELU.

    Same shape as ``stove.qformer._group_ffn.GroupFFN`` -- factored out
    here so all v2-new FFN sites share one implementation.
    """

    def __init__(
        self, hidden_size: int = 768, expansion: int = 4, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(hidden_size)
        # Trailing ``nn.Dropout`` = residual/output dropout on this FFN site
        # (q_learn / text / post-cross). APPENDED so the two Linears keep their
        # positional keys (``mlp.0`` / ``mlp.2``) and a strict warm-start load
        # of an older checkpoint still matches; nn.Dropout adds no state_dict
        # key. Default 0.0 => byte-identical; live value via set_qformer_dropout.
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * expansion),
            nn.GELU(),
            nn.Linear(hidden_size * expansion, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``x + MLP(LN(x))``."""
        return x + self.mlp(self.layer_norm(x))


class InstructionFFN(_ResidualPreLN_FFN):
    """FFN on q_learn after Step 1's ``InstructionSelfAttn``."""


class TextFFN(_ResidualPreLN_FFN):
    """FFN on text after Step 1's ``InstructionSelfAttn``."""


class PostCrossFFN(_ResidualPreLN_FFN):
    """FFN on groups between Step 2 (cross-attn) and Step 3 (PSA).

    Only constructed when ``enable_patch_self_attn=True`` -- when PSA
    is off, the terminal ``GroupFFN`` already follows the cross-attn
    directly so a dedicated post-cross FFN would be redundant.
    """
