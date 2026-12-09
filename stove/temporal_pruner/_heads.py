# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Output heads for temporal-pruner representations."""

from __future__ import annotations

import torch
from torch import nn

# Match the BERT/InstructBLIP-style initialization used by the spatial pruner.
_INITIALIZER_STD: float = 0.02

# Regularize the direct auxiliary readout without adding another nonlinear map.
_DROPOUT_PROBABILITY: float = 0.1


class TemporalRelevanceHead(nn.Module):
    """Map final frame states to one raw temporal-relevance logit per frame.

    The pointwise head is intentionally shallow: layer normalization, dropout,
    and one linear readout. It does not apply sigmoid or infer padding from frame
    values; callers retain ownership of validity masks and loss masking.

    Attributes:
        hidden_size (int): Feature width ``H`` of each frame state.
        input_layernorm (nn.LayerNorm): Per-frame feature normalization.
        input_dropout (nn.Dropout): Training-only dropout with probability 0.1.
        output_projection (nn.Linear): Learned ``H -> 1`` raw-logit projection.
    """

    def __init__(self, hidden_size: int) -> None:
        """Build and initialize the temporal-relevance head.

        The projection follows the ambient PyTorch RNG. Repeating construction
        under the same run seed therefore reproduces its normal initialization
        without installing a constructor-local seed or mutating RNG policy.

        Args:
            hidden_size (int): Positive frame-state feature width ``H``.

        Returns:
            None.

        Raises:
            ValueError: If ``hidden_size`` is not positive.

        """
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive; got {hidden_size}")
        self.hidden_size: int = hidden_size
        self.input_layernorm: nn.LayerNorm = nn.LayerNorm(hidden_size)
        self.input_dropout: nn.Dropout = nn.Dropout(_DROPOUT_PROBABILITY)
        self.output_projection: nn.Linear = nn.Linear(hidden_size, 1)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Restore the frozen initialization contract using the ambient RNG.

        Returns:
            None.
        """
        nn.init.ones_(self.input_layernorm.weight)
        nn.init.zeros_(self.input_layernorm.bias)
        nn.init.normal_(
            self.output_projection.weight,
            mean=0.0,
            std=_INITIALIZER_STD,
        )
        if self.output_projection.bias is not None:
            nn.init.zeros_(self.output_projection.bias)

    def forward(self, frame_states: torch.Tensor) -> torch.Tensor:
        """Return one unmasked raw logit for every input frame.

        Args:
            frame_states (torch.Tensor): Floating frame states with shape
                ``(B, F, H)``.

        Requirements:
            ``frame_states`` must have exactly three positive dimensions with
            ``H == hidden_size``, use a floating-point dtype, and share a device
            with the head parameters.

        Returns:
            torch.Tensor: Raw temporal-relevance logits with shape ``(B, F)``.

        """
        hidden: torch.Tensor = self.input_layernorm(frame_states)  # (B, F, H)
        hidden = self.input_dropout(hidden)  # (B, F, H)
        logits: torch.Tensor = self.output_projection(hidden).squeeze(-1)  # (B, F)
        return logits
