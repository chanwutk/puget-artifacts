"""The temporal path's independently weighted query/text prompt encoder."""

from __future__ import annotations

import copy
from typing import cast

import torch
from torch import nn

from ..common._prompt import _prompt_forward
from ..common._video import EncodedText, TemporalPromptEncoder


class M41TemporalPromptEncoder(TemporalPromptEncoder):
    """Own an independent M4.1-initialized temporal question path.

    Attributes:
        text_adapter (nn.Linear): Independent copy of M4.1's text adapter.
        prompt_input_dropout (nn.Dropout): Independent prompt-input dropout.
        prompt_blocks (nn.ModuleList): Independent copies of all prompt blocks.
    """

    def __init__(self, source: nn.Module) -> None:
        """Copy only the M4.1 modules executed by the temporal prompt path.

        Args:
            source (nn.Module): Authenticated M4.1 ``PrunerHead`` instance.

        Returns:
            None.

        Raises:
            TypeError: If the source lacks the required prompt modules.
        """
        super().__init__()
        required: tuple[str, ...] = (
            "text_adapter",
            "prompt_input_dropout",
            "prompt_blocks",
        )
        if any(not hasattr(source, name) for name in required):
            raise TypeError("source is not an M4.1 PrunerHead")
        self.text_adapter: nn.Linear = copy.deepcopy(
            cast(nn.Linear, source.text_adapter)
        )
        self.prompt_input_dropout: nn.Dropout = copy.deepcopy(
            cast(nn.Dropout, source.prompt_input_dropout)
        )
        self.prompt_blocks: nn.ModuleList = copy.deepcopy(
            cast(nn.ModuleList, source.prompt_blocks)
        )

    def forward(
        self,
        encoded_text: EncodedText,
        query_embeddings: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Run the independent temporal prompt stack.

        Args:
            encoded_text (EncodedText): Frozen text states and mask.
            query_embeddings (torch.Tensor): Temporal queries ``(B,K_t,768)``.

        Returns:
            tuple[torch.Tensor, ...]: One temporal-query state per layer.
        """
        return _prompt_forward(
            text_adapter=self.text_adapter,
            prompt_input_dropout=self.prompt_input_dropout,
            prompt_blocks=self.prompt_blocks,
            encoded_text=encoded_text,
            query_embeddings=query_embeddings,
            final_query_only=True,
        )
