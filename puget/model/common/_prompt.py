"""Query/text self-attention and prompt blocks shared by both paths."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from torch import nn

from ._attention import self_attention
from ._video import EncodedText, _compact_text

_DROPOUT: float = 0.1


@dataclass(frozen=True)
class _Dimensions:
    """Describe block dimensions, with small values allowed only in tests.

    Attributes:
        hidden_size (int): Residual hidden width.
        num_heads (int): Number of attention heads.
        intermediate_size (int): FFN expansion width.
    """

    hidden_size: int
    num_heads: int
    intermediate_size: int

    def __post_init__(self) -> None:
        """Validate attention divisibility and positive widths.

        Returns:
            None.

        Raises:
            ValueError: If dimensions cannot define multi-head attention.
        """
        if min(self.hidden_size, self.num_heads, self.intermediate_size) <= 0:
            raise ValueError("all model dimensions must be positive")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")


def _zero_padding(hidden: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Force padding positions to zero after a residual sublayer.

    Args:
        hidden (torch.Tensor): Sequence states with shape ``(B, S, H)``.
        valid_mask (torch.Tensor): Valid-position mask with shape ``(B, S)``.

    Returns:
        torch.Tensor: States with invalid rows exactly zero.
    """
    return hidden.masked_fill(~valid_mask.unsqueeze(-1), 0.0)


class FeedForward(nn.Module):
    """Implement one GELU feed-forward transformation without residual logic.

    Attributes:
        input_projection (nn.Linear): Hidden-to-expanded projection.
        activation (nn.GELU): Fixed GELU nonlinearity.
        output_projection (nn.Linear): Expanded-to-hidden projection.
    """

    def __init__(self, dimensions: _Dimensions) -> None:
        """Build one fixed-width feed-forward branch.

        Args:
            dimensions (_Dimensions): Hidden and expansion widths.

        Returns:
            None.
        """
        super().__init__()
        self.input_projection: nn.Linear = nn.Linear(
            dimensions.hidden_size, dimensions.intermediate_size
        )
        self.activation: nn.GELU = nn.GELU()
        self.output_projection: nn.Linear = nn.Linear(
            dimensions.intermediate_size, dimensions.hidden_size
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Transform hidden states.

        Args:
            hidden (torch.Tensor): States with shape ``(B, S, H)``.

        Returns:
            torch.Tensor: Transformed states with unchanged outer shape.
        """
        expanded: torch.Tensor = self.input_projection(hidden)  # (B, S, 4H)
        activated: torch.Tensor = self.activation(expanded)  # (B, S, 4H)
        return self.output_projection(activated)  # (B, S, H)


class PromptBlock(nn.Module):
    """Apply joint prompt attention and separate query/text FFNs.

    Attributes:
        prompt_layernorm (nn.LayerNorm): Shared pre-norm for joint attention.
        self_attention (nn.MultiheadAttention): Bidirectional joint attention.
        query_ffn_layernorm (nn.LayerNorm): Query-only FFN pre-norm.
        query_ffn (FeedForward): Query-only feed-forward branch.
        text_ffn_layernorm (nn.LayerNorm): Text-only FFN pre-norm.
        text_ffn (FeedForward): Text-only feed-forward branch.
    """

    def __init__(self, dimensions: _Dimensions) -> None:
        """Build one pre-LayerNorm prompt block.

        Args:
            dimensions (_Dimensions): Hidden, head, and expansion dimensions.

        Returns:
            None.
        """
        super().__init__()
        self.prompt_layernorm: nn.LayerNorm = nn.LayerNorm(dimensions.hidden_size)
        self.self_attention: nn.MultiheadAttention = nn.MultiheadAttention(
            dimensions.hidden_size,
            dimensions.num_heads,
            dropout=_DROPOUT,
            batch_first=True,
        )
        self.attention_output_dropout: nn.Dropout = nn.Dropout(_DROPOUT)
        self.query_ffn_layernorm: nn.LayerNorm = nn.LayerNorm(dimensions.hidden_size)
        self.query_ffn: FeedForward = FeedForward(dimensions)
        self.query_output_dropout: nn.Dropout = nn.Dropout(_DROPOUT)
        self.text_ffn_layernorm: nn.LayerNorm = nn.LayerNorm(dimensions.hidden_size)
        self.text_ffn: FeedForward = FeedForward(dimensions)
        self.text_output_dropout: nn.Dropout = nn.Dropout(_DROPOUT)

    def forward(
        self,
        hidden: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        *,
        num_queries: int,
        query_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the exact prompt residual equations and save the query slice.

        Args:
            hidden (torch.Tensor): Query/text sequence with shape ``(B, K+T, H)``.
            prompt_mask (torch.Tensor | None): Valid positions ``(B,K+T)``;
                None for an already compacted query/text sequence.
            num_queries (int): Query-prefix length ``K``.
            query_only (bool): Return only the query state when final text is
                unused. Evaluation skips that text FFN; training retains its
                dropout draws so subsequent layers keep the same RNG stream.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Updated full prompt sequence and
            post-query-FFN state with shape ``(B, K, H)``; both are that query
            state when ``query_only=True``.
        """
        normalized: torch.Tensor = self.prompt_layernorm(hidden)  # (B, K+T, H)
        attended: torch.Tensor
        if prompt_mask is None:
            attended = self_attention(self.self_attention, normalized)
        else:
            attended, _ = self.self_attention(
                normalized,
                normalized,
                normalized,
                key_padding_mask=~prompt_mask,
                need_weights=False,
            )  # (B, K+T, H)
        hidden = hidden + self.attention_output_dropout(attended)  # (B, K+T, H)
        if prompt_mask is not None:
            hidden = _zero_padding(hidden, prompt_mask)  # (B, K+T, H)

        query: torch.Tensor = hidden[:, :num_queries]  # (B, K, H)
        text: torch.Tensor = hidden[:, num_queries:]  # (B, T, H)
        query_delta: torch.Tensor = self.query_ffn(  # (B, K, H)
            self.query_ffn_layernorm(query)
        )
        query = query + self.query_output_dropout(query_delta)  # (B, K, H)
        if query_only and not self.training:
            return query, query
        text_delta: torch.Tensor = self.text_ffn(  # (B, T, H)
            self.text_ffn_layernorm(text)
        )
        text = text + self.text_output_dropout(text_delta)  # (B, T, H)
        if prompt_mask is not None:
            text_mask: torch.Tensor = prompt_mask[:, num_queries:]  # (B, T)
            text = _zero_padding(text, text_mask)  # (B, T, H)
        combined: torch.Tensor = (  # (B,K,H) or (B,K+T,H)
            query if query_only else torch.cat((query, text), dim=1)
        )
        return combined, query


def _prompt_forward(
    *,
    text_adapter: nn.Linear,
    prompt_input_dropout: nn.Dropout,
    prompt_blocks: nn.ModuleList,
    encoded_text: EncodedText,
    query_embeddings: torch.Tensor,
    final_query_only: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Run one independently owned prompt stack on valid text tokens only.

    Args:
        text_adapter (nn.Linear): This path's copy of the text projection.
        prompt_input_dropout (nn.Dropout): This path's input dropout.
        prompt_blocks (nn.ModuleList): This path's copied prompt blocks.
        encoded_text (EncodedText): Frozen text states and mask.
        query_embeddings (torch.Tensor): Query bank ``(B,K,768)``.
        final_query_only (bool): Discard the final temporal text state. Evaluation
            also skips its unused FFN; training retains its dropout RNG draws.

    Returns:
        tuple[torch.Tensor, ...]: One post-query-FFN state per layer.

    Requirements:
        Encoded text has shape ``(B,T,H_text)`` with a matching boolean
        ``(B,T)`` mask. Query embeddings have shape ``(B,K,768)`` with the
        same batch, dtype, and device as the encoded text.

        Padding is removed after the text tower, so its learned positions and
        EOS tokens are unchanged. Each video's compact prompt uses unmasked attention. Training uses one video per rank; larger batches run
        independently per row instead of introducing padding again.
    """
    compact_text: tuple[torch.Tensor, ...] = (
        _compact_text(encoded_text)
        if encoded_text.compact_hidden is None
        else encoded_text.compact_hidden
    )
    rows: list[tuple[torch.Tensor, ...]] = []
    for row, valid_text in enumerate(compact_text):
        adapted: torch.Tensor = text_adapter(valid_text)  # (T_valid,768)
        hidden: torch.Tensor = prompt_input_dropout(  # (1,K+T_valid,768)
            torch.cat((query_embeddings[row], adapted), dim=0).unsqueeze(0)
        )
        saved_states: list[torch.Tensor] = []
        for layer, module in enumerate(prompt_blocks):
            block: PromptBlock = cast(PromptBlock, module)
            saved: torch.Tensor  # (1,K,768)
            hidden, saved = block(
                hidden,
                None,
                num_queries=query_embeddings.shape[1],
                query_only=final_query_only and layer == len(prompt_blocks) - 1,
            )
            saved_states.append(saved)
        rows.append(tuple(saved_states))
    if len(rows) == 1:
        return rows[0]
    return tuple(
        torch.cat([row[layer] for row in rows], dim=0)  # (B,K,768)
        for layer in range(len(prompt_blocks))
    )
