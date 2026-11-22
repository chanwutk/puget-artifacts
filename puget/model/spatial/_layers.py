"""Scratch-initialized prompt, patch, and scoring blocks for M4.1."""

from __future__ import annotations

import torch
from torch import nn

from ..common._attention import cross_attention, self_attention
from ..common._prompt import FeedForward, PromptBlock, _Dimensions, _DROPOUT, _zero_padding
from ..common._types import QueryStates, TextFeatures, VisionFeatures

_INITIALIZER_STD: float = 0.02


_PRODUCTION_DIMENSIONS: _Dimensions = _Dimensions(
    hidden_size=768,
    num_heads=12,
    intermediate_size=3072,
)


class PatchBlock(nn.Module):
    """Apply patch-to-query attention, optional global PSA, and one FFN.

    Attributes:
        cross_layernorm (nn.LayerNorm): Patch-query pre-norm.
        cross_attention (nn.MultiheadAttention): Patch-to-query attention.
        psa_layernorm (nn.LayerNorm | None): Optional PSA pre-norm.
        patch_self_attention (nn.MultiheadAttention | None): Optional global PSA.
        patch_ffn_layernorm (nn.LayerNorm): Patch FFN pre-norm.
        patch_ffn (FeedForward): Terminal patch feed-forward branch.
        assume_no_patch_padding (bool): CPU-authenticated all-real patch flag;
            skips GPU scalar reads when selecting unmasked attention.
    """

    def __init__(self, dimensions: _Dimensions, *, use_psa: bool) -> None:
        """Build one patch-processing block.

        Args:
            dimensions (_Dimensions): Hidden, head, and expansion dimensions.
            use_psa (bool): Whether to include global patch self-attention.

        Returns:
            None.
        """
        super().__init__()
        self.cross_layernorm: nn.LayerNorm = nn.LayerNorm(dimensions.hidden_size)
        self.cross_attention: nn.MultiheadAttention = nn.MultiheadAttention(
            dimensions.hidden_size,
            dimensions.num_heads,
            dropout=_DROPOUT,
            batch_first=True,
        )
        self.cross_output_dropout: nn.Dropout = nn.Dropout(_DROPOUT)
        self.psa_layernorm: nn.LayerNorm | None = (
            nn.LayerNorm(dimensions.hidden_size) if use_psa else None
        )
        self.patch_self_attention: nn.MultiheadAttention | None = (
            nn.MultiheadAttention(
                dimensions.hidden_size,
                dimensions.num_heads,
                dropout=_DROPOUT,
                batch_first=True,
            )
            if use_psa
            else None
        )
        self.psa_output_dropout: nn.Dropout | None = (
            nn.Dropout(_DROPOUT) if use_psa else None
        )
        self.patch_ffn_layernorm: nn.LayerNorm = nn.LayerNorm(dimensions.hidden_size)
        self.patch_ffn: FeedForward = FeedForward(dimensions)
        self.patch_ffn_output_dropout: nn.Dropout = nn.Dropout(_DROPOUT)
        self.assume_no_patch_padding: bool = False

    def forward(
        self,
        patch: torch.Tensor,
        query: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run the exact patch-path residual equations.

        Args:
            patch (torch.Tensor): Patch states with shape ``(B, P, H)``.
            query (torch.Tensor): Saved query state with shape ``(B, K, H)``.
            patch_mask (torch.Tensor): Real-patch mask with shape ``(B, P)``.

        Returns:
            torch.Tensor: Refined patch states with shape ``(B, P, H)``.
        """
        normalized_patch: torch.Tensor = self.cross_layernorm(patch)  # (B, P, H)
        cross_output: torch.Tensor = cross_attention(  # (B, P, H)
            self.cross_attention,
            normalized_patch,
            query,
            query,
        )
        patch = patch + self.cross_output_dropout(cross_output)  # (B, P, H)
        patch = _zero_padding(patch, patch_mask)  # (B, P, H)

        if self.patch_self_attention is not None:
            if self.psa_layernorm is None or self.psa_output_dropout is None:
                raise RuntimeError("PSA modules must be present together")
            psa_input: torch.Tensor = self.psa_layernorm(patch)  # (B, P, H)
            psa_output: torch.Tensor
            if self.assume_no_patch_padding or bool(patch_mask.all().item()):
                psa_output = self_attention(
                    self.patch_self_attention, psa_input
                )
            else:
                psa_output, _ = self.patch_self_attention(
                    psa_input,
                    psa_input,
                    psa_input,
                    key_padding_mask=~patch_mask,
                    need_weights=False,
                )  # (B, P, H)
            patch = patch + self.psa_output_dropout(psa_output)  # (B, P, H)
            patch = _zero_padding(patch, patch_mask)  # (B, P, H)

        patch_delta: torch.Tensor = self.patch_ffn(  # (B, P, H)
            self.patch_ffn_layernorm(patch)
        )
        patch = patch + self.patch_ffn_output_dropout(patch_delta)  # (B, P, H)
        return _zero_padding(patch, patch_mask)  # (B, P, H)


class ScoreHead(nn.Module):
    """Map original/refined patch concatenations to raw scalar logits.

    Attributes:
        input_layernorm (nn.LayerNorm): Norm over the 2H concatenation.
        input_dropout (nn.Dropout): Fixed score-input dropout.
        hidden_projection (nn.Linear): ``2H -> H`` projection.
        activation (nn.GELU): Fixed hidden activation.
        hidden_dropout (nn.Dropout): Fixed hidden dropout.
        output_projection (nn.Linear): ``H -> 1`` raw-logit projection.
    """

    def __init__(self, dimensions: _Dimensions) -> None:
        """Build the fixed two-layer score MLP.

        Args:
            dimensions (_Dimensions): Hidden width definition.

        Returns:
            None.
        """
        super().__init__()
        score_width: int = 2 * dimensions.hidden_size
        self.input_layernorm: nn.LayerNorm = nn.LayerNorm(score_width)
        self.input_dropout: nn.Dropout = nn.Dropout(_DROPOUT)
        self.hidden_projection: nn.Linear = nn.Linear(
            score_width, dimensions.hidden_size
        )
        self.activation: nn.GELU = nn.GELU()
        self.hidden_dropout: nn.Dropout = nn.Dropout(_DROPOUT)
        self.output_projection: nn.Linear = nn.Linear(dimensions.hidden_size, 1)

    def forward(
        self,
        original: torch.Tensor,
        refined: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Score each valid patch without applying sigmoid.

        Args:
            original (torch.Tensor): Original vision states ``(B, P, H)``.
            refined (torch.Tensor): Refined patch states ``(B, P, H)``.
            patch_mask (torch.Tensor): Real-patch mask ``(B, P)``.

        Returns:
            torch.Tensor: Raw logits with shape ``(B, P)``; padding is zero.
        """
        combined: torch.Tensor = torch.cat((original, refined), dim=-1)  # (B, P, 2H)
        hidden: torch.Tensor = self.input_layernorm(combined)  # (B, P, 2H)
        hidden = self.input_dropout(hidden)  # (B, P, 2H)
        hidden = self.hidden_projection(hidden)  # (B, P, H)
        hidden = self.activation(hidden)  # (B, P, H)
        hidden = self.hidden_dropout(hidden)  # (B, P, H)
        logits: torch.Tensor = self.output_projection(hidden).squeeze(-1)  # (B, P)
        return logits.masked_fill(~patch_mask, 0.0)


def initialize_new_module(module: nn.Module) -> None:
    """Apply one BERT/InstructBLIP-style initialization pass in place.

    Args:
        module (nn.Module): Newly constructed scratch module.

    Returns:
        None.
    """
    child: nn.Module
    for child in module.modules():
        if isinstance(child, nn.Linear):
            nn.init.normal_(child.weight, mean=0.0, std=_INITIALIZER_STD)
            if child.bias is not None:
                nn.init.zeros_(child.bias)
        elif isinstance(child, nn.MultiheadAttention):
            if child.in_proj_weight is not None:
                nn.init.normal_(child.in_proj_weight, mean=0.0, std=_INITIALIZER_STD)
            if child.in_proj_bias is not None:
                nn.init.zeros_(child.in_proj_bias)
            if child.bias_k is not None:
                nn.init.zeros_(child.bias_k)
            if child.bias_v is not None:
                nn.init.zeros_(child.bias_v)
        elif isinstance(child, nn.LayerNorm):
            if child.elementwise_affine:
                nn.init.ones_(child.weight)
                nn.init.zeros_(child.bias)


class PrunerHead(nn.Module):
    """Own all scratch-initialized query, patch, and scoring parameters.

    Attributes:
        text_adapter (nn.Linear): Identity-initialized trainable text adapter.
        learned_queries (nn.Parameter): Learned query tokens with shape ``(K, H)``.
        prompt_blocks (nn.ModuleList): Ordered prompt-processing blocks.
        patch_blocks (nn.ModuleList): Ordered patch-processing blocks.
        score_head (ScoreHead): Original-plus-refined raw-logit MLP.
        use_psa (bool): Whether every patch block includes global PSA.
    """

    def __init__(
        self,
        *,
        num_queries: int,
        depth: int,
        use_psa: bool,
        _dimensions: _Dimensions = _PRODUCTION_DIMENSIONS,
    ) -> None:
        """Build and initialize the complete scratch-trained head.

        M4.1 uses the default 768/12/3072 dimensions. M4.9 explicitly supplies
        the same blocks at width 1152; synthetic tests use smaller dimensions.

        Args:
            num_queries (int): Learned query capacity.
            depth (int): Number of repeated prompt/patch blocks.
            use_psa (bool): Whether all patch blocks include global PSA.
            _dimensions (_Dimensions): Explicit block dimensions.

        Returns:
            None.

        Raises:
            ValueError: If query capacity or depth is outside the public design
                space.
        """
        super().__init__()
        if num_queries not in (16, 32, 64):
            raise ValueError("num_queries must be one of 16, 32, or 64")
        if depth not in (2, 4, 8, 12):
            raise ValueError("depth must be one of 2, 4, 8, or 12")
        self._dimensions: _Dimensions = _dimensions
        self.num_queries: int = num_queries
        self.depth: int = depth
        self.use_psa: bool = use_psa
        self.text_adapter: nn.Linear = nn.Linear(
            _dimensions.hidden_size, _dimensions.hidden_size
        )
        self.learned_queries: nn.Parameter = nn.Parameter(
            torch.empty(num_queries, _dimensions.hidden_size)
        )  # (K, H)
        self.prompt_input_dropout: nn.Dropout = nn.Dropout(_DROPOUT)
        self.prompt_blocks: nn.ModuleList = nn.ModuleList(
            [PromptBlock(_dimensions) for _ in range(depth)]
        )
        self.patch_blocks: nn.ModuleList = nn.ModuleList(
            [PatchBlock(_dimensions, use_psa=use_psa) for _ in range(depth)]
        )
        self.score_head: ScoreHead = ScoreHead(_dimensions)
        initialize_new_module(self)
        nn.init.normal_(self.learned_queries, mean=0.0, std=_INITIALIZER_STD)
        with torch.no_grad():
            self.text_adapter.weight.copy_(torch.eye(_dimensions.hidden_size))
            if self.text_adapter.bias is not None:
                self.text_adapter.bias.zero_()

    def encode_query(self, text_features: TextFeatures) -> QueryStates:
        """Run the prompt path and retain one post-FFN query state per layer.

        Args:
            text_features (TextFeatures): Full matched-tower text states and mask.

        Returns:
            QueryStates: States with shape ``(B_prompt, Dq, K, H)``.

        Raises:
            ValueError: If hidden and mask shapes do not satisfy the contract.
        """
        text_hidden: torch.Tensor = text_features.hidden  # (B_prompt, T, H)
        text_mask: torch.Tensor = text_features.attention_mask.bool()  # (B_prompt, T)
        if (
            text_hidden.ndim != 3
            or text_hidden.shape[-1] != self.text_adapter.in_features
        ):
            raise ValueError("text hidden states have the wrong rank or hidden width")
        if text_mask.shape != text_hidden.shape[:2]:
            raise ValueError("text attention mask must match hidden shape (B, T)")
        batch_size: int = text_hidden.shape[0]
        adapted_text: torch.Tensor = self.text_adapter(text_hidden)  # (B_prompt, T, H)
        adapted_text = _zero_padding(adapted_text, text_mask)  # (B_prompt, T, H)
        queries: torch.Tensor = self.learned_queries.unsqueeze(
            0
        ).expand(  # (B_prompt, K, H)
            batch_size, -1, -1
        )
        hidden: torch.Tensor = torch.cat(
            (queries, adapted_text), dim=1
        )  # (B_prompt, K+T, H)
        query_mask: torch.Tensor = torch.ones(  # (B_prompt, K)
            (batch_size, self.num_queries), dtype=torch.bool, device=text_mask.device
        )
        prompt_mask: torch.Tensor = torch.cat(
            (query_mask, text_mask), dim=1
        )  # (B_prompt, K+T)
        hidden = self.prompt_input_dropout(hidden)  # (B_prompt, K+T, H)
        hidden = _zero_padding(hidden, prompt_mask)  # (B_prompt, K+T, H)
        saved_states: list[torch.Tensor] = []
        for block in self.prompt_blocks:
            saved: torch.Tensor
            hidden, saved = block(
                hidden,
                prompt_mask,
                num_queries=self.num_queries,
            )
            saved_states.append(saved)
        stacked: torch.Tensor = torch.stack(saved_states, dim=1)  # (B_prompt, Dq, K, H)
        return QueryStates(hidden=stacked)

    def score_from_query(
        self,
        vision_features: VisionFeatures,
        query_states: QueryStates,
    ) -> torch.Tensor:
        """Run the patch path and score original/refined state pairs.

        Args:
            vision_features (VisionFeatures): Encoded patch states and metadata.
            query_states (QueryStates): Per-layer saved prompt-query states.

        Returns:
            torch.Tensor: Raw patch logits with shape ``(B_image, P)``.

        Raises:
            ValueError: If feature dimensions or prompt/image batches conflict.
        """
        original: torch.Tensor = vision_features.hidden  # (B_image, P, H)
        patch_mask: torch.Tensor = vision_features.attention_mask.bool()  # (B_image, P)
        query: torch.Tensor = query_states.hidden  # (B_prompt, Dq, K, H)
        if original.ndim != 3 or original.shape[-1] != self._dimensions.hidden_size:
            raise ValueError("vision hidden states have the wrong rank or hidden width")
        if patch_mask.shape != original.shape[:2]:
            raise ValueError("vision attention mask must match hidden shape (B, P)")
        expected_query_shape: tuple[int, int, int] = (
            self.depth,
            self.num_queries,
            self._dimensions.hidden_size,
        )
        if query.ndim != 4 or tuple(query.shape[1:]) != expected_query_shape:
            raise ValueError(
                "query states must have shape "
                f"(B_prompt, {self.depth}, {self.num_queries}, "
                f"{self._dimensions.hidden_size}); got {tuple(query.shape)}"
            )
        image_batch: int = original.shape[0]
        prompt_batch: int = query.shape[0]
        if prompt_batch == 1 and image_batch != 1:
            query = query.expand(image_batch, -1, -1, -1)  # (B_image, Dq, K, H)
        elif prompt_batch != image_batch:
            raise ValueError(
                "prompt batch must equal image batch or be one for broadcasting; "
                f"got prompt={prompt_batch}, image={image_batch}"
            )

        refined: torch.Tensor = _zero_padding(original, patch_mask)  # (B_image, P, H)
        for layer_index, block in enumerate(self.patch_blocks):
            layer_query: torch.Tensor = query[:, layer_index]  # (B_image, K, H)
            refined = block(refined, layer_query, patch_mask)  # (B_image, P, H)
        return self.score_head(original, refined, patch_mask)
