# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Composable clean SigLIP2 single-frame pruner model."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
from torch import nn

from ._backbones import load_pretrained_backbones, Siglip2TextEncoder
from ._blocks import PrunerHead
from ._types import (
    PrunerConfig,
    QueryStates,
    TextFeatures,
    VisionFeatures,
    VisionInputs,
)


def encode_chunked_text(
    text_encoder: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> TextFeatures:
    """Encode fixed-width text chunks and restore each prompt's long sequence.

    Args:
        text_encoder (Callable[[torch.Tensor, torch.Tensor], torch.Tensor]):
            Adapter accepting real chunks shaped
            ``(C_real, 64)`` and returning token states.
        input_ids (torch.Tensor): IDs with shape ``(B, C, 64)``.
        attention_mask (torch.Tensor): Valid-token mask with the same shape.

    Returns:
        TextFeatures: States/mask with shapes ``(B, C*64, H)`` and
        ``(B, C*64)`` respectively.

    Requirements:
        ``input_ids`` is ``torch.long`` with shape ``(B,C,64)`` for
        ``1 <= C <= 16``. ``attention_mask`` has the same shape, uses boolean
        or binary ``torch.long`` values, and leaves at least one real chunk in
        every prompt. ``text_encoder`` returns a tensor shaped
        ``(C_real,64,H)`` for the selected real chunks.

    """
    batch_size: int = input_ids.shape[0]
    chunk_count: int = input_ids.shape[1]
    flat_ids: torch.Tensor = input_ids.reshape(
        batch_size * chunk_count, 64
    )  # (B*C, 64)
    flat_mask: torch.Tensor = attention_mask.reshape(  # (B*C, 64)
        batch_size * chunk_count, 64
    )
    real_chunks: torch.Tensor = flat_mask.bool().any(dim=1)  # (B*C,)
    real_ids: torch.Tensor = flat_ids[real_chunks]  # (C_real, 64)
    real_mask: torch.Tensor = flat_mask[real_chunks]  # (C_real, 64)
    encoded_real: torch.Tensor = text_encoder(real_ids, real_mask)  # (C_real,64,H)
    hidden_size: int = encoded_real.shape[-1]
    encoded: torch.Tensor = encoded_real.new_zeros(  # (B*C, 64, H)
        batch_size * chunk_count, 64, hidden_size
    )
    encoded = torch.index_copy(
        encoded, 0, real_chunks.nonzero().flatten(), encoded_real
    )
    hidden: torch.Tensor = encoded.reshape(  # (B, C*64, H)
        batch_size, chunk_count * 64, hidden_size
    )
    flattened_mask: torch.Tensor = attention_mask.reshape(  # (B, C*64)
        batch_size, chunk_count * 64
    ).bool()
    hidden = hidden.masked_fill(~flattened_mask.unsqueeze(-1), 0.0)  # (B,C*64,H)
    return TextFeatures(hidden=hidden, attention_mask=flattened_mask)


class Pruner(nn.Module):
    """Score image patches conditioned on chunked prompt text.

    The module owns no preprocessing, caching, freezing, stage selection, or
    sigmoid policy. Its explicit component attributes let training wrappers
    attach only the modules active in a given stage.

    Attributes:
        config (PrunerConfig): Immutable architecture description.
        vision_encoder (nn.Module): Matching truncated SigLIP2 vision adapter.
        text_encoder (nn.Module): Matching complete SigLIP2 text adapter.
        head (PrunerHead): Scratch-initialized query/patch/scoring structure.
    """

    def __init__(
        self,
        config: PrunerConfig,
        *,
        vision_encoder: nn.Module,
        text_encoder: nn.Module,
        head: PrunerHead | None = None,
    ) -> None:
        """Compose supplied pretrained towers with a clean trainable head.

        Args:
            config (PrunerConfig): Validated architecture choices.
            vision_encoder (nn.Module): Adapter returning ``VisionFeatures``.
            text_encoder (nn.Module): Adapter returning text hidden tensors.
            head (PrunerHead | None): Optional prebuilt head for controlled
                initialization, checkpoint restore, or small synthetic tests.

        Returns:
            None.
        """
        super().__init__()
        self.config: PrunerConfig = config
        self.vision_encoder: nn.Module = vision_encoder
        self.text_encoder: nn.Module = text_encoder
        if head is not None and (
            head.num_queries != config.num_queries
            or head.depth != config.qformer_depth
            or head.use_psa != config.use_psa
        ):
            raise ValueError(
                "injected head capacity/depth/PSA must match PrunerConfig: "
                f"head=({head.num_queries}, {head.depth}, {head.use_psa}), "
                f"config=({config.num_queries}, {config.qformer_depth}, "
                f"{config.use_psa})"
            )
        self.head: PrunerHead = head or PrunerHead(
            num_queries=config.num_queries,
            depth=config.qformer_depth,
            use_psa=config.use_psa,
        )

    @classmethod
    def from_pretrained(
        cls,
        config: PrunerConfig,
        *,
        revision: str | None = None,
        head: PrunerHead | None = None,
    ) -> Pruner:
        """Load the exact matched SigLIP2 towers selected by ``config``.

        Args:
            config (PrunerConfig): Validated architecture choices.
            revision (str | None): Optional pinned Hugging Face commit/tag.
            head (PrunerHead | None): Optional already initialized canonical
                head, supplied after route-independent paired initialization.

        Returns:
            Pruner: Complete clean model with freshly initialized head.
        """
        vision_encoder: nn.Module
        text_encoder: nn.Module
        vision_encoder, text_encoder = load_pretrained_backbones(
            config.backbone,
            config.vision_depth,
            revision=revision,
            vision_position_mode=config.vision_position_mode,
        )
        return cls(
            config,
            vision_encoder=vision_encoder,
            text_encoder=text_encoder,
            head=head,
        )

    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> TextFeatures:
        """Encode all 64-token chunks and flatten their states per prompt.

        Args:
            input_ids (torch.Tensor): IDs with shape ``(B, C, 64)``.
            attention_mask (torch.Tensor): Valid-token mask with the same shape.

        Returns:
            TextFeatures: States/mask with shapes ``(B, C*64, 768)`` and
            ``(B, C*64)`` respectively.

        Requirements:
            Inputs satisfy :func:`encode_chunked_text`'s shape, dtype, binary
            mask, chunk-count, and nonempty-prompt requirements; the configured
            text adapter returns its required tensor output.

        """
        return encode_chunked_text(self.text_encoder, input_ids, attention_mask)

    def encode_text_prefix(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> TextFeatures:
        """Encode text only through the frozen M6.3 cache boundary.

        Args:
            input_ids (torch.Tensor): IDs shaped ``(B,C,64)``.
            attention_mask (torch.Tensor): Valid-token mask with the same shape.

        Returns:
            TextFeatures: Post-block-seven states shaped ``(B,C*64,768)`` and
            their flattened valid-token mask.

        Requirements:
            ``text_encoder`` is the matched :class:`Siglip2TextEncoder` loaded
            by :meth:`from_pretrained` or an authenticated M4.1 export.
        """
        text_encoder: Siglip2TextEncoder = cast(Siglip2TextEncoder, self.text_encoder)
        return encode_chunked_text(
            text_encoder.encode_prefix,
            input_ids,
            attention_mask,
        )

    def encode_vision(self, vision_inputs: VisionInputs) -> VisionFeatures:
        """Dispatch to the configured fixed or NaFlex vision adapter.

        Args:
            vision_inputs (VisionInputs): Typed fixed-resolution or packed input.

        Returns:
            VisionFeatures: Encoded patch states, validity mask, and grid.

        Requirements:
            ``vision_inputs`` is ``Patch32VisionInputs`` when the configured
            backbone is ``patch32`` and ``NaFlexVisionInputs`` when it is
            ``naflex``. The configured adapter returns ``VisionFeatures``.

        """
        return self.vision_encoder(vision_inputs)

    def encode_query(self, text_features: TextFeatures) -> QueryStates:
        """Encode reusable per-layer prompt-query states.

        Args:
            text_features (TextFeatures): Matched SigLIP2 text features.

        Returns:
            QueryStates: Per-layer post-query-FFN states.
        """
        return self.head.encode_query(text_features)

    def score_from_query(
        self,
        vision_features: VisionFeatures,
        query_states: QueryStates,
    ) -> torch.Tensor:
        """Score encoded patches from precomputed query states.

        Args:
            vision_features (VisionFeatures): Encoded patch states and masks.
            query_states (QueryStates): Per-layer prompt-query states.

        Returns:
            torch.Tensor: Raw patch logits with shape ``(B_image, P)``.
        """
        return self.head.score_from_query(vision_features, query_states)

    def forward(
        self,
        vision_inputs: VisionInputs,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compose both encoders and the query/patch scorer.

        Args:
            vision_inputs (VisionInputs): Typed fixed or NaFlex visual input.
            input_ids (torch.Tensor): Chunked prompt IDs ``(B_prompt, C, 64)``.
            attention_mask (torch.Tensor): Chunked token mask with the same shape.

        Returns:
            torch.Tensor: Raw patch logits with shape ``(B_image, P)``.
        """
        vision_features: VisionFeatures = self.encode_vision(vision_inputs)
        text_features: TextFeatures = self.encode_text(input_ids, attention_mask)
        query_states: QueryStates = self.encode_query(text_features)
        return self.score_from_query(vision_features, query_states)
