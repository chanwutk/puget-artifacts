"""Adapt the NaFlex spatial pruner to batches of video frames."""

from __future__ import annotations

import copy
from typing import cast

import torch
from torch import nn

from ..towers._text import Siglip2TextEncoder, Siglip2TextPrefix, Siglip2TextTail
from ._layers import PatchBlock, PrunerHead, ScoreHead
from ..common._types import NaFlexVisionInputs, TextFeatures, VisionFeatures
from ..common._attention import (
    cross_attention,
    self_attention,
)
from ..common._prompt import _prompt_forward
from ._core import Pruner, encode_chunked_text
from ..common._video import (
    EncodedText,
    SpatialEncoding,
    TemporalPrunerBatch,
)


def _zero_padding(hidden: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Zero padded states.

    Args:
        hidden (torch.Tensor): States with shape ``(..., S, H)``.
        valid_mask (torch.Tensor): Boolean valid mask matching leading axes.

    Returns:
        torch.Tensor: States with padded rows set to exact zero.
    """
    return hidden.masked_fill(~valid_mask.unsqueeze(-1), 0.0)


class SpatialCore(nn.Module):
    """Own the inherited spatial queries and prompt and patch blocks.

    Attributes:
        learned_queries (nn.Parameter): Inherited 16-token spatial query bank.
        text_adapter (nn.Linear): Inherited text adapter.
        prompt_input_dropout (nn.Dropout): Inherited prompt-input dropout.
        prompt_blocks (nn.ModuleList): Eight inherited prompt blocks.
        patch_blocks (nn.ModuleList): Eight inherited patch blocks.
    """

    def __init__(self, source: nn.Module) -> None:
        """Copy the exact source tensors into independently owned modules.

        Args:
            source (nn.Module): Restored spatial ``PrunerHead`` instance.

        Returns:
            None.

        Raises:
            TypeError: If the source lacks the required spatial modules.

        """
        super().__init__()
        required: tuple[str, ...] = (
            "learned_queries",
            "text_adapter",
            "prompt_input_dropout",
            "prompt_blocks",
            "patch_blocks",
        )
        if any(not hasattr(source, name) for name in required):
            raise TypeError("source does not expose the required spatial head modules")
        copied: nn.Module = copy.deepcopy(source)
        self.num_queries = copied.num_queries
        self.learned_queries: nn.Parameter = cast(nn.Parameter, copied.learned_queries)
        self.text_adapter: nn.Linear = cast(nn.Linear, copied.text_adapter)
        self.prompt_input_dropout: nn.Dropout = cast(
            nn.Dropout, copied.prompt_input_dropout
        )
        self.prompt_blocks: nn.ModuleList = cast(nn.ModuleList, copied.prompt_blocks)
        self.patch_blocks: nn.ModuleList = cast(nn.ModuleList, copied.patch_blocks)


class NaFlexSpatialAdapter(nn.Module):
    """Adapt the vision tower, text prefix, and spatial head to video frames.

    The adapter registers its modules under ``adapter.`` for checkpoint loading.
    Only set ``assume_no_patch_padding`` when the input contains all real patches.
    Text padding is handled separately.

    Attributes:
        vision_encoder (nn.Module): Frozen SigLIP2 Base NaFlex vision tower.
        text_encoder (nn.Module): Frozen text encoder or its cached prefix.
        head (SpatialCore): Exact inherited non-score head tensors.
        hidden_size (int): Fixed hidden width, 768.
        depth (int): Fixed Q-Former depth, eight.
    """

    assume_no_patch_padding: bool = False

    def __init__(
        self,
        source: Pruner,
        text_prefix: Siglip2TextPrefix,
    ) -> None:
        """Build an adapter from the spatial pruner.

        Args:
            source (Pruner): Spatial pruner with its NaFlex vision tower.
            text_prefix (Siglip2TextPrefix): Text encoder or prefix from the same spatial pruner.

        Returns:
            None.

        """
        super().__init__()
        # Copy the tower so this adapter can move devices independently of the source.
        self.vision_encoder: nn.Module = copy.deepcopy(source.vision_encoder)
        self.text_encoder: nn.Module = text_prefix
        self.vision_encoder.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        self.vision_encoder.eval()
        self.text_encoder.eval()
        self.head: SpatialCore = SpatialCore(source.head)
        self.hidden_size: int = 768
        self.depth: int = 8

    def encode_vision(self, batch: TemporalPrunerBatch) -> SpatialEncoding:
        """Encode every sampled frame once with the exact NaFlex tower.

        Args:
            batch (TemporalPrunerBatch): Packed patches ``(B,F,P,768)``, mask,
                and native spatial shapes ``(B,F,2)``.

        Returns:
            SpatialEncoding: Original and initial refined states ``(B,F,P,768)``.

        Requirements:
            ``vision_inputs`` has shape ``(B,F,P,768)``, ``patch_mask`` has
            shape ``(B,F,P)``, and ``spatial_shapes`` is present with shape
            ``(B,F,2)``. The NaFlex vision tower returns ``VisionFeatures`` and
            preserves the selected rows' patch mask and native spatial shapes.
            All batch tensors and tower parameters share one device.
            When ``assume_no_patch_padding`` is enabled, the CPU input boundary
            has established that every patch and frame is real. The encoder
            then consumes reshape views directly, without selecting or
            scattering frame rows.

        """
        batch_size: int = batch.patch_mask.shape[0]
        frame_count: int = batch.patch_mask.shape[1]
        patch_count: int = batch.patch_mask.shape[2]
        packed: torch.Tensor = batch.vision_inputs.reshape(  # (B*F,P,768)
            batch_size * frame_count, patch_count, 768
        )
        flat_mask: torch.Tensor = batch.patch_mask.reshape(  # (B*F,P)
            batch_size * frame_count, patch_count
        )
        spatial_shapes: torch.Tensor = cast(torch.Tensor, batch.spatial_shapes)
        flat_shapes: torch.Tensor = spatial_shapes.reshape(  # (B*F,2)
            batch_size * frame_count, 2
        )
        flat_hidden: torch.Tensor  # (B*F,P,H)
        if self.assume_no_patch_padding or batch.all_patches_valid:
            encoded: VisionFeatures = self.vision_encoder(
                NaFlexVisionInputs(packed, flat_mask, flat_shapes)
            )
            flat_hidden = encoded.hidden
        else:
            frame_valid: torch.Tensor = flat_mask.any(dim=-1)  # (B*F,)
            valid_indices: torch.Tensor = frame_valid.nonzero(  # (F_valid,)
                as_tuple=False
            ).squeeze(1)
            valid_packed: torch.Tensor = packed.index_select(  # (F_valid,P,768)
                0, valid_indices
            )
            valid_mask: torch.Tensor = flat_mask.index_select(  # (F_valid,P)
                0, valid_indices
            )
            valid_shapes: torch.Tensor = flat_shapes.index_select(  # (F_valid,2)
                0, valid_indices
            )
            encoded = self.vision_encoder(
                NaFlexVisionInputs(valid_packed, valid_mask, valid_shapes)
            )
            flat_hidden = encoded.hidden.new_zeros(  # (B*F,P,H)
                batch_size * frame_count, patch_count, self.hidden_size
            )
            flat_hidden = flat_hidden.index_copy(0, valid_indices, encoded.hidden)
        hidden: torch.Tensor = flat_hidden.reshape(  # (B,F,P,H)
            batch_size, frame_count, patch_count, self.hidden_size
        )
        return SpatialEncoding(original_patches=hidden, refined_patches=hidden)

    def train(self, mode: bool = True) -> NaFlexSpatialAdapter:
        """Set trainable paths while locking the vision tower and text prefix.

        Calling ``candidate.train()`` recursively toggles every child module by
        default. The copied vision tower and text prefix are frozen feature
        extractors, so they retain evaluation behavior while the inherited
        prompt/patch head and model-owned text tail train.

        Args:
            mode (bool): Whether trainable adapter paths should enter train mode.

        Returns:
            NaFlexSpatialAdapter: This adapter after applying the mode.
        """
        super().train(mode)
        self.vision_encoder.eval()
        self.text_encoder.eval()
        return self

    def encode_text(self, batch: TemporalPrunerBatch) -> EncodedText:
        """Encode chunked prompt tokens through the frozen block-seven prefix.

        Args:
            batch (TemporalPrunerBatch): Chunked IDs and matching attention mask.

        Returns:
            EncodedText: Flattened prefix states and boolean real-token mask.

        Requirements:
            ``text_attention_mask`` is present, and ``text_inputs`` plus that
            mask satisfy :func:`stove.pruner._model.encode_chunked_text`'s
            shape, dtype, binary-mask, and nonempty-prompt requirements.

        """
        attention_mask: torch.Tensor = cast(torch.Tensor, batch.text_attention_mask)
        encoded: TextFeatures = encode_chunked_text(
            self.text_encoder,
            batch.text_inputs,
            attention_mask,
        )
        return EncodedText(encoded.hidden, encoded.attention_mask)

    def spatial_query_embeddings(self, batch_size: int) -> torch.Tensor:
        """Expand the inherited spatial query bank over the prompt batch.

        Args:
            batch_size (int): Positive prompt batch size.

        Returns:
            torch.Tensor: Spatial query embeddings ``(B,16,768)``.
        """
        return self.head.learned_queries.unsqueeze(0).expand(batch_size, -1, -1)

    def prompt_forward(
        self,
        encoded_text: EncodedText,
        query_embeddings: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Run the spatial prompt stack.

        Args:
            encoded_text (EncodedText): Frozen text states and mask.
            query_embeddings (torch.Tensor): Spatial queries ``(B,K_s,768)``.

        Returns:
            tuple[torch.Tensor, ...]: One post-query-FFN state per layer.

        """
        if not self.assume_no_patch_padding:
            # The spatial-only path keeps the padded prompt sequence.
            states = PrunerHead.encode_query(
                cast(PrunerHead, self.head),
                TextFeatures(encoded_text.hidden, encoded_text.attention_mask),
            )
            return states.hidden.unbind(dim=1)
        return _prompt_forward(
            text_adapter=self.head.text_adapter,
            prompt_input_dropout=self.head.prompt_input_dropout,
            prompt_blocks=self.head.prompt_blocks,
            encoded_text=encoded_text,
            query_embeddings=query_embeddings,
        )

    def spatial_layer(
        self,
        index: int,
        patches: torch.Tensor,
        queries: torch.Tensor,
        patch_mask: torch.Tensor,
        *,
        all_patches_valid: bool | None,
    ) -> torch.Tensor:
        """Run an untapped layer using the original spatial scorer's kernel layout."""
        block = self.head.patch_blocks[index]
        return torch.stack([
            block(row, query.unsqueeze(0).expand(row.shape[0], -1, -1), mask,
                  all_patches_valid=all_patches_valid)
            for row, query, mask in zip(patches, queries, patch_mask, strict=True)
        ])

    def spatial_cross_attention(
        self,
        layer_index: int,
        patch_states: torch.Tensor,
        spatial_query_states: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return the patch states after the cross-attention residual.

        Args:
            layer_index (int): Zero-based patch-block index.
            patch_states (torch.Tensor): Refined states ``(B,F,P,768)``.
            spatial_query_states (torch.Tensor): Queries ``(B,16,768)``.
            patch_mask (torch.Tensor): Boolean real-patch mask ``(B,F,P)``.

        Returns:
            torch.Tensor: Cross-conditioned states ``(B,F,P,768)``.
        """
        batch_size: int = patch_states.shape[0]
        frame_count: int = patch_states.shape[1]
        patch_count: int = patch_states.shape[2]
        patch: torch.Tensor = patch_states.reshape(  # (B*F,P,H)
            batch_size * frame_count, patch_count, self.hidden_size
        )
        valid: torch.Tensor = patch_mask.reshape(  # (B*F,P)
            batch_size * frame_count, patch_count
        )
        query: torch.Tensor = spatial_query_states.repeat_interleave(  # (B*F,K,H)
            frame_count, dim=0
        )
        block: PatchBlock = cast(PatchBlock, self.head.patch_blocks[layer_index])
        normalized: torch.Tensor = block.cross_layernorm(patch)  # (B*F,P,H)
        delta: torch.Tensor = cross_attention(  # (B*F, P, H)
            block.cross_attention,
            normalized,
            query,
            query,
        )
        crossed: torch.Tensor = patch + block.cross_output_dropout(delta)
        crossed = _zero_padding(crossed, valid)
        return crossed.reshape(  # (B,F,P,H)
            batch_size, frame_count, patch_count, self.hidden_size
        )

    def spatial_remainder(
        self,
        layer_index: int,
        crossed_patches: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run patch self-attention and the patch feed-forward block.

        Args:
            layer_index (int): Zero-based patch-block index.
            crossed_patches (torch.Tensor): Hook states ``(B,F,P,768)``.
            patch_mask (torch.Tensor): Boolean real-patch mask ``(B,F,P)``.

        Returns:
            torch.Tensor: Completed spatial block states ``(B,F,P,768)``.

        Requirements:
            The spatial patch block owns its global-PSA
            layer norm, multi-head self-attention, and output dropout modules.
            When ``assume_no_patch_padding`` is enabled, the CPU input
            boundary has verified that every entry of ``patch_mask`` is true.

        """
        batch_size: int = crossed_patches.shape[0]
        frame_count: int = crossed_patches.shape[1]
        patch_count: int = crossed_patches.shape[2]
        patch: torch.Tensor = crossed_patches.reshape(  # (B*F,P,H)
            batch_size * frame_count, patch_count, self.hidden_size
        )
        valid: torch.Tensor = patch_mask.reshape(  # (B*F,P)
            batch_size * frame_count, patch_count
        )
        block: PatchBlock = cast(PatchBlock, self.head.patch_blocks[layer_index])
        psa_layernorm: nn.LayerNorm = cast(nn.LayerNorm, block.psa_layernorm)
        patch_self_attention: nn.MultiheadAttention = cast(
            nn.MultiheadAttention,
            block.patch_self_attention,
        )
        psa_output_dropout: nn.Dropout = cast(nn.Dropout, block.psa_output_dropout)
        psa_input: torch.Tensor = psa_layernorm(patch)  # (B*F,P,H)
        psa_delta: torch.Tensor
        if self.assume_no_patch_padding or bool(valid.all()):
            psa_delta = self_attention(patch_self_attention, psa_input)
        else:
            psa_delta, _ = patch_self_attention(
                psa_input,
                psa_input,
                psa_input,
                key_padding_mask=~valid,
                need_weights=False,
            )
        patch = patch + psa_output_dropout(psa_delta)
        patch = _zero_padding(patch, valid)
        ffn_delta: torch.Tensor = block.patch_ffn(block.patch_ffn_layernorm(patch))
        patch = patch + block.patch_ffn_output_dropout(ffn_delta)
        patch = _zero_padding(patch, valid)
        return patch.reshape(  # (B,F,P,H)
            batch_size, frame_count, patch_count, self.hidden_size
        )


class SpatialScoreHead(nn.Module):
    """Expose the spatial score MLP under its checkpoint key names."""

    def __init__(self, source: ScoreHead) -> None:
        """Copy the spatial score head.

        Args:
            source (ScoreHead): Authenticated source score head.

        Returns:
            None.
        """
        super().__init__()
        copied: ScoreHead = copy.deepcopy(source)
        self.input_layernorm: nn.LayerNorm = copied.input_layernorm
        self.input_dropout: nn.Dropout = copied.input_dropout
        self.hidden_projection: nn.Linear = copied.hidden_projection
        self.activation: nn.GELU = copied.activation
        self.hidden_dropout: nn.Dropout = copied.hidden_dropout
        self.output_projection: nn.Linear = copied.output_projection

    def forward(
        self,
        original_patches: torch.Tensor,
        refined_patches: torch.Tensor,
    ) -> torch.Tensor:
        """Produce spatial logits before the outer padding mask.

        Args:
            original_patches (torch.Tensor): Original states ``(B,F,P,768)``.
            refined_patches (torch.Tensor): Refined states ``(B,F,P,768)``.

        Returns:
            torch.Tensor: Raw patch logits ``(B,F,P)``.
        """
        combined: torch.Tensor = torch.cat(  # (B,F,P,1536)
            (original_patches, refined_patches), dim=-1
        )
        hidden: torch.Tensor = self.input_layernorm(combined)
        hidden = self.input_dropout(hidden)
        hidden = self.hidden_projection(hidden)
        hidden = self.activation(hidden)
        hidden = self.hidden_dropout(hidden)
        return self.output_projection(hidden).squeeze(-1)  # (B,F,P)


def _split_text_encoder(
    source: Pruner,
) -> tuple[Siglip2TextPrefix, Siglip2TextTail]:
    """Copy the inherited text tower once, leaving its final four blocks live.

    Args:
        source (Pruner): Spatial pruner with its full text tower.

    Returns:
        tuple[Siglip2TextPrefix, Siglip2TextTail]: Frozen cacheable prefix and
        trainable shared suffix with no overlapping parameters.
    """
    copied: Siglip2TextEncoder = copy.deepcopy(
        cast(Siglip2TextEncoder, source.text_encoder)
    )
    prefix: Siglip2TextPrefix = Siglip2TextPrefix(copied)
    tail: Siglip2TextTail = Siglip2TextTail(copied)
    prefix.requires_grad_(False)
    prefix.eval()
    tail.requires_grad_(True)
    return prefix, tail
