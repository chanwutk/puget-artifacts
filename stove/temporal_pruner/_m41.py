# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Exact M4.1 native-NaFlex adapter for the M6.3 temporal pruner."""

from __future__ import annotations

import copy
from typing import cast, TypeAlias

import torch
from torch import nn

from stove.pruner import (
    NaFlexVisionInputs,
    Pruner,
    PrunerConfig,
    Siglip2TextEncoder,
    Siglip2TextPrefix,
    Siglip2TextTail,
    TextFeatures,
    VisionFeatures,
)
from stove.pruner._blocks import PatchBlock, PromptBlock, ScoreHead
from stove.pruner._flash import (
    required_flash_cross_attention,
    required_flash_self_attention,
)
from stove.pruner._model import encode_chunked_text
from ._model import (
    _compact_text,
    AddbackCadence,
    EncodedText,
    EveryLayerAddbackPruner,
    EveryLayerAddbackTrainingPruner,
    OneTimeAddbackPruner,
    OneTimeAddbackTrainingPruner,
    PatchScoreHead,
    SpatialEncoding,
    SpatialPrunerAdapter,
    TemporalPromptEncoder,
    TemporalPrunerBatch,
)

TrainingPruner: TypeAlias = (
    OneTimeAddbackTrainingPruner | EveryLayerAddbackTrainingPruner
)
InferencePruner: TypeAlias = OneTimeAddbackPruner | EveryLayerAddbackPruner


def _zero_padding(hidden: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Apply M4.1's exact zero-padding operation.

    Args:
        hidden (torch.Tensor): States with shape ``(..., S, H)``.
        valid_mask (torch.Tensor): Boolean valid mask matching leading axes.

    Returns:
        torch.Tensor: States with padded rows set to exact zero.
    """
    return hidden.masked_fill(~valid_mask.unsqueeze(-1), 0.0)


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
        text_adapter (nn.Linear): This path's copied M4.1 text projection.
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
        EOS tokens are unchanged. Each video's compact prompt uses unmasked
        Flash attention. Training uses one video per rank; larger batches run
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


class M41SpatialCore(nn.Module):
    """Register every inherited M4.1 head tensor except its score head.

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
            source (nn.Module): Exact M4.1 ``PrunerHead`` instance.

        Returns:
            None.

        Raises:
            TypeError: If the source lacks the frozen M4.1 module inventory.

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
            raise TypeError("source is not an M4.1 PrunerHead")
        copied: nn.Module = copy.deepcopy(source)
        self.learned_queries: nn.Parameter = cast(nn.Parameter, copied.learned_queries)
        self.text_adapter: nn.Linear = cast(nn.Linear, copied.text_adapter)
        self.prompt_input_dropout: nn.Dropout = cast(
            nn.Dropout, copied.prompt_input_dropout
        )
        self.prompt_blocks: nn.ModuleList = cast(nn.ModuleList, copied.prompt_blocks)
        self.patch_blocks: nn.ModuleList = cast(nn.ModuleList, copied.patch_blocks)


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


class M41SpatialPrunerAdapter(SpatialPrunerAdapter):
    """Adapt the exact M4.1 NaFlex towers and split head to video frames.

    The adapter registers its modules under the same names as the M4.1 export
    below the outer ``adapter.`` prefix. Consequently M6.3.1 can enumerate the
    mapping without fuzzy key rewriting.

    Attributes:
        vision_encoder (nn.Module): Exact frozen M4.1 NaFlex vision tower.
        text_encoder (nn.Module): Frozen M4.1 embeddings and text blocks 0--7.
        head (M41SpatialCore): Exact inherited non-score head tensors.
        hidden_size (int): Fixed hidden width, 768.
        depth (int): Fixed Q-Former depth, eight.
    """

    def __init__(
        self,
        source: Pruner,
        text_prefix: Siglip2TextPrefix,
    ) -> None:
        """Build a production adapter from one authenticated M4.1 model.

        Args:
            source (Pruner): Exact loaded native-NaFlex `both` export model.
            text_prefix (Siglip2TextPrefix): Frozen embeddings and blocks zero
                through seven extracted from the same source model.

        Returns:
            None.

        Raises:
            ValueError: If the source architecture differs from M6.3's pin.
        """
        super().__init__()
        config: PrunerConfig = source.config
        if (
            config.backbone != "naflex"
            or config.vision_depth != 8
            or config.num_queries != 16
            or config.qformer_depth != 8
            or not config.use_psa
            or config.vision_position_mode != "pretrained"
        ):
            raise ValueError("source is not the frozen M4.1 native-NaFlex model")
        # Candidates must not alias the source model: moving or training a
        # candidate must never mutate the authenticated M4.1 reference.
        self.vision_encoder: nn.Module = copy.deepcopy(source.vision_encoder)
        self.text_encoder: nn.Module = text_prefix
        self.vision_encoder.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        self.vision_encoder.eval()
        self.text_encoder.eval()
        self.head: M41SpatialCore = M41SpatialCore(source.head)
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
            ``(B,F,2)``. The M4.1 vision tower returns ``VisionFeatures`` and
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
        if self.assume_no_patch_padding:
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

    def train(self, mode: bool = True) -> M41SpatialPrunerAdapter:
        """Set trainable paths while locking the vision tower and text prefix.

        Calling ``candidate.train()`` recursively toggles every child module by
        default. The copied vision tower and text prefix are frozen feature
        extractors, so they retain evaluation behavior while the inherited
        prompt/patch head and model-owned text tail train.

        Args:
            mode (bool): Whether trainable adapter paths should enter train mode.

        Returns:
            M41SpatialPrunerAdapter: This adapter after applying the mode.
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
        """Run the independently owned spatial M4.1 prompt stack.

        Args:
            encoded_text (EncodedText): Frozen text states and mask.
            query_embeddings (torch.Tensor): Spatial queries ``(B,K_s,768)``.

        Returns:
            tuple[torch.Tensor, ...]: One post-query-FFN state per layer.

        """
        return _prompt_forward(
            text_adapter=self.head.text_adapter,
            prompt_input_dropout=self.head.prompt_input_dropout,
            prompt_blocks=self.head.prompt_blocks,
            encoded_text=encoded_text,
            query_embeddings=query_embeddings,
        )

    def spatial_cross_attention(
        self,
        layer_index: int,
        patch_states: torch.Tensor,
        spatial_query_states: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run M4.1 PatchBlock through its exact post-cross residual hook.

        Args:
            layer_index (int): Zero-based M4.1 patch-block index.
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
        delta: torch.Tensor = required_flash_cross_attention(  # (B*F, P, H)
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
        """Run the exact M4.1 PSA and patch-FFN remainder.

        Args:
            layer_index (int): Zero-based M4.1 patch-block index.
            crossed_patches (torch.Tensor): Hook states ``(B,F,P,768)``.
            patch_mask (torch.Tensor): Boolean real-patch mask ``(B,F,P)``.

        Returns:
            torch.Tensor: Completed M4.1 block states ``(B,F,P,768)``.

        Requirements:
            The selected inherited M4.1 patch block owns its global-PSA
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
        if self.assume_no_patch_padding:
            psa_delta = required_flash_self_attention(patch_self_attention, psa_input)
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


class M41PatchScoreHead(PatchScoreHead):
    """Expose the exact M4.1 score MLP under transfer-compatible key names."""

    def __init__(self, source: ScoreHead) -> None:
        """Deep-copy one M4.1 score head into a separately owned target head.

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
        """Produce exact M4.1 raw logits before the outer padding mask.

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
        source (Pruner): Authenticated M4.1 model.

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


def build_m41_temporal_pruner(
    source: Pruner,
    cadence: AddbackCadence,
) -> TrainingPruner:
    """Construct one exact production M6.3 target around an M4.1 export.

    Args:
        source (Pruner): Authenticated M4.1 native-NaFlex model.
        cadence (AddbackCadence): Candidate add-back architecture.

    Returns:
        TrainingPruner: Full three-head target ready for exhaustive transfer.

    Raises:
        ValueError: If ``cadence`` is unsupported.
    """
    text_prefix: Siglip2TextPrefix
    text_tail: Siglip2TextTail
    text_prefix, text_tail = _split_text_encoder(source)
    adapter: M41SpatialPrunerAdapter = M41SpatialPrunerAdapter(source, text_prefix)
    score_source: ScoreHead = cast(ScoreHead, source.head.score_head)
    model_class: (
        type[OneTimeAddbackTrainingPruner] | type[EveryLayerAddbackTrainingPruner]
    )
    if cadence is AddbackCadence.ONE_TIME:
        model_class = OneTimeAddbackTrainingPruner
    elif cadence is AddbackCadence.EVERY_LAYER:
        model_class = EveryLayerAddbackTrainingPruner
    else:
        raise ValueError("unsupported add-back cadence")
    model: TrainingPruner = model_class(
        adapter=adapter,
        temporal_prompt=M41TemporalPromptEncoder(source.head),
        spatial_head=M41PatchScoreHead(score_source),
        joint_head=M41PatchScoreHead(score_source),
        text_tail=text_tail,
        hidden_size=768,
        depth=8,
        temporal_query_count=16,
        num_heads=12,
    )
    # The inference teacher may be wholly frozen. Copies of its prompt,
    # projection, spatial blocks and score heads must nevertheless train.
    model.requires_grad_(True)
    adapter.vision_encoder.requires_grad_(False)
    adapter.text_encoder.requires_grad_(False)
    return model


def build_m41_inference_pruner(
    source: Pruner,
    cadence: AddbackCadence,
) -> InferencePruner:
    """Construct one joint-only production inference model from M4.1.

    Args:
        source (Pruner): Authenticated M4.1 native-NaFlex model.
        cadence (AddbackCadence): Candidate add-back architecture.

    Returns:
        InferencePruner: Joint-only target with no auxiliary heads.

    Raises:
        ValueError: If ``cadence`` is unsupported.
    """
    model_class: type[OneTimeAddbackPruner] | type[EveryLayerAddbackPruner]
    if cadence is AddbackCadence.ONE_TIME:
        model_class = OneTimeAddbackPruner
    elif cadence is AddbackCadence.EVERY_LAYER:
        model_class = EveryLayerAddbackPruner
    else:
        raise ValueError("unsupported add-back cadence")
    text_prefix: Siglip2TextPrefix
    text_tail: Siglip2TextTail
    text_prefix, text_tail = _split_text_encoder(source)
    return model_class(
        adapter=M41SpatialPrunerAdapter(source, text_prefix),
        temporal_prompt=M41TemporalPromptEncoder(source.head),
        joint_head=M41PatchScoreHead(cast(ScoreHead, source.head.score_head)),
        text_tail=text_tail,
        hidden_size=768,
        depth=8,
        temporal_query_count=16,
        num_heads=12,
    )
