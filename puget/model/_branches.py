"""Spatial features and independent spatial and temporal MLP readouts."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import torch
from torch import nn

from .temporal._layers import TemporalBlock
from .temporal._heads import TemporalRelevanceHead
from .spatial._adapter import SpatialScoreHead, NaFlexSpatialAdapter, _split_text_encoder
from .temporal._prompt import IndependentTemporalPromptEncoder
from .common._design import RELEASED_DESIGN
from .common._video import (
    _compact_text,
    _Timing,
    EncodedText,
    SpatialEncoding,
    TemporalPrunerBatch,
)

from .temporal._pooling import MeanFrameSummary
from .temporal._position import LearnedNormalizedPosition1D


_SPATIAL_FRAME_CHUNK_SIZE = 512


class PugetBranches(nn.Module):
    """Shared spatial path with optional independent temporal scoring."""

    def __init__(
        self,
        *,
        adapter: NaFlexSpatialAdapter,
        temporal_prompt: IndependentTemporalPromptEncoder | None,
        spatial_head: SpatialScoreHead,
        text_tail: nn.Module,
    ) -> None:
        """Take ownership of inherited modules and an independent prompt copy.

        Args:
            adapter (NaFlexSpatialAdapter): Loaded spatial checkpoint's adapter.
            temporal_prompt (IndependentTemporalPromptEncoder): Independently copied prompt.
            spatial_head (SpatialScoreHead): Loaded original score MLP.
            text_tail (nn.Module): Loaded inherited text suffix.

        Returns:
            None.

        Raises:
            ValueError: The temporal prompt aliases the spatial path.

        Requirements:
            All inherited weights are loaded before construction. The temporal
            prompt must be an independent copy, not the spatial prompt itself.
            The adapter and prompt expose exactly ``depth`` aligned layers.
            Device placement belongs to the caller, never the forward path.
        """
        super().__init__()
        hidden_size = RELEASED_DESIGN.hidden_size
        depth = RELEASED_DESIGN.qformer_depth
        num_heads = RELEASED_DESIGN.num_heads
        self.adapter: NaFlexSpatialAdapter = adapter.requires_grad_(False)
        self.text_tail: nn.Module = text_tail.requires_grad_(False)
        self.spatial_head: SpatialScoreHead = spatial_head.requires_grad_(False)
        self.depth: int = depth
        self.summary_poolers = nn.ModuleList()
        if temporal_prompt is None:
            self.temporal_prompt = None
            self.temporal_head = None
            self.train()
            return
        if not adapter.assume_no_patch_padding:
            raise ValueError("The temporal path requires the no-padding cache contract")
        frozen_parameter_ids: set[int] = {
            id(parameter)
            for module in (adapter, text_tail, spatial_head)
            for parameter in module.parameters()
        }
        if any(
            id(parameter) in frozen_parameter_ids
            for parameter in temporal_prompt.parameters()
        ):
            raise ValueError("temporal prompt must not share inherited parameters")
        self.temporal_prompt = temporal_prompt.requires_grad_(True)
        # The final query is saved before the last text update, and no later
        # layer consumes that text. These weights cannot learn from either head.
        # Freeze them instead of scanning for unused DDP parameters each step;
        # the inherited prompt forward remains unchanged.
        last_prompt: nn.Module = temporal_prompt.prompt_blocks[-1]
        last_prompt.get_submodule("text_ffn").requires_grad_(False)
        last_prompt.get_submodule("text_ffn_layernorm").requires_grad_(False)
        self.summary_poolers = nn.ModuleList(
            MeanFrameSummary() for _ in range(depth)
        )
        self.temporal_queries: nn.Parameter = nn.Parameter(  # (K_t,H)
            torch.empty(RELEASED_DESIGN.num_queries, hidden_size)
        )
        nn.init.normal_(self.temporal_queries, mean=0.0, std=0.02)
        self.position: LearnedNormalizedPosition1D = LearnedNormalizedPosition1D(
            hidden_size
        )
        self.temporal_blocks: nn.ModuleList = nn.ModuleList(
            TemporalBlock(hidden_size, num_heads) for _ in range(depth)
        )
        self.temporal_head = TemporalRelevanceHead(hidden_size)
        self.train()

    def train(self, mode: bool = True) -> PugetBranches:
        """Toggle new temporal modules while keeping inherited dropout disabled.

        Args:
            mode (bool): Whether the temporal path enters training mode.

        Returns:
            PugetBranches: This instance with inherited modules in eval mode.
        """
        super().train(mode)
        self.adapter.eval()
        self.text_tail.eval()
        self.spatial_head.eval()
        return self

    def spatial_only_logits(self, batch: TemporalPrunerBatch) -> torch.Tensor:
        """Reuse prompt queries and score at most 512 frames per vision chunk."""
        text = self.adapter.encode_text(batch)
        queries = self.adapter.spatial_query_embeddings(batch.patch_mask.shape[0])
        query_states = self.adapter.prompt_forward(text, queries)
        chunks = []
        for start in range(0, batch.patch_mask.shape[1], _SPATIAL_FRAME_CHUNK_SIZE):
            frames = slice(start, start + _SPATIAL_FRAME_CHUNK_SIZE)
            chunk = replace(
                batch,
                vision_inputs=batch.vision_inputs[:, frames],
                patch_mask=batch.patch_mask[:, frames],
                frame_timestamps=batch.frame_timestamps[:, frames],
                spatial_shapes=cast(torch.Tensor, batch.spatial_shapes)[:, frames],
            )
            encoding = self.adapter.encode_vision(chunk)
            patches = encoding.refined_patches
            for index, query in enumerate(query_states):
                patches = self.adapter.spatial_layer(
                    index, patches, query, chunk.patch_mask,
                    all_patches_valid=True if chunk.all_patches_valid else None,
                )
            chunks.append(self.spatial_head(encoding.original_patches, patches))
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)

    def _spatial_features_with_summaries(
        self, batch: TemporalPrunerBatch, *, finish_spatial: bool = True
    ) -> tuple[SpatialEncoding, tuple[torch.Tensor, ...], EncodedText]:
        """Run the frozen spatial path and collect mean frame summaries.

        Args:
            batch (TemporalPrunerBatch): Existing tower-prefix caches and geometry.
            finish_spatial (bool): False only for mean-cache generation, which
                stops after the final summary tap without its unused PSA/FFN.

        Returns:
            tuple[SpatialEncoding, tuple[torch.Tensor, ...], EncodedText]: Original
                and final refined patches ``(B,F,P,H)``, per-layer summaries
                ``(B,F,H)``, and shared frozen text states ``(B,T,H_text)``.
                No part of the patch scorer runs at this boundary.

        Requirements:
            Existing cache dtype, device, masks, and complete two-frame cube
            contracts hold. Pooling taps are post-cross-attention, before PSA.
            Spatial features and frame summaries do not carry gradients.
            With finish_spatial=False, returned refined patches are the final
            cross-attention states, not scorer-ready spatial states.
        """
        encoding, text = self.encode_tower_outputs(batch)
        return self.summarize_tower_outputs(
            batch, encoding, text, finish_spatial=finish_spatial
        )

    @torch.no_grad()
    def encode_tower_outputs(self, batch: TemporalPrunerBatch) -> tuple[SpatialEncoding, EncodedText]:
        """Run the complete frozen vision and text towers once."""
        encoding = self.adapter.encode_vision(batch)
        text = self.adapter.encode_text(batch)
        if self.temporal_prompt is not None:
            text = EncodedText(
                self.text_tail(text.hidden, text.attention_mask).detach(),
                text.attention_mask,
            )
        return encoding, text

    def summarize_tower_outputs(
        self, batch: TemporalPrunerBatch, encoding: SpatialEncoding, text: EncodedText,
        *, finish_spatial: bool,
    ) -> tuple[SpatialEncoding, tuple[torch.Tensor, ...], EncodedText]:
        """Compute the frozen spatial taps from complete tower outputs."""
        with torch.no_grad():
            if self.temporal_prompt is not None:
                text = EncodedText(
                    text.hidden, text.attention_mask, compact_hidden=_compact_text(text)
                )
            queries: torch.Tensor = self.adapter.spatial_query_embeddings(  # (B,K_s,H)
                batch.patch_mask.shape[0]
            ).to(dtype=text.hidden.dtype)
            spatial_queries: tuple[torch.Tensor, ...] = self.adapter.prompt_forward(
                text, queries
            )
            patches: torch.Tensor = encoding.refined_patches  # (B,F,P,H)
        summaries: list[torch.Tensor] = []
        for layer_index in range(self.depth):
            with torch.no_grad():
                patches = self.adapter.spatial_cross_attention(
                    layer_index,
                    patches,
                    spatial_queries[layer_index].to(dtype=patches.dtype),
                    batch.patch_mask,
                )
            summaries.append(self.summary_poolers[layer_index](patches))
            if not finish_spatial and layer_index == self.depth - 1:
                break
            with torch.no_grad():
                patches = self.adapter.spatial_remainder(
                    layer_index, patches, batch.patch_mask
                )
        return (
            SpatialEncoding(encoding.original_patches, patches),
            tuple(summaries),
            text,
        )

    def _temporal_from_summaries(
        self,
        timing: _Timing,
        summaries: tuple[torch.Tensor, ...],
        text: EncodedText,
    ) -> torch.Tensor:
        """Compute temporal states from spatial summaries and prompt features.

        Args:
            timing (_Timing): Exact frame timestamps and valid frame/cube masks.
            summaries (tuple[torch.Tensor, ...]): One ``(B,F,H)`` summary per layer.
            text (EncodedText): Shared frozen text states ``(B,T,H_text)``.

        Returns:
            torch.Tensor: Final temporal frame states ``(B,F,H)``.
        """
        if self.temporal_prompt is None:
            raise RuntimeError("This checkpoint has no temporal branch")
        queries: torch.Tensor = (
            self.temporal_queries.unsqueeze(0)
            .expand(timing.timestamps.shape[0], -1, -1)  # (B,K_t,H)
            .to(dtype=text.hidden.dtype)
        )
        temporal_queries: tuple[torch.Tensor, ...] = self.temporal_prompt(text, queries)
        state: torch.Tensor = self.position(  # (B,F,H)
            timing.valid_frame_mask,
            assume_no_frame_padding=True,
        ).to(dtype=summaries[0].dtype)
        # Every temporal layer uses the same timestamp/frequency schedule.
        # Reuse FP32 factors within this forward, never across different samples.
        first_block: TemporalBlock = cast(TemporalBlock, self.temporal_blocks[0])
        rope_factors: tuple[torch.Tensor, torch.Tensor] = (  # Each: (B,1,F,D/2)
            first_block.self_attention.rope.position_factors(timing.timestamps)
        )
        for layer_index in range(self.depth):
            state = self.temporal_blocks[layer_index](
                state + summaries[layer_index],
                temporal_queries[layer_index].to(dtype=state.dtype),
                timing.timestamps,
                timing.valid_frame_mask,
                assume_no_frame_padding=True,
                rope_factors=rope_factors,
            )
        return state


class _RawVisionAdapter(NaFlexSpatialAdapter):
    """Preserve the deployment path’s BF16 boundary after the vision tower."""

    def encode_vision(self, batch: TemporalPrunerBatch) -> SpatialEncoding:
        encoded = super().encode_vision(batch)
        if self.assume_no_patch_padding:
            hidden = encoded.original_patches.to(torch.bfloat16)
            return SpatialEncoding(hidden, hidden)
        return encoded


def build_source(spatial, *, use_temporal: bool = True):
    """Build the released architecture, with an optional temporal branch."""
    if use_temporal:
        prefix, tail = _split_text_encoder(spatial)
    else:
        prefix, tail = spatial.text_encoder, torch.nn.Identity()
    adapter = _RawVisionAdapter(spatial, prefix)
    adapter.assume_no_patch_padding = use_temporal
    return PugetBranches(
        adapter=adapter,
        temporal_prompt=IndependentTemporalPromptEncoder(adapter.head) if use_temporal else None,
        spatial_head=SpatialScoreHead(spatial.head.score_head), text_tail=tail,
    )
