# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reuse M6.11's temporal computation without retaining its frozen spatial model.

M6.12 caches eight frozen V8 mean summaries per frame and complete text-tower
outputs. Shapes use B videos, L layers, F frames, H temporal channels and T
text tokens. The frozen feature checkpoint belongs to the cache/run contract,
not the temporal model's state dictionary.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

import torch
from stove.pruner._blocks import _Dimensions, PromptBlock
from stove.temporal_pruner._activation_checkpointing import _checkpoint_module
from stove.temporal_pruner._blocks import TemporalBlock
from stove.temporal_pruner._heads import TemporalRelevanceHead
from stove.temporal_pruner._m41 import M41TemporalPromptEncoder
from stove.temporal_pruner._model import _Timing, EncodedText
from stove.temporal_pruner._position import LearnedNormalizedPosition1D
from stove.temporal_pruner._scorer_fusion import ScorerFusionPruner
from stove.temporal_pruner._temporal_only import TemporalFrameOutput
from torch import nn


class V8TemporalPromptEncoder(M41TemporalPromptEncoder):
    """Route V8 weights into M6.11's unchanged regularized prompt program.

    Attributes:
        text_adapter (nn.Linear): Independent V8 text-projection copy.
        prompt_input_dropout (nn.Dropout): M6.11 input dropout, probability 0.1.
        prompt_blocks (nn.ModuleList): M6.11 prompt blocks initialized from V8.
    """

    def __init__(
        self,
        text_projection: Mapping[str, torch.Tensor],
        scorer: Mapping[str, torch.Tensor],
        *,
        text_hidden_size: int,
        dimensions: _Dimensions,
        depth: int,
    ) -> None:
        """Copy V8's bridge, joint attention and separate query/text FFNs.

        Args:
            text_projection (Mapping[str, torch.Tensor]): V8 ``text_proj`` state.
            scorer (Mapping[str, torch.Tensor]): V8 ``scorer`` state.
            text_hidden_size (int): Text-tower width; 1152 in production.
            dimensions (_Dimensions): Residual/attention/FFN dimensions.
            depth (int): Number of aligned layers; eight in production.
        Returns:
            None.
        Requirements:
            The checkpoint is V8. Its last text FFN is absent because unused;
            M6.11 keeps that FFN frozen to preserve its training dropout draws.
            Loading weights does not copy V8's zero-dropout module attributes.
        """
        # Reuse the inherited forward, but build only its real prompt components.
        nn.Module.__init__(self)
        self.text_adapter: nn.Linear = nn.Linear(
            text_hidden_size, dimensions.hidden_size
        )
        self.text_adapter.load_state_dict(text_projection)
        self.prompt_input_dropout: nn.Dropout = nn.Dropout(0.1)
        self.prompt_blocks: nn.ModuleList = nn.ModuleList(
            PromptBlock(dimensions) for _ in range(depth)
        )
        for index, module in enumerate(self.prompt_blocks):
            block: PromptBlock = cast(PromptBlock, module)
            prefix: str = f"backbone.layers.{index}."
            destinations: tuple[tuple[str, nn.Module], ...] = (
                ("instruction_self_attn.layer_norm", block.prompt_layernorm),
                ("instruction_self_attn.attn", block.self_attention),
                ("instruction_ffn.layer_norm", block.query_ffn_layernorm),
                ("instruction_ffn.mlp.0", block.query_ffn.input_projection),
                ("instruction_ffn.mlp.2", block.query_ffn.output_projection),
            )
            if index < depth - 1:
                destinations += (
                    ("text_ffn.layer_norm", block.text_ffn_layernorm),
                    ("text_ffn.mlp.0", block.text_ffn.input_projection),
                    ("text_ffn.mlp.2", block.text_ffn.output_projection),
                )
            for source_name, destination in destinations:
                destination.load_state_dict(
                    {
                        name: scorer[f"{prefix}{source_name}.{name}"]
                        for name in destination.state_dict()
                    }
                )
        last: PromptBlock = cast(PromptBlock, self.prompt_blocks[-1])
        last.text_ffn.requires_grad_(False)
        last.text_ffn_layernorm.requires_grad_(False)


class CachedTemporalPruner(nn.Module):
    """Own only the active M6.11 temporal components for cached frame training.

    Attributes:
        temporal_prompt (M41TemporalPromptEncoder): Independent V8-initialized
            prompt stack, preserving M6.11's dropout and unused-last-FFN freeze.
        temporal_queries (nn.Parameter): Learned temporal queries ``(16,H)``.
        position (LearnedNormalizedPosition1D): Learned frame-position table.
        temporal_blocks (nn.ModuleList): Existing per-layer temporal operations.
        temporal_head (nn.Module): Existing normalized/dropout frame readout.
        depth (int): Number of aligned layers; eight in production.
        hidden_size (int): Summary width; 768 in production.
    """

    def __init__(
        self,
        temporal_prompt: M41TemporalPromptEncoder,
        *,
        hidden_size: int = 768,
        depth: int = 8,
        num_heads: int = 12,
        temporal_query_count: int = 16,
    ) -> None:
        """Own the loaded prompt and initialize the existing temporal operators.

        Args:
            temporal_prompt (M41TemporalPromptEncoder): Independent V8 prompt copy.
            hidden_size (int): Summary width; defaults to 768.
            depth (int): Aligned layer count; defaults to eight.
            num_heads (int): Temporal attention heads; defaults to twelve.
            temporal_query_count (int): New query vectors; defaults to sixteen.
        Returns:
            None.
        Raises:
            ValueError: Prompt layer count or query count differs from the contract.
        Requirements:
            Prompt weights and frozen V8 features come from the same checkpoint.
            New frame queries, positional encoding, blocks and head keep M6.11's
            initialization distributions and 0.1 dropout. Device placement is HF's.
        """
        super().__init__()
        if len(temporal_prompt.prompt_blocks) != depth or temporal_query_count <= 0:
            raise ValueError("temporal prompt depth or query count is invalid")
        self.temporal_prompt: M41TemporalPromptEncoder = temporal_prompt
        self.temporal_queries: nn.Parameter = nn.Parameter(  # (16,H)
            torch.empty(temporal_query_count, hidden_size)
        )
        nn.init.normal_(self.temporal_queries, mean=0.0, std=0.02)
        self.position: LearnedNormalizedPosition1D = LearnedNormalizedPosition1D(
            hidden_size
        )
        self.temporal_blocks: nn.ModuleList = nn.ModuleList(
            TemporalBlock(hidden_size, num_heads) for _ in range(depth)
        )
        self.temporal_head: TemporalRelevanceHead = TemporalRelevanceHead(hidden_size)
        self.depth: int = depth
        self.hidden_size: int = hidden_size

    def enable_activation_checkpointing(self) -> None:
        """Use the unchanged M6.11 prompt/block recomputation boundaries.

        Returns:
            None.
        Requirements:
            Call before Trainer/DDP construction. The frozen V8 producer never
            runs in this model; backward cannot recompute it.
        """
        _checkpoint_module(self.temporal_prompt)
        for block in self.temporal_blocks:
            _checkpoint_module(block)

    def forward(
        self,
        summaries: torch.Tensor,
        text: torch.Tensor,
        timestamps: torch.Tensor,
        valid_frame_mask: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> TemporalFrameOutput:
        """Run M6.11's existing temporal program on independently cached V8 taps.

        Args:
            summaries (torch.Tensor): Frozen mean taps ``(B,L,F,H)``.
            text (torch.Tensor): Frozen full text features ``(B,T,1152)``.
            timestamps (torch.Tensor): Exact sampled seconds ``(B,F)``.
            valid_frame_mask (torch.Tensor): Real-frame validity ``(B,F)``.
            text_mask (torch.Tensor): Real-text validity ``(B,T)``.
        Returns:
            TemporalFrameOutput: Unpooled frame logits and frame validity.
        Requirements:
            Inputs are detached, authenticated and already on the model device.
            Production uses microbatch one, no padding, L=8, H=768 and complete
            two-frame cubes. The temporal objective stays per frame, not cube.
        """
        timing: _Timing = _Timing(
            timestamps,
            valid_frame_mask,
            valid_frame_mask.reshape(valid_frame_mask.shape[0], -1, 2).all(-1),
        )
        encoded: EncodedText = EncodedText(text, text_mask, tuple(text.unbind(dim=0)))
        # The shared program reads only the temporal components registered here.
        # This cast is typing-only; it performs no tensor conversion or adapter work.
        temporal: torch.Tensor = ScorerFusionPruner._temporal_from_summaries(  # (B,F,H)
            cast(ScorerFusionPruner, self),
            timing,
            tuple(summaries.unbind(dim=1)),
            encoded,
        )
        logits: torch.Tensor = self.temporal_head(temporal)  # (B,F)
        return TemporalFrameOutput(logits, valid_frame_mask)

    def forward_summaries(
        self,
        summaries: torch.Tensor,
        text: torch.Tensor,
        timestamps: torch.Tensor,
        valid_frame_mask: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> TemporalFrameOutput:
        """Preserve the M6.11 cached-training/validation interface.

        Args:
            summaries (torch.Tensor): Frozen mean taps ``(B,L,F,H)``.
            text (torch.Tensor): Frozen full text features ``(B,T,1152)``.
            timestamps (torch.Tensor): Exact sampled seconds ``(B,F)``.
            valid_frame_mask (torch.Tensor): Real-frame validity ``(B,F)``.
            text_mask (torch.Tensor): Real-text validity ``(B,T)``.
        Returns:
            TemporalFrameOutput: The ordinary forward's per-frame predictions.
        """
        return self(summaries, text, timestamps, valid_frame_mask, text_mask)


def build_model(checkpoint: Path, *, seed: int = 0) -> CachedTemporalPruner:
    """Load only the V8 prompt weights, not its frozen vision/text towers.

    Args:
        checkpoint (Path): Authenticated M1.8 V8 Stage 3 Epoch 2 checkpoint.
        seed (int): Shared deterministic initialization seed for new temporal work.
    Returns:
        CachedTemporalPruner: CPU model containing only temporal parameters.
    Raises:
        ValueError: The source checkpoint does not identify the V8 architecture.
        RuntimeError: A routed prompt tensor has the wrong shape.
    Requirements:
        The run plan authenticates the checkpoint hash. ``mmap`` reads only the
        prompt tensors copied here; frozen tower storage is never materialized.
    """
    torch.manual_seed(seed)
    payload: dict[str, object] = torch.load(
        checkpoint, map_location="cpu", weights_only=False, mmap=True
    )
    config: Mapping[str, object] = cast(Mapping[str, object], payload["config"])
    if config["qformer_version"] != "v8":
        raise ValueError("M6.12 requires the M1.8 V8 checkpoint")
    hidden_size: int = cast(int, config["vision_hidden"])
    depth: int = cast(int, config["num_qformer_layers"])
    num_heads: int = cast(int, config["num_qformer_heads"])
    dimensions: _Dimensions = _Dimensions(hidden_size, num_heads, 4 * hidden_size)
    prompt: V8TemporalPromptEncoder = V8TemporalPromptEncoder(
        cast(Mapping[str, torch.Tensor], payload["text_proj"]),
        cast(Mapping[str, torch.Tensor], payload["scorer"]),
        text_hidden_size=cast(int, config["text_hidden"]),
        dimensions=dimensions,
        depth=depth,
    )
    return CachedTemporalPruner(
        prompt, hidden_size=hidden_size, depth=depth, num_heads=num_heads
    )
