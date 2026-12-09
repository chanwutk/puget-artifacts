# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Original M4.9 spatial pruner trained at the V2s frozen-cache boundaries."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
from stove.pruner import Siglip2TextPrefix, Siglip2TextTail
from stove.pruner._backbones import NaFlexVisionTail
from stove.pruner._blocks import ScoreHead
from stove.temporal_pruner import EncodedText, SpatialEncoding, TemporalPrunerBatch
from stove.temporal_pruner._activation_checkpointing import (
    _checkpoint_bound_method,
    _checkpoint_module,
)
from stove.temporal_pruner._m41 import (
    _split_text_encoder,
    M41PatchScoreHead,
    M41SpatialPrunerAdapter,
)
from stove.temporal_pruner._model import _TemporalPrunerBase
from torch import nn

from .candidate import CachedM41SpatialPrunerAdapter, prepare_candidate_for_training
from .loss import sample_normalized_weighted_bce


@dataclass(frozen=True)
class SpatialOnlyOutput:
    """Original spatial scores on the existing adjacent-frame cube grid.

    Attributes:
        spatial_logits (torch.Tensor): Raw mean frame logits ``(B,C,P)``.
        valid_cube_mask (torch.Tensor): Complete real-frame pairs ``(B,C)``.
        patch_mask (torch.Tensor): Intersected frame-patch validity ``(B,C,P)``.
    """

    spatial_logits: torch.Tensor
    valid_cube_mask: torch.Tensor
    patch_mask: torch.Tensor


class SpatialOnlyPruner(nn.Module):
    """Own only the original spatial core, score head, and live tower suffixes.

    Attributes:
        adapter (CachedM41SpatialPrunerAdapter): Original spatial paths and
            optionally live vision blocks seven/eight.
        text_tail (nn.Module): Original final four text blocks and normalization.
        spatial_head (M41PatchScoreHead): Original patch score MLP.
    """

    def __init__(
        self,
        *,
        adapter: CachedM41SpatialPrunerAdapter,
        text_tail: nn.Module,
        spatial_head: M41PatchScoreHead,
    ) -> None:
        """Register the three retained branches without temporal initialization.

        Args:
            adapter (CachedM41SpatialPrunerAdapter): Original cached spatial core.
            text_tail (nn.Module): Original live text suffix.
            spatial_head (M41PatchScoreHead): Original spatial scoring weights.

        Returns:
            None.
        """
        super().__init__()
        self.adapter: CachedM41SpatialPrunerAdapter = adapter
        self.text_tail: nn.Module = text_tail
        self.spatial_head: M41PatchScoreHead = spatial_head

    def _clean_patch_layer(
        self,
        layer_index: int,
        patches: torch.Tensor,
        spatial_query_state: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run one original patch block at the existing checkpoint boundary.

        Args:
            layer_index (int): Zero-based original patch-block index.
            patches (torch.Tensor): Incoming states ``(B,F,P,H)``.
            spatial_query_state (torch.Tensor): Aligned queries ``(B,K,H)``.
            patch_mask (torch.Tensor): Real patches ``(B,F,P)``.

        Returns:
            torch.Tensor: Completed original patch states ``(B,F,P,H)``.
        """
        crossed: torch.Tensor = self.adapter.spatial_cross_attention(  # (B,F,P,H)
            layer_index, patches, spatial_query_state, patch_mask
        )
        return self.adapter.spatial_remainder(layer_index, crossed, patch_mask)

    def enable_activation_checkpointing(self) -> None:
        """Reuse the V2s prompt, text, vision, and clean-patch checkpoint policy.

        Returns:
            None.
        """
        _checkpoint_module(self.text_tail)
        if isinstance(self.adapter.vision_encoder, NaFlexVisionTail):
            for block in self.adapter.vision_encoder.layers.values():
                _checkpoint_module(block, tower_attention=True)
        for block in self.adapter.head.prompt_blocks:
            _checkpoint_module(block)
        _checkpoint_bound_method(self, "_clean_patch_layer")

    def forward(self, batch: TemporalPrunerBatch) -> SpatialOnlyOutput:
        """Score only the original spatial path, then mean adjacent frame logits.

        Args:
            batch (TemporalPrunerBatch): Authenticated cached vision/text batch.

        Returns:
            SpatialOnlyOutput: Original clean logits and existing cube masks.

        Requirements:
            Cache dtype, geometry, masks, and complete two-frame cubes satisfy
            the existing cached-adapter contracts. The CPU collator verifies
            all-real patch masks before unmasked Flash attention is enabled.
        """
        encoding: SpatialEncoding = self.adapter.encode_vision(batch)
        prefix: EncodedText = self.adapter.encode_text(batch)
        text: EncodedText = EncodedText(
            self.text_tail(prefix.hidden, prefix.attention_mask), prefix.attention_mask
        )
        queries: torch.Tensor = self.adapter.spatial_query_embeddings(  # (B,K,H)
            batch.patch_mask.shape[0]
        ).to(dtype=text.hidden.dtype)
        states: tuple[torch.Tensor, ...] = self.adapter.prompt_forward(text, queries)
        patches: torch.Tensor = encoding.refined_patches  # (B,F,P,H)
        for layer_index in range(self.adapter.depth):
            patches = self._clean_patch_layer(
                layer_index,
                patches,
                states[layer_index].to(dtype=encoding.refined_patches.dtype),
                batch.patch_mask,
            )
        logits: torch.Tensor  # (B,C,P)
        patch_mask: torch.Tensor  # (B,C,P)
        # Reuse the exact clean V2s scoring convention, including zeroed invalid
        # cells and intersection of the two frame masks (never max/OR pooling).
        logits, patch_mask = _TemporalPrunerBase._pool_patch_logits(
            self.spatial_head(encoding.original_patches, patches), batch.patch_mask
        )
        cube_mask: torch.Tensor = (
            batch.patch_mask.any(dim=-1)
            .reshape(batch.patch_mask.shape[0], -1, 2)  # (B,C)
            .all(dim=-1)
        )
        return SpatialOnlyOutput(logits, cube_mask, patch_mask)


def load_spatial_only_pruner(
    m41_export_dir: Path,
    *,
    expected_contract_sha256: str,
    device: torch.device,
    vision_prefix_depth: int = 6,
    assume_no_patch_padding: bool = False,
) -> SpatialOnlyPruner:
    """Load original authenticated M4.9 Text S1 weights directly into spatial work.

    Args:
        m41_export_dir (Path): Original M4.9 source wrapper; retained legacy name.
        expected_contract_sha256 (str): Externally pinned source-contract digest.
        device (torch.device): Training device; parameters remain FP32.
        vision_prefix_depth (int): Cached vision cut, six for V2s or eight.
        assume_no_patch_padding (bool): Enable existing unmasked spatial Flash.

    Returns:
        SpatialOnlyPruner: Original spatial weights and requested live suffixes.

    Raises:
        ValueError: The vision cut or original Text S1 source is incompatible.
    """
    if vision_prefix_depth not in (6, 8):
        raise ValueError("vision prefix depth must be six or eight")
    # candidate supplies the experiment-path bootstrap for m631. This loader
    # authenticates original selections and policy bytes; no V2s initialization
    # artifact or temporal constructor participates in this model.
    from m631.source import load_source_export, LoadedM49Source

    loaded: LoadedM49Source = load_source_export(
        m41_export_dir, expected_contract_sha256=expected_contract_sha256
    )
    if (
        loaded.identity.source_kind != "m49_text_so400m"
        or loaded.identity.text_layer_count != 27
        or loaded.identity.text_hidden_size != 1152
        or loaded.identity.source_provenance is None
        or loaded.identity.source_provenance.get("stage") != 1
    ):
        raise ValueError("spatial-only training requires original M4.9 Text S1")
    prefix: Siglip2TextPrefix
    tail: Siglip2TextTail
    prefix, tail = _split_text_encoder(loaded.model)
    original: M41SpatialPrunerAdapter = M41SpatialPrunerAdapter(loaded.model, prefix)
    adapter: CachedM41SpatialPrunerAdapter = CachedM41SpatialPrunerAdapter(
        original, vision_prefix_depth=vision_prefix_depth
    )
    adapter.assume_no_patch_padding = assume_no_patch_padding
    model: SpatialOnlyPruner = SpatialOnlyPruner(
        adapter=adapter,
        text_tail=tail,
        spatial_head=M41PatchScoreHead(cast(ScoreHead, loaded.model.head.score_head)),
    )
    model.requires_grad_(True)
    adapter.vision_encoder.requires_grad_(vision_prefix_depth == 6)
    adapter.text_encoder.requires_grad_(False)
    # Release the full source/prefix before moving only the retained branches.
    del loaded, original, prefix
    prepare_candidate_for_training(model, device=device)
    model.train()
    return model


class SpatialOnlyTrainingModule(nn.Module):
    """Expose the single sample-normalized spatial BCE to Hugging Face Trainer.

    Attributes:
        model (SpatialOnlyPruner): Original spatial-only training model.
        pos_weight (float): Frozen spatial negative-to-positive class mass ratio.
    """

    def __init__(
        self,
        model: SpatialOnlyPruner,
        *,
        pos_weight: float,
        activation_checkpointing: bool = True,
    ) -> None:
        """Bind the original spatial model and one view's fixed class weight.

        Args:
            model (SpatialOnlyPruner): Original authenticated spatial model.
            pos_weight (float): Positive finite spatial BCE weight.
            activation_checkpointing (bool): Recompute expensive original layers.

        Returns:
            None.

        Raises:
            ValueError: The positive weight is nonpositive or non-finite.
        """
        super().__init__()
        if not math.isfinite(pos_weight) or pos_weight <= 0:
            raise ValueError("spatial positive weight must be positive and finite")
        self.model: SpatialOnlyPruner = model
        self.pos_weight: float = pos_weight
        self._metric_steps: int = 0
        self._metric_loss: float = 0.0
        if activation_checkpointing:
            model.enable_activation_checkpointing()

    def step_metrics(self, *, reset: bool = False) -> dict[str, float]:
        """Return the average spatial loss for the pending microbatch window.

        Args:
            reset (bool): Clear the logging window after reading it.

        Returns:
            dict[str, float]: Only loss_spatial, or empty before any forward.
        """
        if self._metric_steps == 0:
            return {}
        metrics: dict[str, float] = {
            "loss_spatial": self._metric_loss / self._metric_steps
        }
        if reset:
            self._metric_steps = 0
            self._metric_loss = 0.0
        return metrics

    def forward(self, **inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute only sample-normalized spatial BCE from existing batch inputs.

        Args:
            **inputs (torch.Tensor): Existing collated cache tensors and labels.

        Returns:
            dict[str, torch.Tensor]: Trainer loss output with no auxiliary losses.

        Requirements:
            Authenticated labels contain at least one valid spatial cell per
            sample; Trainer owns autocast, accumulation, sampling and DDP.
        """
        output: SpatialOnlyOutput = self.model(
            TemporalPrunerBatch(
                vision_inputs=inputs["vision"],
                text_inputs=inputs["text"],
                patch_mask=inputs["patch_mask"],
                frame_timestamps=inputs["timestamps"],
                text_attention_mask=inputs["text_mask"],
            )
        )
        valid: torch.Tensor = inputs["valid_patches"] & output.patch_mask  # (B,C,P)
        loss: torch.Tensor = sample_normalized_weighted_bce(  # ()
            output.spatial_logits,
            inputs["target_spatial"],
            valid,
            pos_weight=self.pos_weight,
        ).mean()
        self._metric_steps += 1
        self._metric_loss += float(loss.detach().cpu())
        return {"loss": loss}
