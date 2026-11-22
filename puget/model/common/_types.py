"""Typed tensor containers for the clean single-frame pruner."""

from __future__ import annotations

from dataclasses import dataclass

import torch

@dataclass(frozen=True)
class NaFlexVisionInputs:
    """Hold externally packed NaFlex image patches and their geometry.

    Attributes:
        pixel_values (torch.Tensor): Packed patches with shape ``(B, L, 768)``.
        pixel_attention_mask (torch.Tensor): Real-patch mask with shape
            ``(B, L)``.
        spatial_shapes (torch.Tensor): Patch-grid height and width with shape
            ``(B, 2)``.
    """

    pixel_values: torch.Tensor
    pixel_attention_mask: torch.Tensor
    spatial_shapes: torch.Tensor


@dataclass(frozen=True)
class TextFeatures:
    """Keep encoded text hidden states paired with their validity mask.

    Attributes:
        hidden (torch.Tensor): Text states with shape ``(B_prompt, T, 768)``.
        attention_mask (torch.Tensor): Valid-token mask with shape
            ``(B_prompt, T)``.
    """

    hidden: torch.Tensor
    attention_mask: torch.Tensor


@dataclass(frozen=True)
class VisionFeatures:
    """Keep patch hidden states paired with masks and grid geometry.

    Attributes:
        hidden (torch.Tensor): Patch states with shape ``(B_image, P, 768)``.
        attention_mask (torch.Tensor): Real-patch mask with shape
            ``(B_image, P)``.
        spatial_shapes (torch.Tensor): Patch-grid height and width with shape
            ``(B_image, 2)``.
    """

    hidden: torch.Tensor
    attention_mask: torch.Tensor
    spatial_shapes: torch.Tensor


@dataclass(frozen=True)
class QueryStates:
    """Hold the post-query-FFN state saved by every prompt block.

    Attributes:
        hidden (torch.Tensor): Query states with shape
            ``(B_prompt, Dq, K, 768)``.
    """

    hidden: torch.Tensor
