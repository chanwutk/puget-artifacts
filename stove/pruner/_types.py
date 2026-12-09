# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Typed tensor containers for the clean single-frame pruner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

import torch

BackboneKind: TypeAlias = Literal["patch32", "naflex"]
VisionPositionMode: TypeAlias = Literal["pretrained", "none", "global"]

# Exported global-position models require this additional input alongside the
# route's ordinary pixels/patches. Keep the wire description versioned so a
# downstream backend cannot silently guess coordinate units or axis order.
GLOBAL_TILE_GEOMETRY_CONTRACT: str = (
    "m4.1-global-tile-geometry-v1:int64[B,2]-grid-shapes-and-indices:"
    "row-column:nonoverlapping-256px-canvas-tiles"
)


@dataclass(frozen=True)
class GlobalTileGeometry:
    """Locate independently encoded tiles within their complete image canvas.

    Both tensors use ``(row, column)`` order.  The canvas shape is measured in
    non-overlapping 256-by-256 windows, not backbone patches; each local tile
    therefore spans an 8-by-8 patch grid for either supported global route.

    Attributes:
        tile_grid_shapes (torch.Tensor): Positive int64 canvas shapes with
            shape ``(B, 2)``.
        tile_indices (torch.Tensor): Zero-based int64 tile coordinates with
            shape ``(B, 2)``.
    """

    tile_grid_shapes: torch.Tensor
    tile_indices: torch.Tensor


@dataclass(frozen=True)
class PrunerConfig:
    """Describe the supported architectural choices for a pruner.

    Attributes:
        backbone (BackboneKind): SigLIP2 vision/text checkpoint family.
        vision_depth (int): Number of pretrained vision blocks to execute.
        num_queries (int): Number of learned prompt-query tokens.
        use_psa (bool): Whether every patch block has global self-attention.
        qformer_depth (int): Number of prompt/patch blocks.
        vision_position_mode (VisionPositionMode): Whether the vision tower
            uses its published local learned positional embeddings, no
            positional signal, or positions interpolated over the complete
            tiled image canvas.
    """

    backbone: BackboneKind
    vision_depth: int
    num_queries: int
    use_psa: bool
    qformer_depth: int = 8
    vision_position_mode: VisionPositionMode = "pretrained"

    def __post_init__(self) -> None:
        """Validate every explicit architecture choice.

        Returns:
            None.

        Raises:
            ValueError: If an architecture choice is outside the approved set.
        """
        allowed_depths: frozenset[int] = frozenset({2, 4, 8, 12})
        allowed_queries: frozenset[int] = frozenset({16, 32, 64})
        if self.backbone not in ("patch32", "naflex"):
            raise ValueError(
                f"backbone must be 'patch32' or 'naflex'; got {self.backbone!r}"
            )
        if self.vision_depth not in allowed_depths:
            raise ValueError(
                f"vision_depth must be one of {sorted(allowed_depths)}; "
                f"got {self.vision_depth}"
            )
        if self.qformer_depth not in allowed_depths:
            raise ValueError(
                f"qformer_depth must be one of {sorted(allowed_depths)}; "
                f"got {self.qformer_depth}"
            )
        if self.num_queries not in allowed_queries:
            raise ValueError(
                f"num_queries must be one of {sorted(allowed_queries)}; "
                f"got {self.num_queries}"
            )
        if self.vision_position_mode not in ("pretrained", "none", "global"):
            raise ValueError(
                "vision_position_mode must be 'pretrained', 'none', or 'global'; "
                f"got {self.vision_position_mode!r}"
            )


@dataclass(frozen=True)
class Patch32VisionInputs:
    """Hold already-normalized fixed-resolution image tensors.

    Attributes:
        pixel_values (torch.Tensor): Float image tensor with shape
            ``(B, 3, 256, 256)``.
        global_tile_geometry (GlobalTileGeometry | None): Optional locations
            within complete tiled canvases, required by global positions.
    """

    pixel_values: torch.Tensor
    global_tile_geometry: GlobalTileGeometry | None = None


@dataclass(frozen=True)
class NaFlexVisionInputs:
    """Hold externally packed NaFlex image patches and their geometry.

    Attributes:
        pixel_values (torch.Tensor): Packed patches with shape ``(B, L, 768)``.
        pixel_attention_mask (torch.Tensor): Real-patch mask with shape
            ``(B, L)``.
        spatial_shapes (torch.Tensor): Patch-grid height and width with shape
            ``(B, 2)``.
        global_tile_geometry (GlobalTileGeometry | None): Optional locations
            within complete tiled canvases, required by global positions.
    """

    pixel_values: torch.Tensor
    pixel_attention_mask: torch.Tensor
    spatial_shapes: torch.Tensor
    global_tile_geometry: GlobalTileGeometry | None = None


VisionInputs: TypeAlias = Patch32VisionInputs | NaFlexVisionInputs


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
