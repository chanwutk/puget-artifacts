# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Adapters around the two supported Hugging Face SigLIP2 backbones."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import Any, cast, TypeAlias

import torch
from torch import nn
from torch.nn import functional as F

from ._flash import (
    flash_attention_is_enforced,
    FlashAttentionComponent,
    required_flash_attention_backend,
)
from ._types import (
    GlobalTileGeometry,
    NaFlexVisionInputs,
    Patch32VisionInputs,
    VisionFeatures,
    VisionPositionMode,
)

# Hugging Face model IDs are part of the serialized M4.1 model contract.
PATCH32_MODEL_ID: str = "google/siglip2-base-patch32-256"
NAFLEX_MODEL_ID: str = "google/siglip2-base-patch16-naflex"

# Maximum real-patch sequence certified by the M4.1 NaFlex export contract.
NAFLEX_MAX_PATCHES: int = 3_600

# V1's base tower has twelve blocks. All towers train the final four blocks;
# The SO400M tower therefore caches 23 of 27 instead of 8 of 12 blocks.
SIGLIP2_TEXT_LAYER_COUNT: int = 12
SIGLIP2_TEXT_PREFIX_DEPTH: int = 8
# Shared live text suffix length for base and SO400M.
SIGLIP2_TEXT_TAIL_DEPTH: int = 4


MaskBuilder = Callable[[torch.Tensor, torch.Tensor], torch.Tensor | None]
TextMaskBuilder = Callable[[torch.Tensor, torch.Tensor], torch.Tensor | None]
GlobalTileRecord: TypeAlias = tuple[int, int, int, int]


def _run_text_layers(
    hidden: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    layers: nn.ModuleList,
    start: int,
    stop: int,
    mask_builder: TextMaskBuilder,
) -> torch.Tensor:
    """Run one contiguous SigLIP2 text-block interval.

    Args:
        hidden (torch.Tensor): Chunk states shaped ``(N,64,H)``.
        attention_mask (torch.Tensor): Valid-token mask shaped ``(N,64)``.
        layers (nn.ModuleList): Published text blocks.
        start (int): Inclusive layer index.
        stop (int): Exclusive layer index.
        mask_builder (TextMaskBuilder): Installed HF mask construction.

    Returns:
        torch.Tensor: States after ``layers[start:stop]``.
    """
    encoder_mask: torch.Tensor | None = mask_builder(hidden, attention_mask)
    with _tower_attention_context(attention_mask=encoder_mask):
        layer_index: int
        for layer_index in range(start, stop):
            hidden = layers[layer_index](hidden, encoder_mask)  # (N,64,H)
    return hidden


def _require_sdpa_attention_implementation(
    model: nn.Module,
    *,
    component: FlashAttentionComponent,
) -> None:
    """Reject a real HF tower that could bypass the Flash-only SDPA context.

    Synthetic test towers intentionally omit ``config``. Published Hugging Face
    towers always expose it, and their attention layers dispatch through the
    selected implementation stored on that config.

    Args:
        model (nn.Module): Source Hugging Face tower or a config-less test fake.
        component (FlashAttentionComponent): Audited tower component identity.

    Returns:
        None.

    Raises:
        RuntimeError: A configured tower does not use Hugging Face SDPA.
    """
    if not flash_attention_is_enforced():
        return
    config: object | None = getattr(model, "config", None)
    if config is None:
        return
    implementation: object = getattr(config, "_attn_implementation", None)
    if implementation != "sdpa":
        raise RuntimeError(
            f"{component} must use Hugging Face SDPA before FlashAttention "
            f"can be enforced; got {implementation!r}"
        )


def _tower_attention_context(
    *,
    attention_mask: torch.Tensor | None,
) -> AbstractContextManager[None]:
    """Require Flash for a tower exactly when its attention is unmasked.

    Torch 2.12 rejects every non-null mask in Flash SDPA. The masked branch is
    intentional: partial text chunks and ragged NaFlex batches contain padding
    that must not participate in attention.

    Args:
        attention_mask (torch.Tensor | None): HF attention mask, if any.

    Returns:
        AbstractContextManager[None]: Flash-only CUDA context for an unmasked
        tower, otherwise a no-op context for the currently deferred masked path.
    """
    if not flash_attention_is_enforced():
        return nullcontext()
    if attention_mask is not None:
        return nullcontext()
    return required_flash_attention_backend()


def _validate_global_tile_geometry(
    geometry: GlobalTileGeometry,
    *,
    batch_size: int,
    device: torch.device,
) -> list[GlobalTileRecord]:
    """Validate the fail-closed geometry contract for global positions.

    Args:
        geometry (GlobalTileGeometry): Candidate canvas shapes and tile indices.
        batch_size (int): Number of independently encoded image tiles.
        device (torch.device): Device holding the corresponding image tensors.

    Returns:
        list[GlobalTileRecord]: Host-side ``(rows, columns, row, column)``
        records used for interpolation and slicing.

    Raises:
        ValueError: A tensor has the wrong shape, dtype, device, or values.
    """
    if batch_size <= 0:
        raise ValueError("global tile geometry requires a nonempty batch")
    tensors: tuple[tuple[str, torch.Tensor], ...] = (
        ("tile_grid_shapes", geometry.tile_grid_shapes),
        ("tile_indices", geometry.tile_indices),
    )
    name: str
    tensor: torch.Tensor
    for name, tensor in tensors:
        if tensor.shape != (batch_size, 2):
            raise ValueError(
                f"global {name} must have shape (B, 2); got {tuple(tensor.shape)}"
            )
        if tensor.dtype != torch.long:
            raise ValueError(f"global {name} must use torch.long")
        if tensor.device != device:
            raise ValueError(
                f"global {name} must be on pixel_values device {device}; "
                f"got {tensor.device}"
            )
    raw_values: list[list[int]] = cast(
        list[list[int]],
        torch.cat((geometry.tile_grid_shapes, geometry.tile_indices), dim=1)
        .detach()
        .cpu()
        .tolist(),
    )
    values: list[GlobalTileRecord] = []
    row_values: list[int]
    for row_values in raw_values:
        tile_rows: int = row_values[0]
        tile_columns: int = row_values[1]
        tile_row: int = row_values[2]
        tile_column: int = row_values[3]
        if tile_rows <= 0 or tile_columns <= 0:
            raise ValueError("global tile grid shapes must be positive")
        if tile_row < 0 or tile_column < 0:
            raise ValueError("global tile indices must be non-negative")
        if tile_row >= tile_rows or tile_column >= tile_columns:
            raise ValueError(
                "global tile indices must be inside their tile grid shapes"
            )
        values.append((tile_rows, tile_columns, tile_row, tile_column))
    return values


def _patch32_position_grid(
    position_weight: torch.Tensor,
    *,
    grid_height: int,
    grid_width: int,
) -> torch.Tensor:
    """Interpolate the learned Patch32 8-by-8 table to a complete canvas.

    Args:
        position_weight (torch.Tensor): Learned table with shape ``(64, H)``.
        grid_height (int): Complete canvas height in Patch32 patch positions.
        grid_width (int): Complete canvas width in Patch32 patch positions.

    Returns:
        torch.Tensor: Global position grid with shape
        ``(grid_height, grid_width, H)``.

    Raises:
        ValueError: The learned table is not the published 8-by-8 geometry.
    """
    if position_weight.ndim != 2 or position_weight.shape[0] != 64:
        raise ValueError("Patch32 position embedding must contain an 8-by-8 table")
    hidden_size: int = int(position_weight.shape[1])
    # Preserve the historical fixed-image path exactly when the canvas is one
    # tile.  Calling interpolate for an unchanged size can still perturb values.
    if (grid_height, grid_width) == (8, 8):
        return position_weight.reshape(8, 8, hidden_size)
    source: torch.Tensor = position_weight.reshape(  # (1, H, 8, 8)
        1, 8, 8, hidden_size
    ).permute(0, 3, 1, 2)
    resized: torch.Tensor = F.interpolate(  # (1, H, Gh, Gw)
        source,
        size=(grid_height, grid_width),
        mode="bicubic",
        align_corners=False,
    )
    return resized.permute(0, 2, 3, 1).reshape(  # (Gh, Gw, H)
        grid_height,
        grid_width,
        hidden_size,
    )


def _naflex_position_grid(
    position_weight: torch.Tensor,
    *,
    grid_height: int,
    grid_width: int,
) -> torch.Tensor:
    """Resize the learned NaFlex 16-by-16 table with HF's exact policy.

    Args:
        position_weight (torch.Tensor): Learned table with shape ``(256, H)``.
        grid_height (int): Complete canvas height in NaFlex patch positions.
        grid_width (int): Complete canvas width in NaFlex patch positions.

    Returns:
        torch.Tensor: Global position grid with shape
        ``(grid_height, grid_width, H)``.

    Raises:
        ValueError: The learned table is not the published 16-by-16 geometry.
    """
    if position_weight.ndim != 2 or position_weight.shape[0] != 256:
        raise ValueError("NaFlex position embedding must contain a 16-by-16 table")
    hidden_size: int = int(position_weight.shape[1])
    source_dtype: torch.dtype = position_weight.dtype
    source: torch.Tensor = (
        position_weight.reshape(16, 16, hidden_size)  # (1, H, 16, 16)
        .permute(2, 0, 1)
        .unsqueeze(0)
    )
    # Match Siglip2VisionEmbeddings.resize_positional_embeddings exactly:
    # antialiased bilinear interpolation is unsupported for reduced precision
    # on CPU, so HF temporarily computes in FP32 and then restores storage dtype.
    if source.device.type == "cpu":
        source = source.to(torch.float32)
    resized: torch.Tensor = F.interpolate(  # (1, H, Gh, Gw)
        source,
        size=(grid_height, grid_width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    ).to(source_dtype)
    return resized.squeeze(0).permute(1, 2, 0)  # (Gh, Gw, H)


def _module_attribute(module: nn.Module, name: str) -> nn.Module:
    """Read and type-check a dynamically exposed Hugging Face submodule.

    Args:
        module (nn.Module): Parent Hugging Face module.
        name (str): Attribute name to read.

    Returns:
        nn.Module: Requested registered child module.

    Raises:
        TypeError: If the requested attribute is not a module.
    """
    value: object = getattr(module, name)
    if not isinstance(value, nn.Module):
        raise TypeError(f"expected {type(module).__name__}.{name} to be nn.Module")
    return value


def _encoder_layers(model: nn.Module) -> list[nn.Module]:
    """Extract the ordered encoder blocks from an HF vision tower.

    Args:
        model (nn.Module): Hugging Face vision tower.

    Returns:
        list[nn.Module]: Ordered encoder blocks.

    Raises:
        TypeError: If the expected encoder/layer structure is absent.
    """
    encoder: nn.Module = _module_attribute(model, "encoder")
    layers_value: object = getattr(encoder, "layers")
    if not isinstance(layers_value, (nn.ModuleList, list, tuple)):
        raise TypeError("expected vision encoder.layers to be an ordered module list")
    layers: list[nn.Module] = list(layers_value)
    if not all(isinstance(layer, nn.Module) for layer in layers):
        raise TypeError("vision encoder.layers contains a non-module value")
    return layers


class _Patch32PositionlessEmbeddings(nn.Module):
    """Apply only the published Patch32 convolutional patch projection.

    Attributes:
        patch_embedding (nn.Conv2d): Pretrained SigLIP patch projection.
    """

    def __init__(self, published_embeddings: nn.Module) -> None:
        """Retain the patch projection and deliberately drop positions.

        Args:
            published_embeddings (nn.Module): Original HF vision embeddings.

        Returns:
            None.

        Raises:
            TypeError: The published patch projection is not a convolution.
        """
        super().__init__()
        patch_embedding: nn.Module = _module_attribute(
            published_embeddings,
            "patch_embedding",
        )
        if not isinstance(patch_embedding, nn.Conv2d):
            raise TypeError("Patch32 patch_embedding must be nn.Conv2d")
        self.patch_embedding: nn.Conv2d = patch_embedding

    def forward(
        self,
        pixel_values: torch.Tensor,
        *,
        interpolate_pos_encoding: bool,
    ) -> torch.Tensor:
        """Project image patches without adding a positional signal.

        Args:
            pixel_values (torch.Tensor): Normalized images ``(B, 3, 256, 256)``.
            interpolate_pos_encoding (bool): Ignored HF-compatible keyword.

        Returns:
            torch.Tensor: Positionless patch tokens ``(B, 64, H)``.
        """
        del interpolate_pos_encoding
        projected: torch.Tensor = self.patch_embedding(  # (B, H, 8, 8)
            pixel_values.to(dtype=self.patch_embedding.weight.dtype)
        )
        return projected.flatten(2).transpose(1, 2)  # (B, 64, H)


class _Patch32GlobalEmbeddings(nn.Module):
    """Project each tile independently and add canvas-relative positions.

    Attributes:
        patch_embedding (nn.Conv2d): Pretrained SigLIP patch projection.
        position_embedding (nn.Embedding): Published learned 8-by-8 table.
    """

    def __init__(self, published_embeddings: nn.Module) -> None:
        """Retain both learned components under their historical state keys.

        Args:
            published_embeddings (nn.Module): Original HF vision embeddings.

        Returns:
            None.

        Raises:
            TypeError: A required published component has the wrong type.
            ValueError: The learned table is not 8 by 8.
        """
        super().__init__()
        patch_embedding: nn.Module = _module_attribute(
            published_embeddings,
            "patch_embedding",
        )
        position_embedding: nn.Module = _module_attribute(
            published_embeddings,
            "position_embedding",
        )
        if not isinstance(patch_embedding, nn.Conv2d):
            raise TypeError("Patch32 patch_embedding must be nn.Conv2d")
        if not isinstance(position_embedding, nn.Embedding):
            raise TypeError("Patch32 position_embedding must be nn.Embedding")
        if position_embedding.num_embeddings != 64:
            raise ValueError("Patch32 position embedding must contain 64 positions")
        self.patch_embedding: nn.Conv2d = patch_embedding
        self.position_embedding: nn.Embedding = position_embedding

    def forward(
        self,
        pixel_values: torch.Tensor,
        geometry_values: list[GlobalTileRecord],
    ) -> torch.Tensor:
        """Add the globally sliced learned position table to local patches.

        Args:
            pixel_values (torch.Tensor): Normalized tiles ``(B, 3, 256, 256)``.
            geometry_values (list[GlobalTileRecord]): Validated canvas shapes
                and per-tile coordinates.

        Returns:
            torch.Tensor: Globally positioned local patch tokens ``(B, 64, H)``.
        """
        projected: torch.Tensor = self.patch_embedding(  # (B, H, 8, 8)
            pixel_values.to(dtype=self.patch_embedding.weight.dtype)
        )
        tokens: torch.Tensor = projected.flatten(2).transpose(1, 2)  # (B, 64, H)
        tile_positions: list[torch.Tensor] = []
        grids_by_shape: dict[tuple[int, int], torch.Tensor] = {}
        batch_index: int
        for batch_index in range(tokens.shape[0]):
            tile_rows: int = geometry_values[batch_index][0]
            tile_columns: int = geometry_values[batch_index][1]
            tile_row: int = geometry_values[batch_index][2]
            tile_column: int = geometry_values[batch_index][3]
            grid_key: tuple[int, int] = (tile_rows, tile_columns)
            if grid_key not in grids_by_shape:
                grids_by_shape[grid_key] = _patch32_position_grid(
                    self.position_embedding.weight,
                    grid_height=8 * tile_rows,
                    grid_width=8 * tile_columns,
                )  # (8*R, 8*C, H)
            global_grid: torch.Tensor = grids_by_shape[grid_key]  # (8*R, 8*C, H)
            local_grid: torch.Tensor = global_grid[
                8 * tile_row : 8 * (tile_row + 1),
                8 * tile_column : 8 * (tile_column + 1),
            ]  # (8, 8, H)
            tile_positions.append(local_grid.reshape(64, -1))
        positions: torch.Tensor = torch.stack(tile_positions, dim=0)  # (B, 64, H)
        return tokens + positions


class _NaFlexPositionlessEmbeddings(nn.Module):
    """Apply only the published NaFlex linear patch projection.

    Attributes:
        patch_embedding (nn.Linear): Pretrained SigLIP2 patch projection.
    """

    def __init__(self, published_embeddings: nn.Module) -> None:
        """Retain the patch projection and deliberately drop positions.

        Args:
            published_embeddings (nn.Module): Original HF vision embeddings.

        Returns:
            None.

        Raises:
            TypeError: The published patch projection is not linear.
        """
        super().__init__()
        patch_embedding: nn.Module = _module_attribute(
            published_embeddings,
            "patch_embedding",
        )
        if not isinstance(patch_embedding, nn.Linear):
            raise TypeError("NaFlex patch_embedding must be nn.Linear")
        self.patch_embedding: nn.Linear = patch_embedding

    def forward(
        self,
        pixel_values: torch.Tensor,
        spatial_shapes: torch.Tensor,
    ) -> torch.Tensor:
        """Project packed patches without interpolation or position addition.

        Args:
            pixel_values (torch.Tensor): Packed patches ``(B, L, 768)``.
            spatial_shapes (torch.Tensor): Unused HF-compatible grids ``(B, 2)``.

        Returns:
            torch.Tensor: Positionless patch tokens ``(B, L, H)``.
        """
        del spatial_shapes
        return self.patch_embedding(
            pixel_values.to(dtype=self.patch_embedding.weight.dtype)
        )


class _NaFlexGlobalEmbeddings(nn.Module):
    """Project 128-pixel tiles and add positions from their global canvas.

    Attributes:
        patch_embedding (nn.Linear): Pretrained SigLIP2 patch projection.
        position_embedding (nn.Embedding): Published learned 16-by-16 table.
    """

    def __init__(self, published_embeddings: nn.Module) -> None:
        """Retain both learned components under their historical state keys.

        Args:
            published_embeddings (nn.Module): Original HF vision embeddings.

        Returns:
            None.

        Raises:
            TypeError: A required published component has the wrong type.
            ValueError: The learned table is not 16 by 16.
        """
        super().__init__()
        patch_embedding: nn.Module = _module_attribute(
            published_embeddings,
            "patch_embedding",
        )
        position_embedding: nn.Module = _module_attribute(
            published_embeddings,
            "position_embedding",
        )
        if not isinstance(patch_embedding, nn.Linear):
            raise TypeError("NaFlex patch_embedding must be nn.Linear")
        if not isinstance(position_embedding, nn.Embedding):
            raise TypeError("NaFlex position_embedding must be nn.Embedding")
        if position_embedding.num_embeddings != 256:
            raise ValueError("NaFlex position embedding must contain 256 positions")
        self.patch_embedding: nn.Linear = patch_embedding
        self.position_embedding: nn.Embedding = position_embedding

    def forward(
        self,
        pixel_values: torch.Tensor,
        geometry_values: list[GlobalTileRecord],
    ) -> torch.Tensor:
        """Add globally sliced positions to each packed 8-by-8 local grid.

        Args:
            pixel_values (torch.Tensor): Packed local patches ``(B, L, 768)``.
            geometry_values (list[GlobalTileRecord]): Validated canvas shapes
                and per-tile coordinates.

        Returns:
            torch.Tensor: Globally positioned patch tokens ``(B, L, H)``.
        """
        tokens: torch.Tensor = self.patch_embedding(  # (B, L, H)
            pixel_values.to(dtype=self.patch_embedding.weight.dtype)
        )
        maximum_length: int = int(tokens.shape[1])
        tile_positions: list[torch.Tensor] = []
        grids_by_shape: dict[tuple[int, int], torch.Tensor] = {}
        batch_index: int
        for batch_index in range(tokens.shape[0]):
            tile_rows: int = geometry_values[batch_index][0]
            tile_columns: int = geometry_values[batch_index][1]
            tile_row: int = geometry_values[batch_index][2]
            tile_column: int = geometry_values[batch_index][3]
            grid_key: tuple[int, int] = (tile_rows, tile_columns)
            if grid_key not in grids_by_shape:
                grids_by_shape[grid_key] = _naflex_position_grid(
                    self.position_embedding.weight,
                    grid_height=8 * tile_rows,
                    grid_width=8 * tile_columns,
                )  # (8*R, 8*C, H)
            global_grid: torch.Tensor = grids_by_shape[grid_key]  # (8*R, 8*C, H)
            local_grid: torch.Tensor = global_grid[
                8 * tile_row : 8 * (tile_row + 1),
                8 * tile_column : 8 * (tile_column + 1),
            ]  # (8, 8, H)
            local_positions: torch.Tensor = local_grid.reshape(64, -1)  # (64, H)
            if maximum_length > 64:
                padding: torch.Tensor = local_positions[0].expand(  # (L-64, H)
                    maximum_length - 64,
                    -1,
                )
                local_positions = torch.cat((local_positions, padding), dim=0)  # (L, H)
            tile_positions.append(local_positions)
        positions: torch.Tensor = torch.stack(tile_positions, dim=0)  # (B, L, H)
        return tokens + positions


class Patch32VisionEncoder(nn.Module):
    """Run the fixed SigLIP2 Patch32 embedding and an approved block prefix.

    Attributes:
        embeddings (nn.Module): Selected Patch32 embedding implementation.
        layers (nn.ModuleList): First ``depth`` published vision blocks.
        post_layernorm (nn.Module | None): Published terminal norm at depth 12.
        depth (int): Number of vision blocks executed.
        position_mode (VisionPositionMode): Local published, absent, or global
            canvas-relative learned positions.
    """

    def __init__(
        self,
        model: nn.Module,
        depth: int,
        *,
        position_mode: VisionPositionMode = "pretrained",
    ) -> None:
        """Take ownership of the relevant submodules from a full HF tower.

        Args:
            model (nn.Module): Loaded ``SiglipVisionModel`` instance.
            depth (int): Approved prefix length in ``{2, 4, 8, 12}``.
            position_mode (VisionPositionMode): Use published learned local
                positions, omit positions, or interpolate them over the whole
                tiled image canvas.

        Returns:
            None.

        Raises:
            RuntimeError: If a real HF tower does not dispatch through SDPA.
            ValueError: If the tower is too shallow or depth is unsupported.
        """
        super().__init__()
        _require_sdpa_attention_implementation(
            model,
            component="patch32_vision_self_attention",
        )
        if position_mode not in ("pretrained", "none", "global"):
            raise ValueError(
                "position_mode must be 'pretrained', 'none', or 'global'; "
                f"got {position_mode!r}"
            )
        if depth not in (2, 4, 8, 12):
            raise ValueError(f"unsupported Patch32 vision depth: {depth}")
        all_layers: list[nn.Module] = _encoder_layers(model)
        if len(all_layers) != 12:
            raise ValueError(
                f"Patch32 tower must have 12 blocks; got {len(all_layers)}"
            )
        published_embeddings: nn.Module = _module_attribute(model, "embeddings")
        if position_mode == "pretrained":
            self.embeddings: nn.Module = published_embeddings
        elif position_mode == "none":
            self.embeddings = _Patch32PositionlessEmbeddings(published_embeddings)
        else:
            self.embeddings = _Patch32GlobalEmbeddings(published_embeddings)
        self.layers: nn.ModuleList = nn.ModuleList(all_layers[:depth])
        self.post_layernorm: nn.Module | None = (
            _module_attribute(model, "post_layernorm") if depth == 12 else None
        )
        self.depth: int = depth
        self.position_mode: VisionPositionMode = position_mode

    def forward(self, inputs: Patch32VisionInputs) -> VisionFeatures:
        """Encode normalized 256-pixel images into an 8-by-8 patch grid.

        Args:
            inputs (Patch32VisionInputs): Fixed-resolution normalized images.

        Returns:
            VisionFeatures: Encoded 64-patch features and uniform metadata.

        Raises:
            ValueError: If the input, global geometry, or resulting patch grid
                violates contract.

        Requirements:
            Each selected Hugging Face vision block returns a tensor directly
            with shape ``(B,64,768)``; wrapped model-output objects are not
            supported by this hot path.
        """
        pixel_values: torch.Tensor = inputs.pixel_values  # (B, 3, 256, 256)
        if pixel_values.ndim != 4 or tuple(pixel_values.shape[1:]) != (3, 256, 256):
            raise ValueError(
                "Patch32 pixel_values must have shape (B, 3, 256, 256); "
                f"got {tuple(pixel_values.shape)}"
            )
        if not torch.is_floating_point(pixel_values):
            raise ValueError("Patch32 pixel_values must use a floating-point dtype")
        hidden: torch.Tensor
        if self.position_mode == "global":
            geometry: GlobalTileGeometry | None = inputs.global_tile_geometry
            if geometry is None:
                raise ValueError(
                    "Patch32 global positions require global_tile_geometry"
                )
            geometry_values: list[GlobalTileRecord] = _validate_global_tile_geometry(
                geometry,
                batch_size=int(pixel_values.shape[0]),
                device=pixel_values.device,
            )
            hidden = self.embeddings(pixel_values, geometry_values)  # (B, 64, 768)
        else:
            # Keep the historical call byte-for-byte equivalent for the two
            # existing position policies.
            hidden = self.embeddings(  # (B, 64, 768)
                pixel_values,
                interpolate_pos_encoding=False,
            )
        with _tower_attention_context(
            attention_mask=None,
        ):
            for layer in self.layers:
                hidden = layer(hidden, None)  # (B, 64, 768)
        if self.post_layernorm is not None:
            hidden = cast(torch.Tensor, self.post_layernorm(hidden))  # (B, 64, 768)
        batch_size: int = hidden.shape[0]
        patch_count: int = hidden.shape[1]
        if patch_count != 64:
            raise ValueError(f"Patch32 tower must emit 64 patches; got {patch_count}")
        mask: torch.Tensor = torch.ones(  # (B, 64)
            (batch_size, patch_count), dtype=torch.bool, device=hidden.device
        )
        shapes: torch.Tensor = torch.full(  # (B, 2)
            (batch_size, 2), 8, dtype=torch.long, device=hidden.device
        )
        return VisionFeatures(hidden=hidden, attention_mask=mask, spatial_shapes=shapes)


class NaFlexVisionEncoder(nn.Module):
    """Run NaFlex embeddings and an approved prefix with patch masking.

    Attributes:
        embeddings (nn.Module): Selected NaFlex embedding implementation.
        layers (nn.ModuleList): First ``depth`` published vision blocks.
        post_layernorm (nn.Module | None): Norm only for a complete published tower.
        depth (int): Number of vision blocks executed.
        position_mode (VisionPositionMode): Local published, absent, or global
            canvas-relative learned positions.
    """

    def __init__(
        self,
        model: nn.Module,
        depth: int,
        *,
        mask_builder: MaskBuilder,
        position_mode: VisionPositionMode = "pretrained",
    ) -> None:
        """Take ownership of the relevant NaFlex tower submodules.

        Args:
            model (nn.Module): Loaded ``Siglip2VisionModel`` instance.
            depth (int): Approved prefix length in ``{2, 4, 8, 12}``.
            mask_builder (MaskBuilder): Build HF-compatible bidirectional masks.
            position_mode (VisionPositionMode): Use published local
                interpolated positions, omit positions, or interpolate the
                learned table over the complete tiled canvas.

        Returns:
            None.

        Raises:
            RuntimeError: If a real HF tower does not dispatch through SDPA.
            ValueError: If the tower is neither the base nor SO400M model.
        """
        super().__init__()
        _require_sdpa_attention_implementation(
            model,
            component="naflex_vision_self_attention",
        )
        if position_mode not in ("pretrained", "none", "global"):
            raise ValueError(
                "position_mode must be 'pretrained', 'none', or 'global'; "
                f"got {position_mode!r}"
            )
        if depth not in (2, 4, 8, 12):
            raise ValueError(f"unsupported NaFlex vision depth: {depth}")
        all_layers: list[nn.Module] = _encoder_layers(model)
        if len(all_layers) not in (12, 27):
            raise ValueError(
                "NaFlex tower must have 12 base or 27 SO400M blocks; "
                f"got {len(all_layers)}"
            )
        published_embeddings: nn.Module = _module_attribute(model, "embeddings")
        if position_mode == "pretrained":
            self.embeddings: nn.Module = published_embeddings
        elif position_mode == "none":
            self.embeddings = _NaFlexPositionlessEmbeddings(published_embeddings)
        else:
            self.embeddings = _NaFlexGlobalEmbeddings(published_embeddings)
        self.layers: nn.ModuleList = nn.ModuleList(all_layers[:depth])
        self.post_layernorm: nn.Module | None = (
            _module_attribute(model, "post_layernorm")
            if depth == len(all_layers)
            else None
        )
        self.depth: int = depth
        self.position_mode: VisionPositionMode = position_mode
        self._mask_builder: MaskBuilder = mask_builder

    def forward(self, inputs: NaFlexVisionInputs) -> VisionFeatures:
        """Encode externally packed patches while isolating padded positions.

        Args:
            inputs (NaFlexVisionInputs): Packed pixels, real-patch mask, and grid.

        Returns:
            VisionFeatures: Variable-length patch states and unchanged metadata.

        Requirements:
            ``pixel_values`` is floating point with shape ``(B,L,768)``;
            ``pixel_attention_mask`` is boolean with shape ``(B,L)`` and each
            row's real patches form one leading contiguous prefix; and
            ``spatial_shapes`` is positive ``torch.long`` with shape ``(B,2)``.
            Each grid area equals its row's real-patch count, no row exceeds
            ``NAFLEX_MAX_PATCHES``, all tensors share one device, and every
            selected Hugging Face vision block returns a tensor directly.

        Raises:
            ValueError: Global-position execution lacks valid matching tile
                geometry.

        """
        pixel_values: torch.Tensor = inputs.pixel_values  # (B, L, 768)
        patch_mask: torch.Tensor = inputs.pixel_attention_mask  # (B, L)
        spatial_shapes: torch.Tensor = inputs.spatial_shapes  # (B, 2)

        # H is 768 for base or 1152 for SO400M; raw pixel width stays 768.
        hidden: torch.Tensor  # (B, L, H)
        if self.position_mode == "global":
            geometry: GlobalTileGeometry | None = inputs.global_tile_geometry
            if geometry is None:
                raise ValueError("NaFlex global positions require global_tile_geometry")
            geometry_values: list[GlobalTileRecord] = _validate_global_tile_geometry(
                geometry,
                batch_size=int(pixel_values.shape[0]),
                device=pixel_values.device,
            )
            local_shape: torch.Tensor = torch.full_like(spatial_shapes, 8)  # (B, 2)
            if not torch.equal(spatial_shapes, local_shape):
                raise ValueError(
                    "NaFlex global positions require every local spatial shape "
                    "to be 8 by 8"
                )
            hidden = self.embeddings(pixel_values, geometry_values)  # (B, L, H)
        else:
            hidden = self.embeddings(  # (B, L, H)
                pixel_values,
                spatial_shapes,
            )
        hidden = hidden.masked_fill(~patch_mask.unsqueeze(-1), 0.0)  # (B, L, H)
        encoder_mask: torch.Tensor | None = self._mask_builder(
            hidden, patch_mask
        )  # (B, 1, L, L) or None
        with _tower_attention_context(
            attention_mask=encoder_mask,
        ):
            for layer in self.layers:
                hidden = layer(hidden, encoder_mask)  # (B, L, H)
                hidden = hidden.masked_fill(  # (B, L, H)
                    ~patch_mask.unsqueeze(-1),
                    0.0,
                )
        if self.post_layernorm is not None:
            hidden = cast(torch.Tensor, self.post_layernorm(hidden))  # (B, L, H)
            hidden = hidden.masked_fill(~patch_mask.unsqueeze(-1), 0.0)  # (B, L, H)
        return VisionFeatures(
            hidden=hidden,
            attention_mask=patch_mask,
            spatial_shapes=spatial_shapes,
        )


class NaFlexVisionTail(nn.Module):
    """Run original vision blocks seven and eight from cached block-six states.

    Original layer indices remain in the module tree so a trained tail can
    overlay a full raw-input encoder without remapping checkpoint keys. The
    cached prefix contains embeddings and the first six blocks; this module
    deliberately owns neither those weights nor a terminal normalization.

    Attributes:
        layers (nn.ModuleDict): Original blocks at keys ``"6"`` and ``"7"``.
        prefix_depth (int): Number of frozen cached vision blocks.
        depth (int): Full inherited executed vision depth, always eight.
    """

    def __init__(self, source: NaFlexVisionEncoder, prefix_depth: int = 6) -> None:
        """Retain only the two requested live blocks and the original HF mask.

        Args:
            source (NaFlexVisionEncoder): Strictly loaded eight-block encoder.
            prefix_depth (int): Frozen cache cut, currently only six supported.

        Returns:
            None.

        Raises:
            ValueError: The source or requested cut differs from six plus two.
        """
        super().__init__()
        if prefix_depth != 6 or source.depth != 8 or len(source.layers) != 8:
            raise ValueError(
                "live NaFlex vision requires six cached plus two live blocks"
            )
        self.layers: nn.ModuleDict = nn.ModuleDict(
            {
                str(index): source.layers[index]
                for index in range(prefix_depth, source.depth)
            }
        )
        self.prefix_depth: int = prefix_depth
        self.depth: int = source.depth
        self._mask_builder: MaskBuilder = source._mask_builder
        self.requires_grad_(True)

    def forward(
        self, prefix_hidden: torch.Tensor, patch_mask: torch.Tensor
    ) -> torch.Tensor:
        """Complete the original encoder without changing its padding policy.

        Args:
            prefix_hidden (torch.Tensor): FP32 block-six residuals ``(N,P,H)``.
            patch_mask (torch.Tensor): Valid-patch mask ``(N,P)``.

        Returns:
            torch.Tensor: Original block-eight residuals ``(N,P,H)``. The caller
            applies the historical BF16 cache cast after this live computation.

        Requirements:
            Every row contains real patches, padded states are exact zero, and
            the cache width and tensors match the inherited encoder. Production
            base vision uses ``H=768`` even with an SO400M text tower.
        """
        hidden: torch.Tensor = prefix_hidden  # (N,P,H)
        encoder_mask: torch.Tensor | None = self._mask_builder(
            hidden, patch_mask
        )  # (N,1,P,P) or None
        with _tower_attention_context(attention_mask=encoder_mask):
            for layer in self.layers.values():
                hidden = layer(hidden, encoder_mask)  # (N,P,H)
                hidden = hidden.masked_fill(~patch_mask.unsqueeze(-1), 0.0)  # (N,P,H)
        return hidden


class Siglip2TextEncoder(nn.Module):
    """Run the hidden-state path of a matched SigLIP2 text tower.

    Attributes:
        embeddings (nn.Module): Published token and position embeddings.
        encoder (nn.Module): Complete published 12- or 27-layer text encoder.
        final_layer_norm (nn.Module): Published terminal text normalization.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        mask_builder: TextMaskBuilder | None = None,
    ) -> None:
        """Take ownership of the text modules that produce token states.

        SigLIP's contrastive projection ``head`` only consumes the pooled final
        token and cannot affect ``last_hidden_state``.  It is intentionally not
        registered here: carrying it would create trainable parameters that
        never receive a gradient in Stage 3 distributed training.

        Args:
            model (nn.Module): Full matched SigLIP2 text tower.
            mask_builder (TextMaskBuilder | None): Optional test seam for the
                bidirectional attention-mask builder.

        Returns:
            None.

        Raises:
            RuntimeError: If a real HF tower does not dispatch through SDPA.
            TypeError: If the tower lacks the expected published submodules.
        """
        super().__init__()
        _require_sdpa_attention_implementation(
            model,
            component="siglip2_text_self_attention",
        )
        self.embeddings: nn.Module = _module_attribute(model, "embeddings")
        self.encoder: nn.Module = _module_attribute(model, "encoder")
        self.final_layer_norm: nn.Module = _module_attribute(model, "final_layer_norm")
        if mask_builder is None:
            from transformers.masking_utils import create_bidirectional_mask

            raw_config: Any = getattr(model, "config")

            def build_mask(
                hidden: torch.Tensor,
                valid: torch.Tensor,
            ) -> torch.Tensor | None:
                """Build the mask used by the installed HF text tower."""
                result: object = create_bidirectional_mask(
                    config=raw_config,
                    inputs_embeds=hidden,
                    attention_mask=valid,
                )
                if result is None or isinstance(result, torch.Tensor):
                    return result
                return cast(Any, result)

            self._mask_builder: TextMaskBuilder = build_mask
        else:
            self._mask_builder = mask_builder

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode one batch of 64-token chunks with all published layers.

        Args:
            input_ids (torch.Tensor): Token IDs with shape ``(B*C, 64)``.
            attention_mask (torch.Tensor): Valid-token mask with the same shape.

        Returns:
            torch.Tensor: Text hidden states shaped ``(B*C,64,H_text)``.

        Requirements:
            The embedding module returns a tensor, the encoder output exposes
            a tensor ``last_hidden_state``, and the final layer norm returns a
            tensor. ``H_text`` is 768 for base or 1152 for SO400M.
        """
        hidden: torch.Tensor = self.embeddings(input_ids=input_ids)  # (B*C,64,H_text)
        encoder_mask: torch.Tensor | None = self._mask_builder(hidden, attention_mask)
        with _tower_attention_context(
            attention_mask=encoder_mask,
        ):
            output: object = self.encoder(
                inputs_embeds=hidden,
                attention_mask=encoder_mask,
            )
        encoded: torch.Tensor = getattr(output, "last_hidden_state")  # (B*C,64,H_text)
        return self.final_layer_norm(encoded)

    def encode_prefix(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run embeddings and all text blocks except the live final four.

        This is the cache boundary used by M6.3. The final four blocks
        and the final layer norm deliberately remain outside the cache so they
        can receive gradients during relevance training.

        Args:
            input_ids (torch.Tensor): Token IDs shaped ``(N,64)``.
            attention_mask (torch.Tensor): Valid-token mask shaped ``(N,64)``.

        Returns:
            torch.Tensor: Prefix states shaped ``(N,64,H_text)``.

        """
        layers: nn.ModuleList = cast(nn.ModuleList, getattr(self.encoder, "layers"))
        hidden: torch.Tensor = self.embeddings(input_ids=input_ids)  # (N,64,H_text)
        return _run_text_layers(
            hidden,
            attention_mask,
            layers=layers,
            start=0,
            stop=len(layers) - SIGLIP2_TEXT_TAIL_DEPTH,
            mask_builder=self._mask_builder,
        )


class Siglip2TextPrefix(nn.Module):
    """Own embeddings and all SigLIP2 text blocks except the final four.

    Attributes:
        embeddings (nn.Module): Published token and position embeddings.
        layers (nn.ModuleList): First 8 base or first 23 SO400M text blocks.
    """

    def __init__(self, source: Siglip2TextEncoder) -> None:
        """Take ownership of the cacheable prefix of a full text encoder.

        Args:
            source (Siglip2TextEncoder): Strictly loaded M4.1 text encoder.

        Returns:
            None.

        Raises:
            TypeError: The published encoder does not expose a module list.
            ValueError: The published encoder does not have 12 or 27 blocks.
        """
        super().__init__()
        layers: object = getattr(source.encoder, "layers", None)
        if not isinstance(layers, nn.ModuleList):
            raise TypeError("SigLIP2 text encoder must expose encoder.layers")
        if len(layers) not in (12, 27):
            raise ValueError("SigLIP2 text encoder must have 12 or 27 layers")
        self.embeddings: nn.Module = source.embeddings
        self.layers: nn.ModuleList = nn.ModuleList(
            list(layers[:-SIGLIP2_TEXT_TAIL_DEPTH])
        )
        self._mask_builder: TextMaskBuilder = source._mask_builder

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run one batch of independent 64-token chunks to the cache cut.

        Args:
            input_ids (torch.Tensor): Token IDs shaped ``(N,64)``.
            attention_mask (torch.Tensor): Valid-token mask shaped ``(N,64)``.

        Returns:
            torch.Tensor: Prefix states shaped ``(N,64,H_text)``.
        """
        hidden: torch.Tensor = self.embeddings(input_ids=input_ids)  # (N,64,H_text)
        return _run_text_layers(
            hidden,
            attention_mask,
            layers=self.layers,
            start=0,
            stop=len(self.layers),
            mask_builder=self._mask_builder,
        )


class Siglip2TextTail(nn.Module):
    """Own and run the final four trainable SigLIP2 text blocks.

    The module consumes flattened cached prefix states because M6.3 stores one
    variable-length record per question. It restores the original independent
    64-token chunks before attention, then flattens them again for the two
    question-query paths.

    Attributes:
        layers (nn.ModuleList): Final four published text blocks.
        final_layer_norm (nn.Module): Published terminal normalization.
    """

    def __init__(self, source: Siglip2TextEncoder) -> None:
        """Take ownership of the trainable suffix of a full text encoder.

        The caller must discard ``source`` after construction. Reusing it would
        register the same four layer objects in two model trees.

        Args:
            source (Siglip2TextEncoder): Strictly loaded M4.1 text encoder.

        Returns:
            None.

        Raises:
            TypeError: The published encoder does not expose a module list.
            ValueError: The published encoder does not have 12 or 27 blocks.
        """
        super().__init__()
        layers: object = getattr(source.encoder, "layers", None)
        if not isinstance(layers, nn.ModuleList):
            raise TypeError("SigLIP2 text encoder must expose encoder.layers")
        if len(layers) not in (12, 27):
            raise ValueError("SigLIP2 text encoder must have 12 or 27 layers")
        self.layers: nn.ModuleList = nn.ModuleList(
            list(layers[-SIGLIP2_TEXT_TAIL_DEPTH:])
        )
        self.final_layer_norm: nn.Module = source.final_layer_norm
        self._mask_builder: TextMaskBuilder = source._mask_builder

    def forward(
        self,
        prefix_hidden: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Finish cached prefix states without mixing independent chunks.

        Args:
            prefix_hidden (torch.Tensor): Cached states shaped ``(B,C*64,H_text)``.
            attention_mask (torch.Tensor): Valid-token mask shaped ``(B,C*64)``.

        Returns:
            torch.Tensor: Final text states shaped ``(B,C*64,H_text)``.

        Requirements:
            ``1 <= C <= 16`` and every batch row contains at least one real
            chunk. Padding added while batching uses complete 64-token chunks.
        """
        batch_size: int = prefix_hidden.shape[0]
        token_count: int = prefix_hidden.shape[1]
        hidden_size: int = prefix_hidden.shape[2]
        chunk_count: int = token_count // 64
        flat_hidden: torch.Tensor = prefix_hidden.reshape(  # (B*C,64,H)
            batch_size * chunk_count, 64, hidden_size
        )
        flat_mask: torch.Tensor = attention_mask.reshape(  # (B*C,64)
            batch_size * chunk_count, 64
        )
        real_chunks: torch.Tensor = flat_mask.any(dim=1)  # (B*C,)
        real_hidden: torch.Tensor = flat_hidden[real_chunks]  # (C_real,64,H)
        real_mask: torch.Tensor = flat_mask[real_chunks]  # (C_real,64)
        real_hidden = _run_text_layers(
            real_hidden,
            real_mask,
            layers=self.layers,
            start=0,
            stop=len(self.layers),
            mask_builder=self._mask_builder,
        )
        real_hidden = self.final_layer_norm(real_hidden)  # (C_real,64,H)
        encoded: torch.Tensor = real_hidden.new_zeros(  # (B*C,64,H)
            batch_size * chunk_count, 64, hidden_size
        )
        encoded = torch.index_copy(
            encoded,
            0,
            real_chunks.nonzero().flatten(),
            real_hidden,
        )
        hidden: torch.Tensor = encoded.reshape(  # (B,C*64,H)
            batch_size, token_count, hidden_size
        )
        return hidden.masked_fill(~attention_mask.unsqueeze(-1), 0.0)


def load_pretrained_backbones(
    backbone: str,
    depth: int,
    *,
    revision: str | None,
    vision_position_mode: VisionPositionMode = "pretrained",
) -> tuple[nn.Module, Siglip2TextEncoder]:
    """Load matched pretrained towers and construct the correct adapters.

    Imports are local so CPU unit tests do not require Transformers or network
    access merely to import :mod:`stove.pruner`.

    Args:
        backbone (str): ``"patch32"`` or ``"naflex"``.
        depth (int): Vision block prefix length.
        revision (str | None): Optional immutable Hugging Face revision.
        vision_position_mode (VisionPositionMode): Published local positions,
            no positional signal, or global canvas-relative positions.

    Returns:
        tuple[nn.Module, Siglip2TextEncoder]: Vision and text adapters.

    Raises:
        ValueError: If ``backbone`` is unsupported.
    """
    # ``from_pretrained`` accepts a heterogeneous open-ended keyword surface;
    # keep one shared mapping so vision and text cannot drift in dispatch mode.
    pretrained_kwargs: dict[str, Any] = {"attn_implementation": "sdpa"}
    if revision is not None:
        pretrained_kwargs["revision"] = revision
    if backbone == "patch32":
        # Fixed Patch32 is published in the original SigLIP module layout.
        # https://huggingface.co/google/siglip2-base-patch32-256
        from transformers import SiglipTextModel, SiglipVisionModel

        raw_vision: nn.Module = SiglipVisionModel.from_pretrained(
            PATCH32_MODEL_ID,
            **pretrained_kwargs,
        )
        raw_text: nn.Module = SiglipTextModel.from_pretrained(
            PATCH32_MODEL_ID,
            **pretrained_kwargs,
        )
        vision: nn.Module = Patch32VisionEncoder(
            raw_vision,
            depth,
            position_mode=vision_position_mode,
        )
    elif backbone == "naflex":
        # NaFlex consumes already patchified pixels plus masks and spatial shape.
        # https://huggingface.co/google/siglip2-base-patch16-naflex
        from transformers import Siglip2TextModel, Siglip2VisionModel
        from transformers.masking_utils import create_bidirectional_mask

        raw_vision = Siglip2VisionModel.from_pretrained(
            NAFLEX_MODEL_ID,
            **pretrained_kwargs,
        )
        raw_text = Siglip2TextModel.from_pretrained(
            NAFLEX_MODEL_ID,
            **pretrained_kwargs,
        )
        raw_config: Any = getattr(raw_vision, "config")

        def build_mask(
            hidden: torch.Tensor,
            valid: torch.Tensor,
        ) -> torch.Tensor | None:
            """Build the exact mask expected by the installed HF attention path."""
            result: object = create_bidirectional_mask(
                config=raw_config,
                inputs_embeds=hidden,
                attention_mask=valid,
            )
            if result is None or isinstance(result, torch.Tensor):
                return result
            # Flex-attention BlockMask is valid at runtime but cannot be expressed
            # in this package's torch-only type boundary.
            return cast(Any, result)

        vision = NaFlexVisionEncoder(
            raw_vision,
            depth,
            mask_builder=build_mask,
            position_mode=vision_position_mode,
        )
    else:
        raise ValueError(f"unsupported backbone: {backbone!r}")
    return vision, Siglip2TextEncoder(raw_text)
