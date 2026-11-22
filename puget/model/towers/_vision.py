"""SigLIP2 Base NaFlex vision tower and its cached suffix."""

from __future__ import annotations

import torch
from torch import nn

from ..common._attention import attention_context
from ..common._design import RELEASED_DESIGN
from ..common._types import NaFlexVisionInputs, VisionFeatures
from ._common import MaskBuilder, _module_attribute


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


class NaFlexVisionEncoder(nn.Module):
    """Run the first eight SigLIP2 Base NaFlex blocks with published positions."""

    def __init__(self, model: nn.Module, *, mask_builder: MaskBuilder) -> None:
        super().__init__()
        all_layers = _encoder_layers(model)
        if len(all_layers) != 12:
            raise ValueError("Expected the 12-block SigLIP2 Base NaFlex vision tower")
        self.embeddings = _module_attribute(model, "embeddings")
        self.depth = RELEASED_DESIGN.vision_depth
        self.layers = nn.ModuleList(all_layers[:self.depth])
        self._mask_builder = mask_builder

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
            3,600 patches, all tensors share one device, and every
            selected Hugging Face vision block returns a tensor directly.

        """
        pixel_values: torch.Tensor = inputs.pixel_values  # (B, L, 768)
        patch_mask: torch.Tensor = inputs.pixel_attention_mask  # (B, L)
        spatial_shapes: torch.Tensor = inputs.spatial_shapes  # (B, 2)

        hidden = self.embeddings(pixel_values, spatial_shapes)  # (B, L, 768)
        hidden = hidden.masked_fill(~patch_mask.unsqueeze(-1), 0.0)  # (B, L, H)
        encoder_mask: torch.Tensor | None = self._mask_builder(
            hidden, patch_mask
        )  # (B, 1, L, L) or None
        with attention_context(
            attention_mask=encoder_mask,
        ):
            for layer in self.layers:
                hidden = layer(hidden, encoder_mask)  # (B, L, H)
                hidden = hidden.masked_fill(  # (B, L, H)
                    ~patch_mask.unsqueeze(-1),
                    0.0,
                )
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
        with attention_context(attention_mask=encoder_mask):
            for layer in self.layers.values():
                hidden = layer(hidden, encoder_mask)  # (N,P,H)
                hidden = hidden.masked_fill(~patch_mask.unsqueeze(-1), 0.0)  # (N,P,H)
        return hidden
