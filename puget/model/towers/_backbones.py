"""The SigLIP2 Base NaFlex vision and SO400M text towers used by Puget."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
from torch import nn

from ..common._attention import attention_context
from ..common._design import RELEASED_DESIGN
from ..common._types import NaFlexVisionInputs, VisionFeatures

SIGLIP2_TEXT_LAYER_COUNT = 27
SIGLIP2_TEXT_TAIL_DEPTH = 4

MaskBuilder = Callable[[torch.Tensor, torch.Tensor], torch.Tensor | None]
TextMaskBuilder = Callable[[torch.Tensor, torch.Tensor], torch.Tensor | None]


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
    with attention_context(attention_mask=encoder_mask):
        layer_index: int
        for layer_index in range(start, stop):
            hidden = layers[layer_index](hidden, encoder_mask)  # (N,64,H)
    return hidden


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


class Siglip2TextEncoder(nn.Module):
    """Run the hidden-state path of a matched SigLIP2 text tower.

    Attributes:
        embeddings (nn.Module): Published token and position embeddings.
        encoder (nn.Module): Complete 27-layer SO400M text encoder.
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
            tensor. ``H_text`` is 1152.
        """
        hidden: torch.Tensor = self.embeddings(input_ids=input_ids)  # (B*C,64,H_text)
        encoder_mask: torch.Tensor | None = self._mask_builder(hidden, attention_mask)
        with attention_context(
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
        layers (nn.ModuleList): First 23 SO400M text blocks.
    """

    def __init__(self, source: Siglip2TextEncoder) -> None:
        """Take ownership of the cacheable prefix of a full text encoder.

        Args:
            source (Siglip2TextEncoder): Strictly loaded M4.1 text encoder.

        Returns:
            None.

        Raises:
            TypeError: The published encoder does not expose a module list.
            ValueError: The published encoder does not have 27 blocks.
        """
        super().__init__()
        layers: object = getattr(source.encoder, "layers", None)
        if not isinstance(layers, nn.ModuleList):
            raise TypeError("SigLIP2 text encoder must expose encoder.layers")
        if len(layers) != SIGLIP2_TEXT_LAYER_COUNT:
            raise ValueError("SigLIP2 text encoder must have 27 layers")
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
            ValueError: The published encoder does not have 27 blocks.
        """
        super().__init__()
        layers: object = getattr(source.encoder, "layers", None)
        if not isinstance(layers, nn.ModuleList):
            raise TypeError("SigLIP2 text encoder must expose encoder.layers")
        if len(layers) != SIGLIP2_TEXT_LAYER_COUNT:
            raise ValueError("SigLIP2 text encoder must have 27 layers")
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
