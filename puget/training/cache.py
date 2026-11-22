"""The original video-training frozen-prefix inputs."""

from __future__ import annotations

from typing import cast
import torch
from torch import nn

from puget.model.towers._backbones import NaFlexVisionTail
from puget.model.common._video import EncodedText, SpatialEncoding, TemporalPrunerBatch
from puget.model.spatial._adapter import M41SpatialCore, M41SpatialPrunerAdapter


class CachedM41SpatialPrunerAdapter(M41SpatialPrunerAdapter):
    """Reuse M4.1 spatial blocks with cached prefixes and optional live vision.

    This adapter preserves every transfer-compatible module name. Only
    ``encode_vision`` and ``encode_text`` change: their batch tensors are
    authenticated cache outputs, never raw tower inputs. The default vision
    cache is post-block-eight BF16. The opt-in block-six cache is FP32; original
    blocks seven/eight run once before the historical BF16 boundary. Frozen text
    residuals are also FP32. Prompt/query and patch/Q-Former paths stay live.

    Attributes:
        vision_encoder (nn.Module): Inert identity or original live vision tail.
        text_encoder (nn.Module): Inert identity for the cached text prefix.
        head (M41SpatialCore): Inherited trainable spatial prompt/patch core.
        vision_prefix_depth (int): Frozen cache cut, six or eight.
        hidden_size (int): Inherited spatial width, 768 in production.
        depth (int): Inherited spatial-core depth.
        assume_no_patch_padding (bool): Authenticated unmasked spatial PSA flag.
    """

    def __init__(
        self, source: M41SpatialPrunerAdapter, *, vision_prefix_depth: int = 8
    ) -> None:
        """Share one strictly loaded adapter's registered modules.

        Args:
            source (M41SpatialPrunerAdapter): Loaded M6.3.1 adapter.
            vision_prefix_depth (int): Keyword-only frozen cache depth; eight
                preserves v1, while six keeps original blocks seven/eight live.

        Returns:
            None.

        Raises:
            ValueError: The requested cache cut is unsupported.
            TypeError: The six-block path lacks the original NaFlex encoder.
        """
        nn.Module.__init__(self)
        if vision_prefix_depth not in (6, 8):
            raise ValueError("vision prefix depth must be six or eight")
        # Frozen outputs are authenticated inputs: retain only an opted-in live
        # suffix, never the multi-GB embeddings/prefix weights.
        self.vision_encoder: nn.Module = nn.Identity()
        if vision_prefix_depth == 6:
            if not isinstance(source.vision_encoder, NaFlexVisionEncoder):
                raise TypeError("live vision tail requires the original NaFlex encoder")
            self.vision_encoder = NaFlexVisionTail(source.vision_encoder)
        self.text_encoder: nn.Module = nn.Identity()
        self.head: M41SpatialCore = source.head
        self.vision_prefix_depth: int = vision_prefix_depth
        self.hidden_size: int = source.hidden_size
        self.depth: int = source.depth
        self.assume_no_patch_padding: bool = source.assume_no_patch_padding

    def encode_vision(self, batch: TemporalPrunerBatch) -> SpatialEncoding:
        """Complete cached vision once for both original/refined patch streams.

        Args:
            batch (TemporalPrunerBatch): Cached patches plus exact patch mask.

        Returns:
            SpatialEncoding: Shared BF16 original/initial refined features.

        Requirements:
            ``vision_inputs`` is authenticated with shape ``(B,F,P,768)``;
            block-eight caches are BF16 and block-six prefix caches are FP32,
            matching ``patch_mask`` on ``(B,F,P)``. Every padded patch vector
            is exact zero, and the cache tensor and mask share one device.
            The six-block live path requires real patches in every frame; the
            CPU collator authenticates the production all-real-patch fast path.

        """
        hidden: torch.Tensor = batch.vision_inputs  # (B,F,P,768)
        if isinstance(self.vision_encoder, NaFlexVisionTail):
            live_hidden: torch.Tensor = self.vision_encoder(  # (B*F,P,H)
                hidden.flatten(0, 1), batch.patch_mask.flatten(0, 1)
            )
            # Match the old fully frozen block-eight cache boundary exactly;
            # storing the block-six residual in BF16 would round too early.
            hidden = live_hidden.reshape_as(hidden).to(torch.bfloat16)  # (B,F,P,H)
        return SpatialEncoding(original_patches=hidden, refined_patches=hidden)

    def train(self, mode: bool = True) -> CachedM41SpatialPrunerAdapter:
        """Train the retained vision tail while keeping inert cache towers frozen.

        Args:
            mode (bool): Whether live adapter paths enter training mode.

        Returns:
            CachedM41SpatialPrunerAdapter: This adapter after applying the mode.
        """
        nn.Module.train(self, mode)
        self.text_encoder.eval()
        if self.vision_prefix_depth == 8:
            self.vision_encoder.eval()
        return self

    def encode_text(self, batch: TemporalPrunerBatch) -> EncodedText:
        """Interpret ``text_inputs`` as cached frozen-prefix features.

        Args:
            batch (TemporalPrunerBatch): Cached text features and token mask.

        Returns:
            EncodedText: Frozen prefix states and exact real-token mask.

        Requirements:
            ``text_inputs`` is authenticated FP32 with shape ``(B,T,H_text)``;
            H_text is 768 for v1 and 1152 for text-SO400M.
            ``text_attention_mask`` is present, boolean, and shaped ``(B,T)``.
            Every padded token vector is exact zero, and both tensors share one
            device. The model-owned text tail consumes these states exactly
            once before either question-query path.

        """
        hidden: torch.Tensor = batch.text_inputs  # (B,T,H_text)
        mask: torch.Tensor = cast(torch.Tensor, batch.text_attention_mask)  # (B,T)
        return EncodedText(hidden=hidden, attention_mask=mask)
