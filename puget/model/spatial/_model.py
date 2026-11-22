"""The spatial pruner and its tower-to-head adapters."""

from __future__ import annotations

import torch
from torch import nn

from ..common._design import RELEASED_DESIGN
from ._core import Pruner
from ._layers import PrunerHead, initialize_new_module
from ..common._types import QueryStates, VisionFeatures


class SpatialHead(PrunerHead):
    """Adapt SigLIP2 tower features for spatial patch scoring.

    Attributes:
        vision_adapter (nn.Module): Identity adapter for the base vision tower.
    """

    def __init__(self) -> None:
        super().__init__()
        self.text_adapter = nn.Linear(RELEASED_DESIGN.text_width, RELEASED_DESIGN.hidden_size)
        initialize_new_module(self.text_adapter)
        self.vision_adapter = nn.Identity()

    def score_from_query(
        self, vision_features: VisionFeatures, query_states: QueryStates
    ) -> torch.Tensor:
        """Project raw vision states before the existing patch/scoring path.

        Args:
            vision_features (VisionFeatures): Raw states shaped ``(B,P,H_vision)``.
            query_states (QueryStates): Per-layer head-width query states.

        Returns:
            torch.Tensor: Raw patch logits shaped ``(B,P)``.

        Raises:
            ValueError: Raw vision width differs from the pinned design.
        """
        if vision_features.hidden.shape[-1] != RELEASED_DESIGN.vision_width:
            raise ValueError("raw vision width differs from the spatial head design")
        projected: torch.Tensor = self.vision_adapter(vision_features.hidden)  # (B,P,H)
        projected = projected.masked_fill(  # (B,P,H)
            ~vision_features.attention_mask.unsqueeze(-1), 0.0
        )
        return super().score_from_query(
            VisionFeatures(
                projected,
                vision_features.attention_mask,
                vision_features.spatial_shapes,
            ),
            query_states,
        )


def build_head(*, seed: int = 42) -> SpatialHead:
    """Initialize the released spatial head with the original paired seed."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        return SpatialHead()


class SpatialPruner(Pruner):
    """Compose the released spatial head with the pinned SigLIP2 towers."""

    def __init__(self, *, vision_encoder: nn.Module, text_encoder: nn.Module) -> None:
        super().__init__(
            vision_encoder=vision_encoder, text_encoder=text_encoder, head=build_head(),
        )
