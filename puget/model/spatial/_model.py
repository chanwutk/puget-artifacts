"""Compose the existing NaFlex adapters and Q-former into the M4.9 ladder."""

from __future__ import annotations

import torch
from torch import nn

from ..common._design import ModelDesign
from ._core import Pruner
from ..common._prompt import _Dimensions
from ._layers import PrunerHead, initialize_new_module
from ..common._types import PrunerConfig, QueryStates, VisionFeatures


class M49Head(PrunerHead):
    """Reuse all M4.1 blocks with explicit tower-to-head adapters.

    Attributes:
        design (ModelDesign): Tower and head dimensions.
        vision_adapter (nn.Module): Identity or learned raw-vision projection.
    """

    def __init__(self, design: ModelDesign) -> None:
        """Build the head at width 768 or 1152.

        Args:
            design (ModelDesign): Explicit tower/head design.

        Returns:
            None.

        """
        super().__init__(
            num_queries=design.num_queries,
            depth=design.qformer_depth,
            use_psa=True,
            _dimensions=_Dimensions(
                design.hidden_size, design.num_heads, 4 * design.hidden_size
            ),
        )
        self.design: ModelDesign = design
        if design.text_width != design.hidden_size:
            self.text_adapter = nn.Linear(design.text_width, design.hidden_size)
            initialize_new_module(self.text_adapter)
        self.vision_adapter: nn.Module = nn.Identity()
        if design.vision_width != design.hidden_size:
            self.vision_adapter = nn.Linear(design.vision_width, design.hidden_size)
            initialize_new_module(self.vision_adapter)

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
        if vision_features.hidden.shape[-1] != self.design.vision_width:
            raise ValueError("raw vision width differs from M4.9 design")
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


def build_head(design: ModelDesign, *, seed: int = 42) -> M49Head:
    """Create paired scratch initialization without changing the caller's RNG.

    Args:
        design (ModelDesign): Explicit head and tower dimensions.
        seed (int): M4.1 paired initialization seed.

    Returns:
        M49Head: New head with identical common weights across width-768 cells.
    """
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        return M49Head(design)


class M49Pruner(Pruner):
    """Use the existing single-frame Pruner interface with M4.9 head widths.

    Attributes:
        design (ModelDesign): Pinned architecture description.
    """

    def __init__(
        self,
        design: ModelDesign,
        *,
        vision_encoder: nn.Module,
        text_encoder: nn.Module,
        seed: int = 42,
    ) -> None:
        """Compose pretrained tower adapters and a paired scratch head.

        Args:
            design (ModelDesign): Tower/head architecture.
            vision_encoder (nn.Module): Truncated native NaFlex tower.
            text_encoder (nn.Module): Full text hidden-state adapter.
            seed (int): Head initialization seed.

        Returns:
            None.
        """
        super().__init__(
            PrunerConfig(
                "naflex",
                design.vision_depth,
                design.num_queries,
                True,
                qformer_depth=design.qformer_depth,
            ),
            vision_encoder=vision_encoder,
            text_encoder=text_encoder,
            head=build_head(design, seed=seed),
        )
        self.design: ModelDesign = design
