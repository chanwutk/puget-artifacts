# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Compose the existing NaFlex adapters and Q-former into the M4.9 ladder."""

from __future__ import annotations

import re
from typing import cast, TYPE_CHECKING

import torch
from stove.pruner import (
    NaFlexVisionEncoder,
    Pruner,
    PrunerConfig,
    PrunerHead,
    QueryStates,
    Siglip2TextEncoder,
    VisionFeatures,
)
from stove.pruner._blocks import _Dimensions, initialize_new_module
from torch import nn

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

from .design import (
    BASE_MODEL_ID,
    BASE_REVISION,
    get_design,
    ModelDesign,
    SO400M_REVISION,
)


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


def _revision(model_id: str, base_revision: str, so400m_revision: str) -> str:
    """Require immutable source commits for either tower.

    Args:
        model_id (str): Exact Hugging Face source.
        base_revision (str): Base tower's forty-character Git commit.
        so400m_revision (str): SO400M tower's forty-character Git commit.

    Returns:
        str: Selected immutable revision.

    Raises:
        ValueError: A revision is unpinned.
    """
    revision: str = base_revision if model_id == BASE_MODEL_ID else so400m_revision
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("M4.9 requires a full immutable Hugging Face commit")
    return revision


def load_model(
    design_name: str,
    *,
    so400m_revision: str = SO400M_REVISION,
    base_revision: str = BASE_REVISION,
) -> M49Pruner:
    """Load only the requested tower sources and verify their architecture.

    Args:
        design_name (str): Fixed M4.9 model cell.
        so400m_revision (str): Resolved immutable SO400M commit.
        base_revision (str): Immutable M4.1 base source commit.

    Returns:
        M49Pruner: Full model; caller selects device, freezing and stage.

    Raises:
        ValueError: Revision or checkpoint dimensions differ from the design.
    """
    from transformers import Siglip2TextModel, Siglip2VisionModel
    from transformers.masking_utils import create_bidirectional_mask

    design: ModelDesign = get_design(design_name)
    # HF towers are loaded individually because the text-only arm mixes sources.
    # https://huggingface.co/docs/transformers/model_doc/siglip2
    vision: Siglip2VisionModel = Siglip2VisionModel.from_pretrained(
        design.vision_model_id,
        revision=_revision(design.vision_model_id, base_revision, so400m_revision),
        attn_implementation="sdpa",
    )
    text: Siglip2TextModel = Siglip2TextModel.from_pretrained(
        design.text_model_id,
        revision=_revision(design.text_model_id, base_revision, so400m_revision),
        attn_implementation="sdpa",
    )
    if (
        vision.config.hidden_size != design.vision_width
        or text.config.hidden_size != design.text_width
    ):
        raise ValueError("pretrained tower widths differ from the M4.9 design")
    expected_text_layers: int = 12 if design.text_model_id == BASE_MODEL_ID else 27
    if text.config.num_hidden_layers != expected_text_layers:
        raise ValueError("pretrained text depth differs from the M4.9 design")

    def mask_builder(hidden: torch.Tensor, valid: torch.Tensor) -> torch.Tensor | None:
        """Build the installed HF NaFlex bidirectional mask.

        Args:
            hidden (torch.Tensor): Vision states shaped ``(B,P,H_vision)``.
            valid (torch.Tensor): Valid-patch mask shaped ``(B,P)``.

        Returns:
            torch.Tensor | None: SDPA mask or no mask for a dense sequence.
        """
        return cast(
            torch.Tensor | None,
            create_bidirectional_mask(
                config=vision.config, inputs_embeds=hidden, attention_mask=valid
            ),
        )

    return M49Pruner(
        design,
        vision_encoder=NaFlexVisionEncoder(
            vision, design.vision_depth, mask_builder=mask_builder
        ),
        text_encoder=Siglip2TextEncoder(text),
    )


def load_tokenizer(
    design_name: str,
    *,
    so400m_revision: str = SO400M_REVISION,
    base_revision: str = BASE_REVISION,
) -> PreTrainedTokenizerBase:
    """Load the tokenizer from the text source, including mixed-tower cells.

    Args:
        design_name (str): Fixed model cell.
        so400m_revision (str): Immutable SO400M source commit.
        base_revision (str): Immutable base source commit.

    Returns:
        PreTrainedTokenizerBase: Selected source's fast/slow tokenizer.
    """
    from transformers import AutoTokenizer

    design: ModelDesign = get_design(design_name)
    # Use full untruncated tokenization; M4.1's chunk helper owns EOS/padding.
    # https://huggingface.co/docs/transformers/main_classes/tokenizer
    return AutoTokenizer.from_pretrained(
        design.text_model_id,
        revision=_revision(design.text_model_id, base_revision, so400m_revision),
    )
