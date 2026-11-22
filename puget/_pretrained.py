"""Load the pinned pretrained towers and tokenizer for Puget."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, cast

import torch

from .model.towers._text import Siglip2TextEncoder
from .model.towers._vision import NaFlexVisionEncoder
from .model.common._design import BASE_MODEL_ID, BASE_REVISION, SO400M_REVISION, RELEASED_DESIGN
from .model.spatial._model import SpatialPruner

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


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
        raise ValueError("Tower revisions must be full immutable Hugging Face commits")
    return revision


def load_model(
    *,
    so400m_revision: str = SO400M_REVISION,
    base_revision: str = BASE_REVISION,
) -> SpatialPruner:
    """Load only the requested tower sources and verify their architecture.

    Args:
        so400m_revision (str): Resolved immutable SO400M commit.
        base_revision (str): Immutable SigLIP2 Base vision commit.

    Returns:
        SpatialPruner: Full model; caller selects device, freezing and stage.

    Raises:
        ValueError: Revision or checkpoint dimensions differ from the design.
    """
    from transformers import Siglip2TextModel, Siglip2VisionModel
    from transformers.masking_utils import create_bidirectional_mask

    design = RELEASED_DESIGN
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
        raise ValueError("pretrained tower widths differ from the released design")
    if text.config.num_hidden_layers != 27:
        raise ValueError("pretrained text depth differs from the released design")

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

    return SpatialPruner(
        vision_encoder=NaFlexVisionEncoder(
            vision, mask_builder=mask_builder
        ),
        text_encoder=Siglip2TextEncoder(text),
    )


def load_tokenizer(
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

    design = RELEASED_DESIGN
    # Use full untruncated tokenization; the prompt chunking helper owns EOS/padding.
    # https://huggingface.co/docs/transformers/main_classes/tokenizer
    return AutoTokenizer.from_pretrained(
        design.text_model_id,
        revision=_revision(design.text_model_id, base_revision, so400m_revision),
    )
