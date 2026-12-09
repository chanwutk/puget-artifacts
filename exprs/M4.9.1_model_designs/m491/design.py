# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The fixed four-cell whole-frame NaFlex tower ladder."""

from __future__ import annotations

from dataclasses import asdict, dataclass

# These IDs are model choices, not tunable recipe parameters.
BASE_MODEL_ID: str = "google/siglip2-base-patch16-naflex"
SO400M_MODEL_ID: str = "google/siglip2-so400m-patch16-naflex"
# Match the immutable base revision used by M4.1 corpus-v5.
BASE_REVISION: str = "b53b807d3a2d5e2b3911292f2d69e5341cdc064c"
# Both SO400M towers and its tokenizer come from this exact NaFlex release.
SO400M_REVISION: str = "cc24074f717b612951c2dead130904ab9b65a81e"


@dataclass(frozen=True)
class ModelDesign:
    """Describe one tower choice while holding the M4.1 head structure fixed.

    Attributes:
        name (str): Stable experiment cell name.
        vision_model_id (str): Pretrained NaFlex vision source.
        text_model_id (str): Pretrained NaFlex text and tokenizer source.
        vision_width (int): Raw vision feature width.
        text_width (int): Raw text feature width.
        hidden_size (int): Head residual/query width.
        vision_depth (int): Executed pretrained vision prefix length.
        qformer_depth (int): Prompt/patch block count.
        num_queries (int): Learned query count.
        num_heads (int): Head attention count, held at M4.1's twelve.
    """

    name: str
    vision_model_id: str
    text_model_id: str
    vision_width: int
    text_width: int
    hidden_size: int
    vision_depth: int = 8
    qformer_depth: int = 8
    num_queries: int = 16
    num_heads: int = 12

    def payload(self) -> dict[str, str | int]:
        """Return the JSON architecture identity.

        Returns:
            dict[str, str | int]: Explicit tower and head dimensions.
        """
        return asdict(self)


# Base/base is the paired control required to attribute the tower effect.
DESIGNS: dict[str, ModelDesign] = {
    "base": ModelDesign("base", BASE_MODEL_ID, BASE_MODEL_ID, 768, 768, 768),
    "text_so400m": ModelDesign(
        "text_so400m", BASE_MODEL_ID, SO400M_MODEL_ID, 768, 1152, 768
    ),
    "both_so400m": ModelDesign(
        "both_so400m", SO400M_MODEL_ID, SO400M_MODEL_ID, 1152, 1152, 768
    ),
    "wide_so400m": ModelDesign(
        "wide_so400m", SO400M_MODEL_ID, SO400M_MODEL_ID, 1152, 1152, 1152
    ),
}


def get_design(name: str) -> ModelDesign:
    """Resolve an explicit cell name without silently choosing a default.

    Args:
        name (str): One of the four fixed model names.

    Returns:
        ModelDesign: Immutable architecture description.

    Raises:
        ValueError: The name is outside the experiment grid.
    """
    if name not in DESIGNS:
        raise ValueError(f"unknown M4.9 model design: {name!r}")
    return DESIGNS[name]
