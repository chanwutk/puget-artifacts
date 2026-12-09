# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Differential-learning-rate AdamW groups for M6.3.4."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast, Literal, Mapping, TypedDict

import torch
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.trainer_pt_utils import get_parameter_names

LearningRateRole = Literal["inherited", "new_path", "text_tail", "vision_tail", "gates"]

# Fine-tuning the shared top four SigLIP2 text blocks is intentionally much
# slower than either pruner path and does not participate in LR calibration.
TEXT_TAIL_LEARNING_RATE: float = 2.5e-7

# The production candidates populate every cell of this cross-product.
OPTIMIZER_GROUP_NAMES: frozenset[str] = frozenset(
    {
        "inherited_decay",
        "inherited_no_decay",
        "new_path_decay",
        "new_path_no_decay",
        "text_tail_decay",
        "text_tail_no_decay",
    }
)

# These modules belong to the new temporal/joint path. The temporal prompt
# stack starts as an exact M4.1 copy but trains independently at the new-path LR.
_NEW_PATH_PREFIXES: tuple[str, ...] = (
    "joint_head.",
    "temporal_prompt.",
    "temporal_queries",
    "position.",
    "temporal_blocks.",
    "residual_gates.",
    "temporal_head.",
    "summary_poolers.",
)

# Training candidates own the final four SigLIP2 blocks and final layer norm
# under this namespace; embeddings and the frozen prefix stay outside the model.
_TEXT_TAIL_PREFIXES: tuple[str, ...] = ("text_tail.",)


class AdamWParameterGroup(TypedDict):
    """One optimizer group with names retained for calibration diagnostics."""

    params: list[torch.nn.Parameter]
    param_names: tuple[str, ...]
    lr: float
    weight_decay: float
    lr_role: LearningRateRole


@dataclass(frozen=True)
class OptimizerPeaks:
    """Per-role peak learning rates with an optional independent gate rate.

    Attributes:
        inherited (float): Peak for inherited/shared M4.1 parameters.
        new_path (float): Peak for temporal, joint and learned-summary parameters.
        text_tail (float): Peak for the shared final four text blocks.
        vision_tail (float | None): Peak for live vision blocks seven and eight;
            absent when the full vision tower is cached.
        gate (float | None): Separate residual-gate peak; absent keeps the
            legacy new-path rate and optimizer group inventory.
    """

    inherited: float
    new_path: float
    text_tail: float = TEXT_TAIL_LEARNING_RATE
    vision_tail: float | None = None
    gate: float | None = None

    def __post_init__(self) -> None:
        """Require finite positive peaks without constraining their ratio.

        Returns:
            None.

        Raises:
            ValueError: A provided peak is nonpositive or non-finite.
        """
        if (
            not math.isfinite(self.inherited)
            or not math.isfinite(self.new_path)
            or self.inherited <= 0.0
            or self.new_path <= 0.0
            or not math.isfinite(self.text_tail)
            or self.text_tail <= 0.0
            or (
                self.vision_tail is not None
                and (not math.isfinite(self.vision_tail) or self.vision_tail <= 0.0)
            )
            or (
                self.gate is not None
                and (not math.isfinite(self.gate) or self.gate <= 0.0)
            )
        ):
            raise ValueError("optimizer peaks must be positive and finite")

    @classmethod
    def from_multiplier(cls, multiplier: float) -> OptimizerPeaks:
        """Scale both provisional peaks by one calibration multiplier.

        Args:
            multiplier (float): One of the three calibration candidates.

        Returns:
            OptimizerPeaks: Linked peak rates.

        Raises:
            ValueError: The multiplier is unsupported.
        """
        if multiplier not in {0.5, 1.0, 2.0}:
            raise ValueError("LR multiplier must be one of 0.5, 1.0, or 2.0")
        return cls(5e-6 * multiplier, 5e-5 * multiplier)


def _candidate_name(name: str) -> str:
    """Remove the training wrapper's stable ``model.`` prefix.

    Args:
        name (str): A name returned by ``RelevanceTrainingModule``.

    Returns:
        str: Candidate-relative parameter name.
    """
    return name.removeprefix("model.")


def build_parameter_groups(
    model: torch.nn.Module,
    peaks: OptimizerPeaks,
) -> list[AdamWParameterGroup]:
    """Build AdamW cells from model ownership and HF decay rules.

    Hugging Face supplies its standard bias/normalization exclusion. M6.3 adds
    only its explicit query/probe and zero-gate exclusions, plus the inherited
    versus newly allocated learning-rate axis.

    Args:
        model (torch.nn.Module): Concrete relevance training module.
        peaks (OptimizerPeaks): Linked peak rates.

    Returns:
        list[AdamWParameterGroup]: Nonempty groups in stable role/decay order.

    Raises:
        ValueError: The model has no trainable parameters.
    """
    named: dict[str, torch.nn.Parameter] = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if not named:
        raise ValueError("optimizer requires trainable parameters")
    forbidden_patterns: list[str] = [
        r"bias",
        r"layernorm",
        r"rmsnorm",
        r"(?:^|\.)norm(?:$|\.)",
        r"_norm(?:$|\.)",
    ]
    decay_names: set[str] = set(
        get_parameter_names(model, ALL_LAYERNORM_LAYERS, forbidden_patterns)
    )
    rates: Mapping[LearningRateRole, float] = {
        "inherited": peaks.inherited,
        "new_path": peaks.new_path,
        "text_tail": peaks.text_tail,
    }
    if peaks.vision_tail is not None:
        rates = {**rates, "vision_tail": peaks.vision_tail}
    if peaks.gate is not None:
        rates = {**rates, "gates": peaks.gate}
    grouped: dict[
        tuple[LearningRateRole, float], list[tuple[str, torch.nn.Parameter]]
    ] = {}
    for name, parameter in named.items():
        relative: str = _candidate_name(name)
        role: LearningRateRole
        if relative.startswith("adapter.vision_encoder."):
            if peaks.vision_tail is None:
                raise ValueError("live vision blocks require an explicit tail LR")
            role = "vision_tail"
        elif relative.startswith(_TEXT_TAIL_PREFIXES):
            role = "text_tail"
        elif relative.startswith("residual_gates.") and peaks.gate is not None:
            role = "gates"
        elif relative.startswith(_NEW_PATH_PREFIXES):
            role = "new_path"
        else:
            role = "inherited"
        explicit_no_decay: bool = (
            relative
            in {
                "adapter.head.learned_queries",
                "temporal_queries",
            }
            or relative.startswith("residual_gates.")
            or (relative.startswith("summary_poolers.") and relative.endswith(".probe"))
        )
        decay: float = 0.01 if name in decay_names and not explicit_no_decay else 0.0
        grouped.setdefault((role, decay), []).append((name, parameter))
    result: list[AdamWParameterGroup] = []
    for role_value in ("inherited", "new_path", "text_tail", "vision_tail", "gates"):
        role: LearningRateRole = cast(LearningRateRole, role_value)
        for decay in (0.01, 0.0):
            members: list[tuple[str, torch.nn.Parameter]] = grouped.get(
                (role, decay), []
            )
            if members:
                result.append(
                    {
                        "params": [parameter for _name, parameter in members],
                        "param_names": tuple(name for name, _parameter in members),
                        "lr": rates[role],
                        "weight_decay": decay,
                        "lr_role": role,
                    }
                )
    return result


def create_adamw(groups: list[AdamWParameterGroup]) -> torch.optim.AdamW:
    """Create fused CUDA AdamW when available.

    Args:
        groups (list[AdamWParameterGroup]): Differential-rate parameter groups.

    Returns:
        torch.optim.AdamW: Optimizer using Hugging Face's numerical defaults.
    """
    optimizer_groups: list[dict[str, object]] = cast(list[dict[str, object]], groups)
    return torch.optim.AdamW(
        optimizer_groups,
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=torch.cuda.is_available(),
    )
