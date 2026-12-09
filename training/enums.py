# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Typed enums for train_v5's discrete config choices.

``StrEnum`` members ARE their string value, so they compare equal to the string
(``Estimator.STE == "ste"``) and format as it -- drop-in for the existing string
dispatch in ``stove.selection.make_estimator`` and the ``level in ...`` /
``.index(...)`` checks in :mod:`training.freeze.freeze_spec`, while giving pyright
a closed set + a namespace and making a bad ``--set estimator=xyz`` fail loudly.
"""

from __future__ import annotations

from enum import StrEnum


class Estimator(StrEnum):
    """Differentiable-top-K estimator (M2.x); inert when the pruner is frozen."""

    STE = "ste"
    SIGMOID = "sigmoid"
    SIGMOID2 = "sigmoid2"
    LEAKY = "leaky"
    LEAKY2 = "leaky2"
    LEAKY_STE = "leaky_ste"
    MC_PERTURBED = "mc_perturbed"


class CurriculumLevel(StrEnum):
    """Cumulative pruner unfreeze ladder (innermost -> outermost).

    Definition order IS the ladder order: each level trains itself + all inner
    levels. ``TEXT`` is the all-at-once full-pruner unfreeze.
    """

    HEAD = "head"
    QFORMER = "qformer"
    VISION = "vision"
    TEXT = "text"


class McqaConversationMode(StrEnum):
    """Qwen conversation context used for gold-MCQA supervision.

    Attributes:
        CURRENT_ONLY (str): Present only the current question to Qwen.
        NATIVE_HISTORY (str): Present prior valid QA turns as native chat roles.
    """

    CURRENT_ONLY = "current_only"
    NATIVE_HISTORY = "native_history"


class McqaScorerPromptMode(StrEnum):
    """Text context sent to the visual-token scorer for gold MCQA.

    Attributes:
        CURRENT_QUESTION (str): Score the video against the current question.
        FULL_HISTORY (str): Score against an untruncated canonical transcript.
    """

    CURRENT_QUESTION = "current_question"
    FULL_HISTORY = "full_history"
