# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Parse first-turn LLaVA-Video-178K multiple-choice conversations.

The source annotations store a list of alternating human and GPT messages for
each video.  M4.3 and later data-building stages share the narrower contract
implemented here: keep only the first human/GPT pair, remove presentation-only
prompt text, and recover the labeled choices and reference answer.
"""

from __future__ import annotations

import re
from typing import NamedTuple

# One lettered choice line, for example ``B. On a dark green countertop``.
CHOICE_LINE: re.Pattern[str] = re.compile(r"^([A-Z])\. (.+)$")
# The GPT answer starts with the chosen letter: ``B.`` or ``D. Light pink.``.
ANSWER_LETTER: re.Pattern[str] = re.compile(r"^([A-Z])(?:\.|$)")
# A router input stops before the first lettered choice in either common style.
ROUTER_CHOICE_LINE: re.Pattern[str] = re.compile(r"^\s*[A-E][.)]\s+")


class FirstTurn(NamedTuple):
    """The first multiple-choice question and answer in one conversation.

    Attributes:
        question (str): Cleaned question plus lettered choices, one per line.
        choices (dict[str, str]): Choice text keyed by its uppercase label.
        answer (str): Reference answer label.
    """

    question: str
    choices: dict[str, str]
    answer: str

    @property
    def gold(self) -> str:
        """Return the reference label under the training-data field name.

        Returns:
            str: The same reference label as :attr:`answer`.
        """
        return self.answer


def clean_question(raw: str) -> str:
    """Remove the media placeholder and trailing answer-format instruction.

    This intentionally preserves the M4.3 input contract.  In particular, a
    final line is removed only when it begins with the case-sensitive string
    ``"Please "``; choice text otherwise remains byte-for-byte unchanged.

    Args:
        raw (str): Exact first human turn.

    Returns:
        str: Question stem and choice lines.

    Raises:
        ValueError: If no text remains after cleaning.
    """
    lines: list[str] = raw.replace("<image>", "").strip().split("\n")
    # About 4% of turns have no instruction line; their last line is a choice.
    if lines[-1].startswith("Please "):
        lines = lines[:-1]
    question: str = "\n".join(lines).strip()
    if not question:
        raise ValueError("question is empty after cleaning")
    return question


def parse_first_turn(conversations: object) -> FirstTurn:
    """Parse the first human turn and the GPT answer immediately after it.

    Later conversation turns are deliberately ignored: each source record
    contributes at most one independent MCQA example.

    Args:
        conversations (object): Dynamic JSON ``conversations`` value.

    Returns:
        FirstTurn: Cleaned question, parsed choices, and reference answer.

    Raises:
        ValueError: If the first pair is malformed, contains fewer than two
            choices, or names an answer outside those choices.
    """
    if not isinstance(conversations, list) or len(conversations) < 2:
        raise ValueError("conversation does not start with a human/gpt pair")
    human_raw: object = conversations[0]
    gpt_raw: object = conversations[1]
    if (
        not isinstance(human_raw, dict)
        or not isinstance(gpt_raw, dict)
        or human_raw.get("from") != "human"
        or gpt_raw.get("from") != "gpt"
    ):
        raise ValueError("conversation does not start with a human/gpt pair")
    human_value: object = human_raw.get("value")
    gpt_value: object = gpt_raw.get("value")
    if not isinstance(human_value, str) or not isinstance(gpt_value, str):
        raise ValueError("conversation pair must contain string values")

    question: str = clean_question(human_value)
    choices: dict[str, str] = {}
    for line in question.split("\n"):
        match: re.Match[str] | None = CHOICE_LINE.match(line)
        if match is not None:
            choices[match.group(1)] = match.group(2)
    if len(choices) < 2:
        raise ValueError("question has fewer than two lettered choices")

    answer_match: re.Match[str] | None = ANSWER_LETTER.match(gpt_value.strip())
    if answer_match is None or answer_match.group(1) not in choices:
        raise ValueError("answer letter is missing or not among the choices")
    return FirstTurn(question, choices, answer_match.group(1))


def question_stem(value: str) -> str:
    """Remove choices and formatting instructions from a source question.

    This is the exact normalization used before M4.3 sent questions to Muse.
    Keeping it beside :func:`parse_first_turn` lets later joins reproduce the
    routed text without importing an experiment entrypoint.

    Args:
        value (str): Source question that may contain labeled choices.

    Returns:
        str: Whitespace-normalized question stem shown to the temporal router.

    Raises:
        ValueError: If no question stem remains.
    """
    cleaned: str = value.replace("<image>", "").replace("<video>", "").strip()
    lines: list[str] = []
    for line in cleaned.splitlines():
        if ROUTER_CHOICE_LINE.match(line):
            break
        if line.strip().lower().startswith(("please respond", "please provide")):
            continue
        if line.strip():
            lines.append(line.strip())
    stem: str = " ".join(lines).strip()
    if not stem:
        raise ValueError("question stem is empty")
    return stem
