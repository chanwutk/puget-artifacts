# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Conservative answer and temporal-range parsing for Muse outputs."""

from __future__ import annotations

import json
import math
import re
from typing import cast

from .common import JsonObject, JsonValue, MAX_SELECTED_SECONDS, TimeRange

# Slack for float rounding when comparing summed range lengths to a limit.
LIMIT_TOLERANCE_SECONDS: float = 1e-6


def answer_letter(text: str, choices: dict[str, str]) -> str | None:
    """Parse one model answer into a unique option letter.

    Args:
        text (str): Raw model answer.
        choices (dict[str, str]): Option mapping for text-match fallback.

    Returns:
        str | None: Parsed A-E letter, or None for an ambiguous answer.
    """
    # Markdown emphasis or code ticks around a letter ("**B**") carry no meaning.
    stripped: str = re.sub(r"[*`]", "", text).strip()
    # A reply that is exactly one letter may be lowercase ("b").
    whole: re.Match[str] | None = re.fullmatch(
        r"\s*\(?([A-Ea-e])\)?\s*[.)]?\s*", stripped
    )
    if whole is not None:
        return whole.group(1).upper()
    # Elsewhere only capital letters count, so the article "a" in prose such as
    # "To answer a phone call" is never read as option A.
    standalone_letters: set[str] = set(
        re.findall(r"(?<![A-Za-z])([A-E])(?![A-Za-z])", stripped)
    )
    if len(standalone_letters) > 1:
        return None
    patterns: tuple[str, ...] = (
        r"^\s*\(?([A-E])\)?[.):]\s+",
        r"\b(?i:answer|option)\s*(?i:is|:)?\s*\(?([A-E])\)?(?=[.)\s:]|$)",
    )
    matches: set[str] = set()
    for pattern in patterns:
        matches.update(re.findall(pattern, stripped))
    if len(matches) == 1:
        return next(iter(matches))
    normalized: str = re.sub(r"\W+", " ", stripped).strip().lower()
    text_matches: list[str] = [
        letter
        for letter, choice in choices.items()
        if normalized == re.sub(r"\W+", " ", choice).strip().lower()
    ]
    return text_matches[0] if len(text_matches) == 1 else None


def parse_ranges(
    text: str,
    duration: float,
    *,
    max_ranges: int,
    max_selected_fraction: float,
    max_selected_seconds: float = MAX_SELECTED_SECONDS,
) -> tuple[TimeRange, ...]:
    """Parse, canonicalize, and compactness-check timestamp JSON.

    Args:
        text (str): Raw Muse localization response.
        duration (float): Trusted video duration.
        max_ranges (int): Maximum disjoint ranges.
        max_selected_fraction (float): Maximum selected duration fraction.
        max_selected_seconds (float): Maximum absolute selected duration.

    Returns:
        tuple[TimeRange, ...]: Sorted, merged ranges.

    Raises:
        ValueError: If JSON, bounds, or compactness is invalid.
    """
    start_index: int = text.find("{")
    end_index: int = text.rfind("}")
    if start_index < 0 or end_index <= start_index:
        raise ValueError("missing JSON object")
    raw: JsonValue = cast(JsonValue, json.loads(text[start_index : end_index + 1]))
    if not isinstance(raw, dict) or not isinstance(raw.get("ranges"), list):
        raise ValueError("response must contain a ranges array")
    parsed: list[TimeRange] = []
    for item in cast(list[JsonValue], raw["ranges"]):
        if not isinstance(item, dict):
            raise ValueError("each range must be an object")
        start_raw: JsonValue = item.get("start_seconds")
        end_raw: JsonValue = item.get("end_seconds")
        if (
            isinstance(start_raw, bool)
            or isinstance(end_raw, bool)
            or not isinstance(start_raw, (int, float))
            or not isinstance(end_raw, (int, float))
        ):
            raise ValueError("range bounds must be numbers")
        start: float = float(start_raw)
        end: float = float(end_raw)
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("range bounds must be finite")
        if start < 0.0 or end > duration or start >= end:
            raise ValueError("range bounds exceed video duration")
        parsed.append(TimeRange(start, end))
    if not parsed:
        raise ValueError("ranges must not be empty")
    parsed.sort(key=lambda item: (item.start_seconds, item.end_seconds))
    merged: list[TimeRange] = []
    for item in parsed:
        if merged and item.start_seconds <= merged[-1].end_seconds:
            previous: TimeRange = merged[-1]
            merged[-1] = TimeRange(
                previous.start_seconds, max(previous.end_seconds, item.end_seconds)
            )
        else:
            merged.append(item)
    if len(merged) > max_ranges:
        raise ValueError("too many ranges")
    selected_duration: float = sum(
        item.end_seconds - item.start_seconds for item in merged
    )
    # The tolerance absorbs float summation error, so ranges that add up to
    # exactly the limit (e.g. 5 x 2.4 s = 12.000000000000002 s) stay legal.
    if selected_duration > max_selected_seconds + LIMIT_TOLERANCE_SECONDS:
        raise ValueError("selected duration exceeds absolute compactness limit")
    if selected_duration > max_selected_fraction * duration + LIMIT_TOLERANCE_SECONDS:
        raise ValueError("selected duration exceeds compactness limit")
    return tuple(merged)


def rejected_range_guess(text: str) -> list[JsonObject] | None:
    """Extract only numeric timestamp guesses from a rejected response.

    Args:
        text (str): Raw localization response.

    Returns:
        list[JsonObject] | None: Sanitized guesses, or None when none can be parsed.
    """
    start_index: int = text.find("{")
    end_index: int = text.rfind("}")
    if start_index < 0 or end_index <= start_index:
        return None
    try:
        raw: JsonValue = cast(JsonValue, json.loads(text[start_index : end_index + 1]))
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("ranges"), list):
        return None
    guesses: list[JsonObject] = []
    for item in cast(list[JsonValue], raw["ranges"]):
        if not isinstance(item, dict):
            continue
        start_raw: JsonValue = item.get("start_seconds")
        end_raw: JsonValue = item.get("end_seconds")
        if (
            isinstance(start_raw, bool)
            or isinstance(end_raw, bool)
            or not isinstance(start_raw, (int, float))
            or not isinstance(end_raw, (int, float))
        ):
            continue
        guesses.append(
            {"start_seconds": float(start_raw), "end_seconds": float(end_raw)}
        )
    return guesses or None


def range_failure_code(error: ValueError) -> str:
    """Map a range validation error to bounded repair feedback.

    Args:
        error (ValueError): Local validation error.

    Returns:
        str: Machine-readable failure code.
    """
    message: str = str(error)
    if "compactness" in message:
        return "selected_duration_exceeds_limit"
    if "too many ranges" in message:
        return "too_many_ranges"
    if "duration" in message:
        return "timestamp_bounds_invalid"
    if "finite" in message or "numbers" in message:
        return "timestamp_type_invalid"
    return "invalid_ranges"
