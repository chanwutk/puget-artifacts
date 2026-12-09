# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Strictly parse and validate M6.2 v3 localization responses."""

from __future__ import annotations

import json
import math
from typing import cast

from .common import compact_json, JsonObject, RangeLimits, TimeRange, V3_LIMITS
from .contracts import Localization, Sample, TimestampAnchor
from .output_parsing import parse_ranges, rejected_range_guess


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate JSON object keys.

    Args:
        pairs (list[tuple[str, object]]): Decoder key/value pairs.

    Returns:
        dict[str, object]: Unique-key object.

    Raises:
        ValueError: If a key occurs more than once.
    """
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json_object(text: str) -> JsonObject:
    """Extract exactly one JSON object from a Muse response.

    Args:
        text (str): Raw model response.

    Returns:
        JsonObject: Decoded object.

    Raises:
        ValueError: If no object is present or surrounding prose remains.
        json.JSONDecodeError: If JSON syntax is invalid.
    """
    stripped: str = text.strip()
    if stripped.startswith("```"):
        lines: list[str] = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            stripped = "\n".join(lines[1:-1]).strip()
    start: int = stripped.find("{")
    end: int = stripped.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("missing JSON object")
    if stripped[:start].strip() or stripped[end + 1 :].strip():
        raise ValueError("response contains text outside JSON")
    parsed: object = json.loads(
        stripped[start : end + 1], object_pairs_hook=_unique_object
    )
    if not isinstance(parsed, dict):
        raise ValueError("response JSON must be an object")
    return cast(JsonObject, parsed)


def parse_standard_localization(
    text: str, duration: float, limits: RangeLimits = V3_LIMITS
) -> Localization:
    """Validate the exact standard-localization JSON schema.

    Args:
        text (str): Raw Muse output.
        duration (float): Trusted file duration.
        limits (RangeLimits): Compactness limits; v3's by default.

    Returns:
        Localization: Parsed output and canonical masking ranges.

    Raises:
        ValueError: If fields or ranges violate the schema.
        json.JSONDecodeError: If JSON syntax is invalid.
    """
    payload: JsonObject = parse_json_object(text)
    if set(payload) != {"ranges"} or not isinstance(payload["ranges"], list):
        raise ValueError("standard output must contain only ranges")
    for item in cast(list[object], payload["ranges"]):
        if not isinstance(item, dict) or set(item) != {
            "start_seconds",
            "end_seconds",
            "evidence",
        }:
            raise ValueError("standard range keys differ from schema")
        if not isinstance(item["evidence"], str) or not item["evidence"]:
            raise ValueError("range evidence must be nonempty")
    ranges: tuple[TimeRange, ...] = parse_ranges(
        compact_json(payload),
        duration,
        max_ranges=limits.max_ranges,
        max_selected_fraction=limits.max_selected_fraction,
        max_selected_seconds=limits.max_selected_seconds,
    )
    return Localization(ranges, payload, None)


def parse_timestamp_localization(
    text: str,
    duration: float,
    anchors: tuple[TimestampAnchor, ...],
    limits: RangeLimits = V3_LIMITS,
) -> Localization:
    """Validate both timestamp interpretations and select preferred ranges.

    Args:
        text (str): Raw Muse output.
        duration (float): Trusted file duration.
        anchors (tuple[TimestampAnchor, ...]): M4.3 timestamp expressions.
        limits (RangeLimits): Compactness limits; v3's by default.

    Returns:
        Localization: Full dual-mode output and preferred masking ranges.

    Raises:
        ValueError: If schema, modes, annotations, or ranges are invalid.
        json.JSONDecodeError: If JSON syntax is invalid.
    """
    payload: JsonObject = parse_json_object(text)
    expected: set[str] = {
        "question_timestamp_text",
        "preferred_mode",
        "preferred_mode_confidence",
        "preferred_mode_reason",
        "interpretations",
    }
    if set(payload) != expected:
        raise ValueError("timestamp output keys differ from schema")
    timestamp_text: object = payload["question_timestamp_text"]
    if not isinstance(timestamp_text, list) or not all(
        isinstance(item, str) for item in timestamp_text
    ):
        raise ValueError("question_timestamp_text must be a string array")
    if tuple(cast(list[str], timestamp_text)) != tuple(item.text for item in anchors):
        raise ValueError("question_timestamp_text differs from routed anchors")
    preferred_raw: object = payload["preferred_mode"]
    if not isinstance(preferred_raw, str) or preferred_raw not in {
        "file_timeline",
        "on_screen_display",
        "uncertain",
    }:
        raise ValueError("preferred_mode is invalid")
    confidence: object = payload["preferred_mode_confidence"]
    reason: object = payload["preferred_mode_reason"]
    if not isinstance(confidence, str) or confidence not in {"high", "medium", "low"}:
        raise ValueError("preferred_mode_confidence is invalid")
    if not isinstance(reason, str) or not reason:
        raise ValueError("preferred_mode_reason must be nonempty")
    interpretations_raw: object = payload["interpretations"]
    if not isinstance(interpretations_raw, list) or len(interpretations_raw) != 2:
        raise ValueError("timestamp output needs exactly two interpretations")
    by_mode: dict[str, tuple[str, tuple[TimeRange, ...]]] = {}
    for interpretation in interpretations_raw:
        if not isinstance(interpretation, dict) or set(interpretation) != {
            "mode",
            "status",
            "ranges",
            "notes",
        }:
            raise ValueError("interpretation keys differ from schema")
        mode: object = interpretation["mode"]
        status: object = interpretation["status"]
        ranges_raw: object = interpretation["ranges"]
        notes: object = interpretation["notes"]
        if not isinstance(mode, str) or mode not in {
            "file_timeline",
            "on_screen_display",
        }:
            raise ValueError("interpretation mode is invalid")
        if not isinstance(mode, str) or mode in by_mode:
            raise ValueError("interpretation modes must be distinct")
        if not isinstance(status, str) or status not in {
            "located",
            "not_located",
            "out_of_bounds",
        }:
            raise ValueError("interpretation status is invalid")
        if not isinstance(status, str) or not isinstance(ranges_raw, list):
            raise ValueError("interpretation ranges must be an array")
        if not isinstance(notes, str):
            raise ValueError("interpretation notes must be text")
        for range_raw in ranges_raw:
            if not isinstance(range_raw, dict) or set(range_raw) != {
                "start_seconds",
                "end_seconds",
                "observed_on_screen_timestamp",
                "evidence",
            }:
                raise ValueError("timestamp range keys differ from schema")
            observed: object = range_raw["observed_on_screen_timestamp"]
            evidence: object = range_raw["evidence"]
            if not isinstance(evidence, str) or not evidence:
                raise ValueError("timestamp range evidence must be nonempty")
            if mode == "file_timeline" and observed is not None:
                raise ValueError("file-timeline range cannot claim a visible timestamp")
            if mode == "on_screen_display" and (
                not isinstance(observed, str) or not observed
            ):
                raise ValueError("on-screen range must annotate its visible timestamp")
        if status == "located":
            ranges: tuple[TimeRange, ...] = parse_ranges(
                compact_json({"ranges": ranges_raw}),
                duration,
                max_ranges=limits.max_ranges,
                max_selected_fraction=limits.max_selected_fraction,
                max_selected_seconds=limits.max_selected_seconds,
            )
        else:
            if ranges_raw:
                raise ValueError("unlocated interpretation must have no ranges")
            ranges = ()
        by_mode[mode] = (status, ranges)
    if set(by_mode) != {"file_timeline", "on_screen_display"}:
        raise ValueError("both timestamp interpretation modes are required")
    if preferred_raw == "uncertain":
        if not any(
            status == "located" and ranges for status, ranges in by_mode.values()
        ):
            raise ValueError("uncertain timestamp output has no located interpretation")
        return Localization((), payload, "uncertain")
    preferred: str = cast(str, preferred_raw)
    preferred_status, preferred_ranges = by_mode[preferred]
    if preferred_status != "located" or not preferred_ranges:
        raise ValueError("preferred interpretation must be located")
    return Localization(preferred_ranges, payload, preferred)


def salvage_range_guesses(text: str) -> JsonObject | None:
    """Extract only numeric range guesses from a rejected localization.

    Args:
        text (str): Rejected Muse output.

    Returns:
        JsonObject | None: Sanitized standard or per-mode guesses.
    """
    standard: list[JsonObject] | None = rejected_range_guess(text)
    if standard is not None:
        return {"ranges": standard}
    try:
        payload: JsonObject = parse_json_object(text)
    except (ValueError, json.JSONDecodeError):
        return None
    interpretations: object = payload.get("interpretations")
    if not isinstance(interpretations, list):
        return None
    sanitized: list[JsonObject] = []
    for interpretation in interpretations:
        if not isinstance(interpretation, dict):
            continue
        mode: object = interpretation.get("mode")
        ranges_raw: object = interpretation.get("ranges")
        if (
            not isinstance(mode, str)
            or mode not in {"file_timeline", "on_screen_display"}
            or not isinstance(ranges_raw, list)
        ):
            continue
        ranges: list[JsonObject] = []
        for item in ranges_raw:
            if not isinstance(item, dict):
                continue
            start: object = item.get("start_seconds")
            end: object = item.get("end_seconds")
            if (
                isinstance(start, bool)
                or isinstance(end, bool)
                or not isinstance(start, (int, float))
                or not isinstance(end, (int, float))
                or not math.isfinite(float(start))
                or not math.isfinite(float(end))
            ):
                continue
            ranges.append({"start_seconds": float(start), "end_seconds": float(end)})
        sanitized.append({"mode": mode, "ranges": ranges})
    return {"interpretations": sanitized} if sanitized else None


def parse_localization(
    sample: Sample, text: str, duration: float, limits: RangeLimits = V3_LIMITS
) -> Localization:
    """Dispatch to the route-selected localization schema.

    Args:
        sample (Sample): Routed sample.
        text (str): Raw Muse output.
        duration (float): Trusted video duration.
        limits (RangeLimits): Compactness limits; v3's by default.

    Returns:
        Localization: Validated proposal.

    Raises:
        ValueError: If the selected schema is violated.
        json.JSONDecodeError: If JSON syntax is invalid.
    """
    if sample.route.timestamp_anchors:
        return parse_timestamp_localization(
            text, duration, sample.route.timestamp_anchors, limits
        )
    return parse_standard_localization(text, duration, limits)
