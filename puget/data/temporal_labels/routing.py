"""Validate question-only temporal routes."""

from typing import cast

from .contracts import Route, TimestampAnchor
from .localization import parse_json_object

CATEGORY_SUBTYPES: dict[str, frozenset[str]] = {
    "timestamp": frozenset({"provided_media_timestamp"}),
    "relative_segment": frozenset({"beginning", "middle", "ending"}),
    "event_relationship": frozenset(
        {"order", "event_anchor", "simultaneity", "cooccurrence"}
    ),
    "other_temporal": frozenset(
        {
            "requested_localization",
            "duration",
            "frequency",
            "change",
            "prediction",
            "persistence",
            "pace",
            "recurrence",
        }
    ),
    "no_temporal": frozenset({"none"}),
}
MODE_HINTS: frozenset[str] = frozenset(
    {"file_timeline", "on_screen_display", "ambiguous"}
)
OUTPUT_KEYS: frozenset[str] = frozenset(
    {"category", "subtype", "evidence", "timestamp_anchors"}
)


def parse_route(raw: str, question: str) -> Route:
    """Parse and validate one exact-schema Muse route.

    Args:
        raw (str): Muse output text.
        question (str): Original question used for literal evidence checks.

    Returns:
        Route: Validated route.

    Raises:
        ValueError: If JSON, enums, or evidence violate the contract.
    """
    payload = parse_json_object(raw)
    if not isinstance(payload, dict) or set(payload) != OUTPUT_KEYS:
        raise ValueError("output keys differ from the routing schema")
    category: object = payload["category"]
    subtype: object = payload["subtype"]
    if not isinstance(category, str) or category not in CATEGORY_SUBTYPES:
        raise ValueError(f"invalid category: {category!r}")
    if not isinstance(subtype, str) or subtype not in CATEGORY_SUBTYPES[category]:
        raise ValueError(f"invalid subtype: {subtype!r}")
    evidence_raw: object = payload["evidence"]
    if not isinstance(evidence_raw, list) or not all(
        isinstance(item, str) for item in evidence_raw
    ):
        raise ValueError("evidence must be a string array")
    evidence: tuple[str, ...] = tuple(cast(list[str], evidence_raw))
    if category == "no_temporal" and evidence:
        raise ValueError("no_temporal evidence must be empty")
    if category != "no_temporal" and not 1 <= len(evidence) <= 3:
        raise ValueError("temporal evidence must contain one to three spans")
    if len(set(evidence)) != len(evidence) or any(
        not item or item not in question or len(item.split()) > 16 for item in evidence
    ):
        raise ValueError("evidence must be unique short exact substrings")
    anchors_raw: object = payload["timestamp_anchors"]
    if not isinstance(anchors_raw, list):
        raise ValueError("timestamp_anchors must be an array")
    anchors: list[TimestampAnchor] = []
    for item in anchors_raw:
        if not isinstance(item, dict) or set(item) != {"text", "mode_hint"}:
            raise ValueError("timestamp anchor keys are invalid")
        anchor_text: object = item["text"]
        mode_hint: object = item["mode_hint"]
        if (
            not isinstance(anchor_text, str)
            or not anchor_text
            or anchor_text not in question
        ):
            raise ValueError("timestamp anchor must be an exact question substring")
        if not isinstance(mode_hint, str) or mode_hint not in MODE_HINTS:
            raise ValueError("timestamp mode_hint is invalid")
        anchors.append(TimestampAnchor(anchor_text, mode_hint))
    if len({anchor.text for anchor in anchors}) != len(anchors):
        raise ValueError("timestamp anchors must be unique")
    if category == "timestamp" and not anchors:
        raise ValueError("timestamp category requires a supplied timestamp anchor")
    if category == "no_temporal" and anchors:
        raise ValueError("no_temporal cannot contain timestamp anchors")
    return Route(category, subtype, evidence, tuple(anchors))
