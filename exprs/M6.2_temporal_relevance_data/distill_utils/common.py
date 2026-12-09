# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared immutable contracts and serialization helpers for M6.2."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

# Provider and source-dataset JSON are genuinely heterogeneous at runtime.
type JsonValue = Any
type JsonObject = dict[str, Any]

# The labeling model. The paper used Muse Spark 1.3; set this to a model you
# can access. Never silently fall back.
MODEL: str = "your-model-name"
# The API endpoint serving MODEL; callers may override it.
DEFAULT_BASE_URL: str = "https://your-model-api.example.com/v1"
# Three genuinely separate calls form every voting batch.
VOTES: int = 3
# The initial proposal is candidate one, so this is three total candidates.
# full_v3_max and rest_v1 up to temporal_02.part3 ran with five. Three is the
# default because candidates 4-5 accepted only ~6.5% of the samples that
# failed candidate 3, while taking ~30% of the elapsed time.
MAX_CANDIDATES: int = 3
# Conservative defaults prevent a near-full-video proposal from becoming a label.
MAX_RANGES: int = 5
MAX_SELECTED_FRACTION: float = 0.80
MAX_SELECTED_SECONDS: float = 12.0


class RangeLimits(NamedTuple):
    """Compactness limits a localization's ranges must satisfy.

    Attributes:
        max_ranges (int): Maximum disjoint ranges after merging.
        max_selected_fraction (float): Maximum selected share of the video.
        max_selected_seconds (float): Maximum total selected seconds.
    """

    max_ranges: int
    max_selected_fraction: float
    max_selected_seconds: float


# The v3 limits, written into its prompts and enforced by its parser.
V3_LIMITS: RangeLimits = RangeLimits(
    MAX_RANGES, MAX_SELECTED_FRACTION, MAX_SELECTED_SECONDS
)
# Mask filenames carry this version so changed boundary semantics never reuse bytes.
MASK_VERSION: str = "half-open-v2"


@dataclass(frozen=True)
class TimeRange:
    """One half-open relevant interval.

    Attributes:
        start_seconds (float): Inclusive start on the canonical video timeline.
        end_seconds (float): Exclusive end on the canonical video timeline.
    """

    start_seconds: float
    end_seconds: float


@dataclass(frozen=True)
class VideoInfo:
    """Validated properties of one silent MP4.

    Attributes:
        duration_seconds (float): Positive playback duration.
        width (int): Video width in pixels.
        height (int): Video height in pixels.
        frame_rate (str): FFmpeg rational frame rate.
    """

    duration_seconds: float
    width: int
    height: int
    frame_rate: str


def compact_json(value: JsonValue) -> str:
    """Serialize one JSON value deterministically and compactly.

    Args:
        value (JsonValue): JSON-compatible value.

    Returns:
        str: Compact, key-sorted JSON.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data: bytes) -> str:
    """Return the hexadecimal SHA-256 digest of bytes.

    Args:
        data (bytes): Bytes to hash.

    Returns:
        str: Hexadecimal digest.
    """
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Stream a file into SHA-256.

    Args:
        path (Path): File to hash.

    Returns:
        str: Hexadecimal digest.
    """
    # hashlib exposes no stable public protocol type for its implementation.
    digest: Any = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def mask_digest(canonical_digest: str, mask_key: str) -> str:
    """Name one candidate mask by its video and exact ranges.

    run_v3 puts this digest in every mask filename, so export_v3 can recompute
    it to prove that exported ranges are the ones Muse was shown.

    Args:
        canonical_digest (str): SHA-256 of the canonical MP4.
        mask_key (str): ``compact_json`` of the masked ranges.

    Returns:
        str: First 16 hex characters of the digest.
    """
    return sha256_bytes(f"{MASK_VERSION}:{canonical_digest}:{mask_key}".encode())[:16]


def write_json(path: Path, value: JsonValue) -> None:
    """Atomically write one compact code-only JSON value.

    Args:
        path (Path): Destination path.
        value (JsonValue): JSON-compatible value.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    temporary.write_text(compact_json(value) + "\n", encoding="utf-8")
    os.replace(temporary, path)
