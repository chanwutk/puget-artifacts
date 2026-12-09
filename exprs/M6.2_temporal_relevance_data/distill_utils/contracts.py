# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Typed records for the M6.2 v3 distillation pipeline.

This module intentionally contains data contracts only.  Keeping it free of
storage, parsing, and orchestration imports gives every other v3 helper a
cycle-free place from which to import the shared records.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from .common import JsonObject, TimeRange
from .muse_api import MuseReply


@dataclass(frozen=True)
class TimestampAnchor:
    """Represent one timestamp expression found by M4.3.

    Attributes:
        text (str): Exact expression from the question.
        mode_hint (str): Question-only interpretation hint.
    """

    text: str
    mode_hint: str


@dataclass(frozen=True)
class Route:
    """Represent one completed M4.3 routing result.

    Attributes:
        category (str): Exclusive M4.3 category.
        subtype (str): More specific temporal operation.
        evidence (tuple[str, ...]): Exact question spans used for routing.
        timestamp_anchors (tuple[TimestampAnchor, ...]): Supplied timestamps.
        question_sha256 (str): M4.3-bound normalized question digest.
    """

    category: str
    subtype: str
    evidence: tuple[str, ...]
    timestamp_anchors: tuple[TimestampAnchor, ...]
    question_sha256: str = ""


@dataclass(frozen=True)
class Sample:
    """Represent one routed multiple-choice video question.

    Attributes:
        sample_id (str): Stable question occurrence identifier.
        video_key (str): Stable identity used for process partitioning.
        video_path (Path): Source video path.
        question (str): Question and answer choices sent to Muse.
        answer (str): Gold letter used only by the local scorer.
        choices (dict[str, str]): Option-letter mapping.
        route (Route): Completed M4.3 routing decision.
    """

    sample_id: str
    video_key: str
    video_path: Path
    question: str
    answer: str
    choices: dict[str, str]
    route: Route


@dataclass(frozen=True)
class PromptBundle:
    """Hold the auditable Markdown prompt templates.

    Attributes:
        answer (str): Multiple-choice answering prompt.
        localize (str): Standard localization prompt.
        localize_timestamp (str): Dual-interpretation timestamp prompt.
        repair (str): Standard repair suffix.
        repair_timestamp (str): Timestamp-aware repair suffix.
        sha256 (str): Digest over exact filenames and bytes.
    """

    answer: str
    localize: str
    localize_timestamp: str
    repair: str
    repair_timestamp: str
    sha256: str


@dataclass(frozen=True)
class Localization:
    """Hold a parsed localization proposal and masking ranges.

    Attributes:
        ranges (tuple[TimeRange, ...]): Preferred file-timeline intervals.
        parsed (JsonObject): Complete validated JSON output for retention.
        preferred_mode (str | None): Timestamp interpretation, when applicable.
    """

    ranges: tuple[TimeRange, ...]
    parsed: JsonObject
    preferred_mode: str | None


@dataclass(frozen=True)
class PipelineResult:
    """Represent one successfully completed sample pipeline.

    Attributes:
        outcome (str): Accepted, dropped, rejected, or ambiguous label outcome.
        reason (str): Machine-readable terminal reason.
        record (JsonObject): Complete sample-level audit record.
    """

    outcome: str
    reason: str
    record: JsonObject


class Client(Protocol):
    """Define the minimal Model API interface used by the pipeline."""

    provider_scope: str

    def upload(self, path: Path) -> tuple[str, float | None]:
        """Upload a video.

        Args:
            path (Path): Local MP4 path.

        Returns:
            tuple[str, float | None]: File identifier and expiration timestamp.
        """
        raise NotImplementedError

    def delete_file(self, file_id: str) -> None:
        """Delete an uploaded video.

        Args:
            file_id (str): File identifier from ``upload``.

        Returns:
            None.
        """
        raise NotImplementedError

    def respond(
        self,
        *,
        prompt: str,
        effort: Literal["max", "minimal"],
        file_id: str | None,
        prompt_cache_key: str,
    ) -> MuseReply:
        """Request one model response.

        Args:
            prompt (str): Exact user prompt.
            effort (Literal["max", "minimal"]): Reasoning effort.
            file_id (str | None): Optional uploaded video.
            prompt_cache_key (str): Sticky prefix-routing key.

        Returns:
            MuseReply: Provider response projection.
        """
        raise NotImplementedError

    def close(self) -> None:
        """Close the client.

        Returns:
            None.
        """
        raise NotImplementedError
