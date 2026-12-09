# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Canonical schema and file I/O for M7.2.1 whole-video exclusions."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from m721.contract import canonical_json
from m721.plan.types import require_sha256

EXCLUSION_OVERLAY_SCHEMA_VERSION: Final[str] = "m721-exclusion-overlay-v1"


@dataclass(frozen=True)
class ExcludedMedia:
    """Exact content identity of one excluded media asset.

    Attributes:
        video_key (str): Dataset media key within the physical-video group.
        content_sha256 (str): Loose-file or uncompressed tar-member digest.
    """

    video_key: str
    content_sha256: str

    def __post_init__(self) -> None:
        """Validate one media identity.

        Returns:
            None.

        Raises:
            ValueError: If the key or digest is malformed.
        """
        if not self.video_key or "\0" in self.video_key:
            raise ValueError("excluded media video_key must be nonempty and NUL-free")
        require_sha256(self.content_sha256, "excluded media content_sha256")

    def to_dict(self) -> dict[str, object]:
        """Serialize the media identity.

        Returns:
            dict[str, object]: Canonical JSON-compatible fields.
        """
        return {
            "video_key": self.video_key,
            "content_sha256": self.content_sha256,
        }


@dataclass(frozen=True)
class VideoExclusion:
    """One whole physical video explicitly removed from the base plan.

    Attributes:
        physical_video_id (str): NUL-separated namespace and canonical key.
        media (tuple[ExcludedMedia, ...]): Exact assets owned by the video.
        sample_ids (tuple[str, ...]): Every planned question on the video.
        reason (str): Human-auditable exclusion rationale.
    """

    physical_video_id: str
    media: tuple[ExcludedMedia, ...]
    sample_ids: tuple[str, ...]
    reason: str

    def __post_init__(self) -> None:
        """Validate standalone exclusion structure.

        Returns:
            None.

        Raises:
            ValueError: If identities are empty, duplicated, or malformed.
        """
        parts: list[str] = self.physical_video_id.split("\0")
        if len(parts) != 2 or any(not part for part in parts):
            raise ValueError("physical_video_id must contain namespace NUL key")
        if not self.media or len({item.video_key for item in self.media}) != len(
            self.media
        ):
            raise ValueError("excluded media must be nonempty and unique")
        if (
            not self.sample_ids
            or any(not item or "\0" in item for item in self.sample_ids)
            or len(set(self.sample_ids)) != len(self.sample_ids)
        ):
            raise ValueError("excluded sample_ids must be nonempty and unique")
        if not self.reason.strip() or "\0" in self.reason:
            raise ValueError("exclusion reason must be nonempty and NUL-free")

    def to_dict(self) -> dict[str, object]:
        """Serialize one video exclusion.

        Returns:
            dict[str, object]: Canonical JSON-compatible fields.
        """
        return {
            "physical_video_id": self.physical_video_id,
            "media": [item.to_dict() for item in self.media],
            "sample_ids": list(self.sample_ids),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ExclusionOverlay:
    """Digest-covered exclusions for one exact base plan.

    Attributes:
        base_plan_sha256 (str): Semantic identity of the unchanged run plan.
        exclusions (tuple[VideoExclusion, ...]): Plan-ordered whole videos.
    """

    base_plan_sha256: str
    exclusions: tuple[VideoExclusion, ...]

    def __post_init__(self) -> None:
        """Validate plan identity and exclusion uniqueness.

        Returns:
            None.

        Raises:
            ValueError: If the digest is malformed or a video/sample repeats.
        """
        require_sha256(self.base_plan_sha256, "base_plan_sha256")
        if not self.exclusions:
            raise ValueError("exclusion overlay must remove at least one video")
        video_ids: tuple[str, ...] = tuple(
            item.physical_video_id for item in self.exclusions
        )
        sample_ids: tuple[str, ...] = tuple(
            sample_id for item in self.exclusions for sample_id in item.sample_ids
        )
        if len(set(video_ids)) != len(video_ids):
            raise ValueError("exclusion overlay repeats a physical video")
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError("exclusion overlay repeats a sample")

    def to_payload(self) -> dict[str, object]:
        """Return fields covered by the semantic overlay digest.

        Returns:
            dict[str, object]: Canonical overlay payload.
        """
        return {
            "schema_version": EXCLUSION_OVERLAY_SCHEMA_VERSION,
            "base_plan_sha256": self.base_plan_sha256,
            "exclusions": [item.to_dict() for item in self.exclusions],
        }

    def sha256(self) -> str:
        """Return the semantic overlay digest.

        Returns:
            str: Lowercase SHA-256.
        """
        return hashlib.sha256(canonical_json(self.to_payload()).encode()).hexdigest()

    def file_bytes(self) -> bytes:
        """Return the canonical self-authenticating file bytes.

        Returns:
            bytes: Compact newline-terminated JSON.
        """
        return (
            canonical_json({**self.to_payload(), "overlay_sha256": self.sha256()})
            + "\n"
        ).encode()


def _object(value: object, name: str) -> dict[str, object]:
    """Require a JSON object with string keys.

    Args:
        value (object): Parsed JSON value.
        name (str): Diagnostic object name.

    Returns:
        dict[str, object]: Narrowed mapping.

    Raises:
        ValueError: If the value is not an object.
    """
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be an object")
    return value


def _text(value: object, name: str) -> str:
    """Require nonempty text.

    Args:
        value (object): Parsed scalar.
        name (str): Diagnostic field.

    Returns:
        str: Validated text.

    Raises:
        ValueError: If the value is not nonempty text.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be nonempty text")
    return value


def exclusion_overlay_from_payload(value: object) -> ExclusionOverlay:
    """Parse one strict overlay payload without its outer digest field.

    Args:
        value (object): Untrusted decoded JSON.

    Returns:
        ExclusionOverlay: Validated overlay.

    Raises:
        ValueError: If keys, nested values, or ordering are malformed.
    """
    payload: dict[str, object] = _object(value, "exclusion overlay")
    if set(payload) != {"schema_version", "base_plan_sha256", "exclusions"}:
        raise ValueError("exclusion overlay keys differ from schema")
    if payload["schema_version"] != EXCLUSION_OVERLAY_SCHEMA_VERSION:
        raise ValueError("unsupported exclusion overlay schema")
    raw_exclusions: object = payload["exclusions"]
    if not isinstance(raw_exclusions, list):
        raise ValueError("exclusions must be a list")
    exclusions: list[VideoExclusion] = []
    for raw_exclusion in raw_exclusions:
        item: dict[str, object] = _object(raw_exclusion, "video exclusion")
        if set(item) != {"physical_video_id", "media", "sample_ids", "reason"}:
            raise ValueError("video exclusion keys differ from schema")
        raw_media: object = item["media"]
        raw_samples: object = item["sample_ids"]
        if not isinstance(raw_media, list) or not isinstance(raw_samples, list):
            raise ValueError("exclusion media and sample_ids must be lists")
        media: list[ExcludedMedia] = []
        for raw_identity in raw_media:
            identity: dict[str, object] = _object(raw_identity, "excluded media")
            if set(identity) != {"video_key", "content_sha256"}:
                raise ValueError("excluded media keys differ from schema")
            media.append(
                ExcludedMedia(
                    _text(identity["video_key"], "video_key"),
                    _text(identity["content_sha256"], "content_sha256"),
                )
            )
        if any(not isinstance(sample_id, str) for sample_id in raw_samples):
            raise ValueError("sample_ids must contain strings")
        exclusions.append(
            VideoExclusion(
                physical_video_id=_text(item["physical_video_id"], "physical_video_id"),
                media=tuple(media),
                sample_ids=tuple(str(sample_id) for sample_id in raw_samples),
                reason=_text(item["reason"], "reason"),
            )
        )
    return ExclusionOverlay(
        base_plan_sha256=_text(payload["base_plan_sha256"], "base_plan_sha256"),
        exclusions=tuple(exclusions),
    )


def load_exclusion_overlay(
    path: Path,
    *,
    expected_overlay_sha256: str | None = None,
    expected_file_sha256: str | None = None,
) -> ExclusionOverlay:
    """Authenticate a canonical exclusion-overlay file.

    Args:
        path (Path): Existing overlay JSON.
        expected_overlay_sha256 (str | None): Optional semantic digest pin.
        expected_file_sha256 (str | None): Optional exact byte digest pin.

    Returns:
        ExclusionOverlay: Strict authenticated overlay.

    Raises:
        ValueError: If path, bytes, schema, or either digest differs.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError("exclusion overlay must be a regular non-symlink file")
    encoded: bytes = path.read_bytes()
    file_sha256: str = hashlib.sha256(encoded).hexdigest()
    if expected_file_sha256 is not None and file_sha256 != require_sha256(
        expected_file_sha256, "expected exclusion-overlay file SHA-256"
    ):
        raise ValueError("exclusion overlay file SHA-256 differs")
    try:
        raw: object = json.loads(encoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("cannot parse exclusion overlay") from error
    document: dict[str, object] = _object(raw, "exclusion overlay document")
    if set(document) != {
        "schema_version",
        "base_plan_sha256",
        "exclusions",
        "overlay_sha256",
    }:
        raise ValueError("exclusion overlay document keys differ from schema")
    digest: str = _text(document.pop("overlay_sha256"), "overlay_sha256")
    overlay: ExclusionOverlay = exclusion_overlay_from_payload(document)
    if digest != overlay.sha256():
        raise ValueError("exclusion overlay semantic digest differs")
    if expected_overlay_sha256 is not None and digest != require_sha256(
        expected_overlay_sha256, "expected exclusion-overlay SHA-256"
    ):
        raise ValueError("exclusion overlay SHA-256 differs from expected")
    if encoded != overlay.file_bytes():
        raise ValueError("exclusion overlay is not canonical compact JSON")
    return overlay


def write_exclusion_overlay(path: Path, overlay: ExclusionOverlay) -> bool:
    """Atomically publish or verify one canonical overlay file.

    Args:
        path (Path): Final overlay path.
        overlay (ExclusionOverlay): Validated overlay.

    Returns:
        bool: True for a new file, False for identical existing bytes.

    Raises:
        FileExistsError: If different bytes already occupy the path.
        ValueError: If an existing path is unsafe.
    """
    encoded: bytes = overlay.file_bytes()
    if path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file():
            raise ValueError("exclusion overlay destination is unsafe")
        if path.read_bytes() == encoded:
            return False
        raise FileExistsError("different exclusion overlay already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        parent_descriptor: int = os.open(
            path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        )
        try:
            os.fsync(parent_descriptor)
        finally:
            os.close(parent_descriptor)
    finally:
        temporary.unlink(missing_ok=True)
    return True


__all__: list[str] = [
    "EXCLUSION_OVERLAY_SCHEMA_VERSION",
    "ExcludedMedia",
    "ExclusionOverlay",
    "VideoExclusion",
    "exclusion_overlay_from_payload",
    "load_exclusion_overlay",
    "write_exclusion_overlay",
]
