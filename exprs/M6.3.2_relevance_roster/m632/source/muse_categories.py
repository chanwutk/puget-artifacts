# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticate and load the two Muse question-category slim exports."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import cast, Literal, TypeAlias

JsonObject: TypeAlias = dict[str, object]
MuseSource: TypeAlias = Literal["first_turn", "legacy"]
MuseCategory: TypeAlias = Literal[
    "timestamp",
    "relative_segment",
    "event_relationship",
    "other_temporal",
    "no_temporal",
]
MuseStatus: TypeAlias = Literal["succeeded", "failed"]
MuseRouteKey: TypeAlias = tuple[MuseSource, str]

# This digest authenticates the two file digests in the transferred artifact.
PINNED_SHA256SUMS_SHA256: str = (
    "4c7c8d1402cf57b82bf5f3d45234275d027759dc9017df53511db2e723ca136a"
)
MUSE_CATEGORY_SCHEMA_VERSION: str = "m43-muse-routes-slim-v1"

_SOURCE_FILES: tuple[tuple[MuseSource, str], ...] = (
    ("first_turn", "llava_mcqa_first_turn_max_v1.routes.slim.jsonl"),
    ("legacy", "full_max_v1.routes.slim.jsonl"),
)
_CATEGORIES: frozenset[str] = frozenset(
    {
        "timestamp",
        "relative_segment",
        "event_relationship",
        "other_temporal",
        "no_temporal",
    }
)


@dataclass(frozen=True)
class MuseRoute:
    """One authenticated Muse route.

    Attributes:
        muse_source (MuseSource): Source export containing the row.
        muse_source_sample_id (str): Source-local question identity.
        question (str): Exact question shown to Muse.
        question_sha256 (str): SHA-256 authenticating ``question``.
        video_key (str): Source video identity.
        status (MuseStatus): Producer completion status.
        category (MuseCategory | None): Route category, absent on failure.
        subtype (str | None): Route refinement, absent on failure.
    """

    muse_source: MuseSource
    muse_source_sample_id: str
    question: str
    question_sha256: str
    video_key: str
    status: MuseStatus
    category: MuseCategory | None
    subtype: str | None

    @property
    def key(self) -> MuseRouteKey:
        """Return the source-qualified join key.

        Returns:
            MuseRouteKey: ``(muse_source, muse_source_sample_id)``.
        """
        return self.muse_source, self.muse_source_sample_id


@dataclass(frozen=True)
class MuseCategoryFile:
    """Authenticated identity and row count for one category JSONL.

    Attributes:
        muse_source (MuseSource): Stable source tag.
        path (Path): Resolved JSONL path.
        sha256 (str): Digest declared by ``SHA256SUMS`` and observed on disk.
        row_count (int): Number of parsed routes.
    """

    muse_source: MuseSource
    path: Path
    sha256: str
    row_count: int


@dataclass(frozen=True)
class MuseCategorySnapshot:
    """Immutable authenticated Muse category artifact.

    Attributes:
        schema_version (str): Reader contract version.
        sha256s_path (Path): Resolved checksum-index path.
        sha256s_sha256 (str): Observed checksum-index digest.
        files (tuple[MuseCategoryFile, ...]): Source files in canonical order.
        routes (Mapping[MuseRouteKey, MuseRoute]): Immutable keyed routes.
    """

    schema_version: str
    sha256s_path: Path
    sha256s_sha256: str
    files: tuple[MuseCategoryFile, ...]
    routes: Mapping[MuseRouteKey, MuseRoute]

    @property
    def row_count(self) -> int:
        """Return the total authenticated route count.

        Returns:
            int: Sum of source-file row counts.
        """
        return len(self.routes)


def _sha256_file(path: Path) -> str:
    """Hash one regular file in bounded chunks.

    Args:
        path (Path): Existing input file.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    digest: hashlib._Hash = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _checksums(path: Path) -> dict[str, str]:
    """Parse the exact two-file checksum index.

    Args:
        path (Path): Authenticated ``SHA256SUMS`` file.

    Returns:
        dict[str, str]: Fixed JSONL filename to digest.

    Raises:
        ValueError: The index is malformed, repeated, or names other files.
    """
    expected_names: set[str] = {filename for _source, filename in _SOURCE_FILES}
    result: dict[str, str] = {}
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        fields: list[str] = line.split()
        if len(fields) != 2:
            raise ValueError(f"malformed SHA256SUMS line {line_number}")
        digest: str = fields[0]
        filename: str = fields[1].removeprefix("*")
        if (
            len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            or filename in result
        ):
            raise ValueError(f"invalid SHA256SUMS line {line_number}")
        result[filename] = digest
    if set(result) != expected_names:
        raise ValueError("SHA256SUMS file inventory differs")
    return result


def _required_text(record: JsonObject, name: str) -> str:
    """Return one required nonempty string field.

    Args:
        record (JsonObject): Parsed Muse row.
        name (str): Field name.

    Returns:
        str: Validated field value.

    Raises:
        ValueError: The field is absent, empty, or not text.
    """
    value: object = record.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Muse route {name} must be nonempty text")
    return value


def _route(record: JsonObject, muse_source: MuseSource) -> MuseRoute:
    """Validate and project one slim-export row.

    Args:
        record (JsonObject): Parsed slim JSON row.
        muse_source (MuseSource): Owning source tag.

    Returns:
        MuseRoute: Validated immutable route.

    Raises:
        ValueError: Identity, question digest, or route fields are malformed.
    """
    sample_id: str = _required_text(record, "sample_id")
    question: str = _required_text(record, "question")
    question_sha256: str = _required_text(record, "question_sha256")
    video_key: str = _required_text(record, "video_key")
    if hashlib.sha256(question.encode("utf-8")).hexdigest() != question_sha256:
        raise ValueError(f"Muse question digest differs for {sample_id}")
    status_value: object = record.get("status")
    if status_value not in {"succeeded", "failed"}:
        raise ValueError(f"Muse route status differs for {sample_id}")
    status: MuseStatus = cast(MuseStatus, status_value)
    category_value: object = record.get("category")
    subtype_value: object = record.get("subtype")
    if status == "succeeded":
        if category_value not in _CATEGORIES:
            raise ValueError(f"Muse route category differs for {sample_id}")
        if not isinstance(subtype_value, str) or not subtype_value:
            raise ValueError(f"Muse route subtype differs for {sample_id}")
        category: MuseCategory | None = cast(MuseCategory, category_value)
        subtype: str | None = subtype_value
    else:
        if category_value is not None or subtype_value is not None:
            raise ValueError(f"failed Muse route has a category for {sample_id}")
        category = None
        subtype = None
    return MuseRoute(
        muse_source=muse_source,
        muse_source_sample_id=sample_id,
        question=question,
        question_sha256=question_sha256,
        video_key=video_key,
        status=status,
        category=category,
        subtype=subtype,
    )


def _load_file(
    path: Path,
    *,
    muse_source: MuseSource,
    expected_sha256: str,
    routes: dict[MuseRouteKey, MuseRoute],
) -> MuseCategoryFile:
    """Authenticate and append one source file to the shared route index.

    Args:
        path (Path): Fixed JSONL file.
        muse_source (MuseSource): Stable source tag.
        expected_sha256 (str): Digest declared by ``SHA256SUMS``.
        routes (dict[MuseRouteKey, MuseRoute]): Mutable construction index.

    Returns:
        MuseCategoryFile: Authenticated file identity and count.

    Raises:
        RuntimeError: File bytes differ from the checksum index.
        ValueError: JSON or source keys are malformed or repeated.
    """
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"Muse category input is not a direct file: {path}")
    observed_sha256: str = _sha256_file(path)
    if observed_sha256 != expected_sha256:
        raise RuntimeError(f"Muse category file digest differs: {path.name}")
    row_count: int = 0
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                value: object = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"malformed Muse JSON at {path.name}:{line_number}"
                ) from error
            if not isinstance(value, dict):
                raise ValueError(
                    f"Muse row must be an object at {path.name}:{line_number}"
                )
            route: MuseRoute = _route(cast(JsonObject, value), muse_source)
            if route.key in routes:
                raise ValueError(f"Muse route source key repeats: {route.key!r}")
            routes[route.key] = route
            row_count += 1
    return MuseCategoryFile(
        muse_source=muse_source,
        path=path,
        sha256=observed_sha256,
        row_count=row_count,
    )


def load_muse_categories(
    directory: Path,
    *,
    expected_sha256s_sha256: str = PINNED_SHA256SUMS_SHA256,
) -> MuseCategorySnapshot:
    """Authenticate the transferred Muse category artifact.

    Args:
        directory (Path): Directory containing ``SHA256SUMS`` and both JSONLs.
        expected_sha256s_sha256 (str): Trusted digest of ``SHA256SUMS``.

    Returns:
        MuseCategorySnapshot: Immutable routes and exact input identities.

    Raises:
        RuntimeError: Paths are indirect or authenticated bytes differ.
        ValueError: The checksum index or any route is malformed.
    """
    if directory.is_symlink() or not directory.is_dir():
        raise RuntimeError("Muse category root must be a direct directory")
    root: Path = directory.resolve(strict=True)
    sha256s_path: Path = root / "SHA256SUMS"
    if sha256s_path.is_symlink() or not sha256s_path.is_file():
        raise RuntimeError("Muse category SHA256SUMS must be a direct file")
    sha256s_sha256: str = _sha256_file(sha256s_path)
    if sha256s_sha256 != expected_sha256s_sha256:
        raise RuntimeError("Muse category SHA256SUMS digest differs")
    expected_files: dict[str, str] = _checksums(sha256s_path)
    routes: dict[MuseRouteKey, MuseRoute] = {}
    files: list[MuseCategoryFile] = []
    for muse_source, filename in _SOURCE_FILES:
        files.append(
            _load_file(
                root / filename,
                muse_source=muse_source,
                expected_sha256=expected_files[filename],
                routes=routes,
            )
        )
    return MuseCategorySnapshot(
        schema_version=MUSE_CATEGORY_SCHEMA_VERSION,
        sha256s_path=sha256s_path,
        sha256s_sha256=sha256s_sha256,
        files=tuple(files),
        routes=MappingProxyType(routes),
    )


__all__: list[str] = [
    "MUSE_CATEGORY_SCHEMA_VERSION",
    "MuseCategoryFile",
    "MuseCategorySnapshot",
    "MuseRoute",
    "MuseRouteKey",
    "MuseSource",
    "PINNED_SHA256SUMS_SHA256",
    "load_muse_categories",
]
