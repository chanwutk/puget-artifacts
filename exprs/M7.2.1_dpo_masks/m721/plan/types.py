# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Typed records shared by M7.2.1 roster selection and shard planning."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from pathlib import Path, PurePosixPath
from typing import Any, cast, Literal, TypeAlias, TypeVar

from m721.contract import (
    CONTRACT,
    ordered_strings_sha256,
    PhaseName,
    PLAN_SCHEMA_VERSION,
    RunKind,
    sha256_json,
    SHARD_INPUT_SCHEMA_VERSION,
    TierName,
    TIMING_RATE_SCHEMA_VERSION,
)

# Decoded JSON and Arrow rows are heterogeneous by design.
JsonObject = dict[str, Any]
MembershipBand = Literal["val_s", "val_rest", "train_s", "train_m_rest", "train_l_rest"]
LocatorKind = Literal["file", "tar_member"]
CONTEXT_SCHEMA_VERSION = "m721-planned-context-v2"
T = TypeVar("T")


def as_object(value: object, name: str) -> JsonObject:
    """Return a decoded JSON object.

    Args:
        value (object): Decoded value.
        name (str): Diagnostic label.

    Returns:
        JsonObject: Validated mapping.
    """
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be an object")
    return cast(JsonObject, value)


def construct(cls: type[T], source: JsonObject, **overrides: object) -> T:
    """Construct a dataclass from same-named mapping fields.

    Args:
        cls (type[T]): Dataclass type.
        source (JsonObject): Source mapping.
        **overrides (object): Already-decoded nested fields.

    Returns:
        T: Constructed dataclass.
    """
    try:
        kwargs: JsonObject = {
            field.name: (
                overrides[field.name] if field.name in overrides else source[field.name]
            )
            for field in fields(cast(Any, cls))
        }
    except KeyError as error:
        raise ValueError(f"missing {cls.__name__} field: {error.args[0]}") from error
    constructor: Callable[..., T] = cast(Callable[..., T], cls)
    try:
        return constructor(**kwargs)
    except TypeError as error:
        raise ValueError(f"{cls.__name__} fields differ from schema") from error


def require_sha256(value: object, name: str) -> str:
    """Return a validated lowercase SHA-256.

    Args:
        value (object): Candidate digest.
        name (str): Diagnostic label.

    Returns:
        str: Validated digest.
    """
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    if any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


@dataclass(frozen=True)
class MediaLocator:
    """Exact loose-file or tar-member location.

    Attributes:
        kind (LocatorKind): Locator variant.
        file_path/file_sha256/file_size_bytes: Loose-file identity.
        archive_path/archive_sha256/archive_size_bytes: Archive identity.
        archive_index_path/archive_index_sha256: Tar-index identity.
        member_path/member_size_bytes/member_sha256: Archive-member identity.
    """

    kind: LocatorKind
    file_path: str | None = None
    file_sha256: str | None = None
    file_size_bytes: int | None = None
    archive_path: str | None = None
    archive_sha256: str | None = None
    archive_size_bytes: int | None = None
    archive_index_path: str | None = None
    archive_index_sha256: str | None = None
    member_path: str | None = None
    member_size_bytes: int | None = None
    member_sha256: str | None = None

    def __post_init__(self) -> None:
        """Validate the selected locator variant."""
        loose: tuple[object, ...] = (
            self.file_path,
            self.file_sha256,
            self.file_size_bytes,
        )
        archived: tuple[object, ...] = (
            self.archive_path,
            self.archive_sha256,
            self.archive_size_bytes,
            self.archive_index_path,
            self.archive_index_sha256,
            self.member_path,
            self.member_size_bytes,
            self.member_sha256,
        )
        active: tuple[object, ...]
        inactive: tuple[object, ...]
        active, inactive = (
            (loose, archived) if self.kind == "file" else (archived, loose)
        )
        if self.kind not in ("file", "tar_member") or any(
            item is None for item in active
        ):
            raise ValueError("media locator is incomplete")
        if any(item is not None for item in inactive):
            raise ValueError("media locator mixes variants")
        if self.kind == "file":
            if (
                not isinstance(self.file_path, str)
                or not Path(self.file_path).is_absolute()
            ):
                raise ValueError("file_path must be absolute")
            require_sha256(self.file_sha256, "file_sha256")
            if type(self.file_size_bytes) is not int or self.file_size_bytes <= 0:
                raise ValueError("file_size_bytes must be positive")
            return
        paths: tuple[str | None, ...] = (self.archive_path, self.archive_index_path)
        if any(
            not isinstance(path, str) or not Path(path).is_absolute() for path in paths
        ):
            raise ValueError("archive paths must be absolute")
        for name, digest in (
            ("archive_sha256", self.archive_sha256),
            ("archive_index_sha256", self.archive_index_sha256),
            ("member_sha256", self.member_sha256),
        ):
            require_sha256(digest, name)
        if (
            not isinstance(self.member_path, str)
            or Path(self.member_path).is_absolute()
            or ".." in Path(self.member_path).parts
        ):
            raise ValueError("member_path must be safe and relative")
        if (
            type(self.archive_size_bytes) is not int
            or type(self.member_size_bytes) is not int
            or self.archive_size_bytes <= 0
            or self.member_size_bytes <= 0
        ):
            raise ValueError("archive and member sizes must be positive")


@dataclass(frozen=True)
class PlannedGeometry:
    """Nominal dense ``coarse_m=2`` geometry.

    Attributes:
        frame_count/height/width (int): Even frames and nearest-32 dimensions.
        fine_tokens/coarse_tokens/dense_m2_tokens (int): Visual-token counts.
    """

    frame_count: int
    height: int
    width: int
    fine_tokens: int
    coarse_tokens: int
    dense_m2_tokens: int

    def __post_init__(self) -> None:
        """Validate grid alignment and token arithmetic."""
        if (
            self.frame_count <= 0
            or self.frame_count % 2
            or self.height <= 0
            or self.width <= 0
        ):
            raise ValueError("planned dimensions must be positive and frames even")
        if (
            self.height % 32
            or self.width % 32
            or self.dense_m2_tokens != self.fine_tokens + self.coarse_tokens
        ):
            raise ValueError("planned grid or token arithmetic differs")
        if (
            self.fine_tokens <= 0
            or self.coarse_tokens <= 0
            or self.dense_m2_tokens > CONTRACT.max_visual_tokens
        ):
            raise ValueError("planned token counts are invalid")


@dataclass(frozen=True)
class ContextRow:
    """Worker projection of one authenticated roster row.

    Attributes:
        sample_id/record_id/source_subset/source_file: Source identities.
        source_file_sha256/source_record_index: Source provenance.
        video_path/video_key: Dataset video identities.
        physical_video_namespace/physical_video_key: Physical-video identity.
        question/question_sha256: First-turn prompt and digest.
        choice_labels/choice_texts/gold: Ordered MCQA choices and answer.
        membership_band/duration_bucket/resolution_bucket: Split strata.
        duration_seconds/native_width/native_height: Probed media geometry.
        media (MediaLocator): Exact media location.
        geometry (PlannedGeometry): Planned dense geometry.
    """

    sample_id: str
    record_id: str
    source_subset: str
    source_file: str
    source_file_sha256: str
    source_record_index: int
    video_path: str
    video_key: str
    physical_video_namespace: str
    physical_video_key: str
    question: str
    question_sha256: str
    choice_labels: tuple[str, ...]
    choice_texts: tuple[str, ...]
    gold: str
    membership_band: MembershipBand
    duration_bucket: str
    resolution_bucket: str
    duration_seconds: float
    native_width: int
    native_height: int
    media: MediaLocator
    geometry: PlannedGeometry

    def __post_init__(self) -> None:
        """Validate identities, choices, and probed metadata."""
        text: tuple[object, ...] = (
            self.sample_id,
            self.record_id,
            self.source_subset,
            self.source_file,
            self.video_path,
            self.video_key,
            self.physical_video_namespace,
            self.physical_video_key,
            self.question,
            self.duration_bucket,
            self.resolution_bucket,
        )
        if any(
            not isinstance(value, str) or not value or "\0" in value for value in text
        ):
            raise ValueError("context text must be nonempty and NUL-free")
        require_sha256(self.source_file_sha256, "source_file_sha256")
        if (
            require_sha256(self.question_sha256, "question_sha256")
            != hashlib.sha256(self.question.encode()).hexdigest()
        ):
            raise ValueError("question_sha256 does not authenticate question")
        if type(self.source_record_index) is not int or self.source_record_index < 0:
            raise ValueError("source_record_index must be nonnegative")
        if (
            self.native_width <= 0
            or self.native_height <= 0
            or not math.isfinite(self.duration_seconds)
            or self.duration_seconds <= 0
        ):
            raise ValueError("duration or native dimensions are invalid")
        choices: tuple[str, ...] = self.choice_labels + self.choice_texts
        if not self.choice_labels or any(
            not isinstance(item, str) or not item for item in choices
        ):
            raise ValueError("choices must be nonempty text")
        if (
            len(self.choice_labels) != len(self.choice_texts)
            or len(set(self.choice_labels)) != len(self.choice_labels)
            or self.gold not in self.choice_labels
        ):
            raise ValueError("choice labels, texts, and gold are inconsistent")

    @property
    def physical_video_id(self) -> str:
        """Return the NUL-separated physical-video identity."""
        return f"{self.physical_video_namespace}\0{self.physical_video_key}"

    def to_dict(self) -> JsonObject:
        """Return a JSON-compatible context."""
        return {**asdict(self), "schema_version": CONTEXT_SCHEMA_VERSION}

    @classmethod
    def from_dict(cls, value: object) -> ContextRow:
        """Parse a serialized context."""
        payload: JsonObject = dict(as_object(value, "context"))
        if payload.pop("schema_version", None) != CONTEXT_SCHEMA_VERSION:
            raise ValueError("unsupported planned-context schema")
        for field in ("choice_labels", "choice_texts"):
            items: object = payload.get(field)
            if not isinstance(items, (list, tuple)) or any(
                not isinstance(item, str) for item in items
            ):
                raise ValueError(f"{field} must be a string list")
            payload[field] = tuple(items)
        payload["media"] = construct(
            MediaLocator, as_object(payload.get("media"), "media")
        )
        payload["geometry"] = construct(
            PlannedGeometry, as_object(payload.get("geometry"), "geometry")
        )
        return construct(cls, payload)


@dataclass(frozen=True)
class RosterSelection:
    """Authenticated deterministic input to shard planning.

    Attributes:
        roster_bundle/roster_manifest_sha256/roster_sha256: Roster identity.
        tier/seed/max_videos/max_contexts_per_video: Selection policy.
        requested_sample_ids (tuple[str, ...]): Explicit IDs, if used.
        contexts (tuple[ContextRow, ...]): Ordered selected rows.
        selection_sha256 (str): Selection digest.
    """

    roster_bundle: Path
    roster_manifest_sha256: str
    roster_sha256: str
    tier: TierName
    seed: int
    max_videos: int | None
    max_contexts_per_video: int | None
    requested_sample_ids: tuple[str, ...]
    contexts: tuple[ContextRow, ...]
    selection_sha256: str

    @property
    def video_count(self) -> int:
        """Return the distinct physical-video count."""
        return len({row.physical_video_id for row in self.contexts})


@dataclass(frozen=True)
class TimingObservation:
    """One scout video's post-load timing.

    Attributes:
        physical_video_id (str): Stable video identity.
        elapsed_seconds (float): Measured elapsed time.
        question_count (int): Evaluated questions.
        dense_m2_tokens (int): Dense tokens per question.
    """

    physical_video_id: str
    elapsed_seconds: float
    question_count: int
    dense_m2_tokens: int

    def __post_init__(self) -> None:
        """Validate positive timing inputs."""
        if (
            not self.physical_video_id
            or not math.isfinite(self.elapsed_seconds)
            or self.elapsed_seconds <= 0
        ):
            raise ValueError("timing identity and elapsed seconds must be positive")
        if self.question_count <= 0 or self.dense_m2_tokens <= 0:
            raise ValueError("timing work counts must be positive")

    @property
    def work_units(self) -> int:
        """Return question-weighted dense-token work."""
        return self.question_count * self.dense_m2_tokens


@dataclass(frozen=True)
class TimingRate:
    """Authenticated simple rate derived from scout observations.

    Attributes:
        model_startup_seconds (float): One-time startup per shard.
        observations (tuple[TimingObservation, ...]): Exact timing inputs.
        seconds_per_work_unit (float): Sum elapsed divided by sum work.
        mean_video_seconds (float): Mean per-video elapsed time.
        timing_sha256 (str): Semantic timing digest.
        file_sha256 (str | None): Exact source-file digest when loaded.
    """

    model_startup_seconds: float
    observations: tuple[TimingObservation, ...]
    seconds_per_work_unit: float
    mean_video_seconds: float
    timing_sha256: str
    file_sha256: str | None = None

    def __post_init__(self) -> None:
        """Validate identities and derived arithmetic."""
        if (
            not self.observations
            or not math.isfinite(self.model_startup_seconds)
            or self.model_startup_seconds < 0
        ):
            raise ValueError("timing observations/startup are invalid")
        if len({item.physical_video_id for item in self.observations}) != len(
            self.observations
        ):
            raise ValueError("timing observations repeat a video")
        elapsed: float = sum(item.elapsed_seconds for item in self.observations)
        work: int = sum(item.work_units for item in self.observations)
        if (
            self.seconds_per_work_unit != elapsed / work
            or self.mean_video_seconds != elapsed / len(self.observations)
        ):
            raise ValueError("derived timing rate differs from observations")
        if self.timing_sha256 != sha256_json(self.semantic_payload()):
            raise ValueError("timing semantic digest differs")
        if self.file_sha256 is not None:
            require_sha256(self.file_sha256, "timing file_sha256")

    def semantic_payload(self) -> JsonObject:
        """Return timing fields covered by the semantic digest."""
        return {
            "schema_version": TIMING_RATE_SCHEMA_VERSION,
            "model_startup_seconds": self.model_startup_seconds,
            "observations": [asdict(item) for item in self.observations],
            "seconds_per_work_unit": self.seconds_per_work_unit,
            "mean_video_seconds": self.mean_video_seconds,
        }

    def to_dict(self) -> JsonObject:
        """Return the self-authenticating timing document."""
        return {**self.semantic_payload(), "timing_sha256": self.timing_sha256}


@dataclass(frozen=True)
class PlannedMedia:
    """One exact media asset and only the questions that reference it.

    The serialized shape intentionally matches the original v2
    ``PlannedVideo`` record.  Keeping that wire shape lets the corrected worker
    authenticate and load the completed smoke/scout plans byte-for-byte while
    giving new code the precise media-level name.

    Attributes:
        physical_video_namespace/physical_video_key: Stable identity.
        contexts (tuple[ContextRow, ...]): Questions for one exact ``video_key``.
        dense_m2_tokens (int): Dense tokens per question.
        estimated_seconds (float): Estimated post-startup media runtime.
    """

    physical_video_namespace: str
    physical_video_key: str
    contexts: tuple[ContextRow, ...]
    dense_m2_tokens: int
    estimated_seconds: float

    def __post_init__(self) -> None:
        """Validate one exact asset and stable question order."""
        ids: tuple[str, ...] = tuple(row.sample_id for row in self.contexts)
        if not ids or ids != tuple(sorted(ids)) or len(ids) != len(set(ids)):
            raise ValueError("planned-media contexts must be nonempty and sorted")
        if any(
            row.physical_video_id != self.physical_video_id for row in self.contexts
        ):
            raise ValueError("planned media contains another physical video")
        if any(
            row.geometry != self.contexts[0].geometry
            or row.media != self.contexts[0].media
            or row.video_key != self.contexts[0].video_key
            for row in self.contexts
        ):
            raise ValueError(
                "questions from one planned media must share video_key, media, and geometry"
            )
        if self.dense_m2_tokens != self.contexts[0].geometry.dense_m2_tokens:
            raise ValueError("planned-media token count differs")
        if not math.isfinite(self.estimated_seconds) or self.estimated_seconds < 0:
            raise ValueError("estimated media seconds are invalid")

    @property
    def physical_video_id(self) -> str:
        """Return the NUL-separated physical-video identity."""
        return f"{self.physical_video_namespace}\0{self.physical_video_key}"

    @property
    def video_key(self) -> str:
        """Return the exact dataset media key shared by this asset."""
        return self.contexts[0].video_key

    @property
    def media_id(self) -> str:
        """Return a deterministic exact-asset identity for staging.

        The canonical physical-video identity is included so this key remains
        collision-free even if two source namespaces reuse a relative
        ``video_key``.  It is derived rather than serialized, preserving the v2
        pilot wire format.
        """
        return sha256_json(
            {
                "physical_video_id": self.physical_video_id,
                "video_key": self.video_key,
                "media": asdict(self.contexts[0].media),
            }
        )

    @property
    def context_count(self) -> int:
        """Return the selected question count."""
        return len(self.contexts)

    @property
    def work_units(self) -> int:
        """Return question-weighted dense-token work for this asset."""
        return self.context_count * self.dense_m2_tokens

    def to_dict(self) -> JsonObject:
        """Serialize this asset using the retained v2 worker wire shape."""
        return {
            "physical_video_namespace": self.physical_video_namespace,
            "physical_video_key": self.physical_video_key,
            "contexts": [row.to_dict() for row in self.contexts],
            "dense_m2_tokens": self.dense_m2_tokens,
            "estimated_seconds": self.estimated_seconds,
        }

    @classmethod
    def from_dict(cls, value: object) -> PlannedMedia:
        """Parse one serialized worker media asset."""
        payload: JsonObject = as_object(value, "planned media")
        raw: object = payload.get("contexts")
        if not isinstance(raw, list):
            raise ValueError("planned-media contexts must be a list")
        return construct(
            cls,
            payload,
            contexts=tuple(ContextRow.from_dict(item) for item in raw),
        )


# Compatibility name for callers that constructed the original one-media v2
# plan objects directly.  New code uses ``PlannedMedia`` explicitly.
PlannedVideo: TypeAlias = PlannedMedia


@dataclass(frozen=True)
class PhysicalVideoGroup:
    """One canonical physical video containing one or more exact media assets.

    This is a derived in-memory boundary: it is deliberately not serialized.
    The shard's legacy ``videos`` wire list remains byte-compatible with v2,
    while scheduling and resume operate on these indivisible groups.

    Attributes:
        physical_video_namespace/physical_video_key: Canonical video identity.
        media (tuple[PlannedMedia, ...]): Contiguous exact assets for the video.
    """

    physical_video_namespace: str
    physical_video_key: str
    media: tuple[PlannedMedia, ...]

    def __post_init__(self) -> None:
        """Validate canonical membership and exact-media uniqueness."""
        if not self.media:
            raise ValueError("physical video must contain planned media")
        if any(item.physical_video_id != self.physical_video_id for item in self.media):
            raise ValueError("physical-video group contains another canonical video")
        media_ids: tuple[str, ...] = tuple(item.media_id for item in self.media)
        if len(set(media_ids)) != len(media_ids):
            raise ValueError("exact media repeats inside one physical video")
        context_ids: tuple[str, ...] = tuple(
            row.sample_id for item in self.media for row in item.contexts
        )
        if len(set(context_ids)) != len(context_ids):
            raise ValueError("context repeats inside one physical video")

    @property
    def physical_video_id(self) -> str:
        """Return the NUL-separated canonical physical-video identity."""
        return f"{self.physical_video_namespace}\0{self.physical_video_key}"

    @property
    def contexts(self) -> tuple[ContextRow, ...]:
        """Return questions in exact-media plan order."""
        return tuple(row for item in self.media for row in item.contexts)

    @property
    def context_count(self) -> int:
        """Return the aggregate selected-question count."""
        return sum(item.context_count for item in self.media)

    @property
    def work_units(self) -> int:
        """Return aggregate question-weighted dense-token work."""
        return sum(item.work_units for item in self.media)

    @property
    def estimated_seconds(self) -> float:
        """Return aggregate post-startup runtime estimate."""
        return sum(item.estimated_seconds for item in self.media)


def group_physical_videos(
    media: tuple[PlannedMedia, ...],
) -> tuple[PhysicalVideoGroup, ...]:
    """Group contiguous exact-media records by canonical physical video.

    Args:
        media (tuple[PlannedMedia, ...]): Plan-ordered exact media.

    Returns:
        tuple[PhysicalVideoGroup, ...]: Indivisible canonical-video groups.

    Raises:
        ValueError: If a canonical video is split into noncontiguous runs.
    """
    result: list[PhysicalVideoGroup] = []
    seen: set[str] = set()
    index: int = 0
    while index < len(media):
        first: PlannedMedia = media[index]
        video_id: str = first.physical_video_id
        if video_id in seen:
            raise ValueError("canonical physical video is not contiguous")
        seen.add(video_id)
        stop: int = index + 1
        while stop < len(media) and media[stop].physical_video_id == video_id:
            stop += 1
        result.append(
            PhysicalVideoGroup(
                first.physical_video_namespace,
                first.physical_video_key,
                media[index:stop],
            )
        )
        index = stop
    return tuple(result)


@dataclass(frozen=True)
class ShardPlan:
    """One immutable worker shard.

    Attributes:
        shard_index/shard_id: Contiguous index and content identity.
        videos (tuple[PlannedMedia, ...]): Ordered exact media; legacy wire name.
        input_relative_path/input_sha256/input_size_bytes: Worker-input identity.
        candidate_attempts/parity_attempts/retry_reserve/max_attempts: Budget ledger.
        estimated_seconds (float): Startup plus estimated video runtime.
    """

    shard_index: int
    shard_id: str
    videos: tuple[PlannedMedia, ...]
    input_relative_path: str
    input_sha256: str
    input_size_bytes: int
    candidate_attempts: int
    parity_attempts: int
    retry_reserve: int
    max_attempts: int
    estimated_seconds: float

    def __post_init__(self) -> None:
        """Validate path, whole-video uniqueness, and budget arithmetic."""
        relative: PurePosixPath = PurePosixPath(self.input_relative_path)
        if (
            self.shard_index < 0
            or not self.shard_id
            or not self.videos
            or relative.is_absolute()
            or ".." in relative.parts
        ):
            raise ValueError("shard identity, path, or videos are invalid")
        require_sha256(self.input_sha256, "input_sha256")
        if len({media.media_id for media in self.videos}) != len(self.videos):
            raise ValueError("exact media repeats inside shard")
        # Constructing groups also rejects a canonical video split into
        # noncontiguous media runs.
        group_physical_videos(self.videos)
        if self.candidate_attempts != CONTRACT.candidate_attempt_ceiling(
            self.context_count
        ):
            raise ValueError("candidate attempt ceiling differs")
        if (
            self.parity_attempts < 0
            or self.retry_reserve < 0
            or self.max_attempts
            != self.candidate_attempts + self.parity_attempts + self.retry_reserve
        ):
            raise ValueError("attempt allocation is invalid")
        if (
            self.input_size_bytes <= 0
            or not math.isfinite(self.estimated_seconds)
            or self.estimated_seconds < 0
        ):
            raise ValueError("shard input size or runtime estimate is invalid")

    @property
    def context_ids(self) -> tuple[str, ...]:
        """Return flattened context IDs in plan order."""
        return tuple(row.sample_id for video in self.videos for row in video.contexts)

    @property
    def physical_videos(self) -> tuple[PhysicalVideoGroup, ...]:
        """Return derived indivisible canonical-video groups."""
        return group_physical_videos(self.videos)

    @property
    def video_count(self) -> int:
        """Return the canonical physical-video count."""
        return len(self.physical_videos)

    @property
    def media_count(self) -> int:
        """Return the exact media-asset count."""
        return len(self.videos)

    @property
    def context_count(self) -> int:
        """Return the context count."""
        return len(self.context_ids)

    def input_payload(self) -> JsonObject:
        """Return exact worker-input content."""
        return {
            "schema_version": SHARD_INPUT_SCHEMA_VERSION,
            "shard_index": self.shard_index,
            "shard_id": self.shard_id,
            "videos": [video.to_dict() for video in self.videos],
        }

    def summary_dict(self) -> JsonObject:
        """Return the compact plan-manifest record."""
        payload: JsonObject = asdict(self)
        del payload["videos"]
        payload.update(
            video_count=self.video_count,
            context_count=self.context_count,
            ordered_context_ids_sha256=ordered_strings_sha256(self.context_ids),
        )
        return payload


@dataclass(frozen=True)
class RunPlan:
    """Complete immutable run plan with loaded shard inputs.

    Attributes:
        phase/run_kind/tier/contract_sha256: Protocol identities.
        roster_bundle/roster_manifest_sha256/roster_sha256: Roster identity.
        selection_sha256/selection_seed: Ordered selection identity.
        max_videos/max_contexts_per_video/requested_sample_ids: Selection limits.
        timing_rate_sha256/timing_rate_file_sha256: Timing identity.
        model_startup_seconds/seconds_per_work_unit/target_seconds: Timing model.
        shards (tuple[ShardPlan, ...]): Ordered worker shards.
    """

    phase: PhaseName
    run_kind: RunKind
    tier: TierName
    contract_sha256: str
    roster_bundle: str
    roster_manifest_sha256: str
    roster_sha256: str
    selection_sha256: str
    selection_seed: int
    max_videos: int | None
    max_contexts_per_video: int | None
    requested_sample_ids: tuple[str, ...]
    timing_rate_sha256: str | None
    timing_rate_file_sha256: str | None
    model_startup_seconds: float
    seconds_per_work_unit: float | None
    target_seconds: float | None
    shards: tuple[ShardPlan, ...]

    def __post_init__(self) -> None:
        """Validate coverage and production timing requirements."""
        if self.phase != "primary" or self.contract_sha256 != CONTRACT.sha256():
            raise ValueError("run protocol differs from the active contract")
        if not Path(self.roster_bundle).is_absolute():
            raise ValueError("roster_bundle must be absolute")
        if not self.shards or tuple(item.shard_index for item in self.shards) != tuple(
            range(len(self.shards))
        ):
            raise ValueError("run shards must be nonempty and contiguous")
        videos: tuple[str, ...] = tuple(
            video.physical_video_id
            for shard in self.shards
            for video in shard.physical_videos
        )
        if len(set(self.context_ids)) != self.context_count or len(set(videos)) != len(
            videos
        ):
            raise ValueError("contexts or videos repeat across shards")
        timing: tuple[object, ...] = (
            self.timing_rate_sha256,
            self.timing_rate_file_sha256,
            self.seconds_per_work_unit,
            self.target_seconds,
        )
        if (self.run_kind == "production") != all(
            value is not None for value in timing
        ):
            raise ValueError("only production plans require complete timing inputs")

    @property
    def context_ids(self) -> tuple[str, ...]:
        """Return all context IDs in plan order."""
        return tuple(item for shard in self.shards for item in shard.context_ids)

    @property
    def context_count(self) -> int:
        """Return the selected context count."""
        return len(self.context_ids)

    @property
    def video_count(self) -> int:
        """Return the selected physical-video count."""
        return sum(shard.video_count for shard in self.shards)

    @property
    def max_attempts(self) -> int:
        """Return the all-shard Qwen-attempt ceiling."""
        return sum(shard.max_attempts for shard in self.shards)

    def manifest_base(self) -> JsonObject:
        """Return compact plan content excluding its own digest."""
        payload: JsonObject = asdict(self)
        payload.update(
            schema_version=PLAN_SCHEMA_VERSION,
            requested_sample_ids=list(self.requested_sample_ids),
            shards=[shard.summary_dict() for shard in self.shards],
            context_count=self.context_count,
            video_count=self.video_count,
            ordered_context_ids_sha256=ordered_strings_sha256(self.context_ids),
            max_attempts=self.max_attempts,
        )
        return payload

    def sha256(self) -> str:
        """Return the semantic plan digest."""
        return sha256_json(self.manifest_base())

    def manifest(self) -> JsonObject:
        """Return the self-authenticating plan manifest."""
        return {**self.manifest_base(), "plan_sha256": self.sha256()}


__all__: list[str] = [
    "CONTEXT_SCHEMA_VERSION",
    "ContextRow",
    "JsonObject",
    "LocatorKind",
    "MediaLocator",
    "MembershipBand",
    "PlannedGeometry",
    "PlannedMedia",
    "PlannedVideo",
    "PhysicalVideoGroup",
    "RosterSelection",
    "RunPlan",
    "ShardPlan",
    "TimingObservation",
    "TimingRate",
    "as_object",
    "construct",
    "group_physical_videos",
    "require_sha256",
]
