# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Scheme-aware normalisation of video identifiers into comparable keys.

The whole leakage join hinges on one question: when two corpora contain the
string ``video_1234``, is that the same video? Usually not. Perception Test and
CLEVRER both name clips ``video_<int>`` from independent counters, so a naive
basename intersection reports 52 collisions between them that are pure
namespace accidents.

The fix is to make the namespace part of the identity rather than a filter
applied afterwards. The public ``normalize_*`` functions return a
:class:`VideoId` carrying both a :class:`Namespace` and a key. Two comparable
ids are the same video **iff both fields match**. A cross-namespace collision
then cannot be expressed, so it cannot be reported.

Only :attr:`Namespace.YOUTUBE` is globally unique — an 11-character YouTube id
identifies a video across every corpus that re-hosts it, which is why
ActivityNet's ``v_`` prefix and LLaVA's ``ytb_`` prefix are stripped *into* that
namespace rather than kept as namespaces of their own. Every other namespace is
scoped to its upstream dataset.

:attr:`Namespace.OPAQUE` is the answer for a corpus that does not preserve its
upstream ids (HLVid renames everything to ``clip_<category>_video_<n>_<k>``).
Distinct OPAQUE values never match, including two values with the same key from
different corpora. An object still matches itself, preserving standard Python
reflexivity without letting independently normalised opaque ids intersect.
This correctly renders HLVid *inconclusive* at the identifier level rather than
falsely clean.
"""

from __future__ import annotations

import posixpath
import re
import types
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

# Container extensions stripped before keying. LLaVA-Video-178K and the
# benchmarks are not consistent about which container a re-host uses.
_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mkv", ".webm", ".avi", ".mov", ".m4v"}
)

# An 11-character YouTube id. Anchored, because plenty of non-YouTube ids are
# 11 characters of the same alphabet by coincidence.
_YOUTUBE_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9_-]{11}$")

# Charades v1 clip ids are exactly five uppercase alphanumerics.
_CHARADES_RE: re.Pattern[str] = re.compile(r"^[A-Z0-9]{5}$")

# Perception Test ships both bare `video_<int>` and LLaVA's
# `perceptiontest_video_<int>` renaming of the same clip.
_PERCEPTION_RE: re.Pattern[str] = re.compile(r"^(?:perceptiontest_)?video_(\d+)$")


class Namespace(str, Enum):
    """Identifier namespace a video key is scoped to.

    Two keys are only comparable inside the same namespace. ``YOUTUBE`` is the
    sole globally unique one; the rest are scoped to an upstream dataset whose
    ids carry no meaning elsewhere.
    """

    YOUTUBE = "youtube"
    CHARADES = "charades"
    EGO4D = "ego4d"
    PERCEPTION_TEST = "perception_test"
    CLEVRER = "clevrer"
    NEXTQA = "nextqa"
    SSV2 = "ssv2"
    MOMENTS_IN_TIME = "moments_in_time"
    FUNQA = "funqa"
    SCENE_QA = "scene_qa"
    VLNQA = "vlnqa"
    TVQA = "tvqa"
    NTURGBD = "nturgbd"
    OPAQUE = "opaque"


@dataclass(frozen=True, eq=False)
class VideoId:
    """A namespace-qualified video identifier.

    Attributes:
        namespace (Namespace): The namespace the key is scoped to.
        key (str): The normalised identifier within that namespace.
        raw (str): The original string, kept for reporting and debugging. It
            does not participate in equality for comparable ids.
    """

    namespace: Namespace
    key: str
    raw: str

    def __init__(self, namespace: Namespace, key: str, raw: str) -> None:
        """Initialize a canonical identifier and its reporting source.

        Args:
            namespace (Namespace): Namespace the key is scoped to.
            key (str): Normalized identifier within the namespace.
            raw (str): Original source string retained for diagnostics.

        Returns:
            None.
        """
        object.__setattr__(self, "namespace", namespace)
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "raw", raw)

    def __eq__(self, other: object) -> bool | types.NotImplementedType:
        """Compare canonical identities without including reporting metadata.

        Opaque ids deliberately retain object identity semantics: two opaque
        values cannot establish that they refer to the same physical video,
        even when their synthetic keys happen to be byte-identical.

        Args:
            other (object): Value to compare.

        Returns:
            bool | types.NotImplementedType: Whether both values establish the
                same video identity, or ``NotImplemented`` for another type.
        """
        if not isinstance(other, VideoId):
            return NotImplemented
        return self.matches(other)

    def __hash__(self) -> int:
        """Hash an id consistently with canonical equality.

        Returns:
            int: A canonical hash for comparable ids and an identity hash for
                opaque ids.
        """
        if not self.comparable:
            return object.__hash__(self)
        return hash((self.namespace, self.key))

    @property
    def comparable(self) -> bool:
        """Whether this id can participate in a cross-corpus match.

        Returns:
            bool: ``False`` for :attr:`Namespace.OPAQUE`, whose keys carry no
                upstream meaning and must never be intersected.
        """
        return self.namespace is not Namespace.OPAQUE

    def matches(self, other: VideoId) -> bool:
        """Whether two ids denote the same physical video.

        Args:
            other (VideoId): The id to compare against.

        Returns:
            bool: True for the same object, or when both distinct ids are
                comparable and share a namespace and key. Distinct opaque ids
                never match.
        """
        return self is other or (
            self.comparable
            and other.comparable
            and self.namespace is other.namespace
            and self.key == other.key
        )


def strip_extension(name: str) -> str:
    """Drop a trailing video container extension.

    Args:
        name (str): A filename or bare id.

    Returns:
        str: *name* without its container extension, unchanged if it has none.
    """
    suffix: str = posixpath.splitext(name)[1]
    if suffix.lower() in _VIDEO_EXTENSIONS:
        return name[: -len(suffix)]
    return name


def _normalise_separators(path: str) -> str:
    """Convert supported annotation-path separators to POSIX separators.

    Args:
        path (str): Annotation path that may contain slash or backslash
            separators.

    Returns:
        str: The same path with every separator represented by ``/``.
    """
    return path.replace("\\", "/")


def _path_segments(path: str) -> tuple[str, ...]:
    """Split an annotation path into nonempty, separator-normalised segments.

    Args:
        path (str): Annotation path using slash, backslash, or both.

    Returns:
        tuple[str, ...]: Nonempty POSIX-style path segments.
    """
    normalised: str = _normalise_separators(path)
    return tuple(segment for segment in normalised.split("/") if segment)


def _basename(path: str) -> str:
    """Filename component of a path, extension stripped.

    Args:
        path (str): A path or bare id using slash, backslash, or both.

    Returns:
        str: The bare stem.
    """
    normalised: str = _normalise_separators(path)
    return strip_extension(posixpath.basename(normalised.rstrip("/")))


def _youtube_key(stem: str) -> str | None:
    """Recover an 11-character YouTube id from a re-hosted stem.

    Handles the two re-host prefixes present in LLaVA-Video-178K: ActivityNet's
    ``v_<ytid>`` and the YouTube shard's ``ytb_<ytid>``.

    Args:
        stem (str): An extension-stripped basename.

    Returns:
        str | None: The YouTube id, or ``None`` if *stem* is not one.
    """
    for prefix in ("ytb_", "v_"):
        if stem.startswith(prefix):
            candidate: str = stem[len(prefix) :]
            # A known re-host prefix is authoritative. Do not reconsider the
            # full prefixed stem as a bare id when its payload is malformed.
            return candidate if _YOUTUBE_RE.match(candidate) else None
    if _YOUTUBE_RE.match(stem):
        return stem
    return None


# LLaVA-Video-178K source directory marker (one or more complete path segments)
# -> the namespace its clips belong to. Derived by enumerating the ``video``
# field of the MCQA shards used by the audit.
_LLAVA_SOURCE_NAMESPACES: tuple[tuple[str, Namespace], ...] = (
    ("academic_source/charades", Namespace.CHARADES),
    ("ego4d", Namespace.EGO4D),
    ("perception_test", Namespace.PERCEPTION_TEST),
    ("nextvideo", Namespace.NEXTQA),
    ("nextqa", Namespace.NEXTQA),
    ("activitynet", Namespace.YOUTUBE),
    ("liwei_youtube_videos", Namespace.YOUTUBE),
    ("ytb", Namespace.YOUTUBE),
)


def _contains_path_marker(path_segments: tuple[str, ...], marker: str) -> bool:
    """Check whether a source marker occupies complete path segments.

    Segment matching matters for short markers such as ``ytb``: a substring
    check would classify an unrelated directory such as ``notytbarchive`` as
    the YouTube shard.

    Args:
        path_segments (tuple[str, ...]): Lower-cased, nonempty path segments.
        marker (str): Slash-separated source marker to locate.

    Returns:
        bool: Whether the marker occurs as consecutive complete segments.
    """
    marker_segments: tuple[str, ...] = tuple(marker.split("/"))
    marker_width: int = len(marker_segments)
    return any(
        path_segments[index : index + marker_width] == marker_segments
        for index in range(len(path_segments) - marker_width + 1)
    )


# MVBench subtask folder (from lmms_eval/tasks/mvbench/utils.py DATA_LIST)
# -> upstream namespace. Note star/ and sta/ are BOTH Charades v1 footage, so a
# Charades match can come from action_localization as well as the action_*
# subtasks.
MVBENCH_FOLDER_NAMESPACES: dict[str, Namespace] = {
    "star/Charades_v1_480/": Namespace.CHARADES,
    "sta/sta_video/": Namespace.CHARADES,
    "perception/videos/": Namespace.PERCEPTION_TEST,
    "clevrer/video_validation/": Namespace.CLEVRER,
    "ssv2_video/": Namespace.SSV2,
    "Moments_in_Time_Raw/videos/": Namespace.MOMENTS_IN_TIME,
    "FunQA_test/test/": Namespace.FUNQA,
    "scene_qa/video/": Namespace.SCENE_QA,
    "vlnqa/": Namespace.VLNQA,
    "tvqa/frames_fps3_hq/": Namespace.TVQA,
    "nturgbd/": Namespace.NTURGBD,
}


def _mvbench_folder_key(folder: str) -> str:
    """Canonicalise an MVBench source-folder spelling for lookup.

    Args:
        folder (str): Folder from a task configuration or caller.

    Returns:
        str: Case-folded POSIX segments without empty or trailing segments.
    """
    segments: list[str] = [segment.casefold() for segment in _path_segments(folder)]
    return "/".join(segments)


@lru_cache(maxsize=1)
def _cached_mvbench_folder_lookup(
    source_items: tuple[tuple[str, Namespace], ...],
) -> Mapping[str, Namespace]:
    """Build an immutable canonical lookup for one source-mapping snapshot.

    Args:
        source_items (tuple[tuple[str, Namespace], ...]): Snapshot of the
            exported upstream-spelling mapping. Including it in the cache key
            prevents an in-process source-mapping update from reusing stale
            canonical entries.

    Returns:
        Mapping[str, Namespace]: Read-only canonical folder key to upstream
            namespace. The immutable view prevents callers from corrupting the
            shared cached value.
    """
    lookup: dict[str, Namespace] = {
        _mvbench_folder_key(folder): namespace for folder, namespace in source_items
    }
    return types.MappingProxyType(lookup)


def _mvbench_folder_lookup() -> Mapping[str, Namespace]:
    """Return the canonical lookup for the current public source mapping.

    The exported mapping retains upstream spellings so it can be audited
    directly against MVBench's DATA_LIST. Taking its small immutable snapshot
    on each call keeps mapping edits coherent, while the content-addressed
    cache avoids repeating canonicalisation during normal lookups.

    Returns:
        Mapping[str, Namespace]: Read-only canonical folder lookup.
    """
    source_items: tuple[tuple[str, Namespace], ...] = tuple(
        MVBENCH_FOLDER_NAMESPACES.items()
    )
    return _cached_mvbench_folder_lookup(source_items)


def _mvbench_folder_namespace(folder: str) -> Namespace | None:
    """Resolve an MVBench namespace from an exact or embedded folder marker.

    Exact canonical folder values retain their original lookup behavior. A
    caller may also include dataset-root prefixes or additional nesting after
    the canonical marker; those variants resolve only when consecutive segment
    matching identifies exactly one namespace.

    Args:
        folder (str): MVBench source folder or a path containing one.

    Returns:
        Namespace | None: The unique matching namespace, or ``None`` when no
            marker matches or markers from multiple namespaces are present.
    """
    folder_key: str = _mvbench_folder_key(folder)
    lookup: Mapping[str, Namespace] = _mvbench_folder_lookup()
    exact: Namespace | None = lookup.get(folder_key)
    if exact is not None:
        return exact

    path_segments: tuple[str, ...] = _path_segments(folder_key)
    matches: set[Namespace] = {
        namespace
        for marker, namespace in lookup.items()
        if _contains_path_marker(path_segments, marker)
    }
    return next(iter(matches)) if len(matches) == 1 else None


def _nested_youtube_key(video_path: str) -> str | None:
    """Recover a YouTube id stored after a YouCook2 path marker.

    Args:
        video_path (str): The annotation's ``video`` field.

    Returns:
        str | None: The sole YouTube id after a YouCook2 marker, or ``None``
            when there is no candidate or the path is ambiguous.
    """
    # YouCook2 has appeared with both ``youcook2/<recipe>/<ytid>/clip`` and
    # shallower/deeper directory layouts. Treat the marker case-insensitively
    # and search every following segment, including a terminal id filename,
    # rather than baking in one depth.
    segments: tuple[str, ...] = _path_segments(video_path)
    candidates: set[str] = {
        strip_extension(candidate)
        for index, segment in enumerate(segments[:-1])
        if segment.casefold() == "youcook2"
        for candidate in segments[index + 1 :]
        if _YOUTUBE_RE.match(strip_extension(candidate))
    }
    # Multiple candidate-looking parent directories are ambiguous, so fail
    # closed instead of guessing which one is the source-video id.
    return next(iter(candidates)) if len(candidates) == 1 else None


def normalize_llava(video_path: str) -> VideoId:
    """Normalise a LLaVA-Video-178K ``video`` field into a comparable id.

    The source directory is authoritative here: the same five-character stem
    means Charades under ``academic_source/Charades/`` and nothing at all
    elsewhere, so the namespace comes from the path rather than the stem shape.

    Args:
        video_path (str): The annotation's ``video`` field, e.g.
            ``academic_source/Charades/ZJRCS.mp4``.

    Returns:
        VideoId: The namespace-qualified id. Falls back to a shape-based guess
            when the source directory is unrecognised, and to
            :attr:`Namespace.OPAQUE` when that fails too.
    """
    # Checked BEFORE the basename markers: for a nested layout the basename is
    # a segment index, so any shape-based fallback would key on nonsense.
    raw_segments: tuple[str, ...] = _path_segments(video_path)
    nested: str | None = _nested_youtube_key(video_path)
    if nested is not None:
        return VideoId(Namespace.YOUTUBE, nested, video_path)

    stem: str = _basename(video_path)
    path_segments: tuple[str, ...] = tuple(
        segment.casefold() for segment in raw_segments
    )
    # A YouCook2 marker makes the nested source id authoritative. If none can
    # be recovered uniquely, do not reinterpret a candidate-looking basename.
    if "youcook2" in path_segments:
        return VideoId(Namespace.OPAQUE, stem, video_path)
    for marker, namespace in _LLAVA_SOURCE_NAMESPACES:
        if _contains_path_marker(path_segments, marker):
            if namespace is Namespace.YOUTUBE:
                youtube: str | None = _youtube_key(stem)
                # A YouTube-sourced shard whose stem is not a YouTube id is a
                # re-encode with a synthetic name; it has no comparable key.
                return (
                    VideoId(Namespace.YOUTUBE, youtube, video_path)
                    if youtube is not None
                    else VideoId(Namespace.OPAQUE, stem, video_path)
                )
            if namespace is Namespace.PERCEPTION_TEST:
                return _perception_id(stem, video_path)
            return VideoId(namespace, stem, video_path)
    return _guess_from_shape(stem, video_path)


def _perception_id(stem: str, raw: str) -> VideoId:
    """Normalise a Perception Test stem, tolerating LLaVA's rename.

    Args:
        stem (str): Extension-stripped basename.
        raw (str): Original string for reporting.

    Returns:
        VideoId: A ``PERCEPTION_TEST`` id keyed on the bare integer when the
            validated pattern matches, so ``perceptiontest_video_10098`` and
            ``video_10098`` unify; otherwise an ``OPAQUE`` id.
    """
    match: re.Match[str] | None = _PERCEPTION_RE.match(stem)
    if match is None:
        return VideoId(Namespace.OPAQUE, stem, raw)
    return VideoId(Namespace.PERCEPTION_TEST, match.group(1), raw)


def _guess_from_shape(stem: str, raw: str) -> VideoId:
    """Last-resort namespace inference from the identifier's shape alone.

    Only used when the source directory is unrecognised. Deliberately refuses
    to guess for the ambiguous ``video_<int>`` shape, which is precisely the
    string that collides across Perception Test and CLEVRER.

    Args:
        stem (str): Extension-stripped basename.
        raw (str): Original string for reporting.

    Returns:
        VideoId: A best-effort id, ``OPAQUE`` when the shape is ambiguous.
    """
    youtube: str | None = _youtube_key(stem)
    if youtube is not None:
        return VideoId(Namespace.YOUTUBE, youtube, raw)
    if _CHARADES_RE.match(stem):
        return VideoId(Namespace.CHARADES, stem, raw)
    return VideoId(Namespace.OPAQUE, stem, raw)


def normalize_mvbench(video_field: str, folder: str) -> VideoId:
    """Normalise an MVBench doc's video reference.

    Args:
        video_field (str): The doc's ``video`` value, relative to *folder*.
        folder (str): The subtask's ``DATA_LIST`` folder, which determines the
            upstream corpus.

    Returns:
        VideoId: The namespace-qualified id, ``OPAQUE`` for an unknown folder.
    """
    namespace: Namespace | None = _mvbench_folder_namespace(folder)
    stem: str = _basename(video_field)
    if namespace is None:
        return VideoId(Namespace.OPAQUE, stem, video_field)
    if namespace is Namespace.PERCEPTION_TEST:
        return _perception_id(stem, video_field)
    return VideoId(namespace, stem, video_field)


def normalize_youtube_benchmark(video_field: str) -> VideoId:
    """Normalise a benchmark whose filenames are YouTube ids.

    Covers VideoMME (``<videoID>.mp4``) and LongVideoBench (YouTube-sourced,
    per its own task config's ``From_YouTube: True``).

    Args:
        video_field (str): The doc's video path or id.

    Returns:
        VideoId: A ``YOUTUBE`` id, or ``OPAQUE`` when the stem is not an
            11-character YouTube id.
    """
    stem: str = _basename(video_field)
    youtube: str | None = _youtube_key(stem)
    if youtube is None:
        return VideoId(Namespace.OPAQUE, stem, video_field)
    return VideoId(Namespace.YOUTUBE, youtube, video_field)


def normalize_hlvid(video_field: str) -> VideoId:
    """Normalise an HLVid clip id.

    Always ``OPAQUE``. HLVid renames its footage to
    ``clip_<category>_video_<n>_<k>``, dropping the upstream YouTube id that the
    AutoGaze paper reports as the clips' source. Returning ``OPAQUE`` keeps the
    audit conservative: HLVid's zero identifier overlap is
    *inconclusive*, not clean, and only the embedding pass can settle it.

    Args:
        video_field (str): The clip filename or id.

    Returns:
        VideoId: An ``OPAQUE`` id that cannot match any distinct id.
    """
    return VideoId(Namespace.OPAQUE, _basename(video_field), video_field)
