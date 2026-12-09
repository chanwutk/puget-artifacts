# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Load, validate, prioritize, and partition M6.2 v3 inputs."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import cast

from .common import compact_json, JsonObject, sha256_bytes
from .contracts import Route, Sample, TimestampAnchor

# Non-timestamp routes run in this order after timestamp-anchored questions.
CATEGORY_PRIORITY: dict[str, int] = {
    "relative_segment": 1,
    "event_relationship": 2,
    "other_temporal": 3,
    "no_temporal": 4,
}


def route_json(route: Route) -> JsonObject:
    """Convert one route to JSON-compatible data.

    Args:
        route (Route): Validated route.

    Returns:
        JsonObject: Route representation.
    """
    return {
        "category": route.category,
        "subtype": route.subtype,
        "evidence": list(route.evidence),
        "timestamp_anchors": [
            dataclasses.asdict(item) for item in route.timestamp_anchors
        ],
        "question_sha256": route.question_sha256,
    }


def sample_sha256(sample: Sample) -> str:
    """Hash all semantic inputs for resume validation.

    Args:
        sample (Sample): Input sample.

    Returns:
        str: SHA-256 digest.
    """
    payload: JsonObject = {
        "sample_id": sample.sample_id,
        "video_key": sample.video_key,
        "video_path": str(sample.video_path),
        "question": sample.question,
        "answer": sample.answer,
        "choices": sample.choices,
        "route": route_json(sample.route),
    }
    return sha256_bytes(compact_json(payload).encode("utf-8"))


def question_identity(
    sample_id: str,
    question: str,
    answer: str,
    choices: dict[str, str],
    route: JsonObject,
) -> str:
    """Hash what makes a question the same across runs, without file paths.

    ``sample_sha256`` includes the local video path, which changes whenever a
    run extracts the videos into its own directory; this digest does not.

    Args:
        sample_id (str): Source sample identifier (it names the video).
        question (str): Question text with choices.
        answer (str): Reference answer letter.
        choices (dict[str, str]): Option text by letter.
        route (JsonObject): ``route_json`` of the M4.3 route.

    Returns:
        str: SHA-256 digest.
    """
    payload: JsonObject = {
        "sample_id": sample_id,
        "question": question,
        "answer": answer,
        "choices": choices,
        "route": route,
    }
    return sha256_bytes(compact_json(payload).encode("utf-8"))


def _json_array(value: object, field: str) -> list[object]:
    """Decode a JSON-array field that may itself be serialized text.

    Args:
        value (object): Raw field value.
        field (str): Field name for diagnostics.

    Returns:
        list[object]: Decoded list.

    Raises:
        ValueError: If the value is not an array.
    """
    decoded: object = json.loads(value) if isinstance(value, str) else value
    if not isinstance(decoded, list):
        raise ValueError(f"{field} must be an array")
    return decoded


def load_routes(path: Path) -> dict[str, Route]:
    """Load completed M4.3 routes keyed by sample identifier.

    Args:
        path (Path): M4.3 ``routes.jsonl`` output.

    Returns:
        dict[str, Route]: Validated completed routes.

    Raises:
        ValueError: If rows are incomplete, invalid, or duplicated.
    """
    routes: dict[str, Route] = {}
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            raw: object = json.loads(line)
            if not isinstance(raw, dict):
                raise ValueError(f"route line {line_number} must be an object")
            sample_id_raw: object = raw.get("sample_id")
            if not isinstance(sample_id_raw, str) or not sample_id_raw:
                raise ValueError(f"route line {line_number} lacks sample_id")
            if sample_id_raw in routes:
                raise ValueError(f"duplicate route sample_id: {sample_id_raw}")
            if raw.get("status") != "succeeded":
                raise ValueError(f"route {sample_id_raw} is not completed")
            category_raw: object = raw.get("category")
            subtype_raw: object = raw.get("subtype")
            question_raw: object = raw.get("question")
            question_sha_raw: object = raw.get("question_sha256")
            if not isinstance(category_raw, str) or category_raw not in {
                "timestamp",
                *CATEGORY_PRIORITY,
            }:
                raise ValueError(f"route {sample_id_raw} has invalid category")
            if not isinstance(subtype_raw, str) or not subtype_raw:
                raise ValueError(f"route {sample_id_raw} has invalid subtype")
            if (
                not isinstance(question_raw, str)
                or not isinstance(question_sha_raw, str)
                or sha256_bytes(question_raw.encode("utf-8")) != question_sha_raw
            ):
                raise ValueError(f"route {sample_id_raw} has invalid question identity")
            evidence_values: list[object] = _json_array(
                raw.get("evidence_json", []), "evidence_json"
            )
            if not all(isinstance(item, str) for item in evidence_values):
                raise ValueError(f"route {sample_id_raw} has invalid evidence")
            anchor_values: list[object] = _json_array(
                raw.get("timestamp_anchors_json", []), "timestamp_anchors_json"
            )
            anchors: list[TimestampAnchor] = []
            for item in anchor_values:
                if not isinstance(item, dict):
                    raise ValueError(f"route {sample_id_raw} has invalid anchor")
                text_raw: object = item.get("text")
                mode_raw: object = item.get("mode_hint")
                if (
                    not isinstance(text_raw, str)
                    or not text_raw
                    or mode_raw
                    not in {
                        "file_timeline",
                        "on_screen_display",
                        "ambiguous",
                    }
                ):
                    raise ValueError(f"route {sample_id_raw} has invalid anchor")
                anchors.append(TimestampAnchor(text_raw, cast(str, mode_raw)))
            if category_raw == "timestamp" and not anchors:
                raise ValueError(f"timestamp route {sample_id_raw} has no anchor")
            routes[sample_id_raw] = Route(
                category_raw,
                subtype_raw,
                tuple(cast(list[str], evidence_values)),
                tuple(anchors),
                question_sha_raw,
            )
    if not routes:
        raise ValueError("route file contains no completed routes")
    return routes


def load_samples(manifest: Path, routes_path: Path) -> list[Sample]:
    """Join the MCQ manifest to completed M4.3 routes and priority-sort it.

    Args:
        manifest (Path): Current M6.2 MCQ JSONL manifest.
        routes_path (Path): Completed M4.3 routes JSONL.

    Returns:
        list[Sample]: Every manifest sample in temporal-priority order.

    Raises:
        ValueError: If a row is invalid, duplicated, or lacks a route.
    """
    routes: dict[str, Route] = load_routes(routes_path)
    samples: list[Sample] = []
    seen: set[str] = set()
    with manifest.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            raw: object = json.loads(line)
            if not isinstance(raw, dict):
                raise ValueError(f"manifest line {line_number} must be an object")
            sample_id_raw: object = raw.get("sample_id")
            video_path_raw: object = raw.get("video_path")
            question_raw: object = raw.get("question")
            answer_raw: object = raw.get("answer")
            choices_raw: object = raw.get("choices")
            if not all(
                isinstance(value, str) and value.strip()
                for value in (sample_id_raw, video_path_raw, question_raw, answer_raw)
            ):
                raise ValueError(f"manifest line {line_number} has invalid strings")
            assert isinstance(sample_id_raw, str)
            assert isinstance(video_path_raw, str)
            assert isinstance(question_raw, str)
            assert isinstance(answer_raw, str)
            if sample_id_raw in seen:
                raise ValueError(f"duplicate sample_id: {sample_id_raw}")
            route: Route | None = routes.get(sample_id_raw)
            if route is None:
                raise ValueError(f"sample {sample_id_raw} lacks a completed M4.3 route")
            stem: str = routing_question_stem(question_raw)
            if route.question_sha256 != sha256_bytes(stem.encode("utf-8")):
                raise ValueError(f"sample {sample_id_raw} route question differs")
            if not isinstance(choices_raw, dict) or not choices_raw:
                raise ValueError(f"manifest line {line_number} has invalid choices")
            choices: dict[str, str] = {}
            for key, value in choices_raw.items():
                if not isinstance(key, str) or not isinstance(value, str):
                    raise ValueError(f"manifest line {line_number} has invalid choices")
                choices[key.upper()] = value
            answer: str = answer_raw.upper()
            if answer not in choices:
                raise ValueError(f"manifest line {line_number} has invalid answer")
            video_path: Path = Path(video_path_raw)
            if not video_path.is_absolute():
                video_path = (manifest.parent / video_path).resolve()
            if not video_path.is_file():
                raise ValueError(f"sample video is missing: {video_path}")
            video_key_raw: object = raw.get("video_id", str(video_path))
            if not isinstance(video_key_raw, str) or not video_key_raw:
                raise ValueError(f"manifest line {line_number} has invalid video key")
            seen.add(sample_id_raw)
            samples.append(
                Sample(
                    sample_id_raw,
                    video_key_raw,
                    video_path,
                    question_raw.strip(),
                    answer,
                    choices,
                    route,
                )
            )
    if not samples:
        raise ValueError("manifest contains no samples")
    samples.sort(key=lambda item: (route_priority(item.route), item.sample_id))
    return samples


def routing_question_stem(value: str) -> str:
    """Match M4.3's choice-free question normalization for identity checks.

    Args:
        value (str): Source MCQ text.

    Returns:
        str: Question stem used by M4.3.

    Raises:
        ValueError: If no question text remains.
    """
    cleaned: str = value.replace("<image>", "").replace("<video>", "").strip()
    lines: list[str] = []
    for line in cleaned.splitlines():
        if re.match(r"^\s*[A-E][.)]\s+", line):
            break
        if line.strip().lower().startswith(("please respond", "please provide")):
            continue
        if line.strip():
            lines.append(line.strip())
    stem: str = " ".join(lines).strip()
    if not stem:
        raise ValueError("routing question stem is empty")
    return stem


def route_priority(route: Route) -> int:
    """Return the requested M4.3 processing priority.

    Args:
        route (Route): Sample route.

    Returns:
        int: Lower values run first.
    """
    if route.timestamp_anchors:
        return 0
    return CATEGORY_PRIORITY.get(route.category, 3)


def key_index_for_worker(worker_id: int, key_count: int) -> int:
    """Assign credentials to worker processes without shared coordination.

    Args:
        worker_id (int): Stable worker index.
        key_count (int): Available credential count.

    Returns:
        int: Round-robin credential index.

    Raises:
        ValueError: If either input is invalid.
    """
    if worker_id < 0 or key_count <= 0:
        raise ValueError("worker_id and key_count must be valid")
    return worker_id % key_count


def worker_key_indices(
    process_count: int,
    key_count: int,
    workers_per_key: tuple[int, ...] | None,
) -> list[int]:
    """Choose the one credential index each worker process uses.

    Without explicit counts, keys go round-robin across workers. With
    ``workers_per_key``, key 0 serves the first ``workers_per_key[0]`` workers,
    key 1 the next block, and so on. Every worker gets about the same number
    of samples, so a key's share of the work equals its share of the workers.
    This lets a key with a higher provider rate limit take proportionally
    more videos instead of finishing early and sitting idle. A count of 0
    leaves that key unused (e.g. while its provider quota is throttled).

    Args:
        process_count (int): Worker-process count.
        key_count (int): Number of keys in use, in key-file order.
        workers_per_key (tuple[int, ...] | None): Workers per key in key-file
            order, or None for round-robin.

    Returns:
        list[int]: Credential index for each worker id.

    Raises:
        ValueError: If a count is negative or the counts do not give every
            worker exactly one key.
    """
    if workers_per_key is None:
        return [
            key_index_for_worker(worker_id, key_count)
            for worker_id in range(process_count)
        ]
    if len(workers_per_key) != key_count:
        raise ValueError("workers_per_key needs exactly one count per key")
    if any(count < 0 for count in workers_per_key):
        raise ValueError("worker counts cannot be negative")
    if sum(workers_per_key) != process_count:
        raise ValueError("workers_per_key must add up to the process count")
    return [
        key_index
        for key_index, count in enumerate(workers_per_key)
        for unused in range(count)
    ]


def partition_samples(
    samples: list[Sample], process_count: int
) -> list[list[tuple[int, Sample]]]:
    """Give each video to one worker, balance sample counts, and group videos.

    Every question about a video runs on the same worker, and therefore with
    the same API key, back to back, so the uploaded video and its prompt
    prefix stay warm in the provider cache. Videos are assigned largest first
    to the least-loaded worker (greedy longest-processing-time balancing).
    Inside a shard, videos run in the priority order of their first question.
    The assignment depends only on the priority-sorted samples and the
    process count, so reruns rebuild identical shards.

    Args:
        samples (list[Sample]): Priority-sorted selected samples.
        process_count (int): Worker-process count.

    Returns:
        list[list[tuple[int, Sample]]]: Per-worker ``(ordinal, sample)`` pairs,
            where ``ordinal`` is the sample's priority-sorted position.

    Raises:
        ValueError: If ``process_count`` is not positive.
    """
    if process_count <= 0:
        raise ValueError("process_count must be positive")
    by_video: dict[str, list[tuple[int, Sample]]] = {}
    for ordinal, sample in enumerate(samples):
        by_video.setdefault(sample.video_key, []).append((ordinal, sample))
    # Largest video first; the video key breaks ties deterministically.
    videos: list[list[tuple[int, Sample]]] = sorted(
        by_video.values(), key=lambda items: (-len(items), items[0][1].video_key)
    )
    groups: list[list[list[tuple[int, Sample]]]] = [
        [] for unused in range(process_count)
    ]
    loads: list[int] = [0] * process_count
    for items in videos:
        # Least-loaded worker; the lower worker index breaks ties.
        worker: int = min(range(process_count), key=lambda index: (loads[index], index))
        groups[worker].append(items)
        loads[worker] += len(items)
    # Each video's items are already in ordinal order, so items[0][0] is the
    # video's highest-priority question.
    return [
        [
            item
            for items in sorted(shard, key=lambda items: items[0][0])
            for item in items
        ]
        for shard in groups
    ]


def load_keys(path: Path) -> list[str]:
    """Load one or more Model API keys in stable file order.

    Args:
        path (Path): One-key-per-line credential file.

    Returns:
        list[str]: Valid credentials.

    Raises:
        ValueError: If no valid key is present.
    """
    keys: list[str] = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not keys or any(not key.startswith("LLM|") for key in keys):
        raise ValueError("API key file must contain one or more LLM|... keys")
    return keys
