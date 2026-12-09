# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Prepare add-only VideoMarathon inputs without decoding any videos.

Muse's SHA identifies its labelled copy, not necessarily the HPC file. Keep it
separate; GPU workers authenticate actual video bytes and discover geometry.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

ROOT: Path = Path(__file__).resolve().parents[2]
for directory in (ROOT / "exprs/M6.5", ROOT / "exprs/M3.4_leakage_audit"):
    sys.path.insert(0, str(directory))
import _bootstrap  # noqa: E402,F401 -- reuse native authenticated metadata helpers.
from m34.normalize import normalize_llava, VideoId  # noqa: E402
from m634.hash_utils import file_sha256  # noqa: E402
from m65.artifact import read_bound_json  # noqa: E402
from m721.plan.types import require_sha256  # noqa: E402

# Accepted nonlocalized routes use the unchanged all-positive temporal target.
LOCALIZED: frozenset[str] = frozenset(
    {"timestamp", "relative_segment", "event_relationship"}
)
CATEGORIES: frozenset[str] = LOCALIZED | {"other_temporal", "no_temporal"}


def load_exports(
    exports: Sequence[tuple[Path, str]],
) -> list[dict[str, object]]:
    """Read authenticated accepted, video-dependent rows from the four exports.

    Args:
        exports (Sequence[tuple[Path, str]]): Export directories and pinned
            manifest digests; snapshots are independent, not cumulative.
    Returns:
        list[dict[str, object]]: Original fields plus separate Muse-copy provenance.
    Raises:
        RuntimeError: Bytes, sample identity, category, or accepted ranges differ.
    """
    samples: list[dict[str, object]] = []
    seen: set[str] = set()
    for directory, digest in exports:
        manifest: dict[str, object] = read_bound_json(
            directory / "manifest.json", digest
        )
        if not directory.name.startswith("export_videomarathon"):
            raise RuntimeError("expected an add-only VideoMarathon V2 export")
        for name, expected in cast(dict[str, str], manifest["files"]).items():
            if Path(name).name != name or file_sha256(directory / name) != expected:
                raise RuntimeError(f"VideoMarathon export file differs: {name}")
        accepted: int = 0
        total: int = 0
        with (directory / "samples.jsonl").open() as stream:
            for line in stream:
                total += 1
                sample: dict[str, object] = json.loads(line)
                if sample.get("training_label") != "accepted":
                    continue
                accepted += 1
                if sample.get("question_only_answerable") is not False:
                    raise RuntimeError("accepted VideoMarathon row must need video")
                key: str = cast(str, sample["sample_id"])
                duration: float = float(cast(float, sample["duration_seconds"]))
                intervals: list[dict[str, float]] = cast(
                    list[dict[str, float]], sample["training_ranges"]
                )
                category: str = cast(
                    str, cast(dict[str, object], sample["route"])["category"]
                )
                choices: dict[str, str] = cast(dict[str, str], sample["choices"])
                require_sha256(sample["source_sha256"], "Muse source_sha256")
                if (
                    key in seen
                    or category not in CATEGORIES
                    or not math.isfinite(duration)
                    or duration <= 0
                    or not intervals
                    or any(
                        not 0
                        <= interval["start_seconds"]
                        < interval["end_seconds"]
                        <= duration
                        for interval in intervals
                    )
                    or sample["answer"] not in choices
                    or not all(
                        isinstance(text, str) and text for text in choices.values()
                    )
                ):
                    raise RuntimeError(f"VideoMarathon accepted row differs: {key}")
                seen.add(key)
                samples.append(
                    {
                        **sample,
                        "muse_source_sha256": sample["source_sha256"],
                        "source_export": {"path": str(directory), "sha256": digest},
                        "is_temporal": category in LOCALIZED,
                        "temporal_target_policy": (
                            "range_projected" if category in LOCALIZED else "all_cubes"
                        ),
                    }
                )
        if (total, accepted) != (manifest["samples"], manifest["training_samples"]):
            raise RuntimeError("VideoMarathon counts differ from the pinned manifest")
    return sorted(samples, key=lambda sample: cast(str, sample["sample_id"]))


def resolve_video(
    sample: Mapping[str, object],
    *,
    copied_video_root: Path,
    copied_manifest: Mapping[str, dict[str, object]],
    datasets: Path,
) -> dict[str, object]:
    """Resolve actual HPC paths without hashing or decoding large source videos.

    Args:
        sample (Mapping[str, object]): Accepted export row.
        copied_video_root (Path): Add-only mirror/Panda copy directory.
        copied_manifest (Mapping[str, dict[str, object]]): Pinned member records.
        datasets (Path): Configured shared datasets root.
    Returns:
        dict[str, object]: Physical identity and file stat; expected SHA is null
            for original HPC files until authenticated by the GPU worker.
    Raises:
        RuntimeError: Member escapes its source, source is unknown, or bytes differ.
        FileNotFoundError: Neither supported HPC copy exists.
    """
    member: str = cast(str, sample["member"])
    relative: Path = Path(member)
    if relative.is_absolute() or ".." in relative.parts or len(relative.parts) != 2:
        raise RuntimeError("VideoMarathon member must stay inside its source")
    expected: str | None = None
    subset: str = cast(str, sample["subset"])
    if subset == "videomarathon_panda" and relative.parts[0] == "panda":
        copy: dict[str, object] = copied_manifest[member]
        path: Path = copied_video_root / relative
        expected = cast(str, copy["sha256"])
        if path.stat().st_size != copy["bytes"]:
            raise RuntimeError(f"copied VideoMarathon bytes differ: {member}")
    elif subset == "videomarathon_ego4d" and relative.parts[0] == "ego4d":
        path = datasets / "ego4d/v2/video_540ss" / relative.name
        if not path.is_file():
            path = datasets / "ego4d/v2/full_scale" / relative.name
    elif subset == "videomarathon_activitynet" and relative.parts[0] == "activitynet":
        if not relative.name.startswith("v_"):
            raise RuntimeError("ActivityNet export must retain its v_ source prefix")
        path = (
            datasets / "activitynet/videos" / relative.name.removeprefix("v_")
        )
    else:
        raise RuntimeError(f"unsupported VideoMarathon source: {subset}/{member}")
    video: VideoId = normalize_llava(member)
    if not video.comparable or not path.is_file():
        raise RuntimeError(f"VideoMarathon source is missing or unresolvable: {member}")
    return {
        "physical_video_namespace": video.namespace.value,
        "physical_video_key": video.key,
        "media_path": str(path.resolve()),
        "file_size_bytes": path.stat().st_size,
        "expected_media_sha256": expected,
    }


def _tokens(record: Mapping[str, object]) -> tuple[str, ...]:
    """Return identity links that must share one split, including re-encodes.

    Args:
        record (Mapping[str, object]): New source or normalized historical row.
    Returns:
        tuple[str, ...]: Canonical source, path, and available byte-hash links.
    """
    links: list[str] = [
        f"id:{record['physical_video_namespace']}:{record['physical_video_key']}"
    ]
    for name, prefix in (
        ("media_path", "path"),
        ("muse_source_sha256", "sha"),
        ("media_sha256", "sha"),
        ("expected_media_sha256", "sha"),
    ):
        value: object = record.get(name)
        if isinstance(value, str) and value:
            links.append(f"{prefix}:{value}")
    return tuple(links)


def prepare_source_plan(
    exports: Sequence[tuple[Path, str]],
    *,
    copied_video_root: Path,
    copied_manifest_sha256: str,
    datasets: Path,
    previous_inventories: Sequence[tuple[Path, str]],
    benchmark_index: tuple[Path, str],
    teacher: Mapping[str, object],
    source_manifest_sha256: str,
    workers: int,
    validation_fraction: float,
    heldout_identities: frozenset[tuple[str, str]] = frozenset(),
) -> dict[str, object]:
    """Assign safe whole-video groups while preserving all original split owners.

    New independent videos use seed-zero M7.2 hash ordering and its nearest
    context-count prefix. No stratification or extra replay draw is introduced.

    Args:
        exports (Sequence[tuple[Path, str]]): Four authenticated temporal exports.
        copied_video_root (Path): Actual transferred mirror/Panda videos.
        copied_manifest_sha256 (str): Pinned manifest.jsonl digest.
        datasets (Path): Configured datasets root.
        previous_inventories (Sequence[tuple[Path, str]]): Unchanged V5q split inventories.
        benchmark_index (tuple[Path, str]): Authenticated M3.4 benchmark-video index.
        teacher (Mapping[str, object]): Unchanged E10 teacher/source recipe bindings.
        source_manifest_sha256 (str): Authenticated source used by new workers.
        workers (int): Independent assignment count across both allocations.
        validation_fraction (float): Original validation fraction for new videos.
        heldout_identities (frozenset[tuple[str, str]]): Broader old held-out IDs.
    Returns:
        dict[str, object]: Metadata-only assignments for GPU probe/cache/mask workers.
    Raises:
        RuntimeError: Input hashes, split provenance, aliases, or population differ.
    """
    if workers < 1 or not 0 < validation_fraction < 1:
        raise RuntimeError(
            "VideoMarathon requires workers and an interior split fraction"
        )
    manifest_path: Path = copied_video_root / "manifest.jsonl"
    if file_sha256(manifest_path) != copied_manifest_sha256:
        raise RuntimeError("VideoMarathon copied-video manifest differs")
    copies: dict[str, dict[str, object]] = {}
    with manifest_path.open() as stream:
        for line in stream:
            copy: dict[str, object] = json.loads(line)
            member: str = cast(str, copy["member"])
            if member in copies:
                raise RuntimeError("copied-video manifest repeats a member")
            copies[member] = copy
    old_owners: dict[str, str] = {}
    old_samples: set[str] = set()
    for path, digest in previous_inventories:
        inventory: dict[str, object] = read_bound_json(path, digest)
        split: str = cast(str, inventory["split"])
        if inventory.get("schema_version") != "m65-unified-data-v1" or split not in {
            "train",
            "validation",
        }:
            raise RuntimeError(
                "VideoMarathon requires unchanged original split inventories"
            )
        for example in cast(list[dict[str, object]], inventory["examples"]):
            row: dict[str, object] = cast(dict[str, object], example["row"])
            roster: dict[str, object] = cast(dict[str, object], example["roster_row"])
            locator: dict[str, object] = json.loads(
                cast(str, row["media_locator_json"])
            )
            historical: dict[str, object] = {
                **roster,
                "media_sha256": row["media_sha256"],
                "media_path": (
                    str(Path(cast(str, locator["file_path"])).resolve())
                    if locator["kind"] == "file"
                    else None
                ),
            }
            old_samples.add(cast(str, row["context_id"]))
            for token in _tokens(historical):
                if token in old_owners and old_owners[token] != split:
                    raise RuntimeError(
                        "original inventories already share a video across splits"
                    )
                old_owners[token] = split
    benchmark: dict[str, object] = read_bound_json(*benchmark_index)
    benchmark_ids: dict[str, list[str]] = cast(
        dict[str, list[str]], benchmark["by_namespace"]
    )
    samples: list[dict[str, object]] = load_exports(exports)
    parents: dict[str, str] = {}

    def root(token: str) -> str:
        """Resolve one identity component with path compression.

        Args:
            token (str): Identity link.
        Returns:
            str: Component representative.
        """
        parents.setdefault(token, token)
        if parents[token] != token:
            parents[token] = root(parents[token])
        return parents[token]

    for sample in samples:
        sample.update(
            resolve_video(
                sample,
                copied_video_root=copied_video_root,
                copied_manifest=copies,
                datasets=datasets,
            )
        )
        links: tuple[str, ...] = _tokens(sample)
        for token in links[1:]:
            parents[root(token)] = root(links[0])
    groups: dict[str, list[dict[str, object]]] = {}
    for sample in samples:
        groups.setdefault(root(_tokens(sample)[0]), []).append(sample)
    selected: list[dict[str, object]] = []
    excluded: list[dict[str, str]] = []
    for records in groups.values():
        if any(record["sample_id"] in old_samples for record in records):
            raise RuntimeError("new VideoMarathon data repeats an original question")
        if any(
            record["physical_video_key"]
            in benchmark_ids.get(cast(str, record["physical_video_namespace"]), [])
            for record in records
        ):
            excluded.extend(
                {
                    "sample_id": cast(str, record["sample_id"]),
                    "reason": "benchmark_overlap",
                }
                for record in records
            )
            continue
        owners: set[str] = {
            old_owners[token]
            for record in records
            for token in _tokens(record)
            if token in old_owners
        }
        if any(
            (
                cast(str, record["physical_video_namespace"]),
                cast(str, record["physical_video_key"]),
            )
            in heldout_identities
            for record in records
        ):
            owners.add("validation")
        if len(owners) > 1:
            raise RuntimeError(
                "VideoMarathon aliases bridge old training and validation videos"
            )
        first: dict[str, object] = records[0]
        rank: str = hashlib.sha256(
            json.dumps(
                [
                    "0",
                    "validation_all",
                    first["physical_video_namespace"],
                    first["physical_video_key"],
                ],
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        selected.append(
            {
                **{
                    name: first[name]
                    for name in (
                        "physical_video_namespace",
                        "physical_video_key",
                        "media_path",
                        "file_size_bytes",
                        "expected_media_sha256",
                    )
                },
                "group_id": rank,
                "split": next(iter(owners)) if owners else None,
                "samples": records,
            }
        )
    fresh: list[dict[str, object]] = sorted(
        (group for group in selected if group["split"] is None),
        key=lambda group: cast(str, group["group_id"]),
    )
    target: float = validation_fraction * sum(
        len(cast(list[object], group["samples"])) for group in fresh
    )
    cumulative: list[int] = [0]
    for group in fresh:
        cumulative.append(cumulative[-1] + len(cast(list[object], group["samples"])))
    cutoff: int = min(
        range(len(cumulative)),
        key=lambda count: (abs(cumulative[count] - target), cumulative[count], count),
    )
    for index, group in enumerate(fresh):
        group["split"] = "validation" if index < cutoff else "train"
    parts: list[list[dict[str, object]]] = [[] for _ in range(workers)]
    loads: list[int] = [0] * workers
    for group in sorted(
        selected,
        key=lambda item: (
            -len(cast(list[object], item["samples"])),
            cast(str, item["group_id"]),
        ),
    ):
        part: int = min(range(workers), key=lambda index: (loads[index], index))
        parts[part].append(group)
        loads[part] += len(cast(list[object], group["samples"]))
    return {
        "schema_version": "m66-videomarathon-source-v1",
        "experiment": "M6.6",
        "model_version": "V6q",
        "data_version": "MuseV2",
        "source_manifest_sha256": source_manifest_sha256,
        "teacher": dict(teacher),
        "inputs": {
            "exports": [
                {"path": str(path), "sha256": digest} for path, digest in exports
            ],
            "copied_video_manifest": {
                "path": str(manifest_path),
                "sha256": copied_manifest_sha256,
            },
            "previous_inventories": [
                {"path": str(path), "sha256": digest}
                for path, digest in previous_inventories
            ],
            "benchmark_index": {
                "path": str(benchmark_index[0]),
                "sha256": benchmark_index[1],
            },
        },
        "split_policy": {
            "seed": 0,
            "validation_fraction": validation_fraction,
            "stratification": False,
            "old_owners": "preserved",
            "hash_framing": "sha256(json_array(['0','validation_all',namespace,key]))",
            "prefix_rule": "nearest context-count prefix; ties lower count",
        },
        "workers": workers,
        "assignments": [
            {"part_id": part_id, "groups": groups}
            for part_id, groups in enumerate(parts)
        ],
        "sample_count": sum(loads),
        "accepted_before_exclusions": len(samples),
        "video_groups": len(selected),
        "excluded": excluded,
    }
