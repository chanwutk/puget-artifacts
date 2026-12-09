# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build, publish, and load whole-video M7.2.1 shard plans."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from dataclasses import asdict
from itertools import groupby
from pathlib import Path, PurePosixPath
from typing import cast, Final

from m721.contract import (
    canonical_json,
    CONTRACT,
    ordered_strings_sha256,
    PLAN_SCHEMA_VERSION,
    RunKind,
    sha256_file,
    sha256_json,
    SHARD_INPUT_SCHEMA_VERSION,
    SMOKE_SAMPLE_IDS,
    TIMING_RATE_SCHEMA_VERSION,
)
from m721.plan.roster import ContextRow, JsonObject, RosterSelection
from m721.plan.types import (
    as_object,
    construct,
    PhysicalVideoGroup,
    PlannedMedia,
    PlannedVideo,
    RunPlan,
    ShardPlan,
    TimingObservation,
    TimingRate,
)

PLAN_FILENAME: Final[str] = "plan.json"
SHARD_INPUT_DIRECTORY: Final[str] = "shards"
DEFAULT_TARGET_SECONDS: Final[float] = 3_600.0
DEFAULT_RETRY_RESERVE_PER_SHARD: Final[int] = 2
SCOUT_RETRY_RESERVE_PER_SHARD: Final[int] = 4
SMOKE_RETRY_RESERVE: Final[int] = 2
SMOKE_PARITY_ATTEMPTS: Final[int] = 2


def build_timing_rate(
    observations: tuple[TimingObservation, ...], *, model_startup_seconds: float
) -> TimingRate:
    """Derive the frozen simple rate from scout measurements.

    Args:
        observations (tuple[TimingObservation, ...]): Per-video measurements.
        model_startup_seconds (float): Startup charged to every shard.

    Returns:
        TimingRate: Self-authenticating timing input.
    """
    if not observations:
        raise ValueError("timing observations are empty")
    elapsed: float = sum(item.elapsed_seconds for item in observations)
    payload: JsonObject = {
        "schema_version": TIMING_RATE_SCHEMA_VERSION,
        "model_startup_seconds": model_startup_seconds,
        "observations": [asdict(item) for item in observations],
        "seconds_per_work_unit": elapsed
        / sum(item.work_units for item in observations),
        "mean_video_seconds": elapsed / len(observations),
    }
    return TimingRate(
        model_startup_seconds,
        observations,
        float(payload["seconds_per_work_unit"]),
        float(payload["mean_video_seconds"]),
        sha256_json(payload),
    )


def load_timing_rate(path: Path, expected_file_sha256: str) -> TimingRate:
    """Load one timing file pinned by exact digest.

    Args:
        path (Path): Timing JSON file.
        expected_file_sha256 (str): Expected file digest.

    Returns:
        TimingRate: Validated timing rate.
    """
    observed: str = sha256_file(path)
    if observed != expected_file_sha256:
        raise ValueError("timing file SHA-256 differs from expected input")
    payload: JsonObject = as_object(json.loads(path.read_text()), "timing rate")
    if payload.get("schema_version") != TIMING_RATE_SCHEMA_VERSION:
        raise ValueError("unsupported timing-rate schema")
    raw: object = payload.get("observations")
    if not isinstance(raw, list):
        raise ValueError("timing observations must be a list")
    observations: tuple[TimingObservation, ...] = tuple(
        construct(TimingObservation, as_object(item, "timing observation"))
        for item in raw
    )
    return construct(
        TimingRate,
        payload,
        observations=observations,
        file_sha256=observed,
    )


def _videos(
    selection: RosterSelection, timing: TimingRate | None
) -> list[PhysicalVideoGroup]:
    """Group ordered contexts into exact media, then physical videos.

    Args:
        selection (RosterSelection): Ordered roster selection.
        timing (TimingRate | None): Optional production rate.

    Returns:
        list[PhysicalVideoGroup]: Ordered indivisible physical-video groups.
    """
    result: list[PhysicalVideoGroup] = []
    seen: set[str] = set()
    grouped: object = groupby(selection.contexts, key=lambda row: row.physical_video_id)
    for video_id, rows_iter in grouped:
        if video_id in seen:
            raise ValueError("selection is not contiguous by physical video")
        seen.add(video_id)
        rows: tuple[ContextRow, ...] = tuple(rows_iter)
        media_rows_by_key: dict[str, list[ContextRow]] = {}
        for row in rows:
            media_rows_by_key.setdefault(row.video_key, []).append(row)
        media: list[PlannedMedia] = []
        for media_rows_list in media_rows_by_key.values():
            media_rows: tuple[ContextRow, ...] = tuple(media_rows_list)
            tokens: int = media_rows[0].geometry.dense_m2_tokens
            seconds: float = (
                0.0
                if timing is None
                else timing.seconds_per_work_unit * len(media_rows) * tokens
            )
            media.append(
                PlannedMedia(
                    media_rows[0].physical_video_namespace,
                    media_rows[0].physical_video_key,
                    media_rows,
                    tokens,
                    seconds,
                )
            )
        result.append(
            PhysicalVideoGroup(
                rows[0].physical_video_namespace,
                rows[0].physical_video_key,
                tuple(media),
            )
        )
    return result


def _pack(
    videos: list[PhysicalVideoGroup], timing: TimingRate, target: float
) -> list[list[PhysicalVideoGroup]]:
    """Pack stable whole videos sequentially toward a runtime target.

    Args:
        videos (list[PhysicalVideoGroup]): Ordered canonical-video groups.
        timing (TimingRate): Authenticated timing model.
        target (float): Seconds per shard including startup.

    Returns:
        list[list[PhysicalVideoGroup]]: Sequential shards.
    """
    if not math.isfinite(target) or target <= timing.model_startup_seconds:
        raise ValueError("target_seconds must exceed model startup")
    available: float = target - timing.model_startup_seconds
    groups: list[list[PhysicalVideoGroup]] = []
    current: list[PhysicalVideoGroup] = []
    elapsed: float = 0.0
    for video in videos:
        if current and elapsed + video.estimated_seconds > available:
            groups.append(current)
            current, elapsed = [], 0.0
        current.append(video)
        elapsed += video.estimated_seconds
    if current:
        groups.append(current)
    return groups


def _shard(
    index: int,
    tier: str,
    videos: tuple[PhysicalVideoGroup, ...],
    retry: int,
    parity: int,
    startup: float,
) -> ShardPlan:
    """Build one content-addressed shard.

    Args:
        index (int): Contiguous shard index.
        tier (str): Selected roster tier.
        videos (tuple[PhysicalVideoGroup, ...]): Whole-video groups.
        retry (int): Retry reserve.
        parity (int): Smoke parity calls.
        startup (float): Startup estimate.

    Returns:
        ShardPlan: Frozen shard.
    """
    media: tuple[PlannedMedia, ...] = tuple(
        item for video in videos for item in video.media
    )
    # ``videos`` is the frozen v2 wire key. Its records are exact media assets;
    # the canonical grouping is reconstructed from their contiguous identities.
    video_payloads: list[JsonObject] = [item.to_dict() for item in media]
    shard_id: str = sha256_json(
        {"index": index, "tier": tier, "videos": video_payloads}
    )[:24]
    payload: JsonObject = {
        "schema_version": SHARD_INPUT_SCHEMA_VERSION,
        "shard_index": index,
        "shard_id": shard_id,
        "videos": video_payloads,
    }
    encoded: bytes = (canonical_json(payload) + "\n").encode()
    context_count: int = sum(video.context_count for video in videos)
    candidate: int = CONTRACT.candidate_attempt_ceiling(context_count)
    return ShardPlan(
        index,
        shard_id,
        media,
        f"{SHARD_INPUT_DIRECTORY}/{index:05d}-{shard_id}.json",
        hashlib.sha256(encoded).hexdigest(),
        len(encoded),
        candidate,
        parity,
        retry,
        candidate + parity + retry,
        startup + sum(video.estimated_seconds for video in videos),
    )


def _pilot_groups(
    selection: RosterSelection,
    videos: list[PhysicalVideoGroup],
    run_kind: RunKind,
    retry_override: int | None,
) -> tuple[list[list[PhysicalVideoGroup]], list[int], int]:
    """Validate and size one smoke or scout plan.

    Args:
        selection (RosterSelection): Frozen selection.
        videos (list[PhysicalVideoGroup]): Whole-video groups.
        run_kind (RunKind): Smoke or scout.
        retry_override (int | None): Requested reserve.

    Returns:
        tuple[list[list[PhysicalVideoGroup]], list[int], int]: Groups, parity, retry.
    """
    if run_kind == "smoke":
        valid: bool = (
            selection.requested_sample_ids == SMOKE_SAMPLE_IDS
            and len(videos) == 1
            and len(selection.contexts) == 2
            and retry_override in (None, SMOKE_RETRY_RESERVE)
        )
        if not valid:
            raise ValueError("smoke selection or budget differs from contract")
        return [videos], [SMOKE_PARITY_ATTEMPTS], SMOKE_RETRY_RESERVE
    valid = (
        selection.tier == "train_s"
        and selection.seed == 0
        and selection.max_videos == 48
        and selection.max_contexts_per_video == 1
        and not selection.requested_sample_ids
        and len(videos) == 48
        and retry_override in (None, SCOUT_RETRY_RESERVE_PER_SHARD)
    )
    durations: set[str] = {
        (
            "short"
            if video.contexts[0].duration_seconds < 60
            else "middle" if video.contexts[0].duration_seconds < 120 else "long"
        )
        for video in videos
    }
    resolutions: set[str] = {video.contexts[0].resolution_bucket for video in videos}
    if not valid or durations != {"short", "middle", "long"} or len(resolutions) < 2:
        raise ValueError("scout must be the diverse train_s seed-0 48x1 selection")
    return (
        [videos[index : index + 6] for index in range(0, 48, 6)],
        [0] * 8,
        SCOUT_RETRY_RESERVE_PER_SHARD,
    )


def build_run_plan(
    selection: RosterSelection,
    *,
    run_kind: RunKind,
    timing_rate: TimingRate | None = None,
    target_seconds: float = DEFAULT_TARGET_SECONDS,
    retry_reserve_per_shard: int | None = None,
) -> RunPlan:
    """Freeze smoke, scout, or timing-sized production shards.

    Args:
        selection (RosterSelection): Authenticated context selection.
        run_kind (RunKind): Sizing mode.
        timing_rate (TimingRate | None): Required production rate.
        target_seconds (float): Production target including startup.
        retry_reserve_per_shard (int | None): Optional production reserve.

    Returns:
        RunPlan: Immutable run plan.
    """
    videos: list[PhysicalVideoGroup] = _videos(selection, timing_rate)
    startup: float = 0.0 if timing_rate is None else timing_rate.model_startup_seconds
    if run_kind in ("smoke", "scout"):
        groups: list[list[PhysicalVideoGroup]]
        parity: list[int]
        retry: int
        groups, parity, retry = _pilot_groups(
            selection, videos, run_kind, retry_reserve_per_shard
        )
    elif run_kind == "production":
        if (
            timing_rate is None
            or timing_rate.file_sha256 is None
            or selection.max_videos is not None
            or selection.max_contexts_per_video is not None
            or selection.requested_sample_ids
        ):
            raise ValueError("production requires timing and no pilot limits")
        retry = (
            DEFAULT_RETRY_RESERVE_PER_SHARD
            if retry_reserve_per_shard is None
            else retry_reserve_per_shard
        )
        if type(retry) is not int or retry <= 0:
            raise ValueError("production retry reserve must be positive")
        groups = _pack(videos, timing_rate, target_seconds)
        parity = [0] * len(groups)
    else:
        raise ValueError(f"unsupported run kind: {run_kind}")
    shards: tuple[ShardPlan, ...] = tuple(
        _shard(
            index,
            selection.tier,
            tuple(group),
            retry,
            parity[index],
            startup,
        )
        for index, group in enumerate(groups)
    )
    plan: RunPlan = RunPlan(
        "primary",
        run_kind,
        selection.tier,
        CONTRACT.sha256(),
        str(selection.roster_bundle),
        selection.roster_manifest_sha256,
        selection.roster_sha256,
        selection.selection_sha256,
        selection.seed,
        selection.max_videos,
        selection.max_contexts_per_video,
        selection.requested_sample_ids,
        None if timing_rate is None else timing_rate.timing_sha256,
        None if timing_rate is None else timing_rate.file_sha256,
        startup,
        None if timing_rate is None else timing_rate.seconds_per_work_unit,
        target_seconds if run_kind == "production" else None,
        shards,
    )
    if plan.context_ids != tuple(row.sample_id for row in selection.contexts):
        raise RuntimeError("sharding changed selected context order")
    expected_attempts: int | None = {"smoke": 36, "scout": 800}.get(run_kind)
    if expected_attempts is not None and plan.max_attempts != expected_attempts:
        raise RuntimeError("pilot attempt ceiling differs")
    return plan


def _manifest(bundle: Path, expected: str | None) -> tuple[JsonObject, str]:
    """Load and authenticate the compact plan manifest.

    Args:
        bundle (Path): Plan bundle.
        expected (str | None): Optional expected plan digest.

    Returns:
        tuple[JsonObject, str]: Manifest and semantic digest.
    """
    payload: JsonObject = as_object(
        json.loads((bundle / PLAN_FILENAME).read_text()), "run plan"
    )
    recorded: object = payload.get("plan_sha256")
    base: JsonObject = {
        key: value for key, value in payload.items() if key != "plan_sha256"
    }
    if (
        payload.get("schema_version") != PLAN_SCHEMA_VERSION
        or recorded != sha256_json(base)
        or (expected is not None and recorded != expected)
    ):
        raise ValueError("run-plan schema or SHA-256 differs")
    return payload, cast(str, recorded)


def _load_shard(bundle: Path, summary: JsonObject) -> ShardPlan:
    """Authenticate and load one shard input.

    Args:
        bundle (Path): Plan bundle.
        summary (JsonObject): Authenticated shard summary.

    Returns:
        ShardPlan: Loaded shard.
    """
    relative: PurePosixPath = PurePosixPath(str(summary.get("input_relative_path", "")))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("shard input path is unsafe")
    path: Path = bundle.joinpath(*relative.parts)
    if path.stat().st_size != summary.get("input_size_bytes") or sha256_file(
        path
    ) != summary.get("input_sha256"):
        raise ValueError("shard input bytes differ from plan")
    payload: JsonObject = as_object(json.loads(path.read_text()), "shard input")
    raw: object = payload.get("videos")
    if payload.get("schema_version") != SHARD_INPUT_SCHEMA_VERSION or not isinstance(
        raw, list
    ):
        raise ValueError("unsupported shard input")
    videos: tuple[PlannedMedia, ...] = tuple(
        PlannedMedia.from_dict(item) for item in raw
    )
    shard: ShardPlan = construct(ShardPlan, summary, videos=videos)
    if sha256_json(payload) != sha256_json(shard.input_payload()) or summary.get(
        "ordered_context_ids_sha256"
    ) != ordered_strings_sha256(shard.context_ids):
        raise ValueError("shard input differs from summary")
    return shard


def _run(payload: JsonObject, shards: tuple[ShardPlan, ...]) -> RunPlan:
    """Construct and cross-check a loaded run plan.

    Args:
        payload (JsonObject): Authenticated manifest.
        shards (tuple[ShardPlan, ...]): Loaded shard inputs.

    Returns:
        RunPlan: Validated complete plan.
    """
    requested: object = payload.get("requested_sample_ids")
    if not isinstance(requested, list) or any(
        not isinstance(item, str) for item in requested
    ):
        raise ValueError("requested_sample_ids must be a string list")
    run: RunPlan = construct(
        RunPlan,
        payload,
        requested_sample_ids=tuple(requested),
        shards=shards,
    )
    if (
        payload.get("context_count") != run.context_count
        or payload.get("video_count") != run.video_count
        or payload.get("max_attempts") != run.max_attempts
        or payload.get("ordered_context_ids_sha256")
        != ordered_strings_sha256(run.context_ids)
    ):
        raise ValueError("loaded shard coverage differs from run manifest")
    return run


def publish_run_plan(path: Path, plan: RunPlan) -> RunPlan:
    """Atomically publish and validate a plan bundle.

    Args:
        path (Path): Destination directory.
        plan (RunPlan): In-memory plan.

    Returns:
        RunPlan: Validated published plan.
    """
    destination: Path = path.expanduser().resolve()
    if destination.exists():
        existing: RunPlan = load_run_plan(destination)
        if existing.sha256() != plan.sha256():
            raise ValueError("existing plan has another identity")
        return existing
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage: Path = destination.with_name(f".{destination.name}.incomplete.controller")
    stage.mkdir()
    try:
        (stage / SHARD_INPUT_DIRECTORY).mkdir()
        for shard in plan.shards:
            data: bytes = (canonical_json(shard.input_payload()) + "\n").encode()
            if (
                len(data) != shard.input_size_bytes
                or hashlib.sha256(data).hexdigest() != shard.input_sha256
            ):
                raise RuntimeError("shard input changed before publication")
            output: Path = stage / shard.input_relative_path
            with output.open("xb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        with (stage / PLAN_FILENAME).open("xb") as handle:
            handle.write((canonical_json(plan.manifest()) + "\n").encode())
            handle.flush()
            os.fsync(handle.fileno())
        validated: RunPlan = load_run_plan(stage, plan.sha256())
        os.replace(stage, destination)
        return validated
    except BaseException:
        if stage.exists() and not stage.is_symlink():
            shutil.rmtree(stage)
        raise


def load_run_plan(path: Path, expected_plan_sha256: str | None = None) -> RunPlan:
    """Load all shards from an authenticated plan bundle.

    Args:
        path (Path): Plan directory.
        expected_plan_sha256 (str | None): Optional pinned plan digest.

    Returns:
        RunPlan: Complete plan.
    """
    bundle: Path = path.expanduser().resolve()
    payload: JsonObject
    recorded: str
    payload, recorded = _manifest(bundle, expected_plan_sha256)
    raw: object = payload.get("shards")
    if not isinstance(raw, list):
        raise ValueError("plan shards must be a list")
    shards: tuple[ShardPlan, ...] = tuple(
        _load_shard(bundle, as_object(item, "shard summary")) for item in raw
    )
    run: RunPlan = _run(payload, shards)
    if run.sha256() != recorded:
        raise ValueError("loaded run differs from plan digest")
    return run


def load_shard_plan(
    path: Path,
    shard_index: int,
    expected_plan_sha256: str | None = None,
) -> ShardPlan:
    """Load one authenticated shard without reading unrelated inputs.

    Args:
        path (Path): Plan directory.
        shard_index (int): Zero-based shard index.
        expected_plan_sha256 (str | None): Optional pinned plan digest.

    Returns:
        ShardPlan: Selected worker shard.
    """
    if type(shard_index) is not int or shard_index < 0:
        raise IndexError("shard_index must be nonnegative")
    bundle: Path = path.expanduser().resolve()
    payload: JsonObject
    unused: str
    payload, unused = _manifest(bundle, expected_plan_sha256)
    raw: object = payload.get("shards")
    if not isinstance(raw, list) or shard_index >= len(raw):
        raise IndexError("shard_index is outside the plan")
    summary: JsonObject = as_object(raw[shard_index], "shard summary")
    if summary.get("shard_index") != shard_index:
        raise ValueError("shard indices are not contiguous")
    return _load_shard(bundle, summary)


__all__: list[str] = [
    "DEFAULT_RETRY_RESERVE_PER_SHARD",
    "DEFAULT_TARGET_SECONDS",
    "PLAN_FILENAME",
    "PhysicalVideoGroup",
    "PlannedMedia",
    "PlannedVideo",
    "RunPlan",
    "SCOUT_RETRY_RESERVE_PER_SHARD",
    "SHARD_INPUT_DIRECTORY",
    "SMOKE_PARITY_ATTEMPTS",
    "SMOKE_RETRY_RESERVE",
    "ShardPlan",
    "TimingObservation",
    "TimingRate",
    "build_run_plan",
    "build_timing_rate",
    "load_run_plan",
    "load_shard_plan",
    "load_timing_rate",
    "publish_run_plan",
]
