# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticated M4.2 result, timing, and media loading for hard-dev-v2."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import cast, NamedTuple

import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BENCHMARKS = ("videomme", "longvideobench", "mvbench", "hlvid")
TASK_NAMES = {
    "videomme": "videomme",
    "longvideobench": "longvideobench_val_v",
    "mvbench": "mvbench",
    "hlvid": "hlvid",
}
EXPECTED_COUNTS = {
    "videomme": 2_700,
    "longvideobench": 1_337,
    "mvbench": 3_800,
    "hlvid": 268,
}
EXPECTED_INITIAL_BUDGETS = {
    "videomme": 256,
    "longvideobench": 256,
    "mvbench": 256,
    "hlvid": 268,
}
STRUCTURAL_MVBENCH_TASK = "mvbench_fine_grained_pose"
NUM_SLICES = 16
MVBENCH_MEDIA_SUBDIRS = {
    "action_sequence": "star/Charades_v1_480",
    "action_prediction": "star/Charades_v1_480",
    "action_antonym": "ssv2_video",
    "fine_grained_action": "Moments_in_Time_Raw/videos",
    "unexpected_action": "FunQA_test/test",
    "object_existence": "clevrer/video_validation",
    "object_interaction": "star/Charades_v1_480",
    "object_shuffle": "perception/videos",
    "moving_direction": "clevrer/video_validation",
    "action_localization": "sta/sta_video",
    "scene_transition": "scene_qa/video",
    "action_count": "perception/videos",
    "moving_count": "clevrer/video_validation",
    "moving_attribute": "clevrer/video_validation",
    "state_change": "perception/videos",
    "character_order": "perception/videos",
    "egocentric_navigation": "vlnqa",
    "episodic_reasoning": "tvqa/frames_fps3_hq",
    "counterfactual_inference": "clevrer/video_validation",
}
MVBENCH_ANSWERABLE_TASKS = tuple(
    sorted(f"mvbench_{leaf}" for leaf in MVBENCH_MEDIA_SUBDIRS)
)
RESULT_NAME = re.compile(r"^(?P<task>[a-z0-9_]+)_slice_(?P<slice>[0-9]+)_of_16\.json$")
LOGGER = logging.getLogger("m5.3.hard_dev.source_panel")


class Identity(NamedTuple):
    """Stable benchmark, leaf-task, and task-local document identity."""

    benchmark: str
    subtask: str
    doc_id: int


class SourceRecord(NamedTuple):
    """Digest record for one consumed source artifact."""

    kind: str
    path: str
    sha256: str
    size_bytes: int


class MediaRef(NamedTuple):
    """Portable and physical identity for an unprobed media object."""

    key: str
    relative_path: str
    path: Path
    duration_hint_s: float | None


class MediaInfo(NamedTuple):
    """Header-only metadata for one media object."""

    key: str
    relative_path: str
    kind: str
    width: int
    height: int
    duration_s: float
    size_bytes: int


@dataclass
class Candidate:
    """One authenticated question and its frozen pruning outcomes."""

    identity: Identity
    doc_hash: str
    prompt_hash: str
    target_hash: str
    doc: dict[str, object]
    outcomes: dict[str, dict[float, int]] = field(default_factory=dict)
    media: MediaInfo | None = None
    native_category: str = ""
    native_duration: str | int | float | None = None


class BuildConfig(NamedTuple):
    """Validated v2 build and frozen source-panel configuration."""

    raw: dict[str, object]
    source: dict[str, object]
    compact_manifest: dict[str, object]
    initial_budgets: dict[str, int]
    families: dict[str, str]
    keep_ratios: tuple[float, ...]
    duration_thresholds: tuple[float, float]
    resolution_thresholds: tuple[int, int, int]
    probe_workers: int


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"source must be a regular non-symlink file: {path}")
    return _sha256_bytes(path.read_bytes())


def _canonical_bytes(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode()


def _object(value: object, *, context: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise RuntimeError(f"{context} must be a string-keyed object")
    return cast(dict[str, object], value)


def _sequence(value: object, *, context: str) -> list[object]:
    if not isinstance(value, list):
        raise RuntimeError(f"{context} must be a list")
    return cast(list[object], value)


def _string(value: object, *, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"{context} must be a nonempty string")
    return value


def _integer(value: object, *, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"{context} must be an integer")
    return value


def _number(value: object, *, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"{context} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError(f"{context} must be finite")
    return result


def _load_yaml(path: Path) -> dict[str, object]:
    return _object(yaml.safe_load(path.read_text()), context=str(path))


def _load_json(path: Path) -> dict[str, object]:
    return _object(json.loads(path.read_bytes()), context=str(path))


def load_config(path: Path) -> BuildConfig:
    """Load v2 settings and authenticate its frozen M4.2 source contract."""
    raw = _load_yaml(path)
    if (
        raw.get("schema_version") != "m5.3-hard-dev-build-v2"
        or raw.get("manifest_name") != "hard-dev-v2"
        or raw.get("development_only") is not True
    ):
        raise RuntimeError("unsupported hard-dev-v2 build configuration")
    if raw.get("final_evaluation_population") != 8_105:
        raise RuntimeError("final evaluation population must remain 8,105")

    panel = _object(raw.get("source_panel"), context="source_panel")
    source_path = REPO / _string(
        panel.get("config_path"), context="source_panel.config_path"
    )
    compact_path = REPO / _string(
        panel.get("compact_manifest_path"),
        context="source_panel.compact_manifest_path",
    )
    if _sha256_file(source_path) != _string(
        panel.get("config_sha256"), context="source_panel.config_sha256"
    ):
        raise RuntimeError("frozen M4.2 report configuration digest changed")
    if _sha256_file(compact_path) != _string(
        panel.get("compact_manifest_sha256"),
        context="source_panel.compact_manifest_sha256",
    ):
        raise RuntimeError("frozen M4.2 compact manifest digest changed")
    source = _load_yaml(source_path)
    compact_manifest = _load_json(compact_path)
    compact_counts = _object(compact_manifest.get("counts"), context="M4.2 counts")
    if (
        compact_manifest.get("semantic_complete") is not True
        or compact_counts.get("unexpected_blanks") != 0
        or compact_counts.get("decode_error_rows") != 0
    ):
        raise RuntimeError("M4.2 compact panel is not complete and failure-free")

    budget_raw = _object(raw.get("initial_budgets"), context="initial_budgets")
    initial_budgets = {
        benchmark: _integer(
            budget_raw.get(benchmark), context=f"initial_budgets.{benchmark}"
        )
        for benchmark in BENCHMARKS
    }
    if initial_budgets != EXPECTED_INITIAL_BUDGETS:
        raise RuntimeError(f"hard-dev-v2 initial budgets changed: {initial_budgets}")

    family_raw = _object(panel.get("reference_families"), context="reference_families")
    families = {
        name: _string(method, context=f"reference_families.{name}")
        for name, method in family_raw.items()
    }
    if families != {
        "patch32": "patch32",
        "naflex_128": "naflex_128",
        "native": "naflex",
    }:
        raise RuntimeError("reference-family contract changed")
    keep_ratios = tuple(
        _number(value, context="keep ratio")
        for value in _sequence(panel.get("keep_ratios"), context="keep_ratios")
    )
    if keep_ratios != (0.1, 0.2, 0.3, 0.4, 0.5):
        raise RuntimeError("frozen keep-ratio grid changed")

    selection = _object(raw.get("selection"), context="selection")
    duration_values = tuple(
        _number(value, context="duration threshold")
        for value in _sequence(
            selection.get("duration_thresholds_s"), context="duration thresholds"
        )
    )
    resolution_values = tuple(
        _integer(value, context="resolution threshold")
        for value in _sequence(
            selection.get("resolution_threshold_pixels"),
            context="resolution thresholds",
        )
    )
    if len(duration_values) != 2 or len(resolution_values) != 3:
        raise RuntimeError("stratum threshold dimensions changed")
    if (
        any(value <= 0 for value in duration_values + resolution_values)
        or tuple(sorted(duration_values)) != duration_values
        or tuple(sorted(resolution_values)) != resolution_values
    ):
        raise RuntimeError("stratum thresholds must be positive and increasing")
    duration_thresholds = cast(tuple[float, float], duration_values)
    resolution_thresholds = cast(tuple[int, int, int], resolution_values)
    probe_workers = _integer(
        selection.get("media_probe_workers"), context="media_probe_workers"
    )
    if probe_workers <= 0:
        raise RuntimeError("media_probe_workers must be positive")
    no_video = _object(raw.get("no_video_exclusion"), context="no_video_exclusion")
    if (
        no_video.get("applied") is not False
        or no_video.get("status") != "skipped_no_frozen_evidence"
    ):
        raise RuntimeError("the no-video scope decision must remain explicit")
    return BuildConfig(
        raw=raw,
        source=source,
        compact_manifest=compact_manifest,
        initial_budgets=initial_budgets,
        families=families,
        keep_ratios=keep_ratios,
        duration_thresholds=duration_thresholds,
        resolution_thresholds=resolution_thresholds,
        probe_workers=probe_workers,
    )


def _keep_tag(keep_ratio: float) -> str:
    return f"k0p{int(round(10 * keep_ratio))}"


def _cell_root(
    config: BuildConfig,
    bench_root: Path,
    method: str,
    benchmark: str,
    keep_ratio: float,
) -> Path:
    """Resolve one exact frozen M4.2 result-cell directory."""
    study = _object(config.source.get("study"), context="M4.2 study")
    tasks = _object(config.source.get("tasks"), context="M4.2 tasks")
    source_task = TASK_NAMES[benchmark]
    task_config = _object(tasks.get(source_task), context=f"tasks.{source_task}")
    panel = _object(config.raw.get("source_panel"), context="source_panel")
    workload = _string(task_config.get("workload_tag"), context="workload_tag")
    model_tag = _string(panel.get("model_tag"), context="model_tag")
    geometry = _string(
        study.get("m41_geometry_contract"), context="m41_geometry_contract"
    )
    batch_size = _integer(
        study.get("m41_score_batch_size"), context="m41_score_batch_size"
    )
    survey_sha = _string(
        study.get("m41_batch_survey_sha256"), context="m41_batch_survey_sha256"
    )
    namespace = _string(study.get("result_namespace"), context="result_namespace")
    slug = (
        f"{method}_{workload}_{model_tag}_{geometry}_eager_b{batch_size}_"
        f"m33hsv{survey_sha[:12]}_{_keep_tag(keep_ratio)}_{namespace}"
    )
    return bench_root / slug / source_task


def _discover_mvbench_subtasks(reference_root: Path) -> tuple[str, ...]:
    task_names = {
        match.group("task")
        for path in reference_root.rglob("mvbench*_slice_*_of_16.json")
        if (match := RESULT_NAME.fullmatch(path.name)) is not None
    }
    expected = set(MVBENCH_ANSWERABLE_TASKS) | {STRUCTURAL_MVBENCH_TASK}
    if task_names != expected:
        raise RuntimeError(
            "MVBench task roster differs from the frozen 20-task contract: "
            f"found {sorted(task_names)}"
        )
    return MVBENCH_ANSWERABLE_TASKS


def _result_paths(
    root: Path,
    subtasks: Sequence[str],
    ignored_subtasks: Sequence[str] = (),
) -> tuple[Path, ...]:
    """Return exactly one result file for every expected task/slice pair."""
    found: dict[tuple[str, int], list[Path]] = defaultdict(list)
    expected_tasks = set(subtasks)
    ignored_tasks = set(ignored_subtasks)
    unexpected_files: list[str] = []
    for path in root.rglob("*_slice_*_of_16.json"):
        match = RESULT_NAME.fullmatch(path.name)
        if match is None:
            continue
        task = match.group("task")
        if task in ignored_tasks:
            continue
        if task not in expected_tasks:
            unexpected_files.append(path.name)
            continue
        found[(task, int(match.group("slice")))].append(path)
    expected = tuple(
        (task, slice_id) for task in subtasks for slice_id in range(NUM_SLICES)
    )
    problems = [key for key in expected if len(found.get(key, [])) != 1]
    extras = sorted(set(found) - set(expected))
    if problems or extras or unexpected_files:
        raise RuntimeError(
            f"result task/slice coverage mismatch under {root}: "
            f"missing_or_duplicate={problems[:8]}, extras={extras[:8]}, "
            f"unexpected_files={sorted(unexpected_files)[:8]}"
        )
    return tuple(found[key][0] for key in expected)


def _source_record(path: Path, root: Path, kind: str, payload: bytes) -> SourceRecord:
    return SourceRecord(
        kind,
        path.relative_to(root).as_posix(),
        _sha256_bytes(payload),
        len(payload),
    )


def _score(benchmark: str, log: Mapping[str, object], *, context: str) -> int:
    """Read one benchmark's task-native binary correctness field."""
    if benchmark == "videomme":
        metric = _object(
            log.get("videomme_percetion_score"), context=f"{context}.videomme"
        )
        answer = _string(metric.get("answer"), context=f"{context}.answer")
        prediction_raw = metric.get("pred_answer")
    elif benchmark == "longvideobench":
        metric = _object(log.get("lvb_acc"), context=f"{context}.lvb_acc")
        answer = _string(metric.get("answer"), context=f"{context}.answer")
        prediction_raw = metric.get("parsed_pred")
    elif benchmark == "hlvid":
        metric = _object(log.get("hlvid_accuracy"), context=f"{context}.hlvid")
        return _integer(metric.get("correct"), context=f"{context}.correct")
    elif benchmark == "mvbench":
        metric = _object(log.get("mvbench_accuracy"), context=f"{context}.mvbench")
        return _integer(metric.get("score"), context=f"{context}.score")
    else:
        raise RuntimeError(f"unsupported benchmark {benchmark!r}")
    prediction = prediction_raw if isinstance(prediction_raw, str) else ""
    return int(prediction.strip().upper() == answer.strip().upper())


def _read_result_file(
    path: Path,
    bench_root: Path,
    benchmark: str,
    expected_subtask: str,
) -> tuple[SourceRecord, tuple[dict[str, object], ...]]:
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"result source must be a regular non-symlink file: {path}")
    payload_bytes = path.read_bytes()
    payload = _object(json.loads(payload_bytes), context=str(path))
    match = RESULT_NAME.fullmatch(path.name)
    if match is None:
        raise RuntimeError(f"malformed result filename: {path}")
    slice_id = int(match.group("slice"))
    if payload.get("task") != expected_subtask or payload.get("slice_id") != slice_id:
        raise RuntimeError(f"result identity mismatch: {path}")
    if payload.get("num_slices") != NUM_SLICES:
        raise RuntimeError(f"result slice-count mismatch: {path}")
    logs = tuple(
        _object(value, context=f"{path}.log")
        for value in _sequence(payload.get("logs"), context=f"{path}.logs")
    )
    expected_total = 200 if benchmark == "mvbench" else EXPECTED_COUNTS[benchmark]
    expected_ids = tuple(range(slice_id, expected_total, NUM_SLICES))
    observed_ids = tuple(
        _integer(log.get("doc_id"), context=f"{path}.doc_id") for log in logs
    )
    if observed_ids != expected_ids:
        raise RuntimeError(f"result document coverage mismatch: {path}")
    return _source_record(path, bench_root, "result", payload_bytes), logs


def load_candidates(
    config: BuildConfig,
    bench_root: Path,
) -> tuple[dict[Identity, Candidate], tuple[SourceRecord, ...], tuple[str, ...]]:
    """Load all three reference families over the five frozen budgets."""
    reference_root = _cell_root(
        config,
        bench_root,
        config.families["patch32"],
        "mvbench",
        config.keep_ratios[0],
    )
    mvbench_subtasks = _discover_mvbench_subtasks(reference_root)
    candidates: dict[Identity, Candidate] = {}
    source_records: list[SourceRecord] = []
    for benchmark in BENCHMARKS:
        subtasks = (
            mvbench_subtasks if benchmark == "mvbench" else (TASK_NAMES[benchmark],)
        )
        ignored = (STRUCTURAL_MVBENCH_TASK,) if benchmark == "mvbench" else ()
        for family, method in config.families.items():
            for keep_ratio in config.keep_ratios:
                root = _cell_root(config, bench_root, method, benchmark, keep_ratio)
                LOGGER.info("Reading %s / %s / k=%.1f", benchmark, family, keep_ratio)
                cell_seen: set[Identity] = set()
                for path in _result_paths(root, subtasks, ignored):
                    match = RESULT_NAME.fullmatch(path.name)
                    if match is None:
                        raise RuntimeError(f"malformed result filename: {path}")
                    subtask = match.group("task")
                    record, logs = _read_result_file(
                        path, bench_root, benchmark, subtask
                    )
                    source_records.append(record)
                    for log in logs:
                        doc_id = _integer(log.get("doc_id"), context=f"{path}.doc_id")
                        identity = Identity(benchmark, subtask, doc_id)
                        if identity in cell_seen:
                            raise RuntimeError(
                                f"duplicate result identity in cell: {identity}"
                            )
                        cell_seen.add(identity)
                        hashes = (
                            _string(
                                log.get("doc_hash"), context=f"{identity}.doc_hash"
                            ),
                            _string(
                                log.get("prompt_hash"),
                                context=f"{identity}.prompt_hash",
                            ),
                            _string(
                                log.get("target_hash"),
                                context=f"{identity}.target_hash",
                            ),
                        )
                        responses = _sequence(
                            log.get("filtered_resps"),
                            context=f"{identity}.filtered_resps",
                        )
                        if (
                            len(responses) != 1
                            or not isinstance(responses[0], str)
                            or not responses[0].strip()
                        ):
                            raise RuntimeError(f"unexpected blank response: {identity}")
                        doc = _object(log.get("doc"), context=f"{identity}.doc")
                        candidate = candidates.get(identity)
                        if candidate is None:
                            candidate = Candidate(identity, *hashes, doc)
                            candidates[identity] = candidate
                        elif (
                            candidate.doc_hash,
                            candidate.prompt_hash,
                            candidate.target_hash,
                        ) != hashes or candidate.doc != doc:
                            raise RuntimeError(
                                f"document drift across M4.2 cells: {identity}"
                            )
                        curve = candidate.outcomes.setdefault(family, {})
                        if keep_ratio in curve:
                            raise RuntimeError(f"duplicate family outcome: {identity}")
                        correctness = _score(benchmark, log, context=str(identity))
                        if correctness not in {0, 1}:
                            raise RuntimeError(f"non-binary correctness: {identity}")
                        curve[keep_ratio] = correctness
                if len(cell_seen) != EXPECTED_COUNTS[benchmark]:
                    raise RuntimeError(
                        f"{benchmark}/{family}/k={keep_ratio} has {len(cell_seen)} "
                        f"rows; expected {EXPECTED_COUNTS[benchmark]}"
                    )
    if len(candidates) != sum(EXPECTED_COUNTS.values()):
        raise RuntimeError(f"unexpected candidate population: {len(candidates)}")
    for identity, candidate in candidates.items():
        if set(candidate.outcomes) != set(config.families):
            raise RuntimeError(f"family coverage mismatch: {identity}")
        if any(
            tuple(sorted(curve)) != config.keep_ratios
            for curve in candidate.outcomes.values()
        ):
            raise RuntimeError(f"budget coverage mismatch: {identity}")
    return candidates, tuple(source_records), mvbench_subtasks


def _safe_relative_path(raw: str, *, context: str) -> Path:
    path = Path(raw)
    if path.is_absolute() or ".." in path.parts:
        raise RuntimeError(f"unsafe media path for {context}: {raw}")
    return path


def _media_ref(candidate: Candidate, dataset_root: Path) -> MediaRef:
    benchmark = candidate.identity.benchmark
    doc = candidate.doc
    duration_hint: float | None = None
    if benchmark == "videomme":
        video_id = _string(doc.get("videoID"), context="VideoMME videoID")
        base = Path("videomme/data") / f"{video_id}.mp4"
        alternatives = (base, base.with_suffix(".MP4"), base.with_suffix(".mkv"))
        existing = [path for path in alternatives if (dataset_root / path).exists()]
        if len(existing) != 1:
            raise RuntimeError(f"VideoMME media resolution is ambiguous: {video_id}")
        relative = existing[0]
    elif benchmark == "longvideobench":
        video_path = _string(doc.get("video_path"), context="LVB video_path")
        relative = Path("longvideobench/videos") / _safe_relative_path(
            video_path, context="LVB"
        )
        duration_hint = _number(doc.get("duration"), context="LVB duration")
    elif benchmark == "hlvid":
        video_path = _string(doc.get("video_path"), context="HLVid video_path")
        relative = Path("hlvid/videos") / _safe_relative_path(
            video_path, context="HLVid"
        )
    elif benchmark == "mvbench":
        leaf = candidate.identity.subtask.removeprefix("mvbench_")
        if leaf not in MVBENCH_MEDIA_SUBDIRS:
            raise RuntimeError(f"unknown MVBench media route: {leaf}")
        video_path = _string(doc.get("video"), context="MVBench video")
        suffix = Path(MVBENCH_MEDIA_SUBDIRS[leaf]) / _safe_relative_path(
            video_path, context="MVBench"
        )
        relative = Path("mvbench/video") / suffix
        fallback_leaves = {
            "action_sequence",
            "action_prediction",
            "object_interaction",
            "object_existence",
            "moving_direction",
            "moving_count",
            "moving_attribute",
            "counterfactual_inference",
        }
        if not (dataset_root / relative).exists() and leaf in fallback_leaves:
            relative = Path("mvbench/video/data0613") / suffix
    else:
        raise RuntimeError(f"unsupported benchmark {benchmark!r}")
    return MediaRef(
        f"{benchmark}:{relative.as_posix()}",
        relative.as_posix(),
        dataset_root / relative,
        duration_hint,
    )


def _parse_rate(raw: object) -> float | None:
    if not isinstance(raw, str) or not raw or raw == "0/0":
        return None
    try:
        value = float(Fraction(raw))
    except (ValueError, ZeroDivisionError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _probe_frame_directory(ref: MediaRef) -> MediaInfo:
    frames = sorted(
        path
        for path in ref.path.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not frames:
        raise RuntimeError(f"frame directory contains no images: {ref.path}")
    with Image.open(frames[0]) as image:
        width, height = int(image.width), int(image.height)
    return MediaInfo(
        ref.key,
        ref.relative_path,
        "frame_directory",
        width,
        height,
        round(len(frames) / 3.0, 6),
        sum(path.stat().st_size for path in frames),
    )


def _probe_video(ref: MediaRef, ffprobe: str) -> MediaInfo:
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames,duration:format=duration",
        "-of",
        "json",
        str(ref.path),
    ]
    completed = subprocess.run(
        command, check=False, capture_output=True, text=True, timeout=30
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {ref.path}: {completed.stderr.strip()}")
    payload = _object(json.loads(completed.stdout), context=f"ffprobe {ref.path}")
    streams = _sequence(payload.get("streams"), context="ffprobe streams")
    if len(streams) != 1:
        raise RuntimeError(
            f"ffprobe found {len(streams)} primary video streams: {ref.path}"
        )
    stream = _object(streams[0], context="ffprobe stream")
    width = _integer(stream.get("width"), context=f"{ref.path}.width")
    height = _integer(stream.get("height"), context=f"{ref.path}.height")
    format_info = _object(payload.get("format", {}), context="ffprobe format")
    duration_s: float | None = None
    for raw_duration in (format_info.get("duration"), stream.get("duration")):
        try:
            parsed = float(cast(str | int | float, raw_duration))
        except (TypeError, ValueError):
            continue
        if math.isfinite(parsed) and parsed > 0:
            duration_s = parsed
            break
    if duration_s is None:
        frame_rate = _parse_rate(stream.get("avg_frame_rate"))
        frame_count = stream.get("nb_frames")
        if (
            frame_rate is not None
            and isinstance(frame_count, str)
            and frame_count.isdigit()
        ):
            duration_s = int(frame_count) / frame_rate
        elif ref.duration_hint_s is not None and ref.duration_hint_s > 0:
            duration_s = ref.duration_hint_s
    if width <= 0 or height <= 0 or duration_s is None or duration_s <= 0:
        raise RuntimeError(f"invalid video metadata for {ref.path}")
    return MediaInfo(
        ref.key,
        ref.relative_path,
        "video",
        width,
        height,
        round(duration_s, 6),
        ref.path.stat().st_size,
    )


def _probe_media(ref: MediaRef, ffprobe: str) -> MediaInfo:
    if not ref.path.exists() or ref.path.is_symlink():
        raise RuntimeError(f"unexpected missing or linked media: {ref.path}")
    if ref.path.is_dir():
        return _probe_frame_directory(ref)
    if not ref.path.is_file() or ref.path.stat().st_size <= 0:
        raise RuntimeError(f"media is not a nonempty regular file: {ref.path}")
    return _probe_video(ref, ffprobe)


def attach_media(
    candidates: Mapping[Identity, Candidate],
    dataset_root: Path,
    workers: int,
) -> tuple[MediaInfo, ...]:
    """Resolve and concurrently probe every distinct candidate media object."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe is required for CPU-only resolution metadata")
    refs: dict[str, MediaRef] = {}
    candidate_refs: dict[Identity, str] = {}
    for identity, candidate in candidates.items():
        ref = _media_ref(candidate, dataset_root)
        previous = refs.get(ref.key)
        if previous is not None and previous.relative_path != ref.relative_path:
            raise RuntimeError(f"media identity collision: {ref.key}")
        refs[ref.key] = ref
        candidate_refs[identity] = ref.key
    LOGGER.info("Probing %d unique media headers with %d workers", len(refs), workers)
    ordered_refs = tuple(refs[key] for key in sorted(refs))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        probed = tuple(
            executor.map(lambda ref: _probe_media(ref, ffprobe), ordered_refs)
        )
    by_key = {info.key: info for info in probed}
    if len(by_key) != len(refs):
        raise RuntimeError("media probe returned duplicate identities")
    for identity, candidate in candidates.items():
        candidate.media = by_key[candidate_refs[identity]]
    return tuple(by_key[key] for key in sorted(by_key))


def _category(candidate: Candidate) -> str:
    benchmark = candidate.identity.benchmark
    if benchmark == "videomme":
        field = "task_type"
    elif benchmark == "longvideobench":
        field = "question_category"
    elif benchmark == "hlvid":
        field = "category"
    else:
        return candidate.identity.subtask.removeprefix("mvbench_")
    return _string(candidate.doc.get(field), context=f"{benchmark}.{field}")


def _native_duration(candidate: Candidate) -> str | int | float | None:
    benchmark = candidate.identity.benchmark
    if benchmark == "videomme":
        raw = candidate.doc.get("duration")
    elif benchmark == "longvideobench":
        raw = candidate.doc.get("duration_group")
    else:
        return None
    return (
        raw
        if isinstance(raw, (str, int, float)) and not isinstance(raw, bool)
        else None
    )


def annotate_candidates(candidates: Mapping[Identity, Candidate]) -> None:
    """Attach only the native fields required by v2 stratification."""
    for candidate in candidates.values():
        if candidate.media is None:
            raise RuntimeError(f"candidate lacks media metadata: {candidate.identity}")
        candidate.native_category = _category(candidate)
        candidate.native_duration = _native_duration(candidate)


def _duration_stratum(duration_s: float, thresholds: tuple[float, float]) -> str:
    if duration_s <= thresholds[0]:
        return "short"
    if duration_s <= thresholds[1]:
        return "medium"
    return "long"


def _resolution_stratum(
    width: int, height: int, thresholds: tuple[int, int, int]
) -> str:
    pixels = width * height
    if pixels <= thresholds[0]:
        return "sd"
    if pixels <= thresholds[1]:
        return "hd"
    if pixels <= thresholds[2]:
        return "fhd"
    return "uhd"


def _stratum(config: BuildConfig, candidate: Candidate) -> tuple[str, str, str]:
    media = candidate.media
    if media is None:
        raise RuntimeError(f"candidate lacks media metadata: {candidate.identity}")
    return (
        candidate.native_category,
        _duration_stratum(media.duration_s, config.duration_thresholds),
        _resolution_stratum(media.width, media.height, config.resolution_thresholds),
    )


def _timing_paths(root: Path) -> tuple[Path, ...]:
    paths = tuple(sorted((root / "timings").glob("slice_*_of_16.jsonl")))
    expected = {f"slice_{index}_of_16.jsonl" for index in range(NUM_SLICES)}
    if {path.name for path in paths} != expected:
        raise RuntimeError(f"timing slice coverage mismatch under {root}")
    return paths


def _aggregate_sources(records: Sequence[SourceRecord]) -> dict[str, object]:
    ordered = tuple(sorted(records, key=lambda record: (record.kind, record.path)))
    if len({(record.kind, record.path) for record in ordered}) != len(ordered):
        raise RuntimeError("source artifact ledger repeats a path")
    items = [
        {
            "kind": record.kind,
            "path": record.path,
            "sha256": record.sha256,
            "size_bytes": record.size_bytes,
        }
        for record in ordered
    ]
    return {
        "count": len(items),
        "size_bytes": sum(record.size_bytes for record in ordered),
        "aggregate_sha256": _sha256_bytes(_canonical_bytes(items)),
        "files": items,
    }


def _media_authentication(inventory: Sequence[MediaInfo]) -> dict[str, object]:
    rows = [
        {
            "key": info.key,
            "path": info.relative_path,
            "kind": info.kind,
            "width": info.width,
            "height": info.height,
            "duration_s": info.duration_s,
            "size_bytes": info.size_bytes,
        }
        for info in inventory
    ]
    return {
        "unique_media": len(rows),
        "unexpected_missing": 0,
        "metadata_sha256": _sha256_bytes(_canonical_bytes(rows)),
    }


def _base_row(config: BuildConfig, candidate: Candidate) -> dict[str, object]:
    """Serialize source identity and media fields without v1 score baggage."""
    media = candidate.media
    if media is None:
        raise RuntimeError(f"candidate lacks media: {candidate.identity}")
    return {
        "benchmark": candidate.identity.benchmark,
        "subtask": candidate.identity.subtask,
        "doc_id": candidate.identity.doc_id,
        "doc_hash": candidate.doc_hash,
        "prompt_hash": candidate.prompt_hash,
        "target_hash": candidate.target_hash,
        "video_key": media.key,
        "media_path": media.relative_path,
        "media_kind": media.kind,
        "native_category": candidate.native_category,
        "native_duration": candidate.native_duration,
        "duration_s": media.duration_s,
        "duration_stratum": _duration_stratum(
            media.duration_s, config.duration_thresholds
        ),
        "width": media.width,
        "height": media.height,
        "resolution_stratum": _resolution_stratum(
            media.width, media.height, config.resolution_thresholds
        ),
    }


def _write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)
