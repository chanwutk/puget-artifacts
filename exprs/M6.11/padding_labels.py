#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Verify padded Muse frame labels using the existing coarse-plus-fine Qwen path.

No spatial scorer or training checkpoint is used. Each video geometry is decoded
and preprocessed once; Qwen tests nested whole-cube fine masks with full coarse.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import Any, cast, NamedTuple

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "exprs/M6.5"))
import m65  # noqa: E402,F401 -- reuse the existing experiment dependencies.
import torch  # noqa: E402
from m242.verifier import CoarseContext  # noqa: E402
from m633.clock import (  # noqa: E402
    FrameClock,
    frames_to_cubes,
    outward_frame_mask,
    TemporalRange,
)
from m6331 import PlanRow  # noqa: E402
from m6331.scoring import fit_frames  # noqa: E402
from m6332.artifact import _answer_evidence, QWEN_PROTOCOL  # noqa: E402
from m634.json_utils import canonical_json  # noqa: E402
from m634.publication import publish_create_only_json  # noqa: E402
from m65.artifact import binding, read_bound_json  # noqa: E402
from m65.worker import legacy_runtime_module  # noqa: E402
from m721.inference.context import stage_media  # noqa: E402
from m721.inference.prompt import (  # noqa: E402
    prepare_prompt,
    PreparedPrompt,
    PreparedVideo,
)
from m721.inference.state import QwenObservation  # noqa: E402
from m721.plan.types import MediaLocator  # noqa: E402
from PIL import Image  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report  # noqa: E402
from stove.slurm import atomic_write_text, verify_source_snapshot  # noqa: E402
from stove.video_utils.decode_decord import (  # noqa: E402
    decode_frame_indices as indexed_decode,
)
from stove.video_utils.frame_indices import (  # noqa: E402
    decode_frame_indices,
    DecodedFrameIndexVideo,
)

# Padding is in physical seconds, not sampled frame indices.
PADDING_SECONDS: tuple[int, ...] = (2, 8, 32, 128, 512, 2048, 8192)
# Bind only the Qwen verifier, never a spatial teacher or starting checkpoint.
VERIFIER_PROTOCOL: dict[str, object] = {
    **QWEN_PROTOCOL,
    "temporal_mask_applied": True,
    "fine_policy": "all_patches_in_or_paired_selected_frames",
    "printed_timestamps": "exact_sampled_pair_mean",
    "padding_seconds": list(PADDING_SECONDS),
}
# Describe decode/attempt progress between completed per-example results.
LOG: logging.Logger = logging.getLogger("m611.padding")


@dataclass(frozen=True)
class PaddingCandidate:
    """One requested frame label and its actual two-frame Qwen mask.

    Attributes:
        padding_seconds (int): Symmetric interval dilation in seconds.
        ranges (tuple[TemporalRange, ...]): Clamped, unioned padded ranges.
        frame_mask (tuple[bool, ...]): Requested per-frame training labels (F,).
        cube_mask (tuple[bool, ...]): OR-paired tested Qwen fine mask (F/2,).
    """

    padding_seconds: int
    ranges: tuple[TemporalRange, ...]
    frame_mask: tuple[bool, ...]
    cube_mask: tuple[bool, ...]


@dataclass(frozen=True)
class PaddingExample:
    """One authenticated inventory row with checkpoint-independent label inputs.

    Attributes:
        entry (dict[str, object]): Original roster/cache inventory entry.
        row (PlanRow): Exact question, source and half-resolution geometry.
        clock (FrameClock): Original timestamps or original-source-index 1s fallback.
        ranges (tuple[TemporalRange, ...]): Original Muse intervals, empty for replay.
        candidates (tuple[PaddingCandidate, ...]): Increasing padding candidates.
        is_temporal (bool): False only for no/other-temporal replay.
        binding_sha256 (str): Verifier, question, source, clock and Muse identity.
    """

    entry: dict[str, object]
    row: PlanRow
    clock: FrameClock
    ranges: tuple[TemporalRange, ...]
    candidates: tuple[PaddingCandidate, ...]
    is_temporal: bool
    binding_sha256: str


class PaddingInputs(NamedTuple):
    """Ordered authenticated examples for workers and the thin finalizer.

    Attributes:
        inventory (dict[str, object]): Original split inventory.
        examples (tuple[PaddingExample, ...]): Same ordered inherited population.
    """

    inventory: dict[str, object]
    examples: tuple[PaddingExample, ...]


class PaddingSelection(NamedTuple):
    """Evaluated prefix and first correct candidate, without invented evidence.

    Attributes:
        attempts (tuple[dict[str, object], ...]): Requested labels and Qwen evidence.
        selected (int | None): Correct attempt index, or no correct mask.
    """

    attempts: tuple[dict[str, object], ...]
    selected: int | None


def pad_ranges(
    ranges: Sequence[TemporalRange], seconds: int, duration_seconds: float
) -> tuple[TemporalRange, ...]:
    """Pad, clamp and union overlapping or touching half-open Muse ranges.

    Args:
        ranges (Sequence[TemporalRange]): Original positive intervals.
        seconds (int): Nonnegative symmetric padding in physical seconds.
        duration_seconds (float): Positive physical video duration.
    Returns:
        tuple[TemporalRange, ...]: Sorted disjoint padded ranges.
    Raises:
        ValueError: Padding, duration or an original interval is invalid.
    """
    if seconds < 0 or not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("padding requires nonnegative seconds and positive duration")
    merged: list[TemporalRange] = []
    for interval in sorted(ranges, key=lambda value: value.start_seconds):
        if not (
            math.isfinite(interval.start_seconds)
            and math.isfinite(interval.end_seconds)
            and 0 <= interval.start_seconds < interval.end_seconds
        ):
            raise ValueError("Muse range is invalid")
        left: float = max(0.0, interval.start_seconds - seconds)
        right: float = min(duration_seconds, interval.end_seconds + seconds)
        if left >= right:
            raise ValueError("Muse range does not intersect the video")
        if merged and left <= merged[-1].end_seconds:
            previous: TemporalRange = merged.pop()
            left, right = previous.start_seconds, max(right, previous.end_seconds)
        merged.append(TemporalRange(left, right, str(len(merged))))
    return tuple(merged)


def padding_candidates(
    clock: FrameClock, ranges: Sequence[TemporalRange], duration_seconds: float
) -> tuple[PaddingCandidate, ...]:
    """Project each padding onto frames, stopping at the first full Qwen mask.

    Args:
        clock (FrameClock): Exact nonempty, even sampled clock.
        ranges (Sequence[TemporalRange]): Original nonempty Muse intervals.
        duration_seconds (float): Physical duration used for clamping.
    Returns:
        tuple[PaddingCandidate, ...]: Increasing candidates through full/8192.
    Raises:
        ValueError: The clock or original ranges are missing or malformed.
    """
    times: tuple[float, ...] = clock.timestamps_seconds
    if (
        not ranges
        or not times
        or len(times) % 2
        or any(not math.isfinite(value) or value < 0 for value in times)
        or any(right < left for left, right in zip(times, times[1:]))
    ):
        raise ValueError("padding requires ranges and an ordered even frame clock")
    candidates: list[PaddingCandidate] = []
    for seconds in PADDING_SECONDS:
        padded: tuple[TemporalRange, ...] = pad_ranges(
            ranges, seconds, duration_seconds
        )
        frames: tuple[bool, ...] = outward_frame_mask(clock, padded)
        cubes: tuple[bool, ...] = frames_to_cubes(frames)
        candidates.append(PaddingCandidate(seconds, padded, frames, cubes))
        if all(cubes):
            break
    return tuple(candidates)


def candidate_metadata(candidate: PaddingCandidate) -> dict[str, object]:
    """Serialize a requested label separately from the physical Qwen cube mask.

    Args:
        candidate (PaddingCandidate): One pure projected candidate.
    Returns:
        dict[str, object]: Small JSON-compatible label fields.
    """
    return {
        "padding_seconds": candidate.padding_seconds,
        "ranges": [
            {"start_seconds": value.start_seconds, "end_seconds": value.end_seconds}
            for value in candidate.ranges
        ],
        "requested_frame_mask": list(candidate.frame_mask),
        "tested_cube_mask": list(candidate.cube_mask),
    }


def select_padding(
    candidates: Sequence[PaddingCandidate],
    gold_label: str,
    evaluate: Callable[[PaddingCandidate], Mapping[str, object]],
    *,
    previous_attempts: Sequence[Mapping[str, object]] = (),
    on_attempt: Callable[[PaddingSelection], None] | None = None,
) -> PaddingSelection:
    """Test the increasing prefix, reusing identical masks and saved attempts.

    Args:
        candidates (Sequence[PaddingCandidate]): Ordered physical candidates.
        gold_label (str): Correct restricted-choice label.
        evaluate (Callable[[PaddingCandidate], Mapping[str, object]]): Existing Qwen evidence.
        previous_attempts (Sequence[Mapping[str, object]]): Authenticated partial prefix.
        on_attempt (Callable[[PaddingSelection], None] | None): Atomic partial publisher.
    Returns:
        PaddingSelection: First correct prefix or all incorrect attempts.
    Raises:
        RuntimeError: Saved prefix or Qwen correctness contradicts the inputs.
    """
    if len(previous_attempts) > len(candidates):
        raise RuntimeError("saved padding prefix exceeds current candidates")
    evidence: dict[tuple[bool, ...], dict[str, object]] = {}
    attempts: list[dict[str, object]] = []
    for index, candidate in enumerate(candidates):
        metadata: dict[str, object] = candidate_metadata(candidate)
        reused: bool = candidate.cube_mask in evidence
        if index < len(previous_attempts):
            saved: Mapping[str, object] = previous_attempts[index]
            if any(saved.get(key) != value for key, value in metadata.items()):
                raise RuntimeError("saved padding candidate differs")
            observation: dict[str, object] = dict(
                cast(Mapping[str, object], saved["observation"])
            )
        else:
            observation = (
                evidence[candidate.cube_mask] if reused else dict(evaluate(candidate))
            )
        selected_label: object = observation.get("selected_label")
        correct: bool = selected_label == gold_label
        if (
            not isinstance(selected_label, str)
            or observation.get("correct") is not correct
        ):
            raise RuntimeError("Qwen evidence contradicts gold correctness")
        evidence[candidate.cube_mask] = observation
        attempts.append(
            {**metadata, "observation": observation, "observation_reused": reused}
        )
        selection: PaddingSelection = PaddingSelection(
            tuple(attempts), index if correct else None
        )
        if on_attempt is not None:
            on_attempt(selection)
        if correct:
            return selection
    return PaddingSelection(tuple(attempts), None)


def _clock(row: PlanRow, provenance: Mapping[str, object]) -> FrameClock:
    """Keep real timestamps, using original source-image index seconds if absent.

    Args:
        row (PlanRow): Physical sampled frame indices.
        provenance (Mapping[str, object]): Original cache clock metadata.
    Returns:
        FrameClock: Unrounded timestamps with explicit fallback provenance.
    Raises:
        RuntimeError: Saved timestamps do not align with sampled frames.
    """
    saved: object = provenance.get("timestamps_seconds")
    times: tuple[float, ...] = (
        tuple(cast(Sequence[float], saved))
        if saved is not None
        else tuple(float(index) for index in row.frame_indices)
    )
    if len(times) != len(row.frame_indices):
        raise RuntimeError("sampled timestamps differ from frame indices")
    return FrameClock(
        row.media_sha256,
        cast(str, provenance.get("decoder_identity", "")),
        cast(str, provenance.get("library_identity", "")),
        row.source_frame_count,
        float(cast(float, provenance.get("source_fps", 1.0))),
        row.frame_indices,
        times,
        (
            cast(str, provenance.get("projection_version", "original_sampled_clock"))
            if saved is not None
            else "m611-source-index-one-second-fallback-v1"
        ),
    )


def make_example(
    entry: dict[str, object], ranges_by_context: Mapping[str, tuple[TemporalRange, ...]]
) -> PaddingExample:
    """Bind a roster entry to original Muse ranges, without any teacher checkpoint.

    Args:
        entry (dict[str, object]): Authenticated half-resolution inventory entry.
        ranges_by_context (Mapping[str, tuple[TemporalRange, ...]]): Original exports.
    Returns:
        PaddingExample: Pure projection and verifier input identity.
    Raises:
        RuntimeError: Half-view geometry, choices or original Muse ranges differ.
    """
    row: PlanRow = PlanRow.from_dict(cast(Mapping[str, object], entry["row"]))
    roster: Mapping[str, object] = cast(Mapping[str, object], entry["roster_row"])
    localized: bool = cast(bool, entry.get("is_temporal", True))
    ranges: tuple[TemporalRange, ...] = (
        ranges_by_context.get(row.context_id, ()) if localized else ()
    )
    clock: FrameClock = _clock(
        row, cast(Mapping[str, object], entry["clock_provenance"])
    )
    if (
        row.spatial_view != "qwen_nearest32_half"
        or row.cube_count * 2 != len(row.frame_indices)
        or row.fit_height != row.grid_height * 32
        or row.fit_width != row.grid_width * 32
        or not row.question
        or roster["gold_label"] not in cast(Sequence[str], roster["choice_labels"])
        or (localized and not ranges)
    ):
        raise RuntimeError(
            f"padding inputs lack geometry, choices or Muse ranges: {row.context_id}"
        )
    candidates: tuple[PaddingCandidate, ...] = (
        padding_candidates(clock, ranges, row.duration_seconds) if localized else ()
    )
    physical: dict[str, object] = {
        key: value
        for key, value in row.to_dict().items()
        if key
        not in {
            "part_id",
            "source_group",
            "source_row_sha256",
            "geometry_json",
            "geometry_sha256",
        }
    }
    payload: dict[str, object] = {
        "verifier": VERIFIER_PROTOCOL,
        "physical": physical,
        "clock": asdict(clock),
        "roster": {
            "gold_label": roster["gold_label"],
            "choice_labels": roster["choice_labels"],
        },
        "muse_ranges": [asdict(interval) for interval in ranges],
        "is_temporal": localized,
    }
    digest: str = hashlib.sha256(canonical_json(payload).encode()).hexdigest()
    return PaddingExample(entry, row, clock, ranges, candidates, localized, digest)


def load_inputs(plan: Mapping[str, object]) -> PaddingInputs:
    """Read authenticated inventory and Muse exports once, without cache tensors.

    Args:
        plan (Mapping[str, object]): Bound padding-generation plan.
    Returns:
        PaddingInputs: Ordered examples shared by workers and finalization.
    Raises:
        RuntimeError: Plan, split or population is invalid.
    """
    inventory_binding: dict[str, object] = binding(plan, "inventory")
    inventory: dict[str, object] = read_bound_json(
        Path(cast(str, inventory_binding["path"])),
        cast(str, inventory_binding["sha256"]),
    )
    if (
        plan.get("schema_version") != "m611-padding-plan-v1"
        or plan.get("split") not in ("train", "validation")
        or inventory.get("split") != plan["split"]
        or inventory.get("schema_version") != "m65-unified-data-v1"
    ):
        raise RuntimeError("padding plan/inventory split differs")
    spec: ModuleSpec | None = importlib.util.spec_from_file_location(
        "m611_padding_data", Path(__file__).with_name("data.py")
    )
    assert spec is not None and spec.loader is not None
    data: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = data
    spec.loader.exec_module(data)
    exports: Mapping[str, object] = cast(Mapping[str, object], plan["muse_exports"])
    llava: Mapping[str, str] = cast(Mapping[str, str], exports["llava"])
    video: Sequence[Mapping[str, str]] = cast(
        Sequence[Mapping[str, str]], exports["videomarathon"]
    )
    ranges: dict[str, tuple[TemporalRange, ...]] = data.load_muse_ranges(
        (Path(llava["path"]), llava["sha256"]),
        tuple((Path(value["path"]), value["sha256"]) for value in video),
    )
    examples: tuple[PaddingExample, ...] = tuple(
        make_example(entry, ranges)
        for entry in cast(list[dict[str, object]], inventory["examples"])
    )
    if not examples or len({value.row.example_id for value in examples}) != len(
        examples
    ):
        raise RuntimeError("padding inventory is empty or repeats examples")
    return PaddingInputs(inventory, examples)


def result_path(output_dir: Path, example_id: str) -> Path:
    """Keep arbitrary example IDs outside filesystem path syntax.

    Args:
        output_dir (Path): Label-generation artifact root.
        example_id (str): Original inventory identifier, potentially containing '/'.
    Returns:
        Path: Final per-example JSON path.
    """
    return (
        output_dir
        / "samples"
        / f"{hashlib.sha256(example_id.encode()).hexdigest()}.json"
    )


def record_payload(
    example: PaddingExample, selection: PaddingSelection, *, complete: bool = True
) -> dict[str, object]:
    """Serialize a selected frame target or explicitly discarded localized example.

    Args:
        example (PaddingExample): Authenticated physical input and Muse ranges.
        selection (PaddingSelection): Verified increasing prefix.
        complete (bool): False only for resumable per-attempt state.
    Returns:
        dict[str, object]: Checkpoint-independent label result.
    """
    selected: PaddingCandidate | None = (
        example.candidates[selection.selected]
        if selection.selected is not None
        else None
    )
    return {
        "schema_version": "m611-padding-label-v1",
        "example_id": example.row.example_id,
        "context_id": example.row.context_id,
        "binding_sha256": example.binding_sha256,
        "is_temporal": example.is_temporal,
        "complete": complete,
        "outcome": (
            "running"
            if not complete
            else (
                "replay"
                if not example.is_temporal
                else "success"
                if selected is not None
                else "no_correct"
            )
        ),
        "attempts": list(selection.attempts),
        "selected": selection.selected,
        "frame_mask": (
            list(selected.frame_mask)
            if selected is not None
            else (
                [True] * len(example.clock.timestamps_seconds)
                if not example.is_temporal
                else None
            )
        ),
        "cube_mask": (
            list(selected.cube_mask)
            if selected is not None
            else [True] * example.row.cube_count
            if not example.is_temporal
            else None
        ),
        "padding_seconds": selected.padding_seconds if selected is not None else None,
    }


def _read_record(path: Path, example: PaddingExample) -> dict[str, object] | None:
    """Authenticate saved progress against regenerated candidate and verifier inputs.

    Args:
        path (Path): Existing final or partial label JSON.
        example (PaddingExample): Current expected physical input.
    Returns:
        dict[str, object] | None: Matching saved record, or absent.
    Raises:
        RuntimeError: Saved binding, prefix or requested masks differ.
    """
    if not path.exists():
        return None
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("padding result path is not a regular file")
    saved: dict[str, object] = json.loads(path.read_text())
    if (
        saved.get("schema_version") != "m611-padding-label-v1"
        or saved.get("binding_sha256") != example.binding_sha256
        or saved.get("example_id") != example.row.example_id
    ):
        raise RuntimeError("padding result input binding differs")
    attempts: Sequence[Mapping[str, object]] = cast(
        Sequence[Mapping[str, object]], saved["attempts"]
    )

    def unavailable(candidate: PaddingCandidate) -> Mapping[str, object]:
        """Fail rather than invent missing evidence during final-result validation.

        Args:
            candidate (PaddingCandidate): Untested candidate.
        Returns:
            Mapping[str, object]: Never returns.
        Raises:
            RuntimeError: Saved final prefix is incomplete.
        """
        del candidate
        raise RuntimeError("completed padding result lacks its tested prefix")

    if saved.get("complete") is True:
        selected: PaddingSelection = (
            select_padding(
                example.candidates,
                cast(
                    str,
                    cast(Mapping[str, object], example.entry["roster_row"])[
                        "gold_label"
                    ],
                ),
                unavailable,
                previous_attempts=attempts,
            )
            if example.is_temporal
            else PaddingSelection((), None)
        )
        if saved != record_payload(example, selected):
            raise RuntimeError("padding result masks or stopping differ")
    return saved


def load_result(output_dir: Path, example: PaddingExample) -> dict[str, object] | None:
    """Read one authenticated final result for cheap worker/finalizer resume.

    Args:
        output_dir (Path): Label artifact root.
        example (PaddingExample): Expected input and candidate projection.
    Returns:
        dict[str, object] | None: Completed result, or missing.
    Raises:
        RuntimeError: Result is incomplete or conflicts with its original inputs.
    """
    result: dict[str, object] | None = _read_record(
        result_path(output_dir, example.row.example_id), example
    )
    if result is not None and result.get("complete") is not True:
        raise RuntimeError("final padding result is not complete")
    return result


def _decode_geometry(
    example: PaddingExample, media_path: Path, *, fit: bool = True
) -> tuple[tuple[Image.Image, ...], DecodedFrameIndexVideo]:
    """Reproduce the saved decoder/geometry, using indexed PTS where already bound.

    Args:
        example (PaddingExample): Expected sampled pixel and clock identity.
        media_path (Path): Authenticated locally staged video.
        fit (bool): Apply the saved Qwen PIL fit; False returns raw sampled frames
            for producers that perform their own single spatial resize.
    Returns:
        tuple[tuple[Image.Image, ...], DecodedFrameIndexVideo]: Shared fitted frames and clock.
    Raises:
        RuntimeError: Decoded source dimensions, count or timestamps differ.
    """
    row: PlanRow = example.row
    started: float = time.perf_counter()
    LOG.info(
        "decoding video=%s sampled_frames=%d", row.media_sha256, len(row.frame_indices)
    )
    decoded: torch.Tensor  # (F,3,H_native,W_native), CPU uint8.
    clock: DecodedFrameIndexVideo
    if example.clock.decoder_identity == "decord-frame-index-pts-v1":
        decoded, clock = indexed_decode(
            media_path,
            row.frame_indices,
            expected_source_frame_count=row.source_frame_count,
        )
    else:
        decoded, clock = decode_frame_indices(
            media_path,
            row.frame_indices,
            expected_source_frame_count=row.source_frame_count,
            presentation_timestamps=example.clock.decoder_identity
            == "pyav-display-frame-index-pts-v1",
        )
    timestamps: tuple[float, ...] = clock.timestamps_seconds or tuple(
        index / clock.source_fps for index in row.frame_indices
    )
    if (
        clock.source_frame_count != row.source_frame_count
        or (clock.frame_height, clock.frame_width)
        != (row.native_height, row.native_width)
        or (
            example.clock.projection_version
            != "m611-source-index-one-second-fallback-v1"
            and timestamps != example.clock.timestamps_seconds
        )
    ):
        raise RuntimeError("decoded padding pixels/clock differ from inventory")
    fitted: torch.Tensor = (  # (F,H,W,3), CPU uint8.
        fit_frames(
            decoded,
            height=row.fit_height,
            width=row.fit_width,
            interpolation=row.fit_interpolation,
        )
        if fit
        else decoded.permute(0, 2, 3, 1)
    )
    LOG.info(
        "decoded video=%s seconds=%.3f decoder=%s",
        row.media_sha256,
        time.perf_counter() - started,
        clock.decoder_identity,
    )
    return tuple(Image.fromarray(frame.numpy()) for frame in fitted), clock


def execute_worker(
    plan: Mapping[str, object],
    part_id: int,
    inputs: PaddingInputs,
    *,
    runtime: Any = None,
) -> int:
    """Resume one video-grouped bucket, publishing every completed example atomically.

    Args:
        plan (Mapping[str, object]): Authenticated immutable padding plan.
        part_id (int): Balanced video bucket; legacy plans use hash buckets.
        inputs (PaddingInputs): Ordered input metadata, without feature tensors.
        runtime (Any): Injected dynamic neighboring QwenRuntime, or lazily load CUDA.
    Returns:
        int: Number of completed assigned examples, including resume hits.
    Raises:
        RuntimeError: Bucket, saved inputs, decode or verifier execution differs.
    """
    parts: int = cast(int, plan["parts"])
    if not 0 <= part_id < parts:
        raise RuntimeError("padding worker index exceeds the plan")
    output: Path = Path(cast(str, plan["output_dir"]))
    identifiers: set[str] | None = (
        set(cast(list[list[str]], plan["assignments"])[part_id])
        if "assignments" in plan
        else None
    )
    assigned: tuple[PaddingExample, ...] = tuple(
        value
        for value in inputs.examples
        if (
            value.row.example_id in identifiers
            if identifiers is not None
            else int(value.row.media_sha256, 16) % parts == part_id
        )
    )
    pending: list[PaddingExample] = [
        value for value in assigned if load_result(output, value) is None
    ]
    completed: int = len(assigned) - len(pending)
    report(
        100 * completed / max(1, len(assigned)),
        progress_total=(completed, len(assigned)),
    )
    grouped: dict[str, list[PaddingExample]] = {}
    for example in pending:
        if not example.is_temporal:
            publish_create_only_json(
                result_path(output, example.row.example_id),
                record_payload(example, PaddingSelection((), None)),
                label="M6.11 replay label",
            )
            completed += 1
        else:
            grouped.setdefault(example.row.source_group, []).append(example)
    for source_group in grouped.values():
        locators: dict[str, MediaLocator] = {
            value.row.media_sha256: MediaLocator(
                **json.loads(value.row.media_locator_json)
            )
            for value in source_group
        }
        with tempfile.TemporaryDirectory(prefix="m611_padding_") as temporary:
            staged: dict[str, Path] = stage_media(locators, Path(temporary))
            geometries: dict[tuple[object, ...], list[PaddingExample]] = {}
            for example in source_group:
                row: PlanRow = example.row
                geometries.setdefault(
                    (
                        row.media_sha256,
                        row.frame_indices,
                        row.fit_height,
                        row.fit_width,
                        row.fit_interpolation,
                        example.clock.timestamps_seconds,
                    ),
                    [],
                ).append(example)
            for group in geometries.values():
                frames, decoded_clock = _decode_geometry(
                    group[0], staged[group[0].row.media_sha256]
                )
                if runtime is None:
                    runtime = legacy_runtime_module().load_runtime(
                        torch.device("cuda", 0)
                    )
                prepared_video: PreparedVideo | None = None
                coarse: CoarseContext | None = None
                for example in group:
                    row = example.row
                    roster: Mapping[str, object] = cast(
                        Mapping[str, object], example.entry["roster_row"]
                    )
                    prompt: PreparedPrompt = prepare_prompt(
                        runtime.processor,
                        im_end_id=runtime.im_end_id,
                        frames=frames,
                        question=row.question,
                        gold_label=cast(str, roster["gold_label"]),
                        choice_labels=cast(Sequence[str], roster["choice_labels"]),
                        sample_id=row.context_id,
                        source_frame_count=decoded_clock.source_frame_count,
                        source_fps=decoded_clock.source_fps,
                        frame_indices=row.frame_indices,
                        device=runtime.device,
                        prepared_video=prepared_video,
                        frame_timestamps_seconds=example.clock.timestamps_seconds,
                    )
                    prepared_video = prompt.prepared_video
                    if coarse is None:
                        coarse = runtime.prepare_coarse(prompt, frames)
                    partial_path: Path = (
                        output / "partial" / result_path(output, row.example_id).name
                    )
                    previous: dict[str, object] | None = _read_record(
                        partial_path, example
                    )

                    def evaluate(candidate: PaddingCandidate) -> Mapping[str, object]:
                        """Retain all fine patches in each selected Qwen temporal cube.

                        Args:
                            candidate (PaddingCandidate): Requested frames and tested OR-paired cubes.
                        Returns:
                            Mapping[str, object]: Existing Qwen first-answer statistics.
                        """
                        mask: torch.Tensor = (
                            torch.tensor(candidate.cube_mask, dtype=torch.bool)[
                                :, None, None
                            ]
                            .expand(row.cube_count, row.grid_height, row.grid_width)
                            .contiguous()
                        )  # (C,H,W), CPU bool.
                        observation: QwenObservation = runtime.answer(
                            prompt, mask, coarse, row, roster
                        )
                        return _answer_evidence(
                            observation,
                            tuple(cast(Sequence[str], roster["choice_labels"])),
                            cast(str, roster["gold_label"]),
                        )

                    def save_partial(selection: PaddingSelection) -> None:
                        """Checkpoint each evaluated prefix without marking it complete.

                        Args:
                            selection (PaddingSelection): Most recent tested candidate prefix.
                        Returns:
                            None.
                        """
                        atomic_write_text(
                            partial_path,
                            canonical_json(
                                record_payload(example, selection, complete=False)
                            )
                            + "\n",
                        )
                        LOG.info(
                            "context=%s padding=%d correct=%s",
                            row.context_id,
                            selection.attempts[-1]["padding_seconds"],
                            cast(
                                Mapping[str, object],
                                selection.attempts[-1]["observation"],
                            )["correct"],
                        )
                        report(
                            100
                            * (
                                completed
                                + 0.9
                                * len(selection.attempts)
                                / len(example.candidates)
                            )
                            / max(1, len(assigned)),
                            progress_total=(completed, len(assigned)),
                        )

                    selected: PaddingSelection = select_padding(
                        example.candidates,
                        cast(str, roster["gold_label"]),
                        evaluate,
                        previous_attempts=(
                            cast(Sequence[Mapping[str, object]], previous["attempts"])
                            if previous is not None
                            else ()
                        ),
                        on_attempt=save_partial,
                    )
                    publish_create_only_json(
                        result_path(output, row.example_id),
                        record_payload(example, selected),
                        label="M6.11 padded Muse label",
                    )
                    completed += 1
                    report(
                        100 * completed / max(1, len(assigned)),
                        progress_total=(completed, len(assigned)),
                    )
    report(100.0, progress_total=(completed, len(assigned)))
    return completed


def main(argv: Sequence[str] | None = None) -> int:
    """Authenticate the executing snapshot and run one restart-safe GPU bucket.

    Args:
        argv (Sequence[str] | None): Explicit CLI arguments, otherwise process argv.
    Returns:
        int: Zero after all assigned examples complete.
    Raises:
        RuntimeError: Plan, snapshot, output root or GPU execution is invalid.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--part-id", type=int, required=True)
    args: argparse.Namespace = parser.parse_args(argv)
    plan: dict[str, object] = read_bound_json(args.plan, args.plan_sha256)
    execution: dict[str, object] = binding(plan, "execution_source")
    if Path(cast(str, execution["path"])).resolve() != REPO_ROOT:
        raise RuntimeError("padding worker must execute from its declared snapshot")
    verify_source_snapshot(
        REPO_ROOT, expected_manifest_sha256=cast(str, execution["sha256"])
    )
    output: Path = Path(cast(str, plan["output_dir"]))
    if not output.is_absolute() or output.is_symlink():
        raise RuntimeError("padding labels require an absolute output root")
    setup_logger(
        "m611.padding", output / "logs" / f"part_{args.part_id:04d}.log", mode="a"
    )
    execute_worker(plan, args.part_id, load_inputs(plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
