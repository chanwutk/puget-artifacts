#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build relevance labels from authenticated M6.3.3.2 selected spatial masks."""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
SCRIPT_DIR: Path = Path(__file__).resolve().parent
for import_root in (REPO_ROOT, SCRIPT_DIR):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m633.artifact import (  # noqa: E402
    file_sha256,
    JsonValue,
    LABEL_BUNDLE_SCHEMA_VERSION,
    LabelBundle,
    load_bundle,
    pack_label_row,
    publish_bundle,
    SELECTED_LABEL_BUNDLE_SCHEMA_VERSION,
)
from m633.clock import (  # noqa: E402
    FrameClock,
    PROJECTION_VERSION,
    PTS_PROJECTION_VERSION,
    TemporalRange,
)
from m633.integration import (  # noqa: E402
    load_build_input_from_artifacts,
    source_schema_identity,
    SPATIAL_VIEWS,
)
from m633.labels import (  # noqa: E402
    build_packed_targets,
    PackedLabelTargets,
    TargetPolicy,
)
from m633.mass import HeadMass, HEADS, MassAccumulator, VIEWS  # noqa: E402
from m633.source import BuildInput  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.paths import logs_dir  # noqa: E402
from stove.progress import report  # noqa: E402


def _existing_bundle_for_inputs(
    output: Path,
    *,
    roster_dir: Path,
    roster_manifest_sha256: str,
    completion_path: Path,
    completion_file_sha256: str,
    completion_sha256: str,
    selection_path: Path | None = None,
    selection_file_sha256: str | None = None,
) -> Path | None:
    """Authenticate and reuse a completed matching label bundle.

    Args:
        output (Path): Candidate label-bundle directory.
        roster_dir (Path): Bound M6.3.2 roster bundle.
        roster_manifest_sha256 (str): Exact roster-manifest digest.
        completion_path (Path): Bound M6.3.3.1 completion file.
        completion_file_sha256 (str): Exact completion-file digest.
        completion_sha256 (str): Exact semantic completion digest.
        selection_path (Path | None): Optional M6.3.3.2 completion binding.
        selection_file_sha256 (str | None): Exact selected-completion file digest.

    Returns:
        Path | None: Matching authenticated output, or ``None`` when absent.

    Raises:
        RuntimeError: Existing output is invalid or belongs to other inputs.
    """
    if not output.exists() and not output.is_symlink():
        return None
    try:
        bundle: LabelBundle = load_bundle(output)
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError("existing label output is not authentic") from error
    upstream: JsonValue | None = bundle.manifest.get("upstream")
    expected: dict[str, JsonValue] = {
        "m632_roster": {
            "path": str((roster_dir / "manifest.json").resolve()),
            "sha256": roster_manifest_sha256,
        },
        "m6331_completion": {
            "path": str(completion_path.resolve()),
            "sha256": completion_file_sha256,
            "semantic_sha256": completion_sha256,
        },
    }
    identity: dict[str, JsonValue] = source_schema_identity()
    expected_schema: str = LABEL_BUNDLE_SCHEMA_VERSION
    if selection_path is not None:
        expected["m6332_completion"] = {
            "path": str(selection_path.resolve()),
            "sha256": selection_file_sha256,
        }
        identity = source_schema_identity(selection=True)
        expected_schema = SELECTED_LABEL_BUNDLE_SCHEMA_VERSION
    if (
        upstream != expected
        or bundle.manifest.get("source_schema_identity") != identity
        or bundle.manifest.get("schema_version") != expected_schema
    ):
        raise RuntimeError("existing label output belongs to different inputs")
    return bundle.path


def _clock(raw: dict[str, JsonValue]) -> FrameClock:
    """Construct the decoder clock emitted by the authenticated source join.

    Args:
        raw (dict[str, JsonValue]): Clock provenance object.

    Returns:
        FrameClock: Derived frame clock.
    """
    return FrameClock(
        media_sha256=cast(str, raw["media_sha256"]),
        decoder_identity=cast(str, raw["decoder_identity"]),
        library_identity=cast(str, raw["library_identity"]),
        source_frame_count=cast(int, raw["source_frame_count"]),
        source_fps=float(cast(float, raw["source_fps"])),
        sampled_source_frame_indices=tuple(
            cast(list[int], raw["sampled_source_frame_indices"])
        ),
        timestamps_seconds=tuple(cast(list[float], raw["timestamps_seconds"])),
        projection_version=cast(str, raw["projection_version"]),
    )


def _ranges(raw: JsonValue) -> tuple[TemporalRange, ...]:
    """Construct ranges emitted by the authenticated source join.

    Args:
        raw (JsonValue): Range list.

    Returns:
        tuple[TemporalRange, ...]: Authoritative ranges.
    """
    records: list[dict[str, JsonValue]] = cast(list[dict[str, JsonValue]], raw)
    return tuple(
        TemporalRange(
            start_seconds=float(cast(float, record["start_seconds"])),
            end_seconds=float(cast(float, record["end_seconds"])),
            range_id=cast(str, record["range_id"]),
        )
        for record in records
    )


def _clock_payload(
    clock: FrameClock, raw: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Return exact persisted clock provenance.

    Args:
        clock (FrameClock): Validated derived clock.
        raw (Mapping[str, JsonValue]): Original authenticated probe record.

    Returns:
        dict[str, JsonValue]: Clock provenance including derived timestamps.
    """
    payload: dict[str, JsonValue] = dict(raw)
    durable_path: JsonValue | None = payload.pop("media_reference_path", None)
    if isinstance(durable_path, str) and durable_path:
        payload["media_path"] = durable_path
    return {
        **payload,
        "sampled_source_frame_indices": list(clock.sampled_source_frame_indices),
        "timestamps_seconds": list(clock.timestamps_seconds),
        "projection_version": clock.projection_version,
    }


def iter_packed_rows(
    input_bundle: BuildInput,
    input_path: Path,
    manifest_core: dict[str, JsonValue],
    *,
    partial: bool = False,
) -> Iterator[dict[str, object]]:
    """Pack the authenticated stream and fill its common manifest metadata.

    Args:
        input_bundle (BuildInput): Authenticated joined source stream.
        input_path (Path): Authenticated roster manifest path.
        manifest_core (dict[str, JsonValue]): Mutable completed metadata.
        partial (bool): Permit a complete subset of paired contexts and defer
            global class-mass checks to aggregation.

    Yields:
        dict[str, object]: Arrow-ready packed label rows in source order.

    """
    snapshot_manifest_sha256: str = input_bundle.m62_snapshot_manifest_sha256
    if input_bundle.m62_snapshot_complete:
        raise RuntimeError("M6.3.3 accepts only the current as-is roster")
    active_views: tuple[str, ...] = input_bundle.active_views
    selected: bool = input_bundle.selection_completion_sha256 is not None
    exclusions: tuple[str, ...] = input_bundle.excluded_context_ids
    excluded_ids: set[str] = set(exclusions)
    if len(excluded_ids) != len(exclusions) or (exclusions and not selected):
        raise RuntimeError("label exclusions require a unique selected-mask inventory")
    retained_count: int = input_bundle.base_context_count - len(exclusions)
    if retained_count <= 0:
        raise RuntimeError("no Qwen-verified contexts remain for label construction")
    if active_views not in {
        ("temporal_as_is", "all_as_is"),
        ("temporal_s", "all_s"),
    }:
        raise RuntimeError("label input view family is unsupported")

    def packed_rows() -> Iterator[dict[str, object]]:
        """Validate, aggregate, and yield one packed row at a time.

        Yields:
            dict[str, object]: Arrow-ready packed label row.
        """
        mass_accumulator: MassAccumulator = MassAccumulator(active_views)
        media_digests: set[str] = set()
        contingency: Counter[str] = Counter()
        observed_examples: set[str] = set()
        context_spatial_views: dict[str, set[str]] = {}
        shared_temporal: dict[
            str,
            tuple[
                tuple[str, ...],
                tuple[bool, ...],
                dict[str, JsonValue],
                tuple[object, ...],
            ],
        ] = {}
        for raw in input_bundle.contexts:
            example_id: str = cast(str, raw["example_id"])
            context_id: str = cast(str, raw["context_id"])
            spatial_view: str = cast(str, raw["spatial_view"])
            if example_id in observed_examples or spatial_view not in SPATIAL_VIEWS:
                raise RuntimeError("label input example identity or geometry differs")
            observed_examples.add(example_id)
            context_spatial_views.setdefault(context_id, set()).add(spatial_view)
            views: tuple[str, ...] = tuple(cast(list[str], raw["views"]))
            clock_raw: dict[str, JsonValue] = cast(
                dict[str, JsonValue], raw["clock_provenance"]
            )
            clock: FrameClock = _clock(clock_raw)
            media_digests.add(clock.media_sha256)
            temporal_provenance: dict[str, JsonValue] = cast(
                dict[str, JsonValue], raw["temporal_provenance"]
            )
            spatial_provenance: dict[str, JsonValue] = cast(
                dict[str, JsonValue], raw["spatial_provenance"]
            )
            if context_id in excluded_ids:
                raise RuntimeError("excluded context appeared in selected label stream")
            spatial_mask: NDArray[np.bool_] | None = (
                np.asarray(raw["spatial_mask"]) if selected else None
            )  # (L, gh, gw), when selected.
            logits: NDArray[np.float32] | None = (
                None if selected else np.asarray(raw["logits"], dtype=np.float32)
            )  # (L, gh, gw), for legacy thresholds.
            targets: PackedLabelTargets = build_packed_targets(
                logits=logits,
                spatial_mask=spatial_mask,
                clock=clock,
                ranges=_ranges(temporal_provenance["ranges"]),
                target_policy=cast(TargetPolicy, temporal_provenance["target_policy"]),
            )
            temporal_signature: tuple[
                tuple[str, ...],
                tuple[bool, ...],
                dict[str, JsonValue],
                tuple[object, ...],
            ] = (
                views,
                targets.temporal,
                temporal_provenance,
                (
                    clock.media_sha256,
                    clock.decoder_identity,
                    clock.library_identity,
                    clock.source_frame_count,
                    clock.source_fps,
                    clock.sampled_source_frame_indices,
                    clock.timestamps_seconds,
                    clock.projection_version,
                ),
            )
            previous_signature: (
                tuple[
                    tuple[str, ...],
                    tuple[bool, ...],
                    dict[str, JsonValue],
                    tuple[object, ...],
                ]
                | None
            ) = shared_temporal.setdefault(context_id, temporal_signature)
            if previous_signature != temporal_signature:
                raise RuntimeError("spatial views differ in temporal target or clock")
            mass_accumulator.add_packed(views, targets)
            for index, count in enumerate(targets.contingency):
                contingency[str(index)] += count
            yield pack_label_row(
                {
                    "example_id": example_id,
                    "context_id": context_id,
                    "spatial_view": spatial_view,
                    "views": list(views),
                    "temporal_provenance": temporal_provenance,
                    "spatial_provenance": spatial_provenance,
                    "clock_provenance": _clock_payload(clock, clock_raw),
                },
                packed_targets=targets,
            )
        if (
            (not partial and len(shared_temporal) != retained_count)
            or len(shared_temporal) > retained_count
            or len(observed_examples) != 2 * len(shared_temporal)
            or any(
                views != set(SPATIAL_VIEWS) for views in context_spatial_views.values()
            )
        ):
            raise RuntimeError("labels require both spatial views per roster context")
        masses: dict[str, dict[str, HeadMass]] = (
            {} if partial else mass_accumulator.finish()
        )
        mass_payload: dict[str, JsonValue] = {
            view: {
                head: {
                    "positive_mass": masses[view][head].positive_mass,
                    "negative_mass": masses[view][head].negative_mass,
                    "pos_weight": masses[view][head].pos_weight,
                    "sample_count": masses[view][head].sample_count,
                }
                for head in HEADS
            }
            for view in masses
        }
        upstream_payload: dict[str, JsonValue] = {
            name: {"path": str(identity.path), "sha256": identity.sha256}
            for name, identity in input_bundle.upstream.items()
        }
        spatial_upstream: dict[str, JsonValue] = cast(
            dict[str, JsonValue], upstream_payload["m6331_completion"]
        )
        spatial_upstream["semantic_sha256"] = input_bundle.spatial_completion_sha256
        manifest_core.update(
            {
                "input": {
                    "path": str(input_path.resolve()),
                    "sha256": file_sha256(input_path),
                },
                "upstream": upstream_payload,
                "source_schema_identity": (
                    source_schema_identity(selection=True)
                    if selected
                    else source_schema_identity()
                ),
                "m62_snapshot": {
                    "manifest_sha256": snapshot_manifest_sha256,
                    "complete": input_bundle.m62_snapshot_complete,
                    "provisional_views": list(active_views),
                },
                "label_rules": {
                    "temporal": {
                        "range_projected": (
                            "outward inclusive bracket; two-frame cube OR"
                        ),
                        "all_cubes": "every valid cube is positive",
                    },
                    "spatial": (
                        "M6.3.3.2 first-correct global top-k; native area-overlap > 0"
                        if selected
                        else "stored FP32 logit > 0"
                    ),
                    "joint": "temporal AND spatial",
                    # Supported clock rules; each row declares its actual origin.
                    "projection_versions": [PROJECTION_VERSION, PTS_PROJECTION_VERSION],
                },
                "views": list(active_views),
                "spatial_views": list(SPATIAL_VIEWS),
                "base_context_count": retained_count,
                "geometry_exposure_count": len(observed_examples),
                "unavailable_views": [
                    view for view in VIEWS if view not in active_views
                ],
                "heads": list(HEADS),
                "masses": mass_payload,
                "contingency_00_01_10_11": [
                    contingency[str(index)] for index in range(4)
                ],
                "exclusions": (
                    {
                        "qwen_no_success": {
                            "count": len(exclusions),
                            "context_ids": list(exclusions),
                        }
                    }
                    if selected
                    else {}
                ),
                "distinct_media_sources": len(media_digests),
            }
        )
        if selected:
            manifest_core["roster_context_count"] = input_bundle.base_context_count
            manifest_core["selection_completion_sha256"] = (
                input_bundle.selection_completion_sha256
            )

    yield from packed_rows()


def build(
    input_bundle: BuildInput, *, input_path: Path, destination: Path
) -> dict[str, JsonValue]:
    """Build and atomically publish one complete label bundle.

    Args:
        input_bundle (BuildInput): Authenticated joined source stream.
        input_path (Path): Authenticated roster manifest path.
        destination (Path): New output directory.

    Returns:
        dict[str, JsonValue]: Published manifest.
    """
    manifest_core: dict[str, JsonValue] = {}
    selected: bool = input_bundle.selection_completion_sha256 is not None

    return publish_bundle(
        destination,
        rows=iter_packed_rows(input_bundle, input_path, manifest_core),
        manifest_core=manifest_core,
        schema_version=(
            SELECTED_LABEL_BUNDLE_SCHEMA_VERSION
            if selected
            else LABEL_BUNDLE_SCHEMA_VERSION
        ),
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse strict build arguments.

    Args:
        argv (Sequence[str] | None): Optional argument vector.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster-dir", type=Path, required=True)
    parser.add_argument("--roster-manifest-sha256", required=True)
    parser.add_argument("--spatial-completion", type=Path, required=True)
    parser.add_argument("--spatial-completion-file-sha256", required=True)
    parser.add_argument("--spatial-completion-sha256", required=True)
    parser.add_argument("--selection-completion", type=Path, required=True)
    parser.add_argument("--selection-completion-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Authenticate inputs, build labels, and atomically publish the bundle.

    Args:
        argv (Sequence[str] | None): Optional argument vector.

    Returns:
        int: Zero on successful publication.
    """
    args: argparse.Namespace = _parse_args(argv)
    log_directory: Path = logs_dir("M6.3.3_relevance_labels")
    log_directory.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = setup_logger(
        "m633.build_labels", log_directory / "build_labels.log", mode="a"
    )
    report(0.0)
    roster_dir: Path = args.roster_dir
    completion_path: Path = args.spatial_completion
    output: Path = args.output
    selection_path: Path = args.selection_completion
    paths: tuple[Path, ...] = (roster_dir, completion_path, selection_path, output)
    if not all(path.is_absolute() for path in paths):
        raise RuntimeError("roster, completion, and output paths must be absolute")
    existing: Path | None = _existing_bundle_for_inputs(
        output,
        roster_dir=roster_dir,
        roster_manifest_sha256=str(args.roster_manifest_sha256),
        completion_path=completion_path,
        completion_file_sha256=str(args.spatial_completion_file_sha256),
        completion_sha256=str(args.spatial_completion_sha256),
        selection_path=selection_path,
        selection_file_sha256=args.selection_completion_sha256,
    )
    if existing is not None:
        logger.info("reused authenticated label bundle at %s", existing)
        report(100.0)
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)

    def update_progress(completed: int, total: int) -> None:
        """Publish geometry-exposure progress during the streaming build.

        Args:
            completed (int): Consumed geometry-exposure count.
            total (int): Total geometry-exposure count.

        Returns:
            None.
        """
        report(10.0 + 80.0 * completed / total, progress_total=(completed, total))

    input_bundle: BuildInput
    input_path: Path
    input_bundle, input_path = load_build_input_from_artifacts(
        roster_dir=roster_dir,
        roster_manifest_sha256=str(args.roster_manifest_sha256),
        spatial_completion_path=completion_path,
        spatial_completion_file_sha256=str(args.spatial_completion_file_sha256),
        spatial_completion_sha256=str(args.spatial_completion_sha256),
        selection_completion_path=selection_path,
        selection_completion_file_sha256=args.selection_completion_sha256,
        progress_callback=update_progress,
    )
    report(10.0)
    manifest: dict[str, JsonValue] = build(
        input_bundle,
        input_path=input_path,
        destination=output,
    )
    logger.info("published %s rows to %s", manifest["row_count"], output)
    report(100.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
