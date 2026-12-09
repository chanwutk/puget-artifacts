#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Prepare genuine fresh V2 geometry, preserving original held-out exclusions."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "M6.5"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "M3.4_leakage_audit"))
import _bootstrap  # noqa: E402,F401
import duckdb
from m34.normalize import normalize_llava, VideoId
from m633.clock import TemporalRange
from m6331.artifact import PlanRow
from m6331.source import _candidate_rows, _load_sampling_contexts
from m6332.artifact import _assign
from m634.hash_utils import file_sha256
from m634.publication import publish_create_only_json
from m65.artifact import read_bound_json
from m721.artifact.rows import ContextRow as SamplingContext
from m721.plan.roster import _authenticate, _context
from m721.plan.types import ContextRow as RosterContext
from prepare_v2 import accepted_rows
from stove.logging import setup_logger
from stove.paths import artifacts_root, logs_dir
from stove.progress import job_ref, report
from stove.slurm import verify_source_snapshot

# Exact audited source inputs, not user-specific filesystem roots.
ROSTER_SHA: str = "6b5166685181a5cd07a2d5e8faeb463ce835e308d5bca34f5947904621455339"
REVIEWED_SHA: str = "e7ee2ccca59dd025b5de77329c1ae55e7980610d9557385cc255b078c7252eb7"
BENCHMARK_SHA: str = "71e0ef5842e49050c1e9f3b568860c45aed872c95694d0f2ac68d955df8e6109"
TRAIN_COMPLETION_SHA: str = (
    "7f3be5c71fc95bd56f8e608dd2ffb21ee2776b9c79d97441a686013bbbaa0e4f"
)
TRAIN_SEMANTIC_SHA: str = (
    "94fd2cdf4f42676a3ec6e7be9f9850ac56038b1b345855cd910855ae2a2cec00"
)
VALIDATION_COMPLETION_SHA: str = (
    "f8494c626633b2f590f5e0cc7352187e2cf7a6dbcebfca5f2188428974bd5464"
)
VALIDATION_SEMANTIC_SHA: str = (
    "ce6f40f2169b897071c481ee22c456bb8d06519e53bb1db0d381926307211a1c"
)
OVERLAY_SHA: str = "d34307127dee03f65731811b4c03bccb1b6808c229774d0e6be4e244a5416a57"
VALIDATION_OVERLAY_SHA: str = (
    "1f5284349b067ee158e4a9b3b724e3c142b05c58341fed4c9fa7d544cbec5562"
)
SCHEMA: str = "m65-fresh-mask-plan-v1"


def decoder_exclusions(
    overlays: Sequence[Mapping[str, object]],
) -> dict[str, str]:
    """Retain the existing decoder exclusions from both sampling populations.

    Args:
        overlays (Sequence[Mapping[str, object]]): Authenticated train and
            validation recovery overlays, not newly inferred exclusions.

    Returns:
        dict[str, str]: Excluded context IDs and their original reasons.
    """
    return {
        key: cast(str, exclusion["reason"])
        for overlay in overlays
        for exclusion in cast(list[dict[str, object]], overlay["exclusions"])
        for key in cast(list[str], exclusion["sample_ids"])
    }


def missing_roster_exclusions(
    samples: Mapping[str, dict[str, object]],
    known: set[str],
    benchmark_ids: Mapping[str, list[str]],
) -> dict[str, str]:
    """Recognize benchmark videos intentionally absent from the old roster.

    Args:
        samples (Mapping[str, dict[str, object]]): Accepted source records.
        known (set[str]): Sample IDs present in the authenticated roster.
        benchmark_ids (Mapping[str, list[str]]): Authenticated namespace/key index.
    Returns:
        dict[str, str]: Existing benchmark-overlap exclusions for absent records.
    Raises:
        RuntimeError: An absent record has no comparable benchmark match.
    """
    excluded: dict[str, str] = {}
    for key in samples.keys() - known:
        video: VideoId = normalize_llava(cast(str, samples[key]["member"]))
        if not video.comparable or video.key not in benchmark_ids.get(
            video.namespace.value, []
        ):
            raise RuntimeError(
                f"fresh question lacks authenticated non-benchmark metadata: {key}"
            )
        excluded[key] = f"benchmark_overlap_{video.namespace.value}"
    return excluded


def heldout_aliases(
    contexts: Sequence[RosterContext], heldout_sha256: set[str]
) -> dict[str, str]:
    """Exclude training aliases of held-out physical video bytes.

    Args:
        contexts (Sequence[RosterContext]): Authenticated selected roster rows.
        heldout_sha256 (set[str]): All broader validation video-byte digests.
    Returns:
        dict[str, str]: Training context IDs and the existing exclusion reason.
    """
    return {
        context.sample_id: "heldout_media_sha256_conflict"
        for context in contexts
        if not context.membership_band.startswith("val")
        and (
            context.media.file_sha256
            if context.media.kind == "file"
            else context.media.member_sha256
        )
        in heldout_sha256
    }


def build_split(
    samples: Mapping[str, dict[str, object]],
    contexts: Sequence[RosterContext],
    sampling: Mapping[str, SamplingContext],
    parent: Mapping[str, object],
    *,
    split: str,
    inputs: Mapping[str, object],
    source_sha256: str,
    workers: int = 24,
) -> dict[str, object]:
    """Build half-view metadata without placeholder labels or feature caches.

    Args:
        samples (Mapping[str, dict[str, object]]): Accepted V2 source records.
        contexts (Sequence[RosterContext]): Original split's authenticated metadata.
        sampling (Mapping[str, SamplingContext]): Exact sampled indices and geometry.
        parent (Mapping[str, object]): Authenticated original teacher binding.
        split (str): Train or validation ownership.
        inputs (Mapping[str, object]): Complete source and exclusion bindings.
        source_sha256 (str): Executing immutable source digest.
        workers (int): Independent GPU assignment count, default 24.
    Returns:
        dict[str, object]: Source-bound fresh mask plan.
    Raises:
        RuntimeError: Identity, range or held-out ownership differs.
    """
    rows: list[PlanRow] = []
    roster: dict[str, dict[str, object]] = {}
    ranges: dict[str, object] = {}
    for context in contexts:
        sample: dict[str, object] = samples[context.sample_id]
        source: SamplingContext = sampling[context.sample_id]
        media_sha: str | None = (
            context.media.file_sha256
            if context.media.kind == "file"
            else context.media.member_sha256
        )
        if (
            sample["source_sha256"] != media_sha
            or sample["question"] != context.question
            or sample["answer"] != context.gold
            # DuckDB's JSON union adds null slots for choices absent in this row.
            or {
                key: value
                for key, value in cast(dict[str, str | None], sample["choices"]).items()
                if value is not None
            }
            != dict(zip(context.choice_labels, context.choice_texts, strict=True))
            or (context.membership_band.startswith("val") != (split == "validation"))
        ):
            raise RuntimeError(
                f"fresh question identity or split differs: {context.sample_id}"
            )
        metadata: dict[str, object] = {
            "context_id": context.sample_id,
            "question": context.question,
            "choice_labels": list(context.choice_labels),
            "choice_texts": list(context.choice_texts),
            "gold_label": context.gold,
            "source_dataset": context.source_subset,
            "physical_video_namespace": context.physical_video_namespace,
            "physical_video_key": context.physical_video_key,
            "media_sha256": media_sha,
            "media_locator_json": json.dumps(asdict(context.media)),
            "m721_source_row_sha256": source.source_row_sha256,
            "duration_seconds": context.duration_seconds,
            "frame_height": context.native_height,
            "frame_width": context.native_width,
            "membership_band": context.membership_band,
            "temporal_duration_seconds": sample["duration_seconds"],
            "temporal_target_policy": "range_projected",
        }
        row, _native = _candidate_rows(metadata, source)
        intervals: list[dict[str, float]] = cast(
            list[dict[str, float]], sample["training_ranges"]
        )
        if not intervals:
            raise RuntimeError("accepted fresh question has no V2 ranges")
        for interval in intervals:
            temporal: TemporalRange = TemporalRange(
                interval["start_seconds"], interval["end_seconds"], "v2"
            )
            if temporal.end_seconds > cast(float, sample["duration_seconds"]):
                raise RuntimeError("fresh V2 interval exceeds its source duration")
        rows.append(row)
        roster[context.sample_id] = metadata
        ranges[row.example_id] = [
            [interval["start_seconds"], interval["end_seconds"]]
            for interval in intervals
        ]
    assigned: tuple[PlanRow, ...] = _assign(tuple(rows), workers)
    return {
        "schema_version": SCHEMA,
        "experiment": "M6.6",
        "data_version": "MuseV2",
        "version": "V2",
        "split": split,
        "workers": workers,
        "source_manifest_sha256": source_sha256,
        "inputs": dict(inputs),
        "checkpoint": parent["checkpoint"],
        "source_export": parent["source_export"],
        # Historical provenance only: these are NOT fresh targets or cache keys.
        "parent_labels": parent["parent_labels"],
        "historical_parent_labels_only": True,
        "temporal_snapshot": inputs["temporal_snapshot"],
        "rows": [asdict(row) for row in assigned],
        "example_ids": [row.example_id for row in assigned],
        "roster_rows": roster,
        "temporal_override": ranges,
        "clock_policy": "runtime_exact_pts_else_source_index_over_decoder_fps",
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Authenticate fresh population, publish both plans, and optionally execute.

    Args:
        argv (Sequence[str] | None): Explicit arguments, otherwise process arguments.
    Returns:
        int: Zero after preparation or both successful allocation workloads.
    Raises:
        RuntimeError: Source, pending inventory, exclusions or physical inputs differ.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pending-fresh", type=Path, required=True)
    parser.add_argument("--pending-fresh-sha256", required=True)
    parser.add_argument("--temporal-snapshot", type=Path, required=True)
    parser.add_argument("--temporal-manifest-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--run", action="store_true")
    for split in ("train", "validation"):
        parser.add_argument(f"--{split}-reuse-root", type=Path, required=True)
        parser.add_argument(f"--{split}-reuse-sha256", required=True)
    args: argparse.Namespace = parser.parse_args(argv)
    repo: Path = Path(__file__).resolve().parents[2]
    verify_source_snapshot(
        repo,
        expected_manifest_sha256=args.source_manifest_sha256,
        verify_contents=False,
    )
    log_file: Path = (
        logs_dir("M6.5.3_verified_masks") / f"fresh_prepare_{job_ref()}.log"
    )
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = setup_logger("m65_fresh_prepare", log_file, mode="a")
    report(0.0)
    read_bound_json(
        args.temporal_snapshot / "manifest.json", args.temporal_manifest_sha256
    )
    pending: dict[str, object] = read_bound_json(
        args.pending_fresh, args.pending_fresh_sha256
    )
    if pending["temporal_manifest_sha256"] != args.temporal_manifest_sha256:
        raise RuntimeError("fresh inventory has a different temporal snapshot")
    accepted: dict[str, dict[str, object]] = accepted_rows(args.temporal_snapshot)
    samples: dict[str, dict[str, object]] = {
        cast(str, row["sample_id"]): row
        for row in cast(list[dict[str, object]], pending["samples"])
    }
    if len(samples) != len(cast(list[object], pending["samples"])) or any(
        accepted.get(key) != value for key, value in samples.items()
    ):
        raise RuntimeError("fresh inventory differs from accepted V2 export rows")
    root: Path = artifacts_root()
    roster_root: Path = root / "M7.2.0_dpo_roster/results/roster_v2"
    _manifest, _parquet, _count, roster_path = _authenticate(roster_root, ROSTER_SHA)
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    flat: list[dict[str, object]] = (
        connection.execute(
            "SELECT * FROM read_parquet(?) WHERE sample_id IN (SELECT unnest(?)) ORDER BY sample_id",
            [str(roster_path), sorted(samples)],
        )
        .to_arrow_table()
        .to_pylist()
    )
    heldout: set[str] = {
        row[0]
        for row in connection.execute(
            "SELECT DISTINCT coalesce(member_sha256,file_sha256) FROM read_parquet(?) "
            "WHERE membership_band LIKE 'val%'",
            [str(roster_path)],
        ).fetchall()
    }
    # Incremental inventories audit this wave's covered rows only. Previously
    # excluded aliases stay excluded; they must not be reclassified as covered.
    covered_ids: set[str] = set(
        cast(
            list[str],
            pending.get(
                "covered_context_ids", sorted(accepted.keys() - samples.keys())
            ),
        )
    )
    if not covered_ids <= accepted.keys() or covered_ids & samples.keys():
        raise RuntimeError("fresh inventory covered IDs differ from its snapshot")
    # Covered V2 training rows must not already leak broader held-out aliases.
    covered_aliases: list[tuple[str]] = connection.execute(
        "SELECT sample_id FROM read_parquet(?) WHERE membership_band LIKE 'train%' "
        "AND sample_id IN (SELECT unnest(?)) "
        "AND coalesce(member_sha256,file_sha256) IN (SELECT unnest(?))",
        [str(roster_path), sorted(covered_ids), sorted(heldout)],
    ).fetchall()
    if covered_aliases:
        raise RuntimeError(
            "covered V2 training includes broader held-out media aliases"
        )
    connection.close()
    roster_contexts: tuple[RosterContext, ...] = tuple(_context(row) for row in flat)
    benchmark_path: Path = (
        repo / "exprs/M3.4_leakage_audit/results/benchmark_video_ids.json"
    )
    benchmark: dict[str, object] = read_bound_json(benchmark_path, BENCHMARK_SHA)
    reviewed_path: Path = (
        root
        / "M6.3.2_relevance_roster/results/export_v3_20261014_dual_v2/manifest.json"
    )
    reviewed: dict[str, object] = read_bound_json(reviewed_path, REVIEWED_SHA)
    run_root: Path = root / "M7.2.1_dpo_masks/results/runs"
    overlay_path: Path = run_root / "train_l_v2/exclusion_overlay.json"
    overlay: dict[str, object] = read_bound_json(overlay_path, OVERLAY_SHA)
    validation_overlay_path: Path = (
        run_root / "validation_extended_v1/exclusion_overlay.json"
    )
    validation_overlay: dict[str, object] = read_bound_json(
        validation_overlay_path, VALIDATION_OVERLAY_SHA
    )
    excluded: dict[str, str] = {
        cast(str, row["context_id"]): cast(str, row["reason"])
        for row in cast(
            list[dict[str, object]], reviewed["reviewed_decoder_exclusions"]
        )
    }
    excluded.update(decoder_exclusions((overlay, validation_overlay)))
    excluded.update(heldout_aliases(roster_contexts, heldout))
    known: set[str] = {context.sample_id for context in roster_contexts}
    excluded.update(
        missing_roster_exclusions(
            samples, known, cast(dict[str, list[str]], benchmark["by_namespace"])
        )
    )
    inputs: dict[str, object] = {
        "temporal_snapshot": {
            "path": str(args.temporal_snapshot),
            "sha256": args.temporal_manifest_sha256,
        },
        "pending_fresh": {
            "path": str(args.pending_fresh),
            "sha256": args.pending_fresh_sha256,
        },
        "m720": {"path": str(roster_root / "manifest.json"), "sha256": ROSTER_SHA},
        "benchmark_exclusion": {"path": str(benchmark_path), "sha256": BENCHMARK_SHA},
        "reviewed_exclusions": {"path": str(reviewed_path), "sha256": REVIEWED_SHA},
        "corrupt_exclusions": {"path": str(overlay_path), "sha256": OVERLAY_SHA},
        "validation_corrupt_exclusions": {
            "path": str(validation_overlay_path),
            "sha256": VALIDATION_OVERLAY_SHA,
        },
        "exclusions": {
            key: excluded[key] for key in sorted(samples.keys() & excluded.keys())
        },
    }
    logger.info(
        "fresh=%d excluded=%d heldout_aliases=%s",
        len(samples),
        len(samples.keys() & excluded.keys()),
        heldout_aliases(roster_contexts, heldout),
    )
    report(20.0)
    plans: list[tuple[Path, str]] = []
    for split, run, digest, semantic in (
        ("train", "train_l_v2", TRAIN_COMPLETION_SHA, TRAIN_SEMANTIC_SHA),
        (
            "validation",
            "validation_extended_v1",
            VALIDATION_COMPLETION_SHA,
            VALIDATION_SEMANTIC_SHA,
        ),
    ):
        contexts: tuple[RosterContext, ...] = tuple(
            context
            for context in roster_contexts
            if context.sample_id not in excluded
            and context.membership_band.startswith("val") == (split == "validation")
        )
        completion: Path = run_root / run / "completion.json"
        sampling: dict[str, SamplingContext] = _load_sampling_contexts(
            completion,
            completion_file_sha256=digest,
            completion_sha256=semantic,
            selected_context_ids={context.sample_id for context in contexts},
        )
        parent_path: Path = getattr(args, f"{split}_reuse_root") / "plan.json"
        parent_sha: str = getattr(args, f"{split}_reuse_sha256")
        parent: dict[str, object] = read_bound_json(parent_path, parent_sha)
        payload: dict[str, object] = build_split(
            samples,
            contexts,
            sampling,
            parent,
            split=split,
            source_sha256=args.source_manifest_sha256,
            inputs={
                **inputs,
                "m721": {
                    "path": str(completion),
                    "sha256": digest,
                    "semantic_sha256": semantic,
                },
                "parent_mask_plan": {"path": str(parent_path), "sha256": parent_sha},
            },
        )
        destination: Path = args.output_root / split
        publish_create_only_json(
            destination / "plan.json", payload, label="M6.5 fresh V2 mask plan"
        )
        plans.append((destination, file_sha256(destination / "plan.json")))
        logger.info(
            "prepared split=%s count=%d root=%s", split, len(contexts), destination
        )
        report(60.0 if split == "train" else 100.0)
    if args.run:
        for destination, digest in plans:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("run_fresh.py")),
                    "launch",
                    "--root",
                    str(destination),
                    "--plan-sha256",
                    digest,
                    "--source-manifest-sha256",
                    args.source_manifest_sha256,
                    "--cpus-per-task",
                    "8",
                    "--nodes",
                    "3",
                ],
                check=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
