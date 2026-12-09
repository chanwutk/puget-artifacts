#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pin the partial Muse V2 snapshot and run its reusable rows on 24 GPUs."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "M6.5"))
import _bootstrap  # noqa: E402,F401
import duckdb
from m634.hash_utils import file_sha256
from m634.publication import publish_create_only_json
from m65.artifact import load_plan, read_bound_json, SweepPlan
from run_allocation import step_command
from stove.logging import setup_logger
from stove.paths import logs_dir
from stove.progress import job_ref, report
from stove.slurm import verify_source_snapshot


def accepted_rows(snapshot: Path) -> dict[str, dict[str, object]]:
    """Authenticate the immutable export and select video-dependent accepted rows.

    Args:
        snapshot (Path): Read-only Muse V2 export directory.

    Returns:
        dict[str, dict[str, object]]: Unique sample IDs and their new ranges.

    Raises:
        RuntimeError: Export bytes, version, or sample identities differ.
    """
    manifest: dict[str, object] = json.loads((snapshot / "manifest.json").read_text())
    files: dict[str, str] = cast(dict[str, str], manifest["files"])
    for name, digest in files.items():
        if file_sha256(snapshot / name) != digest:
            raise RuntimeError(f"temporal snapshot digest differs: {name}")
    if not snapshot.name.startswith("export_v2_"):
        raise RuntimeError("this preparation only accepts Muse V2 exports")
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    records: list[tuple[str, str]] = connection.execute(
        "SELECT sample_id, to_json(r) FROM read_json_auto(?, format='newline_delimited') r "
        "WHERE training_label = 'accepted' AND NOT question_only_answerable",
        [str(snapshot / "samples.jsonl")],
    ).fetchall()
    connection.close()
    result: dict[str, dict[str, object]] = {
        sample_id: json.loads(payload) for sample_id, payload in records
    }
    if len(result) != len(records):
        raise RuntimeError("temporal snapshot repeats a selected sample ID")
    return result


def incremental_rows(snapshot: Path, previous: Path) -> dict[str, dict[str, object]]:
    """Select newly accepted rows after authenticating a cumulative snapshot.

    Prior accepted video-dependent questions were already processed, even when
    their Qwen sweep found no successful mask. Compare original JSONL bytes,
    not DuckDB's union-shaped records, before excluding those sample IDs.

    Args:
        snapshot (Path): New cumulative export directory.
        previous (Path): Previous authenticated export directory.

    Returns:
        dict[str, dict[str, object]]: Accepted questions not processed previously.

    Raises:
        RuntimeError: Previous rows changed, disappeared, or repeat an identity.
    """
    current: dict[str, dict[str, object]] = accepted_rows(snapshot)
    processed: dict[str, dict[str, object]] = accepted_rows(previous)
    prior_hashes: dict[str, str] = {}
    for export in (previous, snapshot):
        seen: set[str] = set()
        with (export / "samples.jsonl").open("rb") as stream:
            for line in stream:
                sample_id: str = json.loads(line)["sample_id"]
                if sample_id in seen:
                    raise RuntimeError(
                        f"temporal snapshot repeats sample ID: {sample_id}"
                    )
                seen.add(sample_id)
                digest: str = hashlib.sha256(line.rstrip(b"\r\n")).hexdigest()
                if export == previous:
                    prior_hashes[sample_id] = digest
                elif sample_id in prior_hashes and prior_hashes[sample_id] != digest:
                    raise RuntimeError(f"previous temporal row changed: {sample_id}")
        if export == snapshot and not prior_hashes.keys() <= seen:
            raise RuntimeError("previous temporal rows are missing from new snapshot")
    return {key: value for key, value in current.items() if key not in processed}


def overlay_plan(
    old: SweepPlan,
    rows: dict[str, dict[str, object]],
    snapshot: Path,
    source_sha256: str,
) -> dict[str, object]:
    """Replace only temporal targets while retaining original spatial provenance.

    Args:
        old (SweepPlan): Authenticated V1 mask plan with compatible spatial inputs.
        rows (dict[str, dict[str, object]]): Accepted video-dependent V2 samples.
        snapshot (Path): Pinned immutable temporal snapshot.
        source_sha256 (str): New executing source-manifest digest.

    Returns:
        dict[str, object]: Independent 24-worker V2 plan for covered samples.

    Raises:
        RuntimeError: Joined sample media or question identity differs.
    """
    ranges: dict[str, object] = {}
    for row in old.rows:
        sample: dict[str, object] | None = rows.get(row.context_id)
        if sample is None:
            continue
        roster: dict[str, object] = dict(old.selection.roster_rows[row.context_id])
        if (
            sample["source_sha256"] != row.media_sha256
            or sample["question"] != roster["question"]
            or sample["duration_seconds"] != roster["duration_seconds"]
        ):
            raise RuntimeError(f"V2 sample identity differs: {row.context_id}")
        intervals: list[dict[str, float]] = cast(
            list[dict[str, float]], sample["training_ranges"]
        )
        ranges[row.example_id] = [
            [interval["start_seconds"], interval["end_seconds"]]
            for interval in intervals
        ]
    return {
        **old.payload,
        "experiment": "M6.6",
        "data_version": "MuseV2",
        "version": "V2",
        "source_manifest_sha256": source_sha256,
        "workers": 24,
        "example_ids": sorted(ranges),
        "temporal_snapshot": {
            "path": str(snapshot),
            "sha256": file_sha256(snapshot / "manifest.json"),
        },
        "temporal_override": ranges,
        "reuse_plan": {"path": str(old.root), "sha256": old.manifest_sha256},
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Prepare separate V2 plans, then execute and finalize both covered splits.

    Args:
        argv (Sequence[str] | None): Explicit CLI arguments or process arguments.

    Returns:
        int: Zero after completion; a failed worker's exit status otherwise.

    Raises:
        RuntimeError: Source, snapshot, or allocated topology differs.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temporal-snapshot", type=Path, required=True)
    parser.add_argument("--temporal-manifest-sha256", required=True)
    parser.add_argument("--previous-temporal-snapshot", type=Path)
    parser.add_argument("--previous-temporal-manifest-sha256")
    parser.add_argument("--run-fresh", action="store_true")
    parser.add_argument("--output-root", type=Path, required=True)
    for split in ("validation", "train"):
        parser.add_argument(f"--{split}-reuse-root", type=Path, required=True)
        parser.add_argument(f"--{split}-reuse-sha256", required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    args: argparse.Namespace = parser.parse_args(argv)
    if bool(args.previous_temporal_snapshot) != bool(
        args.previous_temporal_manifest_sha256
    ):
        parser.error(
            "previous temporal snapshot and manifest digest must be supplied together"
        )
    source_root: Path = Path(__file__).resolve().parents[2]
    verify_source_snapshot(
        source_root,
        expected_manifest_sha256=args.source_manifest_sha256,
        verify_contents=False,
    )
    read_bound_json(
        args.temporal_snapshot / "manifest.json", args.temporal_manifest_sha256
    )
    if int(os.environ["SLURM_NNODES"]) != 3:
        raise RuntimeError("V2 mask generation requires three eight-GPU nodes")
    log_file: Path = (
        logs_dir("M6.5.3_verified_masks") / f"v2_allocation_{job_ref()}.log"
    )
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = setup_logger("m65_v2", log_file, mode="a")
    report(0.0)
    previous_binding: dict[str, object] = {}
    if args.previous_temporal_snapshot is not None:
        read_bound_json(
            args.previous_temporal_snapshot / "manifest.json",
            args.previous_temporal_manifest_sha256,
        )
        samples: dict[str, dict[str, object]] = incremental_rows(
            args.temporal_snapshot, args.previous_temporal_snapshot
        )
        previous_binding = {
            "previous_temporal_snapshot": {
                "path": str(args.previous_temporal_snapshot),
                "sha256": args.previous_temporal_manifest_sha256,
            }
        }
    else:
        samples = accepted_rows(args.temporal_snapshot)
    covered: set[str] = set()
    plans: list[tuple[str, Path, str]] = []
    for split in ("validation", "train"):
        old: SweepPlan = load_plan(
            getattr(args, f"{split}_reuse_root"), getattr(args, f"{split}_reuse_sha256")
        )
        payload: dict[str, object] = overlay_plan(
            old, samples, args.temporal_snapshot, args.source_manifest_sha256
        )
        payload.update(previous_binding)
        root: Path = args.output_root / split
        publish_create_only_json(root / "plan.json", payload, label="M6.5 V2 mask plan")
        digest: str = file_sha256(root / "plan.json")
        plan: SweepPlan = load_plan(root, digest)
        covered.update(row.context_id for row in plan.rows)
        plans.append((split, root, digest))
        logger.info("prepared split=%s samples=%d root=%s", split, len(plan.rows), root)
    # Fresh geometry is a separate append-only wave, not a silent data exclusion.
    publish_create_only_json(
        args.output_root / "pending_fresh.json",
        {
            "temporal_manifest_sha256": args.temporal_manifest_sha256,
            **previous_binding,
            "covered_context_ids": sorted(covered),
            "samples": [samples[key] for key in sorted(samples.keys() - covered)],
        },
        label="M6.5 V2 fresh preparation inventory",
    )
    args.nodes = 3
    args.part_offset = 0
    args.cpus_per_task = 8
    for split, root, digest in plans:
        code: int = subprocess.run(
            step_command(args, split, root, digest), check=False
        ).returncode
        if code:
            return code
        subprocess.run(
            (
                sys.executable,
                str(Path(__file__).with_name("run.py")),
                "finalize",
                "--root",
                str(root),
                "--plan-sha256",
                digest,
            ),
            check=True,
        )
        logger.info("completed split=%s", split)
    if args.run_fresh:
        fresh_command: list[str] = [
            sys.executable,
            str(Path(__file__).with_name("prepare_fresh.py")),
            "--run",
            "--pending-fresh",
            str(args.output_root / "pending_fresh.json"),
            "--pending-fresh-sha256",
            file_sha256(args.output_root / "pending_fresh.json"),
            "--temporal-snapshot",
            str(args.temporal_snapshot),
            "--temporal-manifest-sha256",
            args.temporal_manifest_sha256,
            "--output-root",
            str(args.output_root / "fresh"),
            "--source-manifest-sha256",
            args.source_manifest_sha256,
        ]
        for split in ("validation", "train"):
            fresh_command.extend(
                (
                    f"--{split}-reuse-root",
                    str(getattr(args, f"{split}_reuse_root")),
                    f"--{split}-reuse-sha256",
                    getattr(args, f"{split}_reuse_sha256"),
                )
            )
        subprocess.run(fresh_command, check=True)
    report(100.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
