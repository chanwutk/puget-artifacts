#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build the minimal M7.2.0 benchmark-disjoint roster bundle."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import duckdb

EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
for import_root in (REPO_ROOT, EXPERIMENT_DIR):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m720 import (  # noqa: E402
    assign_split,
    publish_roster,
    register_source_views,
    RosterBundle,
    SourcePaths,
    SourceSummary,
    SplitPolicy,
    SplitResult,
)
from stove.logging import setup_logger  # noqa: E402
from stove.paths import (  # noqa: E402
    artifacts_root,
    datasets_root,
    logs_dir,
    results_dir,
)
from stove.progress import report  # noqa: E402

EXPERIMENT_NAME: str = "M7.2.0_dpo_roster"
MUSE_EXPERIMENT_NAME: str = "M4.3_temporal_pruning"


def _report_if_scheduled(
    percent: float, *, progress_total: tuple[int, int] | None = None
) -> None:
    """Publish progress only inside a SLURM allocation.

    Args:
        percent (float): Completion percentage.
        progress_total (tuple[int, int] | None): Optional completed/total count.

    Returns:
        None.
    """
    if os.environ.get("SLURM_JOB_ID") is not None:
        report(percent, progress_total=progress_total)


def _parser() -> argparse.ArgumentParser:
    """Construct the roster CLI parser.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llava-root", type=Path)
    parser.add_argument("--first-turn-routes", type=Path)
    parser.add_argument("--legacy-routes", type=Path)
    parser.add_argument("--benchmark-exclusion", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--metadata-manifest", type=Path)
    parser.add_argument("--expected-first-turn-routes-sha256")
    parser.add_argument("--expected-legacy-routes-sha256")
    parser.add_argument("--expected-metadata-manifest-sha256")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--staging-token")
    parser.add_argument("--log-file", type=Path)
    parser.add_argument(
        "--assume-hlvid-no-overlap",
        action="store_true",
        help="Required explicit acceptance of the frozen HLVid assumption.",
    )
    return parser


def _default_source_paths(args: argparse.Namespace) -> SourcePaths:
    """Resolve production input paths lazily.

    Args:
        args (argparse.Namespace): Parsed CLI arguments.

    Returns:
        SourcePaths: Absolute input paths.
    """
    muse_root: Path = results_dir(MUSE_EXPERIMENT_NAME) / "muse_routes_slim"
    metadata_root: Path = (
        artifacts_root() / "_shared" / "llava_video_178k" / "video_metadata_v1"
    )
    return SourcePaths(
        llava_root=(args.llava_root or datasets_root() / "llava_video_178k").resolve(),
        first_turn_routes=(
            args.first_turn_routes
            or muse_root / "llava_mcqa_first_turn_max_v1.routes.slim.jsonl"
        ).resolve(),
        legacy_routes=(
            args.legacy_routes or muse_root / "full_max_v1.routes.slim.jsonl"
        ).resolve(),
        benchmark_exclusion=(
            args.benchmark_exclusion
            or REPO_ROOT
            / "exprs"
            / "M3.4_leakage_audit"
            / "results"
            / "benchmark_video_ids.json"
        ).resolve(),
        metadata=(args.metadata or metadata_root / "video_metadata.parquet").resolve(),
        metadata_manifest=(
            args.metadata_manifest or metadata_root / "manifest.json"
        ).resolve(),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Build and publish the v2 roster.

    Args:
        argv (Sequence[str] | None): Optional argument vector.

    Returns:
        int: Zero on success.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    source_paths: SourcePaths = _default_source_paths(args)
    output_dir: Path = (
        args.output_dir or results_dir(EXPERIMENT_NAME) / "roster_v2"
    ).resolve()
    job_id: str = os.environ.get("SLURM_JOB_ID", "local")
    log_file: Path = (
        args.log_file or logs_dir(EXPERIMENT_NAME) / f"build_roster_v2_{job_id}.log"
    ).resolve()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = setup_logger("m720.roster_v2", log_file, mode="a")
    restart_count: str = os.environ.get("SLURM_RESTART_COUNT", "0")
    staging_token: str = str(
        args.staging_token or f"job{job_id}.restart{restart_count}.pid{os.getpid()}"
    )
    policy: SplitPolicy = SplitPolicy()
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    try:
        connection.execute("SET threads = 4")
        _report_if_scheduled(0.0)
        source: SourceSummary = register_source_views(
            connection,
            source_paths,
            assume_hlvid_no_overlap=bool(args.assume_hlvid_no_overlap),
            expected_first_turn_routes_sha256=args.expected_first_turn_routes_sha256,
            expected_legacy_routes_sha256=args.expected_legacy_routes_sha256,
            expected_metadata_manifest_sha256=(args.expected_metadata_manifest_sha256),
        )
        logger.info(
            "source ready contexts=%d eligible=%d videos=%d failed_routes=%d",
            source.source_contexts,
            source.eligible_contexts,
            source.eligible_videos,
            source.failed_routes,
        )
        _report_if_scheduled(55.0)
        split: SplitResult = assign_split(connection, policy)
        logger.info(
            "split accepted seed=%d worst_deviation=%.6f",
            policy.seed,
            split.diagnostic.max_abs_deviation,
        )
        _report_if_scheduled(80.0)
        bundle: RosterBundle = publish_roster(
            connection,
            destination=output_dir,
            source=source,
            policy=policy,
            split=split,
            staging_token=staging_token,
        )
        _report_if_scheduled(
            100.0,
            progress_total=(source.eligible_contexts, source.eligible_contexts),
        )
        logger.info(
            "roster ready path=%s rows=%d manifest_sha256=%s",
            bundle.path,
            source.eligible_contexts,
            bundle.manifest_sha256,
        )
    finally:
        connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
