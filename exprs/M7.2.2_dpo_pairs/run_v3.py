#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Materialize or finalize correctness-first M7.2.2 v3 pair shards."""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
M721_ROOT: Path = REPO_ROOT / "exprs" / "M7.2.1_dpo_masks"
for import_root in (REPO_ROOT, M721_ROOT, EXPERIMENT_DIR):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m721.artifact.completion import CompletionIndex, CompletionRecord  # noqa: E402
from m722.artifact_v3 import (  # noqa: E402
    publish_v3_completion,
    publish_v3_shard,
    safe_shard_id,
    sha256_file,
)
from m722.selector import CandidateView  # noqa: E402
from m722.selector_v3 import select_v3_pair_edges, V3PairEdge  # noqa: E402
from m722.source import load_candidate_completion, load_source_candidates  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report_safe  # noqa: E402

_TOKEN_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _task_index(explicit: int | None) -> int:
    """Resolve an explicit or SLURM array-task index.

    Args:
        explicit (int | None): Optional CLI task index.

    Returns:
        int: Nonnegative task index.

    Raises:
        ValueError: If scheduler and CLI identities are invalid or conflict.
    """
    array_value: str = os.environ.get("SLURM_ARRAY_TASK_ID", "")
    if explicit is None:
        if not array_value.isdigit():
            raise ValueError("--task-index or SLURM_ARRAY_TASK_ID is required")
        return int(array_value)
    if explicit < 0 or (array_value and array_value != str(explicit)):
        raise ValueError("task index is invalid or differs from SLURM")
    return explicit


def _token(task_index: int) -> str:
    """Build a restart-scoped staging token.

    Args:
        task_index (int): Current worker index.

    Returns:
        str: Filename-safe staging token.
    """
    token: str = (
        f"j{os.environ.get('SLURM_JOB_ID', 'local')}."
        f"a{task_index}.r{os.environ.get('SLURM_RESTART_COUNT', '0')}"
    )
    if _TOKEN_RE.fullmatch(token) is None:
        raise ValueError("unsafe scheduler staging token")
    return token


def materialize(
    source: CompletionIndex,
    pair_root: Path,
    task_index: int,
    shards_per_task: int,
    logger: logging.Logger,
) -> None:
    """Materialize one contiguous source-shard chunk.

    Args:
        source (CompletionIndex): Authenticated M7.2.1 index.
        pair_root (Path): V3 output root.
        task_index (int): Zero-based array index.
        shards_per_task (int): Source shards assigned per task.
        logger (logging.Logger): Worker logger.

    Returns:
        None.
    """
    start: int = task_index * shards_per_task
    stop: int = min(start + shards_per_task, len(source.records))
    if shards_per_task <= 0 or start >= stop:
        raise ValueError("worker selects no source shards")
    total: int = stop - start
    report_safe(0.0, progress_total=(0, total))
    for completed, index in enumerate(range(start, stop), start=1):
        record: CompletionRecord = source.records[index]
        candidates: tuple[CandidateView, ...] = load_source_candidates(source, record)
        edges: tuple[V3PairEdge, ...] = select_v3_pair_edges(candidates)
        manifest: dict[str, object] = publish_v3_shard(
            pair_root / "shards" / safe_shard_id(record.shard_id),
            edges,
            source,
            record,
            _token(task_index) + f".s{index}",
        )
        logger.info("published shard=%s counts=%s", record.shard_id, manifest["counts"])
        report_safe(100.0 * completed / total, progress_total=(completed, total))


def _report_completion_progress(completed: int, total: int) -> None:
    """Publish finalizer progress after one authenticated shard.

    Args:
        completed (int): Number of validated shards.
        total (int): Total shards expected by the source completion.

    Returns:
        None.
    """
    report_safe(100.0 * completed / total, progress_total=(completed, total))


def _parser() -> argparse.ArgumentParser:
    """Build the v3 worker/finalizer parser.

    Returns:
        argparse.ArgumentParser: Strict command parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("worker", "finalize"))
    parser.add_argument("--source-completion", type=Path, required=True)
    parser.add_argument("--source-file-sha256", required=True)
    parser.add_argument("--pair-root", type=Path, required=True)
    parser.add_argument("--log-directory", type=Path, required=True)
    parser.add_argument("--shards-per-task", type=int, default=40)
    parser.add_argument("--task-index", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one v3 materializer or the finalizer.

    Args:
        argv (Sequence[str] | None): Optional explicit CLI arguments.

    Returns:
        int: Zero after successful publication.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    source_path: Path = Path(args.source_completion)
    if sha256_file(source_path) != str(args.source_file_sha256):
        raise ValueError("source completion file digest differs")
    source: CompletionIndex = load_candidate_completion(source_path)
    log_directory: Path = Path(args.log_directory)
    if args.mode == "worker":
        task_index: int = _task_index(args.task_index)
        logger: logging.Logger = setup_logger(
            f"m722.v3.worker.{task_index}",
            log_directory / f"worker_{task_index:05d}.log",
            mode="a",
        )
        materialize(
            source,
            Path(args.pair_root),
            task_index,
            int(args.shards_per_task),
            logger,
        )
    else:
        logger = setup_logger(
            "m722.v3.finalize", log_directory / "finalize.log", mode="a"
        )
        report_safe(0.0, progress_total=(0, 1))
        completion: dict[str, object] = publish_v3_completion(
            Path(args.pair_root) / "completion.json",
            source,
            Path(args.pair_root) / "shards",
            _token(0),
            progress_callback=_report_completion_progress,
        )
        logger.info("published v3 completion counts=%s", completion["counts"])
        report_safe(100.0, progress_total=(1, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
