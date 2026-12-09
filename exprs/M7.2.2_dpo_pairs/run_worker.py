#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Materialize one contiguous chunk of thin M7.2.2 pair shards."""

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
from m722.artifact.shard import (  # noqa: E402
    inspect_shard,
    publish_shard,
    sha256_file,
    ValidatedPairShard,
)
from m722.selector import (  # noqa: E402
    CandidateView,
    PairEdge,
    PairQuota,
    PairTolerances,
    select_pair_edges,
)
from m722.source import load_candidate_completion, load_source_candidates  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report_safe  # noqa: E402

# Artifact staging accepts only a deliberately small filename-safe alphabet.
_TOKEN_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def shard_indices(task_index: int, *, shard_count: int, shards_per_task: int) -> range:
    """Map one array task to a nonempty contiguous source-shard range.

    Args:
        task_index (int): Zero-based array task.
        shard_count (int): Number of source records in the completion.
        shards_per_task (int): Maximum records assigned to one task.

    Returns:
        range: Assigned half-open source-shard range.

    Raises:
        ValueError: If the contract is nonpositive or selects no shard.
    """
    if task_index < 0:
        raise ValueError("task_index must be nonnegative")
    if shard_count <= 0:
        raise ValueError("source completion must contain at least one shard")
    if shards_per_task <= 0:
        raise ValueError("shards_per_task must be positive")
    start: int = task_index * shards_per_task
    stop: int = min(start + shards_per_task, shard_count)
    if start >= shard_count:
        raise ValueError("task_index selects no source shards")
    return range(start, stop)


def default_staging_token(task_index: int) -> str:
    """Build a restart-scoped artifact staging token.

    Args:
        task_index (int): Zero-based worker task index.

    Returns:
        str: Safe token distinct across SLURM requeues.

    Raises:
        ValueError: If scheduler-provided fields contain unsafe characters.
    """
    job_id: str = os.environ.get("SLURM_JOB_ID", "local")
    restart: str = os.environ.get("SLURM_RESTART_COUNT", "0")
    token: str = f"j{job_id}.a{task_index}.r{restart}"
    if _TOKEN_RE.fullmatch(token) is None:
        raise ValueError("scheduler identity cannot form a safe staging token")
    return token


def require_safe_shard_id(shard_id: str) -> str:
    """Require one filename-safe source shard identifier.

    Args:
        shard_id (str): Untrusted identifier from the source completion.

    Returns:
        str: The validated identifier.

    Raises:
        ValueError: If the identifier could escape or complicate the output path.
    """
    if _TOKEN_RE.fullmatch(shard_id) is None:
        raise ValueError("source shard_id must be one safe path component")
    return shard_id


def validate_edge_endpoints(
    candidates: Sequence[CandidateView], edges: Sequence[PairEdge]
) -> None:
    """Prove every selected endpoint belongs to its declared context.

    Args:
        candidates (Sequence[CandidateView]): Deep-validated source endpoints.
        edges (Sequence[PairEdge]): Selector output awaiting publication.

    Returns:
        None.

    Raises:
        ValueError: If endpoint identities repeat, are missing, or are foreign
            to an edge's context.
    """
    context_by_endpoint: dict[str, str] = {}
    for candidate in candidates:
        if candidate.candidate_id in context_by_endpoint:
            raise ValueError("source candidate endpoint IDs must be unique")
        context_by_endpoint[candidate.candidate_id] = candidate.context_id
    for edge in edges:
        chosen_context: str | None = context_by_endpoint.get(edge.chosen_evaluation_id)
        rejected_context: str | None = context_by_endpoint.get(
            edge.rejected_evaluation_id
        )
        if chosen_context is None or rejected_context is None:
            raise ValueError("selected pair refers to a missing source endpoint")
        if chosen_context != edge.context_id or rejected_context != edge.context_id:
            raise ValueError("selected pair endpoint belongs to another context")


def selector_from_namespace(
    args: argparse.Namespace,
) -> tuple[PairQuota, PairTolerances]:
    """Build the complete selector contract from explicit CLI fields.

    Args:
        args (argparse.Namespace): Parsed worker arguments.

    Returns:
        tuple[PairQuota, PairTolerances]: Validated quotas and tolerances.
    """
    quota: PairQuota = PairQuota(
        near_cost_identity=int(args.near_cost_quota),
        local_pareto=int(args.local_pareto_quota),
        wide_dominance=int(args.wide_dominance_quota),
    )
    tolerances: PairTolerances = PairTolerances(
        near_cost_fraction=float(args.near_cost_fraction),
        local_cost_fraction=float(args.local_cost_fraction),
        wide_cost_fraction=float(args.wide_cost_fraction),
        wide_quality_gap=float(args.wide_quality_gap),
        quality_epsilon=float(args.quality_epsilon),
    )
    return quota, tolerances


def materialize_chunk(
    completion: CompletionIndex,
    *,
    pair_root: Path,
    indices: range,
    quota: PairQuota,
    tolerances: PairTolerances,
    staging_token: str,
    logger: logging.Logger,
) -> None:
    """Publish or authenticate every pair shard assigned to one worker.

    Existing complete bundles take the manifest-and-payload digest fast path;
    only a missing bundle causes the expensive M7.2.1 shard load.

    Args:
        completion (CompletionIndex): Parse-only authenticated M7.2.1 index.
        pair_root (Path): M7.2.2 run root containing ``shards``.
        indices (range): Contiguous assigned source-shard indices.
        quota (PairQuota): Frozen per-context pair caps.
        tolerances (PairTolerances): Frozen selector boundaries.
        staging_token (str): Restart-scoped publication token.
        logger (logging.Logger): Worker file logger.

    Returns:
        None.

    Raises:
        RuntimeError: If source or existing output lineage differs.
        ValueError: If source rows, selector output, or paths are invalid.
    """
    total: int = len(indices)
    report_safe(0.0, progress_total=(0, total))
    for completed, shard_index in enumerate(indices, start=1):
        record: CompletionRecord = completion.records[shard_index]
        shard_id: str = require_safe_shard_id(record.shard_id)
        destination: Path = pair_root / "shards" / shard_id
        if destination.exists() or destination.is_symlink():
            inspected: ValidatedPairShard = inspect_shard(
                destination,
                source_completion=completion,
                source_record=record,
                quota=quota,
                tolerances=tolerances,
            )
            logger.info(
                "authenticated existing shard index=%d id=%s pairs=%d sha256=%s",
                shard_index,
                record.shard_id,
                inspected.manifest.pair_count,
                inspected.manifest.payload_sha256,
            )
        else:
            candidates: tuple[CandidateView, ...] = load_source_candidates(
                completion, record
            )
            edges: tuple[PairEdge, ...] = select_pair_edges(
                candidates,
                quota=quota,
                tolerances=tolerances,
            )
            validate_edge_endpoints(candidates, edges)
            published: ValidatedPairShard = publish_shard(
                destination,
                edges,
                source_completion=completion,
                source_record=record,
                quota=quota,
                tolerances=tolerances,
                staging_token=f"{staging_token}.s{shard_index}",
            )
            logger.info(
                "published shard index=%d id=%s pairs=%d sha256=%s",
                shard_index,
                record.shard_id,
                published.manifest.pair_count,
                published.manifest.payload_sha256,
            )
        report_safe(
            100.0 * completed / total,
            progress_total=(completed, total),
        )


def _add_selector_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the small explicit selector surface to one parser.

    Args:
        parser (argparse.ArgumentParser): Parser to extend.

    Returns:
        None.
    """
    parser.add_argument("--near-cost-quota", type=int, default=2)
    parser.add_argument("--local-pareto-quota", type=int, default=6)
    parser.add_argument("--wide-dominance-quota", type=int, default=8)
    parser.add_argument("--near-cost-fraction", type=float, default=0.025)
    parser.add_argument("--local-cost-fraction", type=float, default=0.15)
    parser.add_argument("--wide-cost-fraction", type=float, default=0.25)
    parser.add_argument("--wide-quality-gap", type=float, default=0.50)
    parser.add_argument("--quality-epsilon", type=float, default=1e-8)


def _parser() -> argparse.ArgumentParser:
    """Build the strict worker parser.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-completion", type=Path, required=True)
    parser.add_argument("--expected-source-completion-file-sha256", required=True)
    parser.add_argument("--pair-root", type=Path, required=True)
    parser.add_argument("--shards-per-task", type=int, default=40)
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--log-directory", type=Path, required=True)
    parser.add_argument("--staging-token")
    _add_selector_arguments(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Authenticate inputs and materialize one explicit or array-selected chunk.

    Args:
        argv (Sequence[str] | None): Explicit test arguments or process arguments.

    Returns:
        int: Zero after all assigned shards are complete.

    Raises:
        ValueError: If source identity, task selection, or output paths differ.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    source_path: Path = Path(args.source_completion)
    expected_sha256: str = str(args.expected_source_completion_file_sha256)
    observed_sha256: str = sha256_file(source_path)
    if observed_sha256 != expected_sha256:
        raise ValueError("M7.2.1 completion file SHA-256 differs")
    completion: CompletionIndex = load_candidate_completion(source_path)

    explicit_task: int | None = args.task_index
    array_task: str = os.environ.get("SLURM_ARRAY_TASK_ID", "")
    if explicit_task is None:
        if not array_task.isdigit():
            raise ValueError("--task-index or numeric SLURM_ARRAY_TASK_ID is required")
        task_index: int = int(array_task)
    else:
        if array_task and array_task != str(explicit_task):
            raise ValueError("--task-index differs from SLURM_ARRAY_TASK_ID")
        task_index = int(explicit_task)
    indices: range = shard_indices(
        task_index,
        shard_count=len(completion.records),
        shards_per_task=int(args.shards_per_task),
    )
    log_directory: Path = Path(args.log_directory)
    log_file: Path = log_directory / f"worker_{task_index:05d}.log"
    logger: logging.Logger = setup_logger(
        f"m722.worker.{task_index}", log_file, mode="a"
    )
    quota: PairQuota
    tolerances: PairTolerances
    quota, tolerances = selector_from_namespace(args)
    staging_token: str = (
        str(args.staging_token)
        if args.staging_token is not None
        else default_staging_token(task_index)
    )
    materialize_chunk(
        completion,
        pair_root=Path(args.pair_root),
        indices=indices,
        quota=quota,
        tolerances=tolerances,
        staging_token=staging_token,
        logger=logger,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
