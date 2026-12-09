#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Prepare context shards, build them independently, then merge packed v5 labels."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import cast

from build_labels import _parse_args, file_sha256
from m633.artifact import JsonValue
from m633.parallel_input import load_parallel_plan, load_shard_input, prepare_inputs
from m633.parallel_merge import aggregate, build_shard
from m633.source import BuildInput
from stove.logging import setup_logger
from stove.paths import logs_dir
from stove.progress import job_ref, report


def _reported_contexts(source: BuildInput, total: int) -> Iterator[dict[str, object]]:
    """Report shard progress in batches without per-row Lustre writes.

    Args:
        source (BuildInput): Authenticated local context stream.
        total (int): Expected geometry exposures in this shard.

    Yields:
        dict[str, object]: Unchanged input to the shared tensor calculations.
    """
    for completed, row in enumerate(source.contexts, start=1):
        yield row
        if completed % 128 == 0:
            report(90.0 * completed / total, progress_total=(completed, total))


def main(argv: Sequence[str] | None = None) -> int:
    """Run one stage of the source-bound prepare → workers → aggregate graph.

    Preparation accepts the existing builder's upstream/output arguments.
    Workers authenticate only their prepared shard, never the full source
    population. The aggregate publishes the existing single-file v5 contract.

    Args:
        argv (Sequence[str] | None): Explicit arguments or process CLI.

    Returns:
        int: Zero after an authenticated stage completes.
    """
    arguments: list[str] = list(sys.argv[1:] if argv is None else argv)
    action: str = arguments.pop(0)
    log_root: Path = logs_dir("M6.3.3_relevance_labels")
    log_root.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = setup_logger(
        f"m633.parallel.{action}",
        log_root / f"parallel_{action}_{job_ref()}.log",
        mode="a",
    )
    report(0.0)
    if action == "prepare":
        args: argparse.Namespace = _parse_args(arguments)
        destination: Path = args.output
        prepare_inputs(
            roster_dir=args.roster_dir,
            roster_manifest_sha256=args.roster_manifest_sha256,
            spatial_completion_path=args.spatial_completion,
            spatial_completion_file_sha256=args.spatial_completion_file_sha256,
            spatial_completion_sha256=args.spatial_completion_sha256,
            selection_completion_path=args.selection_completion,
            selection_completion_file_sha256=args.selection_completion_sha256,
            destination=destination,
            shards=32,
        )
        logger.info("prepared 32 context shards at %s", destination)
    else:
        parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--plan", type=Path, required=True)
        parser.add_argument("--output", type=Path)
        parser.add_argument("--shard-index", type=int)
        args = parser.parse_args(arguments)
        plan_path: Path = args.plan
        plan: dict[str, JsonValue] = load_parallel_plan(plan_path)
        plan_sha256: str = file_sha256(plan_path)
        if action == "worker":
            index: int = args.shard_index
            source: BuildInput
            input_path: Path
            source, input_path = load_shard_input(
                plan_path, index, expected_plan_sha256=plan_sha256
            )
            shards: list[dict[str, JsonValue]] = cast(
                list[dict[str, JsonValue]], plan["shards"]
            )
            example_ids: list[str] = cast(list[str], shards[index]["example_ids"])
            source = source._replace(
                contexts=_reported_contexts(source, len(example_ids))
            )
            build_shard(
                source,
                input_path=input_path,
                destination=plan_path.parent / "shards" / f"{index:03d}",
                plan_path=plan_path,
                plan_sha256=plan_sha256,
                shard_index=index,
            )
            logger.info("completed shard %d: %d rows", index, len(example_ids))
        elif action == "aggregate":
            manifest: dict[str, JsonValue] = aggregate(
                plan_path,
                destination=args.output,
                expected_plan_sha256=plan_sha256,
            )
            logger.info("published %s rows at %s", manifest["row_count"], args.output)
        else:
            raise ValueError(f"unknown parallel label stage: {action}")
    report(100.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
