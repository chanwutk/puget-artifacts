#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Publish the digest-only completion index for one M7.2.2 pair run."""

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

from m721.artifact.completion import CompletionIndex  # noqa: E402
from m722.artifact.completion import (  # noqa: E402
    PairCompletionIndex,
    publish_completion,
    validate_completion,
)
from m722.artifact.shard import sha256_file  # noqa: E402
from m722.source import load_candidate_completion  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report_safe  # noqa: E402

# Completion publication accepts this conservative filename-safe token shape.
_TOKEN_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _default_staging_token() -> str:
    """Build a safe restart-scoped finalizer token.

    Returns:
        str: Safe token distinct across SLURM requeues.

    Raises:
        ValueError: If scheduler-provided fields contain unsafe characters.
    """
    job_id: str = os.environ.get("SLURM_JOB_ID", "local")
    restart: str = os.environ.get("SLURM_RESTART_COUNT", "0")
    token: str = f"j{job_id}.r{restart}"
    if _TOKEN_RE.fullmatch(token) is None:
        raise ValueError("scheduler identity cannot form a safe staging token")
    return token


def _parser() -> argparse.ArgumentParser:
    """Build the strict digest-finalizer parser.

    Returns:
        argparse.ArgumentParser: Configured parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-completion", type=Path, required=True)
    parser.add_argument("--expected-source-completion-file-sha256", required=True)
    parser.add_argument("--expected-selector-sha256", required=True)
    parser.add_argument("--pair-root", type=Path, required=True)
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--staging-token")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Authenticate lineage and publish or validate ``completion.json``.

    Args:
        argv (Sequence[str] | None): Explicit test arguments or process arguments.

    Returns:
        int: Zero after the completion is durable and validated.

    Raises:
        ValueError: If source bytes or pair-shard coverage differ.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    logger: logging.Logger = setup_logger(
        "m722.finalize", Path(args.log_file), mode="a"
    )
    report_safe(0.0, progress_total=(0, 1))
    source_path: Path = Path(args.source_completion)
    expected_sha256: str = str(args.expected_source_completion_file_sha256)
    if sha256_file(source_path) != expected_sha256:
        raise ValueError("M7.2.1 completion file SHA-256 differs")
    source: CompletionIndex = load_candidate_completion(source_path)
    pair_root: Path = Path(args.pair_root)
    staging_token: str = (
        str(args.staging_token)
        if args.staging_token is not None
        else _default_staging_token()
    )
    completion_path: Path = pair_root / "completion.json"
    if completion_path.exists() or completion_path.is_symlink():
        # A successfully published completion is immutable. Requeues only need
        # to authenticate that compact index against the exact M7.2.1 input.
        completion: PairCompletionIndex = validate_completion(
            completion_path,
            source_completion=source,
            expected_selector_sha256=str(args.expected_selector_sha256),
        )
    else:
        completion = publish_completion(
            completion_path,
            source_completion=source,
            shard_directory=pair_root / "shards",
            staging_token=staging_token,
            expected_selector_sha256=str(args.expected_selector_sha256),
        )
    logger.info(
        "pair completion ready path=%s shards=%d pairs=%s sha256=%s",
        completion.path,
        len(completion.records),
        completion.counts["pairs"],
        completion.completion_sha256,
    )
    report_safe(100.0, progress_total=(1, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
