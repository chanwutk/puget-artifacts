#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Smoke both M6.11 V1 pooling variants, then train them sequentially.

Each child authenticates its plan and resumes its own checkpoints. This launcher
owns no scheduler state and never interrupts the allocation.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

# Children execute only the sibling entrypoint from this same source snapshot.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def main(argv: Sequence[str] | None = None) -> int:
    """Run both isolated smokes before mean and attention production training.

    Args:
        argv (Sequence[str] | None): Explicit arguments, otherwise process argv.
    Returns:
        int: First failed child status, or zero after both variants finish.
    Raises:
        OSError: A child process cannot start.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mean-plan", type=Path, required=True)
    parser.add_argument("--mean-plan-sha256", required=True)
    parser.add_argument("--attention-plan", type=Path, required=True)
    parser.add_argument("--attention-plan-sha256", required=True)
    args: argparse.Namespace = parser.parse_args(argv)
    plans: tuple[tuple[Path, str], ...] = (
        (args.mean_plan, args.mean_plan_sha256),
        (args.attention_plan, args.attention_plan_sha256),
    )
    # Replaying this loop is safe: run.py skips completed work and auto-resumes
    # unfinished training; smoke checkpoints have separate output identities.
    for smoke_steps in (2, 0):
        for plan, digest in plans:
            command: list[str] = [
                sys.executable,
                "exprs/M6.11/run.py",
                "--distributed",
                "--plan",
                str(plan),
                "--plan-sha256",
                digest,
                "--smoke-steps",
                str(smoke_steps),
            ]
            result: subprocess.CompletedProcess[bytes] = subprocess.run(
                command, cwd=REPO_ROOT, check=False
            )
            if result.returncode:
                return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
