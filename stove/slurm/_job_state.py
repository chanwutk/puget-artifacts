# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Small read-only SLURM state classifier for experiment watchers."""

from __future__ import annotations

import subprocess
from typing import Literal, TypeAlias

JobState: TypeAlias = Literal["active", "terminal", "unknown"]

_TERMINAL: frozenset[str] = frozenset(
    {
        "BOOT_FAIL",
        "CANCELLED",
        "COMPLETED",
        "DEADLINE",
        "FAILED",
        "OUT_OF_MEMORY",
        "REVOKED",
        "TIMEOUT",
    }
)


def job_state(job_id: str) -> JobState:
    """Classify one accepted job without changing scheduler state.

    Args:
        job_id (str): Numeric SLURM job ID.

    Returns:
        JobState: Active, terminal, or temporarily unknown.
    """
    queued: subprocess.CompletedProcess[str] = subprocess.run(
        ["squeue", "--jobs", job_id, "--noheader", "--format", "%T"],
        capture_output=True,
        text=True,
        check=False,
    )
    if queued.returncode == 0 and queued.stdout.strip():
        return "active"
    accounted: subprocess.CompletedProcess[str] = subprocess.run(
        ["sacct", "-n", "-X", "-j", job_id, "--format", "State", "--parsable2"],
        capture_output=True,
        text=True,
        check=False,
    )
    if accounted.returncode != 0:
        return "unknown"
    states: tuple[str, ...] = tuple(
        line.split("|", 1)[0].strip().upper().split()[0].split("+")[0]
        for line in accounted.stdout.splitlines()
        if line.strip()
    )
    if states and all(state in _TERMINAL for state in states):
        return "terminal"
    return "active" if states else "unknown"
