# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared exact-once child-job registration for M6.3.5 and M6.3.6."""

from __future__ import annotations

import logging
from pathlib import Path

from stove.slurm import job_state, JobState, source_submission_receipt_path


def registered_job_state(jid_manifest: Path) -> JobState | None:
    """Return the latest registered job's state or ``None`` before submission.

    Args:
        jid_manifest (Path): Child JID manifest, including monitor-appended retries.

    Returns:
        JobState | None: Scheduler state, or ``None`` when unregistered.

    Raises:
        RuntimeError: Bookkeeping is partial or contains empty/nonnumeric JIDs.
    """
    receipt: Path = source_submission_receipt_path(jid_manifest)
    if not jid_manifest.exists() and not receipt.exists():
        return None
    if not jid_manifest.is_file() or not receipt.is_file():
        raise RuntimeError(f"partial child-job bookkeeping: {jid_manifest}")
    job_ids: list[str] = jid_manifest.read_text(encoding="utf-8").split()
    if not job_ids or any(not job_id.isdigit() for job_id in job_ids):
        raise RuntimeError(f"child-job manifest is malformed: {jid_manifest}")
    # The canonical monitor appends retry history to the original manifest.
    return job_state(job_ids[-1])


def next_job_attempt(control_root: Path, epoch: int) -> Path | None:
    """Submit once, follow manual retries, and log terminal children.

    Child failures require manual classification: a terminal scheduler state
    alone cannot distinguish retryable host OOM from CUDA OOM or a code bug.
    Requeue still resumes the same accepted job; it does not submit another.

    Args:
        control_root (Path): Durable controller bookkeeping directory.
        epoch (int): Ready epoch; zero is the initial model.

    Returns:
        Path | None: Initial manifest before submission, or ``None`` when the
            latest accepted attempt is active, unknown, or needs classification.

    Raises:
        RuntimeError: Submission bookkeeping is incomplete or malformed.
        ValueError: An existing attempt filename has a nonnumeric attempt.
    """
    manifest: Path = control_root / f"epoch_{epoch:03d}.attempt_00.jids.txt"
    manifests: set[Path] = set(
        control_root.glob(f"epoch_{epoch:03d}.attempt_*.jids.txt")
    )
    # A receipt-only retry is partial bookkeeping, not permission to submit.
    manifests.update(
        receipt.with_name(receipt.name.removesuffix(".source.json"))
        for receipt in control_root.glob(
            f"epoch_{epoch:03d}.attempt_*.jids.txt.source.json"
        )
    )
    manifest = max(
        manifests,
        key=lambda path: int(path.name.split(".")[1].removeprefix("attempt_")),
        default=manifest,
    )
    state: JobState | None = registered_job_state(manifest)
    if state == "terminal":
        job_id: str = manifest.read_text(encoding="utf-8").split()[-1]
        logging.getLogger(__name__).error(
            f"epoch {epoch} child jid={job_id} state={state} has no result; "
            f"manual failure classification required ({manifest})"
        )
    return manifest if state is None else None
