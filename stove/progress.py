# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Write a SLURM job's work-progress percentage to a login-visible file.

Every SLURM job reports percent-complete so its progress is pollable from the
login node without parsing logs. The file lives at
``$STOVE_ARTIFACTS/_progress/<jobref>.progress`` and holds a single
number with two decimals (e.g. ``42.00``), atomically overwritten each update.
Callers may also publish an exact completed/total count to the companion file
``<jobref>.progress.count``.

``<jobref>`` mirrors the SLURM log-name patterns so a progress file correlates
1:1 with its ``%j`` / ``%A_%a`` log:

    * plain job  -> ``<SLURM_JOB_ID>``
    * array task -> ``<SLURM_ARRAY_JOB_ID>_<SLURM_ARRAY_TASK_ID>``
    * add ``.s<id>`` for a job with >1 reporting worker -- either an srun
      step (``SLURM_STEP_ID``) or, for workers launched as plain background
      shells inside one allocation, ``$STOVE_PROGRESS_SUFFIX``.

Only the main (rank 0) process writes, so the N ranks of a distributed job do
not race on the same file.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from stove.paths import progress_dir

# Module logger, not a `setup_logger` file handler: this is a library called
# from inside jobs that have already configured their own logging, so the
# warning should land in the caller's log rather than open a second file.
_logger: logging.Logger = logging.getLogger(__name__)

# Failure signatures already warned about, so a broken progress write does not
# emit thousands of identical lines. `report_safe` runs once per training step
# and once per validation row -- an un-deduped warning would bury the real log.
_warned_signatures: set[str] = set()


def _is_main_rank() -> bool:
    """Return whether this process is rank 0 (treating an unset rank as main).

    Checks the common distributed-launcher rank vars; any of them set to a
    non-zero value marks a worker rank that must stay silent.

    Returns:
        bool: True on rank 0 (or when no rank var is set).
    """
    for var in ("RANK", "LOCAL_RANK", "SLURM_PROCID"):
        value: str = os.environ.get(var, "").strip()
        if value and value != "0":
            return False
    return True


def job_ref(include_step: bool = False) -> str:
    """Return this job's ``<jobref>`` from its SLURM environment.

    ``$STOVE_PROGRESS_SUFFIX`` is honoured unconditionally, without needing
    ``include_step``. It exists for jobs that pack several independent workers
    into ONE allocation as plain background shells -- the benchmark sweep's
    ``--slices-per-job`` packing does this. Those workers share every SLURM
    variable, so they would all derive the same ref and race on one file, each
    overwriting the others with its own unrelated percentage. They cannot use
    ``SLURM_STEP_ID`` either, since they are not srun steps. Setting the suffix
    per worker restores one writer per file.

    Args:
        include_step (bool): Also append ``.s<SLURM_STEP_ID>`` when that is set
            — for a job with multiple reporting srun steps. Defaults to False.

    Returns:
        str: ``<A>_<a>`` for an array task, else ``<SLURM_JOB_ID>`` (``local``
            when unset, e.g. an interactive run), plus a ``.s<id>`` suffix when
            one applies.
    """
    array_job: str = os.environ.get("SLURM_ARRAY_JOB_ID", "").strip()
    array_task: str = os.environ.get("SLURM_ARRAY_TASK_ID", "").strip()
    if array_job and array_task:
        ref: str = f"{array_job}_{array_task}"
    else:
        ref = os.environ.get("SLURM_JOB_ID", "").strip() or "local"
    suffix: str = os.environ.get("STOVE_PROGRESS_SUFFIX", "").strip()
    if suffix:
        return f"{ref}.s{suffix}"
    if include_step:
        step: str = os.environ.get("SLURM_STEP_ID", "").strip()
        if step:
            ref = f"{ref}.s{step}"
    return ref


def progress_path(include_step: bool = False) -> Path:
    """Return this job's progress-file path (does not mkdir).

    Args:
        include_step (bool): See :func:`job_ref`.

    Returns:
        Path: ``$STOVE_ARTIFACTS/_progress/<jobref>.progress``.
    """
    return progress_dir() / f"{job_ref(include_step)}.progress"


def report(
    pct: float,
    include_step: bool = False,
    progress_total: tuple[int, int] | None = None,
) -> None:
    """Atomically write ``pct`` (clamped to [0, 100], 2 decimals) for this job.

    No-op on non-main ranks so distributed ranks do not race. Writes a sibling
    ``*.tmp`` then ``os.replace`` so a reader never sees a partially written
    file, and overwrites (not appends) so a ``cat`` always shows the current %.
    When ``progress_total`` is supplied, its exact values are written as
    ``<progress>/<total>`` to ``<jobref>.progress.count`` using the same atomic
    replacement pattern.

    Args:
        pct (float): Percent complete; clamped into ``[0, 100]``.
        include_step (bool): Disambiguate multiple srun steps (see job_ref).
        progress_total (tuple[int, int] | None): Optional exact completed and
            total counts. Both must be non-negative and progress cannot exceed
            total. Defaults to None.

    Returns:
        None.

    Raises:
        ValueError: Either count is negative or progress exceeds total.
    """
    if not _is_main_rank():
        return
    progress: int
    total: int
    if progress_total is not None:
        progress, total = progress_total
        if progress < 0 or total < 0 or progress > total:
            raise ValueError(
                "progress_total must satisfy 0 <= progress <= total; "
                f"got ({progress}, {total})"
            )

    path: Path = progress_path(include_step)
    path.parent.mkdir(parents=True, exist_ok=True)
    value: float = min(100.0, max(0.0, float(pct)))
    tmp: Path = path.with_name(path.name + ".tmp")
    tmp.write_text(f"{value:.2f}")
    os.replace(tmp, path)  # atomic on the same filesystem

    if progress_total is None:
        return
    count_path: Path = path.with_name(path.name + ".count")
    count_tmp: Path = count_path.with_name(count_path.name + ".tmp")
    count_tmp.write_text(f"{progress}/{total}")
    os.replace(count_tmp, count_path)


def _warn_once(exc: BaseException) -> None:
    """Log a progress-write failure the first time each distinct one is seen.

    Deduplicated by ``(type, message)`` rather than logged every call: a failing
    progress write usually fails identically on every step, and this is called
    once per training step / validation row, so an un-deduped warning would
    drown the log it is meant to appear in. The first occurrence carries the
    jobref and the exception, which is what makes it diagnosable.

    The logging call is itself wrapped: a broken handler must not defeat the
    whole point of :func:`report_safe`.

    Args:
        exc (BaseException): The exception raised by :func:`report`.

    Returns:
        None.
    """
    try:
        signature: str = f"{type(exc).__name__}: {exc}"
        if signature in _warned_signatures:
            return
        _warned_signatures.add(signature)
        # job_ref() reads only env vars, so it cannot raise the way a path
        # helper can -- but it is inside the try regardless, on principle.
        _logger.warning(
            "progress report failed for jobref %r (%s); continuing without "
            "progress telemetry. Further identical failures are suppressed.",
            job_ref(),
            signature,
        )
    except Exception:  # noqa: BLE001 - even the warning must not fail the job
        pass


def report_safe(
    pct: float,
    include_step: bool = False,
    progress_total: tuple[int, int] | None = None,
) -> None:
    """:func:`report`, but it can never fail the job. Use this from job code.

    Progress is **telemetry**, not a result. A 24-hour training run must not die
    because a percentage could not be written, and there are several real ways
    for that to happen:

    * ``$STOVE_ARTIFACTS`` unset -> ``progress_dir()`` raises ``RuntimeError``
      (local runs, tests);
    * the filesystem is full -> ``ENOSPC`` on the write;
    * a caller passes a malformed ``progress_total`` -> ``ValueError``.

    Every one of those is a reason to lose a progress *update*, never a reason
    to lose the job's work. :func:`report` keeps raising so its contract stays
    checkable in tests and by callers who genuinely want the assertion.

    Failures are **logged, not silently dropped** -- deduplicated by
    ``(type, message)`` via :func:`_warn_once`, so a persistently broken
    progress write is diagnosable from the job log without emitting one line
    per step.

    Args:
        pct (float): Percent complete; clamped into ``[0, 100]``.
        include_step (bool): See :func:`job_ref`.
        progress_total (tuple[int, int] | None): Optional exact completed and
            total counts. Defaults to None.

    Returns:
        None.
    """
    try:
        report(pct, include_step=include_step, progress_total=progress_total)
    # `Exception`, deliberately NOT `BaseException`: widening would also swallow
    # KeyboardInterrupt and SystemExit, so a Ctrl-C or a SLURM-initiated
    # shutdown that landed during a progress write would be ignored -- turning a
    # safety wrapper into a way to miss a shutdown signal.
    except Exception as exc:  # noqa: BLE001 - telemetry must never fail the job
        _warn_once(exc)
