# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Small file-logger construction helpers shared by experiments."""

from __future__ import annotations

import logging
import os
import pathlib
import re
from typing import Literal

# New experiment graphs may opt into collision-free per-allocation log files.
LOG_NAMESPACE_PATTERN: re.Pattern[str] = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def _namespaced_log_path(log_file: pathlib.Path) -> pathlib.Path:
    """Resolve an optional job/restart/process-isolated log destination.

    Args:
        log_file (pathlib.Path): Legacy caller-selected log path.

    Returns:
        pathlib.Path: Unchanged legacy path or namespaced unique path.

    Raises:
        ValueError: ``STOVE_LOG_NAMESPACE`` is not a safe path component.
    """
    namespace: str | None = os.environ.get("STOVE_LOG_NAMESPACE")
    if namespace is None:
        return log_file
    if LOG_NAMESPACE_PATTERN.fullmatch(namespace) is None:
        raise ValueError("STOVE_LOG_NAMESPACE must be one safe path component")
    job_id: str = os.environ.get("SLURM_JOB_ID", "local")
    restart: str = os.environ.get("SLURM_RESTART_COUNT", "0")
    if not job_id.isascii() or not job_id.isalnum():
        raise ValueError("SLURM_JOB_ID must be alphanumeric for namespaced logs")
    if not restart.isascii() or not restart.isdigit():
        raise ValueError("SLURM_RESTART_COUNT must be a non-negative integer")
    filename: str = (
        f"{log_file.stem}_j{job_id}_r{restart}_p{os.getpid()}{log_file.suffix}"
    )
    return log_file.parent / namespace / filename


def setup_logger(
    name: str,
    log_file: pathlib.Path,
    *,
    mode: Literal["a", "w"] = "w",
) -> logging.Logger:
    """Create a file logger, optionally isolated by launch and allocation.

    Args:
        name (str): Process-local logger name.
        log_file (pathlib.Path): Legacy destination used unchanged unless
            ``STOVE_LOG_NAMESPACE`` is set.
        mode (Literal["a", "w"]): File open mode. Defaults to the legacy
            truncating behavior; requeue-safe callers opt into ``"a"``.

    Returns:
        logging.Logger: Configured singleton logger.

    Raises:
        ValueError: The opt-in namespace or SLURM restart identity is unsafe.
    """
    logger: logging.Logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    # Guard: logging.getLogger() returns a singleton — without this check,
    # repeated calls accumulate FileHandlers, duplicating every log line and
    # truncating or duplicating earlier entries.
    if logger.handlers:
        return logger
    selected_path: pathlib.Path = _namespaced_log_path(log_file)
    selected_path.parent.mkdir(parents=True, exist_ok=True)
    handler: logging.FileHandler = logging.FileHandler(selected_path, mode=mode)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S")
    )
    logger.addHandler(handler)
    return logger
