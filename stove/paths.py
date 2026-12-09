# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Central path helpers for experiment artifacts + external resources.

All host-specific roots resolve through env vars so the same code works on
any host/user once the vars are configured (usually from ``~/.bash_profile``;
SLURM jobs inherit them via ``bash -lc``). No usernames are baked into the
source.

Env vars (all **required** — these helpers raise ``RuntimeError`` with a
setup pointer if unset, rather than silently falling back to one user's
paths):

    STOVE_ARTIFACTS        logs + results root      e.g. /path/to/artifacts
    STOVE_DATASETS         dataset mounts root      e.g. /path/to/datasets
    STOVE_CHECKPOINTS      checkpoints + HF cache   e.g. /path/to/checkpoints

Layout under ``$STOVE_ARTIFACTS``:

    <expr_name>/
        logs/
        results/

These helpers are pure path constructors — they do **not** call
``mkdir``. That keeps them usable on hosts where the dataset mounts are
read-only and any mkdir attempt fails with ``EROFS``. Callers that need the
directory to exist (i.e. code running on a compute node about to write a
file) should mkdir explicitly:

    out = results_dir("M6.11") / "example"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(...)
"""

import os
from pathlib import Path


def _require_env(var: str, example: str) -> str:
    """Return ``$var`` (stripped), or raise with a setup pointer if unset.

    Args:
        var: environment variable name.
        example: an illustrative value for the error message.
    """
    val = os.environ.get(var, "").strip()
    if not val:
        raise RuntimeError(
            f"${var} is not set. Export it from ~/.bash_profile, e.g.:\n"
            f"    export {var}={example}\n"
            f"See README.md for details."
        )
    return val


def artifacts_root() -> Path:
    """Return the directory pointed to by ``$STOVE_ARTIFACTS``."""
    return Path(_require_env("STOVE_ARTIFACTS", "/path/to/artifacts"))


def datasets_root() -> Path:
    """Return ``$STOVE_DATASETS`` — root of the dataset mounts.

    Datasets live under it (e.g. ``datasets_root() / "videomme"``,
    ``datasets_root() / "hlvid"``).
    """
    return Path(_require_env("STOVE_DATASETS", "/path/to/datasets"))


def checkpoints_root() -> Path:
    """Return ``$STOVE_CHECKPOINTS`` — root of model checkpoints + HF cache.

    E.g. ``checkpoints_root() / "hf_cache"`` (HF_HOME),
    ``checkpoints_root() / "m18_pruner" / ...`` (trained pruner checkpoints).
    """
    return Path(_require_env("STOVE_CHECKPOINTS", "/path/to/checkpoints"))


def expr_dir(expr_name: str) -> Path:
    """Return ``$STOVE_ARTIFACTS/<expr_name>/`` (does not mkdir)."""
    return artifacts_root() / expr_name


def logs_dir(expr_name: str) -> Path:
    """Return ``$STOVE_ARTIFACTS/<expr_name>/logs/`` (does not mkdir)."""
    return expr_dir(expr_name) / "logs"


def results_dir(expr_name: str) -> Path:
    """Return ``$STOVE_ARTIFACTS/<expr_name>/results/`` (does not mkdir)."""
    return expr_dir(expr_name) / "results"


def progress_dir() -> Path:
    """Return ``$STOVE_ARTIFACTS/_progress/`` — SLURM job progress files.

    Flat (not per-experiment), login-visible directory where every SLURM job
    writes its percent-complete so progress is pollable by job id alone, without
    parsing logs. See ``stove.progress``.
    Does not mkdir (the compute-node writer creates it).
    """
    return artifacts_root() / "_progress"
