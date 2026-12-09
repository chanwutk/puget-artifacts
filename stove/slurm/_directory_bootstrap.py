# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticated compute-side provisioning for login-read-only artifact roots."""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path
from typing import NamedTuple

from ._atomic import atomic_write_text
from ._sbatch import render_run_step, render_sbatch_header
from ._source_snapshot import SOURCE_SNAPSHOT_ROOT_ENV, SourceSnapshot
from ._submit import IndependentSubmissionResult, submit_independent_with_provenance


class DirectoryBootstrap(NamedTuple):
    """One source-bound compute-side directory provisioning job.

    Attributes:
        script (Path): Exact generated SLURM script.
        jid_manifest (Path): Durable bootstrap JID and source receipt prefix.
    """

    script: Path
    jid_manifest: Path


def render_directory_bootstrap(
    *,
    repository_root: Path,
    scratch: Path,
    source_snapshot: SourceSnapshot,
    directories: tuple[Path, ...],
    tag: str,
    namespace: str,
    qos: str = "h200_shared",
) -> DirectoryBootstrap:
    """Render a tiny authenticated job that creates external directories.

    Args:
        repository_root (Path): Clean mutable checkout used for submission.
        scratch (Path): Durable experiment-local controller directory.
        source_snapshot (SourceSnapshot): Common authenticated source snapshot.
        directories (tuple[Path, ...]): Absolute external directories to create.
        tag (str): Safe unique launch identity.
        namespace (str): Safe bootstrap-log namespace.
        qos (str): Scheduler QoS for the CPU bootstrap.

    Returns:
        DirectoryBootstrap: Generated script and its dedicated JID manifest.

    Raises:
        RuntimeError: Snapshot storage is unset or a target is inside the checkout.
        ValueError: Tag, namespace, or directory list is invalid.
    """
    if (
        re.fullmatch(r"[A-Za-z0-9_.-]+", tag) is None
        or re.fullmatch(r"[A-Za-z0-9_.-]+", namespace) is None
    ):
        raise ValueError("bootstrap tag and namespace must be safe components")
    expanded: tuple[Path, ...] = tuple(path.expanduser() for path in directories)
    if not expanded or any(not path.is_absolute() for path in expanded):
        raise ValueError("bootstrap requires absolute external directories")
    unique: tuple[Path, ...] = tuple(
        sorted({path.resolve(strict=False) for path in expanded})
    )
    resolved_repository: Path = repository_root.resolve()
    for path in unique:
        try:
            path.relative_to(resolved_repository)
        except ValueError:
            continue
        raise RuntimeError("bootstrap target cannot be inside the mutable checkout")
    snapshot_root_value: str | None = os.environ.get(SOURCE_SNAPSHOT_ROOT_ENV)
    if snapshot_root_value is None or not snapshot_root_value.strip():
        raise RuntimeError(f"{SOURCE_SNAPSHOT_ROOT_ENV} is required")
    snapshot_root: Path = Path(snapshot_root_value).expanduser()
    if not snapshot_root.is_absolute():
        raise RuntimeError(f"{SOURCE_SNAPSHOT_ROOT_ENV} must be absolute")
    bootstrap_logs: Path = (
        snapshot_root.resolve(strict=False) / "_bootstrap_logs" / namespace
    )
    if bootstrap_logs.is_symlink() or (
        bootstrap_logs.exists() and not bootstrap_logs.is_dir()
    ):
        raise RuntimeError("bootstrap log root is unsafe")
    bootstrap_logs.mkdir(parents=True, exist_ok=True)
    generated: Path = scratch / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    script: Path = generated / f"{tag}_bootstrap.gen.slurm"
    jid_manifest: Path = scratch / f"{tag}_bootstrap_jids.txt"
    header: str = render_sbatch_header(
        job_name=f"bootstrap_{tag[:20]}",
        partition="h200",
        qos=qos,
        nodes=1,
        ntasks=1,
        gres=None,
        cpus_per_task=1,
        mem="2G",
        time="00:10:00",
        output=str(bootstrap_logs / f"{tag}_%j.out"),
        error=str(bootstrap_logs / f"{tag}_%j.err"),
        trailing_lines=("#SBATCH --requeue", "#SBATCH --open-mode=append"),
    )
    mkdir_code: str = (
        "import pathlib,sys;"
        "[pathlib.Path(value).mkdir(parents=True,exist_ok=True) "
        "for value in sys.argv[1:]];"
        "from stove.progress import report;report(0.0);report(100.0)"
    )
    command: str = shlex.join(
        ["python", "-c", mkdir_code, *(str(path) for path in unique)]
    )
    run_step: str = render_run_step(
        None,
        str(source_snapshot.path),
        source_snapshot=source_snapshot,
    )
    atomic_write_text(
        script,
        f"{header}\n\nset -euo pipefail\n{run_step}\n\n{command}\n",
    )
    return DirectoryBootstrap(script, jid_manifest)


def submit_directory_bootstrap(
    bootstrap: DirectoryBootstrap,
    *,
    repository_root: Path,
) -> str:
    """Submit one bootstrap with durable source/JID provenance.

    Args:
        bootstrap (DirectoryBootstrap): Rendered bootstrap plan.
        repository_root (Path): Clean checkout used for submission validation.

    Returns:
        str: The one accepted numeric job ID.

    Raises:
        RuntimeError: Scheduler acceptance is not exactly one job.
    """
    result: IndependentSubmissionResult = submit_independent_with_provenance(
        (bootstrap.script,),
        project_root=repository_root,
        repository_root=repository_root,
        jid_manifest=bootstrap.jid_manifest,
    )
    if len(result.submissions) != 1:
        raise RuntimeError("SLURM did not accept the directory bootstrap")
    return result.submissions[0].jid


__all__: list[str] = [
    "DirectoryBootstrap",
    "render_directory_bootstrap",
    "submit_directory_bootstrap",
]
