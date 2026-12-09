# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Submit authenticated SLURM script bytes and persist durable provenance.

Generated ``.gen.slurm`` paths are mutable coordination files. This module
captures one path exactly once, authenticates and hashes those in-memory
bytes, then submits a private mode-0600 copy so ``sbatch`` cannot reopen a
different payload. It also centralizes JID parsing and atomic monitor-facing
JID/source-receipt writes.

No ``stove.paths``, torch, or GPU dependency is imported, so these helpers run
on an HPC login node without allocating a GPU.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import shlex
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

from stove.slurm._atomic import atomic_write_text
from stove.slurm._sbatch import (
    _split_sbatch_option_boundary,
    SBATCH_VALUE_FREE_OPTIONS,
    UNSAFE_PREEXEC_ENVIRONMENT_VARIABLES,
    validate_sbatch_options,
    validate_source_bound_script,
)
from stove.slurm._source_snapshot import (
    require_authenticated_source_script_bytes,
    source_snapshot_provenance,
    SourceSnapshot,
    SourceSnapshotError,
    verify_source_snapshot,
)

# Suffix appended to a monitor's JID-manifest filename for source provenance.
SUBMISSION_SOURCE_RECEIPT_SUFFIX: str = ".source.json"
# Persistent advisory lock serialized around one manifest/receipt transaction.
_SUBMISSION_BOOKKEEPING_LOCK_SUFFIX: str = ".submit.lock"
# Resource options whose effective values determine whether a job needs GPUs.
_GPU_REQUEST_OPTIONS: frozenset[str] = frozenset(
    {
        "--gres",
        "--gpus",
        "--gpus-per-node",
        "--gpus-per-socket",
        "--gpus-per-task",
        "--tres-per-task",
    }
)
# Short spellings accepted by sbatch without a following value.
_SBATCH_SHORT_FLAGS: frozenset[str] = frozenset(
    {"-H", "-k", "-O", "-Q", "-s", "-v", "-W"}
)

# Failure diagnostics belong in the caller's configured log stream. Accepted
# JIDs are written to stdout below because this module serves CLI emitters whose
# logging may be intentionally unconfigured.
logger: logging.Logger = logging.getLogger(__name__)


class ScriptIdentity(NamedTuple):
    """Digest captured immediately before submitting one generated script.

    Attributes:
        script (str): Repository-relative path when possible, else absolute.
        script_sha256 (str): SHA-256 of the exact bytes about to be submitted.
    """

    script: str
    script_sha256: str


class SubmittedScript(NamedTuple):
    """One accepted job bound to its exact submitted script bytes.

    Attributes:
        jid (str): Scheduler-assigned job ID.
        script (str): Repository-relative path when possible, else absolute.
        script_sha256 (str): SHA-256 of bytes copied into ``sbatch`` input.
    """

    jid: str
    script: str
    script_sha256: str


class AuthenticatedSbatchRun(NamedTuple):
    """Raw scheduler result plus exact submitted-byte provenance.

    Attributes:
        process (subprocess.CompletedProcess[str]): Unmodified scheduler result.
        script_identity (ScriptIdentity): Original portable path and digest of
            the exact bytes copied to the private submission file.
        source_snapshot (SourceSnapshot): Snapshot authenticated from those
            exact script bytes.
    """

    process: subprocess.CompletedProcess[str]
    script_identity: ScriptIdentity
    source_snapshot: SourceSnapshot


class AuthenticatedScriptBatch(NamedTuple):
    """One fully verified snapshot and frozen generated-script identities.

    Attributes:
        source_snapshot (SourceSnapshot): Common fully verified source tree.
        script_identities (tuple[ScriptIdentity, ...]): Ordered path/digest
            records for the exact script bytes checked during preflight.
    """

    source_snapshot: SourceSnapshot
    script_identities: tuple[ScriptIdentity, ...]


class IndependentSubmissionResult(NamedTuple):
    """Independent submissions plus their common authenticated source.

    Attributes:
        source_snapshot (SourceSnapshot): Common fully verified source tree.
        submissions (tuple[SubmittedScript, ...]): Successfully accepted jobs
            in caller-provided order, excluding definitive rejections.
    """

    source_snapshot: SourceSnapshot
    submissions: tuple[SubmittedScript, ...]


class SbatchRejectedError(RuntimeError):
    """Raised when ``sbatch`` definitively rejects a submission.

    Attributes:
        returncode (int): Nonzero scheduler exit status.
        stdout (str): Exact scheduler standard output.
        stderr (str): Exact scheduler standard error.
    """

    def __init__(self, process: subprocess.CompletedProcess[str]) -> None:
        """Build an error retaining the scheduler response.

        Args:
            process (subprocess.CompletedProcess[str]): Failed scheduler call.

        Returns:
            None.
        """
        self.returncode: int = process.returncode
        self.stdout: str = process.stdout
        self.stderr: str = process.stderr
        detail: str = self.stderr.strip() or self.stdout.strip()
        super().__init__(detail or f"sbatch exited {self.returncode}")


class SbatchJobIdError(RuntimeError):
    """Raised when a successful parsable submission has no recognizable JID."""


def source_submission_receipt_path(jid_manifest: Path) -> Path:
    """Return the source-provenance receipt beside a JID manifest.

    Args:
        jid_manifest (Path): Monitor-facing JID manifest path.

    Returns:
        Path: Sibling receipt path reserved for that manifest.
    """
    return jid_manifest.with_name(jid_manifest.name + SUBMISSION_SOURCE_RECEIPT_SUFFIX)


@contextmanager
def submission_bookkeeping_lock(jid_manifest: Path) -> Iterator[None]:
    """Serialize submit/retry decisions for one monitor manifest.

    The lock file deliberately remains on disk: unlinking a held lock would
    permit another process to lock a different inode at the same pathname.

    Args:
        jid_manifest (Path): Monitor-facing JID manifest being coordinated.

    Yields:
        None: While this process exclusively owns the bookkeeping transaction.

    Raises:
        OSError: The sibling lock cannot be opened or locked.
    """
    lock_path: Path = jid_manifest.with_name(
        jid_manifest.name + _SUBMISSION_BOOKKEEPING_LOCK_SUFFIX
    )
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _unlink_receipt_if_unchanged(
    receipt: Path,
    *,
    expected_identity: tuple[int, int],
) -> None:
    """Remove only the intent receipt inode created by this submission.

    Args:
        receipt (Path): Intent receipt path to clean after definitive failures.
        expected_identity (tuple[int, int]): Original device and inode pair.

    Returns:
        None.

    Raises:
        OSError: An existing matching receipt cannot be inspected or removed.
    """
    try:
        metadata: os.stat_result = receipt.stat(follow_symlinks=False)
    except FileNotFoundError:
        return
    if (metadata.st_dev, metadata.st_ino) != expected_identity:
        return
    receipt.unlink(missing_ok=True)


def capture_script_identity(script: Path, *, repository_root: Path) -> ScriptIdentity:
    """Hash a generated script and make its path portable when possible.

    Args:
        script (Path): Exact generated script about to be submitted.
        repository_root (Path): Repository root for relative-path rendering.

    Returns:
        ScriptIdentity: Portable path and SHA-256 of exact script bytes.

    Raises:
        OSError: The script cannot be read.
    """
    resolved_script: Path = script.expanduser().resolve()
    script_bytes: bytes = resolved_script.read_bytes()
    return _script_identity_from_bytes(
        resolved_script,
        script_bytes,
        repository_root=repository_root,
    )


def _script_identity_from_bytes(
    script: Path,
    script_bytes: bytes,
    *,
    repository_root: Path,
) -> ScriptIdentity:
    """Build portable provenance for one already-captured script payload.

    Args:
        script (Path): Resolved original generated-script path.
        script_bytes (bytes): Exact captured script payload.
        repository_root (Path): Repository root for relative-path rendering.

    Returns:
        ScriptIdentity: Portable original path and payload SHA-256.
    """
    resolved_root: Path = repository_root.expanduser().resolve()
    try:
        portable: str = script.relative_to(resolved_root).as_posix()
    except ValueError:
        portable = str(script)
    return ScriptIdentity(portable, sha256(script_bytes).hexdigest())


def _decode_script_text(script_bytes: bytes, *, script: Path) -> str:
    """Decode captured script bytes with the public authentication error type.

    Args:
        script_bytes (bytes): Exact captured generated-script payload.
        script (Path): Resolved original path used in diagnostics.

    Returns:
        str: UTF-8 script text.

    Raises:
        SourceSnapshotError: The captured payload is not valid UTF-8.
    """
    try:
        return script_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise SourceSnapshotError(
            f"generated SLURM script is not UTF-8: {script}"
        ) from error


def preflight_authenticated_scripts(
    scripts: Sequence[Path],
    *,
    repository_root: Path,
) -> AuthenticatedScriptBatch:
    """Freeze script digests and fully verify their one common source tree.

    Every mutable generated-script path is read once during preflight. The
    resulting digests are passed back into exact submission, which fails if a
    path changes between this all-or-nothing check and its scheduler call.

    Args:
        scripts (Sequence[Path]): Complete ordered submission batch.
        repository_root (Path): Mutable checkout forbidden by each script.

    Returns:
        AuthenticatedScriptBatch: Fully verified source and ordered frozen
            script identities.

    Raises:
        OSError: A generated script cannot be read.
        SourceSnapshotError: Scripts are empty, structurally unsafe, bind
            multiple snapshots, or their common source fails full verification.
    """
    if not scripts:
        raise SourceSnapshotError("at least one SLURM script is required")
    snapshots: list[SourceSnapshot] = []
    identities: list[ScriptIdentity] = []
    for script in scripts:
        resolved_script: Path = script.expanduser().resolve()
        script_bytes: bytes = resolved_script.read_bytes()
        snapshot: SourceSnapshot = require_authenticated_source_script_bytes(
            script_bytes,
            script=str(resolved_script),
            verify_contents=False,
        )
        script_text: str = _decode_script_text(
            script_bytes,
            script=resolved_script,
        )
        validate_source_bound_script(
            script_text,
            source_snapshot=snapshot,
            repository_root=repository_root,
            script=str(resolved_script),
        )
        snapshots.append(snapshot)
        identities.append(
            _script_identity_from_bytes(
                resolved_script,
                script_bytes,
                repository_root=repository_root,
            )
        )
    first_snapshot: SourceSnapshot = snapshots[0]
    if any(
        snapshot.path != first_snapshot.path
        or snapshot.manifest_sha256 != first_snapshot.manifest_sha256
        for snapshot in snapshots[1:]
    ):
        raise SourceSnapshotError(
            "one submission batch cannot mix multiple source snapshots"
        )
    verified_snapshot: SourceSnapshot = verify_source_snapshot(
        first_snapshot.path,
        expected_manifest_sha256=first_snapshot.manifest_sha256,
        verify_contents=True,
    )
    return AuthenticatedScriptBatch(verified_snapshot, tuple(identities))


def _sanitized_sbatch_environment() -> dict[str, str]:
    """Return the scheduler environment without implicit code-injection hooks.

    ``sbatch`` exports its own environment by default and also interprets
    ``SBATCH_*`` variables as command-line options.  ``SLURM_*`` variables can
    also alter client behavior (for example ``SLURM_CONF`` and
    ``SLURM_EXPORT_ENV``) or leak state from an enclosing allocation. Removing
    both scheduler namespaces and interpreter hooks makes the explicit,
    validated argument vector the sole scheduler configuration. An independent
    job also must not inherit its submitter's ``STOVE_PROGRESS_SUFFIX``: that
    suffix identifies work inside the parent allocation, not the new job.

    Returns:
        dict[str, str]: Current environment minus unsafe interpreter and
            scheduler-control variables and the parent progress suffix.
    """
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("SBATCH_")
        and not key.startswith("SLURM_")
        and key != "STOVE_PROGRESS_SUFFIX"
        and key not in UNSAFE_PREEXEC_ENVIRONMENT_VARIABLES
    }


def _gpu_request_values(options: Sequence[str], requests: dict[str, str]) -> None:
    """Apply one ordered scheduler option list to effective GPU requests.

    Args:
        options (Sequence[str]): One active directive or validated CLI options.
        requests (dict[str, str]): Last value per GPU option, updated in place.

    Returns:
        None.

    Raises:
        SourceSnapshotError: A value boundary or GPU spelling is ambiguous.
    """
    index: int = 0
    while index < len(options):
        option: str = options[index]
        if option == "hetjob" or option == ":":
            raise SourceSnapshotError(
                "cannot determine CPU-only QoS for a heterogeneous job"
            )
        if option in SBATCH_VALUE_FREE_OPTIONS or option in _SBATCH_SHORT_FLAGS:
            index += 1
            continue
        name, separator, value = option.partition("=")
        if option.startswith("-G") and not option.startswith("--"):
            name, separator, value = "--gpus", "=", option[2:]
        elif option.startswith("-") and not option.startswith("--") and len(option) > 2:
            if option[:2] in _SBATCH_SHORT_FLAGS:
                raise SourceSnapshotError(
                    f"separate bundled scheduler flags: {option!r}"
                )
            # Other attached short-option values cannot request GPUs.
            index += 1
            continue
        if not separator or not value:
            index += 1
            if index >= len(options) or options[index].startswith("-"):
                raise SourceSnapshotError(
                    f"cannot determine CPU-only QoS from option {option!r}"
                )
            value = options[index]
        if name in _GPU_REQUEST_OPTIONS:
            requests[name] = value
        elif any(candidate.startswith(name) for candidate in _GPU_REQUEST_OPTIONS):
            raise SourceSnapshotError(
                f"use the complete GPU option spelling: {option!r}"
            )
        index += 1


def _cpu_only_sbatch_options(
    script_text: str, options: Sequence[str]
) -> tuple[str, ...]:
    """Force CPU-only jobs onto high without changing their script bytes.

    CLI resource options override same-named directives. Only directives before
    the first executable line are active in sbatch. Unknown GPU values fail
    closed rather than risking a GPU job's caller-selected QoS.

    Args:
        script_text (str): Already authenticated and structurally validated text.
        options (Sequence[str]): Already validated external scheduler options.

    Returns:
        tuple[str, ...]: Original options, plus a final high QoS override for
        zero-GPU jobs, before any terminal argument delimiter.

    Raises:
        SourceSnapshotError: An effective GPU request cannot be determined.
    """
    requests: dict[str, str] = {}
    for line in script_text.splitlines():
        stripped: str = line.lstrip()
        if stripped.startswith("#SBATCH"):
            try:
                directive: list[str] = shlex.split(
                    stripped.removeprefix("#SBATCH"), comments=True
                )
            except ValueError as error:
                raise SourceSnapshotError(
                    "cannot determine CPU-only QoS from malformed directive"
                ) from error
            _gpu_request_values(directive, requests)
        elif stripped.startswith(("#PBS", "#BSUB")):
            raise SourceSnapshotError("CPU-only QoS requires native SBATCH directives")
        elif stripped and not stripped.startswith("#"):
            break
    option_tokens, has_delimiter = _split_sbatch_option_boundary(
        tuple(options), script="CPU-only QoS"
    )
    _gpu_request_values(option_tokens, requests)
    has_gpus: bool = False
    for name, value in requests.items():
        for resource in value.split(","):
            fields: list[str] = resource.replace("=", ":").split(":")
            if name in {"--gres", "--tres-per-task"}:
                if fields[0] not in {"gpu", "gres/gpu"}:
                    continue
                # A bare resource or type requests one GPU when count is absent.
                count: str = (
                    fields[-1] if len(fields) > 1 and fields[-1].isdigit() else "1"
                )
                if len(fields) > 2 and not fields[-1].isdigit():
                    raise SourceSnapshotError(
                        f"cannot determine GPU count from {resource!r}"
                    )
            else:
                count = fields[-1]
            if not count.isascii() or not count.isdigit():
                raise SourceSnapshotError(
                    f"cannot determine GPU count from {resource!r}"
                )
            if int(count) > 0:
                has_gpus = True
    if has_gpus:
        return tuple(options)
    return (
        *option_tokens,
        "--qos=h200_high",
        *(("--",) if has_delimiter else ()),
    )


def run_authenticated_sbatch(
    script: Path,
    *,
    sbatch_options: Sequence[str] = (),
    script_arguments: Sequence[str] = (),
    project_root: str | os.PathLike[str],
    repository_root: Path,
    expected_source_snapshot: SourceSnapshot | None = None,
    expected_script_sha256: str | None = None,
    verify_contents: bool = True,
    sbatch_executable: str | os.PathLike[str] = "/usr/bin/sbatch",
) -> AuthenticatedSbatchRun:
    """Submit one authenticated, exact script payload through a private file.

    The original pathname is opened exactly once. The captured bytes are then
    authenticated, hashed for the receipt, and written into a mode-0600 file
    in a mode-0700 temporary directory. ``sbatch`` therefore cannot reopen a
    different version of the mutable generated-script pathname. Scheduler
    options are validated explicitly, while inherited ``SBATCH_*``/``SLURM_*``
    controls and interpreter preload hooks are removed from the child
    environment. CPU-only resource requests receive a final high QoS override;
    the private script bytes and caller-supplied niceness stay unchanged. The
    returned process's ``args`` records the effective scheduler arguments.

    This low-level form preserves scheduler stdout, stderr, and exit status;
    callers that require a numeric JID should use
    :func:`submit_authenticated_script`.

    Args:
        script (Path): Mutable generated-script pathname to capture once.
        sbatch_options (Sequence[str]): Arguments placed before the private
            script path, excluding the executable itself.
        script_arguments (Sequence[str]): Arguments placed after the private
            script path and exposed to the batch script as positional args.
        project_root (str | os.PathLike[str]): Scheduler subprocess cwd.
        repository_root (Path): Root used to make receipt paths portable.
        expected_source_snapshot (SourceSnapshot | None): Optional snapshot
            already fully verified for a multi-script submission.
        expected_script_sha256 (str | None): Optional receipt digest that the
            captured bytes must match before the scheduler is invoked.
        verify_contents (bool): Fully rehash the snapshot before submission.
            Set false only after :func:`preflight_authenticated_scripts` has
            fully verified the same batch and its returned digest is pinned.
        sbatch_executable (str | os.PathLike[str]): Real scheduler executable;
            defaults to ``/usr/bin/sbatch``.

    Returns:
        AuthenticatedSbatchRun: Raw process response, exact byte identity, and
            marker-authenticated source snapshot.

    Raises:
        OSError: The original or private script cannot be read or written.
        SourceSnapshotError: Options/arguments can bypass immutable source, or
            the captured bytes are not UTF-8, are unbound, or their snapshot
            marker/manifest does not authenticate.
    """
    validate_sbatch_options(
        sbatch_options,
        repository_root=repository_root,
        script=str(script),
    )
    mutable_root: str = str(repository_root.expanduser().resolve())
    live_script_arguments: list[str] = [
        argument for argument in script_arguments if mutable_root in argument
    ]
    if live_script_arguments:
        raise SourceSnapshotError(
            "SLURM script arguments reference the mutable checkout: "
            f"{script}: {live_script_arguments[0]!r}"
        )
    resolved_script: Path = script.expanduser().resolve()
    script_bytes: bytes = resolved_script.read_bytes()
    script_sha256: str = sha256(script_bytes).hexdigest()
    if expected_script_sha256 is not None:
        if re.fullmatch(r"[0-9a-f]{64}", expected_script_sha256) is None:
            raise SourceSnapshotError(
                "invalid expected SLURM script SHA-256; require 64 lowercase "
                f"hexadecimal characters: {script}"
            )
        if script_sha256 != expected_script_sha256:
            raise SourceSnapshotError(
                f"generated SLURM script digest changed before submission: {script}"
            )
    source_snapshot: SourceSnapshot = require_authenticated_source_script_bytes(
        script_bytes,
        script=str(resolved_script),
        expected_source_snapshot=expected_source_snapshot,
        verify_contents=verify_contents,
    )
    script_text: str = _decode_script_text(
        script_bytes,
        script=resolved_script,
    )
    validate_source_bound_script(
        script_text,
        source_snapshot=source_snapshot,
        repository_root=repository_root,
        script=str(resolved_script),
    )
    effective_options: tuple[str, ...] = _cpu_only_sbatch_options(
        script_text, sbatch_options
    )
    script_identity: ScriptIdentity = _script_identity_from_bytes(
        resolved_script,
        script_bytes,
        repository_root=repository_root,
    )
    with tempfile.TemporaryDirectory(prefix="stove-sbatch-") as temporary_name:
        temporary_directory: Path = Path(temporary_name)
        private_script: Path = temporary_directory / resolved_script.name
        descriptor: int = os.open(
            private_script,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        with os.fdopen(descriptor, "wb") as output:
            output.write(script_bytes)
            output.flush()
            os.fsync(output.fileno())
        command: list[str] = [
            os.fspath(sbatch_executable),
            *effective_options,
            str(private_script),
            *script_arguments,
        ]
        process: subprocess.CompletedProcess[str] = subprocess.run(
            command,
            cwd=project_root,
            env=_sanitized_sbatch_environment(),
            capture_output=True,
            text=True,
            check=False,
        )
    return AuthenticatedSbatchRun(process, script_identity, source_snapshot)


def submit_authenticated_script(
    script: Path,
    *,
    sbatch_options: Sequence[str] = (),
    script_arguments: Sequence[str] = (),
    project_root: str | os.PathLike[str],
    repository_root: Path,
    expected_source_snapshot: SourceSnapshot | None = None,
    expected_script_sha256: str | None = None,
    verify_contents: bool = True,
    sbatch_executable: str | os.PathLike[str] = "/usr/bin/sbatch",
    min_digits: int = 4,
) -> SubmittedScript:
    """Submit exact authenticated bytes and return their accepted JID/digest.

    Args:
        script (Path): Generated SLURM script to capture and submit.
        sbatch_options (Sequence[str]): Options before the script path. A
            ``--parsable`` option is inserted when absent.
        script_arguments (Sequence[str]): Positional arguments after the script.
        project_root (str | os.PathLike[str]): Scheduler subprocess cwd.
        repository_root (Path): Root used to make receipt paths portable.
        expected_source_snapshot (SourceSnapshot | None): Optional snapshot
            already fully verified for the entire submission batch.
        expected_script_sha256 (str | None): Optional receipt digest required
            for retrying an already-recorded script identity.
        verify_contents (bool): Fully verify snapshot contents unless a prior
            batch preflight froze this script and source identity.
        sbatch_executable (str | os.PathLike[str]): Real scheduler executable.
        min_digits (int): Minimum accepted numeric JID length.

    Returns:
        SubmittedScript: Scheduler JID and exact submitted-byte provenance.

    Raises:
        SbatchRejectedError: ``sbatch`` returns a nonzero exit status.
        SbatchJobIdError: Successful output contains no parseable job ID.
        OSError: Script capture or private staging fails.
        SourceSnapshotError: Script or snapshot authentication fails.
    """
    normalized_options: list[str] = list(sbatch_options)
    if not any(
        option == "--parsable" or option.startswith("--parsable=")
        for option in normalized_options
    ):
        normalized_options.insert(0, "--parsable")
    run: AuthenticatedSbatchRun = run_authenticated_sbatch(
        script,
        sbatch_options=normalized_options,
        script_arguments=script_arguments,
        project_root=project_root,
        repository_root=repository_root,
        expected_source_snapshot=expected_source_snapshot,
        expected_script_sha256=expected_script_sha256,
        verify_contents=verify_contents,
        sbatch_executable=sbatch_executable,
    )
    if run.process.returncode != 0:
        raise SbatchRejectedError(run.process)
    jid: str | None = extract_jid(run.process.stdout, min_digits=min_digits)
    if jid is None:
        raise SbatchJobIdError(f"could not parse sbatch job ID: {run.process.stdout!r}")
    return SubmittedScript(jid, *run.script_identity)


def write_source_submission_receipt(
    jid_manifest: Path,
    source_snapshot: SourceSnapshot,
    submissions: Sequence[SubmittedScript],
) -> Path:
    """Atomically record the exact source identity behind submitted job IDs.

    Args:
        jid_manifest (Path): Monitor-facing JID manifest this receipt describes.
        source_snapshot (SourceSnapshot): Authenticated submitted source tree.
        submissions (Sequence[SubmittedScript]): Accepted jobs with the exact
            pre-submit script identity, in submission order.

    Returns:
        Path: Atomic compact-JSON receipt beside ``jid_manifest``.
    """
    receipt: Path = source_submission_receipt_path(jid_manifest)
    payload: dict[str, object] = {
        "schema_version": "stove-source-submission-v1",
        "jid_manifest": jid_manifest.name,
        "submissions": [
            {
                "jid": submission.jid,
                "script": submission.script,
                "script_sha256": submission.script_sha256,
            }
            for submission in submissions
        ],
        "source_snapshot": source_snapshot_provenance(source_snapshot),
    }
    atomic_write_text(
        receipt,
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
    )
    return receipt


def extract_jid(text: str, *, min_digits: int = 4) -> str | None:
    """Return the first run of >= ``min_digits`` digits in ``text``, or None.

    ``sbatch --parsable`` prints just the numeric job ID (optionally
    ``<jid>;<cluster>``), so the first long digit run is the JID. This
    reproduces the ``re.search(r"(\\d{4,})", s)`` helper that was duplicated
    verbatim across the emitters.

    Args:
        text: raw stdout from an ``sbatch --parsable`` call.
        min_digits: minimum digit-run length to treat as a JID (default 4).

    Returns:
        The matched JID string, or ``None`` if no qualifying digit run.
    """
    m = re.search(rf"(\d{{{min_digits},}})", text)
    return m.group(1) if m else None


def parse_parsable_jid(text: str) -> str:
    """Return ``text.strip().split(";")[0]`` -- the strict ``--parsable`` parse.

    ``sbatch --parsable`` prints ``<jid>`` or ``<jid>;<cluster>``; this takes
    the JID before any ``;``. Reproduces the ``out.stdout.strip().split(";")[0]``
    idiom duplicated across several emitters. Unlike :func:`extract_jid` this
    assumes clean ``--parsable`` output (no regex tolerance) and always returns
    a string (never ``None``).
    """
    return text.strip().split(";")[0]


def write_jids(
    path: str | os.PathLike[str],
    jids: Sequence[str],
    *,
    sep: str = "\n",
    trailing_newline: bool = True,
    mode: str = "w",
) -> None:
    """Write a JID manifest file (the job list a monitoring script can read).

    Reproduces the several one-line manifest writers found across the
    emitters, which differ only in separator / trailing newline / write-mode:

    * ``"\\n".join(jids) + "\\n"`` written  -> defaults.
    * ``",".join(jids) + "\\n"`` written    -> ``sep=","``.
    * ``",".join(jids)`` (no newline)       -> ``sep=",", trailing_newline=False``.
    * per-JID ``f"{j}\\n"`` appended         -> ``mode="a"`` (same bytes as
      joining with ``"\\n"`` + a trailing newline, appended).

    Args:
        path: manifest file path.
        jids: job IDs to write, in order.
        sep: separator between JIDs (``"\\n"`` or ``","``).
        trailing_newline: append a final newline after the joined JIDs.
        mode: ``"w"`` to overwrite (default) or ``"a"`` to append.

    Returns:
        None.

    Raises:
        ValueError: ``mode`` is neither ``"w"`` nor ``"a"``.
    """
    text = sep.join(jids)
    if trailing_newline:
        text += "\n"
    destination: Path = Path(path)
    if mode == "w":
        atomic_write_text(destination, text)
        return
    if mode == "a":
        # Submitters are single writers; read-plus-replace gives pollers an
        # atomic view while preserving the historical append byte layout.
        existing: str = (
            destination.read_text(encoding="utf-8") if destination.exists() else ""
        )
        atomic_write_text(destination, existing + text)
        return
    raise ValueError(f"write_jids mode must be 'w' or 'a', got {mode!r}")


def submit_independent(
    scripts: Sequence[Path],
    *,
    project_root: str | os.PathLike[str],
    repository_root: str | os.PathLike[str],
    min_digits: int = 4,
) -> list[str]:
    """Submit independent scripts and return accepted JIDs for compatibility.

    New callers that persist monitor state should use
    :func:`submit_independent_with_provenance`, which retains exact script
    digests and can publish a matching receipt atomically before the JID file.

    No dependency chaining: every script is its own independent (array) job.
    Reproduces the ``submit(scripts)`` loop that was byte-identical across the
    M1.5 sibling emitters (m3 / m4 / m5 / profile): run under ``cwd``, log and
    skip a definitive non-zero rejection, print and collect each accepted JID.
    An accepted response whose JID is unparseable aborts before submitting
    another script because the unknown job cannot be journaled safely.

    Args:
        scripts (Sequence[Path]): Generated ``.gen.slurm`` paths to submit.
        project_root (str | os.PathLike[str]): ``cwd`` for the ``sbatch``
            calls.
        repository_root (str | os.PathLike[str]): Explicit mutable checkout
            root used for source validation and portable receipt paths.
        min_digits (int): Passed through to :func:`extract_jid`.

    Returns:
        list[str]: Successfully submitted JIDs, in submission order.

    Raises:
        SourceSnapshotError: Any script lacks one common authenticated source
            snapshot or the published snapshot no longer verifies.
        SbatchJobIdError: A scheduler success has no parseable JID; later
            scripts are not submitted because the accepted job is untracked.
    """
    result: IndependentSubmissionResult = submit_independent_with_provenance(
        scripts,
        project_root=project_root,
        repository_root=repository_root,
        min_digits=min_digits,
    )
    return [submission.jid for submission in result.submissions]


def _submit_independent_with_provenance_unlocked(
    scripts: Sequence[Path],
    *,
    project_root: str | os.PathLike[str],
    repository_root: Path,
    min_digits: int = 4,
    jid_manifest: Path | None = None,
) -> IndependentSubmissionResult:
    """Implement independent submission inside the bookkeeping lock.

    Every accepted JID is emitted to stdout. With a JID manifest, normal
    completion with zero accepted jobs removes the empty intent receipt, while
    ambiguous exits retain it to prevent an unsafe blind retry.

    Args:
        scripts (Sequence[Path]): Generated independent SLURM scripts.
        project_root (str | os.PathLike[str]): Scheduler subprocess cwd.
        repository_root (Path): Mutable checkout root used for source
            validation and portable receipt paths.
        min_digits (int): Minimum accepted numeric JID length.
        jid_manifest (Path | None): Optional monitor manifest. After every
            accepted job its source receipt is replaced first, then the JID
            manifest is atomically published.

    Returns:
        IndependentSubmissionResult: Fully verified source plus every accepted
            exact script/JID record.

    Raises:
        RuntimeError: A requested monitor manifest or source receipt already
            exists.
        SourceSnapshotError: Batch source or script structure is unsafe.
        SbatchJobIdError: A successful scheduler call has ambiguous output.
    """
    receipt_path: Path | None = None
    intent_receipt_identity: tuple[int, int] | None = None
    if jid_manifest is not None:
        receipt_path = source_submission_receipt_path(jid_manifest)
        existing_bookkeeping: list[Path] = [
            path for path in (jid_manifest, receipt_path) if path.exists()
        ]
        if existing_bookkeeping:
            raise RuntimeError(
                "independent submission bookkeeping already exists; inspect it "
                "before retrying: "
                + ", ".join(str(path) for path in existing_bookkeeping)
            )
    preflight: AuthenticatedScriptBatch = preflight_authenticated_scripts(
        scripts,
        repository_root=repository_root,
    )
    submissions: list[SubmittedScript] = []
    if jid_manifest is not None:
        # A receipt-only intent prevents a crash before the first accepted JID
        # is journaled from turning a retry into a blind duplicate submission.
        write_source_submission_receipt(
            jid_manifest,
            preflight.source_snapshot,
            submissions,
        )
        assert receipt_path is not None
        intent_metadata: os.stat_result = receipt_path.stat(follow_symlinks=False)
        intent_receipt_identity = (intent_metadata.st_dev, intent_metadata.st_ino)
    for script, identity in zip(scripts, preflight.script_identities, strict=True):
        try:
            submission: SubmittedScript = submit_authenticated_script(
                script,
                project_root=project_root,
                repository_root=repository_root,
                expected_source_snapshot=preflight.source_snapshot,
                expected_script_sha256=identity.script_sha256,
                verify_contents=False,
                min_digits=min_digits,
            )
        except SbatchRejectedError as error:
            logger.error("FAILED: %s: %s", script.name, error.stderr)
            continue
        except SbatchJobIdError:
            logger.critical(
                "ABORTING: %s may have been accepted but returned no parseable "
                "job ID; no later scripts were submitted",
                script.name,
            )
            raise
        submissions.append(submission)
        if jid_manifest is not None:
            # The receipt is the recovery record; expose the monitor manifest
            # only after its corresponding exact-byte provenance is durable.
            write_source_submission_receipt(
                jid_manifest,
                preflight.source_snapshot,
                submissions,
            )
            write_jids(jid_manifest, [item.jid for item in submissions])
        # Submission generators are command-line tools, and not all of the
        # legacy callers configure logging. Keep the accepted JID visible to
        # the operator even when the default logging level is WARNING.
        print(f"Job {submission.jid}: {script.name}")
    if jid_manifest is not None and not submissions:
        # Every scheduler call was definitively rejected, so there is no job
        # to recover and no reason to make a safe retry require manual cleanup.
        # Exceptional/ambiguous exits intentionally retain the intent receipt.
        # Missing is already the desired state. Preserve a replacement inode,
        # which may be recovery state deliberately installed by an operator;
        # cooperating retries cannot race this check because the caller holds
        # the per-manifest transaction lock.
        assert receipt_path is not None
        assert intent_receipt_identity is not None
        _unlink_receipt_if_unchanged(
            receipt_path,
            expected_identity=intent_receipt_identity,
        )
    return IndependentSubmissionResult(
        preflight.source_snapshot,
        tuple(submissions),
    )


def submit_independent_with_provenance(
    scripts: Sequence[Path],
    *,
    project_root: str | os.PathLike[str],
    repository_root: str | os.PathLike[str],
    min_digits: int = 4,
    jid_manifest: Path | None = None,
) -> IndependentSubmissionResult:
    """Submit independent scripts while retaining exact source provenance.

    Calls that publish monitor bookkeeping are serialized for the entire
    preflight/submission/publication transaction. This prevents a retry from
    replacing an intent receipt while the preceding invocation cleans up after
    definitive scheduler rejections.

    Args:
        scripts (Sequence[Path]): Generated independent SLURM scripts.
        project_root (str | os.PathLike[str]): Scheduler subprocess cwd.
        repository_root (str | os.PathLike[str]): Explicit mutable checkout
            root used for source validation and portable receipt paths.
        min_digits (int): Minimum accepted numeric JID length.
        jid_manifest (Path | None): Optional monitor manifest. After every
            accepted job its source receipt is replaced first, then the JID
            manifest is atomically published.

    Returns:
        IndependentSubmissionResult: Fully verified source plus every accepted
            exact script/JID record.

    Raises:
        OSError: The bookkeeping lock or submitted scripts cannot be accessed.
        RuntimeError: A requested monitor manifest or source receipt already
            exists.
        SourceSnapshotError: Batch source or script structure is unsafe.
        SbatchJobIdError: A successful scheduler call has ambiguous output.
    """
    resolved_repository_root: Path = Path(repository_root).expanduser().resolve()
    if jid_manifest is None:
        return _submit_independent_with_provenance_unlocked(
            scripts,
            project_root=project_root,
            repository_root=resolved_repository_root,
            min_digits=min_digits,
            jid_manifest=None,
        )
    with submission_bookkeeping_lock(jid_manifest):
        return _submit_independent_with_provenance_unlocked(
            scripts,
            project_root=project_root,
            repository_root=resolved_repository_root,
            min_digits=min_digits,
            jid_manifest=jid_manifest,
        )
