# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Create and verify immutable, content-authenticated source snapshots.

SLURM keeps a submitted script, but commands in that script traditionally
``cd`` into the live checkout.  A pending or requeued job can therefore run a
different revision from the one that was reviewed at submission time.  This
module exports the exact committed superproject and every pinned recursive
submodule into a read-only, content-addressed directory before submission.

Snapshots deliberately contain no Git metadata and no untracked files.  The
compact manifest binds the superproject and submodule commits to a SHA-256 of
every exported file, symlink target, and executable bit.  Publication is an
atomic directory rename serialized by a filesystem lock, so concurrent graph
generators either reuse the same complete snapshot or fail without exposing a
partial tree.

The submission gate performs the expensive full-tree verification once before
``sbatch``. Each allocation then rechecks the baked manifest digest and that the
snapshot root remains non-writable. This catches accidental replacement without
rereading roughly 500 MiB per array task; it is not intended to defend against
the same Unix account deliberately rewriting and resealing a snapshot.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import uuid
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, cast, IO, Protocol

# The root must be explicitly configured on each host.  On a cluster this should
# point at durable, compute-visible storage rather than a login-node filesystem.
SOURCE_SNAPSHOT_ROOT_ENV: str = "STOVE_SOURCE_SNAPSHOTS"
# Name deliberately starts with a dot so ordinary source discovery ignores it.
SOURCE_SNAPSHOT_MANIFEST: str = ".stove-source-snapshot.json"
SOURCE_SNAPSHOT_SCHEMA_VERSION: str = "stove-source-snapshot-v1"
_SHA_PATTERN: re.Pattern[str] = re.compile(r"[0-9a-f]{40}")
_SHA256_PATTERN: re.Pattern[str] = re.compile(r"[0-9a-f]{64}")
# Failed publications are quarantined with the exact destination identity and
# a UUID.  Matching the complete generated shape prevents cleanup from treating
# arbitrary user-created ``*.invalid`` directories as disposable state.
_INVALID_PUBLICATION_PATTERN: re.Pattern[str] = re.compile(
    r"\.[0-9a-f]{12}-[0-9a-f]{20}\.[0-9a-f]{32}\.invalid"
)
_SCRIPT_PATH_MARKER: str = "# STOVE_SOURCE_SNAPSHOT_PATH="
_SCRIPT_DIGEST_MARKER: str = "# STOVE_SOURCE_MANIFEST_SHA256="
_SCRIPT_UNBOUND_MARKER: str = "# STOVE_SOURCE_SNAPSHOT=UNBOUND"


class _Hash(Protocol):
    """Minimal hashlib object interface used by streaming digest helpers."""

    def update(self, data: bytes, /) -> None:
        """Add bytes to the digest.

        Args:
            data (bytes): Next byte chunk.

        Returns:
            None.
        """
        ...

    def digest(self) -> bytes:
        """Return the binary digest.

        Returns:
            bytes: Current digest bytes.
        """
        ...

    def hexdigest(self) -> str:
        """Return the hexadecimal digest.

        Returns:
            str: Current lowercase hexadecimal digest.
        """
        ...


class SourceSnapshotError(RuntimeError):
    """Raised when committed source cannot be published as a safe snapshot."""


class SourceSnapshotPublicationWarning(UserWarning):
    """Warn that a local commit cannot be reconstructed from ``origin`` yet."""


@dataclass(frozen=True, slots=True)
class SourceSnapshot:
    """Identity and location of one published source snapshot.

    Attributes:
        path (Path): Absolute read-only snapshot directory.
        manifest_path (Path): Manifest inside ``path``.
        manifest_sha256 (str): SHA-256 of the exact manifest bytes.
        source_commit (str): Full superproject commit SHA.
        identity_sha256 (str): Digest of the Git commit/submodule identity.
        content_sha256 (str): Digest of exported file contents and modes.
    """

    path: Path
    manifest_path: Path
    manifest_sha256: str
    source_commit: str
    identity_sha256: str
    content_sha256: str


@dataclass(frozen=True, slots=True)
class _Component:
    """One Git repository exported into the snapshot.

    Attributes:
        path (str): POSIX path relative to the superproject, or ``."``.
        worktree (Path): Existing clean checkout used only as an object store.
        commit (str): Exact commit exported for this component.
        tree (str): Exact Git tree object reachable from ``commit``.
        origin_refs (tuple[str, ...]): Advisory remote-tracking refs under
            ``origin`` that currently contain ``commit``.
    """

    path: str
    worktree: Path
    commit: str
    tree: str
    origin_refs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ManifestFields:
    """Validated identity fields extracted from one snapshot manifest.

    Attributes:
        source (dict[str, object]): Superproject identity mapping used when
            recomputing the aggregate Git identity.
        source_commit (str): Full validated superproject commit SHA.
        identity_sha256 (str): Validated Git-identity digest.
        content_sha256 (str): Validated exported-content digest.
    """

    source: dict[str, object]
    source_commit: str
    identity_sha256: str
    content_sha256: str


@dataclass(frozen=True, slots=True)
class _StagedSnapshot:
    """Metadata for one fully exported but not yet published snapshot.

    Attributes:
        path (Path): Private staging directory.
        destination (Path): Content-addressed publication path.
        manifest_sha256 (str): Digest of the manifest written into ``path``.
        identity_sha256 (str): Digest of the captured Git identity.
        content_sha256 (str): Digest of all exported source entries.
    """

    path: Path
    destination: Path
    manifest_sha256: str
    identity_sha256: str
    content_sha256: str


def source_snapshot_provenance(snapshot: SourceSnapshot) -> dict[str, str]:
    """Return the portable JSON record stored with submitted job IDs.

    Args:
        snapshot (SourceSnapshot): Authenticated source snapshot.

    Returns:
        dict[str, str]: Stable path, commit, and digest fields.
    """
    return {
        "path": str(snapshot.path),
        "source_commit": snapshot.source_commit,
        "identity_sha256": snapshot.identity_sha256,
        "content_sha256": snapshot.content_sha256,
        "manifest_sha256": snapshot.manifest_sha256,
    }


def _origin_refs(repository: Path, commit: str) -> tuple[str, ...]:
    """Return advisory ``origin`` refs containing one local commit.

    Args:
        repository (Path): Git worktree to inspect.
        commit (str): Exact local commit.

    Returns:
        tuple[str, ...]: Sorted non-symbolic ``origin`` remote-tracking refs.
    """
    output: str = _git_text(
        repository,
        [
            "for-each-ref",
            f"--contains={commit}",
            "--format=%(refname)",
            "refs/remotes/origin",
        ],
    )
    return tuple(
        sorted(ref for ref in output.splitlines() if not ref.endswith("/HEAD"))
    )


def _git_text(repository: Path, arguments: list[str]) -> str:
    """Run one read-only Git command and return stripped standard output.

    Args:
        repository (Path): Git working tree for the command.
        arguments (list[str]): Arguments following ``git``.

    Returns:
        str: Standard output with trailing whitespace removed.

    Raises:
        SourceSnapshotError: Git rejects the command.
    """
    command: list[str] = ["git", "-C", str(repository), *arguments]
    result: subprocess.CompletedProcess[str] = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail: str = result.stderr.strip() or result.stdout.strip()
        raise SourceSnapshotError(
            f"Git command failed in {repository}: {command!r}: {detail}"
        )
    return result.stdout.rstrip()


def _git_bytes(repository: Path, arguments: list[str]) -> bytes:
    """Run one read-only Git command preserving NUL-delimited output exactly.

    Args:
        repository (Path): Git working tree for the command.
        arguments (list[str]): Arguments following ``git``.

    Returns:
        bytes: Unmodified standard output.

    Raises:
        SourceSnapshotError: Git rejects the command.
    """
    command: list[str] = ["git", "-C", str(repository), *arguments]
    result: subprocess.CompletedProcess[bytes] = subprocess.run(
        command,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        detail: str = result.stderr.decode("utf-8", errors="replace").strip()
        raise SourceSnapshotError(
            f"Git command failed in {repository}: {command!r}: {detail}"
        )
    return result.stdout


def _require_clean(repository: Path, *, label: str) -> None:
    """Require a worktree with no staged, unstaged, or untracked changes.

    Args:
        repository (Path): Worktree to inspect.
        label (str): Human-readable component name for diagnostics.

    Returns:
        None.

    Raises:
        SourceSnapshotError: The worktree contains any visible change.
    """
    status_text: str = _git_text(
        repository,
        [
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--ignore-submodules=none",
        ],
    )
    if status_text:
        preview: str = "\n".join(status_text.splitlines()[:20])
        raise SourceSnapshotError(
            f"{label} must be clean before creating a source snapshot:\n{preview}"
        )


def _source_components(repository: Path) -> tuple[_Component, ...]:
    """Validate and describe the superproject plus recursive submodules.

    Args:
        repository (Path): Clean superproject root.

    Returns:
        tuple[_Component, ...]: Superproject first, then submodules by path.

    Raises:
        SourceSnapshotError: The root is not the requested Git worktree, a
        submodule is missing, dirty, or misaligned with its gitlink.
    """
    resolved: Path = repository.expanduser().resolve()
    top_level: Path = Path(
        _git_text(resolved, ["rev-parse", "--show-toplevel"])
    ).resolve()
    if top_level != resolved:
        raise SourceSnapshotError(
            f"source snapshot root must be the Git top level: {resolved} != {top_level}"
        )
    source_commit: str = _git_text(resolved, ["rev-parse", "HEAD^{commit}"])
    _require_clean(resolved, label="superproject")
    source_tree: str = _git_text(
        resolved,
        ["rev-parse", f"{source_commit}^{{tree}}"],
    )
    if _SHA_PATTERN.fullmatch(source_commit) is None:
        raise SourceSnapshotError(f"invalid superproject commit: {source_commit!r}")
    components: list[_Component] = [
        _Component(
            ".",
            resolved,
            source_commit,
            source_tree,
            _origin_refs(resolved, source_commit),
        )
    ]

    pending: list[_Component] = list(components)
    while pending:
        parent: _Component = pending.pop()
        tree_bytes: bytes = _git_bytes(
            parent.worktree,
            ["ls-tree", "-r", "-z", parent.commit],
        )
        for record_bytes in tree_bytes.split(b"\0"):
            if not record_bytes:
                continue
            record: str = record_bytes.decode("utf-8", errors="surrogateescape")
            metadata: str
            child_path: str
            try:
                metadata, child_path = record.split("\t", maxsplit=1)
            except ValueError as error:
                raise SourceSnapshotError(
                    f"malformed Git tree entry in {parent.path}: {record!r}"
                ) from error
            fields: list[str] = metadata.split()
            if len(fields) != 3 or fields[0] != "160000":
                continue
            commit: str = fields[2]
            relative_path: str = (
                child_path if parent.path == "." else f"{parent.path}/{child_path}"
            )
            if _SHA_PATTERN.fullmatch(commit) is None:
                raise SourceSnapshotError(
                    f"invalid gitlink commit for submodule {relative_path}: {commit!r}"
                )
            worktree: Path = resolved.joinpath(*PurePosixPath(relative_path).parts)
            _require_clean(worktree, label=f"submodule {relative_path}")
            actual_commit: str = _git_text(worktree, ["rev-parse", "HEAD^{commit}"])
            if actual_commit != commit:
                raise SourceSnapshotError(
                    f"submodule {relative_path} is at {actual_commit}, expected {commit}"
                )
            tree: str = _git_text(worktree, ["rev-parse", f"{commit}^{{tree}}"])
            child: _Component = _Component(
                relative_path,
                worktree,
                commit,
                tree,
                _origin_refs(worktree, commit),
            )
            components.append(child)
            pending.append(child)
    return tuple(sorted(components, key=lambda component: component.path))


def _require_components_unchanged(components: tuple[_Component, ...]) -> None:
    """Recheck every captured checkout immediately before publication.

    Args:
        components (tuple[_Component, ...]): Components captured from immutable
            parent gitlinks.

    Returns:
        None.

    Raises:
        SourceSnapshotError: A concurrent process changed a HEAD or worktree.
    """
    for component in components:
        label: str = (
            "superproject" if component.path == "." else f"submodule {component.path}"
        )
        actual_commit: str = _git_text(
            component.worktree,
            ["rev-parse", "HEAD^{commit}"],
        )
        if actual_commit != component.commit:
            raise SourceSnapshotError(
                f"{label} changed during source snapshot publication: "
                f"{component.commit} -> {actual_commit}"
            )
        _require_clean(component.worktree, label=label)


def _identity_payload(components: tuple[_Component, ...]) -> dict[str, object]:
    """Build the deterministic Git identity recorded in a manifest.

    Args:
        components (tuple[_Component, ...]): Validated source components.

    Returns:
        dict[str, object]: JSON-safe source identity.
    """
    source: _Component = next(
        component for component in components if component.path == "."
    )
    submodules: list[dict[str, object]] = [
        {
            "path": component.path,
            "commit": component.commit,
            "tree": component.tree,
        }
        for component in components
        if component.path != "."
    ]
    return {
        "schema_version": SOURCE_SNAPSHOT_SCHEMA_VERSION,
        "source": {"commit": source.commit, "tree": source.tree},
        "submodules": submodules,
    }


def _publication_payload(components: tuple[_Component, ...]) -> list[dict[str, object]]:
    """Build advisory origin reachability metadata outside source identity.

    Args:
        components (tuple[_Component, ...]): Validated source components.

    Returns:
        list[dict[str, object]]: Per-component reachability without remote URLs.
    """
    return [
        {
            "path": component.path,
            "origin_reachable": bool(component.origin_refs),
            "origin_refs": list(component.origin_refs),
        }
        for component in components
    ]


def _canonical_json(payload: dict[str, object]) -> bytes:
    """Serialize a code-only manifest deterministically on one line.

    Args:
        payload (dict[str, object]): JSON-safe mapping.

    Returns:
        bytes: UTF-8 canonical JSON followed by one newline.
    """
    return (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )


def _safe_member_path(destination: Path, member_name: str) -> Path:
    """Resolve a tar member without permitting archive traversal.

    Args:
        destination (Path): Component extraction root.
        member_name (str): POSIX path stored by ``git archive``.

    Returns:
        Path: Safe destination path.

    Raises:
        SourceSnapshotError: The member is absolute or escapes with ``..``.
    """
    pure: PurePosixPath = PurePosixPath(member_name)
    if pure.is_absolute() or ".." in pure.parts:
        raise SourceSnapshotError(f"unsafe Git archive member: {member_name!r}")
    return destination.joinpath(*pure.parts)


def _extract_commit(component: _Component, destination: Path) -> None:
    """Extract one component's exact commit without copying Git metadata.

    Args:
        component (_Component): Validated Git component.
        destination (Path): Component root inside the staging directory.

    Returns:
        None.

    Raises:
        SourceSnapshotError: ``git archive`` or safe extraction fails.
    """
    destination.mkdir(parents=True, exist_ok=True)
    command: list[str] = [
        "git",
        "-C",
        str(component.worktree),
        "archive",
        "--format=tar",
        component.commit,
    ]
    # Keep stderr in a seekable file rather than a pipe. ``git archive`` can
    # emit enough warnings to fill a pipe while tar extraction is still reading
    # stdout, deadlocking both processes if stderr is drained only afterward.
    with tempfile.TemporaryFile() as standard_error:
        process: subprocess.Popen[bytes] = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=standard_error,
        )
        if process.stdout is None:
            process.kill()
            process.wait()
            raise SourceSnapshotError("git archive did not expose its archive pipe")
        standard_output: BinaryIO = cast(BinaryIO, process.stdout)
        try:
            with tarfile.open(fileobj=standard_output, mode="r|") as archive:
                member: tarfile.TarInfo
                for member in archive:
                    target: Path = _safe_member_path(destination, member.name)
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists() or target.is_symlink():
                        raise SourceSnapshotError(
                            "duplicate archive member while exporting "
                            f"{component.path}: {member.name}"
                        )
                    if member.issym():
                        target.symlink_to(member.linkname)
                        continue
                    if not member.isfile():
                        raise SourceSnapshotError(
                            f"unsupported archive member type for {member.name!r}"
                        )
                    extracted: IO[bytes] | None = archive.extractfile(member)
                    if extracted is None:
                        raise SourceSnapshotError(
                            f"cannot read archived source file {member.name!r}"
                        )
                    with extracted, target.open("wb") as output:
                        shutil.copyfileobj(extracted, output)
                    target.chmod(member.mode & 0o777)
        except BaseException:
            process.kill()
            process.wait()
            standard_output.close()
            raise
        return_code: int = process.wait()
        standard_output.close()
        standard_error.seek(0)
        error_bytes: bytes = standard_error.read()
    if return_code != 0:
        detail: str = error_bytes.decode("utf-8", errors="replace").strip()
        raise SourceSnapshotError(
            f"git archive failed for {component.path} at {component.commit}: {detail}"
        )


def _content_identity(root: Path) -> tuple[str, int]:
    """Hash every exported file, symlink target, and executable bit.

    Args:
        root (Path): Snapshot staging or published directory.

    Returns:
        tuple[str, int]: Aggregate SHA-256 and number of hashed entries.

    Raises:
        SourceSnapshotError: The tree contains an unsafe symlink or unsupported
            special file.
    """
    digest: _Hash = hashlib.sha256()
    count: int = 0
    paths: list[Path] = sorted(
        (path for path in root.rglob("*") if path != root / SOURCE_SNAPSHOT_MANIFEST),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    for path in paths:
        relative: str = path.relative_to(root).as_posix()
        if path.is_symlink():
            raw_target: str = os.readlink(path)
            # Authenticate the exact link that a consumer follows.  The
            # containment check permits in-tree parent links and dangling leaf
            # targets while still rejecting escapes through existing links.
            if not _symlink_target_stays_within_root(
                path=path,
                root=root,
                raw_target=raw_target,
            ):
                raise SourceSnapshotError(
                    "source symlink target must remain inside the snapshot: "
                    f"{path} -> {raw_target!r}"
                )
            kind: bytes = b"120000"
            payload_digest: bytes = hashlib.sha256(os.fsencode(raw_target)).digest()
        elif path.is_file():
            mode: int = path.stat().st_mode
            kind = b"100755" if mode & stat.S_IXUSR else b"100644"
            file_digest: _Hash = hashlib.sha256()
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    file_digest.update(chunk)
            payload_digest = file_digest.digest()
        elif path.is_dir():
            continue
        else:
            raise SourceSnapshotError(f"unsupported source entry: {path}")
        digest.update(kind)
        digest.update(b"\0")
        digest.update(os.fsencode(relative))
        digest.update(b"\0")
        digest.update(payload_digest)
        digest.update(b"\n")
        count += 1
    return digest.hexdigest(), count


def _symlink_target_stays_within_root(
    *,
    path: Path,
    root: Path,
    raw_target: str,
) -> bool:
    """Check a relative symlink target without requiring the leaf to exist.

    Args:
        path (Path): Symlink whose parent anchors a relative target.
        root (Path): Snapshot tree root containing ``path``.
        raw_target (str): Exact target stored in the symlink.

    Returns:
        bool: Whether resolving existing prefixes remains at or below ``root``.
    """
    target: PurePosixPath = PurePosixPath(raw_target)
    if target.is_absolute():
        return False
    try:
        resolved_root: Path = root.resolve(strict=True)
        # ``strict=False`` resolves any existing symlink prefixes but permits a
        # missing final target.  That both supports intentional dangling links
        # and catches escapes hidden behind another in-tree symlink.
        resolved_target: Path = (path.parent / raw_target).resolve(strict=False)
        resolved_target.relative_to(resolved_root)
    except (FileNotFoundError, OSError, RuntimeError, ValueError):
        return False
    return True


def _make_read_only(root: Path) -> None:
    """Remove all write bits from a complete snapshot tree.

    Args:
        root (Path): Published-tree candidate.

    Returns:
        None.
    """
    for directory, directory_names, file_names in os.walk(root, topdown=False):
        directory_path: Path = Path(directory)
        for name in file_names:
            path: Path = directory_path / name
            if not path.is_symlink():
                path.chmod(path.stat().st_mode & ~0o222)
        for name in directory_names:
            path = directory_path / name
            if not path.is_symlink():
                path.chmod(path.stat().st_mode & ~0o222)
        directory_path.chmod(directory_path.stat().st_mode & ~0o222)


def _make_writable_for_cleanup(root: Path) -> None:
    """Restore owner write/search bits solely so failed staging can be removed.

    Args:
        root (Path): Private staging directory.

    Returns:
        None.
    """
    if not root.exists():
        return
    for directory, directory_names, file_names in os.walk(root):
        directory_path: Path = Path(directory)
        directory_path.chmod(
            directory_path.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR
        )
        for name in directory_names:
            path: Path = directory_path / name
            if not path.is_symlink():
                path.chmod(path.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
        for name in file_names:
            path = directory_path / name
            if not path.is_symlink():
                path.chmod(path.stat().st_mode | stat.S_IWUSR)


def _remove_stale_work_directories(destination_root: Path, prefix: str) -> None:
    """Remove abandoned staging and failed-publication directories.

    Incomplete exports are scoped to the requested source identity. Failed
    publications are globally recognizable by their content-addressed name and
    UUID and cannot be live once this caller holds the publication lock.

    Args:
        destination_root (Path): Configured snapshot storage root.
        prefix (str): Exact hidden prefix for this commit/identity pair.

    Returns:
        None.

    Raises:
        SourceSnapshotError: A generated cleanup entry is a symlink or
            non-directory.
    """
    for candidate in destination_root.iterdir():
        is_matching_staging: bool = candidate.name.startswith(
            prefix
        ) and candidate.name.endswith(".incomplete")
        is_failed_publication: bool = (
            _INVALID_PUBLICATION_PATTERN.fullmatch(candidate.name) is not None
        )
        if not (is_matching_staging or is_failed_publication):
            continue
        if candidate.parent.resolve() != destination_root or candidate.is_symlink():
            raise SourceSnapshotError(f"unsafe stale snapshot work path: {candidate}")
        if not candidate.is_dir():
            raise SourceSnapshotError(
                f"stale snapshot work entry is not a directory: {candidate}"
            )
        _make_writable_for_cleanup(candidate)
        shutil.rmtree(candidate)


def _fsync_directory(directory: Path) -> None:
    """Persist directory-entry changes on the containing filesystem.

    Args:
        directory (Path): Existing directory whose entries changed.

    Returns:
        None.

    Raises:
        OSError: The directory cannot be opened or synchronized.
    """
    descriptor: int = os.open(
        directory,
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
    )
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _discard_failed_publication(destination: Path, destination_root: Path) -> None:
    """Quarantine and remove one newly published snapshot that failed verify.

    The caller holds the publication lock and supplies the exact destination
    it just renamed. Strict containment/type checks prevent cleanup from ever
    following a symlink or deleting an unrelated snapshot.

    Args:
        destination (Path): Exact just-published snapshot destination.
        destination_root (Path): Configured snapshot storage root.

    Returns:
        None.

    Raises:
        SourceSnapshotError: The cleanup target is no longer the expected real
            directory inside ``destination_root``.
        OSError: Quarantine, removal, or directory synchronization fails.
    """
    if (
        destination.parent.resolve() != destination_root.resolve()
        or destination.is_symlink()
        or not destination.is_dir()
    ):
        raise SourceSnapshotError(
            f"refusing unsafe failed-snapshot cleanup target: {destination}"
        )
    quarantine: Path = destination_root / (
        f".{destination.name}.{uuid.uuid4().hex}.invalid"
    )
    os.replace(destination, quarantine)
    _fsync_directory(destination_root)
    try:
        _make_writable_for_cleanup(quarantine)
        shutil.rmtree(quarantine)
    finally:
        _fsync_directory(destination_root)


def _configured_snapshot_root(snapshot_root: Path | None) -> Path:
    """Resolve the explicit argument or required environment configuration.

    Args:
        snapshot_root (Path | None): Optional explicit persistent root.

    Returns:
        Path: Absolute resolved snapshot root.

    Raises:
        SourceSnapshotError: Neither source is configured or the path is not
        absolute.
    """
    if snapshot_root is None:
        configured: str | None = os.environ.get(SOURCE_SNAPSHOT_ROOT_ENV)
        if not configured:
            raise SourceSnapshotError(
                f"{SOURCE_SNAPSHOT_ROOT_ENV} is unset; configure a durable, "
                "compute-visible source snapshot directory"
            )
        candidate: Path = Path(configured).expanduser()
    else:
        candidate = snapshot_root.expanduser()
    if not candidate.is_absolute():
        raise SourceSnapshotError(f"source snapshot root must be absolute: {candidate}")
    return candidate.resolve()


def _resolve_snapshot_directory(path: Path) -> Path:
    """Resolve a snapshot path without following a replaceable root symlink.

    Args:
        path (Path): Published snapshot directory supplied by the caller.

    Returns:
        Path: Absolute real snapshot directory.

    Raises:
        SourceSnapshotError: ``path`` is a symlink or not a real directory.
    """
    expanded: Path = path.expanduser()
    if expanded.is_symlink():
        raise SourceSnapshotError(f"source snapshot cannot be a symlink: {path}")
    resolved: Path = expanded.resolve()
    if not resolved.is_dir():
        raise SourceSnapshotError(f"source snapshot is not a real directory: {path}")
    return resolved


def _read_snapshot_manifest(
    snapshot: Path,
    *,
    expected_manifest_sha256: str | None,
) -> tuple[Path, bytes, str]:
    """Read and authenticate a snapshot manifest's exact bytes.

    Args:
        snapshot (Path): Resolved real snapshot directory.
        expected_manifest_sha256 (str | None): Optional caller-trusted digest.

    Returns:
        tuple[Path, bytes, str]: Manifest path, bytes, and computed SHA-256.

    Raises:
        SourceSnapshotError: The manifest is absent, linked, or does not match
            a valid expected digest.
    """
    manifest_path: Path = snapshot / SOURCE_SNAPSHOT_MANIFEST
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise SourceSnapshotError(
            f"source snapshot manifest is missing: {manifest_path}"
        )
    manifest_bytes: bytes = manifest_path.read_bytes()
    manifest_sha256: str = hashlib.sha256(manifest_bytes).hexdigest()
    if expected_manifest_sha256 is not None:
        if _SHA256_PATTERN.fullmatch(expected_manifest_sha256) is None:
            raise SourceSnapshotError(
                f"invalid expected manifest SHA-256: {expected_manifest_sha256!r}"
            )
        if manifest_sha256 != expected_manifest_sha256:
            raise SourceSnapshotError(
                f"source snapshot manifest digest mismatch for {snapshot}"
            )
    return manifest_path, manifest_bytes, manifest_sha256


def _decode_snapshot_manifest(
    manifest_bytes: bytes,
    *,
    manifest_path: Path,
) -> dict[str, object]:
    """Decode a manifest and require its outer schema discriminator.

    Args:
        manifest_bytes (bytes): Exact manifest contents.
        manifest_path (Path): Manifest path used in diagnostics.

    Returns:
        dict[str, object]: Decoded manifest mapping.

    Raises:
        SourceSnapshotError: The JSON, outer type, or schema is invalid.
    """
    try:
        decoded: object = json.loads(manifest_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SourceSnapshotError(
            f"invalid source snapshot manifest: {manifest_path}"
        ) from error
    if not isinstance(decoded, dict):
        raise SourceSnapshotError("source snapshot manifest must be a JSON object")
    manifest: dict[str, object] = cast(dict[str, object], decoded)
    if manifest.get("schema_version") != SOURCE_SNAPSHOT_SCHEMA_VERSION:
        raise SourceSnapshotError("unsupported source snapshot manifest schema")
    return manifest


def _require_manifest_hash(
    value: object,
    *,
    pattern: re.Pattern[str],
    message: str,
) -> str:
    """Narrow one dynamically decoded manifest value to a valid hash string.

    Args:
        value (object): Decoded JSON value.
        pattern (re.Pattern[str]): Full-match pattern for the expected hash.
        message (str): Stable validation error text.

    Returns:
        str: Validated lowercase hexadecimal hash.

    Raises:
        SourceSnapshotError: ``value`` is not a matching string.
    """
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise SourceSnapshotError(message)
    return value


def _snapshot_manifest_fields(manifest: dict[str, object]) -> _ManifestFields:
    """Extract and validate the trusted identity fields from a manifest.

    Args:
        manifest (dict[str, object]): Schema-validated manifest mapping.

    Returns:
        _ManifestFields: Validated source and digest fields.

    Raises:
        SourceSnapshotError: The source mapping or any digest field is invalid.
    """
    source_value: object = manifest.get("source")
    if not isinstance(source_value, dict):
        raise SourceSnapshotError("source snapshot manifest has no source identity")
    source: dict[str, object] = cast(dict[str, object], source_value)
    source_commit: str = _require_manifest_hash(
        source.get("commit"),
        pattern=_SHA_PATTERN,
        message="source snapshot manifest has an invalid commit",
    )
    identity_sha256: str = _require_manifest_hash(
        manifest.get("identity_sha256"),
        pattern=_SHA256_PATTERN,
        message="source snapshot manifest has an invalid identity digest",
    )
    content_sha256: str = _require_manifest_hash(
        manifest.get("content_sha256"),
        pattern=_SHA256_PATTERN,
        message="source snapshot manifest has an invalid content digest",
    )
    return _ManifestFields(
        source=source,
        source_commit=source_commit,
        identity_sha256=identity_sha256,
        content_sha256=content_sha256,
    )


def _verify_manifest_identity(
    snapshot: Path,
    manifest: dict[str, object],
    fields: _ManifestFields,
) -> None:
    """Verify the Git identity digest and content-addressed directory name.

    Args:
        snapshot (Path): Resolved published snapshot directory.
        manifest (dict[str, object]): Decoded manifest mapping.
        fields (_ManifestFields): Validated identity values from ``manifest``.

    Returns:
        None.

    Raises:
        SourceSnapshotError: The identity digest or directory name is invalid.
    """
    identity_payload: dict[str, object] = {
        "schema_version": manifest.get("schema_version"),
        "source": fields.source,
        "submodules": manifest.get("submodules"),
    }
    computed_identity: str = hashlib.sha256(
        _canonical_json(identity_payload)
    ).hexdigest()
    if computed_identity != fields.identity_sha256:
        raise SourceSnapshotError("source snapshot Git identity digest mismatch")
    expected_name: str = f"{fields.source_commit[:12]}-{fields.content_sha256[:20]}"
    if snapshot.name != expected_name:
        raise SourceSnapshotError(
            f"source snapshot directory name is not authenticated: {snapshot.name!r}"
        )


def _verify_snapshot_contents(
    snapshot: Path,
    manifest: dict[str, object],
    *,
    expected_content_sha256: str,
) -> None:
    """Rehash a snapshot and require every real entry to be read-only.

    Args:
        snapshot (Path): Resolved published snapshot directory.
        manifest (dict[str, object]): Decoded manifest mapping.
        expected_content_sha256 (str): Authenticated content digest.

    Returns:
        None.

    Raises:
        SourceSnapshotError: Content, entry count, or permissions differ from
            the authenticated manifest.
    """
    computed_content: str
    file_count: int
    computed_content, file_count = _content_identity(snapshot)
    if computed_content != expected_content_sha256 or file_count != manifest.get(
        "file_count"
    ):
        raise SourceSnapshotError(
            f"source snapshot content digest mismatch for {snapshot}"
        )
    writable: list[Path] = [
        candidate
        for candidate in snapshot.rglob("*")
        if not candidate.is_symlink() and candidate.stat().st_mode & 0o222
    ]
    root_is_writable: bool = bool(snapshot.stat().st_mode & 0o222)
    if root_is_writable or writable:
        offender: Path = snapshot if root_is_writable else writable[0]
        raise SourceSnapshotError(f"source snapshot entry is writable: {offender}")


def verify_source_snapshot(
    path: Path,
    *,
    expected_manifest_sha256: str | None = None,
    verify_contents: bool = True,
) -> SourceSnapshot:
    """Authenticate an existing source snapshot and optionally its full tree.

    Args:
        path (Path): Published snapshot directory.
        expected_manifest_sha256 (str | None): Optional digest baked into a
            generated job. A mismatch fails before trusting manifest fields.
        verify_contents (bool): Rehash every exported entry when true.

    Returns:
        SourceSnapshot: Validated immutable snapshot identity.

    Raises:
        SourceSnapshotError: The manifest, identity, content, or permissions
        are invalid.
    """
    resolved: Path = _resolve_snapshot_directory(path)
    manifest_path: Path
    manifest_bytes: bytes
    manifest_sha256: str
    manifest_path, manifest_bytes, manifest_sha256 = _read_snapshot_manifest(
        resolved,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    manifest: dict[str, object] = _decode_snapshot_manifest(
        manifest_bytes,
        manifest_path=manifest_path,
    )
    fields: _ManifestFields = _snapshot_manifest_fields(manifest)
    _verify_manifest_identity(resolved, manifest, fields)
    if verify_contents:
        _verify_snapshot_contents(
            resolved,
            manifest,
            expected_content_sha256=fields.content_sha256,
        )
    return SourceSnapshot(
        path=resolved,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha256,
        source_commit=fields.source_commit,
        identity_sha256=fields.identity_sha256,
        content_sha256=fields.content_sha256,
    )


def require_authenticated_source_scripts(
    scripts: Sequence[Path],
) -> SourceSnapshot:
    """Require generated scripts to bind one fully verified source snapshot.

    Call this immediately before the first ``sbatch`` invocation. It prevents
    an unbound legacy script from consuming an allocation merely to hit its
    runtime guard and detects snapshot corruption that happened after script
    generation.

    Args:
        scripts (Sequence[Path]): Complete batch of scripts to submit together.

    Returns:
        SourceSnapshot: The common authenticated source snapshot.

    Raises:
        SourceSnapshotError: A script is absent, unbound, malformed, refers to
        a different snapshot, or fails full manifest/content verification.
    """
    if not scripts:
        raise SourceSnapshotError("at least one SLURM script is required")
    identities: set[tuple[Path, str]] = set()
    for script in scripts:
        try:
            text: str = script.read_text(encoding="utf-8")
        except OSError as error:
            raise SourceSnapshotError(
                f"cannot read generated SLURM script: {script}"
            ) from error
        identities.add(_source_identity_from_script_text(text, script=str(script)))
    if len(identities) != 1:
        raise SourceSnapshotError(
            "one submission batch cannot mix multiple source snapshots"
        )
    snapshot_path, manifest_sha256 = next(iter(identities))
    return verify_source_snapshot(
        snapshot_path,
        expected_manifest_sha256=manifest_sha256,
        verify_contents=True,
    )


def _source_identity_from_script_text(
    text: str,
    *,
    script: str,
) -> tuple[Path, str]:
    """Extract the one authenticated-snapshot marker pair from script text.

    Args:
        text (str): Decoded generated SLURM script.
        script (str): Human-readable script label for diagnostics.

    Returns:
        tuple[Path, str]: Absolute snapshot path and manifest SHA-256.

    Raises:
        SourceSnapshotError: Markers are absent, unbound, duplicated, or
            malformed.
    """
    if _SCRIPT_UNBOUND_MARKER in text:
        raise SourceSnapshotError(
            f"SLURM script is not bound to a source snapshot: {script}"
        )
    paths: list[str] = [
        line.removeprefix(_SCRIPT_PATH_MARKER)
        for line in text.splitlines()
        if line.startswith(_SCRIPT_PATH_MARKER)
    ]
    digests: list[str] = [
        line.removeprefix(_SCRIPT_DIGEST_MARKER)
        for line in text.splitlines()
        if line.startswith(_SCRIPT_DIGEST_MARKER)
    ]
    if len(paths) != 1 or len(digests) != 1:
        raise SourceSnapshotError(
            f"SLURM script has malformed source snapshot markers: {script}"
        )
    snapshot_path: Path = Path(paths[0])
    manifest_sha256: str = digests[0]
    if (
        not snapshot_path.is_absolute()
        or _SHA256_PATTERN.fullmatch(manifest_sha256) is None
    ):
        raise SourceSnapshotError(
            f"SLURM script has invalid source snapshot identity: {script}"
        )
    return snapshot_path, manifest_sha256


def require_authenticated_source_script_bytes(
    script_bytes: bytes,
    *,
    script: str,
    expected_source_snapshot: SourceSnapshot | None = None,
    verify_contents: bool = False,
) -> SourceSnapshot:
    """Authenticate the exact generated-script bytes that will reach SLURM.

    This byte-oriented entry point lets submission code read a mutable source
    pathname once, then authenticate, hash, and submit that same in-memory
    payload through a private temporary file.  It closes the pathname race
    between a preflight read and ``sbatch`` reopening the original file.

    Args:
        script_bytes (bytes): Exact bytes that will be handed to ``sbatch``.
        script (str): Human-readable original path for diagnostics.
        expected_source_snapshot (SourceSnapshot | None): Optional snapshot
            already fully verified for the whole submission batch.
        verify_contents (bool): Rehash the complete source tree when true.

    Returns:
        SourceSnapshot: Snapshot authenticated by the embedded marker pair.

    Raises:
        SourceSnapshotError: UTF-8 decoding, markers, manifest verification,
            or the expected snapshot binding is invalid.
    """
    try:
        text: str = script_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise SourceSnapshotError(
            f"generated SLURM script is not UTF-8: {script}"
        ) from error
    snapshot_path: Path
    manifest_sha256: str
    snapshot_path, manifest_sha256 = _source_identity_from_script_text(
        text,
        script=script,
    )
    snapshot: SourceSnapshot = verify_source_snapshot(
        snapshot_path,
        expected_manifest_sha256=manifest_sha256,
        verify_contents=verify_contents,
    )
    if expected_source_snapshot is not None and (
        snapshot.path != expected_source_snapshot.path
        or snapshot.manifest_sha256 != expected_source_snapshot.manifest_sha256
        or snapshot.identity_sha256 != expected_source_snapshot.identity_sha256
        or snapshot.content_sha256 != expected_source_snapshot.content_sha256
    ):
        raise SourceSnapshotError(
            f"SLURM script changed source snapshot identity: {script}"
        )
    return snapshot


def _require_snapshot_root_outside_repository(
    snapshot_root: Path,
    *,
    repository: Path,
) -> None:
    """Reject snapshot storage nested inside the source repository.

    Args:
        snapshot_root (Path): Resolved snapshot storage root.
        repository (Path): Resolved source repository root.

    Returns:
        None.

    Raises:
        SourceSnapshotError: ``snapshot_root`` is inside ``repository``.
    """
    try:
        snapshot_root.relative_to(repository)
    except ValueError:
        return
    raise SourceSnapshotError(
        "source snapshot root must be outside the source repository"
    )


def _stage_source_snapshot(
    staging: Path,
    *,
    destination_root: Path,
    components: tuple[_Component, ...],
    source: _Component,
    identity_payload: dict[str, object],
    identity_sha256: str,
) -> _StagedSnapshot:
    """Export, authenticate, and seal the metadata for one staging tree.

    Args:
        staging (Path): Empty private staging directory.
        destination_root (Path): Content-addressed publication directory.
        components (tuple[_Component, ...]): Validated Git components to export.
        source (_Component): Superproject component.
        identity_payload (dict[str, object]): Canonical Git identity payload.
        identity_sha256 (str): Digest of ``identity_payload``.

    Returns:
        _StagedSnapshot: Complete staging and publication metadata.

    Raises:
        SourceSnapshotError: Export, reserved-name, or source-race validation
            fails.
        OSError: A staging file cannot be written.
    """
    for component in components:
        component_destination: Path = (
            staging
            if component.path == "."
            else staging.joinpath(*PurePosixPath(component.path).parts)
        )
        _extract_commit(component, component_destination)
    manifest_path: Path = staging / SOURCE_SNAPSHOT_MANIFEST
    if manifest_path.exists() or manifest_path.is_symlink():
        raise SourceSnapshotError(
            f"source reserves root path {SOURCE_SNAPSHOT_MANIFEST}"
        )
    content_sha256: str
    file_count: int
    content_sha256, file_count = _content_identity(staging)
    _require_components_unchanged(components)
    manifest: dict[str, object] = {
        **identity_payload,
        "publication": _publication_payload(components),
        "identity_sha256": identity_sha256,
        "content_sha256": content_sha256,
        "file_count": file_count,
        "read_only": True,
    }
    manifest_bytes: bytes = _canonical_json(manifest)
    manifest_path.write_bytes(manifest_bytes)
    manifest_sha256: str = hashlib.sha256(manifest_bytes).hexdigest()
    destination: Path = destination_root / f"{source.commit[:12]}-{content_sha256[:20]}"
    return _StagedSnapshot(
        path=staging,
        destination=destination,
        manifest_sha256=manifest_sha256,
        identity_sha256=identity_sha256,
        content_sha256=content_sha256,
    )


def _reuse_existing_snapshot(
    staged: _StagedSnapshot,
) -> SourceSnapshot | None:
    """Reuse a matching publication or reject an invalid prior destination.

    Args:
        staged (_StagedSnapshot): Newly exported candidate metadata.

    Returns:
        SourceSnapshot | None: Existing matching snapshot, or ``None`` when the
        caller must publish ``staged``.

    Raises:
        SourceSnapshotError: The existing destination fails verification or
            has a conflicting source identity.
        OSError: Staging cleanup fails.
    """
    if not staged.destination.exists():
        return None
    try:
        existing: SourceSnapshot = verify_source_snapshot(staged.destination)
    except SourceSnapshotError as error:
        # A published path may already be backing queued or running jobs. Never
        # remove it automatically, even if it is corrupt: fail loudly and let
        # an operator confirm that no allocation still references it.
        raise SourceSnapshotError(
            "existing published snapshot failed verification and was left "
            f"intact: {staged.destination}"
        ) from error
    if (
        existing.identity_sha256 != staged.identity_sha256
        or existing.content_sha256 != staged.content_sha256
    ):
        raise SourceSnapshotError(
            "existing snapshot has the wrong source identity: " f"{staged.destination}"
        )
    _make_writable_for_cleanup(staged.path)
    shutil.rmtree(staged.path)
    return existing


def _publish_staged_snapshot(
    staged: _StagedSnapshot,
    *,
    destination_root: Path,
) -> SourceSnapshot:
    """Atomically publish and fully verify one staged source tree.

    Args:
        staged (_StagedSnapshot): Complete private staging tree and identity.
        destination_root (Path): Locked snapshot storage root.

    Returns:
        SourceSnapshot: Fully verified newly published snapshot.

    Raises:
        BaseException: Publication or verification failed. A renamed tree is
            quarantined and removed before propagating the original failure.
    """
    _make_read_only(staged.path)
    os.replace(staged.path, staged.destination)
    try:
        _fsync_directory(destination_root)
        return verify_source_snapshot(
            staged.destination,
            expected_manifest_sha256=staged.manifest_sha256,
        )
    except BaseException:
        _discard_failed_publication(staged.destination, destination_root)
        raise


def _prepare_source_snapshot_locked(
    destination_root: Path,
    *,
    components: tuple[_Component, ...],
    source: _Component,
    identity_payload: dict[str, object],
    identity_sha256: str,
) -> SourceSnapshot:
    """Build or reuse one snapshot while the caller holds the publish lock.

    Args:
        destination_root (Path): Locked snapshot storage root.
        components (tuple[_Component, ...]): Validated Git components to export.
        source (_Component): Superproject component.
        identity_payload (dict[str, object]): Canonical Git identity payload.
        identity_sha256 (str): Digest of ``identity_payload``.

    Returns:
        SourceSnapshot: Existing or newly published authenticated snapshot.

    Raises:
        BaseException: Staging, reuse, publication, or verification failed.
            Private staging bytes are removed before propagation.
    """
    staging_prefix: str = f".{source.commit[:12]}-{identity_sha256[:12]}."
    _remove_stale_work_directories(destination_root, staging_prefix)
    staging: Path = Path(
        tempfile.mkdtemp(
            prefix=staging_prefix,
            suffix=".incomplete",
            dir=destination_root,
        )
    )
    try:
        staged: _StagedSnapshot = _stage_source_snapshot(
            staging,
            destination_root=destination_root,
            components=components,
            source=source,
            identity_payload=identity_payload,
            identity_sha256=identity_sha256,
        )
        existing: SourceSnapshot | None = _reuse_existing_snapshot(
            staged,
        )
        if existing is not None:
            return existing
        return _publish_staged_snapshot(
            staged,
            destination_root=destination_root,
        )
    except BaseException:
        _make_writable_for_cleanup(staging)
        shutil.rmtree(staging, ignore_errors=True)
        raise


def prepare_source_snapshot(
    repository: Path,
    *,
    snapshot_root: Path | None = None,
) -> SourceSnapshot:
    """Atomically publish committed source plus pinned recursive submodules.

    Args:
        repository (Path): Clean superproject root to snapshot.
        snapshot_root (Path | None): Optional explicit storage root. When
            omitted, required environment variable ``STOVE_SOURCE_SNAPSHOTS``
            supplies the durable compute-visible root.

    Returns:
        SourceSnapshot: Existing or newly published authenticated snapshot.

    Raises:
        SourceSnapshotError: Source is dirty, a submodule is uninitialized,
        dirty, or unpinned, configuration is missing, or atomic
        publication/verification fails.
    """
    source_root: Path = repository.expanduser().resolve()
    components: tuple[_Component, ...] = _source_components(source_root)
    local_only: list[_Component] = [
        component for component in components if not component.origin_refs
    ]
    if local_only:
        warnings.warn(
            "source snapshot includes local commits not reachable from an "
            "origin remote-tracking ref; this host can execute them, but a "
            "fresh clone cannot reconstruct: "
            + ", ".join(
                f"{component.path}@{component.commit}" for component in local_only
            ),
            SourceSnapshotPublicationWarning,
            stacklevel=2,
        )
    destination_root: Path = _configured_snapshot_root(snapshot_root)
    _require_snapshot_root_outside_repository(
        destination_root,
        repository=source_root,
    )

    identity_payload: dict[str, object] = _identity_payload(components)
    identity_sha256: str = hashlib.sha256(_canonical_json(identity_payload)).hexdigest()
    source: _Component = next(
        component for component in components if component.path == "."
    )
    destination_root.mkdir(parents=True, exist_ok=True)
    lock_path: Path = destination_root / ".publish.lock"
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return _prepare_source_snapshot_locked(
            destination_root,
            components=components,
            source=source,
            identity_payload=identity_payload,
            identity_sha256=identity_sha256,
        )
