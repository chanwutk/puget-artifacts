"""Build and verify an external cache of the multi-res Cython extension.

Queued jobs execute from recursively read-only source snapshots.  Compiling
``c/geom.pyx`` beside that source would therefore fail and, even in a mutable
checkout, would let concurrent jobs race over one ABI-specific binary.  This
module builds every generated file under an explicit cache root, keys the
artifact by source and runtime identity, and atomically publishes a compact
manifest plus the exact extension binary.

The resulting :class:`CachedGeomArtifact` supplies the two values the runtime
loader needs: ``module_path`` and ``module_sha256``.  The loader independently
rehashes the binary immediately before import, so a cache mutation between
submission and execution fails closed.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json

# MediaLog is fbsource-only; importing it would break this portable HPC package.
# lint-ignore: MediaLogEverywhere
import logging
import os
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import BinaryIO, cast, NamedTuple, Sequence, TypedDict

from stove.progress import report_safe

# Bump this whenever the cache identity or manifest contract changes.
SCHEMA_VERSION: str = "stove-multires-cython-cache-v5"

# Cache paths carry both a compatibility key and a full build key.  Consumers
# can discover ABI-compatible artifacts without importing build-only packages,
# while builds produced by distinct toolchains never alias one another.
_CACHE_DIR_PREFIX: str = "geom-"
_SHA256_PATTERN: re.Pattern[str] = re.compile(r"[0-9a-f]{64}")
# Cache contents form a per-user trust domain.  Builders need write access to
# the root and entry, while consumers need only read/traverse the published
# files.  All modes deliberately exclude group/other write permission.
_PRIVATE_DIRECTORY_MODE: int = stat.S_IRWXU
_PRIVATE_FILE_MODE: int = stat.S_IRUSR | stat.S_IWUSR
_PRIVATE_MODULE_MODE: int = stat.S_IRUSR | stat.S_IXUSR
_UNTRUSTED_WRITE_BITS: int = stat.S_IWGRP | stat.S_IWOTH
# MediaLog is fbsource-only; importing it would break this portable HPC package.
# lint-ignore: MediaLogEverywhere
_LOGGER: logging.Logger = logging.getLogger(__name__)

# Exact keys accepted by the authenticated cache-manifest schema.
_ROOT_MANIFEST_KEYS: set[str] = {
    "schema_version",
    "compatibility_key",
    "cache_key",
    "source",
    "runtime",
    "build",
    "module",
}
_SOURCE_MANIFEST_KEYS: set[str] = {"geom_pyx_sha256", "setup_py_sha256"}
_RUNTIME_MANIFEST_KEYS: set[str] = {
    "python_cache_tag",
    "soabi",
    "extension_suffix",
    "platform_tag",
    "python_version",
}
_BUILD_MANIFEST_KEYS: set[str] = {
    "cython_version",
    "setuptools_version",
    "cc",
    "cflags",
    "ldshared",
    "environment",
}
# Only variables that can change compiler or linker output belong to the build
# identity.  The exact values (including absence) distinguish binary builds.
# Raw PATH and HOME strings are unstable execution plumbing: recording either
# would create duplicates when the same effective toolchain is reached through
# another launcher or home-directory spelling.  PATH can affect tool lookup,
# so the effective compiler command and explicit tool overrides below remain
# identity-bound even though the literal search path does not.
_BUILD_ENVIRONMENT_KEYS: set[str] = {
    "CC",
    "CXX",
    "CPP",
    "LDSHARED",
    "LDCXXSHARED",
    "AR",
    "ARFLAGS",
    "RANLIB",
    "CFLAGS",
    "CPPFLAGS",
    "CXXFLAGS",
    "LDFLAGS",
    "MACOSX_DEPLOYMENT_TARGET",
    "ARCHFLAGS",
    "SDKROOT",
    "CONDA_PREFIX",
    # Header, link, and dynamic-loader search paths are common in Conda and
    # environment-module toolchains.  They affect whether a binary can be
    # built and loaded, so preserve them in both the child environment and the
    # authenticated cache identity.  LD_PRELOAD remains deliberately excluded.
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "LIBRARY_PATH",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "_PYTHON_SYSCONFIGDATA_NAME",
    "_CONDA_PYTHON_SYSCONFIGDATA_NAME",
}
# Only dynamic-loader paths are needed when the isolated validation child
# imports the completed module; compiler header/library paths stay build-only.
_VALIDATION_ENVIRONMENT_KEYS: set[str] = {
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
}
_MODULE_MANIFEST_KEYS: set[str] = {"filename", "sha256", "size_bytes"}


class CachedGeomArtifact(NamedTuple):
    """Verified external geometry-extension artifact.

    Attributes:
        cache_key (str): Full source/runtime/build identity SHA-256.
        cache_dir (Path): Absolute content-addressed artifact directory.
        manifest_path (Path): Absolute compact manifest path.
        manifest_sha256 (str): SHA-256 of the exact manifest bytes.
        module_path (Path): Absolute compiled extension path.
        module_sha256 (str): SHA-256 of the exact extension bytes.
        source_sha256 (str): SHA-256 of ``geom.pyx``.
        setup_sha256 (str): SHA-256 of ``c/setup.py``.
        python_cache_tag (str): CPython implementation cache tag.
        soabi (str): Interpreter extension ABI identifier.
        extension_suffix (str): Exact extension suffix emitted by setuptools.
    """

    cache_key: str
    cache_dir: Path
    manifest_path: Path
    manifest_sha256: str
    module_path: Path
    module_sha256: str
    source_sha256: str
    setup_sha256: str
    python_cache_tag: str
    soabi: str
    extension_suffix: str


class _SourceManifest(TypedDict):
    """Source hashes that participate in the cache identity."""

    geom_pyx_sha256: str
    setup_py_sha256: str


class _RuntimeManifest(TypedDict):
    """Consumer runtime inputs that participate in the cache identity."""

    python_cache_tag: str
    soabi: str
    extension_suffix: str
    platform_tag: str
    python_version: str


# Build environments cross the JSON manifest boundary, so a parameterized map
# is preferable to a process-local record type.  Exact keys are enforced when
# the manifest is read; ``None`` preserves absent-vs-empty override semantics.
_BuildEnvironmentManifest = dict[str, str | None]


class _BuildManifest(TypedDict):
    """Build-only tool metadata recorded without constraining consumers."""

    cython_version: str
    setuptools_version: str
    cc: str
    cflags: str
    ldshared: str
    environment: _BuildEnvironmentManifest


class _ModuleManifest(TypedDict):
    """Published extension filename and integrity metadata."""

    filename: str
    sha256: str
    size_bytes: int


class _CacheManifest(TypedDict):
    """On-disk cache manifest contract."""

    schema_version: str
    compatibility_key: str
    cache_key: str
    source: _SourceManifest
    runtime: _RuntimeManifest
    build: _BuildManifest
    module: _ModuleManifest


class _CompatibilityIdentity(NamedTuple):
    """Inputs and digest shared by ABI-compatible cache artifacts.

    Attributes:
        compatibility_key (str): Source/runtime compatibility SHA-256.
        source (_SourceManifest): Source file hashes.
        runtime (_RuntimeManifest): Consumer runtime identity.
    """

    compatibility_key: str
    source: _SourceManifest
    runtime: _RuntimeManifest


class _CacheIdentity(NamedTuple):
    """Full build-specific identity selecting one cache directory.

    Attributes:
        compatibility_key (str): Source/runtime compatibility SHA-256.
        cache_key (str): Canonical full identity JSON SHA-256.
        source (_SourceManifest): Source file hashes.
        runtime (_RuntimeManifest): Consumer runtime identity.
        build (_BuildManifest): Build-only toolchain identity.
    """

    compatibility_key: str
    cache_key: str
    source: _SourceManifest
    runtime: _RuntimeManifest
    build: _BuildManifest


class _ExecutionEnvironment(NamedTuple):
    """Environment values needed to execute, but not identify, a build.

    Attributes:
        path (str): Executable search path supplied to isolated children.
        home (str | None): Optional home directory supplied to build tools.
    """

    path: str
    home: str | None


class _BuildToolchain(NamedTuple):
    """Locally observable build identity excluding build-package versions.

    Attributes:
        cc (str): Effective compiler command.
        cflags (str): Effective compiler flags.
        ldshared (str): Effective shared-library linker command and flags.
        environment (_BuildEnvironmentManifest): Identity-bound overrides.
    """

    cc: str
    cflags: str
    ldshared: str
    environment: _BuildEnvironmentManifest


class _CacheCandidate(NamedTuple):
    """One manifest-validated compatible cache candidate.

    Attributes:
        cache_dir (Path): Candidate directory awaiting module-byte validation.
        identity (_CacheIdentity): Reconstructed build-specific identity.
    """

    cache_dir: Path
    identity: _CacheIdentity


class _ValidatedManifest(NamedTuple):
    """Validated cache-manifest data needed to authenticate the module.

    Attributes:
        path (Path): Canonical manifest path inside the cache directory.
        contents (bytes): Exact canonical manifest bytes used for its digest.
        filename (str): Safe extension filename relative to the cache directory.
        module_sha256 (str): Expected digest of the compiled extension.
        size_bytes (int): Expected extension size.
    """

    path: Path
    contents: bytes
    filename: str
    module_sha256: str
    size_bytes: int


def _file_sha256(path: Path) -> str:
    """Compute the SHA-256 of a file incrementally.

    Args:
        path (Path): File to hash.

    Returns:
        str: Lowercase hexadecimal SHA-256 digest.
    """
    digest: hashlib._Hash = hashlib.sha256()  # type: ignore[attr-defined]
    with path.open("rb") as handle:
        while True:
            chunk: bytes = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_bytes(value: object) -> bytes:
    """Serialize a JSON-compatible object deterministically and compactly.

    Args:
        value (object): JSON-compatible value.

    Returns:
        bytes: Canonical UTF-8 JSON with no trailing newline.
    """
    text: str = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return text.encode("utf-8")


def _config_string(name: str) -> str:
    """Read one sysconfig value as a stable string.

    Args:
        name (str): ``sysconfig`` variable name.

    Returns:
        str: Empty string for an unset value, otherwise its string form.
    """
    value: object = sysconfig.get_config_var(name)
    return "" if value is None else str(value)


def _current_build_environment() -> _BuildEnvironmentManifest:
    """Capture environment overrides that can change the emitted binary.

    These are compiler overrides recognized by distutils/setuptools or
    platform/Conda selectors needed to preserve the active toolchain.  Missing
    overrides remain JSON ``null`` so absence and an explicit empty string have
    distinct cache identities.  PATH and HOME are deliberately captured by
    :func:`_current_execution_environment` instead because their raw strings
    are unstable identifiers; effective compiler settings remain in the key.

    Returns:
        _BuildEnvironmentManifest: Identity-bound build environment values.
    """
    return {
        "CC": os.environ.get("CC"),
        "CXX": os.environ.get("CXX"),
        "CPP": os.environ.get("CPP"),
        "LDSHARED": os.environ.get("LDSHARED"),
        "LDCXXSHARED": os.environ.get("LDCXXSHARED"),
        "AR": os.environ.get("AR"),
        "ARFLAGS": os.environ.get("ARFLAGS"),
        "RANLIB": os.environ.get("RANLIB"),
        "CFLAGS": os.environ.get("CFLAGS"),
        "CPPFLAGS": os.environ.get("CPPFLAGS"),
        "CXXFLAGS": os.environ.get("CXXFLAGS"),
        "LDFLAGS": os.environ.get("LDFLAGS"),
        "MACOSX_DEPLOYMENT_TARGET": os.environ.get("MACOSX_DEPLOYMENT_TARGET"),
        "ARCHFLAGS": os.environ.get("ARCHFLAGS"),
        "SDKROOT": os.environ.get("SDKROOT"),
        "CONDA_PREFIX": os.environ.get("CONDA_PREFIX"),
        "CPATH": os.environ.get("CPATH"),
        "C_INCLUDE_PATH": os.environ.get("C_INCLUDE_PATH"),
        "CPLUS_INCLUDE_PATH": os.environ.get("CPLUS_INCLUDE_PATH"),
        "LIBRARY_PATH": os.environ.get("LIBRARY_PATH"),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
        "DYLD_LIBRARY_PATH": os.environ.get("DYLD_LIBRARY_PATH"),
        "_PYTHON_SYSCONFIGDATA_NAME": os.environ.get("_PYTHON_SYSCONFIGDATA_NAME"),
        "_CONDA_PYTHON_SYSCONFIGDATA_NAME": os.environ.get(
            "_CONDA_PYTHON_SYSCONFIGDATA_NAME"
        ),
    }


def _current_execution_environment() -> _ExecutionEnvironment:
    """Capture non-identity environment needed to launch build children.

    Returns:
        _ExecutionEnvironment: Current executable search path and optional home.
    """
    return _ExecutionEnvironment(
        path=os.environ.get("PATH", os.defpath),
        home=os.environ.get("HOME"),
    )


def _effective_tool_value(
    override: str | None,
    config_name: str,
) -> str:
    """Return an environment compiler override or its sysconfig default.

    Args:
        override (str | None): Captured environment override, when present.
        config_name (str): Corresponding interpreter ``sysconfig`` key.

    Returns:
        str: Effective tool or flags string represented in the cache key.
    """
    return override if override is not None else _config_string(config_name)


def _canonicalize_tool_command(
    command: str,
    execution_environment: _ExecutionEnvironment,
) -> str:
    """Bind a compiler command to the executable selected by PATH.

    Literal PATH is unstable and excluded from the cache key, but changing PATH
    can still select a different binary for a bare command such as ``gcc``.
    Resolving the leading executable to a canonical absolute path preserves the
    meaningful distinction without keying on unrelated search-path entries.
    An unresolved or syntactically invalid command is retained verbatim so the
    eventual build reports the authoritative tool error.

    Args:
        command (str): Effective compiler or linker command string.
        execution_environment (_ExecutionEnvironment): PATH used by the build.

    Returns:
        str: Command with a canonical executable path when resolvable.
    """
    try:
        parts: list[str] = shlex.split(command)
    except ValueError:
        return command
    if not parts:
        return command
    executable: str | None = shutil.which(
        parts[0],
        path=execution_environment.path,
    )
    if executable is None:
        return command
    try:
        canonical_executable: str = str(Path(executable).resolve(strict=True))
    except (OSError, RuntimeError):
        return command
    return shlex.join([canonical_executable, *parts[1:]])


def _current_build_toolchain(
    environment: _BuildEnvironmentManifest | None = None,
    execution_environment: _ExecutionEnvironment | None = None,
) -> _BuildToolchain:
    """Describe locally observable compiler inputs without build packages.

    This subset lets a pure consumer prefer a cache artifact produced with its
    current compiler configuration without importing or requiring Cython and
    setuptools.  Package versions refine the choice only when multiple valid
    candidates share this same subset.

    Args:
        environment (_BuildEnvironmentManifest | None): Previously captured
            identity-bound environment, or ``None`` to capture it now.
        execution_environment (_ExecutionEnvironment | None): PATH used to
            resolve compiler/linker executables, or ``None`` to capture it now.

    Returns:
        _BuildToolchain: Effective compiler, flags, linker, and overrides.
    """
    build_environment: _BuildEnvironmentManifest = (
        _current_build_environment() if environment is None else environment
    )
    launch_environment: _ExecutionEnvironment = (
        _current_execution_environment()
        if execution_environment is None
        else execution_environment
    )
    environment_cflags: str = build_environment["CFLAGS"] or ""
    environment_cppflags: str = build_environment["CPPFLAGS"] or ""
    environment_ldflags: str = build_environment["LDFLAGS"] or ""
    base_cflags: str = _config_string("CFLAGS")
    base_ldshared: str = _effective_tool_value(
        build_environment["LDSHARED"], "LDSHARED"
    )
    return _BuildToolchain(
        cc=_canonicalize_tool_command(
            _effective_tool_value(build_environment["CC"], "CC"),
            launch_environment,
        ),
        cflags=" ".join(
            part
            for part in (base_cflags, environment_cflags, environment_cppflags)
            if part
        ),
        ldshared=_canonicalize_tool_command(
            " ".join(part for part in (base_ldshared, environment_ldflags) if part),
            launch_environment,
        ),
        environment=build_environment,
    )


def _current_compatibility_identity() -> _CompatibilityIdentity:
    """Describe source and consumer ABI identity for this interpreter.

    Returns:
        _CompatibilityIdentity: Consumer compatibility inputs and digest.

    Raises:
        RuntimeError: If required interpreter ABI metadata is unavailable.
    """
    source_dir: Path = Path(__file__).resolve().parent / "c"
    geom_pyx: Path = source_dir / "geom.pyx"
    setup_py: Path = source_dir / "setup.py"
    if not geom_pyx.is_file() or not setup_py.is_file():
        raise RuntimeError(f"Cython geometry sources are incomplete under {source_dir}")

    python_cache_tag_value: str | None = sys.implementation.cache_tag
    soabi_value: str = _config_string("SOABI")
    extension_suffix_value: str = _config_string("EXT_SUFFIX")
    if not python_cache_tag_value or not soabi_value or not extension_suffix_value:
        raise RuntimeError(
            "interpreter lacks cache_tag, SOABI, or EXT_SUFFIX required for "
            "a safe Cython cache key"
        )
    source: _SourceManifest = {
        "geom_pyx_sha256": _file_sha256(geom_pyx),
        "setup_py_sha256": _file_sha256(setup_py),
    }
    runtime: _RuntimeManifest = {
        "python_cache_tag": python_cache_tag_value,
        "soabi": soabi_value,
        "extension_suffix": extension_suffix_value,
        "platform_tag": sysconfig.get_platform(),
        "python_version": platform.python_version(),
    }
    identity_document: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "source": source,
        "runtime": runtime,
    }
    compatibility_key: str = hashlib.sha256(
        _canonical_json_bytes(identity_document)
    ).hexdigest()
    return _CompatibilityIdentity(
        compatibility_key=compatibility_key,
        source=source,
        runtime=runtime,
    )


def _safe_python_flags(
    python_version: tuple[int, int] | None = None,
) -> tuple[str, str]:
    """Return flags that prevent unsafe current-directory imports.

    Python 3.11 introduced ``-P``.  Python 3.10 must instead use isolated mode
    (``-I``), which also suppresses the script/current directory and ignores
    Python-specific environment injection.  ``-B`` prevents bytecode writes in
    both modes.

    Args:
        python_version (tuple[int, int] | None): Major/minor version to select,
            or ``None`` for the running interpreter.

    Returns:
        tuple[str, str]: Safe-path or isolated-mode flag followed by ``-B``.
    """
    version: tuple[int, int] = (
        (sys.version_info.major, sys.version_info.minor)
        if python_version is None
        else python_version
    )
    return ("-P", "-B") if version >= (3, 11) else ("-I", "-B")


def _probe_build_package_versions(
    environment: _BuildEnvironmentManifest,
    *,
    execution_environment: _ExecutionEnvironment | None = None,
    probe_root: Path | None = None,
) -> tuple[str, str]:
    """Read build-package versions in the exact sanitized child environment.

    Querying distribution metadata in the parent is unsafe because ambient
    ``PYTHONPATH`` or ``PYTHONHOME`` can make it observe a different Cython or
    setuptools installation than the isolated setup child.  Running the imports
    with the same Python flags and environment used for compilation makes the
    recorded versions describe the tools that will actually build the module.

    Args:
        environment (_BuildEnvironmentManifest): Captured compiler environment.
        execution_environment (_ExecutionEnvironment | None): Non-identity
            launch values, or ``None`` to capture them now.
        probe_root (Path | None): Optional trusted parent for probe scratch.

    Returns:
        tuple[str, str]: Imported Cython and setuptools versions.

    Raises:
        RuntimeError: If the child cannot import the packages or report two
            non-empty version strings.
    """
    version_code: str = (
        "import json; "
        "import Cython; "
        "import setuptools; "
        "print(json.dumps([Cython.__version__, setuptools.__version__], "
        "separators=(',', ':')))"
    )
    launch_environment: _ExecutionEnvironment = (
        _current_execution_environment()
        if execution_environment is None
        else execution_environment
    )
    try:
        with tempfile.TemporaryDirectory(
            prefix=".stove-cython-toolchain.",
            dir=probe_root,
        ) as probe_dir_raw:
            probe_dir: Path = Path(probe_dir_raw)
            child_environment: dict[str, str] = _build_subprocess_environment(
                environment,
                launch_environment,
                probe_dir,
            )
            command: list[str] = [
                sys.executable,
                *_safe_python_flags(),
                "-c",
                version_code,
            ]
            process: subprocess.CompletedProcess[str] = subprocess.run(
                command,
                env=child_environment,
                capture_output=True,
                text=True,
                check=False,
            )
    except OSError as exc:
        raise RuntimeError("could not probe sanitized Cython build tools") from exc
    if process.returncode != 0:
        isolation_mode: str = _safe_python_flags()[0]
        raise RuntimeError(
            "building the geom cache requires Cython and setuptools importable "
            f"by {sys.executable} in sanitized {isolation_mode} mode:\n"
            f"--- stdout ---\n{process.stdout}\n"
            f"--- stderr ---\n{process.stderr}"
        )
    try:
        decoded: object = json.loads(process.stdout)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("sanitized build-tool probe returned invalid JSON") from exc
    if (
        not isinstance(decoded, list)
        or len(decoded) != 2
        or not all(isinstance(value, str) and value for value in decoded)
    ):
        raise RuntimeError(
            "sanitized build-tool probe did not return two non-empty versions"
        )
    versions: list[str] = cast(list[str], decoded)
    return versions[0], versions[1]


def _current_build_metadata(
    environment: _BuildEnvironmentManifest | None = None,
    *,
    execution_environment: _ExecutionEnvironment | None = None,
    probe_root: Path | None = None,
) -> _BuildManifest:
    """Describe build tools used only when compiling a missing artifact.

    Args:
        environment (_BuildEnvironmentManifest | None): Previously captured
            allowlisted environment, or ``None`` to capture it now.
        execution_environment (_ExecutionEnvironment | None): Non-identity
            launch values, or ``None`` to capture them now.
        probe_root (Path | None): Optional trusted parent for the private
            tool-version probe directory.

    Returns:
        _BuildManifest: Compiler, flags, and Python build-package versions.

    Raises:
        RuntimeError: If the sanitized child cannot import Cython or setuptools.
    """
    build_environment: _BuildEnvironmentManifest = (
        _current_build_environment() if environment is None else environment
    )
    launch_environment: _ExecutionEnvironment = (
        _current_execution_environment()
        if execution_environment is None
        else execution_environment
    )
    cython_version, setuptools_version = _probe_build_package_versions(
        build_environment,
        execution_environment=launch_environment,
        probe_root=probe_root,
    )
    toolchain: _BuildToolchain = _current_build_toolchain(
        build_environment,
        launch_environment,
    )
    return {
        "cython_version": cython_version,
        "setuptools_version": setuptools_version,
        "cc": toolchain.cc,
        "cflags": toolchain.cflags,
        "ldshared": toolchain.ldshared,
        "environment": toolchain.environment,
    }


def _cache_identity(
    compatibility: _CompatibilityIdentity,
    build: _BuildManifest,
) -> _CacheIdentity:
    """Combine consumer compatibility and toolchain metadata into one key.

    Args:
        compatibility (_CompatibilityIdentity): Source and runtime identity.
        build (_BuildManifest): Exact toolchain metadata.

    Returns:
        _CacheIdentity: Full build-specific cache identity.
    """
    identity_document: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "source": compatibility.source,
        "runtime": compatibility.runtime,
        "build": build,
    }
    cache_key: str = hashlib.sha256(
        _canonical_json_bytes(identity_document)
    ).hexdigest()
    return _CacheIdentity(
        compatibility_key=compatibility.compatibility_key,
        cache_key=cache_key,
        source=compatibility.source,
        runtime=compatibility.runtime,
        build=build,
    )


def _repository_root() -> Path:
    """Return the repository or immutable-snapshot root containing this module.

    Returns:
        Path: Absolute source root.
    """
    return Path(__file__).resolve().parents[3]


def _validate_trusted_stat(
    path: Path,
    path_stat: os.stat_result,
    label: str,
) -> None:
    """Require one cache path to belong exclusively to the current user.

    Args:
        path (Path): Path represented by ``path_stat``.
        path_stat (os.stat_result): Non-following or descriptor-bound metadata.
        label (str): Human-readable path kind for error messages.

    Returns:
        None.

    Raises:
        RuntimeError: If another user owns the path or group/other can write it.
    """
    effective_uid: int = os.geteuid()
    if path_stat.st_uid != effective_uid:
        raise RuntimeError(
            f"{label} must be owned by euid {effective_uid}: {path} is owned by "
            f"uid {path_stat.st_uid}"
        )
    if path_stat.st_mode & _UNTRUSTED_WRITE_BITS:
        mode: int = stat.S_IMODE(path_stat.st_mode)
        raise RuntimeError(
            f"{label} must not be group/other-writable: {path} has mode {mode:#05o}"
        )


def _require_trusted_lstat(path: Path, label: str) -> os.stat_result:
    """Read and validate metadata without following a final symlink.

    Args:
        path (Path): Cache path to inspect.
        label (str): Human-readable path kind for error messages.

    Returns:
        os.stat_result: Trusted non-symlink path metadata.

    Raises:
        RuntimeError: If the path is absent, a symlink, foreign-owned, or
            group/other-writable.
    """
    try:
        path_stat: os.stat_result = path.lstat()
    except OSError as exc:
        raise RuntimeError(f"{label} is absent or unreadable: {path}") from exc
    if stat.S_ISLNK(path_stat.st_mode):
        raise RuntimeError(f"{label} must not be a symlink: {path}")
    _validate_trusted_stat(path, path_stat, label)
    return path_stat


def _require_trusted_directory(path: Path, label: str) -> os.stat_result:
    """Require an owner-controlled, non-symlink directory.

    Args:
        path (Path): Directory path to inspect.
        label (str): Human-readable path kind for error messages.

    Returns:
        os.stat_result: Trusted directory metadata.

    Raises:
        RuntimeError: If the path is untrusted or not a directory.
    """
    path_stat: os.stat_result = _require_trusted_lstat(path, label)
    if not stat.S_ISDIR(path_stat.st_mode):
        raise RuntimeError(f"{label} is not a directory: {path}")
    return path_stat


def _require_trusted_regular_file(path: Path, label: str) -> os.stat_result:
    """Require an owner-controlled, non-symlink regular file.

    Args:
        path (Path): Regular-file path to inspect.
        label (str): Human-readable path kind for error messages.

    Returns:
        os.stat_result: Trusted regular-file metadata.

    Raises:
        RuntimeError: If the path is untrusted or not a regular file.
    """
    path_stat: os.stat_result = _require_trusted_lstat(path, label)
    if not stat.S_ISREG(path_stat.st_mode):
        raise RuntimeError(f"{label} is not a regular file: {path}")
    return path_stat


def _open_trusted_lock(lock_path: Path) -> BinaryIO:
    """Open or create one owner-private persistent cache lock.

    The lock inode intentionally remains after use.  Unlinking it after
    unlocking lets a waiter retain the old inode while a newcomer locks a new
    inode at the same name, defeating mutual exclusion.

    Args:
        lock_path (Path): Lock path inside an already trusted cache root.

    Returns:
        BinaryIO: Open descriptor suitable for ``fcntl.flock``.

    Raises:
        RuntimeError: If the lock cannot be opened without following a symlink,
            or its descriptor is not an owner-controlled regular file.
    """
    if lock_path.is_symlink():
        raise RuntimeError(f"could not safely open Cython cache lock {lock_path}")
    flags: int = os.O_RDWR | os.O_CREAT
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor: int = os.open(lock_path, flags, _PRIVATE_FILE_MODE)
    except OSError as exc:
        raise RuntimeError(
            f"could not safely open Cython cache lock {lock_path}"
        ) from exc
    try:
        lock_stat: os.stat_result = os.fstat(descriptor)
        if not stat.S_ISREG(lock_stat.st_mode):
            raise RuntimeError(f"Cython cache lock is not a regular file: {lock_path}")
        _validate_trusted_stat(lock_path, lock_stat, "Cython cache lock")
        return cast(BinaryIO, os.fdopen(descriptor, "r+b"))
    except Exception:
        os.close(descriptor)
        raise


def _normalize_output_root(output_root: Path, *, create: bool) -> Path:
    """Resolve and validate an external cache root.

    Args:
        output_root (Path): Requested cache root.
        create (bool): Create the directory when it does not exist.

    Returns:
        Path: Absolute canonical directory.

    Raises:
        RuntimeError: If the root is absent when ``create`` is False, is
            contained by the source tree, or is not an owner-controlled,
            non-symlink directory.
    """
    expanded: Path = output_root.expanduser()
    # ``exists()`` is false for a dangling symlink, so inspect it directly
    # before ``resolve()`` can erase the evidence of the unsafe final link.
    if expanded.is_symlink():
        raise RuntimeError(f"Cython cache root must not be a symlink: {expanded}")
    try:
        resolved: Path = expanded.resolve()
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(f"could not resolve Cython cache root: {expanded}") from exc
    source_root: Path = _repository_root()
    if resolved == source_root or source_root in resolved.parents:
        raise RuntimeError(
            f"Cython cache root must be outside the source tree {source_root}: "
            f"{resolved}"
        )
    if create:
        try:
            resolved.mkdir(
                mode=_PRIVATE_DIRECTORY_MODE,
                parents=True,
                exist_ok=True,
            )
        except OSError as exc:
            raise RuntimeError(
                f"could not create Cython cache root: {resolved}"
            ) from exc
    _require_trusted_directory(resolved, "Cython cache root")
    return resolved


def _require_dict(value: object, label: str) -> dict[str, object]:
    """Validate one decoded JSON object.

    Args:
        value (object): Decoded JSON value.
        label (str): Human-readable manifest field path.

    Returns:
        dict[str, object]: Validated string-keyed mapping.

    Raises:
        RuntimeError: If ``value`` is not an object with string keys.
    """
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise RuntimeError(f"cache manifest field {label} must be an object")
    # ``json.loads`` is necessarily dynamic; the checks above establish the
    # key type, while each value is validated before it is consumed below.
    return cast(dict[str, object], value)


def _require_exact_keys(
    value: dict[str, object],
    expected: set[str],
    label: str,
) -> None:
    """Require a manifest object to have exactly its schema keys.

    Args:
        value (dict[str, object]): Decoded object.
        expected (set[str]): Exact allowed and required keys.
        label (str): Human-readable manifest field path.

    Returns:
        None.

    Raises:
        RuntimeError: If keys are missing or unexpected.
    """
    actual: set[str] = set(value)
    if actual != expected:
        raise RuntimeError(
            f"cache manifest field {label} has keys {sorted(actual)}; "
            f"expected {sorted(expected)}"
        )


def _require_string(
    value: object,
    label: str,
    *,
    allow_empty: bool = False,
) -> str:
    """Validate a manifest string, optionally permitting an empty value.

    Args:
        value (object): Decoded JSON value.
        label (str): Human-readable manifest field path.
        allow_empty (bool): Whether the field may be the empty string.

    Returns:
        str: Validated string.

    Raises:
        RuntimeError: If ``value`` is not a string or is empty when forbidden.
    """
    if not isinstance(value, str):
        raise RuntimeError(f"cache manifest field {label} must be a string")
    if not allow_empty and not value:
        raise RuntimeError(f"cache manifest field {label} must be a non-empty string")
    return value


def _require_optional_string(value: object, label: str) -> str | None:
    """Validate a manifest value that distinguishes absent from empty.

    Args:
        value (object): Decoded JSON value.
        label (str): Human-readable manifest field path.

    Returns:
        str | None: Validated string or JSON-null sentinel.

    Raises:
        RuntimeError: If ``value`` is neither a string nor ``None``.
    """
    if value is not None and not isinstance(value, str):
        raise RuntimeError(f"cache manifest field {label} must be a string or null")
    return value


def _require_sha256(value: object, label: str) -> str:
    """Validate a canonical lowercase SHA-256 manifest field.

    Args:
        value (object): Decoded JSON value.
        label (str): Human-readable manifest field path.

    Returns:
        str: Validated digest.

    Raises:
        RuntimeError: If the field is not exactly 64 lowercase hex characters.
    """
    digest: str = _require_string(value, label)
    if _SHA256_PATTERN.fullmatch(digest) is None:
        raise RuntimeError(
            f"cache manifest field {label} must be 64 lowercase hex characters"
        )
    return digest


def _require_size(value: object, label: str) -> int:
    """Validate a positive byte-size manifest field.

    Args:
        value (object): Decoded JSON value.
        label (str): Human-readable manifest field path.

    Returns:
        int: Validated positive size.

    Raises:
        RuntimeError: If the value is not a positive integer.
    """
    if type(value) is not int or value <= 0:
        raise RuntimeError(f"cache manifest field {label} must be a positive integer")
    return value


def _validate_cache_directory(cache_dir: Path, identity: _CacheIdentity) -> Path:
    """Validate a cache directory and return its manifest path.

    Args:
        cache_dir (Path): Expected content-addressed directory.
        identity (_CacheIdentity): Expected build-specific identity.

    Returns:
        Path: Expected manifest path inside the validated directory.

    Raises:
        RuntimeError: If the directory or manifest path is absent or unsafe.
    """
    _require_trusted_directory(cache_dir, "cached geom directory")
    expected_dir_name: str = (
        f"{_CACHE_DIR_PREFIX}{identity.compatibility_key}-{identity.cache_key}"
    )
    if cache_dir.name != expected_dir_name:
        raise RuntimeError(
            f"cached geom directory name mismatch: expected {expected_dir_name}, "
            f"got {cache_dir.name}"
        )
    manifest_path: Path = cache_dir / "manifest.json"
    return manifest_path


def _read_cache_manifest(manifest_path: Path) -> tuple[bytes, dict[str, object]]:
    """Read a cache manifest and enforce its canonical JSON representation.

    Args:
        manifest_path (Path): Existing non-symlink manifest path.

    Returns:
        tuple[bytes, dict[str, object]]: Exact bytes and validated root object.

    Raises:
        RuntimeError: If the manifest cannot be decoded or is non-canonical.
    """
    _require_trusted_regular_file(manifest_path, "cached geom manifest")
    try:
        manifest_bytes: bytes = manifest_path.read_bytes()
        decoded: object = json.loads(manifest_bytes)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"could not read cached geom manifest {manifest_path}"
        ) from exc
    # Code-only JSON stays one compact line. Reject pretty-printed or padded
    # variants so the manifest digest has one canonical representation.
    if manifest_bytes != _canonical_json_bytes(decoded) + b"\n":
        raise RuntimeError(f"cached geom manifest is not canonical: {manifest_path}")

    manifest: dict[str, object] = _require_dict(decoded, "root")
    _require_exact_keys(manifest, _ROOT_MANIFEST_KEYS, "root")
    return manifest_bytes, manifest


def _validate_manifest_identity(
    manifest: dict[str, object],
    manifest_path: Path,
    identity: _CacheIdentity,
) -> None:
    """Authenticate a manifest's schema and complete build identity.

    Args:
        manifest (dict[str, object]): Validated root manifest object.
        manifest_path (Path): Path used in actionable error messages.
        identity (_CacheIdentity): Expected source/runtime/build identity.

    Returns:
        None.

    Raises:
        RuntimeError: If any identity field is invalid or mismatched.
    """
    schema_version: str = _require_string(manifest["schema_version"], "schema_version")
    compatibility_key: str = _require_sha256(
        manifest["compatibility_key"], "compatibility_key"
    )
    cache_key: str = _require_sha256(manifest["cache_key"], "cache_key")
    if (
        schema_version != SCHEMA_VERSION
        or compatibility_key != identity.compatibility_key
        or cache_key != identity.cache_key
    ):
        raise RuntimeError(
            f"cached geom identity mismatch in {manifest_path}: "
            f"schema={schema_version!r}, compatibility_key={compatibility_key}, "
            f"cache_key={cache_key}"
        )

    source_raw: dict[str, object] = _require_dict(manifest["source"], "source")
    _require_exact_keys(source_raw, _SOURCE_MANIFEST_KEYS, "source")
    source: _SourceManifest = {
        "geom_pyx_sha256": _require_sha256(
            source_raw["geom_pyx_sha256"], "source.geom_pyx_sha256"
        ),
        "setup_py_sha256": _require_sha256(
            source_raw["setup_py_sha256"], "source.setup_py_sha256"
        ),
    }
    if source != identity.source:
        raise RuntimeError(f"cached geom source identity mismatch in {manifest_path}")

    runtime_raw: dict[str, object] = _require_dict(manifest["runtime"], "runtime")
    _require_exact_keys(runtime_raw, _RUNTIME_MANIFEST_KEYS, "runtime")
    runtime: _RuntimeManifest = {
        key: _require_string(runtime_raw[key], f"runtime.{key}")
        for key in _RUNTIME_MANIFEST_KEYS
    }  # type: ignore[reportAssignmentType]
    if runtime != identity.runtime:
        raise RuntimeError(f"cached geom runtime identity mismatch in {manifest_path}")

    build: _BuildManifest = _require_build_manifest(manifest, manifest_path)
    if build != identity.build:
        raise RuntimeError(f"cached geom build identity mismatch in {manifest_path}")


def _require_build_manifest(
    manifest: dict[str, object], manifest_path: Path
) -> _BuildManifest:
    """Validate and return recorded build metadata.

    Consumers verify that the self-recorded build metadata and content key are
    internally consistent; this is not independent toolchain attestation.
    Compatibility is determined by source and interpreter ABI, so resolution
    must not require build-only Cython and setuptools packages to be installed.

    Args:
        manifest (dict[str, object]): Authenticated root manifest object.
        manifest_path (Path): Path used in actionable error messages.

    Returns:
        _BuildManifest: Validated build-tool identity.

    Raises:
        RuntimeError: If build metadata is absent or malformed.
    """
    build_raw: dict[str, object] = _require_dict(manifest["build"], "build")
    _require_exact_keys(build_raw, _BUILD_MANIFEST_KEYS, "build")
    environment_raw: dict[str, object] = _require_dict(
        build_raw["environment"], "build.environment"
    )
    _require_exact_keys(
        environment_raw,
        _BUILD_ENVIRONMENT_KEYS,
        "build.environment",
    )
    environment_values: dict[str, str | None] = {
        key: _require_optional_string(
            environment_raw[key],
            f"build.environment.{key}",
        )
        for key in _BUILD_ENVIRONMENT_KEYS
    }
    environment: _BuildEnvironmentManifest = cast(
        _BuildEnvironmentManifest,
        environment_values,
    )
    return {
        "cython_version": _require_string(
            build_raw["cython_version"], "build.cython_version"
        ),
        "setuptools_version": _require_string(
            build_raw["setuptools_version"], "build.setuptools_version"
        ),
        # Some valid Python distributions leave these sysconfig fields unset.
        # The keys remain mandatory because their empty values still
        # participate in the authenticated build identity.
        "cc": _require_string(build_raw["cc"], "build.cc", allow_empty=True),
        "cflags": _require_string(
            build_raw["cflags"], "build.cflags", allow_empty=True
        ),
        "ldshared": _require_string(
            build_raw["ldshared"], "build.ldshared", allow_empty=True
        ),
        "environment": environment,
    }


def _identity_from_cached_manifest(
    cache_dir: Path,
    compatibility: _CompatibilityIdentity,
) -> _CacheIdentity:
    """Recover a full candidate identity without local build packages.

    Args:
        cache_dir (Path): Candidate directory under the external cache root.
        compatibility (_CompatibilityIdentity): Current source/runtime identity.

    Returns:
        _CacheIdentity: Build-specific identity reconstructed from the manifest.

    Raises:
        RuntimeError: If the candidate path, manifest, or identity is unsafe.
    """
    _require_trusted_directory(cache_dir, "cached geom directory")
    manifest_path: Path = cache_dir / "manifest.json"
    _, manifest = _read_cache_manifest(manifest_path)
    build: _BuildManifest = _require_build_manifest(manifest, manifest_path)
    identity: _CacheIdentity = _cache_identity(compatibility, build)
    expected_manifest_path: Path = _validate_cache_directory(cache_dir, identity)
    if expected_manifest_path != manifest_path:
        raise RuntimeError(
            f"cached geom manifest path mismatch: {expected_manifest_path}"
        )
    _validate_manifest_identity(manifest, manifest_path, identity)
    _validate_module_manifest(manifest, manifest_path, identity)
    return identity


def _validate_module_manifest(
    manifest: dict[str, object],
    manifest_path: Path,
    identity: _CacheIdentity,
) -> tuple[str, str, int]:
    """Validate and extract the extension-specific manifest fields.

    Args:
        manifest (dict[str, object]): Authenticated root manifest object.
        manifest_path (Path): Path used in actionable error messages.
        identity (_CacheIdentity): Expected runtime identity.

    Returns:
        tuple[str, str, int]: Filename, SHA-256, and expected byte size.

    Raises:
        RuntimeError: If the module object or filename is invalid.
    """
    module_raw: dict[str, object] = _require_dict(manifest["module"], "module")
    _require_exact_keys(module_raw, _MODULE_MANIFEST_KEYS, "module")
    filename: str = _require_string(module_raw["filename"], "module.filename")
    if Path(filename).name != filename or filename != (
        f"geom{identity.runtime['extension_suffix']}"
    ):
        raise RuntimeError(f"cached geom module filename is unsafe: {filename!r}")
    module_sha256: str = _require_sha256(module_raw["sha256"], "module.sha256")
    size_bytes: int = _require_size(module_raw["size_bytes"], "module.size_bytes")
    return filename, module_sha256, size_bytes


def _validate_cached_module(
    cache_dir: Path,
    manifest: _ValidatedManifest,
) -> Path:
    """Authenticate the compiled extension described by a cache manifest.

    Args:
        cache_dir (Path): Validated cache directory.
        manifest (_ValidatedManifest): Validated manifest fields.

    Returns:
        Path: Authenticated regular extension path.

    Raises:
        RuntimeError: If the extension is absent, unsafe, or mismatched.
    """
    module_path: Path = cache_dir / manifest.filename
    module_stat: os.stat_result = _require_trusted_regular_file(
        module_path, "cached geom module"
    )
    if module_stat.st_size != manifest.size_bytes:
        raise RuntimeError(
            f"cached geom module size mismatch for {module_path}: "
            f"expected {manifest.size_bytes}, got {module_stat.st_size}"
        )
    actual_module_sha256: str = _file_sha256(module_path)
    if actual_module_sha256 != manifest.module_sha256:
        raise RuntimeError(
            f"cached geom module SHA-256 mismatch for {module_path}: "
            f"expected {manifest.module_sha256}, got {actual_module_sha256}"
        )
    return module_path


def _validate_cached_dir(
    cache_dir: Path,
    identity: _CacheIdentity,
) -> CachedGeomArtifact:
    """Validate one published cache directory against the current identity.

    Args:
        cache_dir (Path): Expected content-addressed directory.
        identity (_CacheIdentity): Current source/runtime identity.

    Returns:
        CachedGeomArtifact: Fully verified public artifact descriptor.

    Raises:
        RuntimeError: If any path, schema field, identity, size, or digest is
            missing or mismatched.
    """
    manifest_path: Path = _validate_cache_directory(cache_dir, identity)
    manifest_bytes, manifest = _read_cache_manifest(manifest_path)
    _validate_manifest_identity(manifest, manifest_path, identity)
    filename, module_sha256, size_bytes = _validate_module_manifest(
        manifest, manifest_path, identity
    )
    validated_manifest: _ValidatedManifest = _ValidatedManifest(
        path=manifest_path,
        contents=manifest_bytes,
        filename=filename,
        module_sha256=module_sha256,
        size_bytes=size_bytes,
    )
    module_path: Path = _validate_cached_module(cache_dir, validated_manifest)
    manifest_sha256: str = hashlib.sha256(validated_manifest.contents).hexdigest()
    return CachedGeomArtifact(
        cache_key=identity.cache_key,
        cache_dir=cache_dir,
        manifest_path=validated_manifest.path,
        manifest_sha256=manifest_sha256,
        module_path=module_path,
        module_sha256=validated_manifest.module_sha256,
        source_sha256=identity.source["geom_pyx_sha256"],
        setup_sha256=identity.source["setup_py_sha256"],
        python_cache_tag=identity.runtime["python_cache_tag"],
        soabi=identity.runtime["soabi"],
        extension_suffix=identity.runtime["extension_suffix"],
    )


def _matches_build_toolchain(
    candidate: _BuildManifest,
    current: _BuildToolchain,
) -> bool:
    """Return whether cached metadata matches locally observable tool inputs.

    Args:
        candidate (_BuildManifest): Validated candidate build metadata.
        current (_BuildToolchain): Current compiler inputs without packages.

    Returns:
        bool: True when every locally observable toolchain field matches.
    """
    return (
        candidate["cc"] == current.cc
        and candidate["cflags"] == current.cflags
        and candidate["ldshared"] == current.ldshared
        and candidate["environment"] == current.environment
    )


def _order_cached_candidates(
    candidates: list[_CacheCandidate],
) -> list[_CacheCandidate]:
    """Rank the closest current builds before deterministic fallbacks.

    A consumer can always compare compiler inputs because that requires only
    ``sysconfig`` and environment strings.  If several valid candidates share
    those inputs, a best-effort sanitized package probe distinguishes the exact
    Cython/setuptools build when those packages are installed.  A consumer
    without build packages instead keeps the stable cache-key ordering.

    Args:
        candidates (list[_CacheCandidate]): Manifest-validated candidates.

    Returns:
        list[_CacheCandidate]: Every candidate in deterministic priority order.
    """
    ordered: list[_CacheCandidate] = sorted(
        candidates,
        key=lambda candidate: candidate.identity.cache_key,
    )
    if len(ordered) == 1:
        return ordered

    build_environment: _BuildEnvironmentManifest = _current_build_environment()
    execution_environment: _ExecutionEnvironment = _current_execution_environment()
    current_toolchain: _BuildToolchain = _current_build_toolchain(
        build_environment,
        execution_environment,
    )
    matching: list[_CacheCandidate] = [
        candidate
        for candidate in ordered
        if _matches_build_toolchain(candidate.identity.build, current_toolchain)
    ]
    if len(matching) == 1:
        preferred: _CacheCandidate = matching[0]
        return [
            preferred,
            *(candidate for candidate in ordered if candidate != preferred),
        ]
    if not matching:
        return ordered

    exact: _CacheCandidate | None = None
    try:
        current_build: _BuildManifest = _current_build_metadata(
            build_environment,
            execution_environment=execution_environment,
        )
    except RuntimeError as exc:
        _LOGGER.debug(
            "could not refine compatible Cython cache selection with local "
            "build-package versions: %s",
            exc,
        )
    else:
        for candidate in matching:
            if candidate.identity.build == current_build:
                exact = candidate
                break
    preferred_candidates: list[_CacheCandidate] = matching
    if exact is not None:
        preferred_candidates = [
            exact,
            *(candidate for candidate in matching if candidate != exact),
        ]
    matching_set: set[Path] = {
        candidate.cache_dir for candidate in preferred_candidates
    }
    return [
        *preferred_candidates,
        *(
            candidate
            for candidate in ordered
            if candidate.cache_dir not in matching_set
        ),
    ]


def resolve_cached_geom(output_root: Path) -> CachedGeomArtifact:
    """Resolve and fully verify the cache entry for the current source/runtime.

    More than one build-tool variant may share the same source/runtime
    compatibility identity.  Candidates are authenticated independently so a
    corrupt sibling cannot deny service to a valid artifact.  Selection prefers
    the current toolchain, refines equal toolchains with build-package versions
    when those packages are available, and otherwise uses stable cache-key
    ordering without requiring build packages or filesystem timestamps.

    Args:
        output_root (Path): Existing external cache root.

    Returns:
        CachedGeomArtifact: Verified current artifact.

    Raises:
        RuntimeError: If the root is unsafe, no candidate exists, or every
            compatible candidate is invalid.
    """
    root: Path = _normalize_output_root(output_root, create=False)
    compatibility: _CompatibilityIdentity = _current_compatibility_identity()
    candidate_prefix: str = f"{_CACHE_DIR_PREFIX}{compatibility.compatibility_key}-"
    candidates: tuple[Path, ...] = tuple(sorted(root.glob(f"{candidate_prefix}*")))
    if not candidates:
        raise RuntimeError(
            "expected at least one compatible Cython cache entry for "
            f"{compatibility.compatibility_key}"
        )

    parsed: list[_CacheCandidate] = []
    rejected: list[tuple[Path, str]] = []
    for cache_dir in candidates:
        try:
            identity: _CacheIdentity = _identity_from_cached_manifest(
                cache_dir, compatibility
            )
        except (OSError, RuntimeError) as exc:
            rejected.append((cache_dir, str(exc)))
            continue
        parsed.append(_CacheCandidate(cache_dir=cache_dir, identity=identity))
    if not parsed:
        details: str = "\n".join(
            f"  {path.name!r}: {message}" for path, message in rejected
        )
        raise RuntimeError(
            "no valid compatible Cython cache entry for "
            f"{compatibility.compatibility_key}; rejected candidates:\n{details}"
        )

    # Hash and authenticate module bytes only in priority order.  Validating
    # every sibling eagerly makes a damaged low-priority entry both expensive
    # and capable of denying service to an otherwise usable cache.
    for candidate in _order_cached_candidates(parsed):
        try:
            return _validate_cached_dir(candidate.cache_dir, candidate.identity)
        except (OSError, RuntimeError) as exc:
            rejected.append((candidate.cache_dir, str(exc)))
    details = "\n".join(f"  {path.name!r}: {message}" for path, message in rejected)
    raise RuntimeError(
        "no valid compatible Cython cache entry for "
        f"{compatibility.compatibility_key}; rejected candidates:\n{details}"
    )


def _build_manifest(
    identity: _CacheIdentity,
    module_path: Path,
) -> _CacheManifest:
    """Create manifest data for a newly compiled module.

    Args:
        identity (_CacheIdentity): Current source/runtime/build cache identity.
        module_path (Path): Newly built regular extension file.

    Returns:
        _CacheManifest: Manifest ready for canonical serialization.
    """
    module: _ModuleManifest = {
        "filename": module_path.name,
        "sha256": _file_sha256(module_path),
        "size_bytes": module_path.stat().st_size,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "compatibility_key": identity.compatibility_key,
        "cache_key": identity.cache_key,
        "source": identity.source,
        "runtime": identity.runtime,
        "build": identity.build,
        "module": module,
    }


def _build_subprocess_environment(
    captured: _BuildEnvironmentManifest,
    execution_environment: _ExecutionEnvironment,
    work_dir: Path,
) -> dict[str, str]:
    """Construct the isolated, identity-bound compiler environment.

    The caller's full environment is intentionally not copied.  In particular,
    ``LD_PRELOAD``, ``PYTHONPATH``, ``PYTHONHOME``, ``BASH_ENV``, and ``ENV``
    cannot inject code into the build child.  Compiler variables that must be
    retained are sourced from the manifest-bound allowlist.  The command
    disables setuptools user configuration, while XDG and temporary locations
    are redirected into the private staging directory.

    Args:
        captured (_BuildEnvironmentManifest): Identity-bound compiler environment.
        execution_environment (_ExecutionEnvironment): Non-identity launch values.
        work_dir (Path): Private build staging directory.

    Returns:
        dict[str, str]: Minimal environment for the build subprocess.
    """
    private_tmp: Path = work_dir / "tmp"
    private_xdg_config: Path = work_dir / "xdg-config"
    private_xdg_cache: Path = work_dir / "xdg-cache"
    for private_dir in (
        private_tmp,
        private_xdg_config,
        private_xdg_cache,
    ):
        private_dir.mkdir(mode=_PRIVATE_DIRECTORY_MODE)

    environment: dict[str, str] = {
        key: value for key, value in captured.items() if isinstance(value, str)
    }
    environment["PATH"] = execution_environment.path
    if execution_environment.home is not None:
        environment["HOME"] = execution_environment.home
    environment.update(
        {
            "XDG_CONFIG_HOME": str(private_xdg_config),
            "XDG_CACHE_HOME": str(private_xdg_cache),
            "TMPDIR": str(private_tmp),
            "LC_ALL": "C",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUTF8": "1",
            "STOVE_CYTHON_BUILD_DIR": str(work_dir / "cython"),
        }
    )
    return environment


def _validation_subprocess_environment(
    captured: _BuildEnvironmentManifest,
    execution_environment: _ExecutionEnvironment,
) -> dict[str, str]:
    """Construct an injection-resistant environment for staged imports.

    Args:
        captured (_BuildEnvironmentManifest): Identity-bound environment whose
            dynamic-loader search paths must match the build child.
        execution_environment (_ExecutionEnvironment): Non-identity values
            supplying the active ``HOME`` and ``PATH``.

    Returns:
        dict[str, str]: Minimal environment for the validation subprocess.
    """
    environment: dict[str, str] = {
        "LC_ALL": "C",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
    }
    environment.update(
        {
            key: value
            for key in _VALIDATION_ENVIRONMENT_KEYS
            if isinstance((value := captured[key]), str)
        }
    )
    environment["PATH"] = execution_environment.path
    if execution_environment.home is not None:
        environment["HOME"] = execution_environment.home
    return environment


def _run_external_build(
    work_dir: Path,
    publish_dir: Path,
    identity: _CacheIdentity,
    execution_environment: _ExecutionEnvironment,
) -> Path:
    """Compile ``geom.pyx`` with every generated output outside source.

    Args:
        work_dir (Path): Private same-filesystem staging directory.
        publish_dir (Path): Directory that will become the atomic artifact.
        identity (_CacheIdentity): Current ABI identity and expected suffix.
        execution_environment (_ExecutionEnvironment): Non-identity launch values.

    Returns:
        Path: Newly built extension inside ``publish_dir``.

    Raises:
        RuntimeError: If compilation fails or does not emit exactly the expected
            extension file.
    """
    source_dir: Path = Path(__file__).resolve().parent / "c"
    setup_py: Path = source_dir / "setup.py"
    build_temp_dir: Path = work_dir / "temp"
    build_temp_dir.mkdir(parents=True, mode=_PRIVATE_DIRECTORY_MODE)
    publish_dir.mkdir(parents=True, mode=_PRIVATE_DIRECTORY_MODE)
    environment: dict[str, str] = _build_subprocess_environment(
        identity.build["environment"],
        execution_environment,
        work_dir,
    )
    command: list[str] = [
        sys.executable,
        *_safe_python_flags(),
        str(setup_py),
        "--no-user-cfg",
        "build_ext",
        "--build-lib",
        str(publish_dir),
        "--build-temp",
        str(build_temp_dir),
    ]
    _LOGGER.info("building external geom extension in %s", work_dir)
    process: subprocess.CompletedProcess[str] = subprocess.run(
        command,
        cwd=str(source_dir),
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(
            "external geom Cython build failed:\n"
            f"  {' '.join(command)}\n"
            f"--- stdout ---\n{process.stdout}\n"
            f"--- stderr ---\n{process.stderr}"
        )
    expected_name: str = f"geom{identity.runtime['extension_suffix']}"
    candidates: list[Path] = [
        candidate
        for candidate in publish_dir.rglob("*")
        if candidate.is_file()
        and candidate.name.endswith(identity.runtime["extension_suffix"])
    ]
    if len(candidates) != 1 or candidates[0].parent != publish_dir:
        names: list[str] = [str(path.relative_to(publish_dir)) for path in candidates]
        raise RuntimeError(
            "external geom build did not emit exactly one top-level extension: "
            f"{names}"
        )
    module_path: Path = candidates[0]
    if module_path.name != expected_name or module_path.is_symlink():
        raise RuntimeError(
            f"external geom build emitted unexpected module {module_path.name!r}; "
            f"expected {expected_name!r}"
        )
    return module_path


def _validate_staged_module(
    module_path: Path,
    build_environment: _BuildEnvironmentManifest,
    execution_environment: _ExecutionEnvironment,
) -> None:
    """Import and interface-check a staged extension in an isolated child.

    CPython may reuse a native extension module after the underlying file is
    renamed, even when the later Python module name differs.  Importing the
    staging path in this process would therefore poison a later exact-path
    load: ``module.__file__`` could keep pointing at the deleted ``.incomplete``
    path.  A child interpreter provides the same ABI/interface check and exits
    before publication, leaving the parent process's extension cache clean.
    It uses only standard-library import machinery rather than importing the
    production loader and its wider model dependency chain.

    Args:
        module_path (Path): Staged extension to import.
        build_environment (_BuildEnvironmentManifest): Identity-bound build
            environment supplying the module's dynamic-loader search paths.
        execution_environment (_ExecutionEnvironment): Non-identity values
            needed to locate the active Python environment.

    Returns:
        None.

    Raises:
        RuntimeError: If direct import fails, a required callable is absent, or
            the extension does not implement the boundary-aware position API.
    """
    validation_code: str = (
        "import importlib.machinery\n"
        "import importlib.util\n"
        "import numpy as np\n"
        "import sys\n"
        "path = sys.argv[1]\n"
        "name = '_stove_staged_multires.geom'\n"
        "spec = importlib.util.spec_from_file_location(name, path)\n"
        "if spec is None or not isinstance("
        "spec.loader, importlib.machinery.ExtensionFileLoader):\n"
        "    raise RuntimeError(f'could not create extension loader for {path}')\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules[name] = module\n"
        "spec.loader.exec_module(module)\n"
        "required = ('plan_multires_tokens', 'rebuild_input_ids', "
        "'build_position_ids')\n"
        "missing = [item for item in required "
        "if not callable(getattr(module, item, None))]\n"
        "if missing:\n"
        "    raise RuntimeError("
        "f'extension lacks callable API members: {\", \".join(missing)}')\n"
        "positions = module.build_position_ids(\n"
        "    np.asarray([10, 11], dtype=np.int64), 99,\n"
        "    np.empty((0, 2), dtype=np.int64),\n"
        "    np.asarray([0], dtype=np.int64),\n"
        "    np.asarray([4], dtype=np.int64),\n"
        "    base_ids_row=np.asarray([10, 99, 11], dtype=np.int64),\n"
        "    base_run_lens=np.asarray([1], dtype=np.int64),\n"
        ")\n"
        "if positions.tolist() != [[[0, 5]], [[0, 5]], [[0, 5]]]:\n"
        "    raise RuntimeError("
        "'extension failed boundary-aware position API probe')\n"
    )
    command: list[str] = [
        sys.executable,
        *_safe_python_flags(),
        "-c",
        validation_code,
        str(module_path),
    ]
    environment: dict[str, str] = _validation_subprocess_environment(
        build_environment, execution_environment
    )
    process: subprocess.CompletedProcess[str] = subprocess.run(
        command,
        cwd=str(module_path.parent),
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(
            "isolated validation of the staged geom extension failed:\n"
            f"--- stdout ---\n{process.stdout}\n"
            f"--- stderr ---\n{process.stderr}"
        )


def _set_private_mode_on_created_path(
    path: Path,
    mode: int,
    *,
    expect_directory: bool,
) -> None:
    """Narrow permissions on a freshly created, type-checked cache path.

    The staging tree is private and no child process remains running when this
    helper is called.  A plain two-argument ``chmod`` is therefore sufficient
    after the non-following metadata check and remains portable to platforms
    where ``follow_symlinks=False`` is unsupported.

    Args:
        path (Path): Newly created path inside the private staging directory.
        mode (int): Exact owner-only permission bits to install.
        expect_directory (bool): Whether ``path`` must be a directory.

    Returns:
        None.

    Raises:
        RuntimeError: If the path is absent, a symlink, foreign-owned, has the
            wrong type, or cannot be chmodded.
    """
    try:
        path_stat: os.stat_result = path.lstat()
    except OSError as exc:
        raise RuntimeError(f"new Cython cache path is unreadable: {path}") from exc
    expected_type: bool = (
        stat.S_ISDIR(path_stat.st_mode)
        if expect_directory
        else stat.S_ISREG(path_stat.st_mode)
    )
    if stat.S_ISLNK(path_stat.st_mode) or not expected_type:
        expected_label: str = "directory" if expect_directory else "regular file"
        raise RuntimeError(f"new Cython cache path is not a {expected_label}: {path}")
    effective_uid: int = os.geteuid()
    if path_stat.st_uid != effective_uid:
        raise RuntimeError(
            f"new Cython cache path must be owned by euid {effective_uid}: {path}"
        )
    try:
        os.chmod(path, mode)
    except OSError as exc:
        raise RuntimeError(f"could not set private mode on {path}") from exc


def _cleanup_stale_work_dirs(
    root: Path,
    identity: _CacheIdentity,
) -> int:
    """Remove abandoned staging directories for one locked build identity.

    The caller holds the persistent per-key lock, so no live builder for this
    exact identity can own a matching directory.  Suspicious paths are left
    untouched and logged; cleanup never follows or removes an untrusted final
    path.  Published sibling entries are deliberately retained because
    lock-free consumers may already hold their authenticated paths.

    Args:
        root (Path): Trusted cache root containing staging directories.
        identity (_CacheIdentity): Exact identity protected by the held lock.

    Returns:
        int: Number of trusted stale directories removed.

    Raises:
        RuntimeError: If removal of a trusted stale directory fails.
    """
    prefix: str = (
        f".{_CACHE_DIR_PREFIX}{identity.compatibility_key}-{identity.cache_key}."
    )
    removed: int = 0
    for candidate in sorted(root.glob(f"{prefix}*.incomplete")):
        random_fragment: str = candidate.name[len(prefix) : -len(".incomplete")]
        if not random_fragment:
            continue
        try:
            _require_trusted_directory(candidate, "stale Cython cache staging path")
        except RuntimeError as exc:
            _LOGGER.warning("leaving unsafe stale cache path untouched: %s", exc)
            continue
        try:
            shutil.rmtree(candidate)
        except OSError as exc:
            raise RuntimeError(
                f"could not remove stale Cython cache staging directory {candidate}"
            ) from exc
        removed += 1
    if removed:
        _LOGGER.info("removed %d stale Cython cache staging directories", removed)
    return removed


def build_cached_geom(output_root: Path) -> CachedGeomArtifact:
    """Build or reuse the verified current geom extension cache entry.

    Compilation, generated C, objects, and the unpublished extension all stay
    in a private staging directory below ``output_root``.  A per-key file lock
    serializes builders; the finished directory is published with one
    same-filesystem ``os.replace``.  An existing invalid entry is never repaired
    or overwritten implicitly, preserving fail-closed behavior.

    Args:
        output_root (Path): External cache root, outside the source tree.

    Returns:
        CachedGeomArtifact: Newly built or already cached verified artifact.

    Raises:
        RuntimeError: If the root is unsafe, an existing entry is corrupt, the
            build fails, or the artifact cannot be validated and imported.
    """
    report_safe(0.0, progress_total=(0, 1))
    root: Path = _normalize_output_root(output_root, create=True)
    compatibility: _CompatibilityIdentity = _current_compatibility_identity()
    build_environment: _BuildEnvironmentManifest = _current_build_environment()
    execution_environment: _ExecutionEnvironment = _current_execution_environment()
    build_metadata: _BuildManifest = _current_build_metadata(
        build_environment,
        execution_environment=execution_environment,
        probe_root=root,
    )
    identity: _CacheIdentity = _cache_identity(compatibility, build_metadata)
    destination: Path = root / (
        f"{_CACHE_DIR_PREFIX}{identity.compatibility_key}-{identity.cache_key}"
    )
    if destination.is_symlink():
        raise RuntimeError(
            f"cached geom destination must not be a symlink: {destination}"
        )
    lock_path: Path = root / (
        f".{_CACHE_DIR_PREFIX}{identity.compatibility_key}-{identity.cache_key}.lock"
    )

    # Keep the lock inode permanently.  Removing it after unlock would let an
    # existing waiter lock the unlinked inode while a newcomer locks a new one.
    with _open_trusted_lock(lock_path) as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
        except OSError as exc:
            raise RuntimeError(
                f"could not lock Cython cache entry {lock_path}"
            ) from exc
        _cleanup_stale_work_dirs(root, identity)
        if destination.exists():
            artifact: CachedGeomArtifact = _validate_cached_dir(destination, identity)
            report_safe(100.0, progress_total=(1, 1))
            _LOGGER.info(
                "reusing verified external geom extension %s", artifact.module_path
            )
            return artifact

        work_dir: Path = Path(
            tempfile.mkdtemp(
                prefix=(
                    f".{_CACHE_DIR_PREFIX}{identity.compatibility_key}-"
                    f"{identity.cache_key}."
                ),
                suffix=".incomplete",
                dir=root,
            )
        )
        publish_dir: Path = work_dir / "publish"
        try:
            module_path: Path = _run_external_build(
                work_dir,
                publish_dir,
                identity,
                execution_environment,
            )
            # The compiler and staging helpers choose modes using the caller's
            # umask.  These are brand-new paths inside our private mkdtemp, so
            # narrow them before hashing or publication; never chmod an
            # existing cache entry.
            _set_private_mode_on_created_path(
                publish_dir,
                _PRIVATE_DIRECTORY_MODE,
                expect_directory=True,
            )
            _set_private_mode_on_created_path(
                module_path,
                _PRIVATE_MODULE_MODE,
                expect_directory=False,
            )
            manifest: _CacheManifest = _build_manifest(identity, module_path)
            manifest_path: Path = publish_dir / "manifest.json"
            manifest_tmp: Path = publish_dir / ".manifest.json.tmp"
            manifest_tmp.touch(mode=_PRIVATE_FILE_MODE, exist_ok=False)
            manifest_tmp.write_bytes(_canonical_json_bytes(manifest) + b"\n")
            os.replace(manifest_tmp, manifest_path)

            # Import the exact staged bytes before publication.  This catches
            # an ABI/linker error now instead of after many eval jobs queue.
            # Keep it in a child process: native-module caching can otherwise
            # retain this soon-to-be-renamed staging origin in the parent.
            _validate_staged_module(
                module_path,
                identity.build["environment"],
                execution_environment,
            )
            os.replace(publish_dir, destination)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    # Rehash the published path after the atomic rename and outside the build
    # lock.  This deliberately validates the same bytes and path that lock-free
    # consumers will observe, rather than trusting only the staging checks.
    artifact = _validate_cached_dir(destination, identity)
    report_safe(100.0, progress_total=(1, 1))
    _LOGGER.info(
        "published external geom extension module=%s sha256=%s manifest=%s",
        artifact.module_path,
        artifact.module_sha256,
        artifact.manifest_path,
    )
    return artifact


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the standalone cache-builder CLI.

    Args:
        argv (Sequence[str] | None): Optional argument vector for tests.

    Returns:
        argparse.Namespace: Parsed arguments with a ``Path`` output root.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Build the immutable-snapshot-safe multires Cython cache."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="External directory in which to publish the content-addressed cache.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Build the current cache entry from the command line.

    Args:
        argv (Sequence[str] | None): Optional argument vector for tests.

    Returns:
        int: Zero after successful build or verified reuse.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args: argparse.Namespace = _parse_args(argv)
    output_root: Path = cast(Path, args.output_root)
    artifact: CachedGeomArtifact = build_cached_geom(output_root)
    _LOGGER.info(
        "geom cache ready: module_path=%s module_sha256=%s manifest_sha256=%s",
        artifact.module_path,
        artifact.module_sha256,
        artifact.manifest_sha256,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
