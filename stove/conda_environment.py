# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Read and validate direct dependencies in experiment Conda environments.

Environment setup jobs often run while other jobs still use the same prefix.
This module provides exact-prefix discovery, read-only dependency validation,
and atomic publication of the small activation hook that keeps the selected
prefix ahead of host-profile path aliases.
"""

from __future__ import annotations

import importlib.metadata as metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import cast, NamedTuple, TYPE_CHECKING

if TYPE_CHECKING:
    from packaging.requirements import Requirement as PackagingRequirement

# Name and exact contents of the activation hook that restores the selected
# Conda prefix to the front of PATH after host-profile path aliases interfere.
PREFIX_FIRST_ACTIVATION_HOOK_NAME: str = "zz-stove-prefix-first.sh"
PREFIX_FIRST_ACTIVATION_HOOK_CONTENT: str = "\n".join(
    (
        "# Keep the activated Conda interpreter ahead of other environments on PATH.",
        "# A login shell profile may contain the same prefix through a different mount",
        "# alias, which Conda cannot recognize and remove during an environment switch.",
        "# Move the exact prefix entry instead of duplicating it, so `conda deactivate`",
        "# can remove the single entry cleanly and repeated activation stays idempotent.",
        '_stove_prefix_bin="${CONDA_PREFIX:?Conda environment did not activate}/bin"',
        '_stove_remaining_path="${PATH-}"',
        "_stove_filtered_path=",
        "_stove_path_separator=",
        "_stove_more_entries=1",
        'while [ "${_stove_more_entries}" -eq 1 ]; do',
        '    case "${_stove_remaining_path}" in',
        "        *:*)",
        '            _stove_path_entry="${_stove_remaining_path%%:*}"',
        '            _stove_remaining_path="${_stove_remaining_path#*:}"',
        "            ;;",
        "        *)",
        '            _stove_path_entry="${_stove_remaining_path}"',
        "            _stove_more_entries=0",
        "            ;;",
        "    esac",
        '    if [ -n "${_stove_path_entry}" ] && [ "${_stove_path_entry}" != "${_stove_prefix_bin}" ]; then',
        '        _stove_filtered_path="${_stove_filtered_path}${_stove_path_separator}${_stove_path_entry}"',
        "        _stove_path_separator=:",
        "    fi",
        "done",
        'export PATH="${_stove_prefix_bin}${_stove_path_separator}${_stove_filtered_path}"',
        "unset _stove_prefix_bin _stove_remaining_path _stove_filtered_path",
        "unset _stove_path_separator _stove_more_entries _stove_path_entry",
        "hash -r",
        "",
    )
)


class EnvironmentRequirements(NamedTuple):
    """Direct requirements parsed from a simple Conda environment definition.

    Attributes:
        name (str): Environment name declared by the YAML contract.
        conda (tuple[str, ...]): Top-level Conda requirements in source order.
        pip (tuple[str, ...]): Requirements nested under the direct pip block.
    """

    name: str
    conda: tuple[str, ...]
    pip: tuple[str, ...]


class _CondaRequirement(NamedTuple):
    """Parsed fields from one supported direct Conda requirement.

    Attributes:
        name (str): Normalized package name.
        version (str | None): Optional requested version prefix.
        build (str | None): Optional exact Conda build string.
    """

    name: str
    version: str | None
    build: str | None


class _InstalledCondaPackage(NamedTuple):
    """Installed fields needed to validate one Conda package.

    Attributes:
        version (str): Installed package version.
        build (str | None): Installed Conda build string when recorded.
    """

    version: str
    build: str | None


class CondaEnvironmentInterpreterError(RuntimeError):
    """Report that a known Conda prefix lacks a safe executable Python."""


class _EnvironmentParseState(NamedTuple):
    """Track the narrow environment-YAML parser's current state.

    Attributes:
        environment_name (str | None): Most recently parsed top-level name.
        conda_requirements (tuple[str, ...]): Parsed direct Conda requirements.
        pip_requirements (tuple[str, ...]): Parsed direct pip requirements.
        in_dependencies (bool): Whether dependency-list parsing has started.
        in_pip (bool): Whether nested list items belong to the pip block.
        saw_dependencies (bool): Whether the dependencies key was encountered.
        saw_pip (bool): Whether the direct pip block was encountered.
        allow_ignored_nested (bool): Whether indented lines belong to an
            unsupported top-level block whose contents may be skipped.
    """

    environment_name: str | None = None
    conda_requirements: tuple[str, ...] = ()
    pip_requirements: tuple[str, ...] = ()
    in_dependencies: bool = False
    in_pip: bool = False
    saw_dependencies: bool = False
    saw_pip: bool = False
    allow_ignored_nested: bool = False


def conda_executable() -> Path:
    """Resolve the trusted Conda controller before changing child PATH.

    Returns:
        Path: Absolute executable from ``CONDA_EXE`` or the inherited PATH.

    Raises:
        RuntimeError: No absolute executable Conda controller is available.
    """
    configured: str | None = os.environ.get("CONDA_EXE")
    raw_candidate: str | None = configured or shutil.which("conda")
    if raw_candidate is None:
        raise RuntimeError("cannot locate the Conda controller executable")
    candidate: Path = Path(raw_candidate)
    if (
        not candidate.is_absolute()
        or not candidate.is_file()
        or not os.access(candidate, os.X_OK)
    ):
        raise RuntimeError(f"invalid Conda controller executable: {candidate}")
    return candidate


def load_environment_requirements(path: Path) -> EnvironmentRequirements:
    """Parse direct requirements from an experiment environment file.

    The parser intentionally supports only the list-based YAML structure used
    by this repository. Keeping it in the standard library lets setup validate
    an existing environment before importing packages that setup itself is
    responsible for installing.

    Args:
        path (Path): Environment YAML containing a top-level dependencies list.

    Returns:
        EnvironmentRequirements: Ordered direct Conda and pip requirements.

    Raises:
        RuntimeError: The file is missing, malformed, duplicated, or uses a
            dependency structure outside the intentionally narrow contract.
    """
    try:
        lines: list[str] = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise RuntimeError(f"cannot read environment definition: {path}") from error
    state: _EnvironmentParseState = _parse_environment_lines(lines)
    return _environment_requirements_from_parse_state(state)


def _parse_environment_lines(lines: list[str]) -> _EnvironmentParseState:
    """Parse environment lines into a typed intermediate state.

    Args:
        lines (list[str]): Environment-definition lines without terminators.

    Returns:
        _EnvironmentParseState: Parsed fields and structural markers.

    Raises:
        RuntimeError: A line violates the supported YAML subset.
    """
    state: _EnvironmentParseState = _EnvironmentParseState()
    for line_number, raw_line in enumerate(lines, start=1):
        state = _parse_environment_line(state, raw_line, line_number)
    return state


def _parse_environment_line(
    state: _EnvironmentParseState,
    raw_line: str,
    line_number: int,
) -> _EnvironmentParseState:
    """Apply one source line to an environment parser state.

    Args:
        state (_EnvironmentParseState): State produced by preceding lines.
        raw_line (str): Current source line without its terminator.
        line_number (int): One-based source line used in diagnostics.

    Returns:
        _EnvironmentParseState: Updated parser state.

    Raises:
        RuntimeError: The line violates the supported YAML subset.
    """
    content: str = _strip_yaml_comment(raw_line)
    if not content.strip():
        return state
    indentation: int = len(content) - len(content.lstrip(" "))
    stripped: str = content.strip()
    if indentation == 0:
        return _parse_top_level_environment_line(state, stripped)
    if not state.in_dependencies and state.allow_ignored_nested:
        return state
    if not state.in_dependencies:
        raise RuntimeError(
            f"unsupported top-level value syntax at environment.yml:{line_number}"
        )
    if indentation == 2 and stripped.startswith("- "):
        return _parse_direct_dependency_line(state, stripped, line_number)
    if state.in_pip and indentation >= 4 and stripped.startswith("- "):
        return _parse_pip_dependency_line(state, stripped, line_number)
    raise RuntimeError(
        f"unsupported dependency syntax at environment.yml:{line_number}"
    )


def _strip_yaml_comment(raw_line: str) -> str:
    """Remove a plain-scalar YAML comment without truncating URL fragments.

    YAML starts a comment only when ``#`` is separated from the preceding
    scalar by whitespace. URL fragments such as ``#egg=package`` therefore
    remain part of pip direct-reference requirements.

    Args:
        raw_line (str): Source line before comment removal.

    Returns:
        str: Line with a trailing YAML comment and whitespace removed.
    """
    for index, character in enumerate(raw_line):
        if character == "#" and (index == 0 or raw_line[index - 1].isspace()):
            return raw_line[:index].rstrip()
    return raw_line.rstrip()


def _parse_top_level_environment_line(
    state: _EnvironmentParseState,
    stripped: str,
) -> _EnvironmentParseState:
    """Parse one non-empty top-level environment line.

    Args:
        state (_EnvironmentParseState): State produced by preceding lines.
        stripped (str): Current source line without indentation or comments.

    Returns:
        _EnvironmentParseState: Updated parser state.

    Raises:
        RuntimeError: The name or dependencies key is empty or duplicated.
    """
    if stripped.startswith("name:"):
        if state.environment_name is not None:
            raise RuntimeError("environment.yml repeats its name")
        environment_name: str = stripped.partition(":")[2].strip()
        if not environment_name:
            raise RuntimeError("environment.yml has an empty name")
        # A top-level ``name`` key closes any preceding ``dependencies``
        # sequence. Do not keep dependency mode active here: later indented
        # text belongs to the name value (or unsupported YAML), not that list.
        return state._replace(
            environment_name=environment_name,
            in_dependencies=False,
            in_pip=False,
            allow_ignored_nested=False,
        )
    if stripped == "dependencies:":
        if state.saw_dependencies:
            raise RuntimeError("environment.yml repeats dependencies")
        return state._replace(
            saw_dependencies=True,
            in_dependencies=True,
            in_pip=False,
            allow_ignored_nested=False,
        )
    # Any new top-level key closes the dependency sequence. Keep scanning to
    # catch duplicate relevant keys later in the document instead of silently
    # accepting a valid prefix followed by malformed or conflicting content.
    return state._replace(
        in_dependencies=False,
        in_pip=False,
        allow_ignored_nested=stripped.endswith(":"),
    )


def _parse_direct_dependency_line(
    state: _EnvironmentParseState,
    stripped: str,
    line_number: int,
) -> _EnvironmentParseState:
    """Parse one two-space-indented direct dependency item.

    Args:
        state (_EnvironmentParseState): State produced by preceding lines.
        stripped (str): Current list item without indentation or comments.
        line_number (int): One-based source line used in diagnostics.

    Returns:
        _EnvironmentParseState: Updated parser state.

    Raises:
        RuntimeError: The item is empty, a duplicate pip block, or an
            unsupported dependency mapping.
    """
    requirement: str = stripped[2:].strip()
    if not requirement:
        raise RuntimeError(f"empty Conda requirement at environment.yml:{line_number}")
    if requirement == "pip:":
        if state.saw_pip:
            raise RuntimeError("environment.yml repeats the pip block")
        return state._replace(saw_pip=True, in_pip=True)
    if requirement.endswith(":"):
        raise RuntimeError(
            f"unsupported dependency mapping at environment.yml:{line_number}"
        )
    return state._replace(
        conda_requirements=state.conda_requirements + (requirement,),
        in_pip=False,
    )


def _parse_pip_dependency_line(
    state: _EnvironmentParseState,
    stripped: str,
    line_number: int,
) -> _EnvironmentParseState:
    """Parse one nested pip requirement.

    Args:
        state (_EnvironmentParseState): State produced by preceding lines.
        stripped (str): Current list item without indentation or comments.
        line_number (int): One-based source line used in diagnostics.

    Returns:
        _EnvironmentParseState: Updated parser state.

    Raises:
        RuntimeError: The pip requirement is empty.
    """
    requirement: str = stripped[2:].strip()
    if not requirement:
        raise RuntimeError(f"empty pip requirement at environment.yml:{line_number}")
    return state._replace(
        pip_requirements=state.pip_requirements + (requirement,),
    )


def _environment_requirements_from_parse_state(
    state: _EnvironmentParseState,
) -> EnvironmentRequirements:
    """Validate a completed parser state and expose its public value.

    Args:
        state (_EnvironmentParseState): Completed environment parser state.

    Returns:
        EnvironmentRequirements: Ordered, duplicate-free direct requirements.

    Raises:
        RuntimeError: A required section is absent or package names repeat.
    """
    environment_name: str | None = state.environment_name
    if (
        environment_name is None
        or not state.saw_dependencies
        or not state.saw_pip
        or not state.conda_requirements
        or not state.pip_requirements
    ):
        raise RuntimeError(
            "environment.yml must define Conda and pip requirements and a name"
        )
    conda_names: list[str] = [
        _parse_conda_requirement(requirement).name
        for requirement in state.conda_requirements
    ]
    pip_names: list[str] = [
        _parse_pip_requirement_name(requirement)
        for requirement in state.pip_requirements
    ]
    if len(set(conda_names)) != len(conda_names):
        raise RuntimeError("environment.yml contains duplicate Conda package names")
    if len(set(pip_names)) != len(pip_names):
        raise RuntimeError("environment.yml contains duplicate pip package names")
    return EnvironmentRequirements(
        name=environment_name,
        conda=state.conda_requirements,
        pip=state.pip_requirements,
    )


def require_environment_name(
    requirements: EnvironmentRequirements,
    expected_name: str,
) -> None:
    """Bind a parsed YAML name to the prefix setup will inspect or mutate.

    Args:
        requirements (EnvironmentRequirements): Parsed YAML contract.
        expected_name (str): Hard-coded target environment name.

    Returns:
        None.

    Raises:
        RuntimeError: The YAML would create or update a different environment.
    """
    if requirements.name != expected_name:
        raise RuntimeError(
            "environment.yml name does not match the setup target: "
            f"yaml={requirements.name} target={expected_name}"
        )


def find_conda_environment_prefix(name: str) -> Path | None:
    """Find the exact prefix Conda owns for one named environment.

    Args:
        name (str): Exact Conda environment name.

    Returns:
        Path | None: Absolute Conda-reported prefix, or ``None`` when absent.

    Raises:
        subprocess.CalledProcessError: Conda cannot inspect its environment roots.
        RuntimeError: The name or Conda inventory is malformed or ambiguous.
    """
    if not name or Path(name).name != name or name in {".", ".."}:
        raise RuntimeError(f"invalid Conda environment name: {name!r}")
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [str(conda_executable()), "info", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    try:
        decoded: object = json.loads(completed.stdout)
        if (
            not isinstance(decoded, dict)
            or not isinstance(decoded.get("envs"), list)
            or not isinstance(decoded.get("envs_dirs"), list)
        ):
            raise TypeError("missing envs or envs_dirs list")
        paths: list[str] = cast(list[str], decoded["envs"])
        environment_directories_raw: list[str] = cast(list[str], decoded["envs_dirs"])
        if not all(isinstance(path, str) for path in paths) or not all(
            isinstance(path, str) for path in environment_directories_raw
        ):
            raise TypeError("environment paths must be strings")
    except (json.JSONDecodeError, TypeError) as error:
        raise RuntimeError("conda info returned malformed JSON") from error
    prefixes: list[Path] = [Path(path) for path in paths]
    environment_directories: list[Path] = [
        Path(path) for path in environment_directories_raw
    ]
    if not all(path.is_absolute() for path in (*prefixes, *environment_directories)):
        raise RuntimeError("conda info returned a relative environment path")
    expected_prefixes: set[Path] = {
        environment_directory / name
        for environment_directory in environment_directories
    }
    # ``conda info`` also lists arbitrary prefix-style environments.  A named
    # environment must be the requested direct child of one of Conda's
    # configured ``envs_dirs``; a matching basename elsewhere is not ``-n``.
    matches: list[Path] = [prefix for prefix in prefixes if prefix in expected_prefixes]
    if len(matches) > 1:
        raise RuntimeError(
            f"conda info returned multiple prefixes named {name}: {matches}"
        )
    return matches[0] if matches else None


def require_conda_environment_prefix(name: str) -> Path:
    """Return Conda's exact prefix for a required named environment.

    Args:
        name (str): Exact Conda environment name.

    Returns:
        Path: Absolute prefix reported by Conda.

    Raises:
        subprocess.CalledProcessError: Conda cannot enumerate environments.
        RuntimeError: The environment is missing or its inventory is invalid.
    """
    prefix: Path | None = find_conda_environment_prefix(name)
    if prefix is None:
        raise RuntimeError(f"Conda environment is missing: {name}")
    return prefix


def conda_environment_python(name: str) -> Path:
    """Resolve the target prefix's interpreter without consulting PATH.

    ``conda run -n NAME python`` still looks up ``python`` in the constructed
    PATH. A host profile can retain an equivalent mount alias for a different
    environment ahead of that prefix, so callers that validate or mutate a
    prefix must invoke this absolute interpreter instead.

    Args:
        name (str): Exact Conda environment name.

    Returns:
        Path: Executable ``bin/python`` inside Conda's reported prefix.

    Raises:
        subprocess.CalledProcessError: Conda cannot enumerate environments.
        CondaEnvironmentInterpreterError: The environment's interpreter is
            missing or unsafe.
        RuntimeError: The environment is missing or its inventory is invalid.
    """
    prefix: Path = require_conda_environment_prefix(name)
    interpreter: Path = prefix / "bin" / "python"
    if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        raise CondaEnvironmentInterpreterError(
            f"Conda environment has no executable Python: {interpreter}"
        )
    try:
        interpreter.resolve(strict=True).relative_to(prefix.resolve(strict=True))
    except (OSError, ValueError) as error:
        raise CondaEnvironmentInterpreterError(
            f"Conda environment Python escapes its prefix: {interpreter}"
        ) from error
    return interpreter


def environment_exists(name: str) -> bool:
    """Return whether Conda owns an environment with the exact requested name.

    Args:
        name (str): Exact Conda environment name.

    Returns:
        bool: True when exactly one configured named environment has ``name``.

    Raises:
        subprocess.CalledProcessError: Conda cannot enumerate environments.
        RuntimeError: Conda emits malformed or ambiguous JSON.
    """
    return find_conda_environment_prefix(name) is not None


def install_prefix_first_activation_hook(prefix: Path) -> Path:
    """Atomically install the repository's exact prefix-first activation hook.

    Args:
        prefix (Path): Absolute Conda environment prefix to update.

    Returns:
        Path: Installed and verified hook path.

    Raises:
        RuntimeError: The prefix is invalid or the hook cannot be published and
            verified exactly.
    """
    hook_path: Path = _prefix_first_activation_hook_path(prefix)
    hook_directory: Path = hook_path.parent
    try:
        existing_ancestor: Path = hook_directory
        while not existing_ancestor.exists() and not existing_ancestor.is_symlink():
            existing_ancestor = existing_ancestor.parent
        _require_path_within_prefix(prefix, existing_ancestor)
        hook_directory.mkdir(parents=True, exist_ok=True)
        _require_path_within_prefix(prefix, hook_directory)
        descriptor, temporary_raw = tempfile.mkstemp(
            prefix=f".{PREFIX_FIRST_ACTIVATION_HOOK_NAME}.",
            suffix=".tmp",
            dir=hook_directory,
        )
        temporary_path: Path = Path(temporary_raw)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(PREFIX_FIRST_ACTIVATION_HOOK_CONTENT)
                stream.flush()
                os.fsync(stream.fileno())
            temporary_path.chmod(0o644)
            os.replace(temporary_path, hook_path)
        finally:
            temporary_path.unlink(missing_ok=True)
    except OSError as error:
        raise RuntimeError(
            f"cannot install prefix-first Conda activation hook: {hook_path}"
        ) from error
    validate_prefix_first_activation_hook(prefix)
    return hook_path


def validate_prefix_first_activation_hook(prefix: Path) -> Path:
    """Require the prefix-first activation hook to match exactly.

    Args:
        prefix (Path): Absolute Conda environment prefix to inspect.

    Returns:
        Path: Verified hook path.

    Raises:
        RuntimeError: The prefix or hook is missing, unsafe, unreadable, or
            different from the repository contract.
    """
    hook_path: Path = _prefix_first_activation_hook_path(prefix)
    if hook_path.parent.exists() or hook_path.parent.is_symlink():
        _require_path_within_prefix(prefix, hook_path.parent)
    if hook_path.is_symlink() or not hook_path.is_file():
        raise RuntimeError(
            f"prefix-first Conda activation hook is missing or unsafe: {hook_path}"
        )
    try:
        content: str = hook_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise RuntimeError(
            f"cannot read prefix-first Conda activation hook: {hook_path}"
        ) from error
    if content != PREFIX_FIRST_ACTIVATION_HOOK_CONTENT:
        raise RuntimeError(
            f"prefix-first Conda activation hook does not match: {hook_path}"
        )
    return hook_path


def validate_active_environment(
    requirements: EnvironmentRequirements,
    *,
    expected_prefix: Path | None = None,
) -> None:
    """Validate direct Conda and pip requirements in the active interpreter.

    Conda metadata proves package installation, explicit Python and executable
    checks prove that ``conda run`` actually entered the requested prefix, and
    Python distribution metadata verifies every direct pip specifier.

    Args:
        requirements (EnvironmentRequirements): Parsed adjacent-YAML contract.
        expected_prefix (Path | None): Conda-reported prefix this interpreter
            must identify, when the caller knows the target.

    Returns:
        None.

    Raises:
        RuntimeError: Any direct package, version, runtime, or executable check
            fails.
    """
    # Imported only in the target environment. If packaging itself is absent,
    # validation exits non-zero and setup fails closed or repairs explicitly.
    from packaging.requirements import InvalidRequirement, Requirement

    active_prefix: Path = Path(sys.prefix).resolve()
    installed: dict[str, _InstalledCondaPackage] = _conda_package_records(active_prefix)
    problems: list[str] = []
    _validate_expected_active_prefix(active_prefix, expected_prefix, problems)
    _validate_active_python_executable(active_prefix, problems)
    _validate_conda_requirements(
        requirements.conda,
        installed,
        active_prefix,
        problems,
    )
    _validate_pip_requirements(
        requirements.pip,
        active_prefix,
        problems,
        requirement_type=Requirement,
        invalid_requirement_type=InvalidRequirement,
    )
    if problems:
        raise RuntimeError("environment validation failed: " + "; ".join(problems))


def _validate_expected_active_prefix(
    active_prefix: Path,
    expected_prefix: Path | None,
    problems: list[str],
) -> None:
    """Append any mismatch between active and expected Conda prefixes.

    Args:
        active_prefix (Path): Resolved prefix used by the active interpreter.
        expected_prefix (Path | None): Conda-owned prefix requested by setup.
        problems (list[str]): Mutable list collecting validation failures.

    Returns:
        None.
    """
    if expected_prefix is None:
        return
    try:
        prefixes_match: bool = active_prefix.samefile(expected_prefix)
    except OSError as error:
        problems.append(
            "cannot compare active and expected Conda prefixes: "
            f"active={active_prefix} expected={expected_prefix} error={error}"
        )
        return
    if not prefixes_match:
        problems.append(
            "active Conda prefix does not match the requested environment: "
            f"active={active_prefix} expected={expected_prefix}"
        )


def _validate_active_python_executable(
    active_prefix: Path,
    problems: list[str],
) -> None:
    """Require the running Python executable to live in its active prefix.

    Args:
        active_prefix (Path): Resolved prefix used by the active interpreter.
        problems (list[str]): Mutable list collecting validation failures.

    Returns:
        None.
    """
    executable: Path = Path(sys.executable).resolve()
    try:
        executable.relative_to(active_prefix)
    except ValueError:
        problems.append(f"Python executable is outside the Conda prefix: {executable}")


def _validate_conda_requirements(
    raw_requirements: tuple[str, ...],
    installed: dict[str, _InstalledCondaPackage],
    active_prefix: Path,
    problems: list[str],
) -> None:
    """Validate all direct Conda requirements and runtime companions.

    Args:
        raw_requirements (tuple[str, ...]): Direct Conda requirements.
        installed (dict[str, _InstalledCondaPackage]): Installed package records
            keyed by normalized name.
        active_prefix (Path): Resolved prefix used by the active interpreter.
        problems (list[str]): Mutable list collecting validation failures.

    Returns:
        None.
    """
    for raw_requirement in raw_requirements:
        _validate_conda_requirement(
            raw_requirement,
            installed,
            active_prefix,
            problems,
        )


def _validate_conda_requirement(
    raw_requirement: str,
    installed: dict[str, _InstalledCondaPackage],
    active_prefix: Path,
    problems: list[str],
) -> None:
    """Validate one direct Conda requirement and its runtime companion.

    Args:
        raw_requirement (str): Direct Conda requirement to validate.
        installed (dict[str, _InstalledCondaPackage]): Installed package records
            keyed by normalized name.
        active_prefix (Path): Resolved prefix used by the active interpreter.
        problems (list[str]): Mutable list collecting validation failures.

    Returns:
        None.
    """
    requirement: _CondaRequirement = _parse_conda_requirement(raw_requirement)
    actual: _InstalledCondaPackage | None = installed.get(requirement.name)
    if actual is None:
        problems.append(f"missing Conda package {requirement.name}")
    elif requirement.version is not None and not _version_matches_prefix(
        actual.version,
        requirement.version,
    ):
        problems.append(
            f"Conda version mismatch for {requirement.name}: "
            f"required={requirement.version} actual={actual.version}"
        )
    elif requirement.build is not None and actual.build != requirement.build:
        problems.append(
            f"Conda build mismatch for {requirement.name}: "
            f"required={requirement.build} actual={actual.build}"
        )
    if requirement.name == "python" and requirement.version is not None:
        runtime: str = (
            f"{sys.version_info.major}.{sys.version_info.minor}."
            f"{sys.version_info.micro}"
        )
        if not _version_matches_prefix(runtime, requirement.version):
            problems.append(
                "Python runtime mismatch: "
                f"required={requirement.version} actual={runtime}"
            )
    if requirement.name == "ffmpeg":
        _validate_ffmpeg_executable(active_prefix, problems)


def _validate_pip_requirements(
    raw_requirements: tuple[str, ...],
    active_prefix: Path,
    problems: list[str],
    *,
    requirement_type: type[PackagingRequirement],
    invalid_requirement_type: type[Exception],
) -> None:
    """Validate all direct pip requirements through distribution metadata.

    Args:
        raw_requirements (tuple[str, ...]): Direct PEP 508 requirements.
        active_prefix (Path): Resolved prefix used by the active interpreter.
        problems (list[str]): Mutable list collecting validation failures.
        requirement_type (type[PackagingRequirement]): Packaging parser class.
        invalid_requirement_type (type[Exception]): Packaging parse exception.

    Returns:
        None.
    """
    for raw_requirement in raw_requirements:
        try:
            requirement: PackagingRequirement = requirement_type(raw_requirement)
        except invalid_requirement_type:
            problems.append(f"invalid pip requirement {raw_requirement}")
            continue
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        try:
            distribution: metadata.Distribution = metadata.distribution(
                requirement.name
            )
            installed_version: str = distribution.version
        except metadata.PackageNotFoundError:
            problems.append(f"missing pip package {requirement.name}")
            continue
        if not _validate_pip_distribution_location(
            distribution,
            requirement.name,
            active_prefix,
            problems,
        ):
            continue
        if requirement.specifier and not requirement.specifier.contains(
            installed_version,
            prereleases=True,
        ):
            problems.append(
                f"pip version mismatch for {requirement.name}: "
                f"required={requirement.specifier} actual={installed_version}"
            )


def _validate_pip_distribution_location(
    distribution: metadata.Distribution,
    requirement_name: str,
    active_prefix: Path,
    problems: list[str],
) -> bool:
    """Require an installed pip distribution to live in the active prefix.

    Args:
        distribution (metadata.Distribution): Installed distribution metadata.
        requirement_name (str): Parsed distribution name for diagnostics.
        active_prefix (Path): Resolved prefix used by the active interpreter.
        problems (list[str]): Mutable list collecting validation failures.

    Returns:
        bool: True when the distribution root belongs to the active prefix.
    """
    distribution_root: Path = Path(str(distribution.locate_file(""))).resolve()
    try:
        distribution_root.relative_to(active_prefix)
    except ValueError:
        problems.append(
            f"pip package {requirement_name} is outside the Conda prefix: "
            f"{distribution_root}"
        )
        return False
    return True


def _prefix_first_activation_hook_path(prefix: Path) -> Path:
    """Validate a Conda prefix and derive its activation-hook path.

    Args:
        prefix (Path): Candidate absolute Conda environment prefix.

    Returns:
        Path: Path reserved for the prefix-first hook.

    Raises:
        RuntimeError: The candidate is relative or lacks Conda metadata.
    """
    if not prefix.is_absolute() or not (prefix / "conda-meta").is_dir():
        raise RuntimeError(f"invalid Conda environment prefix: {prefix}")
    return prefix / "etc" / "conda" / "activate.d" / PREFIX_FIRST_ACTIVATION_HOOK_NAME


def _require_path_within_prefix(prefix: Path, path: Path) -> None:
    """Require an existing path to resolve inside its Conda prefix.

    Args:
        prefix (Path): Conda prefix that owns the candidate.
        path (Path): Existing file or directory to validate.

    Returns:
        None.

    Raises:
        RuntimeError: Resolution fails or a symlink escapes the prefix.
    """
    try:
        resolved_prefix: Path = prefix.resolve(strict=True)
        resolved_path: Path = path.resolve(strict=True)
        resolved_path.relative_to(resolved_prefix)
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"Conda activation-hook path escapes its prefix: {path}"
        ) from error


def _normalized_package_name(name: str) -> str:
    """Normalize one Conda/Python distribution name for matching.

    Args:
        name (str): Package name from a requirement or installed record.

    Returns:
        str: Lower-case name with punctuation normalized to hyphens.
    """
    return name.lower().replace("_", "-").replace(".", "-")


def _parse_conda_requirement(requirement: str) -> _CondaRequirement:
    """Parse a bare, version-pinned, or build-pinned Conda requirement.

    Args:
        requirement (str): Direct Conda requirement.

    Returns:
        _CondaRequirement: Normalized package, version, and build fields.

    Raises:
        RuntimeError: The direct requirement is empty or malformed.
    """
    parts: list[str] = requirement.split("=")
    name: str = _normalized_package_name(parts[0].strip())
    version: str | None = parts[1].strip() if len(parts) >= 2 else None
    build: str | None = parts[2].strip() if len(parts) == 3 else None
    if (
        len(parts) > 3
        or not name
        or not all(character.isalnum() or character == "-" for character in name)
        or version == ""
        or (len(parts) == 3 and not build)
    ):
        raise RuntimeError(f"invalid direct Conda requirement: {requirement}")
    return _CondaRequirement(name=name, version=version, build=build)


def _parse_pip_requirement_name(requirement: str) -> str:
    """Extract and normalize one direct pip distribution name.

    Args:
        requirement (str): PEP 508-style direct requirement.

    Returns:
        str: Normalized distribution name.

    Raises:
        RuntimeError: The requirement does not begin with a package name.
    """
    match: re.Match[str] | None = re.match(r"[A-Za-z0-9][A-Za-z0-9_.-]*", requirement)
    if match is None:
        raise RuntimeError(f"invalid direct pip requirement: {requirement}")
    return _normalized_package_name(match.group(0))


def _conda_package_records(prefix: Path) -> dict[str, _InstalledCondaPackage]:
    """Read installed package versions and builds from one Conda prefix.

    Args:
        prefix (Path): Active target environment prefix.

    Returns:
        dict[str, _InstalledCondaPackage]: Normalized names to installed fields.

    Raises:
        RuntimeError: A Conda package record is unreadable or malformed.
    """
    packages: dict[str, _InstalledCondaPackage] = {}
    for record_path in sorted((prefix / "conda-meta").glob("*.json")):
        try:
            raw: object = json.loads(record_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise TypeError("record must be an object")
            name: object = raw.get("name")
            version: object = raw.get("version")
            build: object = raw.get("build")
            if not isinstance(name, str) or not isinstance(version, str):
                raise TypeError("record lacks string name/version")
            if build is not None and not isinstance(build, str):
                raise TypeError("record has a non-string build")
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"invalid Conda package record: {record_path}"
            ) from error
        packages[_normalized_package_name(name)] = _InstalledCondaPackage(
            version=version,
            build=build,
        )
    return packages


def _version_matches_prefix(actual: str, required: str) -> bool:
    """Apply Conda's simple single-equals prefix semantics.

    Args:
        actual (str): Installed version.
        required (str): Requested version or wildcard prefix.

    Returns:
        bool: Whether the installed version belongs to the requested prefix.
    """
    if required in {"*", ".*"}:
        return True
    prefix: str = required.removesuffix("*").rstrip(".")
    return actual == prefix or actual.startswith(f"{prefix}.")


def _validate_ffmpeg_executable(
    active_prefix: Path,
    problems: list[str],
) -> None:
    """Append validation problems for the Conda environment's FFmpeg binary.

    Args:
        active_prefix (Path): Resolved target environment prefix.
        problems (list[str]): Mutable list collecting validation failures.

    Returns:
        None.
    """
    executable_name: str = "ffmpeg"
    candidate_path: Path = active_prefix / "bin" / executable_name
    if not candidate_path.is_file() or not os.access(candidate_path, os.X_OK):
        problems.append(f"{executable_name} executable is missing")
        return
    try:
        executable_path: Path = candidate_path.resolve(strict=True)
    except OSError as error:
        problems.append(
            f"{executable_name} executable cannot resolve: {type(error).__name__}"
        )
        return
    try:
        executable_path.relative_to(active_prefix)
    except ValueError:
        problems.append(
            f"{executable_name} executable is outside the Conda prefix: "
            f"{executable_path}"
        )
        return
    try:
        executable_probe: subprocess.CompletedProcess[bytes] = subprocess.run(
            [str(executable_path), "-version"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as error:
        problems.append(
            f"{executable_name} executable cannot run: {type(error).__name__}"
        )
        return
    if executable_probe.returncode != 0:
        problems.append(
            f"{executable_name} executable failed its version probe: "
            f"status={executable_probe.returncode}"
        )
