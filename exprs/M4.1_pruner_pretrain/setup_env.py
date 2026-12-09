# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Validate, create, or update the isolated M4.1 conda environment.

The generated SLURM graph runs this script before model prefetch so a fresh
cluster account does not depend on an environment having been prepared by hand.
An already-reconciled shared environment exits after read-only validation so
concurrent jobs never observe an unnecessary package transaction.
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

# Direct execution starts with only this experiment directory importable.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stove.conda_environment import (  # noqa: E402
    conda_environment_python,
    conda_executable,
    CondaEnvironmentInterpreterError,
    environment_exists,
    EnvironmentRequirements,
    install_prefix_first_activation_hook,
    load_environment_requirements,
    require_conda_environment_prefix,
    require_environment_name as _require_environment_name,
    validate_active_environment,
    validate_prefix_first_activation_hook,
)
from stove.progress import report_safe  # noqa: E402

# ``metadata`` remains a public module binding for tests that simulate the
# target prefix. The shared validator imports the same singleton module.
__all__: tuple[str, ...] = (
    "EnvironmentRequirements",
    "environment_exists",
    "load_environment_requirements",
    "metadata",
    "validate_active_environment",
)

# Environment name declared by the adjacent YAML file.
ENVIRONMENT_NAME: str = "stove-m41"

# torch 2.12's cuDNN 9.20 wheel omits H200-required sublibraries. cuDNN keeps
# ABI compatibility within major version 9, and 9.23.2.1 is the repository's
# already-tested override in the stove and stove-m111 environments.
CUDNN_OVERRIDE: str = "nvidia-cudnn-cu13==9.23.2.1"

# Validate both the library PyTorch actually imports and the two libraries
# absent from the cuDNN 9.20 wheel that torch 2.12 pins. This program executes inside the
# target environment through an exact-prefix Conda run and its absolute
# Conda-reported interpreter.
CUDNN_VERSION: int = 92302
CUDNN_REQUIRED_SUBLIBRARIES: tuple[str, ...] = (
    "libcudnn_engines_tensor_ir.so.9",
    "libcudnn_ext.so.9",
)
CUDNN_VALIDATION_PROGRAM: str = "\n".join(
    (
        "from pathlib import Path",
        "import torch",
        f"expected = {CUDNN_VERSION}",
        "actual = torch.backends.cudnn.version()",
        "root = Path(torch.__file__).resolve().parents[1] / 'nvidia/cudnn/lib'",
        f"required = {CUDNN_REQUIRED_SUBLIBRARIES!r}",
        "missing = [name for name in required if not (root / name).is_file()]",
        "if actual != expected or missing:",
        "    raise RuntimeError(",
        "        f'cuDNN override validation failed: expected={expected}, '",
        "        f'actual={actual}, missing={missing}, root={root}'",
        "    )",
    )
)


def _prefix_first_process_environment(interpreter: Path) -> dict[str, str]:
    """Build a child environment with the target prefix ahead of host aliases.

    Args:
        interpreter (Path): Verified absolute interpreter in ``PREFIX/bin``.

    Returns:
        dict[str, str]: Copy of the current environment with ``PREFIX/bin``
        prepended to PATH.
    """
    process_environment: dict[str, str] = dict(os.environ)
    inherited_path: str = process_environment.get("PATH", "")
    separator: str = os.pathsep if inherited_path else ""
    process_environment["PATH"] = f"{interpreter.parent}{separator}{inherited_path}"
    return process_environment


def validate_environment_requirements(
    name: str,
    environment: Path,
) -> int:
    """Validate every direct YAML requirement without mutating the environment.

    Args:
        name (str): Conda environment to inspect.
        environment (Path): Adjacent YAML parsed inside the target interpreter.

    Returns:
        int: Validation subprocess status.

    Raises:
        subprocess.CalledProcessError: Conda cannot enumerate environments.
        CondaEnvironmentInterpreterError: The target interpreter is unsafe.
        RuntimeError: The environment, inventory, or controller is invalid.
    """
    interpreter: Path = conda_environment_python(name)
    prefix: Path = interpreter.parent.parent
    command: list[str] = [
        str(conda_executable()),
        "run",
        "--prefix",
        str(prefix),
        str(interpreter),
        str(Path(__file__).resolve()),
        "--validate-only",
        str(environment),
        "--expected-name",
        name,
        "--expected-prefix",
        str(prefix),
    ]
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        command,
        check=False,
        env=_prefix_first_process_environment(interpreter),
        text=True,
    )
    return completed.returncode


def reconcile_cudnn_override(name: str) -> int:
    """Install the known-good cuDNN bundle after pip resolves torch.

    torch 2.12 declares ``nvidia-cudnn-cu13==9.20.0.48`` exactly, so putting
    the override in the same requirements transaction makes pip reject the
    environment. A separate ``--no-deps`` transaction is intentional: cuDNN
    9.x preserves its ABI, while 9.23 restores the tensor-IR and extension
    sublibraries missing from the 9.20 wheel used by this cluster.

    Args:
        name (str): Conda environment to repair.

    Returns:
        int: pip's process status.

    Raises:
        subprocess.CalledProcessError: Conda cannot enumerate environments.
        CondaEnvironmentInterpreterError: The target interpreter is unsafe.
        RuntimeError: The environment, inventory, or controller is invalid.
    """
    interpreter: Path = conda_environment_python(name)
    prefix: Path = interpreter.parent.parent
    command: list[str] = [
        str(conda_executable()),
        "run",
        "--prefix",
        str(prefix),
        str(interpreter),
        "-m",
        "pip",
        "install",
        "--no-deps",
        "--upgrade",
        CUDNN_OVERRIDE,
    ]
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        command,
        check=False,
        env=_prefix_first_process_environment(interpreter),
        text=True,
    )
    return completed.returncode


def validate_cudnn_override(name: str) -> int:
    """Validate the loaded cuDNN version and restored sublibraries.

    Args:
        name (str): Conda environment to inspect.

    Returns:
        int: Validation subprocess status.

    Raises:
        subprocess.CalledProcessError: Conda cannot enumerate environments.
        CondaEnvironmentInterpreterError: The target interpreter is unsafe.
        RuntimeError: The environment, inventory, or controller is invalid.
    """
    interpreter: Path = conda_environment_python(name)
    prefix: Path = interpreter.parent.parent
    command: list[str] = [
        str(conda_executable()),
        "run",
        "--prefix",
        str(prefix),
        str(interpreter),
        "-c",
        CUDNN_VALIDATION_PROGRAM,
    ]
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        command,
        check=False,
        env=_prefix_first_process_environment(interpreter),
        text=True,
    )
    return completed.returncode


def install_environment_activation_hook(name: str) -> Path:
    """Install the exact prefix-first activation hook in a named environment.

    Args:
        name (str): Conda environment to update.

    Returns:
        Path: Installed and verified hook path.

    Raises:
        subprocess.CalledProcessError: Conda cannot enumerate environments.
        RuntimeError: The environment is missing or the hook cannot be
            installed and verified exactly.
    """
    prefix: Path = require_conda_environment_prefix(name)
    return install_prefix_first_activation_hook(prefix)


def validate_environment_activation_hook(name: str) -> Path:
    """Validate the exact prefix-first hook in a named environment.

    Args:
        name (str): Conda environment to inspect.

    Returns:
        Path: Verified hook path.

    Raises:
        subprocess.CalledProcessError: Conda cannot enumerate environments.
        RuntimeError: The environment is missing or the hook is invalid.
    """
    prefix: Path = require_conda_environment_prefix(name)
    return validate_prefix_first_activation_hook(prefix)


def main(*, repair_existing: bool = False) -> int:
    """Create a missing environment or validate an existing one.

    Args:
        repair_existing (bool): Explicitly allow mutation of an existing,
            invalid environment. The generated experiment graph leaves this
            false so running jobs cannot observe an underfoot package update.

    Returns:
        int: Conda's process status.

    Raises:
        RuntimeError: Conda's environment inventory or YAML is malformed.
        subprocess.CalledProcessError: Conda cannot enumerate environments.
    """
    report_safe(0.0, progress_total=(0, 1))
    environment: Path = Path(__file__).with_name("environment.yml")
    requirements: EnvironmentRequirements = load_environment_requirements(environment)
    _require_environment_name(requirements, ENVIRONMENT_NAME)
    exists: bool = environment_exists(ENVIRONMENT_NAME)
    if exists:
        try:
            requirements_status: int = validate_environment_requirements(
                ENVIRONMENT_NAME,
                environment,
            )
        except CondaEnvironmentInterpreterError:
            if not repair_existing:
                raise
            # A broken interpreter is itself dependency drift. Explicit repair
            # must still be able to ask Conda to reconstruct the prefix.
            requirements_status = 1
        cudnn_status: int = 0
        if requirements_status == 0:
            cudnn_status = validate_cudnn_override(ENVIRONMENT_NAME)
            if cudnn_status == 0:
                try:
                    validate_environment_activation_hook(ENVIRONMENT_NAME)
                except RuntimeError:
                    if not repair_existing:
                        raise
                    # A missing or stale hook does not justify a package
                    # transaction in an otherwise valid shared environment.
                    install_environment_activation_hook(ENVIRONMENT_NAME)
                    validate_environment_activation_hook(ENVIRONMENT_NAME)
                report_safe(100.0, progress_total=(1, 1))
                return 0
        validation_status: int = (
            requirements_status if requirements_status != 0 else cudnn_status
        )
        if not repair_existing:
            # A failed probe can represent dependency drift or transient I/O.
            # Neither authorizes mutating a prefix used by live jobs.
            return validation_status
        command: list[str] = [
            str(conda_executable()),
            "env",
            "update",
            "--file",
            str(environment),
            "--prune",
        ]
    else:
        command = [
            str(conda_executable()),
            "env",
            "create",
            "--file",
            str(environment),
        ]
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        command,
        check=False,
        text=True,
    )
    if completed.returncode != 0:
        return completed.returncode
    install_environment_activation_hook(ENVIRONMENT_NAME)
    override_status: int = reconcile_cudnn_override(ENVIRONMENT_NAME)
    if override_status != 0:
        return override_status
    requirements_status = validate_environment_requirements(
        ENVIRONMENT_NAME,
        environment,
    )
    if requirements_status != 0:
        return requirements_status
    validation_status = validate_cudnn_override(ENVIRONMENT_NAME)
    if validation_status != 0:
        return validation_status
    validate_environment_activation_hook(ENVIRONMENT_NAME)
    report_safe(100.0, progress_total=(1, 1))
    return 0


def _entrypoint(argv: Sequence[str] | None = None) -> int:
    """Dispatch setup or the internal target-environment validation mode.

    Args:
        argv (Sequence[str] | None): Optional argument vector for tests.

    Returns:
        int: Process status.

    Raises:
        RuntimeError: Validation finds malformed requirements or an incomplete
            active environment.
        SystemExit: Command-line arguments are invalid.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validate-only",
        type=Path,
        help="validate this environment YAML in the active interpreter",
    )
    parser.add_argument(
        "--expected-name",
        help="target name required by internal validation mode",
    )
    parser.add_argument(
        "--expected-prefix",
        type=Path,
        help="exact target prefix required by internal validation mode",
    )
    parser.add_argument(
        "--repair-existing",
        action="store_true",
        help="explicitly reconcile an invalid existing shared environment",
    )
    parser.add_argument(
        "--validate-cudnn-only",
        metavar="ENVIRONMENT",
        help="run the M4.1 cuDNN runtime probe against another named prefix",
    )
    arguments: argparse.Namespace = parser.parse_args(argv)
    if arguments.validate_cudnn_only is not None:
        if (
            arguments.validate_only is not None
            or arguments.expected_name is not None
            or arguments.expected_prefix is not None
            or arguments.repair_existing
        ):
            parser.error("--validate-cudnn-only cannot be combined with setup options")
        return validate_cudnn_override(arguments.validate_cudnn_only)
    if arguments.validate_only is not None:
        if arguments.expected_name is None or arguments.expected_prefix is None:
            parser.error(
                "--validate-only requires --expected-name and --expected-prefix"
            )
        requirements: EnvironmentRequirements = load_environment_requirements(
            arguments.validate_only
        )
        _require_environment_name(requirements, arguments.expected_name)
        if (
            not arguments.expected_prefix.is_absolute()
            or arguments.expected_prefix.name != arguments.expected_name
        ):
            raise RuntimeError(
                "expected Conda prefix does not match the requested environment: "
                f"name={arguments.expected_name} prefix={arguments.expected_prefix}"
            )
        validate_active_environment(
            requirements,
            expected_prefix=arguments.expected_prefix,
        )
        return 0
    if arguments.expected_name is not None or arguments.expected_prefix is not None:
        parser.error(
            "--expected-name and --expected-prefix are only valid with --validate-only"
        )
    return main(repair_existing=arguments.repair_existing)


if __name__ == "__main__":
    raise SystemExit(_entrypoint())
