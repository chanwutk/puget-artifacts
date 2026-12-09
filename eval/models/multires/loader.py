# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Select and load a multi-resolution geometry implementation.

The pure-Python reference lives in :mod:`eval.models.multires.geom`; its Cython
twin normally lives in :mod:`eval.models.multires.c.geom`.  Production jobs run
from recursively read-only source snapshots, so callers may instead pin an
external extension by absolute path and SHA-256.  That path is verified and
loaded exactly; validation or import failure is fatal and never falls back to
another module.

The historical build-in-place path remains available when ``use_cython=True``
and no external artifact is supplied.  It is useful for mutable interactive
checkouts, but immutable jobs should use :mod:`eval.models.multires.cython_cache`.
"""

from __future__ import annotations

import fcntl
import hashlib
import hmac
import importlib
import importlib.machinery
import importlib.util
import re
import stat
import subprocess
import sys
import threading
from pathlib import Path
from types import ModuleType
from typing import Callable, cast

import numpy as np
from loguru import logger as eval_logger

from eval.models.multires.geom import GeomModule

# A compiled extension must carry one of the suffixes importlib recognizes for
# this interpreter.  The cache builder emits the current interpreter's exact
# EXT_SUFFIX, while the broader set keeps the explicit loader honest for valid
# abi3 extensions too.
_EXTENSION_SUFFIXES: tuple[str, ...] = tuple(importlib.machinery.EXTENSION_SUFFIXES)
_SHA256_PATTERN: re.Pattern[str] = re.compile(r"[0-9a-fA-F]{64}")
_REQUIRED_FUNCTIONS: tuple[str, ...] = (
    "plan_multires_tokens",
    "rebuild_input_ids",
    "build_position_ids",
)
# Direct extension loading bypasses importlib's per-module locks.  Keep a
# private equivalent so only the authenticated artifact being initialized is
# serialized; unrelated external extensions can still load concurrently.
_EXTERNAL_MODULE_LOCKS_GUARD: threading.Lock = threading.Lock()
_EXTERNAL_MODULE_LOCKS: dict[str, threading.Lock] = {}

# This fixture deliberately removes the first of two visual runs.  An obsolete
# build_position_ids implementation can still expose the right symbol, but it
# either rejects the boundary keywords or places the text after the removed run
# at position 1 instead of advancing past that cube to position 5.
_POSITION_PREFLIGHT_EXPECTED: list[list[list[int]]] = [
    [[0, 5, 6, 12]],
    [[0, 5, 8, 12]],
    [[0, 5, 9, 12]],
]


def _get_external_module_lock(module_name: str) -> threading.Lock:
    """Return the process-local lock for one private module name.

    Args:
        module_name (str): Deterministic name for an authenticated extension.

    Returns:
        threading.Lock: Lock serializing publication of that module.
    """
    with _EXTERNAL_MODULE_LOCKS_GUARD:
        module_lock: threading.Lock | None = _EXTERNAL_MODULE_LOCKS.get(module_name)
        if module_lock is None:
            module_lock = threading.Lock()
            _EXTERNAL_MODULE_LOCKS[module_name] = module_lock
        return module_lock


def _sha256_file(path: Path) -> str:
    """Hash one regular file without loading the extension into memory at once.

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


def _validate_geom_module(module: ModuleType, module_path: Path) -> GeomModule:
    """Check that a dynamically loaded extension exposes the geom API.

    Args:
        module (ModuleType): Loaded extension module.
        module_path (Path): Origin used in an actionable failure message.

    Returns:
        GeomModule: The structurally validated module.

    Raises:
        RuntimeError: If a required geometry function is absent, not callable,
            or does not implement boundary-aware position IDs correctly.
    """
    missing: list[str] = [
        name
        for name in _REQUIRED_FUNCTIONS
        if not callable(getattr(module, name, None))
    ]
    if missing:
        raise RuntimeError(
            f"external geom extension {module_path} lacks callable API members: "
            f"{', '.join(missing)}"
        )
    _require_boundary_aware_position_ids(module, module_path)
    return cast(GeomModule, module)


def _require_boundary_aware_position_ids(
    module: ModuleType,
    module_path: Path,
) -> None:
    """Exercise the boundary-aware position API on a removed visual run.

    Checking only for a callable symbol admitted obsolete Cython binaries whose
    positional function predated ``base_ids_row`` and ``base_run_lens``.  This
    small deterministic call also catches binaries that accept the keywords but
    silently retain the legacy behavior.

    Args:
        module (ModuleType): Geometry extension exposing required callables.
        module_path (Path): Origin used in an actionable failure message.

    Returns:
        None.

    Raises:
        RuntimeError: If ``build_position_ids`` rejects the boundary-aware API,
            fails on the compatibility fixture, or returns incorrect positions.
    """
    build_position_ids: Callable[..., object] = cast(
        Callable[..., object], module.build_position_ids
    )
    video_token_id: int = 99
    base_ids_row: np.ndarray = np.array(  # (5,)
        [10, video_token_id, 11, video_token_id, 12], dtype=np.int64
    )
    new_ids_row: np.ndarray = np.array(  # (4,)
        [10, 11, video_token_id, 12], dtype=np.int64
    )
    hw: np.ndarray = np.array([[2, 3]], dtype=np.int64)  # (1, 2)
    cube_counts: np.ndarray = np.array([0, 1], dtype=np.int64)  # (2,)
    cube_advance: np.ndarray = np.array([4, 6], dtype=np.int64)  # (2,)
    base_run_lens: np.ndarray = np.array([1, 1], dtype=np.int64)  # (2,)
    try:
        positions: object = build_position_ids(
            new_ids_row,
            video_token_id,
            hw,
            cube_counts,
            cube_advance,
            base_ids_row=base_ids_row,
            base_run_lens=base_run_lens,
        )
        tolist: Callable[[], object] = cast(
            Callable[[], object], getattr(positions, "tolist")
        )
        actual_positions: object = tolist()
    except Exception as exc:
        raise RuntimeError(
            f"external geom extension {module_path} is incompatible with the "
            "boundary-aware build_position_ids API: the preflight call failed "
            f"with {type(exc).__name__}: {exc}"
        ) from exc

    if actual_positions != _POSITION_PREFLIGHT_EXPECTED:
        raise RuntimeError(
            f"external geom extension {module_path} is incompatible with the "
            "boundary-aware build_position_ids behavior: expected empty-cube "
            f"preflight positions {_POSITION_PREFLIGHT_EXPECTED}, got "
            f"{actual_positions}"
        )


def _normalize_external_digest(expected_sha256: str) -> str:
    """Validate and normalize an externally pinned extension digest.

    Args:
        expected_sha256 (str): Expected hexadecimal SHA-256.

    Returns:
        str: Lowercase 64-character digest.

    Raises:
        RuntimeError: If the digest is not exactly 64 hexadecimal characters.
    """
    if _SHA256_PATTERN.fullmatch(expected_sha256) is None:
        raise RuntimeError("expected_sha256 must be exactly 64 hexadecimal characters")
    return expected_sha256.lower()


def _resolve_external_module_path(module_path: str | Path) -> Path:
    """Resolve and validate an external extension path without importing it.

    Args:
        module_path (str | Path): Requested absolute extension path.

    Returns:
        Path: Resolved regular-file path with a recognized extension suffix.

    Raises:
        RuntimeError: If the path is relative, a symlink, absent, non-regular,
            or has an unsupported extension suffix.
    """
    requested_path: Path = Path(module_path).expanduser()
    if not requested_path.is_absolute():
        raise RuntimeError(
            f"external geom extension path must be absolute: {module_path}"
        )
    if requested_path.is_symlink():
        raise RuntimeError(
            f"external geom extension must not be a symlink: {requested_path}"
        )
    try:
        resolved_path: Path = requested_path.resolve(strict=True)
        # Validate the canonical path whose bytes are subsequently hashed and
        # imported.  Checking ``requested_path`` first can validate a different
        # target if a symlinked parent changes between ``stat`` and ``resolve``.
        mode: int = resolved_path.stat().st_mode
    except OSError as exc:
        raise RuntimeError(
            f"external geom extension does not resolve to a readable file: "
            f"{requested_path}"
        ) from exc
    if not stat.S_ISREG(mode):
        raise RuntimeError(
            f"external geom extension must be a regular file: {requested_path}"
        )
    if not resolved_path.name.endswith(_EXTENSION_SUFFIXES):
        allowed: str = ", ".join(_EXTENSION_SUFFIXES)
        raise RuntimeError(
            f"external geom extension has an unrecognized suffix: {resolved_path}; "
            f"expected one of {allowed}"
        )
    return resolved_path


def _require_external_module_digest(
    resolved_path: Path,
    expected_sha256: str,
) -> None:
    """Verify the exact extension bytes against their authenticated digest.

    Args:
        resolved_path (Path): Validated extension path.
        expected_sha256 (str): Normalized expected digest.

    Returns:
        None.

    Raises:
        RuntimeError: If the file digest does not match the pin.
    """
    actual_sha256: str = _sha256_file(resolved_path)
    if not hmac.compare_digest(actual_sha256, expected_sha256):
        raise RuntimeError(
            f"external geom extension SHA-256 mismatch for {resolved_path}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )


def _external_module_name(resolved_path: Path, module_sha256: str) -> str:
    """Build the deterministic private import name for a pinned extension.

    Args:
        resolved_path (Path): Canonical extension path.
        module_sha256 (str): Authenticated extension digest.

    Returns:
        str: Private module name ending in ``.geom`` for ``PyInit_geom``.
    """
    path_sha256: str = hashlib.sha256(str(resolved_path).encode("utf-8")).hexdigest()
    return f"_stove_external_multires_{module_sha256}_{path_sha256}.geom"


def _load_new_external_module(module_name: str, resolved_path: Path) -> GeomModule:
    """Import a previously unseen authenticated extension module.

    Args:
        module_name (str): Deterministic private module name.
        resolved_path (Path): Authenticated extension path.

    Returns:
        GeomModule: Imported and interface-validated extension.

    Raises:
        RuntimeError: If an extension loader cannot be created or import fails.
    """
    spec: importlib.machinery.ModuleSpec | None = (
        importlib.util.spec_from_file_location(
            module_name,
            resolved_path,
        )
    )
    if spec is None or not isinstance(
        spec.loader, importlib.machinery.ExtensionFileLoader
    ):
        raise RuntimeError(
            f"could not create an extension-module loader for {resolved_path}"
        )
    try:
        module: ModuleType = importlib.util.module_from_spec(spec)
    except Exception as exc:
        raise RuntimeError(
            f"failed to import pinned external geom extension {resolved_path}: {exc}"
        ) from exc

    # ExtensionFileLoader expects the module to be registered while its native
    # initializer runs.  The caller holds this module name's lock throughout,
    # so another load_geom call cannot observe this provisional entry.
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
        return _validate_geom_module(module, resolved_path)
    except BaseException as exc:
        # Match importlib's rollback contract: no cache entry may survive a
        # failed execution or interface validation.
        sys.modules.pop(module_name, None)
        if isinstance(exc, Exception):
            raise RuntimeError(
                f"failed to import pinned external geom extension "
                f"{resolved_path}: {exc}"
            ) from exc
        raise


def _load_external_geom(
    module_path: str | Path,
    expected_sha256: str,
) -> GeomModule:
    """Verify and import one exact external Cython geometry extension.

    The dynamic module name deliberately ends in ``.geom``.  CPython derives
    the extension initializer from that final component and therefore looks
    for ``PyInit_geom``, which is what the bare ``Extension("geom", ...)``
    build exports.  A hash of both content and canonical path makes repeated
    loads deterministic without conflating two separately pinned files.

    Args:
        module_path (str | Path): Absolute regular, non-symlink extension path.
        expected_sha256 (str): Expected 64-hex SHA-256 of the exact file.

    Returns:
        GeomModule: Verified compiled geometry module.

    Raises:
        RuntimeError: If the path, digest, extension suffix, import, or module
            interface is invalid.
    """
    normalized_sha256: str = _normalize_external_digest(expected_sha256)
    resolved_path: Path = _resolve_external_module_path(module_path)
    _require_external_module_digest(resolved_path, normalized_sha256)
    module_name: str = _external_module_name(resolved_path, normalized_sha256)
    module_lock: threading.Lock = _get_external_module_lock(module_name)
    with module_lock:
        # Check only while holding the same lock used during initialization.
        # A waiter therefore sees either no module (after rollback) or a fully
        # executed and interface-validated module, never the provisional entry.
        cached: ModuleType | None = sys.modules.get(module_name)
        if cached is not None:
            spec_origin: str | None = getattr(
                getattr(cached, "__spec__", None), "origin", None
            )
            if spec_origin != str(resolved_path):
                raise RuntimeError(
                    "external geom module cache origin changed unexpectedly: "
                    f"expected {resolved_path}, got {spec_origin}"
                )
            return _validate_geom_module(cached, resolved_path)

        return _load_new_external_module(module_name, resolved_path)


def _try_import_packaged_geom() -> GeomModule | None:
    """Try to import the extension built beside ``geom.pyx``.

    Returns:
        GeomModule | None: Packaged extension, or None when it is unavailable.

    Raises:
        RuntimeError: If the packaged extension exists but cannot be imported.
    """
    importlib.invalidate_caches()
    module_name: str = "eval.models.multires.c.geom"
    spec: importlib.machinery.ModuleSpec | None = importlib.util.find_spec(module_name)
    if spec is None:
        return None

    try:
        packaged_geom: ModuleType = importlib.import_module(module_name)
    except ImportError as exc:
        # A discoverable extension that fails to load is not equivalent to an
        # extension that has not been built.  In particular, rebuilding cannot
        # repair a missing shared library or incompatible Python ABI, and
        # swallowing this exception would hide the actionable loader detail.
        raise RuntimeError(
            "packaged geom extension exists but could not be imported: "
            f"{module_name}: {exc}"
        ) from exc
    return cast(GeomModule, packaged_geom)


def load_geom(
    use_cython: bool,
    *,
    module_path: str | Path | None = None,
    expected_sha256: str | None = None,
) -> GeomModule:
    """Return the explicitly selected multi-resolution geom implementation.

    ``module_path`` and ``expected_sha256`` form one inseparable pin.  When
    present, the absolute regular non-symlink file is verified, loaded exactly,
    and validated against :class:`GeomModule`; no package import or build is
    attempted on failure.  When omitted, historical behavior is retained:
    ``use_cython=False`` imports the Python reference, while ``True`` imports
    the packaged twin or builds it in place under a serialized file lock.

    Args:
        use_cython (bool): Select the compiled implementation when True.
        module_path (str | Path | None): Optional absolute external extension.
        expected_sha256 (str | None): SHA-256 paired with ``module_path``.

    Returns:
        GeomModule: Selected geometry implementation.

    Raises:
        RuntimeError: If external arguments are unpaired or incompatible with
            ``use_cython``, external validation/import fails, or the requested
            packaged Cython extension cannot be built and imported.
    """
    has_module_path: bool = module_path is not None
    has_expected_sha256: bool = expected_sha256 is not None
    if has_module_path != has_expected_sha256:
        raise RuntimeError("module_path and expected_sha256 must be supplied together")
    if has_module_path and not use_cython:
        raise RuntimeError("external geom extension pins require use_cython=True")
    if module_path is not None and expected_sha256 is not None:
        return _load_external_geom(module_path, expected_sha256)

    if not use_cython:
        from eval.models.multires import geom as python_geom

        return python_geom

    packaged_geom: GeomModule | None = _try_import_packaged_geom()
    if packaged_geom is not None:
        return packaged_geom

    import eval.models.multires as multires_package

    c_dir: Path = Path(multires_package.__file__).resolve().parent / "c"
    setup_py: Path = c_dir / "setup.py"
    eval_logger.info(f"[geom] cython twin not built; building in {c_dir}")

    # Interactive sweep processes may share one mutable checkout.  flock is
    # released when the descriptor closes (including process death), and the
    # import is checked again after acquiring it so only the first waiter builds.
    with (c_dir / ".build.lock").open("w") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
        except OSError:
            eval_logger.warning("[geom] flock unsupported here; building unlocked")
        packaged_geom = _try_import_packaged_geom()
        if packaged_geom is None:
            process: subprocess.CompletedProcess[str] = subprocess.run(
                [sys.executable, str(setup_py), "build_ext", "--inplace"],
                cwd=str(c_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            if process.returncode != 0:
                raise RuntimeError(
                    "cython=True but building the geom extension failed:\n"
                    f"  {sys.executable} {setup_py} build_ext --inplace\n"
                    f"--- stdout ---\n{process.stdout}\n"
                    f"--- stderr ---\n{process.stderr}\n"
                    "Fix the build, or pass cython=False for the pure-Python path."
                )
            packaged_geom = _try_import_packaged_geom()

    if packaged_geom is None:
        raise RuntimeError(
            "cython=True: geom extension built but still not importable "
            f"(looked under {c_dir}/). Pass cython=False for the Python path."
        )
    eval_logger.info("[geom] built + loaded cython twin")
    return packaged_geom
