# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Canonical calibration and maximum-geometry smoke protocol artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from stove.slurm import atomic_write_text

from .calibration import (
    CALIBRATION_EFFECTIVE_BATCH,
    CALIBRATION_EXAMPLES,
    CALIBRATION_MULTIPLIERS,
    CALIBRATION_STEPS,
    CALIBRATION_WARMUP_STEPS,
)
from .hash_utils import file_sha256
from .json_utils import canonical_json
from .publication import fsync_directory
from .schema import ARCHITECTURES

# Frozen per-rank sizes probed by each architecture's maximum-geometry smoke.
SMOKE_MICROBATCHES: tuple[int, ...] = (1, 2, 4, 8)
AS_IS_SMOKE_FRAMES: int = 180
MAX_SMOKE_FRAMES: int = 512
MAX_SMOKE_PATCHES: int = 3600
MAX_TEXT_TOKENS: int = 1024
UNBUCKETED_MICROBATCH_PER_RANK_CAP: int = 1
# The disposable real-Trainer pilot must cross the step-513 fragmentation
# failure observed in the first production attempt.
PILOT_OPTIMIZER_STEPS: int = 520
SMOKE_SELECTION_RULE: str = (
    "largest_common_passing_compatible_with_effective_batch_32_and_unbucketed_cap"
)
PROTOCOL_BUNDLE_SCHEMA_VERSION: str = "m634-protocol-bundle-v1"
CALIBRATION_PROTOCOL_SCHEMA_VERSION: str = "m634-calibration-protocol-v1"
SMOKE_PROTOCOL_SCHEMA_VERSION: str = "m634-smoke-protocol-v3"

# Smoke artifacts distinguish the one-GPU measurement from its target topology.
SMOKE_ARM_SCHEMA_VERSION: str = "m634-smoke-arm-v4"
SMOKE_DECISION_SCHEMA_VERSION: str = "m634-smoke-v5"


@dataclass(frozen=True)
class ProtocolBinding:
    """Authenticated paths and identities for one protocol bundle.

    Attributes:
        calibration_path (Path): Canonical calibration protocol file.
        calibration_sha256 (str): Exact calibration protocol digest.
        smoke_path (Path): Canonical smoke protocol file.
        smoke_sha256 (str): Exact smoke protocol digest.
        manifest_path (Path): Canonical bundle manifest file.
        manifest_sha256 (str): Exact bundle manifest digest.
    """

    calibration_path: Path
    calibration_sha256: str
    smoke_path: Path
    smoke_sha256: str
    manifest_path: Path
    manifest_sha256: str


def _require_positive(value: int, name: str) -> int:
    """Require one positive protocol geometry value.

    Args:
        value (int): Candidate value.
        name (str): Diagnostic field name.

    Returns:
        int: The validated value.

    Raises:
        ValueError: The value is not positive.
    """
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _require_sha256(value: str, name: str) -> str:
    """Require one lowercase SHA-256 identity.

    Args:
        value (str): Candidate digest.
        name (str): Diagnostic field name.

    Returns:
        str: The validated digest.

    Raises:
        ValueError: The digest is malformed.
    """
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{name} must be lowercase SHA-256")
    return value


def require_smoke_frames(value: object) -> int:
    """Require the positive even frame count supported by the temporal pruner.

    Args:
        value (object): Candidate smoke frame count.

    Returns:
        int: Validated even frame count no greater than 512.

    Raises:
        ValueError: The value differs from the temporal-pruner frame contract.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
        or value % 2 != 0
        or value > MAX_SMOKE_FRAMES
    ):
        raise ValueError(
            f"smoke frames must be a positive even integer <= {MAX_SMOKE_FRAMES}"
        )
    return value


def require_smoke_patches(value: object) -> int:
    """Require a positive patch count inside the observed training geometry.

    Args:
        value (object): Candidate maximum patches per frame.

    Returns:
        int: Validated patch count no greater than 3600.

    Raises:
        ValueError: Value is not a supported positive patch count.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
        or value > MAX_SMOKE_PATCHES
    ):
        raise ValueError(
            f"smoke patches must be a positive integer <= {MAX_SMOKE_PATCHES}"
        )
    return value


def require_smoke_text_tokens(value: object) -> int:
    """Require complete 64-token chunks supported by the text tail.

    Args:
        value (object): Candidate maximum flattened prompt length.

    Returns:
        int: Validated token count between 64 and 1024.

    Raises:
        ValueError: Value is not an integer number of supported chunks.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 64
        or value % 64 != 0
        or value > MAX_TEXT_TOKENS
    ):
        raise ValueError(
            f"smoke text tokens must be a multiple of 64 between 64 and "
            f"{MAX_TEXT_TOKENS}"
        )
    return value


def protocol_payloads(
    *,
    source_snapshot_manifest_sha256: str,
    software_environment_sha256: str,
    nodes: int,
    gpus_per_node: int,
    frames: int,
    max_patches: int,
    max_text_tokens: int,
) -> tuple[dict[str, object], dict[str, object]]:
    """Build the two frozen protocols from explicit reproducibility inputs.

    Args:
        source_snapshot_manifest_sha256 (str): Authenticated source identity.
        software_environment_sha256 (str): Frozen environment identity.
        nodes (int): Intended training node count.
        gpus_per_node (int): Intended DDP processes per node.
        frames (int): Exact sampled-frame count used by smoke.
        max_patches (int): Maximum patches per frame used by smoke.
        max_text_tokens (int): Maximum prompt tokens used by smoke.

    Returns:
        tuple[dict[str, object], dict[str, object]]: Calibration and smoke payloads.

    Raises:
        ValueError: A digest or geometry value is invalid.
    """
    source_digest: str = _require_sha256(
        source_snapshot_manifest_sha256, "source snapshot manifest digest"
    )
    environment_digest: str = _require_sha256(
        software_environment_sha256, "software environment digest"
    )
    node_count: int = _require_positive(nodes, "nodes")
    local_processes: int = _require_positive(gpus_per_node, "GPUs per node")
    if local_processes > 8:
        raise ValueError("GPUs per node cannot exceed the eight-GPU node shape")
    topology: dict[str, int] = {
        "nodes": node_count,
        "gpus_per_node": local_processes,
        "world_size": node_count * local_processes,
    }
    calibration: dict[str, object] = {
        "schema_version": CALIBRATION_PROTOCOL_SCHEMA_VERSION,
        "source_snapshot_manifest_sha256": source_digest,
        "software_environment_sha256": environment_digest,
        "topology": topology,
        "view": "temporal_as_is",
        "seed": 0,
        "examples": CALIBRATION_EXAMPLES,
        "optimizer_steps": CALIBRATION_STEPS,
        "warmup_steps": CALIBRATION_WARMUP_STEPS,
        "effective_batch": CALIBRATION_EFFECTIVE_BATCH,
        "arms": [
            {"architecture": architecture, "multiplier": multiplier}
            for architecture in ARCHITECTURES
            for multiplier in CALIBRATION_MULTIPLIERS
        ],
    }
    smoke: dict[str, object] = {
        "schema_version": SMOKE_PROTOCOL_SCHEMA_VERSION,
        "source_snapshot_manifest_sha256": source_digest,
        "software_environment_sha256": environment_digest,
        "target_topology": topology,
        "probe_topology": {"nodes": 1, "gpus_per_node": 1, "world_size": 1},
        "frames": require_smoke_frames(frames),
        "microbatches_per_rank": list(SMOKE_MICROBATCHES),
        "microbatch_per_rank_cap": UNBUCKETED_MICROBATCH_PER_RANK_CAP,
        "max_patches": require_smoke_patches(max_patches),
        "max_text_tokens": require_smoke_text_tokens(max_text_tokens),
        "selection_rule": SMOKE_SELECTION_RULE,
    }
    return calibration, smoke


def _read_canonical(path: Path, schema: str) -> dict[str, object]:
    """Read one safe canonical JSON protocol artifact.

    Args:
        path (Path): Protocol or manifest path.
        schema (str): Required schema version.

    Returns:
        dict[str, object]: Parsed canonical payload.

    Raises:
        RuntimeError: The file is unsafe, malformed, noncanonical, or wrong-schema.
    """
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"protocol artifact is missing or unsafe: {path}")
    try:
        raw: str = path.read_text(encoding="utf-8")
        value: object = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"protocol artifact is unreadable: {path}") from error
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != schema
        or raw != canonical_json(value) + "\n"
    ):
        raise RuntimeError(f"protocol artifact differs from {schema}: {path}")
    return cast(dict[str, object], value)


def _path_present(path: Path) -> bool:
    """Return whether a destination exists, including a broken symlink.

    Args:
        path (Path): Destination to inspect.

    Returns:
        bool: Whether any directory entry occupies the destination.
    """
    return path.exists() or path.is_symlink()


def _authenticate_exact_bundle(
    root: Path,
    *,
    calibration_text: str,
    smoke_text: str,
    manifest_text: str,
) -> ProtocolBinding:
    """Authenticate a complete winner before accepting an idempotent retry.

    Args:
        root (Path): Published protocol-bundle directory.
        calibration_text (str): Exact requested calibration protocol bytes.
        smoke_text (str): Exact requested smoke protocol bytes.
        manifest_text (str): Exact requested bundle-manifest bytes.

    Returns:
        ProtocolBinding: Completely authenticated exact bundle.

    Raises:
        FileExistsError: A complete valid bundle differs from the request.
        RuntimeError: The destination is unsafe, incomplete, or malformed.
    """
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError(f"protocol bundle destination is unsafe: {root}")
    manifest_path: Path = root / "manifest.json"
    _read_canonical(manifest_path, PROTOCOL_BUNDLE_SCHEMA_VERSION)
    observed: ProtocolBinding = load_protocol_bundle(
        root,
        expected_manifest_sha256=file_sha256(manifest_path),
    )
    observed_texts: tuple[str, str, str] = (
        observed.calibration_path.read_text(encoding="utf-8"),
        observed.smoke_path.read_text(encoding="utf-8"),
        observed.manifest_path.read_text(encoding="utf-8"),
    )
    if observed_texts != (calibration_text, smoke_text, manifest_text):
        raise FileExistsError(f"protocol bundle conflicts with request: {root}")
    return observed


def publish_protocol_bundle(
    root: Path,
    *,
    source_snapshot_manifest_sha256: str,
    software_environment_sha256: str,
    nodes: int,
    gpus_per_node: int,
    frames: int,
    max_patches: int,
    max_text_tokens: int,
) -> ProtocolBinding:
    """Atomically publish or authenticate one reproducible protocol bundle.

    Args:
        root (Path): Destination directory, published as a unit.
        source_snapshot_manifest_sha256 (str): Authenticated source identity.
        software_environment_sha256 (str): Frozen environment identity.
        nodes (int): Intended training node count.
        gpus_per_node (int): Intended DDP processes per node.
        frames (int): Exact sampled-frame count used by smoke.
        max_patches (int): Maximum patches per frame used by smoke.
        max_text_tokens (int): Maximum prompt tokens used by smoke.

    Returns:
        ProtocolBinding: Published paths and exact-byte identities.

    Raises:
        FileExistsError: Existing bundle differs from the requested protocol.
        RuntimeError: Existing bundle is malformed or cannot be authenticated.
        ValueError: A digest or geometry value is invalid.
    """
    calibration: dict[str, object]
    smoke: dict[str, object]
    calibration, smoke = protocol_payloads(
        source_snapshot_manifest_sha256=source_snapshot_manifest_sha256,
        software_environment_sha256=software_environment_sha256,
        nodes=nodes,
        gpus_per_node=gpus_per_node,
        frames=frames,
        max_patches=max_patches,
        max_text_tokens=max_text_tokens,
    )
    calibration_text: str = canonical_json(calibration) + "\n"
    smoke_text: str = canonical_json(smoke) + "\n"
    calibration_digest: str = hashlib.sha256(
        calibration_text.encode("utf-8")
    ).hexdigest()
    smoke_digest: str = hashlib.sha256(smoke_text.encode("utf-8")).hexdigest()
    manifest: dict[str, object] = {
        "schema_version": PROTOCOL_BUNDLE_SCHEMA_VERSION,
        "source_snapshot_manifest_sha256": source_snapshot_manifest_sha256,
        "software_environment_sha256": software_environment_sha256,
        "topology": {
            "nodes": nodes,
            "gpus_per_node": gpus_per_node,
            "world_size": nodes * gpus_per_node,
        },
        "calibration": {
            "filename": "calibration_protocol.json",
            "sha256": calibration_digest,
        },
        "smoke": {"filename": "smoke_protocol.json", "sha256": smoke_digest},
    }
    manifest_text: str = canonical_json(manifest) + "\n"
    if _path_present(root):
        return _authenticate_exact_bundle(
            root,
            calibration_text=calibration_text,
            smoke_text=smoke_text,
            manifest_text=manifest_text,
        )
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.parent.is_symlink() or not root.parent.is_dir():
        raise RuntimeError(f"protocol bundle parent is unsafe: {root.parent}")
    restart: str = os.environ.get("SLURM_RESTART_COUNT", "0")
    stage: Path = root.parent / (
        f".{root.name}.incomplete.r{restart}.p{os.getpid()}.{uuid.uuid4().hex}"
    )
    stage.mkdir(mode=0o700)
    try:
        atomic_write_text(stage / "calibration_protocol.json", calibration_text)
        atomic_write_text(stage / "smoke_protocol.json", smoke_text)
        atomic_write_text(stage / "manifest.json", manifest_text)
        try:
            # A populated directory cannot replace another populated directory,
            # so concurrent publishers race create-only at this final rename.
            os.rename(stage, root)
        except OSError:
            if not _path_present(root):
                raise
            return _authenticate_exact_bundle(
                root,
                calibration_text=calibration_text,
                smoke_text=smoke_text,
                manifest_text=manifest_text,
            )
        fsync_directory(root.parent)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return _authenticate_exact_bundle(
        root,
        calibration_text=calibration_text,
        smoke_text=smoke_text,
        manifest_text=manifest_text,
    )


def load_protocol_bundle(
    root: Path, *, expected_manifest_sha256: str
) -> ProtocolBinding:
    """Authenticate a complete canonical protocol bundle.

    Args:
        root (Path): Published bundle directory.
        expected_manifest_sha256 (str): Exact manifest digest.

    Returns:
        ProtocolBinding: Authenticated paths and identities.

    Raises:
        RuntimeError: Root, manifest, filenames, or protocol digests differ.
        ValueError: The expected manifest digest is malformed.
    """
    expected: str = _require_sha256(
        expected_manifest_sha256, "protocol manifest digest"
    )
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError("protocol bundle root is missing or unsafe")
    manifest_path: Path = root / "manifest.json"
    manifest: dict[str, object] = _read_canonical(
        manifest_path, PROTOCOL_BUNDLE_SCHEMA_VERSION
    )
    if file_sha256(manifest_path) != expected:
        raise RuntimeError("protocol bundle manifest digest mismatch")
    paths: dict[str, Path] = {}
    digests: dict[str, str] = {}
    schemas: dict[str, str] = {
        "calibration": CALIBRATION_PROTOCOL_SCHEMA_VERSION,
        "smoke": SMOKE_PROTOCOL_SCHEMA_VERSION,
    }
    for name, schema in schemas.items():
        record_value: object = manifest.get(name)
        if not isinstance(record_value, dict):
            raise RuntimeError(f"protocol bundle lacks {name} identity")
        filename: object = record_value.get("filename")
        digest: object = record_value.get("sha256")
        if (
            not isinstance(filename, str)
            or Path(filename).name != filename
            or not isinstance(digest, str)
        ):
            raise RuntimeError(f"protocol bundle {name} identity is malformed")
        path: Path = root / filename
        _read_canonical(path, schema)
        if file_sha256(path) != digest:
            raise RuntimeError(f"protocol bundle {name} digest mismatch")
        paths[name] = path
        digests[name] = digest
    return ProtocolBinding(
        calibration_path=paths["calibration"],
        calibration_sha256=digests["calibration"],
        smoke_path=paths["smoke"],
        smoke_sha256=digests["smoke"],
        manifest_path=manifest_path,
        manifest_sha256=expected,
    )
