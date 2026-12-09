# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticate deduplicated frozen-prefix features for native mask DPO.

Vision records are shared by exact media and frame geometry; text records by
exact prompt. Only frozen cuts are stored, in FP32 before the live suffixes.
F denotes sampled frames, P patches, and C 64-token text chunks.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import cast, NamedTuple, Protocol, TYPE_CHECKING

import torch
from m721.contract import canonical_json, sha256_file as file_sha256
from safetensors.torch import load_file, save_file

if TYPE_CHECKING:
    from m721.inference.geometry import GeometryPlan
    from m721.plan.types import ContextRow

# Readiness and records are separate from historical source-media caches.
FEATURE_CACHE_SCHEMA: str = "m723-frozen-prefix-cache-v1"
FEATURE_CACHE_COMPLETION: str = "completion.json"
FEATURE_CACHE_ROOT_ENV: str = "M723_FEATURE_CACHE_ROOT"


class CachedFeatures(NamedTuple):
    """Frozen residuals and exact masks consumed by the trainable policy.

    Attributes:
        vision_prefix (torch.Tensor): FP32 residuals ``(F,P,768)`` after block 5.
        patch_mask (torch.Tensor): Boolean real patches ``(F,P)``.
        spatial_shapes (torch.Tensor): Integer native patch grids ``(F,2)``.
        text_prefix (torch.Tensor): FP32 text residuals ``(1,C*64,1152)`` after block 22.
        text_attention_mask (torch.Tensor): Boolean text validity ``(1,C*64)``.
        grid_thw (torch.Tensor): Integer Qwen raw patch grid ``(1,3)``.
    """

    vision_prefix: torch.Tensor
    patch_mask: torch.Tensor
    spatial_shapes: torch.Tensor
    text_prefix: torch.Tensor
    text_attention_mask: torch.Tensor
    grid_thw: torch.Tensor


def feature_contract() -> dict[str, object]:
    """Return the exact selected model, geometry and frozen cut identities.

    Returns:
        dict[str, object]: JSON-compatible authenticated producer contract.
    """
    from m721.contract import CONTRACT

    return cast(
        dict[str, object],
        json.loads(
            canonical_json(
                {
                    "protocol": asdict(CONTRACT),
                    "vision_prefix_depth": 6,
                    "text_prefix_depth": 23,
                    "residual_dtype": "float32",
                }
            )
        ),
    )


def semantic_sha256(value: object) -> str:
    """Hash compact canonical JSON.

    Args:
        value (object): JSON-compatible identity.

    Returns:
        str: SHA-256 of exact canonical JSON bytes.
    """
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


class PrefixInputs(NamedTuple):
    """Exact frozen input identity independent of question-record identifiers.

    Attributes:
        context_id (str): Coverage identity, excluded from deduplication keys.
        prompt (str): Exact scorer text.
        media (dict[str, object]): Authenticated locator and source metadata.
        geometry (dict[str, object]): Exact frame clock and spatial action grid.
    """

    context_id: str
    prompt: str
    media: dict[str, object]
    geometry: dict[str, object]


class PrefixEncoder(Protocol):
    """Split frozen encoder methods shared by capture and training producers."""

    def encode_vision_prefix(
        self, frames_uint8_thwc: torch.Tensor, grid_thw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return residuals ``(F,P,768)``, patch mask ``(F,P)``, shapes ``(F,2)``."""
        ...

    def encode_text_prefix(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return text residuals ``(1,C*64,1152)`` and mask ``(1,C*64)``."""
        ...


def prefix_inputs_from_decoded(
    row: ContextRow, geometry: GeometryPlan, prompt: str
) -> PrefixInputs:
    """Bridge authenticated M7.2.1 source rows into pair-independent cache keys.

    Args:
        row (ContextRow): Authenticated planned source row.
        geometry (GeometryPlan): Decoded frame clock and fitted spatial geometry.
        prompt (str): Exact current-question scorer prompt.

    Returns:
        PrefixInputs: Identity shared with downstream normalized input bundles.

    Raises:
        ValueError: The geometry lacks an exact decoded frame clock.
    """
    from m721.contract import CONTRACT

    if geometry.source_frame_count is None or not geometry.frame_indices:
        raise ValueError("prefix capture requires decoded source frame indices")
    media: dict[str, object] = dict(asdict(row.media))
    media.update(
        duration_seconds=row.duration_seconds,
        native_width=row.native_width,
        native_height=row.native_height,
        policy_version=CONTRACT.sha256(),
    )
    grid_t: int
    grid_h: int
    grid_w: int
    grid_t, grid_h, grid_w = geometry.fine_grid_shape
    return PrefixInputs(
        row.sample_id,
        prompt,
        media,
        {
            "policy_version": CONTRACT.sha256(),
            "source_frame_count": geometry.source_frame_count,
            "frame_indices": list(geometry.frame_indices),
            "frame_height": geometry.frame_height,
            "frame_width": geometry.frame_width,
            "grid_t": grid_t,
            "grid_h": grid_h,
            "grid_w": grid_w,
        },
    )


def record_identities(
    inputs: PrefixInputs,
) -> tuple[dict[str, object], dict[str, object]]:
    """Identify exact visual input and text independently of masks and pairs.

    Args:
        inputs (PrefixInputs): Authenticated source inputs.

    Returns:
        tuple[dict[str, object], dict[str, object]]: Vision and text identities.
    """
    contract_sha: str = semantic_sha256(feature_contract())
    return (
        cast(
            dict[str, object],
            json.loads(
                canonical_json(
                    {
                        "kind": "vision",
                        "contract_sha256": contract_sha,
                        "media": inputs.media,
                        "geometry": inputs.geometry,
                    }
                )
            ),
        ),
        {"kind": "text", "contract_sha256": contract_sha, "prompt": inputs.prompt},
    )


def record_paths(root: Path, identity: dict[str, object]) -> tuple[Path, Path]:
    """Resolve safe deterministic deduplicated record paths.

    Args:
        root (Path): External feature-cache root.
        identity (dict[str, object]): Frozen input identity.

    Returns:
        tuple[Path, Path]: Metadata and safetensors paths.
    """
    key: str = semantic_sha256(identity)
    directory: Path = root / "records" / key[:2]
    return directory / f"{key}.json", directory / f"{key}.safetensors"


def publish_json(path: Path, payload: dict[str, object]) -> None:
    """Atomically publish immutable compact JSON, accepting an exact re-run.

    Args:
        path (Path): Publication destination.
        payload (dict[str, object]): Exact canonical content.

    Returns:
        None.

    Raises:
        ValueError: A different or unsafe publication already exists.
    """
    text: str = canonical_json(payload) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file() or path.read_text() != text:
            raise ValueError(f"different feature-cache publication exists: {path}")
        return
    descriptor: int
    temporary_name: str
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary: Path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(0o444)
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.is_symlink() or path.read_text() != text:
                raise ValueError(f"different concurrent feature publication: {path}")
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path: Path) -> dict[str, object]:
    """Read strict canonical compact JSON from a regular file.

    Args:
        path (Path): Existing metadata file.

    Returns:
        dict[str, object]: Parsed authenticated structure.

    Raises:
        ValueError: Metadata is unsafe, malformed or noncanonical.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"feature metadata is not a regular file: {path}")
    text: str = path.read_text(encoding="utf-8")
    value: object = json.loads(text)
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("feature metadata must be an object")
    payload: dict[str, object] = cast(dict[str, object], value)
    if text != canonical_json(payload) + "\n":
        raise ValueError("feature metadata must be canonical compact JSON")
    return payload


def publish_record(
    root: Path, identity: dict[str, object], tensors: dict[str, torch.Tensor]
) -> str:
    """Write one immutable deduplicated residual record and authenticate its bytes.

    Args:
        root (Path): Cache root.
        identity (dict[str, object]): Exact frozen input identity.
        tensors (dict[str, torch.Tensor]): Detached CPU tensors with shape-specific names.

    Returns:
        str: Exact record-metadata SHA-256.

    Raises:
        ValueError: An existing record belongs to different inputs or bytes.
    """
    metadata_path: Path
    tensor_path: Path
    metadata_path, tensor_path = record_paths(root, identity)
    if metadata_path.exists() or metadata_path.is_symlink():
        load_record(root, identity)
        return file_sha256(metadata_path)
    tensor_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor: int
    temporary_name: str
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".features.", dir=tensor_path.parent
    )
    os.close(descriptor)
    temporary: Path = Path(temporary_name)
    cpu_tensors: dict[str, torch.Tensor] = {  # Each shape is named in CachedFeatures.
        name: tensor.detach().cpu().contiguous() for name, tensor in tensors.items()
    }
    try:
        save_file(cpu_tensors, str(temporary))
        temporary.chmod(0o444)
        try:
            os.link(temporary, tensor_path)
        except FileExistsError:
            if file_sha256(tensor_path) != file_sha256(temporary):
                raise ValueError("concurrent prefix tensor bytes differ")
        payload: dict[str, object] = {
            "schema_version": FEATURE_CACHE_SCHEMA,
            "identity": identity,
            "payload_sha256": file_sha256(tensor_path),
            "tensors": {
                name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                for name, tensor in cpu_tensors.items()
            },
        }
        publish_json(metadata_path, payload)
    finally:
        temporary.unlink(missing_ok=True)
    return file_sha256(metadata_path)


def load_record(
    root: Path, identity: dict[str, object], expected_sha256: str | None = None
) -> dict[str, torch.Tensor]:
    """Authenticate exact inputs, metadata and safetensor bytes before loading.

    Args:
        root (Path): Cache root.
        identity (dict[str, object]): Expected frozen input identity.
        expected_sha256 (str | None): Readiness-pinned metadata digest, when available.

    Returns:
        dict[str, torch.Tensor]: CPU tensor record; shapes follow CachedFeatures.

    Raises:
        ValueError: Any input, metadata, payload, dtype or shape differs.
    """
    metadata_path: Path
    tensor_path: Path
    metadata_path, tensor_path = record_paths(root, identity)
    metadata: dict[str, object] = read_json(metadata_path)
    if expected_sha256 is not None and file_sha256(metadata_path) != expected_sha256:
        raise ValueError("prefix record metadata differs from readiness")
    if (
        metadata.get("schema_version") != FEATURE_CACHE_SCHEMA
        or metadata.get("identity") != identity
    ):
        raise ValueError("prefix record input identity differs")
    if file_sha256(tensor_path) != metadata.get("payload_sha256"):
        raise ValueError("prefix tensor payload digest differs")
    tensors: dict[str, torch.Tensor] = load_file(
        str(tensor_path), device="cpu"
    )  # Shapes follow CachedFeatures.
    inventory: dict[str, object] = {
        name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
        for name, tensor in tensors.items()
    }
    if metadata.get("tensors") != inventory:
        raise ValueError("prefix tensor inventory differs")
    return tensors


def _identical_bytes(source: Path, target: Path) -> bool:
    """Decide whether two existing regular files hold exactly the same bytes.

    A hard link is the same inode, hence the same bytes by construction, so the
    cheap identity check short-circuits a full payload hash of multi-GiB FP32
    prefixes on every restart.

    Args:
        source (Path): Authenticated capture payload.
        target (Path): Existing adopted payload.

    Returns:
        bool: True when the files are one inode or hash identically.
    """
    return target.samefile(source) or file_sha256(source) == file_sha256(target)


def reuse_adopted_record(
    source_root: Path, root: Path, identity: dict[str, object]
) -> str | None:
    """Report an identity already adopted as hard links, without rehashing it.

    A requeued adopter re-walks rows a prior incarnation finished, and the
    expensive half of that work is ``load_record`` hashing the multi-GiB FP32
    source payload. When both of this identity's destination files are the same
    inode as their source, only ``adopt_record`` can have created them, so that
    earlier run already verified the source payload digest and the tensor
    geometry before linking, and the read-only content-addressed capture store
    cannot have changed the bytes since. The small metadata digest is still
    computed here because callers record it as the adoption receipt, and
    ``FeatureCache`` re-authenticates every record at consumption.

    A destination produced by the cross-device copy fallback is not the same
    inode, so it returns ``None`` and takes the full authenticated path.

    Args:
        source_root (Path): Original M7.2.1 capture store.
        root (Path): Downstream full-bundle feature store.
        identity (dict[str, object]): Exact frozen input identity.

    Returns:
        str | None: Adopted metadata SHA-256, or ``None`` when this identity
        still needs full authentication and adoption.
    """
    source: Path
    target: Path
    for source, target in zip(
        record_paths(source_root, identity), record_paths(root, identity), strict=True
    ):
        if source.is_symlink() or not source.is_file():
            return None
        if target.is_symlink() or not target.is_file():
            return None
        if not target.samefile(source):
            return None
    return file_sha256(record_paths(root, identity)[0])


def adopt_record(
    source_root: Path,
    root: Path,
    identity: dict[str, object],
    *,
    verify_source: bool = True,
) -> str:
    """Reuse an authenticated immutable capture record without encoding it.

    Hard links preserve bytes on the shared filesystem; a different mount uses
    an atomic copy of those same bytes. Existing destinations must match.

    Args:
        source_root (Path): Original M7.2.1 capture store.
        root (Path): Downstream full-bundle feature store.
        identity (dict[str, object]): Exact frozen input identity.
        verify_source (bool): Authenticate the source record here. Pass False
            only when the caller already ran the identical ``load_record`` on
            this identity in this process, which de-duplicates a full payload
            hash rather than dropping the check.

    Returns:
        str: Adopted metadata SHA-256.

    Raises:
        ValueError: Source records are unauthenticated or destinations differ.
        OSError: A publication cannot be safely linked or copied.
    """
    if verify_source:
        load_record(source_root, identity)
    source_paths: tuple[Path, Path] = record_paths(source_root, identity)
    target_paths: tuple[Path, Path] = record_paths(root, identity)
    for source, target in zip(
        reversed(source_paths), reversed(target_paths), strict=True
    ):
        if source.is_symlink() or not source.is_file():
            raise ValueError("captured prefix payload must be a regular file")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            if target.is_symlink() or not _identical_bytes(source, target):
                raise ValueError("adopted prefix record bytes differ")
            continue
        try:
            os.link(source, target)
        except FileExistsError:
            if target.is_symlink() or not _identical_bytes(source, target):
                raise ValueError("concurrent adopted prefix record bytes differ")
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            descriptor: int
            temporary_name: str
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=".adopt.", dir=target.parent
            )
            os.close(descriptor)
            temporary: Path = Path(temporary_name)
            try:
                shutil.copyfile(source, temporary)
                with temporary.open("rb") as handle:
                    os.fsync(handle.fileno())
                temporary.chmod(0o444)
                try:
                    os.link(temporary, target)
                except FileExistsError:
                    if target.is_symlink() or not _identical_bytes(source, target):
                        raise ValueError(
                            "concurrent adopted prefix record bytes differ"
                        )
            finally:
                temporary.unlink(missing_ok=True)
    return file_sha256(target_paths[0])


def validate_features(features: CachedFeatures, inputs: PrefixInputs) -> None:
    """Require real native patches and exact FP32 residual boundaries.

    Args:
        features (CachedFeatures): CPU or GPU frozen prefix tensors.
        inputs (PrefixInputs): Exact source geometry.

    Returns:
        None.

    Raises:
        ValueError: A dtype, shape, mask, value or grid violates the cache contract.
    """
    frame_indices: list[int] = cast(list[int], inputs.geometry["frame_indices"])
    frame_count: int = len(frame_indices)
    grid_t: int = cast(int, inputs.geometry["grid_t"])
    grid_h: int = cast(int, inputs.geometry["grid_h"])
    grid_w: int = cast(int, inputs.geometry["grid_w"])
    patch_count: int = grid_h * grid_w
    if (
        features.vision_prefix.dtype != torch.float32
        or tuple(features.vision_prefix.shape) != (frame_count, patch_count, 768)
        or features.patch_mask.dtype != torch.bool
        or tuple(features.patch_mask.shape) != (frame_count, patch_count)
        or not bool(features.patch_mask.all())
        or features.spatial_shapes.dtype != torch.int64
        or tuple(features.spatial_shapes.shape) != (frame_count, 2)
        or features.text_prefix.dtype != torch.float32
        or features.text_prefix.ndim != 3
        or features.text_prefix.shape[0] != 1
        or features.text_prefix.shape[2] != 1152
        or features.text_prefix.shape[1] <= 0
        or features.text_prefix.shape[1] % 64
        or features.text_attention_mask.dtype != torch.bool
        or tuple(features.text_attention_mask.shape)
        != tuple(features.text_prefix.shape[:2])
    ):
        raise ValueError("prefix feature dtype/shape or real-patch mask differs")
    expected_shapes: torch.Tensor = torch.tensor(  # (F,2)
        [[grid_h, grid_w]] * frame_count,
        dtype=torch.int64,
        device=features.spatial_shapes.device,
    )
    expected_grid: torch.Tensor = torch.tensor(  # (1,3)
        [
            [
                grid_t,
                grid_h * 2,
                grid_w * 2,
            ]
        ],
        dtype=torch.int64,
        device=features.grid_thw.device,
    )
    if (
        not torch.equal(features.spatial_shapes, expected_shapes)
        or features.grid_thw.dtype != torch.int64
        or not torch.equal(features.grid_thw, expected_grid)
        or not bool(features.text_attention_mask.reshape(-1, 64).any(dim=1).all())
        or not bool(torch.isfinite(features.vision_prefix).all())
        or not bool(torch.isfinite(features.text_prefix).all())
    ):
        raise ValueError("prefix feature grids, text chunks or finite residuals differ")


class PrefixCache:
    """Capture or reuse individually authenticated immutable prefix records.

    A single latest visual record stays in memory across the video's questions.
    Completion is a downstream full-bundle coverage proof, separate from capture.

    Attributes:
        root (Path): Shared external immutable-record store.
    """

    def __init__(self, root: Path) -> None:
        """Bind a capture root without requiring pair selection or readiness.

        Args:
            root (Path): External record-store path.

        Returns:
            None.

        Raises:
            ValueError: The root is an unsafe symlink or non-directory.
        """
        if root.is_symlink() or (root.exists() and not root.is_dir()):
            raise ValueError("prefix-cache root must be a regular directory")
        self.root: Path = root.expanduser().resolve(strict=False)
        self._vision_key: str | None = None
        self._vision: dict[str, torch.Tensor] | None = None

    def get_or_create(
        self,
        inputs: PrefixInputs,
        frames_uint8_thwc: torch.Tensor,
        grid_thw: torch.Tensor,
        encoder: PrefixEncoder,
    ) -> CachedFeatures:
        """Encode each missing prefix once, then return exact validated residuals.

        Args:
            inputs (PrefixInputs): Authenticated media, frame clock, and prompt.
            frames_uint8_thwc (torch.Tensor): Sampled full frames ``(F,H,W,3)``.
            grid_thw (torch.Tensor): Qwen raw patch grid ``(1,3)``.
            encoder (PrefixEncoder): Shared frozen prefix methods.

        Returns:
            CachedFeatures: Detached CPU residuals ready for the live suffixes.

        Raises:
            ValueError: Existing records or produced geometry differ.
        """
        vision_identity: dict[str, object]
        text_identity: dict[str, object]
        vision_identity, text_identity = record_identities(inputs)
        key: str = semantic_sha256(vision_identity)
        vision_path: Path = record_paths(self.root, vision_identity)[0]
        text_path: Path = record_paths(self.root, text_identity)[0]
        vision_missing: bool = not (vision_path.exists() or vision_path.is_symlink())
        text_missing: bool = not (text_path.exists() or text_path.is_symlink())
        vision: dict[str, torch.Tensor]  # Shapes are defined in CachedFeatures.
        text: dict[str, torch.Tensor]  # Shapes are defined in CachedFeatures.
        if key == self._vision_key and self._vision is not None:
            vision = self._vision
        elif not vision_missing:
            vision = load_record(self.root, vision_identity)
        else:
            residual: torch.Tensor  # (F,P,768)
            mask: torch.Tensor  # (F,P)
            shapes: torch.Tensor  # (F,2)
            residual, mask, shapes = encoder.encode_vision_prefix(
                frames_uint8_thwc, grid_thw
            )
            vision = {
                "vision_prefix": residual.detach().cpu(),
                "patch_mask": mask.detach().cpu(),
                "spatial_shapes": shapes.detach().cpu(),
                "grid_thw": grid_thw.detach().cpu(),
            }
        if not text_missing:
            text = load_record(self.root, text_identity)
        else:
            text_residual: torch.Tensor  # (1,C*64,1152)
            text_mask: torch.Tensor  # (1,C*64)
            text_residual, text_mask = encoder.encode_text_prefix(inputs.prompt)
            text = {
                "text_prefix": text_residual.detach().cpu(),
                "text_attention_mask": text_mask.detach().cpu(),
            }
        features: CachedFeatures = CachedFeatures(
            vision["vision_prefix"],
            vision["patch_mask"],
            vision["spatial_shapes"],
            text["text_prefix"],
            text["text_attention_mask"],
            vision["grid_thw"],
        )
        validate_features(features, inputs)
        # Existing records were authenticated on load. Publishing them again
        # would hash and reload the entire resident visual prefix per question.
        if vision_missing:
            publish_record(self.root, vision_identity, vision)
        if text_missing:
            publish_record(self.root, text_identity, text)
        self._vision_key = key
        self._vision = vision
        return features
