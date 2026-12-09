# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Plan, publish, and lazily read generic-width M4.9 tower feature caches."""

from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast, Literal, TypeAlias

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
M492_ROOT: Path = REPO_ROOT / "exprs" / "M4.9.2_training_roster"
M491_ROOT: Path = REPO_ROOT / "exprs" / "M4.9.1_model_designs"
if str(M492_ROOT) not in sys.path:
    sys.path.insert(0, str(M492_ROOT))
if str(M491_ROOT) not in sys.path:
    sys.path.insert(0, str(M491_ROOT))

from m491.artifact import (  # noqa: E402
    file_sha256,
    json_sha256,
    load_authenticated_json,
    publish_json,
)
from m492 import TrainingRoster  # noqa: E402

JsonScalar: TypeAlias = None | bool | int | float | str
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
FeatureKind: TypeAlias = Literal["vision", "text"]

CACHE_SCHEMA_VERSION: str = "m4.9.3-feature-cache-v1"
PLAN_SCHEMA_VERSION: str = "m4.9.3-feature-plan-v1"
PART_SCHEMA_VERSION: str = "m4.9.3-feature-part-v1"
COMPLETION_SCHEMA_VERSION: str = "m4.9.3-feature-completion-v1"
# Keep concatenation plus publication comfortably below the 128-GiB job limit.
MAX_PART_ESTIMATED_BYTES: int = 4 * 1024**3


@dataclass(frozen=True, slots=True)
class CacheIdentity:
    """Every semantic input to one raw frozen-tower cache.

    Attributes:
        kind (FeatureKind): Vision or text output.
        split (str): Train or validation split.
        roster_sha256 (str): M4.9.2 semantic roster identity.
        roster_file_sha256 (str): Exact selected split bytes.
        repository (str): Hugging Face repository.
        revision (str): Exact immutable repository commit.
        output_boundary (str): Tower layer/norm boundary.
        hidden_width (int): Raw tower hidden width, 768 or 1152.
        preprocessing_sha256 (str): Pixel or tokenization contract digest.
        position_contract (str): Tower-native position behavior.
        producer_contract (str): Numerical execution contract.
        inference_batch_size (int): Identity-bound producer microbatch.
        dtype (str): Stored tensor dtype.
    """

    kind: FeatureKind
    split: str
    roster_sha256: str
    roster_file_sha256: str
    repository: str
    revision: str
    output_boundary: str
    hidden_width: int
    preprocessing_sha256: str
    position_contract: str
    producer_contract: str
    inference_batch_size: int
    dtype: str = "bfloat16"
    schema_version: str = CACHE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Validate cache identity fields.

        Raises:
            ValueError: A required field is unsupported or empty.
        """
        if self.kind not in {"vision", "text"} or self.split not in {"train", "val"}:
            raise ValueError("cache kind/split is unsupported")
        if self.hidden_width not in {768, 1152} or self.dtype != "bfloat16":
            raise ValueError("cache width/dtype is unsupported")
        strings: tuple[str, ...] = (
            self.roster_sha256,
            self.roster_file_sha256,
            self.repository,
            self.revision,
            self.output_boundary,
            self.preprocessing_sha256,
            self.position_contract,
            self.producer_contract,
        )
        if any(not item for item in strings):
            raise ValueError("cache identity fields must be nonempty")
        digest_fields: tuple[str, ...] = (
            self.roster_sha256,
            self.roster_file_sha256,
            self.preprocessing_sha256,
        )
        if any(re.fullmatch(r"[0-9a-f]{64}", item) is None for item in digest_fields):
            raise ValueError("cache identity digests must be lowercase SHA-256")
        if re.fullmatch(r"[0-9a-f]{40}", self.revision) is None:
            raise ValueError("cache source revision must be a full immutable commit")
        expected_batch_size: int = 1 if self.kind == "vision" else 32
        if self.inference_batch_size != expected_batch_size:
            raise ValueError("cache inference batch size violates the fixed policy")
        if self.schema_version != CACHE_SCHEMA_VERSION:
            raise ValueError("cache identity schema version is unsupported")

    def payload(self) -> dict[str, JsonValue]:
        """Return canonical JSON-compatible identity fields.

        Returns:
            dict[str, JsonValue]: Identity mapping.
        """
        return cast(dict[str, JsonValue], asdict(self))

    @classmethod
    def from_payload(cls, value: Mapping[str, object]) -> CacheIdentity:
        """Parse one heterogeneous manifest identity explicitly.

        Args:
            value (Mapping[str, object]): JSON-decoded identity mapping.

        Returns:
            CacheIdentity: Validated typed identity.
        """
        return cls(
            kind=cast(FeatureKind, value["kind"]),
            split=cast(str, value["split"]),
            roster_sha256=cast(str, value["roster_sha256"]),
            roster_file_sha256=cast(str, value["roster_file_sha256"]),
            repository=cast(str, value["repository"]),
            revision=cast(str, value["revision"]),
            output_boundary=cast(str, value["output_boundary"]),
            hidden_width=cast(int, value["hidden_width"]),
            preprocessing_sha256=cast(str, value["preprocessing_sha256"]),
            position_contract=cast(str, value["position_contract"]),
            producer_contract=cast(str, value["producer_contract"]),
            inference_batch_size=cast(int, value["inference_batch_size"]),
            dtype=cast(str, value.get("dtype", "bfloat16")),
            schema_version=cast(str, value.get("schema_version", CACHE_SCHEMA_VERSION)),
        )

    def digest(self) -> str:
        """Hash the canonical identity.

        Returns:
            str: Lowercase SHA-256.
        """
        return json_sha256(self.payload())


@dataclass(frozen=True, slots=True)
class PlanRow:
    """One unique tower input assigned to a cache part.

    Attributes:
        part_id (int): Owning zero-based part.
        key (str): Vision-view or base-example cache key.
        sample_id (str): Representative roster row.
        estimated_tokens (int): Stable load-balancing estimate.
    """

    part_id: int
    key: str
    sample_id: str
    estimated_tokens: int


@dataclass(frozen=True, slots=True)
class CachePlan:
    """Authenticated immutable cache work plan.

    Attributes:
        root (Path): Cache root.
        manifest (dict[str, JsonValue]): Plan manifest.
        manifest_sha256 (str): Exact manifest-file digest.
        rows (tuple[PlanRow, ...]): Stable part-major work rows.
    """

    root: Path
    manifest: dict[str, JsonValue]
    manifest_sha256: str
    rows: tuple[PlanRow, ...]

    @property
    def identity(self) -> CacheIdentity:
        """Parse the bound cache identity.

        Returns:
            CacheIdentity: Validated identity.
        """
        return CacheIdentity.from_payload(
            cast(dict[str, object], self.manifest["identity"])
        )

    @property
    def worker_count(self) -> int:
        """Return the number of cache parts.

        Returns:
            int: Positive part count.
        """
        return cast(int, self.manifest["worker_count"])

    def rows_for_part(self, part_id: int) -> tuple[PlanRow, ...]:
        """Return rows assigned to one part.

        Args:
            part_id (int): Zero-based part ID.

        Returns:
            tuple[PlanRow, ...]: Stable key-ordered rows.
        """
        return tuple(row for row in self.rows if row.part_id == part_id)


@dataclass(frozen=True, slots=True)
class FeatureRecord:
    """One freshly encoded generic-width raw tower record.

    Attributes:
        key (str): Exact planned key.
        hidden (torch.Tensor): CPU BF16 states shaped ``(L,H)``.
        attention_mask (torch.Tensor): CPU bool mask shaped ``(L,)``.
        spatial_shape (tuple[int, int] | None): Vision grid or None for text.
    """

    key: str
    hidden: torch.Tensor
    attention_mask: torch.Tensor
    spatial_shape: tuple[int, int] | None

    def validate(self, identity: CacheIdentity) -> None:
        """Validate shape, width, dtype, mask, and feature kind.

        Args:
            identity (CacheIdentity): Owning cache identity.

        Raises:
            ValueError: The record violates the cache contract.
        """
        if (
            not self.key
            or self.hidden.device.type != "cpu"
            or self.hidden.dtype != torch.bfloat16
            or self.hidden.ndim != 2
            or int(self.hidden.shape[1]) != identity.hidden_width
            or self.attention_mask.device.type != "cpu"
            or self.attention_mask.dtype != torch.bool
            or tuple(self.attention_mask.shape) != (int(self.hidden.shape[0]),)
        ):
            raise ValueError("feature record tensor contract differs")
        if identity.kind == "vision":
            if self.spatial_shape is None or self.spatial_shape[0] * self.spatial_shape[
                1
            ] != int(self.attention_mask.sum().item()):
                raise ValueError("vision record spatial shape differs")
        elif self.spatial_shape is not None:
            raise ValueError("text record must not have a spatial shape")


@dataclass(frozen=True, slots=True)
class CachedFeatureRecord:
    """One lazily loaded record matching M4.1 collation's structural protocol.

    Attributes:
        key (str): Exact planned tower input key.
        hidden (torch.Tensor): CPU BF16 states shaped ``(L,H)``.
        attention_mask (torch.Tensor): CPU bool validity mask shaped ``(L,)``.
        spatial_shape (tuple[int, int] | None): Vision grid or None for text.
    """

    key: str
    hidden: torch.Tensor
    attention_mask: torch.Tensor
    spatial_shape: tuple[int, int] | None


def _plan_schema() -> pa.Schema:
    """Return the typed work-plan schema.

    Returns:
        pa.Schema: Stable plan schema.
    """
    return pa.schema(
        [
            pa.field("part_id", pa.int32(), nullable=False),
            pa.field("key", pa.string(), nullable=False),
            pa.field("sample_id", pa.string(), nullable=False),
            pa.field("estimated_tokens", pa.int32(), nullable=False),
        ]
    )


def build_plan(
    root: Path,
    *,
    roster: TrainingRoster,
    identity: CacheIdentity,
    worker_count: int,
) -> CachePlan:
    """Build or exactly reuse a deduplicated stable cache plan.

    Vision rows deduplicate by ``vision_view_id`` and text rows by
    ``base_example_id``. The two native views of one physical image are assigned
    together so one worker may reuse source-image decoding.

    Args:
        root (Path): Cache artifact root.
        roster (TrainingRoster): Authenticated source roster.
        identity (CacheIdentity): Complete tower/cache identity.
        worker_count (int): Positive number of nonempty parts.

    Returns:
        CachePlan: Authenticated immutable work plan.

    Raises:
        ValueError: Identity, roster, or worker count is invalid.
        RuntimeError: Existing plan differs.
    """
    if identity.roster_sha256 != roster.semantic_sha256:
        raise ValueError("cache identity binds a different roster")
    table: pa.Table = roster.table(identity.split)
    inventory: object = cast(dict[str, object], roster.manifest["files"])[
        f"{identity.split}.parquet"
    ]
    if not isinstance(inventory, dict) or identity.roster_file_sha256 != inventory.get(
        "sha256"
    ):
        raise ValueError("cache identity binds different roster split bytes")
    if worker_count <= 0:
        raise ValueError("cache worker count must be positive")
    key_name: str = "vision_view_id" if identity.kind == "vision" else "base_example_id"
    keys: list[str] = cast(list[str], table.column(key_name).to_pylist())
    sample_ids: list[str] = cast(list[str], table.column("sample_id").to_pylist())
    physical_ids: list[str] = cast(list[str], table.column("physical_id").to_pylist())
    grid_heights: list[int] = cast(list[int], table.column("grid_height").to_pylist())
    grid_widths: list[int] = cast(list[int], table.column("grid_width").to_pylist())
    first: dict[str, tuple[str, str, int]] = {}
    for key, sample_id, physical_id, grid_height, grid_width in zip(
        keys, sample_ids, physical_ids, grid_heights, grid_widths, strict=True
    ):
        estimate: int = grid_height * grid_width if identity.kind == "vision" else 64
        first.setdefault(key, (sample_id, physical_id, estimate))
    if worker_count > len(first):
        raise ValueError("cache worker count exceeds unique records")
    groups: dict[str, list[tuple[str, str, int]]] = {}
    for key, (sample_id, physical_id, estimate) in first.items():
        group_key: str = physical_id if identity.kind == "vision" else key
        groups.setdefault(group_key, []).append((key, sample_id, estimate))
    weighted: list[tuple[int, str, list[tuple[str, str, int]]]] = [
        (sum(item[2] for item in values), group, values)
        for group, values in groups.items()
    ]
    weighted.sort(key=lambda item: (-item[0], item[1]))
    loads: list[int] = [0] * worker_count
    assigned: list[list[PlanRow]] = [[] for _index in range(worker_count)]
    for cost, _group, values in weighted:
        part_id: int = min(range(worker_count), key=lambda index: (loads[index], index))
        loads[part_id] += cost
        assigned[part_id].extend(
            PlanRow(part_id, key, sample_id, estimate)
            for key, sample_id, estimate in values
        )
    if any(not values for values in assigned):
        raise RuntimeError("cache plan produced an empty part")
    estimated_bytes: list[int] = [
        sum(row.estimated_tokens * (2 * identity.hidden_width + 1) for row in values)
        for values in assigned
    ]
    if max(estimated_bytes) > MAX_PART_ESTIMATED_BYTES:
        raise ValueError(
            "cache part exceeds the fixed 4-GiB estimate; increase worker_count"
        )
    rows: tuple[PlanRow, ...] = tuple(
        row for values in assigned for row in sorted(values, key=lambda item: item.key)
    )
    root = root.resolve()
    parent: Path = root.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging: Path = Path(tempfile.mkdtemp(prefix=f".{root.name}.plan.", dir=parent))
    try:
        plan_path: Path = staging / "plan.parquet"
        pq.write_table(
            pa.Table.from_pylist([asdict(row) for row in rows], schema=_plan_schema()),
            plan_path,
            compression="zstd",
            write_statistics=True,
        )
        manifest: dict[str, JsonValue] = {
            "schema_version": PLAN_SCHEMA_VERSION,
            "identity": identity.payload(),
            "identity_sha256": identity.digest(),
            "worker_count": worker_count,
            "record_count": len(rows),
            "max_part_estimated_bytes": max(estimated_bytes),
            "part_estimated_byte_ceiling": MAX_PART_ESTIMATED_BYTES,
            "plan_file": "plan.parquet",
            "plan_file_sha256": file_sha256(plan_path),
        }
        publish_json(staging / "plan.json", manifest)
        if root.exists() or root.is_symlink():
            observed: CachePlan = load_plan(root, expected_identity=identity)
            if observed.manifest_sha256 != file_sha256(staging / "plan.json"):
                raise RuntimeError("existing feature-cache plan differs")
            return observed
        os.replace(staging, root)
        return load_plan(root, expected_identity=identity)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def load_plan(
    root: Path, *, expected_identity: CacheIdentity | None = None
) -> CachePlan:
    """Authenticate an immutable feature-cache plan.

    Args:
        root (Path): Cache root.
        expected_identity (CacheIdentity | None): Optional exact identity.

    Returns:
        CachePlan: Validated plan.

    Raises:
        RuntimeError: Manifest, plan bytes, rows, or identity differs.
    """
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError("feature-cache root is not a real directory")
    manifest_path: Path = root / "plan.json"
    try:
        manifest: dict[str, JsonValue] = cast(
            dict[str, JsonValue], load_authenticated_json(manifest_path)
        )
    except ValueError as error:
        raise RuntimeError("feature-cache plan identity differs") from error
    if manifest.get("schema_version") != PLAN_SCHEMA_VERSION:
        raise RuntimeError("unsupported feature-cache plan schema")
    identity_raw: JsonValue | None = manifest.get("identity")
    if not isinstance(identity_raw, dict):
        raise RuntimeError("feature-cache plan lacks identity")
    identity: CacheIdentity = CacheIdentity.from_payload(
        cast(dict[str, object], identity_raw)
    )
    if manifest.get("identity_sha256") != identity.digest() or (
        expected_identity is not None
        and identity.digest() != expected_identity.digest()
    ):
        raise RuntimeError("feature-cache plan identity differs")
    plan_path: Path = root / "plan.parquet"
    if file_sha256(plan_path) != manifest.get("plan_file_sha256"):
        raise RuntimeError("feature-cache plan table differs")
    table: pa.Table = pq.read_table(plan_path, schema=_plan_schema())
    rows: tuple[PlanRow, ...] = tuple(PlanRow(**row) for row in table.to_pylist())
    if len(rows) != manifest.get("record_count") or len(
        {row.key for row in rows}
    ) != len(rows):
        raise RuntimeError("feature-cache plan key inventory differs")
    worker_count: object = manifest.get("worker_count")
    if type(worker_count) is not int or {row.part_id for row in rows} != set(
        range(cast(int, worker_count))
    ):
        raise RuntimeError("feature-cache plan part coverage differs")
    return CachePlan(root.resolve(), manifest, file_sha256(manifest_path), rows)


def _index_schema() -> pa.Schema:
    """Return the per-record part-index schema.

    Returns:
        pa.Schema: Stable index schema.
    """
    return pa.schema(
        [
            pa.field("key", pa.string(), nullable=False),
            pa.field("row", pa.int32(), nullable=False),
            pa.field("offset", pa.int64(), nullable=False),
            pa.field("length", pa.int32(), nullable=False),
            pa.field("valid_length", pa.int32(), nullable=False),
            pa.field("grid_height", pa.int32(), nullable=True),
            pa.field("grid_width", pa.int32(), nullable=True),
        ]
    )


def publish_part(
    plan: CachePlan,
    *,
    part_id: int,
    records: Sequence[FeatureRecord],
) -> Path:
    """Atomically publish or validate one complete generic-width cache part.

    Args:
        plan (CachePlan): Bound work plan.
        part_id (int): Zero-based part ID.
        records (Sequence[FeatureRecord]): Records in exact planned order.

    Returns:
        Path: Published part directory.

    Raises:
        RuntimeError: Record order, tensors, or existing output differs.
    """
    expected: tuple[PlanRow, ...] = plan.rows_for_part(part_id)
    if tuple(item.key for item in records) != tuple(row.key for row in expected):
        raise RuntimeError("feature-cache part keys differ from plan")
    identity: CacheIdentity = plan.identity
    for record in records:
        record.validate(identity)
    parts_root: Path = plan.root / "parts"
    parts_root.mkdir(parents=True, exist_ok=True)
    destination: Path = parts_root / f"part_{part_id:05d}"
    if destination.exists() or destination.is_symlink():
        _validate_part(plan, part_id, verify_payload=True)
        return destination
    staging: Path = Path(
        tempfile.mkdtemp(prefix=f".part_{part_id:05d}.", dir=parts_root)
    )
    try:
        lengths: list[int] = [int(item.hidden.shape[0]) for item in records]
        offsets_values: list[int] = [0]
        for length in lengths:
            offsets_values.append(offsets_values[-1] + length)
        hidden: torch.Tensor = torch.cat([item.hidden for item in records], dim=0)
        mask: torch.Tensor = torch.cat([item.attention_mask for item in records], dim=0)
        offsets: torch.Tensor = torch.tensor(offsets_values, dtype=torch.int64)
        shapes: torch.Tensor = torch.tensor(
            [item.spatial_shape or (-1, -1) for item in records], dtype=torch.int64
        )
        tensor_path: Path = staging / "features.safetensors"
        save_file(
            {
                "hidden": hidden,
                "attention_mask": mask,
                "offsets": offsets,
                "spatial_shapes": shapes,
            },
            tensor_path,
        )
        index_rows: list[dict[str, object]] = []
        for row_index, item in enumerate(records):
            shape: tuple[int, int] | None = item.spatial_shape
            index_rows.append(
                {
                    "key": item.key,
                    "row": row_index,
                    "offset": offsets_values[row_index],
                    "length": lengths[row_index],
                    "valid_length": int(item.attention_mask.sum().item()),
                    "grid_height": shape[0] if shape is not None else None,
                    "grid_width": shape[1] if shape is not None else None,
                }
            )
        index_path: Path = staging / "index.parquet"
        pq.write_table(
            pa.Table.from_pylist(index_rows, schema=_index_schema()),
            index_path,
            compression="zstd",
            write_statistics=True,
        )
        manifest: dict[str, JsonValue] = {
            "schema_version": PART_SCHEMA_VERSION,
            "part_id": part_id,
            "plan_manifest_sha256": plan.manifest_sha256,
            "identity_sha256": identity.digest(),
            "record_count": len(records),
            "token_count": int(hidden.shape[0]),
            "hidden_width": int(hidden.shape[1]),
            "files": {
                "features.safetensors": file_sha256(tensor_path),
                "index.parquet": file_sha256(index_path),
            },
        }
        publish_json(staging / "manifest.json", manifest)
        os.replace(staging, destination)
        _validate_part(plan, part_id, verify_payload=True)
        return destination
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def completed_part(plan: CachePlan, part_id: int) -> Path | None:
    """Authenticate and return an already-published part before GPU work.

    Args:
        plan (CachePlan): Bound immutable plan.
        part_id (int): Zero-based part ID.

    Returns:
        Path | None: Authenticated part, or None when it has not been published.

    Raises:
        RuntimeError: An existing part is incomplete or differs from the plan.
    """
    destination: Path = plan.root / "parts" / f"part_{part_id:05d}"
    if not destination.exists() and not destination.is_symlink():
        return None
    path, _manifest_digest, _index = _validate_part(plan, part_id, verify_payload=True)
    return path


def _validate_part(
    plan: CachePlan, part_id: int, *, verify_payload: bool
) -> tuple[Path, str, pa.Table]:
    """Authenticate one part and its index.

    Args:
        plan (CachePlan): Bound plan.
        part_id (int): Part ID.
        verify_payload (bool): Whether to hash the large tensor file.

    Returns:
        tuple[Path, str, pa.Table]: Path, manifest digest, and index table.

    Raises:
        RuntimeError: Part identity or coverage differs.
    """
    path: Path = plan.root / "parts" / f"part_{part_id:05d}"
    if path.is_symlink() or not path.is_dir():
        raise RuntimeError(f"feature-cache part is absent: {part_id}")
    manifest_path: Path = path / "manifest.json"
    try:
        manifest: dict[str, JsonValue] = cast(
            dict[str, JsonValue], load_authenticated_json(manifest_path)
        )
    except ValueError as error:
        raise RuntimeError("feature-cache part manifest differs") from error
    if (
        manifest.get("schema_version") != PART_SCHEMA_VERSION
        or manifest.get("part_id") != part_id
        or manifest.get("plan_manifest_sha256") != plan.manifest_sha256
        or manifest.get("identity_sha256") != plan.identity.digest()
        or manifest.get("hidden_width") != plan.identity.hidden_width
    ):
        raise RuntimeError("feature-cache part manifest differs")
    files: JsonValue | None = manifest.get("files")
    if not isinstance(files, dict):
        raise RuntimeError("feature-cache part file inventory is malformed")
    index_path: Path = path / "index.parquet"
    if file_sha256(index_path) != files.get("index.parquet") or (
        verify_payload
        and file_sha256(path / "features.safetensors")
        != files.get("features.safetensors")
    ):
        raise RuntimeError("feature-cache part payload differs")
    index: pa.Table = pq.read_table(index_path, schema=_index_schema())
    expected_keys: tuple[str, ...] = tuple(
        row.key for row in plan.rows_for_part(part_id)
    )
    actual_keys: tuple[str, ...] = tuple(
        cast(list[str], index.column("key").to_pylist())
    )
    if actual_keys != expected_keys or index.num_rows != manifest.get("record_count"):
        raise RuntimeError("feature-cache part key coverage differs")
    return path.resolve(), file_sha256(manifest_path), index


def publish_completion(plan: CachePlan) -> tuple[Path, str, str]:
    """Authenticate every part and publish the semantic completion index.

    Args:
        plan (CachePlan): Bound plan.

    Returns:
        tuple[Path, str, str]: Path, file digest, and semantic digest.
    """
    parts: list[dict[str, JsonValue]] = []
    for part_id in range(plan.worker_count):
        _path, manifest_sha256, _index = _validate_part(
            plan, part_id, verify_payload=True
        )
        parts.append({"part_id": part_id, "manifest_sha256": manifest_sha256})
    core: dict[str, JsonValue] = {
        "schema_version": COMPLETION_SCHEMA_VERSION,
        "plan_manifest_sha256": plan.manifest_sha256,
        "identity_sha256": plan.identity.digest(),
        "record_count": len(plan.rows),
        "parts": cast(list[JsonValue], parts),
    }
    path: Path = plan.root / "completion.json"
    try:
        payload: dict[str, JsonValue] = cast(
            dict[str, JsonValue], publish_json(path, core)
        )
    except ValueError as error:
        raise RuntimeError("existing feature-cache completion differs") from error
    return path.resolve(), file_sha256(path), cast(str, payload["sha256"])


def load_completion(
    path: Path,
    *,
    expected_file_sha256: str,
    expected_completion_sha256: str,
    verify_payloads: bool = False,
) -> CachePlan:
    """Authenticate a completed cache and return its bound plan.

    Args:
        path (Path): Completion JSON.
        expected_file_sha256 (str): Exact trusted file digest.
        expected_completion_sha256 (str): Trusted semantic digest.
        verify_payloads (bool): Hash large tensor payloads when true.

    Returns:
        CachePlan: Bound authenticated plan.

    Raises:
        RuntimeError: Completion, plan, or part differs.
    """
    if file_sha256(path) != expected_file_sha256:
        raise RuntimeError("feature-cache completion file differs")
    try:
        payload: dict[str, JsonValue] = cast(
            dict[str, JsonValue],
            load_authenticated_json(path, expected_completion_sha256),
        )
    except ValueError as error:
        raise RuntimeError("feature-cache completion identity differs") from error
    if (
        payload.get("schema_version") != COMPLETION_SCHEMA_VERSION
        or payload.get("sha256") != expected_completion_sha256
    ):
        raise RuntimeError("feature-cache completion identity differs")
    plan: CachePlan = load_plan(path.parent)
    if (
        payload.get("plan_manifest_sha256") != plan.manifest_sha256
        or payload.get("identity_sha256") != plan.identity.digest()
        or payload.get("record_count") != len(plan.rows)
    ):
        raise RuntimeError("feature-cache completion plan differs")
    raw_parts: JsonValue | None = payload.get("parts")
    if not isinstance(raw_parts, list) or len(raw_parts) != plan.worker_count:
        raise RuntimeError("feature-cache completion parts differ")
    for part_id, raw_part in enumerate(raw_parts):
        if not isinstance(raw_part, dict) or raw_part.get("part_id") != part_id:
            raise RuntimeError("feature-cache completion part order differs")
        _root, digest, _index = _validate_part(
            plan, part_id, verify_payload=verify_payloads
        )
        if raw_part.get("manifest_sha256") != digest:
            raise RuntimeError("feature-cache completion part digest differs")
    return plan


class FeatureCacheReader:
    """Lazy generic-width reader with M4.1 BatchFactory-compatible methods.

    Attributes:
        plan (CachePlan): Authenticated work plan and part inventory.
        identity (CacheIdentity): Exact raw-tower feature contract.
        _entries (dict[str, tuple[Path, dict[str, object]]]): Key-to-part index.
    """

    def __init__(self, plan: CachePlan) -> None:
        """Index every authenticated part without loading hidden tensors.

        Args:
            plan (CachePlan): Plan returned by :func:`load_completion`.

        Returns:
            None.

        Raises:
            RuntimeError: Index keys are duplicated or incomplete.
        """
        self.plan: CachePlan = plan
        self.identity: CacheIdentity = plan.identity
        self._entries: dict[str, tuple[Path, dict[str, object]]] = {}
        for part_id in range(plan.worker_count):
            part_root, _digest, index = _validate_part(
                plan, part_id, verify_payload=False
            )
            for row in cast(list[dict[str, object]], index.to_pylist()):
                key: str = cast(str, row["key"])
                if key in self._entries:
                    raise RuntimeError("feature-cache index repeats a key")
                self._entries[key] = (part_root, row)
        if set(self._entries) != {row.key for row in plan.rows}:
            raise RuntimeError("feature-cache reader coverage differs")

    def valid_length(self, key: str) -> int:
        """Return one record's valid-token count without opening its shard.

        Args:
            key (str): Cache key.

        Returns:
            int: Number of true mask entries.
        """
        return cast(int, self._entries[key][1]["valid_length"])

    def get_many(self, keys: Sequence[str]) -> list[CachedFeatureRecord]:
        """Load requested records while opening each owning part once.

        Args:
            keys (Sequence[str]): Keys in desired output order.

        Returns:
            list[CachedFeatureRecord]: CPU records in input order.

        Raises:
            KeyError: A key is absent.
            RuntimeError: Tensor metadata or width differs.
        """
        requested: dict[Path, list[tuple[int, str, dict[str, object]]]] = {}
        for output_index, key in enumerate(keys):
            part_root, row = self._entries[key]
            requested.setdefault(part_root, []).append((output_index, key, row))
        outputs: list[CachedFeatureRecord | None] = [None] * len(keys)
        for part_root, values in requested.items():
            with safe_open(
                part_root / "features.safetensors", framework="pt", device="cpu"
            ) as file:
                hidden_all: torch.Tensor = file.get_tensor("hidden")  # (T_part,H)
                mask_all: torch.Tensor = file.get_tensor("attention_mask")  # (T_part,)
                for output_index, key, row in values:
                    offset: int = cast(int, row["offset"])
                    length: int = cast(int, row["length"])
                    hidden: torch.Tensor = hidden_all[  # (L,H), L = record length
                        offset : offset + length
                    ].contiguous()
                    mask: torch.Tensor = mask_all[
                        offset : offset + length
                    ].contiguous()  # (L,)
                    if (
                        hidden.dtype != torch.bfloat16
                        or hidden.ndim != 2
                        or int(hidden.shape[1]) != self.identity.hidden_width
                        or mask.dtype != torch.bool
                    ):
                        raise RuntimeError("cached feature tensor contract differs")
                    grid_height: int | None = cast(int | None, row["grid_height"])
                    grid_width: int | None = cast(int | None, row["grid_width"])
                    spatial: tuple[int, int] | None = (
                        (grid_height, cast(int, grid_width))
                        if grid_height is not None
                        else None
                    )
                    outputs[output_index] = CachedFeatureRecord(
                        key, hidden, mask, spatial
                    )
        if any(item is None for item in outputs):
            raise RuntimeError("feature-cache reader omitted a requested key")
        return [cast(CachedFeatureRecord, item) for item in outputs]

    def get(self, key: str) -> CachedFeatureRecord:
        """Load one record.

        Args:
            key (str): Cache key.

        Returns:
            CachedFeatureRecord: Loaded record.
        """
        return self.get_many((key,))[0]
