# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Deterministic global-batch planning and memory-smoke search policy."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import cast, Literal

from .cache import atomic_write_json
from .config import (
    BackboneRoute,
    bucket_boundaries,
    CACHE_SCHEMA_VERSION,
    descending_patch_caps,
    GLOBAL_EFFECTIVE_BATCH,
    JsonValue,
    native_data_identity_fields,
    NativeDataMode,
    POSITIONAL_EXECUTION_CONTRACT,
    validate_vision_position_mode,
    vision_position_identity_fields,
    VisionPositionMode,
)


@dataclass(frozen=True, slots=True)
class MicrobatchIdentity:
    """Immutable data/model/runtime identity for one memory calibration.

    Attributes:
        route (BackboneRoute): Patch32 or NaFlex route.
        stage (int): One-based trainable composition.
        m40_manifest_digest (str): Exact upstream corpus identity.
        repository (str): Pinned pretrained repository.
        revision (str): Pinned pretrained commit.
        vision_depth (int): Active pretrained vision depth.
        qformer_depth (int): Pruner query/patch block count.
        num_queries (int): Learned query capacity.
        use_psa (bool): Whether global patch self-attention is enabled.
        preprocessing_digest (str): Exact external image/text preprocessing.
        cache_schema_version (str): Eager feature-cache format identity.
        world_size (int): DDP rank count used during calibration.
        torch_version (str): PyTorch build version.
        cuda_version (str | None): PyTorch CUDA build version.
        cudnn_version (int | None): Effective loaded cuDNN runtime version.
        vision_position_mode (VisionPositionMode): Vision position policy.
        native_data_mode (NativeDataMode | None): Explicit
            corpus-v5 native view subset; absent for historical calibrations.
        device_name (str): Rank-local accelerator model without device index.
        device_total_memory_bytes (int | None): Rank-local HBM capacity.
        data_scope (str): Production or exact bounded-pilot namespace.
        execution_scope (str): Legacy, single-GPU pilot, or production DDP.
        effective_batch (int): Global samples represented by one optimizer step.
        head_initialization_digest (str | None): Canonical seed-42 head identity
            for opt-in pilot/certification contracts.
        input_checkpoint_digest (str | None): Exact initial policy/checkpoint
            identity for the stage.
        provisional_contract_digest (str | None): Single-GPU pilot contract
            consumed by a production DDP certification.
        transformers_version (str | None): Exact Transformers runtime for new
            positional execution contracts.
        execution_contract (str | None): Versioned certification/training code
            contract; omitted from legacy payloads.
    """

    route: BackboneRoute
    stage: int
    m40_manifest_digest: str
    repository: str
    revision: str
    vision_depth: int
    qformer_depth: int
    num_queries: int
    use_psa: bool
    preprocessing_digest: str
    cache_schema_version: str
    world_size: int
    torch_version: str
    cuda_version: str | None
    cudnn_version: int | None
    device_name: str
    device_total_memory_bytes: int | None
    data_scope: str = "production"
    vision_position_mode: VisionPositionMode = VisionPositionMode.PRETRAINED
    native_data_mode: NativeDataMode | None = None
    execution_scope: Literal[
        "legacy", "single_gpu_pilot", "production_ddp_certification"
    ] = "legacy"
    effective_batch: int = GLOBAL_EFFECTIVE_BATCH
    head_initialization_digest: str | None = None
    input_checkpoint_digest: str | None = None
    provisional_contract_digest: str | None = None
    transformers_version: str | None = None
    execution_contract: str | None = None

    def __post_init__(self) -> None:
        """Reject incomplete or non-production calibration identities.

        Raises:
            ValueError: Any identity field violates the fixed M4.1 contract.
        """
        if self.stage not in {1, 2, 3}:
            raise ValueError("stage must be 1, 2, or 3")
        validate_vision_position_mode(self.route, self.vision_position_mode)
        if self.native_data_mode is not None and (
            self.route is not BackboneRoute.NAFLEX
        ):
            raise ValueError("native NaFlex data mode requires the naflex route")
        if (
            self.route is BackboneRoute.NAFLEX
            and self.vision_position_mode is VisionPositionMode.NONE
            and self.native_data_mode is None
        ):
            raise ValueError(
                "positionless native NaFlex calibration requires an explicit data mode"
            )
        if not all(
            (
                self.m40_manifest_digest,
                self.repository,
                self.revision,
                self.preprocessing_digest,
                self.torch_version,
                self.device_name,
                self.data_scope,
            )
        ):
            raise ValueError("microbatch identity strings must be non-empty")
        if self.cache_schema_version != CACHE_SCHEMA_VERSION:
            raise ValueError("microbatch identity cache schema mismatch")
        if self.vision_depth not in {2, 4, 8, 12}:
            raise ValueError("unsupported vision depth")
        if self.qformer_depth not in {2, 4, 8, 12}:
            raise ValueError("unsupported Q-Former depth")
        if self.num_queries not in {16, 32, 64}:
            raise ValueError("unsupported query capacity")
        valid_scopes: frozenset[str] = frozenset(
            {"legacy", "single_gpu_pilot", "production_ddp_certification"}
        )
        if self.execution_scope not in valid_scopes:
            raise ValueError("unsupported microbatch execution scope")
        expected_world_size: int = (
            1 if self.execution_scope == "single_gpu_pilot" else 4
        )
        if self.world_size != expected_world_size:
            raise ValueError("microbatch world size does not match its execution scope")
        if self.effective_batch != GLOBAL_EFFECTIVE_BATCH:
            raise ValueError(
                f"M4.1 effective batch must remain {GLOBAL_EFFECTIVE_BATCH}"
            )
        if self.execution_scope == "legacy":
            if any(
                value is not None
                for value in (
                    self.head_initialization_digest,
                    self.input_checkpoint_digest,
                    self.provisional_contract_digest,
                    self.transformers_version,
                    self.execution_contract,
                )
            ):
                raise ValueError("legacy microbatch identities cannot add new digests")
        else:
            if not self.head_initialization_digest or not self.input_checkpoint_digest:
                raise ValueError(
                    "pilot/certification identities require head and input checkpoint digests"
                )
            if not self.transformers_version:
                raise ValueError(
                    "pilot/certification identities require Transformers version"
                )
            if self.execution_contract != POSITIONAL_EXECUTION_CONTRACT:
                raise ValueError("positional execution contract version mismatch")
            if self.execution_scope == "single_gpu_pilot":
                if self.provisional_contract_digest is not None:
                    raise ValueError(
                        "single-GPU pilot identity cannot reference itself as provisional"
                    )
            elif not self.provisional_contract_digest:
                raise ValueError(
                    "production certification requires the provisional contract digest"
                )
        if (
            self.device_total_memory_bytes is not None
            and self.device_total_memory_bytes <= 0
        ):
            raise ValueError("device capacity must be positive when present")
        if self.cudnn_version is not None and self.cudnn_version <= 0:
            raise ValueError("cuDNN runtime version must be positive when present")
        if self.device_total_memory_bytes is not None and self.cudnn_version is None:
            raise ValueError("CUDA calibration requires an effective cuDNN runtime")

    def payload(self) -> dict[str, JsonValue]:
        """Return a canonical JSON-safe identity payload.

        Returns:
            dict[str, JsonValue]: Deterministic identity fields.
        """
        payload: dict[str, object] = asdict(self)
        payload["route"] = self.route.value
        payload.pop("vision_position_mode")
        payload.update(vision_position_identity_fields(self.vision_position_mode))
        payload.pop("native_data_mode")
        payload.update(native_data_identity_fields(self.native_data_mode))
        execution_scope: object = payload.pop("execution_scope")
        if execution_scope == "legacy":
            payload.pop("effective_batch")
            payload.pop("head_initialization_digest")
            payload.pop("input_checkpoint_digest")
            payload.pop("provisional_contract_digest")
            payload.pop("transformers_version")
            payload.pop("execution_contract")
        else:
            payload["execution_scope"] = execution_scope
        return dict(payload)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class SmokeObservation:
    """One attempted local microbatch at one patch cap/bucket.

    Attributes:
        patch_cap (int): Global NaFlex cap under test.
        bucket_boundary (int): Upper sequence-length boundary.
        microbatch (int): Per-rank candidate.
        passed (bool): Three finite iterations and HBM threshold passed.
        peak_reserved_bytes (int | None): Measured CUDA reservation, if available.
        device_capacity_bytes (int | None): Total HBM, if available.
        detail (str): Concise failure or success note.
    """

    patch_cap: int
    bucket_boundary: int
    microbatch: int
    passed: bool
    peak_reserved_bytes: int | None
    device_capacity_bytes: int | None
    detail: str


@dataclass(frozen=True, slots=True)
class MicrobatchContract:
    """Measured batching outcome consumed immutably by training.

    Attributes:
        identity (MicrobatchIdentity): Data/model/runtime calibration identity.
        requested_patch_cap (int): Initially requested NaFlex maximum.
        selected_patch_cap (int): Highest feasible global cap.
        bucket_microbatches (dict[int, int]): Boundary to largest passing power of two.
        observations (tuple[SmokeObservation, ...]): Every measured attempt.
    """

    identity: MicrobatchIdentity
    requested_patch_cap: int
    selected_patch_cap: int
    bucket_microbatches: dict[int, int]
    observations: tuple[SmokeObservation, ...]

    def __post_init__(self) -> None:
        """Validate a complete immutable batching contract.

        Raises:
            ValueError: Stage, caps, boundaries, or microbatches are invalid.
        """
        if self.requested_patch_cap <= 0 or self.selected_patch_cap <= 0:
            raise ValueError("patch caps must be positive")
        if self.selected_patch_cap > self.requested_patch_cap:
            raise ValueError("selected cap cannot exceed requested cap")
        fixed_patch_count: int | None = self.route.fixed_patch_count
        expected: tuple[int, ...] = (
            (fixed_patch_count,)
            if fixed_patch_count is not None
            else bucket_boundaries(self.selected_patch_cap)
        )
        if tuple(sorted(self.bucket_microbatches)) != expected:
            raise ValueError("microbatch contract does not cover exact active buckets")
        values: tuple[int, ...] = tuple(self.bucket_microbatches.values())
        if any(value <= 0 or value > 64 or value & (value - 1) for value in values):
            raise ValueError("microbatches must be powers of two in [1,64]")

    @property
    def route(self) -> BackboneRoute:
        """Return the route bound by the calibration identity.

        Returns:
            BackboneRoute: Patch32 or NaFlex.
        """
        return self.identity.route

    @property
    def stage(self) -> int:
        """Return the stage bound by the calibration identity.

        Returns:
            int: One-based stage.
        """
        return self.identity.stage

    def canonical_payload(self) -> dict[str, JsonValue]:
        """Return stable identity and selected policy, excluding diagnostics.

        Per-attempt peak HBM and failure text are intentionally excluded: they
        can vary across a benign preemption/requeue without changing the
        selected execution contract.

        Returns:
            dict[str, JsonValue]: Canonical digest payload.
        """
        return {
            "identity": self.identity.payload(),
            "requested_patch_cap": self.requested_patch_cap,
            "selected_patch_cap": self.selected_patch_cap,
            "bucket_microbatches": {
                str(key): self.bucket_microbatches[key]
                for key in sorted(self.bucket_microbatches)
            },
        }

    def digest(self) -> str:
        """Return the canonical calibration-contract digest.

        Returns:
            str: Lower-case SHA-256 hexadecimal digest.
        """
        encoded: bytes = json.dumps(
            self.canonical_payload(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return sha256(encoded).hexdigest()

    def publication_payload(self) -> dict[str, object]:
        """Return the full contract payload including diagnostic observations.

        Unlike ``dataclasses.asdict``, this method routes the nested identity
        through :meth:`MicrobatchIdentity.payload`. That keeps legacy JSON
        byte-compatible while adding opt-in fields only to new execution scopes.

        Returns:
            dict[str, object]: JSON-ready contract without its self-digest.
        """
        return {
            "identity": self.identity.payload(),
            "requested_patch_cap": self.requested_patch_cap,
            "selected_patch_cap": self.selected_patch_cap,
            "bucket_microbatches": dict(self.bucket_microbatches),
            "observations": [asdict(observation) for observation in self.observations],
        }

    def for_patch_count(self, patch_count: int) -> int:
        """Return the microbatch for a concrete sample patch count.

        Args:
            patch_count (int): Positive valid-patch count.

        Returns:
            int: Per-rank microbatch size.

        Raises:
            ValueError: Count is non-positive or exceeds the selected contract.
        """
        boundary: int = self.bucket_boundary_for_patch_count(patch_count)
        return self.bucket_microbatches[boundary]

    def bucket_boundary_for_patch_count(self, patch_count: int) -> int:
        """Return the calibrated bucket containing one patch count.

        Args:
            patch_count (int): Positive valid-patch count.

        Returns:
            int: Smallest calibrated boundary containing ``patch_count``.

        Raises:
            ValueError: Count is non-positive or exceeds the selected contract.
        """
        if patch_count <= 0:
            raise ValueError("patch_count must be positive")
        for boundary in sorted(self.bucket_microbatches):
            if patch_count <= boundary:
                return boundary
        raise ValueError(
            f"patch_count={patch_count} exceeds selected cap={self.selected_patch_cap}"
        )

    def write(self, path: Path) -> None:
        """Atomically persist the measured contract as compact JSON.

        Args:
            path (Path): Destination JSON.

        Returns:
            None.
        """
        payload: dict[str, object] = self.publication_payload()
        payload["contract_digest"] = self.digest()
        # JSON object keys are strings; the loader restores integers.
        atomic_write_json(path, payload)


SmokeTrial = Callable[[int, int, int], SmokeObservation]


def measure_microbatch_contract(
    *,
    identity: MicrobatchIdentity,
    requested_patch_cap: int,
    trial: SmokeTrial,
) -> MicrobatchContract:
    """Apply the approved cap/bucket/microbatch fallback search.

    Args:
        identity (MicrobatchIdentity): Bound data/model/runtime identity.
        requested_patch_cap (int): Requested NaFlex cap (ignored by Patch32).
        trial (SmokeTrial): Executes three real iterations and returns one
            observation for ``(cap, boundary, microbatch)``.

    Returns:
        MicrobatchContract: Highest passing cap and largest passing power of two
        for every active bucket.

    Raises:
        RuntimeError: Even a one-patch, microbatch-one trial cannot pass.
    """
    caps: tuple[int, ...] = (
        (requested_patch_cap,)
        if not identity.route.uses_native_naflex_buckets
        else descending_patch_caps(requested_patch_cap)
    )
    observations: list[SmokeObservation] = []
    for cap in caps:
        fixed_patch_count: int | None = identity.route.fixed_patch_count
        boundaries: tuple[int, ...] = (
            (fixed_patch_count,)
            if fixed_patch_count is not None
            else bucket_boundaries(cap)
        )
        selected: dict[int, int] = {}
        cap_failed: bool = False
        for boundary in boundaries:
            passing: int | None = None
            candidate: int = 64
            while candidate >= 1:
                observation: SmokeObservation = trial(cap, boundary, candidate)
                observations.append(observation)
                if observation.passed:
                    passing = candidate
                    break
                candidate //= 2
            if passing is None:
                cap_failed = True
                break
            selected[boundary] = passing
        if not cap_failed:
            return MicrobatchContract(
                identity=identity,
                requested_patch_cap=requested_patch_cap,
                selected_patch_cap=cap,
                bucket_microbatches=selected,
                observations=tuple(observations),
            )
    raise RuntimeError("no NaFlex cap/microbatch combination passed the memory smoke")


def load_microbatch_contract(path: Path) -> MicrobatchContract:
    """Load a measured batching contract.

    Args:
        path (Path): Contract JSON.

    Returns:
        MicrobatchContract: Validated configuration.

    Raises:
        RuntimeError: The file is absent or malformed.
    """
    import json

    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError("contract root is not an object")
        observations_raw: object = raw["observations"]
        if not isinstance(observations_raw, list):
            raise TypeError("observations is not a list")
        observations: tuple[SmokeObservation, ...] = tuple(
            SmokeObservation(**item)
            for item in observations_raw
            if isinstance(item, dict)
        )
        mapping_raw: object = raw["bucket_microbatches"]
        if not isinstance(mapping_raw, dict):
            raise TypeError("bucket_microbatches is not an object")
        mapping: dict[int, int] = {
            int(key): int(value) for key, value in mapping_raw.items()
        }
        identity_raw: object = raw["identity"]
        if not isinstance(identity_raw, dict):
            raise TypeError("identity is not an object")
        identity: MicrobatchIdentity = MicrobatchIdentity(
            route=BackboneRoute(str(identity_raw["route"])),
            stage=int(identity_raw["stage"]),
            m40_manifest_digest=str(identity_raw["m40_manifest_digest"]),
            repository=str(identity_raw["repository"]),
            revision=str(identity_raw["revision"]),
            vision_depth=int(identity_raw["vision_depth"]),
            qformer_depth=int(identity_raw["qformer_depth"]),
            num_queries=int(identity_raw["num_queries"]),
            use_psa=bool(identity_raw["use_psa"]),
            preprocessing_digest=str(identity_raw["preprocessing_digest"]),
            cache_schema_version=str(identity_raw["cache_schema_version"]),
            world_size=int(identity_raw["world_size"]),
            torch_version=str(identity_raw["torch_version"]),
            cuda_version=(
                str(identity_raw["cuda_version"])
                if identity_raw.get("cuda_version") is not None
                else None
            ),
            cudnn_version=(
                int(identity_raw["cudnn_version"])
                if identity_raw.get("cudnn_version") is not None
                else None
            ),
            device_name=str(identity_raw["device_name"]),
            device_total_memory_bytes=(
                int(identity_raw["device_total_memory_bytes"])
                if identity_raw.get("device_total_memory_bytes") is not None
                else None
            ),
            # This is deliberately required.  Treating an older contract that
            # omitted the field as production would change its canonical digest
            # while pretending it remained the same calibration identity.
            data_scope=str(identity_raw["data_scope"]),
            vision_position_mode=VisionPositionMode(
                str(identity_raw.get("vision_position_mode", "pretrained"))
            ),
            native_data_mode=(
                NativeDataMode(str(identity_raw["native_data_mode"]))
                if identity_raw.get("native_data_mode") is not None
                else None
            ),
            execution_scope=cast(
                Literal["legacy", "single_gpu_pilot", "production_ddp_certification"],
                str(identity_raw.get("execution_scope", "legacy")),
            ),
            effective_batch=int(
                identity_raw.get("effective_batch", GLOBAL_EFFECTIVE_BATCH)
            ),
            head_initialization_digest=(
                str(identity_raw["head_initialization_digest"])
                if identity_raw.get("head_initialization_digest") is not None
                else None
            ),
            input_checkpoint_digest=(
                str(identity_raw["input_checkpoint_digest"])
                if identity_raw.get("input_checkpoint_digest") is not None
                else None
            ),
            provisional_contract_digest=(
                str(identity_raw["provisional_contract_digest"])
                if identity_raw.get("provisional_contract_digest") is not None
                else None
            ),
            transformers_version=(
                str(identity_raw["transformers_version"])
                if identity_raw.get("transformers_version") is not None
                else None
            ),
            execution_contract=(
                str(identity_raw["execution_contract"])
                if identity_raw.get("execution_contract") is not None
                else None
            ),
        )
        contract: MicrobatchContract = MicrobatchContract(
            identity=identity,
            requested_patch_cap=int(raw["requested_patch_cap"]),
            selected_patch_cap=int(raw["selected_patch_cap"]),
            bucket_microbatches=mapping,
            observations=observations,
        )
        if raw.get("contract_digest") != contract.digest():
            raise ValueError("microbatch contract digest mismatch")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"invalid microbatch contract: {path}") from error
    return contract


def epoch_update_windows(
    patch_counts: Sequence[int],
    *,
    route: BackboneRoute,
    selected_patch_cap: int,
    effective_batch: int,
    seed: int,
    epoch: int,
) -> tuple[tuple[int, ...], ...]:
    """Build deterministic fixed-size global optimizer-update windows.

    Complete windows remain bucket-local. Each bucket's remainder is retained,
    the remainder groups are deterministically reordered, and those groups are
    packed together. This produces one final partial window for the whole epoch
    instead of giving every bucket tail a disproportionate optimizer update.
    Physical batches split mixed tail windows back into homogeneous buckets.

    Args:
        patch_counts (Sequence[int]): Valid patch count per effective sample.
        route (BackboneRoute): Fixed or variable geometry.
        selected_patch_cap (int): Global NaFlex cap.
        effective_batch (int): Global view samples per update.
        seed (int): Sole experiment seed.
        epoch (int): One-based logical epoch.

    Returns:
        tuple[tuple[int, ...], ...]: Every sample index exactly once.

    Raises:
        ValueError: Counts, cap, batch, or epoch are invalid.
    """
    if effective_batch <= 0 or epoch <= 0:
        raise ValueError("effective_batch and epoch must be positive")
    fixed_patch_count: int | None = route.fixed_patch_count
    boundaries: tuple[int, ...] = (
        (fixed_patch_count,)
        if fixed_patch_count is not None
        else bucket_boundaries(selected_patch_cap)
    )
    buckets: dict[int, list[int]] = {boundary: [] for boundary in boundaries}
    for index, count in enumerate(patch_counts):
        if count <= 0:
            raise ValueError("patch counts must be positive")
        assigned: bool = False
        for boundary in boundaries:
            if count <= boundary:
                buckets[boundary].append(index)
                assigned = True
                break
        if not assigned:
            raise ValueError(f"patch count {count} exceeds selected cap")
    complete_windows: list[tuple[int, ...]] = []
    bucket_tails: list[tuple[int, ...]] = []
    for boundary in boundaries:
        indices: list[int] = buckets[boundary]
        generator: random.Random = random.Random(
            f"{seed}:epoch:{epoch}:bucket:{boundary}"
        )
        generator.shuffle(indices)
        complete_count: int = (len(indices) // effective_batch) * effective_batch
        for start in range(0, complete_count, effective_batch):
            complete_windows.append(tuple(indices[start : start + effective_batch]))
        tail: tuple[int, ...] = tuple(indices[complete_count:])
        if tail:
            bucket_tails.append(tail)

    # Avoid pinning the final partial update to the largest bucket every epoch.
    # Groups remain internally stable so physical execution can recover the
    # calibrated bucket boundaries without padding small samples to 3,600.
    tail_generator: random.Random = random.Random(f"{seed}:epoch:{epoch}:tails")
    tail_generator.shuffle(bucket_tails)
    packed_tail: tuple[int, ...] = tuple(
        index for tail in bucket_tails for index in tail
    )
    final_partial: tuple[int, ...] = ()
    for start in range(0, len(packed_tail), effective_batch):
        window: tuple[int, ...] = packed_tail[start : start + effective_batch]
        if len(window) == effective_batch:
            complete_windows.append(window)
        else:
            final_partial = window

    # Shuffle only complete optimizer updates. The sole partial update, when
    # present, remains last so resume/scheduler semantics match the contract.
    window_generator: random.Random = random.Random(f"{seed}:epoch:{epoch}:windows")
    window_generator.shuffle(complete_windows)
    if final_partial:
        complete_windows.append(final_partial)
    return tuple(complete_windows)


def rank_microbatches(
    window: Sequence[int],
    *,
    rank: int,
    world_size: int,
    microbatch: int,
) -> tuple[tuple[int, ...], ...]:
    """Partition one global update into equal collective-count rank chunks.

    Missing final chunks are empty execution-padding markers; callers execute a
    duplicate sample with zero loss weight for those markers.

    Args:
        window (Sequence[int]): Global effective-batch sample indices.
        rank (int): Calling rank.
        world_size (int): Number of DDP ranks.
        microbatch (int): Local physical microbatch limit.

    Returns:
        tuple[tuple[int, ...], ...]: Equal-length chunk sequence on every rank.

    Raises:
        ValueError: Rank topology, microbatch, or window is invalid.
    """
    if not window:
        raise ValueError("global update window cannot be empty")
    if world_size <= 0 or rank < 0 or rank >= world_size or microbatch <= 0:
        raise ValueError("invalid rank/world_size/microbatch")
    local: tuple[int, ...] = tuple(window[rank::world_size])
    max_local: int = math.ceil(len(window) / world_size)
    chunk_count: int = max(1, math.ceil(max_local / microbatch))
    result: list[tuple[int, ...]] = []
    for chunk in range(chunk_count):
        start: int = chunk * microbatch
        result.append(local[start : start + microbatch])
    return tuple(result)
