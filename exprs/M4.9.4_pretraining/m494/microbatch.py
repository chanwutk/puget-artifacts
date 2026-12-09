# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Single-GPU memory sizing for a planned multi-rank M4.9 training run."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast, Literal

import torch
from m41.batching import bucket_boundaries, SmokeObservation
from m41.config import BackboneRoute
from m491.artifact import load_authenticated_json, publish_json

SCHEMA_VERSION: str = "m4.9.4-microbatch-contract-v2"
# Exact marker emitted only after bounded single-GPU memory measurement.
MEMORY_CALIBRATION_DETAIL: str = "passed single-GPU DDP memory sizing"


@dataclass(frozen=True, slots=True)
class CalibrationIdentity:
    """Bind calibration to model, inputs, topology, and runtime.

    Attributes:
        training_inputs_sha256 (str): Digest of architecture/data/cache inputs.
        design_name (str): M4.9.1 model cell.
        stage (int): One-based stage.
        world_size (int): Planned production DDP worker count.
        measured_world_size (int): Worker count used for memory measurement.
        torch_version (str): PyTorch build.
        cuda_version (str): PyTorch CUDA build.
        device_name (str): Accelerator model.
        device_total_memory_bytes (int): Rank-local HBM capacity.
        effective_batch (int): Global real samples per optimizer update.
        certification_scope (Literal["single_gpu_ddp_memory"]): Honest scope.
        route (BackboneRoute): Fixed native NaFlex route.
    """

    training_inputs_sha256: str
    design_name: str
    stage: int
    world_size: int
    measured_world_size: int
    torch_version: str
    cuda_version: str
    device_name: str
    device_total_memory_bytes: int
    effective_batch: int
    certification_scope: Literal["single_gpu_ddp_memory"] = "single_gpu_ddp_memory"
    route: BackboneRoute = BackboneRoute.NAFLEX

    def __post_init__(self) -> None:
        """Validate the generic M4.9 calibration identity.

        Raises:
            ValueError: A required identity field or topology is invalid.
        """
        if self.route is not BackboneRoute.NAFLEX or self.stage not in {1, 2, 3}:
            raise ValueError("M4.9 calibration requires NaFlex stage 1-3")
        if self.measured_world_size != 1:
            raise ValueError("memory calibration must be measured on single-GPU")
        if (
            self.world_size <= 0
            or self.device_total_memory_bytes <= 0
            or self.effective_batch <= 0
            or self.effective_batch % self.world_size != 0
        ):
            raise ValueError("calibration batch and HBM must be positive")
        if self.certification_scope != "single_gpu_ddp_memory":
            raise ValueError("calibration scope must be single-GPU DDP memory")
        strings: tuple[str, ...] = (
            self.training_inputs_sha256,
            self.design_name,
            self.torch_version,
            self.cuda_version,
            self.device_name,
        )
        if any(not value for value in strings):
            raise ValueError("calibration identity strings must be nonempty")

    def payload(self) -> dict[str, object]:
        """Return the JSON-compatible identity.

        Returns:
            dict[str, object]: Explicit identity fields.
        """
        payload: dict[str, object] = cast(dict[str, object], asdict(self))
        payload["route"] = self.route.value
        return payload


@dataclass(frozen=True, slots=True)
class MicrobatchContract:
    """Measured per-bucket physical batches for planned multi-rank training.

    Attributes:
        identity (CalibrationIdentity): Exact calibration provenance.
        requested_patch_cap (int): Initial native NaFlex cap.
        selected_patch_cap (int): Highest passing cap.
        bucket_microbatches (dict[int, int]): Passing local batch by boundary.
        observations (tuple[SmokeObservation, ...]): Every measured trial.
    """

    identity: CalibrationIdentity
    requested_patch_cap: int
    selected_patch_cap: int
    bucket_microbatches: dict[int, int]
    observations: tuple[SmokeObservation, ...]

    def __post_init__(self) -> None:
        """Validate cap and measured bucket coverage.

        Raises:
            ValueError: Caps or local physical batches are invalid.
        """
        if not 0 < self.selected_patch_cap <= self.requested_patch_cap:
            raise ValueError("selected patch cap must be positive and requested")
        if not self.bucket_microbatches:
            raise ValueError("microbatch contract must contain buckets")
        if tuple(sorted(self.bucket_microbatches)) != bucket_boundaries(
            self.selected_patch_cap
        ):
            raise ValueError("microbatch contract does not cover exact NaFlex buckets")
        if any(
            boundary <= 0 or value <= 0 or value > 64 or value & (value - 1)
            for boundary, value in self.bucket_microbatches.items()
        ):
            raise ValueError("buckets must map positive boundaries to powers of two")
        maximum_useful: int = self.identity.effective_batch // self.identity.world_size
        if any(
            value > maximum_useful or maximum_useful % value != 0
            for value in self.bucket_microbatches.values()
        ):
            raise ValueError(
                "local microbatch must divide the per-rank effective batch"
            )
        certified: set[tuple[int, int]] = {
            (observation.bucket_boundary, observation.microbatch)
            for observation in self.observations
            if observation.patch_cap == self.selected_patch_cap
            and observation.passed
            and observation.peak_reserved_bytes is not None
            and observation.peak_reserved_bytes > 0
            and observation.device_capacity_bytes is not None
            and observation.device_capacity_bytes
            == self.identity.device_total_memory_bytes
            and observation.peak_reserved_bytes
            <= int(0.8 * self.identity.device_total_memory_bytes)
            and observation.detail == MEMORY_CALIBRATION_DETAIL
        }
        expected_certifications: set[tuple[int, int]] = set(
            self.bucket_microbatches.items()
        )
        if not expected_certifications.issubset(certified):
            raise ValueError(
                "every selected bucket requires passed single-GPU memory calibration"
            )

    @property
    def stage(self) -> int:
        """Return the calibrated stage.

        Returns:
            int: One-based stage.
        """
        return self.identity.stage

    @property
    def route(self) -> BackboneRoute:
        """Return the calibrated route.

        Returns:
            BackboneRoute: Native NaFlex.
        """
        return self.identity.route

    def bucket_boundary_for_patch_count(self, patch_count: int) -> int:
        """Resolve one patch count to its measured bucket.

        Args:
            patch_count (int): Positive valid-patch count.

        Returns:
            int: Smallest containing boundary.

        Raises:
            ValueError: Count is invalid or above the selected cap.
        """
        if patch_count <= 0:
            raise ValueError("patch_count must be positive")
        for boundary in sorted(self.bucket_microbatches):
            if patch_count <= boundary:
                return boundary
        raise ValueError("patch count exceeds calibrated cap")

    def for_patch_count(self, patch_count: int) -> int:
        """Return the local physical batch for one patch count.

        Args:
            patch_count (int): Positive valid-patch count.

        Returns:
            int: Measured local physical batch.
        """
        return self.bucket_microbatches[
            self.bucket_boundary_for_patch_count(patch_count)
        ]

    def accumulation_steps_for_patch_count(self, patch_count: int) -> int:
        """Return local chunks needed for one planned optimizer window.

        Args:
            patch_count (int): Positive valid-patch count.

        Returns:
            int: Exact per-rank accumulation count.
        """
        per_rank_batch: int = self.identity.effective_batch // self.identity.world_size
        return per_rank_batch // self.for_patch_count(patch_count)

    def payload(self) -> dict[str, object]:
        """Return the self-authenticated publication payload.

        Returns:
            dict[str, object]: JSON-compatible contract without self digest.
        """
        return {
            "schema_version": SCHEMA_VERSION,
            "identity": self.identity.payload(),
            "requested_patch_cap": self.requested_patch_cap,
            "selected_patch_cap": self.selected_patch_cap,
            "bucket_microbatches": {
                str(key): value for key, value in self.bucket_microbatches.items()
            },
            "observations": [asdict(value) for value in self.observations],
        }

    def write(self, path: Path) -> None:
        """Publish this immutable contract.

        Args:
            path (Path): New contract path.

        Returns:
            None.
        """
        publish_json(path, self.payload())


def load_microbatch_contract(path: Path) -> MicrobatchContract:
    """Load and authenticate a single-GPU memory contract.

    Args:
        path (Path): Published contract JSON.

    Returns:
        MicrobatchContract: Parsed measured contract.
    """
    raw: dict[str, Any] = load_authenticated_json(path)
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported M4.9.4 microbatch contract")
    identity_raw: object = raw.get("identity")
    buckets_raw: object = raw.get("bucket_microbatches")
    observations_raw: object = raw.get("observations")
    if not isinstance(identity_raw, dict) or not isinstance(buckets_raw, dict):
        raise ValueError("microbatch identity or buckets are malformed")
    if not isinstance(observations_raw, list):
        raise ValueError("microbatch observations are malformed")
    identity: CalibrationIdentity = CalibrationIdentity(
        training_inputs_sha256=str(identity_raw["training_inputs_sha256"]),
        design_name=str(identity_raw["design_name"]),
        stage=int(identity_raw["stage"]),
        world_size=int(identity_raw["world_size"]),
        measured_world_size=int(identity_raw["measured_world_size"]),
        torch_version=str(identity_raw["torch_version"]),
        cuda_version=str(identity_raw["cuda_version"]),
        device_name=str(identity_raw["device_name"]),
        device_total_memory_bytes=int(identity_raw["device_total_memory_bytes"]),
        effective_batch=int(identity_raw["effective_batch"]),
        certification_scope=cast(
            Literal["single_gpu_ddp_memory"],
            identity_raw["certification_scope"],
        ),
        route=BackboneRoute(str(identity_raw["route"])),
    )
    observations: tuple[SmokeObservation, ...] = tuple(
        SmokeObservation(**item) for item in observations_raw if isinstance(item, dict)
    )
    if len(observations) != len(observations_raw):
        raise ValueError("microbatch observation fields are malformed")
    return MicrobatchContract(
        identity=identity,
        requested_patch_cap=int(raw["requested_patch_cap"]),
        selected_patch_cap=int(raw["selected_patch_cap"]),
        bucket_microbatches={
            int(key): int(value) for key, value in buckets_raw.items()
        },
        observations=observations,
    )


def require_microbatch_execution_contract(
    contract: MicrobatchContract,
    *,
    training_inputs_sha256: str,
    design_name: str,
    stage: int,
    world_size: int,
    effective_batch: int,
    device: torch.device,
) -> None:
    """Require calibration provenance and the live accelerator runtime.

    Args:
        contract (MicrobatchContract): Authenticated measured contract.
        training_inputs_sha256 (str): Expected architecture/data/cache digest.
        design_name (str): Expected M4.9 model cell.
        stage (int): Expected one-based stage.
        world_size (int): Live DDP worker count.
        effective_batch (int): Fixed global optimizer batch.
        device (torch.device): Rank-local CUDA device.

    Returns:
        None.

    Raises:
        RuntimeError: Calibration and live execution contracts differ.
    """
    identity: CalibrationIdentity = contract.identity
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("M4.9 training contracts require CUDA")
    properties: Any = torch.cuda.get_device_properties(device)
    expected: tuple[object, ...] = (
        training_inputs_sha256,
        design_name,
        stage,
        world_size,
        effective_batch,
        torch.__version__,
        torch.version.cuda or "unknown",
        properties.name,
        properties.total_memory,
    )
    observed: tuple[object, ...] = (
        identity.training_inputs_sha256,
        identity.design_name,
        identity.stage,
        identity.world_size,
        identity.effective_batch,
        identity.torch_version,
        identity.cuda_version,
        identity.device_name,
        identity.device_total_memory_bytes,
    )
    if observed != expected:
        raise RuntimeError("microbatch calibration and live execution differ")


__all__: list[str] = [
    "CalibrationIdentity",
    "MEMORY_CALIBRATION_DETAIL",
    "MicrobatchContract",
    "load_microbatch_contract",
    "require_microbatch_execution_contract",
]
