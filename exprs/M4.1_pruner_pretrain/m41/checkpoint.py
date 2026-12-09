# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Atomic epoch checkpoints and self-contained route exports for M4.1."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import re
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import file_digest, sha256
from pathlib import Path
from types import ModuleType
from typing import cast, TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray

from .cache import atomic_write_json
from .config import JsonValue, RUN_SCHEMA_VERSION

OptimizerState: TypeAlias = dict[str, object]
NumpyRngState: TypeAlias = tuple[str, NDArray[np.uint32], int, int, float]

# Exact resumable payload paths recorded in the atomic completion marker.
CHECKPOINT_PAYLOAD_PATHS: tuple[str, str] = (
    "policy.pt",
    "accelerator_state/training_state.pt",
)

# Intra-epoch snapshots deliberately use a marker and directory namespace that
# the shared ``epoch_NNN`` scanner cannot mistake for a completed epoch.
PARTIAL_CHECKPOINT_SCHEMA_VERSION: str = "m4.1-partial-checkpoint-v1"
PARTIAL_CHECKPOINT_MARKER: str = "partial_checkpoint.json"
_PARTIAL_CHECKPOINT_PATTERN: re.Pattern[str] = re.compile(
    r"^partial_epoch_(?P<epoch>\d{3,})_window_(?P<window>\d{6,})$"
)


def _validate_best_ap_selection(
    *,
    best_validation_ap: float | None,
    best_ap_epoch: int | None,
    maximum_epoch: int,
) -> None:
    """Validate one optional best-validation-AP selection state.

    Args:
        best_validation_ap (float | None): Best completed macro AP, if defined.
        best_ap_epoch (int | None): Epoch providing that AP, if defined.
        maximum_epoch (int): Latest completed epoch eligible for selection.

    Returns:
        None.

    Raises:
        ValueError: The fields are only partly defined, non-finite, outside the
            AP unit interval, or refer to an unavailable epoch.
    """
    if (best_validation_ap is None) != (best_ap_epoch is None):
        raise ValueError("best validation AP and epoch must be defined together")
    if best_validation_ap is None:
        return
    if (
        isinstance(best_validation_ap, bool)
        or not isinstance(best_validation_ap, (int, float))
        or not math.isfinite(best_validation_ap)
        or not 0.0 <= best_validation_ap <= 1.0
    ):
        raise ValueError("best validation AP must be finite and in [0, 1]")
    if (
        isinstance(best_ap_epoch, bool)
        or not isinstance(best_ap_epoch, int)
        or not 0 <= best_ap_epoch <= maximum_epoch
    ):
        raise ValueError("best AP epoch must name a completed epoch")


def _parse_best_ap_selection(
    raw_ap: object,
    raw_epoch: object,
) -> tuple[float | None, int | None]:
    """Parse optional best-AP fields while preserving legacy missing values.

    Args:
        raw_ap (object): Candidate best validation macro AP.
        raw_epoch (object): Candidate epoch providing that AP.

    Returns:
        tuple[float | None, int | None]: Parsed paired values.

    Raises:
        ValueError: The fields are only partly defined or have invalid types.
    """
    if raw_ap is None and raw_epoch is None:
        return None, None
    if (
        raw_ap is None
        or raw_epoch is None
        or isinstance(raw_ap, bool)
        or not isinstance(raw_ap, (int, float))
        or isinstance(raw_epoch, bool)
        or not isinstance(raw_epoch, int)
    ):
        raise ValueError("best validation AP and epoch must be a numeric pair")
    return float(raw_ap), raw_epoch


@dataclass(frozen=True, slots=True)
class PartialEpochMetrics:
    """Rank-local exact metric prefix at an optimizer-window boundary.

    The raw numerators and durations, rather than derived means/fractions, are
    persisted so a resumed suffix can be combined without numerical or
    weighting ambiguity.

    Attributes:
        loss_numerator (float): Sum of real per-sample losses.
        sample_count (int): Number of real samples represented by the sum.
        maximum_gradient_norm (float): Largest finite pre-clipping norm so far.
        input_build_seconds (float): Raw host-build time accumulated so far.
        input_wait_seconds (float): Exposed steady-state input wait so far.
        input_cold_start_wait_seconds (float): Initial prefill wait so far.
        elapsed_seconds (float): Compute/input wall time excluding checkpoint I/O.
        steady_seconds (float): Post-prefill wall time excluding checkpoint I/O.
    """

    loss_numerator: float = 0.0
    sample_count: int = 0
    maximum_gradient_norm: float = 0.0
    input_build_seconds: float = 0.0
    input_wait_seconds: float = 0.0
    input_cold_start_wait_seconds: float = 0.0
    elapsed_seconds: float = 0.0
    steady_seconds: float = 0.0

    def __post_init__(self) -> None:
        """Reject metric prefixes that cannot be resumed exactly.

        Raises:
            ValueError: A count is invalid or a floating value is non-finite or
                negative.
        """
        if (
            isinstance(self.sample_count, bool)
            or not isinstance(self.sample_count, int)
            or self.sample_count < 0
        ):
            raise ValueError("partial sample_count must be a non-negative integer")
        values: tuple[float, ...] = (
            self.loss_numerator,
            self.maximum_gradient_norm,
            self.input_build_seconds,
            self.input_wait_seconds,
            self.input_cold_start_wait_seconds,
            self.elapsed_seconds,
            self.steady_seconds,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0.0
            for value in values
        ):
            raise ValueError("partial metric values must be finite and non-negative")
        if self.steady_seconds > self.elapsed_seconds:
            raise ValueError("partial steady time cannot exceed elapsed time")

    def payload(self) -> dict[str, JsonValue]:
        """Return a canonical JSON-compatible metric payload.

        Returns:
            dict[str, JsonValue]: Exact scalar aggregates.
        """
        return cast(dict[str, JsonValue], asdict(self))

    @classmethod
    def from_payload(cls, raw: object) -> PartialEpochMetrics:
        """Parse one strict metric payload.

        Args:
            raw (object): Candidate JSON/torch payload.

        Returns:
            PartialEpochMetrics: Validated aggregates.

        Raises:
            ValueError: The payload has missing, extra, or invalid fields.
        """
        if not isinstance(raw, dict) or set(raw) != {
            "loss_numerator",
            "sample_count",
            "maximum_gradient_norm",
            "input_build_seconds",
            "input_wait_seconds",
            "input_cold_start_wait_seconds",
            "elapsed_seconds",
            "steady_seconds",
        }:
            raise ValueError("invalid partial metric payload")
        sample_count: object = raw["sample_count"]
        if isinstance(sample_count, bool) or not isinstance(sample_count, int):
            raise ValueError("partial sample_count must be an integer")
        numeric_fields: tuple[str, ...] = (
            "loss_numerator",
            "maximum_gradient_norm",
            "input_build_seconds",
            "input_wait_seconds",
            "input_cold_start_wait_seconds",
            "elapsed_seconds",
            "steady_seconds",
        )
        if any(
            isinstance(raw[field], bool) or not isinstance(raw[field], (int, float))
            for field in numeric_fields
        ):
            raise ValueError("partial metric values must be numeric")
        try:
            return cls(
                loss_numerator=float(raw["loss_numerator"]),
                sample_count=sample_count,
                maximum_gradient_norm=float(raw["maximum_gradient_norm"]),
                input_build_seconds=float(raw["input_build_seconds"]),
                input_wait_seconds=float(raw["input_wait_seconds"]),
                input_cold_start_wait_seconds=float(
                    raw["input_cold_start_wait_seconds"]
                ),
                elapsed_seconds=float(raw["elapsed_seconds"]),
                steady_seconds=float(raw["steady_seconds"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("invalid partial metric payload") from error


@dataclass(frozen=True, slots=True)
class PartialCheckpointIdentity:
    """Immutable identity used to select an intra-epoch continuation.

    Attributes:
        route (str): Backbone route.
        stage (int): One-based training stage.
        run_contract_digest (str): Exact model/training identity.
        m40_manifest_digest (str): Upstream corpus identity.
        label_contract_digest (str): Raster-label identity.
        cache_contract_digests (tuple[str, ...]): Required cache identities.
        epoch (int): One-based logical epoch being executed.
        total_windows (int): Exact optimizer-window count for this epoch.
        epoch_window_plan_digest (str): Ordered window-plan SHA-256.
        sampler_seed (int): Seed used to construct the deterministic plan.
        sampler_epoch (int): Sampler epoch used to construct the plan.
        optimizer_updates_before_epoch (int): Completed updates before this
            epoch began.
        world_size (int): Exact number of rank-local streams.
        run_schema_version (str): M4.1 run-contract version.
    """

    route: str
    stage: int
    run_contract_digest: str
    m40_manifest_digest: str
    label_contract_digest: str
    cache_contract_digests: tuple[str, ...]
    epoch: int
    total_windows: int
    epoch_window_plan_digest: str
    sampler_seed: int
    sampler_epoch: int
    optimizer_updates_before_epoch: int
    world_size: int
    run_schema_version: str = RUN_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Reject identities that cannot name one deterministic epoch plan.

        Raises:
            ValueError: Any identity field is unsupported or incomplete.
        """
        if self.route not in {"patch32", "naflex", "naflex_128"}:
            raise ValueError("invalid partial-checkpoint route")
        if isinstance(self.stage, bool) or self.stage not in {1, 2, 3}:
            raise ValueError("invalid partial-checkpoint stage")
        if (
            isinstance(self.epoch, bool)
            or not isinstance(self.epoch, int)
            or isinstance(self.total_windows, bool)
            or not isinstance(self.total_windows, int)
            or self.epoch <= 0
            or self.total_windows <= 1
        ):
            raise ValueError("partial checkpoints require an incomplete epoch")
        if self.sampler_epoch != self.epoch:
            raise ValueError("sampler epoch must equal the logical epoch")
        if (
            isinstance(self.optimizer_updates_before_epoch, bool)
            or not isinstance(self.optimizer_updates_before_epoch, int)
            or self.optimizer_updates_before_epoch < 0
        ):
            raise ValueError("updates before epoch must be a non-negative integer")
        if (
            isinstance(self.sampler_seed, bool)
            or not isinstance(self.sampler_seed, int)
            or self.sampler_seed < 0
        ):
            raise ValueError("sampler seed must be a non-negative integer")
        if (
            isinstance(self.world_size, bool)
            or not isinstance(self.world_size, int)
            or self.world_size <= 0
        ):
            raise ValueError("partial checkpoint world_size must be positive")
        if self.run_schema_version != RUN_SCHEMA_VERSION:
            raise ValueError("partial checkpoint run schema does not match M4.1")
        required: tuple[str, ...] = (
            self.run_contract_digest,
            self.m40_manifest_digest,
            self.label_contract_digest,
        )
        if any(not isinstance(value, str) or not value for value in required):
            raise ValueError("partial checkpoint digests must be non-empty")
        if any(
            not isinstance(value, str) or not value
            for value in self.cache_contract_digests
        ):
            raise ValueError("partial cache digests must be non-empty strings")
        if not _is_sha256(self.epoch_window_plan_digest):
            raise ValueError("epoch window plan digest must be a SHA-256")


@dataclass(frozen=True, slots=True)
class PartialCheckpointMetadata:
    """Published intra-epoch cursor and its immutable identity.

    Attributes:
        identity (PartialCheckpointIdentity): Deterministic epoch/run identity.
        next_optimizer_window (int): Zero-based next window to execute.
        global_optimizer_step (int): Completed optimizer/scheduler updates.
        prefix_metrics_digest (str): SHA-256 of all rank-local metric prefixes.
        best_validation_loss (float): Best stage-local completed candidate loss.
        best_epoch (int): Epoch providing that candidate.
        patience_count (int): Completed-epoch early-stop counter.
        wandb_run_id (str | None): Stable resumed observability run.
        best_validation_ap (float | None): Best completed validation macro AP.
        best_ap_epoch (int | None): Epoch providing the best macro AP.
        schema_version (str): Separate partial-checkpoint schema.
        resumable (bool): Explicit continuation marker.
    """

    identity: PartialCheckpointIdentity
    next_optimizer_window: int
    global_optimizer_step: int
    prefix_metrics_digest: str
    best_validation_loss: float
    best_epoch: int
    patience_count: int
    wandb_run_id: str | None
    best_validation_ap: float | None = None
    best_ap_epoch: int | None = None
    schema_version: str = PARTIAL_CHECKPOINT_SCHEMA_VERSION
    resumable: bool = True

    def __post_init__(self) -> None:
        """Reject a cursor at zero, beyond the plan, or at full completion.

        Raises:
            ValueError: Dynamic progress or schema fields are invalid.
        """
        cursor: int = self.next_optimizer_window
        if (
            isinstance(cursor, bool)
            or not isinstance(cursor, int)
            or not 0 < cursor < self.identity.total_windows
        ):
            raise ValueError("partial cursor must name the next unfinished window")
        if (
            isinstance(self.global_optimizer_step, bool)
            or not isinstance(self.global_optimizer_step, int)
            or self.global_optimizer_step
            != self.identity.optimizer_updates_before_epoch + cursor
        ):
            raise ValueError("global optimizer step does not match the epoch cursor")
        if self.schema_version != PARTIAL_CHECKPOINT_SCHEMA_VERSION:
            raise ValueError("unsupported partial checkpoint schema")
        if not self.resumable:
            raise ValueError("partial checkpoint must be resumable")
        if not _is_sha256(self.prefix_metrics_digest):
            raise ValueError("partial metric digest must be a SHA-256")
        if (
            isinstance(self.best_validation_loss, bool)
            or not isinstance(self.best_validation_loss, (int, float))
            or not math.isfinite(self.best_validation_loss)
            or isinstance(self.best_epoch, bool)
            or not isinstance(self.best_epoch, int)
            or isinstance(self.patience_count, bool)
            or not isinstance(self.patience_count, int)
            or self.best_epoch < 0
            or self.best_epoch >= self.identity.epoch
            or self.patience_count < 0
        ):
            raise ValueError("invalid completed-epoch selection state")
        _validate_best_ap_selection(
            best_validation_ap=self.best_validation_ap,
            best_ap_epoch=self.best_ap_epoch,
            maximum_epoch=self.identity.epoch - 1,
        )

    @property
    def checkpoint_name(self) -> str:
        """Return the isolated published directory name.

        Returns:
            str: ``partial_epoch_NNN_window_NNNNNN`` name.
        """
        return (
            f"partial_epoch_{self.identity.epoch:03d}_window_"
            f"{self.next_optimizer_window:06d}"
        )

    def payload(self) -> dict[str, JsonValue]:
        """Return a flat canonical marker payload.

        Returns:
            dict[str, JsonValue]: JSON-compatible metadata.
        """
        payload: dict[str, object] = asdict(self)
        identity: dict[str, object] = cast(dict[str, object], payload.pop("identity"))
        payload.update(identity)
        # ``dataclasses.asdict`` preserves tuples.  JSON marker round-trips
        # happened to convert this field to a list, but the DDP object-broadcast
        # resume path consumes this payload directly.  Emit the declared
        # JSON-safe representation before either transport uses it.
        payload["cache_contract_digests"] = list(self.identity.cache_contract_digests)
        return cast(dict[str, JsonValue], payload)


@dataclass(frozen=True, slots=True)
class PartialCheckpointSelection:
    """Rank-zero selection metadata suitable for object broadcast.

    Attributes:
        checkpoint_name (str): Basename resolved under the shared output dir.
        metadata (PartialCheckpointMetadata): Authenticated continuation state.
    """

    checkpoint_name: str
    metadata: PartialCheckpointMetadata

    def __post_init__(self) -> None:
        """Require the selected name to agree with authenticated metadata.

        Raises:
            ValueError: The basename is unsafe or inconsistent.
        """
        if Path(self.checkpoint_name).name != self.checkpoint_name:
            raise ValueError("partial selection must contain one basename")
        if self.checkpoint_name != self.metadata.checkpoint_name:
            raise ValueError("partial selection name does not match its metadata")

    def payload(self) -> dict[str, JsonValue]:
        """Return a JSON-safe object for ``broadcast_object_list``.

        Returns:
            dict[str, JsonValue]: Broadcast selection payload.
        """
        return {
            "checkpoint_name": self.checkpoint_name,
            "metadata": self.metadata.payload(),
        }

    @classmethod
    def from_payload(cls, raw: object) -> PartialCheckpointSelection:
        """Reconstruct a rank-zero selection after object broadcast.

        Args:
            raw (object): Candidate broadcast object.

        Returns:
            PartialCheckpointSelection: Validated selection.

        Raises:
            ValueError: The broadcast payload is malformed.
        """
        if not isinstance(raw, dict) or set(raw) != {"checkpoint_name", "metadata"}:
            raise ValueError("invalid partial selection payload")
        return cls(
            checkpoint_name=str(raw["checkpoint_name"]),
            metadata=_partial_metadata_from_payload(raw["metadata"]),
        )


@dataclass(frozen=True, slots=True)
class PartialCheckpointResume:
    """Restored dynamic state returned to the calling rank.

    Attributes:
        metadata (PartialCheckpointMetadata): Authenticated global cursor.
        prefix_metrics (PartialEpochMetrics): Calling rank's exact metric prefix.
    """

    metadata: PartialCheckpointMetadata
    prefix_metrics: PartialEpochMetrics


def _is_sha256(value: str) -> bool:
    """Return whether a string is one lowercase SHA-256 hexadecimal digest.

    Args:
        value (str): Candidate digest.

    Returns:
        bool: True for exactly 64 lowercase hexadecimal characters.
    """
    return len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def partial_prefix_metrics_digest(
    metrics_by_rank: Mapping[int, PartialEpochMetrics],
) -> str:
    """Hash every rank-local metric prefix in stable rank order.

    Args:
        metrics_by_rank (Mapping[int, PartialEpochMetrics]): Complete rank map.

    Returns:
        str: Lowercase SHA-256 digest.

    Raises:
        ValueError: Rank keys are invalid or non-contiguous.
    """
    ranks: tuple[int, ...] = tuple(sorted(metrics_by_rank))
    if any(isinstance(rank, bool) or rank < 0 for rank in ranks) or ranks != tuple(
        range(len(ranks))
    ):
        raise ValueError("partial metric ranks must be contiguous from zero")
    payload: list[dict[str, JsonValue]] = [
        metrics_by_rank[rank].payload() for rank in ranks
    ]
    encoded: bytes = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class CheckpointMetadata:
    """Training state required for exact same-stage continuation.

    Attributes:
        route (str): Backbone route.
        stage (int): One-based stage.
        epoch (int): Last completed logical epoch; zero is the initial candidate.
        run_contract_digest (str): Exact training/cache/model identity.
        m40_manifest_digest (str): Upstream corpus identity.
        label_contract_digest (str): Raster-label identity.
        cache_contract_digests (tuple[str, ...]): Required eager cache identities.
        best_validation_loss (float): Best stage-local candidate loss.
        best_epoch (int): Epoch providing the best candidate.
        patience_count (int): Consecutive trained non-improvements.
        wandb_run_id (str | None): Stable resumed observability run.
        sampler_epoch (int): Next deterministic sampler epoch.
        optimizer_updates (int): Exact number of completed optimizer/scheduler
            updates represented by the payload.
        world_size (int): Exact number of rank-local RNG streams in the payload.
        best_validation_ap (float | None): Best completed validation macro AP.
        best_ap_epoch (int | None): Epoch providing the best macro AP.
        schema_version (int): Shared scanner schema; fixed at one.
        run_schema_version (str): M4.1 run-contract version.
        resumable (bool): Marker consumed by the shared scanner.
    """

    route: str
    stage: int
    epoch: int
    run_contract_digest: str
    m40_manifest_digest: str
    label_contract_digest: str
    cache_contract_digests: tuple[str, ...]
    best_validation_loss: float
    best_epoch: int
    patience_count: int
    wandb_run_id: str | None
    sampler_epoch: int
    optimizer_updates: int
    world_size: int
    best_validation_ap: float | None = None
    best_ap_epoch: int | None = None
    schema_version: int = 1
    run_schema_version: str = RUN_SCHEMA_VERSION
    resumable: bool = True

    def __post_init__(self) -> None:
        """Reject incomplete or nonsensical resumable state.

        Raises:
            ValueError: Metadata cannot represent a valid M4.1 checkpoint.
        """
        if self.schema_version != 1 or not self.resumable:
            raise ValueError("shared checkpoint scanner requires schema 1/resumable")
        if self.run_schema_version != RUN_SCHEMA_VERSION:
            raise ValueError("run schema does not match M4.1")
        if self.route not in {"patch32", "naflex", "naflex_128"} or self.stage not in {
            1,
            2,
            3,
        }:
            raise ValueError("invalid route or stage")
        if isinstance(self.optimizer_updates, bool) or not isinstance(
            self.optimizer_updates, int
        ):
            raise ValueError("optimizer_updates must be an integer")
        if (
            self.epoch < 0
            or self.best_epoch < 0
            or self.patience_count < 0
            or self.optimizer_updates < 0
        ):
            raise ValueError(
                "epoch, patience, and optimizer update fields must be non-negative"
            )
        if (self.epoch == 0) != (self.optimizer_updates == 0):
            raise ValueError(
                "epoch zero must have zero optimizer updates and trained epochs "
                "must have at least one"
            )
        if (
            isinstance(self.world_size, bool)
            or not isinstance(self.world_size, int)
            or self.world_size <= 0
        ):
            raise ValueError("checkpoint world_size must be a positive integer")
        required: tuple[str, ...] = (
            self.run_contract_digest,
            self.m40_manifest_digest,
            self.label_contract_digest,
        )
        if any(not value for value in required):
            raise ValueError("checkpoint contract digests must be non-empty")
        _validate_best_ap_selection(
            best_validation_ap=self.best_validation_ap,
            best_ap_epoch=self.best_ap_epoch,
            maximum_epoch=self.epoch,
        )

    def payload(self) -> dict[str, JsonValue]:
        """Return compact-JSON-compatible metadata.

        Returns:
            dict[str, JsonValue]: Serializable checkpoint metadata.
        """
        return cast(dict[str, JsonValue], asdict(self))


def _shared_checkpoint_module() -> ModuleType:
    """Load M2.4's canonical latest-checkpoint scanner by file location.

    The experiment directory contains a dot and therefore cannot be addressed
    by a normal dotted Python import.  Loading the one shared implementation
    avoids duplicating its completeness semantics.

    Returns:
        ModuleType: Loaded module exposing ``select_latest_checkpoint_dir``.

    Raises:
        RuntimeError: The shared source cannot be imported.
    """
    repo_root: Path = Path(__file__).resolve().parents[3]
    source: Path = repo_root / "exprs/M2.4_rl_budget_accuracy/m242/checkpoint.py"
    spec = importlib.util.spec_from_file_location("_m242_shared_checkpoint", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load shared checkpoint scanner: {source}")
    module: ModuleType = importlib.util.module_from_spec(spec)
    # ``dataclasses`` resolves postponed annotations through ``sys.modules``
    # while the module body executes.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of one checkpoint payload.

    Args:
        path (Path): File to hash.

    Returns:
        str: Lowercase hexadecimal digest.
    """
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _checkpoint_payload_hashes_match(checkpoint_dir: Path) -> bool:
    """Return whether the completion marker authenticates both payload files.

    Args:
        checkpoint_dir (Path): Published checkpoint directory.

    Returns:
        bool: True when the exact declared payload bytes are present.
    """
    try:
        raw: object = json.loads(
            (checkpoint_dir / "checkpoint.json").read_text(encoding="utf-8")
        )
        if not isinstance(raw, dict):
            return False
        payload_hashes: object = raw.get("payload_sha256")
        if not isinstance(payload_hashes, dict) or set(payload_hashes) != set(
            CHECKPOINT_PAYLOAD_PATHS
        ):
            return False
        for relative_path in CHECKPOINT_PAYLOAD_PATHS:
            expected: object = payload_hashes.get(relative_path)
            if (
                not isinstance(expected, str)
                or len(expected) != 64
                or _sha256_file(checkpoint_dir / relative_path) != expected
            ):
                return False
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return False
    return True


def verify_checkpoint_payload_integrity(
    checkpoint_dir: Path,
) -> CheckpointMetadata:
    """Authenticate a published checkpoint marker and its exact payload bytes.

    This is the fail-closed boundary for consumers that do not restore the
    optimizer.  Promotion, export, comparison, and visualization still need to
    prove that the files they consume are the files named by the atomic
    completion marker; matching tensor topology alone cannot detect stale or
    replaced weights.

    Args:
        checkpoint_dir (Path): Published ``epoch_NNN`` checkpoint directory.

    Returns:
        CheckpointMetadata: Parsed metadata authenticated with both payloads.

    Raises:
        RuntimeError: The marker is malformed, names another epoch, or either
            required payload is missing or differs from its recorded SHA-256.
    """
    metadata: CheckpointMetadata = load_checkpoint_metadata(checkpoint_dir)
    expected_name: str = f"epoch_{metadata.epoch:03d}"
    if checkpoint_dir.name != expected_name:
        raise RuntimeError(
            "checkpoint directory does not match completion-marker epoch: "
            f"expected {expected_name}, got {checkpoint_dir.name}"
        )
    if not _checkpoint_payload_hashes_match(checkpoint_dir):
        raise RuntimeError(f"checkpoint payload digest mismatch: {checkpoint_dir}")
    return metadata


def _checkpoint_optimizer_state_parameter_ids(
    checkpoint_dir: Path,
) -> tuple[int, ...] | None:
    """Load the exact stateful AdamW parameter-ID set from the marker.

    Args:
        checkpoint_dir (Path): Published checkpoint directory.

    Returns:
        tuple[int, ...] | None: Sorted unique IDs, including an empty epoch-zero
        tuple, or ``None`` when the completion marker is malformed.
    """
    try:
        raw: object = json.loads(
            (checkpoint_dir / "checkpoint.json").read_text(encoding="utf-8")
        )
        if not isinstance(raw, dict):
            return None
        raw_ids: object = raw.get("optimizer_state_parameter_ids")
        if not isinstance(raw_ids, list) or any(
            isinstance(parameter_id, bool) or not isinstance(parameter_id, int)
            for parameter_id in raw_ids
        ):
            return None
        parameter_ids: tuple[int, ...] = tuple(raw_ids)
        if parameter_ids != tuple(sorted(set(parameter_ids))):
            return None
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return parameter_ids


def select_latest_checkpoint_dir(
    output_dir: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    updates_per_epoch: int | None = None,
) -> Path | None:
    """Return the newest structurally complete and loadable M4.1 checkpoint.

    The shared M2.4 scanner supplies the repository-wide epoch-name and light
    publication checks.  M4.1 adds a deeper payload check before accepting a
    candidate because its exact-resume contract also requires a loadable policy,
    optimizer/scheduler state, and per-rank RNG state.  Walking newest-first
    means damage to the latest payload rolls back to the preceding valid epoch
    instead of turning an otherwise recoverable requeue into a hard failure.

    Args:
        output_dir (Path): Stage output directory.
        model (torch.nn.Module): Live stage composition defining policy keys,
            shapes, and dtypes.
        optimizer (torch.optim.Optimizer): Live optimizer defining parameter-group
            topology.
        scheduler (torch.optim.lr_scheduler.LRScheduler): Live scheduler defining
            base-learning-rate topology.
        device (torch.device): Rank-local device used to validate RNG restoration
            on isolated generators.
        updates_per_epoch (int | None): Runtime-derived update count for one
            epoch. Production supplies it; ``None`` is reserved for structural
            checkpoint diagnostics.

    Returns:
        Path | None: Newest complete checkpoint or ``None``.
    """
    module: ModuleType = _shared_checkpoint_module()
    selector: Callable[..., Path | None] = cast(
        Callable[..., Path | None], module.select_latest_checkpoint_dir
    )
    validator: Callable[[Path], bool] = partial(
        _checkpoint_payloads_match_live,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        updates_per_epoch=updates_per_epoch,
    )
    return selector(output_dir, payload_validator=validator)


def _checkpoint_payloads_match_live(
    checkpoint_dir: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    updates_per_epoch: int | None = None,
) -> bool:
    """Return whether every payload can resume the supplied live stage.

    This is intentionally stronger than the shared scanner's cheap publication
    check.  Merely finding a non-empty ``policy.pt`` and an
    ``accelerator_state`` directory is insufficient: a truncated training-state
    file would otherwise be selected and fail only after the trainer had given
    up its opportunity to roll back to an older epoch.

    Args:
        checkpoint_dir (Path): Candidate published epoch directory.
        model (torch.nn.Module): Live stage composition.
        optimizer (torch.optim.Optimizer): Live stage optimizer.
        scheduler (torch.optim.lr_scheduler.LRScheduler): Live stage scheduler.
        device (torch.device): Rank-local RNG device.
        updates_per_epoch (int | None): Runtime-derived epoch update count, or
            ``None`` for structural diagnostics.

    Returns:
        bool: True when metadata and payloads deserialize and match the complete
        live policy, optimizer, scheduler, and rank-local RNG contracts.
    """
    try:
        metadata: CheckpointMetadata = verify_checkpoint_payload_integrity(
            checkpoint_dir
        )
        if not _optimizer_progress_matches_epoch(metadata, updates_per_epoch):
            return False
        expected_state_parameter_ids: tuple[int, ...] | None = (
            _checkpoint_optimizer_state_parameter_ids(checkpoint_dir)
        )
        if expected_state_parameter_ids is None:
            return False
        policy: dict[str, torch.Tensor] = load_canonical_policy_state(checkpoint_dir)
        if not _policy_matches_live_model(policy, model):
            return False
        raw_state: object = torch.load(
            checkpoint_dir / "accelerator_state/training_state.pt",
            map_location="cpu",
            weights_only=False,
        )
        if not _training_state_matches_live(
            raw_state,
            world_size=metadata.world_size,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            completed_updates=metadata.optimizer_updates,
            expected_state_parameter_ids=expected_state_parameter_ids,
        ):
            return False
    # ``torch.load`` may surface pickle-, zip-, EOF-, or framework-specific
    # exceptions depending on where a payload was truncated.  Every ordinary
    # deserialization failure has the same scanner meaning: skip this candidate.
    except Exception:
        return False
    return True


def _optimizer_progress_matches_epoch(
    metadata: CheckpointMetadata,
    updates_per_epoch: int | None,
) -> bool:
    """Return whether runtime epoch geometry agrees with saved progress.

    Args:
        metadata (CheckpointMetadata): Candidate checkpoint metadata.
        updates_per_epoch (int | None): Runtime-derived update count, or
            ``None`` for structural-only diagnostics.

    Returns:
        bool: True when no runtime check was requested or progress matches.
    """
    return updates_per_epoch is None or (
        not isinstance(updates_per_epoch, bool)
        and updates_per_epoch > 0
        and metadata.optimizer_updates == metadata.epoch * updates_per_epoch
    )


def _canonical_state_name(name: str) -> str:
    """Remove activation-checkpoint wrapper segments from one tensor name.

    Args:
        name (str): Serialized or live state-dict name.

    Returns:
        str: Public underlying-module state name.
    """
    canonical: str = name.replace("._checkpoint_wrapped_module.", ".")
    return canonical.removeprefix("_checkpoint_wrapped_module.")


def _policy_matches_live_model(
    policy: Mapping[str, torch.Tensor], model: torch.nn.Module
) -> bool:
    """Return whether a policy has the live model's exact tensor topology.

    This compares only names, shapes, and dtypes. ``state_dict`` returns detached
    references to live storage, so the check does not duplicate the resident
    model or mutate it.

    Args:
        policy (Mapping[str, torch.Tensor]): Canonical checkpoint tensors.
        model (torch.nn.Module): Live stage composition.

    Returns:
        bool: True when every live tensor has one compatible checkpoint tensor.
    """
    return _policy_state_for_live_model(policy, model) is not None


def _policy_state_for_live_model(
    policy: Mapping[str, torch.Tensor], model: torch.nn.Module
) -> dict[str, torch.Tensor] | None:
    """Map canonical checkpoint names back to the live model's raw names.

    Activation-checkpoint wrappers are intended to be state-dict transparent,
    but PyTorch versions can expose their private path segment on either the
    saving or loading side.  Matching through canonical names and then loading
    through the live raw names makes both directions symmetric.

    Args:
        policy (Mapping[str, torch.Tensor]): Canonical checkpoint tensors.
        model (torch.nn.Module): Live stage composition.

    Returns:
        dict[str, torch.Tensor] | None: Policy keyed for ``model.load_state_dict``,
        or ``None`` when names, shapes, or dtypes are incompatible.
    """
    canonical_live: dict[str, tuple[str, torch.Tensor]] = {}
    for raw_name, tensor in model.state_dict().items():
        name: str = _canonical_state_name(raw_name)
        if name in canonical_live:
            return None
        canonical_live[name] = (raw_name, tensor)
    if not canonical_live or set(policy) != set(canonical_live):
        return None
    if any(
        policy[name].shape != tensor.shape or policy[name].dtype != tensor.dtype
        for name, (_raw_name, tensor) in canonical_live.items()
    ):
        return None
    return {
        raw_name: policy[name] for name, (raw_name, _tensor) in canonical_live.items()
    }


def _rng_state_restores_isolated(raw_state: object, *, device: torch.device) -> bool:
    """Test one rank's RNG payload without mutating process-global generators.

    Args:
        raw_state (object): Candidate rank-local RNG mapping.
        device (torch.device): Rank-local device expected by the resumed process.

    Returns:
        bool: True when fresh Python, NumPy, CPU-Torch, and device-local CUDA
        generators all accept their corresponding states.
    """
    if not isinstance(raw_state, dict):
        return False
    state: dict[object, object] = cast(dict[object, object], raw_state)
    python_state: object = state.get("python")
    numpy_state: object = state.get("numpy")
    torch_cpu_state: object = state.get("torch_cpu")
    if not isinstance(torch_cpu_state, torch.Tensor):
        return False
    try:
        python_generator: random.Random = random.Random()
        python_generator.setstate(cast(tuple[object, ...], python_state))
        numpy_generator: np.random.RandomState = np.random.RandomState()
        numpy_generator.set_state(cast(NumpyRngState, numpy_state))
        torch_generator: torch.Generator = torch.Generator(device="cpu")
        torch_generator.set_state(torch_cpu_state)
        cuda_state: object | None = state.get("torch_cuda")
        if device.type == "cuda":
            if not torch.cuda.is_available() or not isinstance(
                cuda_state, torch.Tensor
            ):
                return False
            cuda_generator: torch.Generator = torch.Generator(device=device)
            cuda_generator.set_state(cuda_state)
        elif device.type != "cpu" or cuda_state is not None:
            return False
    except (TypeError, ValueError, RuntimeError):
        return False
    return True


def _adamw_parameter_state_matches(
    raw_state: object,
    *,
    parameter: torch.nn.Parameter,
    amsgrad: bool,
    completed_updates: int,
) -> bool:
    """Return whether one initialized AdamW parameter state is load-safe.

    AdamW accepts malformed moment tensors in ``load_state_dict`` and fails only
    at the next update.  Validate the production optimizer's exact lazy state
    schema here so a corrupt newest checkpoint can be skipped before mutation.

    Args:
        raw_state (object): Candidate state mapping for one serialized parameter.
        parameter (torch.nn.Parameter): Corresponding live model parameter.
        amsgrad (bool): Whether this parameter group uses the AMSGrad variant.
        completed_updates (int): Exact expected AdamW step count.

    Returns:
        bool: True when scalar step and all required moments match AdamW.
    """
    if not isinstance(raw_state, dict):
        return False
    state: dict[object, object] = cast(dict[object, object], raw_state)
    expected_keys: set[str] = {"step", "exp_avg", "exp_avg_sq"}
    if amsgrad:
        expected_keys.add("max_exp_avg_sq")
    if set(state) != expected_keys:
        return False
    step: object = state["step"]
    if (
        not isinstance(step, torch.Tensor)
        or step.shape != torch.Size([])
        or step.dtype != torch.float32
        or not math.isfinite(float(step.item()))
        or float(step.item()) != float(completed_updates)
    ):
        return False
    for name in expected_keys - {"step"}:
        moment: object = state[name]
        if (
            not isinstance(moment, torch.Tensor)
            or moment.shape != parameter.shape
            or moment.dtype != parameter.dtype
        ):
            return False
    return True


def _optimizer_state_parameter_ids(raw_optimizer: object) -> tuple[int, ...] | None:
    """Return sorted unique IDs owning serialized optimizer state.

    Args:
        raw_optimizer (object): Candidate optimizer state dictionary.

    Returns:
        tuple[int, ...] | None: Valid IDs, including an empty tuple for a fresh
        optimizer, or ``None`` when the state mapping is malformed.
    """
    if not isinstance(raw_optimizer, dict):
        return None
    raw_state: object = raw_optimizer.get("state")
    if not isinstance(raw_state, dict):
        return None
    parameter_ids: list[int] = []
    for parameter_id in raw_state:
        if isinstance(parameter_id, bool) or not isinstance(parameter_id, int):
            return None
        parameter_ids.append(parameter_id)
    if len(parameter_ids) != len(set(parameter_ids)):
        return None
    return tuple(sorted(parameter_ids))


def _optimizer_state_matches_live(
    raw_optimizer: object,
    optimizer: torch.optim.Optimizer,
    *,
    completed_updates: int,
    expected_state_parameter_ids: tuple[int, ...] | None = None,
) -> bool:
    """Return whether serialized optimizer state matches production topology.

    Args:
        raw_optimizer (object): Candidate optimizer state dictionary.
        optimizer (torch.optim.Optimizer): Live stage optimizer.
        completed_updates (int): Exact expected optimizer update count.
        expected_state_parameter_ids (tuple[int, ...] | None): Exact stateful
            parameter IDs authenticated by the completion marker. ``None`` is
            used only while validating a newly captured in-memory payload.

    Returns:
        bool: True when groups and any lazily initialized states can resume.
    """
    if not isinstance(optimizer, torch.optim.AdamW) or not isinstance(
        raw_optimizer, dict
    ):
        return False
    optimizer_state: object = raw_optimizer.get("state")
    optimizer_groups: object = raw_optimizer.get("param_groups")
    live_groups: list[dict[str, object]] = cast(
        list[dict[str, object]], optimizer.param_groups
    )
    live_serialized: dict[str, object] = cast(dict[str, object], optimizer.state_dict())
    live_serialized_groups: object = live_serialized.get("param_groups")
    if (
        not isinstance(optimizer_state, dict)
        or not isinstance(optimizer_groups, list)
        or not optimizer_groups
        or not isinstance(live_serialized_groups, list)
        or len(optimizer_groups) != len(live_groups)
        or len(optimizer_groups) != len(live_serialized_groups)
    ):
        return False

    stored_to_live: dict[int, tuple[torch.nn.Parameter, bool]] = {}
    for group, live_group, live_serialized_group in zip(
        optimizer_groups,
        live_groups,
        live_serialized_groups,
        strict=True,
    ):
        if not isinstance(group, dict) or not isinstance(live_serialized_group, dict):
            return False
        stored_parameters: object = group.get("params")
        live_parameters: object = live_group.get("params")
        live_serialized_parameters: object = live_serialized_group.get("params")
        amsgrad: object = live_group.get("amsgrad", False)
        if (
            not isinstance(stored_parameters, list)
            or not stored_parameters
            or not isinstance(live_parameters, list)
            or not isinstance(live_serialized_parameters, list)
            or len(stored_parameters) != len(live_parameters)
            or stored_parameters != live_serialized_parameters
            or not isinstance(amsgrad, bool)
        ):
            return False
        # ``lr`` is the sole dynamic group field.  Every other option is part
        # of the immutable AdamW recipe and must survive serialization exactly;
        # in particular, loading a corrupted ``amsgrad`` or ``weight_decay``
        # value would either crash on the next step or silently change training.
        stored_static_keys: set[str] = set(group) - {"params", "lr"}
        live_static_keys: set[str] = set(live_group) - {"params", "lr"}
        if stored_static_keys != live_static_keys or any(
            group[key] != live_group[key] for key in stored_static_keys
        ):
            return False
        for parameter_id, parameter in zip(
            stored_parameters, live_parameters, strict=True
        ):
            if (
                isinstance(parameter_id, bool)
                or not isinstance(parameter_id, int)
                or parameter_id in stored_to_live
                or not isinstance(parameter, torch.nn.Parameter)
            ):
                return False
            stored_to_live[parameter_id] = (parameter, amsgrad)

    state: dict[object, object] = cast(dict[object, object], optimizer_state)
    if (completed_updates == 0 and state) or (completed_updates > 0 and not state):
        return False
    if expected_state_parameter_ids is not None and set(state) != set(
        expected_state_parameter_ids
    ):
        return False
    for parameter_id, parameter_state in state.items():
        if (
            isinstance(parameter_id, bool)
            or not isinstance(parameter_id, int)
            or parameter_id not in stored_to_live
        ):
            return False
        parameter, amsgrad = stored_to_live[parameter_id]
        if not _adamw_parameter_state_matches(
            parameter_state,
            parameter=parameter,
            amsgrad=amsgrad,
            completed_updates=completed_updates,
        ):
            return False
    return True


def _scheduler_state_matches_live(
    raw_scheduler: object,
    *,
    optimizer_groups: object,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    completed_updates: int,
) -> bool:
    """Return whether a serialized LambdaLR is exact for this update boundary.

    Args:
        raw_scheduler (object): Candidate scheduler state dictionary.
        optimizer_groups (object): Candidate serialized optimizer groups.
        scheduler (torch.optim.lr_scheduler.LRScheduler): Fresh live scheduler.
        completed_updates (int): Exact expected scheduler update count.

    Returns:
        bool: True when static configuration, counters, and current rates agree.
    """
    if (
        not isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR)
        or not isinstance(raw_scheduler, dict)
        or not isinstance(optimizer_groups, list)
    ):
        return False
    raw: dict[object, object] = cast(dict[object, object], raw_scheduler)
    live: dict[str, object] = scheduler.state_dict()
    if set(raw) != set(live):
        return False
    dynamic_keys: set[str] = {"last_epoch", "_step_count", "_last_lr"}
    if any(raw[key] != live[key] for key in set(live) - dynamic_keys):
        return False
    last_epoch: object = raw.get("last_epoch")
    step_count: object = raw.get("_step_count")
    last_lrs: object = raw.get("_last_lr")
    if (
        isinstance(last_epoch, bool)
        or not isinstance(last_epoch, int)
        or last_epoch != completed_updates
        or isinstance(step_count, bool)
        or not isinstance(step_count, int)
        or step_count != completed_updates + 1
        or not isinstance(last_lrs, list)
        or len(last_lrs) != len(optimizer_groups)
    ):
        return False
    stored_group_lrs: list[object] = []
    for group in optimizer_groups:
        if not isinstance(group, dict) or "lr" not in group:
            return False
        stored_group_lrs.append(group["lr"])
    if last_lrs != stored_group_lrs:
        return False

    expected_lrs: list[float] = []
    for base_lr, lr_lambda in zip(
        scheduler.base_lrs,
        scheduler.lr_lambdas,
        strict=True,
    ):
        multiplier: float = float(lr_lambda(completed_updates))
        expected_lrs.append(float(base_lr) * multiplier)
    return all(
        isinstance(actual, (int, float))
        and not isinstance(actual, bool)
        and math.isclose(
            float(actual),
            expected,
            rel_tol=1e-12,
            abs_tol=0.0,
        )
        for actual, expected in zip(last_lrs, expected_lrs, strict=True)
    )


def _training_state_matches_live(
    raw_state: object,
    *,
    world_size: int,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    completed_updates: int,
    expected_state_parameter_ids: tuple[int, ...] | None = None,
) -> bool:
    """Return whether an exact-resume payload matches live training topology.

    Args:
        raw_state (object): Deserialized ``training_state.pt`` value.
        world_size (int): Exact rank count declared by checkpoint metadata.
        optimizer (torch.optim.Optimizer): Live optimizer whose group topology
            must match the stored state.
        scheduler (torch.optim.lr_scheduler.LRScheduler): Live scheduler whose
            base learning rates must match the stored state.
        device (torch.device): Rank-local target used for isolated RNG checks.
        completed_updates (int): Exact optimizer/scheduler update boundary.
        expected_state_parameter_ids (tuple[int, ...] | None): Exact stateful
            optimizer IDs authenticated at publication, when loading from disk.

    Returns:
        bool: True when optimizer/scheduler topology and every rank RNG stream
        are complete and compatible with the live stage.
    """
    if not isinstance(raw_state, dict):
        return False
    state: dict[object, object] = cast(dict[object, object], raw_state)
    raw_optimizer: object = state.get("optimizer")
    raw_scheduler: object = state.get("scheduler")
    raw_rng_by_rank: object = state.get("rng_by_rank")
    optimizer_groups: object = (
        raw_optimizer.get("param_groups") if isinstance(raw_optimizer, dict) else None
    )
    if (
        isinstance(completed_updates, bool)
        or completed_updates < 0
        or not _optimizer_state_matches_live(
            raw_optimizer,
            optimizer,
            completed_updates=completed_updates,
            expected_state_parameter_ids=expected_state_parameter_ids,
        )
        or not _scheduler_state_matches_live(
            raw_scheduler,
            optimizer_groups=optimizer_groups,
            scheduler=scheduler,
            completed_updates=completed_updates,
        )
        or not isinstance(raw_rng_by_rank, dict)
    ):
        return False
    rng_by_rank: dict[object, object] = cast(dict[object, object], raw_rng_by_rank)
    if any(isinstance(rank, bool) or not isinstance(rank, int) for rank in rng_by_rank):
        return False
    if set(rng_by_rank) != set(range(world_size)):
        return False
    for raw_rng_state in rng_by_rank.values():
        if not _rng_state_restores_isolated(raw_rng_state, device=device):
            return False
    return True


def capture_rng_state(device: torch.device) -> dict[str, object]:
    """Capture Python, NumPy, CPU, and only this rank's CUDA RNG stream.

    Args:
        device (torch.device): Rank-local CPU or CUDA device.

    Returns:
        dict[str, object]: Torch-serializable RNG state.

    Raises:
        ValueError: The device type is unsupported or CUDA is unavailable.
    """
    state: dict[str, object] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                "cannot capture a CUDA RNG stream when CUDA is unavailable"
            )
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    elif device.type != "cpu":
        raise ValueError(f"unsupported RNG device type: {device.type}")
    return state


def restore_rng_state(state: Mapping[str, object], device: torch.device) -> None:
    """Restore RNG state on CPU and only this rank's CUDA device.

    Args:
        state (Mapping[str, object]): Serialized RNG state.
        device (torch.device): Rank-local CPU or CUDA device.

    Returns:
        None.

    Raises:
        ValueError: Required state is absent or malformed.
    """
    try:
        random.setstate(cast(tuple[object, ...], state["python"]))
        np.random.set_state(cast(NumpyRngState, state["numpy"]))
        torch.set_rng_state(cast(torch.Tensor, state["torch_cpu"]))
        cuda_state: object | None = state.get("torch_cuda")
        if cuda_state is not None:
            if device.type != "cuda" or not torch.cuda.is_available():
                raise ValueError(
                    "checkpoint has CUDA RNG state but rank has no CUDA device"
                )
            if not isinstance(cuda_state, torch.Tensor):
                raise ValueError("checkpoint CUDA RNG state is not one local tensor")
            torch.cuda.set_rng_state(cuda_state, device=device)
        elif device.type == "cuda":
            raise ValueError("checkpoint lacks this rank's CUDA RNG state")
        elif device.type != "cpu":
            raise ValueError(f"unsupported RNG device type: {device.type}")
    except (KeyError, TypeError) as error:
        raise ValueError("invalid checkpoint RNG state") from error


def _checkpoint_staging_path(output_dir: Path, epoch: int) -> Path:
    """Return a restart-scoped incomplete directory name.

    Args:
        output_dir (Path): Stage output directory.
        epoch (int): Completed epoch number.

    Returns:
        Path: Hidden staging directory ignored by the shared scanner.
    """
    restart_count: str = os.environ.get("SLURM_RESTART_COUNT", "0")
    job_id: str = os.environ.get("SLURM_JOB_ID", "local")
    return output_dir / f".epoch_{epoch:03d}.{job_id}.{restart_count}.incomplete"


def _checkpoint_quarantine_path(output_dir: Path, epoch: int) -> Path:
    """Return a restart-scoped path that preserves one unreadable checkpoint.

    Args:
        output_dir (Path): Stage checkpoint parent.
        epoch (int): Corrupted published epoch number.

    Returns:
        Path: Hidden quarantine directory ignored by checkpoint scanners.
    """
    restart_count: str = os.environ.get("SLURM_RESTART_COUNT", "0")
    job_id: str = os.environ.get("SLURM_JOB_ID", "local")
    return output_dir / f".epoch_{epoch:03d}.{job_id}.{restart_count}.corrupt"


def save_epoch_checkpoint(
    output_dir: Path,
    *,
    metadata: CheckpointMetadata,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    rng_by_rank: Mapping[int, Mapping[str, object]],
) -> Path:
    """Publish a complete epoch checkpoint with one atomic directory rename.

    Args:
        output_dir (Path): Stage checkpoint parent.
        metadata (CheckpointMetadata): Complete semantic/training state.
        model (torch.nn.Module): Stage composition whose differing tensors save.
        optimizer (torch.optim.Optimizer): Fresh stage optimizer.
        scheduler (torch.optim.lr_scheduler.LRScheduler): Fresh stage scheduler.
        device (torch.device): Rank-local device used to validate RNG payloads.
        rng_by_rank (Mapping[int, Mapping[str, object]]): Per-rank RNG states.

    Returns:
        Path: Published ``epoch_NNN`` directory.

    Raises:
        RuntimeError: A conflicting completed checkpoint already exists.
        ValueError: The metadata epoch or exact-resume training state is invalid.
    """
    if metadata.epoch < 0:
        raise ValueError("checkpoint epoch must be non-negative")
    training_state: dict[str, object] = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng_by_rank": dict(rng_by_rank),
    }
    if not _training_state_matches_live(
        training_state,
        world_size=metadata.world_size,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        completed_updates=metadata.optimizer_updates,
    ):
        raise ValueError(
            "checkpoint training state lacks complete optimizer, scheduler, or "
            "rank RNG payloads"
        )
    optimizer_state_ids: tuple[int, ...] | None = _optimizer_state_parameter_ids(
        training_state["optimizer"]
    )
    if optimizer_state_ids is None:
        raise ValueError("checkpoint optimizer state parameter IDs are malformed")
    output_dir.mkdir(parents=True, exist_ok=True)
    staging: Path = _checkpoint_staging_path(output_dir, metadata.epoch)
    destination: Path = output_dir / f"epoch_{metadata.epoch:03d}"
    if destination.exists():
        try:
            existing: CheckpointMetadata = load_checkpoint_metadata(destination)
        except RuntimeError:
            # An unreadable completion marker cannot authenticate any conflicting
            # run. Preserve the whole candidate for diagnosis, then reconstruct
            # this deterministic epoch from the caller's validated inputs.
            pass
        else:
            # Valid metadata is authoritative: never replace another run merely
            # because its heavier payload happens to be damaged.
            if existing != metadata:
                raise RuntimeError(f"conflicting completed checkpoint: {destination}")
            if _checkpoint_payloads_match_live(
                destination,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
            ):
                return destination
        # The marker is unreadable or proves this is the same deterministic
        # epoch but one payload is invalid. Preserve it outside the scanner's
        # namespace and rebuild atomically; silently accepting it would break a
        # later exact-resume attempt.
        if staging.exists():
            raise RuntimeError(
                f"restart-scoped staging directory already exists: {staging}"
            )
        quarantine: Path = _checkpoint_quarantine_path(output_dir, metadata.epoch)
        if quarantine.exists():
            raise RuntimeError(f"checkpoint quarantine already exists: {quarantine}")
        os.replace(destination, quarantine)
    elif staging.exists():
        raise RuntimeError(
            f"restart-scoped staging directory already exists: {staging}"
        )
    staging.mkdir(parents=True)
    accelerator_state: Path = staging / "accelerator_state"
    accelerator_state.mkdir()
    # policy.pt is intentionally present because the canonical shared scanner
    # uses it as a non-empty completion invariant.
    torch.save(model.state_dict(), staging / "policy.pt")
    torch.save(training_state, accelerator_state / "training_state.pt")
    metadata_payload: dict[str, JsonValue] = metadata.payload()
    metadata_payload["optimizer_state_parameter_ids"] = list(optimizer_state_ids)
    metadata_payload["payload_sha256"] = {
        relative_path: _sha256_file(staging / relative_path)
        for relative_path in CHECKPOINT_PAYLOAD_PATHS
    }
    atomic_write_json(staging / "checkpoint.json", metadata_payload)
    os.replace(staging, destination)
    return destination


def load_checkpoint_metadata(checkpoint_dir: Path) -> CheckpointMetadata:
    """Parse and validate checkpoint metadata.

    Args:
        checkpoint_dir (Path): Complete epoch directory.

    Returns:
        CheckpointMetadata: Validated state.

    Raises:
        RuntimeError: Metadata is absent, malformed, or unsupported.
    """
    path: Path = checkpoint_dir / "checkpoint.json"
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError("checkpoint root is not an object")
        raw_world_size: object = raw["world_size"]
        if isinstance(raw_world_size, bool) or not isinstance(raw_world_size, int):
            raise TypeError("checkpoint world_size must be an integer")
        raw_optimizer_updates: object = raw["optimizer_updates"]
        if isinstance(raw_optimizer_updates, bool) or not isinstance(
            raw_optimizer_updates, int
        ):
            raise TypeError("checkpoint optimizer_updates must be an integer")
        best_validation_ap, best_ap_epoch = _parse_best_ap_selection(
            raw.get("best_validation_ap"),
            raw.get("best_ap_epoch"),
        )
        metadata: CheckpointMetadata = CheckpointMetadata(
            route=str(raw["route"]),
            stage=int(raw["stage"]),
            epoch=int(raw["epoch"]),
            run_contract_digest=str(raw["run_contract_digest"]),
            m40_manifest_digest=str(raw["m40_manifest_digest"]),
            label_contract_digest=str(raw["label_contract_digest"]),
            cache_contract_digests=tuple(
                cast(list[str], raw["cache_contract_digests"])
            ),
            best_validation_loss=float(raw["best_validation_loss"]),
            best_epoch=int(raw["best_epoch"]),
            patience_count=int(raw["patience_count"]),
            wandb_run_id=cast(str | None, raw.get("wandb_run_id")),
            sampler_epoch=int(raw["sampler_epoch"]),
            optimizer_updates=raw_optimizer_updates,
            world_size=raw_world_size,
            best_validation_ap=best_validation_ap,
            best_ap_epoch=best_ap_epoch,
            schema_version=int(raw["schema_version"]),
            run_schema_version=str(raw["run_schema_version"]),
            resumable=bool(raw["resumable"]),
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f"invalid checkpoint metadata: {path}") from error
    return metadata


def load_canonical_policy_state(checkpoint_dir: Path) -> dict[str, torch.Tensor]:
    """Load policy tensors with activation-wrapper prefixes removed.

    NaFlex training wraps selected blocks with PyTorch activation checkpointing
    before epoch snapshots are written.  Current PyTorch releases generally
    preserve transparent state-dict names, but older or future wrapper
    implementations may expose ``_checkpoint_wrapped_module`` path segments.
    Promotion, deployment export, and visualization must all interpret those
    checkpoints identically.

    Args:
        checkpoint_dir (Path): Complete checkpoint directory containing
            ``policy.pt``.

    Returns:
        dict[str, torch.Tensor]: Tensor mapping with wrapper-only path segments
        removed.

    Raises:
        RuntimeError: The policy is unreadable, is not a string-to-tensor
            mapping, or canonicalization creates a duplicate tensor name.
    """
    try:
        raw: object = torch.load(
            checkpoint_dir / "policy.pt",
            map_location="cpu",
            weights_only=True,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            f"cannot load checkpoint policy: {checkpoint_dir}"
        ) from error
    if not isinstance(raw, dict):
        raise RuntimeError("checkpoint policy is not a state mapping")
    source: dict[str, torch.Tensor] = {}
    for raw_name, raw_tensor in raw.items():
        if not isinstance(raw_name, str) or not isinstance(raw_tensor, torch.Tensor):
            raise RuntimeError("checkpoint policy must map strings to tensors")
        # A wrapper may appear at any nested block boundary.  Removing the
        # implementation-only segment recovers the underlying module's public
        # state-dict path without changing any semantic module component.
        name: str = _canonical_state_name(raw_name)
        if name in source:
            raise RuntimeError(f"duplicate canonical checkpoint tensor: {name}")
        source[name] = raw_tensor
    return source


def load_epoch_checkpoint(
    checkpoint_dir: Path,
    *,
    expected: CheckpointMetadata,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    rank: int,
    device: torch.device,
    updates_per_epoch: int | None = None,
) -> CheckpointMetadata:
    """Restore one exact same-stage checkpoint and the calling rank's RNG.

    Dynamic fields such as epoch/loss/patience may differ from ``expected``;
    immutable provenance fields must match exactly.

    Args:
        checkpoint_dir (Path): Complete epoch directory.
        expected (CheckpointMetadata): Expected immutable contract fields.
        model (torch.nn.Module): Matching stage composition.
        optimizer (torch.optim.Optimizer): Matching stage optimizer.
        scheduler (torch.optim.lr_scheduler.LRScheduler): Matching scheduler.
        rank (int): Calling distributed rank.
        device (torch.device): Calling rank's local CPU or CUDA device.
        updates_per_epoch (int | None): Runtime-derived update count for one
            epoch. Production supplies it; ``None`` is reserved for structural
            checkpoint diagnostics.

    Returns:
        CheckpointMetadata: Restored dynamic training state.

    Raises:
        RuntimeError: Contract, tensors, optimizer, scheduler, or RNG mismatch.
    """
    actual: CheckpointMetadata = verify_checkpoint_payload_integrity(checkpoint_dir)
    immutable_actual: tuple[object, ...] = (
        actual.route,
        actual.stage,
        actual.run_contract_digest,
        actual.m40_manifest_digest,
        actual.label_contract_digest,
        actual.cache_contract_digests,
        actual.world_size,
        actual.run_schema_version,
    )
    immutable_expected: tuple[object, ...] = (
        expected.route,
        expected.stage,
        expected.run_contract_digest,
        expected.m40_manifest_digest,
        expected.label_contract_digest,
        expected.cache_contract_digests,
        expected.world_size,
        expected.run_schema_version,
    )
    if immutable_actual != immutable_expected:
        raise RuntimeError("checkpoint contract does not match this run")
    if not _optimizer_progress_matches_epoch(actual, updates_per_epoch):
        raise RuntimeError("checkpoint optimizer progress does not match its epoch")
    expected_state_parameter_ids: tuple[int, ...] | None = (
        _checkpoint_optimizer_state_parameter_ids(checkpoint_dir)
    )
    if expected_state_parameter_ids is None:
        raise RuntimeError("checkpoint optimizer state parameter IDs are malformed")
    try:
        policy: dict[str, torch.Tensor] = load_canonical_policy_state(checkpoint_dir)
        live_policy: dict[str, torch.Tensor] | None = _policy_state_for_live_model(
            policy, model
        )
        if live_policy is None:
            raise ValueError("checkpoint policy does not match the live stage")
        state: object = torch.load(
            checkpoint_dir / "accelerator_state/training_state.pt",
            map_location="cpu",
            weights_only=False,
        )
        if not isinstance(state, dict):
            raise TypeError("training state is not a mapping")
        if not _training_state_matches_live(
            state,
            world_size=actual.world_size,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            completed_updates=actual.optimizer_updates,
            expected_state_parameter_ids=expected_state_parameter_ids,
        ):
            raise ValueError("checkpoint training state is structurally incomplete")
        # All payloads are validated before mutating live training state.  The
        # canonical policy loader strips activation-checkpoint wrapper segments
        # exactly as the candidate selector does, then maps them back to any
        # private wrapper names exposed by the live model.
        model.load_state_dict(live_policy, strict=True)
        optimizer.load_state_dict(cast(OptimizerState, state["optimizer"]))
        scheduler.load_state_dict(cast(dict[str, object], state["scheduler"]))
        rank_states: Mapping[int, Mapping[str, object]] = cast(
            Mapping[int, Mapping[str, object]], state["rng_by_rank"]
        )
        restore_rng_state(rank_states[rank], device)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        raise RuntimeError(f"cannot restore checkpoint: {checkpoint_dir}") from error
    return actual


def partial_checkpoint_windows(total_windows: int) -> tuple[int, ...]:
    """Return unique incomplete 20-percent optimizer-window boundaries.

    The boundary for fraction ``k / 5`` is ``ceil(total_windows * k / 5)``.
    Tiny epochs can map multiple fractions to the same boundary, and a
    one-window epoch has no resumable intra-epoch boundary.  The completed
    epoch boundary is excluded because the ordinary ``epoch_NNN`` checkpoint
    owns that state.

    Args:
        total_windows (int): Number of optimizer updates in the logical epoch.

    Returns:
        tuple[int, ...]: Strictly increasing next-window cursors.

    Raises:
        ValueError: ``total_windows`` is not a positive integer.
    """
    if (
        isinstance(total_windows, bool)
        or not isinstance(total_windows, int)
        or total_windows <= 0
    ):
        raise ValueError("total_windows must be a positive integer")
    return tuple(
        sorted(
            {
                math.ceil(total_windows * numerator / 5)
                for numerator in range(1, 5)
                if math.ceil(total_windows * numerator / 5) < total_windows
            }
        )
    )


def epoch_window_plan_digest(windows: Sequence[Sequence[int]]) -> str:
    """Hash one complete ordered optimizer-window plan.

    Both window order and sample order inside each window are authenticated.
    This prevents a resumed cursor from silently skipping or replaying samples
    when sampler implementation or input identity changes.

    Args:
        windows (Sequence[Sequence[int]]): Ordered non-empty sample-index windows.

    Returns:
        str: Lowercase SHA-256 digest of compact canonical JSON.

    Raises:
        ValueError: The plan is empty, contains invalid indices, empty windows,
            or repeats a sample index.
    """
    if not windows:
        raise ValueError("epoch window plan cannot be empty")
    canonical: list[list[int]] = []
    seen: set[int] = set()
    for window in windows:
        if not window:
            raise ValueError("epoch window plan cannot contain an empty window")
        canonical_window: list[int] = []
        for index in window:
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ValueError("epoch window indices must be non-negative integers")
            if index in seen:
                raise ValueError("epoch window plan cannot repeat a sample index")
            seen.add(index)
            canonical_window.append(index)
        canonical.append(canonical_window)
    encoded: bytes = json.dumps(
        canonical,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _partial_metadata_from_payload(raw: object) -> PartialCheckpointMetadata:
    """Parse partial-checkpoint metadata from a marker or broadcast payload.

    Args:
        raw (object): Candidate mapping. Marker-only integrity fields may be
            present in addition to semantic metadata.

    Returns:
        PartialCheckpointMetadata: Strictly validated metadata.

    Raises:
        ValueError: Required fields are absent or have invalid types/values.
    """
    if not isinstance(raw, dict):
        raise ValueError("partial checkpoint metadata must be an object")
    payload: dict[object, object] = cast(dict[object, object], raw)
    integer_fields: tuple[str, ...] = (
        "stage",
        "epoch",
        "total_windows",
        "sampler_seed",
        "sampler_epoch",
        "optimizer_updates_before_epoch",
        "world_size",
        "next_optimizer_window",
        "global_optimizer_step",
        "best_epoch",
        "patience_count",
    )
    integers: dict[str, int] = {}
    for field in integer_fields:
        value: object = payload.get(field)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"partial checkpoint {field} must be an integer")
        integers[field] = value
    raw_cache_digests: object = payload.get("cache_contract_digests")
    if not isinstance(raw_cache_digests, list) or any(
        not isinstance(value, str) for value in raw_cache_digests
    ):
        raise ValueError("partial cache digests must be a string list")
    wandb_run_id: object = payload.get("wandb_run_id")
    if wandb_run_id is not None and not isinstance(wandb_run_id, str):
        raise ValueError("partial W&B run ID must be a string or null")
    resumable: object = payload.get("resumable")
    if not isinstance(resumable, bool):
        raise ValueError("partial resumable marker must be boolean")
    string_fields: tuple[str, ...] = (
        "route",
        "run_contract_digest",
        "m40_manifest_digest",
        "label_contract_digest",
        "epoch_window_plan_digest",
        "run_schema_version",
        "prefix_metrics_digest",
        "schema_version",
    )
    if any(not isinstance(payload.get(field), str) for field in string_fields):
        raise ValueError("partial checkpoint string fields are malformed")
    raw_best_validation_loss: object = payload.get("best_validation_loss")
    if isinstance(raw_best_validation_loss, bool) or not isinstance(
        raw_best_validation_loss, (int, float)
    ):
        raise ValueError("partial best validation loss must be numeric")
    best_validation_ap, best_ap_epoch = _parse_best_ap_selection(
        payload.get("best_validation_ap"),
        payload.get("best_ap_epoch"),
    )
    try:
        identity: PartialCheckpointIdentity = PartialCheckpointIdentity(
            route=cast(str, payload["route"]),
            stage=integers["stage"],
            run_contract_digest=cast(str, payload["run_contract_digest"]),
            m40_manifest_digest=cast(str, payload["m40_manifest_digest"]),
            label_contract_digest=cast(str, payload["label_contract_digest"]),
            cache_contract_digests=tuple(raw_cache_digests),
            epoch=integers["epoch"],
            total_windows=integers["total_windows"],
            epoch_window_plan_digest=cast(str, payload["epoch_window_plan_digest"]),
            sampler_seed=integers["sampler_seed"],
            sampler_epoch=integers["sampler_epoch"],
            optimizer_updates_before_epoch=integers["optimizer_updates_before_epoch"],
            world_size=integers["world_size"],
            run_schema_version=cast(str, payload["run_schema_version"]),
        )
        return PartialCheckpointMetadata(
            identity=identity,
            next_optimizer_window=integers["next_optimizer_window"],
            global_optimizer_step=integers["global_optimizer_step"],
            prefix_metrics_digest=cast(str, payload["prefix_metrics_digest"]),
            best_validation_loss=float(raw_best_validation_loss),
            best_epoch=integers["best_epoch"],
            patience_count=integers["patience_count"],
            wandb_run_id=cast(str | None, wandb_run_id),
            best_validation_ap=best_validation_ap,
            best_ap_epoch=best_ap_epoch,
            schema_version=cast(str, payload["schema_version"]),
            resumable=resumable,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("invalid partial checkpoint metadata") from error


def load_partial_checkpoint_metadata(
    checkpoint_dir: Path,
) -> PartialCheckpointMetadata:
    """Load and validate one partial checkpoint marker.

    Args:
        checkpoint_dir (Path): Published partial checkpoint directory.

    Returns:
        PartialCheckpointMetadata: Validated semantic metadata.

    Raises:
        RuntimeError: The marker is missing, malformed, or mismatches its path.
    """
    marker_path: Path = checkpoint_dir / PARTIAL_CHECKPOINT_MARKER
    try:
        raw: object = json.loads(marker_path.read_text(encoding="utf-8"))
        metadata: PartialCheckpointMetadata = _partial_metadata_from_payload(raw)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"invalid partial checkpoint metadata: {marker_path}"
        ) from error
    if checkpoint_dir.name != metadata.checkpoint_name:
        raise RuntimeError(
            "partial checkpoint directory does not match marker cursor: "
            f"expected {metadata.checkpoint_name}, got {checkpoint_dir.name}"
        )
    return metadata


def _partial_payload_hashes_match(checkpoint_dir: Path) -> bool:
    """Return whether a partial marker authenticates both state payloads.

    Args:
        checkpoint_dir (Path): Candidate published partial directory.

    Returns:
        bool: True only when every declared payload byte matches.
    """
    try:
        raw: object = json.loads(
            (checkpoint_dir / PARTIAL_CHECKPOINT_MARKER).read_text(encoding="utf-8")
        )
        if not isinstance(raw, dict):
            return False
        payload_hashes: object = raw.get("payload_sha256")
        if not isinstance(payload_hashes, dict) or set(payload_hashes) != set(
            CHECKPOINT_PAYLOAD_PATHS
        ):
            return False
        for relative_path in CHECKPOINT_PAYLOAD_PATHS:
            expected: object = payload_hashes.get(relative_path)
            if (
                not isinstance(expected, str)
                or not _is_sha256(expected)
                or _sha256_file(checkpoint_dir / relative_path) != expected
            ):
                return False
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return False
    return True


def _partial_metrics_by_rank(
    raw: object,
    *,
    world_size: int,
) -> dict[int, PartialEpochMetrics] | None:
    """Parse a complete rank-indexed metric-prefix mapping.

    Args:
        raw (object): Candidate serialized mapping.
        world_size (int): Required number of rank entries.

    Returns:
        dict[int, PartialEpochMetrics] | None: Parsed metrics or ``None``.
    """
    if not isinstance(raw, dict):
        return None
    mapping: dict[object, object] = cast(dict[object, object], raw)
    if any(isinstance(rank, bool) or not isinstance(rank, int) for rank in mapping):
        return None
    if set(mapping) != set(range(world_size)):
        return None
    try:
        return {
            cast(int, rank): PartialEpochMetrics.from_payload(payload)
            for rank, payload in mapping.items()
        }
    except ValueError:
        return None


def verify_partial_checkpoint_payload_integrity(
    checkpoint_dir: Path,
) -> PartialCheckpointMetadata:
    """Authenticate a published partial marker and its exact payload bytes.

    Args:
        checkpoint_dir (Path): Published partial checkpoint directory.

    Returns:
        PartialCheckpointMetadata: Authenticated metadata.

    Raises:
        RuntimeError: Metadata, path, or payload digests are invalid.
    """
    metadata: PartialCheckpointMetadata = load_partial_checkpoint_metadata(
        checkpoint_dir
    )
    if not _partial_payload_hashes_match(checkpoint_dir):
        raise RuntimeError(
            f"partial checkpoint payload digest mismatch: {checkpoint_dir}"
        )
    return metadata


def _partial_checkpoint_payloads_match_live(
    checkpoint_dir: Path,
    *,
    expected_identity: PartialCheckpointIdentity,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
) -> bool:
    """Return whether a partial snapshot can resume the supplied live stage.

    Args:
        checkpoint_dir (Path): Candidate published partial directory.
        expected_identity (PartialCheckpointIdentity): Exact run/epoch/plan identity.
        model (torch.nn.Module): Live stage composition.
        optimizer (torch.optim.Optimizer): Live stage optimizer.
        scheduler (torch.optim.lr_scheduler.LRScheduler): Live scheduler.
        device (torch.device): Rank-local RNG target.

    Returns:
        bool: True only for a complete, compatible continuation.
    """
    try:
        metadata: PartialCheckpointMetadata = (
            verify_partial_checkpoint_payload_integrity(checkpoint_dir)
        )
        if metadata.identity != expected_identity:
            return False
        raw_marker: object = json.loads(
            (checkpoint_dir / PARTIAL_CHECKPOINT_MARKER).read_text(encoding="utf-8")
        )
        if not isinstance(raw_marker, dict):
            return False
        expected_state_ids_raw: object = raw_marker.get("optimizer_state_parameter_ids")
        if not isinstance(expected_state_ids_raw, list) or any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in expected_state_ids_raw
        ):
            return False
        expected_state_ids: tuple[int, ...] = tuple(expected_state_ids_raw)
        if expected_state_ids != tuple(sorted(set(expected_state_ids))):
            return False
        policy: dict[str, torch.Tensor] = load_canonical_policy_state(checkpoint_dir)
        if not _policy_matches_live_model(policy, model):
            return False
        raw_state: object = torch.load(
            checkpoint_dir / "accelerator_state/training_state.pt",
            map_location="cpu",
            weights_only=False,
        )
        if not isinstance(raw_state, dict) or set(raw_state) != {
            "optimizer",
            "scheduler",
            "rng_by_rank",
            "prefix_metrics_by_rank",
        }:
            return False
        if not _training_state_matches_live(
            raw_state,
            world_size=metadata.identity.world_size,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            completed_updates=metadata.global_optimizer_step,
            expected_state_parameter_ids=expected_state_ids,
        ):
            return False
        metrics_by_rank: dict[int, PartialEpochMetrics] | None = (
            _partial_metrics_by_rank(
                raw_state.get("prefix_metrics_by_rank"),
                world_size=metadata.identity.world_size,
            )
        )
        if metrics_by_rank is None:
            return False
        if (
            partial_prefix_metrics_digest(metrics_by_rank)
            != metadata.prefix_metrics_digest
        ):
            return False
    except Exception:
        return False
    return True


def _partial_staging_path(
    output_dir: Path,
    metadata: PartialCheckpointMetadata,
) -> Path:
    """Return a restart-scoped incomplete partial-checkpoint path.

    Args:
        output_dir (Path): Stage output directory.
        metadata (PartialCheckpointMetadata): Cursor being staged.

    Returns:
        Path: Hidden directory ignored by every published scanner.
    """
    restart_count: str = os.environ.get("SLURM_RESTART_COUNT", "0")
    job_id: str = os.environ.get("SLURM_JOB_ID", "local")
    return output_dir / (
        f".{metadata.checkpoint_name}.{job_id}.{restart_count}.incomplete"
    )


def _partial_quarantine_path(
    output_dir: Path,
    metadata: PartialCheckpointMetadata,
) -> Path:
    """Return a restart-scoped quarantine path for a corrupt collision.

    Args:
        output_dir (Path): Stage output directory.
        metadata (PartialCheckpointMetadata): Cursor being replaced.

    Returns:
        Path: Hidden diagnostic directory ignored by scanners.
    """
    restart_count: str = os.environ.get("SLURM_RESTART_COUNT", "0")
    job_id: str = os.environ.get("SLURM_JOB_ID", "local")
    return output_dir / f".{metadata.checkpoint_name}.{job_id}.{restart_count}.corrupt"


def _remove_other_partial_checkpoints(output_dir: Path, *, keep: Path) -> None:
    """Retire older published partials after a newer one is durable.

    Args:
        output_dir (Path): Stage checkpoint directory.
        keep (Path): Newly published partial that must remain.

    Returns:
        None.
    """
    for candidate in output_dir.iterdir():
        if (
            candidate != keep
            and candidate.is_dir()
            and _PARTIAL_CHECKPOINT_PATTERN.fullmatch(candidate.name) is not None
        ):
            shutil.rmtree(candidate)


def save_partial_checkpoint(
    output_dir: Path,
    *,
    metadata: PartialCheckpointMetadata,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    rng_by_rank: Mapping[int, Mapping[str, object]],
    prefix_metrics_by_rank: Mapping[int, PartialEpochMetrics],
) -> Path:
    """Atomically publish one exact intra-epoch continuation snapshot.

    The new directory is renamed into place before older partials are retired,
    so an interruption during publication cannot erase the last valid cursor.

    Args:
        output_dir (Path): Stage checkpoint parent.
        metadata (PartialCheckpointMetadata): Run identity and next-window cursor.
        model (torch.nn.Module): Live stage composition after its optimizer step.
        optimizer (torch.optim.Optimizer): AdamW state after the completed window.
        scheduler (torch.optim.lr_scheduler.LRScheduler): Matching schedule state.
        device (torch.device): Rank-local device used for isolated RNG validation.
        rng_by_rank (Mapping[int, Mapping[str, object]]): Complete per-rank RNG map.
        prefix_metrics_by_rank (Mapping[int, PartialEpochMetrics]): Exact per-rank
            metric prefixes through the completed window.

    Returns:
        Path: Published ``partial_epoch_NNN_window_NNNNNN`` directory.

    Raises:
        RuntimeError: A conflicting valid checkpoint or staging path exists.
        ValueError: Dynamic state is incomplete or inconsistent with metadata.
    """
    metrics: dict[int, PartialEpochMetrics] = dict(prefix_metrics_by_rank)
    if set(metrics) != set(range(metadata.identity.world_size)):
        raise ValueError("partial metric prefixes must cover every rank exactly once")
    if partial_prefix_metrics_digest(metrics) != metadata.prefix_metrics_digest:
        raise ValueError("partial metric prefix digest does not match metadata")
    training_state: dict[str, object] = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng_by_rank": dict(rng_by_rank),
        "prefix_metrics_by_rank": {
            rank: prefix.payload() for rank, prefix in metrics.items()
        },
    }
    if not _training_state_matches_live(
        training_state,
        world_size=metadata.identity.world_size,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        completed_updates=metadata.global_optimizer_step,
    ):
        raise ValueError(
            "partial checkpoint lacks complete optimizer, scheduler, or rank RNG state"
        )
    optimizer_state_ids: tuple[int, ...] | None = _optimizer_state_parameter_ids(
        training_state["optimizer"]
    )
    if optimizer_state_ids is None:
        raise ValueError("partial optimizer state parameter IDs are malformed")

    output_dir.mkdir(parents=True, exist_ok=True)
    staging: Path = _partial_staging_path(output_dir, metadata)
    destination: Path = output_dir / metadata.checkpoint_name
    if destination.exists():
        try:
            existing: PartialCheckpointMetadata = (
                verify_partial_checkpoint_payload_integrity(destination)
            )
        except RuntimeError:
            existing = metadata
        else:
            if existing != metadata:
                raise RuntimeError(f"conflicting partial checkpoint: {destination}")
            if _partial_checkpoint_payloads_match_live(
                destination,
                expected_identity=metadata.identity,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
            ):
                _remove_other_partial_checkpoints(output_dir, keep=destination)
                return destination
        if staging.exists():
            raise RuntimeError(f"partial staging directory already exists: {staging}")
        quarantine: Path = _partial_quarantine_path(output_dir, metadata)
        if quarantine.exists():
            raise RuntimeError(f"partial quarantine already exists: {quarantine}")
        os.replace(destination, quarantine)
    elif staging.exists():
        raise RuntimeError(f"partial staging directory already exists: {staging}")

    staging.mkdir(parents=True)
    accelerator_state: Path = staging / "accelerator_state"
    accelerator_state.mkdir()
    torch.save(model.state_dict(), staging / "policy.pt")
    torch.save(training_state, accelerator_state / "training_state.pt")
    marker: dict[str, JsonValue] = metadata.payload()
    marker["optimizer_state_parameter_ids"] = list(optimizer_state_ids)
    marker["payload_sha256"] = {
        relative_path: _sha256_file(staging / relative_path)
        for relative_path in CHECKPOINT_PAYLOAD_PATHS
    }
    atomic_write_json(staging / PARTIAL_CHECKPOINT_MARKER, marker)
    os.replace(staging, destination)
    _remove_other_partial_checkpoints(output_dir, keep=destination)
    return destination


def select_latest_partial_checkpoint(
    output_dir: Path,
    *,
    expected_identity: PartialCheckpointIdentity,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
) -> PartialCheckpointSelection | None:
    """Select the newest valid compatible partial without mutating live state.

    This function is intended to run on rank zero.  Its small JSON-safe result
    can be broadcast to peers, which then resolve the basename beneath their
    shared output directory and restore their own rank-local RNG stream.

    Args:
        output_dir (Path): Stage checkpoint parent.
        expected_identity (PartialCheckpointIdentity): Exact current epoch plan.
        model (torch.nn.Module): Live stage composition.
        optimizer (torch.optim.Optimizer): Live stage optimizer topology.
        scheduler (torch.optim.lr_scheduler.LRScheduler): Live schedule topology.
        device (torch.device): Rank-zero RNG device.

    Returns:
        PartialCheckpointSelection | None: Newest valid match, if one exists.
    """
    if not output_dir.exists():
        return None
    candidates: list[tuple[int, int, Path]] = []
    for candidate in output_dir.iterdir():
        match: re.Match[str] | None = _PARTIAL_CHECKPOINT_PATTERN.fullmatch(
            candidate.name
        )
        if candidate.is_dir() and match is not None:
            candidates.append(
                (int(match.group("epoch")), int(match.group("window")), candidate)
            )
    for _epoch, _window, candidate in sorted(candidates, reverse=True):
        if _partial_checkpoint_payloads_match_live(
            candidate,
            expected_identity=expected_identity,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        ):
            metadata: PartialCheckpointMetadata = load_partial_checkpoint_metadata(
                candidate
            )
            return PartialCheckpointSelection(candidate.name, metadata)
    return None


def load_partial_checkpoint(
    checkpoint_dir: Path,
    *,
    expected_identity: PartialCheckpointIdentity,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    rank: int,
    device: torch.device,
) -> PartialCheckpointResume:
    """Restore an exact intra-epoch continuation and rank-local RNG last.

    Args:
        checkpoint_dir (Path): Published partial checkpoint directory.
        expected_identity (PartialCheckpointIdentity): Exact run/epoch/plan identity.
        model (torch.nn.Module): Matching live stage composition.
        optimizer (torch.optim.Optimizer): Matching AdamW instance.
        scheduler (torch.optim.lr_scheduler.LRScheduler): Matching scheduler.
        rank (int): Calling distributed rank.
        device (torch.device): Calling rank's CPU or CUDA RNG device.

    Returns:
        PartialCheckpointResume: Cursor metadata and this rank's metric prefix.

    Raises:
        RuntimeError: Identity, payload, topology, or rank state is invalid.
    """
    actual: PartialCheckpointMetadata = verify_partial_checkpoint_payload_integrity(
        checkpoint_dir
    )
    if actual.identity != expected_identity:
        raise RuntimeError("partial checkpoint identity does not match this run")
    try:
        raw_marker: object = json.loads(
            (checkpoint_dir / PARTIAL_CHECKPOINT_MARKER).read_text(encoding="utf-8")
        )
        if not isinstance(raw_marker, dict):
            raise TypeError("partial marker is not a mapping")
        raw_ids: object = raw_marker.get("optimizer_state_parameter_ids")
        if not isinstance(raw_ids, list) or any(
            isinstance(value, bool) or not isinstance(value, int) for value in raw_ids
        ):
            raise TypeError("partial optimizer state IDs are malformed")
        expected_state_ids: tuple[int, ...] = tuple(raw_ids)
        if expected_state_ids != tuple(sorted(set(expected_state_ids))):
            raise ValueError("partial optimizer state IDs are not canonical")
        policy: dict[str, torch.Tensor] = load_canonical_policy_state(checkpoint_dir)
        live_policy: dict[str, torch.Tensor] | None = _policy_state_for_live_model(
            policy, model
        )
        if live_policy is None:
            raise ValueError("partial policy does not match the live stage")
        raw_state: object = torch.load(
            checkpoint_dir / "accelerator_state/training_state.pt",
            map_location="cpu",
            weights_only=False,
        )
        if not isinstance(raw_state, dict) or set(raw_state) != {
            "optimizer",
            "scheduler",
            "rng_by_rank",
            "prefix_metrics_by_rank",
        }:
            raise TypeError("partial training state is malformed")
        if not _training_state_matches_live(
            raw_state,
            world_size=actual.identity.world_size,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            completed_updates=actual.global_optimizer_step,
            expected_state_parameter_ids=expected_state_ids,
        ):
            raise ValueError("partial training state is structurally incomplete")
        metrics_by_rank: dict[int, PartialEpochMetrics] | None = (
            _partial_metrics_by_rank(
                raw_state.get("prefix_metrics_by_rank"),
                world_size=actual.identity.world_size,
            )
        )
        if metrics_by_rank is None or (
            partial_prefix_metrics_digest(metrics_by_rank)
            != actual.prefix_metrics_digest
        ):
            raise ValueError("partial metric prefixes are incomplete or corrupt")
        if rank not in metrics_by_rank:
            raise ValueError("partial checkpoint lacks this rank's metric prefix")
        rng_by_rank: Mapping[int, Mapping[str, object]] = cast(
            Mapping[int, Mapping[str, object]], raw_state["rng_by_rank"]
        )
        resume: PartialCheckpointResume = PartialCheckpointResume(
            metadata=actual,
            prefix_metrics=metrics_by_rank[rank],
        )

        # Validate every payload before mutating live state, and restore RNG as
        # the final operation so loading cannot consume the resumed stream.
        model.load_state_dict(live_policy, strict=True)
        optimizer.load_state_dict(cast(OptimizerState, raw_state["optimizer"]))
        scheduler.load_state_dict(cast(dict[str, object], raw_state["scheduler"]))
        restore_rng_state(rng_by_rank[rank], device)
        return resume
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        raise RuntimeError(
            f"cannot restore partial checkpoint: {checkpoint_dir}"
        ) from error


def remove_partial_checkpoints(
    output_dir: Path,
    *,
    epoch: int | None = None,
) -> tuple[Path, ...]:
    """Remove published partials after their full epoch is durable.

    Hidden incomplete/quarantine directories are deliberately retained for
    diagnosis and are never mistaken for published state.

    Args:
        output_dir (Path): Stage checkpoint parent.
        epoch (int | None): Optional logical epoch filter.

    Returns:
        tuple[Path, ...]: Removed published paths in lexical order.

    Raises:
        ValueError: ``epoch`` is not positive when supplied.
    """
    if epoch is not None and (
        isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= 0
    ):
        raise ValueError("partial cleanup epoch must be positive")
    if not output_dir.exists():
        return ()
    removed: list[Path] = []
    for candidate in sorted(output_dir.iterdir()):
        match: re.Match[str] | None = _PARTIAL_CHECKPOINT_PATTERN.fullmatch(
            candidate.name
        )
        if (
            candidate.is_dir()
            and match is not None
            and (epoch is None or int(match.group("epoch")) == epoch)
        ):
            shutil.rmtree(candidate)
            removed.append(candidate)
    return tuple(removed)
