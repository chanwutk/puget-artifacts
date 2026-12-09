# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Minimal immutable checkpoints for one-epoch M4.9.4 training jobs."""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, cast, Mapping

import torch
import torch.distributed as dist
from m491.artifact import file_sha256, load_authenticated_json, publish_json

from .plan import SHA256_PATTERN, TrainingPlan

SCHEMA_VERSION: str = "m4.9.4-supervised-train-checkpoint-v1"
POLICY_NAME: str = "policy.pt"
TRAINING_STATE_NAME: str = "accelerator_state/training_state.pt"


@dataclass(frozen=True, slots=True)
class CheckpointIdentity:
    """Immutable provenance and progress carried by every checkpoint.

    Attributes:
        training_plan_sha256 (str): Exact all-stage training plan identity.
        stage (int): One-based training stage.
        epoch (int): Completed epoch, where zero is the initialized handoff.
        sampler_epoch (int): Next deterministic sampler epoch.
        optimizer_updates (int): Completed stage-local optimizer updates.
        updates_per_epoch (int): Frozen number of updates in one logical epoch.
        world_size (int): Exact number of rank-local RNG streams.
        predecessor_selection_sha256 (str | None): Prior stage AP selection.
    """

    training_plan_sha256: str
    stage: int
    epoch: int
    sampler_epoch: int
    optimizer_updates: int
    updates_per_epoch: int
    world_size: int
    predecessor_selection_sha256: str | None

    def __post_init__(self) -> None:
        """Validate semantic progress and immutable digests.

        Raises:
            ValueError: A digest, stage, or counter is invalid.
        """
        if SHA256_PATTERN.fullmatch(self.training_plan_sha256) is None:
            raise ValueError("checkpoint plan digest is malformed")
        predecessor: str | None = self.predecessor_selection_sha256
        if predecessor is not None and SHA256_PATTERN.fullmatch(predecessor) is None:
            raise ValueError("predecessor selection digest is malformed")
        if isinstance(self.stage, bool) or self.stage not in {1, 2, 3}:
            raise ValueError("checkpoint stage must be one, two, or three")
        counters: tuple[int, ...] = (
            self.epoch,
            self.sampler_epoch,
            self.optimizer_updates,
        )
        if any(isinstance(value, bool) or value < 0 for value in counters):
            raise ValueError("checkpoint progress counters must be non-negative")
        if self.sampler_epoch != self.epoch + 1:
            raise ValueError("sampler_epoch must name the next epoch")
        if self.updates_per_epoch <= 0 or self.world_size <= 0:
            raise ValueError("updates_per_epoch and world_size must be positive")
        if self.optimizer_updates != self.epoch * self.updates_per_epoch:
            raise ValueError("optimizer update count differs from completed epochs")
        if self.stage == 1 and predecessor is not None:
            raise ValueError("stage one cannot bind a predecessor selection")
        if self.stage > 1 and predecessor is None:
            raise ValueError("later stages require a predecessor selection")


def checkpoint_dir(output_root: Path, stage: int, epoch: int) -> Path:
    """Resolve the canonical directory for one completed epoch.

    Args:
        output_root (Path): All-stage output root.
        stage (int): One-based stage.
        epoch (int): Non-negative completed epoch.

    Returns:
        Path: ``stageN/epoch_NNN`` path.
    """
    return output_root / f"stage{stage}" / f"epoch_{epoch:03d}"


def latest_stage_checkpoint(
    output_root: Path, *, plan: TrainingPlan, stage: int
) -> Path | None:
    """Find the newest atomically published checkpoint and authenticate it.

    Args:
        output_root (Path): All-stage checkpoint root.
        plan (TrainingPlan): Expected immutable training plan.
        stage (int): Expected one-based stage.

    Returns:
        Path | None: Latest complete checkpoint, or None for a fresh stage.

    Raises:
        RuntimeError: A published checkpoint has conflicting provenance or bytes.
    """
    from m242.checkpoint import select_latest_checkpoint_dir

    selected: Path | None = select_latest_checkpoint_dir(
        output_root / f"stage{stage}",
        directory_pattern=re.compile(r"epoch_(\d{3})"),
        structural_validator=lambda path: (path / "checkpoint.json").is_file(),
    )
    if selected is not None:
        epoch: int = int(selected.name.removeprefix("epoch_"))
        marker: dict[str, Any] = verify_checkpoint_payload_integrity(
            selected,
            expected_plan_sha256=plan.plan_sha256,
            expected_stage=stage,
            expected_epoch=epoch,
        )
        if (
            marker.get("resumable") is not True
            or marker.get("world_size") != plan.world_size
            or epoch > plan.recipe.max_epochs
        ):
            raise RuntimeError("latest checkpoint resume contract differs")
    return selected


def _marker_payload(identity: CheckpointIdentity) -> dict[str, object]:
    """Build marker fields that precede payload hashes.

    Args:
        identity (CheckpointIdentity): Semantic checkpoint identity.

    Returns:
        dict[str, object]: JSON-compatible marker prefix.
    """
    payload: dict[str, object] = cast(dict[str, object], asdict(identity))
    payload["schema_version"] = SCHEMA_VERSION
    payload["resumable"] = True
    return payload


def verify_checkpoint_payload_integrity(
    path: Path,
    *,
    expected_plan_sha256: str,
    expected_stage: int,
    expected_epoch: int,
) -> dict[str, Any]:
    """Authenticate a completion marker and both checkpoint payloads.

    Args:
        path (Path): Published ``epoch_NNN`` directory.
        expected_plan_sha256 (str): Consumer-bound training plan digest.
        expected_stage (int): Consumer-bound stage.
        expected_epoch (int): Consumer-bound epoch.

    Returns:
        dict[str, Any]: Authenticated heterogeneous marker fields.

    Raises:
        RuntimeError: Marker provenance, path, or payload identity differs.
    """
    try:
        marker: dict[str, Any] = load_authenticated_json(path / "checkpoint.json")
        if marker.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("checkpoint schema differs")
        if marker.get("training_plan_sha256") != expected_plan_sha256:
            raise ValueError("checkpoint plan differs")
        if (
            marker.get("stage") != expected_stage
            or marker.get("epoch") != expected_epoch
        ):
            raise ValueError("checkpoint progress differs")
        if path.name != f"epoch_{expected_epoch:03d}":
            raise ValueError("checkpoint directory name differs")
        hashes: object = marker.get("payload_sha256")
        if not isinstance(hashes, dict) or set(hashes) != {
            POLICY_NAME,
            TRAINING_STATE_NAME,
        }:
            raise ValueError("checkpoint payload hash set differs")
        for relative in (POLICY_NAME, TRAINING_STATE_NAME):
            expected_hash: object = hashes[relative]
            if not isinstance(expected_hash, str):
                raise ValueError("checkpoint payload digest is malformed")
            if file_sha256(path / relative) != expected_hash:
                raise ValueError(f"checkpoint payload differs: {relative}")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"invalid checkpoint: {path}") from error
    return marker


def load_checkpoint_policy(path: Path) -> dict[str, torch.Tensor]:
    """Load canonical stage-module tensors from one policy payload.

    Args:
        path (Path): Checkpoint directory containing ``policy.pt``.

    Returns:
        dict[str, torch.Tensor]: Canonical unwrapped stage-module state.

    Raises:
        RuntimeError: The payload is unreadable or not a unique tensor mapping.
    """
    try:
        raw_policy: object = torch.load(
            path / POLICY_NAME, map_location="cpu", weights_only=True
        )
        if not isinstance(raw_policy, dict):
            raise TypeError("policy is not a mapping")
        policy: dict[str, torch.Tensor] = {}
        for raw_name, raw_tensor in raw_policy.items():
            if not isinstance(raw_name, str) or not isinstance(
                raw_tensor, torch.Tensor
            ):
                raise TypeError("policy must map names to tensors")
            name: str = raw_name.replace("._checkpoint_wrapped_module", "")
            if name in policy:
                raise ValueError("canonical policy has duplicate names")
            policy[name] = raw_tensor
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise RuntimeError(f"cannot load checkpoint policy: {path}") from error
    return policy


def save_epoch_checkpoint(
    output_root: Path,
    *,
    identity: CheckpointIdentity,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    rng_by_rank: Mapping[int, Mapping[str, object]],
) -> Path:
    """Atomically publish policy, optimizer/scheduler, and all-rank RNG.

    Args:
        output_root (Path): All-stage output root.
        identity (CheckpointIdentity): Immutable provenance and progress.
        model (torch.nn.Module): Unwrapped stage composition.
        optimizer (torch.optim.Optimizer): Stage-local optimizer.
        scheduler (torch.optim.lr_scheduler.LRScheduler): Fixed-horizon scheduler.
        rng_by_rank (Mapping[int, Mapping[str, object]]): Complete rank RNG states.

    Returns:
        Path: Authenticated completed checkpoint.

    Raises:
        RuntimeError: A conflicting destination or staging directory exists.
        ValueError: Rank RNG coverage or retry-attempt identity is invalid.
    """
    if set(rng_by_rank) != set(range(identity.world_size)):
        raise ValueError("checkpoint requires one RNG state per rank")
    destination: Path = checkpoint_dir(output_root, identity.stage, identity.epoch)
    if destination.exists():
        verify_checkpoint_payload_integrity(
            destination,
            expected_plan_sha256=identity.training_plan_sha256,
            expected_stage=identity.stage,
            expected_epoch=identity.epoch,
        )
        existing: dict[str, Any] = load_authenticated_json(
            destination / "checkpoint.json"
        )
        expected_fields: dict[str, object] = _marker_payload(identity)
        if any(existing.get(key) != value for key, value in expected_fields.items()):
            raise RuntimeError(f"conflicting completed checkpoint: {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    restart: str = os.environ.get("SLURM_RESTART_COUNT", "0")
    job: str = os.environ.get("SLURM_JOB_ID", "local")
    retry_attempt: str | None = os.environ.get("STOVE_RETRY_ATTEMPT")
    if (
        retry_attempt is not None
        and re.fullmatch(r"0|[1-9][0-9]*", retry_attempt) is None
    ):
        raise ValueError("STOVE_RETRY_ATTEMPT must be a non-negative integer")
    retry_suffix: str = "" if retry_attempt is None else f".retry{retry_attempt}"
    staging: Path = destination.parent / (
        f".{destination.name}.{job}.{restart}{retry_suffix}.incomplete"
    )
    if staging.exists():
        raise RuntimeError(f"checkpoint staging directory exists: {staging}")
    (staging / "accelerator_state").mkdir(parents=True)
    torch.save(model.state_dict(), staging / POLICY_NAME)
    training_state: dict[str, object] = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng_by_rank": dict(rng_by_rank),
    }
    torch.save(training_state, staging / TRAINING_STATE_NAME)
    marker_payload: dict[str, object] = _marker_payload(identity)
    marker_payload["payload_sha256"] = {
        relative: file_sha256(staging / relative)
        for relative in (POLICY_NAME, TRAINING_STATE_NAME)
    }
    publish_json(staging / "checkpoint.json", marker_payload)
    os.replace(staging, destination)
    return destination


def save_epoch_checkpoint_distributed(
    output_root: Path,
    *,
    identity: CheckpointIdentity,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    rng_by_rank: Mapping[int, Mapping[str, object]],
    rank: int,
    distributed: bool,
) -> Path:
    """Publish on rank zero and propagate success or failure to every rank.

    Args:
        output_root (Path): All-stage output root.
        identity (CheckpointIdentity): Immutable provenance and progress.
        model (torch.nn.Module): Unwrapped stage composition.
        optimizer (torch.optim.Optimizer): Stage-local optimizer.
        scheduler (torch.optim.lr_scheduler.LRScheduler): Fixed-horizon scheduler.
        rng_by_rank (Mapping[int, Mapping[str, object]]): Complete rank RNG states.
        rank (int): Calling global rank.
        distributed (bool): Whether a process group is active.

    Returns:
        Path: Common published checkpoint path.

    Raises:
        RuntimeError: Rank-zero publication fails or distributed state is invalid.
    """
    destination: Path = checkpoint_dir(output_root, identity.stage, identity.epoch)
    if not 0 <= rank < identity.world_size or (not distributed and rank != 0):
        raise RuntimeError("checkpoint publisher rank/topology is invalid")
    failure: str | None = None
    if rank == 0:
        try:
            save_epoch_checkpoint(
                output_root,
                identity=identity,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                rng_by_rank=rng_by_rank,
            )
        except Exception as error:  # noqa: BLE001 - propagate to every rank.
            failure = f"{type(error).__name__}: {error}"
    if distributed:
        if not dist.is_initialized():
            raise RuntimeError("distributed checkpoint publication lacks process group")
        shared: list[str | None] = [failure]
        dist.broadcast_object_list(shared, src=0)
        failure = shared[0]
    if failure is not None:
        raise RuntimeError(f"rank-zero checkpoint publication failed: {failure}")
    return destination


def load_epoch_checkpoint(
    path: Path,
    *,
    plan: TrainingPlan,
    stage: int,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    rank: int,
    device: torch.device,
    restore_rng_state_fn: Callable[[Mapping[str, object], torch.device], None],
) -> dict[str, Any]:
    """Restore an exact same-stage checkpoint after full authentication.

    Args:
        path (Path): Published checkpoint directory.
        plan (TrainingPlan): Authenticated training plan.
        stage (int): Expected stage.
        epoch (int): Expected completed epoch.
        model (torch.nn.Module): Unwrapped stage composition.
        optimizer (torch.optim.Optimizer): Matching stage optimizer.
        scheduler (torch.optim.lr_scheduler.LRScheduler): Matching scheduler.
        rank (int): Calling distributed rank.
        device (torch.device): Rank-local device.
        restore_rng_state_fn (Callable[[Mapping[str, object], torch.device], None]):
            M4.1 RNG restoration function.

    Returns:
        dict[str, Any]: Authenticated checkpoint marker.

    Raises:
        RuntimeError: Tensor or training state cannot be restored exactly.
    """
    marker: dict[str, Any] = verify_checkpoint_payload_integrity(
        path,
        expected_plan_sha256=plan.plan_sha256,
        expected_stage=stage,
        expected_epoch=epoch,
    )
    try:
        policy: dict[str, torch.Tensor] = load_checkpoint_policy(path)
        model.load_state_dict(policy, strict=True)
        raw_state: object = torch.load(
            path / TRAINING_STATE_NAME, map_location="cpu", weights_only=False
        )
        if not isinstance(raw_state, dict):
            raise TypeError("training state is not a mapping")
        state: dict[str, object] = cast(dict[str, object], raw_state)
        optimizer.load_state_dict(cast(dict[str, object], state["optimizer"]))
        scheduler.load_state_dict(cast(dict[str, object], state["scheduler"]))
        rng_by_rank: Mapping[int, Mapping[str, object]] = cast(
            Mapping[int, Mapping[str, object]], state["rng_by_rank"]
        )
        if set(rng_by_rank) != set(range(plan.world_size)) or rank not in rng_by_rank:
            raise ValueError("checkpoint RNG rank coverage differs")
        restore_rng_state_fn(rng_by_rank[rank], device)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        raise RuntimeError(f"cannot restore checkpoint: {path}") from error
    return marker


__all__: list[str] = [
    "CheckpointIdentity",
    "checkpoint_dir",
    "load_checkpoint_policy",
    "load_epoch_checkpoint",
    "latest_stage_checkpoint",
    "save_epoch_checkpoint",
    "save_epoch_checkpoint_distributed",
    "verify_checkpoint_payload_integrity",
]
