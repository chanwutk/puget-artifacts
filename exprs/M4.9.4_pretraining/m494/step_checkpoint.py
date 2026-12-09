# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticate bounded native Trainer checkpoints between immutable epochs."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from m491.artifact import file_sha256, load_authenticated_json, publish_json


@dataclass(frozen=True)
class StepIdentity:
    """Bind native Trainer state to its exact deterministic epoch stream.

    Attributes:
        training_plan_sha256 (str): Frozen training plan.
        stage (int): Active one-based stage.
        epoch (int): Active one-based epoch.
        world_size (int): Required RNG file count.
        updates_per_epoch (int): Exact global optimizer-window count.
        completed_updates_before_epoch (int): Stage updates before this epoch.
        total_planned_updates (int): Fixed full-stage scheduler horizon.
    """

    training_plan_sha256: str
    stage: int
    epoch: int
    world_size: int
    updates_per_epoch: int
    completed_updates_before_epoch: int
    total_planned_updates: int


def publish_step_checkpoint(path: Path, identity: StepIdentity, step: int) -> None:
    """Publish completion only after native weights, moments and all RNG land.

    Args:
        path (Path): Native checkpoint directory.
        identity (StepIdentity): Exact resumed-stream contract.
        step (int): Completed local Trainer optimizer windows.

    Returns:
        None.

    Raises:
        ValueError: A required native state file is absent or a symlink.
    """
    required: tuple[str, ...] = (
        "optimizer.pt",
        "scheduler.pt",
        "trainer_state.json",
        *(
            (f"rng_state_{rank}.pth" for rank in range(identity.world_size))
            if identity.world_size > 1
            else ("rng_state.pth",)
        ),
    )
    if path.is_symlink():
        raise ValueError("native checkpoint root must not be a symlink")
    if not any(
        (path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")
    ):
        raise ValueError("native checkpoint lacks model weights")
    if any(not (path / name).is_file() for name in required):
        raise ValueError("native checkpoint lacks optimizer/scheduler/rank RNG")
    files: tuple[Path, ...] = tuple(
        candidate
        for candidate in path.iterdir()
        if candidate.name != "m494_step.json" and not candidate.name.endswith(".tmp")
    )
    if any(candidate.is_symlink() or not candidate.is_file() for candidate in files):
        raise ValueError("native checkpoint must contain only regular payload files")
    publish_json(
        path / "m494_step.json",
        {
            **asdict(identity),
            "step": step,
            "payload_sha256": {
                candidate.name: file_sha256(candidate) for candidate in files
            },
        },
    )


def latest_step_checkpoint(output_dir: Path, identity: StepIdentity) -> Path | None:
    """Find the latest completed native checkpoint and authenticate all bytes.

    Args:
        output_dir (Path): One active epoch's native checkpoint root.
        identity (StepIdentity): Expected stream and scheduler contract.

    Returns:
        Path | None: Native resume directory or a fresh epoch.

    Raises:
        ValueError: Completed state has changed or belongs to another stream.
    """
    from m242.checkpoint import select_latest_checkpoint_dir

    if output_dir.is_symlink() or output_dir.parent.is_symlink():
        raise ValueError("native checkpoint working directory must not be a symlink")
    if output_dir.exists() and any(
        candidate.is_symlink() and re.fullmatch(r"checkpoint-\d+", candidate.name)
        for candidate in output_dir.iterdir()
    ):
        raise ValueError("native checkpoint candidate must not be a symlink")
    selected: Path | None = select_latest_checkpoint_dir(
        output_dir,
        directory_pattern=re.compile(r"checkpoint-(\d+)"),
        structural_validator=lambda path: not path.is_symlink()
        and (path / "m494_step.json").is_file(),
    )
    if selected is None:
        return None
    marker: dict[str, object] = load_authenticated_json(selected / "m494_step.json")
    if any(marker.get(key) != value for key, value in asdict(identity).items()):
        raise ValueError("step checkpoint belongs to another epoch/plan/topology")
    step: int = int(selected.name.removeprefix("checkpoint-"))
    if marker.get("step") != step or not 1 <= step <= identity.updates_per_epoch:
        raise ValueError("step checkpoint window count differs")
    hashes: object = marker.get("payload_sha256")
    if not isinstance(hashes, dict):
        raise ValueError("step checkpoint lacks payload identities")
    actual_names: set[str] = {
        candidate.name
        for candidate in selected.iterdir()
        if candidate.name != "m494_step.json" and not candidate.name.endswith(".tmp")
    }
    if set(hashes) != actual_names:
        raise ValueError("step checkpoint payload set differs")
    for name, expected in hashes.items():
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or (selected / name).is_symlink()
            or file_sha256(selected / name) != expected
        ):
            raise ValueError("step checkpoint payload identity differs")
    state: dict[str, object] = json.loads((selected / "trainer_state.json").read_text())
    if state.get("global_step") != step:
        raise ValueError("native Trainer progress differs from completion marker")
    return selected


def prune_step_checkpoints(output_dir: Path, *, keep: Path | None = None) -> None:
    """Bound transient native files without ever touching canonical epoch paths.

    Args:
        output_dir (Path): Exact ``trainer/epoch_NNN`` working directory.
        keep (Path | None): Newly completed native checkpoint to retain.

    Returns:
        None.

    Raises:
        ValueError: The pruning root is not the explicit native working directory.
    """
    if (
        output_dir.parent.name != "trainer"
        or re.fullmatch(r"epoch_\d{3}", output_dir.name) is None
        or output_dir.is_symlink()
        or output_dir.parent.is_symlink()
    ):
        raise ValueError("refusing native checkpoint cleanup outside trainer/epoch_NNN")
    if not output_dir.exists():
        return
    for candidate in output_dir.iterdir():
        if re.fullmatch(r"checkpoint-\d+", candidate.name) and candidate != keep:
            if candidate.is_symlink() or not candidate.is_dir():
                raise ValueError("native checkpoint cleanup target must be a directory")
            shutil.rmtree(candidate)
