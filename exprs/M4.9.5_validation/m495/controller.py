# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Artifact-derived decisions for interleaved train and validation jobs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

from .contract import (
    authenticate_selection_payload,
    file_sha256,
    load_result,
    load_selection,
    publish_selection,
    seal_selection,
    StageSelection,
    ValidationResult,
)
from .selection import select_prefix, SelectionState


class ControllerAction(NamedTuple):
    """One safe next stage transition.

    Attributes:
        kind (Literal["train", "validate", "complete"]): Transition kind.
        epoch (int): Zero-based affected epoch.
    """

    kind: Literal["train", "validate", "complete"]
    epoch: int


@dataclass(frozen=True)
class StageLayout:
    """Artifact boundaries owned by one supervised stage.

    Attributes:
        stage (int): Stage number.
        training_plan_sha256 (str): Exact all-stage training plan.
        validation_plan_sha256 (str): Exact validation protocol.
        checkpoint_root (Path): ``stageN`` checkpoint directory.
        result_root (Path): Stage validation-result directory.
    """

    stage: int
    training_plan_sha256: str
    validation_plan_sha256: str
    checkpoint_root: Path
    result_root: Path

    def checkpoint(self, epoch: int) -> Path:
        """Return an epoch's candidate directory.

        Args:
            epoch (int): Zero-based epoch.

        Returns:
            Path: Candidate checkpoint directory.
        """
        return self.checkpoint_root / f"epoch_{epoch:03d}"

    def result(self, epoch: int) -> Path:
        """Return an epoch's validation result.

        Args:
            epoch (int): Zero-based epoch.

        Returns:
            Path: Result JSON.
        """
        return self.result_root / f"epoch_{epoch:03d}.json"

    @property
    def selection(self) -> Path:
        """Return the terminal handoff path.

        Returns:
            Path: ``stageN/selection.json``.
        """
        return self.checkpoint_root / "selection.json"


def _checkpoint_ready(path: Path) -> bool:
    """Return whether the atomic marker and policy are visible.

    Args:
        path (Path): Candidate checkpoint directory.

    Returns:
        bool: True for regular, non-symlink payloads.
    """
    marker: Path = path / "checkpoint.json"
    policy: Path = path / "policy.pt"
    return all(
        candidate.is_file() and not candidate.is_symlink()
        for candidate in (marker, policy)
    )


def contiguous_results(layout: StageLayout) -> tuple[ValidationResult, ...]:
    """Load the exact contiguous result prefix beginning at epoch zero.

    Args:
        layout (StageLayout): Exact stage layout.

    Returns:
        tuple[ValidationResult, ...]: Results for epochs ``0..k``.

    Raises:
        ValueError: A present result carries another identity.
    """
    results: list[ValidationResult] = []
    epoch: int = 0
    while layout.result(epoch).is_file():
        result: ValidationResult = load_result(layout.result(epoch))
        if (
            result.stage != layout.stage
            or result.epoch != epoch
            or result.training_plan_sha256 != layout.training_plan_sha256
            or result.validation_plan_sha256 != layout.validation_plan_sha256
            or Path(result.checkpoint) != layout.checkpoint(epoch)
        ):
            raise ValueError(f"epoch {epoch} validation identity differs")
        results.append(result)
        epoch += 1
    return tuple(results)


def next_action(
    layout: StageLayout, *, max_epochs: int = 20, patience: int = 3
) -> ControllerAction:
    """Derive one transition without mutable controller state.

    Args:
        layout (StageLayout): Exact stage layout.
        max_epochs (int): Fixed optimizer/scheduler horizon.
        patience (int): M4.1 early-stopping patience.

    Returns:
        ControllerAction: Train, validate, or complete transition.
    """
    if layout.selection.exists():
        selected: StageSelection = load_selection(
            layout.selection,
            expected_training_plan_sha256=layout.training_plan_sha256,
            expected_validation_plan_sha256=layout.validation_plan_sha256,
            expected_stage=layout.stage,
        )
        authenticate_selection_payload(selected)
        return ControllerAction("complete", selected.best_epoch)
    results: tuple[ValidationResult, ...] = contiguous_results(layout)
    if not results:
        kind: Literal["train", "validate"] = (
            "validate" if _checkpoint_ready(layout.checkpoint(0)) else "train"
        )
        return ControllerAction(kind, 0)
    state: SelectionState = select_prefix(
        results, max_epochs=max_epochs, patience=patience
    )
    if state.terminal:
        return ControllerAction("complete", state.best_ap_epoch)
    target_epoch: int = state.last_epoch + 1
    kind: Literal["train", "validate"] = (
        "validate" if _checkpoint_ready(layout.checkpoint(target_epoch)) else "train"
    )
    return ControllerAction(kind, target_epoch)


def finalize_selection(
    layout: StageLayout,
    *,
    max_epochs: int = 20,
    patience: int = 3,
    allow_late_results: bool = False,
) -> StageSelection:
    """Publish the terminal strict-macro-AP winner.

    Args:
        layout (StageLayout): Exact stage layout.
        max_epochs (int): Maximum trained epoch.
        patience (int): Consecutive non-improvement limit.
        allow_late_results (bool): Include asynchronous results after stopping.

    Returns:
        StageSelection: Authenticated immutable handoff.

    Raises:
        RuntimeError: The result prefix is not terminal.
    """
    results: tuple[ValidationResult, ...] = contiguous_results(layout)
    state: SelectionState = select_prefix(
        results,
        max_epochs=max_epochs,
        patience=patience,
        allow_late_results=allow_late_results,
    )
    if not state.terminal or state.stop_reason is None:
        raise RuntimeError("stage selection is not terminal")
    winner_path: Path = layout.result(state.best_ap_epoch)
    winner: ValidationResult = results[state.best_ap_epoch]
    selection: StageSelection = seal_selection(
        StageSelection(
            stage=layout.stage,
            status="complete",
            training_plan_sha256=layout.training_plan_sha256,
            validation_plan_sha256=layout.validation_plan_sha256,
            best_epoch=state.best_ap_epoch,
            best_macro_ap=state.best_macro_ap,
            best_loss_epoch=state.best_loss_epoch,
            best_validation_loss=state.best_loss,
            last_epoch=state.last_epoch,
            patience_count=state.patience_count,
            stop_reason=state.stop_reason,
            validation_result=str(winner_path),
            validation_result_sha256=file_sha256(winner_path),
            checkpoint=winner.checkpoint,
            checkpoint_marker_sha256=winner.checkpoint_marker_sha256,
            policy_sha256=winner.policy_sha256,
            sha256="",
        )
    )
    authenticate_selection_payload(selection)
    publish_selection(layout.selection, selection)
    return selection
