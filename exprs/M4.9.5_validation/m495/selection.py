# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pure strict-AP early stopping with diagnostic BCE tracking."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .contract import ValidationResult


@dataclass(frozen=True)
class SelectionState:
    """Selection state derived only from a contiguous result prefix.

    Attributes:
        best_loss_epoch (int): Earliest strict loss minimum.
        best_loss (float): Winning loss.
        best_ap_epoch (int): Earliest strict macro-AP maximum used for handoff.
        best_macro_ap (float): Winning macro AP.
        last_epoch (int): Last validated epoch.
        patience_count (int): Consecutive non-improving macro-AP epochs.
        terminal (bool): Whether no next training epoch is allowed.
        stop_reason (str | None): Terminal reason.
        stop_epoch (int | None): First terminal epoch, even if results arrive later.
        loss_patience_count (int): Consecutive loss non-improvements, for diagnosis.
    """

    best_loss_epoch: int
    best_loss: float
    best_ap_epoch: int
    best_macro_ap: float
    last_epoch: int
    patience_count: int
    terminal: bool
    stop_reason: str | None
    stop_epoch: int | None = None
    loss_patience_count: int = 0


def select_prefix(
    results: Sequence[ValidationResult],
    *,
    max_epochs: int = 20,
    patience: int = 3,
    allow_late_results: bool = False,
) -> SelectionState:
    """Apply the historical M4.1 selector to epochs zero through ``k``.

    Epoch zero initializes both diagnostics but does not consume patience. Every
    later epoch improves stopping only under strict macro-AP ``>``; equal AP
    increments patience. BCE minimum is retained for diagnosis only.

    Args:
        results (Sequence[ValidationResult]): Epoch-ordered contiguous results.
        max_epochs (int): Maximum trained epoch, conventionally 20.
        patience (int): Consecutive non-improvements before stopping.
        allow_late_results (bool): Track asynchronous results beyond the first
            stop decision without revoking that decision; defaults to False.

    Returns:
        SelectionState: Deterministic state after the final result.

    Raises:
        ValueError: Results are empty, non-contiguous, mixed, or invalid.
    """
    if max_epochs <= 0 or patience <= 0 or not results:
        raise ValueError("selection needs epoch zero and positive limits")
    identity: tuple[int, str, str] = (
        results[0].stage,
        results[0].training_plan_sha256,
        results[0].validation_plan_sha256,
    )
    best_loss_epoch: int = 0
    best_loss: float = results[0].validation_loss
    best_ap_epoch: int = 0
    best_macro_ap: float = results[0].macro_ap
    patience_count: int = 0
    loss_patience_count: int = 0
    stop_epoch: int | None = None
    stop_reason: str | None = None
    for expected_epoch, result in enumerate(results):
        if stop_epoch is not None and not allow_late_results:
            raise ValueError(
                "validation results continue past the first terminal epoch"
            )
        if expected_epoch > max_epochs:
            raise ValueError("validation epoch exceeds the planned horizon")
        if result.epoch != expected_epoch:
            raise ValueError("validation results must be the contiguous prefix 0..k")
        if (
            result.stage,
            result.training_plan_sha256,
            result.validation_plan_sha256,
        ) != identity:
            raise ValueError("validation results mix stage or plan identities")
        if not math.isfinite(result.validation_loss) or result.validation_loss < 0.0:
            raise ValueError("validation loss is invalid")
        if not math.isfinite(result.macro_ap) or not 0.0 <= result.macro_ap <= 1.0:
            raise ValueError("validation AP is invalid")
        if expected_epoch == 0:
            continue
        if result.validation_loss < best_loss:
            best_loss_epoch: int = expected_epoch
            best_loss: float = result.validation_loss
            loss_patience_count = 0
        else:
            loss_patience_count += 1
        if result.macro_ap > best_macro_ap:
            best_ap_epoch: int = expected_epoch
            best_macro_ap: float = result.macro_ap
            patience_count: int = 0
        else:
            patience_count += 1
        exhausted: bool = patience_count >= patience
        if stop_epoch is None and (exhausted or expected_epoch >= max_epochs):
            stop_epoch = expected_epoch
            stop_reason = "patience" if exhausted else "max_epochs"
    last_epoch: int = len(results) - 1
    return SelectionState(
        best_loss_epoch=best_loss_epoch,
        best_loss=best_loss,
        best_ap_epoch=best_ap_epoch,
        best_macro_ap=best_macro_ap,
        last_epoch=last_epoch,
        patience_count=patience_count,
        terminal=stop_reason is not None,
        stop_reason=stop_reason,
        stop_epoch=stop_epoch,
        loss_patience_count=loss_patience_count,
    )
