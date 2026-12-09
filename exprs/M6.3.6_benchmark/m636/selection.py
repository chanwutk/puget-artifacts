# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pure newly-best selection over an ordered validation prefix."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
M635_ROOT: Path = REPO_ROOT / "exprs/M6.3.5_validation"
if str(M635_ROOT) not in sys.path:
    sys.path.insert(0, str(M635_ROOT))

from m635 import ValidationResult  # noqa: E402


def _key(result: ValidationResult) -> tuple[float, float, int]:
    """Return the frozen primary comparator.

    Args:
        result (ValidationResult): One completed epoch result.

    Returns:
        tuple[float, float, int]: Combined loss, joint loss, then epoch.
    """
    return (
        result.all_view.combined_loss,
        result.all_view.joint_loss,
        result.epoch,
    )


def newly_best_epochs(
    results: tuple[ValidationResult, ...], *, first_eligible_epoch: int = 5
) -> tuple[int, ...]:
    """Select eligible record setters from a complete epoch prefix.

    Args:
        results (tuple[ValidationResult, ...]): Epochs exactly ``1..N``.
        first_eligible_epoch (int): First epoch allowed to launch a benchmark.

    Returns:
        tuple[int, ...]: Eligible epochs that beat every preceding result.

    Raises:
        ValueError: Results are not one run's contiguous ordered prefix.
    """
    if first_eligible_epoch <= 0:
        raise ValueError("first eligible epoch must be positive")
    if any(result.epoch != index for index, result in enumerate(results, start=1)):
        raise ValueError("validation results must be the complete ordered prefix")
    identities: set[tuple[str, str, str]] = {
        (
            result.run_plan_sha256,
            result.validation_plan_sha256,
            result.validation_source_manifest_sha256,
        )
        for result in results
    }
    if len(identities) > 1:
        raise ValueError("validation prefix mixes run or protocol identities")
    best: ValidationResult | None = None
    selected: list[int] = []
    for result in results:
        record: bool = best is None or _key(result) < _key(best)
        if record:
            best = result
            if result.epoch >= first_eligible_epoch:
                selected.append(result.epoch)
    return tuple(selected)
