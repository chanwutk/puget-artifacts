# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Public contracts for AP-selected M4.9 supervised validation."""

from .contract import (
    authenticate_selection_payload,
    load_result,
    load_selection,
    publish_result,
    publish_selection,
    seal_selection,
    StageSelection,
    ValidationResult,
)
from .controller import (
    contiguous_results,
    ControllerAction,
    finalize_selection,
    next_action,
    StageLayout,
)
from .dependencies import (
    EpochJobs,
    finalizer_afterok,
    next_epoch_train_afterok,
    next_stage_afterok,
    shard_afterok,
)
from .jobs import (
    render_validation_finalizer,
    render_validation_shard,
    submit_validation_job,
)
from .selection import select_prefix, SelectionState
from .shards import finalize_shards, load_shard, publish_shard, ValidationShard

__all__: list[str] = [
    "SelectionState",
    "ControllerAction",
    "StageLayout",
    "StageSelection",
    "ValidationResult",
    "authenticate_selection_payload",
    "load_result",
    "load_selection",
    "publish_result",
    "publish_selection",
    "seal_selection",
    "select_prefix",
    "contiguous_results",
    "finalize_selection",
    "next_action",
    "ValidationShard",
    "finalize_shards",
    "load_shard",
    "publish_shard",
    "EpochJobs",
    "finalizer_afterok",
    "next_epoch_train_afterok",
    "next_stage_afterok",
    "shard_afterok",
    "render_validation_finalizer",
    "render_validation_shard",
    "submit_validation_job",
]
