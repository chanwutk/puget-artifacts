# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Experiment-local direct-pruner RLOO primitives for M2.4.2."""

from __future__ import annotations

from m242.config import (
    AccTransform,
    AnswerScoringMode,
    BudgetKind,
    build_config,
    DataMode,
    GeometryConfig,
    GeometryMode,
    LogProbabilityReduction,
    PolicyFamily,
    PrunerBackend,
    RewardCombine,
    RewardObjective,
    TrainConfig,
)
from m242.policy import (
    bernoulli_rloo_loss,
    deterministic_mask,
    joint_log_probability,
    leaky3_group_gate,
    per_example_seed,
    reward_values,
    rloo_advantage,
    sample_masks,
    stable_row_id,
)
from m242.reward import (
    AccRegulator,
    budget_values,
    build_acc_regulator,
    build_reward,
    ConvexReward,
    linear_lift,
    linear_smoothness,
    LogBarrierReward,
    prob_budget_values,
    ProductReward,
    RewardFunction,
    RewardInputs,
    smoothstep,
)

__all__: list[str] = [
    "AccRegulator",
    "AccTransform",
    "AnswerScoringMode",
    "BudgetKind",
    "ConvexReward",
    "DataMode",
    "GeometryConfig",
    "GeometryMode",
    "LogBarrierReward",
    "LogProbabilityReduction",
    "PolicyFamily",
    "PrunerBackend",
    "ProductReward",
    "RewardCombine",
    "RewardFunction",
    "RewardInputs",
    "RewardObjective",
    "TrainConfig",
    "bernoulli_rloo_loss",
    "budget_values",
    "build_acc_regulator",
    "build_config",
    "build_reward",
    "deterministic_mask",
    "linear_lift",
    "linear_smoothness",
    "smoothstep",
    "joint_log_probability",
    "leaky3_group_gate",
    "per_example_seed",
    "prob_budget_values",
    "reward_values",
    "rloo_advantage",
    "sample_masks",
    "stable_row_id",
]
