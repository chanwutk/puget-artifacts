# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pure direct-Bernoulli policy and RLOO mathematics for M2.4.2."""

from __future__ import annotations

import hashlib
import math

import torch
import torch.nn.functional as F

# ``torch.Generator.manual_seed`` accepts the non-negative signed 64-bit range.
_MAX_TORCH_SEED: int = (1 << 63) - 1


def stable_row_id(sample_id: str, question_id: str) -> int:
    """Derive a process-stable integer identity for one MCQA row.

    Python's built-in ``hash`` is salted per process, so it cannot coordinate
    data-parallel ranks or resumed runs.  Length-prefixing the UTF-8 fields also
    avoids delimiter ambiguity between sample and question strings.

    Args:
        sample_id (str): Stable video/sample identifier.
        question_id (str): Stable question text or external question ID.

    Returns:
        int: Non-negative 63-bit row identity.
    """
    sample_bytes: bytes = sample_id.encode("utf-8")
    question_bytes: bytes = question_id.encode("utf-8")
    payload: bytes = (
        len(sample_bytes).to_bytes(8, byteorder="big")
        + sample_bytes
        + len(question_bytes).to_bytes(8, byteorder="big")
        + question_bytes
    )
    digest: bytes = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big") & _MAX_TORCH_SEED


def per_example_seed(base_seed: int, epoch: int, row_id: int) -> int:
    """Derive a deterministic action seed without using distributed rank.

    A row therefore receives the same rollout actions regardless of which rank
    owns it, while a new epoch receives an independent stream.  This property
    is required for exact resume after sampler re-sharding.

    Args:
        base_seed (int): Run-level non-negative seed.
        epoch (int): Zero-based non-negative training epoch.
        row_id (int): Stable non-negative identity from :func:`stable_row_id`.

    Returns:
        int: Non-negative 63-bit seed accepted by ``torch.Generator``.

    Raises:
        ValueError: If any input is negative.
    """
    if base_seed < 0:
        raise ValueError("base_seed must be non-negative")
    if epoch < 0:
        raise ValueError("epoch must be non-negative")
    if row_id < 0:
        raise ValueError("row_id must be non-negative")
    payload: bytes = f"{base_seed}:{epoch}:{row_id}".encode("ascii")
    digest: bytes = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big") & _MAX_TORCH_SEED


def sample_masks(
    logits: torch.Tensor,
    group_size: int,
    generator: torch.Generator | None = None,
    *,
    seed: int | None = None,
) -> torch.Tensor:
    """Sample independent Bernoulli actions for each rollout and token.

    Args:
        logits (torch.Tensor): ``(*A,)`` live scorer logits for action shape A.
        group_size (int): Number of independent rollout masks.
        generator (torch.Generator | None): Optional device-matched generator.
        seed (int | None): Optional per-example seed used to create a generator.

    Returns:
        torch.Tensor: Boolean masks with shape ``(G, *A)``.

    Raises:
        TypeError: If logits are not floating point.
        ValueError: If group size or seed is invalid, or both RNG forms are set.
    """
    if not torch.is_floating_point(logits):
        raise TypeError("logits must be floating point")
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if generator is not None and seed is not None:
        raise ValueError("provide generator or seed, not both")
    if seed is not None and seed < 0:
        raise ValueError("seed must be non-negative")
    action_generator: torch.Generator | None = generator
    if seed is not None:
        action_generator = torch.Generator(device=logits.device).manual_seed(seed)
    action_shape: tuple[int, ...] = (group_size, *logits.shape)
    uniforms: torch.Tensor = torch.rand(
        action_shape,
        dtype=torch.float32,
        device=logits.device,
        generator=action_generator,
    )  # (G, *A)
    probabilities: torch.Tensor = torch.sigmoid(logits.detach().float())  # (*A,)
    return uniforms < probabilities.unsqueeze(0)


def joint_log_probability(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Compute the raw token-summed joint Bernoulli log-probability.

    No token-count normalization is applied: each rollout's value is the sum of
    every Bernoulli action log-probability.  Accumulation is fp32 even when the
    scorer emits bf16 logits.

    Args:
        logits (torch.Tensor): ``(*A,)`` live scorer logits.
        masks (torch.Tensor): ``(G, *A)`` sampled Boolean or binary actions.

    Returns:
        torch.Tensor: ``(G,)`` raw joint log-probability sums.

    Raises:
        TypeError: If logits are not floating point.
        ValueError: If action and logit shapes are incompatible or G is empty.
    """
    if not torch.is_floating_point(logits):
        raise TypeError("logits must be floating point")
    if masks.ndim != logits.ndim + 1 or tuple(masks.shape[1:]) != tuple(logits.shape):
        raise ValueError(
            f"masks shape {tuple(masks.shape)} is incompatible with logits "
            f"{tuple(logits.shape)}"
        )
    if masks.shape[0] == 0:
        raise ValueError("masks must contain at least one rollout")
    expanded_logits: torch.Tensor = (
        logits.float().unsqueeze(0).expand(masks.shape[0], *logits.shape)
    )  # (G, *A)
    token_log_probability: torch.Tensor = -F.binary_cross_entropy_with_logits(
        expanded_logits,
        masks.to(dtype=expanded_logits.dtype),
        reduction="none",
    )  # (G, *A)
    joint_log_probability_sum: torch.Tensor = token_log_probability.flatten(1).sum(
        dim=1
    )  # (G,)
    return joint_log_probability_sum


def rloo_advantage(rewards: torch.Tensor) -> torch.Tensor:
    """Compute detached leave-one-out advantages without variance scaling.

    Args:
        rewards (torch.Tensor): ``(G,)`` scalar rollout rewards.

    Returns:
        torch.Tensor: ``(G,)`` detached leave-one-out advantages.

    Raises:
        ValueError: If rewards are not a one-dimensional group with G >= 2.
    """
    if rewards.ndim != 1 or rewards.numel() < 2:
        raise ValueError("RLOO requires a one-dimensional group with G >= 2")
    group_size: int = int(rewards.numel())
    # ``G/(G-1) * (r - mean(r))`` is algebraically identical to subtracting
    # the other rewards' mean.  Centering in fp64 avoids avoidable cancellation
    # when a large constant is added to an fp32 reward group.
    stable_rewards: torch.Tensor = rewards.to(torch.float64)  # (G,)
    centered_rewards: torch.Tensor = stable_rewards - stable_rewards.mean()  # (G,)
    stable_advantages: torch.Tensor = centered_rewards * (
        group_size / (group_size - 1)
    )  # (G,)
    advantages: torch.Tensor = stable_advantages.to(
        dtype=rewards.dtype
    ).detach()  # (G,)
    return advantages


def reward_values(
    gold_probabilities: torch.Tensor,
    costs: torch.Tensor,
    lambda_cost: float,
) -> torch.Tensor:
    """Combine gold-token probability and prune ratio into convex rewards.

    The only M2.4.2 objective is
    ``(1 - lambda) * gold_p + lambda * (1 - keep_ratio)``.

    Args:
        gold_probabilities (torch.Tensor): ``(G,)`` full-vocabulary gold probs.
        costs (torch.Tensor): ``(G,)`` sampled mask means (keep ratios).
        lambda_cost (float): Convex pruning-reward weight in ``[0, 1]``.

    Returns:
        torch.Tensor: ``(G,)`` scalar rollout rewards.

    Raises:
        ValueError: If shapes differ, metrics leave ``[0, 1]``, or lambda is
            non-finite or outside ``[0, 1]``.
    """
    if gold_probabilities.shape != costs.shape:
        raise ValueError("gold probabilities and costs must have identical shapes")
    if gold_probabilities.ndim != 1:
        raise ValueError("gold probabilities and costs must be one-dimensional")
    if not math.isfinite(lambda_cost) or not 0.0 <= lambda_cost <= 1.0:
        raise ValueError("lambda_cost must be finite and within [0, 1]")
    if not bool(torch.isfinite(gold_probabilities).all().item()) or not bool(
        torch.isfinite(costs).all().item()
    ):
        raise ValueError("gold probabilities and costs must be finite")
    if not bool(
        ((gold_probabilities >= 0.0) & (gold_probabilities <= 1.0)).all().item()
    ):
        raise ValueError("gold probabilities must be within [0, 1]")
    if not bool(((costs >= 0.0) & (costs <= 1.0)).all().item()):
        raise ValueError("costs must be within [0, 1]")
    prune_ratios: torch.Tensor = 1.0 - costs  # (G,)
    rewards: torch.Tensor = (1.0 - float(lambda_cost)) * gold_probabilities + float(
        lambda_cost
    ) * prune_ratios  # (G,)
    return rewards


def bernoulli_rloo_loss(
    logits: torch.Tensor,
    masks: torch.Tensor,
    rewards: torch.Tensor,
    entropy_coef: float = 1e-3,
) -> torch.Tensor:
    """Build the raw-joint RLOO surrogate plus mean-action entropy bonus.

    Args:
        logits (torch.Tensor): ``(*A,)`` live scorer logits.
        masks (torch.Tensor): ``(G, *A)`` sampled actions.
        rewards (torch.Tensor): ``(G,)`` rollout rewards.
        entropy_coef (float): Non-negative mean-action entropy coefficient.

    Returns:
        torch.Tensor: Scalar loss with gradients only through ``logits``.

    Raises:
        ValueError: If rollout counts differ or entropy coefficient is invalid.
    """
    if rewards.ndim != 1 or rewards.shape[0] != masks.shape[0]:
        raise ValueError("rewards must provide one scalar for every mask")
    if not math.isfinite(entropy_coef) or entropy_coef < 0.0:
        raise ValueError("entropy_coef must be finite and non-negative")
    log_probabilities: torch.Tensor = joint_log_probability(logits, masks)  # (G,)
    advantages: torch.Tensor = rloo_advantage(
        rewards.to(device=log_probabilities.device, dtype=log_probabilities.dtype)
    )  # (G,)
    action_entropy: torch.Tensor = torch.distributions.Bernoulli(
        logits=logits.float()
    ).entropy()  # (*A,)
    policy_loss: torch.Tensor = -(log_probabilities * advantages).mean()  # scalar
    entropy_bonus: torch.Tensor = float(entropy_coef) * action_entropy.mean()  # scalar
    return policy_loss - entropy_bonus


def deterministic_mask(logits: torch.Tensor) -> torch.Tensor:
    """Return the strict deployment action ``sigmoid(logit) > 0.5``.

    Args:
        logits (torch.Tensor): ``(*A,)`` raw scorer logits.

    Returns:
        torch.Tensor: Boolean action mask with shape ``(*A,)``; zero is dropped.
    """
    return logits > 0.0


def leaky3_group_gate(
    logits: torch.Tensor,
    mask: torch.Tensor,
    *,
    alpha: float,
    beta: float,
) -> torch.Tensor:
    """Convert one action mask into detached flat Leaky3 group amplitudes.

    Args:
        logits (torch.Tensor): ``(*A,)`` raw scorer logits.
        mask (torch.Tensor): ``(*A,)`` sampled or deterministic actions.
        alpha (float): Dropped-action probability multiplier in ``[0, 1]``.
        beta (float): Kept-action score interpolation in ``[0, 1]``.

    Returns:
        torch.Tensor: Flat ``(N,)`` detached group amplitudes.

    Raises:
        ValueError: If shapes differ or either coefficient leaves ``[0, 1]``.
    """
    if logits.shape != mask.shape:
        raise ValueError("logits and mask must have identical shapes")
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be finite and within [0, 1]")
    if not math.isfinite(beta) or not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be finite and within [0, 1]")
    probabilities: torch.Tensor = torch.sigmoid(logits.detach())  # (*A,)
    amplitudes: torch.Tensor = torch.where(
        mask.to(torch.bool),
        beta * probabilities + (1.0 - beta),
        alpha * probabilities,
    )  # (*A,)
    return amplitudes.reshape(-1).detach()
