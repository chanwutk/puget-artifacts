# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Composable RLOO reward functions for M2.4 (v1 convex + v3 product-prob).

The M2.4 reward is two orthogonal choices:

* **Budget** (:class:`m242.config.BudgetKind`): ``prune_ratio`` = ``1 -
  keep_ratio`` (v1, count-based) or ``prob`` = ``sum_{dropped}(1 - sigmoid(logit))
  / N`` (v3, confidence-weighted; one-sided over all ``N`` merge-groups).
* **Combination** (:class:`m242.config.RewardCombine`): ``convex`` =
  ``(1 - lambda)*acc + lambda*budget`` (v1), ``product`` =
  ``acc**(2*gamma) * budget**(2*(1-gamma))`` (v3; ``gamma=0.5`` -> ``acc*budget``),
  or ``log_barrier`` = ``-budget * log(1 - acc + epsilon)`` (a budget-gated
  logarithmic barrier on accuracy).

The 2x2 crossing is a clean ablation: it disentangles "does the probability
budget help?" from "does the multiplicative combination help?".  The default
``convex`` + ``prune_ratio`` reproduces the v1 reward byte-identically by
delegating to :func:`m242.policy.reward_values`.

An optional **v4 accuracy transform** (:class:`AccRegulator`, selected by
:class:`m242.config.AccTransform`) sits *orthogonally* to those axes: it reshapes
the ``acc`` component (``answer_scores``) *before* any budget/combine, applying a
``lift``-scheduled smoothstep/sigmoid regulation that penalizes accuracy below a
drop point.  ``acc_transform=none`` (the default) is the identity, so it is inert
unless explicitly selected.

Every reward here is **detached at the call site** (``rollout.context_loss``
does ``.detach()``), so the exponents in the product form are pure numerics with
no autograd implications (``torch`` follows ``0 ** 0 == 1``, which covers the
``gamma in {0, 1}`` corners even when a base is zero).

Import contract: this module imports :mod:`torch`, the config enums, the
dependency-free math in :mod:`m242.policy`, and -- for the v6 coarse tier's
token count -- the pure geometry in ``eval.models.multires.geom`` (numpy/torch
only, no ``lmms_eval``/``_base``, so this module stays importable and testable
off-cluster).  It is never imported by ``policy`` (which would create a cycle).
``rollout`` and ``validator`` import this module.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import NamedTuple, TYPE_CHECKING

import torch

# The ONE implementation of the coarse whole-frame tier (PLAN_v6.md 3.4). The
# eval wrapper reaches it through ``backends.QformerBackend.plan_scales`` and
# training's budget accounting reaches it here, so the tokens training CHARGES
# for are by construction the tokens deployment SPENDS -- a re-derived grid
# here could drift from the deployed one and nothing would raise.
from eval.models.multires.geom import coarse_scale_spec, QWEN_GROUP_PX, ScaleSpec

from m242.config import AccTransform, BudgetKind, RewardCombine
from m242.policy import reward_values

if TYPE_CHECKING:
    from m242.config import TrainConfig

# Fixed additive floor inside the LogBarrier reward's log so acc == 1 (a perfect
# match) yields a large finite reward instead of -log(0). The value is fixed
# and not swept.
LOG_BARRIER_EPSILON: float = 1e-6


# --- v6: the ONE token-budget definition (PLAN_v6.md 3.4) --------------------
#
# The coarse tier adds an always-kept whole-frame thumbnail beside the pruned
# fine grid. Three counts, per video:
#
#   F = L * gh * gw    dense finest merge-groups -- the Bernoulli action grid
#   C = L * cgh * cgw  coarse whole-frame tokens -- never scored, never gated,
#                      always kept (eval deploys them with ``scores=None,
#                      all_kept=True``); 0 when ``coarse_m == 0``
#   f                  fine groups a given rollout actually kept
#
# and two quantities derived from them, which must never be conflated:
#
#   reward budget (BudgetKind.PROB) = sum over DROPPED groups of (1 - p_i) / N,
#                                     with N = F + C
#   matched-token axis              = (f + C) / F  ("tokens_vs_dense_finest")
#
# THE EASY MISTAKE, stated once so it is not re-derived at four call sites:
# coarse groups are NEVER dropped, so they contribute EXACTLY ZERO to the
# reward's NUMERATOR -- counting them changes only the denominator N (a ~1.6%
# shrink of the term at m=2). They ARE in the token-cost NUMERATOR, because
# they are genuinely kept and genuinely spent.
#   Reward numerator: no.  Token numerator: yes.
#
# The matched-token axis is normalised by F (not N) because the bar it is
# compared against -- the fixed-k frontier the Pareto gate interpolates -- is
# finest-only, so ITS denominator is F. Using N would place an m=2 cell ~1.6%
# cheaper than it actually spent; reporting fine-only would be worse still, as
# it would credit the m=2 arm for accuracy bought with tokens it never paid for.


class BudgetTokens(NamedTuple):
    """The per-video token counts one budget definition is built from.

    Attributes:
        fine (int): ``F = L * gh * gw`` -- dense finest merge-groups, i.e. the
            Bernoulli action grid (``logits.numel()``). Fine-grid only: the
            coarse tier is not an action and never enters this count.
        coarse (int): ``C = L * cgh * cgw`` -- always-kept coarse whole-frame
            tokens; ``0`` when ``coarse_m == 0`` (finest-only, the v5 world).
        total (int): ``N = F + C`` -- the reward budget's denominator.
    """

    fine: int  # F
    coarse: int  # C
    total: int  # N = F + C


def budget_tokens(grid_t: int, gh: int, gw: int, coarse_m: int) -> BudgetTokens:
    """Count the fine / coarse / total tokens one video's budget is charged.

    The single arithmetic definition behind all four v6 budget call sites (the
    reward's denominator, the rollout cost, the rollout metrics, and the
    validation record), so a change here moves all of them together.

    **``coarse_m == 0`` means NO COARSE TIER here** -- deliberately unlike
    ``geom.coarse_scale_spec``, where ``0`` is the LEGACY sentinel for the fixed
    4x4 grid. M2.4's ``TrainConfig.coarse_m`` uses ``0`` for "finest-only, v5
    behaviour", so this function short-circuits on it and never reaches the
    legacy grid. Getting that backwards would silently charge every finest-only
    cell for 16 tokens per cube it does not spend.

    For a non-zero ``coarse_m`` the grid comes from
    :func:`eval.models.multires.geom.coarse_scale_spec` -- the same call the
    eval wrapper makes -- so training's charge and deployment's spend cannot
    drift, and the feasibility guard (a coarse grid finer than the finest one,
    whose tokens the packer would silently crop) fires here too.

    Args:
        grid_t (int): ``L`` -- Qwen temporal cubes for this video
            (``video_grid_thw[0, 0]``, == ``logits.shape[0]``).
        gh (int): Finest merged-group rows (``grid_h // 2``).
        gw (int): Finest merged-group columns (``grid_w // 2``).
        coarse_m (int): Coarse raw patches per 256 px tile side; ``0`` for
            finest-only, otherwise even and within ``[2, 16]``.

    Returns:
        BudgetTokens: ``F``, ``C`` and ``N = F + C`` for this video.

    Raises:
        ValueError: If any grid dimension is below 1; if ``coarse_m`` is odd or
            outside ``[2, 16]``; or if the coarse grid is finer than the finest
            grid on either axis (both propagated from ``coarse_scale_spec``).
    """
    if grid_t < 1 or gh < 1 or gw < 1:
        raise ValueError(f"grid dims must be >= 1, got grid_t={grid_t} gh={gh} gw={gw}")
    fine: int = grid_t * gh * gw  # F
    if coarse_m == 0:
        # Finest-only: N == F, so every downstream expression collapses to its
        # v5 form exactly (not merely to within rounding).
        return BudgetTokens(fine=fine, coarse=0, total=fine)
    # The base processor grid is exactly ``QWEN_GROUP_PX`` px per merged group,
    # which is how the eval backend derives ``proc_h``/``proc_w`` as well.
    spec: ScaleSpec = coarse_scale_spec(
        gh * QWEN_GROUP_PX, gw * QWEN_GROUP_PX, coarse_m, gh, gw
    )
    coarse_gh, coarse_gw = spec.scale_grid
    coarse: int = grid_t * coarse_gh * coarse_gw  # C
    return BudgetTokens(fine=fine, coarse=coarse, total=fine + coarse)


class BudgetFractions(NamedTuple):
    """The two normalisations of the visual tokens one rollout spends.

    Kept as one return value on purpose: they share a numerator (``f + C``) but
    NOT a denominator, and a caller that computes only one of them is one step
    from logging it under the other's name.

    Attributes:
        keep_fraction (torch.Tensor): ``(G,)`` ``(f + C) / N`` -- the kept
            fraction over ALL budgeted groups. This is the reward's
            ``keep_ratios`` input: ``1 - keep_fraction`` is exactly what
            :func:`prob_budget_values` collapses to as ``scores -> 0``, which is
            only true when coarse tokens count as kept in BOTH.
        tokens_vs_dense_finest (torch.Tensor): ``(G,)`` ``(f + C) / F`` -- the
            matched-token axis, normalised against the dense FINEST grid so an
            m=2 cell is comparable to the finest-only fixed-k frontier.
    """

    keep_fraction: torch.Tensor  # (G,)
    tokens_vs_dense_finest: torch.Tensor  # (G,)


def budget_fractions(masks: torch.Tensor, tokens: BudgetTokens) -> BudgetFractions:
    """Compute both token normalisations for a group of sampled fine masks.

    Args:
        masks (torch.Tensor): ``(G, L, gh, gw)`` boolean sampled actions over the
            FINE grid (``True`` keeps). A single deterministic mask is passed as
            ``mask.unsqueeze(0)`` -- the batch dim is required so there is one
            implementation rather than a per-caller reduction.
        tokens (BudgetTokens): This video's ``F`` / ``C`` / ``N`` counts, from
            :func:`budget_tokens`.

    Returns:
        BudgetFractions: ``(G,)`` ``(f + C) / N`` and ``(G,)`` ``(f + C) / F``.

    Raises:
        ValueError: If the mask's element count per rollout is not ``F``.
    """
    flat: torch.Tensor = masks.to(torch.float32).flatten(1)  # (G, F)
    if flat.shape[1] != tokens.fine:
        raise ValueError(
            f"mask has {flat.shape[1]} fine groups per rollout, but the budget "
            f"was built for F={tokens.fine}"
        )
    if tokens.coarse == 0:
        # Finest-only: N == F, so BOTH fractions are the same number, and the
        # v5 expression (``mean``) is kept verbatim rather than re-expressed as
        # the algebraically-equal ``sum / F`` -- torch's mean projects with
        # ``sum * (1/n)``, which can differ from ``sum / n`` in the last ULP,
        # and this path must stay bit-identical to v5.
        keep: torch.Tensor = flat.mean(1)  # (G,)
        return BudgetFractions(keep_fraction=keep, tokens_vs_dense_finest=keep)
    # Masks are 0/1 and F is far below 2**24, so this sum is exact in float32
    # regardless of reduction order -- the two divisions below are the only
    # rounding, and they are the same on every rank.
    spent: torch.Tensor = flat.sum(1) + float(tokens.coarse)  # (G,) == f + C
    return BudgetFractions(
        keep_fraction=spent / tokens.total,
        tokens_vs_dense_finest=spent / tokens.fine,
    )


class RewardInputs(NamedTuple):
    """Detached per-group tensors shared by every reward function.

    Attributes:
        answer_scores (torch.Tensor): ``(G,)`` accuracy component in ``[0, 1]``;
            ``exp(-KL)`` under ``reward_mode=kl`` or the gold-letter probability
            under ``reward_mode=gold``.
        keep_ratios (torch.Tensor): ``(G,)`` sampled keep fractions in ``[0, 1]``
            (per-rollout mask means); the ``prune_ratio`` budget input.
        masks (torch.Tensor): ``(G, L, gh, gw)`` boolean sampled actions; ``True``
            keeps a merge-group, ``False`` drops it.
        scores (torch.Tensor): ``(L, gh, gw)`` detached keep-probabilities
            ``sigmoid(logits)`` shared across the group; the ``prob`` budget input.
        total_groups (int | None): ``N`` -- the ``prob`` budget's denominator.
            ``None`` (default) means ``scores.numel()`` == ``F``, i.e.
            finest-only, byte-identical to v5. With a v6 coarse tier pass
            ``BudgetTokens.total`` == ``F + C``: the always-kept coarse tokens
            enlarge the denominator ONLY -- being undroppable they never enter
            the numerator. Unused by the ``prune_ratio`` budget, whose coarse
            accounting already rides inside ``keep_ratios``.
    """

    answer_scores: torch.Tensor  # (G,)
    keep_ratios: torch.Tensor  # (G,)
    masks: torch.Tensor  # (G, L, gh, gw) bool
    scores: torch.Tensor  # (L, gh, gw)
    # Trailing default: every pre-v6 call site constructs RewardInputs without
    # it and keeps the finest-only denominator.
    total_groups: int | None = None


def prob_budget_values(
    masks: torch.Tensor, scores: torch.Tensor, total_groups: int | None = None
) -> torch.Tensor:
    """Compute the one-sided probability-weighted budget reward per rollout.

    For rollout ``g`` the budget averages, over *all* ``N`` merge-groups, the
    drop-probability of the groups this rollout actually dropped::

        budget[g] = sum_{i : masks[g, i] == False} (1 - scores[i]) / N

    Only dropped groups contribute (one-sided), each weighted by how confident
    the policy is that the group should be dropped.  As ``scores -> 0`` this
    collapses to ``1 - keep_ratio`` (the dropped fraction), so it is a strict
    generalization of the ``prune_ratio`` budget.  The result lies in
    ``[0, 1]``: ``0`` when nothing is dropped, ``1 - mean(scores)`` when every
    group is dropped.

    **v6 coarse tier.** ``scores`` covers the FINE grid only, so
    ``scores.numel()`` is ``F``.  When an always-kept coarse tier is deployed,
    pass ``total_groups = F + C``: those ``C`` groups are never dropped, so they
    add nothing to the sum above and move only ``N``.  Adding them to the
    numerator instead would reward the policy for "dropping" tokens it cannot
    drop; leaving them out of ``N`` would price the fine drops as if the coarse
    tokens were not spent.  Keeping the collapse-to-``1 - keep_ratio`` identity
    is what pins the choice: ``keep_ratio`` counts coarse tokens as kept (see
    :func:`budget_fractions`), so ``N`` must count them as present.

    Args:
        masks (torch.Tensor): ``(G, L, gh, gw)`` boolean sampled actions.
        scores (torch.Tensor): ``(L, gh, gw)`` detached keep-probabilities.
        total_groups (int | None): ``N``. ``None`` (default) uses
            ``scores.numel()`` == ``F``, the finest-only v5 denominator.

    Returns:
        torch.Tensor: ``(G,)`` budget rewards in ``[0, 1]``.

    Raises:
        ValueError: If the trailing mask dims differ from ``scores``, if
            ``scores`` is empty, or if ``total_groups`` is smaller than
            ``scores.numel()`` (``N = F + C >= F`` always).
    """
    if tuple(masks.shape[1:]) != tuple(scores.shape):
        raise ValueError(
            f"masks trailing shape {tuple(masks.shape[1:])} must match scores "
            f"{tuple(scores.shape)}"
        )
    fine_groups: int = int(scores.numel())  # F
    if fine_groups == 0:
        raise ValueError("scores must contain at least one merge-group")
    groups: int = fine_groups if total_groups is None else int(total_groups)  # N
    if groups < fine_groups:
        raise ValueError(
            f"total_groups={groups} is below the {fine_groups} scored fine "
            "groups; N = F + C can only be >= F"
        )
    # (1, L, gh, gw): per-group drop weight, broadcast across the G rollouts.
    drop_weight: torch.Tensor = (1.0 - scores.detach().float()).unsqueeze(0)
    dropped: torch.Tensor = (~masks.bool()).to(drop_weight.dtype)  # (G, L, gh, gw)
    contributions: torch.Tensor = dropped * drop_weight  # (G, L, gh, gw)
    budget: torch.Tensor = contributions.flatten(1).sum(dim=1) / groups  # (G,)
    return budget


def budget_values(budget_kind: BudgetKind, inputs: RewardInputs) -> torch.Tensor:
    """Return the ``(G,)`` budget reward for the selected budget definition.

    Both budgets see the v6 coarse tier, by different routes: ``prune_ratio``
    through ``keep_ratios`` (which already counts the always-kept coarse tokens
    as kept) and ``prob`` through ``total_groups`` (its denominator ``N``).

    Args:
        budget_kind (BudgetKind): Budget-reward definition.
        inputs (RewardInputs): Detached per-group reward tensors.

    Returns:
        torch.Tensor: ``(G,)`` budget rewards in ``[0, 1]``.

    Raises:
        ValueError: If ``budget_kind`` is unrecognized.
    """
    if budget_kind is BudgetKind.PRUNE_RATIO:
        return 1.0 - inputs.keep_ratios  # (G,)
    if budget_kind is BudgetKind.PROB:
        return prob_budget_values(
            inputs.masks, inputs.scores, inputs.total_groups
        )  # (G,)
    raise ValueError(f"unknown budget_kind: {budget_kind!r}")


class RewardFunction(ABC):
    """Detached RLOO reward mapping one group's inputs to ``(G,)`` rewards."""

    @abstractmethod
    def __call__(self, inputs: RewardInputs) -> torch.Tensor:
        """Return the ``(G,)`` reward for one same-context rollout group.

        Args:
            inputs (RewardInputs): Detached per-group reward tensors.

        Returns:
            torch.Tensor: ``(G,)`` scalar rollout rewards.
        """
        raise NotImplementedError


class ConvexReward(RewardFunction):
    """v1 convex accuracy/budget reward ``(1 - lambda)*acc + lambda*budget``.

    For the ``prune_ratio`` budget this delegates to
    :func:`m242.policy.reward_values`, so it is byte-identical to the v1 reward
    (same op order and input validation).

    Attributes:
        budget_kind (BudgetKind): Budget-reward definition.
        lambda_cost (float): Convex budget weight in ``[0, 1]``.
    """

    def __init__(self, budget_kind: BudgetKind, lambda_cost: float) -> None:
        """Store the budget selector and convex weight.

        Args:
            budget_kind (BudgetKind): Budget-reward definition.
            lambda_cost (float): Convex budget weight in ``[0, 1]``.
        """
        self.budget_kind: BudgetKind = BudgetKind(budget_kind)
        self.lambda_cost: float = float(lambda_cost)

    def __call__(self, inputs: RewardInputs) -> torch.Tensor:
        """Combine accuracy and budget additively.

        Args:
            inputs (RewardInputs): Detached per-group reward tensors.

        Returns:
            torch.Tensor: ``(G,)`` convex rollout rewards.
        """
        if self.budget_kind is BudgetKind.PRUNE_RATIO:
            # v1 byte-identical: same math + validation as the original reward.
            return reward_values(
                inputs.answer_scores, inputs.keep_ratios, self.lambda_cost
            )  # (G,)
        budget: torch.Tensor = budget_values(self.budget_kind, inputs)  # (G,)
        lam: float = self.lambda_cost
        return (1.0 - lam) * inputs.answer_scores + lam * budget  # (G,)


class ProductReward(RewardFunction):
    """v3 multiplicative reward ``acc**(2*gamma) * budget**(2*(1-gamma))``.

    ``gamma == 0.5`` is exactly ``acc * budget``; ``gamma`` interpolates between a
    pure squared budget (``gamma == 0``) and a pure squared accuracy
    (``gamma == 1``).  ``torch.pow`` follows ``0 ** 0 == 1``, so the ``gamma in
    {0, 1}`` corners drop the unused factor cleanly even when its base is zero.

    Attributes:
        budget_kind (BudgetKind): Budget-reward definition.
        gamma (float): Accuracy/budget balance in ``[0, 1]`` (0.5 == acc*budget).
    """

    def __init__(self, budget_kind: BudgetKind, gamma: float = 0.5) -> None:
        """Store and range-check the budget selector and accuracy/budget balance.

        Args:
            budget_kind (BudgetKind): Budget-reward definition.
            gamma (float): Accuracy/budget balance in ``[0, 1]``.

        Raises:
            ValueError: If ``gamma`` is non-finite or outside ``[0, 1]``.
        """
        if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be finite and within [0, 1]")
        self.budget_kind: BudgetKind = BudgetKind(budget_kind)
        self.gamma: float = float(gamma)

    def __call__(self, inputs: RewardInputs) -> torch.Tensor:
        """Combine accuracy and budget multiplicatively.

        Args:
            inputs (RewardInputs): Detached per-group reward tensors.

        Returns:
            torch.Tensor: ``(G,)`` multiplicative rollout rewards in ``[0, 1]``.
        """
        acc: torch.Tensor = inputs.answer_scores  # (G,)
        budget: torch.Tensor = budget_values(self.budget_kind, inputs)  # (G,)
        acc_exponent: float = 2.0 * self.gamma
        budget_exponent: float = 2.0 * (1.0 - self.gamma)
        return acc.pow(acc_exponent) * budget.pow(budget_exponent)  # (G,)


class LogBarrierReward(RewardFunction):
    """Log-accuracy reward ``-budget * log(1 - acc + epsilon)``.

    The budget scales (and gates) a logarithmic barrier on accuracy: the reward
    grows increasingly steeply as ``acc -> 1``, capped by ``-log(epsilon)`` via
    the fixed :data:`LOG_BARRIER_EPSILON` floor, while dropping nothing
    (``budget == 0``) zeroes it -- a budget floor symmetric to
    :class:`ProductReward`'s accuracy floor.  There is no free knob (``epsilon``
    is fixed).

    At ``acc == 0`` the reward is ``-budget * log(1 + epsilon) ~ -1e-6 * budget``
    (negligibly negative); it rises to ``-budget * log(epsilon) ~ 13.8 * budget``
    as ``acc -> 1``.

    Attributes:
        budget_kind (BudgetKind): Budget-reward definition.
    """

    def __init__(self, budget_kind: BudgetKind) -> None:
        """Store the budget selector.

        Args:
            budget_kind (BudgetKind): Budget-reward definition.
        """
        self.budget_kind: BudgetKind = BudgetKind(budget_kind)

    def __call__(self, inputs: RewardInputs) -> torch.Tensor:
        """Scale a logarithmic budget barrier by accuracy.

        Args:
            inputs (RewardInputs): Detached per-group reward tensors.

        Returns:
            torch.Tensor: ``(G,)`` log-barrier rollout rewards.
        """
        acc: torch.Tensor = inputs.answer_scores  # (G,)
        budget: torch.Tensor = budget_values(self.budget_kind, inputs)  # (G,)
        # acc in [0, 1] -> 1 - acc + eps in [eps, 1 + eps] > 0, so the log is
        # always finite; the negation makes the reward grow as acc -> 1, and the
        # budget factor scales/gates it (dropping nothing -> zero reward).
        return -budget * torch.log(1.0 - acc + LOG_BARRIER_EPSILON)  # (G,)


def build_reward(config: TrainConfig) -> RewardFunction:
    """Construct the reward function selected by ``config``.

    Args:
        config (TrainConfig): Validated experiment configuration.

    Returns:
        RewardFunction: ``ConvexReward`` (v1 default), ``ProductReward`` (v3), or
        ``LogBarrierReward``, each parameterized by ``config.budget_kind``.

    Raises:
        ValueError: If ``config.reward_combine`` is unrecognized.
    """
    if config.reward_combine is RewardCombine.CONVEX:
        return ConvexReward(config.budget_kind, config.lambda_cost)
    if config.reward_combine is RewardCombine.PRODUCT:
        return ProductReward(config.budget_kind, config.reward_gamma)
    if config.reward_combine is RewardCombine.LOG_BARRIER:
        return LogBarrierReward(config.budget_kind)
    raise ValueError(f"unknown reward_combine: {config.reward_combine!r}")


# --- v4: regulated-accuracy transform ---------------------------------------
# An orthogonal, pre-combine reshape of the accuracy component: it maps
# ``answer_scores`` before the budget/combine (see ``rollout.context_loss``), so
# it composes with any RewardFunction above without changing it. Pure numerics
# (``answer_scores`` is already detached), so no autograd implication.


def smoothstep(position: torch.Tensor) -> torch.Tensor:
    """Cubic Hermite smoothstep clamped to ``[0, 1]``.

    ``smoothstep(p) = 3p^2 - 2p^3`` on ``[0, 1]``, clamped to ``0`` below and
    ``1`` above. C1-continuous (zero slope at both ends), so it joins the flat
    regions without a kink.

    Args:
        position (torch.Tensor): Position ``p`` (any shape); values outside
            ``[0, 1]`` are clamped before the cubic.

    Returns:
        torch.Tensor: Smoothstepped values in ``[0, 1]`` (same shape as input).
    """
    clamped: torch.Tensor = position.clamp(0.0, 1.0)
    return clamped * clamped * (3.0 - 2.0 * clamped)


# Smallest ``smoothness`` the smoothstep gate is ever evaluated at. The v5
# schedule sweeps smoothness toward 0 (a hard step at ``drop_point``), but 0
# itself divides by zero in :meth:`AccRegulator.multiplier`, so the schedule is
# floored here. At 1e-3 the transition window is a thousandth of the accuracy
# range -- indistinguishable from a step at the reward's precision, since ``acc``
# is a mean over a group of rollouts.
MIN_SMOOTHNESS: float = 1e-3


def _linear_schedule(
    global_step: int, total_steps: int, start: float, end: float
) -> float:
    """Linearly interpolate ``start`` -> ``end`` over optimizer steps.

    Shared by :func:`linear_lift` and :func:`linear_smoothness` so the two
    schedules cannot drift apart. A pure function of ``global_step``, so it needs
    no checkpoint state to survive a resume.

    Args:
        global_step (int): Current 0-indexed optimizer step (the step about to
            run); restored on resume.
        total_steps (int): Total optimizer steps over the whole run.
        start (float): Value at step 0.
        end (float): Value at the final step ``total_steps - 1``.

    Returns:
        float: Interpolated value in ``[min(start, end), max(start, end)]``.
    """
    denom: int = max(1, total_steps - 1)
    progress: float = min(1.0, max(0.0, global_step / denom))
    return start + (end - start) * progress


def linear_lift(
    global_step: int, total_steps: int, lift_start: float, lift_end: float
) -> float:
    """Linear ``lift`` schedule over optimizer steps (resume-safe).

    ``lift`` ramps linearly from ``lift_start`` (step 0) to ``lift_end`` (the
    final step ``total_steps - 1``). Being a pure function of the restored
    ``global_step``, it needs no checkpoint state to survive a resume.

    Args:
        global_step (int): Current 0-indexed optimizer step (the step about to
            run); restored on resume.
        total_steps (int): Total optimizer steps over the whole run.
        lift_start (float): Regulation strength at step 0.
        lift_end (float): Regulation strength at the final step.

    Returns:
        float: Interpolated ``lift`` in ``[min(start, end), max(start, end)]``.
    """
    return _linear_schedule(global_step, total_steps, lift_start, lift_end)


def linear_smoothness(
    global_step: int,
    total_steps: int,
    smoothness_start: float,
    smoothness_end: float,
) -> float:
    """Linear ``smoothness`` schedule over optimizer steps (resume-safe).

    The v5 curriculum anneals the smoothstep gate from soft to sharp: at
    ``smoothness == drop_point`` the transition spans ``[0, drop_point]`` (nearly
    linear regulation), and as smoothness shrinks the gate tightens toward a hard
    step at ``drop_point``. Complements :func:`linear_lift`, which instead ramps
    *how much* of the gate is applied; v5 holds lift fixed and sweeps this.

    The result is floored at :data:`MIN_SMOOTHNESS` so a schedule ending at 0 is
    realized as a numerically-safe near-step rather than a division by zero.

    Args:
        global_step (int): Current 0-indexed optimizer step; restored on resume.
        total_steps (int): Total optimizer steps over the whole run.
        smoothness_start (float): Transition width at step 0.
        smoothness_end (float): Transition width at the final step; ``0`` is
            allowed and clamps to :data:`MIN_SMOOTHNESS`.

    Returns:
        float: Interpolated smoothness, never below :data:`MIN_SMOOTHNESS`.
    """
    return max(
        MIN_SMOOTHNESS,
        _linear_schedule(global_step, total_steps, smoothness_start, smoothness_end),
    )


class AccRegulator:
    """Time-scheduled reshape of the accuracy reward component.

    Maps ``acc -> acc * (lift * m(acc) + (1 - lift))`` where ``m(acc)`` is a gate
    that penalizes accuracy below ``drop_point``. The ``lift`` schedule (see
    :func:`linear_lift`) ramps the regulation in over training. Applied to the
    detached ``answer_scores`` upstream of the budget/combine, so it composes
    with any :class:`RewardFunction` without touching it and carries no autograd
    implication.

    The gate ``m(acc)`` is one of:

    * ``smoothstep`` -- cubic over ``[drop_point - smoothness, drop_point]``:
      ``m = smoothstep((acc - drop_point)/smoothness + 1)``; ``m == 1`` at/above
      ``drop_point`` and ``m == 0`` a full ``smoothness`` below it.
    * ``sigmoid`` -- ``m = sigmoid(sharpness * (acc - drop_point))`` (centered at
      ``drop_point``).

    Both are monotonic increasing in ``acc`` (never invert the accuracy
    ordering), and ``m <= 1`` gives ``R <= acc <= 1``.

    Attributes:
        shape (AccTransform): Active gate (``smoothstep`` or ``sigmoid``).
        drop_point (float): Regulation threshold ``d`` in ``[0, 1]``.
        smoothness (float): Smoothstep transition width below ``d`` (> 0).
        sharpness (float): Sigmoid steepness centered at ``d`` (> 0).
    """

    def __init__(
        self,
        shape: AccTransform,
        drop_point: float,
        smoothness: float,
        sharpness: float,
    ) -> None:
        """Store and range-check the gate shape and its parameters.

        Args:
            shape (AccTransform): Active gate; must not be ``AccTransform.NONE``.
            drop_point (float): Regulation threshold ``d`` in ``[0, 1]``.
            smoothness (float): Positive smoothstep transition width.
            sharpness (float): Positive sigmoid steepness.

        Raises:
            ValueError: If ``shape`` is ``NONE`` or a parameter is out of range.
        """
        resolved_shape: AccTransform = AccTransform(shape)
        if resolved_shape is AccTransform.NONE:
            raise ValueError("AccRegulator requires a non-none shape")
        if not math.isfinite(drop_point) or not 0.0 <= drop_point <= 1.0:
            raise ValueError("drop_point must be finite and within [0, 1]")
        if not math.isfinite(smoothness) or smoothness <= 0.0:
            raise ValueError("smoothness must be finite and positive")
        if not math.isfinite(sharpness) or sharpness <= 0.0:
            raise ValueError("sharpness must be finite and positive")
        self.shape: AccTransform = resolved_shape
        self.drop_point: float = float(drop_point)
        self.smoothness: float = float(smoothness)
        self.sharpness: float = float(sharpness)

    def multiplier(
        self, acc: torch.Tensor, smoothness: float | None = None
    ) -> torch.Tensor:
        """Return the un-lifted gate ``m(acc)`` in ``[0, 1]``.

        Args:
            acc (torch.Tensor): ``(G,)`` accuracy component in ``[0, 1]``.
            smoothness (float | None): Transition width for the smoothstep gate,
                overriding the constructor value. Used by the v5 smoothness
                schedule (:func:`linear_smoothness`); ``None`` keeps the static
                ``self.smoothness``. Ignored by the sigmoid gate.

        Returns:
            torch.Tensor: ``(G,)`` gate values ``m`` in ``[0, 1]``.
        """
        if self.shape is AccTransform.SMOOTHSTEP:
            # Transition window [d - smoothness, d]: position == 1 at acc == d
            # (full pass) and position == 0 at acc == d - smoothness (crush).
            width: float = self.smoothness if smoothness is None else smoothness
            position: torch.Tensor = (acc - self.drop_point) / width + 1.0
            return smoothstep(position)
        return torch.sigmoid(self.sharpness * (acc - self.drop_point))

    def __call__(
        self, acc: torch.Tensor, lift: float, smoothness: float | None = None
    ) -> torch.Tensor:
        """Apply the scheduled regulation to the accuracy component.

        Args:
            acc (torch.Tensor): ``(G,)`` detached accuracy component in ``[0, 1]``.
            lift (float): Regulation strength; ``0`` is the identity ``R = acc``,
                ``1`` the full gate ``R = acc * m``.
            smoothness (float | None): Current scheduled transition width, or
                ``None`` to use the static constructor value.

        Returns:
            torch.Tensor: ``(G,)`` regulated accuracy ``R = acc * (lift*m + (1 -
            lift))`` in ``[0, 1]``.
        """
        gate: torch.Tensor = self.multiplier(acc, smoothness)  # (G,)
        lifted: torch.Tensor = lift * gate + (1.0 - lift)  # (G,)
        return acc * lifted  # (G,)


def build_acc_regulator(config: TrainConfig) -> AccRegulator | None:
    """Construct the accuracy regulator selected by ``config``, or ``None``.

    Args:
        config (TrainConfig): Validated experiment configuration.

    Returns:
        AccRegulator | None: ``None`` when ``config.acc_transform`` is ``none``
        (the untransformed default), otherwise a configured regulator.
    """
    if config.acc_transform is AccTransform.NONE:
        return None
    return AccRegulator(
        config.acc_transform,
        config.reg_drop_point,
        config.reg_smoothness,
        config.reg_sharpness,
    )
