# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Clamp an adaptive keep mask down to what the model's context window holds.

Why this exists
---------------
The RL budget reward is denominated in a **ratio**: ``budget = sum over dropped
groups of (1 - p_i) / N``, where ``N`` is *that video's own* token count. A
300-frame video keeping 60% and a 64-frame video keeping 60% therefore pay the
identical penalty, even though the first costs ~5x the tokens. The context
window, by contrast, is an **absolute** limit.

That mismatch is the whole bug. Nothing in the reward prices absolute length, so
an adaptive policy is free to concentrate its budget on its single longest
video, and it demonstrably learns to: M2.4 v6's ``alin/v15`` m=2 cell overflowed
at 292,799 tokens (e004) and then *harder* at 319,174 (e006) while its **mean
keep was falling** (0.4428 -> 0.4010 -> 0.2635). Mean keep does not predict
overflow; a different cell validated cleanly at mean keep 0.4984.

Who applies it
--------------
Originally the adaptive path only. **Since M3.3 v2, the fixed-k branches too** --
:meth:`~eval.models.multires.backends.QformerBackend._clamp_to_context` is called
once after the whole selection block, so ``threshold``, ``coarse_in_budget`` and
plain ratio ``topk`` all pass through it.

That reversed an earlier decision, and the reasoning is worth keeping because
the earlier decision was not wrong on its own terms. The argument against was
that a rung's ``k`` *is* its identity: the Pareto gate interpolates the fixed-k
frontier to find the accuracy bar at a given budget, so a rung whose real keep
differs from its label puts the bar at the wrong x-coordinate. Two real cases,
at different geometries:

* validation ``k=0.5`` packed **263,359** tokens -> clamped it keeps ~0.47 while
  still filed under 0.5;
* HLVid ``k=0.6`` is **276,480** of 460,800 -> clamped it is ~0.54. (HLVid
  ``k=0.5`` is 230,400, comfortably under budget, and does not clamp at all.)

What changed is the alternative it was being weighed against. Not clamping does
not *keep* the rung honest -- it loses the sample outright, and loses it
**silently**: lmms-eval catches the per-sample exception and writes an empty
response, so the cell scores a wrong answer and the job still exits ``0:0``. At
M3.3 v2's geometry that is not a corner case; HLVid at 1440p x 256 frames is
~460,800 tokens at full keep, 1.76x the window, so every rung above ~0.54 would
produce no data at all. A mislabelled rung beats no rung, provided the mislabel
is **visible** -- which is what the honesty requirement below is for. The report
plots a clamped rung at the keep it actually packed, or drops it, but is never
left trusting ``k``.

Still exempt: the **occlusion arms** (blackout / noise / dim and their
``*_embed`` variants). They pack the full dense grid and use the mask only to
choose which patches to occlude, so ``kept + coarse`` is not the bill being
packed and trimming the mask would perturb the ablation while freeing zero
tokens. Their cost is fixed by geometry; if it overflows, the fix is fewer
frames or lower resolution.

Honesty requirement
-------------------
A clamped run reports a keep ratio the policy did **not** choose. Every caller
must persist :attr:`ClampResult.clamped` and the before/after counts, or this
trades a loud failure for a silent distortion at exactly the high-cost operating
points that overflow already biases against. Returning the counts rather than
just the mask is deliberate: it makes the recording hard to skip.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

# Qwen3.5-4B's window, shared by visual and text tokens. Mirrors
# ``stove.video_geometry.CONTEXT_LIMIT_TOKENS``; restated rather than imported so
# this module stays free of the geometry package (it is imported by both the
# training-side verifier and the eval-side backends).
CONTEXT_LIMIT_TOKENS: int = 262_144

# Fraction of the window an adaptive policy may spend. The remaining 5% (~13k
# tokens) covers the prompt plus chat scaffolding.
#
# 5% and not the 4,096 of ``TEXT_BUDGET_TOKENS``: that constant's own comment
# records a visual-only check passing at 261,120 <= 262,144 and then dying at
# runtime on 263,359 once the prompt was added. Long LongVideoBench prompts vary
# by more than a 1.6% reserve absorbs, and the cost of clamping ~13k tokens
# early is a rounding error against losing the sample outright.
CONTEXT_CLAMP_FRACTION: float = 0.95


class ClampResult(NamedTuple):
    """Outcome of one clamp attempt, including what it cost.

    Attributes:
        mask (torch.Tensor): ``(L, gh, gw)`` bool keep mask. The input mask
            unchanged when ``clamped`` is False, otherwise a strict subset of it.
        clamped (bool): Whether any group was dropped to fit the window.
        tokens_before (int): ``kept_before + coarse_tokens``, the bill that would
            have been packed.
        tokens_after (int): ``kept_after + coarse_tokens``, the bill actually
            packed. Equals ``tokens_before`` when ``clamped`` is False.
        kept_before (int): Fine groups the policy chose.
        kept_after (int): Fine groups that survived the clamp.
    """

    mask: torch.Tensor  # (L, gh, gw) bool
    clamped: bool
    tokens_before: int
    tokens_after: int
    kept_before: int
    kept_after: int


def context_token_budget(
    context_limit: int = CONTEXT_LIMIT_TOKENS,
    fraction: float = CONTEXT_CLAMP_FRACTION,
) -> int:
    """Tokens an adaptive policy may spend on one video.

    Args:
        context_limit (int): Model context window in tokens.
        fraction (float): Share of the window available to visual tokens.

    Returns:
        int: Floor of ``context_limit * fraction``.

    Raises:
        ValueError: If ``fraction`` is outside ``(0, 1]`` or ``context_limit``
            is not positive.
    """
    if context_limit <= 0:
        raise ValueError(f"context_limit must be positive, got {context_limit}")
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    return int(context_limit * fraction)


def clamp_keep_to_context(
    logits: torch.Tensor,
    mask: torch.Tensor,
    coarse_tokens: int,
    context_limit: int = CONTEXT_LIMIT_TOKENS,
    fraction: float = CONTEXT_CLAMP_FRACTION,
) -> ClampResult:
    """Drop the lowest-scoring kept groups until the token bill fits the window.

    Coarse tokens are charged but never dropped -- they are always-kept by
    construction (``scores=None, all_kept=True`` at deploy), so the only lever is
    the fine grid. Selection is by descending logit among the groups the policy
    already kept, so the clamp removes what the policy itself ranked lowest;
    groups it had already dropped stay dropped and cannot be revived.

    Args:
        logits (torch.Tensor): ``(L, gh, gw)`` per-group scores that produced
            ``mask``. Only the relative order among kept groups is used, so raw
            logits and sigmoid probabilities give identical results.
        mask (torch.Tensor): ``(L, gh, gw)`` bool keep mask from the gate.
        coarse_tokens (int): ``C = L * cgh * cgw``, always-kept whole-frame
            tokens; ``0`` when ``coarse_m == 0``.
        context_limit (int): Model context window in tokens.
        fraction (float): Share of the window available to visual tokens.

    Returns:
        ClampResult: The (possibly reduced) mask and the before/after counts.

    Raises:
        ValueError: If ``logits`` and ``mask`` disagree in shape, or
            ``coarse_tokens`` is negative.
        RuntimeError: If the coarse tier alone exceeds the budget. Dropping fine
            groups cannot help then -- the fix is fewer frames or a smaller
            ``coarse_m``, which is a configuration decision, not a runtime one.
    """
    if logits.shape != mask.shape:
        raise ValueError(
            f"logits {tuple(logits.shape)} and mask {tuple(mask.shape)} must match"
        )
    if coarse_tokens < 0:
        raise ValueError(f"coarse_tokens must be >= 0, got {coarse_tokens}")

    budget: int = context_token_budget(context_limit, fraction)
    kept_before: int = int(mask.sum().item())
    tokens_before: int = kept_before + coarse_tokens

    if tokens_before <= budget:
        return ClampResult(
            mask=mask,
            clamped=False,
            tokens_before=tokens_before,
            tokens_after=tokens_before,
            kept_before=kept_before,
            kept_after=kept_before,
        )

    allowance: int = budget - coarse_tokens
    if allowance < 0:
        raise RuntimeError(
            f"coarse tier alone needs {coarse_tokens} tokens against a budget of "
            f"{budget} ({fraction:.0%} of {context_limit}); dropping fine groups "
            "cannot fit this. Reduce the frame count or coarse_m."
        )

    flat_logits: torch.Tensor = logits.reshape(-1)  # (L*gh*gw,)
    flat_mask: torch.Tensor = mask.reshape(-1)  # (L*gh*gw,)
    kept_idx: torch.Tensor = flat_mask.nonzero(as_tuple=True)[0]  # (kept_before,)
    # stable=True so ties resolve by grid position rather than arbitrarily --
    # a clamped run must be reproducible from the same checkpoint and input.
    order: torch.Tensor = torch.argsort(  # (kept_before,)
        flat_logits[kept_idx], descending=True, stable=True
    )
    survivors: torch.Tensor = kept_idx[order[:allowance]]  # (allowance,)

    clamped_flat: torch.Tensor = torch.zeros_like(flat_mask)  # (L*gh*gw,)
    clamped_flat[survivors] = True
    kept_after: int = int(clamped_flat.sum().item())

    return ClampResult(
        mask=clamped_flat.reshape(mask.shape),
        clamped=True,
        tokens_before=tokens_before,
        tokens_after=kept_after + coarse_tokens,
        kept_before=kept_before,
        kept_after=kept_after,
    )
