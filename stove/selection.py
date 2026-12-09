# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Differentiable top-K estimators (M2.1).

Each estimator turns grad-capable per-merged-group ``logits`` (shape
``(L, gh, gw)``, ``L = grid_t``, one score per Qwen merged token by
construction; see ``methods/siglip2_tile.py``) into one or more
:class:`GatePass` objects that a training forward consumes. An estimator
owns *only* the score -> (keep, gate) math; the actual ViT encode / merge /
LLM forward lives in :mod:`train_step`.

Contract shared by all three:

* Hard top-K at INFERENCE for every estimator -- the ``keep_grid`` returned
  here is exactly ``frame_global_topk`` (the same selection the eval path
  uses), so nothing about inference changes.
* The multiplicative ``gate`` is aligned to the surviving merged tokens'
  row order:
    - sparse (``dense=False``, STE/MC): ``(G,)`` over the K kept groups in
      ``(t, gi, gj)`` raster alive order == ``scores[keep_grid]`` ==
      ``group_aligned_merge`` output order (verified bit-aligned).
    - dense  (``dense=True``, C): ``(N,)`` over ALL groups in ``(t, gi, gj)``
      raster order == ``merge_all_groups`` output order.

Gradient-math note (the doc's `mc_perturbed_forward` bug this fixes): a
plain index-gather ``merged[keep]`` is piecewise-constant in the scores, so
the gate MUST multiply into the surviving tokens for any gradient to reach
the pruner. The STE gate ``1 + s - s.detach()`` is 1.0 in the forward
(so the pruned forward is byte-identical to hard prune) but passes
``d gate/d score = 1`` in the backward. See
``tests/test_selection.py`` for the finite-difference / autograd checks.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator, Optional

import torch

from stove.topk import frame_global_threshold, frame_global_topk


@dataclass
class GatePass:
    """One differentiable forward pass's selection state.

    Attributes:
        keep_grid: ``(L, gh, gw)`` bool. Which merged groups survive to the
            forward (sparse) or the hard-top-K keep for inference/metrics
            (dense). Exactly ``frame_global_topk(logits, keep_ratio)``.
        gate: multiplicative gate on the surviving merged tokens, aligned to
            their row order. ``(G,)`` over kept groups when ``dense`` is
            False; ``(N,)`` over all groups when ``dense`` is True.
        dense: True -> run all N groups and weight every token by ``gate``
            (estimator C, "mask not prune"); False -> gather K groups and
            gate the kept tokens (STE / MC).
        reg: optional per-pass, grad-capable regularizer the estimator itself
            contributes to the loss (e.g. Sigmoid2's KL-to-target-rate budget).
            None for STE / sigmoid / MC. The step scales it by 1/n_passes and
            adds it to the total loss.
    """

    keep_grid: torch.Tensor
    gate: torch.Tensor
    dense: bool
    reg: Optional[torch.Tensor] = None


class EstimatorBase(ABC):
    """Base class for differentiable-top-K estimators (STE / sigmoid / MC).

    A concrete estimator turns grad-capable per-merged-group ``logits`` into one
    or more :class:`GatePass` objects (see the module docstring). Subclassing this
    ABC makes conformance NOMINAL and enforced at instantiation (an estimator
    missing ``passes`` / ``n_passes`` can't be constructed), so the training step
    depends on ``EstimatorBase`` directly -- no structural Protocol +
    ``runtime_checkable`` conformance test needed. ``name`` / ``dense`` are
    concrete-class details, not part of the abstract contract. Defined here (with
    the estimators) so ``training`` imports it *downward* -- no layering inversion.
    """

    @property
    @abstractmethod
    def n_passes(self) -> int:
        """Forward passes per training step (1 for STE/sigmoid, M for MC)."""
        ...

    @abstractmethod
    def passes(
        self,
        logits: torch.Tensor,  # (L, gh, gw) grad-capable
        keep_ratio: float,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> Iterator[GatePass]:
        """Yield the (keep, gate, dense) selection passes for one training step."""
        ...


class STEEstimator(EstimatorBase):
    """A -- straight-through estimator.

    Sparse hard-K forward; identity-in-forward gate ``1 + s - s.detach()``
    on the K kept tokens (``s = sigmoid(logit)``). Gradient reaches only the
    K kept scores (dropped patches are structurally zero -- A's re-rank-only
    blind spot, the reason C and D exist). Zero overhead vs plain hard prune.
    """

    dense: bool = False
    n_passes: int = 1
    name: str = "ste"

    def passes(
        self,
        logits: torch.Tensor,  # (L, gh, gw) grad-capable
        keep_ratio: float,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> Iterator[GatePass]:
        del generator  # deterministic
        scores: torch.Tensor = torch.sigmoid(logits)  # (L, gh, gw)
        keep: torch.Tensor = frame_global_topk(logits.detach(), keep_ratio)
        s_kept: torch.Tensor = scores[keep]  # (G,) grad, (t,gi,gj) alive order
        # STE: value 1.0 in forward (byte-identical to hard prune), d/ds = 1.
        gate: torch.Tensor = 1.0 + s_kept - s_kept.detach()  # (G,)
        yield GatePass(keep_grid=keep, gate=gate, dense=False)


class SigmoidGateEstimator(EstimatorBase):
    """C -- relaxed sigmoid soft-gate ("mask, not prune").

    Dense forward over ALL N merged tokens, each weighted by the REAL
    (non-STE) soft gate ``sigmoid((score - threshold)/tau)`` centered on the
    same frame-global K-th-score boundary the hard top-K uses. ``tau`` is
    annealed large->small over training by the loop (set :attr:`tau` each
    step). Exact gradient to every score; hard top-K at inference (via
    :attr:`keep_grid`), so C carries a train->inference gap by design.
    """

    dense: bool = True
    n_passes: int = 1
    name: str = "sigmoid"

    def __init__(self, tau: float) -> None:
        self.tau: float = float(tau)

    def passes(
        self,
        logits: torch.Tensor,  # (L, gh, gw) grad-capable
        keep_ratio: float,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> Iterator[GatePass]:
        del generator  # deterministic
        scores: torch.Tensor = torch.sigmoid(logits)  # (L, gh, gw) grad
        # Detach the threshold: never route gradient through the (piecewise-
        # constant) top-K boundary; the smooth path is the sigmoid itself.
        thr: torch.Tensor = frame_global_threshold(scores.detach(), keep_ratio)  # 0-d
        gate_grid: torch.Tensor = torch.sigmoid(
            (scores - thr) / self.tau
        )  # (L, gh, gw) grad, ALL groups
        gate: torch.Tensor = gate_grid.reshape(-1)  # (N,) (t,gi,gj) order
        keep: torch.Tensor = frame_global_topk(logits.detach(), keep_ratio)
        yield GatePass(keep_grid=keep, gate=gate, dense=True)


class Sigmoid2GateEstimator(EstimatorBase):
    """C2 -- stochastic hard-concrete dense gate with an estimator-owned budget.

    A collapse-resistant successor to :class:`SigmoidGateEstimator`. The plain
    sigmoid gate ``sigmoid((score - thr)/tau)`` COLLAPSES: if the pruner drives
    the scores to a uniform value, ``thr`` (the K-th-largest) tracks them, so
    every gate is ``sigmoid(0)=0.5`` -- no selection, all N tokens kept at half
    weight, a low-loss basin the dense + text-dominated objective actively
    rewards (observed ``grad_norm=0.000`` + eval 0.48; tau-anneal is powerless
    since ``sigmoid(0)=0.5`` for any tau). This rework removes that fixed point:

    * **Absolute threshold** -- the gate keys off the ABSOLUTE logit plus a
      CONSTANT hard-concrete offset (Louizos et al. 2018), NOT the
      data-dependent K-th-largest, so a uniform score SHIFT moves every gate
      (the threshold-tracking flat direction is gone).
    * **Stochastic gate** -- one hard-concrete sample per step. At uniform
      logits each token is an independent Bernoulli(~keep_ratio), so a forward
      zeros ~(1-keep_ratio) of the visual EMBEDDINGS (genuine content removal,
      not an attention mask -> the linear-attn mask-ignored gotcha does not
      leak it back): the frozen LLM sees a random subset -> higher loss, so the
      uniform state is no longer free.
    * **Estimator-owned budget** (returned as :attr:`GatePass.reg`) -- a
      two-sided ``KL(rho || keep_ratio)`` on the closed-form expected keep prob
      ``rho`` pins the keep rate with an always-on gradient (independent of the
      task loss), so the system can never sit at zero gradient. This REPLACES
      the loop-level ``score_reg`` hinge and couples the anti-collapse to the
      one estimator that needs it.

    Gradient reaches ALL N scores (the soft hard-concrete band + the smooth
    budget), fixing STE's kept-only blind spot -- the reason a dense gate was
    attempted. Hard top-K at inference (:attr:`GatePass.keep_grid`), so it
    carries a train->inference gap by design. ``tau`` is the concrete
    temperature ``beta`` (annealed large->small by the loop, reusing the tau
    knobs).

    Note: expected to be less collapse-resistant than the sparse MCPerturbed v2 --
    a DENSE gate leaves the uniform state a neutral saddle (zeroed-but-still-
    positioned tokens leak to the frozen LLM), so escape relies on stochastic
    symmetry-breaking + the weak task signal rather than a hard high-loss
    penalty. Kept for the dense-vs-sparse A/B.

    Attributes:
        tau (float): concrete temperature ``beta`` (annealed; >0).
        budget_weight (float): weight on the KL-to-target-rate budget term.
        gamma (float): hard-concrete lower stretch bound (<0).
        zeta (float): hard-concrete upper stretch bound (>1).
        eps (float): numerical floor for uniform draws / log clamps.
    """

    dense: bool = True
    n_passes: int = 1
    name: str = "sigmoid2"

    def __init__(
        self,
        tau: float,
        *,
        budget_weight: float = 1.0,
        gamma: float = -0.1,
        zeta: float = 1.1,
        eps: float = 1e-6,
    ) -> None:
        """Build the stochastic hard-concrete dense gate.

        Args:
            tau (float): concrete temperature ``beta`` (annealed each step).
            budget_weight (float): weight on the KL-to-target-rate budget.
            gamma (float): hard-concrete lower stretch bound (<0; Louizos -0.1).
            zeta (float): hard-concrete upper stretch bound (>1; Louizos 1.1).
            eps (float): numerical floor for the uniform draw + log clamps.
        """
        self.tau: float = float(tau)
        self.budget_weight: float = float(budget_weight)
        self.gamma: float = float(gamma)
        self.zeta: float = float(zeta)
        self.eps: float = float(eps)

    def passes(
        self,
        logits: torch.Tensor,  # (L, gh, gw) grad-capable
        keep_ratio: float,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> Iterator[GatePass]:
        """Yield one stochastic hard-concrete dense pass + its budget reg."""
        beta: float = max(self.tau, self.eps)  # avoid /0 as tau anneals -> 0
        # ---- stochastic hard-concrete gate (dense, all N groups) ----
        # z = clamp(stretch(sigmoid((logit(u) + logits)/beta)), 0, 1); atoms at
        # 0 and 1 give genuine drop/keep, the [0,1] interior a soft gradient.
        u: torch.Tensor = torch.empty_like(logits).uniform_(
            self.eps, 1.0 - self.eps, generator=generator
        )  # (L, gh, gw)
        s: torch.Tensor = torch.sigmoid(
            (torch.log(u) - torch.log1p(-u) + logits) / beta
        )  # (L, gh, gw) binary-concrete
        sbar: torch.Tensor = s * (self.zeta - self.gamma) + self.gamma  # stretch
        z: torch.Tensor = sbar.clamp(0.0, 1.0)  # (L, gh, gw) hard-concrete gate
        gate: torch.Tensor = z.reshape(-1)  # (N,) (t, gi, gj) order
        # ---- estimator-owned two-sided budget KL(rho || keep_ratio) ----
        # pi_i = P(z_i>0) closed-form (Louizos), smooth in EVERY logit -> gives
        # gradient to all scores even where the z-sample clamped to an atom.
        offset: float = beta * math.log(-self.gamma / self.zeta)  # const < 0
        pi: torch.Tensor = torch.sigmoid(logits - offset)  # (L, gh, gw)
        rho: torch.Tensor = pi.mean().clamp(self.eps, 1.0 - self.eps)  # 0-d, grad
        r: torch.Tensor = logits.new_tensor(keep_ratio).clamp(
            self.eps, 1.0 - self.eps
        )  # 0-d
        kl: torch.Tensor = (
            rho * (rho / r).log() + (1.0 - rho) * ((1.0 - rho) / (1.0 - r)).log()
        )  # Bernoulli KL(rho||r), two-sided
        reg: torch.Tensor = self.budget_weight * kl  # 0-d, grad-capable
        keep: torch.Tensor = frame_global_topk(logits.detach(), keep_ratio)
        yield GatePass(keep_grid=keep, gate=gate, dense=True, reg=reg)


class LeakyGateEstimator(EstimatorBase):
    """Leaky top-K gate -- pass relevant patches, SUPPRESS (don't zero) the rest.

    A deliberately simple, leaky-ReLU-style gate: a patch whose score is ABOVE
    the frame-global top-K threshold passes a gate INTERPOLATED between its raw
    score and ``1.0`` by ``beta`` (raising the kept token toward full magnitude),
    while a patch below the threshold is heavily suppressed by a small factor
    ``alpha`` (not zeroed). The (leaky) gate then multiplies every merged token::

        gate_i = beta*score_i + (1 - beta)   if score_i >  thr   (relevant: raised toward 1)
        gate_i = alpha * score_i             if score_i <= thr   (irrelevant: suppressed)

    where ``score = sigmoid(logit)`` and ``thr`` is the detached K-th-largest
    score (the same boundary the hard top-K uses at inference). The kept branch is
    a convex combination of the raw ``score`` and ``1.0``: ``beta=1`` passes the
    raw score through unchanged, ``beta=0`` lifts every kept token to full
    magnitude ``1.0`` -- so smaller ``beta`` RAISES the kept gate, countering the
    ``sigmoid(logit)<1`` attenuation the frozen LLM (adapted to full-magnitude
    visual tokens) was not trained for. Both branches are LINEAR in the score, so
    gradient reaches EVERY patch (slope ``beta`` above, ``alpha`` below) -- fixing
    STE's kept-only blind spot -- while the detached mask keeps the boundary
    itself gradient-free. (``beta=1`` is the original leaky gate; ``beta=0``
    recovers :class:`Leaky2GateEstimator`'s detached full-magnitude kept branch.)

    Vs the plain sigmoid gate (which pins to 0.5 at a uniform-score collapse,
    preserving ~half the visual signal -> a low-loss basin) a uniform collapse
    here suppresses ALL tokens to ``alpha*score`` (near-zero for small alpha), so
    the frozen LLM loses the visual stream -> higher loss -> more pressure to
    lift relevant scores above the threshold. Small ``alpha`` -> closer to
    hard-prune (more collapse-resistant, weaker dropped-token grad); larger
    ``alpha`` -> more dropped-token gradient but a leakier, more sigmoid-like
    collapse. Dense (all N tokens weighted); hard top-K at inference, so it
    carries a train->inference gap like the other soft gates.

    Attributes:
        alpha (float): suppression factor for below-threshold scores (0<alpha<1).
        beta (float): kept-gate raise factor -- interpolates the above-threshold
            gate between the raw ``score`` (``beta=1``) and full magnitude ``1.0``
            (``beta=0``); smaller ``beta`` raises the kept gate. 0<=beta<=1.
    """

    dense: bool = True
    n_passes: int = 1
    name: str = "leaky"

    def __init__(self, alpha: float = 0.1, beta: float = 1.0) -> None:
        """Build the leaky top-K gate.

        Args:
            alpha (float): multiplier on below-threshold scores (small -> heavy
                suppression; 0<alpha<1).
            beta (float): kept-gate raise factor -- interpolates the above-
                threshold gate between the raw ``score`` (``beta=1``, default:
                original leaky, no raise) and full magnitude ``1.0`` (``beta=0``);
                smaller ``beta`` raises the kept gate. 0<=beta<=1.
        """
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)

    def passes(
        self,
        logits: torch.Tensor,  # (L, gh, gw) grad-capable
        keep_ratio: float,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> Iterator[GatePass]:
        """Yield the single dense leaky-top-K pass."""
        del generator  # deterministic
        scores: torch.Tensor = torch.sigmoid(logits)  # (L, gh, gw) grad, [0,1]
        # Detach the threshold AND the above/below mask: the boundary is
        # piecewise-constant (no gradient); the smooth path is the score itself.
        thr: torch.Tensor = frame_global_threshold(scores.detach(), keep_ratio)  # 0-d
        above: torch.Tensor = scores.detach() > thr  # (L, gh, gw) bool, detached
        # Kept: beta*score + (1-beta) -- the raw score raised toward 1.0 by beta
        # (beta=1: raw score; beta=0: full magnitude 1.0). Dropped: alpha*score
        # (suppressed, nonzero). Both linear in the score (slope beta above,
        # alpha below), so gradient reaches every patch.
        gate_grid: torch.Tensor = torch.where(
            above, self.beta * scores + (1 - self.beta), self.alpha * scores
        )  # (L, gh, gw) grad
        gate: torch.Tensor = gate_grid.reshape(-1)  # (N,) (t, gi, gj) order
        keep: torch.Tensor = frame_global_topk(logits.detach(), keep_ratio)
        yield GatePass(keep_grid=keep, gate=gate, dense=True)


class Leaky2GateEstimator(EstimatorBase):
    """Leaky top-K gate variant that passes kept tokens at FULL magnitude.

    Identical to :class:`LeakyGateEstimator` except the above-threshold branch is
    a constant ``1.0`` instead of the raw ``score``::

        gate_i = 1.0               if score_i >  thr    (relevant: full magnitude)
        gate_i = alpha * score_i   if score_i <= thr    (irrelevant: suppressed)

    So the kept (relevant) tokens are NOT attenuated by ``sigmoid(logit)<1`` --
    they pass at unit magnitude like hard-prune / STE -- while the dropped tokens
    are still leaked at ``alpha*score`` (dense, all N tokens kept in-sequence).
    This isolates the kept-token attenuation that :class:`LeakyGateEstimator`
    conflates with the drop suppression: at matched ``alpha``, ``leaky2 - leaky``
    is the cost of scaling the kept tokens by ``score`` instead of ``1.0``.

    Gradient reaches the below-threshold scores (slope ``alpha``); the kept branch
    is a detached constant so it contributes no score gradient (the kept-token
    blind spot STE also has). Hard top-K at inference like the other soft gates.

    Attributes:
        alpha (float): suppression factor for below-threshold scores (0<=alpha<=1).
    """

    dense: bool = True
    n_passes: int = 1
    name: str = "leaky2"

    def __init__(self, alpha: float = 0.1) -> None:
        """Build the full-magnitude-kept leaky gate.

        Args:
            alpha (float): multiplier on below-threshold scores (small -> heavy
                suppression; 0<=alpha<=1).
        """
        self.alpha: float = float(alpha)

    def passes(
        self,
        logits: torch.Tensor,  # (L, gh, gw) grad-capable
        keep_ratio: float,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> Iterator[GatePass]:
        """Yield the single dense leaky pass with kept tokens at unit magnitude."""
        del generator  # deterministic
        scores: torch.Tensor = torch.sigmoid(logits)  # (L, gh, gw) grad, [0,1]
        thr: torch.Tensor = frame_global_threshold(scores.detach(), keep_ratio)  # 0-d
        above: torch.Tensor = scores.detach() > thr  # (L, gh, gw) bool, detached
        # Kept -> 1.0 (full magnitude, detached constant); dropped -> alpha*score
        # (suppressed, linear in the score so gradient reaches the dropped patches).
        gate_grid: torch.Tensor = torch.where(
            above, torch.ones_like(scores, dtype=scores.dtype), self.alpha * scores
        )  # (L, gh, gw) grad
        gate: torch.Tensor = gate_grid.reshape(-1)  # (N,) (t, gi, gj) order
        keep: torch.Tensor = frame_global_topk(logits.detach(), keep_ratio)
        yield GatePass(keep_grid=keep, gate=gate, dense=True)


class LeakySTEEstimator(EstimatorBase):
    """Leaky top-K gate with a STRAIGHT-THROUGH kept branch (full magnitude + grad).

    Combines :class:`STEEstimator`'s kept-token gate with
    :class:`LeakyGateEstimator`'s below-threshold suppression, DENSE (all N tokens
    stay in-sequence)::

        gate_i = 1 + s_i - s_i.detach()   if score_i >  thr   (kept: value 1.0, d/ds=1)
        gate_i = alpha * s_i              if score_i <= thr   (pruned: suppressed, d/ds=alpha)

    where ``s = sigmoid(logit)`` and ``thr`` is the detached K-th-largest score
    (the boundary the hard top-K uses at inference). This fixes the two flaws of
    :class:`LeakyGateEstimator` observed in v8:

    1. **Full-magnitude kept tokens** -- the kept branch is value ``1.0`` in the
       forward, not ``sigmoid(logit) < 1``. leaky attenuated EVERY kept token by
       its sigmoid, so the frozen LLM (adapted in step 1 to full-magnitude visual
       tokens) saw a shrunken stream -> high train loss + exploding grad_norm.
    2. **Kept branch carries gradient** -- unlike :class:`Leaky2GateEstimator`
       (kept = a DETACHED constant ``1.0``, no score gradient), the straight-
       through form ``1 + s - s.detach()`` passes ``d gate/d s = 1`` while keeping
       the forward value at ``1.0``. So the scorer learns from the kept tokens
       (via STE) AND the ``alpha``-suppressed dropped tokens (slope ``alpha``) --
       gradient reaches EVERY token, with no kept-token blind spot.

    Still a DENSE, POST-MERGE gate (it multiplies the merged tokens, AFTER the Qwen
    ViT self-attention + spatial merger): it does NOT remove the information that
    dropped patches leaked into kept tokens inside the ViT -- that would need a
    pre-ViT gate (a separate axis). Hard top-K at inference like the other soft
    gates, so it carries a train->inference gap by design.

    Attributes:
        alpha (float): suppression factor for below-threshold scores (0<=alpha<=1).
    """

    dense: bool = True
    n_passes: int = 1
    name: str = "leaky_ste"

    def __init__(self, alpha: float = 0.1) -> None:
        """Build the leaky gate with a straight-through kept branch.

        Args:
            alpha (float): multiplier on below-threshold scores (small -> heavy
                suppression; 0<=alpha<=1).
        """
        self.alpha: float = float(alpha)

    def passes(
        self,
        logits: torch.Tensor,  # (L, gh, gw) grad-capable
        keep_ratio: float,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> Iterator[GatePass]:
        """Yield the single dense leaky+STE pass (kept unit-magnitude, grad to all)."""
        del generator  # deterministic
        scores: torch.Tensor = torch.sigmoid(logits)  # (L, gh, gw) grad, [0,1]
        # Detach the threshold + above/below mask: the boundary is piecewise-
        # constant (no gradient); the smooth paths are the scores themselves.
        thr: torch.Tensor = frame_global_threshold(scores.detach(), keep_ratio)  # 0-d
        above: torch.Tensor = scores.detach() > thr  # (L, gh, gw) bool, detached
        # Kept: STE gate -- value 1.0 in forward, d/ds = 1 (full magnitude + grad).
        # Dropped: alpha*score -- suppressed, d/ds = alpha. Both linear in the
        # score, so gradient reaches every merged token.
        ste_kept: torch.Tensor = 1.0 + scores - scores.detach()  # (L,gh,gw) fwd=1.0
        gate_grid: torch.Tensor = torch.where(
            above, ste_kept, self.alpha * scores
        )  # (L, gh, gw) grad
        gate: torch.Tensor = gate_grid.reshape(-1)  # (N,) (t, gi, gj) order
        keep: torch.Tensor = frame_global_topk(logits.detach(), keep_ratio)
        yield GatePass(keep_grid=keep, gate=gate, dense=True)


class MCPerturbedEstimator(EstimatorBase):
    """D -- Monte-Carlo perturbed gating (the design doc's method).

    Score ONCE (the shared score subgraph), then draw ``n_samples`` Gaussian
    perturbations of the scores, hard-top-K each, and STE-gate the kept set
    per sample. Different samples keep different K, so boundary patches get a
    real gradient in the samples where they're selected. The training loop
    backprops ``loss_m / n_samples`` per sample with ``retain_graph=True`` so
    the shared score graph survives across the M passes.

    This estimator is INHERENTLY collapse-resistant (unlike the dense sigmoid):
    the forward is a HARD top-K, so at a uniform-score collapse the perturbation
    makes the kept set RANDOM -> the frozen LLM sees a random subset -> HIGH loss
    -> gradient descent flees the uniform state (unlike the dense sigmoid's
    loss-rewarded 0.5-gate basin). The **v2** opt-in knobs sharpen this:

    * ``antithetic`` -- draw the perturbations in +/- pairs so the gate variance
      across the M passes is reduced (paired samples cancel first-order noise).
    * ``sigma_rel`` / ``sigma_floor`` -- scale the perturbation to the score
      dispersion (``sigma_eff = max(sigma_floor, sigma_rel*std(scores))``); the
      FLOOR is the explicit anti-collapse guarantee -- at std->0 the noise stays
      alive so the collapsed state remains a random-subset (high-loss) draw.

    All three default off, reproducing the original (v1) estimator byte-for-byte.

    Attributes:
        sigma (float): fixed perturbation std (v1; used when ``sigma_rel==0``).
        n_samples (int): Monte-Carlo passes M per step (== :attr:`n_passes`).
        temp (float): STE-surrogate temperature for the boundary-weighted gate.
        antithetic (bool): v2 -- draw noise in +/- pairs (variance reduction).
        sigma_rel (float): v2 -- dispersion-relative sigma scale (0 = off).
        sigma_floor (float): v2 -- hard floor on the effective sigma.
    """

    dense: bool = False
    name: str = "mc_perturbed"

    def __init__(
        self,
        sigma: float,
        n_samples: int,
        *,
        temp: float = 0.1,
        antithetic: bool = False,
        sigma_rel: float = 0.0,
        sigma_floor: float = 0.0,
    ) -> None:
        """Build the MC-perturbed estimator (v2 knobs default to v1 behavior).

        Args:
            sigma (float): fixed perturbation std (used when ``sigma_rel==0``).
            n_samples (int): Monte-Carlo passes per step.
            temp (float): STE-surrogate temperature (doc: 0.1).
            antithetic (bool): v2 -- draw perturbations in +/- pairs.
            sigma_rel (float): v2 -- dispersion-relative sigma (0 = fixed sigma).
            sigma_floor (float): v2 -- hard floor on the effective sigma.
        """
        self.sigma: float = float(sigma)
        self.n_samples: int = int(n_samples)
        # STE surrogate temperature for the boundary-weighted gate (doc: 0.1).
        self.temp: float = float(temp)
        # ---- v2 anti-collapse / variance-reduction knobs (all opt-in). ----
        self.antithetic: bool = bool(antithetic)
        self.sigma_rel: float = float(sigma_rel)
        self.sigma_floor: float = float(sigma_floor)

    @property
    def n_passes(self) -> int:
        return self.n_samples

    def passes(
        self,
        logits: torch.Tensor,  # (L, gh, gw) grad-capable
        keep_ratio: float,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> Iterator[GatePass]:
        # Scored ONCE: every pass shares this subgraph (backprop with
        # retain_graph accumulates grad into the pruner across samples).
        scores: torch.Tensor = torch.sigmoid(logits)  # (L, gh, gw) grad
        # v2: effective sigma. sigma_rel>0 ties the perturbation to the score
        # dispersion with a hard floor (the anti-collapse); else the fixed sigma.
        sigma_eff: float = (
            max(self.sigma_floor, self.sigma_rel * float(scores.detach().std()))
            if self.sigma_rel > 0.0
            else self.sigma
        )
        last_noise: Optional[torch.Tensor] = None  # for antithetic pairing
        noise: torch.Tensor
        for j in range(self.n_samples):
            if self.antithetic and last_noise is not None and j % 2 == 1:
                noise = -last_noise  # v2: antithetic pair (variance reduction)
            else:
                noise = (
                    torch.randn(
                        scores.shape,
                        dtype=scores.dtype,
                        device=scores.device,
                        generator=generator,
                    )
                    * sigma_eff
                )  # additive on [0,1] scores (doc convention)
                last_noise = noise
            perturbed: torch.Tensor = scores + noise  # grad via scores (noise const)
            keep: torch.Tensor = frame_global_topk(perturbed.detach(), keep_ratio)
            thr: torch.Tensor = frame_global_threshold(
                perturbed.detach(), keep_ratio
            )  # 0-d, detached
            p_kept: torch.Tensor = perturbed[keep]  # (G,) grad, (t,gi,gj) order
            soft: torch.Tensor = torch.sigmoid((p_kept - thr) / self.temp)  # (G,)
            # STE (doc form): value 1.0 in forward, backward = boundary-weighted.
            gate: torch.Tensor = 1.0 - soft.detach() + soft  # (G,)
            yield GatePass(keep_grid=keep, gate=gate, dense=False)


def make_estimator(
    name: str,
    *,
    tau: float = 1.0,
    sigma: float = 0.05,
    n_samples: int = 4,
    temp: float = 0.1,
    budget_weight: float = 1.0,
    antithetic: bool = False,
    sigma_rel: float = 0.0,
    sigma_floor: float = 0.0,
    leaky_alpha: float = 0.1,
    leaky_beta: float = 1.0,
) -> EstimatorBase:
    """Build an estimator by name.

    ``name in {"ste", "sigmoid", "sigmoid2", "leaky", "leaky2", "leaky_ste",
    "mc_perturbed"}``. Params are ignored by the estimators that don't use them:
    ``tau`` (sigmoid / sigmoid2), ``budget_weight`` (sigmoid2), ``leaky_alpha`` /
    ``leaky_beta`` (leaky; ``leaky_alpha`` also leaky2 / leaky_ste), ``sigma`` /
    ``n_samples`` / ``temp`` / ``antithetic`` / ``sigma_rel`` / ``sigma_floor``
    (mc_perturbed).

    Args:
        name (str): estimator key.
        tau (float): sigmoid / sigmoid2 gate temperature (annealed by the loop).
        sigma (float): mc_perturbed fixed perturbation std.
        n_samples (int): mc_perturbed Monte-Carlo passes.
        temp (float): mc_perturbed STE-surrogate temperature.
        budget_weight (float): sigmoid2 KL-to-target-rate budget weight.
        antithetic (bool): mc_perturbed v2 -- +/- paired noise.
        sigma_rel (float): mc_perturbed v2 -- dispersion-relative sigma scale.
        sigma_floor (float): mc_perturbed v2 -- hard floor on the effective sigma.
        leaky_alpha (float): leaky gate below-threshold suppression factor.
        leaky_beta (float): leaky gate kept-gate raise factor (``beta=1`` = the
            original raw-score kept branch; ``beta=0`` = full magnitude ``1.0``).

    Returns:
        EstimatorBase: the constructed estimator.

    Raises:
        ValueError: if ``name`` is not a known estimator.
    """
    if name == "ste":
        return STEEstimator()
    if name == "sigmoid":
        return SigmoidGateEstimator(tau=tau)
    if name == "sigmoid2":
        return Sigmoid2GateEstimator(tau=tau, budget_weight=budget_weight)
    if name == "leaky":
        return LeakyGateEstimator(alpha=leaky_alpha, beta=leaky_beta)
    if name == "leaky2":
        return Leaky2GateEstimator(alpha=leaky_alpha)
    if name == "leaky_ste":
        return LeakySTEEstimator(alpha=leaky_alpha)
    if name == "mc_perturbed":
        return MCPerturbedEstimator(
            sigma=sigma,
            n_samples=n_samples,
            temp=temp,
            antithetic=antithetic,
            sigma_rel=sigma_rel,
            sigma_floor=sigma_floor,
        )
    raise ValueError(
        f"unknown estimator {name!r}; expected "
        "ste / sigmoid / sigmoid2 / leaky / leaky2 / leaky_ste / mc_perturbed"
    )
