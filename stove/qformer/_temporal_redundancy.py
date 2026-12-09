# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Cross-cube temporal-redundancy attention (M2.2 v14).

The M2.2 temporal pruner adds one of these sublayers after each Q-Former PSA to
**wire information across temporal cubes** and down-score patches that are
*redundant* -- whose feature is well-explained by their temporal history at the
same spatial position (same-position, v14.0; a 3x3 field is v14.1).

Mechanism -- **novelty-residual (predictive coding)** with a **gated-iterated**
cascade:

- For cube ``c`` at position ``m`` (``m`` indexes a (tile, group) pair), cross-attend
  with ``query = current patch`` over its temporal-history cubes in a sliding window
  ``[c-W_past, c+W_future] \\ {c}`` (self EXCLUDED). Values are the **raw** history
  features, so ``pred`` is a convex reconstruction of the current patch from history
  and ``novelty = current - pred`` is a true residual: "what the history cannot
  reconstruct." A near-duplicate in history -> ``pred ~= current`` -> ``novelty ~= 0``
  -> redundant -> low keep.
- History **keys are gated by a running keep-probability** ``sigmoid(keep_head(x) +
  redundancy)`` -- redundant / low-keep cubes fade as *predictors*. Stacking one
  sublayer per Q-Former layer turns this into an iteration that converges toward
  "compare against the last KEPT cube": on a gradual drift ``f0~=f1~=f2`` (but
  ``f0!=f2``) it keeps f0, drops f1, and -- once f1 has faded -- keeps f2. Gating by
  keep-prob (relevance + accumulated redundancy), not raw novelty, keeps it
  **query-aware**: a redundant-but-relevant cube stays a strong predictor (its
  duplicates still drop) while a redundant-and-irrelevant cube fades.

Outputs (both **zero-gated** at init so the whole block is identity -> v14 == v13 ==
spatial-only, the task's ``alpha=1`` baseline):

- feature wiring ``x += gate_feat (LayerScale D-vector) * Proj(novelty)``,
- a redundancy term ``redundancy += gate_score (scalar) * MLP(novelty)`` that both
  refines the running keep-logit (gating the next layer) and is added to the final
  score.

The gates are zero-init but the inner modules (``q_proj``, ``k_proj``, ``proj``,
``mlp``, ``keep_head``) are **normal init**, so gradient reaches the gates on step 1
(``d loss / d gate = d loss / d out * inner_output != 0``) and the inner params
unlock immediately after -- the ReZero / Flamingo tanh-gate / LoRA / LayerScale
pattern. (Never zero-init BOTH a gate and its inner module.)

Single-head attention over a small window (<= W_past + W_future keys); multi-head is
a later knob. Memory scales as ``O(C * M * W * D)`` (the gathered ``keys`` tensor);
for very large ``(C, M)`` a later optimization can chunk over ``M``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalRedundancyAttn(nn.Module):
    """Windowed same-position cross-cube novelty-residual sublayer (M2.2 v14).

    Operates on group features laid out as ``(C, M, D)`` where ``C`` is the temporal
    cube axis, ``M`` indexes the independent (tile, group-position) sequences, and
    ``D`` is the feature width. Attention runs along ``C`` independently per ``M``.

    Attributes:
        hidden_size (int): Feature width ``D``.
        w_past (int): Number of history cubes backward in the window.
        w_future (int): Number of cubes forward in the window (0 = causal).
        eps (float): Floor for ``log(keep_prob)`` in the key gating.
        q_proj (nn.Linear): Query projection (``D -> D``).
        k_proj (nn.Linear): Key projection (``D -> D``); values are raw (no v_proj).
        proj (nn.Linear): Novelty projection for the feature-wiring residual.
        mlp (nn.Sequential): ``D -> D -> 1`` novelty -> redundancy-logit head.
        keep_head (nn.Linear): ``D -> 1`` relevance keep-logit for key gating.
        gate_feat (nn.Parameter): LayerScale ``D``-vector on the feature residual,
            zero-init.
        gate_score (nn.Parameter): Scalar gate on the redundancy term, zero-init.
        attn_drop (nn.Dropout): Dropout on the attention weights; rate set by
            ``set_qformer_dropout`` from the shared ``pruner_dropout``.
        feat_drop (nn.Dropout): Dropout on the wired novelty feature; same.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        w_past: int = 8,
        w_future: int = 0,
        eps: float = 1e-6,
        fast: bool = False,
    ) -> None:
        """Initialize the temporal-redundancy sublayer.

        Args:
            hidden_size (int): Feature width ``D``.
            w_past (int): History cubes backward in the sliding window.
            w_future (int): Cubes forward in the window (0 = causal).
            eps (float): Floor for ``log(keep_prob)`` key gating.
            fast (bool): Use the optimized forward (v15) -- project the keys ONCE
                per cube and vectorized-``unfold`` the window, instead of the slow
                (v14) path that materializes a ``W``-fold windowed tensor and
                re-projects each copy. Mathematically identical (same params, same
                math); only the compute is cheaper. Defaults to False (v14).

        Returns:
            None.
        """
        super().__init__()
        self.hidden_size: int = hidden_size
        self.w_past: int = w_past
        self.w_future: int = w_future
        self.eps: float = eps
        self.fast: bool = fast

        self.q_proj: nn.Linear = nn.Linear(hidden_size, hidden_size)
        self.k_proj: nn.Linear = nn.Linear(hidden_size, hidden_size)
        # Novelty -> feature-wiring residual (gated by the LayerScale vector).
        self.proj: nn.Linear = nn.Linear(hidden_size, hidden_size)
        # Novelty -> scalar redundancy logit (gated by the scalar).
        self.mlp: nn.Sequential = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )
        # Relevance keep-logit that (with the running redundancy) gates history keys.
        self.keep_head: nn.Linear = nn.Linear(hidden_size, 1)
        # Zero-init gates -> identity at init; inner modules stay normal-init so the
        # gates receive gradient on step 1 (see module docstring).
        self.gate_feat: nn.Parameter = nn.Parameter(torch.zeros(hidden_size))  # (D,)
        self.gate_score: nn.Parameter = nn.Parameter(torch.zeros(1))  # scalar
        # nn.Dropout at p=0.0 (the ScoreHead pattern): the live rate comes from the
        # shared ``pruner_dropout`` via ``set_qformer_dropout``, like the rest of
        # the pruner. Registers no parameters, inert in .eval().
        self.attn_drop: nn.Dropout = nn.Dropout(0.0)
        self.feat_drop: nn.Dropout = nn.Dropout(0.0)

    def _gather_window(
        self,
        groups: torch.Tensor,  # (C, M, D)
        keep_prob: torch.Tensor,  # (C, M)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather each cube's history window (self excluded) along the cube axis.

        Pads the cube axis by ``w_past`` in front and ``w_future`` behind, then
        slices one shifted copy per window offset ``o != 0``. For query cube ``c`` and
        offset ``o`` the key is cube ``c + o`` (valid iff ``0 <= c + o < C``); the
        padded ends are marked invalid.

        Args:
            groups (torch.Tensor): Cube features ``(C, M, D)``.
            keep_prob (torch.Tensor): Per-cube keep-probabilities ``(C, M)`` used to
                gate keys.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ``keys`` ``(C, M, W, D)``
            (raw history features, also used as values), ``keep_gate`` ``(C, M, W)``
            (the key cube's keep-prob), and ``valid`` ``(C, W)`` (True where the key
            cube is in range). ``W = w_past + w_future``.
        """
        c: int = groups.shape[0]
        w_total: int = self.w_past + self.w_future
        # Pad the cube axis (dim 0). F.pad's tuple runs last-dim-first, so (C, M, D)
        # pads dim0 with the trailing pair, and (C, M) with its trailing pair.
        gpad: torch.Tensor = F.pad(groups, (0, 0, 0, 0, self.w_past, self.w_future))
        kppad: torch.Tensor = F.pad(keep_prob, (0, 0, self.w_past, self.w_future))
        c_idx: torch.Tensor = torch.arange(c, device=groups.device)  # (C,)
        key_slices: list[torch.Tensor] = []
        keep_slices: list[torch.Tensor] = []
        valid_cols: list[torch.Tensor] = []
        for w in range(w_total + 1):
            if w == self.w_past:
                continue  # window center == self; excluded
            o: int = w - self.w_past
            key_slices.append(gpad[w : w + c])  # (C, M, D): key cube c+o for query c
            keep_slices.append(kppad[w : w + c])  # (C, M)
            valid_cols.append((c_idx + o >= 0) & (c_idx + o < c))  # (C,)
        keys: torch.Tensor = torch.stack(key_slices, dim=2)  # (C, M, W, D)
        keep_gate: torch.Tensor = torch.stack(keep_slices, dim=2)  # (C, M, W)
        valid: torch.Tensor = torch.stack(valid_cols, dim=1)  # (C, W)
        return keys, keep_gate, valid

    def forward(
        self,
        groups: torch.Tensor,  # (C, M, D) -- C cubes, M=(tiles*groups) sequences
        redundancy: torch.Tensor,  # (C, M) -- running redundancy accumulator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply one temporal-redundancy sublayer; return updated features + redundancy.

        Args:
            groups (torch.Tensor): Cube features ``(C, M, D)`` after PSA.
            redundancy (torch.Tensor): Running redundancy logit accumulator
                ``(C, M)`` (0 at the first temporal sublayer).

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Updated ``groups`` ``(C, M, D)``
            (novelty wired in) and updated ``redundancy`` ``(C, M)`` (this layer's
            redundancy term added). At init (zero gates) both are returned unchanged.
        """
        if self.fast:
            return self._forward_fast(groups, redundancy)
        if self.w_past + self.w_future == 0 or groups.shape[0] == 1:
            # No temporal neighbours possible -> identity (no novelty signal).
            return groups, redundancy

        # Running keep-prob = relevance (keep_head) + accumulated redundancy. Gates
        # which history cubes count as predictors (redundant/irrelevant -> faded).
        keep_logit: torch.Tensor = (
            self.keep_head(groups).squeeze(-1) + redundancy
        )  # (C,M)
        keep_prob: torch.Tensor = torch.sigmoid(keep_logit)  # (C, M)

        keys, keep_gate, valid = self._gather_window(groups, keep_prob)
        # (C,M,W,D), (C,M,W), (C,W)

        q: torch.Tensor = self.q_proj(groups)  # (C, M, D)
        k: torch.Tensor = self.k_proj(keys)  # (C, M, W, D)
        scale: float = self.hidden_size**-0.5
        logits: torch.Tensor = torch.einsum("cmd,cmwd->cmw", q, k) * scale  # (C,M,W)
        # Key gating: add log(keep_prob) so a dropped predictor (keep->0) -> weight 0.
        logits = logits + torch.log(keep_gate.clamp_min(self.eps))
        valid_b: torch.Tensor = valid.unsqueeze(1)  # (C, 1, W) -> broadcast over M
        logits = logits.masked_fill(~valid_b, float("-inf"))
        # Cubes with no in-range history (e.g. cube 0 under causal): avoid an
        # all -inf softmax (NaN), then zero their attention -> pred 0 -> novelty=x.
        no_valid: torch.Tensor = ~valid.any(dim=1)  # (C,)
        logits = logits.masked_fill(no_valid[:, None, None], 0.0)
        attn: torch.Tensor = torch.softmax(logits, dim=-1)  # (C, M, W)
        attn = attn.masked_fill(no_valid[:, None, None], 0.0)
        attn = self.attn_drop(attn)
        # Values are the RAW history features, so novelty is a true residual.
        pred: torch.Tensor = torch.einsum("cmw,cmwd->cmd", attn, keys)  # (C, M, D)
        novelty: torch.Tensor = groups - pred  # (C, M, D)

        # Feature wiring (LayerScale D-vector gate) + redundancy term (scalar gate).
        groups_out: torch.Tensor = groups + self.gate_feat * self.feat_drop(
            self.proj(novelty)
        )
        r_delta: torch.Tensor = self.gate_score * self.mlp(novelty).squeeze(-1)  # (C,M)
        return groups_out, redundancy + r_delta

    def _forward_fast(
        self,
        groups: torch.Tensor,  # (C, M, D)
        redundancy: torch.Tensor,  # (C, M)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Optimized (v15) twin of :meth:`forward`; mathematically identical.

        The ONLY change from the slow path: project the keys **once** per cube
        (``k_proj`` on ``(C, M, D)``) and gather the *projected* keys, instead of
        gathering the raw keys and re-projecting the ``W``-fold ``(C, M, W, D)`` copy
        (the slow path's dominant cost). Because ``k_proj`` is a per-position linear
        it commutes with the gather, so gathering ``k_proj(groups)`` equals
        ``k_proj(gather(groups))`` element-for-element -- v15 is bit-identical to v14
        on deterministic hardware. The gather itself reuses the SAME contiguous
        slice+stack (:meth:`_gather_window`) as the slow path -- an ``unfold``-based
        gather was tried and REVERTED: its strided/permuted output made the einsums
        much slower and regressed the whole sublayer.

        Args:
            groups (torch.Tensor): Cube features ``(C, M, D)``.
            redundancy (torch.Tensor): Running redundancy logit ``(C, M)``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Updated ``groups`` and ``redundancy``.
        """
        if self.w_past + self.w_future == 0 or groups.shape[0] == 1:
            return groups, redundancy

        keep_logit: torch.Tensor = self.keep_head(groups).squeeze(-1) + redundancy
        keep_prob: torch.Tensor = torch.sigmoid(keep_logit)  # (C, M)

        q: torch.Tensor = self.q_proj(groups)  # (C, M, D)
        k_all: torch.Tensor = self.k_proj(groups)  # (C, M, D) -- projected ONCE
        # Contiguous slice+stack gather of the PROJECTED keys and the RAW values.
        k_win, keep_gate, valid = self._gather_window(k_all, keep_prob)  # (C,M,W,D)
        v_win, _, _ = self._gather_window(groups, keep_prob)  # (C,M,W,D) raw values

        scale: float = self.hidden_size**-0.5
        logits: torch.Tensor = torch.einsum("cmd,cmwd->cmw", q, k_win) * scale
        logits = logits + torch.log(keep_gate.clamp_min(self.eps))
        logits = logits.masked_fill(~valid.unsqueeze(1), float("-inf"))  # (C,1,W)
        no_valid: torch.Tensor = ~valid.any(dim=1)  # (C,)
        logits = logits.masked_fill(no_valid[:, None, None], 0.0)
        attn: torch.Tensor = torch.softmax(logits, dim=-1)  # (C, M, W)
        attn = attn.masked_fill(no_valid[:, None, None], 0.0)
        attn = self.attn_drop(attn)
        pred: torch.Tensor = torch.einsum("cmw,cmwd->cmd", attn, v_win)  # (C, M, D)
        novelty: torch.Tensor = groups - pred

        groups_out: torch.Tensor = groups + self.gate_feat * self.feat_drop(
            self.proj(novelty)
        )
        r_delta: torch.Tensor = self.gate_score * self.mlp(novelty).squeeze(-1)
        return groups_out, redundancy + r_delta
