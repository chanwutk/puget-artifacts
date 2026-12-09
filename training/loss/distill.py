# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Distillation loss primitives for the pruned-stream Qwen student.

The hard-CE arm supervises the pruned-stream LLM with vanilla Qwen's argmax
token. A verified diagnostic
(``legacy/exprs/M1.4.2_qwen_distill/diag_loss_floor.py``) showed that objective is
near-saturated at init -- the student already reproduces the teacher's argmax on
~92% of tokens, so there is ~no gradient and the loss plateaus.

The KL arm matches the teacher's next-token distribution,
which puts gradient on *every* token (match the whole curve, not just the top-1).
These are the loss primitives (CPU-unit-tested in
``tests/eval/models/qwen35_prune/test_kl_distill_loss.py``). The teacher forward
can be full visual or use the same pruned view as the student. Production runs
precompute its top-k logits through
``legacy/exprs/M1.4.2_qwen_distill/precompute_teacher_topk.py`` and consume them with
:func:`kl_distill_loss_topk`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def target_logit_positions(labels: torch.Tensor) -> torch.Tensor:
    """Return causal-logit positions whose next tokens are supervised.

    This is the index form of the shift-and-mask operation used by
    :func:`sliced_target_logits`. It lets HuggingFace's ``logits_to_keep`` apply
    the language-model head only at assistant positions during a full-visual
    teacher forward.

    Args:
        labels (torch.Tensor): Token labels shaped ``(1, S)``, with ``-100`` at
            ignored positions.

    Returns:
        torch.Tensor: Zero-based hidden-state positions shaped ``(n,)`` whose
            logits predict supervised tokens.

    Raises:
        ValueError: If ``labels`` is not shaped ``(1, S)``.
    """
    if labels.ndim != 2 or labels.shape[0] != 1:
        raise ValueError(f"labels must have shape (1, S), got {tuple(labels.shape)}")
    return torch.nonzero(labels[0, 1:] != -100, as_tuple=False).flatten()  # (n,)


def sliced_target_logits(
    logits: torch.Tensor,  # (1, S, V)
    labels: torch.Tensor,  # (1, S) with -100 on non-target positions
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice next-token logits + target ids down to the scored positions.

    Shifts like an HF causal LM (the logit at position ``i`` predicts token
    ``i+1``), masks to ``labels != -100``, and returns
    ``(tgt_logits (n, V), tgt_ids (n,))`` where ``n`` is the number of scored
    (assistant) tokens.

    Two properties the callers depend on:

    * **Slice BEFORE any fp32 upcast.** Boolean-mask advanced indexing allocates
      a fresh ``(n, V)`` tensor, so ``tgt_logits`` is independent of the full
      ``(1, S, V)`` input and the caller can free the big tensor immediately
      (the teacher-forward peak-memory fix -- upcasting a full ``(S, V)`` to fp32
      OOMs ~47 GiB on a long full-visual sequence; see
      ``diag_loss_floor._target_ce``).
    * **Trim invariant.** For a full (teacher) and a trimmed (student) sequence
      that share the same assistant target tail, this returns the SAME
      ``tgt_ids`` (pruning removes only prompt-side ``<|video_pad|>`` rows, which
      are always ``-100``), so the training loop can gate on
      ``torch.equal(student_ids, teacher_ids)`` before the KL.
    """
    shift_logits: torch.Tensor = logits[:, :-1, :]  # (1, S-1, V)
    shift_labels: torch.Tensor = labels[:, 1:]  # (1, S-1)
    flat_logits: torch.Tensor = shift_logits.reshape(
        -1, shift_logits.size(-1)
    )  # (S-1, V)
    flat_labels: torch.Tensor = shift_labels.reshape(-1)  # (S-1,)
    mask: torch.Tensor = flat_labels != -100  # (S-1,)
    return flat_logits[mask], flat_labels[mask]  # (n, V) copy, (n,) copy


def kl_distill_loss(
    student_tgt_logits: torch.Tensor,  # (n, V)
    teacher_tgt_logits: torch.Tensor,  # (n, V)
    *,
    temp: float = 1.0,
) -> torch.Tensor:
    """Per-token mean forward-KL ``KL(teacher || student)`` at temperature T, x T^2.

    Both inputs are already sliced to the SAME ``n`` target positions (the caller
    asserts the target-id sequences match). The fp32 upcast happens HERE, after
    slicing, so no full ``(S, V)`` fp32 softmax is ever materialized.

    Forward KL (``sum_v p_teacher * (log p_teacher - log p_student)``) is the
    standard, mode-covering distillation direction: it pushes the student to put
    mass wherever the teacher does. The ``T^2`` factor (Hinton et al. 2015) keeps
    the gradient magnitude ~temperature-independent, so raising ``--kl-temp``
    (softening the targets) does not silently rescale the effective learning rate.
    ``T=1`` is plain forward KL on the raw distributions.
    """
    # Defense-in-depth: both sides must already be sliced to the SAME (n, V)
    # target positions (the training loop asserts the target-id sequences match
    # before calling this). Guarding here too means a future caller that forgets
    # that contract fails loudly instead of silently broadcasting a wrong KL.
    assert student_tgt_logits.shape == teacher_tgt_logits.shape, (
        f"KL shape mismatch: student {tuple(student_tgt_logits.shape)} vs "
        f"teacher {tuple(teacher_tgt_logits.shape)}; callers must slice both to "
        "the same (n, V) target positions before the KL."
    )
    zs: torch.Tensor = student_tgt_logits.float() / temp  # (n, V)
    zt: torch.Tensor = teacher_tgt_logits.float() / temp  # (n, V)
    log_ps: torch.Tensor = F.log_softmax(zs, dim=-1)  # (n, V) student log-probs
    log_pt: torch.Tensor = F.log_softmax(zt, dim=-1)  # (n, V) teacher log-probs
    # F.kl_div(input=log Q, target=log P, log_target=True) = sum P*(log P - log Q);
    # reduction='batchmean' divides by n -> per-token mean KL(P_teacher||Q_student).
    # https://pytorch.org/docs/stable/generated/torch.nn.functional.kl_div.html
    kl: torch.Tensor = F.kl_div(log_ps, log_pt, log_target=True, reduction="batchmean")
    return (temp * temp) * kl


def hard_ce_loss(
    student_tgt_logits: torch.Tensor,  # (n, V)
    target_ids: torch.Tensor,  # (n,)
) -> torch.Tensor:
    """Per-token mean hard cross-entropy on the teacher's greedy tokens.

    The M1.4.2 objective, factored out so the KL loop can mix it in
    (``alpha * KL + (1 - alpha) * CE`` via ``--kl-alpha`` < 1) or reproduce the
    pure hard-CE baseline (``--kl-alpha 0``). fp32 to match HF's built-in
    ``labels=`` loss.
    """
    return F.cross_entropy(student_tgt_logits.float(), target_ids)


def kl_distill_loss_topk(
    student_tgt_logits: torch.Tensor,  # (n, V)
    teacher_topk_logits: torch.Tensor,  # (n, k) raw teacher logits (top-k/pos)
    teacher_topk_idx: torch.Tensor,  # (n, k) int64 vocab indices of the top-k
    *,
    temp: float = 1.0,
) -> torch.Tensor:
    """TRUNCATED forward-KL over the teacher's top-k support, at temperature T.

    The cached-teacher counterpart of :func:`kl_distill_loss`. Instead of the
    full ``(n, V)`` teacher distribution (which we don't store), we keep only the
    teacher's **top-k raw logits + their vocab indices** per target position
    (see ``_teacher_cache``). Both teacher and student are renormalized over
    those ``k`` support tokens and the forward KL is taken there:

      * gather the student's logits at the teacher's top-k indices -> ``(n, k)``;
      * ``softmax(·/T)`` renormalizes each side over the ``k`` tokens;
      * ``T^2``-scaled forward ``KL(teacher || student)``.

    Because the teacher is sharply peaked (top-64 captures ~all its mass), this
    is a close approximation of the full-vocab KL, and it is **exactly** equal
    to :func:`kl_distill_loss` when ``k == V`` and the indices are ``arange(V)``
    (a regression the unit test pins). Storing raw logits (not logprobs) is what
    lets ``--kl-temp`` re-soften the cached targets at train time.
    """
    # Student logits at the teacher's top-k vocab positions.
    s_k: torch.Tensor = student_tgt_logits.gather(1, teacher_topk_idx)  # (n, k)
    zt: torch.Tensor = teacher_topk_logits.float() / temp  # (n, k)
    zs: torch.Tensor = s_k.float() / temp  # (n, k)
    log_pt: torch.Tensor = F.log_softmax(zt, dim=-1)  # (n, k) teacher over top-k
    log_ps: torch.Tensor = F.log_softmax(zs, dim=-1)  # (n, k) student over top-k
    kl: torch.Tensor = F.kl_div(log_ps, log_pt, log_target=True, reduction="batchmean")
    return (temp * temp) * kl
