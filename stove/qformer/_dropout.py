# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Version-agnostic dropout propagation for the Q-Former pruner.

The Q-Former scorer ships in ~10 version families (``stove.qformer`` v1,
``stove.qformer_v2`` .. ``stove.qformer_v10``), all built from the same shared
sub-blocks (``InstructionSelfAttn`` / ``GroupCrossAttn`` / ``PatchSelfAttn`` and
the ``GroupFFN`` / ``_ResidualPreLN_FFN`` FFNs). Each sub-block owns its dropout
as an ``nn.Dropout`` module (residual/output dropout) plus an
``nn.MultiheadAttention.dropout`` float attr (attention-weight dropout), both
constructed at ``0.0`` so a freshly built scorer is byte-identical to the
pre-dropout module.

Rather than thread a ``dropout=`` kwarg through every version's
``scorer -> backbone -> layer -> sub-block`` constructor chain, callers build the
scorer as usual and then set the live probability in one pass with
:func:`set_qformer_dropout`. This keeps the knob in exactly one place, works for
every current and future version, and never touches the state_dict (dropout is
train-mode-only and carries no params), so warm-start loading is unaffected.

Dropout only fires in ``.train()`` mode with ``p > 0``; at inference (``.eval()``)
and at ``p == 0`` it is a no-op, so this is safe to call on any scorer.
"""

from __future__ import annotations

import torch.nn as nn


def set_qformer_dropout(module: nn.Module, p: float) -> int:
    """Set every dropout probability inside a Q-Former scorer to ``p``.

    Walks ``module`` and, for each ``nn.Dropout`` sets its ``.p`` and for each
    ``nn.MultiheadAttention`` sets its ``.dropout`` float attr (the
    attention-weight dropout used in the fused SDPA path). This is the single
    seam for enabling/disabling pruner dropout regardless of the Q-Former
    version, since all versions share the same sub-block modules.

    Args:
        module (nn.Module): a Q-Former scorer / backbone / sub-block (or any
            module tree). Modules without dropout (e.g. the base cosine scorer)
            are left untouched.
        p (float): dropout probability in ``[0, 1]``. ``0.0`` disables dropout
            (byte-identical to the pre-dropout module); ``> 0`` regularizes in
            ``.train()`` mode only.

    Returns:
        int: the number of dropout sites updated (``nn.Dropout`` +
        ``nn.MultiheadAttention``), useful as a sanity check in tests / logs.

    Raises:
        ValueError: if ``p`` is not in ``[0, 1]``.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"dropout p must be in [0, 1]; got {p}")
    n: int = 0
    for m in module.modules():
        if isinstance(m, nn.Dropout):
            m.p = p
            n += 1
        elif isinstance(m, nn.MultiheadAttention):
            # nn.MultiheadAttention stores dropout as a float attr (not a
            # submodule); forward applies it as dropout_p only when training.
            m.dropout = p
            n += 1
    return n
