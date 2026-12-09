# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared fixed-budget selection for score-producing multires backends."""

from __future__ import annotations

import stove.topk as topk
import torch


def select_fixed_k_mask(
    logits: torch.Tensor,
    *,
    keep_ratio: float,
    keep_window: int,
    reserved_tokens: int = 0,
    charge_reserved_tokens: bool = False,
) -> torch.Tensor:
    """Select a fixed-budget keep mask from a backend's score field.

    Backends may produce scores differently, but direct comparisons must share
    budget rounding, temporal windows, and top-k selection.

    Args:
        logits (torch.Tensor): Raw scores shaped ``(L, gh, gw)``.
        keep_ratio (float): Fraction of the dense finest-grid budget.
        keep_window (int): Cubes per independent top-k window; zero is global.
        reserved_tokens (int): Always-kept tokens outside the fine grid.
        charge_reserved_tokens (bool): Whether to subtract those tokens from
            the dense finest-grid budget.

    Returns:
        torch.Tensor: Boolean keep mask with the same shape as ``logits``.

    Raises:
        ValueError: If the score field or resulting fine-token budget is empty.
    """
    if logits.ndim != 3 or int(logits.shape[0]) < 1 or int(logits.numel()) < 1:
        raise ValueError(
            "fixed-k selection requires non-empty (L, gh, gw) logits; "
            f"got {tuple(logits.shape)}"
        )
    if charge_reserved_tokens:
        total_budget: int = topk.budget_from_ratio(int(logits.numel()), keep_ratio)
        fine_budget: int = total_budget - int(reserved_tokens)
        if fine_budget < 1:
            raise ValueError(
                f"reserved tokens consume the fixed-k budget: {reserved_tokens} "
                f"reserved against {total_budget} total"
            )
        return topk.grouped_topk(logits, window=keep_window, k=fine_budget)
    return topk.grouped_topk(logits, keep_ratio, keep_window)
