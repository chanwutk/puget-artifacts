"""Shared contracts and selection helpers for multires backends."""

from __future__ import annotations

from eval.models.multires.backends.common.base import MultiResBackend
from eval.models.multires.backends.common.fixed_k import select_fixed_k_mask

__all__ = ["MultiResBackend", "select_fixed_k_mask"]
