# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared contracts and selection helpers for multires backends."""

from __future__ import annotations

from eval.models.multires.backends.common.base import MultiResBackend
from eval.models.multires.backends.common.fixed_k import select_fixed_k_mask

__all__ = ["MultiResBackend", "select_fixed_k_mask"]
