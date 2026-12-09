# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Compatibility imports for the relocated M4.1 multires backend."""

from __future__ import annotations

from eval.models.multires.backends.m41.backend import (
    M41_BATCHING_CONTRACT,
    M41_GEOMETRY_CONTRACT,
    M41PrunerBackend,
)

__all__ = [
    "M41_BATCHING_CONTRACT",
    "M41_GEOMETRY_CONTRACT",
    "M41PrunerBackend",
]
