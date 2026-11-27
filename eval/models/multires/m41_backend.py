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
