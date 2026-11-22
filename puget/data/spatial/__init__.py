"""Spatial training corpus construction."""

from __future__ import annotations

from .config import BuildConfig
from .geometry import NaFlexRecipe, ViewRecipe
from .records import CanonicalImage, PromptRecord, ViewRecord

__all__: list[str] = [
    "BuildConfig",
    "CanonicalImage",
    "NaFlexRecipe",
    "PromptRecord",
    "ViewRecipe",
    "ViewRecord",
]
