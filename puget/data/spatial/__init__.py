"""M4.0 segmentation-corpus construction package.

The package deliberately contains only data semantics.  Model preprocessing and
feature caching live in M4.1.
"""

from __future__ import annotations

from .config import (
    BuildConfig,
    M40_NATIVE_MULTISCALE_CORPUS_DIRNAME,
    M40_NATIVE_MULTISCALE_PATCH_CAP,
    M40_NATIVE_MULTISCALE_SCHEMA_VERSION,
)
from .geometry import NaFlexRecipe, ViewRecipe
from .records import CanonicalImage, PromptRecord, ViewRecord

__all__: list[str] = [
    "BuildConfig",
    "CanonicalImage",
    "M40_NATIVE_MULTISCALE_CORPUS_DIRNAME",
    "M40_NATIVE_MULTISCALE_PATCH_CAP",
    "M40_NATIVE_MULTISCALE_SCHEMA_VERSION",
    "NaFlexRecipe",
    "PromptRecord",
    "ViewRecipe",
    "ViewRecord",
]
