# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Helpers shared by the Qwen3.5 + per-patch pruning framework.

The lmms-eval wrapper (``eval/models/qwen35_4b_prune.py``) is a thin
adapter; the pipeline base + the swappable ``PrunerMerger`` methods
live under this package.  The names re-exported here exist for
out-of-tree callers (notably ``exprs/M1.3_qwen_prune/prune_viz.py``)
that need to construct a FastSAM segmenter or run the mask-selection
utilities standalone.  These public names are loaded on first use so importing
an independent private helper does not require FastSAM's optional runtime.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from eval.models.qwen35_prune._mask_select import (
        _clip_group_fallback as _clip_group_fallback,
        _select_groups_from_mask as _select_groups_from_mask,
    )
    from eval.models.qwen35_prune._segmenter import (
        _FastSAMSegmenter as _FastSAMSegmenter,
    )

# Explicit lazy routing preserves the long-standing package-level imports
# while keeping optional FastSAM/logging dependencies out of unrelated paths.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "_FastSAMSegmenter": (
        "eval.models.qwen35_prune._segmenter",
        "_FastSAMSegmenter",
    ),
    "_select_groups_from_mask": (
        "eval.models.qwen35_prune._mask_select",
        "_select_groups_from_mask",
    ),
    "_clip_group_fallback": (
        "eval.models.qwen35_prune._mask_select",
        "_clip_group_fallback",
    ),
}

__all__ = [
    "_FastSAMSegmenter",
    "_select_groups_from_mask",
    "_clip_group_fallback",
]


def __getattr__(name: str) -> object:
    """Load and cache one established package export on first access.

    Args:
        name (str): Attribute requested from this package.

    Returns:
        object: Exported class or function.

    Raises:
        AttributeError: The requested name is not part of the public API.
    """
    target: tuple[str, str] | None = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name: str
    attribute_name: str
    module_name, attribute_name = target
    module: ModuleType = import_module(module_name)
    value: object = getattr(module, attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return module globals plus lazily exported public names.

    Returns:
        list[str]: Sorted names visible to introspection tools.
    """
    return sorted(set(globals()) | set(__all__))
