"""Public API for pluggable multi-resolution pruning backends.

Concrete implementations live in backend-specific subpackages.  The public
names remain available from this package, but they are imported on first use.
That keeps a direct import of one lightweight backend helper from pulling in
every optional backend dependency (for example AutoGaze's ``loguru`` runtime).
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from eval.models.multires.backends.autogaze.backend import (
        AutoGazeBackend as AutoGazeBackend,
        MultiScaleGazeClient as MultiScaleGazeClient,
    )
    from eval.models.multires.backends.common.base import (
        MultiResBackend as MultiResBackend,
    )
    from eval.models.multires.backends.factory import make_backend as make_backend
    from eval.models.multires.backends.identity.backend import (
        NoneBackend as NoneBackend,
    )
    from eval.models.multires.backends.m44.backend import (
        M44ReplayBackend as M44ReplayBackend,
    )
    from eval.models.multires.backends.manual.backend import (
        ManualKeepBackend as ManualKeepBackend,
    )
    from eval.models.multires.backends.qformer.backend import (
        _derive_m18_config as _derive_m18_config,
        _random_logits as _random_logits,
        _resolve_checkpoint as _resolve_checkpoint,
        _subtract_tile_bias as _subtract_tile_bias,
        DEFAULT_EVAL_FRAME_POOL as DEFAULT_EVAL_FRAME_POOL,
        GENERIC_PROMPT as GENERIC_PROMPT,
        QFORMER_PROMPT_MODES as QFORMER_PROMPT_MODES,
        QformerBackend as QformerBackend,
    )

# Each public name maps to its defining module and attribute.  Keeping this
# table explicit preserves the established package API without importing
# optional implementations when a caller addresses a concrete submodule.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "_derive_m18_config": (
        "eval.models.multires.backends.qformer.backend",
        "_derive_m18_config",
    ),
    "_random_logits": (
        "eval.models.multires.backends.qformer.backend",
        "_random_logits",
    ),
    "_resolve_checkpoint": (
        "eval.models.multires.backends.qformer.backend",
        "_resolve_checkpoint",
    ),
    "_subtract_tile_bias": (
        "eval.models.multires.backends.qformer.backend",
        "_subtract_tile_bias",
    ),
    "AutoGazeBackend": (
        "eval.models.multires.backends.autogaze.backend",
        "AutoGazeBackend",
    ),
    "DEFAULT_EVAL_FRAME_POOL": (
        "eval.models.multires.backends.qformer.backend",
        "DEFAULT_EVAL_FRAME_POOL",
    ),
    "GENERIC_PROMPT": (
        "eval.models.multires.backends.qformer.backend",
        "GENERIC_PROMPT",
    ),
    "ManualKeepBackend": (
        "eval.models.multires.backends.manual.backend",
        "ManualKeepBackend",
    ),
    "M44ReplayBackend": (
        "eval.models.multires.backends.m44.backend",
        "M44ReplayBackend",
    ),
    "MultiResBackend": (
        "eval.models.multires.backends.common.base",
        "MultiResBackend",
    ),
    "MultiScaleGazeClient": (
        "eval.models.multires.backends.autogaze.backend",
        "MultiScaleGazeClient",
    ),
    "NoneBackend": (
        "eval.models.multires.backends.identity.backend",
        "NoneBackend",
    ),
    "QFORMER_PROMPT_MODES": (
        "eval.models.multires.backends.qformer.backend",
        "QFORMER_PROMPT_MODES",
    ),
    "QformerBackend": (
        "eval.models.multires.backends.qformer.backend",
        "QformerBackend",
    ),
    "make_backend": (
        "eval.models.multires.backends.factory",
        "make_backend",
    ),
}

__all__ = [
    "_derive_m18_config",
    "_random_logits",
    "_resolve_checkpoint",
    "_subtract_tile_bias",
    "AutoGazeBackend",
    "DEFAULT_EVAL_FRAME_POOL",
    "GENERIC_PROMPT",
    "ManualKeepBackend",
    "M44ReplayBackend",
    "MultiResBackend",
    "MultiScaleGazeClient",
    "NoneBackend",
    "QFORMER_PROMPT_MODES",
    "QformerBackend",
    "make_backend",
]


def __getattr__(name: str) -> object:
    """Load and cache one established package export on first access.

    Args:
        name (str): Attribute requested from this package.

    Returns:
        object: Exported class, function, or constant.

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
