"""Helpers shared by the SigLIP2 vision and text towers."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

MaskBuilder = Callable[[torch.Tensor, torch.Tensor], torch.Tensor | None]


def _module_attribute(module: nn.Module, name: str) -> nn.Module:
    """Read and type-check a dynamically exposed Hugging Face submodule.

    Args:
        module (nn.Module): Parent Hugging Face module.
        name (str): Attribute name to read.

    Returns:
        nn.Module: Requested registered child module.

    Raises:
        TypeError: If the requested attribute is not a module.
    """
    value: object = getattr(module, name)
    if not isinstance(value, nn.Module):
        raise TypeError(f"expected {type(module).__name__}.{name} to be nn.Module")
    return value
