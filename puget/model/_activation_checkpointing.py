"""Shared hierarchical activation-checkpointing policy for M6.3 training."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import cast

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from puget.model._backbones import _tower_attention_context


def _checkpoint_module(module: nn.Module, *, tower_attention: bool = False) -> None:
    """Checkpoint one sublayer without changing parameter/state-dict names.

    Args:
        module (nn.Module): Expensive directly invoked model sublayer.
        tower_attention (bool): Keyword-only HF tower block flag; re-enter its
            mask-dependent Flash context during forward and recomputation.

    Returns:
        None.
    """
    if module.__dict__.get("_m63_checkpointed_forward") is True:
        return
    original_forward: Callable[..., object] = module.forward

    def checkpointed_forward(*args: object, **kwargs: object) -> object:
        """Run inference normally or recompute this sublayer in backward.

        Args:
            *args (object): Original module positional arguments.
            **kwargs (object): Original module keyword arguments.

        Returns:
            object: Original module output.
        """
        if not module.training or not torch.is_grad_enabled():
            return original_forward(*args, **kwargs)
        checkpoint_call: Callable[..., object] = cast(Callable[..., object], checkpoint)
        context_options: dict[str, object] = {}
        if tower_attention:
            encoder_mask: torch.Tensor | None = cast(  # (N,1,P,P) or None
                torch.Tensor | None, args[1]
            )

            def tower_contexts() -> tuple[
                AbstractContextManager[None], AbstractContextManager[None]
            ]:
                """Create matching HF attention contexts for both checkpoint passes.

                Returns:
                    tuple[AbstractContextManager[None], AbstractContextManager[None]]:
                        Forward and backward-recomputation attention contexts.
                """
                return (
                    _tower_attention_context(attention_mask=encoder_mask),
                    _tower_attention_context(attention_mask=encoder_mask),
                )

            context_options["context_fn"] = tower_contexts
        return checkpoint_call(
            original_forward,
            *args,
            use_reentrant=False,
            preserve_rng_state=True,
            **context_options,
            **kwargs,
        )

    # ``nn.Module.__call__`` reads the instance's current forward callable.
    # Keeping the module itself in place preserves authenticated M6.3.1 names.
    module.forward = checkpointed_forward  # type: ignore[method-assign]
    module.__dict__["_m63_checkpointed_forward"] = True


def _checkpoint_bound_method(module: nn.Module, method_name: str) -> None:
    """Checkpoint each invocation of one model-owned layer method.

    Args:
        module (nn.Module): Model instance owning the bound layer method.
        method_name (str): Exact method name to wrap on that instance.

    Returns:
        None.

    Raises:
        TypeError: The named attribute is not callable.
    """
    marker_name: str = f"_m63_checkpointed_{method_name.removeprefix('_')}"
    if module.__dict__.get(marker_name) is True:
        return
    original_method: object = getattr(module, method_name)
    if not callable(original_method):
        raise TypeError(f"checkpoint target is not callable: {method_name}")
    layer_method: Callable[..., object] = cast(Callable[..., object], original_method)

    def checkpointed_method(*args: object, **kwargs: object) -> object:
        """Run a branch directly for inference or recompute it in backward.

        Args:
            *args (object): Original branch positional arguments.
            **kwargs (object): Original branch keyword arguments.

        Returns:
            object: Original branch output.
        """
        if not module.training or not torch.is_grad_enabled():
            return layer_method(*args, **kwargs)
        checkpoint_call: Callable[..., object] = cast(Callable[..., object], checkpoint)
        return checkpoint_call(
            layer_method,
            *args,
            use_reentrant=False,
            preserve_rng_state=True,
            **kwargs,
        )

    # Store a closure over the already-bound method on this instance.  No
    # Module child or Parameter is added, so authenticated state-dict names are
    # byte-for-byte stable.
    module.__dict__[method_name] = checkpointed_method
    module.__dict__[marker_name] = True
