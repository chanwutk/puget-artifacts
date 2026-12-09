# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared hierarchical activation-checkpointing policy for M6.3 training."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import cast, TypeAlias

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from stove.pruner._backbones import _tower_attention_context, NaFlexVisionTail
from ._model import (
    EveryLayerAddbackPruner,
    EveryLayerAddbackTrainingPruner,
    OneTimeAddbackTrainingPruner,
)

# Version this value whenever a wrapped branch/layer inventory changes.  It is
# part of M6.3.0's measurement identity, so stale memory/runtime artifacts fail
# closed instead of being reused under a different recomputation boundary.
ACTIVATION_CHECKPOINTING_POLICY: str = "m63-per-aligned-layer-v8"
# Opt-in vision-tail policy adds two original HF block boundaries to v1.
VISION_TAIL_ACTIVATION_CHECKPOINTING_POLICY: str = (
    "m63-per-aligned-layer-v8-vision-tail-v1"
)

TrainingPruner: TypeAlias = OneTimeAddbackTrainingPruner | EveryLayerAddbackPruner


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


def enable_temporal_pruner_activation_checkpointing(model: TrainingPruner) -> None:
    """Checkpoint each complete aligned layer without nested child wrappers.

    The shared trainable text tail and both independent prompt stacks retain
    their own checkpoint boundaries. The large patch path is different: each
    clean or temporal-conditioned aligned layer is one non-reentrant checkpoint
    invocation. This preserves the cross-attention pooling tap while limiting
    retained internal activations to one layer during backward recomputation.
    Autograd still retains every layer-boundary patch tensor.
    The layer body re-enters its ordinary Flash-only cross-attention contexts
    during recomputation, so child attention modules must not be nested inside
    additional checkpoints.

    Grad-disabled and evaluation forwards bypass ``checkpoint`` automatically,
    preserving ordinary forward-only timing and inference behavior.

    Args:
        model (TrainingPruner): Candidate to modify before forward/backward.

    Returns:
        None.

    Requirements:
        Enable only after constructing the final model, then pass that same
        instance to HF Trainer/DDP. The instance-bound method closures preserve
        ``state_dict`` names but are not transparent to ``deepcopy`` or pickle;
        do not copy or serialize the enabled Python object itself.
    """
    if model.__dict__.get("_m63_activation_checkpointing") is True:
        return

    _checkpoint_module(model.text_tail)
    vision_tail: nn.Module | None = model.adapter._modules.get("vision_encoder")
    if isinstance(vision_tail, NaFlexVisionTail):
        for block in vision_tail.layers.values():
            _checkpoint_module(block, tower_attention=True)
    if isinstance(model, EveryLayerAddbackPruner):
        if isinstance(model, EveryLayerAddbackTrainingPruner):
            _checkpoint_bound_method(model, "_clean_patch_layer")
        _checkpoint_bound_method(model, "_conditioned_layer")
    else:
        _checkpoint_bound_method(model, "_one_time_layer")

    # The production M4.1 adapter registers ``head`` as a child module.  Tiny
    # interface fixtures may omit it, in which case temporal layers still use
    # the exact same checkpoint policy.
    head: nn.Module | None = model.adapter._modules.get("head")
    if head is not None:
        prompt_blocks: nn.Module | None = head._modules.get("prompt_blocks")
        if isinstance(prompt_blocks, nn.ModuleList):
            for block in prompt_blocks:
                _checkpoint_module(block)
    temporal_prompt_blocks: nn.Module | None = model.temporal_prompt._modules.get(
        "prompt_blocks"
    )
    if isinstance(temporal_prompt_blocks, nn.ModuleList):
        for block in temporal_prompt_blocks:
            _checkpoint_module(block)
    model.__dict__["_m63_activation_checkpointing"] = True
