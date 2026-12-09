# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit trainable module compositions and optimizer construction.

Stages differ by object composition rather than by mutating ``requires_grad``.
This keeps inactive pretrained towers outside the object wrapped by DDP and
therefore outside optimizer discovery and forward execution.
"""

from __future__ import annotations

import math
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import cast

import torch
from stove.pruner import (
    Pruner,
    PrunerHead,
    QueryStates,
    TextFeatures,
    VisionFeatures,
    VisionInputs,
)
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
    CheckpointImpl,
)
from torch.nn.attention import sdpa_kernel, SDPBackend

from .config import Stage, TrainingConfig


class HeadStage(nn.Module):
    """Stage-1 composition containing only the trainable pruner head.

    Attributes:
        head (PrunerHead): Adapter, queries, prompt/patch blocks, and score MLP.
    """

    def __init__(self, head: PrunerHead) -> None:
        """Attach the head without either frozen pretrained tower.

        Args:
            head (PrunerHead): Newly initialized or promoted head.
        """
        super().__init__()
        self.head: PrunerHead = head

    def forward(
        self,
        vision_features: VisionFeatures,
        text_features: TextFeatures,
    ) -> torch.Tensor:
        """Score cached vision features using cached text features.

        Args:
            vision_features (VisionFeatures): Cached image-tower output.
            text_features (TextFeatures): Cached text-tower output.

        Returns:
            torch.Tensor: Raw patch logits of shape ``(B, P)``.
        """
        queries: QueryStates = self.head.encode_query(text_features)
        return self.head.score_from_query(vision_features, queries)


class VisionHeadStage(nn.Module):
    """Stage-2 composition containing the live vision tower and full head.

    Attributes:
        vision_encoder (nn.Module): Selected-depth SigLIP2 vision adapter.
        head (PrunerHead): Complete pruner head.
    """

    def __init__(self, vision_encoder: nn.Module, head: PrunerHead) -> None:
        """Attach only the modules trainable during Stage 2.

        Args:
            vision_encoder (nn.Module): Selected-depth vision adapter.
            head (PrunerHead): Promoted Stage-1 head.
        """
        super().__init__()
        self.vision_encoder: nn.Module = vision_encoder
        self.head: PrunerHead = head

    def forward(
        self,
        vision_inputs: VisionInputs,
        text_features: TextFeatures,
    ) -> torch.Tensor:
        """Run live vision and head against cached text output.

        Args:
            vision_inputs (VisionInputs): Typed Patch32 or NaFlex input.
            text_features (TextFeatures): Cached matched-text-tower output.

        Returns:
            torch.Tensor: Raw patch logits of shape ``(B, P)``.
        """
        vision: VisionFeatures = cast(
            VisionFeatures, self.vision_encoder(vision_inputs)
        )
        queries: QueryStates = self.head.encode_query(text_features)
        return self.head.score_from_query(vision, queries)


class FullStage(nn.Module):
    """Stage-3 composition containing both towers and the complete head.

    Attributes:
        pruner (Pruner): Complete clean pruner module.
    """

    def __init__(self, pruner: Pruner) -> None:
        """Attach the complete model for full fine-tuning.

        Args:
            pruner (Pruner): Promoted Stage-2 model with fresh text tower.
        """
        super().__init__()
        self.pruner: Pruner = pruner

    def forward(
        self,
        vision_inputs: VisionInputs,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run the ordinary complete pruner forward.

        Args:
            vision_inputs (VisionInputs): Typed image input.
            input_ids (torch.Tensor): Chunked token IDs, shape ``(B, C, 64)``.
            attention_mask (torch.Tensor): Token mask, shape ``(B, C, 64)``.

        Returns:
            torch.Tensor: Raw patch logits of shape ``(B, P)``.
        """
        return self.pruner(vision_inputs, input_ids, attention_mask)


StageModule = HeadStage | VisionHeadStage | FullStage


@dataclass(frozen=True, slots=True)
class OptimizerBundle:
    """Fresh optimizer and schedule for one stage.

    Attributes:
        optimizer (torch.optim.AdamW): Stage-local AdamW instance.
        scheduler (torch.optim.lr_scheduler.LambdaLR): Warmup/cosine schedule.
        parameter_names (tuple[str, ...]): Every optimized parameter exactly once.
    """

    optimizer: torch.optim.AdamW
    scheduler: torch.optim.lr_scheduler.LambdaLR
    parameter_names: tuple[str, ...]


def _checkpoint_attention_contexts() -> (
    tuple[AbstractContextManager[object], AbstractContextManager[object]]
):
    """Keep the forward's enabled SDPA backends during recomputation.

    NaFlex selects FlashAttention around its outer layer loop. Checkpoint
    recomputation happens after that context exits, so PyTorch's default
    checkpoint contexts can silently pick a different attention kernel.

    Returns:
        tuple[AbstractContextManager[object], AbstractContextManager[object]]:
        Forward and recomputation contexts with the same backend policy.
    """
    policies: tuple[tuple[SDPBackend, bool], ...] = (
        (SDPBackend.FLASH_ATTENTION, torch.backends.cuda.flash_sdp_enabled()),
        (
            SDPBackend.EFFICIENT_ATTENTION,
            torch.backends.cuda.mem_efficient_sdp_enabled(),
        ),
        (SDPBackend.MATH, torch.backends.cuda.math_sdp_enabled()),
        (SDPBackend.CUDNN_ATTENTION, torch.backends.cuda.cudnn_sdp_enabled()),
    )
    backends: list[SDPBackend] = [backend for backend, enabled in policies if enabled]
    return sdpa_kernel(backends), sdpa_kernel(backends)


def apply_activation_checkpointing_policy(
    module: StageModule,
    *,
    route: str,
    stage: Stage,
) -> int:
    """Wrap NaFlex trainable patch/vision blocks non-reentrantly.

    The operation belongs to orchestration rather than the model API.  Prompt
    blocks and text blocks remain unwrapped; Patch32 remains entirely
    unwrapped.  PyTorch checkpoint wrappers preserve RNG state by default, so
    recomputation reuses the original dropout masks. Each invocation also
    preserves its SDPA backend policy, including the masked fallback path.

    Args:
        module (StageModule): Stage composition before DDP wrapping.
        route (str): Patch32, native NaFlex, or fixed-view NaFlex-128 route.
            Only native NaFlex enables activation checkpointing.
        stage (Stage): Stage matching ``module``.

    Returns:
        int: Number of blocks wrapped.

    Raises:
        ValueError: Route/stage/module structure is invalid.
    """
    if route in {"patch32", "naflex_128"}:
        return 0
    if not route == "naflex":
        raise ValueError("route must be patch32, naflex, or naflex_128")
    expected_type: type[nn.Module] = {
        Stage.HEAD: HeadStage,
        Stage.VISION_HEAD: VisionHeadStage,
        Stage.FULL: FullStage,
    }[stage]
    if not isinstance(module, expected_type):
        raise ValueError("stage enum does not match module composition")
    head: PrunerHead = (
        module.head
        if isinstance(module, (HeadStage, VisionHeadStage))
        else module.pruner.head
    )
    wrapped: int = 0
    for index, block in enumerate(head.patch_blocks):
        head.patch_blocks[index] = checkpoint_wrapper(
            block,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
            preserve_rng_state=True,
            context_fn=_checkpoint_attention_contexts,
        )
        wrapped += 1
    if stage >= Stage.VISION_HEAD:
        if isinstance(module, VisionHeadStage):
            vision_encoder: nn.Module = module.vision_encoder
        elif isinstance(module, FullStage):
            vision_encoder = module.pruner.vision_encoder
        else:
            raise ValueError("Stage 1 cannot request vision activation checkpointing")
        layers: object = getattr(vision_encoder, "layers", None)
        if not isinstance(layers, nn.ModuleList):
            raise ValueError("NaFlex vision encoder must expose ModuleList .layers")
        for index, block in enumerate(layers):
            layers[index] = checkpoint_wrapper(
                block,
                checkpoint_impl=CheckpointImpl.NO_REENTRANT,
                preserve_rng_state=True,
                context_fn=_checkpoint_attention_contexts,
            )
            wrapped += 1
    return wrapped


def compose_stage(pruner: Pruner, stage: Stage) -> StageModule:
    """Construct a stage without toggling any parameter's trainable flag.

    Args:
        pruner (Pruner): Complete model from which modules are selected.
        stage (Stage): Required trainable composition.

    Returns:
        StageModule: Module ready for optimizer/DDP wrapping.
    """
    if stage is Stage.HEAD:
        return HeadStage(pruner.head)
    if stage is Stage.VISION_HEAD:
        return VisionHeadStage(pruner.vision_encoder, pruner.head)
    return FullStage(pruner)


def _no_decay_parameter_ids(module: nn.Module) -> set[int]:
    """Collect bias and normalization parameter identities.

    Args:
        module (nn.Module): Stage composition.

    Returns:
        set[int]: Object identities that receive zero AdamW decay.
    """
    result: set[int] = set()
    normalization_types: tuple[type[nn.Module], ...] = (
        nn.LayerNorm,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.GroupNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
    )
    for submodule in module.modules():
        if isinstance(submodule, normalization_types):
            for parameter in submodule.parameters(recurse=False):
                result.add(id(parameter))
        bias: torch.Tensor | None = cast(
            torch.Tensor | None, getattr(submodule, "bias", None)
        )
        if isinstance(bias, torch.Tensor):
            result.add(id(bias))
    # MultiheadAttention stores packed/learned biases directly as
    # ``in_proj_bias`` and optional ``bias_k``/``bias_v`` parameters rather
    # than as child Linear modules' ``bias`` attributes.
    for name, parameter in module.named_parameters():
        leaf_name: str = name.rsplit(".", maxsplit=1)[-1]
        if "bias" in leaf_name:
            result.add(id(parameter))
    return result


def _role_modules(module: StageModule) -> tuple[tuple[str, nn.Module, float], ...]:
    """Map the stage's disjoint module roles to their learning rates.

    Args:
        module (StageModule): Explicit composition.

    Returns:
        tuple[tuple[str, nn.Module, float], ...]: Role/module/rate triples.
    """
    # Placeholder rates are replaced by ``build_optimizer``; this function only
    # supplies stable role/module structure without introspecting name prefixes.
    if isinstance(module, HeadStage):
        return (("head", module.head, 0.0),)
    if isinstance(module, VisionHeadStage):
        return (("head", module.head, 0.0), ("vision", module.vision_encoder, 0.0))
    return (
        ("head", module.pruner.head, 0.0),
        ("vision", module.pruner.vision_encoder, 0.0),
        ("text", module.pruner.text_encoder, 0.0),
    )


def build_optimizer(
    module: StageModule,
    *,
    stage: Stage,
    planned_updates: int,
    config: TrainingConfig = TrainingConfig(),
) -> OptimizerBundle:
    """Build fresh role-specific AdamW groups and warmup/cosine schedule.

    Args:
        module (StageModule): Exact stage composition.
        stage (Stage): Stage matching ``module``.
        planned_updates (int): Scheduler horizon for this stage.
        config (TrainingConfig): Fixed optimization policy.

    Returns:
        OptimizerBundle: Optimizer, scheduler, and audit names.

    Raises:
        ValueError: Composition/stage mismatch, empty groups, duplicate
            parameters, or an invalid update horizon.
    """
    expected_type: type[nn.Module] = {
        Stage.HEAD: HeadStage,
        Stage.VISION_HEAD: VisionHeadStage,
        Stage.FULL: FullStage,
    }[stage]
    if not isinstance(module, expected_type):
        raise ValueError("stage enum does not match module composition")
    if planned_updates <= 0:
        raise ValueError("planned_updates must be positive")
    rates: dict[str, float] = {"head": config.head_lr[int(stage) - 1]}
    if stage >= Stage.VISION_HEAD:
        rates["vision"] = config.vision_lr[int(stage) - 2]
    if stage is Stage.FULL:
        rates["text"] = config.text_lr

    no_decay: set[int] = _no_decay_parameter_ids(module)
    groups: list[dict[str, object]] = []
    all_names: list[str] = []
    seen: set[int] = set()
    for role, role_module, _placeholder in _role_modules(module):
        decay_parameters: list[nn.Parameter] = []
        no_decay_parameters: list[nn.Parameter] = []
        for name, parameter in role_module.named_parameters():
            parameter_id: int = id(parameter)
            if parameter_id in seen:
                raise ValueError(
                    f"parameter appears in multiple optimizer roles: {name}"
                )
            seen.add(parameter_id)
            all_names.append(f"{role}.{name}")
            if parameter_id in no_decay:
                no_decay_parameters.append(parameter)
            else:
                decay_parameters.append(parameter)
        if decay_parameters:
            groups.append(
                {
                    "params": decay_parameters,
                    "lr": rates[role],
                    "weight_decay": config.weight_decay,
                    "role": role,
                    "decay": True,
                }
            )
        if no_decay_parameters:
            groups.append(
                {
                    "params": no_decay_parameters,
                    "lr": rates[role],
                    "weight_decay": 0.0,
                    "role": role,
                    "decay": False,
                }
            )
    if not groups or not all_names:
        raise ValueError("stage composition has no optimizable parameters")
    optimizer: torch.optim.AdamW = torch.optim.AdamW(
        groups, betas=(0.9, 0.999), eps=1e-8
    )
    warmup_updates: int = math.ceil(config.warmup_fraction * planned_updates)

    def schedule(step: int) -> float:
        """Return warmup then cosine multiplier for one scheduler step.

        Args:
            step (int): Zero-based completed optimizer update count.

        Returns:
            float: Multiplicative LR factor in ``[0, 1]``.
        """
        if warmup_updates > 0 and step < warmup_updates:
            return float(step + 1) / warmup_updates
        decay_updates: int = max(1, planned_updates - warmup_updates)
        progress: float = min(1.0, max(0.0, (step - warmup_updates) / decay_updates))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler: torch.optim.lr_scheduler.LambdaLR = torch.optim.lr_scheduler.LambdaLR(
        optimizer, schedule
    )
    return OptimizerBundle(
        optimizer=optimizer,
        scheduler=scheduler,
        parameter_names=tuple(all_names),
    )
