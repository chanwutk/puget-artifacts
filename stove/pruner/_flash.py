# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Require FlashAttention for compatible CUDA pruner components."""

from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import contextmanager
from typing import Literal, TypeAlias

import torch
from torch import nn
from torch.nn.attention import sdpa_kernel, SDPBackend

# Global fail-fast switch. Production defaults to enforced FlashAttention.
ENFORCE_FLASH_ENV: str = "STOVE_ENFORCE_FA"

# Audited components whose eligible CUDA execution must use FlashAttention.
FlashAttentionComponent: TypeAlias = Literal[
    "patch32_vision_self_attention",
    "naflex_vision_self_attention",
    "siglip2_text_self_attention",
    "spatial_patch_to_query",
    "temporal_cube_to_temporal_query",
    "spatial_patch_self_attention",
    "temporal_cross_cube_self_attention",
    "prompt_self_attention",
]
FLASH_ATTENTION_REQUIRED_COMPONENTS: tuple[FlashAttentionComponent, ...] = (
    "patch32_vision_self_attention",
    "naflex_vision_self_attention",
    "siglip2_text_self_attention",
    "spatial_patch_to_query",
    "temporal_cube_to_temporal_query",
    "spatial_patch_self_attention",
    "temporal_cross_cube_self_attention",
    "prompt_self_attention",
)

# Towers and spatial/temporal self-attention require Flash when unpadded.
FLASH_ATTENTION_CONDITIONAL_COMPONENTS: tuple[FlashAttentionComponent, ...] = (
    "naflex_vision_self_attention",
    "siglip2_text_self_attention",
    "spatial_patch_self_attention",
    "temporal_cross_cube_self_attention",
    "prompt_self_attention",
)

# Padding masks currently route these components through non-flash SDPA.
FLASH_DEFERRED_MASKED_SDPA_COMPONENTS: tuple[str, ...] = (
    "naflex_vision_self_attention",
    "siglip2_text_self_attention",
    "prompt_self_attention",
    "spatial_patch_self_attention",
    "temporal_cross_cube_self_attention",
)

# No pruner attention component needs an explicit attention matrix.
FLASH_DEFERRED_MANUAL_COMPONENTS: tuple[str, ...] = ()


@contextmanager
def required_flash_attention_backend() -> Generator[None, None, None]:
    """Disable every SDPA backend except FlashAttention when enforcement is on.

    This small context is shared by ordinary forwards and activation-checkpoint
    recomputation so neither execution path can silently select another kernel.

    Yields:
        None: Control while the required backend policy is active.

    Raises:
        RuntimeError: Work inside the enforced context cannot use FlashAttention.
    """
    if not flash_attention_is_enforced():
        yield
        return
    with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
        yield


def flash_attention_is_enforced() -> bool:
    """Return the fail-closed global FlashAttention policy.

    Returns:
        bool: ``True`` unless ``STOVE_ENFORCE_FA`` is exactly ``"0"``.
    """
    configured: str = os.environ.get(ENFORCE_FLASH_ENV, "1").strip()
    return configured != "0"


def required_flash_cross_attention(
    attention: nn.MultiheadAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
    """Run unmasked cross-attention without permitting a CUDA fallback.

    ``nn.MultiheadAttention`` reaches PyTorch SDPA when attention weights are
    not requested. Restricting SDPA to its FlashAttention backend makes an
    unsupported CUDA shape or dtype fail instead of silently selecting a
    slower implementation. Setting ``STOVE_ENFORCE_FA=0`` disables this backend
    restriction process-wide.

    Args:
        attention (nn.MultiheadAttention): Cross-attention module to execute.
        query (torch.Tensor): Query states shaped ``(B, Q, H)``.
        key (torch.Tensor): Key states shaped ``(B, K, H)``.
        value (torch.Tensor): Value states shaped ``(B, K, H)``.

    Returns:
        torch.Tensor: Cross-attention output shaped ``(B, Q, H)``.

    Raises:
        RuntimeError: CUDA cannot execute the FlashAttention SDPA backend, or
            the module unexpectedly returns attention weights.
    """
    output: torch.Tensor  # (B, Q, H)
    weights: torch.Tensor | None
    with required_flash_attention_backend():
        output, weights = attention(
            query,
            key,
            value,
            need_weights=False,
        )
    if weights is not None:
        raise RuntimeError("cross-attention unexpectedly returned attention weights")
    return output


def required_flash_self_attention(
    attention: nn.MultiheadAttention,
    hidden: torch.Tensor,
) -> torch.Tensor:
    """Run unpadded self-attention through Flash SDPA, including evaluation.

    Training keeps MHA's fused QKV projection. Evaluation uses a zero-copy
    query view to prevent MHA's native inference fastpath from bypassing SDPA
    and its Flash-only backend restriction.

    Args:
        attention (nn.MultiheadAttention): Self-attention module.
        hidden (torch.Tensor): Unpadded states ``(B,P,H)``.

    Returns:
        torch.Tensor: Self-attention output ``(B,P,H)``.

    Raises:
        RuntimeError: Enforced Flash SDPA cannot execute this input.
    """
    query: torch.Tensor = (  # (B,P,H)
        hidden if attention.training else hidden.view_as(hidden)
    )
    return required_flash_cross_attention(attention, query, hidden, hidden)
