"""Backend-neutral attention operations used by the model."""

from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar
from typing import Callable

import torch
from torch import nn


attention_backend: ContextVar[Callable[[], AbstractContextManager[None]]] = ContextVar(
    "attention_backend", default=nullcontext
)


def attention_context(attention_mask: torch.Tensor | None = None) -> AbstractContextManager[None]:
    return attention_backend.get()() if attention_mask is None else nullcontext()


def cross_attention(
    layer: nn.MultiheadAttention, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
) -> torch.Tensor:
    with attention_context():
        output, weights = layer(query, key, value, need_weights=False)
    if weights is not None:
        raise RuntimeError("Expected attention without returned weights")
    return output


def self_attention(layer: nn.MultiheadAttention, hidden: torch.Tensor) -> torch.Tensor:
    # Keep evaluation on SDPA instead of entering MHA's native inference path.
    query = hidden if layer.training else hidden.view_as(hidden)
    return cross_attention(layer, query, hidden, hidden)
