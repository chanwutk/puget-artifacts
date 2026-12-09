# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Verify which attention implementation a loaded HF model is using.

Different models on this cluster use a mix of:

- transformers >= 4.51 default ``sdpa`` (PyTorch's ``scaled_dot_product
  _attention``).  On H200 + bf16 + recent torch this dispatches to the
  in-tree FlashAttention-2 kernels for free (no ``flash-attn`` package
  required) — see ``torch.backends.cuda.flash_sdp_enabled()``.
- Older NVILA wrappers that pin ``attn_implementation="eager"`` (which
  is 3-5x slower on long-context prefill).
- The ``flash_attention_2`` path, which requires the Tri Dao
  ``flash-attn`` package to be installed (it is NOT installed in the
  M1.1.1 envs as of this writing).

This module logs a one-line summary at model-load time so we can spot
silent regressions if anyone pins to eager.
"""

import torch
from loguru import logger as eval_logger


def _sdpa_backend_flags() -> tuple[bool | None, bool | None, bool | None]:
    """Query the global SDPA backend enable flags (``None`` if unavailable)."""
    try:
        flash = torch.backends.cuda.flash_sdp_enabled()
        mem_eff = torch.backends.cuda.mem_efficient_sdp_enabled()
        math = torch.backends.cuda.math_sdp_enabled()
    except Exception:
        flash = mem_eff = math = None
    return flash, mem_eff, math


def _walk_config(
    prefix: str,
    obj: object,
    impls: list[tuple[str, str]],
    seen: set[int],
) -> None:
    """Recursively collect ``_attn_implementation`` from a config/module tree.

    ``impls`` and ``seen`` are mutated in place: ``impls`` accumulates the
    ``(component, impl)`` pairs found, ``seen`` guards against revisiting the
    same object (by ``id``) in a tree with shared/cyclic references.
    """
    if obj is None:
        return
    if id(obj) in seen:
        return
    seen.add(id(obj))
    impl = getattr(obj, "_attn_implementation", None)
    if impl is not None:
        impls.append((prefix or "root", str(impl)))
    # Common nested config attrs in HF VLMs.
    for child_attr in (
        "vision_config",
        "text_config",
        "llm_config",
        "llm",
        "vision_tower",
    ):
        child = getattr(obj, child_attr, None)
        if child is not None and hasattr(child, "config"):
            child = child.config
        _walk_config(
            f"{prefix}.{child_attr}" if prefix else child_attr, child, impls, seen
        )


def _collect_attn_impls(model: torch.nn.Module) -> list[tuple[str, str]]:
    """Collect ``(component, impl)`` pairs from ``model``'s config + submodules."""
    impls: list[tuple[str, str]] = []
    seen: set[int] = set()

    # Walk both the top-level config AND model-attached submodules.
    # VILA 2.0's ``LlavaLlamaModel`` exposes ``model.llm`` /
    # ``model.vision_tower`` as actual submodules (not as nested config
    # attrs), so the config-only walk above misses them.
    cfg = getattr(model, "config", None)
    _walk_config("", cfg, impls, seen)
    for child_attr in ("llm", "vision_tower"):
        child = getattr(model, child_attr, None)
        if child is not None and hasattr(child, "config"):
            _walk_config(child_attr, child.config, impls, seen)

    if not impls:
        # Fall back to module-level inspection: find the first
        # transformer layer and read its attention class name.
        for name, mod in model.named_modules():
            cls_name = type(mod).__name__
            if "Attention" in cls_name and "Layer" not in cls_name:
                impls.append((name, cls_name))
                break

    return impls


def log_attn_impl(model, *, label: str) -> None:
    """Inspect ``model`` and log the attention implementation in use.

    Walks the config tree (model.config + nested ``vision_config`` /
    ``text_config`` / ``llm`` etc.) and reports each component's
    ``_attn_implementation``.  Also reports the global SDPA backend
    flags so it's clear whether SDPA would resolve to FlashAttention-2.
    """
    flash, mem_eff, math = _sdpa_backend_flags()

    impls = _collect_attn_impls(model)

    impls_str = ", ".join(f"{k}={v}" for k, v in impls) or "unknown"
    eval_logger.info(
        f"[attn-verify] {label}: {impls_str} | "
        f"SDPA backends: flash={flash}, mem_eff={mem_eff}, math={math}"
    )
