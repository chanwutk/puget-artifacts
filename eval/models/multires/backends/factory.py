# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Factory for multi-resolution pruning backends."""

from __future__ import annotations

from typing import Any

from eval.models.multires.backends.common.base import MultiResBackend
from eval.models.multires.backends.identity.backend import NoneBackend
from eval.models.multires.backends.manual.backend import ManualKeepBackend
from eval.models.multires.backends.qformer.backend import QformerBackend


def make_backend(kind: str, host: Any, **kwargs: Any) -> MultiResBackend:
    """Construct a multi-res pruner backend.

    Args:
        kind (str): ``"qformer"`` (default, coarse+fine), ``"qformer_finest"`` (fine
            scale only -- no coarse 4x4; M1.4.4), ``"manual"`` (M1.8.2 -- a
            hand-authored keep grid, finest-only, no scorer; mask set per-sample
            via ``backend.set_mask(...)``), ``"m41"`` (clean exported M4.1
            pruner, finest-only), ``"m44_replay"`` (authenticated precomputed
            M4.4 mask), or ``"none"`` (dummy pruner -- single native scale,
            no pruning; the ``vanilla_mr`` fair-overhead ceiling).
        host (Any): The ``Qwen35MultiRes`` wrapper.
        **kwargs (Any): Backend-specific -- ``keep_ratio`` / ``keep_window`` /
            ``qformer_checkpoint`` / ``score_every_frame`` / ``prompt_mode`` /
            ``text_window_policy`` / ``text_chunk_max_content_tokens`` /
            ``blackout`` / ``noise`` / ``dim`` / ``blackout_embed`` /
            ``dim_embed`` / ``dim_embed_black`` / ``gate_mode`` / ``leaky_alpha``
            for the qformer kinds (``gate_mode='leaky'`` needs ``qformer_finest``;
            ``blackout`` / ``noise`` / ``dim`` / ``blackout_embed`` / ``dim_embed``
            are mutually exclusive); ``m41_export`` /
            ``m41_contract_sha256`` / ``m41_geometry_contract`` /
            ``m41_batching_contract`` / ``m41_score_batch_size`` /
            ``m41_policy_overlay`` / ``m41_policy_overlay_sha256`` /
            ``m41_run_contract_sha256`` / ``m41_policy_overlay_source`` /
            ``gate_mode`` / ``gate_threshold`` /
            ``coarse_m`` / ``coarse_in_budget`` for ``"m41"``;
            ``m44_policy_root`` / ``m44_policy_manifest_sha256`` /
            ``m44_method`` for ``"m44_replay"``; none for ``"none"``.
            Unknown keys are ignored per backend.

    Returns:
        MultiResBackend: Constructed backend implementation.

    Raises:
        ValueError: ``kind`` is unsupported or its configuration is invalid.
    """
    if kind in ("qformer", "qformer_finest"):
        qk: dict[str, Any] = {
            k: kwargs[k]
            for k in (
                "keep_ratio",
                "keep_window",
                "qformer_checkpoint",
                "score_every_frame",
                "prompt_mode",
                "text_window_policy",
                "text_chunk_max_content_tokens",
                "blackout",
                "noise",
                "dim",
                "blackout_embed",
                "dim_embed",
                "dim_embed_black",
                "gate_mode",
                "gate_threshold",
                "leaky_alpha",
                "leaky_beta",
                # M1.4.6. coarse_m / coarse_in_budget both default to the legacy
                # behaviour in QformerBackend, so a model_args string that omits
                # them reaches byte-identical code.
                "coarse_m",
                "coarse_in_budget",
                "frame_pool",
                "tile_fit",
                # M3.3. Runtime-only seam correction; "none" default keeps every
                # pre-M3.3 model_args string on byte-identical code.
                "tile_debias",
                # M3.3 random-selection control.
                "score_mode",
                # M3.3.1. Runtime-only (no weight change), and NOT part of
                # _derive_m18_config's checkpoint-arch contract -- these must
                # not participate in _check_arch_compatible.
                "scorer_channels_last",
                "scorer_compile",
            )
            if k in kwargs and kwargs[k] is not None
        }
        # qformer_finest = the coarse+fine qformer with the always-kept coarse
        # 4x4 scale dropped (single finest scale). The coarse-geometry knobs are
        # meaningless there, and SILENTLY dropping them would run a different
        # experiment than the model_args string says (``qformer_finest,coarse_m=2``
        # almost certainly means ``qformer,coarse_m=2``) -- so let QformerBackend's
        # own guard raise instead of stripping them here.
        if kind == "qformer_finest":
            qk["include_coarse"] = False
        return QformerBackend(host, **qk)
    if kind == "m41":
        # Keep this import local: reconstructing a clean pruner needs Hugging
        # Face towers and export assets that no other backend should load.
        from eval.models.multires.backends.m41.backend import M41PrunerBackend

        if "m41_score_chunk_size" in kwargs:
            raise ValueError(
                "m41_score_chunk_size is retired; use the positive fixed "
                "m41_score_batch_size with the authenticated batching contract"
            )
        if bool(kwargs.get("scorer_compile", False)):
            raise ValueError("M4.1 benchmark deployment is pinned to eager execution")

        mk: dict[str, Any] = {
            key: kwargs[key]
            for key in (
                "keep_ratio",
                "keep_window",
                "m41_export",
                "m41_contract_sha256",
                "m41_geometry_contract",
                "m41_batching_contract",
                "m41_score_batch_size",
                "m41_policy_overlay",
                "m41_policy_overlay_sha256",
                "m41_run_contract_sha256",
                "m41_policy_overlay_source",
                "gate_mode",
                "gate_threshold",
                "coarse_m",
                "coarse_in_budget",
            )
            if key in kwargs and kwargs[key] is not None
        }
        return M41PrunerBackend(host, **mk)
    if kind == "m44_replay":
        from eval.models.multires.backends.m44.backend import M44ReplayBackend

        rk: dict[str, Any] = {
            key: kwargs[key]
            for key in (
                "keep_ratio",
                "m44_policy_root",
                "m44_policy_manifest_sha256",
                "m44_method",
            )
            if key in kwargs and kwargs[key] is not None
        }
        return M44ReplayBackend(host, **rk)
    if kind == "manual":
        # M1.8.2 object-permanence probe: hand-authored keep grid, no scorer,
        # finest-only. Mask is set per-sample via backend.set_mask(...).
        return ManualKeepBackend(host)
    if kind in ("none", "dummy", "identity"):
        return NoneBackend(host)
    raise ValueError(
        f"unknown pruner backend {kind!r} "
        "(want 'qformer' | 'qformer_finest' | 'm41' | 'm44_replay' | "
        "'manual' | 'none')"
    )
