# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Frozen M4.9 reference scoring from raw inputs or reusable tower prefixes."""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from typing import cast, Protocol

import torch
from m721.cached_policy import CachedNaFlexPolicy
from m721.contract import CONTRACT
from m721.features import CachedFeatures, PrefixCache, PrefixInputs
from m721.inference.prompt import PreparedPrompt
from m721.naflex import NativeNaFlexPolicy

# This gate is much tighter than one BF16 ULP at unit magnitude; cache cuts
# preserve FP32 residuals and should not introduce another numerical recipe.
REFERENCE_CACHE_PARITY_RTOL: float = 1e-4
REFERENCE_CACHE_PARITY_ATOL: float = 1e-5


class ReferenceScorer(Protocol):
    """Raw callable surface of the frozen pretrained M4.9 policy."""

    def __call__(
        self,
        frames_uint8_thwc: torch.Tensor,
        prompt: str,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Return raw fine-grid logits for one context."""
        ...


@dataclass(frozen=True)
class ReferenceScores:
    """Materialized M4.9 score grid and provenance.

    Attributes:
        logits_fp32 (torch.Tensor): Contiguous CPU logits shaped ``(L,gh,gw)``.
        sha256 (str): Digest of dtype, shape, and exact tensor bytes.
        elapsed_seconds (float): End-to-end scorer wall time.
    """

    logits_fp32: torch.Tensor  # (L,gh,gw) CPU float32
    sha256: str
    elapsed_seconds: float

    def __post_init__(self) -> None:
        """Validate retained tensor and timing.

        Returns:
            None.

        Raises:
            ValueError: If the score record is malformed.
        """
        logits: torch.Tensor = self.logits_fp32  # (L,gh,gw)
        if (
            logits.ndim != 3
            or logits.dtype != torch.float32
            or logits.device.type != "cpu"
            or not logits.is_contiguous()
            or logits.numel() == 0
            or not bool(torch.isfinite(logits).all().item())
        ):
            raise ValueError("logits_fp32 must be finite contiguous CPU FP32 (L,gh,gw)")
        if self.sha256 != tensor_sha256(logits):
            raise ValueError("score digest differs from logits_fp32")
        if self.elapsed_seconds < 0.0:
            raise ValueError("elapsed_seconds must be nonnegative")


def tensor_sha256(value: torch.Tensor) -> str:
    """Hash tensor dtype, shape, and contiguous CPU bytes.

    Args:
        value (torch.Tensor): Tensor to authenticate.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    tensor: torch.Tensor = value.detach().to(device="cpu").contiguous()
    digest: hashlib._Hash = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    digest.update(tensor.view(torch.uint8).numpy().tobytes(order="C"))
    return digest.hexdigest()


def score_reference(
    scorer: ReferenceScorer,
    prompt: PreparedPrompt,
    *,
    expected_shape: tuple[int, int, int],
    cached_features: CachedFeatures | None = None,
) -> ReferenceScores:
    """Run the frozen M4.9 suffixes/head once and retain exact FP32 logits.

    Args:
        scorer (ReferenceScorer): Frozen pretrained M4.9 policy in eval mode.
        prompt (PreparedPrompt): Shared frames, text, and Qwen grid.
        expected_shape (tuple[int, int, int]): Required ``(L,gh,gw)`` action grid.
        cached_features (CachedFeatures | None): Shared vision-six/text-23
            prefixes; supplied inputs bypass both frozen prefix forwards.

    Returns:
        ReferenceScores: Validated CPU score grid, digest, and wall time.

    Raises:
        RuntimeError: If M4.9 returns the wrong grid shape.
    """
    device: torch.device = prompt.verifier_input.pixel_values.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started: float = time.perf_counter()
    with torch.inference_mode():
        raw: torch.Tensor  # (L,gh,gw)
        if cached_features is None:
            raw = scorer(
                prompt.pruner_frames,
                prompt.scorer_prompt,
                prompt.verifier_input.grid_thw,
            )
        else:
            cached_scorer: CachedNaFlexPolicy = cast(CachedNaFlexPolicy, scorer)
            raw = cached_scorer.forward_cached(cached_features)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed: float = time.perf_counter() - started
    logits: torch.Tensor = (  # (L,gh,gw)
        raw.detach().to(device="cpu", dtype=torch.float32).contiguous()
    )
    if tuple(logits.shape) != expected_shape:
        raise RuntimeError(
            f"M4.9 logits {tuple(logits.shape)} != expected {expected_shape}"
        )
    return ReferenceScores(
        logits_fp32=logits,
        sha256=tensor_sha256(logits),
        elapsed_seconds=elapsed,
    )


class _ReplayOnlyEncoder:
    """Fail if reopening an already captured context executes either prefix."""

    def encode_vision_prefix(
        self, frames_uint8_thwc: torch.Tensor, grid_thw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reject unexpected vision work during exact cache replay.

        Args:
            frames_uint8_thwc (torch.Tensor): Unused frames ``(F,H,W,3)``.
            grid_thw (torch.Tensor): Unused raw grid ``(1,3)``.

        Raises:
            RuntimeError: A supposedly captured vision prefix is missing.
        """
        del frames_uint8_thwc, grid_thw
        raise RuntimeError("smoke replay unexpectedly reran the vision prefix")

    def encode_text_prefix(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Reject unexpected text work during exact cache replay.

        Args:
            prompt (str): Unused exact scorer text.

        Raises:
            RuntimeError: A supposedly captured text prefix is missing.
        """
        del prompt
        raise RuntimeError("smoke replay unexpectedly reran the text prefix")


def verify_cached_reference(
    scorer: CachedNaFlexPolicy,
    prompt: PreparedPrompt,
    *,
    expected_shape: tuple[int, int, int],
    cached_features: CachedFeatures,
    cache: PrefixCache,
    inputs: PrefixInputs,
) -> ReferenceScores:
    """Gate smoke publication on full-tower parity and exact prefix-cache replay.

    This helper is called only for smoke's first unsaved context. Its successful
    context plan is the resume guard; normal mask generation performs only the
    cached suffix/head forward. Native remains an independent full-tower path.

    Args:
        scorer (CachedNaFlexPolicy): Completely frozen selected reference.
        prompt (PreparedPrompt): Shared native frames, exact text, and Qwen grid.
        expected_shape (tuple[int, int, int]): Required ``(L,gh,gw)`` grid.
        cached_features (CachedFeatures): Newly authenticated frozen prefixes.
        cache (PrefixCache): Immutable cache used by mask generation.
        inputs (PrefixInputs): Exact input identity to reopen for replay.

    Returns:
        ReferenceScores: Initial cached score grid retained for mask generation.

    Raises:
        AssertionError: Full-tower tolerance or exact replay does not hold.
        RuntimeError: A prefix is rerun, weights are trainable, or grids differ.
    """
    if scorer.training or any(
        parameter.requires_grad for parameter in scorer.parameters()
    ):
        raise RuntimeError("reference cache parity requires an all-frozen eval policy")
    reference: ReferenceScores = score_reference(
        scorer, prompt, expected_shape=expected_shape, cached_features=cached_features
    )
    device: torch.device = prompt.verifier_input.pixel_values.device
    baseline: NativeNaFlexPolicy = NativeNaFlexPolicy(
        device, frame_batch_size=CONTRACT.m41_frame_batch_size
    )
    baseline.requires_grad_(False)
    baseline.eval()
    full: ReferenceScores = score_reference(
        baseline, prompt, expected_shape=expected_shape
    )
    torch.testing.assert_close(
        reference.logits_fp32,
        full.logits_fp32,
        rtol=REFERENCE_CACHE_PARITY_RTOL,
        atol=REFERENCE_CACHE_PARITY_ATOL,
    )
    del baseline
    # Reopen both immutable payloads from disk rather than accepting the
    # capture object's resident vision tensor; this also covers requeue replay.
    replay_features: CachedFeatures = PrefixCache(cache.root).get_or_create(
        inputs,
        prompt.pruner_frames,
        prompt.verifier_input.grid_thw,
        _ReplayOnlyEncoder(),
    )
    replay: ReferenceScores = score_reference(
        scorer, prompt, expected_shape=expected_shape, cached_features=replay_features
    )
    if not torch.equal(reference.logits_fp32, replay.logits_fp32):
        raise AssertionError("cached reference replay changed exact FP32 logits")
    maximum_error: float = float(
        (reference.logits_fp32 - full.logits_fp32).abs().max().item()
    )
    logging.getLogger("m721.run_shard").info(
        "reference cache parity context=%s max_abs_error=%.9g rtol=%g atol=%g "
        "replay_exact=true prefix_replay_calls=0 logits_sha256=%s",
        inputs.context_id,
        maximum_error,
        REFERENCE_CACHE_PARITY_RTOL,
        REFERENCE_CACHE_PARITY_ATOL,
        reference.sha256,
    )
    return reference


__all__: list[str] = [
    "ReferenceScorer",
    "ReferenceScores",
    "REFERENCE_CACHE_PARITY_RTOL",
    "REFERENCE_CACHE_PARITY_ATOL",
    "score_reference",
    "tensor_sha256",
    "verify_cached_reference",
]
