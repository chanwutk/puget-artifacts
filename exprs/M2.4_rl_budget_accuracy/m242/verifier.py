# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Frozen local Qwen verifier for dense rollouts and hard validation.

Training prepares gate-independent vision/prompt state once, then evaluates the
eight masks sequentially.  The verifier is intentionally not an ``nn.Module``:
it never enters DDP, never receives gradients, and remains in evaluation mode.

**v6 coarse tier.** :meth:`LocalVerifier.pack_hard_mask` optionally packs an
always-kept COARSE whole-frame tier alongside the pruned finest grid
(``PLAN_v6.md`` §3.4). :meth:`LocalVerifier.score_hard_mask` consumes that
public packing result, keeping training and validation on the same path while
allowing labeling adapters to inspect the frozen model's logits and hidden
state themselves. The coarse tokens do not depend on the sampled mask, so they
are encoded ONCE per context by :meth:`LocalVerifier.prepare_coarse` and the
resulting :class:`CoarseContext` is passed into all eight rollouts.
``coarse=None`` (the default, and what ``coarse_m=0`` produces) is
byte-identical to the pre-v6 finest-only path.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch

# The coarse tier is built from the SAME three shared modules the eval wrapper
# (``eval/models/qwen35_multires.py``) uses -- one spec constructor, one encode
# loop, one packer -- so a trained policy's coarse stream and its deployed
# coarse stream cannot drift apart. None of the three import ``_base`` /
# ``lmms_eval``, which is why this module stays importable (and CPU-testable)
# off the eval env.
from eval.models.multires.encode import encode_scales, EncodeContext, null_timer
from eval.models.multires.geom import (
    coarse_scale_spec,
    QWEN_GROUP_PX,
    ScaleBundle,
    ScaleSpec,
)
from eval.models.multires.patchify import frames_to_gpu
from eval.models.qwen35_prune._group_keep import (
    gate_per_patch_from_group_gate,
    group_aligned_merge,
    keep_per_patch_from_group_mask,
    merge_all_groups,
)
from eval.models.qwen35_prune._vision_encoder import (
    _run_vit_blocks,
    encode_kept_patches,
)
from PIL import Image as PILImage
from training.forward.sparse_forward import (
    _pack_scales,
    _pack_single_scale,
    _splice_visual,
    PackedSparse,
)
from training.loss.distill import kl_distill_loss_topk

from m242.config import AnswerScoringMode

# OpenAI-CLIP normalize statistics Qwen3.5-VL's processors use. Only a fallback:
# the real values are read off the video processor. Mirrors the identical
# fallback in ``eval/models/qwen35_multires.py`` so the two agree if a processor
# ever stops exposing them.
_CLIP_IMAGE_MEAN: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
_CLIP_IMAGE_STD: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)


@dataclass(frozen=True)
class VerifierInput:
    """Device-resident tensors for one video-question context.

    Attributes:
        pixel_values (torch.Tensor): Raw patches with shape ``(P_full, 1536)``.
        grid_thw (torch.Tensor): Qwen patch grid with shape ``(1, 3)``.
        input_ids (torch.Tensor): Prompt and answer IDs with shape ``(1, S)``.
        attention_mask (torch.Tensor): Attention mask with shape ``(1, S)``.
        labels (torch.Tensor): Answer labels with shape ``(1, S)``.
        answer_scoring_mode (AnswerScoringMode): Task-specific scoring rule.
        include_terminal_token_in_reward (bool): Whether sequence scoring
            includes the final labeled chat-terminal token.
        task_family (str): Stable task-family value used in result metrics.
        teacher_topk_logits (torch.Tensor | None): ``(A_gen, k)`` cached teacher
            raw logits per generated answer position (KL_TOPK scoring only).
        teacher_topk_idx (torch.Tensor | None): ``(A_gen, k)`` vocab indices of
            the teacher top-k (KL_TOPK scoring only).
        gold_answer_token (int | None): Dataset gold answer token, used only for
            the KL-mode first-position argmax accuracy diagnostic.
        kl_temp (float): Distillation temperature for the truncated forward KL.
        kl_reward_temp (float): Shaping temperature in ``exp(-KL/tau)``.
        mm_token_type_ids (torch.Tensor | None): Processor-provided multimodal
            token types with shape ``(1, S)`` (text=0, image=1, video=2).  This
            remains optional so pre-existing sparse-only M2.4 callers retain
            their positional construction contract.
    """

    pixel_values: torch.Tensor
    grid_thw: torch.Tensor
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    answer_scoring_mode: AnswerScoringMode = AnswerScoringMode.FIRST_TOKEN
    include_terminal_token_in_reward: bool = False
    task_family: str = "mcqa"
    teacher_topk_logits: torch.Tensor | None = None
    teacher_topk_idx: torch.Tensor | None = None
    gold_answer_token: int | None = None
    kl_temp: float = 1.0
    kl_reward_temp: float = 1.0
    mm_token_type_ids: torch.Tensor | None = None

    def __post_init__(self) -> None:
        """Normalize enum-like caller values at the verifier boundary.

        Returns:
            None.
        """
        mode: AnswerScoringMode = AnswerScoringMode(self.answer_scoring_mode)
        object.__setattr__(self, "answer_scoring_mode", mode)
        object.__setattr__(self, "task_family", str(self.task_family))
        if self.mm_token_type_ids is not None:
            if self.mm_token_type_ids.shape != self.input_ids.shape:
                raise ValueError(
                    "mm_token_type_ids must have the same shape as input_ids"
                )
            if self.mm_token_type_ids.dtype not in (
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            ):
                raise ValueError("mm_token_type_ids must have an integer dtype")


@dataclass(frozen=True)
class PositionState:
    """Gate-independent Qwen vision positions.

    Attributes:
        additive (torch.Tensor): Absolute positions, ``(P_full, vit_hidden)``.
        rotary (tuple[torch.Tensor, torch.Tensor]): Rotary cosine and sine tensors.
        cu_seqlens (torch.Tensor): Cube boundaries with shape ``(grid_t + 1,)``.
    """

    additive: torch.Tensor
    rotary: tuple[torch.Tensor, torch.Tensor]
    cu_seqlens: torch.Tensor


@dataclass(frozen=True)
class PackedPrompt:
    """Gate-independent dense prompt and answer target.

    Attributes:
        input_ids (torch.Tensor): Packed IDs with shape ``(1, S')``.
        attention_mask (torch.Tensor): Packed mask with shape ``(1, S')``.
        position_ids (torch.Tensor): MRoPE positions with shape ``(3, 1, S')``.
        labels (torch.Tensor): Packed labels with shape ``(1, S')``.
        gold_token (int): First answer-token vocabulary ID.
        answer_scoring_mode (AnswerScoringMode): Task-specific scoring rule.
        include_terminal_token_in_reward (bool): Whether sequence scoring
            includes the final labeled chat-terminal token.
        task_family (str): Stable task-family value used in result metrics.
        teacher_topk_logits (torch.Tensor | None): ``(A_gen, k)`` teacher logits
            for KL_TOPK scoring (aligned with the labeled answer positions).
        teacher_topk_idx (torch.Tensor | None): ``(A_gen, k)`` teacher vocab
            indices for KL_TOPK scoring.
        gold_answer_token (int | None): Dataset gold answer token for the KL-mode
            first-position accuracy diagnostic.
        kl_temp (float): Distillation temperature for the truncated forward KL.
        kl_reward_temp (float): Shaping temperature in ``exp(-KL/tau)``.
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    labels: torch.Tensor
    gold_token: int
    answer_scoring_mode: AnswerScoringMode = AnswerScoringMode.FIRST_TOKEN
    include_terminal_token_in_reward: bool = False
    task_family: str = "mcqa"
    teacher_topk_logits: torch.Tensor | None = None
    teacher_topk_idx: torch.Tensor | None = None
    gold_answer_token: int | None = None
    kl_temp: float = 1.0
    kl_reward_temp: float = 1.0


@dataclass(frozen=True)
class PackedHardMaskInputs:
    """Model inputs produced by exact physical hard-mask packing.

    This is the public seam for consumers that need the verifier's canonical
    sparse fine-only or coarse-plus-fine packing but must inspect model outputs
    beyond :class:`RolloutResult`. Callers pass ``inputs_embeds`` and the
    matching prompt tensors to the frozen Qwen backbone without repacking.

    Attributes:
        prompt (PackedPrompt): Packed token IDs, attention, positions, labels,
            and answer metadata matching ``inputs_embeds``.
        inputs_embeds (torch.Tensor): Spliced text and visual embeddings with
            shape ``(1, S', llm_hidden)``.
    """

    prompt: PackedPrompt
    inputs_embeds: torch.Tensor  # (1, S', llm_hidden)


@dataclass(frozen=True)
class PreparedContext:
    """Cached state shared by all sequential masks for one context.

    Attributes:
        visual (Any): Frozen Qwen vision module.
        grid_thw (torch.Tensor): Patch grid with shape ``(1, 3)``.
        patch_embeddings (torch.Tensor): Patch embeddings, ``(P_full, vit_hidden)``.
        positions (PositionState): Static vision positions.
        packed (PackedPrompt): Static dense prompt.
        merge_size (int): Qwen spatial merge side.
        visual_tokens (int): Number of merge-group actions ``N``.
    """

    visual: Any
    grid_thw: torch.Tensor
    patch_embeddings: torch.Tensor
    positions: PositionState
    packed: PackedPrompt
    merge_size: int
    visual_tokens: int


@dataclass(frozen=True)
class CoarseContext:
    """Encoded always-kept COARSE whole-frame tier for one video context.

    The v6 coarse tier (``PLAN_v6.md`` §3.4) is a low-resolution thumbnail of
    every frame that rides beside the pruned finest grid. It is **never scored
    and never gated**: every coarse token is kept, by construction, exactly as
    ``eval/models/multires/backends.py`` deploys it.

    Because nothing here depends on the sampled mask, one instance is built per
    context by :meth:`LocalVerifier.prepare_coarse` and reused across all eight
    RLOO rollouts (8x the coarse resize + ViT + merge collapses to 1x).

    Shape legend: ``L`` = Qwen temporal cubes; ``cgh``/``cgw`` = the coarse
    merged-group grid; ``C = L * cgh * cgw``; ``llm_hidden`` = LLM hidden dim.

    Attributes:
        merged (torch.Tensor): ``(C, llm_hidden)`` encoded + merged coarse
            tokens, in the packer's row-major ``(t, R, C)`` order (what
            ``np.argwhere`` walks, which is the order ``merge_all_groups``
            emitted them in).
        alive (np.ndarray): ``(L, cgh, cgw)`` bool keep mask -- all ``True``.
            Kept as a real array (rather than implied) because it is what the
            packer plans against, and an all-kept coarse tier is an invariant
            worth being able to assert on.
        scale_grid (tuple[int, int]): ``(cgh, cgw)``, this video's coarse grid.
        finest (tuple[int, int]): ``(gh, gw)``, the finest merged grid the
            coarse cells' coverage centres map into. Must equal the finest grid
            of the context it is used with, or the packer silently crops
            coarse tokens.
        token_count (int): ``C`` -- the coarse tokens this context spends. Equal
            to ``m242.reward.budget_tokens(...).coarse`` by construction (both
            derive the grid from :func:`coarse_scale_spec`).
    """

    merged: torch.Tensor  # (C, llm_hidden)
    alive: np.ndarray  # (L, cgh, cgw) bool, all True
    scale_grid: tuple[int, int]
    finest: tuple[int, int]
    token_count: int


@dataclass(frozen=True)
class RolloutResult:
    """Verifier outputs for one sampled mask.

    Attributes:
        gold_probability (float): First-token probability for legacy scoring,
            or length-normalized answer score for sequence scoring.
        correct (float): First-token accuracy as zero or one, or NaN when the
            sequence scoring rule does not define exact-match accuracy.
        token_nll (float): Mean reference-token NLL for sequence scoring, or NaN
            for legacy first-token scoring.
        scoring_mode (AnswerScoringMode): Rule that produced this result.
        task_family (str): Stable task-family value for metric aggregation.
        mean_kl (float): Mean per-token teacher KL for KL_TOPK scoring, else NaN.
        first_token_kl (float): KL at the first answer position (KL_TOPK), else NaN.
        continuation_kl (float): Mean KL over answer positions after the first
            (KL_TOPK), or NaN when there is no continuation or for other modes.
    """

    gold_probability: float
    correct: float
    token_nll: float = float("nan")
    scoring_mode: AnswerScoringMode = AnswerScoringMode.FIRST_TOKEN
    task_family: str = "mcqa"
    mean_kl: float = float("nan")
    first_token_kl: float = float("nan")
    continuation_kl: float = float("nan")

    @property
    def answer_score(self) -> float:
        """Expose a task-neutral name for the reward's answer component.

        Returns:
            float: First-token probability or sequence geometric-mean
            probability, according to ``scoring_mode``.
        """
        return self.gold_probability


class VerifierBackend(Protocol):
    """Backend contract that permits a future sharded verifier implementation."""

    def prepare(self, inputs: VerifierInput) -> PreparedContext:
        """Prepare gate-independent state for one context."""
        ...

    def prepare_coarse(
        self,
        inputs: VerifierInput,
        frames: Sequence[PILImage.Image] | torch.Tensor,
        coarse_m: int,
    ) -> CoarseContext | None:
        """Encode the mask-independent coarse tier once for one context."""
        ...

    def score_masks(
        self, prepared: PreparedContext, group_gates: list[torch.Tensor]
    ) -> list[RolloutResult]:
        """Score sampled group gates in input order."""
        ...

    def score_hard_mask(
        self,
        inputs: VerifierInput,
        group_mask: torch.Tensor,
        coarse: CoarseContext | None = None,
    ) -> RolloutResult:
        """Score a deterministic mask using physical pre-ViT removal."""
        ...


class UnavailableVerifier:
    """Fail loudly if a cost-only run accidentally requests Qwen scoring."""

    def prepare(self, inputs: VerifierInput) -> PreparedContext:
        """Reject verifier preparation in a cost-only training run.

        Args:
            inputs (VerifierInput): Unused context tensors.

        Returns:
            PreparedContext: This method never returns.

        Raises:
            RuntimeError: Always, because Qwen was intentionally not loaded.
        """
        del inputs
        raise RuntimeError("Qwen is unavailable in the lambda_cost=1 fast path")

    def prepare_coarse(
        self,
        inputs: VerifierInput,
        frames: Sequence[PILImage.Image] | torch.Tensor,
        coarse_m: int,
    ) -> CoarseContext | None:
        """Reject coarse-tier encoding in a cost-only training run.

        Raises rather than returning ``None`` even at ``coarse_m == 0``: the
        coarse tier is encoded by the frozen Qwen vision tower, which this
        sentinel exists to prove was never loaded. A caller reaching here at all
        is asking a cost-only run to run Qwen.

        Args:
            inputs (VerifierInput): Unused context tensors.
            frames (Sequence[PIL.Image.Image] | torch.Tensor): Unused frames.
            coarse_m (int): Unused coarse-tier setting.

        Returns:
            CoarseContext | None: This method never returns.

        Raises:
            RuntimeError: Always, because Qwen was intentionally not loaded.
        """
        del inputs, frames, coarse_m
        raise RuntimeError("Qwen is unavailable in the lambda_cost=1 fast path")

    def score_masks(
        self, prepared: PreparedContext, group_gates: list[torch.Tensor]
    ) -> list[RolloutResult]:
        """Reject sampled-mask scoring in a cost-only training run.

        Args:
            prepared (PreparedContext): Unused prepared context.
            group_gates (list[torch.Tensor]): Unused rollout gates.

        Returns:
            list[RolloutResult]: This method never returns.

        Raises:
            RuntimeError: Always, because Qwen was intentionally not loaded.
        """
        del prepared, group_gates
        raise RuntimeError("Qwen is unavailable in the lambda_cost=1 fast path")

    def score_hard_mask(
        self,
        inputs: VerifierInput,
        group_mask: torch.Tensor,
        coarse: CoarseContext | None = None,
    ) -> RolloutResult:
        """Reject hard-mask scoring in a cost-only training run.

        Args:
            inputs (VerifierInput): Unused context tensors.
            group_mask (torch.Tensor): Unused deterministic mask.
            coarse (CoarseContext | None): Unused coarse tier.

        Returns:
            RolloutResult: This method never returns.

        Raises:
            RuntimeError: Always, because Qwen was intentionally not loaded.
        """
        del inputs, group_mask, coarse
        raise RuntimeError("Qwen is unavailable in the lambda_cost=1 fast path")


class LocalVerifier:
    """Single-GPU frozen Qwen verifier with sequential mask execution.

    Attributes:
        qwen (Any): Frozen Qwen3.5 conditional-generation model.
        video_token_id (int): Qwen video placeholder token ID.
        max_visual_tokens (int | None): Optional fail-fast merge-token ceiling.
        model_max_context_tokens (int | None): Qwen's configured sequence limit.
        answer_projection_chunk_rows (int): Maximum target rows projected
            through the vocabulary head at once.
        video_processor (Any | None): Qwen video processor driving the v6
            coarse tier's GPU patchify, or ``None`` for a finest-only run.
    """

    def __init__(
        self,
        qwen: Any,
        video_token_id: int,
        *,
        max_visual_tokens: int | None = None,
        answer_projection_chunk_rows: int = 16,
        video_processor: Any | None = None,
    ) -> None:
        """Bind a local frozen model.

        Args:
            qwen (Any): Fully loaded Qwen3.5 model on this rank's GPU.
            video_token_id (int): Video placeholder vocabulary ID.
            max_visual_tokens (int | None): Optional capacity guard for ``N``.
            answer_projection_chunk_rows (int): Positive vocabulary-head row
                chunk size for sequence scoring.
            video_processor (Any | None): The Qwen video processor
                (``AutoProcessor(...).video_processor``), required only by
                :meth:`prepare_coarse` -- it drives the GPU resize + patchify
                that realizes the coarse scale. ``None`` (the default) is the
                finest-only configuration; ``prepare_coarse`` then raises rather
                than silently falling back to the numerically different CPU/PIL
                path. Typed ``Any`` because the concrete class
                (``Qwen3VLVideoProcessor``) is resolved dynamically by
                ``AutoProcessor`` and only its ``__call__`` / ``image_mean`` /
                ``image_std`` surface is used. Built and handed over explicitly
                by ``m242.models.build_models``.

        Raises:
            ValueError: If either configured capacity is not positive.
        """
        if max_visual_tokens is not None and max_visual_tokens <= 0:
            raise ValueError("max_visual_tokens must be positive")
        if answer_projection_chunk_rows <= 0:
            raise ValueError("answer_projection_chunk_rows must be positive")
        self.qwen: Any = qwen
        self.video_token_id: int = int(video_token_id)
        self.max_visual_tokens: int | None = max_visual_tokens
        self.answer_projection_chunk_rows: int = answer_projection_chunk_rows
        self.video_processor: Any | None = video_processor
        text_config: Any = getattr(self.qwen.config, "text_config", self.qwen.config)
        raw_context_limit: object = getattr(
            text_config, "max_position_embeddings", None
        )
        self.model_max_context_tokens: int | None = (
            int(raw_context_limit)
            if isinstance(raw_context_limit, int) and raw_context_limit > 0
            else None
        )
        self.qwen.eval()

    @torch.no_grad()
    def prepare(self, inputs: VerifierInput) -> PreparedContext:
        """Cache patch embeddings, positions, and dense prompt packing.

        Args:
            inputs (VerifierInput): One device-resident context.

        Returns:
            PreparedContext: State reused by every mask in the group.

        Raises:
            RuntimeError: If the context exceeds the configured token ceiling.
        """
        self.qwen.eval()
        visual: Any = self.qwen.model.visual
        merge_size: int = int(visual.config.spatial_merge_size)
        grid_t: int = int(inputs.grid_thw[0, 0].item())
        grid_h: int = int(inputs.grid_thw[0, 1].item())
        grid_w: int = int(inputs.grid_thw[0, 2].item())
        visual_tokens: int = grid_t * (grid_h // merge_size) * (grid_w // merge_size)
        self._check_visual_capacity(visual_tokens)
        # Dense Leaky3 training retains every visual placeholder, so the raw
        # processor sequence length is already the packed LLM sequence length.
        self._check_sequence_capacity(int(inputs.input_ids.shape[1]))
        pixels: torch.Tensor = inputs.pixel_values.to(  # (P_full, 1536)
            dtype=visual.dtype
        )
        patch_embeddings: torch.Tensor = visual.patch_embed(  # (P_full, vit_hidden)
            pixels
        )
        positions: PositionState = self._positions(
            visual, inputs.grid_thw, patch_embeddings.device
        )
        packed: PackedPrompt = self._pack(inputs, patch_embeddings.device)
        return PreparedContext(
            visual=visual,
            grid_thw=inputs.grid_thw,
            patch_embeddings=patch_embeddings,
            positions=positions,
            packed=packed,
            merge_size=merge_size,
            visual_tokens=visual_tokens,
        )

    @torch.no_grad()
    def prepare_coarse(
        self,
        inputs: VerifierInput,
        frames: Sequence[PILImage.Image] | torch.Tensor,
        coarse_m: int,
    ) -> CoarseContext | None:
        """Encode this context's always-kept COARSE whole-frame tier, once.

        **Call this ONCE per video-question context and pass the result into
        every rollout's** :meth:`score_hard_mask`. The coarse tokens are a pure
        function of the frames -- they are never scored and never gated
        (``PLAN_v6.md`` §3.4) -- so they do not depend on the sampled mask, and
        re-encoding them inside the RLOO loop would pay the coarse resize + ViT
        + merge 8x for one answer. That hoist is the caller's job (``m242.
        rollout``); this method is written to be hoistable, not to hoist itself.

        This is a **new entry point, not an extension of** :meth:`prepare`:
        ``prepare`` is only reached on the ``PruneMode.SUPPRESS`` branch, while
        the coarse tier is needed on the ``DROP`` branch (and in validation),
        which never calls it.

        The spec comes from :func:`eval.models.multires.geom.coarse_scale_spec`
        and the encode from :func:`eval.models.multires.encode.encode_scales` --
        the same two calls ``eval/models/multires/backends.py`` and
        ``eval/models/qwen35_multires.py`` make -- so the trained coarse stream
        and the deployed coarse stream are produced by one implementation.

        **GPU patchify, deliberately.** ``gpu_patchify=True`` is what eval's
        deployed default runs; the CPU/PIL resize path differs numerically
        (torch bilinear + antialias vs PIL bilinear, see
        ``multires/patchify.py``), and a train/eval mismatch in the coarse
        pixels would be invisible -- both sides would look self-consistent.
        That is why a ``video_processor`` is required rather than optional with
        a CPU fallback.

        Args:
            inputs (VerifierInput): One device-resident context. Only
                ``pixel_values`` (as the base-resolution fallback the coarse
                scale never uses, since it always resizes) and ``grid_thw`` are
                read.
            frames (Sequence[PIL.Image.Image] | torch.Tensor): This context's
                decoded frames, at the SAME canonical geometry that produced
                ``inputs.pixel_values`` (M2.4's dataset passes
                ``pruner_frame_px=None``, so ``batch["pruner_frames"]`` is
                exactly that). A PIL sequence is staged to a resident
                ``(T, 3, H, W)`` uint8 GPU tensor here; an already-staged tensor
                of that form is used as-is.
            coarse_m (int): Coarse raw patches per 256 px tile side. ``0`` means
                **finest-only** (M2.4's ``TrainConfig.coarse_m`` convention) and
                short-circuits to ``None`` -- note this differs from
                ``coarse_scale_spec``, where ``0`` selects the legacy fixed 4x4
                grid. Otherwise even and within ``[2, 16]``.

        Returns:
            CoarseContext | None: The encoded coarse tier, or ``None`` when
            ``coarse_m == 0``.

        Raises:
            RuntimeError: If no ``video_processor`` was supplied, or the staged
                frame count does not pair into this context's cubes.
            ValueError: Propagated from :func:`coarse_scale_spec` -- an odd or
                out-of-range ``coarse_m``, or a coarse grid finer than the
                finest grid (whose tokens the packer would silently crop).
        """
        if coarse_m == 0:
            # Finest-only. Returning before touching anything keeps a v5-shaped
            # run byte-identical AND lets it run with no video processor at all.
            return None
        self.qwen.eval()
        visual: Any = self.qwen.model.visual
        merge_size: int = int(visual.config.spatial_merge_size)
        grid_t: int = int(inputs.grid_thw[0, 0].item())
        gh: int = int(inputs.grid_thw[0, 1].item()) // merge_size
        gw: int = int(inputs.grid_thw[0, 2].item()) // merge_size
        # The base processor grid is exactly QWEN_GROUP_PX px per merged group;
        # the eval backend derives proc_h/proc_w the same way
        # (``backends._base_geom``), and so does ``m242.reward.budget_tokens``.
        spec: ScaleSpec = coarse_scale_spec(
            gh * QWEN_GROUP_PX, gw * QWEN_GROUP_PX, coarse_m, gh, gw
        )
        if self.video_processor is None:
            raise RuntimeError(
                f"coarse_m={coarse_m} needs a video processor to patchify the "
                "coarse scale on the GPU (the CPU/PIL resize path is "
                "numerically different, so falling back to it would silently "
                "break train/eval parity); pass build_models(coarse_m=...) so "
                "it constructs and hands one over"
            )
        device: torch.device = inputs.pixel_values.device
        staged: torch.Tensor  # (T, 3, H, W) uint8, resident
        if isinstance(frames, torch.Tensor):
            staged = frames
        else:
            # uint8 keeps the resident tensor ~4x smaller than float32; the
            # chunked patchify driver casts each chunk to float at resize time.
            staged = frames_to_gpu(list(frames), device, dtype=torch.uint8)
        if int(staged.shape[0]) != 2 * grid_t:
            # Qwen pairs (f0, f1) into one cube (temporal_patch_size=2), so a
            # frame count that is not 2*L means these frames did not produce
            # this context's pixel_values -- the coarse and fine tiers would
            # then describe different videos.
            raise RuntimeError(
                f"coarse tier got {int(staged.shape[0])} frames for grid_t="
                f"{grid_t}; Qwen pairs frames into cubes, so it needs exactly "
                f"{2 * grid_t}"
            )
        embeddings: torch.Tensor = self.qwen.model.get_input_embeddings().weight
        # (V, llm_hidden)
        img_mean, img_std = self._normalize_stats()
        ctx: EncodeContext = EncodeContext(
            visual=visual,
            device=device,
            model_dtype=embeddings.dtype,
            llm_hidden=int(embeddings.shape[1]),
            gpu_patchify=True,
            video_processor=self.video_processor,
            img_mean=img_mean,
            img_std=img_std,
            # No sub-timers in training: null_timer skips the cuda.synchronize()
            # the eval timer does on every enter/exit.
            timer=null_timer,
            # CPU-path rebuild hook; unreachable under gpu_patchify=True.
            build_inputs=None,
        )
        bundle: ScaleBundle = encode_scales(
            ctx,
            staged,
            inputs.pixel_values,
            inputs.grid_thw,
            [spec],
        )
        merged: torch.Tensor = bundle.merged_list[0]  # (C, llm_hidden)
        alive: np.ndarray = bundle.alive_list[0]  # (L, cgh, cgw) bool
        coarse_gh, coarse_gw = spec.scale_grid
        token_count: int = grid_t * coarse_gh * coarse_gw  # C
        # The coarse tier is all-kept by construction. Assert it rather than
        # assume it: the budget (``reward.budget_tokens``) charges exactly
        # L*cgh*cgw, and a partially-kept coarse scale would make the recorded
        # token cost a lie in a way no downstream check would notice.
        assert alive.shape == (grid_t, coarse_gh, coarse_gw) and bool(alive.all()), (
            f"coarse alive {alive.shape} (sum={int(alive.sum())}) is not the "
            f"all-kept {(grid_t, coarse_gh, coarse_gw)} grid"
        )
        assert int(merged.shape[0]) == token_count, (
            f"coarse encode produced {int(merged.shape[0])} merged tokens, "
            f"expected L*cgh*cgw={token_count}"
        )
        return CoarseContext(
            merged=merged,
            alive=alive,
            scale_grid=(coarse_gh, coarse_gw),
            finest=(gh, gw),
            token_count=token_count,
        )

    @torch.no_grad()
    def score_masks(
        self, prepared: PreparedContext, group_gates: list[torch.Tensor]
    ) -> list[RolloutResult]:
        """Score gates sequentially to keep peak device memory bounded.

        Args:
            prepared (PreparedContext): Cached same-context state.
            group_gates (list[torch.Tensor]): Flat ``(N,)`` Leaky3 gates.

        Returns:
            list[RolloutResult]: Results in gate order.
        """
        self.qwen.eval()
        results: list[RolloutResult] = []
        for group_gate in group_gates:
            results.append(self._score_gate(prepared, group_gate))
        return results

    @torch.no_grad()
    def pack_hard_mask(
        self,
        inputs: VerifierInput,
        group_mask: torch.Tensor,
        coarse: CoarseContext | None = None,
    ) -> PackedHardMaskInputs:
        """Pack one exact fine-grid mask for the frozen Qwen backbone.

        Rejected fine groups are physically removed before the vision tower.
        When ``coarse`` is present, its pre-encoded always-kept tokens are
        packed ahead of the retained fine tokens within each temporal cube.
        The returned prompt and embeddings are the exact inputs consumed by
        :meth:`score_hard_mask`; labeling adapters can therefore run the same
        frozen backbone while retaining logits or hidden states.

        Args:
            inputs (VerifierInput): One device-resident context.
            group_mask (torch.Tensor): Boolean mask with shape ``(L, gh, gw)``
                over the FINE merge-group grid. The coarse tier is not part of
                the action space, so this mask never covers it.
            coarse (CoarseContext | None): The context's pre-encoded coarse
                tier from :meth:`prepare_coarse`, reused across the group's
                rollouts. ``None`` (the default) is the finest-only path and is
                byte-identical to the pre-v6 implementation.

        Returns:
            PackedHardMaskInputs: Matching packed prompt metadata and spliced
            model inputs.

        Raises:
            ValueError: If the mask shape or the coarse tier disagrees with this
                context's ``(L, gh, gw)`` geometry.
        """
        self.qwen.eval()
        visual: Any = self.qwen.model.visual
        pixels: torch.Tensor = inputs.pixel_values.to(  # (P_full, 1536)
            dtype=visual.dtype
        )
        device: torch.device = pixels.device
        grid_t: int = int(inputs.grid_thw[0, 0].item())
        merge_size: int = int(visual.config.spatial_merge_size)
        gh: int = int(inputs.grid_thw[0, 1].item()) // merge_size
        gw: int = int(inputs.grid_thw[0, 2].item()) // merge_size
        # The dense-plan visual budget: every fine group plus the always-kept
        # coarse tokens. Collapses to the pre-v6 ``L*gh*gw`` when coarse is None.
        visual_tokens: int = grid_t * gh * gw + (
            0 if coarse is None else coarse.token_count
        )
        self._check_visual_capacity(visual_tokens)
        if tuple(group_mask.shape) != (grid_t, gh, gw):
            raise ValueError(
                f"hard mask shape {tuple(group_mask.shape)} != {(grid_t, gh, gw)}"
            )
        # (G, llm_hidden) + (L, gh, gw), or None when the mask keeps no group.
        fine: tuple[torch.Tensor, torch.Tensor] | None = self._encode_fine_groups(
            visual, pixels, inputs.grid_thw, group_mask
        )
        packed: PackedPrompt
        inputs_embeds: torch.Tensor  # (1, S', llm_hidden)
        if coarse is None:
            packed, inputs_embeds = self._finest_only_stream(
                inputs, fine, grid_t, gh, gw, device
            )
        else:
            packed, inputs_embeds = self._coarse_fine_stream(
                inputs, coarse, fine, grid_t, gh, gw, device
            )
        return PackedHardMaskInputs(prompt=packed, inputs_embeds=inputs_embeds)

    @torch.no_grad()
    def score_hard_mask(
        self,
        inputs: VerifierInput,
        group_mask: torch.Tensor,
        coarse: CoarseContext | None = None,
    ) -> RolloutResult:
        """Physically remove rejected groups and score the packed context.

        This is the scoring entry point shared by training's
        ``PruneMode.DROP`` rollouts and hard validation. Packing is delegated to
        :meth:`pack_hard_mask` so external label extraction and the established
        scorer cannot drift onto different fine/coarse stream construction.

        Args:
            inputs (VerifierInput): One device-resident context.
            group_mask (torch.Tensor): Boolean mask with shape ``(L, gh, gw)``
                over the FINE merge-group grid. The coarse tier is not part of
                the action space, so this mask never covers it.
            coarse (CoarseContext | None): The context's pre-encoded coarse
                tier from :meth:`prepare_coarse`, reused across the group's
                rollouts. ``None`` (the default) selects the finest-only path.

        Returns:
            RolloutResult: Gold probability and first-token correctness.

        Raises:
            ValueError: If the mask shape or the coarse tier disagrees with this
                context's ``(L, gh, gw)`` geometry.
        """
        packed: PackedHardMaskInputs = self.pack_hard_mask(inputs, group_mask, coarse)
        return self._score_inputs_embeds(packed.inputs_embeds, packed.prompt)

    def _encode_fine_groups(
        self,
        visual: Any,
        pixels: torch.Tensor,
        grid_thw: torch.Tensor,
        group_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Sparse-encode and merge only the groups the hard mask keeps.

        Args:
            visual (Any): Frozen Qwen vision module.
            pixels (torch.Tensor): ``(P_full, 1536)`` raw patches, already cast
                to the vision tower's dtype.
            grid_thw (torch.Tensor): ``(1, 3)`` Qwen patch grid.
            group_mask (torch.Tensor): ``(L, gh, gw)`` bool keep mask.

        Returns:
            tuple[torch.Tensor, torch.Tensor] | None: ``(merged, group_alive)``
            with shapes ``(G, llm_hidden)`` and ``(L, gh, gw)``, or ``None``
            when the mask keeps nothing -- the sparse ViT cannot run on zero
            kept patches (``cu_seqlens`` / the rotary reshape degenerate), so
            that case is the caller's to realize.
        """
        if not bool(group_mask.any().item()):
            return None
        keep_per_patch: torch.Tensor = keep_per_patch_from_group_mask(
            group_mask
        )  # (P_full,)
        kept_hidden: torch.Tensor = encode_kept_patches(  # (K, vit_hidden)
            visual,
            pixels,
            grid_thw,
            keep_per_patch,
            grad_checkpoint=False,
        )
        merged, group_alive = group_aligned_merge(
            kept_hidden, keep_per_patch, grid_thw, visual
        )  # (G, llm_hidden), (L, gh, gw)
        return merged, group_alive

    def _finest_only_stream(
        self,
        inputs: VerifierInput,
        fine: tuple[torch.Tensor, torch.Tensor] | None,
        grid_t: int,
        gh: int,
        gw: int,
        device: torch.device,
    ) -> tuple[PackedPrompt, torch.Tensor]:
        """Pack + splice a single (fine) resolution scale -- the pre-v6 path.

        Args:
            inputs (VerifierInput): One device-resident context.
            fine (tuple[torch.Tensor, torch.Tensor] | None): The
                ``(merged, group_alive)`` from :meth:`_encode_fine_groups`, or
                ``None`` when the mask dropped every group.
            grid_t (int): Cubes ``L``.
            gh (int): Finest merged rows.
            gw (int): Finest merged columns.
            device (torch.device): Model device.

        Returns:
            tuple[PackedPrompt, torch.Tensor]: The packed prompt and the
            ``(1, S', llm_hidden)`` spliced input embeddings.
        """
        packed: PackedPrompt
        inputs_embeds: torch.Tensor  # (1, S', llm_hidden)
        if fine is not None:
            merged, group_alive = fine  # (G, llm_hidden), (L, gh, gw)
            packed = self._pack_with_alive(inputs, group_alive, device)
            self._check_sequence_capacity(int(packed.input_ids.shape[1]))
            inputs_embeds = _splice_visual(
                self.qwen, packed.input_ids, merged, self.video_token_id
            )
        else:
            # Zero-keep rollout: no video token survives, so there is nothing to
            # splice and the prompt is the plain (video-free) embedding lookup.
            dead_alive: torch.Tensor = torch.zeros(  # (L, gh, gw)
                (grid_t, gh, gw), dtype=torch.bool, device=device
            )
            packed = self._pack_with_alive(inputs, dead_alive, device)
            self._check_sequence_capacity(int(packed.input_ids.shape[1]))
            inputs_embeds = self.qwen.model.get_input_embeddings()(packed.input_ids)
        return packed, inputs_embeds

    def _coarse_fine_stream(
        self,
        inputs: VerifierInput,
        coarse: CoarseContext,
        fine: tuple[torch.Tensor, torch.Tensor] | None,
        grid_t: int,
        gh: int,
        gw: int,
        device: torch.device,
    ) -> tuple[PackedPrompt, torch.Tensor]:
        """Pack + splice the two-scale (coarse then fine) v6 visual stream.

        The scales go in coarse -> fine order, and the packer emits them in that
        order **within each cube** (``PLAN_v6.md`` §3.4), placing each coarse
        token at the coverage centre of the fine region it covers.

        **The zero-keep early-out does not apply here.** The finest-only path
        can shortcut an all-dropped mask to "no visual tokens at all"; with a
        coarse tier that is false -- the coarse tokens are always kept, so the
        stream is still non-empty and must still be spliced. Getting this wrong
        would answer blind while looking like a legitimate low-budget rollout.

        Args:
            inputs (VerifierInput): One device-resident context.
            coarse (CoarseContext): This context's pre-encoded coarse tier.
            fine (tuple[torch.Tensor, torch.Tensor] | None): The
                ``(merged, group_alive)`` from :meth:`_encode_fine_groups`, or
                ``None`` when the mask dropped every fine group.
            grid_t (int): Cubes ``L``.
            gh (int): Finest merged rows.
            gw (int): Finest merged columns.
            device (torch.device): Model device.

        Returns:
            tuple[PackedPrompt, torch.Tensor]: The packed prompt and the
            ``(1, S', llm_hidden)`` spliced input embeddings.

        Raises:
            ValueError: If the coarse tier's cube count, coverage-centre target
                grid, token width or dtype disagrees with this context.
        """
        llm_hidden: int = int(coarse.merged.shape[1])
        if int(coarse.alive.shape[0]) != grid_t:
            raise ValueError(
                f"coarse tier has {int(coarse.alive.shape[0])} cubes but this "
                f"context has {grid_t}; it was prepared for another video"
            )
        if coarse.finest != (gh, gw):
            # The packer maps each coarse cell's coverage centre into ``finest``
            # and CROPS anything landing past the real grid, so a mismatch here
            # deletes coarse tokens silently and unbalances the token budget.
            raise ValueError(
                f"coarse tier targets finest grid {coarse.finest} but this "
                f"context's is {(gh, gw)}"
            )
        fine_merged: torch.Tensor  # (G, llm_hidden)
        fine_alive: torch.Tensor  # (L, gh, gw) bool
        if fine is not None:
            fine_merged, fine_alive = fine
            if int(fine_merged.shape[1]) != llm_hidden:
                raise ValueError(
                    f"fine tokens are {int(fine_merged.shape[1])}-wide but "
                    f"coarse tokens are {llm_hidden}-wide"
                )
            if fine_merged.dtype != coarse.merged.dtype:
                # The gather writes both tiers into one buffer typed from the
                # coarse tensor; a dtype split would silently downcast one tier.
                raise ValueError(
                    f"fine tokens are {fine_merged.dtype} but coarse tokens are "
                    f"{coarse.merged.dtype}; both come from the frozen vision "
                    "tower, so a split means one tier was built differently"
                )
        else:
            # Every fine group dropped: an empty fine tier, NOT an empty stream.
            fine_merged = torch.zeros(
                (0, llm_hidden), dtype=coarse.merged.dtype, device=coarse.merged.device
            )
            fine_alive = torch.zeros((grid_t, gh, gw), dtype=torch.bool, device=device)
        coarse_gh, coarse_gw = coarse.scale_grid
        # ``finest_list`` is left at its default (``(gh, gw)`` for every scale),
        # which is exactly what ``coarse_scale_spec`` emits and what the check
        # on ``coarse.finest`` above has just confirmed.
        packed_scales: PackedSparse = _pack_scales(
            inputs.input_ids,
            inputs.attention_mask,
            [coarse.alive, fine_alive],
            np.asarray([[coarse_gh, coarse_gw], [gh, gw]], dtype=np.int64),  # (2, 2)
            self.video_token_id,
            device,
            gh=gh,
            gw=gw,
            labels=inputs.labels,
            merged_list=[coarse.merged, fine_merged],
            llm_hidden=llm_hidden,
        )
        gathered: torch.Tensor | None = packed_scales.merged  # (N, llm_hidden)
        assert gathered is not None, "merged_list was supplied, so is the gather"
        packed: PackedPrompt = self._packed_prompt(
            inputs,
            packed_scales.input_ids,
            packed_scales.attention_mask,
            packed_scales.position_ids,
            packed_scales.labels,
        )
        self._check_sequence_capacity(int(packed.input_ids.shape[1]))
        inputs_embeds: torch.Tensor = _splice_visual(  # (1, S', llm_hidden)
            self.qwen, packed.input_ids, gathered, self.video_token_id
        )
        return packed, inputs_embeds

    def validate_dense_plan(self, visual_tokens: int) -> None:
        """Validate a dense-rollout token estimate before video decoding.

        Args:
            visual_tokens (int): Planned visual tokens before prompt text.

        Returns:
            None.

        Raises:
            ValueError: If ``visual_tokens`` is not positive.
            RuntimeError: If backend or model context capacity is insufficient.
        """
        if visual_tokens <= 0:
            raise ValueError("planned visual_tokens must be positive")
        self._check_visual_capacity(visual_tokens)
        if (
            self.model_max_context_tokens is not None
            and visual_tokens >= self.model_max_context_tokens
        ):
            raise RuntimeError(
                f"planned dense context has at least {visual_tokens} visual tokens, "
                f"but Qwen max_position_embeddings is "
                f"{self.model_max_context_tokens}; pipeline parallelism alone "
                "cannot extend the context window, so reduce visual tokens or "
                "use a context-parallel extended-context verifier backend"
            )

    def _positions(
        self, visual: Any, grid_thw: torch.Tensor, device: torch.device
    ) -> PositionState:
        """Build additive and rotary positions for the full patch grid.

        Args:
            visual (Any): Qwen vision module.
            grid_thw (torch.Tensor): Patch grid with shape ``(1, 3)``.
            device (torch.device): Patch-embedding device.

        Returns:
            PositionState: Reusable position tensors.
        """
        # Transformers helpers reproduce Qwen3.5's model forward position path.
        # https://huggingface.co/docs/transformers/model_doc/qwen3_5
        from transformers.vision_utils import (
            get_vision_bilinear_indices_and_weights,
            get_vision_position_ids,
        )

        bilinear_idx, bilinear_weight = get_vision_bilinear_indices_and_weights(
            grid_thw,
            num_grid_per_side=visual.num_grid_per_side,
            spatial_merge_size=visual.config.spatial_merge_size,
        )
        additive: torch.Tensor = (
            visual.pos_embed(bilinear_idx) * bilinear_weight[:, :, None]
        ).sum(
            0
        )  # (P_full, vit_hidden)
        position_ids: torch.Tensor = get_vision_position_ids(
            grid_thw, visual.config.spatial_merge_size
        )  # (P_full, 2)
        rotary_raw: torch.Tensor = visual.rotary_pos_emb(position_ids)
        rotary_raw = rotary_raw.reshape(int(position_ids.shape[0]), -1)  # (P_full, D)
        rotary_concat: torch.Tensor = torch.cat(
            (rotary_raw, rotary_raw), dim=-1
        )  # (P_full, 2D)
        rotary: tuple[torch.Tensor, torch.Tensor] = (
            rotary_concat.cos(),
            rotary_concat.sin(),
        )
        grid_t: int = int(grid_thw[0, 0].item())
        patches_per_cube: int = int(grid_thw[0, 1].item()) * int(grid_thw[0, 2].item())
        cu_seqlens: torch.Tensor = (
            torch.arange(grid_t + 1, dtype=torch.int32, device=device)
            * patches_per_cube
        )  # (grid_t + 1,)
        return PositionState(additive, rotary, cu_seqlens)

    def _pack(self, inputs: VerifierInput, device: torch.device) -> PackedPrompt:
        """Pack a dense prompt for training rollouts.

        Args:
            inputs (VerifierInput): Context tensors.
            device (torch.device): Model device.

        Returns:
            PackedPrompt: Dense prompt shared by all masks.
        """
        visual: Any = self.qwen.model.visual
        merge_size: int = int(visual.config.spatial_merge_size)
        grid_t: int = int(inputs.grid_thw[0, 0].item())
        gh: int = int(inputs.grid_thw[0, 1].item()) // merge_size
        gw: int = int(inputs.grid_thw[0, 2].item()) // merge_size
        group_alive: torch.Tensor = torch.ones(
            (grid_t, gh, gw), dtype=torch.bool, device=device
        )  # (L, gh, gw)
        return self._pack_with_alive(inputs, group_alive, device)

    def _pack_with_alive(
        self,
        inputs: VerifierInput,
        group_alive: torch.Tensor,
        device: torch.device,
    ) -> PackedPrompt:
        """Pack a prompt using the supplied physical group mask.

        Args:
            inputs (VerifierInput): Context tensors.
            group_alive (torch.Tensor): Boolean ``(L, gh, gw)`` mask.
            device (torch.device): Model device.

        Returns:
            PackedPrompt: Packed prompt and first answer target.
        """
        ids, attention, positions, labels_optional = _pack_single_scale(
            self.qwen,
            inputs.input_ids,
            inputs.attention_mask,
            group_alive,
            self.video_token_id,
            device,
            labels=inputs.labels,
            video_grid_thw=inputs.grid_thw,
            mm_token_type_ids=inputs.mm_token_type_ids,
        )
        return self._packed_prompt(inputs, ids, attention, positions, labels_optional)

    def _packed_prompt(
        self,
        inputs: VerifierInput,
        ids: torch.Tensor,
        attention: torch.Tensor,
        positions: torch.Tensor,
        labels_optional: torch.Tensor | None,
    ) -> PackedPrompt:
        """Wrap repacked rows into a :class:`PackedPrompt` and find the gold token.

        Shared by the finest-only (:meth:`_pack_with_alive`) and coarse+fine
        (:meth:`_coarse_fine_stream`) packers so the answer-target extraction and
        the scoring-rule passthrough exist once. The gold token is read from the
        REPACKED labels because packing changes the sequence length, not the
        answer tail.

        Args:
            inputs (VerifierInput): The context these rows were packed from.
            ids (torch.Tensor): ``(1, S')`` repacked input IDs.
            attention (torch.Tensor): ``(1, S')`` repacked attention mask.
            positions (torch.Tensor): ``(3, 1, S')`` MRoPE positions.
            labels_optional (torch.Tensor | None): ``(1, S')`` repacked labels;
                ``None`` only if the caller packed without labels.

        Returns:
            PackedPrompt: Packed prompt and first answer target.

        Raises:
            ValueError: If labels are missing or contain no answer target.
        """
        if labels_optional is None:
            raise ValueError("verifier requires answer labels")
        labels: torch.Tensor = labels_optional  # (1, S')
        shifted: torch.Tensor = labels[:, 1:][0]  # (S'-1,)
        target_mask: torch.Tensor = shifted != -100  # (S'-1,)
        if not bool(target_mask.any().item()):
            raise ValueError("verifier context has no answer target")
        gold_token: int = int(shifted[target_mask][0].item())
        return PackedPrompt(
            ids,
            attention,
            positions,
            labels,
            gold_token,
            inputs.answer_scoring_mode,
            inputs.include_terminal_token_in_reward,
            inputs.task_family,
            teacher_topk_logits=inputs.teacher_topk_logits,
            teacher_topk_idx=inputs.teacher_topk_idx,
            gold_answer_token=inputs.gold_answer_token,
            kl_temp=inputs.kl_temp,
            kl_reward_temp=inputs.kl_reward_temp,
        )

    def _normalize_stats(self) -> tuple[list[float], list[float]]:
        """Read the video processor's per-channel normalize mean and deviation.

        Inert for the coarse tier itself: it is ``all_kept``, so
        ``encode_scales`` never reaches the M1.4.4 occlusion arms that read
        these. :class:`EncodeContext` requires them anyway, and reading the real
        values -- rather than passing placeholders -- means a future scored or
        occluded coarse tier cannot silently inherit wrong statistics. The
        fallback mirrors ``eval/models/qwen35_multires.py`` so both sides agree.

        Returns:
            tuple[list[float], list[float]]: ``(image_mean, image_std)``, three
            channels each; the OpenAI-CLIP defaults Qwen3.5-VL normalizes with
            when the processor does not expose them.
        """
        raw_mean: Any = getattr(self.video_processor, "image_mean", None)
        raw_std: Any = getattr(self.video_processor, "image_std", None)
        mean: list[float] = [
            float(x) for x in (_CLIP_IMAGE_MEAN if raw_mean is None else raw_mean)
        ]
        std: list[float] = [
            float(x) for x in (_CLIP_IMAGE_STD if raw_std is None else raw_std)
        ]
        return mean, std

    def _score_gate(
        self, prepared: PreparedContext, group_gate: torch.Tensor
    ) -> RolloutResult:
        """Score one dense pre-ViT Leaky3 gate.

        Args:
            prepared (PreparedContext): Cached same-context state.
            group_gate (torch.Tensor): Flat gate with shape ``(N,)``.

        Returns:
            RolloutResult: Gold probability and correctness.
        """
        embed_gate: torch.Tensor = gate_per_patch_from_group_gate(
            group_gate, prepared.merge_size
        )  # (P_full,)
        if embed_gate.shape[0] != prepared.patch_embeddings.shape[0]:
            raise ValueError("group gate does not match prepared patch geometry")
        hidden: torch.Tensor = prepared.patch_embeddings * embed_gate[:, None].to(
            prepared.patch_embeddings.dtype
        ) + prepared.positions.additive.to(
            prepared.patch_embeddings.dtype
        )  # (P_full, vit_hidden)
        encoded: torch.Tensor = _run_vit_blocks(
            prepared.visual,
            hidden,
            prepared.positions.cu_seqlens,
            prepared.positions.rotary,
            grad_checkpoint=False,
        )  # (P_full, vit_hidden)
        merged: torch.Tensor = merge_all_groups(
            encoded, prepared.grid_thw, prepared.visual
        )  # (N, llm_hidden)
        inputs_embeds: torch.Tensor = _splice_visual(
            self.qwen,
            prepared.packed.input_ids,
            merged,
            self.video_token_id,
        )  # (1, S', llm_hidden)
        return self._score_inputs_embeds(inputs_embeds, prepared.packed)

    def _score_inputs_embeds(
        self, inputs_embeds: torch.Tensor, packed: PackedPrompt
    ) -> RolloutResult:
        """Dispatch one packed context to its task-specific scoring rule.

        Args:
            inputs_embeds (torch.Tensor): Spliced inputs with shape ``(1, S', H)``.
            packed (PackedPrompt): Matching positions, labels, and scoring rule.

        Returns:
            RolloutResult: Detached task-specific answer metrics.

        Raises:
            ValueError: If ``packed.answer_scoring_mode`` is unsupported.
        """
        if packed.answer_scoring_mode == AnswerScoringMode.FIRST_TOKEN:
            vocab_logits: torch.Tensor = self._first_answer_logits(
                inputs_embeds, packed
            )  # (V,)
            return self._result(
                vocab_logits, packed.gold_token, task_family=packed.task_family
            )
        if packed.answer_scoring_mode == AnswerScoringMode.SEQUENCE_MEAN:
            return self._sequence_answer_result(inputs_embeds, packed)
        if packed.answer_scoring_mode == AnswerScoringMode.KL_TOPK:
            return self._kl_answer_result(inputs_embeds, packed)
        raise ValueError(
            f"unsupported answer scoring mode: {packed.answer_scoring_mode}"
        )

    def _sequence_answer_result(
        self, inputs_embeds: torch.Tensor, packed: PackedPrompt
    ) -> RolloutResult:
        """Score all reference answer tokens with teacher-forced likelihood.

        The final labeled token is the Qwen chat terminal. It remains in labels
        for language-model training but is omitted from reward scoring unless
        explicitly requested. Vocabulary projection is chunked by target rows,
        bounding the largest temporary logits tensor to ``chunk_rows x V``.

        Args:
            inputs_embeds (torch.Tensor): Spliced inputs with shape ``(1, S', H)``.
            packed (PackedPrompt): Matching positions, labels, and scoring rule.

        Returns:
            RolloutResult: Geometric-mean token probability and mean token NLL.

        Raises:
            ValueError: If terminal exclusion leaves no answer token to score.
        """
        output: Any = self.qwen.model(
            inputs_embeds=inputs_embeds,
            attention_mask=packed.attention_mask,
            position_ids=packed.position_ids,
            use_cache=False,
        )
        hidden: torch.Tensor = output.last_hidden_state  # (1, S', H)
        shifted_hidden: torch.Tensor = hidden[:, :-1, :][0]  # (S'-1, H)
        shifted_labels: torch.Tensor = packed.labels[:, 1:][0]  # (S'-1,)
        target_mask: torch.Tensor = shifted_labels != -100  # (S'-1,)
        target_hidden: torch.Tensor = shifted_hidden[target_mask]  # (A_term, H)
        target_labels: torch.Tensor = shifted_labels[target_mask]  # (A_term,)
        if not packed.include_terminal_token_in_reward:
            target_hidden = target_hidden[:-1]  # (A, H)
            target_labels = target_labels[:-1]  # (A,)
        target_rows: int = int(target_labels.shape[0])
        if target_rows == 0:
            raise ValueError(
                "sequence scoring has no answer token after excluding the terminal"
            )

        token_log_probability_chunks: list[torch.Tensor] = []
        for start in range(0, target_rows, self.answer_projection_chunk_rows):
            stop: int = min(start + self.answer_projection_chunk_rows, target_rows)
            chunk_hidden: torch.Tensor = target_hidden[start:stop]  # (C, H)
            chunk_labels: torch.Tensor = target_labels[start:stop]  # (C,)
            chunk_logits: torch.Tensor = self.qwen.lm_head(chunk_hidden).float()
            # (C, V)
            chunk_log_probabilities: torch.Tensor = torch.log_softmax(
                chunk_logits, dim=-1
            )  # (C, V)
            token_log_probability_chunks.append(
                chunk_log_probabilities.gather(
                    dim=-1, index=chunk_labels[:, None]
                ).squeeze(-1)
            )  # (C,)
        token_log_probabilities: torch.Tensor = torch.cat(
            token_log_probability_chunks, dim=0
        )  # (A,)
        mean_log_probability: torch.Tensor = token_log_probabilities.mean()  # ()
        token_nll: float = float((-mean_log_probability).item())
        answer_score: float = float(torch.exp(mean_log_probability).item())
        return RolloutResult(
            gold_probability=answer_score,
            correct=float("nan"),
            token_nll=token_nll,
            scoring_mode=AnswerScoringMode.SEQUENCE_MEAN,
            task_family=packed.task_family,
        )

    def _kl_answer_result(
        self, inputs_embeds: torch.Tensor, packed: PackedPrompt
    ) -> RolloutResult:
        """Score the pruned student by truncated top-k forward KL vs the teacher.

        The v2 distillation reward. The student is teacher-forced on the teacher's
        own greedy answer tokens (already packed into ``packed.labels``), so the
        labeled answer positions align 1:1, in generation order, with the cached
        teacher top-k rows. Forward ``KL(teacher || student)`` is taken over the
        teacher's top-k support at each position (terminal token excluded unless
        requested), averaged per token, and mapped to a bounded reward
        ``exp(-KL / kl_reward_temp)`` in ``(0, 1]`` that feeds ``reward_values``
        in place of the gold probability.

        Args:
            inputs_embeds (torch.Tensor): Spliced inputs with shape ``(1, S', H)``.
            packed (PackedPrompt): Matching positions, labels, teacher top-k
                arrays, and KL temperatures.

        Returns:
            RolloutResult: ``exp(-KL)`` answer score, first-position argmax-vs-gold
            correctness (or NaN), and the mean/first/continuation KL diagnostics.

        Raises:
            ValueError: If teacher arrays are missing or misaligned with the
                labeled answer positions, or terminal exclusion leaves nothing.
        """
        if packed.teacher_topk_logits is None or packed.teacher_topk_idx is None:
            raise ValueError("KL_TOPK scoring requires teacher top-k arrays")
        output: Any = self.qwen.model(
            inputs_embeds=inputs_embeds,
            attention_mask=packed.attention_mask,
            position_ids=packed.position_ids,
            use_cache=False,
        )
        hidden: torch.Tensor = output.last_hidden_state  # (1, S', H)
        shifted_hidden: torch.Tensor = hidden[:, :-1, :][0]  # (S'-1, H)
        shifted_labels: torch.Tensor = packed.labels[:, 1:][0]  # (S'-1,)
        target_mask: torch.Tensor = shifted_labels != -100  # (S'-1,)
        target_hidden: torch.Tensor = shifted_hidden[target_mask]  # (A_gen, H)
        gen_positions: int = int(target_hidden.shape[0])
        teacher_logits: torch.Tensor = packed.teacher_topk_logits  # (A_gen, k)
        teacher_idx: torch.Tensor = packed.teacher_topk_idx.to(torch.long)  # (A_gen, k)
        if int(teacher_logits.shape[0]) != gen_positions:
            raise ValueError(
                f"teacher rows {int(teacher_logits.shape[0])} != labeled answer "
                f"positions {gen_positions}; teacher-forcing is misaligned"
            )
        if not packed.include_terminal_token_in_reward:
            # Drop the position whose target is the terminal <|im_end|> from both
            # student and teacher so the KL scores only answer content.
            target_hidden = target_hidden[:-1]  # (A, H)
            teacher_logits = teacher_logits[:-1]  # (A, k)
            teacher_idx = teacher_idx[:-1]  # (A, k)
        scored_rows: int = int(target_hidden.shape[0])
        if scored_rows == 0:
            raise ValueError(
                "KL scoring has no answer token after excluding the terminal"
            )
        # A is bounded by max_answer_tokens, so the (A, V) student projection is
        # small; no chunking needed (unlike the full-sequence path).
        student_logits: torch.Tensor = self.qwen.lm_head(
            target_hidden
        ).float()  # (A, V)
        kl: torch.Tensor = kl_distill_loss_topk(
            student_logits, teacher_logits, teacher_idx, temp=packed.kl_temp
        )  # ()
        mean_kl: float = float(kl.item())
        first_kl: float = float(
            kl_distill_loss_topk(
                student_logits[:1],
                teacher_logits[:1],
                teacher_idx[:1],
                temp=packed.kl_temp,
            ).item()
        )
        continuation_kl: float = (
            float(
                kl_distill_loss_topk(
                    student_logits[1:],
                    teacher_logits[1:],
                    teacher_idx[1:],
                    temp=packed.kl_temp,
                ).item()
            )
            if scored_rows > 1
            else float("nan")
        )
        answer_score: float = float(torch.exp(-kl / packed.kl_reward_temp).item())
        correct: float = float("nan")
        if packed.gold_answer_token is not None:
            # The first labeled position is prompt-conditioned, so its argmax is
            # the student's greedy answer; compare to the DATASET gold (not the
            # teacher's token) as an accuracy diagnostic.
            first_argmax: int = int(student_logits[0].argmax().item())
            correct = float(first_argmax == int(packed.gold_answer_token))
        return RolloutResult(
            gold_probability=answer_score,
            correct=correct,
            token_nll=mean_kl,
            scoring_mode=AnswerScoringMode.KL_TOPK,
            task_family=packed.task_family,
            mean_kl=mean_kl,
            first_token_kl=first_kl,
            continuation_kl=continuation_kl,
        )

    def _first_answer_logits(
        self, inputs_embeds: torch.Tensor, packed: PackedPrompt
    ) -> torch.Tensor:
        """Run the frozen LLM and project only the first answer row.

        Args:
            inputs_embeds (torch.Tensor): Spliced inputs with shape ``(1, S', H)``.
            packed (PackedPrompt): Matching positions, mask, and labels.

        Returns:
            torch.Tensor: Full-vocabulary fp32 logits with shape ``(V,)``.
        """
        output: Any = self.qwen.model(
            inputs_embeds=inputs_embeds,
            attention_mask=packed.attention_mask,
            position_ids=packed.position_ids,
            use_cache=False,
        )
        hidden: torch.Tensor = output.last_hidden_state  # (1, S', H)
        shifted_hidden: torch.Tensor = hidden[:, :-1, :][0]  # (S'-1, H)
        shifted_labels: torch.Tensor = packed.labels[:, 1:][0]  # (S'-1,)
        target_mask: torch.Tensor = shifted_labels != -100  # (S'-1,)
        first_hidden: torch.Tensor = shifted_hidden[target_mask][0:1]  # (1, H)
        return self.qwen.lm_head(first_hidden)[0].float()  # (V,)

    def _check_visual_capacity(self, visual_tokens: int) -> None:
        """Reject action grids above the configured backend ceiling.

        Args:
            visual_tokens (int): Number of visual merge-group actions.

        Returns:
            None.

        Raises:
            RuntimeError: If the context exceeds ``max_visual_tokens``.
        """
        if (
            self.max_visual_tokens is not None
            and visual_tokens > self.max_visual_tokens
        ):
            raise RuntimeError(
                f"context has {visual_tokens} visual tokens, above configured "
                f"max_visual_tokens={self.max_visual_tokens}; use a sharded verifier "
                "backend or lower the frame/resolution geometry"
            )

    def _check_sequence_capacity(self, sequence_tokens: int) -> None:
        """Reject a packed prompt beyond Qwen's configured position limit.

        Args:
            sequence_tokens (int): Packed text-plus-visual sequence length.

        Returns:
            None.

        Raises:
            RuntimeError: If the prompt exceeds the model context window.
        """
        if (
            self.model_max_context_tokens is not None
            and sequence_tokens > self.model_max_context_tokens
        ):
            raise RuntimeError(
                f"packed context has {sequence_tokens} tokens, above Qwen's "
                f"max_position_embeddings={self.model_max_context_tokens}; "
                "pipeline parallelism alone cannot extend the context window, so "
                "reduce visual tokens or use a context-parallel extended-context "
                "verifier backend"
            )

    def _result(
        self,
        vocab_logits: torch.Tensor,
        gold_token: int,
        *,
        task_family: str = "mcqa",
    ) -> RolloutResult:
        """Convert full-vocabulary logits into detached diagnostics.

        Args:
            vocab_logits (torch.Tensor): Full-vocabulary logits with shape ``(V,)``.
            gold_token (int): Gold answer token ID.
            task_family (str): Stable task-family value for metric aggregation.

        Returns:
            RolloutResult: Probability and argmax correctness.
        """
        gold_probability: float = float(
            torch.softmax(vocab_logits.float(), dim=-1)[gold_token].item()
        )
        correct: float = float(int(vocab_logits.argmax().item()) == gold_token)
        return RolloutResult(
            gold_probability=gold_probability,
            correct=correct,
            scoring_mode=AnswerScoringMode.FIRST_TOKEN,
            task_family=task_family,
        )
