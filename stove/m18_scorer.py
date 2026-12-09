# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# pyright: reportOptionalMemberAccess=false, reportOptionalCall=false, reportOptionalIterable=false, reportOptionalSubscript=false, reportCallIssue=false, reportArgumentType=false, reportReturnType=false
# ^ Pre-existing pyright strictness on this VERBATIM relocation out of
#   exprs/M1.8_pruner_train/model.py: vision_layers / text_model are built lazily
#   (build_vision / build_text) and the encode paths are loosely typed, so pyright
#   flags false positives on working code (M18Scorer is the production pruner).
#   Proper typing is deferred to the moved-module re-styling follow-up.
"""M18Scorer: SigLIP-base visual (configurable N layers) + 2x2 pool +
text_proj + QFormerScorer. Supports 3-stage warm-start training.

The 2 SigLIP visual layers are **frozen by default** (stage 1) and can
be progressively unfrozen for fine-tuning. Cache modes correspond
1-to-1 with stages (see ``cache_features.py``):

  Stage 1 -- vision + text both FROZEN (cache mode ``group_feats``):
    Cache contains ``group_feats`` shape ``(64, 768)`` bf16 = the full
    frozen pipeline (patch_embed + pos_embed + N encoder layers +
    2x2 pool). Training reads from cache + scorer + text_proj only.
    ``model.forward(group_feats=..., text_hidden_pre_proj=...)``

  Stage 2 -- vision encoder UNFROZEN incl. patch_embed (cache mode
  ``pixel_values``):
    Cache contains raw pixel_values ``(3, 256, 256)`` bf16 (post
    SigLIP image-processor normalization). The frozen patch_embed,
    pos_embed AND encoder layers all become trainable; training runs
    the full visual stack every step.
    ``model.forward(pixel_values=..., text_hidden_pre_proj=...)``

  Stage 3 -- vision + text both UNFROZEN (cache modes
  ``pixel_values`` AND ``token_ids``):
    Vision: same as stage 2. Text: the per-prompt cached
    ``text_hidden`` is unusable (cached tensors are leaves with no
    grad path back to the encoder) -- we cache the pre-tokenized
    ``input_ids`` + ``attention_mask`` instead and run the (now
    trainable) SigLIP-so400m text encoder every step.
    ``model.forward(pixel_values=..., text_token_ids=..., text_attn=...)``

The module also runs the full vision side itself for cache building
and ad-hoc inference (see :meth:`encode_image`,
:meth:`encode_patch_embeds`, :meth:`encode_pixel_values_cache`).

Architecture (all on ``device`` in ``dtype``):

  Vision:
    SiglipVisionModel(siglip-base-patch16-256). Keep
    ``embeddings`` (patch_embed + pos_embed) + first
    ``num_visual_layers`` encoder layers. Frozen by default; flip via
    :meth:`unfreeze_vision_encoder` (encoder layers only) or
    :meth:`unfreeze_vision_full` (encoder + embeddings).

  Spatial pool:
    (256 patches @ 16x16 grid, 768 dim) -> mean over each 2x2 spatial
    block -> (64 groups @ 8x8 grid, 768 dim), raster order.

  Text encoder (SigLIP-so400m, 1152-dim):
    Frozen by default; flip via :meth:`unfreeze_text`. Runs over
    cached token_ids in stage 3.

  Text projector (TRAINABLE every stage):
    Linear(1152 -> 768), bias zeros, weight
    ``normal_(std=1/sqrt(1152))`` -- matches the M1.5
    ``QFormerPruner._build`` init.

  Scorer (TRAINABLE every stage):
    QFormerScorer(hidden=768). Hyperparams pinned at module level
    so checkpoints stay comparable across stages.
    Calls ``forward_logits`` so the training loss uses
    BCEWithLogitsLoss (numerically stable in bf16).
"""

from __future__ import annotations

import inspect
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import torch
import torch.nn as nn
import torch.utils.checkpoint  # gradient checkpointing for M2.1 tower training

from stove.base_siglip import SiglipBaseScorer, SiglipBaseScorerConfig
from stove.qformer import QFormerScorer
from stove.qformer_v10 import QFormerScorerV10
from stove.qformer_v11 import QFormerScorerV11
from stove.qformer_v12 import QFormerScorerV12
from stove.qformer_v13 import QFormerScorerV13
from stove.qformer_v14 import QFormerScorerV14
from stove.qformer_v15 import QFormerScorerV15
from stove.qformer_v16 import QFormerScorerV16
from stove.qformer_v17 import QFormerScorerV17
from stove.qformer_v18 import QFormerScorerV18
from stove.qformer_v19 import QFormerScorerV19
from stove.qformer_v2 import QFormerScorerV2
from stove.qformer_v3 import QFormerScorerV3
from stove.qformer_v4 import QFormerScorerV4
from stove.qformer_v5 import QFormerScorerV5
from stove.qformer_v6 import QFormerScorerV6
from stove.qformer_v7 import QFormerScorerV7
from stove.qformer_v8 import QFormerScorerV8
from stove.qformer_v9 import QFormerScorerV9

# Locked HF model ids for the new design.
SIGLIP_VISION_ID = "google/siglip-base-patch16-256"  # 768-dim visual
SIGLIP_TEXT_ID = "google/siglip-so400m-patch14-384"  # 1152-dim text
# v3 vision: patch32 -> 64 patches natively, no 2x2 pool needed.
SIGLIP2_VISION_ID = "google/siglip2-base-patch32-256"  # 768-dim visual

# Fixed geometry: 256x256 image, 16x16 patches, 2x2 spatial pool.
# (v1/v2 path; v3 uses patch_size=32 below and skips the pool.)
IMAGE_SIZE_PX = 256
PATCH_SIZE_PX = 16
GRID_SIDE = IMAGE_SIZE_PX // PATCH_SIZE_PX  # 16
GROUP_SIDE = GRID_SIDE // 2  # 8
N_GROUPS = GROUP_SIDE * GROUP_SIDE  # 64

# v3 SigLIP2 patch geometry: 256/32 = 8 -> 8x8 = 64 patch tokens natively
# (no 2x2 pool needed; the patch grid IS the group grid).
SIGLIP2_PATCH_SIZE_PX = 32
SIGLIP2_GRID_SIDE = IMAGE_SIZE_PX // SIGLIP2_PATCH_SIZE_PX  # 8

# Locked dims.
VISION_HIDDEN = 768  # SigLIP-base
TEXT_HIDDEN = 1152  # SigLIP-so400m
SIGLIP_TEXT_MAX_LEN = 64

# Runtime-only SigLIP text policies. The two chunked modes reuse the deployed
# v8 weights unchanged and therefore are intentionally absent from checkpoint
# architecture compatibility checks.
SiglipTextWindowPolicy = Literal[
    "truncate",
    "chunk64",
    "chunk64_stride32",
]
SIGLIP_TEXT_WINDOW_POLICIES: tuple[SiglipTextWindowPolicy, ...] = (
    "truncate",
    "chunk64",
    "chunk64_stride32",
)
# SigLIP appends one EOS token inside its fixed 64-position text window.
SIGLIP_TEXT_CHUNK_CONTENT = SIGLIP_TEXT_MAX_LEN - 1
# HARD LIMIT (16 chunks = 1008 content tokens): the largest cap
# ``M18ScorerConfig.text_chunk_max_content_tokens`` may be raised to. Chunked
# inference refuses to truncate, so a prompt above the configured cap raises.
# The old 4-chunk bound (252) cost LongVideoBench 71/1337 questions, which came
# back blank. Measured 2026-08-09: its over-cap prompts run 255-604 content
# tokens (5-10 chunks); 16 chunks covers them with headroom while still bounding
# the text tower's batch blowup (each chunk is another 64-position forward).
# The limit was raised from 10 chunks (630) on 2026-08-11 so no
# real prompt is over-cap: the target was ~1024, and the cap MUST be a whole
# number of 63-token windows (SIGLIP_TEXT_MAX_LEN - 1), so 16*63=1008 is the
# nearest expressible value at or below it (17 windows would be 1071).
SIGLIP_TEXT_CHUNK_MAX_CONTENT = 16 * SIGLIP_TEXT_CHUNK_CONTENT
# DEFAULT (4 chunks = 252 content tokens): held at the pre-v6 value so every
# existing checkpoint and run stays byte-identical unless a caller opts in.
SIGLIP_TEXT_CHUNK_DEFAULT_CONTENT = 4 * SIGLIP_TEXT_CHUNK_CONTENT

# Q-Former versions that support the chunk64 / chunk64_stride32 text-window
# policies: the deployed v8 head plus its cube descendants v11/v12. They share
# v8's exact text path (so400m tower + text_proj + InstructionSelfAttn); the
# chunk policy is a text-tower concern orthogonal to the score head (v11/v12/v13
# only change how the 2-frame cube is fused, not the text tower), so it applies
# unchanged. Other heads (v1..v7, v9's SigLIP2 text tower, v10) are excluded.
SIGLIP_TEXT_CHUNK_QFORMER_VERSIONS: tuple[str, ...] = (
    "v8",
    "v11",
    "v12",
    "v13",
    "v14",
    "v15",
    "v16",
    "v17",
    "v18",
    "v19",
)

# Locked scorer hyperparams.
NUM_QFORMER_LAYERS = 8
NUM_QFORMER_HEADS = 12  # SigLIP-base num_attention_heads
NUM_LEARNED_QUERIES = 64
ENABLE_PATCH_SELF_ATTN = False
# v14/v15/v16 cross-cube temporal sliding window (in cubes); ignored by v1..v13.
TEMPORAL_W_PAST = 4  # 4 cubes = 8 frames. Was 8 (AutoGaze's window) until
# 2026-08-09: every M2.4 v4 policy TRAINED at 4 (train/gen_slurm_v4.py), so the
# default disagreed with every trained checkpoint in the repo. Only v14/v15/v16
# /v17 read it -- v8 and the fixed-k baselines ignore it entirely -- so this
# moves the default onto the value actually in use rather than changing any
# run that passes it explicitly.
TEMPORAL_W_FUTURE = 0  # 0 = causal
# v15 (C2) number of inner residual iterations K; ignored by other versions.
C2_NUM_ITERS = 8


# Versions whose scorer does CROSS-CUBE temporal attention. Such a scorer takes the
# window (``w_past``/``w_future``) at build time and REQUIRES the cube-axis
# factorization (``n_cubes``/``tiles_per_frame``) at forward time. Declared once
# because keeping two copies in sync failed repeatedly: a version missing from the
# forward-side copy raises TypeError, and one missing from a cube_grid caller silently
# short-circuits to n_cubes=1 (i.e. trains/evals as spatial-only). Guarded by
# ``tests/stove/qformer/test_cross_cube_registry.py``.
def _accepts_tile_chunk(scorer: nn.Module) -> bool:
    """Whether a scorer's batched forward takes the ``tile_chunk`` memory knob.

    Only the cross-cube scorers that implement internal tile chunking (v15 today)
    accept it. Probing beats a hardcoded version list: a scorer that gains the
    knob is picked up automatically, and one that never had it keeps working
    instead of raising ``TypeError`` on an unexpected kwarg.

    Args:
        scorer (nn.Module): The Q-Former scorer being dispatched to.

    Returns:
        bool: True when ``forward_logits_batched`` declares ``tile_chunk``.
    """
    fn = getattr(scorer, "forward_logits_batched", None)
    if fn is None:
        return False
    try:
        return "tile_chunk" in inspect.signature(fn).parameters
    except (TypeError, ValueError):  # builtins / C-implemented callables
        return False


CROSS_CUBE_VERSIONS: tuple[str, ...] = ("v14", "v15", "v16", "v17", "v18", "v19")

# v19 training-free novelty penalty: strength (0.0 == v13 == v8) and the ridge on
# the normalized Gram diagonal. Inference policy -- swept by re-running eval, so
# deliberately NOT part of the checkpoint architecture contract.
NOVELTY_BETA = 1.0
NOVELTY_RIDGE = 1e-2

# Which QFormer package to use:
#   "v1" -- stove.qformer.QFormerScorer (no FFN on q_learn/text; the
#           original sweep architecture).
#   "v2" -- stove.qformer_v2.QFormerScorerV2 (adds a residual FFN after
#           every attention; see stove/qformer_v2/ for details). Used by
#           the -v2 experiment family.
#   "v3" -- stove.qformer_v3.QFormerScorerV3 (alias for v2 head) paired
#           with SigLIP2-base-patch32-256 vision (64 patches natively,
#           NO 2x2 pool). Used by the siglip2-*-v3 experiment family.
QFORMER_VERSION = "v1"

# Scorer architecture family. Selects which scoring head sits on top
# of the SigLIP-base group features:
#   "qformer" -- the QFormerScorer{,V2} family (per qformer_version).
#               Stage-1 text cache: text_hidden (last_hidden_state from
#               siglip-so400m text, 1152d, per-token).
#   "base"    -- the SiglipBaseScorer (pure cosine on SigLIP-base text
#               pooler output, see stove/base_siglip/). Stage-1 text
#               cache: text_pooled (one 768d vector per prompt from
#               siglip-base text encoder's pooler).
SCORER_ARCH = "qformer"

# Default number of SigLIP visual layers to keep. Override per
# experiment via M18ScorerConfig(num_visual_layers=N). The current
# 2-experiment sweep uses 4 and 8.
NUM_VISUAL_LAYERS = 4


@dataclass
class M18ScorerConfig:
    """Architecture and runtime configuration for :class:`M18Scorer`.

    The deployed fixed-width SigLIP path remains the default. Chunking is a
    runtime-only inference policy so existing v8 checkpoints load unchanged.

    Attributes:
        siglip_vision_id (str): Hugging Face vision checkpoint identifier.
        siglip_text_id (str): Legacy SigLIP text checkpoint identifier.
        text_window_policy (SiglipTextWindowPolicy): Runtime SigLIP truncation or
            chunking policy. This does not alter checkpoint architecture.
        text_chunk_max_content_tokens (int): Limit on untruncated SigLIP
            content tokens before chunking. Defaults to 252 (4 chunks, the
            pre-v6 value) and may be raised up to the 1008-token (16-chunk)
            hard limit ``SIGLIP_TEXT_CHUNK_MAX_CONTENT``.
        vision_hidden (int): Vision and Q-Former hidden width.
        text_hidden (int): Text tower hidden width before the bridge.
        num_visual_layers (int): Number of vision encoder blocks to retain.
        num_qformer_layers (int): Number of Q-Former blocks.
        num_qformer_heads (int): Attention head count in each Q-Former block.
        num_learned_queries (int): Learned instruction-query count.
        enable_patch_self_attn (bool): Whether spatial self-attention is enabled.
        qformer_version (str): Q-Former implementation version.
        temporal_w_past (int): v14/v15/v16 cross-cube window cubes backward (unused
            by other versions).
        temporal_w_future (int): v14/v15/v16 cross-cube window cubes forward (unused
            by other versions).
        c2_num_iters (int): v15 (C2) / v18 (C3) inner iterations K; also v19's
            Gram-projection depth (unused by other versions).
        novelty_beta (float): v19 training-free penalty strength; 0.0 == v13 == v8.
        novelty_ridge (float): v19 ridge on the normalized Gram diagonal.
        scorer_arch (str): Scoring head family.
        include_post_layernorm (bool): Whether to apply the full-tower final norm.
        attn_implementation (str | None): Optional Transformers attention backend.
    """

    siglip_vision_id: str = SIGLIP_VISION_ID
    siglip_text_id: str = SIGLIP_TEXT_ID
    text_window_policy: SiglipTextWindowPolicy = "truncate"
    # Default stays at the 4-chunk value even though the hard limit is now 10
    # chunks, so raising the cap changes no existing run's behavior.
    text_chunk_max_content_tokens: int = SIGLIP_TEXT_CHUNK_DEFAULT_CONTENT
    vision_hidden: int = VISION_HIDDEN
    text_hidden: int = TEXT_HIDDEN
    num_visual_layers: int = NUM_VISUAL_LAYERS
    num_qformer_layers: int = NUM_QFORMER_LAYERS
    num_qformer_heads: int = NUM_QFORMER_HEADS
    num_learned_queries: int = NUM_LEARNED_QUERIES
    enable_patch_self_attn: bool = ENABLE_PATCH_SELF_ATTN
    temporal_w_past: int = TEMPORAL_W_PAST
    temporal_w_future: int = TEMPORAL_W_FUTURE
    c2_num_iters: int = C2_NUM_ITERS
    novelty_beta: float = NOVELTY_BETA
    novelty_ridge: float = NOVELTY_RIDGE
    qformer_version: str = QFORMER_VERSION
    # Scorer architecture: "qformer" (default; uses qformer_version) or
    # "base" (uses stove.base_siglip.SiglipBaseScorer for the cosine
    # baseline). When "base", num_qformer_*/num_learned_queries/
    # enable_patch_self_attn are ignored and siglip_text_id should be
    # the SigLIP-BASE text encoder (768d), not so400m (1152d).
    scorer_arch: str = SCORER_ARCH
    # Run the published vision encoder's ``post_layernorm`` after the
    # last truncated layer. Used by v7/v8 cells that run the FULL
    # SigLIP encoder (``num_visual_layers == full_layer_count``) so
    # the cached features match the "whole vision encoder" semantics.
    # Default False (existing v1-v6 cells skip it; their truncated
    # encoders would apply an LN trained for a different layer).
    include_post_layernorm: bool = False
    # Override HF's default attn impl on the SigLIP vision + text
    # encoders. ``None`` = HF default (currently "sdpa"), which is what
    # training uses. Set to ``"flash_attention_2"`` for inference/bench
    # to force the flash kernel; the loader falls back to the HF default
    # if the ``flash_attn`` package can't be imported (e.g. cu13 envs).
    attn_implementation: Optional[str] = None


@dataclass(frozen=True)
class SiglipChunkBatch:
    """Flattened fixed-width SigLIP windows for a prompt batch.

    Attributes:
        input_ids (torch.Tensor): Real windows shaped ``(C_total, 64)``.
        prompt_chunk_counts (tuple[int, ...]): Real-window count for each prompt.
    """

    input_ids: torch.Tensor
    prompt_chunk_counts: tuple[int, ...]


def _siglip_chunk_starts(content_length: int, stride: int) -> tuple[int, ...]:
    """Return starts for windows that stop once the prompt tail is covered.

    Args:
        content_length (int): Number of untruncated content tokens.
        stride (int): Content-token distance between adjacent window starts.

    Returns:
        tuple[int, ...]: Starts in source-token order, always containing zero.

    Raises:
        ValueError: If ``content_length`` is negative or ``stride`` is invalid.
    """
    if content_length < 0:
        raise ValueError(f"content_length must be non-negative; got {content_length}")
    if stride <= 0 or stride > SIGLIP_TEXT_CHUNK_CONTENT:
        raise ValueError(
            "stride must be in [1, " f"{SIGLIP_TEXT_CHUNK_CONTENT}]; got {stride}"
        )
    starts: list[int] = [0]
    while starts[-1] + SIGLIP_TEXT_CHUNK_CONTENT < content_length:
        starts.append(starts[-1] + stride)
    return tuple(starts)


class M18Scorer(nn.Module):
    """SigLIP-based pruner with 3 training stages.

    Stage 1 (frozen vision + text, cache=group_feats):
        out = model(group_feats=..., text_hidden_pre_proj=...)

    Stage 2 (vision unfrozen incl. patch_embed, cache=pixel_values):
        out = model(pixel_values=..., text_hidden_pre_proj=...)

    Stage 3 (vision + text both unfrozen, cache=pixel_values + token_ids):
        out = model(pixel_values=..., text_token_ids=..., text_attn=...)

    Cache-builder entry points (called by ``cache_features.py``):
        encode_image(pixel_values)         -> (B, 64, 768)   group_feats
        encode_patch_embeds(pixel_values)  -> (B, 256, 768)  patch_embeds
        encode_text(prompts)               -> ((B, 64, 1152), (B, 64))
                                              text_hidden + attention_mask
    """

    def __init__(
        self,
        config: Optional[M18ScorerConfig] = None,
        *,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        cfg = config or M18ScorerConfig()
        self.config = cfg
        # Default device as a None sentinel (not ``torch.device("cpu")`` in the
        # signature) so the default isn't a call evaluated once at def time
        # (ruff B008).
        self._device = device if device is not None else torch.device("cpu")
        self._dtype = dtype
        # Runtime text policies have a narrow deployed-v8 contract. Validate
        # before allocating the projector/Q-Former so bad CLI values fail fast.
        self._validate_text_config(cfg)

        # ---- Vision side (loaded lazily via :meth:`build_vision`) ----
        # vision_embeddings is a plain attribute until it might be
        # unfrozen (stage 2+); see build_vision for details.
        self._vision_built = False
        self.vision_embeddings = None  # patch_embed + pos_embed
        self.vision_layers: Optional[nn.ModuleList] = None
        # Optional post-encoder LayerNorm (v7/v8 at full N). None until
        # build_vision() runs and sees include_post_layernorm=True.
        self.vision_post_layernorm: Optional[nn.Module] = None

        # ---- Text encoder (loaded lazily via :meth:`build_text`) ----
        # Same pattern: kept as a plain attr until potentially unfrozen
        # in stage 3, at which point it's reassigned as a submodule.
        self._text_built = False
        self._text_is_submodule = False
        self.text_model = None  # SiglipTextModel
        self.text_processor = None

        # ---- Trainable: text_proj ----
        self.text_proj = self._build_text_proj(cfg, device, dtype)

        # ---- Trainable: scorer ----
        self.scorer = self._build_scorer(cfg, device, dtype)

        # ---- Arch validation: SigLIP2 vision <-> qformer_version pairing ----
        self._validate_siglip2_config(cfg)

    def _validate_text_config(self, cfg: M18ScorerConfig) -> None:
        """Validate the SigLIP runtime text-window policy.

        Args:
            cfg (M18ScorerConfig): Candidate model configuration.

        Returns:
            None.

        Raises:
            ValueError: If the policy, cap, tower, or scorer is unsupported.
        """
        if cfg.text_window_policy not in SIGLIP_TEXT_WINDOW_POLICIES:
            raise ValueError(
                "text_window_policy must be one of "
                f"{SIGLIP_TEXT_WINDOW_POLICIES}; got {cfg.text_window_policy!r}"
            )
        if cfg.text_chunk_max_content_tokens <= 0:
            raise ValueError(
                "text_chunk_max_content_tokens must be positive; got "
                f"{cfg.text_chunk_max_content_tokens}"
            )
        # A cap above the hard limit would mean more than 16 chunk windows per
        # prompt, i.e. an unbounded number of extra 64-position text-tower
        # forward passes; reject rather than silently pay for it.
        if cfg.text_chunk_max_content_tokens > SIGLIP_TEXT_CHUNK_MAX_CONTENT:
            raise ValueError(
                "text_chunk_max_content_tokens cannot exceed the hard limit "
                f"of {SIGLIP_TEXT_CHUNK_MAX_CONTENT}; got "
                f"{cfg.text_chunk_max_content_tokens}"
            )
        if cfg.text_window_policy != "truncate":
            if (
                cfg.scorer_arch != "qformer"
                or cfg.qformer_version not in SIGLIP_TEXT_CHUNK_QFORMER_VERSIONS
            ):
                raise ValueError(
                    "SigLIP chunk policies are implemented only for the deployed "
                    "v8 Q-Former path and its cube descendants "
                    f"({', '.join(SIGLIP_TEXT_CHUNK_QFORMER_VERSIONS)}); got "
                    f"scorer_arch={cfg.scorer_arch!r}, "
                    f"qformer_version={cfg.qformer_version!r}."
                )
            if cfg.siglip_text_id != SIGLIP_TEXT_ID:
                raise ValueError(
                    "SigLIP chunk policies require the deployed so400m text tower; "
                    f"got {cfg.siglip_text_id!r}."
                )

    def _build_text_proj(
        self,
        cfg: M18ScorerConfig,
        device: Optional[torch.device],
        dtype: torch.dtype,
    ) -> nn.Module:
        """Build the M18Scorer-owned text projector for the given arch.

        Match M1.5's text_proj init so random-init baseline reproduces
        the M1.5 v1 behavior bit-for-bit.

        NOTE: only used for qformer scorer_arch. The base-cosine
        scorer (SiglipBaseScorer) owns its own text_proj
        (Linear 768->768, identity-init) and doesn't need this
        1152->768 bridge -- when scorer_arch="base" we skip the
        M18Scorer-owned text_proj entirely (set to nn.Identity).
        """
        if cfg.scorer_arch == "qformer":
            text_proj = nn.Linear(cfg.text_hidden, cfg.vision_hidden)
            nn.init.normal_(
                text_proj.weight,
                std=1.0 / math.sqrt(cfg.text_hidden),
            )
            nn.init.zeros_(text_proj.bias)
            return text_proj.to(device).to(dtype)
        elif cfg.scorer_arch == "base":
            # No-op: SiglipBaseScorer handles its own text projection
            # on the already-768d SigLIP-base text pooled output.
            return nn.Identity()
        else:
            raise ValueError(
                f"scorer_arch must be 'qformer' or 'base'; got {cfg.scorer_arch!r}"
            )

    def _build_scorer(
        self,
        cfg: M18ScorerConfig,
        device: Optional[torch.device],
        dtype: torch.dtype,
    ) -> nn.Module:
        """Build the trainable scoring head (moved + cast to device/dtype).

        Scorer flavors:
          - qformer-v1: stove.qformer.QFormerScorer
          - qformer-v2: stove.qformer_v2.QFormerScorerV2 (FFN after every attn)
          - qformer-v3: stove.qformer_v3.QFormerScorerV3 (v2 head; SigLIP2 vision upstream)
          - qformer-v4: stove.qformer_v4.QFormerScorerV4 (= v3 head; expects
                        num_learned_queries=32 via cfg, paired with SigLIP2 vision)
          - qformer-v5: stove.qformer_v5.QFormerScorerV5 (= v1 head; SigLIP2 vision,
                        no v2-added FFNs)
          - qformer-v6: stove.qformer_v6.QFormerScorerV6 (v2-style FFNs + shifted
                        windowed PSA; only meaningful with PSA on; SigLIP2 vision)
          - qformer-v7: stove.qformer_v7.QFormerScorerV7 (= v4 head minus
                        PostCrossFFN; supports include_post_layernorm at N=full)
          - qformer-v8: stove.qformer_v8.QFormerScorerV8 (= v7 head with K=16)
          - qformer-v9: stove.qformer_v9.QFormerScorerV9 (= v8 head, but the
                        SigLIP2 text tower matched to the SigLIP2 vision;
                        text_hidden=768 so text_proj is Linear(768->768))
          - base:       stove.base_siglip.SiglipBaseScorer (cosine baseline)
        """
        if cfg.scorer_arch == "qformer":
            scorer_cls = self._select_qformer_scorer_cls(cfg.qformer_version)
            q_kwargs: dict[str, Any] = dict(
                hidden_size=cfg.vision_hidden,
                num_layers=cfg.num_qformer_layers,
                num_heads=cfg.num_qformer_heads,
                num_learned_queries=cfg.num_learned_queries,
                enable_patch_self_attn=cfg.enable_patch_self_attn,
            )
            if cfg.qformer_version in CROSS_CUBE_VERSIONS:
                # v14 (per-layer redundancy), v15 (post-backbone C2 redundancy), and
                # v16 (pre-backbone temporal-context) all carry the cross-cube window.
                q_kwargs["w_past"] = cfg.temporal_w_past
                q_kwargs["w_future"] = cfg.temporal_w_future
            if cfg.qformer_version in ("v15", "v18", "v19"):
                # v15 (C2) / v18 (C3) / v19 (Gram) take the inner-iteration count.
                q_kwargs["num_iters"] = cfg.c2_num_iters
            if cfg.qformer_version == "v19":
                # v19 is training-free: these are inference policy, not architecture.
                q_kwargs["beta"] = cfg.novelty_beta
                q_kwargs["ridge"] = cfg.novelty_ridge
            return scorer_cls(**q_kwargs).to(device).to(dtype)
        else:  # base
            return (
                SiglipBaseScorer(
                    SiglipBaseScorerConfig(hidden_size=cfg.vision_hidden),
                )
                .to(device)
                .to(dtype)
            )

    @staticmethod
    def _select_qformer_scorer_cls(qformer_version: str) -> type[nn.Module]:
        """Map ``qformer_version`` to its QFormerScorer class."""
        if qformer_version == "v1":
            scorer_cls: type[nn.Module] = QFormerScorer
        elif qformer_version == "v2":
            scorer_cls = QFormerScorerV2
        elif qformer_version == "v3":
            scorer_cls = QFormerScorerV3
        elif qformer_version == "v4":
            scorer_cls = QFormerScorerV4
        elif qformer_version == "v5":
            scorer_cls = QFormerScorerV5
        elif qformer_version == "v6":
            scorer_cls = QFormerScorerV6
        elif qformer_version == "v7":
            scorer_cls = QFormerScorerV7
        elif qformer_version == "v8":
            scorer_cls = QFormerScorerV8
        elif qformer_version == "v9":
            scorer_cls = QFormerScorerV9
        elif qformer_version == "v10":
            scorer_cls = QFormerScorerV10
        elif qformer_version == "v11":
            scorer_cls = QFormerScorerV11
        elif qformer_version == "v12":
            # v12 == v11 architecture (fresh-trained recipe); alias the class.
            scorer_cls = QFormerScorerV12
        elif qformer_version == "v13":
            # v13 == early linear temporal merge + verbatim v8 core (distinct arch).
            scorer_cls = QFormerScorerV13
        elif qformer_version == "v14":
            # v14 == v13 base + cross-cube temporal-redundancy backbone (M2.2).
            scorer_cls = QFormerScorerV14
        elif qformer_version == "v15":
            # v15 == v13 base + post-backbone C2 lean temporal-redundancy head (M2.2).
            scorer_cls = QFormerScorerV15
        elif qformer_version == "v16":
            # v16 == v13 base + pre-backbone temporal-context (relevance) layer (M2.2).
            scorer_cls = QFormerScorerV16
        elif qformer_version == "v19":
            # v19 == v13 + a training-free Gram novelty penalty (no new params).
            scorer_cls = QFormerScorerV19
        elif qformer_version == "v18":
            # v18 == v15's arch with the C3 redundancy rule (direction + projection).
            scorer_cls = QFormerScorerV18
        elif qformer_version == "v17":
            # v17 == v13 base + per-layer temporal-context (relevance) sublayer before
            # each layer's patch->query cross-attn (interleaved v16; M2.2).
            scorer_cls = QFormerScorerV17
        else:
            raise ValueError(
                f"qformer_version must be one of "
                f"'v1','v2','v3','v4','v5','v6','v7','v8','v9','v10','v11','v12',"
                f"'v13','v14','v15','v16','v17','v18','v19'; got {qformer_version!r}"
            )
        return scorer_cls

    def _validate_siglip2_config(self, cfg: M18ScorerConfig) -> None:
        """Refuse a SigLIP2 vision id paired with a non-v3+ head (and a
        v3+ head paired with a non-SigLIP2 vision id).

        v3+ (v3, v4, v5, v6, v7, v8) all imply SigLIP2-base-patch32-256
        vision (64 tokens, no 2x2 pool). v1 and v2 use SigLIP1
        (16x16 -> pool -> 64). Wiring an id mismatch here is the kind
        of silent misconfiguration that would happily train but produce
        garbage, so refuse loudly.

        The base cosine scorer (``scorer_arch="base"``) is exempt: it is
        vision-tower-agnostic, consuming whatever SigLIP tower is
        configured, and whether to apply the 2x2 pool is driven entirely
        by the vision id via :attr:`_skip_2x2_pool` (SigLIP1 -> pool
        256->64; SigLIP2 -> native 64 tokens). The
        ``qformer_version <-> vision`` pairing constraint below is a
        Q-Former concern (v3+ heads assume a native 64-token grid), so it
        does not apply to base. This is what lets the SigLIP2 cosine
        baseline (``siglip2-*-base``) legitimately pair a SigLIP2 vision
        id with the default ``qformer_version="v1"`` placeholder.
        """
        if cfg.scorer_arch == "base":
            return
        _siglip2_versions = {
            "v3",
            "v4",
            "v5",
            "v6",
            "v7",
            "v8",
            "v9",
            "v10",
            "v11",
            "v12",
            "v13",
            "v14",
            "v15",
            "v16",
            "v17",
            "v18",
            "v19",
        }
        if (
            cfg.qformer_version in _siglip2_versions
            and not cfg.siglip_vision_id.startswith(
                "google/siglip2-",
            )
        ):
            raise ValueError(
                f"qformer_version={cfg.qformer_version!r} requires a SigLIP2 "
                f"vision id (google/siglip2-*); got {cfg.siglip_vision_id!r}. "
                f"v3+ skips the 2x2 pool and relies on the vision tower "
                f"emitting 64 patch tokens natively."
            )
        if (
            cfg.qformer_version not in _siglip2_versions
            and cfg.siglip_vision_id.startswith(
                "google/siglip2-",
            )
        ):
            raise ValueError(
                f"SigLIP2 vision id ({cfg.siglip_vision_id!r}) is only "
                f"wired for v3+; v1/v2 expect a 16x16 patch grid + 2x2 "
                f"pool. Got qformer_version={cfg.qformer_version!r}."
            )

    # ------------------------------------------------------------------
    # SigLIP1 vs SigLIP2-fixed-res dispatch helpers
    # ------------------------------------------------------------------
    #
    # Both `google/siglip-*` and `google/siglip2-*` fixed-res checkpoints
    # load through SiglipVisionModel + accept (B, 3, H, W) pixel_values.
    # The ONLY thing that changes is the patch grid:
    #   SigLIP1 base-patch16-256 -> 16x16 = 256 tokens -> 2x2 pool -> 64.
    #   SigLIP2 base-patch32-256 -> 8x8  = 64 tokens  -> NO pool.
    # So the only branch is `_skip_2x2_pool`. There's no separate calling
    # convention; we keep `_is_siglip2` purely for arch-validation logic
    # (a SigLIP2 id must pair with qformer_version in {v3,v4,v5,v6} and
    # vice versa).

    @property
    def _is_siglip2(self) -> bool:
        """True when the vision tower is a SigLIP2 fixed-res checkpoint."""
        return self.config.siglip_vision_id.startswith("google/siglip2-")

    @property
    def _skip_2x2_pool(self) -> bool:
        """True when the vision tower already emits group-grid tokens.

        For SigLIP2-base-patch32-256: 256/32 = 8 -> 8x8 = 64 patches
        natively, which IS the target group grid. Pooling here would
        collapse to 4 tokens, not 64.
        """
        return self._is_siglip2

    # ------------------------------------------------------------------
    # Lazy frozen-module builders
    # ------------------------------------------------------------------

    def _load_siglip(self, cls: "Any", model_id: str) -> "Any":
        """``cls.from_pretrained(model_id, ...)`` honoring
        ``config.attn_implementation`` with a graceful fallback.

        When ``config.attn_implementation`` is ``None`` (the default),
        the loader is called with no attn override and HF picks its
        default kernel ("sdpa" at present). When set (typically
        ``"flash_attention_2"`` at inference time), the loader passes
        it through; if the loader raises (e.g. the ``flash_attn`` wheel
        isn't importable in a cu13 env), we retry without the override
        so the caller can still build the model. Mirrors the pattern
        used by ``_autogaze_multiscale_daemon`` around its FA2 override.
        """
        if self.config.attn_implementation is None:
            return cls.from_pretrained(model_id)
        try:
            return cls.from_pretrained(
                model_id,
                attn_implementation=self.config.attn_implementation,
            )
        except Exception:
            # Fall back to HF default; the caller (usually inference)
            # sees a working model on the SDPA path instead of a hard
            # failure when flash-attn isn't available.
            return cls.from_pretrained(model_id)

    def build_vision(self) -> None:
        """Load + truncate SigLIP visual encoder (idempotent).

        Both ``google/siglip-*`` (SigLIP1) and ``google/siglip2-*`` (the
        fixed-res SigLIP2 checkpoints, e.g. patch32-256) load through
        the same ``SiglipVisionModel`` class -- the SigLIP2 fixed-res
        weights are architecturally identical to SigLIP1 (conv
        patch_embed + standard ViT layers). The HF ``Siglip2VisionModel``
        class is hardcoded for NaFlex (variable resolution; linear
        patch_embed; pre-patchified pixel_values), which is a different
        beast and not what we want here.

        The only thing that changes between SigLIP1 base-patch16-256 and
        SigLIP2 base-patch32-256 is the patch grid:
          - SigLIP1: 16 px patches -> 16x16 = 256 patch tokens.
          - SigLIP2: 32 px patches -> 8x8  = 64 patch tokens (so the
            2x2 spatial pool is skipped via ``_skip_2x2_pool``).

        Keeps embeddings (patch_embed + pos_embed) + the first
        ``num_visual_layers`` encoder layers. Drops everything else
        (rest of encoder, post_layernorm, head). All params start
        frozen; use :meth:`unfreeze_vision_encoder` /
        :meth:`unfreeze_vision_full` to thaw.

        The encoder layers are always registered as a real submodule
        (``self.vision_layers``) so they're discoverable by
        ``parameters()`` / ``state_dict()`` once unfrozen. Embeddings
        start as a plain attribute (never trained in stage 1); if
        :meth:`unfreeze_vision_full` is called we promote them to a
        submodule.
        """
        if self._vision_built:
            return
        from transformers import SiglipVisionModel

        # SiglipVisionModel exposes ``embeddings`` (patch_embed +
        # pos_embed) and ``encoder`` (layers + post_layernorm) at the
        # top level -- no inner ``vision_model`` wrapper.
        full = self._load_siglip(SiglipVisionModel, self.config.siglip_vision_id)
        n = min(self.config.num_visual_layers, len(full.encoder.layers))
        self.vision_embeddings = full.embeddings
        self.vision_layers = nn.ModuleList(list(full.encoder.layers[:n]))
        self._vision_embeddings_is_submodule = False

        # Optional post_layernorm (v7/v8 at N == full_layer_count). When
        # disabled the attribute stays ``None`` and the forward path
        # skips it. The published SigLIP forward applies this LN AFTER
        # all encoder layers, so it's only meaningful at full N.
        self.vision_post_layernorm: Optional[nn.Module] = None
        if self.config.include_post_layernorm:
            if n != len(full.encoder.layers):
                raise ValueError(
                    f"include_post_layernorm=True requires num_visual_layers "
                    f"== full encoder layer count ({len(full.encoder.layers)}); "
                    f"got num_visual_layers={self.config.num_visual_layers}"
                )
            # ``full.post_layernorm`` is a top-level attribute on the
            # HF SiglipVisionModel (not inside the encoder), even though
            # the docstring above places it under encoder. Pull from
            # whichever attribute the model exposes.
            post_ln = getattr(full, "post_layernorm", None)
            if post_ln is None:
                post_ln = getattr(full.vision_model, "post_layernorm", None)
            if post_ln is None:
                raise RuntimeError(
                    "expected post_layernorm on SiglipVisionModel; "
                    f"got attrs={dir(full)}"
                )
            self.vision_post_layernorm = post_ln

        # Freeze + move + cast.
        for p in self.vision_embeddings.parameters():
            p.requires_grad = False
        for p in self.vision_layers.parameters():
            p.requires_grad = False
        if self.vision_post_layernorm is not None:
            for p in self.vision_post_layernorm.parameters():
                p.requires_grad = False
            self.vision_post_layernorm = (
                self.vision_post_layernorm.to(self._device).to(self._dtype).eval()
            )
        self.vision_embeddings = (
            self.vision_embeddings.to(self._device).to(self._dtype).eval()
        )
        # Don't pin layers to eval(): if we unfreeze later we want
        # train mode. Dropout is p=0.0 in SigLIP so this is safe either
        # way during the frozen pass.
        self.vision_layers = self.vision_layers.to(self._device).to(self._dtype)
        self._vision_built = True

    def unfreeze_vision_encoder(self) -> None:
        """Stage-2 variant: unfreeze the N encoder layers ONLY.

        Embeddings (patch_embed + pos_embed) stay frozen. Use this
        when the cache is ``patch_embeds`` (today's step-2 path).
        Kept for backwards compatibility; the new stage-2 pipeline
        uses :meth:`unfreeze_vision_full` because we now want
        patch_embed unfrozen too.
        """
        self.build_vision()
        for p in self.vision_layers.parameters():
            p.requires_grad = True

    def unfreeze_vision_full(self) -> None:
        """Stage-2 entry point: unfreeze patch_embed + pos_embed + all N
        encoder layers (+ post_layernorm if present).

        Promotes ``vision_embeddings`` from a plain attribute to a
        proper submodule (registered via ``add_module``) so DDP picks
        up its grads. Idempotent.
        """
        self.build_vision()
        for p in self.vision_embeddings.parameters():
            p.requires_grad = True
        for p in self.vision_layers.parameters():
            p.requires_grad = True
        if self.vision_post_layernorm is not None:
            for p in self.vision_post_layernorm.parameters():
                p.requires_grad = True
        # Promote embeddings to a submodule so DDP + save_state see it.
        # nn.Module dedupes by id so a second call is a no-op.
        if not self._vision_embeddings_is_submodule:
            emb = self.vision_embeddings
            # Detach the plain attr, then re-bind via add_module which
            # registers it properly.
            self.vision_embeddings = None
            self.add_module("vision_embeddings", emb)
            self._vision_embeddings_is_submodule = True

    # backwards-compatible alias for the step-2 code path that already
    # exists in train.py:
    unfreeze_vision = unfreeze_vision_full

    def build_text(self) -> None:
        """Load the SigLIP-so400m text encoder and tokenizer (idempotent).

        Frozen, eval mode, on ``self._device`` in ``self._dtype``. Use
        :meth:`unfreeze_text` to thaw for stage 3.

        """
        if self._text_built:
            return
        from transformers import AutoTokenizer, SiglipTextModel

        self.text_model = self._load_siglip(
            SiglipTextModel,
            self.config.siglip_text_id,
        )
        for p in self.text_model.parameters():
            p.requires_grad = False
        self.text_model = self.text_model.to(self._device).to(self._dtype).eval()
        self.text_processor = AutoTokenizer.from_pretrained(
            self.config.siglip_text_id,
        )
        self.text_processor.padding_side = "right"
        self._text_built = True

    def unfreeze_text(self) -> None:
        """Stage-3 entry point: unfreeze the full SigLIP text encoder
        (~370M params).

        Promotes ``text_model`` from a plain attribute to a proper
        submodule. Builds the encoder first if needed. Idempotent.
        """
        self.build_text()
        for p in self.text_model.parameters():
            p.requires_grad = True
        # The so400m text encoder's final `head` projects the pooled
        # output for the original sigmoid contrastive pretraining. For
        # the qformer scorer family we consume `last_hidden_state` and
        # never touch the head, so its params don't get gradients --
        # DDP refuses to reduce unused params, so we freeze them. For
        # the base scorer (cosine baseline) we DO use pooler_output
        # (which IS the head's output), so the head must stay trainable.
        if self.config.scorer_arch == "qformer":
            for p in self.text_model.head.parameters():
                p.requires_grad = False
        if not self._text_is_submodule:
            tm = self.text_model
            self.text_model = None
            self.add_module("text_model", tm)
            self._text_is_submodule = True
        # Activation-memory headroom for M2.1 (training the text tower every
        # step over the prompt); HF supports it on the SigLIP text encoder.
        if hasattr(self.text_model, "gradient_checkpointing_enable"):
            self.text_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    def _tokenize_prompts(self, prompts: list[str]) -> Any:
        """Tokenize prompts with the deployed fixed-width SigLIP contract.

        Args:
            prompts (list[str]): Full prompt strings.

        Returns:
            Any: Transformers ``BatchEncoding`` with IDs and attention mask.

        """
        self.build_text()
        return self.text_processor(
            prompts,
            padding="max_length",
            truncation=True,
            max_length=SIGLIP_TEXT_MAX_LEN,
            return_tensors="pt",
        )

    @property
    def uses_text_attention_mask(self) -> bool:
        """Return whether Q-Former must mask batch-added text positions.

        Returns:
            bool: True when chunk collation introduces dummy text positions.
        """
        return self.config.text_window_policy != "truncate"

    def _tokenize_siglip_chunks(self, prompts: list[str]) -> SiglipChunkBatch:
        """Tokenize full prompts once and construct fixed 64-position windows.

        Each real window contains up to 63 source tokens followed by EOS, then
        right-padding. The tokenizer is never applied independently to substrings,
        avoiding SentencePiece boundary drift.

        Args:
            prompts (list[str]): Non-empty batch of complete prompt strings.

        Returns:
            SiglipChunkBatch: Flattened real windows and per-prompt counts.

        Raises:
            RuntimeError: If the tokenizer has no EOS or padding token ID.
            TypeError: If the tokenizer returns an unexpected ID structure.
            ValueError: If the batch is empty or a prompt exceeds the hard cap.
        """
        if not prompts:
            raise ValueError("SigLIP chunk tokenization requires at least one prompt.")
        self.build_text()
        encoded: Any = self.text_processor(
            prompts,
            add_special_tokens=False,
            padding=False,
            truncation=False,
        )
        raw_rows: object = encoded["input_ids"]
        if not isinstance(raw_rows, list) or len(raw_rows) != len(prompts):
            raise TypeError("SigLIP tokenizer returned an invalid prompt-ID batch.")
        eos_value: object = self.text_processor.eos_token_id
        pad_value: object = self.text_processor.pad_token_id
        if not isinstance(eos_value, int) or not isinstance(pad_value, int):
            raise RuntimeError(
                "SigLIP chunking requires integer EOS and pad token IDs."
            )
        stride: int = (
            SIGLIP_TEXT_CHUNK_CONTENT
            if self.config.text_window_policy == "chunk64"
            else 32
        )
        chunk_rows: list[list[int]] = []
        prompt_chunk_counts: list[int] = []
        for prompt_index, raw_row in enumerate(raw_rows):
            if not isinstance(raw_row, list):
                raise TypeError(
                    "SigLIP tokenizer returned non-list IDs for prompt index "
                    f"{prompt_index}."
                )
            content_ids: list[int] = [int(token_id) for token_id in raw_row]
            content_length: int = len(content_ids)
            if content_length > self.config.text_chunk_max_content_tokens:
                raise ValueError(
                    "SigLIP chunked prompt exceeds the content-token limit: "
                    f"prompt index {prompt_index} has {content_length} tokens; "
                    f"maximum is {self.config.text_chunk_max_content_tokens}. "
                    "Truncation is disabled for chunked inference."
                )
            starts: tuple[int, ...] = _siglip_chunk_starts(content_length, stride)
            prompt_chunk_counts.append(len(starts))
            for start in starts:
                content_window: list[int] = content_ids[
                    start : start + SIGLIP_TEXT_CHUNK_CONTENT
                ]
                chunk_row: list[int] = [*content_window, eos_value]
                chunk_row.extend([pad_value] * (SIGLIP_TEXT_MAX_LEN - len(chunk_row)))
                chunk_rows.append(chunk_row)
        input_ids: torch.Tensor = torch.tensor(  # (C_total, 64)
            chunk_rows,
            dtype=torch.long,
        )
        return SiglipChunkBatch(input_ids, tuple(prompt_chunk_counts))

    def _encode_siglip_chunks(
        self,
        prompts: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode and concatenate real SigLIP windows per prompt.

        Padding internal to a real window deliberately remains Q-Former-valid,
        matching deployed v8 semantics. Only dummy windows introduced while
        batching prompts with different chunk counts receive a zero mask.

        Args:
            prompts (list[str]): Complete prompt strings.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Right-padded hidden states
            ``(B, 64*C_max, D_text)`` and Q-Former validity mask
            ``(B, 64*C_max)``.
        """
        chunk_batch: SiglipChunkBatch = self._tokenize_siglip_chunks(prompts)
        input_ids: torch.Tensor = chunk_batch.input_ids.to(  # (C_total, 64)
            self._device
        )
        # Match deployed v8 exactly: its tokenizer advertises only input_ids, so
        # the text tower sees each full 64-position row without an explicit mask.
        encoded: Any = self.text_model(input_ids=input_ids)
        chunk_hidden: torch.Tensor = encoded.last_hidden_state.to(  # (C_total, 64, D)
            self._dtype
        )
        split_hidden: tuple[torch.Tensor, ...] = torch.split(
            chunk_hidden,
            chunk_batch.prompt_chunk_counts,
            dim=0,
        )
        prompt_hidden: list[torch.Tensor] = [
            chunks.reshape(-1, chunks.shape[-1]) for chunks in split_hidden
        ]
        prompt_masks: list[torch.Tensor] = [
            torch.ones(
                hidden.shape[0],
                dtype=torch.int64,
                device=hidden.device,
            )
            for hidden in prompt_hidden
        ]
        hidden_batched: torch.Tensor = (
            torch.nn.utils.rnn.pad_sequence(  # (B, 64*C_max, D)
                prompt_hidden,
                batch_first=True,
                padding_value=0.0,
            ).contiguous()
        )
        mask_batched: torch.Tensor = torch.nn.utils.rnn.pad_sequence(  # (B, 64*C_max)
            prompt_masks,
            batch_first=True,
            padding_value=0,
        ).contiguous()
        return hidden_batched, mask_batched

    # ------------------------------------------------------------------
    # Cache builder entry points (run frozen, inference_mode)
    # ------------------------------------------------------------------

    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Stage-1 cache: ``(B, 3, 256, 256) -> (B, 64, 768)``.

        Frozen pipeline: patch_embed + pos_embed + first N encoder
        layers + optional post_layernorm (when ``include_post_layernorm``)
        + 2x2 spatial mean-pool. Output is raster order over the 8x8
        spatial group grid.

        Grad is CALLER-CONTROLLED -- no ``@no_grad`` decorator (dropped for
        M2.1, which trains the tower). When the tower is FROZEN (the M1.8 /
        M1.4.x / M1.5 default) autograd builds no graph anyway (frozen
        params + non-grad input), and eval callers run under an outer
        ``inference_mode`` -- so dropping the decorator is a no-op for every
        pre-M2.1 caller. When the tower is UNFROZEN (``unfreeze_vision_full``,
        M2.1) gradient flows through it to the pruner scores. Either way the
        output is a *normal* tensor a grad-capable head downstream can save
        for backward.
        """
        self.build_vision()
        pixel_values = pixel_values.to(self._device, dtype=self._dtype)
        # SigLIP1 base-patch16-256: (B, 3, 256, 256) -> (B, 256, 768).
        # SigLIP2 base-patch32-256: (B, 3, 256, 256) -> (B, 64, 768).
        # Same calling convention; v3 just skips the 2x2 pool below.
        h = self.vision_embeddings(pixel_values)
        # Gradient-checkpoint the encoder blocks ONLY when training the tower
        # (M2.1). The pruner scores over thousands of 256px tiles per video, so
        # the with-grad activation graph over all blocks OOMs a single H200;
        # checkpointing stores only per-block inputs and recomputes in backward.
        # Frozen / inference callers (grad off or tower not trainable) keep the
        # plain path -- no graph is built there anyway.
        use_ckpt: bool = torch.is_grad_enabled() and self._vision_layers_trainable()
        for blk in self.vision_layers:
            if use_ckpt:
                h = torch.utils.checkpoint.checkpoint(
                    blk, h, attention_mask=None, use_reentrant=False
                )
            else:
                h = blk(h, attention_mask=None)
        if self.vision_post_layernorm is not None:
            h = self.vision_post_layernorm(h)
        if self._skip_2x2_pool:
            return h
        return self._pool_2x2(h)

    @torch.inference_mode()
    def encode_patch_embeds(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Old stage-2 cache (patch_embed + pos_embed only):
        ``(B, 3, 256, 256) -> (B, 256, 768)``.

        Used by the original step-2 path that kept patch_embed +
        pos_embed frozen + cached. The new stage-2 path uses
        ``encode_pixel_values_cache`` because we want patch_embed
        unfrozen too. Kept for backwards compatibility.
        """
        self.build_vision()
        pixel_values = pixel_values.to(self._device, dtype=self._dtype)
        return self.vision_embeddings(pixel_values).contiguous()

    @torch.inference_mode()
    def encode_pixel_values_cache(
        self,
        pixel_values: torch.Tensor,
    ) -> torch.Tensor:
        """Stage-2/3 cache: pass-through identity (cast to bf16, CPU).

        We're not running the model at all -- just normalizing dtype
        + device so the cache file has uniform contents. The cache
        builder writes whatever the SigLIP image processor produced
        (post-resize, post-normalize). At training time the model
        runs patch_embed + pos_embed + N encoder layers fresh.

        Why a method here at all? Symmetry with ``encode_image`` /
        ``encode_patch_embeds`` so ``cache_features.py`` can dispatch
        through the same builder pattern.
        """
        return pixel_values.detach().to(dtype=torch.bfloat16).cpu().contiguous()

    @staticmethod
    def _pool_2x2(h: torch.Tensor) -> torch.Tensor:
        """``(B, 256, 768) -> (B, 64, 768)`` via 2x2 spatial mean.

        Treats the 256 tokens as a 16x16 grid in raster order (matching
        SigLIP's patch_embed output convention), averages over each
        non-overlapping 2x2 block to get an 8x8 = 64 grid in the same
        raster order.
        """
        b, n, d = h.shape
        assert (
            n == GRID_SIDE * GRID_SIDE
        ), f"_pool_2x2 expected {GRID_SIDE * GRID_SIDE} tokens, got {n}"
        x = h.view(b, GRID_SIDE, GRID_SIDE, d)
        x = x.view(b, GROUP_SIDE, 2, GROUP_SIDE, 2, d)
        return x.mean(dim=(2, 4)).reshape(b, N_GROUPS, d)

    def encode_text(
        self,
        prompts: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode legacy fixed-width or runtime-chunked SigLIP text.

        Legacy mode returns ``(B, 64, 1152)`` and its historical token mask.
        Chunk modes return ``(B, 64*C_max, 1152)`` plus a mask that marks every
        position from real chunks valid and masks only batch-added dummy chunks.

        Grad is CALLER-CONTROLLED -- no ``@no_grad`` decorator (dropped for
        M2.1, mirroring ``encode_image``). Frozen tower -> autograd builds no
        graph (no-op for pre-M2.1 callers; eval runs under ``inference_mode``);
        unfrozen (``unfreeze_text``, M2.1) -> gradient flows to the scores.
        NOTE (M2.1): to actually train the text tower the caller must bypass
        ``siglip2_tile``'s per-prompt text cache (``use_text_cache=False`` on
        ``_score_leaders``) -- a cached hidden state is detached + reused, so
        it carries no grad. Historically ``@no_grad`` here (not
        ``inference_mode``) fixed the ``Inference tensors cannot be saved for
        backward`` failure in the ``test_multires.py`` STE grad path
        (2026-07-05); dropping it keeps that property (frozen -> normal tensor).
        """
        if self.config.text_window_policy != "truncate":
            return self._encode_siglip_chunks(prompts)
        tok: Any = self._tokenize_prompts(prompts).to(self._device)
        out = self.text_model(**tok)
        if "attention_mask" in tok:
            attn: torch.Tensor = tok["attention_mask"]  # (B, L_max)
        else:
            pad_id: int = self.text_processor.pad_token_id
            attn = (tok["input_ids"] != pad_id).to(torch.int64)
        hidden: torch.Tensor = out.last_hidden_state.to(self._dtype)  # (B, L_max, D)
        return hidden, attn

    @torch.inference_mode()
    def encode_text_pooled(self, prompts: list[str]) -> torch.Tensor:
        """Base-cosine cache: ``list[str] -> (B, D)`` pooled vectors.

        Runs the SigLIP-base text encoder and returns its built-in
        ``pooler_output`` (the SigLIP-style multi-head attention pool
        on top of the last hidden state). This is the vector that
        ``stove.base_siglip.SiglipBaseScorer`` consumes via
        ``forward(group_feats, text_pooled=...)``.

        Output dim equals the text encoder's hidden_size -- for
        SigLIP-base text that's 768 (matches the visual hidden); for
        so400m it's 1152 (would NOT match -- only use this with the
        BASE text encoder when wiring through ``scorer_arch="base"``).
        """
        if self.config.text_window_policy != "truncate":
            raise ValueError("Chunked SigLIP is not defined for pooled-text scoring.")
        tok: Any = self._tokenize_prompts(prompts).to(self._device)
        out = self.text_model(**tok)
        # HF SiglipTextModel.pooler_output is shape (B, hidden) -- the
        # output of SiglipMultiheadAttentionPoolingHead.
        return out.pooler_output.to(self._dtype)

    def tokenize(self, prompts: list[str]) -> dict[str, torch.Tensor]:
        """Tokenize prompts for the fixed-width stage-3 cache.

        Args:
            prompts (list[str]): Full prompt strings.

        Returns:
            dict[str, torch.Tensor]: Int32 ``input_ids`` and
            ``attention_mask`` tensors.

        Raises:
            ValueError: If called for an inference-only chunk policy.
        """
        if self.config.text_window_policy != "truncate":
            raise ValueError(
                "SigLIP chunk policies are inference-only and do not emit the "
                "legacy stage-3 token cache."
            )
        tok: Any = self._tokenize_prompts(prompts)
        input_ids: torch.Tensor = tok["input_ids"].to(torch.int32)  # (B, L_max)
        if "attention_mask" in tok:
            attn: torch.Tensor = tok["attention_mask"].to(torch.int32)  # (B, L_max)
        else:
            pad_id: int = self.text_processor.pad_token_id
            attn = (input_ids != pad_id).to(torch.int32)
        return {"input_ids": input_ids, "attention_mask": attn}

    # ------------------------------------------------------------------
    # Training forward (stage-aware)
    # ------------------------------------------------------------------

    def forward(
        self,
        # Stage-1 inputs (cached, frozen):
        group_feats: Optional[torch.Tensor] = None,
        text_hidden_pre_proj: Optional[torch.Tensor] = None,
        *,
        # Stage-2 inputs (vision live; text cached):
        pixel_values: Optional[torch.Tensor] = None,
        patch_embeds: Optional[torch.Tensor] = None,
        # Stage-3 inputs (vision + text live):
        text_token_ids: Optional[torch.Tensor] = None,
        text_attn: Optional[torch.Tensor] = None,
        # Base-cosine inputs (alternative to text_hidden_pre_proj when
        # scorer_arch="base"; the cached vector is the SigLIP-base text
        # encoder's pooler_output of shape (B, D)).
        text_pooled: Optional[torch.Tensor] = None,
        # v14 cube-axis factorization (n_cubes, tiles_per_frame) for the cross-cube
        # temporal sublayer; B == n_cubes * tiles_per_frame (cube-major/tile-minor).
        # Ignored by v1..v13. None -> v14 treats the batch as independent (n_cubes=1),
        # so the temporal sublayer short-circuits and v14 behaves as v13 (spatial).
        cube_grid: Optional[tuple[int, int]] = None,
        # Tiles per chunk for the cross-cube scorers' INTERNAL merge+backbone pass.
        # The caller (siglip2_tile._score_all) cannot tile-chunk a cross-cube head
        # -- its temporal window spans the cube axis -- but the backbone underneath
        # is per-tile independent, so the scorer chunks it itself. Runtime-only
        # memory policy: it changes no result and is NOT part of the checkpoint
        # architecture contract. None/0/>=B => one whole-batch pass (unchanged).
        tile_chunk: Optional[int] = None,
    ) -> torch.Tensor:
        """Return ``(B, N_groups)`` per-group **logits**.

        Stage 1 (qformer): ``forward(group_feats=..., text_hidden_pre_proj=...)``
            Reads pre-pooled (64, 768) features + cached text encoder
            output from the cache.

        Stage 1 (base):    ``forward(group_feats=..., text_pooled=...)``
            Reads pre-pooled (64, 768) features + per-prompt 768-d
            pooled text vector. Scorer applies cosine sim per group.

        Stage 2 (qformer): ``forward(pixel_values=..., text_hidden_pre_proj=...)``
            Runs the (trainable) full vision stack on cached
            pixel_values; text encoder stays cached.

        Stage 2 (base):    ``forward(pixel_values=..., text_pooled=...)``
            Same vision; text still cached as pooled vectors.

        Stage 3 (any arch):
          ``forward(pixel_values=..., text_token_ids=..., text_attn=...)``
            Runs trainable vision + trainable text encoder on cached
            pixel_values + cached token_ids. For base, we extract
            pooler_output from the live text encoder; for qformer we
            use last_hidden_state.

        Routing through this single ``forward`` (rather than separate
        methods) ensures DDP forward hooks fire on every step, so grad
        syncing on whatever is currently trainable behaves correctly
        under DistributedDataParallel.

        QFormerScorer.forward_logits avoids the in-module sigmoid so
        BCEWithLogitsLoss is numerically stable in bf16. Sigmoid scores
        for validation: ``torch.sigmoid(forward(...))``.

        Implementation note: scorers that expose
        ``forward_logits_batched`` (all QFormer arches v1..v8 and
        SiglipBaseScorer) score the whole ``(B, N, D)`` batch in one
        backbone+head forward -- the attentions are ``batch_first`` and
        independent per sample, so this equals stacking the per-sample
        ``forward_logits`` while avoiding B sequential small-tensor
        launches (the pruner's dominant cost at high frame counts). The
        ``for i in range(B)`` fallback below runs only for scorer arches
        that don't implement the batched path.

        The legacy ``patch_embeds`` path is also still supported
        (encoder-only unfreeze). Mutually exclusive with the other
        vision-input kwargs.
        """
        # -- Vision: derive group_feats from whichever vision input was given --
        n_vision_inputs = sum(
            x is not None for x in (group_feats, pixel_values, patch_embeds)
        )
        assert n_vision_inputs == 1, (
            "pass exactly one of group_feats / pixel_values / patch_embeds; "
            f"got {n_vision_inputs}"
        )
        if pixel_values is not None:
            # Handles both single-frame (B,3,H,W) and a v11/v12 cube
            # (B,F,3,H,W); single-frame is byte-identical to the old path.
            group_feats = self._encode_pixel_values_maybe_cube(pixel_values)
        elif patch_embeds is not None:
            group_feats = self._encode_layers_from_patch_embeds(patch_embeds)
        # else: group_feats already set; stage-1 path. It may carry a frame axis
        # (B,F,N,D) for the v11/v12 cube, or be single-frame (B,N,D).

        # -- Text: route by scorer_arch --
        # qformer wants per-token last_hidden_state (B, L, D_text);
        # base wants a single pooled vector (B, D_text).
        if self.config.scorer_arch == "base":
            if text_pooled is not None:
                assert text_token_ids is None and text_hidden_pre_proj is None, (
                    "base scorer + text_pooled is mutually exclusive with "
                    "text_hidden_pre_proj / text_token_ids"
                )
                # text_pooled is the cached SigLIP-base pooler_output,
                # already at vision_hidden dim. No text_proj needed
                # (M18Scorer's text_proj is Identity for base).
                text_for_scorer = text_pooled
            else:
                # Stage-3-style live path: run text encoder, take pooled.
                assert (
                    text_token_ids is not None
                ), "base scorer stage-3 forward requires text_token_ids"
                text_for_scorer = self._encode_text_live_pooled(
                    text_token_ids,
                    text_attn,
                )
            # Batched fast path: SiglipBaseScorer.forward_logits_batched
            # collapses the per-sample Python loop into one einsum over
            # the batch. The cosine math is position-wise, so the batched
            # forward equals looping the per-sample forward.
            if hasattr(self.scorer, "forward_logits_batched"):
                return self.scorer.forward_logits_batched(
                    group_feats,
                    text_for_scorer,
                )  # (B, N_groups)
            out: list[torch.Tensor] = []
            for i in range(group_feats.shape[0]):
                out.append(
                    self.scorer.forward_logits(
                        group_feats[i],
                        text_for_scorer[i],
                    )
                )
            return torch.stack(out, dim=0)  # (B, N_groups)

        # qformer scorer_arch (default).
        if text_hidden_pre_proj is not None:
            assert (
                text_token_ids is None
            ), "text_hidden_pre_proj and text_token_ids are mutually exclusive"
            text_hidden: torch.Tensor = text_hidden_pre_proj  # (B, L, D_text)
        else:
            assert (
                text_token_ids is not None
            ), "stage-3 forward requires text_token_ids + text_attn"
            if self.config.text_window_policy != "truncate":
                raise ValueError(
                    "SigLIP chunk policies are inference-only; pass chunked "
                    "text_hidden_pre_proj instead of stage-3 token IDs."
                )
            text_hidden = self._encode_text_live(text_token_ids, text_attn)

        if self.uses_text_attention_mask and text_attn is None:
            raise ValueError("Chunked text forward requires a padding attention mask.")

        text_feats_batched: torch.Tensor = self.text_proj(text_hidden)  # (B, L, D)
        # The scorer receives group features EXACTLY as the caller assembled
        # them -- (B, N, D) single-frame for v1..v10, or (B, F=2, N, D) for the
        # v11/v12 two-frame cube. The frame axis is owned by the caller (M1.8
        # training duplicates its one image; M2.4/eval stack two REAL frames),
        # NOT synthesized here -- that is what lets v11/v12 score real differing
        # frames. v1..v10 are unaffected (group_feats stays (B, N, D)).
        # group_feats is set by exactly one vision branch above (asserted); this
        # narrows Tensor|None -> Tensor.
        assert group_feats is not None
        # Batched fast path: scorers exposing forward_logits_batched
        # (all QFormer arches v1..v12) run the whole batch through one
        # backbone+head forward -- the attentions are batch_first and
        # independent per sample, so this equals the per-sample loop but
        # avoids B sequential small-tensor launches (the pruner's dominant
        # cost at high frame counts). Left the per-sample fallback for future
        # scorer arches that don't implement the batched path.
        if hasattr(self.scorer, "forward_logits_batched"):
            # v14..v19 need the cube-axis factorization for their cross-cube temporal
            # module; None -> treat the batch as independent (n_cubes=1) so the
            # temporal module short-circuits (== v13 spatial-only). Keep this tuple in
            # sync with the build-time one in ``_build_scorer``.
            extra: dict[str, Any] = {}
            if self.config.qformer_version in CROSS_CUBE_VERSIONS:
                if cube_grid is not None:
                    extra["n_cubes"], extra["tiles_per_frame"] = cube_grid
                else:
                    extra["n_cubes"], extra["tiles_per_frame"] = (
                        1,
                        group_feats.shape[0],
                    )
                # Only the scorers that implement internal tile chunking accept
                # this; probing the signature keeps the older cross-cube arches
                # (v14/v18/v19) working untouched rather than raising a TypeError.
                if tile_chunk is not None and _accepts_tile_chunk(self.scorer):
                    extra["tile_chunk"] = tile_chunk
            if self.uses_text_attention_mask:
                assert text_attn is not None
                return self.scorer.forward_logits_batched(
                    group_feats,
                    text_feats_batched,
                    text_attention_mask=text_attn,
                    **extra,
                )
            return self.scorer.forward_logits_batched(
                group_feats,
                text_feats_batched,
                **extra,
            )  # (B, N_groups)
        out: list[torch.Tensor] = []
        for i in range(group_feats.shape[0]):
            if self.uses_text_attention_mask:
                assert text_attn is not None
                out.append(
                    self.scorer.forward_logits(
                        group_feats[i],
                        text_feats_batched[i],
                        text_attention_mask=text_attn[i],
                    )
                )
                continue
            out.append(
                self.scorer.forward_logits(
                    group_feats[i],
                    text_feats_batched[i],
                )
            )
        return torch.stack(out, dim=0)  # (B, N_groups)

    def _encode_layers_from_pixel_values(
        self,
        pixel_values: torch.Tensor,
    ) -> torch.Tensor:
        """SigLIP1: ``(B, 3, 256, 256) -> (B, 64, 768)`` via patch_embed +
        N encoder layers + 2x2 spatial pool.

        SigLIP2 (v3): ``(B, 3, 256, 256) -> (B, 64, 768)`` via patch_embed
        + N encoder layers (no pool; patch_size=32 means the patch grid
        IS the group grid). If ``include_post_layernorm`` is set (v7/v8
        at full encoder depth), also applies the published encoder
        post_layernorm.

        Stage-2/3 visual forward. Requires :meth:`build_vision` (which
        :meth:`unfreeze_vision_full` calls). All sub-steps trainable
        if unfrozen.
        """
        assert (
            self._vision_built
        ), "pixel_values forward requires build_vision() / unfreeze_vision_full()"
        pv = pixel_values.to(dtype=self._dtype)
        h = self.vision_embeddings(pv)
        for blk in self.vision_layers:
            h = blk(h, attention_mask=None)
        if self.vision_post_layernorm is not None:
            h = self.vision_post_layernorm(h)
        if self._skip_2x2_pool:
            return h
        return self._pool_2x2(h)

    def _encode_pixel_values_maybe_cube(
        self,
        pixel_values: torch.Tensor,  # (B, 3, H, W) or (B, F, 3, H, W)
    ) -> torch.Tensor:
        """Encode ``pixel_values`` that may carry a leading frame axis.

        Single-frame ``(B, 3, H, W)`` is encoded exactly as before ->
        ``(B, N, D)`` (byte-identical to the v1..v10 path). A frame-axis input
        ``(B, F, 3, H, W)`` (the v11/v12 temporal cube) is flattened to
        ``(B*F, 3, H, W)``, encoded per frame, and reshaped to ``(B, F, N, D)``.

        This is the crux of the "frame duplication lives in the caller, not the
        model" design: the model simply encodes however many frames it is given.
        M1.8 training assembles a 2-frame cube by duplicating its single image;
        M2.4 / eval stack two REAL frames -- either way the model encodes each
        frame and ``ScoreHead2`` fuses the cube.

        Args:
            pixel_values (torch.Tensor): ``(B, 3, H, W)`` or ``(B, F, 3, H, W)``.

        Returns:
            torch.Tensor: ``(B, N, D)`` for a single frame, or ``(B, F, N, D)``
            when a frame axis is present.
        """
        if pixel_values.dim() == 5:
            b, f = int(pixel_values.shape[0]), int(pixel_values.shape[1])
            flat = pixel_values.reshape(  # (B*F, 3, H, W)
                b * f, *pixel_values.shape[2:]
            )
            gf = self._encode_layers_from_pixel_values(flat)  # (B*F, N, D)
            return gf.reshape(b, f, *gf.shape[1:])  # (B, F, N, D)
        # Single-frame: unchanged v1..v10 path.
        return self._encode_layers_from_pixel_values(pixel_values)  # (B, N, D)

    def _encode_layers_from_patch_embeds(
        self,
        patch_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """``(B, 256, D) -> (B, 64, D)`` via N SigLIP encoder layers +
        2x2 spatial pool. Used by the legacy step-2 patch_embeds path.
        """
        assert (
            self._vision_built
        ), "patch_embeds forward requires build_vision() (or unfreeze_vision_*())"
        h = patch_embeds.to(dtype=self._dtype)
        for blk in self.vision_layers:
            h = blk(h, attention_mask=None)
        return self._pool_2x2(h)

    def _encode_text_live(
        self,
        input_ids: torch.Tensor,
        attn: torch.Tensor,
    ) -> torch.Tensor:
        """Stage-3 text path: run the (now trainable) text encoder over
        cached token_ids. Returns ``(B, L, 1152)`` per-token
        last_hidden_state.
        """
        assert (
            self._text_built
        ), "text-encoder forward requires build_text() / unfreeze_text()"
        # input_ids stay int; attention_mask same.
        out = self.text_model(
            input_ids=input_ids.to(self._device),
            attention_mask=attn.to(self._device),
        )
        return out.last_hidden_state.to(dtype=self._dtype)

    def _encode_text_live_pooled(
        self,
        input_ids: torch.Tensor,
        attn: torch.Tensor,
    ) -> torch.Tensor:
        """Stage-3 text path for base-cosine: run (now trainable) text
        encoder over cached token_ids; return ``(B, D)`` pooler_output.

        Used when scorer_arch="base" + stage 3 (text encoder unfrozen).
        Equivalent to encode_text_pooled but grad-bearing.
        """
        assert (
            self._text_built
        ), "text-encoder forward requires build_text() / unfreeze_text()"
        out = self.text_model(
            input_ids=input_ids.to(self._device),
            attention_mask=attn.to(self._device),
        )
        return out.pooler_output.to(dtype=self._dtype)

    def forward_from_patch_embeds(
        self,
        patch_embeds: torch.Tensor,
        text_hidden_pre_proj: torch.Tensor,
    ) -> torch.Tensor:
        """Direct-call entry for the legacy step-2 inference path. Not
        DDP-safe; for training, use ``self(patch_embeds=..., ...)``."""
        return self.forward(
            text_hidden_pre_proj=text_hidden_pre_proj,
            patch_embeds=patch_embeds,
        )

    # ------------------------------------------------------------------
    # Save / load -- trainable subset (variable size depending on stage)
    # ------------------------------------------------------------------

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _vision_layers_trainable(self) -> bool:
        return (
            self._vision_built
            and self.vision_layers is not None
            and any(p.requires_grad for p in self.vision_layers.parameters())
        )

    def _vision_embeddings_trainable(self) -> bool:
        return (
            self._vision_built
            and self.vision_embeddings is not None
            and any(p.requires_grad for p in self.vision_embeddings.parameters())
        )

    def _vision_post_layernorm_trainable(self) -> bool:
        return (
            self._vision_built
            and self.vision_post_layernorm is not None
            and any(p.requires_grad for p in self.vision_post_layernorm.parameters())
        )

    def _text_trainable(self) -> bool:
        return (
            self._text_built
            and self.text_model is not None
            and any(p.requires_grad for p in self.text_model.parameters())
        )

    def save_trainable(self, path: str | Path, *, full: bool = False) -> None:
        """Save text_proj + scorer + any unfrozen vision/text modules.

        Checkpoint keys vary by stage:
          - stage 1:  {text_proj, scorer, config}
          - stage 2:  + {vision_layers, vision_embeddings, vision_trained}
                      + {vision_post_layernorm} if v7/v8 include it
          - stage 3:  + {text_model, text_trained}

        Args:
            path (str | Path): destination file.
            full (bool): when True, persist the SigLIP2 vision + text towers
                **regardless of whether they are currently trainable** so the
                checkpoint is self-contained. Needed by a *curriculum* unfreeze
                (M2.1) whose early stages freeze the towers: the default
                trainable-only save drops them, and a later stage would then
                silently reload the HF baseline instead of the warm-started
                (M1.8-tuned) towers -- because ``load_trainable`` treats an
                absent tower as "never trained -> HF baseline is correct", which
                only holds for M1.8's own linear pipeline. ``full=True`` makes
                every stage checkpoint chainable via a single
                ``--pruner-checkpoint``.
        """
        payload: dict = {
            "text_proj": self.text_proj.state_dict(),
            "scorer": self.scorer.state_dict(),
            "config": asdict(self.config),
        }
        # A tower is written if it is trainable now OR ``full`` forces it (so a
        # curriculum stage that froze it still carries the warm-started weights).
        save_vision: bool = full or self._vision_layers_trainable()
        save_vision_emb: bool = full or self._vision_embeddings_trainable()
        save_post_ln: bool = full or self._vision_post_layernorm_trainable()
        save_text: bool = full or self._text_trainable()
        if save_vision:
            payload["vision_layers"] = self.vision_layers.state_dict()
            payload["vision_trained"] = self._vision_layers_trainable()
        if save_vision_emb and self.vision_embeddings is not None:
            payload["vision_embeddings"] = self.vision_embeddings.state_dict()
            payload["vision_embeddings_trained"] = self._vision_embeddings_trainable()
        if save_post_ln and self.vision_post_layernorm is not None:
            payload["vision_post_layernorm"] = self.vision_post_layernorm.state_dict()
            payload["vision_post_layernorm_trained"] = (
                self._vision_post_layernorm_trainable()
            )
        if save_text and self.text_model is not None:
            payload["text_model"] = self.text_model.state_dict()
            payload["text_trained"] = self._text_trainable()
        torch.save(payload, str(path))

    def _check_arch_compatible(self, saved_cfg: dict) -> None:
        """Refuse a checkpoint whose architecture config differs from this model's.

        Compares the architecture-defining config fields (a strict ``state_dict``
        load only catches *shape* mismatches, not behavioral ones). Includes the
        cross-cube temporal window (v14/v15/v16) and the C2 iteration count (v15)
        conditionally, since those change inference behavior WITHOUT changing any
        parameter shape -- so a strict load would silently accept a mismatch.

        Args:
            saved_cfg (dict): the ``config`` dict embedded in the checkpoint payload.

        Raises:
            ValueError: if any compared field differs between ``saved_cfg`` and
                ``self.config``.
        """
        keys: list[str] = [
            "vision_hidden",
            "text_hidden",
            "num_qformer_layers",
            "num_qformer_heads",
            "num_learned_queries",
            "enable_patch_self_attn",
            "num_visual_layers",
            "qformer_version",
            "scorer_arch",
            "include_post_layernorm",
        ]
        # Version-conditional temporal hyperparameters (behavior, not param shape).
        # v19 is intentionally absent: it is training-free, so its window / K /
        # beta / ridge are inference policy that must stay sweepable without
        # re-stamping the checkpoint.
        if self.config.qformer_version in ("v14", "v15", "v16", "v17", "v18"):
            keys += ["temporal_w_past", "temporal_w_future"]
        if self.config.qformer_version in ("v15", "v18"):
            keys.append("c2_num_iters")
        for k in keys:
            if k in saved_cfg and getattr(self.config, k) != saved_cfg[k]:
                raise ValueError(
                    f"Config mismatch on {k!r}: "
                    f"loaded={saved_cfg[k]!r} vs self={getattr(self.config, k)!r}"
                )

    def load_trainable(self, path: str | Path) -> None:
        """Load ALL trainable subsets present in the checkpoint.

        - Always loads text_proj + scorer.
        - If checkpoint has ``vision_layers``: build_vision() then load
          (overwrites the HF baseline already in self.vision_layers).
        - If checkpoint has ``vision_embeddings``: build_vision() then
          load (similar overwrite).
        - If checkpoint has ``vision_post_layernorm``: build_vision() then
          load (only meaningful for v7/v8 cells at full N).
        - If checkpoint has ``text_model``: build_text() then load.

        Used to inherit a previous stage's full trainable state.

        """
        state = torch.load(str(path), map_location="cpu", weights_only=False)
        self._check_arch_compatible(state.get("config", {}))

        self.text_proj.load_state_dict(state["text_proj"])
        self.scorer.load_state_dict(state["scorer"])

        if (
            "vision_layers" in state
            or "vision_embeddings" in state
            or "vision_post_layernorm" in state
        ):
            self.build_vision()
        if "vision_layers" in state:
            self.vision_layers.load_state_dict(state["vision_layers"])
        if "vision_embeddings" in state:
            self.vision_embeddings.load_state_dict(state["vision_embeddings"])
        if "vision_post_layernorm" in state:
            assert self.vision_post_layernorm is not None, (
                "checkpoint contains vision_post_layernorm but model "
                "config has include_post_layernorm=False"
            )
            self.vision_post_layernorm.load_state_dict(state["vision_post_layernorm"])

        if "text_model" in state:
            self.build_text()
            self.text_model.load_state_dict(state["text_model"])

    def load_trainable_warm_start(self, path: str | Path) -> None:
        """Legacy alias: load text_proj + scorer only, ignore vision/text
        in the checkpoint.

        Kept for backwards compatibility with the old step-2 entry path
        that wanted to throw away the step-1 vision_layers (since step
        1 didn't have them). The new 3-stage pipeline uses
        :meth:`load_trainable` to inherit everything from the prior
        stage.
        """
        state = torch.load(str(path), map_location="cpu", weights_only=False)
        self._check_arch_compatible(state.get("config", {}))
        self.text_proj.load_state_dict(state["text_proj"])
        self.scorer.load_state_dict(state["scorer"])
