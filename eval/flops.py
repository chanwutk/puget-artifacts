# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""FLOPs estimation for LLaVA-OV and Qwen3.5 video models.

Estimates per-component FLOPs (vision encoder, projector, LLM linear,
attention scores, DyCoke pruning overhead) for the methods studied in
M0.4. The headline number — `paper_tf` — uses the DyCoke paper's
convention (LLM linear MACs only) so we can directly compare against
their Table 1.

Extracted from the M0.4 REPORT notebook so the FLOPs math is
testable and reusable from other experiments (e.g., M1.2).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LLMArch:
    """Architecture parameters needed for FLOPs accounting."""

    d: int  # hidden size
    d_ffn: int  # FFN inner size
    n_q: int  # query heads
    n_kv: int  # key/value heads (GQA)
    d_h: int  # head dim
    n_layers: int  # total layers
    n_full_attn: int  # layers using full O(S²) attention
    n_linear_attn: int = 0  # layers using O(S) linear attention (Qwen3.5)
    # Qwen3.5's gated attention: q_proj output is 2*n_q*d_h (half query
    # states, half per-head sigmoid gate). See Qwen3_5Attention.q_proj
    # (modeling_qwen3_5.py#L659) and the gate multiply at line 715.
    q_gate: bool = False

    @property
    def attn_per_layer(self) -> int:
        """Per-token linear MACs for one attention block (Q + K + V + O projs)."""
        q_factor = 2 if self.q_gate else 1
        return (
            self.d * self.n_q * self.d_h * q_factor
            + self.d * self.n_kv * self.d_h
            + self.d * self.n_kv * self.d_h
            + self.n_q * self.d_h * self.d
        )

    @property
    def ffn_per_layer(self) -> int:
        """Per-token linear MACs for one SwiGLU FFN block (3 projections)."""
        return 3 * self.d * self.d_ffn

    @property
    def linear_total(self) -> int:
        """Total per-token linear MACs across all layers."""
        return self.n_layers * (self.attn_per_layer + self.ffn_per_layer)


# Qwen2-7B (LLaVA-OV-7B backbone).
QWEN2_7B = LLMArch(
    d=3584,
    d_ffn=18944,
    n_q=28,
    n_kv=4,
    d_h=128,
    n_layers=28,
    n_full_attn=28,
)

# Qwen3.5-4B (also used for Qwen3.5-9B in this notebook; n_full + n_linear
# of 9B happen to match closely enough that we keep one arch for the paper
# convention number).
QWEN3_5_4B = LLMArch(
    d=2560,
    d_ffn=9216,
    n_q=16,
    n_kv=4,
    d_h=256,
    n_layers=32,
    n_full_attn=8,
    n_linear_attn=24,
    q_gate=True,  # q_proj dim is 2*n_q*d_h (config.json#L10: attn_output_gate=true)
)

# Vicuna-7B (LLaVA-1.5-7B / TRIM backbone). MHA, no GQA.
VICUNA_7B = LLMArch(
    d=4096,
    d_ffn=11008,
    n_q=32,
    n_kv=32,
    d_h=128,
    n_layers=32,
    n_full_attn=32,
)

# SigLIP2-base-patch32-256 vision tower, TRUNCATED to 8 layers -- the
# actual M1.4.0 deployed checkpoint (m18_pruner/siglip2-8-pa-v8), read via
# torch.load(...)['config']: num_visual_layers=8 (of the pretrained 12),
# vision_hidden=768. FFN/heads/head_dim are SigLIP-base's standard values
# (not in the saved config -- HF fills them from SiglipVisionConfig's
# class defaults): d_ffn=4*d, 12 heads, d_h=64.
SIGLIP2_BASE_VISION_TRUNC8 = LLMArch(
    d=768,
    d_ffn=3072,
    n_q=12,
    n_kv=12,
    d_h=64,
    n_layers=8,
    n_full_attn=8,
)

# Vision encoder & projector params.
SIGLIP_PARAMS = 400e6
SIGLIP_TOKENS_PER_FRAME = 729  # before LLaVA-OV's 2x2 spatial pool
QWEN_VIT_PARAMS = 300e6
CLIP_L_PARAMS = 300e6  # CLIP-ViT-L/14 used by LLaVA-1.5 / TRIM
CLIP_L_TOKENS_PER_FRAME = 576  # 24x24 grid at 336²
LLAVA_PROJ_IN, LLAVA_PROJ_OUT = 1152, 3584
QWEN_PROJ_IN, QWEN_PROJ_OUT = 1024, 2560
TRIM_PROJ_IN, TRIM_PROJ_OUT = 1024, 4096

# Qwen3.5-VL's REAL patch merger (transformers.models.qwen3_5.modeling_
# qwen3_5.Qwen3_5VisionPatchMerger, verified against Qwen/Qwen3.5-4B's
# cached vision_config: hidden_size=1024, spatial_merge_size=2,
# out_hidden_size=2560) -- a 2-layer MLP, NOT the single
# Linear(QWEN_PROJ_IN, QWEN_PROJ_OUT) the "qwen"/TRIM branches below
# approximate it as:
#   self.hidden_size = hidden_size * spatial_merge_size**2 = 1024*4 = 4096
#   linear_fc1: Linear(4096, 4096); GELU
#   linear_fc2: Linear(4096, out_hidden_size=2560)
# Only used by the "qwen35_multires" branch -- QWEN_PROJ_IN/OUT above are
# left as-is since M0.4/M1.2 already published FLOP numbers against them;
# fixing that shared (also-approximate) branch retroactively is out of
# scope here.
QWEN_MERGER_HIDDEN = 1024 * 2**2  # 4096
QWEN_MERGER_OUT = 2560  # out_hidden_size

# Qwen3.5 ViT's own attention shape (same AutoConfig.from_pretrained(
# "Qwen/Qwen3.5-4B").vision_config used above): hidden_size=1024,
# num_heads=16 -> head_dim=64, depth=24. QWEN_VIT_PARAMS's "2*params*tokens"
# heuristic (used for `vision` in compute_flops) only covers the ViT's
# LINEAR layers (QKVO projections + MLP) -- same convention as
# LLMArch.linear_total -- with NO term for the attention score compute
# itself, unlike the LLM side which separately adds `attention` on top of
# `llm_linear`. See _qwen_vit_attn_flops below for that missing term.
QWEN_VIT_HEADS = 16
QWEN_VIT_HEAD_DIM = 64  # 1024 / 16
QWEN_VIT_DEPTH = 24
QWEN_VIT_HIDDEN = QWEN_VIT_HEAD_DIM * QWEN_VIT_HEADS  # 1024

# Qwen3.5 ViT's patch_embed (Qwen3_5VisionPatchEmbed.proj): a Conv3d with
# kernel_size == stride, so it's mathematically a per-patch Linear (each
# raw patch's flattened in_channels*temporal_patch_size*patch_size**2
# pixels -> hidden_size), NOT a lookup table like the LLM's embedding
# layer -- it has real per-token FLOPs and runs on every one of the 4N raw
# patches actually processed (same token count QWEN_VIT_PARAMS's blocks
# use), so it belongs in the linear term alongside QWEN_VIT_PARAMS, just
# without the x24-depth multiplier (it runs once, not once per block):
# weight shape (1024, 3, 2, 16, 16) = 1024*3*2*16*16 = 1,572,864.
QWEN_VIT_PATCH_EMBED_PARAMS = 1024 * 3 * 2 * 16 * 16  # 1,572,864

# Qformer backend's LEGACY coarse scale (eval/models/multires/backends.py's
# COARSE_GRID): a 4x4 merged grid, ALWAYS fully kept -- deterministic, not
# data-dependent, so its contribution to the ViT's per-cube attention window
# is exact rather than an average.
#
# NOTE: this is only the DEFAULT now, not a universal truth. M1.4.6 makes the
# coarse scale variable AND non-square: for an even knob `m` (finest = 16) the
# merged-group grid is coarse_gh = (m//2)*ceil(H/256), coarse_gw =
# (m//2)*ceil(W/256) -- e.g. 3x5 at 1280x768 with m=2, or 6x10 with m=4. So
# callers modelling a non-legacy backend must pass their own `coarse_grid=`
# to `compute_flops` (see below); the hardcoded 4x4 would silently produce
# wrong ViT-attention numbers for them.
QFORMER_COARSE_GRID = 4
# Default (coarse_gh, coarse_gw) for `compute_flops(..., pruner="qformer")`:
# the legacy square 4x4 grid, so every pre-M1.4.6 caller is bit-identical.
QFORMER_COARSE_GRID_DEFAULT: tuple[int, int] = (
    QFORMER_COARSE_GRID,
    QFORMER_COARSE_GRID,
)

# Text prompt budget assumed for the prefill estimate.
TEXT_TOKENS_DEFAULT = 100

# DyCoke TTM retention: back-solved from paper Table 1 FLOPs.
# Paper: 24.1 TF = QWEN2_7B.linear_total * S → S=3693 → vis=3593 of 6272 = 57.3%.
# This is the Stage-1 retention applied during prefill. Stage-2 (DP-style
# decode pruning) only affects decode-time FLOPs and is ignored here.
DYCOKE_TTM_RETENTION = 0.573

# TRIM IQR auto-k typical retention on natural images:
# ~80 retained / 576 raw per frame ≈ 14%. Content-dependent — this is the
# empirical mean we observed during M1.2.
TRIM_RETENTION = 80 / 576

# LLaVA-OV visual tokens per frame after the 2x2 spatial pool.
LLAVA_TOKENS_PER_FRAME = 196


@dataclass(frozen=True)
class FlopsBreakdown:
    """Per-component FLOPs for one (method, benchmark) cell."""

    vision: float
    projector: float
    llm_linear: float
    attention: float
    dycoke_overhead: float
    prefill_visual_tokens: int

    @property
    def total(self) -> float:
        return (
            self.vision
            + self.projector
            + self.llm_linear
            + self.attention
            + self.dycoke_overhead
        )


def _qwen_vit_attn_flops(
    pruner: str | None,
    prefill_vis: int,
    grid_t: int,
    coarse_grid: tuple[int, int] = QFORMER_COARSE_GRID_DEFAULT,
) -> float:
    """Qwen ViT's own O(window^2) self-attention FLOPs -- the term missing
    from `vision`'s "2*params*tokens" linear-only heuristic (see
    QWEN_VIT_HEADS above).

    Qwen3.5's Qwen3_5VisionModel windows self-attention per CUBE (temporal
    patch / frame-pair) via `cu_seqlens` -- NOT globally across the whole
    video (verified: `transformers.vision_utils.get_vision_cu_seqlens` groups
    by `grid_thw`'s T axis) -- and, for M1.4.0's early-pruned encode, per
    cube AND per scale: each `ScaleSpec` gets its own `encode_kept_patches`/
    `encode_all_patches` call with its own `grid_thw`/`cu_seqlens` (see
    `eval/models/qwen35_prune/_vision_encoder.py`). So the O(S^2) term is a
    SUM of small per-(scale, cube) windows, not one O(total_raw_patches^2)
    blowup.

    Args:
        pruner: None/"none" (vanilla/vanilla_mr's NoneBackend -- one dense
            scale), "qformer" (2 scales: an exact fully-kept coarse grid +
            a sparse fine), or "autogaze" (4 scales, but the gaze model
            LEARNS the per-scale split -- not recoverable from the logged
            total token count alone; see fallback below).
        prefill_vis: total packed LLM-visible tokens N for this cell.
        grid_t: cube-leader (frame-pair) count G.
        coarse_grid: the qformer backend's fully-kept coarse scale as a
            (coarse_gh, coarse_gw) MERGED-group grid. Defaults to the legacy
            square 4x4 (`QFORMER_COARSE_GRID_DEFAULT`); M1.4.6's variable,
            non-square coarse scale (e.g. (3, 5) or (6, 10)) must be passed
            in explicitly by the caller. Ignored unless `pruner ==
            "qformer"`.

    Returns:
        Vision-ViT attention FLOPs (2x MACs), absolute units.

    Raises:
        ValueError: if `pruner == "qformer"` and either coarse-grid dim is
            not a positive int (a zero/negative grid is not a coarse scale;
            silently returning a number would hide the caller's bug).
    """
    c: float = 2 * QWEN_VIT_DEPTH * QWEN_VIT_HEADS * QWEN_VIT_HEAD_DIM  # 49152

    if pruner in (None, "none"):
        # NoneBackend: ONE all-kept scale, dense -- EVERY cube has exactly
        # the same window size N/G merged tokens (4N/G raw patches) BY
        # CONSTRUCTION (uniform grid, not a data-dependent average) --
        # exact, not approximate.
        window_raw: float = 4 * prefill_vis / grid_t
        return c * grid_t * window_raw**2

    if pruner == "qformer":
        # Coarse scale: coarse_gh*coarse_gw merged groups/cube (legacy 4x4 =
        # 16; M1.4.6's knob makes it variable and non-square, hence the
        # caller-supplied `coarse_grid`), ALWAYS fully kept
        # (QformerBackend.plan_scales) -- so it is still exact and fixed,
        # not data-dependent, whatever its dims. Fine scale token count is
        # then exact too (total minus the exact coarse count); its per-cube
        # AVERAGE is the best available without per-cube logging (the
        # frame-global top-k can be non-uniform across cubes, but this is
        # unbiased in expectation).
        coarse_gh, coarse_gw = coarse_grid
        if coarse_gh <= 0 or coarse_gw <= 0:
            raise ValueError(f"coarse_grid dims must be positive, got {coarse_grid!r}")
        coarse_tokens: int = coarse_gh * coarse_gw * grid_t  # exact
        fine_tokens: int = max(prefill_vis - coarse_tokens, 0)  # exact
        # Raw ViT patches in the coarse window: every merged group folds
        # exactly 4 raw patches (Qwen's 2x2 spatial merge), so 4x the merged
        # group count -- 64 for the legacy 4x4. Exact & fixed per cube.
        coarse_window_raw: int = coarse_gh * coarse_gw * 4
        fine_window_raw_avg: float = 4 * fine_tokens / grid_t  # per-cube average
        return c * grid_t * (coarse_window_raw**2 + fine_window_raw_avg**2)

    if pruner == "autogaze":
        # AutoGaze's daemon call (model(..., gazing_ratio=...)) LEARNS the
        # split across its 4 scales {2,4,7,14} per sample -- not a fixed
        # formula, and not currently logged per-scale (only the packed
        # TOTAL token count survives to the result JSON, via
        # merger_out_tokens_count in eval/models/qwen35_multires.py). So
        # this can't be scale-decomposed like qformer's exact coarse/fine
        # split without adding new per-scale logging + a re-run.
        # Fallback: treat N as ONE combined per-cube window (same formula as
        # the dense/vanilla case). This is an UPPER BOUND on the true value:
        # by convexity, splitting a fixed total across up to 4 separate
        # per-cube windows (what the real encode does -- one encode call per
        # scale) has a SMALLER sum-of-squares than one combined window of
        # the same total.
        window_raw = 4 * prefill_vis / grid_t
        return c * grid_t * window_raw**2

    return 0.0


def compute_flops(
    method: str,
    num_frames: int,
    visual_tokens: int,
    text_tokens: int = TEXT_TOKENS_DEFAULT,
    pruner: str | None = None,
    coarse_grid: tuple[int, int] = QFORMER_COARSE_GRID_DEFAULT,
) -> FlopsBreakdown:
    """Precise prefill FLOPs with the DyCoke two-stage model.

    Args:
        method: "baseline", "dycoke", any "qwen3.5_*" variant (dense ViT,
            post-hoc pruning), "qwen35_multires" (M1.4.0's early-pruned ViT
            adapter -- `visual_tokens` IS the exact final packed count, no
            internal reduction), or "trim"/"trim_*" for LLaVA-1.5 + TRIM.
        num_frames: number of input video frames.
        visual_tokens: visual-token count *before* method-specific reduction
            (i.e., raw spatial-pool output for LLaVA-OV, raw CLIP-L for TRIM,
            uncapped/`max_pixels`-capped tokens for Qwen) -- EXCEPT for
            "qwen35_multires", where it's already the final packed count
            (early pruning means there's no separate "before reduction"
            stage to model). DyCoke and TRIM apply their retention ratio
            internally to derive the prefill count.
        text_tokens: text prompt budget for the prefill sequence.
        pruner: only used by `method == "qwen35_multires"` -- None/"none",
            "qformer", or "autogaze" (see `_qwen_vit_attn_flops`). Selects
            how the ViT's own O(window^2) attention term is estimated;
            ignored by every other method.
        coarse_grid: the qformer backend's fully-kept coarse scale as a
            (coarse_gh, coarse_gw) MERGED-group grid, threaded straight
            through to `_qwen_vit_attn_flops`. Defaults to the legacy square
            4x4 (`QFORMER_COARSE_GRID_DEFAULT`), so every pre-M1.4.6 caller
            is numerically unchanged. M1.4.6's coarse scale is variable and
            non-square -- `coarse_gh = (m//2)*ceil(H/256)`, `coarse_gw =
            (m//2)*ceil(W/256)` for an even knob `m` (finest = 16), e.g.
            (3, 5) at 1280x768 with m=2 or (6, 10) with m=4 -- and MUST be
            passed explicitly, else the ViT-attention term is wrong. Only
            used when `method == "qwen35_multires"` and `pruner ==
            "qformer"`.

    Returns:
        FlopsBreakdown with per-component MACs in absolute (not TF) units.

    Raises:
        ValueError: if `pruner == "qformer"` and either `coarse_grid` dim is
            not positive (see `_qwen_vit_attn_flops`).
    """
    # Method-specific token reduction on the prefill path.
    if method == "dycoke":
        prefill_vis = int(LLAVA_TOKENS_PER_FRAME * num_frames * DYCOKE_TTM_RETENTION)
    elif method.startswith("trim"):
        prefill_vis = int(visual_tokens * TRIM_RETENTION)
    else:
        prefill_vis = visual_tokens

    seq_len = prefill_vis + text_tokens

    if method == "qwen35_multires":
        # M1.4.0's Qwen35MultiRes adapter (see exprs/M1.4.0_input_adapt):
        # patches are pruned BEFORE the ViT (encode_kept_patches), so ViT
        # compute scales with the ACTUAL packed token count, not a fixed
        # dense grid -- unlike the "qwen"/TRIM branch below, where pruning
        # happens post-hoc after a full dense ViT pass. Every packed/merged
        # token folds exactly 4 raw ViT patches (Qwen's 2x2 spatial merge),
        # so raw patches processed = 4 * visual_tokens exactly, for both an
        # all-kept scale (dense) and a sparse-kept scale alike -- no
        # resolution-based approximation needed since `visual_tokens` here
        # is the real measured (or derived) per-cell packed count.
        vit_tokens = 4 * visual_tokens
        vision = 2 * QWEN_VIT_PARAMS * vit_tokens
        # patch_embed: a real per-patch linear op (see QWEN_VIT_PATCH_EMBED_
        # PARAMS above), not a free lookup -- runs once (no x24 depth
        # multiplier) on the same vit_tokens raw patches.
        vision += 2 * QWEN_VIT_PATCH_EMBED_PARAMS * vit_tokens
        # ViT's own O(window^2) attention -- see _qwen_vit_attn_flops for why
        # this is windowed per (scale, cube), not one O(vit_tokens^2) term.
        grid_t = max(num_frames // 2, 1)
        vision += _qwen_vit_attn_flops(pruner, prefill_vis, grid_t, coarse_grid)
        # Real 2-layer merger MLP (see QWEN_MERGER_HIDDEN above) -- NOT a
        # single Linear(1024, 2560); this is ~10.4x the naive single-layer
        # 1024->2560 approximation the "qwen"/TRIM branches below use.
        projector = (
            2 * QWEN_MERGER_HIDDEN * QWEN_MERGER_HIDDEN  # linear_fc1: 4096->4096
            + 2 * QWEN_MERGER_HIDDEN * QWEN_MERGER_OUT  # linear_fc2: 4096->2560
        ) * prefill_vis
        llm_linear = 2 * QWEN3_5_4B.linear_total * seq_len
        attn_full = (
            2
            * QWEN3_5_4B.n_full_attn
            * QWEN3_5_4B.n_q
            * QWEN3_5_4B.d_h
            * seq_len
            * seq_len
        )
        attn_lin = (
            2 * QWEN3_5_4B.n_linear_attn * QWEN3_5_4B.n_q * QWEN3_5_4B.d_h * seq_len
        )
        attention = attn_full + attn_lin
        dycoke_overhead = 0
    elif method.startswith("qwen"):
        if "maxpix" in method:
            # smart_resize(720, 1280, max_pixels=147456) → 288x512, factor 16/2=32 → 9×16
            vit_tokens = (288 // 16) * (512 // 16) * (num_frames // 2)
        else:
            vit_tokens = (720 // 16) * (1280 // 16) * (num_frames // 2)
        vision = 2 * QWEN_VIT_PARAMS * vit_tokens
        projector = 2 * QWEN_PROJ_IN * QWEN_PROJ_OUT * prefill_vis
        llm_linear = 2 * QWEN3_5_4B.linear_total * seq_len
        attn_full = (
            2
            * QWEN3_5_4B.n_full_attn
            * QWEN3_5_4B.n_q
            * QWEN3_5_4B.d_h
            * seq_len
            * seq_len
        )
        attn_lin = (
            2 * QWEN3_5_4B.n_linear_attn * QWEN3_5_4B.n_q * QWEN3_5_4B.d_h * seq_len
        )
        attention = attn_full + attn_lin
        dycoke_overhead = 0
    elif method.startswith("trim"):
        # LLaVA-1.5-7B (Vicuna-7B + CLIP-ViT-L/14).
        vit_tokens = CLIP_L_TOKENS_PER_FRAME * num_frames
        vision = 2 * CLIP_L_PARAMS * vit_tokens
        projector = 2 * TRIM_PROJ_IN * TRIM_PROJ_OUT * prefill_vis
        llm_linear = 2 * VICUNA_7B.linear_total * seq_len
        attention = (
            2
            * VICUNA_7B.n_full_attn
            * VICUNA_7B.n_q
            * VICUNA_7B.d_h
            * seq_len
            * seq_len
        )
        dycoke_overhead = 0
    else:
        # LLaVA-OV (baseline or DyCoke).
        vit_tokens = SIGLIP_TOKENS_PER_FRAME * num_frames
        vision = 2 * SIGLIP_PARAMS * vit_tokens
        projector = 4 * LLAVA_PROJ_IN * LLAVA_PROJ_OUT * prefill_vis
        llm_linear = 2 * QWEN2_7B.linear_total * seq_len
        attention = (
            2 * QWEN2_7B.n_full_attn * QWEN2_7B.n_q * QWEN2_7B.d_h * seq_len * seq_len
        )
        # DyCoke TTM pairwise cosine-similarity overhead.
        dycoke_overhead = (
            2 * prefill_vis * prefill_vis * QWEN2_7B.d if method == "dycoke" else 0
        )

    return FlopsBreakdown(
        vision=vision,
        projector=projector,
        llm_linear=llm_linear,
        attention=attention,
        dycoke_overhead=dycoke_overhead,
        prefill_visual_tokens=prefill_vis,
    )


def paper_convention_tflops(
    method: str, prefill_visual_tokens: int, text_tokens: int = TEXT_TOKENS_DEFAULT
) -> float:
    """DyCoke paper's headline FLOPs convention: LLM linear MACs only, in TF.

    Use the arch that matches the method's backbone.
    """
    if method.startswith("qwen"):
        arch = QWEN3_5_4B
    elif method.startswith("trim"):
        arch = VICUNA_7B
    else:
        arch = QWEN2_7B
    return arch.linear_total * (prefill_visual_tokens + text_tokens) / 1e12


# --- M1.4.0 pruner-decision FLOPs (separate from the downstream Qwen
# backbone compute_flops() accounts for) ---------------------------------

# SigLIP-so400m TEXT tower, run once per sample (cached -- depends only on
# the prompt, not frame count). Measured param count from M1.5's
# _count_qf_params.py (exprs/M1.5_pruner_perf/REPORT.md §1a); same
# siglip_text_id as the deployed M1.4.0 qformer checkpoint, so directly
# reusable even though M1.5's *vision* side used a different backbone
# (Qwen3.5's own vision blocks, not SigLIP2).
SIGLIP_SO400M_TEXT_PARAMS = 449.7e6

# QFormer cross-attention head + score MLP: the M18Scorer "scorer" module
# (Q-Former + score head + patch-self-attn) of the deployed M1.4.0 checkpoint.
# Counted directly from the checkpoint state dict (m18_pruner/siglip2-8-pa-v8:
# 8 qformer layers, K=16 learned queries, WITH patch-self-attn) -- the "scorer"
# sub-dict sums to 166.58M params. The no-PSA twin (siglip2-8-v8) is 147.67M;
# PSA adds ~18.9M (the extra patch-self-attention blocks). The crude
# 2*P*queries head estimate below folds PSA in through this larger P (it doesn't
# model PSA's separate patch-attention token length). (The old 35.7M was a
# stand-in from M1.5's much smaller, randomly-initialised QFormerScorer.)
QFORMER_HEAD_PARAMS = 166.6e6
NUM_LEARNED_QUERIES = 16  # siglip2-8-pa-v8 (v8 qformer head, PSA on)

# nvidia/AutoGaze: 3.26M-param hybrid model (a shallow Conv3d vision tower
# + a 4-layer Llama-style temporal gaze decoder over max_num_frames=16
# frames per tile-position -- NOT a plain per-image transformer, so the
# "2*params*tokens" shortcut used elsewhere in this module badly
# UNDERESTIMATES it (conv FLOPs scale with output spatial/temporal extent,
# not just param count). Measured directly instead, via
# torch.utils.flop_counter.FlopCounterMode around one real forward call
# (mb=1 tile x max_t=16 frames, nvidia/AutoGaze, bfloat16, H200):
#   total FLOPs = 4.4565e10 for 1 tile x 16 frames -> 2.7853e9 FLOPs per
#   (tile, frame) -- ~427x higher than the naive 2*3.26e6 param-based
#   guess this replaced. The daemon always chunks grid_t leaders into
#   exact multiples of max_t=16 for M1.4.0's frame counts (128, 512), so
#   linear-per-frame scaling from this one measurement is exact, not an
#   extrapolation.
AUTOGAZE_FLOPS_PER_TILE_FRAME = 2.7853e9
AUTOGAZE_TILE_FINEST_GRID = 14  # matches multires/geom.py's FINEST_GRID


def pruner_flops(pruner: str, num_frames: int, gh: int, gw: int) -> float:
    """Estimate the PRUNER's own forward-pass FLOPs for one sample.

    This is separate from (and additional to) `compute_flops`'s Qwen
    backbone accounting -- the pruning decision itself costs compute too,
    and is otherwise invisible in a FLOPs view built only around the
    downstream LLM.

    Args:
        pruner: "qformer" (M1.4.0's Siglip2TilePruner) or "autogaze"
            (nvidia/AutoGaze daemon). Any other value (e.g. "none" for
            vanilla/vanilla_mr, which make no pruning decision) -> 0.
        num_frames: input video frame count; grid_t = num_frames // 2 cubes.
            NOTE: this FLOPs model assumes the legacy leader-only path (grid_t
            cube-leader frames scored). The correct project-wide default
            score_every_frame=True scores BOTH frames of each cube (2*grid_t),
            roughly doubling the pruner vision FLOPs -- adjust if you need to
            model every-frame scoring.
        gh, gw: the Qwen merged-grid dims (grid_h//2, grid_w//2) at the
            cell's decode resolution. Both pruners tile the FULL frame at
            full decode resolution (qformer: 256px windows; AutoGaze:
            448px = 14-merged-group windows), so tile count -- and hence
            vision-tower tokens -- scales with resolution for both, not a
            fixed per-tile constant.

    Returns:
        Total pruner FLOPs (2x MACs) for one sample, absolute units.
    """
    grid_t = num_frames // 2
    if pruner == "qformer":
        # Vision: NOT a single downscaled 256x256 image -- siglip2_tile.py
        # resizes each cube-leader frame to Qwen's full smart-resized
        # decode dims, right/bottom-pads to a multiple of 256, and tiles
        # into 256x256 windows (see that module's docstring, steps 1-4).
        # gh/gw are merged-grid dims (32px/group); recover the pixel
        # resolution via *32, matching qformer's own _smart_resize_frame_
        # dims (grid_h_raw*16 == gh*32, since 1 merged group = 2 raw
        # patches * 16px). Each 256px tile is 8x8=64 SigLIP2 patches.
        h_px, w_px = gh * 32, gw * 32
        n_tiles = -(-h_px // 256) * -(-w_px // 256)  # ceil division per side
        vis_tok_per_frame = 64 * n_tiles
        # Each 256px tile is its own independent 64-token attention
        # context (not concatenated across tiles or frames), so the
        # O(S^2) attention term scales linearly in (n_tiles * grid_t),
        # not quadratically in the full per-frame token count.
        vis_linear = (
            2 * SIGLIP2_BASE_VISION_TRUNC8.linear_total * (vis_tok_per_frame * grid_t)
        )
        vis_attn = (
            2
            * SIGLIP2_BASE_VISION_TRUNC8.n_full_attn
            * SIGLIP2_BASE_VISION_TRUNC8.n_q
            * SIGLIP2_BASE_VISION_TRUNC8.d_h
            * 64
            * 64
            * (n_tiles * grid_t)
        )
        vision = vis_linear + vis_attn
        # Text: crude 2*params*tokens estimate, run ONCE per sample.
        text = 2 * SIGLIP_SO400M_TEXT_PARAMS * TEXT_TOKENS_DEFAULT
        # QFormer head: crude 2*params*queries estimate, scaled by the
        # same per-frame tile count as a proxy for "more visual content
        # to cross-attend" -- approximate (a clean 2*P*S estimate doesn't
        # separately model cross-attention KV length), but far better
        # than ignoring resolution entirely.
        head = 2 * QFORMER_HEAD_PARAMS * NUM_LEARNED_QUERIES * grid_t * n_tiles
        return vision + text + head
    if pruner == "autogaze":
        # Measured FLOPs/(tile,frame) (see AUTOGAZE_FLOPS_PER_TILE_FRAME)
        # x nth*ntw 224px tiles/frame x grid_t leader frames.
        nth = -(-gh // AUTOGAZE_TILE_FINEST_GRID)  # ceil division
        ntw = -(-gw // AUTOGAZE_TILE_FINEST_GRID)
        tiles = nth * ntw * grid_t
        return AUTOGAZE_FLOPS_PER_TILE_FRAME * tiles
    return 0.0
