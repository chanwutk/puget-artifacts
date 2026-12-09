# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Typed, experiment-local configuration for M2.4.2 direct-pruner RLOO.

M2.4.2 is deliberately narrower than M2.4.1: it has one direct Bernoulli
policy, one convex accuracy/pruning reward, and one raw joint-log-probability
reduction.  Keeping those choices explicit in the configuration makes a saved
run self-describing without carrying the retired threshold-policy branches.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

# Head-aware default for ``score_every_frame``: single-frame heads (v8) score every
# cube frame (True); native 2-frame heads (v11..v17) ignore the flag. Torch-free.
from stove.pruner_heads import derive_score_every_frame

# The ONE geometry resolver (v6): training, validation and benchmark all round
# through ``stove.video_geometry`` so a policy change cannot land on one stage
# only. Torch-free, so this module stays login-node importable.
from stove.video_geometry import ceil32_target

# Frozen backbone used by the direct-pruner experiment.
DEFAULT_MODEL_ID: str = "Qwen/Qwen3.5-4B"

# Legacy-compatible defaults and fixed distributed protocol constants. New
# sweeps pass experiment axes explicitly rather than changing these defaults,
# so already-submitted scripts retain their original behavior.
DEFAULT_GROUP_SIZE: int = 8
DEFAULT_ENTROPY_COEF: float = 1e-3
DEFAULT_EPOCHS: int = 5
DEFAULT_LEARNING_RATE: float = 1e-5
DEFAULT_LEAKY_ALPHA: float = 0.1
DEFAULT_LEAKY_BETA: float = 0.1
DEFAULT_WEIGHT_DECAY: float = 0.0
DEFAULT_WARMUP_FRACTION: float = 0.03
DEFAULT_GRADIENT_CLIP: float = 1.0
DEFAULT_WORLD_SIZE: int = 8
DEFAULT_GLOBAL_BATCH_SIZE: int = 8
DEFAULT_NUM_WORKERS: int = 1
DEFAULT_PREFETCH_FACTOR: int = 1
DEFAULT_MAX_ANSWER_TOKENS: int = 256
DEFAULT_ANSWER_PROJECTION_CHUNK_ROWS: int = 16

# v2 KL-distillation reward defaults. ``KL_TOP_K`` slices the cached top-1024
# teacher support; ``KL_TEMP`` is the distillation temperature applied to both
# sides before the top-k forward KL; ``KL_REWARD_TEMP`` shapes ``exp(-KL/tau)``
# (1.0 is a no-op). Scorer-input axes default to the v1 (gold) behavior so
# ``reward_mode=gold`` runs stay byte-identical.
DEFAULT_KL_TOP_K: int = 1024
DEFAULT_KL_TEMP: float = 1.0
DEFAULT_KL_REWARD_TEMP: float = 1.0
DEFAULT_FRAME_POOL: str = "max"
DEFAULT_TEXT_WINDOW_POLICY: str = "truncate"
# ``score_every_frame`` has no fixed default constant on purpose: an omitted value
# is a ``None`` sentinel resolved per head version via
# ``stove.pruner_heads.derive_score_every_frame`` (v8 -> True, native 2-frame heads
# -> False), so no caller can silently inherit the old leader-only False.
DEFAULT_QFORMER_VERSION: str = "v8"

# M4.1 is a separate clean-pruner family, not another M1.8 Q-Former version.
# These constants retain the first native-NaFlex export/runtime recipe for
# schema-11 compatibility while schema 12 authenticates the broader route and
# position ablation. Keeping them torch-free preserves this module's login-node
# import contract.
M41_NAFLEX_EXPECTED_CONTRACT_SHA256: str = (
    "e4e0266dec57ba0f86ebb9293c1dae7b5278426ef89b72f6522c118677b3dbb7"
)
M41_NAFLEX_GEOMETRY_CONTRACT: str = "gpu_stretch256_half_v2"
M41_NAFLEX_HEAD_SCOPE: str = "head"
M41_NAFLEX_FRAME_POOL: str = "mean"
# Route and position are authenticated separately from the export digest for the
# M4.1 ablation sweep.  ``None`` remains the TrainConfig sentinel for the one
# legacy NaFlex/pretrained export above, whose schema-11 contract predates these
# fields; every new cell passes both values explicitly and receives schema 12.
M41_DEFAULT_EXPECTED_ROUTE: str = "naflex"
M41_DEFAULT_EXPECTED_VISION_POSITION_MODE: str = "pretrained"
_ALLOWED_M41_ROUTES: tuple[str, ...] = ("patch32", "naflex_128", "naflex")
_ALLOWED_M41_VISION_POSITION_MODES: tuple[str, ...] = (
    "pretrained",
    "none",
    "global",
)

# Frozen M2.4 MCQA evaluation identity.  M4.1 validation summaries and the
# benchmark barrier use these values to distinguish the complete held-out split
# from a bounded smoke (or from a regenerated/different split with the same row
# count).  The digest is the canonical ``_scratch/split_manifest.json`` produced
# by ``dataprep/build_split.py`` with the experiment's frozen seed.
M242_MCQA_SPLIT_SHA256: str = (
    "2941e63faa3c3004e1e940c0c8a46a0cbe18993d20f1506b31f88b34ec7289d6"
)
M242_MCQA_VALIDATION_ROWS: int = 536
M41_VALIDATION_PROTOCOL_SCHEMA: str = "m2.4-m41-validation-protocol-v1"

# Cross-cube temporal window + C2 iteration defaults for the v14/v15/v16 scorers.
# These mirror the ``stove.m18_scorer`` constants (``TEMPORAL_W_PAST`` /
# ``TEMPORAL_W_FUTURE`` / ``C2_NUM_ITERS``); duplicated here as plain ints so this
# config module stays login-node importable (no torch-dependent scorer import).
# Inert for non-temporal versions (v8..v13): the runtime scorer ignores them, but
# the M18Scorer arch-compat guard checks them against the checkpoint for
# v14/v15/v16, so the M2.4 config must carry the checkpoint's recorded window
# (e.g. the re-converted ``converted_w4`` ckpts record ``temporal_w_past=4``).
DEFAULT_TEMPORAL_W_PAST: int = 4
DEFAULT_TEMPORAL_W_FUTURE: int = 0
DEFAULT_C2_NUM_ITERS: int = 8

# v3 product-of-probabilities reward default. ``REWARD_GAMMA`` balances the
# multiplicative accuracy/budget tradeoff ``acc**(2*gamma) * budget**(2*(1-gamma))``;
# 0.5 is exactly ``acc * budget``. The default reward stays the v1 convex
# prune-ratio form, so v1/v2 runs remain byte-identical.
DEFAULT_REWARD_GAMMA: float = 0.5

# v4 regulated-accuracy transform defaults. The transform reshapes the accuracy
# reward component ``acc -> acc * (lift * m(acc) + (1 - lift))`` where ``m`` is a
# smoothstep (or sigmoid) gate around ``reg_drop_point`` and ``lift`` ramps
# linearly ``lift_start -> lift_end`` over the whole run. ``lift_end = 0.95``
# (not 1.0) leaves a leaky 5% floor so a fully-below-drop-point rollout still
# gets ``0.05*acc`` (a live gradient + budget signal) instead of a hard zero.
# Defaults are inert: ``acc_transform=none`` ignores every field below, so
# existing runs are byte-identical.
DEFAULT_REG_DROP_POINT: float = 0.95
DEFAULT_REG_SMOOTHNESS: float = 0.1
DEFAULT_REG_SHARPNESS: float = 100.0
DEFAULT_LIFT_START: float = 0.0
DEFAULT_LIFT_END: float = 0.95

# --- v6 defaults. Every one of these reproduces v5 behavior, so adding them
# changes no existing run; v6 opts in explicitly (PLAN_v6.md 5.2). ---
# Minimum frames a duration-derived decode may produce. 2 is one Qwen temporal
# cube -- the v5 behavior. v6 raises it to 64.
DEFAULT_FRAME_FLOOR: int = 2
# How the scorer covers a frame whose side is not a whole number of 256 px tiles.
# "overlap" is what v5 ran (and the only thing training could express); v6 uses
# "stretch" because nearest32 sides are multiples of 32, not 256. Mirrors
# ``m242.models.DEFAULT_TILE_FIT`` as a plain string (that module pulls torch;
# this one must stay login-node importable).
DEFAULT_TILE_FIT: str = "overlap"
# Per-chunk SigLIP text budget for the scorer prompt. 252 == 4 x 63 content
# tokens, which is what v5 trained and deployed under. Deliberately a literal
# rather than an import from ``stove.m18_scorer`` (or the twin
# ``m242.models.DEFAULT_TEXT_CHUNK_MAX_CONTENT_TOKENS``): those pull torch, and
# this config must stay login-node importable and free of an import-order
# dependency on the scorer's own HARD limit, which v6 raises separately.
DEFAULT_TEXT_CHUNK_MAX_CONTENT: int = 252
# Coarse whole-frame tokens per 256 px tile side. 0 == finest-only (v5).
DEFAULT_COARSE_M: int = 0


class DataMode(StrEnum):
    """Training-data families included in a run."""

    MCQA_ONLY = "mcqa_only"
    MIXED = "mixed"


class AnswerScoringMode(StrEnum):
    """Verifier reductions supported for reference-answer likelihoods."""

    FIRST_TOKEN = "first_token"
    SEQUENCE_MEAN = "sequence_mean"
    # v2: truncated top-k forward KL against the precomputed full-video teacher.
    # The verifier teacher-forces the teacher's own generated answer tokens and
    # returns ``exp(-KL)`` as the answer reward component (see verifier.py).
    KL_TOPK = "kl_topk"


class RewardMode(StrEnum):
    """Accuracy-reward source for the convex M2.4 reward.

    ``GOLD`` is the original M2.4.2 behavior (frozen-Qwen probability of the
    dataset gold MCQA letter). ``KL`` is the v2 distillation reward: the pruned
    student's ``exp(-KL)`` agreement with the precomputed full-video teacher's
    answer-token distribution. The convex combination in ``reward_values`` is
    identical either way; only the ``answer_score`` source changes.
    """

    GOLD = "gold"
    KL = "kl"


class BudgetKind(StrEnum):
    """Budget-reward definition for the M2.4 reward.

    ``PRUNE_RATIO`` is the v1 count-based budget ``1 - keep_ratio``. ``PROB`` is
    the v3 confidence-weighted budget ``sum_{dropped}(1 - sigmoid(logit)) / N``
    over all ``N`` merge-groups (one-sided -- only dropped groups contribute);
    it reduces to ``PRUNE_RATIO`` as the dropped-group scores go to zero.
    """

    PRUNE_RATIO = "prune_ratio"
    PROB = "prob"


class RewardCombine(StrEnum):
    """How the accuracy and budget terms combine into one reward.

    ``CONVEX`` is the v1 additive tradeoff ``(1 - lambda)*acc + lambda*budget``.
    ``PRODUCT`` is the v3 multiplicative form
    ``acc**(2*gamma) * budget**(2*(1-gamma))`` (``gamma=0.5`` -> ``acc*budget``);
    it gates the budget on accuracy, since a wrong answer (``acc~0``) zeroes the
    whole reward.  ``LOG_BARRIER`` is the log-accuracy form
    ``-budget * log(1 - acc + epsilon)``: the budget scales (and gates) a
    logarithmic barrier that rewards accuracy increasingly steeply as it
    approaches one.
    """

    CONVEX = "convex"
    PRODUCT = "product"
    LOG_BARRIER = "log_barrier"


class AccTransform(StrEnum):
    """Optional transform applied to the accuracy reward component ``acc``.

    ``NONE`` passes ``acc`` through unchanged (default; reproduces the
    untransformed reward). ``SMOOTHSTEP`` and ``SIGMOID`` apply a
    ``lift``-scheduled regulation ``R = acc * (lift * m(acc) + (1 - lift))`` that
    penalizes accuracy below ``reg_drop_point``:

    * ``SMOOTHSTEP`` -- a cubic Hermite gate over ``[drop_point - smoothness,
      drop_point]`` (compact support: ``m == 1`` at/above ``drop_point``, ``m ==
      0`` a full ``smoothness`` below it).
    * ``SIGMOID`` -- a logistic gate ``sigmoid(reg_sharpness * (acc -
      drop_point))`` centered at ``drop_point``.

    Both are monotonic increasing in ``acc`` (never invert the accuracy
    ordering), yield ``R <= acc <= 1``, and at ``lift == 1`` leave ``acc >=
    drop_point`` unpenalized (``R = acc``).
    """

    NONE = "none"
    SMOOTHSTEP = "smoothstep"
    SIGMOID = "sigmoid"


class DistillRowFilter(StrEnum):
    """Which teacher-cache rows the KL training set keeps.

    ``ALL`` distills every row (behavior-preservation, matches the full model
    even where it is wrong). ``TEACHER_CORRECT`` keeps only rows whose cached
    ``teacher_correct`` is true, so the accuracy signal stays anchored to gold.
    Applied as a post-split subset so the manifest count/digest contract is
    untouched.
    """

    ALL = "all"
    TEACHER_CORRECT = "teacher_correct"


# Allowed scorer-input reductions, validated as plain strings so this
# login-node-importable config module never pulls the torch-dependent pruner.
# Mirror ``Siglip2TilePruner`` / ``tile_geom.FramePool`` / ``SiglipTextWindowPolicy``.
_ALLOWED_FRAME_POOLS: tuple[str, ...] = ("max", "mean", "max_mean")
_ALLOWED_TEXT_WINDOW_POLICIES: tuple[str, ...] = (
    "truncate",
    "chunk64",
    "chunk64_stride32",
)
# v6 tile-fit policies, mirroring ``eval.models.multires.tile_geom``. Plain
# strings for the same login-node-importability reason as the tuples above.
_ALLOWED_TILE_FITS: tuple[str, ...] = ("overlap", "stretch")
# M1.8 scorer head versions M2.4 can select: v8 (single-frame) plus the
# cube-native two-frame heads -- v11/v12 (late fusion, ScoreHead2) and v13 (early
# fusion, LinearFrameMerge). Validated as plain strings so this module stays
# login-node importable (no torch-dependent pruner import).
_ALLOWED_QFORMER_VERSIONS: tuple[str, ...] = (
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


class GeometryMode(StrEnum):
    """Supported video-resize policies.

    ``NATIVE32`` (v5) keeps each video at its own native resolution, rounding
    each side UP to the next multiple of 32. It differs from ``ROUND256`` in both
    granularity and direction: round256 snaps to the NEAREST 256 (so it can
    downscale, and it carries a 1080p -> 1792x1024 special case), whereas
    native32 never shrinks a source. Non-256-multiple sides are fine -- the
    overlap-crop tiler shifts the last tile onto real pixels and the stitch
    averages the overlap.

    ``CEIL32`` and ``NATIVE32`` are the SAME policy (round each side UP to a
    multiple of 32); ``CEIL32`` is the ``stove.video_geometry`` spelling that v6
    standardizes on, and ``NATIVE32`` is kept as the legacy spelling so v5
    checkpoints, stamped contracts and generated SLURM scripts still load. Both
    resolve through :func:`native32_target` -> ``stove.video_geometry.ceil32_target``,
    so they cannot drift apart.

    ``NEAREST32`` (v6) rounds each side to the NEAREST multiple of 32 using
    Python's ``round`` (banker's, half-to-even). That is exactly Qwen's own
    ``smart_resize`` when the pixel budget is not binding
    (``transformers/models/qwen3_vl/video_processing_qwen3_vl.py:50-51``:
    ``round(dim / factor) * factor`` with ``factor = patch_size(16) *
    merge_size(2) = 32``), so the frozen backbone runs in its pretraining regime.
    Consequence worth knowing before reading any v5-vs-v6 delta: 720 / 32 = 22.5
    is a banker's tie, so 720p SHRINKS to 704 and loses a merged-group row --
    about 4.5% fewer tokens per cube on the ~86% of VideoMME stored at 1280x720.
    """

    EXACT = "exact"
    ROUND256 = "round256"
    NATIVE32 = "native32"
    CEIL32 = "ceil32"
    NEAREST32 = "nearest32"


class PruneMode(StrEnum):
    """How a sampled keep-mask is applied to the verifier's visual tokens.

    ``SUPPRESS`` (v4) keeps every visual placeholder and scales it by the Leaky3
    amplitude, so a "dropped" group still reaches Qwen at ``alpha * p``.
    ``DROP`` (v5) physically removes rejected groups before the ViT, which is
    what evaluation does -- ``eval``'s ``prune`` returns a bool mask and the
    tokens are gone.

    The distinction is not cosmetic. Under SUPPRESS at ~20% keep, roughly 80% of
    tokens still reach the model at ~10% amplitude, so the policy is optimized
    with strictly more information than it is evaluated with, biasing it toward
    over-dropping. DROP removes that train/eval mismatch.
    """

    SUPPRESS = "suppress"
    DROP = "drop"


class PolicyFamily(StrEnum):
    """Policy families retained by the direct-only M2.4.2 protocol."""

    DIRECT = "direct"


class RewardObjective(StrEnum):
    """Reward objectives retained by the direct-only M2.4.2 protocol."""

    TRADEOFF = "tradeoff"


class LogProbabilityReduction(StrEnum):
    """Ways to reduce per-action Bernoulli log-probabilities."""

    RAW_SUM = "raw_sum"


class FreezeLevel(StrEnum):
    """Which pruner units a training stage unfreezes (M2.4 staged unfreeze).

    Selects the :class:`training.freeze.freeze_spec.FreezeSpec` built in
    ``m242.models.build_models``; kept as a plain string enum so this config
    module stays login-node importable (``FreezeSpec`` pulls torch).

    * ``QFORMER`` (default) -- the historical M2.4 regime: score head + Q-Former
      backbone + ``text_proj`` bridge (plus the v13+/v15/v16 cube/temporal
      submodules, a no-op for versions that lack them). v8/v11 cells therefore
      stay byte-identical, and it is Stage-2 of the v15/v16 staged unfreeze.
    * ``TEMPORAL_ONLY`` -- trains ONLY the cube/temporal submodules (v13+
      ``merge``, v15 ``redundancy``, v16 ``temporal``) on an otherwise frozen
      scorer: Stage-1 of the v15/v16 staged unfreeze (warm-started from the
      re-converted window-4 checkpoint).
    """

    QFORMER = "qformer"
    TEMPORAL_ONLY = "temporal_only"


class PrunerBackend(StrEnum):
    """Trainable scorer families supported by M2.4.

    ``M18`` preserves the historical tiled SigLIP2/Q-Former policy.
    ``M41_NAFLEX`` selects the clean M4.1 policy family (Patch32 tiled, NaFlex
    tiled, or NaFlex whole-frame) and carries its own authenticated export,
    route, position, geometry, pooling, and checkpoint contracts rather than
    pretending to be an M1.8 head version.
    """

    M18 = "m18"
    M41_NAFLEX = "m41_naflex"


@dataclass(frozen=True)
class GeometryConfig:
    """Video geometry shared by the scorer and frozen backbone.

    ``ROUND256`` derives the actual height and width from each source video;
    ``height`` and ``width`` are therefore only the fixed target in ``EXACT``
    mode.  Frame count remains explicit in both modes and intentionally accepts
    512-frame runs.

    Attributes:
        mode (GeometryMode): Fixed-size or aspect-preserving round256 resize.
        num_frames (int): Uniformly sampled frames per video. In ``fps`` mode
            this is the CAP, not the exact count.
        height (int): Exact-mode decoded frame height.
        width (int): Exact-mode decoded frame width.
        fps (float | None): v5 duration-derived sampling rate. ``None`` keeps a
            fixed ``num_frames`` for every video (the v4 behavior).
        frame_floor (int): v6 minimum frames a duration-derived decode may
            produce, in ``[2, num_frames]`` and even. Only meaningful in ``fps``
            mode. Defaults to ``DEFAULT_FRAME_FLOOR`` (2), which is exactly the
            v5 behavior; v6 runs pass 64.
    """

    mode: GeometryMode = GeometryMode.EXACT
    num_frames: int = 128
    height: int = 512
    width: int = 512
    # --- v5: duration-derived frame counts ---------------------------------
    # ``fps=None`` keeps the fixed ``num_frames`` for every video (the v4 path).
    # When set, each video decodes ``frames_at_fps(duration, fps, num_frames)``
    # instead, so ``num_frames`` becomes the CAP rather than the exact count.
    fps: float | None = None
    # --- v6: frame floor ----------------------------------------------------
    # Lives on GeometryConfig rather than TrainConfig so it travels with the
    # geometry (sampler cost estimate, per-row frame counts, stamped contract)
    # instead of having to be threaded separately into each of them.
    frame_floor: int = DEFAULT_FRAME_FLOOR

    def __post_init__(self) -> None:
        """Normalize the resize mode and validate geometry invariants.

        Returns:
            None.
        """
        normalized_mode: GeometryMode = GeometryMode(self.mode)
        object.__setattr__(self, "mode", normalized_mode)
        self.validate()

    @property
    def frame_counts(self) -> tuple[int, ...]:
        """Expose the single frame count in shared-loader tuple form.

        Returns:
            tuple[int, ...]: One-element frame-count tuple.
        """
        return (self.num_frames,)

    def validate(self) -> None:
        """Validate frame count and resize dimensions.

        Returns:
            None.

        Raises:
            ValueError: If frames or dimensions are non-positive, the frame floor
                is not an even count within ``[2, num_frames]``, or exact-mode
                dimensions are not multiples of 256.
        """
        if self.num_frames <= 0:
            raise ValueError("num_frames must be positive")
        if self.num_frames % 2 != 0:
            # Qwen pairs consecutive frames into temporal cubes, so an odd count
            # would leave a half cube. In fps mode this is the cap, and
            # ``frames_at_fps`` floors derived counts to even for the same reason.
            raise ValueError("num_frames must be even (Qwen pairs frames into cubes)")
        if self.fps is not None and (not math.isfinite(self.fps) or self.fps <= 0.0):
            raise ValueError("fps must be finite and positive when set")
        # The floor shares the cube constraint with ``num_frames`` and can never
        # exceed the cap -- a floor above the cap has no satisfiable value, so it
        # is a misconfiguration rather than a clamp to apply silently.
        if self.frame_floor <= 0 or self.frame_floor % 2 != 0:
            raise ValueError(
                "frame_floor must be positive and even (Qwen pairs frames into "
                f"cubes); got {self.frame_floor}"
            )
        if self.frame_floor > self.num_frames:
            raise ValueError(
                f"frame_floor {self.frame_floor} must not exceed num_frames "
                f"(the cap) {self.num_frames}"
            )
        if self.height <= 0 or self.width <= 0:
            raise ValueError("height and width must be positive")
        if self.mode == GeometryMode.EXACT and (
            self.height % 256 != 0 or self.width % 256 != 0
        ):
            raise ValueError("exact height and width must be divisible by 256")


def native32_target(native_height: int, native_width: int) -> tuple[int, int]:
    """Per-video ``NATIVE32`` / ``CEIL32`` dims: each side rounded UP to a /32 multiple.

    32 px is one Qwen merged group (patch 16 x merge 2), so a /32 target maps 1:1
    onto the merged-group grid the pruner scores. Rounding UP means a source is
    never downscaled -- unlike :func:`round256_target`, which snaps to the
    nearest 256 and can shrink, or ``GeometryMode.NEAREST32``, which rounds to
    the nearest /32 and therefore can.

    The result is deliberately NOT forced to a multiple of 256: the SigLIP tiler
    handles non-256 sides either by shifting the last tile per axis onto real
    pixels and averaging the overlap (``tile_fit="overlap"``) or by resizing to
    exact tiling and resampling the logits back (``tile_fit="stretch"``), so no
    padding is introduced.

    This is a thin adapter over ``stove.video_geometry.ceil32_target`` -- v6's
    whole point is ONE geometry resolver shared by training, validation and the
    benchmark. Only two things are local: the name (v5 checkpoints, contracts and
    generated scripts still say "native32") and the AXIS ORDER -- the shared
    helper returns ``(h, w)`` and this returns ``(w, h)``.

    Args:
        native_height (int): Source frame height.
        native_width (int): Source frame width.

    Returns:
        tuple[int, int]: ``(target_width, target_height)`` -- width first, matching
        :func:`round256_target`'s convention.

    Raises:
        ValueError: If either source dimension is not positive.
    """
    target_h: int
    target_w: int
    target_h, target_w = ceil32_target(native_height, native_width)
    return target_w, target_h


def frames_at_fps(
    duration_s: float, fps: float, cap: int, floor: int = DEFAULT_FRAME_FLOOR
) -> int:
    """Frames to decode for one video under the v5/v6 duration-derived policy.

    ``floor(duration * fps)``, clamped into ``[floor, cap]`` and floored to an
    even count. Frames beyond the cap are not dropped -- the caller samples
    ``cap`` frames uniformly across the whole video, so long videos lose temporal
    density rather than their tail.

    Evenness is required because Qwen pairs consecutive frames into temporal
    cubes; an odd count would leave a half cube. ``floor`` (and hence ``cap``) is
    therefore required to be even as well, so the clamp cannot reintroduce an odd
    count.

    The default floor of 2 is the v5 behavior: keep a single cube for very short
    clips (the shortest training video is 8 s, but a sub-1 s clip would otherwise
    round to 0). **v6 uses ``floor=64``** because at 1 fps a short clip is
    starved -- an 8 s clip yields 8 frames / 4 cubes, and the budget policy has
    almost nothing left to decide. Nothing is padded or duplicated: a clip below
    the floor is genuinely sampled at a higher effective fps (``floor /
    duration``, e.g. 8 fps for an 8 s clip at floor 64), which is a real
    resampling of real pixels rather than repeated frames.

    Args:
        duration_s (float): Video duration in seconds.
        fps (float): Target sampling rate.
        cap (int): Maximum frames (``GeometryConfig.num_frames`` in fps mode).
        floor (int): Minimum frames; even and within ``[2, cap]``. Defaults to
            ``DEFAULT_FRAME_FLOOR`` (2), reproducing v5 exactly.

    Returns:
        int: Even frame count in ``[floor, cap]``.

    Raises:
        ValueError: If ``fps`` is not positive, ``cap`` is below 2, ``floor`` is
            odd / below 2 / above ``cap``, or ``duration_s`` is negative or not
            finite.
    """
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError("fps must be finite and positive")
    if cap < 2:
        raise ValueError("cap must be at least 2 (one Qwen temporal cube)")
    if floor % 2 != 0:
        raise ValueError(
            f"floor must be even (Qwen pairs frames into cubes); got {floor}"
        )
    if floor < 2:
        raise ValueError(
            f"floor must be at least 2 (one Qwen temporal cube); got {floor}"
        )
    if floor > cap:
        raise ValueError(f"floor {floor} must not exceed cap {cap}")
    if not math.isfinite(duration_s) or duration_s < 0.0:
        raise ValueError("duration_s must be finite and non-negative")
    requested: int = int(math.floor(duration_s * fps))
    bounded: int = min(requested, cap)
    even: int = bounded - (bounded % 2)
    # Both operands are even and <= cap, so the result is too.
    return max(floor, even)


@dataclass(frozen=True)
class ContextFootprint:
    """Analytic storage estimate for one canonical video context.

    Attributes:
        visual_tokens (int): Qwen merge-group tokens before text.
        raw_patches (int): Qwen pre-merge patches with width 1536.
        pixel_values_bytes (int): Bf16 processor tensor bytes per context.
        pruner_frames_bytes (int): Uint8 canonical-frame bytes per context.
        resident_host_bytes (int): Active plus prefetched host bytes per rank.
    """

    visual_tokens: int
    raw_patches: int
    pixel_values_bytes: int
    pruner_frames_bytes: int
    resident_host_bytes: int


def estimate_context_footprint(
    geometry: GeometryConfig,
    *,
    canonical_height: int | None = None,
    canonical_width: int | None = None,
    resident_contexts: int = 2,
) -> ContextFootprint:
    """Estimate Qwen tokens and uncompressed loader storage for one context.

    Qwen3.5 combines two frames temporally and 2x2 spatial patches after a
    16-pixel patch embed, so one visual token covers two 32x32 RGB frame areas.
    The processor's raw patch tensor has four bf16 vectors of width 1536 per
    visual token. The host estimate intentionally excludes Python/PIL/model
    overhead and is therefore a lower bound.

    Args:
        geometry (GeometryConfig): Frame-count and resize policy.
        canonical_height (int | None): Resolved round256 height; exact mode uses
            ``geometry.height`` when omitted.
        canonical_width (int | None): Resolved round256 width; exact mode uses
            ``geometry.width`` when omitted.
        resident_contexts (int): Active plus prefetched contexts on one rank.

    Returns:
        ContextFootprint: Deterministic lower-bound storage estimate.

    Raises:
        ValueError: If round256 dimensions are unresolved, dimensions are not
            multiples of 32, or ``resident_contexts`` is not positive.
    """
    height: int = geometry.height if canonical_height is None else canonical_height
    width: int = geometry.width if canonical_width is None else canonical_width
    # Every per-video mode (round256, native32) needs dims resolved by the
    # caller; only EXACT can fall back to the fixed geometry height/width.
    if geometry.mode is not GeometryMode.EXACT and (
        canonical_height is None or canonical_width is None
    ):
        raise ValueError(
            f"{geometry.mode.value} footprint requires resolved canonical dimensions"
        )
    if height <= 0 or width <= 0 or height % 32 != 0 or width % 32 != 0:
        raise ValueError("canonical dimensions must be positive multiples of 32")
    if resident_contexts <= 0:
        raise ValueError("resident_contexts must be positive")
    temporal_groups: int = math.ceil(geometry.num_frames / 2)
    visual_tokens: int = temporal_groups * (height // 32) * (width // 32)
    raw_patches: int = visual_tokens * 4
    pixel_values_bytes: int = raw_patches * 1536 * 2
    pruner_frames_bytes: int = geometry.num_frames * height * width * 3
    resident_host_bytes: int = resident_contexts * (
        pixel_values_bytes + pruner_frames_bytes
    )
    return ContextFootprint(
        visual_tokens=visual_tokens,
        raw_patches=raw_patches,
        pixel_values_bytes=pixel_values_bytes,
        pruner_frames_bytes=pruner_frames_bytes,
        resident_host_bytes=resident_host_bytes,
    )


@dataclass(frozen=True)
class TrainConfig:
    """Complete direct-policy M2.4.2 training configuration.

    Attributes:
        split_manifest (Path): Pinned train/validation video split.
        output_dir (Path): Checkpoint and run-metadata directory.
        resume_from (Path | None): Optional M2.4.2 checkpoint to resume.
        geometry (GeometryConfig): Video frame and resize protocol.
        lambda_cost (float): Convex pruning-reward weight in ``[0, 1]``.
        group_size (int): Bernoulli rollouts per example.
        entropy_coef (float): Mean-action Bernoulli entropy coefficient.
        epochs (int): Complete passes through the pinned training split.
        learning_rate (float): Peak scorer learning rate.
        leaky_alpha (float): Dropped-group Leaky3 amplitude coefficient.
        leaky_beta (float): Kept-group Leaky3 interpolation coefficient.
        weight_decay (float): AdamW weight decay, fixed to zero.
        warmup_fraction (float): Fraction of optimizer steps used for warmup.
        gradient_clip (float): Global gradient-norm clipping threshold.
        world_size (int): Number of data-parallel ranks.
        global_batch_size (int): Video contexts processed per optimizer step.
        grad_accum_steps (int): Gradient-accumulation micro-steps per optimizer
            step; ``world_size * grad_accum_steps`` must equal the fixed
            ``global_batch_size`` (8), so DP8 uses 1 and DP4 uses 2 for the same
            effective global batch. Accumulation is only supported on the drop
            path (MCQA-only, ``flexible_world_size=False``).
        num_workers (int): DataLoader workers on each rank.
        prefetch_factor (int): Contexts prefetched by each worker.
        seed (int): Base seed for ordering and per-example action seeds.
        score_chunk_size (int | None): Optional Q-Former scoring chunk size.
        max_visual_tokens (int | None): Optional per-context visual-token cap.
        data_mode (DataMode): QA task families included in the run.
        mcqa_answer_scoring_mode (AnswerScoringMode): MCQA reward reduction.
        open_ended_answer_scoring_mode (AnswerScoringMode): Open-ended reward
            reduction.
        max_answer_tokens (int): Maximum accepted reference-answer length.
        include_terminal_token_in_reward (bool): Whether sequence rewards score
            the terminal chat token; labels always include it.
        answer_projection_chunk_rows (int): Maximum target hidden-state rows
            projected through the vocabulary head at once.
        model_id (str): Frozen Hugging Face backbone identifier.
        policy (PolicyFamily): Direct Bernoulli policy marker.
        objective (RewardObjective): Convex reward marker.
        log_probability_reduction (LogProbabilityReduction): Raw joint sum.
        reward_mode (RewardMode): Accuracy-reward source (gold letter vs KL).
        distill_row_filter (DistillRowFilter): KL training-row selection policy.
        teacher_cache_dir (Path | None): Root of the geometry-matched teacher
            cache (holds ``train``/``validation`` partitions); required for KL.
        kl_top_k (int): Teacher top-k support width used for the truncated KL.
        kl_temp (float): Distillation temperature for the top-k forward KL.
        kl_reward_temp (float): Shaping temperature in ``exp(-KL/tau)``.
        temporal_w_past (int): v14/v15/v16 cross-cube window size backward (in
            cubes); 8 default. Inert for other versions; must match the loaded
            checkpoint's recorded window (the arch-compat guard enforces this).
        temporal_w_future (int): v14/v15/v16 cross-cube window size forward (in
            cubes); 0 default (causal). Inert for other versions.
        c2_num_iters (int): v15 (C2) / v18 (C3) inner residual iteration count K;
            8 default. Inert for other versions.
        pruner_backend (PrunerBackend): Trainable scorer family. ``m18`` keeps
            the historical tiled Q-Former policy; ``m41_naflex`` selects the
            authenticated M4.1 clean-pruner family.
        m41_export_dir (Path | None): Authenticated M4.1 base-export directory;
            required only for ``m41_naflex``.
        m41_expected_contract_sha256 (str | None): Exact expected SHA-256 of the
            M4.1 export contract; required for ``m41_naflex``.
        m41_expected_route (str | None): Export provenance route. New runs must
            pass ``patch32``, ``naflex_128``, or ``naflex`` explicitly. ``None``
            is accepted only for the legacy native/pretrained export contract.
        m41_expected_vision_position_mode (str | None): Export vision-position
            mode. New runs must pass ``pretrained``, ``none``, or ``global``
            explicitly. ``None`` is accepted only for the legacy export.
        m41_geometry_contract (str | None): M4.1 GPU preprocessing
            contract; required and pinned for ``m41_naflex``.
        m41_head_scope (str | None): Trainable M4.1 parameter scope; the first
            integration admits only ``head``.
        m41_frame_pool (str | None): Frame-to-cube reduction; the NaFlex path
            requires adjacent-frame arithmetic ``mean``.
        m41_frame_batch_size (int | None): Positive maximum prepared images per
            scorer forward; required only for ``m41_naflex``.
        m41_activation_checkpointing (bool): Whether the M4.1 head uses
            activation checkpointing; required for ``m41_naflex`` and false for
            legacy M18 configs.
        freeze_level (FreezeLevel): Which pruner units this stage trains --
            ``qformer`` (historical: head + Q-Former + temporal) or
            ``temporal_only`` (Stage-1 temporal-only warm-start).
        frame_pool (str): Both-frame scorer logit reduction (score_every_frame).
        text_window_policy (str): SigLIP prompt handling policy for the scorer.
        score_every_frame (bool | None): Whether the scorer scores both cube
            frames; None (default) derives per head version (v8 -> True, native
            2-frame heads -> False).
        limit_train_rows (int | None): Optional deterministic train-row cap
            (Phase-1 exploration subsample); applied post-split.
        subsample_seed (int): Seed for the deterministic train-row subsample.
        budget_kind (BudgetKind): Budget-reward definition (prune-ratio vs prob).
        reward_combine (RewardCombine): Accuracy/budget combination (convex vs
            product).
        reward_gamma (float): Product-combine accuracy/budget balance in
            ``[0, 1]`` (0.5 == ``acc * budget``); unused by the convex combine.
        pruner_dropout (float): Scorer dropout probability applied during training
            via ``set_qformer_dropout`` in ``[0, 1)``; 0.0 disables it (v1
            behavior). Inactive at validation (the scorer runs in eval mode).
        acc_transform (AccTransform): Optional regulated-accuracy transform of the
            ``acc`` reward component; ``none`` (default) passes ``acc`` through.
        reg_drop_point (float): Regulation threshold ``d`` in ``[0, 1]``; accuracy
            below ``d`` is penalized. Unused when ``acc_transform=none``.
        reg_smoothness (float): Positive smoothstep transition width (in acc
            units, below ``d``). Smoothstep-only.
        reg_sharpness (float): Positive sigmoid steepness centered at ``d``.
            Sigmoid-only.
        reg_smoothness_end (float | None): v5 smoothness schedule endpoint. When
            set, the smoothstep transition width ramps linearly
            ``reg_smoothness -> reg_smoothness_end`` over the run (soft gate to
            hard step), instead of staying fixed at ``reg_smoothness``. ``0`` is
            allowed and is realized as ``MIN_SMOOTHNESS``. ``None`` keeps the v4
            behavior (static width, only ``lift`` scheduled).
        lift_start (float): Regulation strength ``lift`` at step 0, in ``[0, 1]``.
        lift_end (float): Regulation strength ``lift`` at the final step, in
            ``[0, 1]``; ``lift`` ramps linearly ``lift_start -> lift_end`` over
            the run (resume-aware via ``global_step``).
        tile_fit (str): v6 -- how the scorer covers a frame whose side is not a
            whole number of 256 px tiles. ``"overlap"`` (default, and what v5
            ran) leaves the frame untouched, shifts the last tile per axis back
            onto real pixels, and averages the overlap band in the stitch --
            which on small frames means many group-rows are the mean of two
            INDEPENDENTLY encoded tiles (5 of 11 rows at 640x352). ``"stretch"``
            resizes the frame up to exact tiling, so there is no overlap, and
            maps the logits back with the integer-exact area-overlap resampler.
            Both feed the tower the same ``ceil(proc / 256)`` tile count, so the
            cost is identical. v6 uses ``"stretch"`` because ``nearest32`` sides
            are multiples of 32, not 256, so the tiler never lands exactly.
        text_chunk_max_content_tokens (int): v6 -- per-chunk SigLIP content-token
            budget for the scorer prompt. 252 (4 x 63) is the v5 value; over-length
            prompts raised and blanked the row.
        coarse_m (int): v6 -- coarse whole-frame tokens per 256 px tile side.
            ``0`` (default) is finest-only, i.e. v5 behavior; ``2`` adds one
            always-kept coarse token per 256 px tile (a coarse grid of
            ``(m // 2) * ceil(proc / 256)`` per side, ~1.7% of the finest grid).
            Coarse tokens are never scored and never gated -- they are always
            kept -- but they ARE charged to the token-cost axis, since they are
            genuinely spent (PLAN_v6 3.4). Must be ``0`` or even in ``[2, 16]``.
    """

    split_manifest: Path
    output_dir: Path
    resume_from: Path | None = None
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    lambda_cost: float = 0.5
    group_size: int = DEFAULT_GROUP_SIZE
    entropy_coef: float = DEFAULT_ENTROPY_COEF
    epochs: int = DEFAULT_EPOCHS
    learning_rate: float = DEFAULT_LEARNING_RATE
    leaky_alpha: float = DEFAULT_LEAKY_ALPHA
    # v5: physical token removal instead of Leaky3 attenuation.
    prune_mode: PruneMode = PruneMode.SUPPRESS
    leaky_beta: float = DEFAULT_LEAKY_BETA
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    warmup_fraction: float = DEFAULT_WARMUP_FRACTION
    gradient_clip: float = DEFAULT_GRADIENT_CLIP
    world_size: int = DEFAULT_WORLD_SIZE
    global_batch_size: int = DEFAULT_GLOBAL_BATCH_SIZE
    grad_accum_steps: int = 1
    num_workers: int = DEFAULT_NUM_WORKERS
    prefetch_factor: int = DEFAULT_PREFETCH_FACTOR
    seed: int = 42
    score_chunk_size: int | None = None
    max_visual_tokens: int | None = None
    data_mode: DataMode = DataMode.MCQA_ONLY
    mcqa_answer_scoring_mode: AnswerScoringMode = AnswerScoringMode.FIRST_TOKEN
    open_ended_answer_scoring_mode: AnswerScoringMode = AnswerScoringMode.SEQUENCE_MEAN
    max_answer_tokens: int = DEFAULT_MAX_ANSWER_TOKENS
    include_terminal_token_in_reward: bool = False
    answer_projection_chunk_rows: int = DEFAULT_ANSWER_PROJECTION_CHUNK_ROWS
    model_id: str = DEFAULT_MODEL_ID
    # Immutable Hugging Face commit. Optional for legacy M18 compatibility;
    # required by the production M4.1 path and sourced from its H200 survey.
    model_revision: str | None = None
    policy: PolicyFamily = PolicyFamily.DIRECT
    objective: RewardObjective = RewardObjective.TRADEOFF
    log_probability_reduction: LogProbabilityReduction = LogProbabilityReduction.RAW_SUM
    # --- v2: KL-distillation reward + scorer-input exploration (all defaults
    # reproduce the v1 gold-mode behavior exactly) ---
    reward_mode: RewardMode = RewardMode.GOLD
    distill_row_filter: DistillRowFilter = DistillRowFilter.ALL
    teacher_cache_dir: Path | None = None
    kl_top_k: int = DEFAULT_KL_TOP_K
    kl_temp: float = DEFAULT_KL_TEMP
    kl_reward_temp: float = DEFAULT_KL_REWARD_TEMP
    frame_pool: str = DEFAULT_FRAME_POOL
    text_window_policy: str = DEFAULT_TEXT_WINDOW_POLICY
    # None sentinel -> resolved per head version in __post_init__ (v8 -> True,
    # native 2-frame heads -> False). Always a bool after construction. Pass an
    # explicit True/False to override the head-derived default.
    score_every_frame: bool | None = None
    # The discriminator and M4.1-only fields use inert sentinels so constructing
    # the historical M18 config adds no schema block and changes no serialized
    # contract. The M4.1 branch requires every field explicitly (validate()).
    pruner_backend: PrunerBackend = PrunerBackend.M18
    m41_export_dir: Path | None = None
    m41_expected_contract_sha256: str | None = None
    m41_expected_route: str | None = None
    m41_expected_vision_position_mode: str | None = None
    m41_geometry_contract: str | None = None
    m41_head_scope: str | None = None
    m41_frame_pool: str | None = None
    m41_frame_batch_size: int | None = None
    m41_activation_checkpointing: bool = False
    # M1.8 scorer head + checkpoint. Default v8 (+ pruner_checkpoint None -> the
    # deployed v8 ckpt resolved in build_models) keeps v8 cells byte-identical;
    # v11/v12 select the cube-native ScoreHead2 and need a matching cube ckpt.
    qformer_version: str = DEFAULT_QFORMER_VERSION
    pruner_checkpoint: str | None = None
    # v15/v16 cross-cube temporal window + C2 iterations, and the staged-unfreeze
    # freeze level (defaults reproduce the historical M2.4 build byte-identically
    # for non-temporal versions).
    temporal_w_past: int = DEFAULT_TEMPORAL_W_PAST
    temporal_w_future: int = DEFAULT_TEMPORAL_W_FUTURE
    c2_num_iters: int = DEFAULT_C2_NUM_ITERS
    freeze_level: FreezeLevel = FreezeLevel.QFORMER
    limit_train_rows: int | None = None
    subsample_seed: int = 42
    # --- v3: composable probability-budget x product reward (defaults reproduce
    # the v1 convex prune-ratio reward exactly) ---
    budget_kind: BudgetKind = BudgetKind.PRUNE_RATIO
    reward_combine: RewardCombine = RewardCombine.CONVEX
    reward_gamma: float = DEFAULT_REWARD_GAMMA
    pruner_dropout: float = 0.0
    # --- v4: regulated-accuracy transform (defaults are inert -- acc_transform
    # =none ignores every reg field, so existing runs stay byte-identical) ---
    acc_transform: AccTransform = AccTransform.NONE
    reg_drop_point: float = DEFAULT_REG_DROP_POINT
    reg_smoothness: float = DEFAULT_REG_SMOOTHNESS
    reg_sharpness: float = DEFAULT_REG_SHARPNESS
    lift_start: float = DEFAULT_LIFT_START
    lift_end: float = DEFAULT_LIFT_END
    # --- v5: smoothness schedule (None = static ``reg_smoothness``, the v4 path)
    reg_smoothness_end: float | None = None
    # --- v6: aligned geometry / tiling / scorer text cap / coarse tier. Every
    # default here reproduces v5 exactly, so no existing run changes. ---
    tile_fit: str = DEFAULT_TILE_FIT
    text_chunk_max_content_tokens: int = DEFAULT_TEXT_CHUNK_MAX_CONTENT
    coarse_m: int = DEFAULT_COARSE_M
    # Standalone validation may run on fewer than DEFAULT_WORLD_SIZE GPUs (1..8)
    # for schedulability; training keeps the strict DP8 topology. Default False
    # reproduces training's fixed contract; validate.py sets it True.
    flexible_world_size: bool = False

    def __post_init__(self) -> None:
        """Normalize enum fields and validate the fixed experiment contract.

        Returns:
            None.
        """
        object.__setattr__(self, "policy", PolicyFamily(self.policy))
        object.__setattr__(self, "objective", RewardObjective(self.objective))
        object.__setattr__(
            self,
            "log_probability_reduction",
            LogProbabilityReduction(self.log_probability_reduction),
        )
        object.__setattr__(self, "data_mode", DataMode(self.data_mode))
        object.__setattr__(
            self,
            "mcqa_answer_scoring_mode",
            AnswerScoringMode(self.mcqa_answer_scoring_mode),
        )
        object.__setattr__(
            self,
            "open_ended_answer_scoring_mode",
            AnswerScoringMode(self.open_ended_answer_scoring_mode),
        )
        object.__setattr__(self, "reward_mode", RewardMode(self.reward_mode))
        object.__setattr__(
            self, "distill_row_filter", DistillRowFilter(self.distill_row_filter)
        )
        object.__setattr__(self, "budget_kind", BudgetKind(self.budget_kind))
        object.__setattr__(self, "reward_combine", RewardCombine(self.reward_combine))
        object.__setattr__(self, "acc_transform", AccTransform(self.acc_transform))
        object.__setattr__(self, "prune_mode", PruneMode(self.prune_mode))
        object.__setattr__(self, "freeze_level", FreezeLevel(self.freeze_level))
        object.__setattr__(self, "pruner_backend", PrunerBackend(self.pruner_backend))
        if self.teacher_cache_dir is not None and not isinstance(
            self.teacher_cache_dir, Path
        ):
            object.__setattr__(self, "teacher_cache_dir", Path(self.teacher_cache_dir))
        if self.m41_export_dir is not None and not isinstance(
            self.m41_export_dir, Path
        ):
            object.__setattr__(self, "m41_export_dir", Path(self.m41_export_dir))
        # Resolve the score_every_frame None sentinel from the head version before
        # validate() type-checks it as a bool: single-frame heads (v8) score every
        # cube frame; native 2-frame heads (v11..v17) fuse both frames and ignore
        # the flag. This is the single choke point every config passes through, so
        # no caller can silently inherit the old leader-only False default.
        if self.score_every_frame is None and self.pruner_backend is PrunerBackend.M18:
            object.__setattr__(
                self,
                "score_every_frame",
                derive_score_every_frame(self.qformer_version),
            )
        elif self.score_every_frame is None:
            # M4.1 scores every input frame intrinsically and mean-pools adjacent
            # logits. The M18 switch must stay inert and is pinned to False.
            object.__setattr__(self, "score_every_frame", False)
        self.validate()

    @property
    def contexts_per_rank(self) -> int:
        """Return the number of video contexts processed on each rank.

        Returns:
            int: Local context batch size; fixed to one for M2.4.2.
        """
        return self.global_batch_size // (self.world_size * self.grad_accum_steps)

    def _validate_pruner_backend(self) -> None:
        """Validate backend-specific fields and reject mixed-family configs.

        The M4.1 clean pruner is intentionally not represented as an M1.8
        ``qformer_version``. Requiring its complete contract while rejecting
        non-default M18 scorer controls prevents a command from looking valid
        while silently ignoring half of its flags.

        Returns:
            None.

        Raises:
            TypeError: If a backend-specific value has the wrong runtime type.
            ValueError: If required M4.1 pins are absent or a field from the
                other scorer family is active.
        """
        if not isinstance(self.m41_activation_checkpointing, bool):
            raise TypeError("m41_activation_checkpointing must be a bool")
        if (
            self.model_revision is not None
            and re.fullmatch(r"[0-9a-f]{40}", self.model_revision) is None
        ):
            raise ValueError("model_revision must be 40 lowercase hex characters")
        if self.pruner_backend is PrunerBackend.M18:
            m41_values: tuple[tuple[str, object, object], ...] = (
                ("m41_export_dir", self.m41_export_dir, None),
                (
                    "m41_expected_contract_sha256",
                    self.m41_expected_contract_sha256,
                    None,
                ),
                ("m41_expected_route", self.m41_expected_route, None),
                (
                    "m41_expected_vision_position_mode",
                    self.m41_expected_vision_position_mode,
                    None,
                ),
                ("m41_geometry_contract", self.m41_geometry_contract, None),
                ("m41_head_scope", self.m41_head_scope, None),
                ("m41_frame_pool", self.m41_frame_pool, None),
                ("m41_frame_batch_size", self.m41_frame_batch_size, None),
                (
                    "m41_activation_checkpointing",
                    self.m41_activation_checkpointing,
                    False,
                ),
            )
            active_m41_fields: list[str] = [
                name for name, value, default in m41_values if value != default
            ]
            if active_m41_fields:
                raise ValueError(
                    "pruner_backend=m18 cannot set M4.1-only fields: "
                    + ", ".join(active_m41_fields)
                )
            return
        if self.model_revision is None:
            raise ValueError("pruner_backend=m41_naflex requires model_revision")

        if self.m41_export_dir is None:
            raise ValueError("pruner_backend=m41_naflex requires m41_export_dir")
        if not isinstance(self.m41_export_dir, Path):
            raise TypeError("m41_export_dir must be a Path")
        if not self.m41_export_dir.is_absolute():
            raise ValueError("m41_export_dir must be absolute")
        if (
            not isinstance(self.m41_expected_contract_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", self.m41_expected_contract_sha256) is None
        ):
            raise ValueError(
                "m41_expected_contract_sha256 must be an exact lowercase SHA-256"
            )
        legacy_identity: bool = (
            self.m41_expected_route is None
            and self.m41_expected_vision_position_mode is None
        )
        if legacy_identity:
            if self.m41_expected_contract_sha256 != M41_NAFLEX_EXPECTED_CONTRACT_SHA256:
                raise ValueError(
                    "omitted M4.1 route/position identity is reserved for the "
                    "legacy native/pretrained export digest "
                    f"{M41_NAFLEX_EXPECTED_CONTRACT_SHA256}"
                )
        elif (
            self.m41_expected_route is None
            or self.m41_expected_vision_position_mode is None
        ):
            raise ValueError(
                "new M4.1 variants must set m41_expected_route and "
                "m41_expected_vision_position_mode together"
            )
        else:
            if self.m41_expected_route not in _ALLOWED_M41_ROUTES:
                raise ValueError(
                    "m41_expected_route must be one of "
                    f"{_ALLOWED_M41_ROUTES}; got {self.m41_expected_route!r}"
                )
            if (
                self.m41_expected_vision_position_mode
                not in _ALLOWED_M41_VISION_POSITION_MODES
            ):
                raise ValueError(
                    "m41_expected_vision_position_mode must be one of "
                    f"{_ALLOWED_M41_VISION_POSITION_MODES}; got "
                    f"{self.m41_expected_vision_position_mode!r}"
                )
            if (
                self.m41_expected_route == "naflex"
                and self.m41_expected_vision_position_mode == "global"
            ):
                raise ValueError(
                    "whole-frame native NaFlex has no tiled global-position "
                    "mode; use pretrained interpolation or no positions"
                )
        if self.m41_geometry_contract != M41_NAFLEX_GEOMETRY_CONTRACT:
            raise ValueError(
                f"m41_geometry_contract must equal {M41_NAFLEX_GEOMETRY_CONTRACT!r}"
            )
        if self.m41_head_scope != M41_NAFLEX_HEAD_SCOPE:
            raise ValueError(f"m41_head_scope must equal {M41_NAFLEX_HEAD_SCOPE!r}")
        if self.m41_frame_pool != M41_NAFLEX_FRAME_POOL:
            raise ValueError(f"m41_frame_pool must equal {M41_NAFLEX_FRAME_POOL!r}")
        if not isinstance(self.m41_frame_batch_size, int) or isinstance(
            self.m41_frame_batch_size, bool
        ):
            raise TypeError("m41_frame_batch_size must be an int")
        if self.m41_frame_batch_size <= 0:
            raise ValueError("m41_frame_batch_size must be positive")
        if not self.m41_activation_checkpointing:
            raise ValueError(
                "pruner_backend=m41_naflex requires m41_activation_checkpointing"
            )
        if self.pruner_dropout != 0.2:
            raise ValueError("pruner_backend=m41_naflex requires pruner_dropout=0.2")
        m41_protocol_defaults: tuple[tuple[str, object, object], ...] = (
            ("data_mode", self.data_mode, DataMode.MCQA_ONLY),
            (
                "mcqa_answer_scoring_mode",
                self.mcqa_answer_scoring_mode,
                AnswerScoringMode.FIRST_TOKEN,
            ),
            (
                "open_ended_answer_scoring_mode",
                self.open_ended_answer_scoring_mode,
                AnswerScoringMode.SEQUENCE_MEAN,
            ),
            ("max_answer_tokens", self.max_answer_tokens, DEFAULT_MAX_ANSWER_TOKENS),
            (
                "include_terminal_token_in_reward",
                self.include_terminal_token_in_reward,
                False,
            ),
            (
                "answer_projection_chunk_rows",
                self.answer_projection_chunk_rows,
                DEFAULT_ANSWER_PROJECTION_CHUNK_ROWS,
            ),
        )
        changed_protocol_fields: list[str] = [
            name for name, value, expected in m41_protocol_defaults if value != expected
        ]
        if changed_protocol_fields:
            raise ValueError(
                "pruner_backend=m41_naflex requires the production MCQA "
                "answer protocol: " + ", ".join(changed_protocol_fields)
            )

        m18_nondefaults: list[str] = []
        if self.score_chunk_size is not None:
            m18_nondefaults.append("score_chunk_size")
        if self.frame_pool != DEFAULT_FRAME_POOL:
            m18_nondefaults.append("frame_pool")
        if self.text_window_policy != DEFAULT_TEXT_WINDOW_POLICY:
            m18_nondefaults.append("text_window_policy")
        if self.score_every_frame:
            m18_nondefaults.append("score_every_frame")
        if self.qformer_version != DEFAULT_QFORMER_VERSION:
            m18_nondefaults.append("qformer_version")
        if self.pruner_checkpoint is not None:
            m18_nondefaults.append("pruner_checkpoint")
        if self.temporal_w_past != DEFAULT_TEMPORAL_W_PAST:
            m18_nondefaults.append("temporal_w_past")
        if self.temporal_w_future != DEFAULT_TEMPORAL_W_FUTURE:
            m18_nondefaults.append("temporal_w_future")
        if self.c2_num_iters != DEFAULT_C2_NUM_ITERS:
            m18_nondefaults.append("c2_num_iters")
        if self.freeze_level is not FreezeLevel.QFORMER:
            m18_nondefaults.append("freeze_level")
        if self.tile_fit != DEFAULT_TILE_FIT:
            m18_nondefaults.append("tile_fit")
        if self.text_chunk_max_content_tokens != DEFAULT_TEXT_CHUNK_MAX_CONTENT:
            m18_nondefaults.append("text_chunk_max_content_tokens")
        if m18_nondefaults:
            raise ValueError(
                "pruner_backend=m41_naflex cannot set M18-only fields: "
                + ", ".join(m18_nondefaults)
            )

    def validate(self) -> None:  # noqa: C901
        """Validate the direct-only optimizer, batching, and path contract.

        Returns:
            None.

        Raises:
            TypeError: If path or geometry fields have the wrong runtime type.
            ValueError: If a fixed protocol value or numeric range is invalid.
        """
        if not isinstance(self.geometry, GeometryConfig):
            raise TypeError("geometry must be a GeometryConfig")
        self.geometry.validate()
        if not isinstance(self.split_manifest, Path):
            raise TypeError("split_manifest must be a Path")
        if not isinstance(self.output_dir, Path):
            raise TypeError("output_dir must be a Path")
        if self.resume_from is not None and not isinstance(self.resume_from, Path):
            raise TypeError("resume_from must be a Path or None")
        if not math.isfinite(self.lambda_cost) or not 0.0 <= self.lambda_cost <= 1.0:
            raise ValueError("lambda_cost must be finite and within [0, 1]")
        if self.group_size != DEFAULT_GROUP_SIZE:
            raise ValueError(f"group_size must equal {DEFAULT_GROUP_SIZE}")
        if self.entropy_coef != DEFAULT_ENTROPY_COEF:
            raise ValueError(f"entropy_coef must equal {DEFAULT_ENTROPY_COEF}")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.leaky_alpha) or not 0.0 <= self.leaky_alpha <= 1.0:
            raise ValueError("leaky_alpha must be finite and within [0, 1]")
        if not math.isfinite(self.leaky_beta) or not 0.0 <= self.leaky_beta <= 1.0:
            raise ValueError("leaky_beta must be finite and within [0, 1]")
        if self.weight_decay != DEFAULT_WEIGHT_DECAY:
            raise ValueError(f"weight_decay must equal {DEFAULT_WEIGHT_DECAY}")
        if self.warmup_fraction != DEFAULT_WARMUP_FRACTION:
            raise ValueError(f"warmup_fraction must equal {DEFAULT_WARMUP_FRACTION}")
        if self.gradient_clip != DEFAULT_GRADIENT_CLIP:
            raise ValueError(f"gradient_clip must equal {DEFAULT_GRADIENT_CLIP}")
        if not isinstance(self.flexible_world_size, bool):
            raise TypeError("flexible_world_size must be a bool")
        # ``grad_accum_steps`` lets a smaller world train the DP8-equivalent
        # effective global batch (world_size * grad_accum_steps == 8). ``bool`` is
        # an ``int`` subclass, so reject it explicitly to avoid ``True`` acting as 1.
        if not isinstance(self.grad_accum_steps, int) or isinstance(
            self.grad_accum_steps, bool
        ):
            raise TypeError("grad_accum_steps must be an int")
        if self.grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be >= 1")
        if self.flexible_world_size:
            # Standalone validation only: allow 1..DEFAULT_WORLD_SIZE ranks for
            # scheduling. global_batch_size tracks world_size, so every rank
            # still processes exactly one context (contexts_per_rank == 1 below).
            # Accumulation is a training-only mechanism; validation forbids it.
            if self.grad_accum_steps != 1:
                raise ValueError("flexible validation requires grad_accum_steps == 1")
            if not 1 <= self.world_size <= DEFAULT_WORLD_SIZE:
                raise ValueError(
                    f"world_size must be within [1, {DEFAULT_WORLD_SIZE}] "
                    "for flexible validation"
                )
            if self.global_batch_size != self.world_size:
                raise ValueError(
                    "flexible validation requires global_batch_size == world_size"
                )
        else:
            # Training: the effective global batch (ranks x accumulation) is pinned
            # to the fixed DP8 contract, so DP8x1, DP4x2, DP2x4, and DP1x8 are all
            # DP8-equivalent. ``global_batch_size`` itself always stays 8.
            if self.world_size * self.grad_accum_steps != DEFAULT_GLOBAL_BATCH_SIZE:
                raise ValueError(
                    "world_size * grad_accum_steps must equal "
                    f"{DEFAULT_GLOBAL_BATCH_SIZE}"
                )
            if self.global_batch_size != DEFAULT_GLOBAL_BATCH_SIZE:
                raise ValueError(
                    f"global_batch_size must equal {DEFAULT_GLOBAL_BATCH_SIZE}"
                )
        if self.contexts_per_rank != 1:
            raise ValueError("M2.4.2 requires exactly one context per rank")
        if self.num_workers != DEFAULT_NUM_WORKERS:
            raise ValueError(f"num_workers must equal {DEFAULT_NUM_WORKERS}")
        if self.prefetch_factor != DEFAULT_PREFETCH_FACTOR:
            raise ValueError(f"prefetch_factor must equal {DEFAULT_PREFETCH_FACTOR}")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.score_chunk_size is not None and self.score_chunk_size <= 0:
            raise ValueError("score_chunk_size must be positive when provided")
        if self.max_visual_tokens is not None and self.max_visual_tokens <= 0:
            raise ValueError("max_visual_tokens must be positive when provided")
        if self.max_answer_tokens <= 0:
            raise ValueError("max_answer_tokens must be positive")
        if not isinstance(self.include_terminal_token_in_reward, bool):
            raise TypeError("include_terminal_token_in_reward must be a bool")
        if self.answer_projection_chunk_rows <= 0:
            raise ValueError("answer_projection_chunk_rows must be positive")
        if not self.model_id:
            raise ValueError("model_id must not be empty")
        if self.policy != PolicyFamily.DIRECT:
            raise ValueError("M2.4.2 supports only the direct policy")
        if self.objective != RewardObjective.TRADEOFF:
            raise ValueError("M2.4.2 supports only the tradeoff reward")
        if self.log_probability_reduction != LogProbabilityReduction.RAW_SUM:
            raise ValueError("M2.4.2 requires the raw joint log-probability sum")
        # --- v2 fields ---
        if self.reward_mode is RewardMode.KL:
            if self.teacher_cache_dir is None:
                raise ValueError("reward_mode=kl requires teacher_cache_dir")
            if not isinstance(self.teacher_cache_dir, Path):
                raise TypeError("teacher_cache_dir must be a Path or None")
        if self.kl_top_k <= 0:
            raise ValueError("kl_top_k must be positive")
        if not math.isfinite(self.kl_temp) or self.kl_temp <= 0.0:
            raise ValueError("kl_temp must be finite and positive")
        if not math.isfinite(self.kl_reward_temp) or self.kl_reward_temp <= 0.0:
            raise ValueError("kl_reward_temp must be finite and positive")
        if self.frame_pool not in _ALLOWED_FRAME_POOLS:
            raise ValueError(f"frame_pool must be one of {_ALLOWED_FRAME_POOLS}")
        if self.text_window_policy not in _ALLOWED_TEXT_WINDOW_POLICIES:
            raise ValueError(
                f"text_window_policy must be one of {_ALLOWED_TEXT_WINDOW_POLICIES}"
            )
        if not isinstance(self.score_every_frame, bool):
            raise TypeError("score_every_frame must be a bool")
        if self.qformer_version not in _ALLOWED_QFORMER_VERSIONS:
            raise ValueError(
                f"qformer_version must be one of {_ALLOWED_QFORMER_VERSIONS}"
            )
        if (
            self.qformer_version
            in ("v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19")
            and self.pruner_checkpoint is None
        ):
            raise ValueError(
                "qformer_version v11/v12/v13/v14/v15/v16/v17/v18/v19 require an "
                "explicit pruner_checkpoint (a cube-native ckpt: ScoreHead2 for "
                "v11/v12, LinearFrameMerge for v13); the None default resolves to the "
                "v8 checkpoint, which is arch-incompatible."
            )
        # --- v15/v16 cross-cube temporal window + staged-unfreeze freeze level ---
        # The window is a runtime knob (weights-independent), but the M18Scorer
        # arch-compat guard checks it against the checkpoint for v14/v15/v16, so
        # a stale/mismatched value fails loudly at load rather than silently
        # running the wrong window. ``bool`` is an ``int`` subclass -> reject it
        # explicitly so ``True`` cannot masquerade as a window of 1.
        for _window_name, _window_value in (
            ("temporal_w_past", self.temporal_w_past),
            ("temporal_w_future", self.temporal_w_future),
            ("c2_num_iters", self.c2_num_iters),
        ):
            if not isinstance(_window_value, int) or isinstance(_window_value, bool):
                raise TypeError(f"{_window_name} must be an int")
            if _window_value < 0:
                raise ValueError(f"{_window_name} must be non-negative")
        if not isinstance(self.freeze_level, FreezeLevel):
            raise TypeError("freeze_level must be a FreezeLevel")
        if self.limit_train_rows is not None and self.limit_train_rows <= 0:
            raise ValueError("limit_train_rows must be positive when provided")
        if self.subsample_seed < 0:
            raise ValueError("subsample_seed must be non-negative")
        # --- v3 fields ---
        if not math.isfinite(self.reward_gamma) or not 0.0 <= self.reward_gamma <= 1.0:
            raise ValueError("reward_gamma must be finite and within [0, 1]")
        if (
            self.reward_combine in (RewardCombine.PRODUCT, RewardCombine.LOG_BARRIER)
            and self.lambda_cost == 1.0
        ):
            raise ValueError(
                f"reward_combine={self.reward_combine.value} is incompatible with "
                "lambda_cost=1 (the cost-only verifier fast path zeroes accuracy, "
                "collapsing the reward)"
            )
        if not math.isfinite(self.pruner_dropout) or not (
            0.0 <= self.pruner_dropout < 1.0
        ):
            raise ValueError("pruner_dropout must be finite and within [0, 1)")
        # --- v4 fields (validated unconditionally; defaults are always valid, so
        # acc_transform=none runs never trip these) ---
        if (
            not math.isfinite(self.reg_drop_point)
            or not 0.0 <= self.reg_drop_point <= 1.0
        ):
            raise ValueError("reg_drop_point must be finite and within [0, 1]")
        if not math.isfinite(self.reg_smoothness) or self.reg_smoothness <= 0.0:
            raise ValueError("reg_smoothness must be finite and positive")
        # ``reg_smoothness_end`` opts into the v5 smoothness schedule. Unlike the
        # start value it MAY be 0 -- the schedule floors at ``MIN_SMOOTHNESS`` so
        # "sweep to a hard step" is expressible without a division by zero.
        if self.reg_smoothness_end is not None and (
            not math.isfinite(self.reg_smoothness_end) or self.reg_smoothness_end < 0.0
        ):
            raise ValueError(
                "reg_smoothness_end must be finite and non-negative when set"
            )
        if not math.isfinite(self.reg_sharpness) or self.reg_sharpness <= 0.0:
            raise ValueError("reg_sharpness must be finite and positive")
        if not math.isfinite(self.lift_start) or not 0.0 <= self.lift_start <= 1.0:
            raise ValueError("lift_start must be finite and within [0, 1]")
        if not math.isfinite(self.lift_end) or not 0.0 <= self.lift_end <= 1.0:
            raise ValueError("lift_end must be finite and within [0, 1]")
        # --- v6 fields (defaults are the v5 values, so existing runs never trip
        # these) ---
        if self.tile_fit not in _ALLOWED_TILE_FITS:
            raise ValueError(f"tile_fit must be one of {_ALLOWED_TILE_FITS}")
        # ``bool`` is an ``int`` subclass -> reject it so ``True`` cannot pass as
        # a one-token budget / a coarse grid of 1.
        if not isinstance(self.text_chunk_max_content_tokens, int) or isinstance(
            self.text_chunk_max_content_tokens, bool
        ):
            raise TypeError("text_chunk_max_content_tokens must be an int")
        if self.text_chunk_max_content_tokens <= 0:
            raise ValueError("text_chunk_max_content_tokens must be positive")
        if not isinstance(self.coarse_m, int) or isinstance(self.coarse_m, bool):
            raise TypeError("coarse_m must be an int")
        # The range mirrors the eval-side multires backend exactly, so a cell can
        # never be TRAINED at a coarse grid deployment would refuse to build. Odd
        # values are excluded because the coarse grid is ``(m // 2) * tiles`` per
        # side -- an odd m would silently floor to the next even one.
        # This is the LAST coarse-tier check, deliberately: a non-zero value that
        # gets past here is accepted for training, so nothing may be appended
        # below that would let an out-of-range grid reach the GPU first.
        if self.coarse_m != 0 and (
            self.coarse_m % 2 != 0 or not 2 <= self.coarse_m <= 16
        ):
            raise ValueError("coarse_m must be 0, or an even value within [2, 16]")
        self._validate_pruner_backend()


def build_config(
    *,
    split_manifest: Path,
    output_dir: Path,
    resume_from: Path | None = None,
    geometry: GeometryConfig | None = None,
    lambda_cost: float = 0.5,
    group_size: int = DEFAULT_GROUP_SIZE,
    entropy_coef: float = DEFAULT_ENTROPY_COEF,
    epochs: int = DEFAULT_EPOCHS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    leaky_alpha: float = DEFAULT_LEAKY_ALPHA,
    leaky_beta: float = DEFAULT_LEAKY_BETA,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    warmup_fraction: float = DEFAULT_WARMUP_FRACTION,
    gradient_clip: float = DEFAULT_GRADIENT_CLIP,
    world_size: int = DEFAULT_WORLD_SIZE,
    global_batch_size: int = DEFAULT_GLOBAL_BATCH_SIZE,
    grad_accum_steps: int = 1,
    num_workers: int = DEFAULT_NUM_WORKERS,
    prefetch_factor: int = DEFAULT_PREFETCH_FACTOR,
    seed: int = 42,
    score_chunk_size: int | None = None,
    max_visual_tokens: int | None = None,
    data_mode: DataMode = DataMode.MCQA_ONLY,
    mcqa_answer_scoring_mode: AnswerScoringMode = AnswerScoringMode.FIRST_TOKEN,
    open_ended_answer_scoring_mode: AnswerScoringMode = (
        AnswerScoringMode.SEQUENCE_MEAN
    ),
    max_answer_tokens: int = DEFAULT_MAX_ANSWER_TOKENS,
    include_terminal_token_in_reward: bool = False,
    answer_projection_chunk_rows: int = DEFAULT_ANSWER_PROJECTION_CHUNK_ROWS,
    model_id: str = DEFAULT_MODEL_ID,
    model_revision: str | None = None,
    reward_mode: RewardMode = RewardMode.GOLD,
    distill_row_filter: DistillRowFilter = DistillRowFilter.ALL,
    teacher_cache_dir: Path | None = None,
    kl_top_k: int = DEFAULT_KL_TOP_K,
    kl_temp: float = DEFAULT_KL_TEMP,
    kl_reward_temp: float = DEFAULT_KL_REWARD_TEMP,
    frame_pool: str = DEFAULT_FRAME_POOL,
    text_window_policy: str = DEFAULT_TEXT_WINDOW_POLICY,
    score_every_frame: bool | None = None,
    pruner_backend: PrunerBackend = PrunerBackend.M18,
    m41_export_dir: Path | None = None,
    m41_expected_contract_sha256: str | None = None,
    m41_expected_route: str | None = None,
    m41_expected_vision_position_mode: str | None = None,
    m41_geometry_contract: str | None = None,
    m41_head_scope: str | None = None,
    m41_frame_pool: str | None = None,
    m41_frame_batch_size: int | None = None,
    m41_activation_checkpointing: bool = False,
    qformer_version: str = DEFAULT_QFORMER_VERSION,
    pruner_checkpoint: str | None = None,
    temporal_w_past: int = DEFAULT_TEMPORAL_W_PAST,
    temporal_w_future: int = DEFAULT_TEMPORAL_W_FUTURE,
    c2_num_iters: int = DEFAULT_C2_NUM_ITERS,
    freeze_level: FreezeLevel = FreezeLevel.QFORMER,
    limit_train_rows: int | None = None,
    subsample_seed: int = 42,
    budget_kind: BudgetKind = BudgetKind.PRUNE_RATIO,
    reward_combine: RewardCombine = RewardCombine.CONVEX,
    reward_gamma: float = DEFAULT_REWARD_GAMMA,
    pruner_dropout: float = 0.0,
    acc_transform: AccTransform = AccTransform.NONE,
    reg_drop_point: float = DEFAULT_REG_DROP_POINT,
    reg_smoothness: float = DEFAULT_REG_SMOOTHNESS,
    reg_sharpness: float = DEFAULT_REG_SHARPNESS,
    lift_start: float = DEFAULT_LIFT_START,
    lift_end: float = DEFAULT_LIFT_END,
    reg_smoothness_end: float | None = None,
    prune_mode: PruneMode = PruneMode.SUPPRESS,
    flexible_world_size: bool = False,
    tile_fit: str = DEFAULT_TILE_FIT,
    text_chunk_max_content_tokens: int = DEFAULT_TEXT_CHUNK_MAX_CONTENT,
    coarse_m: int = DEFAULT_COARSE_M,
) -> TrainConfig:
    """Build and validate the direct-only M2.4.2 configuration.

    Args:
        split_manifest (Path): Pinned train/validation split manifest.
        output_dir (Path): Checkpoint and metadata destination.
        resume_from (Path | None): Optional M2.4.2 checkpoint to resume.
        geometry (GeometryConfig | None): Geometry override; exact 128x512x512
            when omitted.
        lambda_cost (float): Convex pruning-reward weight in ``[0, 1]``.
        group_size (int): Rollouts per example; fixed to eight.
        entropy_coef (float): Mean-action entropy coefficient; fixed to 1e-3.
        epochs (int): Positive training epoch count; defaults to legacy five.
        learning_rate (float): Positive finite peak scorer learning rate;
            defaults to legacy 1e-5.
        leaky_alpha (float): Dropped-group Leaky3 coefficient in ``[0, 1]``;
            fixed at the legacy default 0.1 by launchers.
        leaky_beta (float): Kept-group Leaky3 coefficient in ``[0, 1]``;
            defaults to legacy 0.1.
        weight_decay (float): AdamW weight decay; fixed to zero.
        warmup_fraction (float): Optimizer warmup fraction; fixed to 0.03.
        gradient_clip (float): Global gradient clip; fixed to 1.0.
        world_size (int): Data-parallel rank count; ``world_size *
            grad_accum_steps`` must equal eight (DP8 default).
        global_batch_size (int): Contexts per optimizer step; fixed to eight.
        grad_accum_steps (int): Gradient-accumulation micro-steps per optimizer
            step; defaults to one (DP8). Must satisfy ``world_size *
            grad_accum_steps == 8``.
        num_workers (int): DataLoader workers per rank; fixed to one.
        prefetch_factor (int): Contexts prefetched per worker; fixed to one.
        seed (int): Non-negative base seed.
        score_chunk_size (int | None): Optional positive scorer chunk size.
        max_visual_tokens (int | None): Optional positive visual-token cap.
        data_mode (DataMode): QA task families included in the run.
        mcqa_answer_scoring_mode (AnswerScoringMode): MCQA reward reduction.
        open_ended_answer_scoring_mode (AnswerScoringMode): Open-ended reward
            reduction.
        max_answer_tokens (int): Positive reference-answer token limit.
        include_terminal_token_in_reward (bool): Whether sequence rewards score
            the terminal chat token.
        answer_projection_chunk_rows (int): Positive vocabulary-projection
            chunk size for target hidden states.
        model_id (str): Frozen Hugging Face backbone identifier.
        model_revision (str | None): Immutable Hugging Face commit. Required
            for M4.1 and omitted by default for legacy M18 compatibility.
        reward_mode (RewardMode): Gold-letter vs KL accuracy reward.
        distill_row_filter (DistillRowFilter): KL training-row selection.
        teacher_cache_dir (Path | None): Geometry-matched teacher cache root
            (required for ``reward_mode=kl``).
        kl_top_k (int): Teacher top-k support width for the truncated KL.
        kl_temp (float): Distillation temperature for the top-k forward KL.
        kl_reward_temp (float): Shaping temperature in ``exp(-KL/tau)``.
        frame_pool (str): Both-frame scorer logit reduction.
        text_window_policy (str): SigLIP scorer prompt handling policy.
        score_every_frame (bool | None): Whether the scorer scores both cube
            frames; None (default) derives per head version (v8 -> True, native
            2-frame heads -> False).
        pruner_backend (PrunerBackend): Scorer family; defaults to legacy M18.
        m41_export_dir (Path | None): Authenticated M4.1 base-export directory.
        m41_expected_contract_sha256 (str | None): Expected export-contract
            SHA-256, exact for the selected M4.1 export.
        m41_expected_route (str | None): Exact export route. ``None`` is the
            backward-compatible legacy native/pretrained sentinel.
        m41_expected_vision_position_mode (str | None): Exact export position
            policy. ``None`` is the backward-compatible legacy sentinel.
        m41_geometry_contract (str | None): M4.1 GPU geometry contract.
        m41_head_scope (str | None): M4.1 trainable scope; must be ``head``.
        m41_frame_pool (str | None): M4.1 frame-pair reduction; must be ``mean``.
        m41_frame_batch_size (int | None): Positive M4.1 prepared-image batch.
        m41_activation_checkpointing (bool): Enable M4.1 head activation
            checkpointing; required for the M4.1 backend.
        qformer_version (str): M1.8 scorer head -- "v8" (single-frame) or the
            cube-native heads "v11"/"v12" (late fusion, ScoreHead2), "v13" (early
            fusion, LinearFrameMerge), "v14" (M2.2 cross-cube temporal
            redundancy), "v15" (C2 lean post-backbone temporal-redundancy: an
            iterated vector residual ``f_gate * r`` reusing the v8 ScoreHead),
            "v16" (pre-backbone temporal-context / relevance enrichment),
            "v17" (per-layer temporal-context (relevance) sublayer before each
            Q-Former layer's cross-attn (interleaved v16)), and "v18" (C3
            redundancy -- same architecture as v15 but the redundancy head takes
            the attention output as a direction and recovers its magnitude by
            projection (no ridge hyperparameter)), and "v19" (training-free Gram
            redundancy penalty -- no learned temporal params; beta/ridge are
            inference knobs, beta=0 recovers v8).
            v11/v12/v13/v14/v15/v16/v17/v18/v19 require ``pruner_checkpoint``.
        pruner_checkpoint (str | None): M1.8 scorer checkpoint override; None
            resolves (in build_models) to the deployed v8 ckpt (v8 only).
        temporal_w_past (int): v14/v15/v16 cross-cube window backward (cubes);
            8 default. Must match the loaded checkpoint's recorded window.
        temporal_w_future (int): v14/v15/v16 cross-cube window forward (cubes);
            0 default (causal).
        c2_num_iters (int): v15 (C2) / v18 (C3) inner residual iteration count;
            8 default.
        freeze_level (FreezeLevel): Staged-unfreeze regime -- ``qformer``
            (historical) or ``temporal_only`` (Stage-1).
        limit_train_rows (int | None): Optional deterministic post-split
            train-row cap for the Phase-1 exploration subsample.
        subsample_seed (int): Seed for the deterministic train-row subsample.
        budget_kind (BudgetKind): Budget-reward definition (prune-ratio vs prob).
        reward_combine (RewardCombine): Accuracy/budget combination.
        reward_gamma (float): Product-combine accuracy/budget balance in [0, 1].
        pruner_dropout (float): Scorer training dropout in [0, 1); 0.0 disables.
        acc_transform (AccTransform): Regulated-accuracy transform of the ``acc``
            reward component; ``none`` (default) leaves ``acc`` unchanged.
        reg_drop_point (float): Regulation threshold ``d`` in ``[0, 1]``.
        reg_smoothness (float): Positive smoothstep transition width below ``d``.
        reg_sharpness (float): Positive sigmoid steepness centered at ``d``.
        lift_start (float): Regulation strength at step 0, in ``[0, 1]``.
        lift_end (float): Regulation strength at the final step, in ``[0, 1]``.
        flexible_world_size (bool): Standalone-validation escape hatch allowing
            1..DEFAULT_WORLD_SIZE ranks (with global_batch_size == world_size);
            training leaves this False to keep the fixed DP8 contract.
        tile_fit (str): v6 scorer tiling policy -- ``"overlap"`` (default, v5) or
            ``"stretch"`` (exact tiling + area-resampled logits).
        text_chunk_max_content_tokens (int): v6 per-chunk SigLIP content-token
            budget for the scorer prompt; 252 (the v5 value) by default.
        coarse_m (int): v6 coarse whole-frame tokens per 256 px tile side; 0
            (finest-only, v5) by default, or an even value in ``[2, 16]`` to add
            the always-kept coarse tier beside the pruned fine grid.

    Returns:
        TrainConfig: Frozen validated experiment configuration.
    """
    resolved_geometry: GeometryConfig = geometry or GeometryConfig()
    config: TrainConfig = TrainConfig(
        split_manifest=Path(split_manifest),
        output_dir=Path(output_dir),
        resume_from=Path(resume_from) if resume_from is not None else None,
        geometry=resolved_geometry,
        lambda_cost=float(lambda_cost),
        group_size=group_size,
        entropy_coef=entropy_coef,
        epochs=epochs,
        learning_rate=learning_rate,
        leaky_alpha=leaky_alpha,
        leaky_beta=leaky_beta,
        weight_decay=weight_decay,
        warmup_fraction=warmup_fraction,
        gradient_clip=gradient_clip,
        world_size=world_size,
        global_batch_size=global_batch_size,
        grad_accum_steps=grad_accum_steps,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        seed=seed,
        score_chunk_size=score_chunk_size,
        max_visual_tokens=max_visual_tokens,
        data_mode=data_mode,
        mcqa_answer_scoring_mode=mcqa_answer_scoring_mode,
        open_ended_answer_scoring_mode=open_ended_answer_scoring_mode,
        max_answer_tokens=max_answer_tokens,
        include_terminal_token_in_reward=include_terminal_token_in_reward,
        answer_projection_chunk_rows=answer_projection_chunk_rows,
        model_id=model_id,
        model_revision=model_revision,
        reward_mode=reward_mode,
        distill_row_filter=distill_row_filter,
        teacher_cache_dir=(
            Path(teacher_cache_dir) if teacher_cache_dir is not None else None
        ),
        kl_top_k=kl_top_k,
        kl_temp=kl_temp,
        kl_reward_temp=kl_reward_temp,
        frame_pool=frame_pool,
        text_window_policy=text_window_policy,
        score_every_frame=score_every_frame,
        pruner_backend=pruner_backend,
        m41_export_dir=(Path(m41_export_dir) if m41_export_dir is not None else None),
        m41_expected_contract_sha256=m41_expected_contract_sha256,
        m41_expected_route=m41_expected_route,
        m41_expected_vision_position_mode=m41_expected_vision_position_mode,
        m41_geometry_contract=m41_geometry_contract,
        m41_head_scope=m41_head_scope,
        m41_frame_pool=m41_frame_pool,
        m41_frame_batch_size=m41_frame_batch_size,
        m41_activation_checkpointing=m41_activation_checkpointing,
        qformer_version=qformer_version,
        pruner_checkpoint=pruner_checkpoint,
        temporal_w_past=temporal_w_past,
        temporal_w_future=temporal_w_future,
        c2_num_iters=c2_num_iters,
        freeze_level=freeze_level,
        limit_train_rows=limit_train_rows,
        subsample_seed=subsample_seed,
        budget_kind=budget_kind,
        reward_combine=reward_combine,
        reward_gamma=reward_gamma,
        pruner_dropout=pruner_dropout,
        acc_transform=acc_transform,
        reg_drop_point=reg_drop_point,
        reg_smoothness=reg_smoothness,
        reg_sharpness=reg_sharpness,
        lift_start=lift_start,
        lift_end=lift_end,
        reg_smoothness_end=reg_smoothness_end,
        prune_mode=prune_mode,
        flexible_world_size=flexible_world_size,
        tile_fit=tile_fit,
        text_chunk_max_content_tokens=text_chunk_max_content_tokens,
        coarse_m=coarse_m,
    )
    return config
