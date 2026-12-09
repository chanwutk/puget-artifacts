# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""M1.8 Q-Former backend and its scorer-specific helpers."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Optional, TYPE_CHECKING

import torch
from loguru import logger as eval_logger
from PIL import Image
from stove.paths import checkpoints_root
from stove.pruner_heads import derive_score_every_frame
from stove.selection import EstimatorBase, GatePass, make_estimator

from eval.models.multires.backends.common.base import MultiResBackend
from eval.models.multires.backends.common.fixed_k import select_fixed_k_mask
from eval.models.multires.context_clamp import (
    clamp_keep_to_context,
    ClampResult,
    context_token_budget,
)
from eval.models.multires.geom import (
    COARSE_GRID,
    coarse_scale_spec,
    QWEN_GROUP_PX,
    ScaleSpec,
)
from eval.models.multires.tile_geom import (
    coarse_grid_for,
    FramePool,
    TILE_PX as SIGLIP_TILE_PX,
    TileFit,
)

if TYPE_CHECKING:
    from stove.m18_scorer import SiglipTextWindowPolicy


# Default cube frame-pair reduction for the eval path. Training-side defaults
# remain owned by their respective experiment configs.
DEFAULT_EVAL_FRAME_POOL: FramePool = "max_mean"

# Prompt-conditioning controls for the legacy Q-Former backend.
GENERIC_PROMPT: str = "Find anything important"
QFORMER_PROMPT_MODES: dict[str, str | None] = {
    "real": None,
    "vista_question": None,
    "empty": "",
    "generic": GENERIC_PROMPT,
}


def _derive_m18_config(checkpoint_path: str) -> dict[str, Any]:
    """Read the arch config the M1.8 scorer embedded in its checkpoint.

    ``M18Scorer.save_trainable`` writes ``asdict(self.config)`` under the
    ``"config"`` key, so we can construct the scorer to match the weights
    without dir-name parsing. Returns the subset ``Siglip2TilePruner``
    needs.
    """
    # ``weights_only=False``: M1.8 checkpoints store a full training-state
    # dict (arch config + tensors), not just a tensor state_dict, so the
    # (PyTorch >= 2.6) safe-unpickler would reject it. The checkpoint path is
    # trusted (our own training output). Explicit kwarg silences the
    # torch>=2.6 FutureWarning.
    state: dict[str, Any] = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    cfg: dict[str, Any] = state.get("config", {})
    keys: tuple[str, ...] = (
        "siglip_vision_id",
        "siglip_text_id",
        "num_visual_layers",
        "num_qformer_layers",
        "num_learned_queries",
        "enable_patch_self_attn",
        "qformer_version",
        "scorer_arch",
        # Cross-cube window. Omitting these was silent corruption for the native
        # 2-frame heads: Siglip2TilePruner defaults to TEMPORAL_W_PAST=8 while
        # v15/v17 were TRAINED at 4, so a policy loaded here ran with double the
        # temporal context it learned under -- no error, just wrong numbers. The
        # prune wrapper never hit this because gen_bench_slurm reads the same
        # values off the checkpoint contract and emits them explicitly; this
        # reader simply dropped them. Every M2.4 policy.pt carries all three.
        "temporal_w_past",
        "temporal_w_future",
        "c2_num_iters",
    )
    return {k: cfg[k] for k in keys if k in cfg}


def _require_choice(name: str, value: str, allowed: tuple[str, ...]) -> str:
    """Validate an enum-like model arg, raising with the accepted values.

    A free function rather than inline ``if``s in ``QformerBackend.__init__``:
    that constructor is already at the C901 ceiling, and each added knob costs
    another branch. Raising here also keeps the message uniform, which matters
    because these arrive as strings from ``--model_args`` where a typo would
    otherwise fall through to the default and silently run the wrong arm.

    Args:
        name (str): Parameter name, for the message.
        value (str): The supplied value.
        allowed (tuple[str, ...]): Accepted values.

    Returns:
        str: *value*, unchanged.

    Raises:
        ValueError: If *value* is not in *allowed*.
    """
    if value not in allowed:
        raise ValueError(f"{name} must be {'|'.join(allowed)}, got {value!r}")
    return value


def _random_logits(
    grid_t: int, gh: int, gw: int, prompt: str, device: torch.device | str
) -> torch.Tensor:
    """Uniform random scores over the finest grid, deterministic per sample.

    Seeded from the prompt and the grid so a re-run, a requeue, or a different
    slice ordering reproduces the same selection. A wall-clock or global-RNG
    seed would make the arm unreproducible, and an unreproducible control cannot
    be compared against anything.

    Uniform over ALL fine groups rather than per-frame: the qformer arm at
    ``keep_window=0`` selects frame-globally, so the control has to as well, or
    the comparison confounds "random vs learned" with "per-frame vs global".
    Feeding these through the same ``grouped_topk`` guarantees that.

    Args:
        grid_t (int): Temporal cubes.
        gh (int): Merged-group rows.
        gw (int): Merged-group columns.
        prompt (str): The sample's prompt, used only as a seed ingredient.
        device (torch.device | str): Where the selection math runs.

    Returns:
        torch.Tensor: ``(grid_t, gh, gw)`` float32 scores in [0, 1).
    """
    digest: str = hashlib.sha256(
        f"{prompt}|{grid_t}x{gh}x{gw}".encode("utf-8")
    ).hexdigest()
    generator: torch.Generator = torch.Generator(device="cpu")
    generator.manual_seed(int(digest[:16], 16) % (2**63))
    scores: torch.Tensor = torch.rand(
        (grid_t, gh, gw), generator=generator, dtype=torch.float32
    )
    return scores.to(device)


def _tile_phase_index(length: int, period: float, bins: int) -> torch.Tensor:
    """Bin each position along an axis by where it sits inside a tile.

    Args:
        length (int): Axis length in merged groups.
        period (float): Tile period in group units. Fractional whenever the
            scorer's grid and Qwen's grid disagree, which is the normal case.
        bins (int): Number of phase bins.

    Returns:
        torch.Tensor: ``(length,)`` int64 bin indices.
    """
    pos: torch.Tensor = torch.arange(length, dtype=torch.float32)
    return torch.clamp(
        ((pos % period) / period * bins).long(), max=bins - 1
    )  # (length,)


def _subtract_tile_bias(
    logits: torch.Tensor, tile_fit: TileFit, bins: int = 8
) -> torch.Tensor:
    """Remove the component of the score field explained by within-tile position.

    Estimates the mean logit at each of ``bins x bins`` positions inside a tile,
    pooling over every tile and every cube of this video, and subtracts it. The
    estimate is zero-mean, so the field's overall level -- and therefore the
    top-k threshold's meaning -- is unchanged; only the positional pattern goes.

    Deliberately low capacity: 64 numbers against thousands of groups, so it can
    only remove a bias that is the same function of tile position everywhere. It
    cannot fit content, which is what makes it a safe correction rather than a
    learned reweighting.

    Args:
        logits (torch.Tensor): ``(L, gh, gw)`` raw scorer logits.
        tile_fit (TileFit): Tiling policy; under ``"stretch"`` the tile period
            in output-grid units is fractional, which the phase binning handles.
        bins (int): Phase bins per axis.

    Returns:
        torch.Tensor: ``(L, gh, gw)`` de-biased logits.
    """
    _, gh, gw = logits.shape
    # Period of the tile grid measured in OUTPUT groups. Under "stretch" the
    # frame is scored at a whole number of tiles and resampled back, so the
    # seams land every (groups_per_tile * gh / stretched_groups) output cells.
    groups_per_tile: int = SIGLIP_TILE_PX // QWEN_GROUP_PX

    def _period(groups: int) -> float:
        """Tile period along one axis, in output-group units.

        Args:
            groups (int): Axis length in output merged groups.

        Returns:
            float: The period.
        """
        if tile_fit != "stretch":
            return float(groups_per_tile)
        tiles: int = max(1, math.ceil(groups / groups_per_tile))
        return groups_per_tile * groups / (tiles * groups_per_tile)

    ph_r: torch.Tensor = _tile_phase_index(gh, _period(gh), bins).to(logits.device)
    ph_c: torch.Tensor = _tile_phase_index(gw, _period(gw), bins).to(logits.device)
    cell: torch.Tensor = (ph_r[:, None] * bins + ph_c[None, :]).reshape(-1)  # (gh*gw,)

    flat: torch.Tensor = logits.reshape(logits.shape[0], -1).float()  # (L, gh*gw)
    counts: torch.Tensor = torch.bincount(cell, minlength=bins * bins).clamp(min=1)
    sums: torch.Tensor = torch.zeros(
        bins * bins, device=logits.device, dtype=torch.float32
    ).index_add_(0, cell, flat.sum(dim=0))
    means: torch.Tensor = sums / (counts.to(sums.dtype) * flat.shape[0])
    # Centre on the profile's GRID mean, not the unweighted mean of the 64
    # cells. Under a fractional tile period the phase bins cover unequal numbers
    # of groups, so those two differ -- and an off-centre profile would shift
    # the whole field, which is silent under top-k but would quietly rescale any
    # before/after comparison of the scores themselves.
    grid: torch.Tensor = means[cell].reshape(gh, gw)
    profile: torch.Tensor = grid - grid.mean()
    return logits - profile.to(logits.dtype)[None, :, :]


class QformerBackend(MultiResBackend):
    """Trained M1.8 SigLIP2 qformer (fine) + always-kept coarse 4x4.

    Scale 0 (coarse): whole frame -> 128x128 -> Qwen merged 4x4, all 16
    groups kept (``encode_all_patches`` + ``merge_all_groups``).
    Scale 1 (fine): qformer scores the native ``(gh, gw)`` merged grid ->
    frame-global top-k STE keep -> ``encode_kept_patches`` on the base
    processor pixels -> ``merge_alive_groups``. The fine tokens carry an
    STE score gate (identity in forward).

    Attributes:
        host (Any): Owning Qwen multires wrapper.
        keep_ratio (float): Fraction of finest-grid groups retained.
    """

    def __init__(
        self,
        host: Any,
        *,
        keep_ratio: float = 0.2,
        keep_window: int = 0,
        qformer_checkpoint: str | None = None,
        score_every_frame: bool | None = None,
        prompt_mode: str = "real",
        text_window_policy: SiglipTextWindowPolicy = "truncate",
        text_chunk_max_content_tokens: int = 252,
        include_coarse: bool = True,
        coarse_m: int = 0,
        coarse_in_budget: bool = False,
        frame_pool: FramePool = DEFAULT_EVAL_FRAME_POOL,
        tile_fit: TileFit = "overlap",
        blackout: bool = False,
        noise: bool = False,
        dim: bool = False,
        blackout_embed: bool = False,
        dim_embed: bool = False,
        dim_embed_black: bool = False,
        gate_mode: str = "none",
        gate_threshold: float = 0.0,
        leaky_alpha: float = 0.1,
        leaky_beta: float = 1.0,
        # M3.3.1 runtime-only scorer knobs; both default OFF so an omitting
        # model_args string reaches byte-identical code.
        scorer_channels_last: bool = False,
        scorer_compile: bool = False,
        # M3.3 tile-seam remedy; OFF by default so an omitting model_args string
        # reaches byte-identical code.
        tile_debias: str = "none",
        # M3.3 control arm; "qformer" is the shipped behaviour.
        score_mode: str = "qformer",
    ) -> None:
        """Load the scorer and configure its selection policy.

        Args:
            host (Any): Owning Qwen multires wrapper.
            keep_ratio (float): Fraction of finest-grid groups to retain.
            keep_window (int): Cubes per top-k window; zero means global.
            qformer_checkpoint (str | None): Scorer checkpoint path.
            score_every_frame (bool | None): Score both frames before pooling;
                when omitted, derive the setting from the checkpoint head.
            prompt_mode (str): Scorer text mode, including ``vista_question``.
            text_window_policy (SiglipTextWindowPolicy): Long-query handling.
            text_chunk_max_content_tokens (int): Content tokens per text chunk.
            include_coarse (bool): Emit the always-kept coarse scale.
            coarse_m (int): Tile-proportional coarse-grid parameter.
            coarse_in_budget (bool): Charge coarse tokens to the total budget.
            frame_pool (FramePool): Adjacent-frame logit reduction.
            tile_fit (TileFit): Scorer tiling geometry policy.
            blackout (bool): Pixel-zero dropped-patch ablation.
            noise (bool): Pixel-noise dropped-patch ablation.
            dim (bool): Pixel-dimming dropped-patch ablation.
            blackout_embed (bool): Embedding-zero ablation.
            dim_embed (bool): Embedding-dimming ablation.
            dim_embed_black (bool): Black-embedding blend ablation.
            gate_mode (str): Hard, threshold, or leaky gate mode.
            gate_threshold (float): Logit threshold for adaptive selection.
            leaky_alpha (float): Dropped-token multiplier for leaky gates.
            leaky_beta (float): Gate temperature for the leaky estimator.
            scorer_channels_last (bool): Enable the scorer's NHWC runtime path.
            scorer_compile (bool): Compile the scorer image encoder.
            tile_debias (str): Optional within-tile score debiasing.
            score_mode (str): Learned Q-Former or deterministic random control.

        Returns:
            None.

        Raises:
            ValueError: Any option combination or enum value is invalid.
            FileNotFoundError: The selected checkpoint cannot be resolved.
        """
        super().__init__(host)
        # M3.3: replace the scorer's logits with RANDOM ones, changing nothing
        # else -- same budget arithmetic, same coarse tier, same frame-global
        # top-k, same context clamp. It is the control the v3 A/B is missing:
        # every scorer variant we have tried scores the same as every other, and
        # without a random arm those nulls cannot distinguish "all these scorers
        # are equally good" from "selection does not matter at this budget".
        #
        # The scorer forward pass is SKIPPED, not computed-and-discarded, which
        # is what a real random pruner would do -- so this arm's runtime is
        # genuinely cheaper than the qformer arms by the scorer's cost, and its
        # timings are NOT a like-for-like runtime comparison with them.
        self._score_mode: str = _require_choice(
            "score_mode", score_mode, ("qformer", "random")
        )
        # M3.3: subtract the scorer's within-tile positional bias before top-k.
        #
        # The scorer encodes each 256 px tile independently and every tile gets
        # the SAME positional embedding, so anything it learns as a function of
        # position-inside-a-tile is stamped identically into every tile --
        # a content-blind pattern repeating at the tile period. Measured on the
        # RL-trained v13 scorer that component is 25% of score-field variance
        # (2.4% pre-RL) and reaches +1.8 sd at one corner of every tile.
        #
        # "auto" estimates the profile from THIS video's own logits, so it needs
        # no fitted table, no extra parameters and no retraining; it is a
        # self-calibrating correction costing one bincount per sample. Offline
        # it removes ~59% of the seam periodicity and moves ~50% of the kept
        # set, which is why its accuracy has to be measured rather than assumed.
        self._tile_debias: str = _require_choice(
            "tile_debias", tile_debias, ("none", "auto")
        )
        # M1.4.4 finest-only ablation. include_coarse=False drops the always-kept
        # coarse 4x4 whole-frame scale, emitting ONLY the pruned fine (gh, gw) grid
        # (single-scale, coverage-center identity). blackout=True marks the fine
        # ScaleSpec so the wrapper zeros the non-selected patches' pixels + dense
        # encodes + keeps all tokens (no attention mask) instead of pruning them --
        # the leak-free info-removal probe. Both default to the classic coarse+fine
        # prune behavior, so the plain "qformer" backend is unchanged.
        self._include_coarse: bool = bool(include_coarse)
        # M1.4.6 tile-proportional coarse scale. 0 (default) = the legacy fixed
        # COARSE_GRID (4x4 merged, a square 128x128 resize) -- byte-identical to
        # every pre-M1.4.6 run. >0 (even) = a coarse grid tied to the SigLIP2 tile
        # grid via tile_geom.coarse_grid_for, so the coarse tier scales with input
        # resolution and preserves aspect instead of being a fixed 16 tokens that
        # shrinks from 1.67% of the finest grid at 1280x768 to 0.42% at 2560x1536.
        self._coarse_m: int = int(coarse_m)
        # M1.4.6 budget accounting. False (default) = the legacy FREE RIDER, where
        # the always-kept coarse tier sits OUTSIDE the top-K so total tokens are
        # keep_ratio*finest + coarse. True = the coarse tokens are subtracted from
        # the keep budget, so finest-only / m=2 / m=4 are token-IDENTICAL and the
        # comparison measures allocation rather than volume.
        self._coarse_in_budget: bool = bool(coarse_in_budget)
        if self._coarse_m:
            # Validate eagerly (the frame-size-dependent part is re-checked per
            # video in plan_scales) so a bad model_arg fails at load, not 20
            # minutes into a slice.
            coarse_grid_for(SIGLIP_TILE_PX, SIGLIP_TILE_PX, self._coarse_m)
        elif self._include_coarse:
            # DEPRECATED (M1.4.6). coarse_m=0 keeps the legacy fixed 4x4 coarse
            # grid, which does not scale with input resolution -- 16 tokens is
            # 1.67% of the finest grid at 1280x768 but 0.42% at 2560x1536, so
            # "global context" silently means something different in every cell
            # of a resolution sweep. It also squashes a 5:3 frame to 1:1. Still
            # honoured, because changing it would break byte-identity with every
            # already-fired M1.4.0 / M1.4.4 / M2.1.3 cell; new sweeps should pass
            # an explicit even coarse_m (see tile_geom.coarse_grid_for).
            # The grid is interpolated from COARSE_GRID rather than spelled "4x4"
            # so the warning can never disagree with the constant the fallback
            # actually uses (and so the re-export above is a real reference, not
            # a lint-suppressed one).
            eval_logger.warning(
                f"[qformer backend] coarse_m is unset -> legacy fixed "
                f"{COARSE_GRID}x{COARSE_GRID} coarse grid. DEPRECATED: it does "
                "not scale with resolution (1.67% of the finest grid at 1280x768 "
                "vs 0.42% at 2560x1536) and squashes aspect. Pass an explicit "
                "even coarse_m (2..16) for the tile-proportional grid."
            )
        if self._coarse_m and not self._include_coarse:
            raise ValueError(
                f"coarse_m={self._coarse_m} sets the coarse scale's geometry but "
                "pruner=qformer_finest drops the coarse scale entirely; use "
                "pruner=qformer for the m2/m4 arms."
            )
        if self._coarse_in_budget and gate_mode == "threshold":
            raise ValueError(
                "coarse_in_budget=True is meaningless with gate_mode='threshold': "
                "there is no fixed budget to subtract the coarse tier from, and "
                "trimming the policy's own picks to pay for it would override a "
                "learned decision. The coarse tier rides on top; its cost is "
                "deterministic (m**2/256 of the finest grid) and belongs on the "
                "plot's budget axis."
            )
        if self._coarse_in_budget and not self._include_coarse:
            raise ValueError(
                "coarse_in_budget=True is meaningless without a coarse scale "
                "(pruner=qformer_finest); the finest-only arm already spends the "
                "whole keep_ratio budget on fine tokens."
            )
        self._blackout: bool = bool(blackout)
        # M1.4.4 noise arm: fill the non-selected patches' pixels with a fixed
        # deterministic noise vector instead of zeroing them (blackout). Same dense
        # keep-all-tokens realization; only the fill value differs.
        self._noise: bool = bool(noise)
        # M1.4.4 dim arm: MULTIPLY the non-selected patches' pixels by 0.1 (soft
        # occlusion) instead of overwriting them. Same dense keep-all realization.
        self._dim: bool = bool(dim)
        # M1.4.4 blackout-2 arm (v0): occlude at the PATCH-EMBEDDING level -- run
        # patch_embed on the full grid, then zero the non-selected patches' OUTPUT
        # embeddings (vs blackout's pixel-zeroing, which leaves the conv bias). Same
        # dense keep-all realization; only the occlusion site/value differ.
        self._blackout_embed: bool = bool(blackout_embed)
        # M1.4.4 dim-2 arm (v0 sibling of blackout_embed): occlude at the
        # PATCH-EMBEDDING level, but MULTIPLY the non-selected patches' patch_embed
        # output by 0.1 instead of zeroing it. Same dense keep-all realization.
        self._dim_embed: bool = bool(dim_embed)
        # M1.4.4 dim-3 arm (sibling of dim_embed): patch-embedding-level soft
        # occlusion, but BLEND each dropped patch toward the true-black-patch
        # embedding instead of toward the zero vector. Same dense keep-all
        # realization.
        self._dim_embed_black: bool = bool(dim_embed_black)
        # blackout / noise / dim / blackout_embed / dim_embed / dim_embed_black all
        # realize the SAME keep-all (dense, no attention mask) scale, differing only
        # in HOW the non-selected patches are occluded, so at most one may be enabled.
        _occ: tuple[bool, ...] = (
            self._blackout,
            self._noise,
            self._dim,
            self._blackout_embed,
            self._dim_embed,
            self._dim_embed_black,
        )
        if sum(_occ) > 1:
            raise ValueError(
                "blackout, noise, dim, blackout_embed, dim_embed, and "
                "dim_embed_black are mutually exclusive (each occludes the "
                "non-selected patches); enable at most one."
            )
        # M2.1.3 opt-in dense LEAKY soft-gate at inference. gate_mode="leaky"
        # keeps EVERY fine token (dense, all-kept) and multiplies each by the
        # training LeakyGateEstimator gate (above thr -> sigmoid(logit); below ->
        # alpha*sigmoid(logit)); gate_mode="none" (default) is the classic
        # hard-prune path -- byte-identical to before. The estimator's gate math
        # is the single source of truth (stove.selection), reused verbatim so
        # inference matches the training forward.
        # gate_mode "leaky" (kept x sigmoid(logit)) or "leaky2" (kept x 1.0) select
        # the matching estimator; "none" is the classic hard-prune path.
        if gate_mode not in ("none", "leaky", "leaky2", "threshold"):
            raise ValueError(
                "gate_mode must be 'none', 'leaky', 'leaky2' or 'threshold'; "
                f"got {gate_mode!r}"
            )
        self._gate_mode: str = str(gate_mode)
        # Deploy-time gate threshold, in LOGIT space. 0.0 == sigmoid(logit) > 0.5
        # == the operating point the policy was trained at, so the default keeps
        # every existing cell byte-identical.
        #
        # Sweeping it turns one trained policy into a cost/accuracy CURVE without
        # retraining: logit(p) = ln(p/(1-p)), so p = .125/.25/.5/.75/.875 maps to
        # -1.9459/-1.0986/0/+1.0986/+1.9459. Higher threshold = more selective =
        # fewer tokens kept.
        #
        # Rejected outright when the gate is not the threshold gate. ``make_backend``
        # silently drops unknown keys, and a value that is accepted-but-ignored is
        # the worst case here: five thresholds would produce five IDENTICAL result
        # sets under five different directory names.
        gate_threshold_f: float = float(gate_threshold)
        if not math.isfinite(gate_threshold_f):
            raise ValueError(f"gate_threshold must be finite; got {gate_threshold!r}")
        if gate_threshold_f != 0.0 and self._gate_mode != "threshold":
            raise ValueError(
                f"gate_threshold={gate_threshold_f} requires gate_mode='threshold'; "
                f"got gate_mode={self._gate_mode!r}, where it would be silently "
                "ignored while still naming the results directory as if it applied."
            )
        self._gate_threshold: float = gate_threshold_f
        self._is_gated: bool = self._gate_mode in ("leaky", "leaky2")
        if self._is_gated and self._include_coarse:
            # The always-kept coarse tier would sit at full magnitude beside the
            # gated fine tokens, diluting the gate -- gated modes are finest-only.
            raise ValueError(
                f"gate_mode={self._gate_mode!r} requires the finest-only backend "
                "(pruner=qformer_finest, include_coarse=False)."
            )
        self._leaky_alpha: float = float(leaky_alpha)
        self._leaky_beta: float = float(leaky_beta)
        # Dense modes use the same keep-ratio-derived estimator as training.
        self._leaky_estimator: Optional[EstimatorBase] = (
            make_estimator(
                self._gate_mode,
                leaky_alpha=self._leaky_alpha,
                leaky_beta=self._leaky_beta,
            )
            if self._gate_mode in ("leaky", "leaky2")
            else None
        )
        # Prompt-conditioning ablation: which text query the scorer sees.
        # Validate BEFORE the heavy scorer import so a bad mode fails fast.
        if prompt_mode not in QFORMER_PROMPT_MODES:
            raise ValueError(
                f"prompt_mode must be one of {sorted(QFORMER_PROMPT_MODES)}; "
                f"got {prompt_mode!r}"
            )
        self._prompt_mode: str = prompt_mode
        self._prompt_override: str | None = QFORMER_PROMPT_MODES[prompt_mode]
        self._text_window_policy: SiglipTextWindowPolicy = text_window_policy
        self._text_chunk_max_content_tokens: int = int(text_chunk_max_content_tokens)

        from eval.models.qwen35_prune.methods.siglip2_tile import Siglip2TilePruner

        # Resolve lazily (not as a default arg) so importing this module
        # doesn't require $STOVE_CHECKPOINTS to be set. siglip2-8-pa-v8 = 8
        # SigLIP2 layers, qformer v8 head, K=16 learned queries, WITH
        # patch-self-attn ("-pa-"; the non-"-pa-" siglip2-8-v8 is the no-PSA
        # twin). The exact arch (incl. enable_patch_self_attn=True) is read back
        # from the checkpoint by _derive_m18_config, so this path is the only
        # thing to change.
        default_ckpt: Path = (
            checkpoints_root() / "m18_pruner" / "siglip2-8-pa-v8" / "stage3" / "best.pt"
        )
        ckpt: str = _resolve_checkpoint(qformer_checkpoint or str(default_ckpt))
        arch: dict[str, Any] = _derive_m18_config(ckpt)
        # score_every_frame (M1.4.0 axis 1): score BOTH frames of each cube and
        # max-pool per merged-group (keep if salient in EITHER frame) -- the correct
        # setting for single-frame heads (v8). None (default) derives it from the
        # checkpoint's head version (v8 -> True; native 2-frame heads -> False, which
        # ignore it anyway); an explicit bool overrides. False = legacy leader-only
        # (doubles the SigLIP2 vision batch when True).
        self._score_every_frame: bool = (
            bool(score_every_frame)
            if score_every_frame is not None
            else derive_score_every_frame(str(arch["qformer_version"]))
        )
        eval_logger.info(
            f"[qformer backend] checkpoint={ckpt} arch={arch} "
            f"score_every_frame={self._score_every_frame} "
            f"prompt_mode={self._prompt_mode!r} "
            f"text_window_policy={self._text_window_policy!r} "
            f"text_chunk_max_content_tokens={self._text_chunk_max_content_tokens} "
            f"keep_window={int(keep_window)}"
        )
        self.keep_ratio: float = float(keep_ratio)
        # M1.4.0 granularity axis: cubes per keep-budget window. 0 = whole-video
        # frame-global top-K (default / unchanged); 16 = per-16-cube (32-frame)
        # windows. Applied in plan_scales via stove.topk.grouped_topk.
        self._keep_window: int = int(keep_window)
        # Siglip2TilePruner owns the scorer + tiling + _score_leaders.
        # frame_pool (M1.4.6): how the two frames of a cube are reduced to one
        # score. Raw-logit reduction, applied before sigmoid/top-k inside
        # _score_leaders; "max" is the historical default so omitting it leaves
        # every prior experiment unchanged. Moot when score_every_frame is False
        # or the head fuses both frames natively (v11+).
        self._frame_pool: FramePool = frame_pool
        # M1.4.6 tiling policy. "overlap" (default) is the shipped behaviour, so
        # omitting this leaves every existing cell byte-identical; "stretch"
        # resizes the scorer's frame up to exact tiling and area-resamples the
        # logits back onto Qwen's grid. Purely a SCORER concern -- the coarse
        # scale never goes through the tiler, so this is orthogonal to coarse_m.
        self._tile_fit: TileFit = tile_fit
        self._pruner = Siglip2TilePruner(
            device=host._device,
            checkpoint_path=ckpt,
            keep_ratio=float(keep_ratio),
            text_window_policy=self._text_window_policy,
            text_chunk_max_content_tokens=self._text_chunk_max_content_tokens,
            frame_pool=frame_pool,
            tile_fit=tile_fit,
            channels_last=bool(scorer_channels_last),
            compile_scorer=bool(scorer_compile),
            **arch,
        )
        # Per-sample context-clamp record, read back by the wrapper
        # (``qwen35_multires``) via getattr and persisted as mr_context_clamped /
        # mr_kept_before_clamp / mr_tokens_before_clamp. Declared here (rather
        # than sprung into existence inside plan_scales) so the attribute always
        # exists and so the arms that never clamp -- leaky/leaky2 and the
        # occlusion arms -- read as an explicit ``None`` instead of leaking the
        # previous sample's record.
        self._last_context_clamp: Optional[ClampResult] = None

    def num_scales(self) -> int:
        """Return the configured number of emitted scales.

        Returns:
            int: Two with the coarse tier, otherwise one.
        """
        return 2 if self._include_coarse else 1

    def _clamp_to_context(
        self,
        logits: torch.Tensor,  # (L, gh, gw) leader logits, detached
        keep_grid: torch.Tensor,  # (L, gh, gw) bool selection to clamp
        coarse_tokens: int,
    ) -> torch.Tensor:  # (L, gh, gw) bool
        """Drop the lowest-scoring kept groups until the bill fits the window.

        One entry point for BOTH the adaptive (``gate_mode="threshold"``) and the
        fixed-k selections, so the two cannot drift apart on the budget, the
        ranking, or the bookkeeping. The ranking lives in
        :func:`~eval.models.multires.context_clamp.clamp_keep_to_context`; this
        method only records the outcome and says so out loud.

        Recording is not optional: a clamped sample packs a keep the cell did not
        ask for, so ``self._last_context_clamp`` has to reach the results row
        (the wrapper turns it into ``mr_context_clamped`` /
        ``mr_kept_before_clamp`` / ``mr_tokens_before_clamp``) rather than being
        inferable only from a log nobody parses.

        Args:
            logits (torch.Tensor): ``(L, gh, gw)`` per-group leader logits --
                the same scores the selection ranked by, already detached. Only
                their relative order among kept groups is used, so logits and
                sigmoid probabilities give identical survivors.
            keep_grid (torch.Tensor): ``(L, gh, gw)`` bool selection to clamp.
            coarse_tokens (int): ``L * coarse_gh * coarse_gw`` always-kept coarse
                tokens, or ``0`` for a finest-only arm. Charged against the
                budget but never dropped (they are always-kept by construction).

        Returns:
            torch.Tensor: ``(L, gh, gw)`` bool. The **same object** as
            ``keep_grid`` when the bill already fit -- so a cell under the limit
            is bit-for-bit unaffected -- otherwise a strict subset of it.

        Raises:
            RuntimeError: Propagated from ``clamp_keep_to_context`` when the
                coarse tier ALONE exceeds the budget. Dropping fine groups cannot
                help then; the fix is fewer frames or a smaller ``coarse_m``.
        """
        clamp: ClampResult = clamp_keep_to_context(logits, keep_grid, coarse_tokens)
        self._last_context_clamp = clamp
        if clamp.clamped:
            # Fixed-k gets an extra sentence: the rung's LABEL (keep_ratio) no
            # longer describes what it packed, and a Pareto/ladder plot reads
            # rungs BY label. The metrics above make that recoverable per
            # sample; this line makes it visible in the job log without parsing
            # the timings row.
            #
            # f-string, not loguru's lazy ``("...{}", arg)`` form: loguru
            # formats with ``str.format``, so the printf-style placeholders this
            # warning used to carry were never substituted at all.
            what: str = (
                f"adaptive gate, thr={self._gate_threshold:g}"
                if self._gate_mode == "threshold"
                else (
                    f"fixed k={self.keep_ratio:g} -- this sample's EFFECTIVE keep "
                    "is BELOW its label"
                )
            )
            eval_logger.warning(
                f"context clamp [{what}]: kept {clamp.kept_before} fine groups "
                f"({clamp.tokens_before} tokens incl. coarse), above the "
                f"{context_token_budget()} budget; reduced to {clamp.kept_after} "
                f"fine groups ({clamp.tokens_after} tokens). This sample's keep "
                "is what the clamp allowed, not what the cell asked for."
            )
        return clamp.mask

    def plan_scales(
        self,
        frames: list[Image.Image],
        prompt: str,
        base_inputs: Any,
        *,
        question: str | None = None,
    ) -> list[ScaleSpec]:
        """Score native groups and emit shared fixed-K scale decisions.

        Args:
            frames (list[Image.Image]): Decoded frames in temporal order.
            prompt (str): Host-formatted prompt.
            base_inputs (Any): Qwen processor outputs defining the native grid.
            question (str | None): Bare dataset question used only by
                ``prompt_mode='vista_question'``.

        Returns:
            list[ScaleSpec]: Optional coarse scale followed by the fine scale.

        Raises:
            ValueError: The selected prompt or fixed budget is invalid.
        """
        host: Any = self.host
        grid_t, gh, gw, proc_h, proc_w = self._base_geom(base_inputs)
        video_grid_thw: torch.Tensor = base_inputs["video_grid_thw"]  # (1, 3)

        # Prompt-conditioning ablation: substitute the scorer's query per mode
        # ("real" -> the sample's prompt; "empty" -> ""; "generic" -> a fixed
        # task-agnostic prompt). None sentinel means "use the real prompt".
        if self._prompt_mode == "vista_question":
            if question is None or not question.strip():
                raise ValueError(
                    "prompt_mode='vista_question' requires the raw dataset question"
                )
            score_prompt: str = question
        else:
            score_prompt = (
                prompt if self._prompt_override is None else self._prompt_override
            )

        # Fine scale: qformer scores the native (gh, gw) grid. Scoring is
        # grad-capable (NOT under no_grad) so a future training forward gets
        # gradients to the scorer; at inference the scores carry no grad and the
        # STE gate (applied in the wrapper) collapses to 1. No encoding here.
        with host.timer("prune_ms"):
            with host.timer("prune_total_ms"):
                if self._score_mode == "random":
                    logits: torch.Tensor = _random_logits(  # (L, gh, gw)
                        grid_t, gh, gw, score_prompt, host._device
                    )
                else:
                    logits = self._pruner._score_leaders(  # (L, gh, gw)
                        pil_frames=frames,
                        prompt=score_prompt,
                        grid_thw=video_grid_thw,
                        timer=host.timer,
                        score_every_frame=self._score_every_frame,
                    )
        if self._tile_debias == "auto":
            logits = _subtract_tile_bias(logits, self._tile_fit)  # (L, gh, gw)
        scores_sig: torch.Tensor = torch.sigmoid(logits)  # (L, gh, gw)

        # M2.1.3 gated arm (leaky / leaky2): keep EVERY fine token (dense, all-kept)
        # and carry the full (N,) gate for the wrapper to multiply in. The gate math
        # is the training estimator verbatim -- leaky: kept x sigmoid(logit),
        # dropped x alpha*sigmoid; leaky2: kept x 1.0, dropped x alpha*sigmoid -- in
        # (t, gi, gj) raster order (== merge_all_groups order, since all_kept ->
        # the wrapper dense-encodes the whole grid). Finest-only (enforced in
        # __init__), so no coarse scale is emitted.
        if self._is_gated:
            assert self._leaky_estimator is not None  # set iff leaky/leaky2
            gp: GatePass = next(
                iter(self._leaky_estimator.passes(logits, self.keep_ratio))
            )
            leaky_gate: torch.Tensor = gp.gate  # (N,) raster order
            return [
                ScaleSpec(
                    resize_ops=None,  # reuse base pixels; dense-encode the full grid
                    keep=None,
                    all_kept=True,  # dense: encode+merge ALL N fine tokens
                    scale_grid=(gh, gw),
                    finest=(gh, gw),
                    scores=leaky_gate,  # (N,) literal gate
                )
            ]

        # Coarse scale (scale 0) for this video: legacy fixed 4x4, or the M1.4.6
        # tile-proportional (m//2 * n_tiles) grid, ALL kept (dense fast path).
        # Built by ``geom.coarse_scale_spec`` -- the ONE implementation of the
        # coarse tier, shared with the M2.4 v6 training packer so the two cannot
        # drift; it also owns the coarse_m=0 legacy sentinel and the feasibility
        # check (a coarse grid finer than the finest one would be silently
        # cropped by the packer, breaking the budget-matched count -- it raises
        # ValueError instead, and being pure it can be called at sweep-generation
        # time, which is the only place the raise is actually visible).
        #
        # Built HERE, before the top-K, rather than at the return: the
        # budget-matched path needs the coarse token count, and the feasibility
        # check must fire at the same point in the flow it did before.
        coarse_spec: ScaleSpec = coarse_scale_spec(
            proc_h, proc_w, self._coarse_m, gh, gw
        )
        coarse_gh, coarse_gw = coarse_spec.scale_grid

        # Keep selection (non-diff). keep_window=0 -> whole-video frame-global
        # top-K (default); >0 -> per-window (per-16-cube) top-K over each
        # contiguous cube window. See stove.topk.grouped_topk.
        #
        # Budget accounting (M1.4.6). Legacy: the always-kept coarse tier rides
        # FREE on top of keep_ratio, so total = ceil(keep*L*gh*gw) + L*coarse.
        # coarse_in_budget=True instead subtracts the coarse tokens, so the total
        # is exactly ceil(keep*L*gh*gw) regardless of the coarse grid -- which is
        # what makes finest-only / m=2 / m=4 token-matched. The fine budget is
        # passed as an ABSOLUTE k, not as a re-derived ratio: round-tripping
        # through fine_k/(L*gh*gw) and ceil() can land one token off, and "one
        # token off" is exactly what a token-matched comparison cannot tolerate.
        # M2.4 adaptive gate. "threshold" keeps a merged group where its leader
        # logit is positive -- element-identical to m242.policy.deterministic_mask
        # and to siglip2_tile's threshold path, so a trained policy deploys here
        # exactly as it does through the prune wrapper. `keep_ratio` is IGNORED:
        # the learned per-video budget is the whole point of the head.
        #
        # The coarse tier rides ON TOP of that budget and is NOT compensated for
        # by trimming fine tokens. Two reasons. Deleting the policy's
        # lowest-ranked picks would override a decision it was trained to make --
        # and trained finest-only, so its threshold is calibrated for a world
        # with no coarse tier. And the coarse cost is deterministic given the
        # grid (m**2/256 of the finest grid), so a threshold cell's true budget
        # is recoverable for plotting; the tokens are visible on the axis rather
        # than hidden by a compensating deletion.
        #
        # FUTURE: the coarse tokens are expected to be SCORED and gated the same
        # way the fine ones are, rather than always-kept. At that point they pass
        # through this same threshold, "riding free" stops being a special case,
        # and coarse_in_budget becomes meaningless rather than merely rejected.
        # Keep the coarse tier's always-kept status confined to plan_scales' spec
        # construction below so that change stays local.
        #
        # Whichever branch runs, the context clamp AFTER them caps the result
        # (M3.3 v2) -- the fixed-k arms too, not just the adaptive one.
        keep_grid: torch.Tensor  # (L, gh, gw) bool
        if self._gate_mode == "threshold":
            keep_grid = logits.detach() > self._gate_threshold
        else:
            coarse_k: int = grid_t * coarse_gh * coarse_gw
            try:
                keep_grid = select_fixed_k_mask(
                    logits.detach(),
                    keep_ratio=self.keep_ratio,
                    keep_window=self._keep_window,
                    reserved_tokens=coarse_k,
                    charge_reserved_tokens=(
                        self._coarse_in_budget and self._include_coarse
                    ),
                )
            except ValueError as error:
                if self._coarse_in_budget and self._include_coarse:
                    raise ValueError(
                        f"coarse_in_budget: coarse_m={self._coarse_m} needs "
                        f"{coarse_k} tokens ({coarse_gh}x{coarse_gw} per cube x "
                        f"{grid_t} cubes) but keep_ratio={self.keep_ratio}; nothing "
                        "is left for the fine scale. Raise keep_ratio or lower "
                        "coarse_m."
                    ) from error
                raise

        # Do the non-selected patches get OCCLUDED instead of dropped? Hoisted
        # above the ScaleSpec (where it used to be computed) because the context
        # clamp needs it -- see the exemption below.
        pixel_mod: bool = (
            self._blackout
            or self._noise
            or self._dim
            or self._blackout_embed
            or self._dim_embed
            or self._dim_embed_black
        )

        # ---- Context clamp: ADAPTIVE **and** FIXED-K (M3.3 v2) ----
        #
        # Cap the packed bill at ``context_token_budget()`` == floor(0.95 *
        # 262,144) == 249,036 tokens by dropping the LOWEST-scoring kept groups.
        # The ranking is this cell's own -- ``clamp_keep_to_context`` orders by
        # the same logits the selection used -- so what goes is what the cell
        # itself ranked last. The coarse tier is charged but never dropped (it is
        # always-kept by construction), which is why it is passed as a token
        # COUNT rather than folded into the mask.
        #
        # Why the adaptive gate needs it: the RL budget reward is a RATIO
        # normalised by each video's own token count, so it prices a long video
        # exactly like a short one and nothing bounds absolute spend. A trained
        # policy can concentrate its budget on one long video and overflow the
        # window even while its MEAN keep falls -- measured in M2.4 v6 validation
        # (292,799 tokens, then 319,174, at mean keep 0.4428 -> 0.2635).
        #
        # Why fixed-k needs it too. This SUPERSEDES the "fixed-k rungs must never
        # be clamped" carve-out in ``context_clamp``'s module docstring, which
        # weighed a mislabelled rung against an overflow and picked the overflow.
        # The overflow is the worse of the two because it is SILENT: lmms-eval
        # catches the per-sample exception and writes ``response = ""``, so the
        # cell scores a wrong answer at exit 0:0 and the sweep looks healthy.
        # v2 runs HLVid at up
        # to 1440p x 256 frames -- ~460,800 tokens at full keep, 1.76x the
        # window -- so every rung above ~k=0.54 would otherwise produce no data
        # at all rather than a slightly-off rung. A clamped rung stays
        # MEASURABLE: ``mr_context_clamped`` / ``mr_kept_before_clamp`` /
        # ``mr_tokens_before_clamp`` are recorded per sample, so the report can
        # plot a rung at the keep it actually packed, and can drop -- rather than
        # silently trust -- any rung whose clamp rate is non-zero.
        #
        # INERT WHEN IT DOES NOT BIND. ``clamp_keep_to_context`` returns the
        # *same mask object* with ``clamped=False`` whenever
        # ``kept + coarse <= budget``; it never re-derives or copies the
        # selection. So ``keep_grid`` below is unchanged by IDENTITY, not merely
        # by equality, and every already-benchmarked fixed-k cell that fit the
        # window packs exactly the tokens it packed before. The only new output
        # is the three metrics.
        if pixel_mod:
            # The occlusion arms are exempt, and could not be included even in
            # principle: they pack the FULL dense grid (the wrapper keeps every
            # token and uses ``keep`` only to choose which patches to occlude),
            # so ``kept + coarse`` is not the bill being packed, and deleting
            # mask entries would perturb the ablation's occlusion pattern while
            # freeing zero tokens. Their cost is fixed by geometry alone -- if it
            # overflows, the fix is fewer frames or lower resolution, exactly as
            # for ``pruner=none``. Explicit None so the wrapper records no clamp
            # metrics rather than a stale record from a previous sample.
            self._last_context_clamp = None
        else:
            coarse_tokens: int = (
                grid_t * coarse_gh * coarse_gw if self._include_coarse else 0
            )
            keep_grid = self._clamp_to_context(
                logits.detach(), keep_grid, coarse_tokens
            )

        alive_fine: torch.Tensor = keep_grid  # (grid_t, gh, gw); L == grid_t
        # Per-kept-token STE gate score, row-major (t, gi, gj) alive order
        # (matches merge_alive_groups + np.argwhere(alive)).
        fine_scores: torch.Tensor = scores_sig[alive_fine]  # (Kf,)

        # Fine scale: reuse the base processor pixels (resize_ops=None) with the
        # qformer keep mask. In blackout/noise/dim mode the wrapper modifies the
        # non-selected patches + dense-encodes + keeps all tokens, so the
        # per-kept-token STE gate would misalign -> scores=None there
        # (``pixel_mod`` is computed above, next to the clamp exemption).
        fine_spec: ScaleSpec = ScaleSpec(
            resize_ops=None,  # reuse base pixels; no rebuild
            # Keep the selection ON-DEVICE (the wrapper's encode wants a GPU tensor;
            # as_tensor is then a no-op). The one GPU->CPU hop the packer needs
            # happens once in the wrapper. Mirrors ``scores`` staying a GPU tensor.
            keep=alive_fine,  # (grid_t, gh, gw) bool selection, GPU tensor
            all_kept=False,
            scale_grid=(gh, gw),
            finest=(gh, gw),
            scores=None if pixel_mod else fine_scores,
            blackout=self._blackout,
            noise=self._noise,
            dim=self._dim,
            blackout_embed=self._blackout_embed,
            dim_embed=self._dim_embed,
            dim_embed_black=self._dim_embed_black,
        )
        # Finest-only (M1.4.4): emit just the pruned/blacked fine scale, no
        # always-kept coarse whole-frame scale.
        if not self._include_coarse:
            return [fine_spec]
        # Coarse first, then fine (the packer orders tokens coarse->fine per
        # cube). With the legacy grid ``coarse_spec`` is exactly the classic
        # M1.4.0 stream: 128x128 px, scale_grid=(4, 4).
        return [coarse_spec, fine_spec]


# =====================================================================
# Factory + small helpers
# =====================================================================


def _resolve_checkpoint(path: str) -> str:
    """Return ``path`` if it exists; else fall back to the highest stage.

    Accepts either a full ``.../stageN/best.pt`` path or an experiment dir
    ``.../<name>``; in the latter case picks ``stage3 > stage2 > stage1``.
    """
    p: Path = Path(path)
    if p.is_file():
        return str(p)
    # Given ``.../<name>[/stageN[/best.pt]]`` -- walk up to the exp dir.
    exp_dir: Path = p
    if exp_dir.name == "best.pt":
        exp_dir = exp_dir.parent
    if exp_dir.name.startswith("stage"):
        exp_dir = exp_dir.parent
    for stage in ("stage3", "stage2", "stage1"):
        cand: Path = exp_dir / stage / "best.pt"
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError(f"no M1.8 checkpoint found at/under {path}")
