# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-video resize targets, snapped to each model's native spatial grid.

Qwen3.5 patchifies at 16 px and merges 2x2, so a 32 px block is exactly one
merged group -- the unit its pruner scores. Its geometry and token-accounting
helpers enforce multiples of 32. Cross-system helpers also expose Qwen2.5-VL's
28 px merged group and NVILA's 392 px tile without feeding those sizes into the
Qwen3.5 token-accounting path.

Four resolver modes are available, and their differences matter enough to be
explicit:

``CEIL32``
    Round each side UP. Never downscales, so no source pixel is ever discarded;
    the cost is a small anisotropic stretch (720 -> 736 is +2.2% vertically).
    This is what M2.4 v5 TRAINED under (``m242.config.native32_target``), so it
    is the geometry that gives train/test parity for those checkpoints.

``NEAREST32``
    Round each side to the NEAREST multiple, which is Qwen's own
    ``smart_resize`` policy when the pixel budget is not binding. Uses Python's
    ``round`` (banker's, half-to-even) to match upstream exactly -- note this
    makes 720 -> 704, i.e. it SHRINKS 720p and drops a merged-group row. It is
    the canonical geometry the backbone was pretrained under.

``NEAREST28``
    Apply the same nearest-multiple rule at Qwen2.5-VL's 28 px merged-group
    quantum. This mode is for Qwen2.5-VL callers only; the 32-specific token
    accounting below rejects its output instead of silently floor-dividing it.

``EXACT``
    One fixed ``(H, W)`` for every video regardless of its native size. Matches
    a fixed-grid training run, but upscales low-resolution sources (VideoMME's
    640x360 clips get blown up 3.8x to 1280x736), feeding the pruner
    interpolated pixels it never saw in training.

These are pure integer functions with no torch dependency, so they are cheap to
import anywhere and easy to test.
"""

from __future__ import annotations

import math
import sys
from typing import Callable, NamedTuple

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:  # pragma: no cover - exercised only on the 3.10 envs
    # M3.3 runs this module under Python 3.10: Vista-LLM pins 3.10.18 (their
    # LLaVA-NeXT arm needs it), and ``StrEnum`` did not land until 3.11. Without
    # this shim the import fails and takes ``eval/models/_video_decode.py`` --
    # and therefore every wrapper -- down with it.
    #
    # ``__str__`` is overridden deliberately: a bare ``class X(str, Enum)``
    # stringifies to "VideoGeometry.CEIL32", whereas ``StrEnum`` gives the VALUE
    # ("ceil32"). Anything that interpolates a mode into a path, a log line or a
    # results-directory name would silently change shape without it.
    from enum import Enum

    class StrEnum(str, Enum):  # type: ignore[no-redef]
        """Minimal Python 3.10 stand-in for :class:`enum.StrEnum`."""

        def __str__(self) -> str:
            """Return the member's value, matching 3.11's ``StrEnum``.

            Returns:
                str: The enum value.
            """
            return str(self.value)


# One Qwen3.5 merged group: patch_size(16) * merge_size(2).
FACTOR: int = 32

# --- Other models' quanta (added for M3.3, the cross-system benchmark) -------
# The M3.3 protocol rounds each axis to the nearest multiple of *the model's own
# quantum*, so "native resolution" means the same thing for every system even
# though the quanta differ by an order of magnitude.
#
# One Qwen2.5-VL merged group: patch_size(14) * merge_size(2). Vista-LLM's
# as-published host.
FACTOR_QWEN25: int = 28
# NVILA-8B-HD-Video's spatial tile edge, from the shipped preprocessor_config
# (``size: {height: 392, width: 392}``). Frames are cropped into NON-OVERLAPPING
# tiles of this size, so each axis must be a whole multiple of it. Note this is
# NOT the 224 that appears in AutoGaze's own config -- that is AutoGaze's
# internal scale ladder ("32+64+112+224"), a different thing.
NVILA_TILE_PX: int = 392


class VideoGeometry(StrEnum):
    """Supported per-video resize policies. See the module docstring."""

    CEIL32 = "ceil32"
    NEAREST32 = "nearest32"
    # M3.3: the same nearest-multiple rule at Qwen2.5-VL's quantum (14 x 2),
    # so Vista-LLM's as-published host gets "native" defined the same way ours
    # does. Not usable by any Qwen3.5 wrapper -- 28 is not a multiple of 32.
    NEAREST28 = "nearest28"
    EXACT = "exact"


def ceil32_target(native_h: int, native_w: int) -> tuple[int, int]:
    """Round each side UP to a multiple of 32; never shrinks.

    Must stay numerically identical to ``m242.config.native32_target``, which is
    what the v5 checkpoints were trained under. A test asserts the agreement so
    the two cannot drift.

    Args:
        native_h (int): Source frame height.
        native_w (int): Source frame width.

    Returns:
        tuple[int, int]: ``(target_h, target_w)``.

    Raises:
        ValueError: If either dimension is not positive.
    """
    _check(native_h, native_w)
    return (
        int(math.ceil(native_h / FACTOR) * FACTOR),
        int(math.ceil(native_w / FACTOR) * FACTOR),
    )


def nearest32_target(native_h: int, native_w: int) -> tuple[int, int]:
    """Round each side to the NEAREST multiple of 32 (Qwen's smart_resize).

    Uses Python's ``round`` so the tie-break is banker's rounding, matching
    upstream ``smart_resize`` exactly. Consequence worth knowing: 720 sits
    exactly on a tie (720/32 = 22.5) and rounds DOWN to 704.

    Sides are floored at one full group, so a tiny source cannot round to zero.

    Args:
        native_h (int): Source frame height.
        native_w (int): Source frame width.

    Returns:
        tuple[int, int]: ``(target_h, target_w)``.

    Raises:
        ValueError: If either dimension is not positive.
    """
    _check(native_h, native_w)
    return (
        max(FACTOR, int(round(native_h / FACTOR)) * FACTOR),
        max(FACTOR, int(round(native_w / FACTOR)) * FACTOR),
    )


def nearest_multiple_target(
    native_h: int, native_w: int, factor: int
) -> tuple[int, int]:
    """Round each side to the nearest multiple of an arbitrary quantum.

    The generalization behind :func:`nearest32_target` and
    :func:`nearest28_target`. Kept separate so M3.3 can apply one rule -- "round
    each axis to the nearest multiple of this model's own quantum" -- uniformly
    across stacks whose quanta are 32, 28 and 392.

    Args:
        native_h (int): Source frame height.
        native_w (int): Source frame width.
        factor (int): The model's quantum, in pixels.

    Returns:
        tuple[int, int]: ``(target_h, target_w)``, each at least one quantum.

    Raises:
        ValueError: If a dimension is not positive, or ``factor`` is not positive.
    """
    _check(native_h, native_w)
    if factor <= 0:
        raise ValueError(f"factor must be positive; got {factor}")
    return (
        max(factor, int(round(native_h / factor)) * factor),
        max(factor, int(round(native_w / factor)) * factor),
    )


def nearest28_target(native_h: int, native_w: int) -> tuple[int, int]:
    """Round each side to the NEAREST multiple of 28 (Qwen2.5-VL's merged group).

    Qwen2.5-VL patchifies at 14 px and merges 2x2, so 28 px is one merged group
    -- the exact analogue of :func:`nearest32_target` for Vista-LLM's
    as-published host.

    Args:
        native_h (int): Source frame height.
        native_w (int): Source frame width.

    Returns:
        tuple[int, int]: ``(target_h, target_w)``, multiples of 28.

    Raises:
        ValueError: If either dimension is not positive.
    """
    return nearest_multiple_target(native_h, native_w, FACTOR_QWEN25)


class NvilaGrid(NamedTuple):
    """An NVILA-HD spatial tiling: the grid and the frame size it implies.

    Attributes:
        cols (int): Tiles across. Feeds the processor as part of ``max_tiles_video``.
        rows (int): Tiles down.
        target_h (int): Frame height to hand over, ``rows * 392``.
        target_w (int): Frame width to hand over, ``cols * 392``.
        num_tiles (int): ``cols * rows``. Pass this as ``max_tiles_video``
            EXACTLY -- see :func:`nvila_grid_target`.
    """

    cols: int
    rows: int
    target_h: int
    target_w: int
    num_tiles: int


def nvila_grid_target(native_h: int, native_w: int) -> NvilaGrid:
    """Round each axis to the nearest whole number of 392 px NVILA tiles.

    NVILA-HD does not expose a resolution knob. Its processor picks a tile grid
    by ASPECT-RATIO match under a scalar ``max_tiles_video`` budget, then resizes
    the frame to ``(392*cols, 392*rows)`` regardless of how far that lands from
    the source pixel count. For 16:9 content the reachable grids are 1x1, 2x1,
    4x2, 5x3, 7x4, 9x5 -- i.e. 0.17x, 0.33x, 1.33x, 2.50x, 4.67x, 7.50x of
    native area. **There is no reachable grid near 1.0x**, and 3x2 (which hits
    720p's pixel count exactly) is unreachable at ANY budget, because 4x2 always
    wins the aspect test.

    So M3.3 chooses the grid here instead, by the same per-axis nearest-multiple
    rule every other system gets. Their matcher is not bypassed -- it is made
    to agree: hand it frames already at ``(392*cols, 392*rows)`` and the aspect
    ratio is exactly ``cols/rows``, so it re-derives this grid with zero code
    changes.

    **Pass ``max_tiles_video = num_tiles`` exactly.** A generous budget breaks
    the agreement: at square-ish aspects the matcher's area tie-break escalates
    (3x3 at budget 48 becomes 4x4). Callers must also assert the processor's
    derived grid equals this one.

    Both rules are verified by ``tests/stove/test_video_geometry.py``.

    Args:
        native_h (int): Source frame height.
        native_w (int): Source frame width.

    Returns:
        NvilaGrid: The tile grid and the frame size to decode to.

    Raises:
        ValueError: If either dimension is not positive.
    """
    target_h, target_w = nearest_multiple_target(native_h, native_w, NVILA_TILE_PX)
    rows: int = target_h // NVILA_TILE_PX
    cols: int = target_w // NVILA_TILE_PX
    return NvilaGrid(
        cols=cols,
        rows=rows,
        target_h=target_h,
        target_w=target_w,
        num_tiles=cols * rows,
    )


def _check(native_h: int, native_w: int) -> None:
    """Reject non-positive source dimensions.

    Args:
        native_h (int): Source frame height.
        native_w (int): Source frame width.

    Returns:
        None.

    Raises:
        ValueError: If either dimension is not positive.
    """
    if native_h <= 0 or native_w <= 0:
        raise ValueError(
            f"native frame dimensions must be positive; got {native_h}x{native_w}"
        )


def cap_source_hw(
    native_h: int, native_w: int, max_h: int, max_w: int
) -> tuple[int, int]:
    """Shrink a source frame to fit inside a box, preserving aspect ratio.

    Applied to the PROBED native size **before** any per-system quantum, so
    every system starts from the same pixels and only then rounds to its own
    grid. That ordering is what keeps a capped comparison fair: capping after
    the quantum would give each system a different effective source.

    Never upscales. A clip already inside the box is returned unchanged, which
    is why M3.3 can cap HLVid's 4K clips at 1440p without touching the 7 clips
    that are natively 1080p.

    Args:
        native_h (int): Source frame height.
        native_w (int): Source frame width.
        max_h (int): Maximum permitted height.
        max_w (int): Maximum permitted width.

    Returns:
        tuple[int, int]: ``(height, width)``, each at least 1.

    Raises:
        ValueError: If any dimension is not positive.
    """
    _check(native_h, native_w)
    _check(max_h, max_w)
    scale: float = min(1.0, max_h / native_h, max_w / native_w)
    if scale >= 1.0:
        return native_h, native_w
    return max(1, int(native_h * scale)), max(1, int(native_w * scale))


def fit_spatial_grid_under_budget(
    native_h: int,
    native_w: int,
    *,
    max_h: int,
    max_w: int,
    quantum: int,
    budget: int,
    cost_fn: Callable[[int, int], int],
    search_steps: int = 64,
) -> tuple[int, int]:
    """Find the largest nearest-grid spatial size within a cost budget.

    The caller owns the cost model, while this helper owns the shared spatial
    policy: cap the native size without upscaling, snap to the nearest grid,
    then binary-search an aspect-preserving scale. Keeping that policy here
    prevents training and deployment geometry from drifting while avoiding
    dependencies on either caller's token-accounting types.

    Args:
        native_h (int): Positive source height.
        native_w (int): Positive source width.
        max_h (int): Positive source-height cap.
        max_w (int): Positive source-width cap.
        quantum (int): Positive spatial grid quantum in pixels.
        budget (int): Positive maximum cost returned by ``cost_fn``.
        cost_fn (Callable[[int, int], int]): Cost for one aligned height and
            width.
        search_steps (int): Positive binary-search iteration count.

    Returns:
        tuple[int, int]: Selected aligned ``(height, width)``.

    Raises:
        ValueError: If an argument is invalid or one quantum cannot fit.
    """
    if quantum <= 0:
        raise ValueError("quantum must be positive")
    if budget <= 0:
        raise ValueError("budget must be positive")
    if search_steps <= 0:
        raise ValueError("search_steps must be positive")
    capped_h: int
    capped_w: int
    capped_h, capped_w = cap_source_hw(native_h, native_w, max_h, max_w)
    baseline_h: int
    baseline_w: int
    baseline_h, baseline_w = nearest_multiple_target(capped_h, capped_w, quantum)
    if cost_fn(baseline_h, baseline_w) <= budget:
        return baseline_h, baseline_w

    minimum_cost: int = cost_fn(quantum, quantum)
    if minimum_cost > budget:
        raise ValueError("visual-token budget cannot fit the requested frame count")
    lower: float = 0.0
    upper: float = 1.0
    best_h: int = quantum
    best_w: int = quantum
    best_cost: int = minimum_cost
    for _step in range(search_steps):
        scale: float = (lower + upper) / 2.0
        height: int = max(
            quantum,
            round(capped_h * scale / quantum) * quantum,
        )
        width: int = max(
            quantum,
            round(capped_w * scale / quantum) * quantum,
        )
        probe_cost: int = cost_fn(height, width)
        if probe_cost <= budget:
            lower = scale
            if probe_cost >= best_cost:
                best_h = height
                best_w = width
                best_cost = probe_cost
        else:
            upper = scale
    return best_h, best_w


def resolve(
    mode: str | VideoGeometry,
    exact_hw: tuple[int, int] | None = None,
) -> Callable[[int, int], tuple[int, int]]:
    """Return the ``(native_h, native_w) -> (target_h, target_w)`` callable for a mode.

    Shaped to plug straight into
    ``stove.video_utils.decode.decode_with_geometry``, which does one decode and
    calls this with the decoded native dims.

    Args:
        mode (str | VideoGeometry): One of ``ceil32``, ``nearest32``,
            ``nearest28``, or ``exact``.
        exact_hw (tuple[int, int] | None): ``(H, W)`` required for ``exact``;
            ignored by the per-video modes.

    Returns:
        Callable[[int, int], tuple[int, int]]: The geometry function.

    Raises:
        ValueError: If the mode is unknown, or ``exact`` is requested without a
            valid ``exact_hw`` whose sides are multiples of 32.
    """
    m = VideoGeometry(str(mode))
    if m is VideoGeometry.CEIL32:
        return ceil32_target
    if m is VideoGeometry.NEAREST32:
        return nearest32_target
    if m is VideoGeometry.NEAREST28:
        return nearest28_target
    if exact_hw is None:
        raise ValueError("geometry mode 'exact' requires exact_hw=(H, W)")
    height, width = int(exact_hw[0]), int(exact_hw[1])
    _check(height, width)
    if height % FACTOR or width % FACTOR:
        raise ValueError(
            f"exact_hw={height}x{width} must be multiples of {FACTOR} "
            "(one Qwen merged group); a partial group cannot be scored"
        )
    return lambda _h, _w: (height, width)


def tokens_per_cube(target_h: int, target_w: int) -> int:
    """Merged visual tokens one temporal CUBE costs at a given target size.

    A cube, not a frame: Qwen pairs consecutive frames into (f0, f1) temporal
    cubes, so N frames cost ``N/2`` cubes. Getting this wrong overstates the
    token bill by 2x (or, if the 2x2 spatial merge is also double-counted
    against a 32 px factor that already includes it, understates it by 4x).

    Args:
        target_h (int): Target frame height (multiple of 32).
        target_w (int): Target frame width (multiple of 32).

    Returns:
        int: Tokens per cube, after patchify + 2x2 spatial merge.

    Raises:
        ValueError: If either side is non-positive or not aligned to Qwen3.5's
            32-pixel merged-group grid.
    """
    _check(target_h, target_w)
    if target_h % FACTOR or target_w % FACTOR:
        raise ValueError(
            f"Qwen3.5 token accounting requires multiples of {FACTOR}; "
            f"got {target_w}x{target_h}"
        )
    return (target_h // FACTOR) * (target_w // FACTOR)


def visual_tokens(target_h: int, target_w: int, num_frames: int) -> int:
    """Total visual tokens for a clip -- the number that must fit the context.

    Sanity anchor: 1280x736 at 512 frames is 256 cubes x 920 = 235,520 tokens,
    which is what the v5 VideoMME runs actually report.

    Args:
        target_h (int): Target frame height (multiple of 32).
        target_w (int): Target frame width (multiple of 32).
        num_frames (int): Frames decoded (even; Qwen pairs them into cubes).

    Returns:
        int: Total merged visual tokens for the clip.

    Raises:
        ValueError: If the target is not 32-pixel aligned or ``num_frames`` is
            not a positive even number.
    """
    if num_frames <= 0 or num_frames % 2:
        raise ValueError(
            f"num_frames must be positive and even (Qwen pairs frames into "
            f"temporal cubes); got {num_frames}"
        )
    return tokens_per_cube(target_h, target_w) * (num_frames // 2)


# Qwen3.5-4B context window, shared by visual and text tokens.
CONTEXT_LIMIT_TOKENS: int = 262_144
# Headroom reserved for the prompt (question + options + chat scaffolding).
# Counting visuals alone reliably over-admits: the M2.4 validation k=0.5 rung
# passed a visual-only check at 261,120 <= 262,144 and then died at runtime on
# "packed context has 263,359 tokens" once the prompt was added.
TEXT_BUDGET_TOKENS: int = 4_096


def context_safe_frames(
    target_h: int,
    target_w: int,
    context_limit: int = CONTEXT_LIMIT_TOKENS,
    text_budget: int = TEXT_BUDGET_TOKENS,
) -> int:
    """Largest EVEN frame count whose full-keep token bill fits the context.

    Solves ``tokens_per_cube * (N / 2) + text_budget <= context_limit`` for N,
    then floors to even because Qwen pairs frames into (f0, f1) temporal cubes.

    Full keep is the binding case on purpose: a pruned run uses fewer tokens, so
    a bound that admits the dense / k=1.0 anchor admits every rung beneath it.
    Sizing to a pruned keep instead would produce a cap that quietly excludes
    the anchor -- which is how HLVid ended up with a frontier that has no dense
    reference point.

    Args:
        target_h (int): Decoded frame height (multiple of 32).
        target_w (int): Decoded frame width (multiple of 32).
        context_limit (int): Model context window in tokens.
        text_budget (int): Tokens reserved for the prompt.

    Returns:
        int: Even frame count, 0 when a single cube already overflows.
    """
    per_cube: int = tokens_per_cube(target_h, target_w)
    if per_cube <= 0:
        raise ValueError(f"non-positive tokens per cube at {target_w}x{target_h}")
    budget: int = context_limit - text_budget
    if budget < per_cube:  # not even one cube fits
        return 0
    frames: int = 2 * (budget // per_cube)
    return frames - (frames % 2)


# Per-frame pixel budget large enough that Qwen's ``smart_resize`` can never
# bind. Use it whenever THIS code has already chosen the decode geometry.
#
# Why it is needed: pre-decoding frames at a chosen target does NOT make the
# processor's resize irrelevant. The decoded frames are still handed to
# ``apply_chat_template``, and the video processor re-resizes them against
# ``size["longest_edge"]``, which the wrappers derive from ``max_pixels``. With
# the 200704 default that silently downscaled a 736x1280 ceil32 decode to
# ~320x576 -- a 4.7x area loss -- so the whole Benchmark v5.5 sweep ran at
# 46,080 visual tokens instead of 235,520. The fixed-``resolution`` path never
# hit this only because it sets ``max_pixels = W * H``, keeping the budget in
# step with its own grid.
#
# Sizing: ``smart_resize`` compares ``t_bar * h_bar * w_bar`` against this. The
# largest spacetime product this project can produce is MVBench's worst case,
# 512 frames at ceil32(1080, 1920) = 1088x1920 -> ~1.07e9. 2**40 is ~1000x that,
# and small enough that ``max_pixels * max_frames_num`` stays far inside int64.
#
# This does NOT risk upscaling: the ``min_pixels`` branch of ``smart_resize``
# keys off ``size["shortest_edge"]``, which the wrappers leave at its small
# default. Nor does it change rounding -- ``smart_resize`` always emits
# ``round(dim / 32) * 32``, which is the identity on the multiple-of-32 targets
# every geometry mode here produces.
UNCAPPED_PIXELS: int = 1 << 40
