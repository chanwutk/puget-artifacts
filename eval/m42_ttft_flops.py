# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Operation-count FLOPs through the first M4.2 output token.

The estimator follows the deployed M4.2 path: the complete M4.1 scorer,
sparse Qwen3.5-9B vision encoding and merger, the Qwen hybrid language-model
prefill, and the one-position language-model head that produces token one.
Every learned matrix multiply uses two FLOPs per multiply-accumulate.

The historical timing rows retain the total number of selected visual tokens,
but not their distribution across temporal cubes. Qwen vision attention needs
the sum of squared per-cube lengths, so the estimator returns tight arithmetic
bounds: balanced allocation is the minimum and capacity-limited concentration
is the maximum. Supplying exact per-cube counts collapses the interval.

As in :mod:`eval.m41_flops`, normalization, activations, softmax, positional
work, preprocessing, packing, top-k, transfers, and sampling are excluded.
The GatedDeltaNet term includes its depthwise convolution and mathematical
recurrent update, whose fused-kernel instruction schedule is implementation
dependent.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from eval.m41_flops import estimate_m41_scorer_flops, M41ScorerFlops

# All architecture constants are pinned by the authenticated M4.1 export and
# Qwen/Qwen3.5-9B revision used by M4.2.
_FLOPS_PER_MAC: int = 2

_M41_HIDDEN: int = 768
_M41_INTERMEDIATE: int = 3072
_M41_TEXT_DEPTH: int = 12
_M41_PROMPT_DEPTH: int = 8
_M41_QUERY_COUNT: int = 16
_M41_TEXT_CHUNK_LENGTH: int = 64

# Both SO400M text towers used here have this same published block geometry.
_SO400M_TEXT_HIDDEN: int = 1152
_SO400M_TEXT_INTERMEDIATE: int = 4304
_SO400M_TEXT_DEPTH: int = 27

_QWEN_VISION_HIDDEN: int = 1152
_QWEN_VISION_INTERMEDIATE: int = 4304
_QWEN_VISION_DEPTH: int = 27
_QWEN_RAW_PATCH_INPUT: int = 3 * 2 * 16 * 16
_QWEN_RAW_PATCHES_PER_MERGED_TOKEN: int = 4
_QWEN_MERGER_HIDDEN: int = 4 * _QWEN_VISION_HIDDEN
_QWEN_TEXT_HIDDEN: int = 4096

_QWEN_TEXT_INTERMEDIATE: int = 12288
_QWEN_TEXT_LAYERS: int = 32
_QWEN_FULL_ATTENTION_LAYERS: int = 8
_QWEN_GATED_DELTA_LAYERS: int = 24
_QWEN_QUERY_HEADS: int = 16
_QWEN_KV_HEADS: int = 4
_QWEN_HEAD_DIM: int = 256
_QWEN_GDN_KEY_HEADS: int = 16
_QWEN_GDN_VALUE_HEADS: int = 32
_QWEN_GDN_KEY_DIM: int = 128
_QWEN_GDN_VALUE_DIM: int = 128
_QWEN_GDN_CONV_KERNEL: int = 4
_QWEN_VOCAB_SIZE: int = 248320


@dataclass(frozen=True)
class M42FirstTokenFlops:
    """Hold the M4.2 FLOPs through production of the first output token.

    Attributes:
        scorer_visual (float): M4.1 image-encoder and patch-head FLOPs.
        scorer_text (float): M4.1 SigLIP text tower and prompt-head FLOPs.
        qwen_vision_linear (float): Qwen patch embedding plus ViT linear/MLP FLOPs.
        qwen_vision_attention_lower (float): Minimum Qwen ViT attention FLOPs.
        qwen_vision_attention_upper (float): Maximum Qwen ViT attention FLOPs.
        qwen_merger (float): Qwen two-layer visual-merger FLOPs.
        qwen_llm_linear (float): Qwen language-model learned projection/MLP FLOPs.
        qwen_llm_attention (float): Eight-layer causal full-attention FLOPs.
        qwen_llm_gated_delta (float): GatedDeltaNet convolution/recurrent FLOPs.
        qwen_lm_head (float): One-position vocabulary-projection FLOPs.
    """

    scorer_visual: float
    scorer_text: float
    qwen_vision_linear: float
    qwen_vision_attention_lower: float
    qwen_vision_attention_upper: float
    qwen_merger: float
    qwen_llm_linear: float
    qwen_llm_attention: float
    qwen_llm_gated_delta: float
    qwen_lm_head: float

    @property
    def total_lower(self) -> float:
        """Return total FLOPs with balanced, minimum ViT attention.

        Returns:
            float: Lower-bound modeled FLOPs through token one.
        """
        return self._total_with_attention(self.qwen_vision_attention_lower)

    @property
    def total_upper(self) -> float:
        """Return total FLOPs with maximally concentrated ViT attention.

        Returns:
            float: Upper-bound modeled FLOPs through token one.
        """
        return self._total_with_attention(self.qwen_vision_attention_upper)

    def _total_with_attention(self, qwen_vision_attention: float) -> float:
        """Sum all components with one selected Qwen vision-attention value.

        Args:
            qwen_vision_attention (float): Lower, upper, or exact ViT attention.

        Returns:
            float: Complete modeled FLOPs through token one.
        """
        total: float = (
            self.scorer_visual
            + self.scorer_text
            + self.qwen_vision_linear
            + qwen_vision_attention
            + self.qwen_merger
            + self.qwen_llm_linear
            + self.qwen_llm_attention
            + self.qwen_llm_gated_delta
            + self.qwen_lm_head
        )
        return total

    def lower_component(self, name: str) -> float:
        """Return one lower-bound component used by the report chart.

        Args:
            name (str): A legacy report component or ``pruner``, ``vision``,
                ``merger``, or ``prefill``. The latter includes token-one logits.

        Returns:
            float: Component FLOPs in absolute units.

        Raises:
            ValueError: If ``name`` is not a report component.
        """
        if name == "m41_visual":
            return self.scorer_visual
        if name == "m41_text":
            return self.scorer_text
        if name == "qwen_vision_linear_merger":
            return self.qwen_vision_linear + self.qwen_merger
        if name == "qwen_vision_attention":
            return self.qwen_vision_attention_lower
        if name == "qwen_llm_prefill":
            return (
                self.qwen_llm_linear
                + self.qwen_llm_attention
                + self.qwen_llm_gated_delta
            )
        if name == "qwen_lm_head":
            return self.qwen_lm_head
        if name == "pruner":
            return self.scorer_visual + self.scorer_text
        if name == "vision":
            return self.qwen_vision_linear + self.qwen_vision_attention_lower
        if name == "merger":
            return self.qwen_merger
        if name == "prefill":
            return (
                self.qwen_llm_linear
                + self.qwen_llm_attention
                + self.qwen_llm_gated_delta
                + self.qwen_lm_head
            )
        raise ValueError(f"unsupported M4.2 first-token FLOPs component: {name!r}")

    def upper_component(self, name: str) -> float:
        """Return a component with the capacity-limited attention upper bound.

        Args:
            name (str): Component supported by :meth:`lower_component`.

        Returns:
            float: Upper-bound component FLOPs, identical to the lower bound
            for every component other than Qwen vision attention.

        Raises:
            ValueError: If ``name`` is not a supported component.
        """
        if name == "vision":
            return self.qwen_vision_linear + self.qwen_vision_attention_upper
        if name == "qwen_vision_attention":
            return self.qwen_vision_attention_upper
        return self.lower_component(name)


def _require_positive_integer(name: str, value: int) -> None:
    """Require a positive integer input.

    Args:
        name (str): Parameter name used in the error.
        value (int): Value to validate.

    Returns:
        None.

    Raises:
        ValueError: If ``value`` is a bool, non-integer, or non-positive.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")


def _require_nonnegative_integer(name: str, value: int) -> None:
    """Require an integer count that may be zero.

    Args:
        name (str): Parameter name used in the error.
        value (int): Value to validate.

    Returns:
        None.

    Raises:
        ValueError: If ``value`` is a bool, non-integer, or negative.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer; got {value!r}")


def _bounded_sum_squares(total: int, buckets: int, capacity: int) -> tuple[int, int]:
    """Bound a sum of squared bucket counts from totals and capacity.

    The minimum distributes ``total`` as evenly as integer counts permit. The
    maximum fills as few buckets to ``capacity`` as possible.

    Args:
        total (int): Total items distributed among buckets.
        buckets (int): Number of buckets.
        capacity (int): Maximum items in one bucket.

    Returns:
        tuple[int, int]: Minimum and maximum possible sums of squares.

    Raises:
        ValueError: If inputs are invalid or total exceeds aggregate capacity.
    """
    _require_positive_integer("total", total)
    _require_positive_integer("buckets", buckets)
    _require_positive_integer("capacity", capacity)
    if total > buckets * capacity:
        raise ValueError(
            "total cannot exceed aggregate bucket capacity; "
            f"got total={total}, buckets={buckets}, capacity={capacity}"
        )

    balanced_base: int
    balanced_remainder: int
    balanced_base, balanced_remainder = divmod(total, buckets)
    minimum: int = (
        buckets - balanced_remainder
    ) * balanced_base**2 + balanced_remainder * (balanced_base + 1) ** 2
    full_buckets: int
    concentrated_remainder: int
    full_buckets, concentrated_remainder = divmod(total, capacity)
    maximum: int = full_buckets * capacity**2 + concentrated_remainder**2
    return minimum, maximum


def _siglip_text_tower_flops(
    text_chunks: int, hidden: int, intermediate: int, depth: int
) -> float:
    """Count complete SigLIP text blocks over independently padded chunks.

    Args:
        text_chunks (int): Number of 64-token chunks.
        hidden (int): Text tower width.
        intermediate (int): Text tower feed-forward width.
        depth (int): Complete text tower block count.

    Returns:
        float: Matrix-operation FLOPs, excluding pooling and elementwise work.
    """
    tokens: int = _M41_TEXT_CHUNK_LENGTH
    return float(
        _FLOPS_PER_MAC
        * text_chunks
        * depth
        * (
            4 * tokens * hidden**2
            + 2 * tokens * hidden * intermediate
            + 2 * tokens**2 * hidden
        )
    )


def estimate_m41_prompt_flops(
    text_chunks: int,
    *,
    text_tower: Literal["base", "so400m"] = "base",
) -> float:
    """Estimate the M4.1 text tower and prompt/query-head FLOPs.

    Every chunk is padded to 64 tokens before the complete SigLIP2 text tower:
    12 base blocks or 27 SO400M blocks. Flattened features pass through the
    deployed dense text adapter (768 or 1152 to 768), then eight prompt blocks
    over the text and 16 learned queries. This prompt path is cached once per
    question, unlike M1.8-v13's per-cube-tile prompt head.

    Args:
        text_chunks (int): Number of real 64-token chunks, from 1 through 16.
        text_tower (Literal["base", "so400m"]): Published text architecture.
            The default preserves the original M4.2 estimator.

    Returns:
        float: Modeled FLOPs for the once-per-question prompt path.

    Raises:
        ValueError: If the tower or chunk count is outside the deployed contract.
    """
    if isinstance(text_chunks, bool) or not isinstance(text_chunks, int):
        raise ValueError(f"text_chunks must be an integer; got {text_chunks!r}")
    if not 1 <= text_chunks <= 16:
        raise ValueError(f"text_chunks must be in [1, 16]; got {text_chunks}")
    if text_tower not in {"base", "so400m"}:
        raise ValueError(f"unsupported text_tower: {text_tower!r}")

    chunk_tokens: int = _M41_TEXT_CHUNK_LENGTH
    text_hidden: int = _M41_HIDDEN if text_tower == "base" else _SO400M_TEXT_HIDDEN
    text_intermediate: int = (
        _M41_INTERMEDIATE if text_tower == "base" else _SO400M_TEXT_INTERMEDIATE
    )
    text_depth: int = _M41_TEXT_DEPTH if text_tower == "base" else _SO400M_TEXT_DEPTH
    flattened_tokens: int = text_chunks * chunk_tokens
    prompt_tokens: int = flattened_tokens + _M41_QUERY_COUNT
    text_tower_flops: float = _siglip_text_tower_flops(
        text_chunks, text_hidden, text_intermediate, text_depth
    )
    text_adapter: float = _FLOPS_PER_MAC * flattened_tokens * text_hidden * _M41_HIDDEN
    prompt_blocks: float = (
        _FLOPS_PER_MAC
        * _M41_PROMPT_DEPTH
        * (
            4 * prompt_tokens * _M41_HIDDEN**2
            + 2 * prompt_tokens * _M41_HIDDEN * _M41_INTERMEDIATE
            + 2 * prompt_tokens**2 * _M41_HIDDEN
        )
    )
    return text_tower_flops + text_adapter + prompt_blocks


def estimate_m18_v13_scorer_flops(
    *, frame_count: int, tiles_per_frame: int, text_chunks: int
) -> tuple[float, float]:
    """Count the deployed M3.3 M1.8-v13 pruner's visual and prompt paths.

    The SigLIP2-base Patch32 eight-block vision prefix scores all frames. An
    early 2d-to-d merge halves the group-head batch to cube tiles. Its v7 head
    recomputes the projected text, eight instruction-attention/query-FFN blocks
    and seven text FFNs independently for every cube tile. The complete
    SigLIP-v1 SO400M text tower itself runs once per question, including its
    computed-but-unused pooled-output projection for each chunk. Both
    pretrained and RL weights retain this same operation count.

    Args:
        frame_count (int): Positive even decoded frame count.
        tiles_per_frame (int): Positive number of 256-pixel scorer tiles.
        text_chunks (int): Real padded 64-token chunks after the deployed
            630-content-token cap, from one through ten.

    Returns:
        tuple[float, float]: Visual FLOPs (vision, early merge, group head) and
        text FLOPs (once-per-question tower plus per-cube-tile prompt head).

    Raises:
        ValueError: Counts violate the deployed v13 geometry or text cap.
    """
    _require_positive_integer("frame_count", frame_count)
    _require_positive_integer("tiles_per_frame", tiles_per_frame)
    _require_positive_integer("text_chunks", text_chunks)
    if frame_count % 2:
        raise ValueError("frame_count must be even for the v13 frame merge")
    if text_chunks > 10:
        raise ValueError("v13 text_chunks must be in [1, 10]")

    frame_tiles: int = frame_count * tiles_per_frame
    cube_tiles: int = frame_tiles // 2
    patches: int = 64
    # These projection/attention/FFN modules are shared with the M4.1 patch
    # head. Only their execution multiplicity and the early frame merge differ.
    vision_and_head: M41ScorerFlops = estimate_m41_scorer_flops(
        "patch32", sequence_count=1.0, patches_per_sequence=float(patches)
    )
    early_merge: float = float(
        _FLOPS_PER_MAC * cube_tiles * patches * 2 * _M41_HIDDEN**2
    )
    visual: float = (
        frame_tiles
        * (
            vision_and_head.patch_embedding
            + vision_and_head.vision_linear
            + vision_and_head.vision_attention
        )
        + cube_tiles * (vision_and_head.head_linear + vision_and_head.head_attention)
        + early_merge
    )
    flattened_tokens: int = _M41_TEXT_CHUNK_LENGTH * text_chunks
    prompt_tokens: int = flattened_tokens + _M41_QUERY_COUNT
    text_adapter: float = float(
        _FLOPS_PER_MAC * flattened_tokens * _SO400M_TEXT_HIDDEN * _M41_HIDDEN
    )
    instruction_attention: float = float(
        _FLOPS_PER_MAC
        * _M41_PROMPT_DEPTH
        * (4 * prompt_tokens * _M41_HIDDEN**2 + 2 * prompt_tokens**2 * _M41_HIDDEN)
    )
    instruction_ffns: float = float(
        _FLOPS_PER_MAC
        * 2
        * _M41_HIDDEN
        * _M41_INTERMEDIATE
        * (
            _M41_PROMPT_DEPTH * _M41_QUERY_COUNT
            + (_M41_PROMPT_DEPTH - 1) * flattened_tokens
        )
    )
    text: float = (
        _siglip_text_tower_flops(
            text_chunks,
            _SO400M_TEXT_HIDDEN,
            _SO400M_TEXT_INTERMEDIATE,
            _SO400M_TEXT_DEPTH,
        )
        + _FLOPS_PER_MAC * text_chunks * _SO400M_TEXT_HIDDEN**2
        + cube_tiles * (text_adapter + instruction_attention + instruction_ffns)
    )
    return visual, text


def estimate_m42_first_token_flops(
    route: str,
    *,
    scorer_sequence_count: float,
    scorer_patches_per_sequence: float,
    m41_text_chunks: int,
    visual_tokens: int,
    cube_count: int,
    dense_tokens_per_cube: int,
    nonvisual_tokens: int,
    kept_tokens_per_cube: Sequence[int] | None = None,
) -> M42FirstTokenFlops:
    """Estimate M4.2 operation-count FLOPs through the first output token.

    ``visual_tokens`` are post-merger tokens presented to the language model.
    Every such token corresponds to four raw Qwen vision patches. When exact
    per-cube counts are unavailable, the returned vision-attention interval
    spans every allocation consistent with the total, cube count, and capacity.

    Args:
        route (str): M4.1 route accepted by :func:`estimate_m41_scorer_flops`.
        scorer_sequence_count (float): M4.1 independent tile/frame sequences.
        scorer_patches_per_sequence (float): M4.1 patch tokens per sequence.
        m41_text_chunks (int): Count of padded 64-token M4.1 prompt chunks.
        visual_tokens (int): Selected merged Qwen visual tokens ``N``.
        cube_count (int): Number of Qwen temporal cubes ``G``.
        dense_tokens_per_cube (int): Maximum merged tokens in one cube ``C``.
        nonvisual_tokens (int): Packed Qwen timestamp, wrapper, and prompt
            tokens ``U``.
        kept_tokens_per_cube (Sequence[int] | None): Optional exact ``G``-long
            selected-token counts. If supplied, the attention bounds coincide.

    Returns:
        M42FirstTokenFlops: Per-component FLOPs and ViT-attention bounds.

    Raises:
        ValueError: If counts violate the deployed geometry or exact cube-count
            vector does not match ``visual_tokens``.
    """
    _require_positive_integer("m41_text_chunks", m41_text_chunks)
    _require_positive_integer("visual_tokens", visual_tokens)
    scorer_visual: float = estimate_m41_scorer_flops(
        route,
        sequence_count=scorer_sequence_count,
        patches_per_sequence=scorer_patches_per_sequence,
    ).total
    scorer_text: float = estimate_m41_prompt_flops(m41_text_chunks)
    return estimate_multires_first_token_flops(
        scorer_visual_flops=scorer_visual,
        scorer_text_flops=scorer_text,
        fine_visual_tokens=visual_tokens,
        coarse_tokens_per_cube=0,
        cube_count=cube_count,
        dense_fine_tokens_per_cube=dense_tokens_per_cube,
        nonvisual_tokens=nonvisual_tokens,
        kept_fine_tokens_per_cube=kept_tokens_per_cube,
    )


def estimate_multires_first_token_flops(
    *,
    scorer_visual_flops: float,
    scorer_text_flops: float,
    fine_visual_tokens: int,
    coarse_tokens_per_cube: int,
    cube_count: int,
    dense_fine_tokens_per_cube: int,
    nonvisual_tokens: int,
    kept_fine_tokens_per_cube: Sequence[int] | None = None,
) -> M42FirstTokenFlops:
    """Count sparse multires Qwen3.5-9B FLOPs through one first output token.

    Qwen encodes kept 2x2 groups before merging, separately for each scale and
    temporal cube. Thus fine and coarse attention squares are added, never
    squared together. The pruner scores its dense input before selection and
    is supplied independently of downstream retained tokens. All visual counts
    must be post-context-clamp; absent exact cube allocations, only fine-scale
    attention varies across the returned tight arithmetic interval.

    Args:
        scorer_visual_flops (float): Finite nonnegative dense pruner visual FLOPs.
        scorer_text_flops (float): Finite nonnegative pruner prompt/text FLOPs.
        fine_visual_tokens (int): Selected merged fine tokens across all cubes.
        coarse_tokens_per_cube (int): Always-kept merged coarse tokens per cube;
            zero disables the coarse stream.
        cube_count (int): Positive number of two-frame temporal cubes.
        dense_fine_tokens_per_cube (int): Positive finest-grid merged capacity.
        nonvisual_tokens (int): Positive timestamp, wrapper, prompt and
            generation-prefix token count. Prefill length is this plus visual.
        kept_fine_tokens_per_cube (Sequence[int] | None): Optional exact
            post-clamp fine counts, including zero-token cubes.

    Returns:
        M42FirstTokenFlops: Pruner, sparse vision, merger and language-prefill
        components. The LM head executes once, not for the answer decode or
        twice for the diagnostic TTFT probe.

    Raises:
        ValueError: Geometry, scalar FLOPs or exact cube counts are invalid.
    """
    for name, value in (
        ("scorer_visual_flops", scorer_visual_flops),
        ("scorer_text_flops", scorer_text_flops),
    ):
        if isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative; got {value!r}")
    _require_nonnegative_integer("fine_visual_tokens", fine_visual_tokens)
    _require_nonnegative_integer("coarse_tokens_per_cube", coarse_tokens_per_cube)
    _require_positive_integer("cube_count", cube_count)
    _require_positive_integer("dense_fine_tokens_per_cube", dense_fine_tokens_per_cube)
    _require_positive_integer("nonvisual_tokens", nonvisual_tokens)
    if fine_visual_tokens > cube_count * dense_fine_tokens_per_cube:
        raise ValueError("fine_visual_tokens cannot exceed the dense video-token grid")
    if coarse_tokens_per_cube > dense_fine_tokens_per_cube:
        raise ValueError("coarse grid cannot be finer than the finest grid")
    visual_tokens: int = fine_visual_tokens + cube_count * coarse_tokens_per_cube
    if visual_tokens == 0:
        raise ValueError("at least one selected visual token is required")

    square_lower: int
    square_upper: int
    if kept_fine_tokens_per_cube is None:
        if fine_visual_tokens:
            square_lower, square_upper = _bounded_sum_squares(
                fine_visual_tokens,
                cube_count,
                dense_fine_tokens_per_cube,
            )
        else:
            square_lower = 0
            square_upper = 0
    else:
        counts: tuple[int, ...] = tuple(kept_fine_tokens_per_cube)
        if len(counts) != cube_count:
            raise ValueError(
                "kept_fine_tokens_per_cube length must equal cube_count; "
                f"got {len(counts)} and {cube_count}"
            )
        if any(
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
            or count > dense_fine_tokens_per_cube
            for count in counts
        ):
            raise ValueError("per-cube counts must be integers within capacity")
        if sum(counts) != fine_visual_tokens:
            raise ValueError("per-cube counts must sum to fine_visual_tokens")
        exact_square_sum: int = sum(count**2 for count in counts)
        square_lower = exact_square_sum
        square_upper = exact_square_sum

    coarse_square_sum: int = cube_count * coarse_tokens_per_cube**2
    square_lower += coarse_square_sum
    square_upper += coarse_square_sum

    raw_visual_tokens: int = _QWEN_RAW_PATCHES_PER_MERGED_TOKEN * visual_tokens
    qwen_patch_embedding: float = (
        _FLOPS_PER_MAC * raw_visual_tokens * _QWEN_RAW_PATCH_INPUT * _QWEN_VISION_HIDDEN
    )
    qwen_vision_blocks: float = (
        _FLOPS_PER_MAC
        * _QWEN_VISION_DEPTH
        * raw_visual_tokens
        * (
            4 * _QWEN_VISION_HIDDEN**2
            + 2 * _QWEN_VISION_HIDDEN * _QWEN_VISION_INTERMEDIATE
        )
    )
    qwen_vision_linear: float = qwen_patch_embedding + qwen_vision_blocks
    qwen_vision_attention_factor: int = (
        _FLOPS_PER_MAC
        * _QWEN_VISION_DEPTH
        * 2
        * _QWEN_VISION_HIDDEN
        * _QWEN_RAW_PATCHES_PER_MERGED_TOKEN**2
    )
    qwen_vision_attention_lower: float = qwen_vision_attention_factor * square_lower
    qwen_vision_attention_upper: float = qwen_vision_attention_factor * square_upper
    qwen_merger: float = (
        _FLOPS_PER_MAC
        * visual_tokens
        * (_QWEN_MERGER_HIDDEN**2 + _QWEN_MERGER_HIDDEN * _QWEN_TEXT_HIDDEN)
    )

    sequence_length: int = visual_tokens + nonvisual_tokens
    full_q_output: int = 2 * _QWEN_QUERY_HEADS * _QWEN_HEAD_DIM
    kv_output: int = _QWEN_KV_HEADS * _QWEN_HEAD_DIM
    full_attention_linear_macs: int = _QWEN_TEXT_HIDDEN * (
        full_q_output + 2 * kv_output + _QWEN_QUERY_HEADS * _QWEN_HEAD_DIM
    )
    gdn_key_width: int = _QWEN_GDN_KEY_HEADS * _QWEN_GDN_KEY_DIM
    gdn_value_width: int = _QWEN_GDN_VALUE_HEADS * _QWEN_GDN_VALUE_DIM
    gdn_linear_macs: int = _QWEN_TEXT_HIDDEN * (
        2 * gdn_key_width + 3 * gdn_value_width + 2 * _QWEN_GDN_VALUE_HEADS
    )
    mlp_macs: int = 3 * _QWEN_TEXT_HIDDEN * _QWEN_TEXT_INTERMEDIATE
    qwen_llm_linear_per_token: int = _FLOPS_PER_MAC * (
        _QWEN_FULL_ATTENTION_LAYERS * (full_attention_linear_macs + mlp_macs)
        + _QWEN_GATED_DELTA_LAYERS * (gdn_linear_macs + mlp_macs)
    )
    qwen_llm_linear: float = qwen_llm_linear_per_token * sequence_length
    qwen_llm_attention: float = (
        _FLOPS_PER_MAC
        * _QWEN_FULL_ATTENTION_LAYERS
        * _QWEN_QUERY_HEADS
        * _QWEN_HEAD_DIM
        * sequence_length
        * (sequence_length + 1)
    )
    gdn_conv_per_token_layer: int = (
        _FLOPS_PER_MAC * (2 * gdn_key_width + gdn_value_width) * _QWEN_GDN_CONV_KERNEL
    )
    gdn_core_per_token_layer: int = (
        7 * _QWEN_GDN_VALUE_HEADS * _QWEN_GDN_KEY_DIM * _QWEN_GDN_VALUE_DIM
        + 2 * _QWEN_GDN_VALUE_HEADS * _QWEN_GDN_VALUE_DIM
    )
    qwen_llm_gated_delta: float = (
        _QWEN_GATED_DELTA_LAYERS
        * sequence_length
        * (gdn_conv_per_token_layer + gdn_core_per_token_layer)
    )
    qwen_lm_head: float = _FLOPS_PER_MAC * _QWEN_TEXT_HIDDEN * _QWEN_VOCAB_SIZE

    return M42FirstTokenFlops(
        scorer_visual=scorer_visual_flops,
        scorer_text=scorer_text_flops,
        qwen_vision_linear=qwen_vision_linear,
        qwen_vision_attention_lower=qwen_vision_attention_lower,
        qwen_vision_attention_upper=qwen_vision_attention_upper,
        qwen_merger=qwen_merger,
        qwen_llm_linear=qwen_llm_linear,
        qwen_llm_attention=qwen_llm_attention,
        qwen_llm_gated_delta=qwen_llm_gated_delta,
        qwen_lm_head=qwen_lm_head,
    )
