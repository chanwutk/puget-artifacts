# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Analytical matrix-operation FLOPs for the M4.1 visual scorer.

The M4.1 scorer runs an eight-layer SigLIP/SigLIP2 vision prefix followed by
an eight-layer patch-scoring head.  This module counts the route-dependent
matrix multiplications in those two paths using the conventional two FLOPs per
multiply-accumulate.  Patch32 and NaFlex-128 both produce 64 tokens per tile;
their only arithmetic difference at equal geometry is the patch projection.

The once-per-sample text encoder and prompt-query path are deliberately
excluded: they do not scale with scored-image geometry, and route-specific
tokenization prevents treating them as one shared absolute total. Non-matrix
operations are also excluded, including
normalization, activations, softmax, positional interpolation, image resize,
patch packing, score remapping, top-k, and data transfer.  Consequently these
numbers describe model arithmetic, not wall-clock latency.  For samples whose
independent sequences have different lengths, call the estimator once per
length bucket and add the returned breakdowns; substituting a mean patch count
is wrong because the attention terms are quadratic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# M4.1 uses the base-sized SigLIP/SigLIP2 width in both vision backbones and
# every scratch-initialized pruner-head block.
_HIDDEN_SIZE: int = 768

# Both the published vision blocks and the scratch head use a two-projection
# GELU MLP with a four-times expansion.
_INTERMEDIATE_SIZE: int = 3072

# Every exported M4.1 model executes eight vision blocks and eight head blocks.
_VISION_DEPTH: int = 8
_HEAD_DEPTH: int = 8

# Every prompt-conditioned patch block cross-attends to 16 learned queries.
_NUM_QUERIES: int = 16

# Flattened RGB values consumed by one route-specific patch projection.
_PATCH32_INPUT_SIZE: int = 3 * 32 * 32
_NAFLEX_INPUT_SIZE: int = 3 * 16 * 16

# One multiply-accumulate is reported as one multiply plus one add.
_FLOPS_PER_MAC: int = 2


@dataclass(frozen=True)
class M41ScorerFlops:
    """Hold route-dependent M4.1 scorer FLOPs in absolute units.

    Attributes:
        patch_embedding (float): Route-specific image-patch projection FLOPs.
        vision_linear (float): Vision Q/K/V/output and two-layer MLP FLOPs.
        vision_attention (float): Vision QK-score and attention-value FLOPs.
        head_linear (float): Patch-head projections, MLP, and score-MLP FLOPs.
        head_attention (float): Patch-query and patch-self-attention FLOPs.
    """

    patch_embedding: float
    vision_linear: float
    vision_attention: float
    head_linear: float
    head_attention: float

    def component(self, name: str) -> float:
        """Return one named scorer component.

        This explicit lookup keeps notebook/DuckDB callers from relying on
        unchecked dynamic attribute access when constructing long-form chart
        data.

        Args:
            name (str): One dataclass component field name.

        Returns:
            float: Absolute FLOPs for the requested component.

        Raises:
            ValueError: If ``name`` is not a scorer component.
        """
        if name == "patch_embedding":
            return self.patch_embedding
        if name == "vision_linear":
            return self.vision_linear
        if name == "vision_attention":
            return self.vision_attention
        if name == "head_linear":
            return self.head_linear
        if name == "head_attention":
            return self.head_attention
        raise ValueError(f"unsupported M4.1 scorer FLOPs component: {name!r}")

    @property
    def total(self) -> float:
        """Return the sum of all counted scorer FLOPs.

        Returns:
            float: Total route-dependent scorer FLOPs in absolute units.
        """
        total: float = (
            self.patch_embedding
            + self.vision_linear
            + self.vision_attention
            + self.head_linear
            + self.head_attention
        )
        return total


def estimate_m41_scorer_flops(
    route: str,
    *,
    sequence_count: float,
    patches_per_sequence: float,
) -> M41ScorerFlops:
    """Estimate route-dependent M4.1 scorer matrix-operation FLOPs.

    A sequence is one independently attended tile for ``patch32`` and
    ``naflex_128``, or one independently attended whole frame for ``naflex``.
    Fractional ``sequence_count`` is supported for counterfactual patch-volume
    normalization, such as ``native_total_patches / 64`` for a tiled route.

    The estimate uses two FLOPs per multiply-accumulate.  It excludes the
    once-per-sample text encoder and prompt-query path, along with non-matrix
    operations such as LayerNorm, GELU, softmax, positional interpolation,
    preprocessing, score remapping, top-k, and transfers.

    Args:
        route (str): One of ``"patch32"``, ``"naflex"``, or
            ``"naflex_128"``.
        sequence_count (float): Positive number of independent attention
            sequences. Fractional values are valid for counterfactuals.
        patches_per_sequence (float): Positive patch-token count in each
            independent sequence.

    Returns:
        M41ScorerFlops: Absolute FLOPs split by scorer component.

    Raises:
        ValueError: If the route is unsupported or either count is non-finite
            or non-positive.
    """
    if route not in {"patch32", "naflex", "naflex_128"}:
        raise ValueError(f"unsupported M4.1 scorer route: {route!r}")
    if not math.isfinite(sequence_count) or sequence_count <= 0.0:
        raise ValueError(
            "sequence_count must be finite and positive; " f"got {sequence_count!r}"
        )
    if not math.isfinite(patches_per_sequence) or patches_per_sequence <= 0.0:
        raise ValueError(
            "patches_per_sequence must be finite and positive; "
            f"got {patches_per_sequence!r}"
        )

    patch_input_size: int = (
        _PATCH32_INPUT_SIZE if route == "patch32" else _NAFLEX_INPUT_SIZE
    )
    sequences: float = float(sequence_count)
    patches: float = float(patches_per_sequence)

    # Patch32 implements this projection as a stride-32 Conv2d; NaFlex uses a
    # Linear over already flattened Patch16 pixels.  Both are one dense dot
    # product per output token and hidden channel.
    patch_embedding: float = (
        _FLOPS_PER_MAC * sequences * patches * _HIDDEN_SIZE * patch_input_size
    )

    # Each vision block has four d->d attention projections and a two-layer
    # d->f->d GELU MLP.  Biases and elementwise operations are outside scope.
    vision_linear: float = (
        _FLOPS_PER_MAC
        * sequences
        * _VISION_DEPTH
        * (
            4 * patches * _HIDDEN_SIZE**2
            + 2 * patches * _HIDDEN_SIZE * _INTERMEDIATE_SIZE
        )
    )
    # QK^T and attention-times-V each cost P^2*d MACs per vision block.
    vision_attention: float = (
        _FLOPS_PER_MAC * sequences * _VISION_DEPTH * 2 * patches**2 * _HIDDEN_SIZE
    )

    # Per head block, cross-attention projects P queries plus K keys/values,
    # PSA contributes four P-token projections, and the patch FFN is d->f->d.
    # The terminal score MLP (2d->d->1) runs once after all head blocks.
    head_linear: float = (
        _FLOPS_PER_MAC
        * sequences
        * (
            _HEAD_DEPTH
            * (
                (2 * patches + 2 * _NUM_QUERIES) * _HIDDEN_SIZE**2
                + 4 * patches * _HIDDEN_SIZE**2
                + 2 * patches * _HIDDEN_SIZE * _INTERMEDIATE_SIZE
            )
            + patches * (2 * _HIDDEN_SIZE**2 + _HIDDEN_SIZE)
        )
    )
    # Cross-attention has QK^T and attention-times-V over P x K; global PSA
    # has the same pair of products over P x P.
    head_attention: float = (
        _FLOPS_PER_MAC
        * sequences
        * _HEAD_DEPTH
        * (2 * patches * _NUM_QUERIES * _HIDDEN_SIZE + 2 * patches**2 * _HIDDEN_SIZE)
    )

    return M41ScorerFlops(
        patch_embedding=patch_embedding,
        vision_linear=vision_linear,
        vision_attention=vision_attention,
        head_linear=head_linear,
        head_attention=head_attention,
    )
