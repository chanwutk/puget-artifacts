# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Generate the frozen M7.2.1 primary fine-mask candidates.

The M4.9 scorer emits one ``(L, gh, gw)`` logit grid. This module owns one
CPU-FP32 copy, creates the selected runtime profile's logical masks, and
deduplicates identical packed masks before Qwen inference.
"""

from __future__ import annotations

import hashlib
import math
import sys
from collections.abc import Collection
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, Literal, NamedTuple

import numpy as np
import torch
from m721.artifact.boundary import (
    BoundaryGroupRecord,
    BoundaryMaskRecord,
    BoundarySamplingRecord,
)
from m721.artifact.rows import (
    canonical_json,
    packed_mask_sha256,
    PRIMARY_MASK_SCHEMA_VERSION,
    reference_log_probability_fp32,
    sha256_bytes,
)
from m721.contract import (
    candidate_profile_count,
    candidate_profile_spec,
    CandidateProfile,
    CandidateProfileSpec,
    CONTRACT,
    sha256_json,
)
from m721.inference.boundary import (
    BoundaryCalibration,
    calibrate_boundary,
    CALIBRATION_ABSOLUTE_TOLERANCE,
    sample_boundary_mask,
)
from stove.keep_mask import pack_keep_mask, unpack_keep_mask
from stove.topk import stable_frame_global_topk

_EXPRS_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
_M24_ROOT: Final[Path] = _EXPRS_ROOT / "M2.4_rl_budget_accuracy"
if str(_M24_ROOT) not in sys.path:
    sys.path.insert(0, str(_M24_ROOT))

MASK_SCHEMA_VERSION: Final[str] = PRIMARY_MASK_SCHEMA_VERSION

CandidateFamily = Literal["dense", "topk", "bernoulli"]
ParameterKind = Literal["none", "integer", "float"]
MaskShape = tuple[int, int, int]


class _LogicalSpec(NamedTuple):
    """Typed generator result before physical-mask deduplication.

    Attributes:
        slot_index (int): Canonical slot position.
        slot_name (str): Stable slot label.
        family (CandidateFamily): Generator family.
        parameter_kind (ParameterKind): Generator parameter type.
        parameter_int (int | None): Integer parameter, when present.
        parameter_float (float | None): Float parameter, when present.
        generator_seed (int | None): Bernoulli seed, when present.
        mask (torch.Tensor): Boolean ``(L, gh, gw)`` fine mask.
    """

    slot_index: int
    slot_name: str
    family: CandidateFamily
    parameter_kind: ParameterKind
    parameter_int: int | None
    parameter_float: float | None
    generator_seed: int | None
    mask: torch.Tensor  # (L, gh, gw) bool


def _normalize_logits(reference_logits: torch.Tensor) -> torch.Tensor:
    """Make an owned, finite CPU-FP32 score grid.

    Args:
        reference_logits (torch.Tensor): Raw M4.9 logits shaped ``(L, gh, gw)``.

    Returns:
        torch.Tensor: Detached contiguous CPU-FP32 copy shaped ``(L, gh, gw)``.

    Raises:
        TypeError: If the input is not a floating-point tensor.
        ValueError: If it is not a finite, nonempty three-dimensional grid.
    """
    if not isinstance(reference_logits, torch.Tensor):
        raise TypeError("reference_logits must be a torch.Tensor")
    if not reference_logits.is_floating_point():
        raise TypeError("reference_logits must have a floating dtype")
    if reference_logits.ndim != 3 or reference_logits.numel() == 0:
        raise ValueError("reference_logits must be a nonempty (L, gh, gw) grid")
    scores: torch.Tensor = (
        reference_logits.detach()
        .to(  # (L, gh, gw)
            device="cpu",
            dtype=torch.float32,
        )
        .contiguous()
    )
    if not bool(torch.isfinite(scores).all().item()):
        raise ValueError("reference_logits must be finite")
    return scores.clone()


def reference_logits_sha256(reference_logits_fp32: torch.Tensor) -> str:
    """Hash an FP32 score grid by dtype, shape, and exact storage bytes.

    Args:
        reference_logits_fp32 (torch.Tensor): CPU-FP32 ``(L, gh, gw)`` grid.

    Returns:
        str: Lowercase SHA-256 digest.

    Raises:
        ValueError: If the tensor is not contiguous CPU FP32 with three axes.
    """
    valid: bool = (
        reference_logits_fp32.device.type == "cpu"
        and reference_logits_fp32.dtype == torch.float32
        and reference_logits_fp32.is_contiguous()
        and reference_logits_fp32.ndim == 3
        and reference_logits_fp32.numel() > 0
    )
    if not valid:
        raise ValueError("reference logits must be contiguous CPU FP32 (L, gh, gw)")
    header: bytes = canonical_json(
        {
            "dtype": str(reference_logits_fp32.dtype),
            "shape": list(reference_logits_fp32.shape),
        }
    ).encode("utf-8")
    payload: bytes = reference_logits_fp32.numpy().tobytes(order="C")
    return sha256_bytes(len(header).to_bytes(8, "big") + header + payload)


def derive_bernoulli_seed(context_id: str, generator_index: int) -> int:
    """Derive one context-bound seed without reading global RNG state.

    Args:
        context_id (str): Stable video-question identity.
        generator_index (int): Bernoulli index in ``[0, 7]``.

    Returns:
        int: Nonnegative signed-64-bit seed accepted by PyTorch.

    Raises:
        TypeError: If ``generator_index`` is not a plain integer.
        ValueError: If the context or index is invalid.
    """
    if not isinstance(context_id, str) or not context_id:
        raise ValueError("context_id must be nonempty")
    if type(generator_index) is not int:
        raise TypeError("generator_index must be a plain integer")
    if not 0 <= generator_index < CONTRACT.bernoulli_count:
        raise ValueError("generator_index is outside the Bernoulli family")
    payload: bytes = (
        f"{MASK_SCHEMA_VERSION}\0{CONTRACT.sha256()}\0"
        f"{CONTRACT.bernoulli_base_seed}\0{context_id}\0{generator_index}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


@dataclass(frozen=True)
class LogicalMask:
    """One normalized logical generator slot.

    Attributes:
        context_id (str): Stable video-question identity.
        logical_id (str): Content-addressed logical identity.
        slot_index (int): Canonical position within the selected profile.
        slot_name (str): Stable human-readable label.
        family (CandidateFamily): Dense, top-k, or Bernoulli.
        parameter_kind (ParameterKind): Type of the generator parameter.
        parameter_int (int | None): Bernoulli index, when applicable.
        parameter_float (float | None): Top-k keep ratio, when applicable.
        generator_seed (int | None): Bernoulli seed, when applicable.
        evaluation_id (str): Physical Qwen evaluation identity.
    """

    context_id: str
    logical_id: str
    slot_index: int
    slot_name: str
    family: CandidateFamily
    parameter_kind: ParameterKind
    parameter_int: int | None
    parameter_float: float | None
    generator_seed: int | None
    evaluation_id: str


@dataclass(frozen=True)
class PhysicalMask:
    """One byte-distinct fine mask requiring one Qwen forward.

    Attributes:
        evaluation_id (str): Content-addressed evaluation identity.
        packed_mask (bytes): C-order, big-bit-order packed Boolean mask.
        shape (MaskShape): Fine action-grid shape ``(L, gh, gw)``.
        fine_kept_tokens (int): Number of retained fine tokens.
        fine_dense_tokens (int): Number of available fine tokens.
        reference_log_probability (float): Raw-sum Bernoulli log-probability.
        logical_aliases (tuple[LogicalMask, ...]): Slots yielding this mask.
    """

    evaluation_id: str
    packed_mask: bytes
    shape: MaskShape
    fine_kept_tokens: int
    fine_dense_tokens: int
    reference_log_probability: float
    logical_aliases: tuple[LogicalMask, ...]

    def __post_init__(self) -> None:
        """Check the invariants needed before a Qwen forward.

        Returns:
            None.

        Raises:
            ValueError: If mask bytes, counts, digest, or aliases disagree.
        """
        if any(dimension <= 0 for dimension in self.shape):
            raise ValueError("mask dimensions must be positive")
        if len(self.packed_mask) != (math.prod(self.shape) + 7) // 8:
            raise ValueError("packed mask byte length differs from shape")
        mask: np.ndarray = unpack_keep_mask(  # (L, gh, gw) bool
            self.packed_mask.hex(),
            self.shape,
        )
        if self.fine_dense_tokens != int(mask.size):
            raise ValueError("fine dense count differs from mask shape")
        if self.fine_kept_tokens != int(mask.sum()):
            raise ValueError("fine kept count differs from mask bits")
        if not math.isfinite(self.reference_log_probability):
            raise ValueError("reference log-probability must be finite")
        if not self.logical_aliases or any(
            alias.evaluation_id != self.evaluation_id for alias in self.logical_aliases
        ):
            raise ValueError("logical aliases differ from the physical mask")

    def as_tensor(self) -> torch.Tensor:
        """Decode a contiguous CPU Boolean tensor for the verifier.

        Returns:
            torch.Tensor: Boolean tensor shaped ``(L, gh, gw)``.
        """
        mask: np.ndarray = unpack_keep_mask(  # (L, gh, gw) bool
            self.packed_mask.hex(),
            self.shape,
        )
        return torch.from_numpy(mask).to(dtype=torch.bool).contiguous()


@dataclass(frozen=True, eq=False)
class CandidateSet:
    """Complete alias-preserving candidate plan for one context.

    Attributes:
        context_id (str): Stable video-question identity.
        reference_logits_fp32 (torch.Tensor): Owned ``(L, gh, gw)`` score grid.
        reference_logits_sha256 (str): Digest of the exact score tensor.
        logical_masks (tuple[LogicalMask, ...]): Profile slots in canonical order.
        physical_masks (tuple[PhysicalMask, ...]): Byte-distinct masks.
        candidate_profile (CandidateProfile): Explicit runtime candidate family.
        boundary_sampling (BoundarySamplingRecord | None): Final adaptive decisions.
    """

    context_id: str
    reference_logits_fp32: torch.Tensor  # (L, gh, gw)
    reference_logits_sha256: str
    logical_masks: tuple[LogicalMask, ...]
    physical_masks: tuple[PhysicalMask, ...]
    candidate_profile: CandidateProfile = "legacy16"
    boundary_sampling: BoundarySamplingRecord | None = None


def _logical_id(spec: _LogicalSpec, context_id: str, evaluation_id: str) -> str:
    """Hash one logical generator invocation and physical result.

    Args:
        spec (_LogicalSpec): Generator parameters and materialized mask.
        context_id (str): Stable video-question identity.
        evaluation_id (str): Physical evaluation identity.

    Returns:
        str: Content-addressed logical-candidate identity.
    """
    return sha256_json(
        {
            "schema_version": MASK_SCHEMA_VERSION,
            "context_id": context_id,
            "slot_index": spec.slot_index,
            "slot_name": spec.slot_name,
            "family": spec.family,
            "parameter_kind": spec.parameter_kind,
            "parameter_int": spec.parameter_int,
            "parameter_float": spec.parameter_float,
            "generator_seed": spec.generator_seed,
            "evaluation_id": evaluation_id,
        }
    )


def _logical_specs(
    scores: torch.Tensor,
    context_id: str,
    candidate_profile: CandidateProfile,
) -> tuple[_LogicalSpec, ...]:
    """Materialize dense and the selected top-k/Bernoulli generator slots.

    Args:
        scores (torch.Tensor): CPU-FP32 logits shaped ``(L, gh, gw)``.
        context_id (str): Stable video-question identity.
        candidate_profile (CandidateProfile): Explicit runtime candidate profile.

    Returns:
        tuple[_LogicalSpec, ...]: Profile candidates in slot order.
    """
    profile_spec: CandidateProfileSpec = candidate_profile_spec(candidate_profile)
    specs: list[_LogicalSpec] = [
        _LogicalSpec(
            0,
            "dense",
            "dense",
            "none",
            None,
            None,
            None,
            torch.ones_like(scores, dtype=torch.bool),
        )
    ]
    for index, ratio in enumerate(profile_spec.rank_topk_keep_ratios):
        mask: torch.Tensor = stable_frame_global_topk(  # (L, gh, gw)
            scores,
            keep_ratio=ratio,
        )
        specs.append(
            _LogicalSpec(
                1 + index,
                f"topk_{int(100 * ratio):02d}pct",
                "topk",
                "float",
                None,
                ratio,
                None,
                mask,
            )
        )
    # Top-k-first generation makes no stochastic draws or proposal probabilities.
    if profile_spec.bernoulli_count == 0 or candidate_profile == "boundary17":
        return tuple(specs)
    probabilities: torch.Tensor = torch.sigmoid(  # (L, gh, gw)
        scores / CONTRACT.bernoulli_temperature
    )
    offset: int = 1 + len(profile_spec.rank_topk_keep_ratios)
    for index in range(profile_spec.bernoulli_count):
        seed: int = derive_bernoulli_seed(context_id, index)
        generator: torch.Generator = torch.Generator(device="cpu").manual_seed(seed)
        uniforms: torch.Tensor = torch.rand(  # (L, gh, gw)
            probabilities.shape,
            dtype=torch.float32,
            generator=generator,
        )
        specs.append(
            _LogicalSpec(
                offset + index,
                f"bernoulli_{index:02d}",
                "bernoulli",
                "integer",
                index,
                None,
                seed,
                uniforms < probabilities,
            )
        )
    return tuple(specs)


def reference_log_probability(scores: torch.Tensor, mask: torch.Tensor) -> float:
    """Compute the untempered raw-sum Bernoulli log-probability.

    Args:
        scores (torch.Tensor): Contiguous CPU-FP32 logits ``(L, gh, gw)``.
        mask (torch.Tensor): Boolean fine mask with the same shape.

    Returns:
        float: Python representation of the FP32 raw token sum.

    Raises:
        ValueError: If dtype, device, or shapes violate the score contract.
    """
    if (
        scores.device.type != "cpu"
        or scores.dtype != torch.float32
        or scores.ndim != 3
        or tuple(mask.shape) != tuple(scores.shape)
    ):
        raise ValueError("scores/mask violate the CPU-FP32 (L, gh, gw) contract")
    mask_cpu: torch.Tensor = mask.to(  # (L, gh, gw)
        device="cpu",
        dtype=torch.bool,
    ).contiguous()
    return reference_log_probability_fp32(scores, mask_cpu)


def generate_candidates(
    reference_logits: torch.Tensor,
    *,
    context_id: str,
    candidate_profile: CandidateProfile = "legacy16",
) -> CandidateSet:
    """Generate the selected logical masks and deduplicate physical masks.

    Args:
        reference_logits (torch.Tensor): Raw M4.9 logits shaped ``(L, gh, gw)``.
        context_id (str): Stable video-question identity.
        candidate_profile (CandidateProfile): Runtime profile; defaults to legacy16.

    Returns:
        CandidateSet: Candidate plan; boundary17 first returns its nine base slots.

    Raises:
        TypeError: If the score tensor has a non-floating dtype.
        ValueError: If the profile, context, or score geometry is invalid.
    """
    if not isinstance(context_id, str) or not context_id:
        raise ValueError("context_id must be nonempty")
    scores: torch.Tensor = _normalize_logits(reference_logits)  # (L, gh, gw)
    specs: tuple[_LogicalSpec, ...] = _logical_specs(
        scores, context_id, candidate_profile
    )
    return _candidates_from_specs(scores, context_id, candidate_profile, specs)


def _candidates_from_specs(
    scores: torch.Tensor,
    context_id: str,
    candidate_profile: CandidateProfile,
    specs: tuple[_LogicalSpec, ...],
) -> CandidateSet:
    """Pack and deduplicate deterministic or adaptive logical mask proposals.

    Args:
        scores (torch.Tensor): Owned CPU-FP32 fine logits ``(L, gh, gw)``.
        context_id (str): Stable owning context.
        candidate_profile (CandidateProfile): Authenticated runtime family.
        specs (tuple[_LogicalSpec, ...]): Ordered materialized proposals.

    Returns:
        CandidateSet: Packed masks with original unshifted reference scores.

    Raises:
        RuntimeError: The materialized slot count differs from the profile.
    """
    masks: dict[tuple[MaskShape, bytes], torch.Tensor] = {}
    aliases: dict[tuple[MaskShape, bytes], list[_LogicalSpec]] = {}
    for spec in specs:
        mask_array: np.ndarray = spec.mask.numpy()  # (L, gh, gw) bool
        shape_list: list[int]
        packed_hex: str
        shape_list, packed_hex = pack_keep_mask(mask_array)
        shape: MaskShape = (shape_list[0], shape_list[1], shape_list[2])
        key: tuple[MaskShape, bytes] = (shape, bytes.fromhex(packed_hex))
        if key not in masks:
            masks[key] = spec.mask.clone()
            aliases[key] = []
        aliases[key].append(spec)

    physical_masks: list[PhysicalMask] = []
    for key, mask in masks.items():
        shape: MaskShape
        packed: bytes
        shape, packed = key
        mask_digest: str = packed_mask_sha256(shape, packed)
        evaluation_id: str = sha256_json(
            {
                "schema_version": MASK_SCHEMA_VERSION,
                "context_id": context_id,
                "mask_sha256": mask_digest,
            }
        )
        logical_aliases: tuple[LogicalMask, ...] = tuple(
            LogicalMask(
                context_id=context_id,
                logical_id=_logical_id(spec, context_id, evaluation_id),
                slot_index=spec.slot_index,
                slot_name=spec.slot_name,
                family=spec.family,
                parameter_kind=spec.parameter_kind,
                parameter_int=spec.parameter_int,
                parameter_float=spec.parameter_float,
                generator_seed=spec.generator_seed,
                evaluation_id=evaluation_id,
            )
            for spec in aliases[key]
        )
        physical_masks.append(
            PhysicalMask(
                evaluation_id=evaluation_id,
                packed_mask=packed,
                shape=shape,
                fine_kept_tokens=int(mask.sum().item()),
                fine_dense_tokens=int(mask.numel()),
                reference_log_probability=reference_log_probability(scores, mask),
                logical_aliases=logical_aliases,
            )
        )

    ordered_logical_masks: tuple[LogicalMask, ...] = tuple(
        sorted(
            (
                alias
                for physical_mask in physical_masks
                for alias in physical_mask.logical_aliases
            ),
            key=lambda alias: alias.slot_index,
        )
    )
    expected_counts: tuple[int, ...] = (
        (9, 11, 15, 17)
        if candidate_profile == "boundary17"
        else (candidate_profile_count(candidate_profile),)
    )
    if len(ordered_logical_masks) not in expected_counts:
        raise RuntimeError("logical candidate count drifted from the runtime profile")
    return CandidateSet(
        context_id=context_id,
        reference_logits_fp32=scores,
        reference_logits_sha256=reference_logits_sha256(scores),
        logical_masks=ordered_logical_masks,
        physical_masks=tuple(physical_masks),
        candidate_profile=candidate_profile,
    )


def extend_boundary_candidates(
    base: CandidateSet, *, correct_evaluation_ids: Collection[str]
) -> CandidateSet:
    """Add six 10%-flip and two 20%-flip proposals after base Qwen labeling.

    The lowest tested correct top-k supplies the common cutoff. Missing anchors
    and unattainable group targets produce explicit terminal metadata, never
    substitute masks. This changes proposal sampling only, keeping DPO reference
    log-probabilities under the saved original reference logits.

    Args:
        base (CandidateSet): The nine deterministic boundary17 base candidates.
        correct_evaluation_ids (Collection[str]): Completed Qwen-correct endpoints.

    Returns:
        CandidateSet: Final nine to seventeen slots plus sampling decisions.

    Raises:
        ValueError: The base is already extended or is not the boundary profile.
    """
    if (
        base.candidate_profile != "boundary17"
        or base.boundary_sampling is not None
        or len(base.logical_masks) != 9
    ):
        raise ValueError("boundary extension requires its unextended nine-slot base")
    anchor: LogicalMask | None = next(
        (
            item
            for item in base.logical_masks
            if item.family == "topk" and item.evaluation_id in correct_evaluation_ids
        ),
        None,
    )
    if anchor is None:
        skipped: tuple[BoundaryGroupRecord, ...] = tuple(
            BoundaryGroupRecord(index, target, count, "unattainable", None, None, 0.0)
            for index, (target, count) in enumerate(((0.10, 6), (0.20, 2)))
        )
        return replace(
            base,
            boundary_sampling=BoundarySamplingRecord(
                base.context_id,
                "no_correct_anchor",
                base.reference_logits_sha256,
                None,
                None,
                None,
                None,
                skipped,
                (),
                solver_tolerance=CALIBRATION_ABSOLUTE_TOLERANCE,
            ),
        )
    physical_by_id: dict[str, PhysicalMask] = {
        item.evaluation_id: item for item in base.physical_masks
    }
    anchor_mask: torch.Tensor = physical_by_id[
        anchor.evaluation_id
    ].as_tensor()  # (L,gh,gw)
    specs: list[_LogicalSpec] = [
        _LogicalSpec(
            item.slot_index,
            item.slot_name,
            item.family,
            item.parameter_kind,
            item.parameter_int,
            item.parameter_float,
            item.generator_seed,
            physical_by_id[item.evaluation_id].as_tensor(),
        )
        for item in base.logical_masks
    ]
    groups: list[BoundaryGroupRecord] = []
    realized: dict[str, tuple[int, int, int]] = {}
    cutoff: float | None = None
    for group_index, (target, count) in enumerate(((0.10, 6), (0.20, 2))):
        calibration: BoundaryCalibration = calibrate_boundary(
            base.reference_logits_fp32, anchor_mask, target_flip_rate=target
        )
        cutoff = calibration.cutoff
        generated: bool = calibration.status == "attained"
        groups.append(
            BoundaryGroupRecord(
                group_index,
                target,
                count,
                "generated" if generated else "unattainable",
                calibration.temperature,
                calibration.expected_flip_rate,
                calibration.tie_floor,
            )
        )
        if not generated:
            continue
        for draw in range(count):
            generator_index: int = draw if group_index == 0 else 6 + draw
            seed: int = derive_bernoulli_seed(base.context_id, generator_index)
            mask: torch.Tensor = sample_boundary_mask(  # (L,gh,gw) bool
                base.reference_logits_fp32, calibration, generator_seed=seed
            )
            name: str = f"bernoulli_{'low' if group_index == 0 else 'high'}_{draw:02d}"
            specs.append(
                _LogicalSpec(
                    len(specs),
                    name,
                    "bernoulli",
                    "integer",
                    generator_index,
                    None,
                    seed,
                    mask,
                )
            )
            realized[name] = (
                group_index,
                seed,
                int(torch.count_nonzero(mask ^ anchor_mask).item()),
            )
    final: CandidateSet = _candidates_from_specs(
        base.reference_logits_fp32, base.context_id, "boundary17", tuple(specs)
    )
    mask_records: tuple[BoundaryMaskRecord, ...] = tuple(
        BoundaryMaskRecord(
            item.logical_id,
            realized[item.slot_name][0],
            realized[item.slot_name][1],
            realized[item.slot_name][2],
            realized[item.slot_name][2] / anchor_mask.numel(),
        )
        for item in final.logical_masks[9:]
    )
    return replace(
        final,
        boundary_sampling=BoundarySamplingRecord(
            base.context_id,
            "complete",
            base.reference_logits_sha256,
            anchor.logical_id,
            anchor.evaluation_id,
            physical_by_id[anchor.evaluation_id].fine_kept_tokens,
            cutoff,
            tuple(groups),
            mask_records,
            solver_tolerance=CALIBRATION_ABSOLUTE_TOLERANCE,
        ),
    )


__all__: list[str] = [
    "CandidateSet",
    "LogicalMask",
    "PhysicalMask",
    "derive_bernoulli_seed",
    "generate_candidates",
    "extend_boundary_candidates",
    "packed_mask_sha256",
    "reference_logits_sha256",
    "reference_log_probability",
]
