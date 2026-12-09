# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Convert M7.2.1 plan, mask, and inference records into artifact rows."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import cast

import numpy as np
import torch
from m721.artifact import (
    CandidateRow,
    ContextRow as ArtifactContextRow,
    EvaluationRow,
    NormalizedData,
)
from m721.artifact.boundary import ImportedEvaluationRecord
from m721.contract import CandidateProfile, sha256_json
from m721.inference.context import DecodedVideo
from m721.inference.geometry import GeometryPlan
from m721.inference.masks import CandidateSet
from m721.inference.state import ContextPlan, MaskResult, PhysicalMaskPlan
from m721.plan import ContextRow as PlannedContextRow
from stove.keep_mask import unpack_keep_mask


def artifact_context(
    row: PlannedContextRow,
    video: DecodedVideo,
    rendered_prompt_sha256: str,
) -> ArtifactContextRow:
    """Normalize one authenticated plan row after exact media decoding.

    Args:
        row (PlannedContextRow): Authenticated roster projection.
        video (DecodedVideo): Exact sampled frames and decoded geometry.
        rendered_prompt_sha256 (str): Hash of Qwen prompt and modality IDs.

    Returns:
        ArtifactContextRow: Stable normalized context row.
    """
    geometry: GeometryPlan = video.geometry
    if geometry.source_frame_count is None:
        raise ValueError("decoded video lacks its source frame count")
    source_row_sha256: str = sha256_json(row.to_dict())
    reference_key: str = "context_" + sha256_json(
        {"context_id": row.sample_id, "source_row_sha256": source_row_sha256}
    )
    return ArtifactContextRow(
        context_id=row.sample_id,
        sample_id=row.sample_id,
        physical_video_id=row.physical_video_id,
        split="validation" if row.membership_band.startswith("val") else "train",
        source_dataset=row.source_subset,
        source_row_sha256=source_row_sha256,
        prompt=row.question,
        prompt_sha256=row.question_sha256,
        rendered_prompt_sha256=rendered_prompt_sha256,
        choice_labels=row.choice_labels,
        choice_texts=row.choice_texts,
        gold_label=row.gold,
        source_frame_count=geometry.source_frame_count,
        frame_indices=geometry.frame_indices,
        frame_height=geometry.frame_height,
        frame_width=geometry.frame_width,
        fine_grid_shape=geometry.fine_grid_shape,
        coarse_grid_shape=geometry.coarse_grid_shape,
        reference_scores_key=reference_key,
    )


def context_plan_from_candidates(
    context: ArtifactContextRow,
    candidates: CandidateSet,
) -> ContextPlan:
    """Convert generator output into the exact durable pre-Qwen plan.

    Args:
        context (ArtifactContextRow): Normalized owning context.
        candidates (CandidateSet): Alias-preserving generated masks and scores.

    Returns:
        ContextPlan: Reference scores, logical slots, and physical masks.
    """
    if candidates.context_id != context.context_id:
        raise ValueError("candidate set belongs to another context")
    logical_rows: tuple[CandidateRow, ...] = tuple(
        CandidateRow(
            context_id=item.context_id,
            logical_id=item.logical_id,
            slot_index=item.slot_index,
            slot_name=item.slot_name,
            family=item.family,
            parameter_kind=item.parameter_kind,
            parameter_int=item.parameter_int,
            parameter_float=item.parameter_float,
            generator_seed=item.generator_seed,
            evaluation_id=item.evaluation_id,
        )
        for item in candidates.logical_masks
    )
    physical_rows: tuple[PhysicalMaskPlan, ...] = tuple(
        PhysicalMaskPlan(
            evaluation_id=item.evaluation_id,
            packed_mask=item.packed_mask,
            shape=item.shape,
            fine_kept_tokens=item.fine_kept_tokens,
            fine_dense_tokens=item.fine_dense_tokens,
            coarse_tokens=math.prod(context.coarse_grid_shape),
            reference_log_probability=item.reference_log_probability,
        )
        for item in candidates.physical_masks
    )
    return ContextPlan(
        context=context,
        candidates=logical_rows,
        physical_masks=physical_rows,
        reference_scores_fp32=candidates.reference_logits_fp32,
        candidate_profile=candidates.candidate_profile,
        boundary_sampling=candidates.boundary_sampling,
    )


def normalized_video_data(
    plans: Sequence[ContextPlan],
    results: Mapping[str, MaskResult],
) -> NormalizedData:
    """Join persisted context plans and mask results into one video payload.

    Args:
        plans (Sequence[ContextPlan]): Context plans in question order.
        results (Mapping[str, MaskResult]): Results keyed by evaluation ID.

    Returns:
        NormalizedData: Complete normalized rows and tensors.

    Raises:
        RuntimeError: If any planned evaluation has no result.
        ValueError: If context plans mix runtime candidate profiles.
    """
    candidate_profile: CandidateProfile = (
        plans[0].candidate_profile if plans else "legacy16"
    )
    if any(plan.candidate_profile != candidate_profile for plan in plans):
        raise ValueError("video context plans mix candidate profiles")
    contexts: tuple[ArtifactContextRow, ...] = tuple(plan.context for plan in plans)
    candidates: tuple[CandidateRow, ...] = tuple(
        row for plan in plans for row in plan.candidates
    )
    evaluations: list[EvaluationRow] = []
    hidden: dict[str, torch.Tensor] = {}
    for plan in plans:
        for physical in plan.physical_masks:
            result: MaskResult | None = results.get(physical.evaluation_id)
            if result is None:
                raise RuntimeError(f"missing mask result: {physical.evaluation_id}")
            evaluation: EvaluationRow = result.to_evaluation_row(plan.context, physical)
            evaluations.append(evaluation)
            hidden[result.qwen_hidden_key] = result.observation.hidden_bf16
    reference_scores: dict[str, torch.Tensor] = {
        plan.context.reference_scores_key: plan.reference_scores_fp32 for plan in plans
    }
    return NormalizedData(
        contexts=contexts,
        candidates=candidates,
        evaluations=tuple(evaluations),
        reference_scores=reference_scores,
        qwen_hidden=hidden,
        candidate_profile=candidate_profile,
        boundary_sampling=tuple(
            plan.boundary_sampling
            for plan in plans
            if plan.boundary_sampling is not None
        ),
        imported_evaluations=tuple(
            cast(ImportedEvaluationRecord, results[mask.evaluation_id].source_evidence)
            for plan in plans
            for mask in plan.physical_masks
            if results[mask.evaluation_id].source_evidence is not None
        ),
    )


def physical_mask_tensor(mask: PhysicalMaskPlan) -> torch.Tensor:
    """Decode one packed fine mask without depending on generator objects.

    Args:
        mask (PhysicalMaskPlan): Persisted physical mask.

    Returns:
        torch.Tensor: Contiguous CPU Boolean ``(L,gh,gw)`` mask.
    """
    array: np.ndarray = unpack_keep_mask(  # (L,gh,gw) bool
        mask.packed_mask.hex(), mask.shape
    )
    return torch.from_numpy(array).to(dtype=torch.bool).contiguous()


__all__: list[str] = [
    "artifact_context",
    "context_plan_from_candidates",
    "normalized_video_data",
    "physical_mask_tensor",
]
