#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run one resumable M7.2.1 mask-labeling shard.

This is deliberately a thin coordinator.  Planning, media preparation, mask
generation, Qwen labeling, resume state, and artifact publication each remain
in their own small module; this file only wires those audited boundaries in
plan order.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import torch
from torch import nn

EXPERIMENT_DIR: Path = Path(__file__).resolve().parents[2]
REPO_ROOT: Path = EXPERIMENT_DIR.parents[1]
M24_DIR: Path = EXPERIMENT_DIR.parent / "M2.4_rl_budget_accuracy"
for import_root in (REPO_ROOT, EXPERIMENT_DIR, M24_DIR):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m242.verifier import (  # noqa: E402
    CoarseContext,
    LocalVerifier,
    RolloutResult,
    VerifierInput,
)
from m721.artifact import (  # noqa: E402
    ArtifactContract,
    AttemptRow,
    ContextRow as ArtifactContextRow,
    NormalizedData,
    publish_shard_from_video_commits,
    validate_shard,
    ValidatedShard,
    ValidatedVideoCommit,
)
from m721.contract import (  # noqa: E402
    candidate_profile_attempt_ceiling,
    candidate_profile_count,
    CANDIDATE_PROFILES,
    CandidateProfile,
    CONTRACT,
)
from m721.exclusions import (  # noqa: E402
    load_exclusion_overlay,
    reconcile_exclusion_overlay,
    ReconciledOverlay,
    ShardCoverage,
)
from m721.features import (  # noqa: E402
    CachedFeatures,
    prefix_inputs_from_decoded,
    PrefixCache,
    PrefixInputs,
)
from m721.inference.context import (  # noqa: E402
    decode_video,
    DecodedVideo,
    prepare_context,
    PreparedContext,
    stage_media,
)
from m721.inference.masks import (  # noqa: E402
    CandidateSet,
    extend_boundary_candidates,
    generate_candidates,
)
from m721.inference.normalize import (  # noqa: E402
    artifact_context,
    context_plan_from_candidates,
    normalized_video_data,
    physical_mask_tensor,
)
from m721.inference.pruner import (  # noqa: E402
    ReferenceScores,
    score_reference,
    verify_cached_reference,
)
from m721.inference.qwen import (  # noqa: E402
    assert_scorer_parity,
    load_runtime_models,
    QwenLabeler,
    RuntimeModels,
)
from m721.inference.source import (  # noqa: E402
    load_source_context,
    ReusedObservation,
    SourceEvidence,
)
from m721.inference.state import (  # noqa: E402
    _tensor_sha256,
    ContextPlan,
    MaskResult,
    PhysicalMaskPlan,
    QwenObservation,
    ResumeStore,
)
from m721.plan import (  # noqa: E402
    ContextRow as PlannedContextRow,
    load_run_plan,
    load_shard_plan,
    MediaLocator,
    PhysicalVideoGroup,
    PlannedMedia,
    RunPlan,
    ShardPlan,
)
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report_safe  # noqa: E402

# Dynamic callbacks are intentional test seams around GPU and filesystem work.
ModelLoader = Callable[[torch.device], RuntimeModels]
MediaStager = Callable[[Mapping[str, MediaLocator], Path], dict[str, Path]]
# ResumeStore uses keyword-only binding arguments, so the factory intentionally
# keeps their call shape dynamic while preserving a concrete return type.
StoreFactory = Callable[..., ResumeStore]
VideoExecutor = Callable[
    [
        int,
        PhysicalVideoGroup,
        Mapping[str, Path],
        RuntimeModels,
        ResumeStore,
        frozenset[str],
        int,
    ],
    None,
]
FinalValidator = Callable[[Path, ArtifactContract, "ExecutionShard"], None]
FinalPublisher = Callable[
    [Path, ArtifactContract, "ExecutionShard", ResumeStore, str], None
]
ProgressWriter = Callable[[int, int], None]


@dataclass(frozen=True)
class WorkerOperations:
    """Injectable side-effect boundaries used by :func:`run_loaded_shard`.

    Attributes:
        load_models (ModelLoader): Load the frozen M4.9/Qwen runtime.
        stage (MediaStager): Authenticate and stage incomplete videos.
        create_store (StoreFactory): Bind resumable state after the no-op guard.
        execute_video (VideoExecutor): Evaluate and commit one whole video.
        validate_final (FinalValidator): Authenticate an existing shard.
        publish_final (FinalPublisher): Assemble a shard from video commits.
        progress (ProgressWriter): Publish completed-video progress.
    """

    load_models: ModelLoader
    stage: MediaStager
    create_store: StoreFactory
    execute_video: VideoExecutor
    validate_final: FinalValidator
    publish_final: FinalPublisher
    progress: ProgressWriter


@dataclass(frozen=True)
class WorkerOutcome:
    """Small result returned after one shard reaches a valid final artifact.

    Attributes:
        final_path (Path): Published normalized shard directory.
        resumed_videos (int): Valid video prefix found at startup.
        processed_videos (int): Videos evaluated by this invocation.
        already_complete (bool): Whether the final-shard no-op guard fired.
    """

    final_path: Path
    resumed_videos: int
    processed_videos: int
    already_complete: bool


@dataclass(frozen=True)
class ExecutionShard:
    """Base shard narrowed to plan-indexed videos retained by an overlay.

    Attributes:
        base (ShardPlan): Unchanged authenticated base shard.
        indexed_videos (tuple[tuple[int, PhysicalVideoGroup], ...]): Retained
            videos paired with their original in-shard indices.
        exclusion_overlay_sha256 (str | None): Overlay digest for a reduced
            shard, otherwise ``None``.
    """

    base: ShardPlan
    indexed_videos: tuple[tuple[int, PhysicalVideoGroup], ...]
    exclusion_overlay_sha256: str | None

    def __post_init__(self) -> None:
        """Validate an ordered nonempty subsequence of the base shard.

        Returns:
            None.

        Raises:
            ValueError: If indices or overlay binding differ from the base.
        """
        if not self.indexed_videos:
            raise ValueError("execution coverage cannot empty a shard")
        indices: tuple[int, ...] = tuple(index for index, _video in self.indexed_videos)
        if (
            len(set(indices)) != len(indices)
            or any(left >= right for left, right in zip(indices, indices[1:]))
            or any(
                index < 0
                or index >= self.base.video_count
                or self.base.physical_videos[index] != video
                for index, video in self.indexed_videos
            )
        ):
            raise ValueError("execution videos are not a base-plan subsequence")
        reduced: bool = len(self.indexed_videos) != self.base.video_count
        if reduced != (self.exclusion_overlay_sha256 is not None):
            raise ValueError("only reduced execution coverage binds an overlay")
        if reduced and self.base.parity_attempts:
            raise ValueError("exclusion recovery is supported only for production")
        if self.exclusion_overlay_sha256 is not None and (
            len(self.exclusion_overlay_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.exclusion_overlay_sha256
            )
        ):
            raise ValueError("execution overlay digest must be lowercase SHA-256")

    @property
    def videos(self) -> tuple[PhysicalVideoGroup, ...]:
        """Return retained videos in base-plan order.

        Returns:
            tuple[PhysicalVideoGroup, ...]: Included whole videos.
        """
        return tuple(video for _index, video in self.indexed_videos)

    @property
    def context_ids(self) -> tuple[str, ...]:
        """Return retained context IDs in base-plan order.

        Returns:
            tuple[str, ...]: Included samples.
        """
        return tuple(row.sample_id for video in self.videos for row in video.contexts)

    @property
    def video_count(self) -> int:
        """Return retained whole-video count.

        Returns:
            int: Included video count.
        """
        return len(self.indexed_videos)


def execution_shard(
    shard: ShardPlan,
    *,
    included_video_indices: Sequence[int] | None = None,
    exclusion_overlay_sha256: str | None = None,
) -> ExecutionShard:
    """Build an execution view while retaining original video indices.

    Args:
        shard (ShardPlan): Unchanged base shard.
        included_video_indices (Sequence[int] | None): Optional exact retained
            original positions. ``None`` selects every video.
        exclusion_overlay_sha256 (str | None): Required digest for a strict
            subset and forbidden for complete coverage.

    Returns:
        ExecutionShard: Validated execution coverage.
    """
    indices: tuple[int, ...] = (
        tuple(range(shard.video_count))
        if included_video_indices is None
        else tuple(included_video_indices)
    )
    if any(
        type(index) is not int or index < 0 or index >= shard.video_count
        for index in indices
    ):
        raise ValueError("included video index is outside the base shard")
    return ExecutionShard(
        base=shard,
        indexed_videos=tuple(
            (index, shard.physical_videos[index]) for index in indices
        ),
        exclusion_overlay_sha256=exclusion_overlay_sha256,
    )


def artifact_contract(
    plan_sha256: str,
    shard: ShardPlan,
    *,
    candidate_profile: CandidateProfile = "legacy16",
) -> ArtifactContract:
    """Build the immutable output contract for one primary shard.

    Args:
        plan_sha256 (str): Authenticated full run-plan digest.
        shard (ShardPlan): Authenticated shard plan.
        candidate_profile (CandidateProfile): Runtime roster; defaults to legacy16.

    Returns:
        ArtifactContract: Model, phase, plan, shard, and runtime roster identities.
    """
    return ArtifactContract(
        plan_sha256=plan_sha256,
        shard_id=shard.shard_id,
        candidate_phase="primary",
        evaluation_contract_sha256=CONTRACT.sha256(),
        scorer_model_id=CONTRACT.scorer_model_id,
        scorer_revision=CONTRACT.m49_policy_sha256,
        qwen_model_id=CONTRACT.qwen_model_id,
        qwen_revision=CONTRACT.qwen_revision,
        coarse_m=CONTRACT.coarse_m,
        candidate_profile=candidate_profile,
    )


def _same_visual_input(first: PreparedContext, current: PreparedContext) -> None:
    """Require question-independent Qwen pixels before reusing coarse tokens.

    Args:
        first (PreparedContext): First question prepared for the video.
        current (PreparedContext): Later question prepared for the same video.

    Returns:
        None.

    Raises:
        RuntimeError: If grid or exact processor pixels differ.
    """
    left: VerifierInput = first.prompt.verifier_input
    right: VerifierInput = current.prompt.verifier_input
    if (
        left.grid_thw is not right.grid_thw
        and not torch.equal(left.grid_thw, right.grid_thw)
    ) or (
        left.pixel_values is not right.pixel_values
        and not torch.equal(left.pixel_values, right.pixel_values)
    ):
        raise RuntimeError("same-video questions produced different visual inputs")


def _evaluate_context(
    prepared: PreparedContext,
    plan: ContextPlan,
    *,
    coarse: CoarseContext,
    labeler: QwenLabeler,
    store: ResumeStore,
    retry_reserve: int,
) -> dict[str, MaskResult]:
    """Evaluate or reload every unique physical mask for one context.

    Args:
        prepared (PreparedContext): Question-specific model input.
        plan (ContextPlan): Persisted exact candidate plan.
        coarse (CoarseContext): Reused always-kept coarse tier.
        labeler (QwenLabeler): Frozen Qwen evidence adapter.
        store (ResumeStore): Durable reserve-before-forward state.
        retry_reserve (int): Frozen shard-wide transient retry allowance.

    Returns:
        dict[str, MaskResult]: Complete results keyed by evaluation ID.
    """
    results: dict[str, MaskResult] = {}
    physical: PhysicalMaskPlan
    for physical in plan.physical_masks:
        while True:
            existing: MaskResult | None = store.load_mask_result(
                plan.context.context_id, physical.evaluation_id
            )
            if existing is not None:
                results[physical.evaluation_id] = existing
                break
            attempt: AttemptRow = store.reserve_attempt(
                plan.context.context_id, physical.evaluation_id
            )
            fine_mask: torch.Tensor = physical_mask_tensor(physical).to(
                prepared.prompt.verifier_input.pixel_values.device
            )  # (L,gh,gw)
            try:
                observation: QwenObservation = labeler.observe(
                    prepared.prompt.verifier_input,
                    fine_mask,
                    coarse,
                    evaluation_id=physical.evaluation_id,
                    option_labels=plan.context.choice_labels,
                    option_token_ids=prepared.prompt.option_token_ids,
                    gold_label=plan.context.gold_label,
                    gold_only=plan.candidate_profile == "boundary17",
                )
            except torch.cuda.OutOfMemoryError as error:
                store.fail_attempt(attempt, type(error).__name__)
                raise
            except (TimeoutError, ConnectionError, OSError) as error:
                store.fail_attempt(attempt, type(error).__name__)
                # A failed or preempted reservation requires one extra future
                # call. Count these durable rows across the entire shard so a
                # single bad mask cannot consume base slots reserved for masks
                # that have not run yet. When the count first exceeds the
                # reserve, this call already used the final permitted retry;
                # stop without making another attempt.
                debits: int = sum(row.status != "succeeded" for row in store.attempts())
                if debits > retry_reserve:
                    raise
                continue
            except Exception as error:
                store.fail_attempt(attempt, type(error).__name__)
                raise
            results[physical.evaluation_id] = store.publish_mask_result(
                plan.context, physical, attempt, observation
            )
            break
    return results


def _run_parity(
    prepared: PreparedContext,
    plan: ContextPlan,
    results: Mapping[str, MaskResult],
    *,
    coarse: CoarseContext,
    labeler: QwenLabeler,
    store: ResumeStore,
) -> None:
    """Spend one smoke-only scorer call on the exact dense m=2 mask.

    Args:
        prepared (PreparedContext): Question-specific inputs.
        plan (ContextPlan): Persisted candidate plan.
        results (Mapping[str, MaskResult]): Completed label-adapter results.
        coarse (CoarseContext): Reused m=2 tier.
        labeler (QwenLabeler): Label adapter and underlying verifier.
        store (ResumeStore): Durable attempt ledger.

    Returns:
        None.
    """
    dense_id: str = next(
        row.evaluation_id for row in plan.candidates if row.slot_index == 0
    )
    dense: PhysicalMaskPlan = next(
        mask for mask in plan.physical_masks if mask.evaluation_id == dense_id
    )
    if dense.fine_kept_tokens != dense.fine_dense_tokens:
        raise RuntimeError("slot zero is not the all-ones fine mask")
    successful_dense_attempts: int = sum(
        row.context_id == plan.context.context_id
        and row.evaluation_id == dense_id
        and row.status == "succeeded"
        for row in store.attempts()
    )
    # The first success produced the normalized dense evaluation.  A second
    # success is the separately charged M2.4 scorer parity call.
    required_successes: int = 1 if results[dense_id].source_evidence is not None else 2
    if successful_dense_attempts >= required_successes:
        return
    attempt: AttemptRow = store.reserve_auxiliary_attempt(
        plan.context.context_id, dense_id
    )
    try:
        scorer: RolloutResult = labeler.verifier.score_hard_mask(
            prepared.prompt.verifier_input,
            physical_mask_tensor(dense).to(
                prepared.prompt.verifier_input.pixel_values.device
            ),
            coarse,
        )
        assert_scorer_parity(
            results[dense_id].observation,
            gold_token_id=results[dense_id].observation.option_token_ids[
                plan.context.choice_labels.index(plan.context.gold_label)
            ],
            scorer_gold_probability=scorer.gold_probability,
            scorer_correct=scorer.correct,
        )
    except Exception as error:
        store.finish_auxiliary_attempt(
            attempt, succeeded=False, error_type=type(error).__name__
        )
        raise
    store.finish_auxiliary_attempt(attempt, succeeded=True)


def _import_source_results(
    plan: ContextPlan, source: SourceEvidence | None, store: ResumeStore
) -> None:
    """Adopt only exact planned physical masks from authenticated prior evidence.

    Args:
        plan (ContextPlan): Persisted deterministic or final adaptive plan.
        source (SourceEvidence | None): Matching old scores and successful labels.
        store (ResumeStore): Destination state and uncharged-import publisher.

    Returns:
        None.
    """
    if source is None:
        return
    for physical in plan.physical_masks:
        reused: ReusedObservation | None = source.observations.get(
            physical.evaluation_id
        )
        if (
            reused is not None
            and store.load_mask_result(plan.context.context_id, physical.evaluation_id)
            is None
        ):
            store.import_mask_result(
                plan.context, physical, reused.observation, reused.provenance
            )


def _evaluate_media(
    planned: PlannedMedia,
    media_path: Path,
    models: RuntimeModels,
    labeler: QwenLabeler,
    store: ResumeStore,
    parity_context_ids: frozenset[str],
    retry_reserve: int,
) -> tuple[tuple[ContextPlan, ...], dict[str, MaskResult]]:
    """Decode one exact asset once and evaluate only its questions.

    Args:
        planned (PlannedMedia): Exact media asset and its selected questions.
        media_path (Path): Authenticated loose or staged media file.
        models (RuntimeModels): Loaded M4.9 reference and Qwen runtime.
        labeler (QwenLabeler): Shared frozen Qwen evidence adapter.
        store (ResumeStore): Durable shard state.
        parity_context_ids (frozenset[str]): Smoke contexts needing parity.
        retry_reserve (int): Frozen shard-wide transient retry allowance.

    Returns:
        tuple[tuple[ContextPlan, ...], dict[str, MaskResult]]: Context plans and
        completed evaluations for this exact asset.
    """
    first_row: PlannedContextRow = planned.contexts[0]
    video: DecodedVideo = decode_video(
        media_path,
        planned=first_row.geometry,
        duration_seconds=first_row.duration_seconds,
        native_height=first_row.native_height,
        native_width=first_row.native_width,
    )
    store.bind_decoded_frames(
        planned.media_id,
        video.frames_uint8,
        tuple(row.sample_id for row in planned.contexts),
    )
    # One bounded resident visual record serves every question on this exact
    # decoded asset; constructing per question would reload the large payload.
    # A new mask-output lineage can reuse the original frozen tower captures:
    # prefix keys bind scorer/input identities and do not depend on candidates.
    prefix_cache: PrefixCache = PrefixCache(
        models.prefix_cache_root or store.root.parent.parent / "prefix_cache"
    )
    first_prepared: PreparedContext | None = None
    coarse: CoarseContext | None = None
    plans: list[ContextPlan] = []
    results: dict[str, MaskResult] = {}
    for row in planned.contexts:
        prepared: PreparedContext = prepare_context(
            row,
            video,
            processor=models.processor,
            im_end_id=models.im_end_id,
            device=video_device(models),
            prepared_video=(
                first_prepared.prompt.prepared_video if first_prepared else None
            ),
        )
        if first_prepared is None:
            first_prepared = prepared
            coarse = labeler.prepare_coarse(
                prepared.prompt.verifier_input, video.frames
            )
            if coarse is None:
                raise RuntimeError("coarse_m=2 unexpectedly produced no coarse tier")
            if coarse.token_count != video.geometry.coarse_tokens:
                raise RuntimeError("encoded coarse token count differs from plan")
        else:
            _same_visual_input(first_prepared, prepared)
        assert coarse is not None
        context: ArtifactContextRow = artifact_context(
            row, video, prepared.prompt.prompt_sha256
        )
        plan: ContextPlan | None = store.load_context_plan(context.context_id)
        source: SourceEvidence | None = None
        if models.reuse_source_run_roots and (
            plan is None or plan.boundary_sampling is None
        ):
            source = load_source_context(
                models.reuse_source_run_roots,
                expected_contract=store.contract,
                context=context,
                decoded_frames_sha256=_tensor_sha256(video.frames_uint8),
                decoded_frames_shape=tuple(video.frames_uint8.shape),
                media_id=planned.media_id,
            )
        prefix_inputs: PrefixInputs | None = None
        cached_features: CachedFeatures | None = None
        if store.contract.candidate_profile != "boundary17" or (
            plan is None and source is None and not models.require_source_logits
        ):
            # Retain the historical resident-cache path. The new boundary pass
            # captures prefixes only for genuinely fresh contexts.
            prefix_inputs = prefix_inputs_from_decoded(
                row, video.geometry, prepared.prompt.scorer_prompt
            )
            cached_features = prefix_cache.get_or_create(
                prefix_inputs,
                prepared.prompt.pruner_frames,
                prepared.prompt.verifier_input.grid_thw,
                models.bundle.policy,
            )
        if plan is None:
            scores: torch.Tensor  # (L, gh, gw) CPU FP32
            if source is not None:
                scores = source.reference_logits_fp32
            else:
                if models.require_source_logits:
                    raise RuntimeError(
                        f"repair lacks saved reference logits: {context.context_id}"
                    )
                assert prefix_inputs is not None and cached_features is not None
                reference: ReferenceScores
                if context.context_id == models.reference_cache_parity_context_id:
                    reference = verify_cached_reference(
                        models.bundle.policy,
                        prepared.prompt,
                        expected_shape=context.fine_grid_shape,
                        cached_features=cached_features,
                        cache=prefix_cache,
                        inputs=prefix_inputs,
                    )
                else:
                    reference = score_reference(
                        models.bundle.policy,
                        prepared.prompt,
                        expected_shape=context.fine_grid_shape,
                        cached_features=cached_features,
                    )
                scores = reference.logits_fp32
            generated: CandidateSet = generate_candidates(
                scores,
                context_id=context.context_id,
                candidate_profile=store.contract.candidate_profile,
            )
            plan = store.publish_context_plan(
                context_plan_from_candidates(context, generated)
            )
        elif plan.context != context:
            raise RuntimeError("persisted context differs from decoded input")
        if source is not None and not torch.equal(
            source.reference_logits_fp32, plan.reference_scores_fp32
        ):
            raise RuntimeError("saved source logits differ from resumed context")
        _import_source_results(plan, source, store)
        context_results: dict[str, MaskResult] = _evaluate_context(
            prepared,
            plan,
            coarse=coarse,
            labeler=labeler,
            store=store,
            retry_reserve=retry_reserve,
        )
        if plan.candidate_profile == "boundary17" and plan.boundary_sampling is None:
            base: CandidateSet = generate_candidates(
                plan.reference_scores_fp32,
                context_id=context.context_id,
                candidate_profile="boundary17",
            )
            extended: CandidateSet = extend_boundary_candidates(
                base,
                correct_evaluation_ids={
                    key
                    for key, result in context_results.items()
                    if result.observation.correct
                },
            )
            plan = store.publish_boundary_extension(
                context_plan_from_candidates(context, extended)
            )
            _import_source_results(plan, source, store)
            context_results = _evaluate_context(
                prepared,
                plan,
                coarse=coarse,
                labeler=labeler,
                store=store,
                retry_reserve=retry_reserve,
            )
        if context.context_id in parity_context_ids:
            _run_parity(
                prepared,
                plan,
                context_results,
                coarse=coarse,
                labeler=labeler,
                store=store,
            )
        plans.append(plan)
        results.update(context_results)
    return tuple(plans), results


def execute_video(
    video_index: int,
    planned: PhysicalVideoGroup,
    media_paths: Mapping[str, Path],
    models: RuntimeModels,
    store: ResumeStore,
    parity_context_ids: frozenset[str],
    retry_reserve: int,
) -> None:
    """Evaluate all exact assets, then atomically commit one physical video.

    Resume intentionally remains at canonical-video granularity. A restart may
    redo already evaluated media within an uncommitted canonical group, but
    durable per-mask state makes those forwards no-ops and the aggregate commit
    can never expose only a subset of the physical video's assets.

    Args:
        video_index (int): Zero-based canonical-video position in the shard.
        planned (PhysicalVideoGroup): Canonical video and exact media assets.
        media_paths (Mapping[str, Path]): Staged paths keyed by exact media ID.
        models (RuntimeModels): Loaded M4.9 reference and Qwen runtime.
        store (ResumeStore): Durable shard state.
        parity_context_ids (frozenset[str]): Smoke contexts needing parity.
        retry_reserve (int): Frozen shard-wide transient retry allowance.

    Returns:
        None.
    """
    expected_media_ids: tuple[str, ...] = tuple(
        media.media_id for media in planned.media
    )
    if set(media_paths) != set(expected_media_ids):
        raise RuntimeError("staged paths differ from the physical-video media")
    started: float = time.perf_counter()
    verifier: LocalVerifier = cast(LocalVerifier, models.bundle.verifier)
    labeler: QwenLabeler = QwenLabeler(verifier, models.processor.tokenizer)
    plans_by_id: dict[str, ContextPlan] = {}
    results: dict[str, MaskResult] = {}
    for media in planned.media:
        media_plans: tuple[ContextPlan, ...]
        media_results: dict[str, MaskResult]
        media_plans, media_results = _evaluate_media(
            media,
            media_paths[media.media_id],
            models,
            labeler,
            store,
            parity_context_ids,
            retry_reserve,
        )
        for plan in media_plans:
            if plan.context.context_id in plans_by_id:
                raise RuntimeError("context repeats across physical-video media")
            plans_by_id[plan.context.context_id] = plan
        overlap: set[str] = set(results).intersection(media_results)
        if overlap:
            raise RuntimeError("evaluation repeats across physical-video media")
        results.update(media_results)
    ordered_plans: list[ContextPlan] = [
        plans_by_id[row.sample_id] for row in planned.contexts
    ]
    data: NormalizedData = normalized_video_data(ordered_plans, results)
    store.commit_video(
        video_index=video_index,
        video_id=planned.physical_video_id,
        data=data,
        elapsed_seconds=time.perf_counter() - started,
    )


def video_device(models: RuntimeModels) -> torch.device:
    """Return the Qwen embedding device.

    Args:
        models (RuntimeModels): Loaded runtime.

    Returns:
        torch.device: Device holding Qwen input embeddings.
    """
    if models.bundle.qwen is None:
        raise RuntimeError("Qwen is unavailable")
    embeddings: nn.Embedding = cast(
        nn.Embedding, models.bundle.qwen.model.get_input_embeddings()
    )
    return embeddings.weight.device


def _validate_final(
    path: Path, contract: ArtifactContract, shard: ExecutionShard
) -> None:
    """Authenticate an existing final shard against its exact plan.

    Args:
        path (Path): Final shard directory.
        contract (ArtifactContract): Expected contract.
        shard (ExecutionShard): Expected retained coverage and base budget.

    Returns:
        None.
    """
    validated: ValidatedShard = validate_shard(path, expected_contract=contract)
    if (
        validated.manifest.video_ids
        != tuple(video.physical_video_id for video in shard.videos)
        or tuple(row.context_id for row in validated.data.contexts) != shard.context_ids
        or validated.manifest.max_attempts
        != candidate_profile_attempt_ceiling(
            contract.candidate_profile,
            shard.base.context_count,
            shard.base.max_attempts,
        )
        or validated.manifest.exclusion_overlay_sha256 != shard.exclusion_overlay_sha256
    ):
        raise RuntimeError("final shard differs from the loaded shard plan")


def _publish_final(
    path: Path,
    contract: ArtifactContract,
    shard: ExecutionShard,
    store: ResumeStore,
    staging_token: str,
) -> None:
    """Publish a final shard from validated video commits only.

    Args:
        path (Path): Final shard destination.
        contract (ArtifactContract): Expected artifact identity.
        shard (ExecutionShard): Ordered retained coverage and base budget.
        store (ResumeStore): Durable commit and attempt state.
        staging_token (str): Job/restart-scoped staging token.

    Returns:
        None.
    """
    published: ValidatedShard = publish_shard_from_video_commits(
        path,
        contract=contract,
        video_commit_paths=[
            store.video_commit_path(index, video.physical_video_id)
            for index, video in shard.indexed_videos
        ],
        attempts=store.attempts(),
        max_attempts=candidate_profile_attempt_ceiling(
            contract.candidate_profile,
            shard.base.context_count,
            shard.base.max_attempts,
        ),
        staging_token=staging_token,
        expected_context_ids_by_video=tuple(
            tuple(row.sample_id for row in video.contexts) for video in shard.videos
        ),
        expected_video_indices=tuple(index for index, _video in shard.indexed_videos),
        exclusion_overlay_sha256=shard.exclusion_overlay_sha256,
    )
    if published.path != path:
        raise RuntimeError("publisher returned another shard path")
    _validate_final(path, contract, shard)


def _progress(completed: int, total: int) -> None:
    """Report exact whole-video progress without making telemetry fatal.

    Args:
        completed (int): Completed video commits.
        total (int): Planned videos.

    Returns:
        None.
    """
    report_safe(100.0 * completed / total, progress_total=(completed, total))


DEFAULT_OPERATIONS: WorkerOperations = WorkerOperations(
    load_models=load_runtime_models,
    stage=stage_media,
    create_store=ResumeStore,
    execute_video=execute_video,
    validate_final=_validate_final,
    publish_final=_publish_final,
    progress=_progress,
)


def _validate_exclusion_resume_state(
    shard: ShardPlan, execution: ExecutionShard, store: ResumeStore
) -> None:
    """Reject state already attributable to a newly excluded video.

    Recovery overlays are intentionally subtractive. Reusing a ledger row or
    whole-video commit for removed data would make the reduced shard internally
    inconsistent even if its context/evaluation tables omitted that data.

    Args:
        shard (ShardPlan): Unchanged base shard.
        execution (ExecutionShard): Retained plan-indexed video subsequence.
        store (ResumeStore): Existing durable state for the base shard.

    Returns:
        None.

    Raises:
        RuntimeError: If an excluded context has an attempt or an excluded
            physical video already has a published commit.
    """
    if execution.exclusion_overlay_sha256 is None:
        return
    included_indices: set[int] = {index for index, _video in execution.indexed_videos}
    excluded_context_ids: set[str] = set()
    for index, video in enumerate(shard.physical_videos):
        if index in included_indices:
            continue
        excluded_context_ids.update(row.sample_id for row in video.contexts)
        commit_path: Path = store.video_commit_path(index, video.physical_video_id)
        if commit_path.exists() or commit_path.is_symlink():
            raise RuntimeError("an excluded physical video already has a commit")
    if any(row.context_id in excluded_context_ids for row in store.attempts()):
        raise RuntimeError("an excluded context already has an attempt")


def run_loaded_shard(
    shard: ShardPlan,
    *,
    contract: ArtifactContract,
    run_root: Path,
    staging_root: Path,
    staging_token: str,
    device: torch.device,
    included_video_indices: Sequence[int] | None = None,
    exclusion_overlay_sha256: str | None = None,
    reference_cache_parity: bool = False,
    prefix_cache_root: Path | None = None,
    reuse_source_run_roots: Sequence[Path] = (),
    require_source_logits: bool = False,
    operations: WorkerOperations = DEFAULT_OPERATIONS,
) -> WorkerOutcome:
    """Run an authenticated shard with final/no-model resume fast paths.

    Args:
        shard (ShardPlan): Authenticated shard input.
        contract (ArtifactContract): Exact output binding.
        run_root (Path): External result and state root.
        staging_root (Path): Node-local media staging root.
        staging_token (str): Job/restart-scoped safe token.
        device (torch.device): CUDA device for model execution.
        included_video_indices (Sequence[int] | None): Optional retained
            original video positions from a reconciled overlay.
        exclusion_overlay_sha256 (str | None): Semantic overlay digest required
            when ``included_video_indices`` is a strict subset.
        reference_cache_parity (bool): Smoke-only first-context full-tower/cache
            parity gate, disabled for production to avoid extra forwards.
        prefix_cache_root (Path | None): Optional absolute shared prefix cache.
        reuse_source_run_roots (Sequence[Path]): Read-only old evidence roots.
        require_source_logits (bool): Reject repair contexts without stored scores.
        operations (WorkerOperations): Injectable side-effect boundaries.

    Returns:
        WorkerOutcome: Final path and resume counts.

    Raises:
        ValueError: If the prefix root is relative or parity is not a smoke run.
    """
    if prefix_cache_root is not None and not prefix_cache_root.is_absolute():
        raise ValueError("prefix-cache-root must be absolute")
    if (
        reuse_source_run_roots or require_source_logits
    ) and contract.candidate_profile != "boundary17":
        raise ValueError("source evidence reuse requires boundary17")
    if require_source_logits and not reuse_source_run_roots:
        raise ValueError("require-source-logits needs at least one source run")
    for source_root in reuse_source_run_roots:
        if (
            not source_root.is_absolute()
            or source_root.is_symlink()
            or not source_root.is_dir()
            or source_root.resolve() == run_root.resolve()
        ):
            raise ValueError(
                "source run must be a distinct absolute nonsymlink directory"
            )
    if reference_cache_parity and not shard.parity_attempts:
        raise ValueError("reference cache parity is supported only by the smoke plan")
    execution: ExecutionShard = execution_shard(
        shard,
        included_video_indices=included_video_indices,
        exclusion_overlay_sha256=exclusion_overlay_sha256,
    )
    final_path: Path = run_root / "shards" / shard.shard_id
    if final_path.exists() or final_path.is_symlink():
        operations.validate_final(final_path, contract, execution)
        operations.progress(execution.video_count, execution.video_count)
        return WorkerOutcome(final_path, execution.video_count, 0, True)

    state_root: Path = run_root / "state" / shard.shard_id
    store: ResumeStore = operations.create_store(
        state_root,
        contract=contract,
        max_attempts=candidate_profile_attempt_ceiling(
            contract.candidate_profile, shard.context_count, shard.max_attempts
        ),
        staging_token=staging_token,
    )
    _validate_exclusion_resume_state(shard, execution, store)

    indexed_video_ids: tuple[tuple[int, str], ...] = tuple(
        (index, video.physical_video_id) for index, video in execution.indexed_videos
    )
    prefix: tuple[ValidatedVideoCommit, ...] = store.completed_video_prefix_indexed(
        indexed_video_ids
    )
    resumed: int = len(prefix)
    operations.progress(resumed, execution.video_count)
    if resumed == execution.video_count:
        operations.publish_final(final_path, contract, execution, store, staging_token)
        operations.progress(execution.video_count, execution.video_count)
        return WorkerOutcome(final_path, resumed, 0, False)

    incomplete: tuple[tuple[int, PhysicalVideoGroup], ...] = execution.indexed_videos[
        resumed:
    ]
    locators: dict[str, MediaLocator] = {
        media.media_id: media.contexts[0].media
        for _index, video in incomplete
        for media in video.media
    }
    staged: dict[str, Path] = operations.stage(locators, staging_root / shard.shard_id)
    if set(staged) != set(locators):
        raise RuntimeError("staged media coverage differs from the incomplete plan")
    models: RuntimeModels = operations.load_models(device)
    if reuse_source_run_roots or require_source_logits:
        models = replace(
            models,
            reuse_source_run_roots=tuple(reuse_source_run_roots),
            require_source_logits=require_source_logits,
        )
    if prefix_cache_root is not None:
        models = replace(models, prefix_cache_root=prefix_cache_root)
    if reference_cache_parity:
        models = replace(models, reference_cache_parity_context_id=shard.context_ids[0])
    parity_ids: frozenset[str] = frozenset(shard.context_ids[: shard.parity_attempts])
    for progress_index, (video_index, video) in enumerate(incomplete, start=resumed):
        media_paths: dict[str, Path] = {
            media.media_id: staged[media.media_id] for media in video.media
        }
        operations.execute_video(
            video_index,
            video,
            media_paths,
            models,
            store,
            parity_ids,
            shard.retry_reserve,
        )
        operations.progress(progress_index + 1, execution.video_count)
    operations.publish_final(final_path, contract, execution, store, staging_token)
    return WorkerOutcome(final_path, resumed, len(incomplete), False)


def _shard_index(argument: int | None) -> int:
    """Resolve a nonnegative shard index from CLI or SLURM array state.

    Args:
        argument (int | None): Explicit CLI index.

    Returns:
        int: Resolved zero-based shard index.

    Raises:
        ValueError: If neither source provides a nonnegative integer.
    """
    raw: str = (
        str(argument)
        if argument is not None
        else os.environ.get("SLURM_ARRAY_TASK_ID", "")
    )
    try:
        index: int = int(raw)
    except ValueError as error:
        raise ValueError(
            "--shard-index or SLURM_ARRAY_TASK_ID must provide an integer"
        ) from error
    if index < 0:
        raise ValueError("shard index must be nonnegative")
    return index


def _parser() -> argparse.ArgumentParser:
    """Build the strict worker CLI.

    Returns:
        argparse.ArgumentParser: Worker argument parser.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--staging-token", required=True)
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--exclusion-overlay", type=Path)
    parser.add_argument("--expected-exclusion-overlay-sha256")
    parser.add_argument("--expected-exclusion-overlay-file-sha256")
    parser.add_argument("--reference-cache-parity", action="store_true")
    parser.add_argument(
        "--prefix-cache-root",
        type=Path,
        help="Absolute shared frozen-prefix cache; defaults below run-root.",
    )
    parser.add_argument(
        "--candidate-profile",
        choices=CANDIDATE_PROFILES,
        default="legacy16",
        help="Primary candidate roster; topk_dense9 uses dense plus top-k 10..80%%.",
    )
    parser.add_argument(
        "--reuse-source-run-root", action="append", type=Path, default=[]
    )
    parser.add_argument("--require-source-logits", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Load one shard plan and run it to an authenticated final artifact.

    Args:
        argv (Sequence[str] | None): Optional explicit CLI arguments.

    Returns:
        int: Zero on success.
    """
    args: argparse.Namespace = _parser().parse_args(argv)
    log_file: Path = Path(args.log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log: logging.Logger = setup_logger("m721.run_shard", log_file, mode="a")
    shard_index: int = _shard_index(args.shard_index)
    overlay_arguments: tuple[object, ...] = (
        args.exclusion_overlay,
        args.expected_exclusion_overlay_sha256,
        args.expected_exclusion_overlay_file_sha256,
    )
    if any(value is not None for value in overlay_arguments) and not all(
        value is not None for value in overlay_arguments
    ):
        raise ValueError("all exclusion-overlay arguments must be supplied together")
    included_video_indices: tuple[int, ...] | None = None
    exclusion_overlay_sha256: str | None = None
    if args.exclusion_overlay is None:
        shard: ShardPlan = load_shard_plan(
            Path(args.plan_dir),
            shard_index,
            expected_plan_sha256=str(args.expected_plan_sha256),
        )
    else:
        run_plan: RunPlan = load_run_plan(
            Path(args.plan_dir), str(args.expected_plan_sha256)
        )
        overlay = load_exclusion_overlay(
            Path(args.exclusion_overlay),
            expected_overlay_sha256=str(args.expected_exclusion_overlay_sha256),
            expected_file_sha256=str(args.expected_exclusion_overlay_file_sha256),
        )
        reconciled: ReconciledOverlay = reconcile_exclusion_overlay(run_plan, overlay)
        selected: ShardCoverage = reconciled.shard_for_index(shard_index)
        if not selected.is_reduced:
            raise ValueError("overlay worker may run only an affected shard")
        shard = run_plan.shards[shard_index]
        included_video_indices = selected.included_video_indices
        exclusion_overlay_sha256 = overlay.sha256()
    contract: ArtifactContract = artifact_contract(
        str(args.expected_plan_sha256),
        shard,
        candidate_profile=cast(CandidateProfile, args.candidate_profile),
    )
    log.info(
        "starting shard=%s index=%d videos=%d contexts=%d max_attempts=%d "
        "candidate_profile=%s candidates_per_context=%d",
        shard.shard_id,
        shard.shard_index,
        shard.video_count,
        shard.context_count,
        candidate_profile_attempt_ceiling(
            contract.candidate_profile, shard.context_count, shard.max_attempts
        ),
        contract.candidate_profile,
        candidate_profile_count(contract.candidate_profile),
    )
    log.info(
        "prefix_cache_root=%s",
        args.prefix_cache_root or Path(args.run_root) / "prefix_cache",
    )
    outcome: WorkerOutcome = run_loaded_shard(
        shard,
        contract=contract,
        run_root=Path(args.run_root),
        staging_root=Path(args.staging_root),
        staging_token=str(args.staging_token),
        device=torch.device(str(args.device)),
        included_video_indices=included_video_indices,
        exclusion_overlay_sha256=exclusion_overlay_sha256,
        reference_cache_parity=bool(args.reference_cache_parity),
        prefix_cache_root=args.prefix_cache_root,
        reuse_source_run_roots=cast(list[Path], args.reuse_source_run_root),
        require_source_logits=bool(args.require_source_logits),
    )
    log.info(
        "finished shard=%s final=%s resumed=%d processed=%d no_op=%s",
        shard.shard_id,
        outcome.final_path,
        outcome.resumed_videos,
        outcome.processed_videos,
        outcome.already_complete,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__: list[str] = [
    "ExecutionShard",
    "WorkerOperations",
    "WorkerOutcome",
    "artifact_contract",
    "execute_video",
    "execution_shard",
    "run_loaded_shard",
]
