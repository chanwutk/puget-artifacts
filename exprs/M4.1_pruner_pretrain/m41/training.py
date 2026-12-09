# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Distributed training, validation, and memory calibration for M4.1."""

from __future__ import annotations

import logging
import math
import os
import random
import re
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import cast, ContextManager, Generic, TypeAlias, TypeVar

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from stove.progress import report
from stove.pruner import (
    GlobalTileGeometry,
    NaFlexVisionInputs,
    Patch32VisionInputs,
    QueryStates,
    TextFeatures,
    VisionFeatures,
    VisionInputs,
)
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .batching import (
    epoch_update_windows,
    measure_microbatch_contract,
    MicrobatchContract,
    MicrobatchIdentity,
    rank_microbatches,
    SmokeObservation,
)
from .cache import FeatureCacheReader
from .checkpoint import capture_rng_state, PartialEpochMetrics, restore_rng_state
from .config import (
    BackboneRoute,
    bucket_boundaries,
    DEFAULT_CACHE_BATCH_SIZE,
    Stage,
    TrainingConfig,
)
from .data import (
    ArrowRouteDataset,
    collate_cached_text,
    collate_cached_vision,
    collate_labels,
    collate_tokenized,
    collate_vision,
    CollatedBatch,
    CorpusManifest,
    prepare_vision_image,
    RouteSample,
    tokenize_prompt,
)
from .loss import ddp_sample_mean_loss, masked_bce_per_sample
from .metrics import evaluate_sample, SampleMetrics
from .stages import (
    build_optimizer,
    FullStage,
    OptimizerBundle,
    StageModule,
    VisionHeadStage,
)
from .transition_sampling import (
    build_transition_sampling_plan,
    TRANSITION_SAMPLE_LIMIT,
    TransitionSamplingPlan,
)

# A single outer worker deliberately bounds host work to the one batch that can
# overlap the currently executing accelerator batch. Live-image construction
# parallelizes only the independent images inside that one batch.
_RequestT = TypeVar("_RequestT")
_ResultT = TypeVar("_ResultT")

# Each of four DDP ranks receives four of the allocation's 16 CPU cores.
LIVE_IMAGE_PREPROCESS_WORKERS: int = 4
# Host prefetch remains bounded to exactly one complete batch per rank.
INPUT_PREFETCH_DEPTH: int = 1
# Supervisors use these exact prefixes to classify an asymmetric rank-local
# failure even if peers remain blocked in DDP collectives until timeout.
PRODUCTION_CERTIFICATION_CUDA_OOM_MARKER: str = (
    "M41_PRODUCTION_DDP_CERTIFICATION_CUDA_OOM"
)
PRODUCTION_CERTIFICATION_NON_OOM_MARKER: str = (
    "M41_PRODUCTION_DDP_CERTIFICATION_NON_OOM_FAILURE"
)

# Fixed validation budgets are encoded as integer percentages in Parquet and
# reporting keys, avoiding float-string instability in durable/W&B histories.
VALIDATION_KEEP_PERCENTAGES: tuple[int, ...] = (10, 20, 25, 50)
# Contributor slices intentionally overlap at COCO+LVIS provenance.
_CONTRIBUTOR_PROVENANCE: Mapping[str, tuple[str, ...]] = {
    "coco": ("COCO-only", "COCO+LVIS"),
    "lvis": ("LVIS-only", "COCO+LVIS"),
}
# Batched FP32 tensor sums and Arrow FP64 row means can differ slightly.
_VALIDATION_LOSS_REL_TOLERANCE: float = 1e-5
_VALIDATION_LOSS_ABS_TOLERANCE: float = 1e-7
# Raw cached/live logit differences retain the original one-percent envelope
# as diagnostics; they are not the pass criterion after a trained head.
DEFAULT_TRANSITION_EQUIVALENCE_ATOL: float = 0.01
TRANSITION_EQUIVALENCE_RTOL: float = 0.01
# A singleton H200 replay measured a 0.013671875 absolute NaFlex Stage-2 tail
# across 103,768 logits. Retain that route-specific envelope so the diagnostic
# remains comparable with the pilot evidence.
NAFLEX_STAGE2_TRANSITION_EQUIVALENCE_ATOL: float = 0.02
# BF16's unit roundoff is roughly 0.4%; a 1% vector-relative-L2 bound permits
# ordinary accumulated replay noise while rejecting materially different
# encoder representations. The cosine bound independently catches direction
# changes even when a vector's scale changes little.
TRANSITION_FEATURE_RELATIVE_L2_LIMIT: float = 0.01
TRANSITION_FEATURE_MIN_COSINE: float = 0.9999
# The promoted model's aggregate validation loss is the behavior-level
# invariant.  Per-logit allclose remains diagnostic because a trained head can
# legitimately amplify tiny BF16 encoder replay differences.
TRANSITION_LOSS_ATOL: float = 1e-4
TRANSITION_LOSS_RTOL: float = 5e-3
ValidationMetricValue = int | float | None
OptimizerWindowCallback: TypeAlias = Callable[[int, PartialEpochMetrics], None]


@dataclass(frozen=True, slots=True)
class PrefetchedItem(Generic[_RequestT, _ResultT]):
    """One ordered background-build result and its host-side timings.

    Attributes:
        request (_RequestT): Input request associated with the result.
        value (_ResultT): Materialized host object.
        raw_build_seconds (float): Time spent inside the worker builder.
        exposed_wait_seconds (float): Time the consumer blocked awaiting it.
    """

    request: _RequestT
    value: _ResultT
    raw_build_seconds: float
    exposed_wait_seconds: float


class OneBatchPrefetcher(Generic[_RequestT, _ResultT]):
    """Overlap exactly one ordered host build with accelerator execution.

    The executor has one worker and at most one submitted future. Fetching a
    completed item immediately submits its successor, so that successor can
    build while the caller consumes the current batch. Exceptions raised by
    the worker are re-raised by :meth:`__next__` on the training thread.

    Attributes:
        raw_build_seconds (float): Sum of completed worker build durations.
        exposed_wait_seconds (float): Sum of consumer waits for completed work.
    """

    def __init__(
        self,
        requests: Iterable[_RequestT],
        builder: Callable[[_RequestT], _ResultT],
    ) -> None:
        """Retain a lazy request stream without starting background work.

        Args:
            requests (Iterable[_RequestT]): Deterministically ordered requests.
            builder (Callable[[_RequestT], _ResultT]): Host-only batch builder.
        """
        self._requests: Iterator[_RequestT] = iter(requests)
        self._builder: Callable[[_RequestT], _ResultT] = builder
        self._executor: ThreadPoolExecutor | None = None
        self._future: Future[tuple[_RequestT, _ResultT, float]] | None = None
        self._entered: bool = False
        self._closed: bool = False
        self.raw_build_seconds: float = 0.0
        self.exposed_wait_seconds: float = 0.0

    def _build_timed(self, request: _RequestT) -> tuple[_RequestT, _ResultT, float]:
        """Build one request and retain its complete worker wall time.

        Args:
            request (_RequestT): Request to materialize.

        Returns:
            tuple[_RequestT, _ResultT, float]: Request, result, and seconds.
        """
        started: float = time.perf_counter()
        value: _ResultT = self._builder(request)
        return request, value, time.perf_counter() - started

    def _submit_next(self) -> None:
        """Submit at most one successor from the lazy request stream.

        Returns:
            None.
        """
        if self._executor is None or self._future is not None:
            return
        try:
            request: _RequestT = next(self._requests)
        except StopIteration:
            return
        self._future = self._executor.submit(self._build_timed, request)

    def __enter__(self) -> OneBatchPrefetcher[_RequestT, _ResultT]:
        """Start the single worker and submit the first host batch.

        Returns:
            OneBatchPrefetcher[_RequestT, _ResultT]: Entered iterator.

        Raises:
            RuntimeError: The prefetcher has already been entered or closed.
        """
        if self._entered or self._closed:
            raise RuntimeError("one-batch prefetcher cannot be reused")
        self._entered = True
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="m41-host-batch",
        )
        self._submit_next()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Cancel unconsumed work and join the worker on every exit path.

        Args:
            exception_type (type[BaseException] | None): Active exception type.
            exception (BaseException | None): Active exception instance.
            traceback (TracebackType | None): Active traceback.

        Returns:
            None.
        """
        del exception_type, exception, traceback
        self.close()

    def __iter__(self) -> OneBatchPrefetcher[_RequestT, _ResultT]:
        """Return this ordered iterator.

        Returns:
            OneBatchPrefetcher[_RequestT, _ResultT]: This iterator.
        """
        return self

    def __next__(self) -> PrefetchedItem[_RequestT, _ResultT]:
        """Wait for the current result, then launch exactly one successor.

        Returns:
            PrefetchedItem[_RequestT, _ResultT]: Next ordered host result.

        Raises:
            RuntimeError: Iteration starts outside the context manager.
            StopIteration: The request stream is exhausted.
            BaseException: The worker builder failed.
        """
        if not self._entered:
            raise RuntimeError("enter one-batch prefetcher before iteration")
        future: Future[tuple[_RequestT, _ResultT, float]] | None = self._future
        if future is None:
            raise StopIteration
        wait_started: float = time.perf_counter()
        try:
            request, value, raw_seconds = future.result()
        except BaseException:
            self._future = None
            self.close()
            raise
        exposed_seconds: float = time.perf_counter() - wait_started
        self._future = None
        self.raw_build_seconds += raw_seconds
        self.exposed_wait_seconds += exposed_seconds
        self._submit_next()
        return PrefetchedItem(
            request=request,
            value=value,
            raw_build_seconds=raw_seconds,
            exposed_wait_seconds=exposed_seconds,
        )

    def close(self) -> None:
        """Cancel a pending successor and synchronously release the worker.

        Returns:
            None.
        """
        if self._closed:
            return
        self._closed = True
        future: Future[tuple[_RequestT, _ResultT, float]] | None = self._future
        if future is not None:
            future.cancel()
        executor: ThreadPoolExecutor | None = self._executor
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        self._future = None
        self._executor = None


@dataclass(frozen=True, slots=True)
class DistributedContext:
    """Resolved torchrun topology.

    Attributes:
        rank (int): Global process rank.
        local_rank (int): Node-local CUDA device index.
        world_size (int): Total DDP processes.
        device (torch.device): Rank device.
        distributed (bool): Whether a process group is active.
    """

    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    distributed: bool

    @property
    def is_main(self) -> bool:
        """Return whether this rank owns run-level artifacts.

        Returns:
            bool: True for rank zero.
        """
        return self.rank == 0


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """One complete distributed validation outcome.

    Attributes:
        loss (float): Global sample-mean weighted BCE.
        sample_count (int): Exactly-once validation rows.
        macro_ap (float | None): Mean defined per-sample AP.
        macro_ap_denominator (int): Samples containing at least one positive.
        all_negative_count (int): AP-undefined all-negative samples.
        all_positive_count (int): All-positive samples tracked separately.
        records_path (Path | None): Rank-zero consolidated Parquet artifact.
        logging_metrics (Mapping[str, ValidationMetricValue]): Complete flat,
            W&B-safe diagnostic mapping derived from the validation records.
    """

    loss: float
    sample_count: int
    macro_ap: float | None
    macro_ap_denominator: int
    all_negative_count: int
    all_positive_count: int
    records_path: Path | None
    logging_metrics: Mapping[str, ValidationMetricValue]


@dataclass(frozen=True, slots=True)
class EpochResult:
    """Training diagnostics from one complete logical epoch.

    Attributes:
        loss (float): Global sample-mean training loss.
        samples (int): Effective emitted views consumed exactly once.
        updates (int): Optimizer updates.
        input_build_fraction (float): All-rank raw host-batch build time divided
            by all-rank wall time.
        input_wait_fraction (float): All-rank exposed input wait divided by
            all-rank post-prefill wall time.
        input_cold_start_wait_fraction (float): First-batch exposed wait divided
            by complete all-rank epoch wall time.
        input_timing_seconds (float): Summed all-rank post-prefill wall seconds,
            used to aggregate input-wait ratios exactly across epochs.
        input_prefetch_depth (int): Complete batches resident ahead per rank.
        live_image_workers (int): Maximum concurrent image preparations per
            rank, or zero for the fully cached Stage 1 path.
        maximum_gradient_norm (float): Largest finite pre-clipping gradient
            norm observed on any rank.
        seconds (float): Slowest-rank wall-clock epoch duration.
    """

    loss: float
    samples: int
    updates: int
    input_build_fraction: float
    input_wait_fraction: float
    input_cold_start_wait_fraction: float
    input_timing_seconds: float
    input_prefetch_depth: int
    live_image_workers: int
    maximum_gradient_norm: float
    seconds: float


@dataclass(frozen=True, slots=True)
class InputPipelinePilotResult:
    """Aggregated four-rank input-pipeline pilot result.

    Attributes:
        warmup_steps (int): Unmeasured physical batches per rank.
        measured_steps (int): Timed physical batches per rank.
        wait_fraction_limit (float): Maximum allowed exposed-wait fraction.
        rank_raw_build_fractions (tuple[float, ...]): Raw host-build fraction
            for each rank.
        rank_exposed_wait_fractions (tuple[float, ...]): Exposed consumer-wait
            fraction for each rank.
        rank_wall_seconds (tuple[float, ...]): Complete measured wall duration
            for each rank.
        mean_raw_build_fraction (float): Mean rank raw-build fraction.
        max_raw_build_fraction (float): Worst rank raw-build fraction.
        mean_exposed_wait_fraction (float): Mean rank exposed-wait fraction.
        max_exposed_wait_fraction (float): Worst rank exposed-wait fraction.
        mean_seconds_per_step (float): Mean rank wall time per measured step.
        max_seconds_per_step (float): Slowest rank wall time per measured step.
        passed (bool): Whether mean rank exposed wait is at or below the limit.
    """

    warmup_steps: int
    measured_steps: int
    wait_fraction_limit: float
    rank_raw_build_fractions: tuple[float, ...]
    rank_exposed_wait_fractions: tuple[float, ...]
    rank_wall_seconds: tuple[float, ...]
    mean_raw_build_fraction: float
    max_raw_build_fraction: float
    mean_exposed_wait_fraction: float
    max_exposed_wait_fraction: float
    mean_seconds_per_step: float
    max_seconds_per_step: float
    passed: bool


@dataclass(frozen=True, slots=True)
class OpeningInputWaitResult:
    """Bounded steady-state input timing from the current allocation only.

    Attributes:
        measured_physical_batches (int): Post-cold-start physical batches.
        input_build_seconds (float): Raw worker build time for measured batches.
        input_wait_seconds (float): Consumer wait exposed by measured batches.
        wall_seconds (float): Wall time spanning only measured batches.
        input_wait_fraction (float): Exposed wait divided by measured wall time.
    """

    measured_physical_batches: int
    input_build_seconds: float
    input_wait_seconds: float
    wall_seconds: float
    input_wait_fraction: float

    def __post_init__(self) -> None:
        """Reject invalid bounded timing measurements.

        Returns:
            None.

        Raises:
            ValueError: Counts, durations, or the derived fraction are invalid.
        """
        if (
            isinstance(self.measured_physical_batches, bool)
            or not isinstance(self.measured_physical_batches, int)
            or self.measured_physical_batches <= 0
        ):
            raise ValueError("opening measurement batch count must be positive")
        values: tuple[float, ...] = (
            self.input_build_seconds,
            self.input_wait_seconds,
            self.wall_seconds,
            self.input_wait_fraction,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("opening measurement timings must be finite/non-negative")
        if self.wall_seconds <= 0.0:
            raise ValueError("opening measurement wall time must be positive")
        expected_fraction: float = self.input_wait_seconds / self.wall_seconds
        if not math.isclose(
            self.input_wait_fraction,
            expected_fraction,
            rel_tol=1e-12,
            abs_tol=0.0,
        ):
            raise ValueError("opening input-wait fraction disagrees with raw timings")


# Callback invoked synchronously by every rank after the bounded measurement.
OpeningInputWaitCallback: TypeAlias = Callable[[OpeningInputWaitResult], None]


@dataclass(frozen=True, slots=True)
class MaxShapeObservation:
    """One four-rank Stage-3 microbatch-one feasibility attempt.

    Attributes:
        patch_cap (int): Approved candidate cap represented by this attempt.
        representative_patch_count (int): Largest actual eligible sample size.
        passed (bool): Whether all ranks completed and retained 20% HBM margin.
        peak_reserved_bytes (int | None): Maximum peak reserved HBM across ranks.
        device_capacity_bytes (int | None): Minimum total HBM across ranks.
        detail (str): Stable success or expected memory-failure classification.
    """

    patch_cap: int
    representative_patch_count: int
    passed: bool
    peak_reserved_bytes: int | None
    device_capacity_bytes: int | None
    detail: str


@dataclass(frozen=True, slots=True)
class MaxShapeFeasibilityResult:
    """Early exact-corpus-cap NaFlex full-model feasibility result.

    Attributes:
        requested_patch_cap (int): Requested production cap.
        selected_patch_cap (int | None): Published cap when it passes, else none.
        observations (tuple[MaxShapeObservation, ...]): Single exact-cap attempt.
    """

    requested_patch_cap: int
    selected_patch_cap: int | None
    observations: tuple[MaxShapeObservation, ...]

    @property
    def passed_requested_cap(self) -> bool:
        """Return whether the exact requested cap passed.

        Returns:
            bool: True only when no lower-cap regeneration is needed.
        """
        return self.selected_patch_cap == self.requested_patch_cap


@dataclass(frozen=True, slots=True)
class CertificationRepresentative:
    """One real sample selected as the worst observed joint input shape.

    Attributes:
        index (int): Dataset row index.
        base_example_id (str): Prompt identity used to deduplicate route views.
        patch_count (int): Actual valid vision-patch count.
        text_valid_length (int): Actual valid cached or freshly tokenized tokens.
    """

    index: int
    base_example_id: str
    patch_count: int
    text_valid_length: int

    def __post_init__(self) -> None:
        """Reject an invalid or incomplete representative.

        Raises:
            ValueError: An index/count is invalid or the base ID is empty.
        """
        integer_values: tuple[int, ...] = (
            self.index,
            self.patch_count,
            self.text_valid_length,
        )
        if (
            any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in integer_values
            )
            or self.patch_count == 0
            or self.text_valid_length == 0
            or not self.base_example_id
        ):
            raise ValueError("invalid certification representative")

    def payload(self) -> dict[str, object]:
        """Return a broadcast/artifact-safe representation.

        Returns:
            dict[str, object]: Exact representative identity and dimensions.
        """
        return asdict(self)

    @classmethod
    def from_payload(cls, raw: object) -> CertificationRepresentative:
        """Parse a strict broadcast/artifact representation.

        Args:
            raw (object): Candidate serialized mapping.

        Returns:
            CertificationRepresentative: Validated representative.

        Raises:
            ValueError: Fields are missing, extra, or have invalid types.
        """
        if not isinstance(raw, dict) or set(raw) != {
            "index",
            "base_example_id",
            "patch_count",
            "text_valid_length",
        }:
            raise ValueError("invalid certification representative payload")
        index: object = raw["index"]
        patch_count: object = raw["patch_count"]
        text_valid_length: object = raw["text_valid_length"]
        base_example_id: object = raw["base_example_id"]
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or isinstance(patch_count, bool)
            or not isinstance(patch_count, int)
            or isinstance(text_valid_length, bool)
            or not isinstance(text_valid_length, int)
            or not isinstance(base_example_id, str)
        ):
            raise ValueError("invalid certification representative payload")
        return cls(index, base_example_id, patch_count, text_valid_length)


@dataclass(frozen=True, slots=True)
class _TrainingBatchRequest:
    """One flattened deterministic physical batch within an update window.

    Attributes:
        update_index (int): Zero-based optimizer update.
        chunk_index (int): Zero-based accumulation chunk.
        chunk_count (int): Equal DDP chunk count for this update.
        global_real_count (int): Real samples in the global update window.
        execution_indices (tuple[int, ...]): Real indices or one zero-loss pad.
        real_indices (tuple[int, ...]): Rank-owned real sample indices.
    """

    update_index: int
    chunk_index: int
    chunk_count: int
    global_real_count: int
    execution_indices: tuple[int, ...]
    real_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _RankBatchChunk:
    """One bucket-homogeneous rank-local physical batch.

    Attributes:
        real_indices (tuple[int, ...]): Rank-owned real sample indices.
        execution_padding_index (int): Same-bucket sample used with zero loss
            when this rank owns no real sample in the segment.
    """

    real_indices: tuple[int, ...]
    execution_padding_index: int


@dataclass(frozen=True, slots=True)
class EquivalenceResult:
    """All-validation cached/live encoder and behavior diagnostics.

    Attributes:
        stage (int): Candidate stage whose newly live tower was checked.
        boundary_kind (str): Newly live encoder output being authenticated.
        unique_records (int): Unique cache records replayed exactly once.
        fidelity_batch_size (int): Cache-production batch size replayed.
        valid_feature_vectors (int): Real encoder token vectors compared.
        failed_feature_vectors (int): Vectors whose RMS error exceeds the
            declared feature envelope.
        max_feature_absolute_error (float): Largest scalar feature difference.
        max_feature_relative_rmse (float): Largest vector RMSE divided by the
            reference vector RMS, retained as a diagnostic.
        min_feature_cosine_similarity (float): Smallest live/cache vector
            cosine similarity.
        valid_logits (int): Number of real patch logits compared globally.
        failed_logits (int): Diagnostic raw-logit allclose failures.
        max_absolute_error (float): Largest raw-logit absolute difference.
        max_relative_error (float): Largest raw-logit relative difference.
        reference_validation_loss (float): Cached-path weighted BCE.
        candidate_validation_loss (float): Live-path weighted BCE.
        validation_loss_absolute_error (float): Absolute loss difference.
        validation_samples (int): Samples contributing to both loss means.
        atol (float): Raw-logit diagnostic absolute tolerance.
        rtol (float): Raw-logit diagnostic relative tolerance.
        loss_atol (float): Fixed aggregate-loss absolute tolerance.
        loss_rtol (float): Fixed aggregate-loss relative tolerance.
        feature_relative_l2_limit (float): Maximum vector relative-L2 error.
        feature_min_cosine (float): Minimum vector cosine similarity.
        execution_mode (str): Batch-shape policy used by the comparison.
    """

    stage: int
    boundary_kind: str
    unique_records: int
    fidelity_batch_size: int
    valid_feature_vectors: int
    failed_feature_vectors: int
    max_feature_absolute_error: float
    max_feature_relative_rmse: float
    min_feature_cosine_similarity: float
    valid_logits: int
    failed_logits: int
    max_absolute_error: float
    max_relative_error: float
    reference_validation_loss: float
    candidate_validation_loss: float
    validation_loss_absolute_error: float
    validation_samples: int
    atol: float
    rtol: float
    loss_atol: float
    loss_rtol: float
    feature_relative_l2_limit: float
    feature_min_cosine: float
    execution_mode: str

    @property
    def passed(self) -> bool:
        """Return whether encoder fidelity and aggregate behavior both pass.

        Returns:
            bool: True when every feature vector passes and loss is stable.
        """
        loss_tolerance: float = max(
            self.loss_atol,
            self.loss_rtol * abs(self.reference_validation_loss),
        )
        return (
            self.valid_feature_vectors > 0
            and self.failed_feature_vectors == 0
            and self.min_feature_cosine_similarity >= self.feature_min_cosine
            and self.max_feature_relative_rmse <= self.feature_relative_l2_limit
            and self.valid_logits > 0
            and self.validation_samples > 0
            and math.isfinite(self.reference_validation_loss)
            and math.isfinite(self.candidate_validation_loss)
            and self.validation_loss_absolute_error <= loss_tolerance
        )


@dataclass(frozen=True, slots=True)
class TransitionFidelityResult:
    """Bounded bit-exact check of one newly live encoder boundary.

    Attributes:
        stage (int): Candidate stage whose encoder became live.
        boundary_kind (str): ``vision_features`` or ``text_features``.
        requested_unique_records (int): Maximum requested unique cache keys.
        total_unique_records (int): Complete unique-key population.
        selected_unique_records (int): Keys checked by this gate.
        fidelity_batch_size (int): Cache-producer batch size replayed.
        sampling_digest (str): Digest of selected keys and producer batches.
        valid_feature_vectors (int): Real token vectors compared.
        mismatched_feature_vectors (int): Non-finite or non-identical vectors.
        max_feature_absolute_error (float): Largest scalar absolute difference.
        execution_mode (str): Stable description of the comparison path.
    """

    stage: int
    boundary_kind: str
    requested_unique_records: int
    total_unique_records: int
    selected_unique_records: int
    fidelity_batch_size: int
    sampling_digest: str
    valid_feature_vectors: int
    mismatched_feature_vectors: int
    max_feature_absolute_error: float
    execution_mode: str

    @property
    def passed(self) -> bool:
        """Return whether every sampled BF16 encoder vector is bit-identical.

        Returns:
            bool: True only for a nonempty, exact, finite comparison.
        """
        return (
            self.selected_unique_records > 0
            and self.valid_feature_vectors > 0
            and self.mismatched_feature_vectors == 0
            and self.max_feature_absolute_error == 0.0
        )


def transition_equivalence_tolerances(
    stage: Stage,
    route: BackboneRoute,
) -> tuple[float, float]:
    """Return the fixed cached/live raw-logit diagnostic envelope.

    NaFlex Stage 2 compares a freshly executed BF16 vision tower against BF16
    features serialized by an earlier H200 process. The NaFlex boundary keeps
    the slightly wider absolute allowance measured during pilot replay. These
    tolerances now characterize downstream raw-logit drift; pass/fail uses
    direct feature-vector fidelity and aggregate validation-loss continuity.

    Args:
        stage (Stage): Candidate training stage.
        route (BackboneRoute): Vision input contract.

    Returns:
        tuple[float, float]: Absolute and relative tolerances.
    """
    absolute: float = DEFAULT_TRANSITION_EQUIVALENCE_ATOL
    if stage is Stage.VISION_HEAD and route.uses_native_naflex_buckets:
        absolute = NAFLEX_STAGE2_TRANSITION_EQUIVALENCE_ATOL
    return absolute, TRANSITION_EQUIVALENCE_RTOL


def initialize_distributed() -> DistributedContext:
    """Initialize the torchrun process group and bind the local CUDA device.

    Returns:
        DistributedContext: Resolved rank/device topology.

    Raises:
        RuntimeError: Four GPUs are not present in production torchrun mode.
    """
    rank: int = int(os.environ.get("RANK", "0"))
    local_rank: int = int(os.environ.get("LOCAL_RANK", "0"))
    world_size: int = int(os.environ.get("WORLD_SIZE", "1"))
    distributed: bool = world_size > 1
    if distributed and world_size != 4:
        raise RuntimeError(
            f"M4.1 production training requires exactly four ranks; got {world_size}"
        )
    if distributed and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device: torch.device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    return DistributedContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        distributed=distributed,
    )


def synchronize_distributed(context: DistributedContext) -> None:
    """Synchronize ranks at an explicit successful-completion boundary.

    Args:
        context (DistributedContext): Current topology.

    Returns:
        None.
    """
    if context.distributed and dist.is_initialized():
        dist.barrier()


def finalize_distributed(context: DistributedContext) -> None:
    """Close an active process group without an implicit collective.

    This function is safe to call from ``finally`` after a rank-local
    exception.  A barrier here could deadlock because peer ranks may be in a
    different collective or may already have exited; successful paths call
    :func:`synchronize_distributed` explicitly instead.

    Args:
        context (DistributedContext): Current topology.

    Returns:
        None.
    """
    if context.distributed and dist.is_initialized():
        dist.destroy_process_group()


def seed_process(seed: int, rank: int, device: torch.device) -> None:
    """Seed CPU and only the calling rank's local device RNG streams.

    Args:
        seed (int): Paired experiment seed.
        rank (int): Global rank.
        device (torch.device): Rank-local CPU or CUDA device.

    Returns:
        None.

    Raises:
        RuntimeError: A requested CUDA device is unavailable or not current.
        ValueError: The device type is unsupported.
    """
    derived: int = seed + 10_003 * rank
    random.seed(derived)
    np.random.seed(derived % (2**32))
    # ``torch.manual_seed`` delegates to ``cuda.manual_seed_all``.  Seed the CPU
    # generator directly so this rank never initializes foreign CUDA contexts.
    torch.default_generator.manual_seed(derived)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("cannot seed a CUDA RNG stream when CUDA is unavailable")
        device_index: int | None = device.index
        if device_index is None or torch.cuda.current_device() != device_index:
            raise RuntimeError("rank-local CUDA device must be current before seeding")
        torch.cuda.manual_seed(derived)
    elif device.type != "cpu":
        raise ValueError(f"unsupported RNG device type: {device.type}")


class BatchFactory:
    """Construct stage-specific live/cached model batches.

    Attributes:
        stage (Stage): Active composition.
        route (BackboneRoute): Vision input contract.
        corpus (CorpusManifest): Verified manifest and source-root mapping.
        tokenizer (object | None): Required only by Stage 3.
        vision_cache (FeatureCacheReader | None): Required only by Stage 1.
        text_cache (FeatureCacheReader | None): Required by Stages 1 and 2;
            optional Stage-3 length index for certification selection.
    """

    def __init__(
        self,
        *,
        stage: Stage,
        route: BackboneRoute,
        corpus: CorpusManifest,
        tokenizer: object | None,
        vision_cache: FeatureCacheReader | None,
        text_cache: FeatureCacheReader | None,
    ) -> None:
        """Validate and retain stage input providers.

        Args:
            stage (Stage): Active training stage.
            route (BackboneRoute): Patch32 or NaFlex.
            corpus (CorpusManifest): Verified manifest and source-root mapping.
            tokenizer (object | None): Matched tokenizer for Stage 3.
            vision_cache (FeatureCacheReader | None): Stage-1 vision cache.
            text_cache (FeatureCacheReader | None): Stage-1/2 text cache, or an
                optional authenticated Stage-3 length index used only during
                certification selection.

        Raises:
            ValueError: Required providers are absent or unnecessary providers
                make the composition ambiguous.
        """
        if stage is Stage.HEAD and (vision_cache is None or text_cache is None):
            raise ValueError("Stage 1 requires vision and text caches")
        if stage is Stage.VISION_HEAD and text_cache is None:
            raise ValueError("Stage 2 requires a text cache")
        if stage is Stage.FULL and tokenizer is None:
            raise ValueError("Stage 3 requires a tokenizer")
        self.stage: Stage = stage
        self.route: BackboneRoute = route
        self.corpus: CorpusManifest = corpus
        self.tokenizer: object | None = tokenizer
        self.vision_cache: FeatureCacheReader | None = vision_cache
        self.text_cache: FeatureCacheReader | None = text_cache

    def _prepare_live_image(self, sample: RouteSample) -> torch.Tensor:
        """Reconstruct and normalize one image without touching feature caches.

        Args:
            sample (RouteSample): Route view to materialize.

        Returns:
            torch.Tensor: Normalized CHW image tensor.
        """
        image: torch.Tensor = prepare_vision_image(sample, self.corpus, self.route)
        return image

    def text_valid_length(self, sample: RouteSample) -> int:
        """Return the exact valid-token count used by this stage.

        An available authenticated text-cache index is preferred at every
        stage and avoids both shard reads and repeated tokenization. Otherwise,
        full training applies the exact production tokenizer and chunker,
        including one EOS token per 63-token chunk.

        Args:
            sample (RouteSample): Candidate real training row.

        Returns:
            int: Number of true entries in the resulting text attention mask.

        Raises:
            RuntimeError: The stage's required text provider disappeared.
        """
        if self.text_cache is not None:
            return self.text_cache.valid_length(sample.base_example_id)
        if self.stage in {Stage.HEAD, Stage.VISION_HEAD}:
            raise RuntimeError("cached-text provider disappeared")
        if self.tokenizer is None:
            raise RuntimeError("Stage-3 tokenizer disappeared")
        _input_ids: torch.Tensor
        attention_mask: torch.Tensor
        _input_ids, attention_mask = tokenize_prompt(
            self.tokenizer,
            sample.prompt_text,
        )
        return int(attention_mask.sum().item())

    def _prepare_live_images(
        self,
        samples: Sequence[RouteSample],
    ) -> list[torch.Tensor]:
        """Prepare one batch's images concurrently while preserving row order.

        The outer prefetcher still owns exactly one batch. Parallelism is
        intentionally confined to independent image decode/resize operations,
        so feature-cache reads and tokenization remain serial and only one
        completed batch can be resident ahead of accelerator execution.

        Args:
            samples (Sequence[RouteSample]): Non-empty ordered route records.

        Returns:
            list[torch.Tensor]: Normalized CHW tensors in input order.
        """
        if len(samples) == 1:
            return [self._prepare_live_image(samples[0])]
        worker_count: int = min(LIVE_IMAGE_PREPROCESS_WORKERS, len(samples))
        with ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="m41-live-image",
        ) as executor:
            images: list[torch.Tensor] = list(
                executor.map(self._prepare_live_image, samples)
            )
        return images

    def build(self, samples: Sequence[RouteSample]) -> CollatedBatch:
        """Materialize one physical microbatch.

        Args:
            samples (Sequence[RouteSample]): Non-empty route records.

        Returns:
            CollatedBatch: Inputs, cached features, labels, and metadata.

        Raises:
            ValueError: Samples are empty.
            RuntimeError: A required provider is unexpectedly absent.
        """
        if not samples:
            raise ValueError("cannot build an empty physical microbatch")
        labels, patch_mask = collate_labels(samples)
        vision_inputs = None
        vision_features = None
        input_ids = None
        text_attention_mask = None
        text_features = None
        if self.stage is Stage.HEAD:
            if self.vision_cache is None:
                raise RuntimeError("Stage-1 vision cache disappeared")
            vision_features = collate_cached_vision(samples, self.vision_cache)
        else:
            images: list[torch.Tensor] = self._prepare_live_images(samples)
            vision_inputs = collate_vision(images, self.route, samples)
        if self.stage in {Stage.HEAD, Stage.VISION_HEAD}:
            if self.text_cache is None:
                raise RuntimeError("cached-text provider disappeared")
            text_features = collate_cached_text(samples, self.text_cache)
        else:
            if self.tokenizer is None:
                raise RuntimeError("Stage-3 tokenizer disappeared")
            tokenized: list[tuple[torch.Tensor, torch.Tensor]] = [
                tokenize_prompt(self.tokenizer, sample.prompt_text)
                for sample in samples
            ]
            input_ids, text_attention_mask = collate_tokenized(tokenized)
        return CollatedBatch(
            samples=tuple(samples),
            vision_inputs=vision_inputs,
            input_ids=input_ids,
            text_attention_mask=text_attention_mask,
            vision_features=vision_features,
            text_features=text_features,
            labels=labels,
            patch_attention_mask=patch_mask,
        )


def _move_batch(batch: CollatedBatch, device: torch.device) -> CollatedBatch:
    """Move all tensor-bearing immutable containers onto one rank device.

    Args:
        batch (CollatedBatch): Host batch.
        device (torch.device): Rank device.

    Returns:
        CollatedBatch: Device-resident equivalent.
    """
    vision_inputs = batch.vision_inputs
    if isinstance(vision_inputs, Patch32VisionInputs):
        patch_geometry: GlobalTileGeometry | None = vision_inputs.global_tile_geometry
        moved_patch_geometry: GlobalTileGeometry | None = (
            GlobalTileGeometry(
                tile_grid_shapes=patch_geometry.tile_grid_shapes.to(device),
                tile_indices=patch_geometry.tile_indices.to(device),
            )
            if patch_geometry is not None
            else None
        )
        vision_inputs = Patch32VisionInputs(
            vision_inputs.pixel_values.to(device),
            global_tile_geometry=moved_patch_geometry,
        )
    elif isinstance(vision_inputs, NaFlexVisionInputs):
        naflex_geometry: GlobalTileGeometry | None = vision_inputs.global_tile_geometry
        moved_naflex_geometry: GlobalTileGeometry | None = (
            GlobalTileGeometry(
                tile_grid_shapes=naflex_geometry.tile_grid_shapes.to(device),
                tile_indices=naflex_geometry.tile_indices.to(device),
            )
            if naflex_geometry is not None
            else None
        )
        vision_inputs = NaFlexVisionInputs(
            vision_inputs.pixel_values.to(device),
            vision_inputs.pixel_attention_mask.to(device),
            vision_inputs.spatial_shapes.to(device),
            global_tile_geometry=moved_naflex_geometry,
        )
    vision_features = batch.vision_features
    if vision_features is not None:
        vision_features = VisionFeatures(
            hidden=vision_features.hidden.to(device),
            attention_mask=vision_features.attention_mask.to(device),
            spatial_shapes=vision_features.spatial_shapes.to(device),
        )
    text_features = batch.text_features
    if text_features is not None:
        text_features = TextFeatures(
            hidden=text_features.hidden.to(device),
            attention_mask=text_features.attention_mask.to(device),
        )
    return CollatedBatch(
        samples=batch.samples,
        vision_inputs=vision_inputs,
        input_ids=batch.input_ids.to(device) if batch.input_ids is not None else None,
        text_attention_mask=(
            batch.text_attention_mask.to(device)
            if batch.text_attention_mask is not None
            else None
        ),
        vision_features=vision_features,
        text_features=text_features,
        labels=batch.labels.to(device),
        patch_attention_mask=batch.patch_attention_mask.to(device),
    )


def _forward_stage(
    module: nn.Module, stage: Stage, batch: CollatedBatch
) -> torch.Tensor:
    """Call one explicit composition with only its declared inputs.

    Args:
        module (nn.Module): Stage composition, optionally DDP-wrapped.
        stage (Stage): Active stage.
        batch (CollatedBatch): Device batch.

    Returns:
        torch.Tensor: Raw patch logits.

    Raises:
        RuntimeError: A required batch field is absent.
    """
    if stage is Stage.HEAD:
        if batch.vision_features is None or batch.text_features is None:
            raise RuntimeError("Stage 1 batch lacks cached encoder features")
        return cast(torch.Tensor, module(batch.vision_features, batch.text_features))
    if stage is Stage.VISION_HEAD:
        if batch.vision_inputs is None or batch.text_features is None:
            raise RuntimeError("Stage 2 batch lacks live vision/cached text")
        return cast(torch.Tensor, module(batch.vision_inputs, batch.text_features))
    if (
        batch.vision_inputs is None
        or batch.input_ids is None
        or batch.text_attention_mask is None
    ):
        raise RuntimeError("Stage 3 batch lacks live vision/text inputs")
    return cast(
        torch.Tensor,
        module(batch.vision_inputs, batch.input_ids, batch.text_attention_mask),
    )


def effective_patch_counts(dataset: ArrowRouteDataset) -> Sequence[int]:
    """Return cached patch counts in logical repeated-sample index order.

    Args:
        dataset (ArrowRouteDataset): Route dataset.

    Returns:
        Sequence[int]: Immutable positive count per effective sample.
    """
    return dataset.patch_counts


def _atomic_write_parquet(path: Path, table: pa.Table) -> None:
    """Publish one Zstd Parquet table atomically.

    Args:
        path (Path): Destination.
        table (pa.Table): Typed records.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, temporary, compression="zstd")
    os.replace(temporary, path)


def _metric_record(
    sample: RouteSample,
    metrics: SampleMetrics,
    loss: float,
) -> dict[str, object]:
    """Flatten one validation result for Parquet and qualitative selection.

    Args:
        sample (RouteSample): Stable metadata.
        metrics (SampleMetrics): Mask-aware diagnostics.
        loss (float): Per-sample weighted BCE.

    Returns:
        dict[str, object]: Typed record with fixed budget columns.
    """
    record: dict[str, object] = {
        "sample_id": sample.sample_id,
        "vision_view_id": sample.vision_view_id,
        "base_example_id": sample.base_example_id,
        "physical_id": sample.physical_id,
        "prompt_text": sample.prompt_text,
        "source_aggregate": sample.source_aggregate,
        "provenance_stratum": sample.provenance_stratum,
        "view_kind": sample.view_kind,
        "resolution_bucket": sample.resolution_bucket,
        "loss": loss,
        "average_precision": metrics.average_precision,
        "positive_count": metrics.positive_count,
        "negative_count": metrics.negative_count,
        "mean_probability": metrics.mean_probability,
    }
    for budget in metrics.budgets:
        suffix: str = f"{int(round(100 * budget.requested_ratio)):02d}"
        record[f"precision_at_{suffix}"] = budget.precision
        record[f"positive_recall_at_{suffix}"] = budget.positive_recall
        record[f"realized_keep_at_{suffix}"] = budget.realized_ratio
    return record


def _wandb_key_slug(value: str) -> str:
    """Normalize a controlled M4.0 category into one stable metric-key token.

    Args:
        value (str): Source, view, or resolution category.

    Returns:
        str: Lowercase token containing only letters, digits, and underscores.

    Raises:
        ValueError: The value contains no alphanumeric characters.
    """
    slug: str = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    if not slug:
        raise ValueError(f"validation category has no W&B-safe token: {value!r}")
    return slug


def _mean_validation_column(
    table: pa.Table,
    column_name: str,
    *,
    require_complete: bool,
) -> tuple[float | None, int]:
    """Return one macro mean and its explicit non-null denominator.

    Args:
        table (pa.Table): One validation slice.
        column_name (str): Numeric per-sample column to aggregate.
        require_complete (bool): Whether every sample must define the metric.

    Returns:
        tuple[float | None, int]: Mean (or ``None``) and defined-row count.

    Raises:
        ValueError: A required value is null or a defined value is non-finite.
    """
    column: pa.ChunkedArray = table.column(column_name)
    denominator: int = table.num_rows - column.null_count
    if require_complete and denominator != table.num_rows:
        raise ValueError(
            f"validation column {column_name!r} must define every sample: "
            f"defined={denominator} samples={table.num_rows}"
        )
    raw_mean: float | None = cast(
        float | None,
        pc.mean(column).as_py(),  # pyright: ignore[reportAttributeAccessIssue]
    )
    mean: float | None = None if raw_mean is None else float(raw_mean)
    if mean is not None and not math.isfinite(mean):
        raise ValueError(f"validation column {column_name!r} has non-finite mean")
    return mean, denominator


def _zero_count(table: pa.Table, column_name: str) -> int:
    """Count zero-valued rows in one complete integer metric column.

    Args:
        table (pa.Table): One validation slice.
        column_name (str): Integer count column.

    Returns:
        int: Number of rows equal to zero.

    Raises:
        ValueError: Any sample lacks the requested count.
    """
    column: pa.ChunkedArray = table.column(column_name)
    if column.null_count != 0:
        raise ValueError(f"validation column {column_name!r} contains null counts")
    zero_mask: pa.Array | pa.ChunkedArray = cast(
        pa.Array | pa.ChunkedArray,
        pc.equal(column, 0),  # pyright: ignore[reportAttributeAccessIssue]
    )
    raw_count: int | None = cast(
        int | None,
        pc.sum(zero_mask).as_py(),  # pyright: ignore[reportAttributeAccessIssue]
    )
    return 0 if raw_count is None else int(raw_count)


def _validation_slice_metrics(
    table: pa.Table,
    *,
    prefix: str,
) -> dict[str, ValidationMetricValue]:
    """Aggregate all approved diagnostics for one validation slice.

    AP and positive recall skip undefined per-sample values. Loss, precision,
    and realized keep require and include every sample. Every mean is paired
    with a denominator so a sparse or all-negative slice remains explicit.

    Args:
        table (pa.Table): Per-sample validation rows in the slice.
        prefix (str): Stable W&B-safe hierarchy for the slice.

    Returns:
        dict[str, ValidationMetricValue]: Flat diagnostic mapping.

    Raises:
        ValueError: Required metrics are missing, null, or inconsistent with
            the positive/negative class counts.
    """
    sample_count: int = table.num_rows
    loss: float | None
    loss_denominator: int
    loss, loss_denominator = _mean_validation_column(
        table,
        "loss",
        require_complete=True,
    )
    macro_ap: float | None
    macro_ap_denominator: int
    macro_ap, macro_ap_denominator = _mean_validation_column(
        table,
        "average_precision",
        require_complete=False,
    )
    all_negative_count: int = _zero_count(table, "positive_count")
    all_positive_count: int = _zero_count(table, "negative_count")
    expected_defined_count: int = sample_count - all_negative_count
    if macro_ap_denominator != expected_defined_count:
        raise ValueError(
            "average_precision must be undefined exactly for all-negative "
            f"samples: defined={macro_ap_denominator} expected={expected_defined_count}"
        )
    result: dict[str, ValidationMetricValue] = {
        f"{prefix}/loss": loss,
        f"{prefix}/loss_denominator": loss_denominator,
        f"{prefix}/sample_count": sample_count,
        f"{prefix}/macro_ap": macro_ap,
        f"{prefix}/macro_ap_denominator": macro_ap_denominator,
        f"{prefix}/all_negative_count": all_negative_count,
        f"{prefix}/all_positive_count": all_positive_count,
    }
    for percentage in VALIDATION_KEEP_PERCENTAGES:
        suffix: str = f"{percentage:02d}"
        precision: float | None
        precision_denominator: int
        precision, precision_denominator = _mean_validation_column(
            table,
            f"precision_at_{suffix}",
            require_complete=True,
        )
        positive_recall: float | None
        positive_recall_denominator: int
        positive_recall, positive_recall_denominator = _mean_validation_column(
            table,
            f"positive_recall_at_{suffix}",
            require_complete=False,
        )
        realized_keep: float | None
        realized_keep_denominator: int
        realized_keep, realized_keep_denominator = _mean_validation_column(
            table,
            f"realized_keep_at_{suffix}",
            require_complete=True,
        )
        if positive_recall_denominator != expected_defined_count:
            raise ValueError(
                f"positive_recall_at_{suffix} must be undefined exactly for "
                "all-negative samples: "
                f"defined={positive_recall_denominator} "
                f"expected={expected_defined_count}"
            )
        result.update(
            {
                f"{prefix}/macro_precision_at_{suffix}": precision,
                f"{prefix}/macro_precision_at_{suffix}_denominator": (
                    precision_denominator
                ),
                f"{prefix}/macro_positive_recall_at_{suffix}": positive_recall,
                f"{prefix}/macro_positive_recall_at_{suffix}_denominator": (
                    positive_recall_denominator
                ),
                f"{prefix}/macro_realized_keep_at_{suffix}": realized_keep,
                f"{prefix}/macro_realized_keep_at_{suffix}_denominator": (
                    realized_keep_denominator
                ),
            }
        )
    return result


def _validation_category_values(table: pa.Table, column_name: str) -> tuple[str, ...]:
    """Return sorted unique non-null category values from an Arrow column.

    Args:
        table (pa.Table): Complete per-sample validation table.
        column_name (str): Categorical column.

    Returns:
        tuple[str, ...]: Lexicographically sorted category values.

    Raises:
        ValueError: A non-null category is not a string or slug keys collide.
    """
    raw_values: list[object] = cast(
        list[object],
        pc.unique(  # pyright: ignore[reportAttributeAccessIssue]
            table.column(column_name)
        ).to_pylist(),
    )
    values: list[str] = []
    slug_owners: dict[str, str] = {}
    for raw_value in raw_values:
        if raw_value is None:
            continue
        if not isinstance(raw_value, str):
            raise ValueError(f"validation category {column_name!r} is not a string")
        slug: str = _wandb_key_slug(raw_value)
        owner: str | None = slug_owners.get(slug)
        if owner is not None and owner != raw_value:
            raise ValueError(
                f"validation categories collide after W&B normalization: "
                f"{owner!r}, {raw_value!r}"
            )
        slug_owners[slug] = raw_value
        values.append(raw_value)
    return tuple(sorted(values))


def _validation_category_slice(
    table: pa.Table,
    *,
    column_name: str,
    values: Sequence[str],
) -> pa.Table:
    """Select rows whose category belongs to one explicit value set.

    Args:
        table (pa.Table): Complete per-sample validation table.
        column_name (str): Categorical column.
        values (Sequence[str]): Accepted non-null values.

    Returns:
        pa.Table: Filtered view preserving every metric column.
    """
    accepted: pa.Array = pa.array(tuple(values), type=pa.string())
    mask: pa.Array | pa.ChunkedArray = cast(
        pa.Array | pa.ChunkedArray,
        pc.is_in(  # pyright: ignore[reportAttributeAccessIssue]
            table.column(column_name),
            value_set=accepted,
        ),
    )
    return table.filter(mask)


def validation_metrics_from_table(
    table: pa.Table,
) -> dict[str, ValidationMetricValue]:
    """Derive complete deterministic reporting metrics from validation rows.

    The consolidated per-sample Parquet table remains the source of truth;
    this function only projects reproducible macro summaries from its columns.
    Besides the overall metrics, it emits the same metric family for disjoint
    provenance strata, overlapping COCO/LVIS contributor slices, source
    aggregates, view kinds, and non-null resolution buckets.

    Args:
        table (pa.Table): Consolidated per-sample validation records.

    Returns:
        dict[str, ValidationMetricValue]: Flat durable/W&B metric mapping.

    Raises:
        ValueError: Required columns are absent or metric/category contracts
            are invalid.
    """
    required_columns: set[str] = {
        "loss",
        "average_precision",
        "positive_count",
        "negative_count",
        "provenance_stratum",
        "source_aggregate",
        "view_kind",
        "resolution_bucket",
    }
    for percentage in VALIDATION_KEEP_PERCENTAGES:
        suffix: str = f"{percentage:02d}"
        required_columns.update(
            {
                f"precision_at_{suffix}",
                f"positive_recall_at_{suffix}",
                f"realized_keep_at_{suffix}",
            }
        )
    missing: list[str] = sorted(required_columns.difference(table.column_names))
    if missing:
        raise ValueError(f"validation table lacks reporting columns: {missing}")

    result: dict[str, ValidationMetricValue] = _validation_slice_metrics(
        table,
        prefix="val",
    )
    dimensions: tuple[tuple[str, str], ...] = (
        ("provenance_stratum", "by_provenance_stratum"),
        ("source_aggregate", "by_source_aggregate"),
        ("view_kind", "by_view_kind"),
        ("resolution_bucket", "by_resolution_bucket"),
    )
    for column_name, key_namespace in dimensions:
        values: tuple[str, ...] = _validation_category_values(table, column_name)
        for value in values:
            subset: pa.Table = _validation_category_slice(
                table,
                column_name=column_name,
                values=(value,),
            )
            prefix: str = f"val/{key_namespace}/{_wandb_key_slug(value)}"
            result.update(_validation_slice_metrics(subset, prefix=prefix))

    for contributor, provenance_values in _CONTRIBUTOR_PROVENANCE.items():
        contributor_table: pa.Table = _validation_category_slice(
            table,
            column_name="provenance_stratum",
            values=provenance_values,
        )
        if contributor_table.num_rows == 0:
            continue
        contributor_prefix: str = f"val/by_contributor/{contributor}"
        result.update(
            _validation_slice_metrics(
                contributor_table,
                prefix=contributor_prefix,
            )
        )
    return result


def _reconcile_validation_loss(
    logging_metrics: Mapping[str, ValidationMetricValue],
    *,
    global_loss: float,
    global_count: int,
) -> dict[str, ValidationMetricValue]:
    """Restore the distributed loss after checking the Parquet-derived mean.

    Validation historically selects checkpoints using the loss accumulated
    and reduced across ranks. The per-sample table independently reproduces
    that mean for reporting, but its FP64 Arrow reduction can differ slightly
    from the batched tensor reductions. Verify the two paths agree, then keep
    the original distributed value as the authoritative overall loss. Group
    loss means remain unchanged and table-derived.

    Args:
        logging_metrics (Mapping[str, ValidationMetricValue]): Complete metrics
            derived from consolidated per-sample validation records.
        global_loss (float): Existing distributed sample-mean loss.
        global_count (int): Exactly-once distributed validation sample count.

    Returns:
        dict[str, ValidationMetricValue]: Copied mapping whose overall loss and
        denominator use the distributed values.

    Raises:
        ValueError: Either loss is invalid, denominators disagree, or the two
            loss reductions are not numerically consistent.
    """
    if not math.isfinite(global_loss):
        raise ValueError("distributed validation loss must be finite")
    if global_count <= 0:
        raise ValueError("distributed validation count must be positive")
    table_loss: ValidationMetricValue = logging_metrics.get("val/loss")
    if (
        not isinstance(table_loss, (int, float))
        or isinstance(table_loss, bool)
        or not math.isfinite(float(table_loss))
    ):
        raise ValueError("table-derived validation loss must be finite")
    table_denominator: ValidationMetricValue = logging_metrics.get(
        "val/loss_denominator"
    )
    if (
        not isinstance(table_denominator, int)
        or isinstance(table_denominator, bool)
        or table_denominator != global_count
    ):
        raise ValueError(
            "table-derived validation loss denominator disagrees with "
            f"distributed count: table={table_denominator!r} "
            f"distributed={global_count}"
        )
    if not math.isclose(
        float(table_loss),
        global_loss,
        rel_tol=_VALIDATION_LOSS_REL_TOLERANCE,
        abs_tol=_VALIDATION_LOSS_ABS_TOLERANCE,
    ):
        raise ValueError(
            "table-derived validation loss disagrees with distributed loss: "
            f"table={float(table_loss):.17g} distributed={global_loss:.17g}"
        )
    reconciled: dict[str, ValidationMetricValue] = dict(logging_metrics)
    reconciled["val/loss"] = global_loss
    reconciled["val/loss_denominator"] = global_count
    return reconciled


def _next_validation_batch_indices(
    dataset: ArrowRouteDataset,
    local_indices: Sequence[int],
    cursor: int,
    microbatch_contract: MicrobatchContract,
) -> list[int]:
    """Pack a safe mixed-shape validation batch from one rank's index stream.

    Validation is not bucket-shuffled. Its adjacent rows can therefore cross
    NaFlex boundaries, so the physical batch must honor the smallest measured
    limit of every row admitted rather than only the first row's limit.

    Args:
        dataset (ArrowRouteDataset): Unrepeated validation dataset.
        local_indices (Sequence[int]): Exactly-once rank shard.
        cursor (int): First unconsumed position in ``local_indices``.
        microbatch_contract (MicrobatchContract): Measured per-bucket limits.

    Returns:
        list[int]: One non-empty safe batch of dataset indices.

    Raises:
        IndexError: ``cursor`` is outside ``local_indices``.
    """
    if cursor < 0 or cursor >= len(local_indices):
        raise IndexError(cursor)
    limit: int = max(microbatch_contract.bucket_microbatches.values())
    selected: list[int] = []
    position: int = cursor
    while position < len(local_indices):
        index: int = local_indices[position]
        sample: RouteSample = dataset[index]
        patch_count: int = sample.grid_height * sample.grid_width
        candidate_limit: int = microbatch_contract.for_patch_count(patch_count)
        new_limit: int = min(limit, candidate_limit)
        if selected and len(selected) + 1 > new_limit:
            break
        selected.append(index)
        limit = new_limit
        position += 1
        if len(selected) >= limit:
            break
    return selected


def _raise_on_distributed_error(
    context: DistributedContext,
    *,
    operation: str,
    phase: str,
    local_error: str | None,
) -> None:
    """Raise one rank-local failure consistently across every process.

    The caller must invoke this at the same control-flow boundary on all ranks.
    A scalar readiness reduction keeps the success path cheap; Python error
    details cross the process group only when at least one rank failed.

    Args:
        context (DistributedContext): Active process topology.
        operation (str): Human-readable operation owning the boundary.
        phase (str): Short failing phase label.
        local_error (str | None): Current-rank failure detail, if any.

    Returns:
        None.

    Raises:
        RuntimeError: At least one rank reported a failure.
    """
    if not context.distributed:
        if local_error is not None:
            raise RuntimeError(
                f"{operation} {phase} failure: rank {context.rank}: {local_error}"
            )
        return
    ready: torch.Tensor = torch.tensor(
        0 if local_error is not None else 1,
        device=context.device,
        dtype=torch.int32,
    )  # ()
    dist.all_reduce(ready, op=dist.ReduceOp.MIN)
    if int(ready.item()) == 1:
        return
    details: list[str | None] = [None] * context.world_size
    dist.all_gather_object(details, local_error)
    failures: str = "; ".join(
        f"rank {rank}: {detail}"
        for rank, detail in enumerate(details)
        if detail is not None
    )
    raise RuntimeError(f"{operation} {phase} failure: {failures}")


def _validation_batch_plan(
    dataset: ArrowRouteDataset,
    local_indices: Sequence[int],
    microbatch_contract: MicrobatchContract,
) -> tuple[tuple[int, ...], ...]:
    """Materialize one rank's deterministic validation batch boundaries.

    Args:
        dataset (ArrowRouteDataset): Unrepeated validation dataset.
        local_indices (Sequence[int]): Exactly-once rank shard.
        microbatch_contract (MicrobatchContract): Measured physical limits.

    Returns:
        tuple[tuple[int, ...], ...]: Ordered, non-empty local batches.
    """
    batches: list[tuple[int, ...]] = []
    cursor: int = 0
    while cursor < len(local_indices):
        indices: list[int] = _next_validation_batch_indices(
            dataset,
            local_indices,
            cursor,
            microbatch_contract,
        )
        batches.append(tuple(indices))
        cursor += len(indices)
    return tuple(batches)


def _transition_fidelity_batch_size(stage: Stage, route: BackboneRoute) -> int:
    """Return the cache producer's physical batch size for one boundary.

    Args:
        stage (Stage): Candidate transition stage.
        route (BackboneRoute): Vision input contract.

    Returns:
        int: One for NaFlex vision and 32 for Patch32 vision or text.
    """
    if stage is Stage.VISION_HEAD:
        return route.vision_cache_batch_size
    return DEFAULT_CACHE_BATCH_SIZE


def _transition_fidelity_batch_plan(
    indices: Sequence[int],
    *,
    stage: Stage,
    route: BackboneRoute,
) -> tuple[tuple[int, ...], ...]:
    """Replay a newly live encoder at its feature-cache production batch size.

    NaFlex vision caches use exact-length singletons. Patch32 vision and both
    text caches use batches of 32. Matching those shapes isolates encoder/cache
    fidelity from BF16 kernel changes caused only by a different batch shape.

    Args:
        indices (Sequence[int]): Globally ordered unique cache-record rows.
        stage (Stage): Candidate transition stage.
        route (BackboneRoute): Vision input contract.

    Returns:
        tuple[tuple[int, ...], ...]: Ordered transition-gate batches.
    """
    batch_size: int = _transition_fidelity_batch_size(stage, route)
    return tuple(
        tuple(indices[start : start + batch_size])
        for start in range(0, len(indices), batch_size)
    )


def _maximum_rank_batch_count(
    context: DistributedContext,
    local_count: int,
) -> int:
    """Return the largest validation-batch count across ranks.

    Args:
        context (DistributedContext): Active process topology.
        local_count (int): Current rank's planned batch count.

    Returns:
        int: Maximum planned count over all ranks.
    """
    count: torch.Tensor = torch.tensor(
        local_count,
        device=context.device,
        dtype=torch.int64,
    )  # ()
    if context.distributed:
        dist.all_reduce(count, op=dist.ReduceOp.MAX)
    return int(count.item())


@dataclass(frozen=True, slots=True)
class _TransitionBoundary:
    """Newly live encoder outputs paired with their cached reference.

    Attributes:
        kind (str): ``vision_features`` or ``text_features``.
        live_hidden (torch.Tensor): Recomputed states, shape ``(B,L,768)``.
        cached_hidden (torch.Tensor): Cached states, shape ``(B,L,768)``.
        attention_mask (torch.Tensor): Real-token mask, shape ``(B,L)``.
        live_vision (VisionFeatures | None): Stage-2 live vision container.
        cached_vision (VisionFeatures | None): Stage-2 cached vision container.
        live_text (TextFeatures | None): Stage-3 live text container.
        cached_text (TextFeatures | None): Stage-3 cached text container.
    """

    kind: str
    live_hidden: torch.Tensor
    cached_hidden: torch.Tensor
    attention_mask: torch.Tensor
    live_vision: VisionFeatures | None = None
    cached_vision: VisionFeatures | None = None
    live_text: TextFeatures | None = None
    cached_text: TextFeatures | None = None


def _transition_fidelity_batch(
    factory: BatchFactory,
    samples: Sequence[RouteSample],
    *,
    stage: Stage,
    live: bool,
) -> CollatedBatch:
    """Build only the newly-live encoder inputs needed by the sample gate.

    Stage-3 fidelity is intentionally text-only. Calling ``BatchFactory.build``
    there would decode and pack high-resolution images even though the vision
    path is identical on both sides of the text transition.

    Args:
        factory (BatchFactory): Current- or prior-stage input provider.
        samples (Sequence[RouteSample]): Nonempty producer-batch cohort.
        stage (Stage): Transition stage being authenticated.
        live (bool): Whether to build fresh encoder inputs or cached features.

    Returns:
        CollatedBatch: Minimal boundary-only batch.

    Raises:
        ValueError: Stage 1 or an empty sample sequence is supplied.
        RuntimeError: The required tokenizer or feature cache is unavailable.
    """
    if not samples:
        raise ValueError("cannot build an empty transition-fidelity batch")
    if stage is Stage.HEAD:
        raise ValueError("Stage 1 has no transition boundary")
    labels: torch.Tensor
    patch_mask: torch.Tensor
    labels, patch_mask = collate_labels(samples)
    vision_inputs: VisionInputs | None = None
    vision_features: VisionFeatures | None = None
    input_ids: torch.Tensor | None = None
    text_attention_mask: torch.Tensor | None = None
    text_features: TextFeatures | None = None
    if stage is Stage.VISION_HEAD:
        if live:
            images: list[torch.Tensor] = factory._prepare_live_images(samples)
            vision_inputs = collate_vision(images, factory.route, samples)
        else:
            if factory.vision_cache is None:
                raise RuntimeError("Stage-2 reference vision cache disappeared")
            vision_features = collate_cached_vision(samples, factory.vision_cache)
    elif live:
        if factory.tokenizer is None:
            raise RuntimeError("Stage-3 transition tokenizer disappeared")
        tokenized: list[tuple[torch.Tensor, torch.Tensor]] = [
            tokenize_prompt(factory.tokenizer, sample.prompt_text) for sample in samples
        ]
        input_ids, text_attention_mask = collate_tokenized(tokenized)
    else:
        if factory.text_cache is None:
            raise RuntimeError("Stage-3 reference text cache disappeared")
        text_features = collate_cached_text(samples, factory.text_cache)
    return CollatedBatch(
        samples=tuple(samples),
        vision_inputs=vision_inputs,
        input_ids=input_ids,
        text_attention_mask=text_attention_mask,
        vision_features=vision_features,
        text_features=text_features,
        labels=labels,
        patch_attention_mask=patch_mask,
    )


def _transition_unique_indices(
    dataset: ArrowRouteDataset,
    *,
    stage: Stage,
) -> tuple[int, ...]:
    """Select one deterministic row per newly live encoder-cache key.

    Stage 2 authenticates unique image views; Stage 3 authenticates unique
    base prompts. Prompt-expanded Patch32 rows must not multiply the cache
    integrity test merely because several views share one encoder output.

    Args:
        dataset (ArrowRouteDataset): Complete unrepeated validation split.
        stage (Stage): Candidate transition stage.

    Returns:
        tuple[int, ...]: First row index for every unique boundary key.

    Raises:
        ValueError: Stage 1 is supplied.
    """
    if stage is Stage.HEAD:
        raise ValueError("Stage 1 has no transition boundary")
    first_index: dict[str, int] = {}
    for index in range(len(dataset)):
        sample: RouteSample = dataset[index]
        key: str = (
            sample.vision_view_id
            if stage is Stage.VISION_HEAD
            else sample.base_example_id
        )
        first_index.setdefault(key, index)
    return tuple(first_index[key] for key in sorted(first_index))


def _transition_boundary(
    module: StageModule,
    *,
    stage: Stage,
    current_batch: CollatedBatch,
    reference_batch: CollatedBatch,
) -> _TransitionBoundary:
    """Run only the newly live encoder and validate exact structural metadata.

    Args:
        module (StageModule): Candidate Stage-2 or Stage-3 composition.
        stage (Stage): Candidate transition stage.
        current_batch (CollatedBatch): Batch carrying live encoder inputs.
        reference_batch (CollatedBatch): Same rows carrying cached features.

    Returns:
        _TransitionBoundary: Aligned live and cached hidden states.

    Raises:
        RuntimeError: The composition, required inputs, shapes, masks, or
            shared cached inputs do not match.
        TypeError: A vision encoder returns the wrong container type.
    """
    if stage is Stage.VISION_HEAD:
        if not isinstance(module, VisionHeadStage):
            raise RuntimeError("Stage-2 equivalence module is not VisionHeadStage")
        if (
            current_batch.vision_inputs is None
            or reference_batch.vision_features is None
        ):
            raise RuntimeError(
                "Stage-2 equivalence batch lacks live or cached features"
            )
        live_value: object = module.vision_encoder(current_batch.vision_inputs)
        if not isinstance(live_value, VisionFeatures):
            raise TypeError("Stage-2 vision encoder must return VisionFeatures")
        live_vision: VisionFeatures = live_value
        cached_vision: VisionFeatures = reference_batch.vision_features
        if not torch.equal(
            live_vision.attention_mask,
            cached_vision.attention_mask,
        ):
            raise RuntimeError("live and cached vision attention masks differ")
        if not torch.equal(
            live_vision.spatial_shapes,
            cached_vision.spatial_shapes,
        ):
            raise RuntimeError("live and cached vision spatial shapes differ")
        if not torch.equal(
            live_vision.attention_mask,
            current_batch.patch_attention_mask,
        ):
            raise RuntimeError("live vision and supervision patch masks differ")
        if live_vision.hidden.shape != cached_vision.hidden.shape:
            raise RuntimeError("live and cached vision hidden shapes differ")
        return _TransitionBoundary(
            kind="vision_features",
            live_hidden=live_vision.hidden,
            cached_hidden=cached_vision.hidden,
            attention_mask=live_vision.attention_mask,
            live_vision=live_vision,
            cached_vision=cached_vision,
        )
    if stage is Stage.FULL:
        if not isinstance(module, FullStage):
            raise RuntimeError("Stage-3 equivalence module is not FullStage")
        if (
            current_batch.input_ids is None
            or current_batch.text_attention_mask is None
            or reference_batch.text_features is None
        ):
            raise RuntimeError(
                "Stage-3 equivalence batch lacks live text or cached text features"
            )
        live_text: TextFeatures = module.pruner.encode_text(
            current_batch.input_ids,
            current_batch.text_attention_mask,
        )
        cached_text: TextFeatures = reference_batch.text_features
        if not torch.equal(live_text.attention_mask, cached_text.attention_mask):
            raise RuntimeError("live and cached text attention masks differ")
        if live_text.hidden.shape != cached_text.hidden.shape:
            raise RuntimeError("live and cached text hidden shapes differ")
        return _TransitionBoundary(
            kind="text_features",
            live_hidden=live_text.hidden,
            cached_hidden=cached_text.hidden,
            attention_mask=live_text.attention_mask,
            live_text=live_text,
            cached_text=cached_text,
        )
    raise RuntimeError("equivalence stage does not match module composition")


def _transition_logits(
    module: StageModule,
    *,
    stage: Stage,
    boundary: _TransitionBoundary,
    current_batch: CollatedBatch,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score live and cached boundary states through identical downstream work.

    Args:
        module (StageModule): Candidate Stage-2 or Stage-3 composition.
        stage (Stage): Candidate transition stage.
        boundary (_TransitionBoundary): Aligned encoder outputs.
        current_batch (CollatedBatch): Batch supplying shared inputs.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Live-path and cached-path logits.

    Raises:
        RuntimeError: Required stage-specific inputs are absent.
    """
    if stage is Stage.VISION_HEAD and isinstance(module, VisionHeadStage):
        if (
            boundary.live_vision is None
            or boundary.cached_vision is None
            or current_batch.text_features is None
        ):
            raise RuntimeError("Stage-2 transition scoring inputs are incomplete")
        queries: QueryStates = module.head.encode_query(current_batch.text_features)
        candidate: torch.Tensor = module.head.score_from_query(
            boundary.live_vision,
            queries,
        )  # (B, P)
        reference: torch.Tensor = module.head.score_from_query(
            boundary.cached_vision,
            queries,
        )  # (B, P)
        return candidate, reference
    if stage is Stage.FULL and isinstance(module, FullStage):
        if (
            boundary.live_text is None
            or boundary.cached_text is None
            or current_batch.vision_inputs is None
        ):
            raise RuntimeError("Stage-3 transition scoring inputs are incomplete")
        vision: VisionFeatures = module.pruner.encode_vision(
            current_batch.vision_inputs
        )
        live_queries: QueryStates = module.pruner.encode_query(boundary.live_text)
        cached_queries: QueryStates = module.pruner.encode_query(boundary.cached_text)
        candidate = module.pruner.score_from_query(vision, live_queries)  # (B, P)
        reference = module.pruner.score_from_query(vision, cached_queries)  # (B, P)
        return candidate, reference
    raise RuntimeError("transition scoring stage does not match module composition")


def validate_transition_fidelity_gate(
    module: StageModule,
    *,
    stage: Stage,
    dataset: ArrowRouteDataset,
    current_factory: BatchFactory,
    reference_factory: BatchFactory,
    context: DistributedContext,
) -> TransitionFidelityResult:
    """Run the bounded, bit-exact cached/live transition gate.

    The gate samples at most 128 unique cache keys and preserves the cache
    producer's original batch grouping. It compares only the encoder boundary
    that becomes live in this stage. Ordinary full validation remains a
    separate checkpoint-selection operation, while exhaustive dual-path
    comparison belongs to the detached transition audit.

    Args:
        module (StageModule): Promoted candidate stage composition.
        stage (Stage): Stage 2 or Stage 3.
        dataset (ArrowRouteDataset): Complete unrepeated validation split.
        current_factory (BatchFactory): Newly live candidate input provider.
        reference_factory (BatchFactory): Prior-stage cached input provider.
        context (DistributedContext): Active rank topology.

    Returns:
        TransitionFidelityResult: Globally reduced exact-comparison evidence.

    Raises:
        ValueError: Stage 1 is supplied.
        RuntimeError: Structure, masks, shapes, finiteness, or exact values
            disagree.
    """
    if stage is Stage.HEAD:
        raise ValueError("Stage 1 has no cached/live transition gate")
    if not (
        (stage is Stage.VISION_HEAD and isinstance(module, VisionHeadStage))
        or (stage is Stage.FULL and isinstance(module, FullStage))
    ):
        raise RuntimeError("transition fidelity stage does not match composition")
    module.eval()
    plan: TransitionSamplingPlan = build_transition_sampling_plan(
        dataset,
        stage=stage,
        route=current_factory.route,
    )
    local_batches: tuple[tuple[int, ...], ...] = plan.batches[
        context.rank :: context.world_size
    ]
    local_valid_vectors: int = 0
    local_mismatched_vectors: int = 0
    local_selected_records: int = 0
    local_max_absolute: float = 0.0
    boundary_kind: str = (
        "vision_features" if stage is Stage.VISION_HEAD else "text_features"
    )
    round_count: int = _maximum_rank_batch_count(context, len(local_batches))
    for round_index in range(round_count):
        current_batch: CollatedBatch | None = None
        reference_batch: CollatedBatch | None = None
        prepare_error: str | None = None
        if round_index < len(local_batches):
            try:
                batch_indices: tuple[int, ...] = local_batches[round_index]
                samples: list[RouteSample] = [dataset[index] for index in batch_indices]
                local_selected_records += len(samples)
                current_batch = _move_batch(
                    _transition_fidelity_batch(
                        current_factory,
                        samples,
                        stage=stage,
                        live=True,
                    ),
                    context.device,
                )
                reference_batch = _move_batch(
                    _transition_fidelity_batch(
                        reference_factory,
                        samples,
                        stage=stage,
                        live=False,
                    ),
                    context.device,
                )
                if not torch.equal(
                    current_batch.patch_attention_mask,
                    reference_batch.patch_attention_mask,
                ):
                    raise RuntimeError(
                        "transition fidelity paths produced different label masks"
                    )
            except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                if (
                    isinstance(error, torch.OutOfMemoryError)
                    and context.device.type == "cuda"
                ):
                    torch.cuda.empty_cache()
                prepare_error = f"{type(error).__name__}: {error}"
        _raise_on_distributed_error(
            context,
            operation="sampled transition fidelity",
            phase="batch preparation",
            local_error=prepare_error,
        )
        inference_error: str | None = None
        if current_batch is not None and reference_batch is not None:
            try:
                with (
                    torch.inference_mode(),
                    torch.autocast(
                        device_type=context.device.type,
                        dtype=torch.bfloat16,
                        enabled=context.device.type == "cuda",
                    ),
                ):
                    boundary: _TransitionBoundary = _transition_boundary(
                        module,
                        stage=stage,
                        current_batch=current_batch,
                        reference_batch=reference_batch,
                    )
                boundary_kind = boundary.kind
                # The cache contract serializes BF16. Comparing after the same
                # cast makes this an exact boundary test rather than a looser
                # comparison against an unused FP32 execution path.
                live_valid: torch.Tensor = boundary.live_hidden.to(
                    dtype=torch.bfloat16
                )[
                    boundary.attention_mask
                ]  # (N_valid_vectors, 768)
                cached_valid: torch.Tensor = boundary.cached_hidden.to(
                    dtype=torch.bfloat16
                )[
                    boundary.attention_mask
                ]  # (N_valid_vectors, 768)
                finite_vectors: torch.Tensor = torch.isfinite(live_valid).all(
                    dim=-1
                ) & torch.isfinite(cached_valid).all(
                    dim=-1
                )  # (N_valid_vectors,)
                mismatched_vectors: torch.Tensor = (~finite_vectors) | (
                    live_valid != cached_valid
                ).any(
                    dim=-1
                )  # (N_valid_vectors,)
                absolute: torch.Tensor = torch.nan_to_num(
                    (live_valid.float() - cached_valid.float()).abs(),
                    nan=float("inf"),
                    posinf=float("inf"),
                    neginf=float("inf"),
                )  # (N_valid_vectors, 768)
                local_valid_vectors += int(live_valid.shape[0])
                local_mismatched_vectors += int(mismatched_vectors.sum().item())
                if absolute.numel() > 0:
                    local_max_absolute = max(
                        local_max_absolute,
                        float(absolute.max().item()),
                    )
            except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                if (
                    isinstance(error, torch.OutOfMemoryError)
                    and context.device.type == "cuda"
                ):
                    torch.cuda.empty_cache()
                inference_error = f"{type(error).__name__}: {error}"
        _raise_on_distributed_error(
            context,
            operation="sampled transition fidelity",
            phase="encoder comparison",
            local_error=inference_error,
        )
    totals: torch.Tensor = torch.tensor(
        [
            float(local_selected_records),
            float(local_valid_vectors),
            float(local_mismatched_vectors),
        ],
        dtype=torch.float64,
        device=context.device,
    )  # (3,)
    maximum: torch.Tensor = torch.tensor(
        [local_max_absolute],
        dtype=torch.float64,
        device=context.device,
    )  # (1,)
    if context.distributed:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    selected_records: int = int(totals[0].item())
    if selected_records != plan.selected_count:
        raise RuntimeError(
            "sampled transition coverage mismatch: "
            f"expected={plan.selected_count} actual={selected_records}"
        )
    return TransitionFidelityResult(
        stage=int(stage),
        boundary_kind=boundary_kind,
        requested_unique_records=TRANSITION_SAMPLE_LIMIT,
        total_unique_records=plan.total_unique_count,
        selected_unique_records=selected_records,
        fidelity_batch_size=_transition_fidelity_batch_size(
            stage,
            current_factory.route,
        ),
        sampling_digest=plan.digest,
        valid_feature_vectors=int(totals[1].item()),
        mismatched_feature_vectors=int(totals[2].item()),
        max_feature_absolute_error=float(maximum[0].item()),
        execution_mode="sampled-cache-provenance-bit-exact",
    )


def validate_transition_equivalence(
    module: StageModule,
    *,
    stage: Stage,
    dataset: ArrowRouteDataset,
    current_factory: BatchFactory,
    reference_factory: BatchFactory,
    microbatch_contract: MicrobatchContract,
    pos_weight: float,
    context: DistributedContext,
    atol: float = 0.01,
    rtol: float = 0.01,
    fidelity_batches: Sequence[Sequence[int]] | None = None,
    behavior_indices: Sequence[int] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> EquivalenceResult:
    """Authenticate a newly live encoder and zero-update model behavior.

    The cache-fidelity pass compares one vector per unique cache key at the
    producer's batch shape. The behavior pass covers every validation sample
    at its calibrated production batch shape and compares aggregate weighted
    BCE. Raw-logit allclose remains a diagnostic: a trained downstream head
    can amplify harmless BF16 feature replay noise, so it is not a stable
    cache-integrity invariant.

    Args:
        module (StageModule): Promoted candidate stage composition.
        stage (Stage): Stage 2 or Stage 3.
        dataset (ArrowRouteDataset): Complete unrepeated validation split.
        current_factory (BatchFactory): Newly live candidate inputs.
        reference_factory (BatchFactory): Prior-stage cached inputs.
        microbatch_contract (MicrobatchContract): Measured validation batch cap.
        pos_weight (float): Fixed route-level positive BCE weight.
        context (DistributedContext): Exactly-once distributed sharding.
        atol (float): Raw-logit diagnostic absolute tolerance.
        rtol (float): Raw-logit diagnostic relative tolerance.
        fidelity_batches (Sequence[Sequence[int]] | None): Optional global
            producer-batch subset. ``None`` checks every unique cache key.
        behavior_indices (Sequence[int] | None): Optional global validation-row
            subset. ``None`` checks the complete validation dataset.
        progress_callback (Callable[[int, int], None] | None): Optional
            completed/total batch callback for detached long-running audits.

    Returns:
        EquivalenceResult: Globally reduced fidelity and behavior diagnostics.

    Raises:
        ValueError: Called for Stage 1 or with non-positive tolerances.
        RuntimeError: Module/stage structure, output shape, or masks differ.
    """
    if stage is Stage.HEAD:
        raise ValueError("Stage 1 has no cached/live transition gate")
    if atol <= 0.0 or rtol <= 0.0 or pos_weight <= 0.0:
        raise ValueError("equivalence tolerances must be positive")
    if not (
        (stage is Stage.VISION_HEAD and isinstance(module, VisionHeadStage))
        or (stage is Stage.FULL and isinstance(module, FullStage))
    ):
        raise RuntimeError("equivalence stage does not match module composition")
    module.eval()
    local_feature_batches: tuple[tuple[int, ...], ...] | None = None
    plan_error: str | None = None
    try:
        if fidelity_batches is None:
            unique_indices: tuple[int, ...] = _transition_unique_indices(
                dataset,
                stage=stage,
            )
            global_feature_batches: tuple[tuple[int, ...], ...] = (
                _transition_fidelity_batch_plan(
                    unique_indices,
                    stage=stage,
                    route=microbatch_contract.identity.route,
                )
            )
        else:
            global_feature_batches = tuple(
                tuple(int(index) for index in batch) for batch in fidelity_batches
            )
            if not global_feature_batches or any(
                not batch for batch in global_feature_batches
            ):
                raise ValueError("transition fidelity batches must be nonempty")
            flattened: tuple[int, ...] = tuple(
                index for batch in global_feature_batches for index in batch
            )
            if len(set(flattened)) != len(flattened) or any(
                index < 0 or index >= len(dataset) for index in flattened
            ):
                raise ValueError(
                    "transition fidelity batches contain duplicate or invalid rows"
                )
        local_feature_batches = global_feature_batches[
            context.rank :: context.world_size
        ]
    except Exception as error:  # noqa: BLE001 - synchronize rank-local failures.
        plan_error = f"{type(error).__name__}: {error}"
    _raise_on_distributed_error(
        context,
        operation="transition equivalence",
        phase="batch planning",
        local_error=plan_error,
    )
    if local_feature_batches is None:
        raise AssertionError("successful transition planning lost its batches")
    global_behavior_indices: tuple[int, ...] = (
        tuple(range(len(dataset)))
        if behavior_indices is None
        else tuple(int(index) for index in behavior_indices)
    )
    if (
        not global_behavior_indices
        or len(set(global_behavior_indices)) != len(global_behavior_indices)
        or any(index < 0 or index >= len(dataset) for index in global_behavior_indices)
    ):
        raise ValueError(
            "transition behavior indices must be nonempty, unique, and in range"
        )
    if progress_callback is not None and context.world_size != 1:
        raise ValueError("transition audit progress requires one execution rank")
    total_progress_units: int = sum(
        len(batch) for batch in global_feature_batches
    ) + len(global_behavior_indices)
    completed_progress_units: int = 0
    if progress_callback is not None:
        progress_callback(completed_progress_units, total_progress_units)
    local_valid_features: int = 0
    local_failed_features: int = 0
    local_unique_records: int = 0
    local_max_feature_absolute: float = 0.0
    local_max_feature_relative_rmse: float = 0.0
    local_min_feature_cosine: float = 1.0
    boundary_kind: str = (
        "vision_features" if stage is Stage.VISION_HEAD else "text_features"
    )
    feature_rounds: int = _maximum_rank_batch_count(
        context,
        len(local_feature_batches),
    )
    for round_index in range(feature_rounds):
        current_batch: CollatedBatch | None = None
        reference_batch: CollatedBatch | None = None
        prepare_error: str | None = None
        if round_index < len(local_feature_batches):
            try:
                batch_indices: tuple[int, ...] = local_feature_batches[round_index]
                samples: list[RouteSample] = [dataset[index] for index in batch_indices]
                local_unique_records += len(samples)
                current_batch = _move_batch(
                    (
                        current_factory.build(samples)
                        if fidelity_batches is None
                        else _transition_fidelity_batch(
                            current_factory,
                            samples,
                            stage=stage,
                            live=True,
                        )
                    ),
                    context.device,
                )
                reference_batch = _move_batch(
                    (
                        reference_factory.build(samples)
                        if fidelity_batches is None
                        else _transition_fidelity_batch(
                            reference_factory,
                            samples,
                            stage=stage,
                            live=False,
                        )
                    ),
                    context.device,
                )
                if not torch.equal(
                    current_batch.patch_attention_mask,
                    reference_batch.patch_attention_mask,
                ):
                    raise RuntimeError(
                        "equivalence paths produced different valid-patch masks"
                    )
            except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                if (
                    isinstance(error, torch.OutOfMemoryError)
                    and context.device.type == "cuda"
                ):
                    torch.cuda.empty_cache()
                prepare_error = f"{type(error).__name__}: {error}"
        _raise_on_distributed_error(
            context,
            operation="transition encoder fidelity",
            phase="batch preparation",
            local_error=prepare_error,
        )
        inference_error: str | None = None
        if current_batch is not None and reference_batch is not None:
            try:
                with (
                    torch.inference_mode(),
                    torch.autocast(
                        device_type=context.device.type,
                        dtype=torch.bfloat16,
                        enabled=context.device.type == "cuda",
                    ),
                ):
                    boundary: _TransitionBoundary = _transition_boundary(
                        module,
                        stage=stage,
                        current_batch=current_batch,
                        reference_batch=reference_batch,
                    )
                boundary_kind = boundary.kind
                # Cache serialization is BF16. Quantize the newly computed
                # states to that same boundary before comparing in FP32.
                live_valid: torch.Tensor = boundary.live_hidden.to(
                    dtype=torch.bfloat16
                ).float()[
                    boundary.attention_mask
                ]  # (N_valid_vectors, 768)
                cached_valid: torch.Tensor = boundary.cached_hidden.to(
                    dtype=torch.bfloat16
                ).float()[
                    boundary.attention_mask
                ]  # (N_valid_vectors, 768)
                finite_vectors: torch.Tensor = torch.isfinite(live_valid).all(
                    dim=-1
                ) & torch.isfinite(cached_valid).all(
                    dim=-1
                )  # (N_valid_vectors,)
                absolute_features: torch.Tensor = torch.nan_to_num(
                    (live_valid - cached_valid).abs(),
                    nan=float("inf"),
                    posinf=float("inf"),
                    neginf=float("inf"),
                )  # (N_valid_vectors, 768)
                feature_rmse: torch.Tensor = (
                    absolute_features.square().mean(dim=-1).sqrt()
                )  # (N_valid_vectors,)
                reference_rms: torch.Tensor = torch.nan_to_num(
                    cached_valid.square().mean(dim=-1).sqrt(),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )  # (N_valid_vectors,)
                relative_rmse: torch.Tensor = feature_rmse / reference_rms.clamp_min(
                    1e-6
                )  # (N_valid_vectors,)
                cosine: torch.Tensor = torch.nn.functional.cosine_similarity(
                    live_valid,
                    cached_valid,
                    dim=-1,
                    eps=1e-8,
                )  # (N_valid_vectors,)
                cosine = torch.nan_to_num(
                    cosine,
                    nan=-1.0,
                    posinf=-1.0,
                    neginf=-1.0,
                )
                failed_features: torch.Tensor = (
                    (~finite_vectors)
                    | (relative_rmse > TRANSITION_FEATURE_RELATIVE_L2_LIMIT)
                    | (cosine < TRANSITION_FEATURE_MIN_COSINE)
                )  # (N_valid_vectors,)
                local_valid_features += int(feature_rmse.numel())
                local_failed_features += int(failed_features.sum().item())
                if absolute_features.numel() > 0:
                    local_max_feature_absolute = max(
                        local_max_feature_absolute,
                        float(absolute_features.max().item()),
                    )
                    local_max_feature_relative_rmse = max(
                        local_max_feature_relative_rmse,
                        float(relative_rmse.max().item()),
                    )
                    local_min_feature_cosine = min(
                        local_min_feature_cosine,
                        float(cosine.min().item()),
                    )
            except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                if (
                    isinstance(error, torch.OutOfMemoryError)
                    and context.device.type == "cuda"
                ):
                    torch.cuda.empty_cache()
                inference_error = f"{type(error).__name__}: {error}"
        _raise_on_distributed_error(
            context,
            operation="transition encoder fidelity",
            phase="encoder comparison",
            local_error=inference_error,
        )
        if round_index < len(local_feature_batches):
            completed_progress_units += len(local_feature_batches[round_index])
            if progress_callback is not None:
                progress_callback(completed_progress_units, total_progress_units)

    local_indices: list[int] = list(
        global_behavior_indices[context.rank :: context.world_size]
    )
    local_behavior_batches: tuple[tuple[int, ...], ...] | None = None
    behavior_plan_error: str | None = None
    try:
        local_behavior_batches = _validation_batch_plan(
            dataset,
            local_indices,
            microbatch_contract,
        )
    except Exception as error:  # noqa: BLE001 - synchronize rank-local failures.
        behavior_plan_error = f"{type(error).__name__}: {error}"
    _raise_on_distributed_error(
        context,
        operation="transition behavior",
        phase="batch planning",
        local_error=behavior_plan_error,
    )
    if local_behavior_batches is None:
        raise AssertionError("successful transition planning lost behavior batches")
    local_valid_logits: int = 0
    local_failed_logits: int = 0
    local_max_logit_absolute: float = 0.0
    local_max_logit_relative: float = 0.0
    local_candidate_loss_sum: float = 0.0
    local_reference_loss_sum: float = 0.0
    local_validation_samples: int = 0
    behavior_rounds: int = _maximum_rank_batch_count(
        context,
        len(local_behavior_batches),
    )
    for round_index in range(behavior_rounds):
        current_batch = None
        reference_batch = None
        prepare_error = None
        if round_index < len(local_behavior_batches):
            try:
                batch_indices = local_behavior_batches[round_index]
                samples = [dataset[index] for index in batch_indices]
                current_batch = _move_batch(
                    current_factory.build(samples), context.device
                )
                reference_batch = _move_batch(
                    (
                        reference_factory.build(samples)
                        if behavior_indices is None
                        else _transition_fidelity_batch(
                            reference_factory,
                            samples,
                            stage=stage,
                            live=False,
                        )
                    ),
                    context.device,
                )
                if not torch.equal(
                    current_batch.patch_attention_mask,
                    reference_batch.patch_attention_mask,
                ):
                    raise RuntimeError(
                        "equivalence paths produced different valid-patch masks"
                    )
                if not torch.equal(current_batch.labels, reference_batch.labels):
                    raise RuntimeError("equivalence paths produced different labels")
            except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                if (
                    isinstance(error, torch.OutOfMemoryError)
                    and context.device.type == "cuda"
                ):
                    torch.cuda.empty_cache()
                prepare_error = f"{type(error).__name__}: {error}"
        _raise_on_distributed_error(
            context,
            operation="transition behavior",
            phase="batch preparation",
            local_error=prepare_error,
        )

        inference_error = None
        if current_batch is not None and reference_batch is not None:
            try:
                with (
                    torch.inference_mode(),
                    torch.autocast(
                        device_type=context.device.type,
                        dtype=torch.bfloat16,
                        enabled=context.device.type == "cuda",
                    ),
                ):
                    boundary = _transition_boundary(
                        module,
                        stage=stage,
                        current_batch=current_batch,
                        reference_batch=reference_batch,
                    )
                    candidate_logits: torch.Tensor
                    reference_logits: torch.Tensor
                    candidate_logits, reference_logits = _transition_logits(
                        module,
                        stage=stage,
                        boundary=boundary,
                        current_batch=current_batch,
                    )
                if candidate_logits.shape != reference_logits.shape:
                    raise RuntimeError(
                        "equivalence paths produced different logit shapes"
                    )
                valid_mask: torch.Tensor = current_batch.patch_attention_mask  # (B, P)
                candidate_valid: torch.Tensor = candidate_logits.float()[
                    valid_mask
                ]  # (N_valid,)
                reference_valid: torch.Tensor = reference_logits.float()[
                    valid_mask
                ]  # (N_valid,)
                finite_logits: torch.Tensor = torch.isfinite(
                    candidate_valid
                ) & torch.isfinite(
                    reference_valid
                )  # (N_valid,)
                absolute: torch.Tensor = torch.nan_to_num(
                    (candidate_valid - reference_valid).abs(),
                    nan=float("inf"),
                    posinf=float("inf"),
                    neginf=float("inf"),
                )  # (N_valid,)
                reference_magnitude: torch.Tensor = torch.nan_to_num(
                    reference_valid.abs(),
                    nan=0.0,
                    posinf=float("inf"),
                    neginf=float("inf"),
                )  # (N_valid,)
                threshold: torch.Tensor = (
                    atol + rtol * reference_magnitude
                )  # (N_valid,)
                relative: torch.Tensor = torch.nan_to_num(
                    absolute / reference_magnitude.clamp_min(1e-6),
                    nan=float("inf"),
                    posinf=float("inf"),
                    neginf=float("inf"),
                )  # (N_valid,)
                failed_logits: torch.Tensor = (~finite_logits) | (
                    absolute > threshold
                )  # (N_valid,)
                local_valid_logits += int(absolute.numel())
                local_failed_logits += int(failed_logits.sum().item())
                if absolute.numel() > 0:
                    local_max_logit_absolute = max(
                        local_max_logit_absolute,
                        float(absolute.max().item()),
                    )
                    local_max_logit_relative = max(
                        local_max_logit_relative,
                        float(relative.max().item()),
                    )
                candidate_losses: torch.Tensor = masked_bce_per_sample(
                    candidate_logits,
                    current_batch.labels,
                    valid_mask,
                    pos_weight=pos_weight,
                )  # (B,)
                reference_losses: torch.Tensor = masked_bce_per_sample(
                    reference_logits,
                    current_batch.labels,
                    valid_mask,
                    pos_weight=pos_weight,
                )  # (B,)
                local_candidate_loss_sum += float(
                    candidate_losses.double().sum().item()
                )
                local_reference_loss_sum += float(
                    reference_losses.double().sum().item()
                )
                local_validation_samples += int(candidate_losses.numel())
            except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                if (
                    isinstance(error, torch.OutOfMemoryError)
                    and context.device.type == "cuda"
                ):
                    torch.cuda.empty_cache()
                inference_error = f"{type(error).__name__}: {error}"
        _raise_on_distributed_error(
            context,
            operation="transition behavior",
            phase="inference",
            local_error=inference_error,
        )
        if round_index < len(local_behavior_batches):
            completed_progress_units += len(local_behavior_batches[round_index])
            if progress_callback is not None:
                progress_callback(completed_progress_units, total_progress_units)
    totals: torch.Tensor = torch.tensor(
        [
            float(local_valid_features),
            float(local_failed_features),
            float(local_unique_records),
            float(local_valid_logits),
            float(local_failed_logits),
            float(local_validation_samples),
            local_candidate_loss_sum,
            local_reference_loss_sum,
        ],
        device=context.device,
        dtype=torch.float64,
    )  # (8,)
    maxima: torch.Tensor = torch.tensor(
        [
            local_max_feature_absolute,
            local_max_feature_relative_rmse,
            local_max_logit_absolute,
            local_max_logit_relative,
        ],
        device=context.device,
        dtype=torch.float64,
    )  # (4,)
    minima: torch.Tensor = torch.tensor(
        [local_min_feature_cosine],
        device=context.device,
        dtype=torch.float64,
    )  # (1,)
    if context.distributed:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
        dist.all_reduce(minima, op=dist.ReduceOp.MIN)
    validation_samples: int = int(totals[5].item())
    if validation_samples <= 0:
        raise RuntimeError("transition behavior compared no validation samples")
    candidate_loss: float = float(totals[6].item()) / validation_samples
    reference_loss: float = float(totals[7].item()) / validation_samples
    return EquivalenceResult(
        stage=int(stage),
        boundary_kind=boundary_kind,
        unique_records=int(totals[2].item()),
        fidelity_batch_size=_transition_fidelity_batch_size(
            stage,
            microbatch_contract.identity.route,
        ),
        valid_feature_vectors=int(totals[0].item()),
        failed_feature_vectors=int(totals[1].item()),
        max_feature_absolute_error=float(maxima[0].item()),
        max_feature_relative_rmse=float(maxima[1].item()),
        min_feature_cosine_similarity=float(minima[0].item()),
        valid_logits=int(totals[3].item()),
        failed_logits=int(totals[4].item()),
        max_absolute_error=float(maxima[2].item()),
        max_relative_error=float(maxima[3].item()),
        reference_validation_loss=reference_loss,
        candidate_validation_loss=candidate_loss,
        validation_loss_absolute_error=abs(candidate_loss - reference_loss),
        validation_samples=validation_samples,
        atol=atol,
        rtol=rtol,
        loss_atol=TRANSITION_LOSS_ATOL,
        loss_rtol=TRANSITION_LOSS_RTOL,
        feature_relative_l2_limit=TRANSITION_FEATURE_RELATIVE_L2_LIMIT,
        feature_min_cosine=TRANSITION_FEATURE_MIN_COSINE,
        execution_mode="cache-provenance-features+calibrated-validation-behavior",
    )


def validate(
    module: nn.Module,
    *,
    stage: Stage,
    dataset: ArrowRouteDataset,
    factory: BatchFactory,
    microbatch_contract: MicrobatchContract,
    pos_weight: float,
    context: DistributedContext,
    output_dir: Path,
    epoch: int,
) -> ValidationResult:
    """Run exactly-once sharded validation and consolidate on rank zero.

    Args:
        module (nn.Module): Stage module or DDP wrapper.
        stage (Stage): Active stage.
        dataset (ArrowRouteDataset): Unrepeated validation dataset.
        factory (BatchFactory): Split-matched input builder.
        microbatch_contract (MicrobatchContract): Measured physical batches.
        pos_weight (float): Fixed training-route BCE weight.
        context (DistributedContext): Rank topology.
        output_dir (Path): Stage artifact directory.
        epoch (int): Candidate epoch, including zero.

    Returns:
        ValidationResult: Global loss/AP summary.
    """
    module.eval()
    local_indices: list[int] = list(
        range(context.rank, len(dataset), context.world_size)
    )
    local_records: list[dict[str, object]] = []
    local_loss_sum: float = 0.0
    local_batches: tuple[tuple[int, ...], ...] | None = None
    plan_error: str | None = None
    try:
        local_batches = _validation_batch_plan(
            dataset,
            local_indices,
            microbatch_contract,
        )
    except Exception as error:  # noqa: BLE001 - synchronize rank-local failures.
        plan_error = f"{type(error).__name__}: {error}"
    _raise_on_distributed_error(
        context,
        operation="validation",
        phase="batch planning",
        local_error=plan_error,
    )
    if local_batches is None:
        raise AssertionError("successful validation planning lost its batches")
    round_count: int = _maximum_rank_batch_count(context, len(local_batches))
    for round_index in range(round_count):
        samples: list[RouteSample] | None = None
        batch: CollatedBatch | None = None
        prepare_error: str | None = None
        if round_index < len(local_batches):
            try:
                batch_indices: tuple[int, ...] = local_batches[round_index]
                samples = [dataset[index] for index in batch_indices]
                host_batch: CollatedBatch = factory.build(samples)
                batch = _move_batch(host_batch, context.device)
            except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                if (
                    isinstance(error, torch.OutOfMemoryError)
                    and context.device.type == "cuda"
                ):
                    torch.cuda.empty_cache()
                prepare_error = f"{type(error).__name__}: {error}"
        _raise_on_distributed_error(
            context,
            operation="validation",
            phase="batch preparation",
            local_error=prepare_error,
        )

        inference_error: str | None = None
        if samples is not None and batch is not None:
            try:
                with (
                    torch.inference_mode(),
                    torch.autocast(
                        device_type=context.device.type,
                        dtype=torch.bfloat16,
                        enabled=context.device.type == "cuda",
                    ),
                ):
                    logits: torch.Tensor = _forward_stage(
                        module, stage, batch
                    )  # (B, P)
                losses: torch.Tensor = masked_bce_per_sample(
                    logits,
                    batch.labels,
                    batch.patch_attention_mask,
                    pos_weight=pos_weight,
                )  # (B,)
                local_loss_sum += float(losses.sum().item())
                for row, sample in enumerate(samples):
                    metrics: SampleMetrics = evaluate_sample(
                        logits[row].detach().cpu(),
                        batch.labels[row].detach().cpu(),
                        batch.patch_attention_mask[row].detach().cpu(),
                    )
                    local_records.append(
                        _metric_record(sample, metrics, float(losses[row].item()))
                    )
            except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                if (
                    isinstance(error, torch.OutOfMemoryError)
                    and context.device.type == "cuda"
                ):
                    torch.cuda.empty_cache()
                inference_error = f"{type(error).__name__}: {error}"
        _raise_on_distributed_error(
            context,
            operation="validation",
            phase="inference",
            local_error=inference_error,
        )

    partial_dir: Path = output_dir / "validation_partials" / f"epoch_{epoch:03d}"
    partial_path: Path = partial_dir / f"rank_{context.rank:02d}.parquet"
    partial_error: str | None = None
    try:
        _atomic_write_parquet(partial_path, pa.Table.from_pylist(local_records))
    except Exception as error:  # noqa: BLE001 - synchronize rank-local failures.
        partial_error = f"{type(error).__name__}: {error}"
    _raise_on_distributed_error(
        context,
        operation="validation",
        phase="partial publication",
        local_error=partial_error,
    )
    totals: torch.Tensor = torch.tensor(
        [local_loss_sum, float(len(local_records))],
        dtype=torch.float64,
        device=context.device,
    )  # (2,)
    if context.distributed:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        dist.barrier()
    global_count: int = int(totals[1].item())
    if global_count != len(dataset):
        raise RuntimeError(
            f"validation coverage mismatch: expected {len(dataset)}, got {global_count}"
        )
    global_loss: float = float(totals[0].item()) / global_count
    result: ValidationResult | None = None
    consolidation_error: str | None = None
    if context.is_main:
        try:
            tables: list[pa.Table] = [
                pq.read_table(partial_dir / f"rank_{rank:02d}.parquet")
                for rank in range(context.world_size)
            ]
            combined: pa.Table = pa.concat_tables(tables, promote_options="default")
            if combined.num_rows != len(dataset):
                raise RuntimeError("consolidated validation row count mismatch")
            sample_ids: list[str] = combined.column("sample_id").to_pylist()
            if len(set(sample_ids)) != len(sample_ids):
                raise RuntimeError("validation sampler duplicated sample IDs")
            combined = combined.sort_by([("sample_id", "ascending")])
            records_path: Path = output_dir / f"validation_epoch_{epoch:03d}.parquet"
            _atomic_write_parquet(records_path, combined)
            logging_metrics: dict[str, ValidationMetricValue] = (
                validation_metrics_from_table(combined)
            )
            logging_metrics = _reconcile_validation_loss(
                logging_metrics,
                global_loss=global_loss,
                global_count=global_count,
            )
            macro_ap_value: ValidationMetricValue = logging_metrics["val/macro_ap"]
            if macro_ap_value is not None and not isinstance(
                macro_ap_value, (int, float)
            ):
                raise RuntimeError("validation macro AP is not numeric")
            macro_ap: float | None = (
                float(macro_ap_value) if macro_ap_value is not None else None
            )
            macro_ap_denominator_value: ValidationMetricValue = logging_metrics[
                "val/macro_ap_denominator"
            ]
            all_negative_value: ValidationMetricValue = logging_metrics[
                "val/all_negative_count"
            ]
            all_positive_value: ValidationMetricValue = logging_metrics[
                "val/all_positive_count"
            ]
            count_values: tuple[ValidationMetricValue, ...] = (
                macro_ap_denominator_value,
                all_negative_value,
                all_positive_value,
            )
            if any(
                not isinstance(value, int) or isinstance(value, bool)
                for value in count_values
            ):
                raise RuntimeError("validation aggregate counts are not integers")
            result = ValidationResult(
                loss=global_loss,
                sample_count=global_count,
                macro_ap=macro_ap,
                macro_ap_denominator=cast(int, macro_ap_denominator_value),
                all_negative_count=cast(int, all_negative_value),
                all_positive_count=cast(int, all_positive_value),
                records_path=records_path,
                logging_metrics=logging_metrics,
            )
        except Exception as error:  # noqa: BLE001 - synchronize rank-zero failure.
            consolidation_error = f"{type(error).__name__}: {error}"
    _raise_on_distributed_error(
        context,
        operation="validation",
        phase="rank-zero consolidation",
        local_error=consolidation_error,
    )
    if context.is_main:
        if result is None:
            raise AssertionError("successful validation consolidation lost its result")
        return result
    return ValidationResult(global_loss, global_count, None, 0, 0, 0, None, {})


def _training_batch_requests(
    windows: Sequence[Sequence[int]],
    *,
    counts: Sequence[int],
    microbatch_contract: MicrobatchContract,
    context: DistributedContext,
    start_window: int = 0,
) -> Iterator[_TrainingBatchRequest]:
    """Flatten update windows into an ordered stream of rank-local batches.

    Args:
        windows (Sequence[Sequence[int]]): Deterministic global update windows.
        counts (Sequence[int]): Patch count for every dataset index.
        microbatch_contract (MicrobatchContract): Physical-batch limits.
        context (DistributedContext): Rank topology.
        start_window (int): Zero-based first optimizer window to emit.

    Yields:
        _TrainingBatchRequest: One real or zero-loss execution batch.
    """
    if (
        isinstance(start_window, bool)
        or not isinstance(start_window, int)
        or not 0 <= start_window < len(windows)
    ):
        raise ValueError("start_window must name an unfinished optimizer window")
    for update_index, window in enumerate(
        windows[start_window:],
        start=start_window,
    ):
        chunks: tuple[_RankBatchChunk, ...] = _rank_window_chunks(
            window,
            counts=counts,
            microbatch_contract=microbatch_contract,
            context=context,
        )
        for chunk_index, chunk in enumerate(chunks):
            execution_indices: tuple[int, ...] = (
                chunk.real_indices
                if chunk.real_indices
                else (chunk.execution_padding_index,)
            )
            yield _TrainingBatchRequest(
                update_index=update_index,
                chunk_index=chunk_index,
                chunk_count=len(chunks),
                global_real_count=len(window),
                execution_indices=execution_indices,
                real_indices=chunk.real_indices,
            )


def _rank_window_chunks(
    window: Sequence[int],
    *,
    counts: Sequence[int],
    microbatch_contract: MicrobatchContract,
    context: DistributedContext,
) -> tuple[_RankBatchChunk, ...]:
    """Split one global update into calibrated bucket-local rank batches.

    A global update may mix the remainders from several patch-count buckets to
    preserve the fixed effective batch. Stable partitioning restores physical
    bucket homogeneity before each segment is rank-strided and microbatched.

    Args:
        window (Sequence[int]): One non-empty global optimizer-update window.
        counts (Sequence[int]): Patch count for every dataset index.
        microbatch_contract (MicrobatchContract): Calibrated bucket limits.
        context (DistributedContext): Rank topology.

    Returns:
        tuple[_RankBatchChunk, ...]: Ordered equal-collective-count chunks for
        this rank across every populated bucket segment.

    Raises:
        ValueError: The window is empty or a patch count violates the contract.
        IndexError: A window index is outside ``counts``.
    """
    if not window:
        raise ValueError("global update window cannot be empty")
    grouped: dict[int, list[int]] = {}
    for index in window:
        boundary: int = microbatch_contract.bucket_boundary_for_patch_count(
            counts[index]
        )
        grouped.setdefault(boundary, []).append(index)

    result: list[_RankBatchChunk] = []
    for boundary, segment_indices in grouped.items():
        segment: tuple[int, ...] = tuple(segment_indices)
        microbatch: int = microbatch_contract.bucket_microbatches[boundary]
        local_chunks: tuple[tuple[int, ...], ...] = rank_microbatches(
            segment,
            rank=context.rank,
            world_size=context.world_size,
            microbatch=microbatch,
        )
        for local_indices in local_chunks:
            result.append(
                _RankBatchChunk(
                    real_indices=local_indices,
                    execution_padding_index=segment[0],
                )
            )
    return tuple(result)


def _build_indexed_batch(
    request: _TrainingBatchRequest | tuple[int, ...],
    *,
    dataset: ArrowRouteDataset,
    factory: BatchFactory,
) -> CollatedBatch:
    """Materialize one indexed request wholly on the prefetch worker.

    Args:
        request (_TrainingBatchRequest | tuple[int, ...]): Dataset indices.
        dataset (ArrowRouteDataset): Route-backed sample source.
        factory (BatchFactory): Stage-specific host builder.

    Returns:
        CollatedBatch: Materialized CPU batch.
    """
    indices: tuple[int, ...] = (
        request.execution_indices
        if isinstance(request, _TrainingBatchRequest)
        else request
    )
    samples: list[RouteSample] = [dataset[index] for index in indices]
    return factory.build(samples)


def deterministic_pilot_indices(
    patch_counts: Sequence[int],
    *,
    route: BackboneRoute,
    selected_patch_cap: int,
    rank: int,
    world_size: int,
    count: int,
    seed: int,
) -> tuple[tuple[int, ...], ...]:
    """Return a stable rank-strided stream of microbatch-one pilot requests.

    Patch32 samples are uniformly shuffled.  NaFlex samples are shuffled
    independently inside the production patch-count buckets and selected in
    round-robin bucket order.  This avoids benchmarking a contiguous run of a
    sample-ID-sorted Arrow table and deliberately exercises varied cache shards
    and NaFlex tensor sizes.  Rank striding partitions one shared global draw.

    Args:
        patch_counts (Sequence[int]): Positive patch count per effective sample.
        route (BackboneRoute): Fixed- or variable-resolution route.
        selected_patch_cap (int): Published NaFlex cap.
        rank (int): Current global rank.
        world_size (int): Number of ranks.
        count (int): Physical batches requested for this rank.
        seed (int): Fixed paired experiment seed.

    Returns:
        tuple[tuple[int, ...], ...]: Singleton dataset-index requests.

    Raises:
        ValueError: Topology, count, or dataset size is invalid.
    """
    dataset_size: int = len(patch_counts)
    if dataset_size <= 0 or count <= 0:
        raise ValueError("pilot dataset size and request count must be positive")
    if world_size <= 0 or rank < 0 or rank >= world_size:
        raise ValueError("invalid pilot rank topology")
    if any(patch_count <= 0 for patch_count in patch_counts):
        raise ValueError("pilot patch counts must be positive")
    total_count: int = count * world_size
    if dataset_size < total_count:
        raise ValueError(
            "pilot dataset must contain at least one distinct sample per request"
        )
    boundaries: tuple[int, ...] = (
        (cast(int, route.fixed_patch_count),)
        if route.fixed_patch_count is not None
        else bucket_boundaries(selected_patch_cap)
    )
    bucket_indices: dict[int, list[int]] = {boundary: [] for boundary in boundaries}
    for index, patch_count in enumerate(patch_counts):
        for boundary in boundaries:
            if patch_count <= boundary:
                bucket_indices[boundary].append(index)
                break
        else:
            raise ValueError(
                f"pilot patch count {patch_count} exceeds selected cap "
                f"{selected_patch_cap}"
            )
    populated: list[int] = [
        boundary for boundary in boundaries if bucket_indices[boundary]
    ]
    for boundary in populated:
        generator: random.Random = random.Random(
            f"{seed}:input-pilot:{route.value}:bucket:{boundary}"
        )
        generator.shuffle(bucket_indices[boundary])
    bucket_order: list[int] = list(populated)
    random.Random(f"{seed}:input-pilot:bucket-order").shuffle(bucket_order)
    cursors: dict[int, int] = {boundary: 0 for boundary in bucket_order}
    selected: list[int] = []
    while len(selected) < total_count:
        made_progress: bool = False
        for boundary in bucket_order:
            cursor: int = cursors[boundary]
            candidates: list[int] = bucket_indices[boundary]
            if cursor >= len(candidates):
                continue
            selected.append(candidates[cursor])
            cursors[boundary] = cursor + 1
            made_progress = True
            if len(selected) == total_count:
                break
        if not made_progress:
            raise RuntimeError("pilot stratified selection exhausted unexpectedly")
    return tuple((selected[step * world_size + rank],) for step in range(count))


def summarize_input_pipeline_pilot(
    *,
    warmup_steps: int,
    measured_steps: int,
    raw_build_seconds: Sequence[float],
    exposed_wait_seconds: Sequence[float],
    wall_seconds: Sequence[float],
    wait_fraction_limit: float = 0.10,
) -> InputPipelinePilotResult:
    """Aggregate per-rank pilot timings and apply the hard wait threshold.

    Args:
        warmup_steps (int): Unmeasured batches per rank.
        measured_steps (int): Timed batches per rank.
        raw_build_seconds (Sequence[float]): Worker build totals by rank.
        exposed_wait_seconds (Sequence[float]): Consumer wait totals by rank.
        wall_seconds (Sequence[float]): Complete measured wall totals by rank.
        wait_fraction_limit (float): Inclusive maximum exposed-wait fraction.

    Returns:
        InputPipelinePilotResult: Mean/worst diagnostics and pass status.

    Raises:
        ValueError: Counts, vectors, timings, or limit are invalid.
    """
    if warmup_steps < 0 or measured_steps <= 0:
        raise ValueError("pilot warmup must be non-negative and measurement positive")
    rank_count: int = len(wall_seconds)
    if rank_count == 0 or len(raw_build_seconds) != rank_count:
        raise ValueError("pilot timing vectors must be non-empty and equally sized")
    if len(exposed_wait_seconds) != rank_count:
        raise ValueError("pilot timing vectors must be equally sized")
    if not 0.0 < wait_fraction_limit < 1.0:
        raise ValueError("pilot wait-fraction limit must be in (0, 1)")
    if any(value <= 0.0 or not math.isfinite(value) for value in wall_seconds):
        raise ValueError("pilot wall times must be finite and positive")
    if any(
        value < 0.0 or not math.isfinite(value)
        for value in (*raw_build_seconds, *exposed_wait_seconds)
    ):
        raise ValueError("pilot build/wait times must be finite and non-negative")
    raw_fractions: tuple[float, ...] = tuple(
        raw / wall for raw, wall in zip(raw_build_seconds, wall_seconds, strict=True)
    )
    wait_fractions: tuple[float, ...] = tuple(
        wait / wall
        for wait, wall in zip(exposed_wait_seconds, wall_seconds, strict=True)
    )
    mean_raw: float = sum(raw_fractions) / rank_count
    mean_wait: float = sum(wait_fractions) / rank_count
    max_raw: float = max(raw_fractions)
    max_wait: float = max(wait_fractions)
    seconds_per_step: tuple[float, ...] = tuple(
        wall / measured_steps for wall in wall_seconds
    )
    return InputPipelinePilotResult(
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
        wait_fraction_limit=wait_fraction_limit,
        rank_raw_build_fractions=raw_fractions,
        rank_exposed_wait_fractions=wait_fractions,
        rank_wall_seconds=tuple(wall_seconds),
        mean_raw_build_fraction=mean_raw,
        max_raw_build_fraction=max_raw,
        mean_exposed_wait_fraction=mean_wait,
        max_exposed_wait_fraction=max_wait,
        mean_seconds_per_step=sum(seconds_per_step) / rank_count,
        max_seconds_per_step=max(seconds_per_step),
        passed=mean_wait <= wait_fraction_limit,
    )


def _raise_on_distributed_pilot_error(
    context: DistributedContext,
    *,
    phase: str,
    local_error: str | None,
) -> None:
    """Raise the same pilot error on every rank before the next DDP collective.

    Rank-local cache or input failures must not let healthy peers enter a DDP
    forward/backward and wait forever.  Every rank reports readiness through a
    small collective first; details are gathered only on failure.

    Args:
        context (DistributedContext): Active four-rank CUDA topology.
        phase (str): Short failing phase label.
        local_error (str | None): Current-rank failure, if any.

    Returns:
        None.

    Raises:
        RuntimeError: At least one rank reported a failure.
    """
    _raise_on_distributed_error(
        context,
        operation="input-pipeline pilot",
        phase=phase,
        local_error=local_error,
    )


def train_epoch(
    module: nn.Module,
    *,
    raw_module: StageModule,
    stage: Stage,
    route: BackboneRoute,
    dataset: ArrowRouteDataset,
    factory: BatchFactory,
    microbatch_contract: MicrobatchContract,
    optimizer_bundle: OptimizerBundle,
    pos_weight: float,
    context: DistributedContext,
    config: TrainingConfig,
    epoch: int,
    completed_updates_before_epoch: int,
    total_planned_updates: int,
    start_window: int = 0,
    prefix_metrics: PartialEpochMetrics | None = None,
    optimizer_window_callback: OptimizerWindowCallback | None = None,
    opening_input_wait_batches: int = 16,
    opening_input_wait_callback: OpeningInputWaitCallback | None = None,
) -> EpochResult:
    """Train one deterministic logical epoch with exact DDP sample weighting.

    Args:
        module (nn.Module): Stage module, DDP-wrapped in production.
        raw_module (StageModule): Unwrapped module for clipping/checkpointing.
        stage (Stage): Active stage.
        route (BackboneRoute): Fixed or variable patch geometry.
        dataset (ArrowRouteDataset): Effective repeated training stream.
        factory (BatchFactory): Training input builder.
        microbatch_contract (MicrobatchContract): Measured physical limits.
        optimizer_bundle (OptimizerBundle): Fresh/resumed stage optimizer/schedule.
        pos_weight (float): Fixed route class weight.
        context (DistributedContext): DDP topology.
        config (TrainingConfig): Fixed optimization contract.
        epoch (int): One-based logical epoch.
        completed_updates_before_epoch (int): Progress offset.
        total_planned_updates (int): Configured training-horizon denominator.
        start_window (int): Zero-based first unfinished optimizer window. Nonzero
            values are valid only with an authenticated ``prefix_metrics``.
        prefix_metrics (PartialEpochMetrics | None): Calling rank's exact metric
            prefix through ``start_window`` when resuming intra-epoch.
        optimizer_window_callback (OptimizerWindowCallback | None): Optional
            callback after each complete optimizer/scheduler update and
            gradient clear. It receives the next absolute window and current
            exact rank-local metric prefix.
        opening_input_wait_batches (int): Number of post-cold-start physical
            batches in the optional current-allocation measurement.
        opening_input_wait_callback (OpeningInputWaitCallback | None): Optional
            one-shot callback receiving bounded rank-local input timing. A
            completed external artifact disables measurement by omitting it.
            Every rank invokes it at the same physical-batch boundary.

    Returns:
        EpochResult: Global loss, throughput, and input-wait diagnostics.
    """
    module.train()
    counts: Sequence[int] = effective_patch_counts(dataset)
    windows: tuple[tuple[int, ...], ...] = epoch_update_windows(
        counts,
        route=route,
        selected_patch_cap=microbatch_contract.selected_patch_cap,
        effective_batch=config.effective_batch,
        seed=config.seed,
        epoch=epoch,
    )
    if (
        isinstance(start_window, bool)
        or not isinstance(start_window, int)
        or not 0 <= start_window < len(windows)
    ):
        raise ValueError("start_window must name an unfinished optimizer window")
    if start_window > 0 and prefix_metrics is None:
        raise ValueError("a resumed epoch requires authenticated prefix metrics")
    metric_prefix: PartialEpochMetrics = prefix_metrics or PartialEpochMetrics()
    if start_window == 0 and metric_prefix != PartialEpochMetrics():
        raise ValueError("a fresh epoch cannot start with non-empty prefix metrics")
    if opening_input_wait_callback is not None and (
        isinstance(opening_input_wait_batches, bool)
        or not isinstance(opening_input_wait_batches, int)
        or opening_input_wait_batches <= 0
    ):
        raise ValueError("opening input-wait batch count must be positive")
    started: float = time.perf_counter()
    callback_seconds: float = 0.0
    opening_started: float | None = None
    opening_callback_seconds_at_start: float = 0.0
    opening_measured_batches: int = 0
    opening_build_seconds: float = 0.0
    opening_wait_seconds: float = 0.0
    input_build_seconds: float = metric_prefix.input_build_seconds
    input_wait_seconds: float = metric_prefix.input_wait_seconds
    input_cold_start_wait_seconds: float = metric_prefix.input_cold_start_wait_seconds
    steady_started: float | None = started if start_window > 0 else None
    local_maximum_gradient_norm: float = metric_prefix.maximum_gradient_norm
    local_loss_sum: float = metric_prefix.loss_numerator
    local_sample_count: int = metric_prefix.sample_count
    requests: Iterator[_TrainingBatchRequest] = _training_batch_requests(
        windows,
        counts=counts,
        microbatch_contract=microbatch_contract,
        context=context,
        start_window=start_window,
    )
    request_count: int = sum(
        len(
            _rank_window_chunks(
                window,
                counts=counts,
                microbatch_contract=microbatch_contract,
                context=context,
            )
        )
        for window in windows[start_window:]
    )

    def current_prefix(now: float) -> PartialEpochMetrics:
        """Snapshot exact rank-local aggregates excluding callback I/O time.

        Args:
            now (float): Current monotonic timestamp.

        Returns:
            PartialEpochMetrics: Prefix through the latest completed window.
        """
        if steady_started is None:
            raise RuntimeError("training prefix has no steady-state start")
        segment_elapsed: float = now - started - callback_seconds
        segment_steady: float = now - steady_started - callback_seconds
        return PartialEpochMetrics(
            loss_numerator=local_loss_sum,
            sample_count=local_sample_count,
            maximum_gradient_norm=local_maximum_gradient_norm,
            input_build_seconds=input_build_seconds,
            input_wait_seconds=input_wait_seconds,
            input_cold_start_wait_seconds=input_cold_start_wait_seconds,
            elapsed_seconds=metric_prefix.elapsed_seconds + segment_elapsed,
            steady_seconds=metric_prefix.steady_seconds + segment_steady,
        )

    def build_host_batch(request: _TrainingBatchRequest) -> CollatedBatch:
        """Build one indexed training batch on the bounded worker.

        Args:
            request (_TrainingBatchRequest): Deterministic execution request.

        Returns:
            CollatedBatch: Materialized CPU batch.
        """
        return _build_indexed_batch(request, dataset=dataset, factory=factory)

    with OneBatchPrefetcher(requests, build_host_batch) as prefetched_batches:
        for request_number in range(request_count):
            if opening_input_wait_callback is not None and request_number == 1:
                opening_started = time.perf_counter()
                opening_callback_seconds_at_start = callback_seconds
            prefetched: PrefetchedItem[_TrainingBatchRequest, CollatedBatch] | None = (
                None
            )
            batch: CollatedBatch | None = None
            prepare_error: str | None = None
            try:
                prefetched = next(prefetched_batches)
                batch = _move_batch(prefetched.value, context.device)
            except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                if (
                    isinstance(error, torch.OutOfMemoryError)
                    and context.device.type == "cuda"
                ):
                    torch.cuda.empty_cache()
                prepare_error = f"{type(error).__name__}: {error}"
            _raise_on_distributed_error(
                context,
                operation="training",
                phase="batch preparation",
                local_error=prepare_error,
            )
            if prefetched is None or batch is None:
                raise AssertionError("successful training build lost its batch")
            request: _TrainingBatchRequest = prefetched.request
            if request.chunk_index == 0:
                optimizer_bundle.optimizer.zero_grad(set_to_none=True)
            input_build_seconds += prefetched.raw_build_seconds
            if request.update_index == 0 and request.chunk_index == 0:
                input_cold_start_wait_seconds = prefetched.exposed_wait_seconds
                steady_started = time.perf_counter()
            else:
                input_wait_seconds += prefetched.exposed_wait_seconds
            opening_measuring: bool = (
                opening_input_wait_callback is not None
                and 0 < request_number <= opening_input_wait_batches
            )
            if opening_measuring:
                opening_build_seconds += prefetched.raw_build_seconds
                opening_wait_seconds += prefetched.exposed_wait_seconds
            real: bool = bool(request.real_indices)
            synchronizing: bool = request.chunk_index == request.chunk_count - 1
            sync_context: ContextManager[object] = (
                nullcontext()
                if synchronizing or not isinstance(module, DistributedDataParallel)
                else cast(DistributedDataParallel, module).no_sync()
            )
            sample_losses: torch.Tensor | None = None  # (B,) or None
            backward_loss: torch.Tensor | None = None  # () or None
            real_loss_sum: float = 0.0
            forward_error: str | None = None
            try:
                with (
                    sync_context,
                    torch.autocast(
                        device_type=context.device.type,
                        dtype=torch.bfloat16,
                        enabled=context.device.type == "cuda",
                    ),
                ):
                    logits: torch.Tensor = _forward_stage(
                        module, stage, batch
                    )  # (B, P)
                    sample_losses = masked_bce_per_sample(
                        logits,
                        batch.labels,
                        batch.patch_attention_mask,
                        pos_weight=pos_weight,
                    )  # (B,)
                    weighted_losses: torch.Tensor = (
                        sample_losses if real else sample_losses * 0.0
                    )  # (B,)
                    backward_loss = ddp_sample_mean_loss(
                        weighted_losses,
                        global_real_count=request.global_real_count,
                        world_size=context.world_size,
                    )
                    losses_are_finite: torch.Tensor = torch.logical_and(
                        torch.isfinite(sample_losses).all(),
                        torch.isfinite(backward_loss),
                    )  # ()
                    if not bool(losses_are_finite.item()):
                        raise FloatingPointError("non-finite training loss")
                if real:
                    real_loss_sum = float(sample_losses.detach().sum().item())
            except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                if (
                    isinstance(error, torch.OutOfMemoryError)
                    and context.device.type == "cuda"
                ):
                    torch.cuda.empty_cache()
                forward_error = f"{type(error).__name__}: {error}"
            # A healthy peer must not enter the DDP gradient collective while a
            # rank that failed in forward/loss construction is already unwinding.
            _raise_on_distributed_error(
                context,
                operation="training",
                phase="forward/loss",
                local_error=forward_error,
            )
            if sample_losses is None or backward_loss is None:
                raise AssertionError("successful training forward lost its loss")
            # Do not wrap DDP backward in a second synchronized error boundary:
            # reducer collectives are already in flight.  A rank-local failure
            # must tear down the allocation; requeue resumes from the latest
            # atomically published epoch checkpoint.
            backward_loss.backward()
            if real:
                local_loss_sum += real_loss_sum
                local_sample_count += len(request.real_indices)
            if synchronizing:
                gradient_error: str | None = None
                try:
                    gradient_norm: torch.Tensor = torch.nn.utils.clip_grad_norm_(
                        raw_module.parameters(),
                        config.gradient_clip_norm,
                        error_if_nonfinite=True,
                    )
                    local_maximum_gradient_norm = max(
                        local_maximum_gradient_norm,
                        float(gradient_norm.detach().item()),
                    )
                except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                    if (
                        isinstance(error, torch.OutOfMemoryError)
                        and context.device.type == "cuda"
                    ):
                        torch.cuda.empty_cache()
                    gradient_error = f"{type(error).__name__}: {error}"
                # Every rank must accept its clipped gradients before any rank
                # mutates model or optimizer state.  In particular, a non-finite
                # norm on one worker must stop healthy peers before their step.
                _raise_on_distributed_error(
                    context,
                    operation="training",
                    phase="gradient clipping",
                    local_error=gradient_error,
                )

                post_backward_error: str | None = None
                try:
                    optimizer_bundle.optimizer.step()
                    optimizer_bundle.scheduler.step()
                    # A partial checkpoint must never contain accumulated
                    # gradients. Clear them before exposing the completed
                    # optimizer-window boundary to orchestration.
                    if optimizer_window_callback is not None:
                        optimizer_bundle.optimizer.zero_grad(set_to_none=True)
                    if context.is_main:
                        completed: int = (
                            completed_updates_before_epoch + request.update_index + 1
                        )
                        report(
                            100.0 * completed / total_planned_updates,
                            progress_total=(completed, total_planned_updates),
                        )
                except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                    if (
                        isinstance(error, torch.OutOfMemoryError)
                        and context.device.type == "cuda"
                    ):
                        torch.cuda.empty_cache()
                    post_backward_error = f"{type(error).__name__}: {error}"
                # Backward has completed on every healthy rank before this
                # boundary, so rank-local clipping, optimizer, scheduler, or
                # progress failures cannot collide with gradient collectives.
                _raise_on_distributed_error(
                    context,
                    operation="training",
                    phase="post-backward update",
                    local_error=post_backward_error,
                )
                if optimizer_window_callback is not None:
                    callback_started: float = time.perf_counter()
                    optimizer_window_callback(
                        request.update_index + 1,
                        current_prefix(callback_started),
                    )
                    callback_seconds += time.perf_counter() - callback_started
            if opening_measuring:
                opening_measured_batches += 1
                if opening_measured_batches == opening_input_wait_batches:
                    if opening_started is None or opening_input_wait_callback is None:
                        raise AssertionError(
                            "opening input-wait measurement lost state"
                        )
                    measurement_finished: float = time.perf_counter()
                    opening_wall_seconds: float = (
                        measurement_finished
                        - opening_started
                        - (callback_seconds - opening_callback_seconds_at_start)
                    )
                    opening_result: OpeningInputWaitResult = OpeningInputWaitResult(
                        measured_physical_batches=opening_measured_batches,
                        input_build_seconds=opening_build_seconds,
                        input_wait_seconds=opening_wait_seconds,
                        wall_seconds=opening_wall_seconds,
                        input_wait_fraction=opening_wait_seconds / opening_wall_seconds,
                    )
                    opening_callback_started: float = time.perf_counter()
                    opening_callback_error: str | None = None
                    try:
                        opening_input_wait_callback(opening_result)
                    except Exception as error:  # noqa: BLE001 - sync rank failures.
                        opening_callback_error = f"{type(error).__name__}: {error}"
                    _raise_on_distributed_error(
                        context,
                        operation="opening input-wait measurement",
                        phase="artifact callback",
                        local_error=opening_callback_error,
                    )
                    callback_seconds += time.perf_counter() - opening_callback_started
    finished: float = time.perf_counter()
    elapsed: float = (
        metric_prefix.elapsed_seconds + finished - started - callback_seconds
    )
    if steady_started is None:
        raise RuntimeError("training epoch executed no physical batches")
    steady_elapsed: float = (
        metric_prefix.steady_seconds + finished - steady_started - callback_seconds
    )
    aggregate: torch.Tensor = torch.tensor(
        [
            local_loss_sum,
            float(local_sample_count),
            input_build_seconds,
            input_wait_seconds,
            elapsed,
            input_cold_start_wait_seconds,
            steady_elapsed,
        ],
        dtype=torch.float64,
        device=context.device,
    )  # (7,)
    maximum_elapsed: torch.Tensor = torch.tensor(
        elapsed,
        dtype=torch.float64,
        device=context.device,
    )  # ()
    maximum_gradient_norm: torch.Tensor = torch.tensor(
        local_maximum_gradient_norm,
        dtype=torch.float64,
        device=context.device,
    )  # ()
    if context.distributed:
        dist.all_reduce(aggregate, op=dist.ReduceOp.SUM)
        dist.all_reduce(maximum_elapsed, op=dist.ReduceOp.MAX)
        dist.all_reduce(maximum_gradient_norm, op=dist.ReduceOp.MAX)
    global_samples: int = int(aggregate[1].item())
    if global_samples != len(dataset):
        raise RuntimeError(
            f"training epoch coverage mismatch: expected {len(dataset)}, got {global_samples}"
        )
    all_rank_wall_seconds: float = float(aggregate[4].item())
    if all_rank_wall_seconds <= 0.0:
        raise RuntimeError("training epoch measured non-positive all-rank wall time")
    all_rank_steady_seconds: float = float(aggregate[6].item())
    if all_rank_steady_seconds <= 0.0:
        raise RuntimeError("training epoch measured non-positive steady-state time")
    return EpochResult(
        loss=float(aggregate[0].item()) / global_samples,
        samples=global_samples,
        updates=len(windows),
        input_build_fraction=float(aggregate[2].item()) / all_rank_wall_seconds,
        input_wait_fraction=float(aggregate[3].item()) / all_rank_steady_seconds,
        input_cold_start_wait_fraction=(
            float(aggregate[5].item()) / all_rank_wall_seconds
        ),
        input_timing_seconds=all_rank_steady_seconds,
        input_prefetch_depth=INPUT_PREFETCH_DEPTH,
        live_image_workers=(
            0 if stage is Stage.HEAD else LIVE_IMAGE_PREPROCESS_WORKERS
        ),
        maximum_gradient_norm=float(maximum_gradient_norm.item()),
        seconds=float(maximum_elapsed.item()),
    )


def run_input_pipeline_pilot(
    module: nn.Module,
    *,
    raw_module: StageModule,
    route: BackboneRoute,
    dataset: ArrowRouteDataset,
    factory: BatchFactory,
    pos_weight: float,
    context: DistributedContext,
    config: TrainingConfig,
    selected_patch_cap: int,
    warmup_steps: int = 4,
    measured_steps: int = 16,
    wait_fraction_limit: float = 0.10,
    required_world_size: int = 4,
) -> InputPipelinePilotResult:
    """Measure Stage-1 host-batch overlap under the production composition.

    Every rank consumes the same number of deterministic microbatch-one
    requests.  Four warmup steps prime model kernels and the one-batch worker;
    measured steps then include a synchronized DDP forward, backward, clip,
    and AdamW update while exactly one successor builds on the host.

    Args:
        module (nn.Module): Stage-1 module, DDP-wrapped in production.
        raw_module (StageModule): Unwrapped Stage-1 composition.
        route (BackboneRoute): Route being gated.
        dataset (ArrowRouteDataset): Effective training sample stream.
        factory (BatchFactory): Cache-backed Stage-1 host builder.
        pos_weight (float): Fixed route BCE positive weight.
        context (DistributedContext): CUDA rank topology.
        config (TrainingConfig): Production optimizer policy and seed.
        selected_patch_cap (int): Exact cap represented by the M4.0 corpus.
        warmup_steps (int): Unmeasured physical batches per rank.
        measured_steps (int): Timed physical batches per rank.
        wait_fraction_limit (float): Inclusive exposed-wait threshold.
        required_world_size (int): Exact topology required by this pilot. The
            legacy production gate defaults to four; opt-in positional pilots
            pass one and treat timing as diagnostic.

    Returns:
        InputPipelinePilotResult: Aggregated raw-build and exposed-wait ratios.

    Raises:
        RuntimeError: The pilot does not match the requested CUDA topology or
            produces a non-finite loss.
        ValueError: Warmup or measured-step counts are invalid.
    """
    if (
        isinstance(required_world_size, bool)
        or not isinstance(required_world_size, int)
        or required_world_size <= 0
    ):
        raise ValueError("required pilot world size must be positive")
    expected_distributed: bool = required_world_size > 1
    if (
        context.distributed != expected_distributed
        or context.world_size != required_world_size
        or context.device.type != "cuda"
    ):
        raise RuntimeError(
            f"input-pipeline pilot requires {required_world_size} CUDA rank(s)"
        )
    if warmup_steps < 0 or measured_steps <= 0:
        raise ValueError("pilot warmup must be non-negative and measurement positive")
    request_count: int = warmup_steps + measured_steps
    patch_counts: Sequence[int] = effective_patch_counts(dataset)
    requests: tuple[tuple[int, ...], ...] = deterministic_pilot_indices(
        patch_counts,
        route=route,
        selected_patch_cap=selected_patch_cap,
        rank=context.rank,
        world_size=context.world_size,
        count=request_count,
        seed=config.seed,
    )

    def build_host_batch(indices: tuple[int, ...]) -> CollatedBatch:
        """Build one cache-backed pilot request on the bounded worker.

        Args:
            indices (tuple[int, ...]): Singleton effective-sample index.

        Returns:
            CollatedBatch: Materialized Stage-1 CPU batch.
        """
        return _build_indexed_batch(indices, dataset=dataset, factory=factory)

    optimizer_bundle: OptimizerBundle = build_optimizer(
        raw_module,
        stage=Stage.HEAD,
        planned_updates=request_count,
        config=config,
    )
    module.train()
    measured_raw_seconds: float = 0.0
    measured_wait_seconds: float = 0.0
    measured_started: float | None = None
    with OneBatchPrefetcher(requests, build_host_batch) as prefetched_batches:
        for step in range(request_count):
            if step == warmup_steps:
                torch.cuda.synchronize(context.device)
                measured_started = time.perf_counter()
            prefetched: PrefetchedItem[tuple[int, ...], CollatedBatch] | None = None
            batch: CollatedBatch | None = None
            build_error: str | None = None
            try:
                prefetched = next(prefetched_batches)
                batch = _move_batch(prefetched.value, context.device)
            except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                if isinstance(error, torch.OutOfMemoryError):
                    torch.cuda.empty_cache()
                build_error = f"{type(error).__name__}: {error}"
            _raise_on_distributed_pilot_error(
                context,
                phase="batch-build",
                local_error=build_error,
            )
            if prefetched is None or batch is None:
                raise AssertionError("successful pilot build lost its batch")
            if step >= warmup_steps:
                measured_raw_seconds += prefetched.raw_build_seconds
                measured_wait_seconds += prefetched.exposed_wait_seconds
            optimizer_bundle.optimizer.zero_grad(set_to_none=True)
            loss: torch.Tensor | None = None
            forward_error: str | None = None
            try:
                with torch.autocast(
                    device_type=context.device.type,
                    dtype=torch.bfloat16,
                    enabled=True,
                ):
                    logits: torch.Tensor = _forward_stage(
                        module, Stage.HEAD, batch
                    )  # (1, P)
                    sample_losses: torch.Tensor = masked_bce_per_sample(
                        logits,
                        batch.labels,
                        batch.patch_attention_mask,
                        pos_weight=pos_weight,
                    )  # (1,)
                    loss = ddp_sample_mean_loss(
                        sample_losses,
                        global_real_count=context.world_size,
                        world_size=context.world_size,
                    )
                if not bool(torch.isfinite(loss).item()):
                    forward_error = "non-finite loss"
            except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                if isinstance(error, torch.OutOfMemoryError):
                    torch.cuda.empty_cache()
                forward_error = f"{type(error).__name__}: {error}"
            _raise_on_distributed_pilot_error(
                context,
                phase="forward",
                local_error=forward_error,
            )
            if loss is None:
                raise AssertionError("successful pilot forward lost its loss")
            # As in production training, a new collective cannot safely report
            # an exception while peer ranks may remain inside DDP reduction.
            # Let torchrun terminate the allocation instead of risking deadlock.
            loss.backward()
            post_backward_error: str | None = None
            try:
                torch.nn.utils.clip_grad_norm_(
                    raw_module.parameters(), config.gradient_clip_norm
                )
                optimizer_bundle.optimizer.step()
                optimizer_bundle.scheduler.step()
                if context.is_main:
                    report(
                        100.0 * (step + 1) / request_count,
                        progress_total=(step + 1, request_count),
                    )
            except Exception as error:  # noqa: BLE001 - synchronize rank failures.
                if isinstance(error, torch.OutOfMemoryError):
                    torch.cuda.empty_cache()
                post_backward_error = f"{type(error).__name__}: {error}"
            _raise_on_distributed_pilot_error(
                context,
                phase="post-backward-update",
                local_error=post_backward_error,
            )
    torch.cuda.synchronize(context.device)
    if measured_started is None:
        raise RuntimeError("input-pipeline pilot never entered its measured phase")
    measured_wall_seconds: float = time.perf_counter() - measured_started
    local_timings: torch.Tensor = torch.tensor(
        [measured_raw_seconds, measured_wait_seconds, measured_wall_seconds],
        device=context.device,
        dtype=torch.float64,
    )  # (3,)
    gathered: list[torch.Tensor]
    if context.distributed:
        gathered = [
            torch.empty_like(local_timings) for _rank in range(context.world_size)
        ]
        dist.all_gather(gathered, local_timings)
    else:
        gathered = [local_timings]
    raw_by_rank: tuple[float, ...] = tuple(float(item[0].item()) for item in gathered)
    wait_by_rank: tuple[float, ...] = tuple(float(item[1].item()) for item in gathered)
    wall_by_rank: tuple[float, ...] = tuple(float(item[2].item()) for item in gathered)
    return summarize_input_pipeline_pilot(
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
        raw_build_seconds=raw_by_rank,
        exposed_wait_seconds=wait_by_rank,
        wall_seconds=wall_by_rank,
        wait_fraction_limit=wait_fraction_limit,
    )


def _clear_calibration_trial_state(
    module: StageModule,
    *,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    release_cuda_cache: bool,
) -> None:
    """Drop candidate gradients and optionally release failed CUDA allocations.

    Args:
        module (StageModule): Calibrated module whose gradients must be cleared.
        optimizer (torch.optim.Optimizer | None): Candidate-local optimizer.
        device (torch.device): Rank-local execution device.
        release_cuda_cache (bool): Whether to release unused cached CUDA blocks.

    Returns:
        None.
    """
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    # Clear through the module as well: an OOM may happen before an optimizer
    # has seen every parameter, while stale ``.grad`` tensors still hold HBM.
    module.zero_grad(set_to_none=True)
    if release_cuda_cache and device.type == "cuda":
        torch.cuda.empty_cache()


def _is_cuda_allocator_oom(error: RuntimeError) -> bool:
    """Return whether a legacy RuntimeError is an explicit CUDA OOM.

    Modern PyTorch raises :class:`torch.OutOfMemoryError`, but a few allocator
    paths still surface a plain ``RuntimeError``.  Keep this allow-list narrow
    so shape, API, and kernel failures abort calibration instead of silently
    selecting a smaller batch.

    Args:
        error (RuntimeError): Runtime failure raised by a smoke attempt.

    Returns:
        bool: True only for an explicitly recognized CUDA OOM message.
    """
    message: str = str(error).lower()
    return "cuda out of memory" in message or "cuda error: out of memory" in message


def _classify_calibration_error(error: Exception) -> tuple[int, str]:
    """Classify a calibration exception without hiding model or data bugs.

    Args:
        error (Exception): Rank-local exception from one smoke attempt.

    Returns:
        tuple[int, str]: Status zero for an explicit CUDA OOM, otherwise status
        minus one, plus a concise diagnostic.
    """
    if isinstance(error, torch.OutOfMemoryError):
        return 0, f"cuda_oom: {error}"
    if isinstance(error, RuntimeError) and _is_cuda_allocator_oom(error):
        return 0, f"cuda_allocator_oom: {error}"
    return -1, f"{type(error).__name__}: {error}"


def _log_production_certification_failure(
    logger: logging.Logger,
    *,
    marker: str,
    rank: int,
    detail: str,
) -> None:
    """Synchronously expose a rank-local certification failure to its supervisor.

    A peer may still be blocked in a DDP collective, so the later status
    reduction is not guaranteed to complete.  Flushing the marker first lets
    the bounded supervisor timeout identify CUDA OOM, terminate the child, and
    retry a smaller microbatch rather than misclassifying the hang.

    Args:
        logger (logging.Logger): Rank-local file-backed logger.
        marker (str): Exact machine-readable failure-class prefix.
        rank (int): Distributed rank that observed the failure.
        detail (str): Machine classification from calibration error handling.

    Returns:
        None.
    """
    message: str = f"{marker} rank={rank} detail={detail}"
    # ``setup_logger`` is intentionally file-only, while the external
    # certification supervisor captures the child process's stderr. Publish
    # there directly before touching a logger or entering another collective.
    sys.stderr.write(f"{message}\n")
    sys.stderr.flush()
    logger.error("%s", message)
    # Flush both direct and propagated handlers. Logging's ordinary emit path
    # usually flushes stream handlers, but the explicit walk is the durability
    # boundary relied upon by the external timeout supervisor.
    current: logging.Logger | None = logger
    flushed: set[int] = set()
    while current is not None:
        handler: logging.Handler
        for handler in current.handlers:
            identity: int = id(handler)
            if identity not in flushed:
                handler.flush()
                flushed.add(identity)
        current = current.parent if current.propagate else None


# Callback contract for one cap and its largest eligible actual sample.
MaxShapeTrial = Callable[[int, int], MaxShapeObservation]


def select_naflex_max_shape(
    *,
    patch_counts: Sequence[int],
    requested_patch_cap: int,
    trial: MaxShapeTrial,
) -> MaxShapeFeasibilityResult:
    """Test the exact cap represented by the currently published corpus.

    A lower cap changes M4.0 view geometry and labels, so it cannot be inferred
    by choosing a naturally smaller row from the current corpus.  On failure,
    callers must regenerate M4.0 at the next approved cap and invoke this gate
    again.  The trial owns runtime error classification; unexpected shape/API/
    kernel errors propagate immediately.

    Args:
        patch_counts (Sequence[int]): Actual effective-sample patch counts.
        requested_patch_cap (int): Initial production cap.
        trial (MaxShapeTrial): One microbatch-one production-composition trial.

    Returns:
        MaxShapeFeasibilityResult: Exact-cap outcome and one observation.

    Raises:
        ValueError: Counts, cap, or a returned observation is invalid.
        RuntimeError: ``trial`` raises an unexpected runtime failure.
    """
    if requested_patch_cap <= 0:
        raise ValueError("requested max-shape patch cap must be positive")
    if not patch_counts or any(count <= 0 for count in patch_counts):
        raise ValueError("max-shape patch counts must be non-empty and positive")
    largest_actual: int = max(patch_counts)
    if largest_actual > requested_patch_cap:
        raise ValueError(
            "published NaFlex sample exceeds requested max-shape cap: "
            f"{largest_actual} > {requested_patch_cap}"
        )
    representative_patch_count: int = largest_actual
    observation: MaxShapeObservation = trial(
        requested_patch_cap,
        representative_patch_count,
    )
    if (
        observation.patch_cap != requested_patch_cap
        or observation.representative_patch_count != representative_patch_count
    ):
        raise ValueError("max-shape trial returned mismatched candidate metadata")
    return MaxShapeFeasibilityResult(
        requested_patch_cap=requested_patch_cap,
        selected_patch_cap=requested_patch_cap if observation.passed else None,
        observations=(observation,),
    )


def measure_naflex_max_shape_feasibility(
    module: nn.Module,
    *,
    raw_module: StageModule,
    dataset: ArrowRouteDataset,
    factory: BatchFactory,
    pos_weight: float,
    context: DistributedContext,
    config: TrainingConfig,
    requested_patch_cap: int,
    logger: logging.Logger,
) -> MaxShapeFeasibilityResult:
    """Run early full-model NaFlex microbatch-one memory feasibility.

    The published cap is represented by the largest actual corpus sample at or
    below it.  The trial runs three eager BF16 forward/backward/AdamW iterations
    through the production module topology.  Gradient synchronization is
    deliberately disabled during the probe so one rank can classify an OOM
    without stranding peers inside a reducer collective; the 20% HBM reserve
    and later synchronized per-stage calibration protect the remaining margin.
    Only explicit CUDA allocator OOMs and the 80% peak-reservation guard become
    expected memory failures; every other worker failure is raised on all ranks.

    Args:
        module (nn.Module): Full Stage-3 module, DDP-wrapped in production.
        raw_module (StageModule): Unwrapped full composition.
        dataset (ArrowRouteDataset): Actual NaFlex training stream.
        factory (BatchFactory): Raw-image/raw-text Stage-3 builder.
        pos_weight (float): Fixed route BCE positive weight.
        context (DistributedContext): Four-GPU rank topology.
        config (TrainingConfig): Production optimizer policy.
        requested_patch_cap (int): Requested global NaFlex cap.
        logger (logging.Logger): Rank-local diagnostics.

    Returns:
        MaxShapeFeasibilityResult: Exact published-cap outcome and HBM evidence.

    Raises:
        RuntimeError: Topology is not four CUDA ranks or any rank reports a
            non-OOM runtime failure.
    """
    if (
        not context.distributed
        or context.world_size != 4
        or context.device.type != "cuda"
    ):
        raise RuntimeError("NaFlex max-shape feasibility requires four CUDA ranks")
    patch_counts: Sequence[int] = effective_patch_counts(dataset)
    initial_state: dict[str, torch.Tensor] = {
        name: tensor.detach().cpu().clone()
        for name, tensor in raw_module.state_dict().items()
    }

    def trial(cap: int, representative_patch_count: int) -> MaxShapeObservation:
        """Execute one synchronized full-model candidate.

        Args:
            cap (int): Approved candidate patch cap.
            representative_patch_count (int): Largest actual eligible shape.

        Returns:
            MaxShapeObservation: All-rank pass and memory evidence.

        Raises:
            RuntimeError: Any rank encounters a non-OOM failure.
        """
        representative: int = max(
            index
            for index, count in enumerate(patch_counts)
            if count == representative_patch_count
        )
        raw_module.load_state_dict(initial_state, strict=True)
        _clear_calibration_trial_state(
            raw_module,
            optimizer=None,
            device=context.device,
            release_cuda_cache=False,
        )
        bundle: OptimizerBundle | None = None
        local_status: int = 1
        local_detail: str = "passed"
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(context.device)
            bundle = build_optimizer(
                raw_module,
                stage=Stage.FULL,
                planned_updates=3,
                config=config,
            )
            sample: RouteSample = dataset[representative]
            batch: CollatedBatch = _move_batch(factory.build([sample]), context.device)
            module.train()
            for iteration in range(3):
                bundle.optimizer.zero_grad(set_to_none=True)
                sync_context: ContextManager[None] = (
                    module.no_sync()
                    if isinstance(module, DistributedDataParallel)
                    else nullcontext()
                )
                with (
                    sync_context,
                    torch.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16,
                        enabled=True,
                    ),
                ):
                    logits: torch.Tensor = _forward_stage(
                        module, Stage.FULL, batch
                    )  # (1, P)
                    losses: torch.Tensor = masked_bce_per_sample(
                        logits,
                        batch.labels,
                        batch.patch_attention_mask,
                        pos_weight=pos_weight,
                    )  # (1,)
                    loss: torch.Tensor = losses.mean()
                if not bool(torch.isfinite(loss).item()):
                    raise RuntimeError("non-finite max-shape smoke loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    raw_module.parameters(), config.gradient_clip_norm
                )
                bundle.optimizer.step()
                bundle.scheduler.step()
                if context.is_main:
                    report(
                        100.0 * (iteration + 1) / 3,
                        progress_total=(iteration + 1, 3),
                    )
            torch.cuda.synchronize(context.device)
        except torch.OutOfMemoryError:
            local_status = 0
            local_detail = "cuda_oom"
        except RuntimeError as error:
            if _is_cuda_allocator_oom(error):
                local_status = 0
                local_detail = "cuda_allocator_oom"
            else:
                local_status = -1
                local_detail = f"{type(error).__name__}: {error}"
        except Exception as error:  # noqa: BLE001 - synchronize rank-local failures.
            local_status = -1
            local_detail = f"{type(error).__name__}: {error}"
        peak_reserved: int = int(torch.cuda.max_memory_reserved(context.device))
        capacity: int = int(
            torch.cuda.get_device_properties(context.device).total_memory
        )
        if local_status == 1 and peak_reserved > int(0.8 * capacity):
            local_status = 0
            local_detail = "peak_reserved_exceeded_80_percent"
        _clear_calibration_trial_state(
            raw_module,
            optimizer=bundle.optimizer if bundle is not None else None,
            device=context.device,
            release_cuda_cache=local_status != 1,
        )
        del bundle
        status_tensor: torch.Tensor = torch.tensor(
            local_status,
            device=context.device,
            dtype=torch.int32,
        )  # ()
        peak_tensor: torch.Tensor = torch.tensor(
            peak_reserved,
            device=context.device,
            dtype=torch.int64,
        )  # ()
        capacity_tensor: torch.Tensor = torch.tensor(
            capacity,
            device=context.device,
            dtype=torch.int64,
        )  # ()
        dist.all_reduce(status_tensor, op=dist.ReduceOp.MIN)
        dist.all_reduce(peak_tensor, op=dist.ReduceOp.MAX)
        dist.all_reduce(capacity_tensor, op=dist.ReduceOp.MIN)
        details: list[str | None] = [None] * context.world_size
        dist.all_gather_object(details, local_detail)
        reduced_status: int = int(status_tensor.item())
        if reduced_status < 0:
            failures: str = "; ".join(
                f"rank {rank}: {detail}"
                for rank, detail in enumerate(details)
                if detail is not None
                and detail
                not in {
                    "passed",
                    "cuda_oom",
                    "cuda_allocator_oom",
                    "peak_reserved_exceeded_80_percent",
                }
            )
            raise RuntimeError(f"non-OOM max-shape feasibility failure: {failures}")
        passed: bool = reduced_status == 1
        failure_details: tuple[str, ...] = tuple(
            sorted(
                {
                    detail
                    for detail in details
                    if detail is not None and detail != "passed"
                }
            )
        )
        observation: MaxShapeObservation = MaxShapeObservation(
            patch_cap=cap,
            representative_patch_count=representative_patch_count,
            passed=passed,
            peak_reserved_bytes=int(peak_tensor.item()),
            device_capacity_bytes=int(capacity_tensor.item()),
            detail="passed all ranks" if passed else ",".join(failure_details),
        )
        logger.info("NaFlex max-shape smoke: %s", asdict(observation))
        return observation

    try:
        return select_naflex_max_shape(
            patch_counts=patch_counts,
            requested_patch_cap=requested_patch_cap,
            trial=trial,
        )
    finally:
        raw_module.load_state_dict(initial_state, strict=True)
        _clear_calibration_trial_state(
            raw_module,
            optimizer=None,
            device=context.device,
            release_cuda_cache=True,
        )


def select_certification_representative(
    *,
    patch_counts: Sequence[int],
    dataset: ArrowRouteDataset,
    factory: BatchFactory,
    selected_patch_cap: int,
    bucket_boundary: int,
) -> CertificationRepresentative:
    """Select the deterministic worst actual joint vision/text shape.

    Patch count is the primary memory dimension. Among samples at the largest
    actual eligible patch count, valid text length is the secondary dimension;
    the earliest dataset row breaks exact ties. This deliberately avoids an
    artificial maximum pairing that production never observes.

    Args:
        patch_counts (Sequence[int]): Actual patch count for every dataset row.
        dataset (ArrowRouteDataset): Training stream aligned with ``patch_counts``.
        factory (BatchFactory): Stage-specific exact text-length provider.
        selected_patch_cap (int): Certified corpus patch cap.
        bucket_boundary (int): Current physical batching bucket ceiling.

    Returns:
        CertificationRepresentative: Selected real row and both shape dimensions.

    Raises:
        ValueError: Inputs are misaligned, invalid, or have no eligible sample.
    """
    if len(patch_counts) != len(dataset) or not patch_counts:
        raise ValueError(
            "certification patch counts must align with a nonempty dataset"
        )
    if selected_patch_cap <= 0 or bucket_boundary <= 0:
        raise ValueError("certification cap and bucket boundary must be positive")
    eligible_limit: int = min(selected_patch_cap, bucket_boundary)
    eligible: list[int] = [
        index for index, count in enumerate(patch_counts) if 0 < count <= eligible_limit
    ]
    if not eligible:
        raise ValueError("certification bucket contains no eligible sample")
    largest_patch_count: int = max(patch_counts[index] for index in eligible)
    largest_patch_rows: list[int] = [
        index for index in eligible if patch_counts[index] == largest_patch_count
    ]
    # Effective rows repeat base prompts across route views and repeat-count
    # expansion. Text is identical within one base ID, so inspect it once and
    # retain the earliest real row at this patch shape.
    row_by_base: dict[str, int] = {}
    for index in largest_patch_rows:
        row_by_base.setdefault(dataset[index].base_example_id, index)
    text_lengths: dict[str, int] = {
        base_example_id: factory.text_valid_length(dataset[index])
        for base_example_id, index in row_by_base.items()
    }
    if any(length <= 0 for length in text_lengths.values()):
        raise ValueError("certification text lengths must be positive")
    representative_base: str = max(
        row_by_base,
        key=lambda base_example_id: (
            text_lengths[base_example_id],
            -row_by_base[base_example_id],
        ),
    )
    representative: int = row_by_base[representative_base]
    return CertificationRepresentative(
        index=representative,
        base_example_id=representative_base,
        patch_count=largest_patch_count,
        text_valid_length=text_lengths[representative_base],
    )


def _broadcast_certification_representative(
    *,
    patch_counts: Sequence[int],
    dataset: ArrowRouteDataset,
    factory: BatchFactory,
    selected_patch_cap: int,
    bucket_boundary: int,
    context: DistributedContext,
    preselected: CertificationRepresentative | None,
) -> CertificationRepresentative:
    """Select once on rank zero and broadcast one authenticated real row.

    Args:
        patch_counts (Sequence[int]): Actual patch count for every dataset row.
        dataset (ArrowRouteDataset): Training stream aligned with the counts.
        factory (BatchFactory): Stage-specific exact text-length provider.
        selected_patch_cap (int): Certified corpus patch cap.
        bucket_boundary (int): Current physical batching bucket ceiling.
        context (DistributedContext): Active DDP topology.
        preselected (CertificationRepresentative | None): Optional prior
            authenticated selection, avoiding a scan on certification retries.

    Returns:
        CertificationRepresentative: Same verified real row on every rank.

    Raises:
        RuntimeError: Rank-zero selection or any rank's local row check fails.
    """
    broadcast: list[object] = [None]
    if context.is_main:
        try:
            if preselected is None:
                selected: CertificationRepresentative = (
                    select_certification_representative(
                        patch_counts=patch_counts,
                        dataset=dataset,
                        factory=factory,
                        selected_patch_cap=selected_patch_cap,
                        bucket_boundary=bucket_boundary,
                    )
                )
            else:
                selected = preselected
                sample: RouteSample = dataset[selected.index]
                if (
                    selected.base_example_id != sample.base_example_id
                    or selected.patch_count != patch_counts[selected.index]
                    or selected.patch_count > min(selected_patch_cap, bucket_boundary)
                    or selected.text_valid_length != factory.text_valid_length(sample)
                ):
                    raise ValueError(
                        "preselected certification representative no longer "
                        "matches data"
                    )
            broadcast[0] = {"representative": selected.payload(), "error": None}
        except Exception as error:  # noqa: BLE001 - broadcast rank-zero failure.
            broadcast[0] = {
                "representative": None,
                "error": f"{type(error).__name__}: {error}",
            }
    dist.broadcast_object_list(broadcast, src=0)
    representative: CertificationRepresentative | None = None
    local_error: str | None = None
    try:
        raw: object = broadcast[0]
        if not isinstance(raw, dict) or set(raw) != {"representative", "error"}:
            raise ValueError("malformed representative broadcast")
        selection_error: object = raw["error"]
        if selection_error is not None:
            if not isinstance(selection_error, str):
                raise ValueError("malformed representative selection error")
            raise RuntimeError(selection_error)
        representative = CertificationRepresentative.from_payload(raw["representative"])
        if representative.index >= len(dataset):
            raise ValueError("representative index is outside this rank's dataset")
        local_sample: RouteSample = dataset[representative.index]
        if (
            len(patch_counts) != len(dataset)
            or local_sample.base_example_id != representative.base_example_id
            or patch_counts[representative.index] != representative.patch_count
        ):
            raise ValueError("representative does not match this rank's dataset")
    except Exception as error:  # noqa: BLE001 - reconcile rank-local mismatch.
        local_error = f"{type(error).__name__}: {error}"
    _raise_on_distributed_error(
        context,
        operation="production microbatch certification",
        phase="representative selection",
        local_error=local_error,
    )
    if representative is None:
        raise AssertionError("successful representative broadcast lost its value")
    return representative


def certification_chunks_per_rank(
    *,
    effective_batch: int,
    world_size: int,
    microbatch: int,
) -> int:
    """Return physical chunks needed for one exact global optimizer window.

    Args:
        effective_batch (int): Global samples represented by one optimizer step.
        world_size (int): Number of DDP ranks.
        microbatch (int): Physical samples per rank and forward pass.

    Returns:
        int: Equal accumulation chunks executed by every rank.

    Raises:
        ValueError: Values are non-positive or the physical batch does not
            divide the effective batch exactly.
    """
    values: tuple[int, ...] = (effective_batch, world_size, microbatch)
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in values
    ):
        raise ValueError("effective batch, world size, and microbatch must be positive")
    distributed_microbatch: int = world_size * microbatch
    if effective_batch % distributed_microbatch != 0:
        raise ValueError(
            "certification microbatch must divide the global effective batch: "
            f"effective_batch={effective_batch} world_size={world_size} "
            f"microbatch={microbatch}"
        )
    return effective_batch // distributed_microbatch


def _run_certification_optimizer_windows(
    module: nn.Module,
    *,
    raw_module: StageModule,
    stage: Stage,
    batch: CollatedBatch,
    optimizer_bundle: OptimizerBundle,
    pos_weight: float,
    context: DistributedContext,
    config: TrainingConfig,
    chunks_per_rank: int,
    iterations: int = 3,
) -> None:
    """Execute complete production-shaped accumulated optimizer windows.

    Args:
        module (nn.Module): DDP-wrapped stage in production or an instrumented
            compatible module in unit tests.
        raw_module (StageModule): Unwrapped module used for gradient clipping.
        stage (Stage): Active training stage.
        batch (CollatedBatch): One representative physical rank-local batch.
        optimizer_bundle (OptimizerBundle): Temporary AdamW and scheduler.
        pos_weight (float): Fixed route BCE positive weight.
        context (DistributedContext): Rank topology and execution device.
        config (TrainingConfig): Effective-batch and clipping policy.
        chunks_per_rank (int): Physical chunks accumulated per optimizer step.
        iterations (int): Complete optimizer windows to execute.

    Returns:
        None.

    Raises:
        RuntimeError: A loss is non-finite or a non-final chunk cannot disable
            DDP synchronization.
        ValueError: Chunk or iteration count is not positive.
    """
    if chunks_per_rank <= 0 or iterations <= 0:
        raise ValueError("certification chunks and iterations must be positive")
    for _iteration in range(iterations):
        optimizer_bundle.optimizer.zero_grad(set_to_none=True)
        for chunk_index in range(chunks_per_rank):
            synchronizing: bool = chunk_index == chunks_per_rank - 1
            if synchronizing:
                sync_context: ContextManager[object] = nullcontext()
            else:
                no_sync: object = getattr(module, "no_sync", None)
                if not callable(no_sync):
                    raise RuntimeError(
                        "production certification requires DDP no_sync for "
                        "accumulation chunks"
                    )
                sync_context = cast(Callable[[], ContextManager[object]], no_sync)()
            with (
                sync_context,
                torch.autocast(
                    device_type=context.device.type,
                    dtype=torch.bfloat16,
                    enabled=context.device.type == "cuda",
                ),
            ):
                logits: torch.Tensor = _forward_stage(module, stage, batch)  # (B, P)
                losses: torch.Tensor = masked_bce_per_sample(
                    logits,
                    batch.labels,
                    batch.patch_attention_mask,
                    pos_weight=pos_weight,
                )  # (B,)
                loss: torch.Tensor = ddp_sample_mean_loss(
                    losses,
                    global_real_count=config.effective_batch,
                    world_size=context.world_size,
                )  # ()
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError("non-finite production-certification loss")
            loss.backward()
        torch.nn.utils.clip_grad_norm_(
            raw_module.parameters(),
            config.gradient_clip_norm,
            error_if_nonfinite=True,
        )
        optimizer_bundle.optimizer.step()
        optimizer_bundle.scheduler.step()
        optimizer_bundle.optimizer.zero_grad(set_to_none=True)


def certify_microbatch(
    module: nn.Module,
    *,
    raw_module: StageModule,
    stage: Stage,
    route: BackboneRoute,
    dataset: ArrowRouteDataset,
    factory: BatchFactory,
    pos_weight: float,
    context: DistributedContext,
    config: TrainingConfig,
    selected_patch_cap: int,
    bucket_boundary: int,
    microbatch: int,
    logger: logging.Logger,
    preselected_representative: CertificationRepresentative | None = None,
) -> SmokeObservation:
    """Certify one provisional microbatch with three real DDP updates.

    Unlike preliminary calibration, this startup check executes complete
    effective-batch optimizer windows and leaves DDP synchronization enabled on
    each window's final accumulation chunk. It therefore exercises reducer
    buckets alongside forward, backward, clipping, AdamW, and scheduler memory.
    Its repeated physical batch is the deterministic worst real joint
    ``(patch_count, text_valid_length)`` shape in the bucket. All model and RNG
    state is restored before return; the temporary optimizer and scheduler are
    discarded. The production supervisor still reconstructs the pristine stage
    after certification as a second isolation boundary.

    Args:
        module (nn.Module): Actual DDP-wrapped production composition.
        raw_module (StageModule): Underlying stage module.
        stage (Stage): Active training stage.
        route (BackboneRoute): Fixed or variable-resolution route.
        dataset (ArrowRouteDataset): Production training stream.
        factory (BatchFactory): Production stage input builder.
        pos_weight (float): Fixed route BCE positive weight.
        context (DistributedContext): Exact four-rank CUDA topology.
        config (TrainingConfig): Production optimizer policy.
        selected_patch_cap (int): Certified corpus patch cap.
        bucket_boundary (int): Patch-count bucket being certified.
        microbatch (int): Provisional physical batch per rank. It must divide
            the effective batch after multiplication by four ranks.
        logger (logging.Logger): Rank-local diagnostics.
        preselected_representative (CertificationRepresentative | None): Optional
            prior authenticated row selection, reused across retry children.

    Returns:
        SmokeObservation: All-rank pass or machine-classified CUDA OOM.

    Raises:
        RuntimeError: Topology is not four-rank CUDA DDP or a non-OOM failure
            occurs on any rank.
        ValueError: Candidate geometry or microbatch is invalid.
    """
    if (
        not context.distributed
        or context.world_size != 4
        or context.device.type != "cuda"
        or not isinstance(module, DistributedDataParallel)
    ):
        raise RuntimeError(
            "production microbatch certification requires four CUDA ranks and "
            "a DDP module"
        )
    if selected_patch_cap <= 0 or bucket_boundary <= 0 or microbatch <= 0:
        raise ValueError("certification cap, boundary, and microbatch must be positive")
    chunks_per_rank: int = certification_chunks_per_rank(
        effective_batch=config.effective_batch,
        world_size=context.world_size,
        microbatch=microbatch,
    )
    counts: Sequence[int] = effective_patch_counts(dataset)
    representative: CertificationRepresentative = (
        _broadcast_certification_representative(
            patch_counts=counts,
            dataset=dataset,
            factory=factory,
            selected_patch_cap=selected_patch_cap,
            bucket_boundary=bucket_boundary,
            context=context,
            preselected=preselected_representative,
        )
    )
    initial_state: dict[str, torch.Tensor] = {
        name: tensor.detach().cpu().clone()
        for name, tensor in raw_module.state_dict().items()
    }
    initial_rng: dict[str, object] = capture_rng_state(context.device)
    was_training: bool = module.training
    bundle: OptimizerBundle | None = None
    local_status: int = 1
    local_detail: str = "passed"
    peak_reserved: int = 0
    capacity: int = int(torch.cuda.get_device_properties(context.device).total_memory)
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(context.device)
        bundle = build_optimizer(
            raw_module,
            stage=stage,
            planned_updates=3,
            config=config,
        )
        samples: list[RouteSample] = [dataset[representative.index]] * microbatch
        batch: CollatedBatch = _move_batch(factory.build(samples), context.device)
        if batch.labels.shape[0] != microbatch:
            raise RuntimeError("certification batch size does not match microbatch")
        module.train()
        _run_certification_optimizer_windows(
            module,
            raw_module=raw_module,
            stage=stage,
            batch=batch,
            optimizer_bundle=bundle,
            pos_weight=pos_weight,
            context=context,
            config=config,
            chunks_per_rank=chunks_per_rank,
        )
        torch.cuda.synchronize(context.device)
        peak_reserved = int(torch.cuda.max_memory_reserved(context.device))
    except Exception as error:  # noqa: BLE001 - classify and reconcile ranks.
        local_status, local_detail = _classify_calibration_error(error)
        failure_marker: str = (
            PRODUCTION_CERTIFICATION_CUDA_OOM_MARKER
            if local_status == 0
            else PRODUCTION_CERTIFICATION_NON_OOM_MARKER
        )
        _log_production_certification_failure(
            logger,
            marker=failure_marker,
            rank=context.rank,
            detail=local_detail,
        )
        if context.device.type == "cuda" and local_status == 0:
            torch.cuda.empty_cache()
        peak_reserved = int(torch.cuda.max_memory_reserved(context.device))
    finally:
        raw_module.load_state_dict(initial_state, strict=True)
        _clear_calibration_trial_state(
            raw_module,
            optimizer=bundle.optimizer if bundle is not None else None,
            device=context.device,
            release_cuda_cache=local_status != 1,
        )
        module.train(was_training)
        del bundle

    status_tensor: torch.Tensor = torch.tensor(
        local_status,
        device=context.device,
        dtype=torch.int32,
    )  # ()
    peak_tensor: torch.Tensor = torch.tensor(
        peak_reserved,
        device=context.device,
        dtype=torch.int64,
    )  # ()
    capacity_tensor: torch.Tensor = torch.tensor(
        capacity,
        device=context.device,
        dtype=torch.int64,
    )  # ()
    dist.all_reduce(status_tensor, op=dist.ReduceOp.MIN)
    dist.all_reduce(peak_tensor, op=dist.ReduceOp.MAX)
    dist.all_reduce(capacity_tensor, op=dist.ReduceOp.MIN)
    details: list[str | None] = [None] * context.world_size
    dist.all_gather_object(details, local_detail)
    reduced_status: int = int(status_tensor.item())
    if reduced_status < 0:
        failures: str = "; ".join(
            f"rank {rank}: {detail}"
            for rank, detail in enumerate(details)
            if detail is not None and detail != "passed"
        )
        restore_rng_state(initial_rng, context.device)
        raise RuntimeError(f"non-OOM production certification failure: {failures}")
    failure_details: tuple[str, ...] = tuple(
        sorted(
            {detail for detail in details if detail is not None and detail != "passed"}
        )
    )
    observation: SmokeObservation = SmokeObservation(
        patch_cap=selected_patch_cap,
        bucket_boundary=bucket_boundary,
        microbatch=microbatch,
        passed=reduced_status == 1,
        peak_reserved_bytes=int(peak_tensor.item()),
        device_capacity_bytes=int(capacity_tensor.item()),
        detail=(
            "passed all ranks" if reduced_status == 1 else ",".join(failure_details)
        ),
    )
    logger.info("production DDP microbatch certification: %s", asdict(observation))
    logger.info(
        "production DDP representative: index=%d patches=%d text_valid_length=%d",
        representative.index,
        representative.patch_count,
        representative.text_valid_length,
    )
    # Restore every random stream last so setup, checkpointing, reductions, and
    # logging cannot advance the pristine production continuation.
    restore_rng_state(initial_rng, context.device)
    return observation


def calibrate_microbatches(
    module: nn.Module,
    *,
    raw_module: StageModule,
    stage: Stage,
    route: BackboneRoute,
    dataset: ArrowRouteDataset,
    factory: BatchFactory,
    pos_weight: float,
    context: DistributedContext,
    config: TrainingConfig,
    requested_patch_cap: int,
    identity: MicrobatchIdentity,
    logger: logging.Logger,
) -> MicrobatchContract:
    """Measure largest passing power-of-two local batches on every rank.

    Each trial performs three complete forward/backward/AdamW iterations on a
    representative sample through the real DDP composition.  ``no_sync``
    encloses each forward/backward so one rank can catch an OOM without leaving
    peers inside gradient collectives; explicit pass/fail reductions happen
    only after the attempt.  Original tensors are restored between trials.

    Args:
        module (nn.Module): Actual composition, DDP-wrapped in distributed mode.
        raw_module (StageModule): Underlying stage used for reset and optimizer.
        stage (Stage): Active stage.
        route (BackboneRoute): Route under test.
        dataset (ArrowRouteDataset): Training stream.
        factory (BatchFactory): Training input builder.
        pos_weight (float): Fixed route BCE weight.
        context (DistributedContext): Rank topology.
        config (TrainingConfig): Optimizer policy.
        requested_patch_cap (int): Initial NaFlex cap.
        identity (MicrobatchIdentity): Exact data/model/runtime identity.
        logger (logging.Logger): Rank-local logger.

    Returns:
        MicrobatchContract: Measured immutable result.
    """
    if identity.route is not route or identity.stage != int(stage):
        raise RuntimeError("microbatch identity route/stage mismatch")
    if identity.world_size != context.world_size:
        raise RuntimeError("microbatch identity world size mismatch")
    counts: Sequence[int] = effective_patch_counts(dataset)
    initial_state: dict[str, torch.Tensor] = {
        name: tensor.detach().cpu().clone()
        for name, tensor in raw_module.state_dict().items()
    }

    def trial(cap: int, boundary: int, microbatch: int) -> SmokeObservation:
        """Run one synchronized smoke attempt.

        Args:
            cap (int): Candidate global cap.
            boundary (int): Bucket upper boundary.
            microbatch (int): Local batch candidate.

        Returns:
            SmokeObservation: Reduced pass/fail and peak HBM.
        """
        eligible: list[int] = [
            index for index, count in enumerate(counts) if count <= min(cap, boundary)
        ]
        representative: int = (
            max(eligible, key=lambda index: counts[index])
            if eligible
            else min(range(len(counts)), key=lambda index: counts[index])
        )
        bundle: OptimizerBundle | None = None
        local_status: int = 1
        detail: str = "passed"
        peak: int | None = None
        capacity: int | None = None
        try:
            raw_module.load_state_dict(initial_state, strict=True)
            _clear_calibration_trial_state(
                raw_module,
                optimizer=None,
                device=context.device,
                release_cuda_cache=False,
            )
            bundle = build_optimizer(
                raw_module, stage=stage, planned_updates=3, config=config
            )
            samples: list[RouteSample] = [dataset[representative]] * microbatch
            if context.device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(context.device)
            batch: CollatedBatch = _move_batch(factory.build(samples), context.device)
            module.train()
            for _iteration in range(3):
                bundle.optimizer.zero_grad(set_to_none=True)
                sync_context: ContextManager[None] = (
                    module.no_sync()
                    if isinstance(module, DistributedDataParallel)
                    else nullcontext()
                )
                with (
                    sync_context,
                    torch.autocast(
                        device_type=context.device.type,
                        dtype=torch.bfloat16,
                        enabled=context.device.type == "cuda",
                    ),
                ):
                    logits: torch.Tensor = _forward_stage(
                        module, stage, batch
                    )  # (B, P)
                    losses: torch.Tensor = masked_bce_per_sample(
                        logits,
                        batch.labels,
                        batch.patch_attention_mask,
                        pos_weight=pos_weight,
                    )  # (B,)
                    loss: torch.Tensor = losses.mean()
                if not bool(torch.isfinite(loss).item()):
                    raise RuntimeError("non-finite smoke loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    raw_module.parameters(), config.gradient_clip_norm
                )
                bundle.optimizer.step()
            if context.device.type == "cuda":
                peak = torch.cuda.max_memory_reserved(context.device)
                _free, capacity = torch.cuda.mem_get_info(context.device)
                if peak > int(0.8 * capacity):
                    local_status = 0
                    detail = "peak reserved HBM exceeded 80%"
        except Exception as error:  # noqa: BLE001 - synchronize rank failures.
            local_status, detail = _classify_calibration_error(error)
        finally:
            try:
                _clear_calibration_trial_state(
                    raw_module,
                    optimizer=bundle.optimizer if bundle is not None else None,
                    device=context.device,
                    release_cuda_cache=local_status != 1,
                )
            except Exception as error:  # noqa: BLE001 - synchronize cleanup failure.
                cleanup_status: int
                cleanup_detail: str
                cleanup_status, cleanup_detail = _classify_calibration_error(error)
                local_status = min(local_status, cleanup_status)
                detail = f"{detail}; cleanup: {cleanup_detail}"
            del bundle
        status_tensor: torch.Tensor = torch.tensor(
            local_status, device=context.device, dtype=torch.int32
        )  # ()
        peak_tensor: torch.Tensor = torch.tensor(
            peak or 0, device=context.device, dtype=torch.int64
        )  # ()
        capacity_tensor: torch.Tensor = torch.tensor(
            capacity or 0, device=context.device, dtype=torch.int64
        )  # ()
        if context.distributed:
            dist.all_reduce(status_tensor, op=dist.ReduceOp.MIN)
            dist.all_reduce(peak_tensor, op=dist.ReduceOp.MAX)
            dist.all_reduce(capacity_tensor, op=dist.ReduceOp.MIN)
        reduced_status: int = int(status_tensor.item())
        details: list[str | None] = [None] * context.world_size
        if context.distributed and reduced_status != 1:
            dist.all_gather_object(details, detail)
        elif not context.distributed:
            details[0] = detail
        if reduced_status < 0:
            failures: str = "; ".join(
                f"rank {rank}: {rank_detail}"
                for rank, rank_detail in enumerate(details)
                if rank_detail is not None and rank_detail != "passed"
            )
            raise RuntimeError(f"non-OOM microbatch calibration failure: {failures}")
        passed: bool = reduced_status == 1
        failure_details: tuple[str, ...] = tuple(
            sorted(
                {
                    rank_detail
                    for rank_detail in details
                    if rank_detail is not None and rank_detail != "passed"
                }
            )
        )
        observation: SmokeObservation = SmokeObservation(
            patch_cap=cap,
            bucket_boundary=boundary,
            microbatch=microbatch,
            passed=passed,
            peak_reserved_bytes=int(peak_tensor.item()) or None,
            device_capacity_bytes=int(capacity_tensor.item()) or None,
            detail=("passed all ranks" if passed else ",".join(failure_details)),
        )
        logger.info("microbatch smoke: %s", asdict(observation))
        return observation

    contract: MicrobatchContract = measure_microbatch_contract(
        identity=identity,
        requested_patch_cap=requested_patch_cap,
        trial=trial,
    )
    raw_module.load_state_dict(initial_state, strict=True)
    return contract
