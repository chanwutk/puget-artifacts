# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Deterministic bounded sampling and sharding for transition checks.

Transition checks compare a newly live encoder with the feature cache produced
by that encoder in the preceding stage.  This module keeps the sampling policy
pure: it reads only immutable :class:`RouteSample` metadata and returns frozen
plans containing dataset row indices.  No model, cache, distributed, or random
global state is touched.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256

from .config import BackboneRoute, DEFAULT_CACHE_BATCH_SIZE, NAFLEX_BUCKETS, Stage
from .data import ArrowRouteDataset, RouteSample

# The transition comparison is deliberately bounded independently of corpus size.
TRANSITION_SAMPLE_LIMIT: int = 128
# One fixed seed makes selection reproducible without consuming global RNG state.
TRANSITION_SAMPLE_SEED: int = 42
# Changing selection or digest semantics requires a new artifact identity.
TRANSITION_SAMPLING_SCHEMA_VERSION: str = "m4.1-transition-sampling-v1"


@dataclass(frozen=True, slots=True)
class TransitionSamplingPlan:
    """Immutable bounded transition sample and cache-shape batch plan.

    Attributes:
        route (BackboneRoute): Vision/data route represented by the plan.
        stage (Stage): Newly live encoder boundary, Stage 2 or Stage 3.
        batches (tuple[tuple[int, ...], ...]): Dataset indices grouped using the
            corresponding cache producer's physical batch boundaries.
        batch_keys (tuple[tuple[str, ...], ...]): Boundary keys parallel to
            ``batches`` and used to authenticate semantic selection.
        total_unique_count (int): Number of unique boundary keys in the input.
        selected_count (int): Number of unique keys selected for comparison.
        digest (str): Stable SHA-256 over the selected keys and batch plan.
    """

    route: BackboneRoute
    stage: Stage
    batches: tuple[tuple[int, ...], ...]
    batch_keys: tuple[tuple[str, ...], ...]
    total_unique_count: int
    selected_count: int
    digest: str

    def __post_init__(self) -> None:
        """Validate structural and cryptographic plan invariants.

        Raises:
            ValueError: Counts, key/index batches, ordering, or digest are
                inconsistent with the transition sampling contract.
        """
        _validate_transition_stage(self.stage)
        if not isinstance(self.route, BackboneRoute):
            raise ValueError("route must be a BackboneRoute")
        if self.total_unique_count < 0:
            raise ValueError("total_unique_count must be non-negative")
        if not 0 <= self.selected_count <= TRANSITION_SAMPLE_LIMIT:
            raise ValueError(
                f"selected_count must be between zero and {TRANSITION_SAMPLE_LIMIT}"
            )
        if len(self.batches) != len(self.batch_keys):
            raise ValueError("batches and batch_keys must have equal lengths")
        if any(not batch for batch in self.batches):
            raise ValueError("transition batches must be non-empty")
        if any(not batch for batch in self.batch_keys):
            raise ValueError("transition key batches must be non-empty")
        if any(
            len(indices) != len(keys)
            for indices, keys in zip(self.batches, self.batch_keys, strict=True)
        ):
            raise ValueError("every transition index batch must match its key batch")

        selected_indices: tuple[int, ...] = self.selected_indices
        selected_keys: tuple[str, ...] = self.selected_keys
        if len(selected_indices) != self.selected_count:
            raise ValueError("selected_count does not match the batch plan")
        if len(set(selected_indices)) != len(selected_indices):
            raise ValueError("transition plan contains duplicate dataset indices")
        if any(index < 0 for index in selected_indices):
            raise ValueError("transition plan indices must be non-negative")
        if len(set(selected_keys)) != len(selected_keys):
            raise ValueError("transition plan contains duplicate boundary keys")
        if any(not key for key in selected_keys):
            raise ValueError("transition boundary keys must be non-empty")
        if selected_keys != tuple(sorted(selected_keys)):
            raise ValueError("selected transition keys must be globally sorted")
        if self.selected_count > self.total_unique_count:
            raise ValueError("selected_count cannot exceed total_unique_count")
        if self.total_unique_count <= TRANSITION_SAMPLE_LIMIT:
            if self.selected_count != self.total_unique_count:
                raise ValueError(
                    "a below-limit population must be selected exhaustively"
                )
        expected_digest: str = _sampling_digest(
            route=self.route,
            stage=self.stage,
            selected_keys=selected_keys,
            batch_keys=self.batch_keys,
        )
        if self.digest != expected_digest:
            raise ValueError("transition sampling digest does not match the plan")

    @property
    def selected_indices(self) -> tuple[int, ...]:
        """Return selected dataset indices in batch execution order.

        Returns:
            tuple[int, ...]: Flattened transition batch indices.
        """
        return tuple(index for batch in self.batches for index in batch)

    @property
    def selected_keys(self) -> tuple[str, ...]:
        """Return selected boundary keys in globally sorted order.

        Returns:
            tuple[str, ...]: Flattened boundary-key batches.
        """
        return tuple(key for batch in self.batch_keys for key in batch)


@dataclass(frozen=True, slots=True)
class TransitionShardPlan:
    """Immutable exhaustive row partition whose keys never cross shards.

    Attributes:
        stage (Stage): Boundary-key definition used for partitioning.
        shards (tuple[tuple[int, ...], ...]): Dataset row indices per shard.
        shard_keys (tuple[tuple[str, ...], ...]): Unique keys assigned to each
            shard, parallel to ``shards``.
        total_row_count (int): Number of input rows covered exactly once.
        total_unique_count (int): Number of boundary-key groups assigned once.
    """

    stage: Stage
    shards: tuple[tuple[int, ...], ...]
    shard_keys: tuple[tuple[str, ...], ...]
    total_row_count: int
    total_unique_count: int

    def __post_init__(self) -> None:
        """Validate exhaustive, disjoint row and key coverage.

        Raises:
            ValueError: Shard counts, row coverage, or key coverage conflict.
        """
        _validate_transition_stage(self.stage)
        if not self.shards:
            raise ValueError("a shard plan must contain at least one shard")
        if len(self.shards) != len(self.shard_keys):
            raise ValueError("shards and shard_keys must have equal lengths")
        if self.total_row_count < 0 or self.total_unique_count < 0:
            raise ValueError("shard population counts must be non-negative")

        all_indices: tuple[int, ...] = tuple(
            index for shard in self.shards for index in shard
        )
        if len(all_indices) != self.total_row_count:
            raise ValueError("shard rows do not match total_row_count")
        if len(set(all_indices)) != len(all_indices):
            raise ValueError("shard rows overlap")
        if set(all_indices) != set(range(self.total_row_count)):
            raise ValueError("shard rows do not cover the input exactly")

        all_keys: tuple[str, ...] = tuple(
            key for keys in self.shard_keys for key in keys
        )
        if len(all_keys) != self.total_unique_count:
            raise ValueError("shard keys do not match total_unique_count")
        if len(set(all_keys)) != len(all_keys):
            raise ValueError("boundary keys overlap across shards")
        if any(not key for key in all_keys):
            raise ValueError("transition boundary keys must be non-empty")

    @property
    def shard_count(self) -> int:
        """Return the number of deterministic row shards.

        Returns:
            int: Number of shards, including any empty shards.
        """
        return len(self.shards)


@dataclass(frozen=True, slots=True)
class _UniqueRecord:
    """One canonical representative of a transition boundary key.

    Attributes:
        key (str): Vision-view or base-example cache key.
        index (int): Representative row index in the supplied sequence.
        grid_height (int): Vision-token grid height.
        grid_width (int): Vision-token grid width.
    """

    key: str
    index: int
    grid_height: int
    grid_width: int

    @property
    def patch_count(self) -> int:
        """Return the effective number of vision patches.

        Returns:
            int: Product of grid height and grid width.
        """
        return self.grid_height * self.grid_width


def transition_boundary_key(sample: RouteSample, stage: Stage) -> str:
    """Return the cache key whose encoder becomes live at a stage transition.

    Args:
        sample (RouteSample): Immutable joined route record.
        stage (Stage): Stage 2 vision or Stage 3 text transition.

    Returns:
        str: ``vision_view_id`` for Stage 2 or ``base_example_id`` for Stage 3.

    Raises:
        ValueError: Stage 1 or a non-Stage value is supplied.
    """
    _validate_transition_stage(stage)
    return (
        sample.vision_view_id if stage is Stage.VISION_HEAD else sample.base_example_id
    )


def build_transition_sampling_plan(
    dataset: Sequence[RouteSample] | ArrowRouteDataset,
    *,
    stage: Stage,
    route: BackboneRoute,
) -> TransitionSamplingPlan:
    """Select at most 128 unique transition keys without global RNG mutation.

    Native-resolution NaFlex Stage 2 is balanced across the configured patch
    buckets and always includes the smallest and largest observed patch shapes.
    Fixed-grid vision and every Stage 3 text transition sample complete cache
    producer groups from the globally sorted unique-key order.  A producer's
    final partial group is eligible only when the entire population is below
    the sample limit.

    Args:
        dataset (Sequence[RouteSample]): ArrowRouteDataset-like row sequence.
        stage (Stage): Stage 2 vision or Stage 3 text transition.
        route (BackboneRoute): Model/data route being authenticated.

    Returns:
        TransitionSamplingPlan: Frozen selected indices, batches, counts, and
        stable content digest.

    Raises:
        ValueError: The stage/route is invalid, a duplicate vision key has
            conflicting geometry, or a native patch count exceeds all buckets.
    """
    _validate_transition_stage(stage)
    if not isinstance(route, BackboneRoute):
        raise ValueError("route must be a BackboneRoute")

    records: tuple[_UniqueRecord, ...] = _unique_records(dataset, stage=stage)
    selected_batches: tuple[tuple[_UniqueRecord, ...], ...]
    if stage is Stage.VISION_HEAD and route is BackboneRoute.NAFLEX:
        selected_batches = _select_native_naflex(records)
    else:
        batch_size: int = (
            route.vision_cache_batch_size
            if stage is Stage.VISION_HEAD
            else DEFAULT_CACHE_BATCH_SIZE
        )
        selected_batches = _select_cache_producer_groups(
            records,
            batch_size=batch_size,
        )

    batches: tuple[tuple[int, ...], ...] = tuple(
        tuple(record.index for record in batch) for batch in selected_batches
    )
    batch_keys: tuple[tuple[str, ...], ...] = tuple(
        tuple(record.key for record in batch) for batch in selected_batches
    )
    selected_keys: tuple[str, ...] = tuple(key for batch in batch_keys for key in batch)
    digest: str = _sampling_digest(
        route=route,
        stage=stage,
        selected_keys=selected_keys,
        batch_keys=batch_keys,
    )
    return TransitionSamplingPlan(
        route=route,
        stage=stage,
        batches=batches,
        batch_keys=batch_keys,
        total_unique_count=len(records),
        selected_count=len(selected_keys),
        digest=digest,
    )


def partition_transition_rows(
    dataset: Sequence[RouteSample] | ArrowRouteDataset,
    *,
    stage: Stage,
    shard_count: int,
) -> TransitionShardPlan:
    """Partition every input row without splitting one boundary key.

    Keys are visited in lexical order and assigned to the currently lightest
    shard, with the lower shard index breaking ties.  This deterministic greedy
    policy keeps duplicate-key rows together while avoiding needless imbalance
    when some keys have many more prompt-expanded rows than others.

    Args:
        dataset (Sequence[RouteSample]): Complete ArrowRouteDataset-like rows.
        stage (Stage): Stage 2 vision or Stage 3 text boundary-key definition.
        shard_count (int): Positive number of exhaustive output shards.

    Returns:
        TransitionShardPlan: Frozen exact-cover partition and key assignments.

    Raises:
        ValueError: The stage is invalid or ``shard_count`` is not positive.
    """
    _validate_transition_stage(stage)
    if (
        isinstance(shard_count, bool)
        or not isinstance(shard_count, int)
        or shard_count <= 0
    ):
        raise ValueError("shard_count must be a positive integer")

    rows_by_key: dict[str, list[int]] = {}
    for index in range(len(dataset)):
        key: str = transition_boundary_key(dataset[index], stage)
        rows_by_key.setdefault(key, []).append(index)

    mutable_shards: list[list[int]] = [[] for _ in range(shard_count)]
    mutable_keys: list[list[str]] = [[] for _ in range(shard_count)]
    for key in sorted(rows_by_key):
        target: int = min(
            range(shard_count),
            key=lambda candidate: (len(mutable_shards[candidate]), candidate),
        )
        mutable_shards[target].extend(rows_by_key[key])
        mutable_keys[target].append(key)

    shards: tuple[tuple[int, ...], ...] = tuple(
        tuple(indices) for indices in mutable_shards
    )
    shard_keys: tuple[tuple[str, ...], ...] = tuple(
        tuple(keys) for keys in mutable_keys
    )
    return TransitionShardPlan(
        stage=stage,
        shards=shards,
        shard_keys=shard_keys,
        total_row_count=len(dataset),
        total_unique_count=len(rows_by_key),
    )


def _validate_transition_stage(stage: Stage) -> None:
    """Require one of the two stages that activates a cached encoder.

    Args:
        stage (Stage): Candidate training stage.

    Returns:
        None.

    Raises:
        ValueError: ``stage`` is not Stage 2 or Stage 3.
    """
    if stage not in {Stage.VISION_HEAD, Stage.FULL}:
        raise ValueError("transition sampling requires Stage 2 or Stage 3")


def _unique_records(
    dataset: Sequence[RouteSample] | ArrowRouteDataset,
    *,
    stage: Stage,
) -> tuple[_UniqueRecord, ...]:
    """Build globally key-sorted canonical representatives.

    Args:
        dataset (Sequence[RouteSample]): Input route records.
        stage (Stage): Boundary-key definition.

    Returns:
        tuple[_UniqueRecord, ...]: One representative per unique key.

    Raises:
        ValueError: One Stage-2 vision key has conflicting grid geometry.
    """
    first_by_key: dict[str, _UniqueRecord] = {}
    for index in range(len(dataset)):
        sample: RouteSample = dataset[index]
        key: str = transition_boundary_key(sample, stage)
        candidate: _UniqueRecord = _UniqueRecord(
            key=key,
            index=index,
            grid_height=sample.grid_height,
            grid_width=sample.grid_width,
        )
        existing: _UniqueRecord | None = first_by_key.get(key)
        if existing is None:
            first_by_key[key] = candidate
        elif stage is Stage.VISION_HEAD and (
            existing.grid_height != candidate.grid_height
            or existing.grid_width != candidate.grid_width
        ):
            raise ValueError(
                f"vision boundary key {key!r} has conflicting grid geometry"
            )
    return tuple(first_by_key[key] for key in sorted(first_by_key))


def _select_cache_producer_groups(
    records: Sequence[_UniqueRecord],
    *,
    batch_size: int,
) -> tuple[tuple[_UniqueRecord, ...], ...]:
    """Select complete globally ordered cache-producer batches.

    Args:
        records (Sequence[_UniqueRecord]): Globally key-sorted unique records.
        batch_size (int): Historical feature-cache producer batch size.

    Returns:
        tuple[tuple[_UniqueRecord, ...], ...]: Selected complete groups, or all
        groups including the last partial group for a below-limit population.

    Raises:
        ValueError: ``batch_size`` is not positive.
    """
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("cache producer batch size must be positive")
    groups: tuple[tuple[_UniqueRecord, ...], ...] = tuple(
        tuple(records[start : start + batch_size])
        for start in range(0, len(records), batch_size)
    )
    if len(records) <= TRANSITION_SAMPLE_LIMIT:
        return groups

    complete_groups: tuple[tuple[_UniqueRecord, ...], ...] = tuple(
        group for group in groups if len(group) == batch_size
    )
    group_limit: int = TRANSITION_SAMPLE_LIMIT // batch_size
    ranked: list[tuple[bytes, int]] = [
        (
            _seeded_rank(
                seed=TRANSITION_SAMPLE_SEED,
                namespace="cache-group",
                identity="\x1f".join(record.key for record in group),
            ),
            group_index,
        )
        for group_index, group in enumerate(complete_groups)
    ]
    chosen_indices: tuple[int, ...] = tuple(
        sorted(group_index for _, group_index in sorted(ranked)[:group_limit])
    )
    return tuple(complete_groups[index] for index in chosen_indices)


def _select_native_naflex(
    records: Sequence[_UniqueRecord],
) -> tuple[tuple[_UniqueRecord, ...], ...]:
    """Select a patch-bucket-stratified native NaFlex Stage-2 roster.

    Args:
        records (Sequence[_UniqueRecord]): Globally key-sorted vision records.

    Returns:
        tuple[tuple[_UniqueRecord, ...], ...]: Singleton producer batches in
        globally sorted selected-key order.

    Raises:
        ValueError: A patch count is non-positive or exceeds the configured cap.
    """
    records_by_bucket: dict[int, list[_UniqueRecord]] = {
        boundary: [] for boundary in NAFLEX_BUCKETS
    }
    for record in records:
        boundary: int = _patch_bucket(record.patch_count)
        records_by_bucket[boundary].append(record)

    if len(records) <= TRANSITION_SAMPLE_LIMIT:
        return tuple((record,) for record in records)
    nonempty_boundaries: tuple[int, ...] = tuple(
        boundary for boundary in NAFLEX_BUCKETS if records_by_bucket[boundary]
    )
    quotas: dict[int, int] = {boundary: 0 for boundary in nonempty_boundaries}
    remaining: int = TRANSITION_SAMPLE_LIMIT
    while remaining:
        progressed: bool = False
        for boundary in nonempty_boundaries:
            if quotas[boundary] >= len(records_by_bucket[boundary]):
                continue
            quotas[boundary] += 1
            remaining -= 1
            progressed = True
            if remaining == 0:
                break
        if not progressed:
            raise AssertionError("NaFlex quota allocation exhausted prematurely")

    minimum: _UniqueRecord = min(
        records,
        key=lambda record: (
            record.patch_count,
            record.grid_height,
            record.grid_width,
            record.key,
        ),
    )
    maximum: _UniqueRecord = min(
        records,
        key=lambda record: (
            -record.patch_count,
            -record.grid_height,
            -record.grid_width,
            record.key,
        ),
    )
    required_keys: frozenset[str] = frozenset({minimum.key, maximum.key})
    selected: list[_UniqueRecord] = []
    for boundary in nonempty_boundaries:
        bucket_records: list[_UniqueRecord] = records_by_bucket[boundary]
        required: list[_UniqueRecord] = [
            record for record in bucket_records if record.key in required_keys
        ]
        quota: int = quotas[boundary]
        if len(required) > quota:
            raise AssertionError("NaFlex extrema exceed their bucket quota")
        candidates: list[_UniqueRecord] = [
            record for record in bucket_records if record.key not in required_keys
        ]
        ranked_candidates: list[_UniqueRecord] = sorted(
            candidates,
            key=lambda record: (
                _seeded_rank(
                    seed=TRANSITION_SAMPLE_SEED,
                    namespace=f"naflex-bucket-{boundary}",
                    identity=record.key,
                ),
                record.key,
            ),
        )
        selected.extend(required)
        selected.extend(ranked_candidates[: quota - len(required)])

    selected.sort(key=lambda record: record.key)
    if len(selected) != TRANSITION_SAMPLE_LIMIT:
        raise AssertionError("NaFlex selection did not fill the bounded roster")
    return tuple((record,) for record in selected)


def _patch_bucket(patch_count: int) -> int:
    """Map a positive patch count to its configured NaFlex bucket ceiling.

    Args:
        patch_count (int): Effective image-patch count.

    Returns:
        int: Smallest configured boundary containing ``patch_count``.

    Raises:
        ValueError: The patch count is non-positive or above the maximum bucket.
    """
    if isinstance(patch_count, bool) or patch_count <= 0:
        raise ValueError("NaFlex patch count must be positive")
    for boundary in NAFLEX_BUCKETS:
        if patch_count <= boundary:
            return boundary
    raise ValueError(
        f"NaFlex patch count {patch_count} exceeds configured cap {NAFLEX_BUCKETS[-1]}"
    )


def _seeded_rank(*, seed: int, namespace: str, identity: str) -> bytes:
    """Return a runtime-independent pseudorandom ordering token.

    Args:
        seed (int): Explicit deterministic selection seed.
        namespace (str): Domain separator for independent selections.
        identity (str): Stable key or group identity.

    Returns:
        bytes: SHA-256 digest used only as a deterministic ordering token.
    """
    payload: bytes = f"{seed}\0{namespace}\0{identity}".encode("utf-8")
    return sha256(payload).digest()


def _sampling_digest(
    *,
    route: BackboneRoute,
    stage: Stage,
    selected_keys: Sequence[str],
    batch_keys: Sequence[Sequence[str]],
) -> str:
    """Hash the semantic selection and its cache-producer batch boundaries.

    Dataset row indices are intentionally excluded: equivalent Arrow tables
    may store duplicate prompt-expanded rows in a different physical order,
    while the selected cache keys and producer grouping remain identical.

    Args:
        route (BackboneRoute): Route represented by the plan.
        stage (Stage): Transition boundary represented by the plan.
        selected_keys (Sequence[str]): Flattened selected boundary keys.
        batch_keys (Sequence[Sequence[str]]): Ordered cache-producer batches.

    Returns:
        str: Lowercase 64-character SHA-256 hexadecimal digest.
    """
    payload: dict[str, object] = {
        "schema_version": TRANSITION_SAMPLING_SCHEMA_VERSION,
        "route": route.value,
        "stage": int(stage),
        "seed": TRANSITION_SAMPLE_SEED,
        "selected_keys": list(selected_keys),
        "batch_keys": [list(batch) for batch in batch_keys],
    }
    canonical: bytes = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(canonical).hexdigest()
