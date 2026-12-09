# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build both candidates and verify the M4.1 transfer once."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

import torch
from stove.pruner import Pruner
from stove.temporal_pruner import (
    AddbackCadence,
    build_m41_temporal_pruner,
    EveryLayerAddbackTrainingPruner,
    OneTimeAddbackTrainingPruner,
)

CandidateName = Literal["one_time_addback", "every_layer_addback"]
TrainingPruner: TypeAlias = (
    OneTimeAddbackTrainingPruner | EveryLayerAddbackTrainingPruner
)

# The score head initializes two patch scorers.
_SOURCE_SCORE_PREFIX: str = "head.score_head."

# The temporal prompt path receives an independent copy of these M4.1 tensors.
_SOURCE_PROMPT_PREFIXES: tuple[str, ...] = (
    "head.text_adapter.",
    "head.prompt_blocks.",
)

# M6.3 keeps embeddings plus blocks 0--7 under the frozen adapter and moves
# blocks 8--11 plus the final norm to the shared trainable text-tail namespace.
_SOURCE_TEXT_LAYER_PREFIX: str = "text_encoder.encoder.layers."

# Every remaining target subtree is new temporal state owned by M6.3.0.
_NEW_PREFIXES: tuple[str, ...] = (
    "temporal_queries",
    "position.",
    "temporal_blocks.",
    "residual_gates.",
    "temporal_head.",
)


@dataclass(frozen=True)
class TransferResult:
    """Hold one audited candidate state and its compact publication metadata.

    Attributes:
        state (dict[str, torch.Tensor]): Complete candidate state dictionary.
        run_seed (int): Ambient construction seed, fixed to zero in production.
        source_route_count (int): Number of source tensors exhaustively routed.
        inherited_target_count (int): Number of exact source-initialized targets.
        new_target_count (int): Number of newly initialized target tensors.
    """

    state: dict[str, torch.Tensor]
    run_seed: int
    source_route_count: int
    inherited_target_count: int
    new_target_count: int


def _target_routes(source_key: str, text_prefix_depth: int = 8) -> tuple[str, ...]:
    """Return the fixed target names for one M4.1 source tensor.

    Args:
        source_key (str): Exact M4.1 state-dict key.
        text_prefix_depth (int): Frozen text prefix depth,8 for base or23 for SO400M.

    Returns:
        tuple[str, ...]: All independently owned targets initialized from the
        source tensor.
    """
    if source_key.startswith("text_encoder.embeddings."):
        suffix: str = source_key.removeprefix("text_encoder.embeddings.")
        return (f"adapter.text_encoder.embeddings.{suffix}",)
    if source_key.startswith(_SOURCE_TEXT_LAYER_PREFIX):
        remainder: str = source_key.removeprefix(_SOURCE_TEXT_LAYER_PREFIX)
        layer_text: str
        suffix: str
        layer_text, suffix = remainder.split(".", maxsplit=1)
        layer_index: int = int(layer_text)
        if layer_index < text_prefix_depth:
            return (f"adapter.text_encoder.layers.{layer_index}.{suffix}",)
        return (f"text_tail.layers.{layer_index - text_prefix_depth}.{suffix}",)
    if source_key.startswith("text_encoder.final_layer_norm."):
        suffix = source_key.removeprefix("text_encoder.final_layer_norm.")
        return (f"text_tail.final_layer_norm.{suffix}",)
    if source_key.startswith(_SOURCE_SCORE_PREFIX):
        suffix: str = source_key.removeprefix(_SOURCE_SCORE_PREFIX)
        return (f"spatial_head.{suffix}", f"joint_head.{suffix}")
    if source_key.startswith(_SOURCE_PROMPT_PREFIXES):
        suffix = source_key.removeprefix("head.")
        return (f"adapter.{source_key}", f"temporal_prompt.{suffix}")
    return (f"adapter.{source_key}",)


def _require_exact_tensor(
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    route: str,
) -> None:
    """Require one inherited route to preserve shape, dtype, and exact bytes.

    Args:
        source (torch.Tensor): Authenticated M4.1 tensor.
        target (torch.Tensor): Candidate tensor at the routed key.
        route (str): Human-readable ``source -> target`` route.

    Returns:
        None.

    Raises:
        ValueError: If the routed tensor differs.
    """
    if source.shape != target.shape or source.dtype != target.dtype:
        raise ValueError(f"shape/dtype mismatch on inherited route: {route}")
    if source.device.type == "meta" or target.device.type == "meta":
        return
    if not torch.equal(source.detach().cpu(), target.detach().cpu()):
        raise ValueError(f"inherited tensor differs: {route}")


def _require_special_initializers(
    state: dict[str, torch.Tensor],
    candidate: CandidateName,
) -> None:
    """Require the candidate's exact zero-initialized residual gates.

    Args:
        state (dict[str, torch.Tensor]): Complete candidate state.
        candidate (CandidateName): Candidate cadence name.

    Returns:
        None.

    Raises:
        ValueError: If gate inventory or values differ.
    """
    gate_keys: list[str] = sorted(
        key for key in state if key.startswith("residual_gates.")
    )
    expected_gate_count: int = 1 if candidate == "one_time_addback" else 8
    if gate_keys != [
        f"residual_gates.{index}.gate" for index in range(expected_gate_count)
    ]:
        raise ValueError("candidate residual-gate inventory differs")
    gate_key: str
    for gate_key in gate_keys:
        gate: torch.Tensor = state[gate_key]  # (H,)
        if gate.device.type != "meta" and bool(torch.count_nonzero(gate)):
            raise ValueError(f"residual gate is not zero: {gate_key}")


def audit_candidate(
    source_state: dict[str, torch.Tensor],
    model: TrainingPruner,
    candidate: CandidateName,
    *,
    run_seed: int,
) -> TransferResult:
    """Audit the direct factory route and capture one publishable candidate.

    Args:
        source_state (dict[str, torch.Tensor]): Authenticated M4.1 state.
        model (TrainingPruner): Directly constructed M6.3 candidate.
        candidate (CandidateName): Expected candidate cadence.
        run_seed (int): Nonnegative ambient construction seed.

    Returns:
        TransferResult: Compact audited state and route counts.

    Raises:
        ValueError: If source/target coverage, values, cadence, or initialization
            differ from the fixed route.
    """
    if run_seed < 0 or not source_state:
        raise ValueError("source state must be nonempty and seed nonnegative")
    if model.cadence.value != candidate:
        raise ValueError("candidate model cadence differs")
    state: dict[str, torch.Tensor] = dict(model.state_dict())
    if not state:
        raise ValueError("candidate state must be nonempty")

    expected_inherited: set[str] = set()
    text_prefix_depth: int = (
        max(
            int(key.removeprefix(_SOURCE_TEXT_LAYER_PREFIX).split(".", 1)[0])
            for key in source_state
            if key.startswith(_SOURCE_TEXT_LAYER_PREFIX)
        )
        - 3
    )
    source_key: str
    source_tensor: torch.Tensor
    for source_key, source_tensor in source_state.items():
        target_key: str
        for target_key in _target_routes(source_key, text_prefix_depth):
            expected_inherited.add(target_key)
            if target_key not in state:
                raise ValueError(f"missing inherited target route: {target_key}")
            _require_exact_tensor(
                source_tensor,
                state[target_key],
                route=f"{source_key} -> {target_key}",
            )

    actual_inherited: set[str] = {
        key
        for key in state
        if key.startswith(
            (
                "adapter.",
                "text_tail.",
                "temporal_prompt.",
                "spatial_head.",
                "joint_head.",
            )
        )
    }
    if actual_inherited != expected_inherited:
        missing: set[str] = expected_inherited - actual_inherited
        unexpected: set[str] = actual_inherited - expected_inherited
        raise ValueError(
            "inherited target inventory differs: "
            f"missing={sorted(missing)[:3]} unexpected={sorted(unexpected)[:3]}"
        )
    new_keys: set[str] = set(state) - actual_inherited
    unclassified: list[str] = sorted(
        key for key in new_keys if not key.startswith(_NEW_PREFIXES)
    )
    if unclassified:
        raise ValueError(f"unclassified target keys: {unclassified[:3]}")
    _require_special_initializers(state, candidate)

    return TransferResult(
        state=state,
        run_seed=run_seed,
        source_route_count=len(source_state),
        inherited_target_count=len(actual_inherited),
        new_target_count=len(new_keys),
    )


def verify_common_state(one_time: TransferResult, every_layer: TransferResult) -> None:
    """Require identical values for every same-named candidate tensor.

    Args:
        one_time (TransferResult): One-time-add-back transfer.
        every_layer (TransferResult): Every-layer-add-back transfer.

    Returns:
        None.

    Raises:
        ValueError: If any common tensor differs.
    """
    common: set[str] = set(one_time.state) & set(every_layer.state)
    if not common:
        raise ValueError("candidate states share no keys")
    key: str
    for key in sorted(common):
        left: torch.Tensor = one_time.state[key]
        right: torch.Tensor = every_layer.state[key]
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError(f"common candidate tensor metadata differs: {key}")
        if left.device.type != "meta" and not torch.equal(left, right):
            raise ValueError(f"common candidate initialization differs: {key}")


def _seeded_build(
    source: Pruner,
    cadence: AddbackCadence,
    *,
    run_seed: int,
) -> TrainingPruner:
    """Construct one candidate without advancing the caller's CPU RNG.

    Args:
        source (Pruner): Authenticated M4.1 source model.
        cadence (AddbackCadence): Fixed target cadence.
        run_seed (int): Ambient constructor seed.

    Returns:
        TrainingPruner: Directly routed, deterministically initialized model.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(run_seed)
        return build_m41_temporal_pruner(source, cadence)


def build_both(
    source: Pruner,
    *,
    run_seed: int = 0,
) -> tuple[
    OneTimeAddbackTrainingPruner,
    EveryLayerAddbackTrainingPruner,
    TransferResult,
    TransferResult,
]:
    """Build and audit both fixed candidates from one authenticated source.

    Args:
        source (Pruner): Authenticated M4.1 native-NaFlex pruner.
        run_seed (int): Nonnegative ambient construction seed; production uses 0.

    Returns:
        tuple[OneTimeAddbackTrainingPruner, EveryLayerAddbackTrainingPruner,
        TransferResult, TransferResult]: Both models and compact transfer records.

    Raises:
        ValueError: If the seed or either exhaustive route differs.
    """
    if run_seed < 0:
        raise ValueError("run_seed must be nonnegative")
    one_model: TrainingPruner = _seeded_build(
        source, AddbackCadence.ONE_TIME, run_seed=run_seed
    )
    every_model: TrainingPruner = _seeded_build(
        source, AddbackCadence.EVERY_LAYER, run_seed=run_seed
    )
    if not isinstance(one_model, OneTimeAddbackTrainingPruner) or not isinstance(
        every_model, EveryLayerAddbackTrainingPruner
    ):
        raise TypeError("fixed candidate factory returned an unexpected model type")
    source_state: dict[str, torch.Tensor] = dict(source.state_dict())
    one_transfer: TransferResult = audit_candidate(
        source_state,
        one_model,
        "one_time_addback",
        run_seed=run_seed,
    )
    every_transfer: TransferResult = audit_candidate(
        source_state,
        every_model,
        "every_layer_addback",
        run_seed=run_seed,
    )
    verify_common_state(one_transfer, every_transfer)
    return one_model, every_model, one_transfer, every_transfer


def tensor_report(result: TransferResult) -> dict[str, object]:
    """Summarize the exhaustive route without serializing one row per tensor.

    Args:
        result (TransferResult): Audited candidate transfer.

    Returns:
        dict[str, object]: Compact passing tensor-route report.
    """
    return {
        "schema": "m6.3.1-tensor-route-v1",
        "passed": True,
        "source_route_count": result.source_route_count,
        "inherited_target_count": result.inherited_target_count,
        "new_target_count": result.new_target_count,
        "target_tensor_count": len(result.state),
    }
