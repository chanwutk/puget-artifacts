# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticate the two disposable 520-step pre-production pilots."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from .json_utils import canonical_json
from .protocols import PILOT_OPTIMIZER_STEPS
from .publication import publish_create_only_json
from .schema import Architecture, ARCHITECTURES

PILOT_COMPLETION_SCHEMA_VERSION: str = "m634-pilot-completion-v2"
PILOT_GATE_SCHEMA_VERSION: str = "m634-pilot-gate-v2"
PILOT_WORLD_SIZE: int = 4
PILOT_RECOVERY_STEPS: frozenset[int] = frozenset({300, PILOT_OPTIMIZER_STEPS})

_COMPLETION_FIELDS: frozenset[str] = frozenset(
    {
        "schema_version",
        "architecture",
        "optimizer_steps",
        "run_plan_sha256",
        "training_contract_sha256",
        "shared_contract_sha256",
        "recovery_checkpoint",
    }
)
_GATE_FIELDS: frozenset[str] = frozenset(
    {"schema_version", "optimizer_steps", "completions"}
)
_GATE_RECORD_FIELDS: frozenset[str] = frozenset(
    {
        "architecture",
        "completion_sha256",
        "training_contract_sha256",
        "shared_contract_sha256",
    }
)


def _require_sha256(value: object, field: str) -> str:
    """Require one lowercase SHA-256 string.

    Args:
        value (object): Candidate digest.
        field (str): Diagnostic field name.

    Returns:
        str: Validated digest.

    Raises:
        RuntimeError: The value is not a lowercase SHA-256 digest.
    """
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise RuntimeError(f"pilot {field} is not SHA-256")
    return value


def _mapping(value: object, field: str) -> dict[str, object]:
    """Narrow one pilot mapping.

    Args:
        value (object): Candidate value.
        field (str): Diagnostic field name.

    Returns:
        dict[str, object]: Narrowed mapping.

    Raises:
        RuntimeError: The value is not a mapping.
    """
    if not isinstance(value, dict):
        raise RuntimeError(f"pilot {field} must be an object")
    return cast(dict[str, object], value)


def _training_contract(plan: Mapping[str, object]) -> dict[str, object]:
    """Extract every lifecycle-independent field affecting one training run.

    Args:
        plan (Mapping[str, object]): Authenticated pilot or production plan.

    Returns:
        dict[str, object]: Architecture-specific training contract.

    Raises:
        RuntimeError: The plan is incomplete or not all-as-is on four ranks.
    """
    request: dict[str, object] = _mapping(plan.get("request"), "plan request")
    geometry: dict[str, object] = _mapping(plan.get("geometry"), "plan geometry")
    if (
        request.get("architecture") not in ARCHITECTURES
        or plan.get("view") != "all_as_is"
        or geometry.get("world_size") != PILOT_WORLD_SIZE
        or geometry.get("nodes") != 1
        or geometry.get("gpus_per_node") != PILOT_WORLD_SIZE
    ):
        raise RuntimeError("pilot requires all_as_is on one four-GPU node")
    fields: tuple[str, ...] = (
        "request",
        "view",
        "inputs",
        "caches",
        "reproducibility",
        "geometry",
        "optimizer",
        "text_tower",
        "class_masses",
        "seed",
    )
    if any(field not in plan for field in fields):
        raise RuntimeError("pilot training contract is incomplete")
    return {field: plan[field] for field in fields}


def _contract_sha256(plan: Mapping[str, object], *, shared: bool) -> str:
    """Hash the exact or architecture-neutral training contract.

    Args:
        plan (Mapping[str, object]): Authenticated run plan.
        shared (bool): Remove only architecture and candidate when true.

    Returns:
        str: Canonical contract SHA-256.
    """
    contract: dict[str, object] = _training_contract(plan)
    if shared:
        request: dict[str, object] = dict(
            _mapping(contract["request"], "contract request")
        )
        inputs: dict[str, object] = dict(
            _mapping(contract["inputs"], "contract inputs")
        )
        request.pop("architecture")
        inputs.pop("candidate_directory_sha256")
        contract["request"] = request
        contract["inputs"] = inputs
    return hashlib.sha256(canonical_json(contract).encode("utf-8")).hexdigest()


def _validate_completion(value: object) -> dict[str, object]:
    """Validate one parsed or embedded pilot completion.

    Args:
        value (object): Candidate completion mapping.

    Returns:
        dict[str, object]: Validated completion payload.

    Raises:
        RuntimeError: Schema, step count, digest, or checkpoint differs.
    """
    payload: dict[str, object] = _mapping(value, "completion")
    checkpoint: dict[str, object] = _mapping(
        payload.get("recovery_checkpoint"), "recovery checkpoint"
    )
    run_plan_sha256: str = _require_sha256(
        payload.get("run_plan_sha256"), "run-plan digest"
    )
    checkpoint_step: object = checkpoint.get("step")
    checkpoint_world_size: object = checkpoint.get("world_size")
    if (
        set(payload) != _COMPLETION_FIELDS
        or payload.get("schema_version") != PILOT_COMPLETION_SCHEMA_VERSION
        or payload.get("architecture") not in ARCHITECTURES
        or payload.get("optimizer_steps") != PILOT_OPTIMIZER_STEPS
        or checkpoint.get("schema_version") != "m634-hf-checkpoint-v2"
        or checkpoint.get("run_plan_sha256") != run_plan_sha256
        or isinstance(checkpoint_step, bool)
        or not isinstance(checkpoint_step, int)
        or checkpoint_step not in PILOT_RECOVERY_STEPS
        or checkpoint.get("epoch") is not None
        or isinstance(checkpoint_world_size, bool)
        or not isinstance(checkpoint_world_size, int)
        or checkpoint_world_size != PILOT_WORLD_SIZE
    ):
        raise RuntimeError("pilot completion did not authenticate 520 steps")
    _require_sha256(payload.get("training_contract_sha256"), "training contract")
    _require_sha256(payload.get("shared_contract_sha256"), "shared contract")
    return payload


def pilot_completion_payload(
    plan: Mapping[str, object],
    *,
    run_plan_sha256: str,
    global_step: int,
    recovery_checkpoint: Mapping[str, object],
) -> dict[str, object]:
    """Build the marker published only after a pilot returns successfully.

    Args:
        plan (Mapping[str, object]): Authenticated pilot run plan.
        run_plan_sha256 (str): Exact run-plan byte digest.
        global_step (int): Final Hugging Face Trainer optimizer step.
        recovery_checkpoint (Mapping[str, object]): Latest authenticated save.

    Returns:
        dict[str, object]: Validated completion payload.

    Raises:
        RuntimeError: Lifecycle, step count, contract, or checkpoint differs.
    """
    if (
        plan.get("status") != "pilot"
        or plan.get("optimizer_steps") != PILOT_OPTIMIZER_STEPS
        or plan.get("validation_ready") is not False
        or global_step != PILOT_OPTIMIZER_STEPS
    ):
        raise RuntimeError("pilot run did not reach its frozen stopping condition")
    contract: dict[str, object] = _training_contract(plan)
    request: dict[str, object] = _mapping(contract["request"], "contract request")
    payload: dict[str, object] = {
        "schema_version": PILOT_COMPLETION_SCHEMA_VERSION,
        "architecture": request["architecture"],
        "optimizer_steps": PILOT_OPTIMIZER_STEPS,
        "run_plan_sha256": _require_sha256(run_plan_sha256, "run-plan digest"),
        "training_contract_sha256": _contract_sha256(plan, shared=False),
        "shared_contract_sha256": _contract_sha256(plan, shared=True),
        "recovery_checkpoint": dict(recovery_checkpoint),
    }
    return _validate_completion(payload)


def publish_pilot_completion(
    path: Path,
    plan: Mapping[str, object],
    *,
    run_plan_sha256: str,
    global_step: int,
    recovery_checkpoint: Mapping[str, object],
) -> None:
    """Create the completion once while allowing an exact idempotent retry.

    Args:
        path (Path): Completion destination.
        plan (Mapping[str, object]): Authenticated pilot plan.
        run_plan_sha256 (str): Exact run-plan byte digest.
        global_step (int): Final Trainer optimizer step.
        recovery_checkpoint (Mapping[str, object]): Latest authenticated save.

    Returns:
        None.
    """
    publish_create_only_json(
        path,
        pilot_completion_payload(
            plan,
            run_plan_sha256=run_plan_sha256,
            global_step=global_step,
            recovery_checkpoint=recovery_checkpoint,
        ),
        label="pilot completion",
    )


def _load_canonical(path: Path, expected_sha256: str, *, label: str) -> object:
    """Load one absolute, exact-byte canonical JSON artifact.

    Args:
        path (Path): Artifact path.
        expected_sha256 (str): Exact byte digest.
        label (str): Diagnostic artifact name.

    Returns:
        object: Parsed JSON value.

    Raises:
        RuntimeError: Path, digest, encoding, or canonical form differs.
    """
    _require_sha256(expected_sha256, f"{label} digest")
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise RuntimeError(f"pilot {label} path is missing, unsafe, or relative")
    try:
        raw: bytes = path.read_bytes()
        value: object = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"pilot {label} is unreadable") from error
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise RuntimeError(f"pilot {label} digest mismatch")
    if raw != (canonical_json(value) + "\n").encode("utf-8"):
        raise RuntimeError(f"pilot {label} is not canonical JSON")
    return value


def load_pilot_completion(path: Path, *, expected_sha256: str) -> dict[str, object]:
    """Load one canonical exact-byte pilot completion.

    Args:
        path (Path): Absolute completion path.
        expected_sha256 (str): Externally pinned exact-byte digest.

    Returns:
        dict[str, object]: Validated completion payload.

    Raises:
        RuntimeError: Artifact bytes or completion contract differs.
    """
    return _validate_completion(
        _load_canonical(path, expected_sha256, label="completion")
    )


def pilot_gate_payload(
    completions: Mapping[Architecture, tuple[Mapping[str, object], str]],
) -> dict[str, object]:
    """Combine both successful architecture completions into one gate.

    Args:
        completions (Mapping[Architecture, tuple[Mapping[str, object], str]]):
            Completion payload and exact byte digest for each architecture.

    Returns:
        dict[str, object]: Canonical two-pilot gate payload.

    Raises:
        RuntimeError: Coverage, digest, or shared contract differs.
    """
    if set(completions) != set(ARCHITECTURES):
        raise RuntimeError("pilot gate requires both architectures")
    records: list[dict[str, object]] = []
    shared_contract_sha256: str | None = None
    for architecture in ARCHITECTURES:
        raw_payload, raw_digest = completions[architecture]
        payload: dict[str, object] = _validate_completion(dict(raw_payload))
        digest: str = _require_sha256(raw_digest, "completion digest")
        observed_digest: str = hashlib.sha256(
            (canonical_json(payload) + "\n").encode("utf-8")
        ).hexdigest()
        current_shared: str = cast(str, payload["shared_contract_sha256"])
        if payload.get("architecture") != architecture or observed_digest != digest:
            raise RuntimeError("pilot completion identity differs from its gate")
        if shared_contract_sha256 is None:
            shared_contract_sha256 = current_shared
        elif current_shared != shared_contract_sha256:
            raise RuntimeError("pilot architectures used different training contracts")
        records.append(
            {
                "architecture": architecture,
                "completion_sha256": digest,
                "training_contract_sha256": payload["training_contract_sha256"],
                "shared_contract_sha256": current_shared,
            }
        )
    return {
        "schema_version": PILOT_GATE_SCHEMA_VERSION,
        "optimizer_steps": PILOT_OPTIMIZER_STEPS,
        "completions": records,
    }


def load_pilot_gate(path: Path, *, expected_sha256: str) -> dict[str, object]:
    """Load one canonical gate proving both pilots completed.

    Args:
        path (Path): Absolute pilot-gate path.
        expected_sha256 (str): Externally pinned exact-byte digest.

    Returns:
        dict[str, object]: Validated gate payload.

    Raises:
        RuntimeError: Artifact bytes, schema, or embedded completions differ.
    """
    gate: dict[str, object] = _mapping(
        _load_canonical(path, expected_sha256, label="gate"), "gate"
    )
    records_value: object = gate.get("completions")
    if (
        set(gate) != _GATE_FIELDS
        or gate.get("schema_version") != PILOT_GATE_SCHEMA_VERSION
        or gate.get("optimizer_steps") != PILOT_OPTIMIZER_STEPS
        or not isinstance(records_value, list)
        or len(records_value) != len(ARCHITECTURES)
    ):
        raise RuntimeError("pilot gate contract differs")
    architectures: set[object] = set()
    shared_contract_sha256: str | None = None
    for record_value in records_value:
        record: dict[str, object] = _mapping(record_value, "gate completion")
        architecture: object = record.get("architecture")
        current_shared: str = _require_sha256(
            record.get("shared_contract_sha256"), "shared contract"
        )
        if (
            set(record) != _GATE_RECORD_FIELDS
            or architecture not in ARCHITECTURES
            or architecture in architectures
        ):
            raise RuntimeError("pilot gate completion record differs")
        _require_sha256(record.get("completion_sha256"), "completion digest")
        _require_sha256(record.get("training_contract_sha256"), "training contract")
        architectures.add(architecture)
        if shared_contract_sha256 is None:
            shared_contract_sha256 = current_shared
        elif current_shared != shared_contract_sha256:
            raise RuntimeError("pilot architectures used different training contracts")
    if architectures != set(ARCHITECTURES):
        raise RuntimeError("pilot gate requires both architectures")
    return gate


def require_pilot_gate_matches_plan(
    gate: Mapping[str, object], plan: Mapping[str, object]
) -> None:
    """Bind one endorsed all-data plan to the successful two-pilot gate.

    Args:
        gate (Mapping[str, object]): Validated two-pilot gate.
        plan (Mapping[str, object]): Authenticated all-data production plan.

    Returns:
        None.

    Raises:
        RuntimeError: Lifecycle or any training-contract field differs.
    """
    if plan.get("status") != "endorsed" or plan.get("optimizer_steps") is not None:
        raise RuntimeError("pilot gate requires an endorsed production plan")
    contract: dict[str, object] = _training_contract(plan)
    request: dict[str, object] = _mapping(contract["request"], "plan request")
    architecture: object = request.get("architecture")
    records: object = gate.get("completions")
    if not isinstance(records, list):
        raise RuntimeError("pilot gate lacks completion records")
    matching: list[dict[str, object]] = [
        _mapping(record, "gate completion")
        for record in records
        if isinstance(record, dict) and record.get("architecture") == architecture
    ]
    if len(matching) != 1:
        raise RuntimeError("pilot gate lacks the production architecture")
    if matching[0].get("training_contract_sha256") != _contract_sha256(
        plan, shared=False
    ):
        raise RuntimeError("pilot gate differs from the production run plan")
