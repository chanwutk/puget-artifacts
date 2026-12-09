# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticated validation and stage-handoff artifacts for M4.9.5."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from _hashlib import HASH
from dataclasses import asdict, dataclass, replace
from pathlib import Path

RESULT_SCHEMA: str = "m495-validation-result-v1"
SELECTION_SCHEMA: str = "m495-stage-selection-v1"
SHA256_PATTERN: re.Pattern[str] = re.compile(r"[0-9a-f]{64}")


def file_sha256(path: Path) -> str:
    """Hash one regular file.

    Args:
        path (Path): File to hash.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    digest: HASH = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(payload: dict[str, object]) -> str:
    """Encode a JSON object deterministically.

    Args:
        payload (dict[str, object]): JSON-compatible object.

    Returns:
        str: Compact canonical JSON with a trailing newline.
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"


def _publish(path: Path, payload: dict[str, object]) -> None:
    """Create an immutable JSON artifact or accept an identical retry.

    Args:
        path (Path): Final artifact path.
        payload (dict[str, object]): Complete payload.

    Returns:
        None.

    Raises:
        RuntimeError: An existing artifact differs.
    """
    text: str = _canonical(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"artifact already exists with different bytes: {path}")
        return
    descriptor: int
    temporary: str
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path: Path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as target:
            target.write(text)
            target.flush()
            os.fsync(target.fileno())
        try:
            os.link(temporary_path, path)
        except FileExistsError:
            if path.is_symlink() or path.read_text(encoding="utf-8") != text:
                raise RuntimeError(
                    f"artifact concurrently published with different bytes: {path}"
                )
    finally:
        temporary_path.unlink(missing_ok=True)


def _digest(value: object, field: str) -> str:
    """Parse one lowercase SHA-256 value.

    Args:
        value (object): Candidate value.
        field (str): Diagnostic field name.

    Returns:
        str: Validated digest.

    Raises:
        ValueError: The value is malformed.
    """
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field} must be lowercase SHA-256")
    return value


@dataclass(frozen=True)
class ValidationResult:
    """Held-out BCE measurement for one immutable supervised checkpoint.

    Attributes:
        stage (int): Training stage, one through three.
        epoch (int): Zero-based epoch; epoch zero is a real candidate.
        training_plan_sha256 (str): Exact M4.9.4 training plan.
        validation_plan_sha256 (str): Exact M4.9.5 validation protocol.
        checkpoint (str): Absolute immutable checkpoint directory.
        checkpoint_marker_sha256 (str): Exact checkpoint marker bytes.
        policy_sha256 (str): Exact policy weight bytes.
        validation_source_sha256 (str): Immutable source manifest.
        sample_count (int): Number of held-out examples.
        validation_loss (float): Diagnostic sample-mean weighted BCE.
        macro_ap (float): Diagnostic macro average precision.
    """

    stage: int
    epoch: int
    training_plan_sha256: str
    validation_plan_sha256: str
    checkpoint: str
    checkpoint_marker_sha256: str
    policy_sha256: str
    validation_source_sha256: str
    sample_count: int
    validation_loss: float
    macro_ap: float

    def to_dict(self) -> dict[str, object]:
        """Serialize with an explicit schema.

        Returns:
            dict[str, object]: JSON-compatible payload.
        """
        return {"schema_version": RESULT_SCHEMA, **asdict(self)}


def _validate_result(result: ValidationResult) -> None:
    """Validate a result's scientific and provenance fields.

    Args:
        result (ValidationResult): Candidate result.

    Returns:
        None.

    Raises:
        ValueError: A field is invalid.
    """
    if result.stage not in {1, 2, 3} or result.epoch < 0:
        raise ValueError("validation stage/epoch is invalid")
    if not Path(result.checkpoint).is_absolute() or result.sample_count <= 0:
        raise ValueError("validation checkpoint/count is invalid")
    for field in (
        "training_plan_sha256",
        "validation_plan_sha256",
        "checkpoint_marker_sha256",
        "policy_sha256",
        "validation_source_sha256",
    ):
        _digest(getattr(result, field), field)
    if not math.isfinite(result.validation_loss) or result.validation_loss < 0.0:
        raise ValueError("validation loss must be finite and nonnegative")
    if not math.isfinite(result.macro_ap) or not 0.0 <= result.macro_ap <= 1.0:
        raise ValueError("macro AP must be in [0, 1]")


def load_result(path: Path) -> ValidationResult:
    """Load and validate one result artifact.

    Args:
        path (Path): Result JSON.

    Returns:
        ValidationResult: Parsed result.

    Raises:
        ValueError: Schema or fields differ.
    """
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != RESULT_SCHEMA:
        raise ValueError("unsupported M4.9.5 validation result")
    fields: dict[str, object] = dict(raw)
    fields.pop("schema_version")
    try:
        result: ValidationResult = ValidationResult(
            **fields  # pyright: ignore[reportArgumentType]
        )
    except TypeError as error:
        raise ValueError("validation result fields differ") from error
    _validate_result(result)
    return result


def publish_result(path: Path, result: ValidationResult) -> None:
    """Publish one immutable validation result.

    Args:
        path (Path): Final result path.
        result (ValidationResult): Validated result.

    Returns:
        None.
    """
    _validate_result(result)
    _publish(path, result.to_dict())


@dataclass(frozen=True)
class StageSelection:
    """Terminal macro-AP-selected handoff for one M4.9 stage.

    Attributes:
        stage (int): Completed stage.
        status (str): Terminal status, always ``complete``.
        training_plan_sha256 (str): Exact training plan.
        validation_plan_sha256 (str): Exact validation plan.
        best_epoch (int): Earliest maximum-macro-AP epoch used for promotion.
        best_macro_ap (float): Winning macro AP.
        best_loss_epoch (int): Earliest strict BCE minimum.
        best_validation_loss (float): Winning weighted BCE loss.
        last_epoch (int): Last validated epoch before stopping.
        patience_count (int): Consecutive macro-AP non-improvements at termination.
        stop_reason (str): ``patience`` or ``max_epochs``.
        validation_result (str): Absolute winning result JSON.
        validation_result_sha256 (str): Exact winning result bytes.
        checkpoint (str): Absolute winning checkpoint directory.
        checkpoint_marker_sha256 (str): Exact checkpoint marker bytes.
        policy_sha256 (str): Exact policy bytes.
        sha256 (str): Canonical digest of every preceding field.
    """

    stage: int
    status: str
    training_plan_sha256: str
    validation_plan_sha256: str
    best_epoch: int
    best_macro_ap: float
    best_loss_epoch: int
    best_validation_loss: float
    last_epoch: int
    patience_count: int
    stop_reason: str
    validation_result: str
    validation_result_sha256: str
    checkpoint: str
    checkpoint_marker_sha256: str
    policy_sha256: str
    sha256: str

    def to_dict(self) -> dict[str, object]:
        """Serialize with an explicit schema.

        Returns:
            dict[str, object]: JSON-compatible payload.
        """
        return {"schema_version": SELECTION_SCHEMA, **asdict(self)}

    def payload(self) -> dict[str, object]:
        """Return the self-digested fields.

        Returns:
            dict[str, object]: Payload excluding ``sha256``.
        """
        payload: dict[str, object] = self.to_dict()
        payload.pop("sha256")
        return payload


def _validate_selection(value: StageSelection) -> None:
    """Validate one terminal handoff.

    Args:
        value (StageSelection): Candidate selection.

    Returns:
        None.

    Raises:
        ValueError: A field is invalid.
    """
    if (
        value.stage not in {1, 2, 3}
        or not 0 <= value.best_epoch <= value.last_epoch
        or not 0 <= value.best_loss_epoch <= value.last_epoch
    ):
        raise ValueError("selection stage/epochs are invalid")
    if value.status != "complete":
        raise ValueError("selection status must be complete")
    if value.stop_reason not in {"patience", "max_epochs"}:
        raise ValueError("selection stop reason is invalid")
    if (
        value.patience_count < 0
        or not math.isfinite(value.best_validation_loss)
        or not math.isfinite(value.best_macro_ap)
        or not 0.0 <= value.best_macro_ap <= 1.0
    ):
        raise ValueError("selection loss/patience is invalid")
    if (
        not Path(value.validation_result).is_absolute()
        or not Path(value.checkpoint).is_absolute()
    ):
        raise ValueError("selection paths must be absolute")
    for field in (
        "training_plan_sha256",
        "validation_plan_sha256",
        "validation_result_sha256",
        "checkpoint_marker_sha256",
        "policy_sha256",
        "sha256",
    ):
        _digest(getattr(value, field), field)
    observed: str = hashlib.sha256(
        json.dumps(value.payload(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    if value.sha256 != observed:
        raise ValueError("selection self-digest differs")


def publish_selection(path: Path, value: StageSelection) -> None:
    """Publish one immutable terminal handoff.

    Args:
        path (Path): Final ``best.json`` path.
        value (StageSelection): Complete handoff.

    Returns:
        None.
    """
    _validate_selection(value)
    _publish(path, value.to_dict())


def seal_selection(value: StageSelection) -> StageSelection:
    """Return a selection carrying its canonical self-digest.

    Args:
        value (StageSelection): Selection whose digest may be empty.

    Returns:
        StageSelection: Copy with the canonical digest.
    """
    unsigned: StageSelection = replace(value, sha256="")
    digest: str = hashlib.sha256(
        json.dumps(unsigned.payload(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    return replace(unsigned, sha256=digest)


def load_selection(
    path: Path,
    *,
    expected_training_plan_sha256: str | None = None,
    expected_validation_plan_sha256: str | None = None,
    expected_stage: int | None = None,
) -> StageSelection:
    """Load one terminal handoff.

    Args:
        path (Path): Selection JSON.
        expected_training_plan_sha256 (str | None): Optional exact run identity.
        expected_validation_plan_sha256 (str | None): Optional validation identity.
        expected_stage (int | None): Optional exact stage.

    Returns:
        StageSelection: Parsed handoff.

    Raises:
        ValueError: Schema or fields differ.
    """
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != SELECTION_SCHEMA:
        raise ValueError("unsupported M4.9.5 stage selection")
    fields: dict[str, object] = dict(raw)
    fields.pop("schema_version")
    try:
        value: StageSelection = StageSelection(
            **fields  # pyright: ignore[reportArgumentType]
        )
    except TypeError as error:
        raise ValueError("selection fields differ") from error
    _validate_selection(value)
    if (
        expected_training_plan_sha256 is not None
        and value.training_plan_sha256 != expected_training_plan_sha256
    ):
        raise ValueError("selection training plan differs")
    if (
        expected_validation_plan_sha256 is not None
        and value.validation_plan_sha256 != expected_validation_plan_sha256
    ):
        raise ValueError("selection validation plan differs")
    if expected_stage is not None and value.stage != expected_stage:
        raise ValueError("selection stage differs")
    return value


def authenticate_selection_payload(value: StageSelection) -> ValidationResult:
    """Authenticate the result and checkpoint selected for stage handoff.

    Args:
        value (StageSelection): Structurally validated terminal selection.

    Returns:
        ValidationResult: Authenticated selected validation result.

    Raises:
        ValueError: A referenced path, digest, or identity differs.
    """
    _validate_selection(value)
    result_path: Path = Path(value.validation_result)
    checkpoint: Path = Path(value.checkpoint)
    marker: Path = checkpoint / "checkpoint.json"
    policy: Path = checkpoint / "policy.pt"
    if result_path.is_symlink() or not result_path.is_file():
        raise ValueError("selected validation result is not a regular file")
    if checkpoint.is_symlink() or not checkpoint.is_dir():
        raise ValueError("selected checkpoint is not a regular directory")
    for path, label in ((marker, "checkpoint marker"), (policy, "policy")):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"selected {label} is not a regular file")
    if file_sha256(result_path) != value.validation_result_sha256:
        raise ValueError("selected validation result digest differs")
    result: ValidationResult = load_result(result_path)
    if (
        result.training_plan_sha256 != value.training_plan_sha256
        or result.validation_plan_sha256 != value.validation_plan_sha256
        or result.stage != value.stage
        or result.epoch != value.best_epoch
        or Path(result.checkpoint) != checkpoint
    ):
        raise ValueError("selected validation result identity differs")
    if (
        result.checkpoint_marker_sha256 != value.checkpoint_marker_sha256
        or file_sha256(marker) != value.checkpoint_marker_sha256
    ):
        raise ValueError("selected checkpoint marker digest differs")
    if (
        result.policy_sha256 != value.policy_sha256
        or file_sha256(policy) != value.policy_sha256
    ):
        raise ValueError("selected policy digest differs")
    if result.macro_ap != value.best_macro_ap:
        raise ValueError("selected validation macro AP differs")
    return result
