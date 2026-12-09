# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""One immutable all-stage plan for M4.9.4 supervised pre-training."""

from __future__ import annotations

import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from m491.artifact import (
    file_sha256,
    json_sha256,
    load_authenticated_json,
    publish_json,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
M41_ROOT: Path = REPO_ROOT / "exprs/M4.1_pruner_pretrain"
if str(M41_ROOT) not in sys.path:
    sys.path.insert(0, str(M41_ROOT))

from m41.config import TrainingConfig  # noqa: E402

SCHEMA_VERSION: str = "m4.9.4-supervised-training-plan-v1"
SHA256_PATTERN: re.Pattern[str] = re.compile(r"[0-9a-f]{64}")
DESIGN_NAMES: frozenset[str] = frozenset(
    {"base", "text_so400m", "both_so400m", "wide_so400m"}
)


@dataclass(frozen=True, slots=True)
class ArtifactIdentity:
    """Absolute path and exact file identity for one immutable input.

    Attributes:
        path (str): Absolute path to the input file.
        sha256 (str): Exact file-byte SHA-256.
    """

    path: str
    sha256: str

    def __post_init__(self) -> None:
        """Validate the portable serialized identity.

        Raises:
            ValueError: The path is relative or the digest is malformed.
        """
        if not Path(self.path).is_absolute():
            raise ValueError("artifact paths must be absolute")
        if SHA256_PATTERN.fullmatch(self.sha256) is None:
            raise ValueError("artifact identity must contain lowercase SHA-256")

    @classmethod
    def from_path(cls, path: Path) -> ArtifactIdentity:
        """Resolve and hash one regular input file.

        Args:
            path (Path): Existing non-symlink file.

        Returns:
            ArtifactIdentity: Absolute path and current file digest.
        """
        resolved: Path = path.expanduser().resolve(strict=True)
        return cls(path=str(resolved), sha256=file_sha256(resolved))

    def authenticate(self) -> Path:
        """Verify that the input bytes still match this identity.

        Returns:
            Path: Authenticated absolute file path.

        Raises:
            ValueError: The file is absent, unsafe, or has different bytes.
        """
        path: Path = Path(self.path)
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"plan input must be a regular file: {path}")
        if file_sha256(path) != self.sha256:
            raise ValueError(f"plan input digest differs: {path}")
        return path


@dataclass(frozen=True, slots=True)
class TrainingPlan:
    """Self-authenticating model, data, cache, and recipe contract.

    Attributes:
        schema_version (str): Plan wire-format version.
        design_name (str): M4.9.1 model design.
        base_revision (str): Pinned SigLIP2 base tower revision.
        so400m_revision (str): Pinned SigLIP so400m text revision.
        world_size (int): Frozen DDP rank count.
        roster_manifest (ArtifactIdentity): M4.9.2 all-split roster manifest.
        train_vision_cache_completion (ArtifactIdentity): Training vision cache.
        train_text_cache_completion (ArtifactIdentity): Training text cache.
        stage1_microbatch_contract (ArtifactIdentity): Stage-one bucket policy.
        stage2_microbatch_contract (ArtifactIdentity): Stage-two bucket policy.
        stage3_microbatch_contract (ArtifactIdentity): Stage-three bucket policy.
        recipe (TrainingRecipe): Exact historical optimization settings.
        sha256 (str): Canonical digest of every preceding field.
    """

    schema_version: str
    design_name: str
    base_revision: str
    so400m_revision: str
    world_size: int
    roster_manifest: ArtifactIdentity
    train_vision_cache_completion: ArtifactIdentity
    train_text_cache_completion: ArtifactIdentity
    stage1_microbatch_contract: ArtifactIdentity
    stage2_microbatch_contract: ArtifactIdentity
    stage3_microbatch_contract: ArtifactIdentity
    recipe: TrainingConfig
    sha256: str

    def __post_init__(self) -> None:
        """Validate values and the canonical self digest.

        Raises:
            ValueError: A field or the plan self digest is invalid.
        """
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("unsupported M4.9.4 training plan")
        if self.design_name not in DESIGN_NAMES:
            raise ValueError("unsupported M4.9.1 design name")
        if any(
            re.fullmatch(r"[0-9a-f]{40}", revision) is None
            for revision in (self.base_revision, self.so400m_revision)
        ):
            raise ValueError("tower revisions must be full lowercase Git commits")
        if isinstance(self.world_size, bool) or self.world_size <= 0:
            raise ValueError("world_size must be a positive integer")
        if SHA256_PATTERN.fullmatch(self.sha256) is None:
            raise ValueError("plan sha256 must be lowercase SHA-256")
        if json_sha256(self.payload_without_hash()) != self.sha256:
            raise ValueError("training plan self digest differs")

    @property
    def plan_sha256(self) -> str:
        """Return the semantic name used by checkpoint and validation contracts.

        Returns:
            str: Canonical plan SHA-256.
        """
        return self.sha256

    def payload_without_hash(self) -> dict[str, Any]:
        """Return the canonical JSON payload without its self digest.

        ``Any`` is confined to this heterogeneous serialized JSON boundary.

        Returns:
            dict[str, Any]: Nested JSON-compatible plan fields.
        """
        payload: dict[str, Any] = cast(dict[str, Any], asdict(self))
        payload.pop("sha256")
        return payload

    def to_dict(self) -> dict[str, Any]:
        """Return the complete JSON-compatible plan.

        Returns:
            dict[str, Any]: Serialized plan including its self digest.
        """
        return cast(dict[str, Any], asdict(self))

    def microbatch_contract(self, stage: int) -> ArtifactIdentity:
        """Return the calibrated bucket policy for one stage.

        Args:
            stage (int): One-based stage.

        Returns:
            ArtifactIdentity: Stage-specific microbatch contract.

        Raises:
            ValueError: The stage is outside one through three.
        """
        contracts: tuple[ArtifactIdentity, ...] = (
            self.stage1_microbatch_contract,
            self.stage2_microbatch_contract,
            self.stage3_microbatch_contract,
        )
        if isinstance(stage, bool) or stage not in {1, 2, 3}:
            raise ValueError("stage must be one, two, or three")
        return contracts[stage - 1]

    def calibration_inputs_sha256(self, stage: int) -> str:
        """Hash all non-runtime inputs that determine stage memory use.

        Args:
            stage (int): One-based stage.

        Returns:
            str: Architecture, towers, roster, and cache identity digest.
        """
        if stage not in {1, 2, 3}:
            raise ValueError("stage must be one, two, or three")
        return json_sha256(
            {
                "design_name": self.design_name,
                "base_revision": self.base_revision,
                "so400m_revision": self.so400m_revision,
                "stage": stage,
                "roster_manifest_sha256": self.roster_manifest.sha256,
                "train_vision_cache_completion_sha256": (
                    self.train_vision_cache_completion.sha256 if stage == 1 else None
                ),
                "train_text_cache_completion_sha256": (
                    self.train_text_cache_completion.sha256 if stage <= 2 else None
                ),
                "effective_batch": self.recipe.effective_batch,
            }
        )

    def authenticate_inputs(self) -> None:
        """Verify every manifest and microbatch file named by the plan.

        Returns:
            None.
        """
        identities: tuple[ArtifactIdentity, ...] = (
            self.roster_manifest,
            self.train_vision_cache_completion,
            self.train_text_cache_completion,
            self.stage1_microbatch_contract,
            self.stage2_microbatch_contract,
            self.stage3_microbatch_contract,
        )
        for identity in identities:
            identity.authenticate()


def _artifact(value: object, field: str) -> ArtifactIdentity:
    """Parse one strict nested artifact identity.

    Args:
        value (object): Decoded JSON value.
        field (str): Diagnostic field name.

    Returns:
        ArtifactIdentity: Validated identity.

    Raises:
        ValueError: The object has another shape.
    """
    if not isinstance(value, dict) or set(value) != {"path", "sha256"}:
        raise ValueError(f"{field} must contain only path and sha256")
    path: object = value["path"]
    digest: object = value["sha256"]
    if not isinstance(path, str) or not isinstance(digest, str):
        raise ValueError(f"{field} fields must be strings")
    return ArtifactIdentity(path=path, sha256=digest)


def _recipe(value: object) -> TrainingConfig:
    """Parse the strict fixed recipe object.

    Args:
        value (object): Decoded JSON value.

    Returns:
        TrainingConfig: Validated fixed recipe.

    Raises:
        ValueError: Fields differ from the declared recipe.
    """
    if not isinstance(value, dict):
        raise ValueError("recipe must be an object")
    expected_keys: set[str] = set(asdict(TrainingConfig()))
    if set(value) != expected_keys:
        raise ValueError("recipe fields differ")
    head_raw: object = value.get("head_lr")
    vision_raw: object = value.get("vision_lr")
    if not isinstance(head_raw, (list, tuple)) or len(head_raw) != 3:
        raise ValueError("recipe head_lr must contain three values")
    if not isinstance(vision_raw, (list, tuple)) or len(vision_raw) != 2:
        raise ValueError("recipe vision_lr must contain two values")
    try:
        head_lr: tuple[float, float, float] = tuple(
            float(item) for item in head_raw
        )  # type: ignore[assignment]
        vision_lr: tuple[float, float] = tuple(
            float(item) for item in vision_raw
        )  # type: ignore[assignment]
        recipe: TrainingConfig = TrainingConfig(
            seed=int(value["seed"]),
            effective_batch=int(value["effective_batch"]),
            max_epochs=int(value["max_epochs"]),
            patience=int(value["patience"]),
            warmup_fraction=float(value["warmup_fraction"]),
            weight_decay=float(value["weight_decay"]),
            gradient_clip_norm=float(value["gradient_clip_norm"]),
            head_lr=head_lr,
            vision_lr=vision_lr,
            text_lr=float(value["text_lr"]),
        )
        if recipe != TrainingConfig():
            raise ValueError("M4.9.4 recipe differs from authoritative M4.1 defaults")
        return recipe
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("recipe fields are invalid") from error


def _parse_plan(raw: dict[str, Any]) -> TrainingPlan:
    """Parse one authenticated JSON mapping into a typed plan.

    Args:
        raw (dict[str, Any]): Heterogeneous JSON boundary.

    Returns:
        TrainingPlan: Validated plan.

    Raises:
        ValueError: Keys or scalar types differ.
    """
    expected: set[str] = {
        "schema_version",
        "design_name",
        "base_revision",
        "so400m_revision",
        "world_size",
        "roster_manifest",
        "train_vision_cache_completion",
        "train_text_cache_completion",
        "stage1_microbatch_contract",
        "stage2_microbatch_contract",
        "stage3_microbatch_contract",
        "recipe",
        "sha256",
    }
    if set(raw) != expected:
        raise ValueError("training plan fields differ")
    scalar_names: tuple[str, ...] = (
        "schema_version",
        "design_name",
        "base_revision",
        "so400m_revision",
        "sha256",
    )
    if any(not isinstance(raw[name], str) for name in scalar_names):
        raise ValueError("training plan text fields must be strings")
    world_size: object = raw["world_size"]
    if isinstance(world_size, bool) or not isinstance(world_size, int):
        raise ValueError("training plan world_size must be an integer")
    return TrainingPlan(
        schema_version=cast(str, raw["schema_version"]),
        design_name=cast(str, raw["design_name"]),
        base_revision=cast(str, raw["base_revision"]),
        so400m_revision=cast(str, raw["so400m_revision"]),
        world_size=world_size,
        roster_manifest=_artifact(raw["roster_manifest"], "roster_manifest"),
        train_vision_cache_completion=_artifact(
            raw["train_vision_cache_completion"], "train_vision_cache_completion"
        ),
        train_text_cache_completion=_artifact(
            raw["train_text_cache_completion"], "train_text_cache_completion"
        ),
        stage1_microbatch_contract=_artifact(
            raw["stage1_microbatch_contract"], "stage1_microbatch_contract"
        ),
        stage2_microbatch_contract=_artifact(
            raw["stage2_microbatch_contract"], "stage2_microbatch_contract"
        ),
        stage3_microbatch_contract=_artifact(
            raw["stage3_microbatch_contract"], "stage3_microbatch_contract"
        ),
        recipe=_recipe(raw["recipe"]),
        sha256=cast(str, raw["sha256"]),
    )


def load_training_plan(path: Path, expected_sha256: str | None = None) -> TrainingPlan:
    """Load, self-authenticate, and verify one all-stage plan.

    Args:
        path (Path): Canonical plan JSON.
        expected_sha256 (str | None): Optional semantic digest pinned by a
            queued job or other consumer.

    Returns:
        TrainingPlan: Authenticated typed plan.
    """
    raw: dict[str, Any] = load_authenticated_json(path, expected_sha256)
    plan: TrainingPlan = _parse_plan(raw)
    plan.authenticate_inputs()
    return plan


def write_training_plan(plan: TrainingPlan, path: Path) -> TrainingPlan:
    """Publish a new plan or accept byte-identical existing content.

    Args:
        plan (TrainingPlan): Complete typed plan.
        path (Path): New plan destination.

    Returns:
        TrainingPlan: Re-read authenticated plan.
    """
    published: dict[str, Any] = publish_json(path, plan.payload_without_hash())
    if published.get("sha256") != plan.sha256:
        raise ValueError("published plan digest differs from requested plan")
    return load_training_plan(path)


def build_training_plan(
    *,
    design_name: str,
    base_revision: str,
    so400m_revision: str,
    world_size: int,
    roster_manifest: Path,
    train_vision_cache_completion: Path,
    train_text_cache_completion: Path,
    stage1_microbatch_contract: Path,
    stage2_microbatch_contract: Path,
    stage3_microbatch_contract: Path,
) -> TrainingPlan:
    """Construct the fixed recipe plan from existing immutable inputs.

    Args:
        design_name (str): M4.9.1 architecture name.
        base_revision (str): Pinned SigLIP2 base revision.
        so400m_revision (str): Pinned so400m revision.
        world_size (int): Frozen DDP rank count.
        roster_manifest (Path): M4.9.2 roster manifest.
        train_vision_cache_completion (Path): Training vision cache completion.
        train_text_cache_completion (Path): Training text cache completion.
        stage1_microbatch_contract (Path): Stage-one bucket policy.
        stage2_microbatch_contract (Path): Stage-two bucket policy.
        stage3_microbatch_contract (Path): Stage-three bucket policy.

    Returns:
        TrainingPlan: Self-authenticating plan not yet written to disk.
    """
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "design_name": design_name,
        "base_revision": base_revision,
        "so400m_revision": so400m_revision,
        "world_size": world_size,
        "roster_manifest": asdict(ArtifactIdentity.from_path(roster_manifest)),
        "train_vision_cache_completion": asdict(
            ArtifactIdentity.from_path(train_vision_cache_completion)
        ),
        "train_text_cache_completion": asdict(
            ArtifactIdentity.from_path(train_text_cache_completion)
        ),
        "stage1_microbatch_contract": asdict(
            ArtifactIdentity.from_path(stage1_microbatch_contract)
        ),
        "stage2_microbatch_contract": asdict(
            ArtifactIdentity.from_path(stage2_microbatch_contract)
        ),
        "stage3_microbatch_contract": asdict(
            ArtifactIdentity.from_path(stage3_microbatch_contract)
        ),
        "recipe": asdict(TrainingConfig()),
    }
    return _parse_plan({**payload, "sha256": json_sha256(payload)})


__all__: list[str] = [
    "ArtifactIdentity",
    "SCHEMA_VERSION",
    "TrainingPlan",
    "build_training_plan",
    "load_training_plan",
    "write_training_plan",
]
