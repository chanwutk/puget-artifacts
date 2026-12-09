# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Immutable M6.3.4 run-plan construction and authentication."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import cast, Mapping

from .cache import (
    CacheBinding,
    TEXT_CACHE_REPRESENTATION,
    VISION_PREFIX_CACHE_REPRESENTATION,
)
from .json_utils import canonical_json
from .loss import ClassMass
from .optimizer import OptimizerPeaks
from .protocols import PILOT_OPTIMIZER_STEPS
from .schema import (
    Architecture,
    ARCHITECTURES,
    CATEGORY_MODES,
    CategoryMode,
    DATASET_SIZES,
    DatasetSize,
    HeadName,
    InputDigests,
    make_view,
    ReproducibilityDigests,
    SourceKind,
    ViewName,
)

RUN_PLAN_SCHEMA_VERSION: str = "m634-run-plan-v8"
# New cut-point plans cannot be resumed by a full-vision-cache trainer.
VISION_TAIL_RUN_PLAN_SCHEMA_VERSION: str = "m634-run-plan-v9"
# Native views run the same frozen prefix online; half-resolution stays cached.
HYBRID_RUN_PLAN_SCHEMA_VERSION: str = "m634-run-plan-v10"
# Fixed boundary shared by plan publication and validation.
VISION_TAIL_CONTRACT: dict[str, object] = {
    "prefix_depth": 6,
    "tail_depth": 2,
    "cache_representation": VISION_PREFIX_CACHE_REPRESENTATION,
    "tail_shared_by_pruner_paths": True,
}


def online_vision_roster_dir_from_plan(payload: Mapping[str, object]) -> Path | None:
    """Read the authenticated opt-in roster for native-resolution decoding.

    Args:
        payload (Mapping[str, object]): Authenticated training run plan.

    Returns:
        Path | None: Absolute roster path for hybrid execution, otherwise None.

    Raises:
        RuntimeError: The hybrid schema or roster path is inconsistent.
    """
    contract: object = payload.get("vision_tower")
    if payload.get("schema_version") != HYBRID_RUN_PLAN_SCHEMA_VERSION:
        if isinstance(contract, dict) and "online_roster_dir" in contract:
            raise RuntimeError("online vision requires the hybrid run-plan schema")
        return None
    directory: object = (
        contract.get("online_roster_dir") if isinstance(contract, dict) else None
    )
    if not isinstance(directory, str) or not Path(directory).is_absolute():
        raise RuntimeError("hybrid run plan requires an absolute online roster")
    return Path(directory)


def vision_prefix_depth_from_plan(payload: Mapping[str, object]) -> int:
    """Read the authenticated vision cache cut, preserving legacy full caching.

    Args:
        payload (Mapping[str, object]): Authenticated training run plan.

    Returns:
        int: Six for a live two-block suffix, otherwise eight.

    Raises:
        RuntimeError: The vision contract or schema is inconsistent.
    """
    contract: object = payload.get("vision_tower")
    online_roster: Path | None = online_vision_roster_dir_from_plan(payload)
    if contract is None:
        if payload.get("schema_version") in {
            VISION_TAIL_RUN_PLAN_SCHEMA_VERSION,
            HYBRID_RUN_PLAN_SCHEMA_VERSION,
        }:
            raise RuntimeError("live-vision run plan lacks its cache boundary")
        return 8
    expected: dict[str, object] = dict(VISION_TAIL_CONTRACT)
    expected_schema: str = VISION_TAIL_RUN_PLAN_SCHEMA_VERSION
    if online_roster is not None:
        expected["online_roster_dir"] = str(online_roster)
        expected_schema = HYBRID_RUN_PLAN_SCHEMA_VERSION
    if contract != expected or payload.get("schema_version") != expected_schema:
        raise RuntimeError("run plan vision tower boundary is invalid")
    return 6


def text_tower_contract(source_kind: SourceKind = "m41") -> dict[str, object]:
    """Return the frozen prefix/live-tail boundary recorded by every run.

    Args:
        source_kind (SourceKind): Inherited tower architecture; default preserves v1.

    Returns:
        dict[str, object]: Exact text-tower execution and cache contract.

    Raises:
        ValueError: The inherited tower architecture is unsupported.
    """
    contract: dict[str, object] = {
        "prefix_depth": 8,
        "tail_depth": 4,
        "cache_representation": TEXT_CACHE_REPRESENTATION,
        "tail_shared_by_query_paths": True,
    }
    if source_kind == "m49_text_so400m":
        contract.update(
            source_kind=source_kind,
            prefix_depth=23,
            layer_count=27,
            hidden_size=1152,
            cache_representation="siglip2_post_block_22_fp32",
        )
    elif source_kind != "m41":
        raise ValueError("unsupported inherited text tower")
    return contract


def source_kind_from_plan(payload: Mapping[str, object]) -> SourceKind:
    """Validate the pinned text boundary and recover its source architecture.

    Args:
        payload (Mapping[str, object]): Authenticated training run plan.

    Returns:
        SourceKind: V1 or SO400M source architecture.

    Raises:
        RuntimeError: The text boundary is missing or inconsistent.
    """
    contract: object = payload.get("text_tower")
    if not isinstance(contract, dict):
        raise RuntimeError("run plan text tower is absent")
    kind: object = contract.get("source_kind", "m41")
    if kind not in {"m41", "m49_text_so400m"}:
        raise RuntimeError("run plan text tower source is unsupported")
    source_kind: SourceKind = cast(SourceKind, kind)
    if contract != text_tower_contract(source_kind):
        raise RuntimeError("run plan text tower boundary differs from its source")
    return source_kind


INITIAL_EPOCHS: int = 10
INITIAL_SEED: int = 0
TARGET_NODES: int = 1
TARGET_GPUS_PER_NODE: int = 4
TARGET_EFFECTIVE_BATCH: int = 32
# The previous production rates are reused, not selected by a new calibration.
FIXED_INHERITED_PEAK: float = 1e-5
FIXED_NEW_PATH_PEAK: float = 1e-4
# V2 lowers every role to one tenth of the completed v1 recipe.
V2_FIXED_PEAKS: OptimizerPeaks = OptimizerPeaks(1e-6, 1e-5, 2.5e-8)
# Match the existing low text-tail rate when opening the two vision blocks.
V2_VISION_TAIL_LEARNING_RATE: float = V2_FIXED_PEAKS.text_tail


@dataclass(frozen=True)
class BatchGeometry:
    """Frozen common distributed batch geometry.

    Attributes:
        nodes (int): Authenticated SLURM node count.
        gpus_per_node (int): Authenticated local DDP process count.
        world_size (int): DDP process count.
        microbatch_per_rank (int): Common per-rank microbatch.
        gradient_accumulation (int): Optimizer-step accumulation count.
        effective_batch (int): Global effective batch.
    """

    nodes: int
    gpus_per_node: int
    world_size: int
    microbatch_per_rank: int
    gradient_accumulation: int
    effective_batch: int

    def __post_init__(self) -> None:
        """Validate the production target and integral accumulation.

        Returns:
            None.

        Raises:
            ValueError: Geometry differs from the smoke contract.
        """
        if (
            self.nodes <= 0
            or not 1 <= self.gpus_per_node <= 8
            or self.world_size != self.nodes * self.gpus_per_node
        ):
            raise ValueError("M6.3.4 node/GPU topology is inconsistent")
        if self.microbatch_per_rank not in {1, 2, 4, 8}:
            raise ValueError("microbatch must be a smoke-tested power of two")
        if self.effective_batch != TARGET_EFFECTIVE_BATCH:
            raise ValueError("initial effective batch must be 32")
        if (
            self.world_size * self.microbatch_per_rank * self.gradient_accumulation
            != self.effective_batch
        ):
            raise ValueError("gradient accumulation does not produce effective batch")

    @classmethod
    def from_microbatch(
        cls,
        microbatch_per_rank: int,
        *,
        nodes: int = TARGET_NODES,
        gpus_per_node: int = TARGET_GPUS_PER_NODE,
    ) -> BatchGeometry:
        """Derive accumulation from the selected common microbatch.

        Args:
            microbatch_per_rank (int): Common per-rank microbatch.
            nodes (int): Authenticated node count.
            gpus_per_node (int): Authenticated GPU/process count per node.

        Returns:
            BatchGeometry: Frozen topology with effective batch 32.

        Raises:
            ValueError: Microbatch does not divide the target.
        """
        world_size: int = nodes * gpus_per_node
        denominator: int = world_size * microbatch_per_rank
        if (
            nodes <= 0
            or not 1 <= gpus_per_node <= 8
            or microbatch_per_rank <= 0
            or TARGET_EFFECTIVE_BATCH % denominator != 0
        ):
            raise ValueError("microbatch does not yield integral accumulation")
        return cls(
            nodes=nodes,
            gpus_per_node=gpus_per_node,
            world_size=world_size,
            microbatch_per_rank=microbatch_per_rank,
            gradient_accumulation=TARGET_EFFECTIVE_BATCH // denominator,
            effective_batch=TARGET_EFFECTIVE_BATCH,
        )


@dataclass(frozen=True)
class RunRequest:
    """One explicit architecture/mode/size launcher request.

    Attributes:
        architecture (Architecture): Add-back cadence.
        mode (CategoryMode): Temporal-only or all-category data.
        size (DatasetSize): S, L, or provisional as-is size.
    """

    architecture: Architecture
    mode: CategoryMode
    size: DatasetSize

    def __post_init__(self) -> None:
        """Validate all explicit selection axes.

        Returns:
            None.

        Raises:
            ValueError: Any selection is unsupported.
        """
        if self.architecture not in ARCHITECTURES:
            raise ValueError("unsupported architecture")
        if self.mode not in CATEGORY_MODES:
            raise ValueError("unsupported category mode")
        if self.size not in DATASET_SIZES:
            raise ValueError("unsupported dataset size")

    @property
    def view(self) -> ViewName:
        """Return the exact M6.3.2/M6.3.3 view name.

        Returns:
            ViewName: Explicit selected view.
        """
        return make_view(self.mode, self.size)


@dataclass(frozen=True)
class RunPlan:
    """Frozen training-only contract authenticated by canonical JSON.

    Attributes:
        request (RunRequest): Explicit architecture and view axes.
        inputs (InputDigests): Exact upstream identities.
        caches (CacheBinding): Authenticated frozen tower cache manifests.
        reproducibility (ReproducibilityDigests): Source/environment/freeze proof.
        geometry (BatchGeometry): Frozen execution geometry.
        peaks (OptimizerPeaks): Fixed or calibration-selected linked rates.
        class_masses (Mapping[HeadName, ClassMass]): Three exact view masses.
        status (str): Calibration, pilot, speculative, endorsed, or fixed run.
        optimizer_steps (int | None): Pilot-only stopping condition.
        calibration_slice_sha256 (str | None): Calibration-only row selection.
        seed (int): Frozen stochastic seed.
        epochs (int): Fresh-run epoch limit.
        source_kind (SourceKind): Inherited model/text tower, defaulting to v1.
        vision_prefix_depth (int): Frozen vision cache cut; eight for legacy
            training or six with a live two-block suffix.
        online_vision_roster_dir (str | None): Native-view decoding roster; None
            preserves full-cache plans byte-for-byte.
    """

    request: RunRequest
    inputs: InputDigests
    caches: CacheBinding
    reproducibility: ReproducibilityDigests
    geometry: BatchGeometry
    peaks: OptimizerPeaks
    class_masses: Mapping[HeadName, ClassMass]
    status: str = "speculative"
    optimizer_steps: int | None = None
    calibration_slice_sha256: str | None = None
    seed: int = INITIAL_SEED
    epochs: int = INITIAL_EPOCHS
    source_kind: SourceKind = "m41"
    vision_prefix_depth: int = 8
    online_vision_roster_dir: str | None = None

    def __post_init__(self) -> None:
        """Validate immutable training-only fields.

        Returns:
            None.

        Raises:
            ValueError: A field violates the frozen run contract.
        """
        if self.seed != INITIAL_SEED or self.epochs != INITIAL_EPOCHS:
            raise ValueError("M6.3.4 seed and epoch count are frozen at 0 and 10")
        text_tower_contract(self.source_kind)
        if self.vision_prefix_depth not in {6, 8} or (
            (self.vision_prefix_depth == 6) != (self.peaks.vision_tail is not None)
        ):
            raise ValueError("vision prefix and live-tail learning rate disagree")
        if self.online_vision_roster_dir is not None and (
            self.vision_prefix_depth != 6
            or self.geometry.microbatch_per_rank != 1
            or not Path(self.online_vision_roster_dir).is_absolute()
        ):
            raise ValueError(
                "hybrid vision requires prefix six, microbatch one, and an absolute roster"
            )
        if set(self.class_masses) != {"spatial", "temporal", "joint"}:
            raise ValueError("run plan requires exactly three class masses")
        for mass in self.class_masses.values():
            _ = mass.pos_weight
        if self.status not in {
            "calibration",
            "pilot",
            "speculative",
            "endorsed",
            "fixed",
        }:
            raise ValueError("run-plan lifecycle status is unsupported")
        if self.status == "fixed":
            if any(
                digest is not None
                for digest in (
                    self.inputs.calibration_protocol_sha256,
                    self.inputs.smoke_artifact_sha256,
                    self.inputs.calibration_decision_sha256,
                )
            ):
                raise ValueError("fixed production must not bind diagnostic artifacts")
            expected_peaks: OptimizerPeaks = (
                V2_FIXED_PEAKS
                if self.source_kind == "m49_text_so400m"
                else OptimizerPeaks(FIXED_INHERITED_PEAK, FIXED_NEW_PATH_PEAK)
            )
            if (
                replace(self.peaks, vision_tail=None) != expected_peaks
                or self.geometry.microbatch_per_rank != 1
                or self.optimizer_steps is not None
            ):
                raise ValueError(
                    "fixed production requires the previous rates (or v2 0.1x) and microbatch one"
                )
        elif self.inputs.calibration_protocol_sha256 is None:
            raise ValueError("calibrated workflows require a calibration protocol")
        decided: bool = (
            self.inputs.smoke_artifact_sha256 is not None
            and self.inputs.calibration_decision_sha256 is not None
        )
        if self.status in {"pilot", "endorsed"} and not decided:
            raise ValueError(
                "pilot/endorsed run plan requires smoke and calibration decisions"
            )
        if self.status not in {"pilot", "endorsed"} and decided:
            raise ValueError("pre-decision run plans cannot bind post-run decisions")
        if (self.status == "calibration") != (
            self.calibration_slice_sha256 is not None
        ):
            raise ValueError("only calibration plans bind the deterministic slice")
        if (self.status == "pilot") != (self.optimizer_steps == PILOT_OPTIMIZER_STEPS):
            raise ValueError("only pilot plans stop after 520 optimizer steps")
        if self.status == "pilot" and (
            self.geometry.nodes != TARGET_NODES
            or self.geometry.gpus_per_node != TARGET_GPUS_PER_NODE
            or self.geometry.world_size != TARGET_NODES * TARGET_GPUS_PER_NODE
        ):
            raise ValueError("pilot topology is frozen at one node and four GPUs")

    def payload(self) -> dict[str, object]:
        """Return canonical JSON-compatible run-plan content.

        Returns:
            dict[str, object]: Complete immutable plan payload.
        """
        payload: dict[str, object] = {
            "schema_version": RUN_PLAN_SCHEMA_VERSION,
            "request": asdict(self.request),
            "view": self.request.view,
            "inputs": asdict(self.inputs),
            "caches": asdict(self.caches),
            "reproducibility": asdict(self.reproducibility),
            "geometry": asdict(self.geometry),
            "optimizer": {
                "inherited_peak": self.peaks.inherited,
                "new_path_peak": self.peaks.new_path,
                "text_tail_peak": self.peaks.text_tail,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "max_grad_norm": 1.0,
                "scheduler": "linear",
                "warmup_ratio": 0.05,
            },
            "text_tower": text_tower_contract(self.source_kind),
            "class_masses": {
                head: {
                    "positive": mass.positive,
                    "negative": mass.negative,
                    "pos_weight": mass.pos_weight,
                }
                for head, mass in sorted(self.class_masses.items())
            },
            "status": self.status,
            "optimizer_steps": self.optimizer_steps,
            "calibration_slice_sha256": self.calibration_slice_sha256,
            "validation_ready": self.status in {"endorsed", "fixed"},
            "seed": self.seed,
            "epochs": self.epochs,
            "fresh_from_initialization": True,
            "evaluation": None,
        }
        if self.vision_prefix_depth == 6:
            payload["schema_version"] = VISION_TAIL_RUN_PLAN_SCHEMA_VERSION
            payload["vision_tower"] = dict(VISION_TAIL_CONTRACT)
            optimizer: dict[str, object] = cast(dict[str, object], payload["optimizer"])
            optimizer["vision_tail_peak"] = self.peaks.vision_tail
            if self.online_vision_roster_dir is not None:
                payload["schema_version"] = HYBRID_RUN_PLAN_SCHEMA_VERSION
                payload["vision_tower"] = {
                    **VISION_TAIL_CONTRACT,
                    "online_roster_dir": self.online_vision_roster_dir,
                }
        return payload

    @property
    def sha256(self) -> str:
        """Hash the canonical run-plan payload.

        Returns:
            str: Lowercase SHA-256 digest.
        """
        encoded: bytes = canonical_json(self.payload()).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def initial_temporal_requests() -> tuple[RunRequest, ...]:
    """Return the two speculative temporal-as-is production requests.

    Returns:
        tuple[RunRequest, ...]: One request per architecture, each starting fresh
            from its own M6.3.1 initialization.
    """
    return tuple(
        RunRequest(architecture, "temporal", "as_is") for architecture in ARCHITECTURES
    )


def load_run_plan_payload(path: Path, *, expected_sha256: str) -> dict[str, object]:
    """Authenticate one canonical immutable run-plan JSON file.

    Args:
        path (Path): Run-plan file.
        expected_sha256 (str): Exact externally pinned byte digest.

    Returns:
        dict[str, object]: Authenticated run-plan payload.

    Raises:
        RuntimeError: Path, digest, canonical encoding, or schema differs.
    """
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("run plan is missing or unsafe")
    raw: bytes = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise RuntimeError("run-plan digest mismatch")
    value: object = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError("run plan must be an object")
    payload: dict[str, object] = value
    if raw != (canonical_json(payload) + "\n").encode("utf-8"):
        raise RuntimeError("run plan is not canonical JSON")
    if payload.get("schema_version") not in {
        RUN_PLAN_SCHEMA_VERSION,
        VISION_TAIL_RUN_PLAN_SCHEMA_VERSION,
        HYBRID_RUN_PLAN_SCHEMA_VERSION,
    }:
        raise RuntimeError("unsupported run-plan schema")
    vision_prefix_depth_from_plan(payload)
    return payload
