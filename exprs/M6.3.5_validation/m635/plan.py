# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""One frozen input plan shared by all M6.3.5 epochs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .contract import file_sha256

# Existing plans keep their schema; spatial-only validation is an explicit field.
SCHEMA_VERSION: str = "m635-validation-plan-v2"


@dataclass(frozen=True)
class ValidationPlan:
    """Immutable inputs for one training run's independent validation.

    Attributes:
        run_tag (str): Human-readable launch identity.
        expected_epochs (int): Final M6.3.4 epoch; watch zero through this epoch.
        training_run (Path): Directory containing ready markers.
        run_plan (Path): Exact M6.3.4 run plan.
        run_plan_sha256 (str): Exact run-plan bytes and training identity.
        candidate_dir (Path): M6.3.1 initialized candidate.
        candidate_sha256 (str): Candidate directory identity.
        m41_export_dir (Path): Inherited M4.1 export or M4.9 source wrapper;
            the legacy field name preserves old validation plans.
        m41_contract_sha256 (str): Exact inherited source contract identity.
        labels_dir (Path): Validation label bundle.
        labels_sha256 (str): Validation label manifest identity.
        all_examples_sha256 (str): Ordered dual-geometry ``val_s`` identity.
        temporal_contexts_sha256 (str): Ordered temporal base-context identity.
        validation_roster (Path): M6.3.2 roster restricted to M7.2 ``val_s``.
        validation_roster_sha256 (str): Validation roster manifest identity.
        training_roster (Path): Exact M6.3.4 training roster.
        training_roster_sha256 (str): Training roster manifest identity.
        split_roster_sha256 (str): Shared benchmark-disjoint M7.2.0 roster.
        vision_cache (Path): Frozen validation vision cache.
        vision_cache_sha256 (str): Vision cache manifest identity.
        text_cache (Path): Frozen validation text cache.
        text_cache_sha256 (str): Text cache manifest identity.
        cache_source_sha256 (str): Cache-builder source identity.
        cache_environment_sha256 (str): Cache-builder environment identity.
        result_root (Path): Atomic per-epoch validation outputs.
        plan_sha256 (str): Exact plan-file digest.
        objective (str): Explicit spatial-only opt-in; legacy plans use three heads.
    """

    run_tag: str
    expected_epochs: int
    training_run: Path
    run_plan: Path
    run_plan_sha256: str
    candidate_dir: Path
    candidate_sha256: str
    m41_export_dir: Path
    m41_contract_sha256: str
    labels_dir: Path
    labels_sha256: str
    all_examples_sha256: str
    temporal_contexts_sha256: str
    validation_roster: Path
    validation_roster_sha256: str
    training_roster: Path
    training_roster_sha256: str
    split_roster_sha256: str
    vision_cache: Path
    vision_cache_sha256: str
    text_cache: Path
    text_cache_sha256: str
    cache_source_sha256: str
    cache_environment_sha256: str
    result_root: Path
    plan_sha256: str
    objective: str = "three_head"


def validation_job_variant(plan: ValidationPlan) -> str | None:
    """Shorten existing V2 run identities for scheduler display only.

    Args:
        plan (ValidationPlan): Existing run tag and training output path.

    Returns:
        str | None: One of v2, v2s, v2nt, v2snt; None for historical runs.
    """
    names: tuple[str, ...] = (plan.run_tag, *plan.training_run.parts)
    for suffix, variant in (
        ("v2s_no_temp", "v2snt"),
        ("v2_no_temp", "v2nt"),
        ("v2s", "v2s"),
        ("v2_vision6_hybrid", "v2"),
        ("v2", "v2"),
    ):
        if any(name == suffix or name.endswith(f"_{suffix}") for name in names):
            return variant
    return None


def load_plan(path: Path, *, expected_sha256: str) -> ValidationPlan:
    """Load a digest-pinned validation plan.

    Args:
        path (Path): Plan JSON.
        expected_sha256 (str): Exact plan-file digest.

    Returns:
        ValidationPlan: Typed plan.

    Raises:
        ValueError: Plan schema, fields, paths, or identities are invalid.
    """
    observed_sha256: str = file_sha256(path)
    if observed_sha256 != expected_sha256:
        raise ValueError("validation plan digest differs")
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported M6.3.5 validation plan")
    try:
        plan: ValidationPlan = ValidationPlan(
            run_tag=str(raw["run_tag"]),
            expected_epochs=int(raw["expected_epochs"]),
            training_run=Path(str(raw["training_run"])),
            run_plan=Path(str(raw["run_plan"])),
            run_plan_sha256=str(raw["run_plan_sha256"]),
            candidate_dir=Path(str(raw["candidate_dir"])),
            candidate_sha256=str(raw["candidate_sha256"]),
            m41_export_dir=Path(str(raw["m41_export_dir"])),
            m41_contract_sha256=str(raw["m41_contract_sha256"]),
            labels_dir=Path(str(raw["labels_dir"])),
            labels_sha256=str(raw["labels_sha256"]),
            all_examples_sha256=str(raw["all_examples_sha256"]),
            temporal_contexts_sha256=str(raw["temporal_contexts_sha256"]),
            validation_roster=Path(str(raw["validation_roster"])),
            validation_roster_sha256=str(raw["validation_roster_sha256"]),
            training_roster=Path(str(raw["training_roster"])),
            training_roster_sha256=str(raw["training_roster_sha256"]),
            split_roster_sha256=str(raw["split_roster_sha256"]),
            vision_cache=Path(str(raw["vision_cache"])),
            vision_cache_sha256=str(raw["vision_cache_sha256"]),
            text_cache=Path(str(raw["text_cache"])),
            text_cache_sha256=str(raw["text_cache_sha256"]),
            cache_source_sha256=str(raw["cache_source_sha256"]),
            cache_environment_sha256=str(raw["cache_environment_sha256"]),
            result_root=Path(str(raw["result_root"])),
            plan_sha256=observed_sha256,
            objective=str(raw.get("objective", "three_head")),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("validation plan fields are invalid") from error
    digests: tuple[str, ...] = (
        plan.run_plan_sha256,
        plan.candidate_sha256,
        plan.m41_contract_sha256,
        plan.labels_sha256,
        plan.all_examples_sha256,
        plan.temporal_contexts_sha256,
        plan.validation_roster_sha256,
        plan.training_roster_sha256,
        plan.split_roster_sha256,
        plan.vision_cache_sha256,
        plan.text_cache_sha256,
        plan.cache_source_sha256,
        plan.cache_environment_sha256,
    )
    paths: tuple[Path, ...] = (
        plan.training_run,
        plan.run_plan,
        plan.candidate_dir,
        plan.m41_export_dir,
        plan.labels_dir,
        plan.validation_roster,
        plan.training_roster,
        plan.vision_cache,
        plan.text_cache,
        plan.result_root,
    )
    if (
        not plan.run_tag
        or plan.objective not in {"three_head", "spatial_only"}
        or plan.expected_epochs <= 0
        or any(not item.is_absolute() for item in paths)
        or any(
            len(item) != 64 or set(item) - set("0123456789abcdef") for item in digests
        )
    ):
        raise ValueError("validation plan identities are invalid")
    return plan
