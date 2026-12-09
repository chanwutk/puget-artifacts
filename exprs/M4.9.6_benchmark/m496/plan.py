# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Immutable benchmark plan binding a terminal M4.9 stage selection."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
M491_ROOT: Path = REPO_ROOT / "exprs" / "M4.9.1_model_designs"
for module_root in (M491_ROOT,):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from m491.artifact import load_authenticated_json, publish_json  # noqa: E402

from .deployment import load_selected_model, SelectedModel

# New launchers publish one stage/model; retain the existing four-model reader.
PLAN_SCHEMA: str = "m496-benchmark-plan-v2"
LEGACY_PLAN_SCHEMA: str = "m496-benchmark-plan-v1"
DESIGNS: tuple[str, ...] = (
    "base",
    "text_so400m",
    "both_so400m",
    "wide_so400m",
)


@dataclass(frozen=True, slots=True)
class SelectionBinding:
    """One terminal selection and its complete architecture provenance.

    Attributes:
        design_name (str): M4.9 architecture arm.
        selection_path (Path): Terminal stage selection.
        training_plan_sha256 (str): Expected training plan identity.
        selection_sha256 (str): Authenticated selection identity.
        base_revision (str): Immutable base tower revision.
        so400m_revision (str): Immutable SO400M tower revision.
        stage (int): One-based selected stage; legacy plans use three.
    """

    design_name: str
    selection_path: Path
    training_plan_sha256: str
    selection_sha256: str
    base_revision: str
    so400m_revision: str
    stage: int = 3

    def selected_model(self) -> SelectedModel:
        """Reauthenticate the selected checkpoint bytes.

        Returns:
            SelectedModel: Exact deployment input.

        Raises:
            ValueError: Selection or checkpoint identity differs.
        """
        selected: SelectedModel = load_selected_model(
            self.selection_path,
            expected_training_plan_sha256=self.training_plan_sha256,
            design_name=self.design_name,
            base_revision=self.base_revision,
            so400m_revision=self.so400m_revision,
            expected_stage=self.stage,
        )
        if selected.selection_sha256 != self.selection_sha256:
            raise ValueError("benchmark selection identity differs")
        return selected


@dataclass(frozen=True, slots=True)
class BenchmarkPlan:
    """Authenticated hard-dev launch plan.

    Attributes:
        path (Path): Published plan path.
        sha256 (str): Semantic self-digest.
        source_manifest_sha256 (str): Immutable execution source.
        hard_dev_manifest_sha256 (str): Frozen hard-dev-v2 population.
        output_root (Path): External benchmark artifact root.
        selections (tuple[SelectionBinding, ...]): One selection, or legacy four.
    """

    path: Path
    sha256: str
    source_manifest_sha256: str
    hard_dev_manifest_sha256: str
    output_root: Path
    selections: tuple[SelectionBinding, ...]


def publish_plan(
    path: Path,
    *,
    source_manifest_sha256: str,
    hard_dev_manifest_sha256: str,
    output_root: Path,
    selections: tuple[SelectedModel, ...],
    selection_paths: tuple[Path, ...],
) -> BenchmarkPlan:
    """Publish or exactly reuse a stage/model benchmark plan.

    Args:
        path (Path): Immutable plan destination.
        source_manifest_sha256 (str): Authenticated source snapshot manifest.
        hard_dev_manifest_sha256 (str): Frozen hard-dev population digest.
        output_root (Path): Absolute result root.
        selections (tuple[SelectedModel, ...]): Ordered authenticated winners.
        selection_paths (tuple[Path, ...]): Matching selection artifacts.

    Returns:
        BenchmarkPlan: Reauthenticated published plan.
    """
    designs: tuple[str, ...] = tuple(value.design_name for value in selections)
    legacy: bool = designs == DESIGNS
    if len(selection_paths) != len(selections) or not (len(selections) == 1 or legacy):
        raise ValueError("benchmark plan requires one selection or legacy four")
    if legacy and any(value.selection.stage != 3 for value in selections):
        raise ValueError("legacy benchmark selections must use stage three")
    if not output_root.is_absolute():
        raise ValueError("benchmark output root must be absolute")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "schema_version": LEGACY_PLAN_SCHEMA if legacy else PLAN_SCHEMA,
        "source_manifest_sha256": source_manifest_sha256,
        "hard_dev_manifest_sha256": hard_dev_manifest_sha256,
        "output_root": str(output_root),
        "designs": [
            {
                "design_name": selected.design_name,
                "selection_path": str(selection_path),
                "training_plan_sha256": selected.selection.training_plan_sha256,
                "selection_sha256": selected.selection_sha256,
                "base_revision": selected.base_revision,
                "so400m_revision": selected.so400m_revision,
                **({} if legacy else {"stage": selected.selection.stage}),
            }
            for selected, selection_path in zip(
                selections, selection_paths, strict=True
            )
        ],
    }
    publish_json(path, payload)
    return load_plan(path)


def load_plan(path: Path, expected_sha256: str | None = None) -> BenchmarkPlan:
    """Load and reauthenticate a benchmark plan and its selections.

    Args:
        path (Path): Published plan.
        expected_sha256 (str | None): Optional semantic identity pin.

    Returns:
        BenchmarkPlan: Authenticated plan.

    Raises:
        ValueError: Schema, ordering, digest, path, or selection differs.
    """
    raw: dict[str, Any] = load_authenticated_json(path, expected_sha256)
    raw_designs: object = raw.get("designs")
    schema: object = raw.get("schema_version")
    if schema not in (PLAN_SCHEMA, LEGACY_PLAN_SCHEMA) or not isinstance(
        raw_designs, list
    ):
        raise ValueError("unsupported M4.9.6 benchmark plan")
    bindings: list[SelectionBinding] = []
    for item in raw_designs:
        if not isinstance(item, dict):
            raise ValueError("benchmark selection binding is malformed")
        value: dict[str, object] = cast(dict[str, object], item)
        binding: SelectionBinding = SelectionBinding(
            design_name=str(value["design_name"]),
            selection_path=Path(str(value["selection_path"])),
            training_plan_sha256=str(value["training_plan_sha256"]),
            selection_sha256=str(value["selection_sha256"]),
            base_revision=str(value["base_revision"]),
            so400m_revision=str(value["so400m_revision"]),
            stage=3 if schema == LEGACY_PLAN_SCHEMA else cast(int, value.get("stage")),
        )
        if isinstance(binding.stage, bool) or binding.stage not in {1, 2, 3}:
            raise ValueError("benchmark selection stage is invalid")
        if not binding.selection_path.is_absolute():
            raise ValueError("selection paths must be absolute")
        binding.selected_model()
        bindings.append(binding)
    designs: tuple[str, ...] = tuple(binding.design_name for binding in bindings)
    if (schema == LEGACY_PLAN_SCHEMA and designs != DESIGNS) or (
        schema == PLAN_SCHEMA and len(bindings) != 1
    ):
        raise ValueError("benchmark plan design coverage differs")
    digests: tuple[str, ...] = (
        str(raw.get("sha256")),
        str(raw.get("source_manifest_sha256")),
        str(raw.get("hard_dev_manifest_sha256")),
    )
    if any(re.fullmatch(r"[0-9a-f]{64}", digest) is None for digest in digests):
        raise ValueError("benchmark plan digest is malformed")
    output_root: Path = Path(str(raw.get("output_root")))
    if not output_root.is_absolute():
        raise ValueError("benchmark output root must be absolute")
    return BenchmarkPlan(
        path.resolve(),
        digests[0],
        digests[1],
        digests[2],
        output_root,
        tuple(bindings),
    )
