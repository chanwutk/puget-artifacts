# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Overlay verified masks on the original V2s label view without copying caches."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import torch
from m634.hash_utils import file_sha256
from m634.labels import LabelView, load_label_view, TrainingLabel
from m634.loss import ClassMass
from m634.schema import HEAD_NAMES, HeadName
from safetensors import safe_open
from stove.topk import budget_from_ratio

from .artifact import binding, COMPLETION_SCHEMA, read_bound_json, RESULT_SCHEMA
from .selection import SCORE_WEIGHTED_POLICY


@dataclass(frozen=True)
class VerifiedClassMass(ClassMass):
    """Allow absent classes without fabricating supervision in a selected view.

    Attributes:
        positive (float): Sum of positive fractions over supervised samples.
        negative (float): Sum of negative fractions over supervised samples.
    """

    def __post_init__(self) -> None:
        """Require nonnegative finite class masses, including an absent head.

        Returns:
            None.

        Raises:
            ValueError: Class mass is negative or non-finite.
        """
        if any(
            not math.isfinite(value) or value < 0
            for value in (self.positive, self.negative)
        ):
            raise ValueError("verified class mass must be finite and nonnegative")

    @property
    def pos_weight(self) -> float:
        """Use ordinary BCE when a head has only one class or no labelled rows.

        Returns:
            float: Negative/positive mass, or one for a degenerate class inventory.
        """
        return self.negative / self.positive if self.positive and self.negative else 1.0


@dataclass(frozen=True)
class VerifiedLabelView(LabelView):
    """Keep original feature identities while overriding only selected targets.

    Attributes:
        result_files (tuple[Path, ...]): Authenticated successful result JSON paths.
        result_metadata (tuple[dict[str, object], ...]): Selected target provenance.
        supervise_temporal (tuple[bool, ...]): V2 temporal winners, or every V3 row.
        verified_manifest_sha256 (str): New completion identity for training/resume.
    """

    result_files: tuple[Path, ...]
    result_metadata: tuple[dict[str, object], ...]
    supervise_temporal: tuple[bool, ...]
    verified_manifest_sha256: str

    def __getitem__(self, index: int) -> TrainingLabel:
        """Load the selected spatial target and tested joint target.

        Args:
            index (int): Selected-view index.

        Returns:
            TrainingLabel: Original clock/geometry with verified mask targets.

        Raises:
            RuntimeError: Published target tensor bytes have changed.

        Requirements:
            Producer targets are Boolean, match the original cube/patch geometry,
            and are unpadded. A spatial winner has joint equal to spatial; a
            V2 temporal winner has joint equal to spatial AND the Muse cube mask.
            V3 spatial targets instead use the recorded inclusive score cutoff.
        """
        original: TrainingLabel = super().__getitem__(index)
        metadata: dict[str, object] = self.result_metadata[index]
        tensor_path: Path = self.result_files[index].parent / "tensors.safetensors"
        if (
            tensor_path.is_symlink()
            or file_sha256(tensor_path) != metadata["tensors_sha256"]
        ):
            raise RuntimeError("verified label tensors have changed")
        # Analysis logits share the file but are never materialized for training.
        with safe_open(tensor_path, framework="pt", device="cpu") as reader:
            spatial: torch.Tensor = reader.get_tensor("spatial").reshape_as(
                original.spatial
            )  # (C,P)
            joint: torch.Tensor = reader.get_tensor("joint").reshape_as(
                original.joint
            )  # (C,P)
            # V2 ranges replace V1 targets. Physical caches keep their original
            # identity; supervision comes from this verified mask artifact.
            temporal: torch.Tensor = (  # (C,)
                reader.get_tensor("temporal")
                if "temporal" in reader.keys()
                else original.temporal
            )
        return replace(original, temporal=temporal, spatial=spatial, joint=joint)


def _class_masses(results: tuple[dict[str, object], ...]) -> dict[HeadName, ClassMass]:
    """Recompute head weights from actual targets and supervised time rows.

    V3 records its threshold-derived spatial count and supervises time on every
    selected row. V2 retains same-k spatial counts and conditional time labels.

    Args:
        results (tuple[dict[str, object], ...]): Successful per-sample metadata.

    Returns:
        dict[HeadName, ClassMass]: Exact sample-normalized selected class masses.
    """
    fractions: dict[HeadName, list[float]] = {head: [] for head in HEAD_NAMES}
    for result in results:
        shape: list[int] = cast(list[int], result["grid_shape"])
        total: int = math.prod(shape)
        selected: dict[str, object] = cast(dict[str, object], result["selected"])
        fractions["spatial"].append(
            (
                cast(int, result["spatial_positive_count"])
                if result.get("mask_policy") == SCORE_WEIGHTED_POLICY
                else budget_from_ratio(total, cast(float, selected["keep_fraction"]))
            )
            / total
        )
        fractions["joint"].append(cast(int, selected["fine_kept_tokens"]) / total)
        if result["supervise_temporal"]:
            fractions["temporal"].append(
                cast(int, result["temporal_positive_count"]) / shape[0]
            )
    return {
        head: VerifiedClassMass(
            math.fsum(values), math.fsum(1.0 - value for value in values)
        )
        for head, values in fractions.items()
    }


def load_verified_label_view(
    root: Path, expected_manifest_sha256: str
) -> VerifiedLabelView:
    """Authenticate completed selection and expose only successful original examples.

    Args:
        root (Path): Completed M6.5 mask output directory.
        expected_manifest_sha256 (str): Pinned completion-file digest.

    Returns:
        VerifiedLabelView: New targets with original feature-cache join identities.

    Raises:
        RuntimeError: Completion, population, source label, or selected result differs.
    """
    completion: dict[str, object] = read_bound_json(
        root / "completion.json", expected_manifest_sha256
    )
    if completion.get("schema_version") != COMPLETION_SCHEMA:
        raise RuntimeError("not an M6.5 mask completion")
    plan: dict[str, object] = read_bound_json(
        root / "plan.json", cast(str, completion["plan_sha256"])
    )
    original: dict[str, object] = binding(completion, "parent_labels")
    if original != binding(plan, "parent_labels"):
        raise RuntimeError("completion changed the original label population")
    parent: LabelView = load_label_view(
        Path(cast(str, original["path"])),
        expected_manifest_sha256=cast(str, original["sha256"]),
        view=cast(str, original["view"]),
    )
    rows: list[dict[str, object]] = cast(list[dict[str, object]], completion["results"])
    if len({row["example_id"] for row in rows}) != len(rows) or set(
        row["example_id"] for row in rows
    ) != set(cast(list[str], plan["example_ids"])):
        raise RuntimeError("mask completion does not cover the exact planned examples")
    wanted: dict[str, dict[str, object]] = {
        cast(str, row["example_id"]): row for row in rows if row["success"]
    }
    if not wanted or not set(wanted) <= set(parent.example_ids):
        raise RuntimeError("verified labels have no successful original samples")
    indices: tuple[int, ...] = tuple(
        index for index, key in enumerate(parent.example_ids) if key in wanted
    )
    ids: tuple[str, ...] = tuple(parent.example_ids[index] for index in indices)
    files: tuple[Path, ...] = tuple(Path(cast(str, wanted[key]["path"])) for key in ids)
    results: tuple[dict[str, object], ...] = tuple(
        read_bound_json(path, cast(str, wanted[key]["sha256"]))
        for key, path in zip(ids, files, strict=True)
    )
    for key, path, result in zip(ids, files, results, strict=True):
        if (
            not path.resolve().is_relative_to(root.resolve())
            or result.get("schema_version") != RESULT_SCHEMA
            or result.get("plan_sha256") != completion["plan_sha256"]
            or result.get("example_id") != key
            or result.get("outcome") != "success"
            or result.get("selected") != wanted[key]["selected"]
            or result.get("supervise_temporal") != wanted[key]["supervise_temporal"]
        ):
            raise RuntimeError("verified mask selection differs from its completion")
    return VerifiedLabelView(
        parent.bundle,
        tuple(parent.source_indices[index] for index in indices),
        ids,
        parent.view,
        _class_masses(results),
        parent.manifest_sha256,
        parent.roster_manifest_sha256,
        files,
        results,
        tuple(cast(bool, result["supervise_temporal"]) for result in results),
        expected_manifest_sha256,
    )
