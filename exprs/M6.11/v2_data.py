# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Read selected per-frame padding labels and frozen mean-summary records.

Only preparation reads the old inventory. Training reads the small selected
label manifest and summary cache, never the vision/text prefix stores or patch
labels. Shapes use F sampled frames, T text tokens and eight spatial layer taps.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exprs/M6.5"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import m65  # noqa: E402,F401 -- existing clock/publication dependency bootstrap.
import torch  # noqa: E402
from m633.clock import frames_to_cubes  # noqa: E402
from m634.hash_utils import file_sha256  # noqa: E402
from m634.loss import ClassMass, recompute_class_mass_rows  # noqa: E402
from m634.publication import publish_create_only_json  # noqa: E402
from m65.artifact import binding, read_bound_json  # noqa: E402
from padding_labels import (  # noqa: E402
    load_inputs,
    load_result,
    PaddingInputs,
    result_path,
)
from summary_cache import MANIFEST_SCHEMA, read_record, record_paths  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402

# Selected targets retain the requested frame mask, not Qwen's cube expansion.
LABEL_SCHEMA: str = "m611-selected-frame-labels-v2"


def _frame_mask(value: object) -> tuple[bool, ...]:
    """Parse a real-frame Boolean target at the artifact trust boundary.

    Args:
        value (object): Requested per-frame mask stored in JSON.
    Returns:
        tuple[bool, ...]: One target per exact sampled frame.
    Raises:
        RuntimeError: The mask is empty, odd-sized or contains coerced values.
    """
    if (
        not isinstance(value, list)
        or not value
        or len(value) % 2
        or any(type(item) is not bool for item in value)
    ):
        raise RuntimeError(
            "selected temporal target requires an even Boolean frame mask"
        )
    return tuple(value)


def finalize_labels(
    padding_plan_path: Path, padding_plan_sha256: str, output: Path
) -> Path:
    """Publish selected requested-frame labels only after every result completes.

    Args:
        padding_plan_path (Path): Pinned train or validation padding-sweep plan.
        padding_plan_sha256 (str): Expected generation-plan file digest.
        output (Path): Independent selected-label manifest destination.
    Returns:
        Path: Create-only selected-label manifest; exact reruns are a no-op.
    Raises:
        RuntimeError: An input/result is incomplete, failed or conflicts.
        ValueError: Selected training targets lack either class.
        OSError: Reading inputs or atomic publication fails.
    """
    plan: dict[str, object] = read_bound_json(padding_plan_path, padding_plan_sha256)
    inputs: PaddingInputs = load_inputs(plan)
    root: Path = Path(cast(str, plan["output_dir"]))
    records: list[dict[str, object]] = []
    discarded: list[dict[str, object]] = []
    for example in inputs.examples:
        result: dict[str, object] | None = load_result(root, example)
        if result is None:
            raise RuntimeError(f"padding build is incomplete: {example.row.example_id}")
        path: Path = result_path(root, example.row.example_id)
        evidence: dict[str, str] = {"path": str(path), "sha256": file_sha256(path)}
        if result["outcome"] == "no_correct":
            discarded.append({"example_id": example.row.example_id, "result": evidence})
            continue
        frames: tuple[bool, ...] = _frame_mask(result["frame_mask"])
        if (
            len(frames) != len(example.clock.timestamps_seconds)
            or result["cube_mask"] != list(frames_to_cubes(frames))
            or result["outcome"] not in ("success", "replay")
        ):
            raise RuntimeError("selected padding result has inconsistent frame targets")
        records.append(
            {
                "example_id": example.row.example_id,
                "context_id": example.row.context_id,
                "is_temporal": example.is_temporal,
                "frame_mask": list(frames),
                "cube_mask": result["cube_mask"],
                "padding_seconds": result["padding_seconds"],
                "label_binding_sha256": example.binding_sha256,
                "timestamps_seconds": list(example.clock.timestamps_seconds),
                "result": evidence,
                # Preserve physical input identity for the later frozen-cache
                # producer, not old spatial targets for the training loader.
                "example": example.entry,
            }
        )
    if not records:
        raise RuntimeError("padding selection leaves no training/validation examples")
    payload: dict[str, object] = {
        "schema_version": LABEL_SCHEMA,
        "split": plan["split"],
        "inventory": binding(plan, "inventory"),
        "padding_plan": {
            "path": str(padding_plan_path),
            "sha256": padding_plan_sha256,
        },
        "records": records,
        "sample_count": len(records),
        "discarded": discarded,
        "discarded_example_ids": [row["example_id"] for row in discarded],
    }
    if plan["split"] == "train":
        mass: ClassMass = recompute_class_mass_rows(
            (
                torch.tensor(row["frame_mask"], dtype=torch.bool),  # (F,)
                torch.ones(
                    len(cast(list[bool], row["frame_mask"])), dtype=torch.bool
                ),  # (F,)
            )
            for row in records
        )
        payload["class_masses"] = {
            "temporal": {
                "positive": mass.positive,
                "negative": mass.negative,
                "pos_weight": mass.pos_weight,
            }
        }
    publish_create_only_json(output, payload, label="M6.11 selected frame labels")
    return output


class SummaryDataset(Dataset[dict[str, torch.Tensor]]):
    """Load only frozen summary/text records and selected per-frame supervision.

    Attributes:
        records (tuple[dict[str, object], ...]): Selected identity and source metadata.
        example_ids (tuple[str, ...]): Ordered selected physical example identifiers.
        is_temporal (tuple[bool, ...]): Original localized/replay categories.
        targets (tuple[torch.Tensor, ...]): Requested frame masks, bool ``(F,)``.
        manifest (dict[str, object]): Authenticated summary-cache manifest.
    """

    def __init__(
        self,
        labels_path: Path,
        labels_sha256: str,
        summary_manifest_path: Path,
        summary_manifest_sha256: str,
        *,
        expected_checkpoint: Mapping[str, object] | None = None,
    ) -> None:
        """Authenticate exact selected coverage and frozen checkpoint once.

        Args:
            labels_path (Path): Selected V2 per-frame label manifest.
            labels_sha256 (str): Externally pinned selected-label file digest.
            summary_manifest_path (Path): Completed mean-summary cache manifest.
            summary_manifest_sha256 (str): Externally pinned cache manifest digest.
            expected_checkpoint (Mapping[str, object] | None): Frozen E10 binding;
                optional for focused tests, required by the run-plan reader.
        Returns:
            None.
        Raises:
            RuntimeError: Schema, coverage, mask, receipt or checkpoint differs.
        """
        super().__init__()
        labels: dict[str, object] = read_bound_json(labels_path, labels_sha256)
        self.manifest: dict[str, object] = read_bound_json(
            summary_manifest_path, summary_manifest_sha256
        )
        if (
            labels.get("schema_version") != LABEL_SCHEMA
            or labels.get("split") not in ("train", "validation")
            or self.manifest.get("schema_version") != MANIFEST_SCHEMA
            or binding(self.manifest, "inventory")
            != {"path": str(labels_path), "sha256": labels_sha256}
            or (
                expected_checkpoint is not None
                and self.manifest.get("checkpoint") != dict(expected_checkpoint)
            )
        ):
            raise RuntimeError("summary cache labels/schema/checkpoint binding differs")
        raw_records: object = labels.get("records")
        cache_records: object = self.manifest.get("records")
        if not isinstance(raw_records, list) or not isinstance(cache_records, list):
            raise RuntimeError("selected labels/cache lack record inventories")
        self.records: tuple[dict[str, object], ...] = tuple(raw_records)
        identifiers: list[str] = []
        localized: list[bool] = []
        targets: list[torch.Tensor] = []  # Each tensor (F,).
        timestamps: list[torch.Tensor] = []  # Each tensor (F,).
        for row in self.records:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("example_id"), str)
                or not row["example_id"]
                or type(row.get("is_temporal")) is not bool
            ):
                raise RuntimeError("selected label identity/category differs")
            frames: tuple[bool, ...] = _frame_mask(row.get("frame_mask"))
            if row.get("cube_mask") != list(frames_to_cubes(frames)) or (
                row["is_temporal"] is False and not all(frames)
            ):
                raise RuntimeError("selected frame/cube or replay targets differ")
            identifiers.append(cast(str, row["example_id"]))
            localized.append(cast(bool, row["is_temporal"]))
            targets.append(torch.tensor(frames, dtype=torch.bool))  # (F,)
            times: torch.Tensor = torch.tensor(  # (F,), cast after exact projection.
                row["timestamps_seconds"], dtype=torch.float32
            )
            if times.shape != (len(frames),) or not torch.isfinite(times).all():
                raise RuntimeError(
                    "selected frame timestamps differ from label geometry"
                )
            timestamps.append(times)
        self.example_ids: tuple[str, ...] = tuple(identifiers)
        self.is_temporal: tuple[bool, ...] = tuple(localized)
        self.targets: tuple[torch.Tensor, ...] = tuple(targets)  # Each (F,).
        self._timestamps: tuple[torch.Tensor, ...] = tuple(timestamps)  # Each (F,).
        if (
            not identifiers
            or len(set(identifiers)) != len(identifiers)
            or labels.get("sample_count") != len(identifiers)
        ):
            raise RuntimeError("selected labels are empty, duplicated or incomplete")
        # A thin label-rebinding manifest may reuse immutable representation
        # records elsewhere; its authenticated absolute root avoids tensor copies.
        record_root: object = self.manifest.get("record_root")
        if record_root is not None and (
            not isinstance(record_root, str)
            or not Path(record_root).is_absolute()
            or Path(record_root).is_symlink()
            or not Path(record_root).is_dir()
        ):
            raise RuntimeError("summary cache record root is missing or unsafe")
        self._root: Path = (
            Path(record_root)
            if isinstance(record_root, str)
            else summary_manifest_path.parent
        )
        cache_by_id: dict[str, dict[str, object]] = {}
        tensor_digests: dict[str, str] = {}
        for row in cache_records:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("example_id"), str)
                or row["example_id"] in cache_by_id
                or not isinstance(row.get("binding_sha256"), str)
                or not isinstance(row.get("path"), str)
                or not isinstance(row.get("sha256"), str)
            ):
                raise RuntimeError("summary cache record identity differs")
            example_id: str = row["example_id"]
            receipt_path: Path = record_paths(self._root, example_id)[1]
            if self._root / row["path"] != receipt_path:
                raise RuntimeError("summary cache receipt path differs")
            receipt: dict[str, object] = read_bound_json(receipt_path, row["sha256"])
            if (
                receipt.get("example_id") != example_id
                or receipt.get("binding_sha256") != row["binding_sha256"]
            ):
                raise RuntimeError("summary cache receipt binding differs")
            cache_by_id[example_id] = row
            tensor_digests[example_id] = cast(str, receipt["tensor_sha256"])
        if set(cache_by_id) != set(identifiers):
            raise RuntimeError("summary cache must cover exactly the selected labels")
        self._cache_bindings: tuple[str, ...] = tuple(
            cast(str, cache_by_id[key]["binding_sha256"]) for key in identifiers
        )
        self._tensor_digests: tuple[str, ...] = tuple(
            tensor_digests[key] for key in identifiers
        )

    def __len__(self) -> int:
        """Return the selected physical example count.

        Returns:
            int: Number of independently shuffled question/video examples.
        """
        return len(self.targets)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Load a completed summary record without running any frozen model path.

        Args:
            index (int): Selected example position.
        Returns:
            dict[str, torch.Tensor]: Unbatched summaries ``(8,F,768)``, full text
                ``(T,1152)``, clock/masks and requested frame target ``(F,)``.
        Raises:
            RuntimeError: Cached frame geometry, clock or pinned receipt differs.
        """
        inputs: dict[str, torch.Tensor] = (
            read_record(  # Unbatched native cache tensors.
                self._root,
                self.example_ids[index],
                self._cache_bindings[index],
                expected_tensor_sha256=self._tensor_digests[index],
            )
        )
        if inputs["valid_frame_mask"].shape != self.targets[
            index
        ].shape or not torch.equal(inputs["timestamps"], self._timestamps[index]):
            raise RuntimeError(
                "summary cache frame count/clock differs from selected target"
            )
        return {**inputs, "target_frame_muse": self.targets[index]}

    def class_mass(self) -> ClassMass:
        """Recompute sample-normalized mass from selected requested frames.

        Returns:
            ClassMass: Positive/negative training fractions, not cube-expanded mass.
        Raises:
            ValueError: The selected population lacks either target class.
        """
        return recompute_class_mass_rows(
            (target, torch.ones_like(target)) for target in self.targets
        )
