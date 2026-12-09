# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Read independent or joint labels with existing frozen tower-prefix routes.

The old three-loss label reader and frozen frame summaries are intentionally
unused. Live spatial weights produce current summaries during every forward.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import cast, Literal

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exprs/M6.5"))
import m65  # noqa: E402,F401 -- existing cache/loss dependency bootstrap.
import torch  # noqa: E402
from m633.clock import frames_to_cubes  # noqa: E402
from m6332.artifact import decode_mask  # noqa: E402
from m634.features import FrozenFeatures  # noqa: E402
from m634.loss import ClassMass, recompute_class_mass_rows  # noqa: E402
from m65.artifact import binding, read_bound_json  # noqa: E402
from m65.data import UnifiedDataset  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402

# Match the thin finalizer wire contract, not M6.5's historical joint-label schema.
LABEL_SCHEMA: str = "m613-independent-preference-labels-v1"
# V2 supervises one cube-patch mask rather than separate spatial/frame targets.
JOINT_LABEL_SCHEMA: str = "m613-joint-preference-labels-v2"


def _m611_data() -> ModuleType:
    """Import the original prefix-route adapter under a collision-free name.

    Returns:
        ModuleType: Existing M6.11 cache interface without any model execution.
    """
    name: str = "m613_m611_prefix_data"
    if name not in sys.modules:
        spec: ModuleSpec | None = importlib.util.spec_from_file_location(
            name, ROOT / "exprs/M6.11/data.py"
        )
        assert spec is not None and spec.loader is not None
        module: ModuleType = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


class PreferenceDataset(Dataset[dict[str, torch.Tensor]]):
    """Attach selected patch/frame targets to immutable existing prefix stores.

    Attributes:
        source (UnifiedDataset): Cache routes only; its old label getter is unused.
        example_ids (tuple[str,...]): Stable retained physical example IDs.
        is_temporal (tuple[bool,...]): Original localized versus replay categories.
        spatial_targets (tuple[torch.Tensor,...]): Boolean cube/patch labels (C,P).
        temporal_targets (tuple[torch.Tensor,...]): Requested frame labels (F,).
        timestamps (tuple[torch.Tensor,...]): Exact sampled frame seconds (F,).
    """

    def __init__(
        self,
        labels_path: Path,
        labels_sha256: str,
        *,
        source: UnifiedDataset | None = None,
    ) -> None:
        """Authenticate labels once and reuse the original feature routing API.

        Args:
            labels_path (Path): Final train or validation preference manifest.
            labels_sha256 (str): Externally pinned label bytes.
            source (UnifiedDataset | None): Optional isolated CPU fixture routes.
        Returns:
            None.
        Raises:
            RuntimeError: Targets, clocks, duplicate IDs or source identity differs.
        """
        super().__init__()
        labels: dict[str, object] = read_bound_json(labels_path, labels_sha256)
        if labels.get("schema_version") != LABEL_SCHEMA or labels.get("split") not in (
            "train",
            "validation",
        ):
            raise RuntimeError(
                "independent preference labels have different schema/split"
            )
        inventory: dict[str, object] = binding(labels, "inventory")
        teacher: dict[str, object] = binding(labels, "source_export")
        self.source: UnifiedDataset = (
            source
            if source is not None
            else _m611_data().load_cached_inputs(
                Path(cast(str, inventory["path"])),
                expected_sha256=cast(str, inventory["sha256"]),
                expected_source_contract_sha256=cast(str, teacher["contract_sha256"]),
                split=cast(Literal["train", "validation"], labels["split"]),
            )
        )
        records: list[dict[str, object]] = cast(
            list[dict[str, object]], labels["records"]
        )
        identifiers: list[str] = []
        localized: list[bool] = []
        spatial: list[torch.Tensor] = []  # Each (C,P), bool.
        temporal: list[torch.Tensor] = []  # Each (F,), bool.
        times: list[torch.Tensor] = []  # Each (F,), FP32.
        for row in records:
            target: torch.Tensor = decode_mask(
                cast(Mapping[str, object], row["spatial"])
            ).flatten(
                1
            )  # (C,P)
            frames: list[bool] = cast(list[bool], row["frame_mask"])
            timestamps: torch.Tensor = torch.tensor(
                row["timestamps_seconds"], dtype=torch.float32
            )  # (F,)
            if (
                not frames
                or any(type(frame) is not bool for frame in frames)
                or target.shape[0] * 2 != len(frames)
                or row.get("cube_mask") != list(frames_to_cubes(frames))
                or timestamps.shape != (len(frames),)
                or type(row.get("is_temporal")) is not bool
            ):
                raise RuntimeError("independent frame/cube targets or clocks differ")
            identifiers.append(cast(str, row["example_id"]))
            localized.append(cast(bool, row["is_temporal"]))
            spatial.append(target)
            temporal.append(torch.tensor(frames, dtype=torch.bool))  # (F,)
            times.append(timestamps)
        if (
            not identifiers
            or len(set(identifiers)) != len(identifiers)
            or labels["sample_count"] != len(identifiers)
        ):
            raise RuntimeError("independent preference labels are empty or duplicated")
        self.example_ids: tuple[str, ...] = tuple(identifiers)
        self.is_temporal: tuple[bool, ...] = tuple(localized)
        self.spatial_targets: tuple[torch.Tensor, ...] = tuple(spatial)  # Each (C,P).
        self.temporal_targets: tuple[torch.Tensor, ...] = tuple(temporal)  # Each (F,).
        self.timestamps: tuple[torch.Tensor, ...] = tuple(times)  # Each (F,).

    def __len__(self) -> int:
        """Return retained spatial/temporal preference membership.

        Returns:
            int: Number of independently shuffled question/video samples.
        """
        return len(self.example_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Load prefix features only; never execute historical label/model readers.

        Args:
            index (int): Retained example position.
        Returns:
            dict[str, torch.Tensor]: Unbatched prefix inputs and two objectives.
        Requirements:
            Prefix records match the inherited frozen S1 towers. Production has
            microbatch one and no internal frame/patch padding. HF owns devices.
        """
        example_id: str = self.example_ids[index]
        vision: FrozenFeatures = self.source.vision.get(example_id)
        text: FrozenFeatures = self.source.text.get(example_id)
        valid: torch.Tensor = vision.mask.reshape(-1, 2, vision.mask.shape[-1]).all(
            dim=1
        )  # (C,P)
        return {
            "vision": vision.hidden,
            "patch_mask": vision.mask,
            "text": text.hidden,
            "text_mask": text.mask,
            "timestamps": self.timestamps[index],
            "target_spatial": self.spatial_targets[index],
            "target_frame_temporal": self.temporal_targets[index],
            "valid_patches": valid,
        }

    def class_masses(self) -> dict[str, ClassMass]:
        """Recompute both BCE weights from exactly this final retained population.

        Returns:
            dict[str, ClassMass]: Per-sample spatial and temporal class masses.
        """
        return {
            "spatial": recompute_class_mass_rows(
                (target, torch.ones_like(target)) for target in self.spatial_targets
            ),
            "temporal": recompute_class_mass_rows(
                (target, torch.ones_like(target)) for target in self.temporal_targets
            ),
        }


class JointPreferenceDataset(Dataset[dict[str, torch.Tensor]]):
    """Attach one selected joint cube-patch target to immutable prefix stores.

    Attributes:
        source (UnifiedDataset): Existing frozen tower-prefix routes.
        example_ids (tuple[str, ...]): Stable retained physical example IDs.
        targets (tuple[torch.Tensor, ...]): Boolean joint targets ``(C,P)``.
        timestamps (tuple[torch.Tensor, ...]): Exact sampled frame seconds ``(F,)``.
    """

    def __init__(
        self,
        labels_path: Path,
        labels_sha256: str,
        *,
        source: UnifiedDataset | None = None,
    ) -> None:
        """Authenticate V2 labels and bind the unchanged prefix-cache routes.

        Args:
            labels_path (Path): Final train or validation joint labels.
            labels_sha256 (str): Externally pinned label bytes.
            source (UnifiedDataset | None): Optional isolated CPU fixture routes.
        Returns:
            None.
        Raises:
            RuntimeError: Schema, targets, clocks or identities differ.
        """
        super().__init__()
        labels: dict[str, object] = read_bound_json(labels_path, labels_sha256)
        if labels.get("schema_version") != JOINT_LABEL_SCHEMA or labels.get(
            "split"
        ) not in ("train", "validation"):
            raise RuntimeError("joint preference labels have different schema/split")
        inventory: dict[str, object] = binding(labels, "inventory")
        teacher: dict[str, object] = binding(labels, "source_export")
        self.source: UnifiedDataset = (
            source
            if source is not None
            else _m611_data().load_cached_inputs(
                Path(cast(str, inventory["path"])),
                expected_sha256=cast(str, inventory["sha256"]),
                expected_source_contract_sha256=cast(str, teacher["contract_sha256"]),
                split=cast(Literal["train", "validation"], labels["split"]),
            )
        )
        records: list[dict[str, object]] = cast(
            list[dict[str, object]], labels["records"]
        )
        identifiers: list[str] = []
        targets: list[torch.Tensor] = []  # Each: (C,P), bool.
        times: list[torch.Tensor] = []  # Each: (F,), FP32.
        for row in records:
            target: torch.Tensor = decode_mask(
                cast(Mapping[str, object], row["joint"])
            ).flatten(
                1
            )  # (C,P)
            timestamps: torch.Tensor = torch.tensor(
                row["timestamps_seconds"], dtype=torch.float32
            )  # (F,)
            if timestamps.shape != (target.shape[0] * 2,):
                raise RuntimeError("joint target and frame clock differ")
            identifiers.append(cast(str, row["example_id"]))
            targets.append(target)
            times.append(timestamps)
        if (
            not identifiers
            or len(set(identifiers)) != len(identifiers)
            or labels["sample_count"] != len(identifiers)
        ):
            raise RuntimeError("joint preference labels are empty or duplicated")
        self.example_ids: tuple[str, ...] = tuple(identifiers)
        self.targets: tuple[torch.Tensor, ...] = tuple(targets)  # Each (C,P).
        self.timestamps: tuple[torch.Tensor, ...] = tuple(times)  # Each (F,).

    def __len__(self) -> int:
        """Return retained joint-preference membership.

        Returns:
            int: Number of retained question/video samples.
        """
        return len(self.example_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Load frozen prefixes and one joint target.

        Args:
            index (int): Retained example position.
        Returns:
            dict[str, torch.Tensor]: Unbatched model inputs and joint target.
        """
        example_id: str = self.example_ids[index]
        vision: FrozenFeatures = self.source.vision.get(example_id)
        text: FrozenFeatures = self.source.text.get(example_id)
        return {
            "vision": vision.hidden,
            "patch_mask": vision.mask,
            "text": text.hidden,
            "text_mask": text.mask,
            "timestamps": self.timestamps[index],
            "target_joint": self.targets[index],
        }

    def class_mass(self) -> ClassMass:
        """Recompute the joint BCE weight from exactly the retained population.

        Returns:
            ClassMass: Sample-normalized positive and negative mass.
        """
        return recompute_class_mass_rows(
            (target, torch.ones_like(target)) for target in self.targets
        )


def load_dataset(
    plan: Mapping[str, object], split: Literal["train", "validation"]
) -> PreferenceDataset:
    """Load one plan-bound independent dataset with shared prefix-cache routes.

    Args:
        plan (Mapping): Training/validation plan containing data bindings.
        split (Literal): Train or validation membership, never their union.
    Returns:
        PreferenceDataset: Cheap metadata/targets before feature loading.
    """
    source: dict[str, object] = binding(
        plan, "data" if split == "train" else "validation_data"
    )
    return PreferenceDataset(
        Path(cast(str, source["path"])), cast(str, source["sha256"])
    )


def load_joint_dataset(
    plan: Mapping[str, object], split: Literal["train", "validation"]
) -> JointPreferenceDataset:
    """Load one plan-bound V2 joint dataset.

    Args:
        plan (Mapping): V2 training/validation plan with label bindings.
        split (Literal): Train or validation membership.
    Returns:
        JointPreferenceDataset: Authenticated cached-prefix dataset.
    """
    source: dict[str, object] = binding(
        plan, "data" if split == "train" else "validation_data"
    )
    return JointPreferenceDataset(
        Path(cast(str, source["path"])), cast(str, source["sha256"])
    )
