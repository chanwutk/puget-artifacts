# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Join successful V2 mask waves to genuine original or fresh prefix caches."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import cast, overload

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from m634.cache import CacheKind
from m634.features import FrozenFeatures, FrozenFeatureStore
from m634.hash_utils import file_sha256
from m634.labels import TrainingLabel
from m634.loss import ClassMass
from m634.schema import HeadName
from safetensors import safe_open
from torch.utils.data import Dataset

from .artifact import (
    binding,
    COMPLETION_SCHEMA,
    load_feature_store,
    load_plan,
    load_result,
    MaskPlan,
    PLAN_SCHEMA,
    read_bound_json,
    result_dir,
    SweepPlan,
)
from .fresh import load_fresh_plan
from .labels import _class_masses
from .selection import SCORE_WEIGHTED_POLICY

# This inventory owns real selected labels and direct roster rows, not a V1 alias.
DATA_SCHEMA: str = "m65-unified-data-v1"


def prepare_unified_inventory(
    waves: Sequence[tuple[Path, str]], *, split: str, nonlocalized_replay: bool = False
) -> dict[str, object]:
    """Authenticate complete covered/fresh waves and select successful examples.

    Fresh plans may regenerate labels from an authenticated historical feature
    inventory. Reuse its exact cache routes, not its old teacher or targets.

    Args:
        waves (Sequence[tuple[Path, str]]): Output roots and pinned completion hashes.
        split (str): Train or validation population; never combine them.
        nonlocalized_replay (bool): Select proven no/other-temporal rows from
            covered or explicitly nonlocalized fresh plans, never old time labels.

    Returns:
        dict[str, object]: Create-only publication payload, including cache origins.

    Raises:
        RuntimeError: Coverage, split, teacher, source, or sample identity differs.
    """
    if split not in ("train", "validation") or not waves:
        raise RuntimeError("unified labels require one nonempty split inventory")
    examples: list[dict[str, object]] = []
    excluded: list[str] = []
    sources: list[dict[str, object]] = []
    common: dict[str, object] = {}
    seen: set[str] = set()
    for root, digest in waves:
        completion: dict[str, object] = read_bound_json(
            root / "completion.json", digest
        )
        payload: dict[str, object] = read_bound_json(
            root / "plan.json", cast(str, completion["plan_sha256"])
        )
        if (
            completion.get("schema_version") != COMPLETION_SCHEMA
            or payload.get("split") != split
            or payload.get("mask_policy") not in (None, SCORE_WEIGHTED_POLICY)
        ):
            raise RuntimeError("unified wave completion or split differs")
        temporal_snapshot: dict[str, object] = {}
        if nonlocalized_replay:
            if payload.get("schema_version") != PLAN_SCHEMA and (
                payload.get("schema_version") != "m65-fresh-mask-plan-v1"
                or payload.get("nonlocalized_replay") is not True
                or "temporal_override" in payload
            ):
                raise RuntimeError(
                    "replay requires a covered or explicitly nonlocalized fresh plan"
                )
        else:
            temporal_snapshot = binding(payload, "temporal_snapshot")
            # E10 plans name the dataset explicitly; old plans use the wire V2.
            if payload.get("version", payload.get("data_version")) not in (
                "V2",
                "MuseV2",
            ) or not Path(cast(str, temporal_snapshot["path"])).name.startswith(
                "export_v2_"
            ):
                raise RuntimeError("unified data accepts Muse V2 waves only")
            read_bound_json(
                Path(cast(str, temporal_snapshot["path"])) / "manifest.json",
                cast(str, temporal_snapshot["sha256"]),
            )
        recipe_payload: dict[str, object] = payload
        if "parent_run_plan" not in payload:
            # Fresh plans bind their genuine original mask plan, not fake labels.
            original: dict[str, object] = binding(
                cast(dict[str, object], payload["inputs"]), "parent_mask_plan"
            )
            recipe_payload = read_bound_json(
                Path(cast(str, original["path"])), cast(str, original["sha256"])
            )
            if any(
                binding(recipe_payload, name) != binding(payload, name)
                for name in ("checkpoint", "source_export")
            ):
                raise RuntimeError("fresh parent teacher/source binding differs")
        shared: dict[str, object] = {
            "parent_run_plan": binding(recipe_payload, "parent_run_plan"),
            "checkpoint": binding(payload, "checkpoint"),
            "source_export": binding(payload, "source_export"),
            **(
                {"mask_policy": payload["mask_policy"]}
                if payload.get("mask_policy") is not None
                else {}
            ),
        }
        if (
            cast(dict[str, object], shared["checkpoint"])["run_plan_sha256"]
            != cast(dict[str, object], shared["parent_run_plan"])["sha256"]
        ):
            raise RuntimeError(
                "teacher checkpoint belongs to a different parent recipe"
            )
        if common and common != shared:
            raise RuntimeError(
                "unified waves have different teachers or source recipes"
            )
        common = shared
        plan: MaskPlan = (
            load_plan(root, cast(str, completion["plan_sha256"]))
            if payload["schema_version"] == PLAN_SCHEMA
            else load_fresh_plan(root, cast(str, completion["plan_sha256"]))
        )
        index: dict[str, dict[str, object]] = {
            cast(str, item["example_id"]): item
            for item in cast(list[dict[str, object]], completion["results"])
        }
        if len(index) != len(cast(list[object], completion["results"])) or set(
            index
        ) != {row.example_id for row in plan.rows}:
            raise RuntimeError(
                "unified wave does not cover its exact planned population"
            )
        clock_json: dict[str, str] = {}
        feature_examples: dict[str, dict[str, object]] = {}
        if isinstance(plan, SweepPlan):
            # Preparation needs only clocks, not packed masks. One projected read
            # avoids re-opening Parquet row groups in worker/video order.
            metadata: pa.Table = pq.read_table(
                plan.labels.bundle.rows.path,
                columns=["example_id", "clock_provenance_json"],
            )
            clock_json = dict(
                zip(
                    metadata.column("example_id").to_pylist(),
                    metadata.column("clock_provenance_json").to_pylist(),
                    strict=True,
                )
            )
        elif "feature_inventory" in payload:
            inventory_binding: dict[str, object] = binding(payload, "feature_inventory")
            inventory: dict[str, object] = read_bound_json(
                Path(cast(str, inventory_binding["path"])),
                cast(str, inventory_binding["sha256"]),
            )
            originals: list[dict[str, object]] = cast(
                list[dict[str, object]], inventory["examples"]
            )
            feature_examples = {
                cast(str, example["example_id"]): example for example in originals
            }
            if (
                inventory.get("schema_version") != DATA_SCHEMA
                or inventory.get("split") != split
                or binding(inventory, "source_export") != shared["source_export"]
                or len(feature_examples) != len(originals)
                or not {row.example_id for row in plan.rows}.issubset(feature_examples)
            ):
                raise RuntimeError(
                    "fresh feature inventory identity or coverage differs"
                )
        for row in plan.rows:
            if feature_examples:
                original_row: dict[str, object] = cast(
                    dict[str, object], feature_examples[row.example_id]["row"]
                )
                # Assignment may change; the question and physical inputs may not.
                if {
                    **original_row,
                    "part_id": row.part_id,
                    "frame_indices": tuple(
                        cast(list[int], original_row["frame_indices"])
                    ),
                } != asdict(row):
                    raise RuntimeError(
                        "fresh feature inventory question or geometry differs"
                    )
            replay_category: str = ""
            if nonlocalized_replay:
                replay_category = cast(
                    str, plan.roster_rows[row.context_id]["muse_category"]
                )
                if replay_category in (
                    "timestamp",
                    "relative_segment",
                    "event_relationship",
                ):
                    continue
                if not isinstance(plan, SweepPlan):
                    if (
                        plan.roster_rows[row.context_id].get("temporal_target_policy")
                        != "all_cubes"
                    ):
                        raise RuntimeError("fresh replay must retain every time cube")
                if replay_category not in ("no_temporal", "other_temporal"):
                    raise RuntimeError(
                        "replay contains an unclassified temporal question"
                    )
            if row.example_id in seen:
                raise RuntimeError(f"unified waves repeat example: {row.example_id}")
            seen.add(row.example_id)
            result: dict[str, object] | None = load_result(plan, row)
            entry: dict[str, object] = index[row.example_id]
            path: Path = result_dir(plan, row) / "result.json"
            if (
                result is None
                or entry["path"] != str(path)
                or entry["sha256"] != file_sha256(path)
                or entry["success"] != (result["outcome"] == "success")
                or entry["selected"] != result["selected"]
                or entry["supervise_temporal"] != result["supervise_temporal"]
            ):
                raise RuntimeError("unified completion result binding differs")
            if not entry["success"]:
                excluded.append(row.example_id)
                continue
            if nonlocalized_replay and (
                (
                    result["supervise_temporal"]
                    and payload.get("mask_policy") != SCORE_WEIGHTED_POLICY
                )
                or cast(dict[str, object], result["selected"])["branch"] != "spatial"
            ):
                raise RuntimeError(
                    "nonlocalized replay cannot carry old temporal supervision"
                )
            cache_source: dict[str, object] = {}
            feature_source: str = "fresh"
            if isinstance(plan, SweepPlan):
                clock: dict[str, object] = json.loads(clock_json[row.example_id])
                feature_source = "existing"
                cache_source = {
                    name: binding(payload, name)
                    for name in (
                        "vision_cache",
                        "text_cache",
                        "parent_labels",
                        "source_export",
                    )
                }
            else:
                clock = dict(cast(dict[str, object], result["clock_provenance"]))
                if feature_examples:
                    original: dict[str, object] = feature_examples[row.example_id]
                    feature_source = cast(str, original["feature_source"])
                    cache_source = dict(
                        cast(dict[str, object], original["cache_source"])
                    )
            examples.append(
                {
                    "example_id": row.example_id,
                    "row": asdict(row),
                    "result": {"path": str(path), "sha256": entry["sha256"]},
                    "clock_provenance": clock,
                    "roster_row": dict(plan.roster_rows[row.context_id]),
                    "feature_source": feature_source,
                    "cache_source": cache_source,
                    **(
                        {"is_temporal": False, "replay_category": replay_category}
                        if nonlocalized_replay
                        else {}
                    ),
                }
            )
        sources.append(
            {
                "path": str(root),
                "sha256": digest,
                "plan_sha256": completion["plan_sha256"],
                **(
                    {"role": "nonlocalized_replay"}
                    if nonlocalized_replay
                    else {"temporal_snapshot": temporal_snapshot}
                ),
            }
        )
    if not examples:
        raise RuntimeError("unified labels have no successful examples")
    return {
        "schema_version": DATA_SCHEMA,
        "experiment": "M6.6",
        "data_version": "MuseV2",
        "split": split,
        **common,
        "waves": sources,
        "examples": sorted(
            examples, key=lambda item: cast(dict[str, str], item["row"])["example_id"]
        ),
        "excluded_no_success": sorted(excluded),
    }


@dataclass(frozen=True)
class UnifiedLabelView(Sequence[TrainingLabel]):
    """Direct selected masks and exact clocks, independent of old label bundles.

    Attributes:
        payload (dict[str, object]): Authenticated unified inventory and source receipts.
        manifest_sha256 (str): Exact inventory identity, also used by fresh caches.
        examples (tuple[dict[str, object], ...]): Ordered selected metadata and clocks.
        result_metadata (tuple[dict[str, object], ...]): Authenticated mask metadata.
        masses (dict[HeadName, ClassMass]): Selected sample-normalized class masses.
        supervise_temporal (tuple[bool, ...]): V2 temporal winners, or every V3 row.
    """

    payload: dict[str, object]
    manifest_sha256: str
    examples: tuple[dict[str, object], ...]
    result_metadata: tuple[dict[str, object], ...]
    masses: dict[HeadName, ClassMass]
    supervise_temporal: tuple[bool, ...]

    @cached_property
    def example_ids(self) -> tuple[str, ...]:
        """Identify labels in dataset order for validation logits and manifests.

        Returns:
            tuple[str, ...]: Stable IDs matching each selected label's index.
        """
        return tuple(
            cast(dict[str, str], example["row"])["example_id"]
            for example in self.examples
        )

    @cached_property
    def is_temporal(self) -> tuple[bool, ...]:
        """Identify temporal questions separately from explicit nonlocalized replay.

        V2 exports contain only timestamp, relative-segment and event-relationship
        questions. Spatial-winning examples are still temporal questions.

        Returns:
            tuple[bool, ...]: True for V2-tier examples, False for old spatial replay.
        """
        return tuple(
            cast(bool, example.get("is_temporal", True)) for example in self.examples
        )

    def __len__(self) -> int:
        """Return selected population size.

        Returns:
            int: Number of successful verified samples.
        """
        return len(self.examples)

    @overload
    def __getitem__(self, index: int) -> TrainingLabel:
        """Return one label by its selected index."""
        ...

    @overload
    def __getitem__(self, index: slice) -> tuple[TrainingLabel, ...]:
        """Return labels from an explicit selected slice."""
        ...

    def __getitem__(
        self, index: int | slice
    ) -> TrainingLabel | tuple[TrainingLabel, ...]:
        """Read only target tensors; analysis teacher logits remain unloaded.

        Args:
            index (int | slice): Selected example position or explicit slice.
        Returns:
            TrainingLabel | tuple[TrainingLabel, ...]: Exact masks and physical clock.
        Raises:
            RuntimeError: Target tensors changed or differ from their geometry.
        """
        if isinstance(index, slice):
            return tuple(
                self[position] for position in range(*index.indices(len(self)))
            )
        example: dict[str, object] = self.examples[index]
        metadata: dict[str, object] = self.result_metadata[index]
        row: dict[str, object] = cast(dict[str, object], example["row"])
        result: dict[str, str] = cast(dict[str, str], example["result"])
        path: Path = Path(result["path"]).parent / "tensors.safetensors"
        if path.is_symlink() or file_sha256(path) != metadata["tensors_sha256"]:
            raise RuntimeError("unified label tensors changed")
        cubes: int = cast(int, row["cube_count"])
        patches: int = cast(int, row["grid_height"]) * cast(int, row["grid_width"])
        with safe_open(path, framework="pt", device="cpu") as reader:
            spatial: torch.Tensor = reader.get_tensor("spatial").reshape(
                cubes, patches
            )  # (C,P)
            joint: torch.Tensor = reader.get_tensor("joint").reshape(
                cubes, patches
            )  # (C,P)
            temporal: torch.Tensor = (
                reader.get_tensor("temporal")
                if "temporal" in reader.keys()
                else torch.ones(cubes, dtype=torch.bool)
            )  # (C,)
        if (
            spatial.dtype != torch.bool
            or joint.dtype != torch.bool
            or temporal.dtype != torch.bool
            or temporal.shape != (cubes,)
        ):
            raise RuntimeError(
                "unified label target dtype or temporal geometry differs"
            )
        clock: dict[str, object] = cast(dict[str, object], example["clock_provenance"])
        timestamps: torch.Tensor = torch.tensor(
            clock["timestamps_seconds"], dtype=torch.float32
        )  # (F,)
        return TrainingLabel(
            cast(str, row["example_id"]),
            cast(str, row["context_id"]),
            "qwen_nearest32_half",
            temporal,
            spatial,
            joint,
            torch.ones_like(spatial),
            timestamps,
            float(cast(float, row["duration_seconds"])),
        )


def load_unified_labels(path: Path, *, expected_sha256: str) -> UnifiedLabelView:
    """Authenticate one prepared successful-result inventory without fake parents.

    Args:
        path (Path): Published unified inventory JSON.
        expected_sha256 (str): Pinned inventory bytes.
    Returns:
        UnifiedLabelView: Direct targets, source identities and class masses.
    Raises:
        RuntimeError: Source completions, result identities or physical clocks differ.
    """
    payload: dict[str, object] = read_bound_json(path, expected_sha256)
    if payload.get("schema_version") != DATA_SCHEMA:
        raise RuntimeError("not an M6.5 unified data inventory")
    for wave in cast(list[dict[str, str]], payload["waves"]):
        completion: dict[str, object] = read_bound_json(
            Path(wave["path"]) / "completion.json", wave["sha256"]
        )
        if (
            completion.get("schema_version") != COMPLETION_SCHEMA
            or completion["plan_sha256"] != wave["plan_sha256"]
        ):
            raise RuntimeError("unified source completion changed")
    examples: tuple[dict[str, object], ...] = tuple(
        cast(list[dict[str, object]], payload["examples"])
    )
    if not examples:
        raise RuntimeError("unified labels have no successful examples")
    metadata: tuple[dict[str, object], ...] = tuple(
        read_bound_json(
            Path(cast(dict[str, str], example["result"])["path"]),
            cast(dict[str, str], example["result"])["sha256"],
        )
        for example in examples
    )
    seen: set[str] = set()
    for example, result in zip(examples, metadata, strict=True):
        row: dict[str, object] = cast(dict[str, object], example["row"])
        clock: dict[str, object] = cast(dict[str, object], example["clock_provenance"])
        key: str = cast(str, row["example_id"])
        if (
            key in seen
            or result["outcome"] != "success"
            or result["example_id"] != key
            or example["example_id"] != key
            or example["feature_source"] not in ("existing", "fresh")
            or result["geometry_sha256"] != row["geometry_sha256"]
            or result.get("mask_policy") != payload.get("mask_policy")
            or row["spatial_view"] != "qwen_nearest32_half"
            or len(cast(list[float], clock["timestamps_seconds"]))
            != 2 * cast(int, row["cube_count"])
            or clock["sampled_source_frame_indices"] != row["frame_indices"]
            or type(example.get("is_temporal", True)) is not bool
            or (
                example.get("is_temporal") is False
                and (
                    example.get("replay_category")
                    not in ("no_temporal", "other_temporal")
                    or (
                        result["supervise_temporal"]
                        and result.get("mask_policy") != SCORE_WEIGHTED_POLICY
                    )
                    or cast(dict[str, object], result["selected"])["branch"]
                    != "spatial"
                )
            )
        ):
            raise RuntimeError("unified target identity or sampled clock differs")
        if payload.get("mask_policy") == SCORE_WEIGHTED_POLICY and (
            result["supervise_temporal"] is not True
            or (
                cast(dict[str, object], result["selected"])["branch"] == "spatial"
                and result["temporal_positive_count"] != row["cube_count"]
            )
        ):
            raise RuntimeError("V3 requires temporal supervision on every selected row")
        seen.add(key)
    return UnifiedLabelView(
        payload,
        expected_sha256,
        examples,
        metadata,
        _class_masses(metadata),
        tuple(cast(bool, result["supervise_temporal"]) for result in metadata),
    )


class RoutedFeatureStore:
    """Route examples to independently authenticated existing or fresh caches.

    Attributes:
        stores (Mapping[str, FrozenFeatureStore]): Cache origins, never copied shards.
        routes (Mapping[str, str]): Exact example-to-origin join.
    """

    def __init__(
        self, stores: Mapping[str, FrozenFeatureStore], routes: Mapping[str, str]
    ) -> None:
        """Bind the immutable stores and exact selected coverage.

        Args:
            stores (Mapping[str, FrozenFeatureStore]): Authenticated cache origins.
            routes (Mapping[str, str]): Selected example routing.
        """
        self.stores: Mapping[str, FrozenFeatureStore] = stores
        self.routes: Mapping[str, str] = routes

    def get(self, example_id: str) -> FrozenFeatures:
        """Read one exact original feature record.

        Args:
            example_id (str): Geometry-specific verified example identity.
        Returns:
            FrozenFeatures: Unchanged frozen prefix output.
        """
        return self.stores[self.routes[example_id]].get(example_id)


def _feature_store(
    labels: UnifiedLabelView, kind: str, fresh: Mapping[str, dict[str, object]] | None
) -> RoutedFeatureStore:
    """Authenticate each origin once and route the selected examples.

    Args:
        labels (UnifiedLabelView): Selected examples and original cache bindings.
        kind (str): Vision or text role.
        fresh (Mapping[str, dict[str, object]] | None): Optional newly produced caches.
    Returns:
        RoutedFeatureStore: Complete selected coverage with genuine cache provenance.
    Raises:
        RuntimeError: A fresh cache is absent or bound to different labels/source.
    """
    stores: dict[str, FrozenFeatureStore] = {}
    routes: dict[str, str] = {}
    for example in labels.examples:
        row: dict[str, str] = cast(dict[str, str], example["row"])
        if example["feature_source"] == "existing":
            source: dict[str, object] = cast(dict[str, object], example["cache_source"])
            name: str = cast(str, binding(source, f"{kind}_cache")["sha256"])
            if name not in stores:
                stores[name] = load_feature_store(source, kind)
        else:
            if fresh is None or kind not in fresh:
                raise RuntimeError(
                    "successful fresh examples require fresh prefix caches"
                )
            name = "fresh"
            if name not in stores:
                root: Path = Path(cast(str, fresh[kind]["path"]))
                digest: str = cast(str, fresh[kind]["sha256"])
                manifest: dict[str, object] = read_bound_json(
                    root / "manifest.json", digest
                )
                stores[name] = FrozenFeatureStore(
                    root,
                    expected_manifest_sha256=digest,
                    expected_dataset_snapshot_sha256=cast(
                        str, manifest["dataset_snapshot_sha256"]
                    ),
                    expected_roster_manifest_sha256=labels.manifest_sha256,
                    expected_labels_manifest_sha256=labels.manifest_sha256,
                    expected_m41_contract_sha256=cast(
                        str, binding(labels.payload, "source_export")["contract_sha256"]
                    ),
                    kind=cast(CacheKind, kind),
                    expected_vision_prefix_depth=6 if kind == "vision" else None,
                )
        routes[row["example_id"]] = name
    return RoutedFeatureStore(stores, routes)


class UnifiedDataset(Dataset[dict[str, torch.Tensor]]):
    """Use the same half-only training tensors with direct verified V2 labels.

    Attributes:
        labels (UnifiedLabelView): Direct successful masks and exact clocks.
        vision (RoutedFeatureStore): Original or fresh frozen vision prefixes.
        text (RoutedFeatureStore): Original or fresh frozen text prefixes.
    """

    def __init__(
        self,
        labels: UnifiedLabelView,
        vision: RoutedFeatureStore,
        text: RoutedFeatureStore,
    ) -> None:
        """Bind prepared labels and their independently authenticated feature origins.

        Args:
            labels (UnifiedLabelView): Direct verified targets.
            vision (RoutedFeatureStore): Frozen six-block vision outputs.
            text (RoutedFeatureStore): Frozen twenty-three-block text outputs.
        """
        self.labels: UnifiedLabelView = labels
        self.vision: RoutedFeatureStore = vision
        self.text: RoutedFeatureStore = text

    def __len__(self) -> int:
        """Return successful sample count.

        Returns:
            int: Selected population size.
        """
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return the unchanged M6.5 input dictionary, including the branch flag.

        Args:
            index (int): Selected example position.
        Returns:
            dict[str, torch.Tensor]: One unpadded video's inputs and three targets.
        """
        label: TrainingLabel = self.labels[index]
        vision: FrozenFeatures = self.vision.get(label.example_id)
        text: FrozenFeatures = self.text.get(label.example_id)
        return {
            "vision": vision.hidden,
            "patch_mask": vision.mask,
            "text": text.hidden,
            "text_mask": text.mask,
            "timestamps": label.frame_timestamps,
            "target_spatial": label.spatial,
            "target_temporal": label.temporal,
            "target_joint": label.joint,
            "valid_patches": label.valid_patches,
            "supervise_temporal": torch.tensor(
                self.labels.supervise_temporal[index], dtype=torch.bool
            ),
        }


def build_unified_dataset(
    labels: UnifiedLabelView,
    *,
    fresh_caches: Mapping[str, dict[str, object]] | None = None,
) -> UnifiedDataset:
    """Join direct targets to original caches plus the minimal fresh extension.

    Args:
        labels (UnifiedLabelView): Authenticated successful-result inventory.
        fresh_caches (Mapping[str, dict[str, object]] | None): Vision/text bindings for fresh rows.
    Returns:
        UnifiedDataset: Same training interface without recomputing original caches.
    """
    return UnifiedDataset(
        labels,
        _feature_store(labels, "vision", fresh_caches),
        _feature_store(labels, "text", fresh_caches),
    )
