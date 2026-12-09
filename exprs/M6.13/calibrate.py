#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build M6.13's own-validation masks and exact recall thresholds.

The four commands form one restart-safe pipeline: prepare an exact held-out
plan, score cached prefixes, verify seven masks with Qwen, then calibrate raw
joint-logit gates, or temporal-pair gates with ``prepare --temporal-only``.
Temporal candidates retain every fine patch of selected original frame pairs;
their recall references come from Qwen, not training ranges. No feature cache
is regenerated, and model/Qwen execution remains uncompiled.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import logging
import math
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import Any, cast

EXPERIMENT_DIR: Path = Path(__file__).resolve().parent
ROOT: Path = EXPERIMENT_DIR.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "exprs/M6.5")]
import m65  # noqa: E402,F401 -- bootstrap existing experiment packages.
import numpy as np  # noqa: E402
import torch  # noqa: E402
from m6331 import PlanRow  # noqa: E402
from m6331.artifact import tensor_sha256  # noqa: E402
from m6332.artifact import _answer_evidence, decode_mask  # noqa: E402
from m6332.selection import KEEP_FRACTIONS  # noqa: E402
from m634.hash_utils import file_sha256  # noqa: E402
from m634.json_utils import canonical_json  # noqa: E402
from m634.publication import (  # noqa: E402
    publish_create_only_bytes,
    publish_create_only_json,
)
from m634.runtime import collate_relevance  # noqa: E402
from m65.artifact import binding, read_bound_json  # noqa: E402
from m65.selection import Candidate  # noqa: E402
from m721.inference.context import stage_media  # noqa: E402
from m721.inference.prompt import (  # noqa: E402
    prepare_prompt,
    PreparedPrompt,
    PreparedVideo,
)
from m721.plan.types import MediaLocator  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report  # noqa: E402
from stove.slurm import atomic_write_text, verify_source_snapshot  # noqa: E402
from stove.temporal_pruner import TemporalPrunerBatch  # noqa: E402

PLAN_SCHEMA: str = "m613-own-validation-calibration-plan-v1"
SCORE_SCHEMA: str = "m613-own-validation-product-logits-v1"
TARGET_SCHEMA: str = "m613-own-validation-qwen-targets-v1"
THRESHOLD_SCHEMA: str = "m613-own-validation-recall-thresholds-v1"
TARGET_RECALLS: tuple[float, ...] = (0.99, 0.975, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4)
# Separate schemas prevent historical product scores/references being reused.
TEMPORAL_READOUT: str = "temporal_pair_max"
TEMPORAL_SCORE_SCHEMA: str = "m613-own-validation-temporal-frame-logits-v1"
TEMPORAL_TARGET_SCHEMA: str = "m613-own-validation-qwen-temporal-pairs-v1"
TEMPORAL_THRESHOLD_SCHEMA: str = "m613-own-validation-temporal-recall-thresholds-v1"


def _temporal_only(plan: Mapping[str, object]) -> bool:
    """Identify the explicitly bound temporal-only readout.

    Args:
        plan (Mapping[str, object]): Calibration plan.
    Returns:
        bool: Whether masks/ranking use original temporal pairs only.
    """
    return plan.get("readout") == TEMPORAL_READOUT


def _timestamps(entry: Mapping[str, object]) -> torch.Tensor:
    """Read the unchanged individual sampled-frame clock from the inventory.

    Args:
        entry (Mapping[str, object]): Exact held-out inventory entry.
    Returns:
        torch.Tensor: CPU FP32 timestamps ``(F,)`` in original frame order.
    """
    clock: Mapping[str, object] = cast(Mapping[str, object], entry["clock_provenance"])
    return torch.tensor(clock["timestamps_seconds"], dtype=torch.float32)


def _module(name: str, path: Path) -> ModuleType:
    """Load one existing standalone experiment module without name collisions.

    Args:
        name (str): Unique ``sys.modules`` key.
        path (Path): Python source file.
    Returns:
        ModuleType: Imported module.
    """
    if name in sys.modules:
        return sys.modules[name]
    spec: ModuleSpec | None = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    result: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def _spatial() -> ModuleType:
    """Return M6.13's existing Qwen protocol and adjacent-pair implementation.

    Returns:
        ModuleType: Imported ``spatial_masks.py``.
    """
    return _module("m613_calibration_spatial", EXPERIMENT_DIR / "spatial_masks.py")


def _training() -> ModuleType:
    """Return M6.13's existing model/plan restoration code.

    Returns:
        ModuleType: Imported ``train.py``.
    """
    return _module("m613_calibration_train", EXPERIMENT_DIR / "train.py")


def _validation() -> ModuleType:
    """Return M6.13's strict completed-checkpoint restorer.

    Returns:
        ModuleType: Imported ``validate.py``.
    """
    return _module("m613_calibration_validate", EXPERIMENT_DIR / "validate.py")


def _data() -> ModuleType:
    """Return M6.13's exact cached-prefix dataset reader.

    Returns:
        ModuleType: Imported ``data.py``.
    """
    return _module("m613_calibration_data", EXPERIMENT_DIR / "data.py")


def _sample_path(root: Path, example_id: str, suffix: str) -> Path:
    """Map an arbitrary physical example ID to a safe artifact path.

    Args:
        root (Path): Artifact directory.
        example_id (str): Exact held-out physical ID.
        suffix (str): Filename suffix including its leading dot.
    Returns:
        Path: Stable hashed artifact path.
    """
    return root / "samples" / (hashlib.sha256(example_id.encode()).hexdigest() + suffix)


def _read_plan(path: Path, sha256: str) -> dict[str, object]:
    """Authenticate the fixed 4,240-example calibration plan.

    Args:
        path (Path): Published calibration plan.
        sha256 (str): Exact plan digest.
    Returns:
        dict[str, object]: Validated plan payload.
    Raises:
        RuntimeError: Schema, population, sweep, or assignment differs.
    """
    plan: dict[str, object] = read_bound_json(path, sha256)
    records: list[dict[str, object]] = cast(
        list[dict[str, object]], plan.get("records")
    )
    buckets: list[list[int]] = cast(list[list[int]], plan.get("buckets"))
    indices: list[int] = [index for bucket in buckets for index in bucket]
    spatial: ModuleType = _spatial()
    protocol: dict[str, object] = dict(spatial.PROTOCOL)
    if _temporal_only(plan):
        protocol["mask_policy"] = "temporal_pair_global_topk"
    if (
        plan.get("schema_version") != PLAN_SCHEMA
        or plan.get("sample_count") != 4240
        or len(records) != 4240
        or len({cast(str, row["example_id"]) for row in records}) != 4240
        or sorted(indices) != list(range(4240))
        or plan.get("keep_fractions") != list(KEEP_FRACTIONS)
        or plan.get("selection") != spatial.SELECTION
        or plan.get("qwen") != protocol
        or plan.get("readout", "product") not in {"product", TEMPORAL_READOUT}
        or (
            _temporal_only(plan)
            and plan.get("reference_unit") != "original_two_frame_pair"
        )
    ):
        raise RuntimeError("M6.13 own-validation calibration plan differs")
    return plan


def prepare(
    training_plan_path: Path,
    training_plan_sha256: str,
    validation_result_path: Path,
    validation_result_sha256: str,
    output: Path,
    score_root: Path,
    sweep_root: Path,
    source_manifest_sha256: str,
    workers: int,
    *,
    temporal_only: bool = False,
) -> dict[str, object]:
    """Bind the best checkpoint to exactly its 4,240 held-out cached examples.

    Args:
        training_plan_path (Path): Authenticated M6.13 training plan.
        training_plan_sha256 (str): Exact training-plan digest.
        validation_result_path (Path): Chosen best-epoch aggregate validation.
        validation_result_sha256 (str): Exact validation-result digest.
        output (Path): Create-only calibration plan destination.
        score_root (Path): Readout-specific saved-logit output directory.
        sweep_root (Path): Qwen sweep output directory.
        source_manifest_sha256 (str): Executing source snapshot digest.
        workers (int): Number of video-grouped GPU shards.
        temporal_only (bool): Rank pair-max temporal logits instead of products.
    Returns:
        dict[str, object]: Published plan payload.
    Raises:
        RuntimeError: Checkpoint, labels, inventory, or held-out coverage differs.
    """
    training_plan: dict[str, object] = read_bound_json(
        training_plan_path, training_plan_sha256
    )
    _training().verify_training_plan(training_plan)
    validation: dict[str, object] = read_bound_json(
        validation_result_path, validation_result_sha256
    )
    metadata: dict[str, str] = cast(dict[str, str], validation.get("metadata"))
    labels_binding: dict[str, object] = binding(training_plan, "validation_data")
    labels: dict[str, object] = read_bound_json(
        Path(cast(str, labels_binding["path"])), cast(str, labels_binding["sha256"])
    )
    records: list[dict[str, object]] = cast(
        list[dict[str, object]], labels.get("records")
    )
    example_ids: list[str] = [cast(str, row["example_id"]) for row in records]
    inventory_binding: dict[str, object] = binding(labels, "inventory")
    inventory: dict[str, object] = read_bound_json(
        Path(cast(str, inventory_binding["path"])),
        cast(str, inventory_binding["sha256"]),
    )
    inventory_rows: list[dict[str, object]] = cast(
        list[dict[str, object]], inventory.get("examples")
    )
    by_id: dict[str, dict[str, object]] = {
        cast(str, row["example_id"]): row for row in inventory_rows
    }
    checkpoint: Path = Path(metadata.get("checkpoint", ""))
    model_path: Path = checkpoint / "model.safetensors"
    all_view: Mapping[str, object] = cast(
        Mapping[str, object], cast(Mapping[str, object], validation.get("views"))["all"]
    )
    if (
        workers < 1
        or validation.get("schema_version") != "m613-validation-result-v1"
        or metadata.get("run_plan_sha256") != training_plan_sha256
        or metadata.get("validation_inventory_sha256") != labels_binding["sha256"]
        or labels.get("schema_version") != "m613-independent-preference-labels-v1"
        or labels.get("split") != "validation"
        or labels.get("sample_count") != 4240
        or len(example_ids) != 4240
        or len(set(example_ids)) != 4240
        or set(example_ids) - set(by_id)
        or all_view.get("sample_count") != 4240
        or not model_path.is_file()
        or file_sha256(model_path) != metadata.get("checkpoint_model_sha256")
    ):
        raise RuntimeError("M6.13 best validation/checkpoint population differs")
    exact: list[dict[str, object]] = [
        {"example_id": example_id, "example": by_id[example_id]}
        for example_id in example_ids
    ]
    preparation: ModuleType = _module(
        "m613_calibration_prepare", EXPERIMENT_DIR / "prepare_spatial_masks.py"
    )
    buckets: list[list[int]]
    estimates: list[dict[str, int]]
    buckets, estimates = preparation.video_buckets(exact, workers)
    spatial: ModuleType = _spatial()
    payload: dict[str, object] = {
        "schema_version": PLAN_SCHEMA,
        "training_plan": {
            "path": str(training_plan_path),
            "sha256": training_plan_sha256,
        },
        "validation_result": {
            "path": str(validation_result_path),
            "sha256": validation_result_sha256,
        },
        "validation_labels": dict(labels_binding),
        "validation_inventory": dict(inventory_binding),
        "checkpoint": {
            "path": str(checkpoint),
            "epoch": int(metadata["epoch"]),
            "step": int(metadata["step"]),
            "model_sha256": metadata["checkpoint_model_sha256"],
        },
        "source_manifest_sha256": source_manifest_sha256,
        "sample_count": 4240,
        "workers": workers,
        "score_root": str(score_root),
        "sweep_root": str(sweep_root),
        "keep_fractions": list(KEEP_FRACTIONS),
        "selection": spatial.SELECTION,
        "qwen": spatial.PROTOCOL,
        "records": exact,
        "buckets": buckets,
        "bucket_estimates": estimates,
    }
    if temporal_only:
        payload["readout"] = TEMPORAL_READOUT
        payload["reference_unit"] = "original_two_frame_pair"
        payload["qwen"] = {
            **spatial.PROTOCOL,
            "mask_policy": "temporal_pair_global_topk",
        }
    publish_create_only_json(output, payload, label="M6.13 calibration plan")
    return payload


def _score_metadata(plan: Mapping[str, object], plan_sha256: str) -> dict[str, str]:
    """Build the immutable metadata shared by every score payload.

    Args:
        plan (Mapping[str, object]): Calibration plan.
        plan_sha256 (str): Exact plan digest.
    Returns:
        dict[str, str]: Safetensors-compatible string metadata.
    """
    checkpoint: Mapping[str, object] = cast(Mapping[str, object], plan["checkpoint"])
    labels: Mapping[str, object] = cast(Mapping[str, object], plan["validation_labels"])
    return {
        "schema_version": (
            TEMPORAL_SCORE_SCHEMA if _temporal_only(plan) else SCORE_SCHEMA
        ),
        "calibration_plan_sha256": plan_sha256,
        "checkpoint_model_sha256": cast(str, checkpoint["model_sha256"]),
        "validation_labels_sha256": cast(str, labels["sha256"]),
    }


def _load_score(
    path: Path,
    row: PlanRow,
    metadata: Mapping[str, str],
    frame_timestamps: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Authenticate product grids or individual temporal logits/timestamps.

    Args:
        path (Path): Hashed score payload.
        row (PlanRow): Expected cube/patch geometry.
        metadata (Mapping[str, str]): Common checkpoint/plan identity.
        frame_timestamps (torch.Tensor | None): Expected original clock ``(F,)``;
            required for temporal scores and unused for product scores.
    Returns:
        tuple: Product logits ``(C,P)`` or pair-max logits ``(C,1)``, patch mask
            ``(C,P)``, cube mask ``(C,)``.
    Raises:
        RuntimeError: Identity, tensor inventory, dtype, or geometry differs.
    """
    temporal_only: bool = metadata["schema_version"] == TEMPORAL_SCORE_SCHEMA
    with safe_open(path, framework="pt", device="cpu") as reader:
        expected_metadata: dict[str, str] = {
            **metadata,
            "example_id": row.example_id,
            "grid_shape": json.dumps(
                [row.cube_count, row.grid_height, row.grid_width], separators=(",", ":")
            ),
        }
        keys: set[str] = {"patch_mask", "valid_cube_mask"}
        keys.update(
            {"temporal_frame_logits", "frame_timestamps"}
            if temporal_only
            else {"joint_logits"}
        )
        if reader.metadata() != expected_metadata or set(reader.keys()) != keys:
            raise RuntimeError("saved M6.13 calibration-logit identity differs")
        logits: torch.Tensor  # (C,P) product or (C,1) temporal pair maximum.
        if temporal_only:
            frames: torch.Tensor = reader.get_tensor("temporal_frame_logits")  # (F,)
            timestamps: torch.Tensor = reader.get_tensor("frame_timestamps")  # (F,)
            if (
                frames.dtype != torch.float32
                or timestamps.dtype != torch.float32
                or frames.shape != (2 * row.cube_count,)
                or timestamps.shape != frames.shape
                or frame_timestamps is None
                or not torch.equal(timestamps, frame_timestamps)
                or not bool(torch.isfinite(frames).all())
                or not bool(torch.isfinite(timestamps).all())
            ):
                raise RuntimeError(
                    "saved temporal logits or original frame clock differs"
                )
            logits = frames.reshape(-1, 2).amax(-1, keepdim=True)  # (C,1)
        else:
            logits = reader.get_tensor("joint_logits")  # (C,P)
        patch: torch.Tensor = reader.get_tensor("patch_mask")  # (C,P)
        cubes: torch.Tensor = reader.get_tensor("valid_cube_mask")  # (C,)
    patches: int = row.grid_height * row.grid_width
    if (
        path.is_symlink()
        or logits.dtype != torch.float32
        or patch.dtype != torch.bool
        or cubes.dtype != torch.bool
        or logits.shape != (row.cube_count, 1 if temporal_only else patches)
        or patch.shape != (row.cube_count, patches)
        or cubes.shape != (row.cube_count,)
    ):
        raise RuntimeError("saved M6.13 product logits have different geometry")
    return logits, patch, cubes


def score(plan: Mapping[str, object], plan_sha256: str, part_id: int) -> int:
    """Score one disjoint cached-prefix shard with the restored best checkpoint.

    Args:
        plan (Mapping[str, object]): Exact calibration plan.
        plan_sha256 (str): Plan digest stored in every payload.
        part_id (int): Zero-based video-grouped shard.
    Returns:
        int: Assigned examples, including authenticated resume hits.
    Raises:
        RuntimeError: CUDA, cached input, checkpoint, or output identity differs.
    """
    if torch.cuda.device_count() != 1:
        raise RuntimeError("M6.13 calibration scoring requires one isolated CUDA GPU")
    buckets: list[list[int]] = cast(list[list[int]], plan["buckets"])
    if not 0 <= part_id < len(buckets):
        raise ValueError("part-id is outside calibration buckets")
    verify_source_snapshot(
        ROOT, expected_manifest_sha256=cast(str, plan["source_manifest_sha256"])
    )
    training_binding: Mapping[str, object] = cast(
        Mapping[str, object], plan["training_plan"]
    )
    training_plan: dict[str, object] = read_bound_json(
        Path(cast(str, training_binding["path"])),
        cast(str, training_binding["sha256"]),
    )
    dataset: Any = _data().load_dataset(training_plan, "validation")
    dataset_indices: dict[str, int] = {
        example_id: index for index, example_id in enumerate(dataset.example_ids)
    }
    records: list[dict[str, object]] = cast(list[dict[str, object]], plan["records"])
    selected: list[int] = buckets[part_id]
    output: Path = Path(cast(str, plan["score_root"]))
    metadata: dict[str, str] = _score_metadata(plan, plan_sha256)
    temporal_only: bool = _temporal_only(plan)
    pending: list[int] = []
    for record_index in selected:
        entry: Mapping[str, object] = cast(
            Mapping[str, object], records[record_index]["example"]
        )
        row: PlanRow = PlanRow.from_dict(cast(Mapping[str, object], entry["row"]))
        path: Path = _sample_path(output, row.example_id, ".safetensors")
        if path.exists():
            _load_score(
                path, row, metadata, _timestamps(entry) if temporal_only else None
            )
        else:
            pending.append(record_index)
    completed: int = len(selected) - len(pending)
    report(
        100 * completed / max(1, len(selected)),
        progress_total=(completed, len(selected)),
    )
    if not pending:
        return len(selected)
    checkpoint: Path = Path(
        cast(str, cast(Mapping[str, object], plan["checkpoint"])["path"])
    )
    device: torch.device = torch.device("cuda", 0)
    wrapper: torch.nn.Module = _validation().restore_module(training_plan, checkpoint)
    model: Any = wrapper.get_submodule("model").to(device).requires_grad_(False).eval()
    with torch.inference_mode():
        for record_index in pending:
            entry: Mapping[str, object] = cast(
                Mapping[str, object], records[record_index]["example"]
            )
            row: PlanRow = PlanRow.from_dict(cast(Mapping[str, object], entry["row"]))
            dataset_index: int = dataset_indices[row.example_id]
            batch: dict[str, torch.Tensor] = {
                name: value.to(device, non_blocking=True)
                for name, value in collate_relevance(
                    [dataset[dataset_index]], assume_no_patch_padding=True
                ).items()
            }
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model_batch: TemporalPrunerBatch = TemporalPrunerBatch(
                    vision_inputs=batch["vision"],
                    text_inputs=batch["text"],
                    patch_mask=batch["patch_mask"],
                    frame_timestamps=batch["timestamps"],
                    text_attention_mask=batch["text_mask"],
                )
                # The ordinary forward exposes individual temporal logits;
                # joint_scores would average them and multiply spatial scores.
                prediction: Any = (
                    model(model_batch)
                    if temporal_only
                    else model.joint_scores(model_batch)
                )
            tensors: dict[str, torch.Tensor]
            if temporal_only:
                tensors = {
                    "temporal_frame_logits": prediction.temporal_logits[0]
                    .float()
                    .cpu(),  # (F,)
                    "frame_timestamps": batch["timestamps"][0].float().cpu(),  # (F,)
                    "patch_mask": prediction.patch_mask[0].bool().cpu(),  # (C,P)
                    "valid_cube_mask": prediction.valid_frame_mask[0]
                    .reshape(-1, 2)
                    .all(-1)
                    .cpu(),  # (C,)
                }
            else:
                tensors = {
                    "joint_logits": prediction.joint_logits[0].float().cpu(),  # (C,P)
                    "patch_mask": prediction.patch_mask[0].bool().cpu(),  # (C,P)
                    "valid_cube_mask": prediction.valid_cube_mask[0]
                    .bool()
                    .cpu(),  # (C,)
                }
            path = _sample_path(output, row.example_id, ".safetensors")
            publish_create_only_bytes(
                path,
                save(
                    tensors,
                    metadata={
                        **metadata,
                        "example_id": row.example_id,
                        "grid_shape": json.dumps(
                            [row.cube_count, row.grid_height, row.grid_width],
                            separators=(",", ":"),
                        ),
                    },
                ),
                label="M6.13 validation calibration logits",
            )
            _load_score(
                path, row, metadata, _timestamps(entry) if temporal_only else None
            )
            completed += 1
            report(
                100 * completed / len(selected),
                progress_total=(completed, len(selected)),
            )
    return len(selected)


def finalize_scores(
    plan: Mapping[str, object], plan_sha256: str, output: Path
) -> dict[str, object]:
    """Publish one exact-coverage manifest after all score shards complete.

    Args:
        plan (Mapping[str, object]): Calibration plan.
        plan_sha256 (str): Exact plan digest.
        output (Path): Create-only score manifest path.
    Returns:
        dict[str, object]: Score manifest.
    Raises:
        RuntimeError: Any of the exact 4,240 payloads is absent or invalid.
    """
    records: list[dict[str, object]] = cast(list[dict[str, object]], plan["records"])
    root: Path = Path(cast(str, plan["score_root"]))
    metadata: dict[str, str] = _score_metadata(plan, plan_sha256)
    ledger: Any = hashlib.sha256()
    example_ids: list[str] = []
    for record in records:
        entry: Mapping[str, object] = cast(Mapping[str, object], record["example"])
        row: PlanRow = PlanRow.from_dict(cast(Mapping[str, object], entry["row"]))
        path: Path = _sample_path(root, row.example_id, ".safetensors")
        _load_score(
            path, row, metadata, _timestamps(entry) if _temporal_only(plan) else None
        )
        ledger.update(f"{file_sha256(path)}  {path.name}\n".encode())
        example_ids.append(row.example_id)
    manifest: dict[str, object] = {
        "schema_version": metadata["schema_version"],
        "metadata": metadata,
        "sample_count": len(example_ids),
        "example_ids": example_ids,
        "logits_dtype": "float32",
        "payloads_sha256": ledger.hexdigest(),
    }
    publish_create_only_json(output, manifest, label="M6.13 calibration-logit manifest")
    return manifest


def sweep(
    plan: Mapping[str, object],
    plan_sha256: str,
    score_manifest_sha256: str,
    part_id: int,
) -> int:
    """Run the existing seven-mask adjacent-correct Qwen loop on saved logits.

    Args:
        plan (Mapping[str, object]): Calibration plan.
        plan_sha256 (str): Exact plan digest.
        score_manifest_sha256 (str): Complete product-logit manifest digest.
        part_id (int): Video-grouped Qwen shard.
    Returns:
        int: Assigned examples including authenticated resume hits.
    Raises:
        RuntimeError: Source, Qwen input, score, or resumed evidence differs.
    """
    if torch.cuda.device_count() != 1:
        raise RuntimeError("M6.13 calibration sweep requires one isolated CUDA GPU")
    buckets: list[list[int]] = cast(list[list[int]], plan["buckets"])
    if not 0 <= part_id < len(buckets):
        raise ValueError("part-id is outside calibration buckets")
    verify_source_snapshot(
        ROOT, expected_manifest_sha256=cast(str, plan["source_manifest_sha256"])
    )
    score_root: Path = Path(cast(str, plan["score_root"]))
    temporal_only: bool = _temporal_only(plan)
    score_manifest: dict[str, object] = read_bound_json(
        score_root / "manifest.json", score_manifest_sha256
    )
    records: list[dict[str, object]] = cast(list[dict[str, object]], plan["records"])
    if (
        score_manifest.get("schema_version")
        != _score_metadata(plan, plan_sha256)["schema_version"]
        or score_manifest.get("metadata") != _score_metadata(plan, plan_sha256)
        or score_manifest.get("example_ids")
        != [cast(str, row["example_id"]) for row in records]
    ):
        raise RuntimeError("M6.13 score manifest differs from calibration plan")
    spatial: ModuleType = _spatial()
    output: Path = Path(cast(str, plan["sweep_root"]))
    indices: list[int] = buckets[part_id]
    pending: list[tuple[dict[str, object], PlanRow, dict[str, object]]] = []
    completed: int = 0
    for index in indices:
        record: dict[str, object] = records[index]
        entry: dict[str, object] = cast(dict[str, object], record["example"])
        row: PlanRow = PlanRow.from_dict(cast(Mapping[str, object], entry["row"]))
        identity: dict[str, object] = {
            "schema_version": "m613-own-validation-sweep-result-v1",
            "example_id": row.example_id,
            "context_id": row.context_id,
            "calibration_plan_sha256": plan_sha256,
            "score_manifest_sha256": score_manifest_sha256,
        }
        result_path: Path = _sample_path(output, row.example_id, ".json")
        result: dict[str, object] | None = spatial._read_progress(result_path, identity)
        if result is None:
            pending.append((entry, row, identity))
        elif result.get("complete") is not True:
            raise RuntimeError("published M6.13 calibration sweep is incomplete")
        else:
            completed += 1
    total: int = len(indices)
    report(100 * completed / max(1, total), progress_total=(completed, total))
    if not pending:
        return completed
    device: torch.device = torch.device("cuda", 0)
    padding: ModuleType = spatial._padding_module()
    runtime: Any = spatial.legacy_runtime_module().load_runtime(device)
    groups: dict[
        tuple[object, ...], list[tuple[dict[str, object], PlanRow, dict[str, object]]]
    ] = {}
    for entry, row, identity in pending:
        clock_record: Mapping[str, object] = cast(
            Mapping[str, object], entry["clock_provenance"]
        )
        groups.setdefault(
            (
                row.media_sha256,
                row.frame_indices,
                row.fit_height,
                row.fit_width,
                row.fit_interpolation,
                tuple(cast(Sequence[float], clock_record["timestamps_seconds"])),
            ),
            [],
        ).append((entry, row, identity))
    metadata: dict[str, str] = _score_metadata(plan, plan_sha256)
    logger: logging.Logger = logging.getLogger("m613.calibrate.sweep")
    for group in groups.values():
        first_entry: dict[str, object]
        first: PlanRow
        first_entry, first, _ = group[0]
        clock: Any = padding._clock(first, first_entry["clock_provenance"])
        example: Any = padding.PaddingExample(
            first_entry, first, clock, (), (), False, ""
        )
        locator: MediaLocator = MediaLocator(**json.loads(first.media_locator_json))
        with tempfile.TemporaryDirectory(prefix="m613_calibration_") as temporary:
            staged: dict[str, Path] = stage_media(
                {first.media_sha256: locator}, Path(temporary)
            )
            frames: tuple[Any, ...]
            decoded: Any
            frames, decoded = padding._decode_geometry(
                example, staged[first.media_sha256]
            )
        prepared_video: PreparedVideo | None = None
        coarse: Any = None
        for entry, row, identity in group:
            roster: Mapping[str, object] = cast(
                Mapping[str, object], entry["roster_row"]
            )
            choices: Sequence[str] = cast(Sequence[str], roster["choice_texts"])
            if not choices or any(
                not choice or choice not in row.question for choice in choices
            ):
                raise RuntimeError(
                    "calibration scorer/Qwen prompt must retain all choices"
                )
            logits_flat: torch.Tensor
            patch_mask: torch.Tensor
            cube_mask: torch.Tensor
            score_path: Path = _sample_path(score_root, row.example_id, ".safetensors")
            logits_flat, patch_mask, cube_mask = _load_score(
                score_path, row, metadata, _timestamps(entry) if temporal_only else None
            )
            if not bool(patch_mask.all()) or not bool(cube_mask.all()):
                raise RuntimeError("calibration sweep expects unpadded held-out inputs")
            logits: torch.Tensor = logits_flat.reshape(
                (row.cube_count, 1, 1)
                if temporal_only
                else (row.cube_count, row.grid_height, row.grid_width)
            )  # (C,1,1) temporal pairs or (C,H,W) product patches.
            prompt: PreparedPrompt = prepare_prompt(
                runtime.processor,
                im_end_id=runtime.im_end_id,
                frames=frames,
                question=row.question,
                gold_label=cast(str, roster["gold_label"]),
                choice_labels=cast(Sequence[str], roster["choice_labels"]),
                sample_id=row.context_id,
                source_frame_count=decoded.source_frame_count,
                source_fps=decoded.source_fps,
                frame_indices=row.frame_indices,
                device=device,
                prepared_video=prepared_video,
                frame_timestamps_seconds=clock.timestamps_seconds,
            )
            prepared_video = prompt.prepared_video
            if tuple(prompt.verifier_input.grid_thw[0].tolist()) != (
                row.cube_count,
                2 * row.grid_height,
                2 * row.grid_width,
            ):
                raise RuntimeError("Qwen preprocessing changed calibration geometry")
            if coarse is None:
                coarse = runtime.prepare_coarse(prompt, frames)
            full_identity: dict[str, object] = {
                **identity,
                "prompt_sha256": prompt.prompt_sha256,
                (
                    "temporal_pair_logits_sha256"
                    if temporal_only
                    else "product_logits_sha256"
                ): tensor_sha256(logits),
            }
            partial: Path = _sample_path(output / "partial", row.example_id, ".json")
            previous: dict[str, object] | None = spatial._read_progress(
                partial, full_identity
            )

            def evaluate(candidate: Any) -> Mapping[str, object]:
                """Run one existing restricted-choice observation.

                Args:
                    candidate (Any): Existing M6.5 spatial candidate.
                Returns:
                    Mapping[str, object]: Existing answer probability statistics.
                """
                return _answer_evidence(
                    runtime.answer(prompt, candidate.mask, coarse, row, roster),
                    tuple(cast(Sequence[str], roster["choice_labels"])),
                    cast(str, roster["gold_label"]),
                )

            def save_partial(attempts: list[dict[str, object]]) -> None:
                """Atomically preserve each completed Qwen candidate.

                Args:
                    attempts (list[dict[str, object]]): Evaluated prefix.
                Returns:
                    None.
                """
                atomic_write_text(
                    partial,
                    canonical_json({**full_identity, "attempts": attempts}) + "\n",
                )

            attempts: list[dict[str, object]]
            selected: int | None
            sweep_function: Callable[
                ..., tuple[list[dict[str, object]], int | None]
            ] = (
                sweep_temporal_candidates if temporal_only else spatial.sweep_candidates
            )
            attempts, selected = sweep_function(
                logits,
                cast(str, roster["gold_label"]),
                evaluate,
                previous=(
                    cast(Sequence[Mapping[str, object]], previous["attempts"])
                    if previous
                    else ()
                ),
                on_attempt=save_partial,
                **(
                    {"grid_height": row.grid_height, "grid_width": row.grid_width}
                    if temporal_only
                    else {}
                ),
            )
            result_path = _sample_path(output, row.example_id, ".json")
            publish_create_only_json(
                result_path,
                {
                    **full_identity,
                    "complete": True,
                    "outcome": "success" if selected is not None else "no_stable_pair",
                    "selection_policy": spatial.SELECTION,
                    "score_payload": {
                        "path": str(score_path),
                        "sha256": file_sha256(score_path),
                    },
                    "attempts": attempts,
                    "selected": selected,
                    "selected_fraction": (
                        attempts[selected]["keep_fraction"]
                        if selected is not None
                        else None
                    ),
                },
                label="M6.13 own-validation Qwen sweep",
            )
            logger.info("context=%s selected=%s", row.context_id, selected)
            completed += 1
            report(100 * completed / total, progress_total=(completed, total))
    return completed


def sweep_temporal_candidates(
    pair_logits: torch.Tensor,
    gold: str,
    evaluate: Callable[[Candidate], Mapping[str, object]],
    *,
    grid_height: int,
    grid_width: int,
    previous: Sequence[Mapping[str, object]] = (),
    on_attempt: Callable[[list[dict[str, object]]], None] | None = None,
) -> tuple[list[dict[str, object]], int | None]:
    """Reuse the seven-K stable sweep, expanding selected pairs only for Qwen.

    Ranking counts original pairs, not patches. Saved Boolean masks stay on
    ``(C,1,1)``; their explicit pair counts and fine-token counts are both true.
    The existing sweep reuses identical masks, authenticates resumable prefixes,
    and never accepts a lone terminal K=1 success.

    Args:
        pair_logits (torch.Tensor): CPU FP32 max-frame logits ``(C,1,1)``.
        gold (str): Correct restricted-choice label.
        evaluate (Callable): Qwen evidence for the expanded fine-tier mask.
        grid_height (int): Fine-grid height per original pair.
        grid_width (int): Fine-grid width per original pair.
        previous (Sequence[Mapping]): Authenticated prior attempts.
        on_attempt (Callable | None): Atomic evaluated-prefix publisher.
    Returns:
        tuple: All seven attempts and first adjacent-correct smaller index.
    Raises:
        RuntimeError: A resumed pair count or mask identity differs.
    """
    patches: int = grid_height * grid_width
    restored: list[dict[str, object]] = []
    for attempt in previous:
        kept: int = cast(int, attempt["kept_pairs"])
        if (
            attempt.get("mask_unit") != "original_two_frame_pair"
            or attempt["fine_kept_tokens"] != kept * patches
        ):
            raise RuntimeError("saved temporal pair/fine-token counts differ")
        restored.append({**attempt, "fine_kept_tokens": kept})

    def expanded(candidate: Candidate) -> Mapping[str, object]:
        """Give Qwen every fine patch of each selected original pair.

        Args:
            candidate (Candidate): Compact pair-ranking candidate.
        Returns:
            Mapping[str, object]: Restricted-choice answer evidence.
        """
        mask: torch.Tensor = candidate.mask.expand(
            -1, grid_height, grid_width
        ).contiguous()  # (C,H,W)
        return evaluate(
            Candidate(
                "temporal",
                candidate.keep_fraction,
                mask,
                mask,
                candidate.fine_kept_tokens * patches,
                candidate.keep_ratio,
            )
        )

    def annotated(attempts: list[dict[str, object]]) -> list[dict[str, object]]:
        """Make pair-reference granularity and actual fine-token budgets explicit.

        Args:
            attempts (list[dict[str, object]]): Native pair-grid attempts.
        Returns:
            list[dict[str, object]]: Same evidence with both count units.
        """
        return [
            {
                **attempt,
                "kept_pairs": attempt["fine_kept_tokens"],
                "fine_kept_tokens": cast(int, attempt["fine_kept_tokens"]) * patches,
                "mask_unit": "original_two_frame_pair",
            }
            for attempt in attempts
        ]

    def persist(attempts: list[dict[str, object]]) -> None:
        """Publish a true fine-token-count prefix using the caller's writer.

        Args:
            attempts (list[dict[str, object]]): Completed native pair attempts.
        Returns:
            None.
        """
        if on_attempt is not None:
            on_attempt(annotated(attempts))

    attempts: list[dict[str, object]]
    selected: int | None
    attempts, selected = _spatial().sweep_candidates(
        pair_logits, gold, expanded, previous=restored, on_attempt=persist
    )
    return annotated(attempts), selected


def select_recall(
    positive_counts: Mapping[np.float32, int],
    target_recall: float,
    *,
    temporal_pairs: bool = False,
) -> dict[str, object]:
    """Select the highest inclusive FP32 bin satisfying verified-positive recall.

    Args:
        positive_counts (Mapping[np.float32, int]): Exact positive counts per logit.
        target_recall (float): Required recall in ``(0,1]``.
        temporal_pairs (bool): Count verified original pairs and use inclusive
            raw-logit ``>=`` instead of the historical strict product gate.
    Returns:
        dict[str, object]: Inclusive temporal or strict product cutoff and recall.
    Raises:
        ValueError: Counts or recall are invalid.
        RuntimeError: Exact FP32 gate semantics cannot be reproduced.
    """
    fraction: Fraction = Fraction(str(target_recall))
    if (
        not 0 < fraction <= 1
        or not positive_counts
        or any(
            not math.isfinite(float(logit)) or count <= 0
            for logit, count in positive_counts.items()
        )
    ):
        raise ValueError("recall selection requires finite positive FP32 counts")
    positives: int = sum(positive_counts.values())
    required: int = (
        fraction.numerator * positives + fraction.denominator - 1
    ) // fraction.denominator
    tp: int = 0
    previous: int = 0
    inclusion: np.float32 | None = None
    for logit in sorted(positive_counts, key=float, reverse=True):
        previous = tp
        tp += positive_counts[logit]
        if tp >= required:
            inclusion = np.float32(logit)
            break
    assert inclusion is not None
    cutoff: float = (
        float(inclusion)
        if temporal_pairs
        else float(np.nextafter(inclusion, np.float32(-np.inf)))
    )
    observed: int = sum(
        count
        for logit, count in positive_counts.items()
        if (float(logit) >= cutoff if temporal_pairs else float(logit) > cutoff)
    )
    if observed != tp or previous >= required:
        raise RuntimeError("FP32 recall cutoff differs from highest qualifying bin")
    label: str = f"{100 * target_recall:g}".replace(".", "p")
    return {
        "point": f"recall{label}",
        "target_recall": target_recall,
        "inclusion_logit": float(inclusion),
        "raw_logit_cutoff": cutoff,
        "probability_threshold": math.exp(-float(np.logaddexp(0.0, -inclusion))),
        "raw_operator": ">=" if temporal_pairs else ">",
        "tp": tp,
        ("positive_pairs" if temporal_pairs else "positive_patches"): positives,
        "required_tp": required,
        "achieved_recall": tp / positives,
    }


def calibrate(
    plan: Mapping[str, object],
    plan_sha256: str,
    score_manifest_sha256: str,
    output_root: Path,
) -> dict[str, object]:
    """Publish nine product recall gates or the temporal 99%-pair-recall gate.

    Args:
        plan (Mapping[str, object]): Calibration plan.
        plan_sha256 (str): Exact plan digest.
        score_manifest_sha256 (str): Complete product-logit manifest digest.
        output_root (Path): Create-only aggregate artifact directory.
    Returns:
        dict[str, object]: Published threshold document.
    Raises:
        RuntimeError: Sweep coverage, selected masks, or score identity differs.
    """
    records: list[dict[str, object]] = cast(list[dict[str, object]], plan["records"])
    score_root: Path = Path(cast(str, plan["score_root"]))
    score_manifest: dict[str, object] = read_bound_json(
        score_root / "manifest.json", score_manifest_sha256
    )
    metadata: dict[str, str] = _score_metadata(plan, plan_sha256)
    temporal_only: bool = _temporal_only(plan)
    if (
        score_manifest.get("schema_version") != metadata["schema_version"]
        or score_manifest.get("metadata") != metadata
        or score_manifest.get("logits_dtype") != "float32"
        or score_manifest.get("sample_count") != len(records)
        or score_manifest.get("example_ids")
        != [cast(str, row["example_id"]) for row in records]
    ):
        raise RuntimeError("score manifest metadata differs before calibration")
    sweep_root: Path = Path(cast(str, plan["sweep_root"]))
    positive_counts: dict[np.float32, int] = {}
    selected_rows: list[dict[str, object]] = []
    discarded: list[str] = []
    spatial: ModuleType = _spatial()
    for record in records:
        entry: Mapping[str, object] = cast(Mapping[str, object], record["example"])
        row: PlanRow = PlanRow.from_dict(cast(Mapping[str, object], entry["row"]))
        result_path: Path = _sample_path(sweep_root, row.example_id, ".json")
        result: dict[str, object] = read_bound_json(
            result_path, file_sha256(result_path)
        )
        selected: int | None = cast(int | None, result.get("selected"))
        attempts: list[dict[str, object]] = cast(
            list[dict[str, object]], result.get("attempts")
        )
        if (
            result.get("complete") is not True
            or result.get("example_id") != row.example_id
            or result.get("context_id") != row.context_id
            or result.get("calibration_plan_sha256") != plan_sha256
            or result.get("score_manifest_sha256") != score_manifest_sha256
            or result.get("selection_policy") != spatial.SELECTION
            or [attempt.get("keep_fraction") for attempt in attempts]
            != list(KEEP_FRACTIONS)
            or result.get("outcome")
            != ("success" if selected is not None else "no_stable_pair")
        ):
            raise RuntimeError("M6.13 Qwen sweep coverage is incomplete")
        expected: int | None = next(
            (
                index
                for index in range(len(attempts) - 1)
                if cast(Mapping[str, object], attempts[index]["observation"])["correct"]
                and cast(Mapping[str, object], attempts[index + 1]["observation"])[
                    "correct"
                ]
            ),
            None,
        )
        if selected != expected:
            raise RuntimeError("M6.13 Qwen sweep changed adjacent-pair selection")
        if selected is None:
            discarded.append(row.example_id)
            continue
        target: torch.Tensor = decode_mask(attempts[selected]).reshape(
            row.cube_count, -1
        )  # (C,1) temporal pairs or (C,P) product patches.
        logits: torch.Tensor
        patch: torch.Tensor
        cubes: torch.Tensor
        score_path: Path = _sample_path(score_root, row.example_id, ".safetensors")
        logits, patch, cubes = _load_score(
            score_path, row, metadata, _timestamps(entry) if temporal_only else None
        )
        valid: torch.Tensor = (
            patch.all(-1, keepdim=True) if temporal_only else patch
        ) & cubes[
            :, None
        ]  # (C,1) or (C,P)
        if temporal_only:
            selected_attempt: Mapping[str, object] = attempts[selected]
            expected_mask: torch.Tensor = (
                _spatial().make_candidates(logits[:, :, None])[selected].mask
            )  # (C,1,1)
            if (
                result.get("score_payload")
                != {"path": str(score_path), "sha256": file_sha256(score_path)}
                or result.get("temporal_pair_logits_sha256")
                != tensor_sha256(logits[:, :, None])
                or selected_attempt.get("mask_unit") != "original_two_frame_pair"
                or selected_attempt.get("kept_pairs") != int(target.sum())
                or selected_attempt.get("fine_kept_tokens")
                != int(target.sum()) * row.grid_height * row.grid_width
                or not torch.equal(target, expected_mask.reshape(row.cube_count, 1))
                or selected_attempt.get("mask_sha256") != tensor_sha256(expected_mask)
            ):
                raise RuntimeError(
                    "verified temporal pair target or score binding differs"
                )
        if target.shape != logits.shape or bool((target & ~valid).any()):
            raise RuntimeError(
                "selected Qwen target differs from product-logit geometry"
            )
        values: np.ndarray = logits[target & valid].numpy()  # (N,), FP32.
        unique: np.ndarray
        counts: np.ndarray
        unique, counts = np.unique(values, return_counts=True)
        for value, count in zip(unique, counts, strict=True):
            key: np.float32 = np.float32(value)
            positive_counts[key] = positive_counts.get(key, 0) + int(count)
        selected_rows.append(
            {
                "example_id": row.example_id,
                "selected_fraction": attempts[selected]["keep_fraction"],
                ("positive_pairs" if temporal_only else "positive_patches"): int(
                    target.sum()
                ),
                "result": {
                    "path": str(result_path),
                    "sha256": file_sha256(result_path),
                },
                "mask_sha256": attempts[selected]["mask_sha256"],
            }
        )
    targets_path: Path = output_root / "targets.json"
    targets: dict[str, object] = {
        "schema_version": TEMPORAL_TARGET_SCHEMA if temporal_only else TARGET_SCHEMA,
        "calibration_plan_sha256": plan_sha256,
        "score_manifest_sha256": score_manifest_sha256,
        "source_sample_count": len(records),
        "sample_count": len(selected_rows),
        "discarded_count": len(discarded),
        "records": selected_rows,
        "discarded_no_stable_pair": discarded,
    }
    if temporal_only:
        targets["readout"] = TEMPORAL_READOUT
        targets["reference_unit"] = "original_two_frame_pair"
    publish_create_only_json(targets_path, targets, label="M6.13 calibration targets")
    ordered: list[np.float32] = sorted(positive_counts, key=float)
    counts_path: Path = output_root / "positive_counts.safetensors"
    publish_create_only_bytes(
        counts_path,
        save(
            {
                "logits": torch.tensor(ordered, dtype=torch.float32),  # (U,)
                "counts": torch.tensor(
                    [positive_counts[value] for value in ordered], dtype=torch.int64
                ),  # (U,)
            },
            metadata={
                "schema_version": (
                    TEMPORAL_THRESHOLD_SCHEMA if temporal_only else THRESHOLD_SCHEMA
                ),
                "calibration_plan_sha256": plan_sha256,
                "targets_sha256": file_sha256(targets_path),
            },
        ),
        label="M6.13 exact positive-logit counts",
    )
    document: dict[str, object] = {
        "schema_version": (
            TEMPORAL_THRESHOLD_SCHEMA if temporal_only else THRESHOLD_SCHEMA
        ),
        "calibration_plan_sha256": plan_sha256,
        "score_manifest_sha256": score_manifest_sha256,
        "targets": {"path": str(targets_path), "sha256": file_sha256(targets_path)},
        "positive_counts": {
            "path": str(counts_path),
            "sha256": file_sha256(counts_path),
        },
        "points": [
            select_recall(positive_counts, recall, temporal_pairs=temporal_only)
            for recall in ((0.99,) if temporal_only else TARGET_RECALLS)
        ],
        "method": (
            "highest inclusive exact FP32 pair-max bin meeting verified positive-pair recall; per-frame >= then original-pair OR; ties remain together"
            if temporal_only
            else "highest inclusive exact FP32 positive-score bin meeting recall; strict raw gate uses its FP32 predecessor; ties remain together"
        ),
    }
    if temporal_only:
        document["readout"] = TEMPORAL_READOUT
        document["reference_unit"] = "original_two_frame_pair"
    publish_create_only_json(
        output_root / "thresholds.json", document, label="M6.13 recall calibration"
    )
    return document


def parser() -> argparse.ArgumentParser:
    """Build the four-command restart-safe calibration CLI.

    Returns:
        argparse.ArgumentParser: Prepare, score, sweep, and calibrate parser.
    """
    result: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    commands: Any = result.add_subparsers(dest="command", required=True)
    prepare_parser: argparse.ArgumentParser = commands.add_parser("prepare")
    for name in (
        "training-plan",
        "validation-result",
        "output",
        "score-root",
        "sweep-root",
    ):
        prepare_parser.add_argument(f"--{name}", type=Path, required=True)
    for name in (
        "training-plan-sha256",
        "validation-result-sha256",
        "source-manifest-sha256",
    ):
        prepare_parser.add_argument(f"--{name}", required=True)
    prepare_parser.add_argument("--workers", type=int, required=True)
    prepare_parser.add_argument("--temporal-only", action="store_true")
    for command in ("score", "finalize-scores", "sweep", "calibrate"):
        sub: argparse.ArgumentParser = commands.add_parser(command)
        sub.add_argument("--plan", type=Path, required=True)
        sub.add_argument("--plan-sha256", required=True)
        if command in {"score", "sweep"}:
            sub.add_argument("--part-id", type=int, required=True)
        if command in {"sweep", "calibrate"}:
            sub.add_argument("--score-manifest-sha256", required=True)
        if command == "finalize-scores":
            sub.add_argument("--output", type=Path, required=True)
        if command == "calibrate":
            sub.add_argument("--output-root", type=Path, required=True)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Execute one calibration stage without submitting or modifying jobs.

    Args:
        argv (Sequence[str] | None): Explicit CLI arguments or process argv.
    Returns:
        int: Zero after successful create-only publication.
    """
    args: argparse.Namespace = parser().parse_args(argv)
    if args.command == "prepare":
        verify_source_snapshot(
            ROOT, expected_manifest_sha256=args.source_manifest_sha256
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        setup_logger("m613.calibrate.prepare", args.output.with_suffix(".log"))
        prepare(
            args.training_plan,
            args.training_plan_sha256,
            args.validation_result,
            args.validation_result_sha256,
            args.output,
            args.score_root,
            args.sweep_root,
            args.source_manifest_sha256,
            args.workers,
            temporal_only=args.temporal_only,
        )
        return 0
    plan: dict[str, object] = _read_plan(args.plan, args.plan_sha256)
    if args.command == "score":
        root: Path = Path(cast(str, plan["score_root"]))
        root.mkdir(parents=True, exist_ok=True)
        setup_logger(
            "m613.calibrate.score", root / "logs" / f"part_{args.part_id:04d}.log"
        )
        score(plan, args.plan_sha256, args.part_id)
    elif args.command == "finalize-scores":
        finalize_scores(plan, args.plan_sha256, args.output)
    elif args.command == "sweep":
        root = Path(cast(str, plan["sweep_root"]))
        root.mkdir(parents=True, exist_ok=True)
        setup_logger(
            "m613.calibrate.sweep", root / "logs" / f"part_{args.part_id:04d}.log"
        )
        sweep(plan, args.plan_sha256, args.score_manifest_sha256, args.part_id)
    else:
        args.output_root.mkdir(parents=True, exist_ok=True)
        calibrate(plan, args.plan_sha256, args.score_manifest_sha256, args.output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
