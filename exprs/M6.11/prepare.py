# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Prepare original-Muse M6.11 V1 plans without launching or swapping any work."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import cast, Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from data import TemporalDataset
    from m633.clock import TemporalRange
    from m65.data import UnifiedDataset
    from v2_data import SummaryDataset

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exprs/M6.5"))
import m65  # noqa: E402,F401 -- reuse the existing experiment dependencies.
from m634.hash_utils import file_sha256  # noqa: E402
from m634.loss import ClassMass  # noqa: E402
from m634.publication import publish_create_only_json  # noqa: E402
from m65.artifact import binding, read_bound_json  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.paths import artifacts_root, results_dir  # noqa: E402
from stove.slurm import SourceSnapshot, verify_source_snapshot  # noqa: E402


def _sibling(name: str) -> ModuleType:
    """Load an experiment sibling without colliding with other standalone modules.

    Args:
        name (str): M6.11 module filename without its suffix.
    Returns:
        ModuleType: Registered experiment-local module.
    """
    spec: ModuleSpec | None = importlib.util.spec_from_file_location(
        f"m611_{name}", Path(__file__).with_name(f"{name}.py")
    )
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


data: ModuleType = _sibling("data")
training: ModuleType = _sibling("train")

# This inherited roster is fixed; neither selected Qwen masks nor V6 weights transfer.
PARENT_PLAN_SHA256: str = (
    "7e3be15da4c73d14cad972c8fa5ad5f490a06cc06320bcda09595d5840ccf4aa"
)
# Keep the previous effective batch while using all three eight-GPU nodes.
GEOMETRY: dict[str, int] = {
    "nodes": 3,
    "gpus_per_node": 8,
    "world_size": 24,
    "microbatch_per_rank": 1,
    "gradient_accumulation": 2,
    "effective_batch": 48,
}
# Reuse the already-tested temporal Trainer defaults rather than a second recipe.
RECIPE: dict[str, float | int] = {
    "learning_rate": training.LEARNING_RATE,
    "epochs": training.EPOCHS,
    "warmup_ratio": training.WARMUP_RATIO,
    "effective_batch": 48,
}
# Independent immutable exports: the LLaVA snapshot is not combined cumulatively.
MUSE_EXPORTS: tuple[str, ...] = (
    "export_v2_20261024_final",
    "export_videomarathon_v2_20261029",
    "export_videomarathon_hpc_v2_20261031",
    "export_videomarathon_hpc2_v2_20261101",
    "export_videomarathon_panda_v2_20261101",
)


def verify_training_plan(plan: Mapping[str, object]) -> None:
    """Validate explicit recipes and bound inputs before GPU execution or resume.

    Args:
        plan (Mapping[str, object]): Digest-authenticated M6.11 run plan.
    Returns:
        None.
    Raises:
        RuntimeError: Model, objective, geometry, weights or source is unbound.
    """
    source: dict[str, object] = binding(plan, "execution_source")
    digest: object = source.get("sha256")
    masses: dict[str, dict[str, float]] = cast(
        dict[str, dict[str, float]], plan["class_masses"]
    )
    mass: dict[str, float] = masses["temporal"]
    v2: bool = plan.get("model_version") == "V2"
    cached: bool = "summary_cache" in plan
    recipe: object = plan.get("training")
    geometry: object = plan.get("geometry")
    if (
        not isinstance(recipe, dict)
        or set(recipe) != set(RECIPE)
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in recipe.values()
        )
        or recipe["learning_rate"] <= 0
        or recipe["epochs"] <= 0
        or not 0 <= recipe["warmup_ratio"] < 1
        or recipe["effective_batch"] != 48
        or not isinstance(geometry, dict)
        or set(geometry) != set(GEOMETRY)
        or any(type(value) is not int for value in geometry.values())
        or geometry["nodes"] not in (2, 3)
        or geometry["gpus_per_node"] != 8
        or geometry["world_size"] != geometry["nodes"] * 8
        or geometry["microbatch_per_rank"] != 1
        or geometry["gradient_accumulation"] * geometry["world_size"] != 48
        or geometry["effective_batch"] != 48
    ):
        raise RuntimeError(
            "M6.11 plan recipe/geometry differs from a valid batch48 run"
        )
    original_muse: bool = not cached or (
        not v2 and plan.get("data_variant") == "original_muse"
    )
    if (
        plan.get("schema_version")
        != ("m611-training-plan-v2" if cached else "m611-training-plan-v1")
        or plan.get("model_version") not in ("V1", "V2")
        or plan.get("pooling") not in ("mean", "attention")
        or (cached and plan.get("pooling") != "mean")
        or (v2 and not cached)
        or (
            cached
            and not v2
            and plan.get("data_variant") not in ("qwen_correct", "original_muse")
        )
        or (v2 and plan.get("data_variant") not in (None, "qwen_correct"))
        or plan.get("objective")
        != ("original_muse_frame_bce" if original_muse else "verified_padded_frame_bce")
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        or not math.isclose(
            ClassMass(mass["positive"], mass["negative"]).pos_weight,
            mass["pos_weight"],
            rel_tol=1e-12,
        )
    ):
        raise RuntimeError(
            "M6.11 plan model/recipe/class mass/source differs or is UNBOUND"
        )
    if v2 and binding(plan, "checkpoint").get("epoch") != 10:
        raise RuntimeError("M6.11 V2 requires the selected V3s no-temp E10 checkpoint")
    if not v2 and "checkpoint" in plan:
        raise RuntimeError("M6.11 V1 must keep original S1 spatial/tower weights")


def load_temporal_dataset(
    plan: Mapping[str, object], split: Literal["train", "validation"]
) -> TemporalDataset | SummaryDataset:
    """Reuse authenticated cache routes and original Muse frame targets.

    Args:
        plan (Mapping[str, object]): Pinned inventory, cache-source and Muse exports.
        split (Literal["train", "validation"]): Population to load without resampling.
    Returns:
        TemporalDataset: Prefix features and exact-frame labels, no patch masks read.
    Raises:
        RuntimeError: Inventory/cache/export bytes differ.
        ValueError: A localized sample lacks accepted original ranges.
    """
    inventory: dict[str, object] = binding(
        plan, "data" if split == "train" else "validation_data"
    )
    if "summary_cache" in plan:
        cache: dict[str, object] = binding(
            plan, "summary_cache" if split == "train" else "validation_summary_cache"
        )
        cached_data: ModuleType = _sibling("v2_data")
        return cached_data.SummaryDataset(
            Path(cast(str, inventory["path"])),
            cast(str, inventory["sha256"]),
            Path(cast(str, cache["path"])),
            cast(str, cache["sha256"]),
            expected_checkpoint=_sibling("prepare_v2").frozen_cache_binding(plan),
        )
    original: dict[str, object] = binding(plan, "source_export")
    exports: dict[str, object] = cast(dict[str, object], plan["muse_exports"])
    llava: dict[str, str] = cast(dict[str, str], exports["llava"])
    video: list[dict[str, str]] = cast(list[dict[str, str]], exports["videomarathon"])
    ranges: dict[str, tuple[TemporalRange, ...]] = data.load_muse_ranges(
        (Path(llava["path"]), llava["sha256"]),
        tuple((Path(export["path"]), export["sha256"]) for export in video),
    )
    source: UnifiedDataset = data.load_cached_inputs(
        Path(cast(str, inventory["path"])),
        expected_sha256=cast(str, inventory["sha256"]),
        expected_source_contract_sha256=cast(str, original["contract_sha256"]),
        split=split,
    )
    return data.TemporalDataset(source, ranges)


def build_training_plan(
    parent_path: Path,
    parent_sha256: str,
    muse_root: Path,
    output_dir: Path,
    *,
    pooling: Literal["mean", "attention"],
    source: SourceSnapshot | None = None,
) -> dict[str, object]:
    """Pin existing inputs and class mass; a preview can never be run on GPUs.

    Args:
        parent_path (Path): Existing M6.6 V6 plan providing roster/cache bindings only.
        parent_sha256 (str): Previously recorded parent plan digest.
        muse_root (Path): Read-only folder containing the five original exports.
        output_dir (Path): Independent new mean/attention Trainer output.
        pooling (Literal["mean", "attention"]): Explicit V1 summary ablation.
        source (SourceSnapshot | None): Authenticated code, or None for prepare-only.
    Returns:
        dict[str, object]: Small pinned plan with raw training-frame class mass.
    Raises:
        RuntimeError: Parent roster, cache source or original export differs.
        ValueError: Output or pooling is unsupported.
    """
    if (
        pooling not in ("mean", "attention")
        or not output_dir.is_absolute()
        or output_dir.is_symlink()
    ):
        raise ValueError(
            "M6.11 requires mean/attention and an independent absolute output"
        )
    parent: dict[str, object] = read_bound_json(parent_path, parent_sha256)
    if (
        parent.get("experiment") != "M6.6"
        or parent.get("model_version") != "V6"
        or parent.get("output_dir") == str(output_dir)
    ):
        raise RuntimeError("M6.11 V1 requires unchanged V6 roster and separate output")
    source_export: dict[str, object] = binding(parent, "source_export")
    contract: dict[str, object] = read_bound_json(
        Path(cast(str, source_export["path"])) / "contract.json",
        cast(str, source_export["contract_sha256"]),
    )
    # The export contract is the trained original S1 adapter and tower suffixes,
    # not the M6.3 E10 checkpoint carried by the parent roster's training plan.
    provenance: object = contract.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("stage") != 1:
        raise RuntimeError("V1 must initialize from original M4.9 Text Stage-1")
    exports: list[dict[str, str]] = [
        {
            "path": str(muse_root / name),
            "sha256": file_sha256(muse_root / name / "manifest.json"),
        }
        for name in MUSE_EXPORTS
    ]
    plan: dict[str, object] = {
        "schema_version": "m611-training-plan-v1",
        "experiment": "M6.11",
        "model_version": "V1",
        "pooling": pooling,
        "objective": "original_muse_frame_bce",
        "seed": 0,
        "training": dict(RECIPE),
        "geometry": dict(GEOMETRY),
        "source_export": source_export,
        "parent_roster_plan": {"path": str(parent_path), "sha256": parent_sha256},
        "data": binding(parent, "data"),
        "validation_data": binding(parent, "validation_data"),
        "muse_exports": {"llava": exports[0], "videomarathon": exports[1:]},
        "output_dir": str(output_dir),
        "execution_source": {
            "path": str(source.path if source else ROOT),
            "sha256": source.manifest_sha256 if source else "UNBOUND",
        },
    }
    train: TemporalDataset | SummaryDataset = load_temporal_dataset(plan, "train")
    mass: ClassMass = train.class_mass()
    plan["class_masses"] = {
        "temporal": {
            "positive": mass.positive,
            "negative": mass.negative,
            "pos_weight": mass.pos_weight,
        }
    }
    plan["sample_count"] = len(train)
    # Authenticate validation inventory and its raw ranges now, not selected
    # three-head masks. Do not derive a second class weight from held-out frames.
    validation: TemporalDataset | SummaryDataset = load_temporal_dataset(
        plan, "validation"
    )
    plan["validation_sample_count"] = len(validation)
    if source is not None:
        verify_training_plan(plan)
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    """Write a create-only plan on login; never submit or publish a GPU request.

    Args:
        argv (Sequence[str] | None): Explicit options, otherwise CLI arguments.
    Returns:
        int: Zero after pinned preview/plan publication.
    Raises:
        RuntimeError: An existing plan conflicts or input/source authentication fails.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parent-plan",
        type=Path,
        default=results_dir("M6.6.4_relevance_training")
        / "v6_videomarathon_temporal_first_20261104/control/training.plan.json",
    )
    parser.add_argument("--parent-plan-sha256", default=PARENT_PLAN_SHA256)
    parser.add_argument(
        "--muse-root",
        type=Path,
        default=artifacts_root() / "M6.2_temporal_relevance_data",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pooling", choices=("mean", "attention"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-snapshot", type=Path)
    parser.add_argument("--source-manifest-sha256")
    args: argparse.Namespace = parser.parse_args(argv)
    source: SourceSnapshot | None = None
    if args.source_snapshot is not None:
        source = verify_source_snapshot(
            args.source_snapshot, expected_manifest_sha256=args.source_manifest_sha256
        )
    plan: dict[str, object] = build_training_plan(
        args.parent_plan,
        args.parent_plan_sha256,
        args.muse_root,
        args.output_dir,
        pooling=args.pooling,
        source=source,
    )
    publish_create_only_json(args.out, plan, label="M6.11 V1 prepared plan")
    log: logging.Logger = setup_logger("m611.prepare", args.out.with_suffix(".log"))
    log.info(
        "prepared %s: train=%d validation=%d pos_weight=%.12f source=%s; no jobs submitted",
        args.pooling,
        plan["sample_count"],
        plan["validation_sample_count"],
        cast(dict[str, dict[str, float]], plan["class_masses"])["temporal"][
            "pos_weight"
        ],
        cast(dict[str, str], plan["execution_source"])["sha256"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
