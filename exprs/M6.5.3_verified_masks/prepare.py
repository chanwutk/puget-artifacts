#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pin a V2s-no-temp teacher and publish separate M6.5 mask/training plans."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "M6.5"))
import _bootstrap  # noqa: E402,F401 -- shared experiment bootstrap.
from m634.hash_utils import file_sha256
from m634.labels import LabelView, load_label_view
from m634.plan import load_run_plan_payload
from m634.publication import publish_create_only_json
from m65.artifact import binding, load_plan, PLAN_SCHEMA, read_bound_json, SweepPlan
from m65.labels import load_verified_label_view, VerifiedLabelView
from stove.progress import report
from stove.slurm import verify_source_snapshot


def select_best_checkpoint(
    validation_root: Path, parent_sha256: str
) -> dict[str, object]:
    """Select the lowest completed all-view spatial validation loss, not training loss.

    Args:
        validation_root (Path): Parent's completed validation-result directory.
        parent_sha256 (str): Pinned V2s-no-temp training identity.

    Returns:
        dict[str, object]: Parent checkpoint path, run identity and model digest.

    Raises:
        RuntimeError: Results are absent or belong to another objective/run.
    """
    results: list[dict[str, object]] = []
    for path in sorted(validation_root.glob("epoch_*.json")):
        result: dict[str, object] = read_bound_json(path, file_sha256(path))
        if (
            result.get("schema_version") != "m635-spatial-validation-result-v1"
            or result.get("run_plan_sha256") != parent_sha256
        ):
            raise RuntimeError("parent validation objective or run identity differs")
        views: dict[str, object] = cast(dict[str, object], result["views"])
        loss: float = cast(dict[str, float], views["all"])["spatial_loss"]
        if not math.isfinite(loss):
            raise RuntimeError("parent validation loss is non-finite")
        results.append(result)
    if not results:
        raise RuntimeError("no completed parent validation results")
    best: dict[str, object] = min(
        results,
        key=lambda r: (
            cast(dict[str, dict[str, float]], r["views"])["all"]["spatial_loss"],
            cast(int, r["epoch"]),
        ),
    )
    return {
        "path": best["checkpoint"],
        "run_plan_sha256": parent_sha256,
        "model_sha256": best["checkpoint_model_sha256"],
        "epoch": best["epoch"],
        "validation_result": str(
            validation_root / f"epoch_{cast(int, best['epoch']):03d}.json"
        ),
        "validation_result_sha256": file_sha256(
            validation_root / f"epoch_{cast(int, best['epoch']):03d}.json"
        ),
    }


def build_mask_plan(
    prepared: dict[str, object],
    *,
    selection_root: Path,
    selection_sha256: str,
    source_manifest_sha256: str,
    split: str,
    workers: int,
    max_samples: int | None = None,
) -> dict[str, object]:
    """Reuse the exact parent population/caches and pin its best validated teacher.

    Args:
        prepared (dict[str, object]): Authenticated parent preparation receipt.
        selection_root (Path): Original M6.3 geometry/clock/question selection plan.
        selection_sha256 (str): Pinned original selection-plan digest.
        source_manifest_sha256 (str): Fresh implementation snapshot identity.
        split (str): Train or validation half-only population.
        workers (int): Positive independent one-GPU worker count.
        max_samples (int | None): Optional deterministic smoke subset.

    Returns:
        dict[str, object]: Separate immutable M6.5 mask-plan payload.

    Raises:
        ValueError: Split or work scope is invalid.
        RuntimeError: Parent recipe, cached identities, or source metadata differs.
    """
    if (
        split not in ("train", "validation")
        or workers < 1
        or (max_samples is not None and max_samples < 1)
    ):
        raise ValueError("invalid mask split or worker/subset count")
    parent_path: Path = Path(cast(str, prepared["run_plan"]))
    parent_sha256: str = cast(str, prepared["run_plan_sha256"])
    parent: dict[str, object] = load_run_plan_payload(
        parent_path, expected_sha256=parent_sha256
    )
    if (
        cast(dict[str, object], parent.get("ablation", {})).get("version")
        != "V2s_no_temp"
    ):
        raise RuntimeError("M6.5 preparation requires the V2s-no-temp parent")
    validation_path: Path = Path(cast(str, prepared["validation_plan"]))
    validation: dict[str, object] = read_bound_json(
        validation_path, cast(str, prepared["validation_plan_sha256"])
    )
    if validation["run_plan_sha256"] != parent_sha256:
        raise RuntimeError("parent validation is bound to another training run")
    argv: list[str] = cast(list[str], prepared["training_argv"])

    def argument(flag: str) -> str:
        """Read an unchanged source/cache path from the authenticated parent argv.

        Args:
            flag (str): Required parent training flag.

        Returns:
            str: Following argument value.
        """
        return argv[argv.index(flag) + 1]

    labels_path: str = (
        argument("--labels-dir")
        if split == "train"
        else cast(str, validation["labels_dir"])
    )
    labels_sha256: str = (
        cast(str, cast(dict[str, object], parent["inputs"])["labels_manifest_sha256"])
        if split == "train"
        else cast(str, validation["labels_sha256"])
    )
    # The frozen validation bundle names its full population all_s, whereas
    # training uses all_as_is. Preserve those names and the original caches.
    label_view: str = "all_as_is" if split == "train" else "all_s"
    labels: LabelView = load_label_view(
        Path(labels_path), expected_manifest_sha256=labels_sha256, view=label_view
    )
    if any(
        labels.bundle.rows.spatial_views[index] != "qwen_nearest32_half"
        for index in labels.source_indices
    ):
        raise RuntimeError("M6.5 only accepts original half-resolution rows")
    ids: tuple[str, ...] = labels.example_ids[:max_samples]
    return {
        "schema_version": PLAN_SCHEMA,
        "split": split,
        "parent_run_plan": {"path": str(parent_path), "sha256": parent_sha256},
        "checkpoint": select_best_checkpoint(
            Path(cast(str, validation["result_root"])), parent_sha256
        ),
        "source_export": {
            "path": argument("--m41-export-dir"),
            "contract_sha256": argument("--m41-contract-sha256"),
        },
        "parent_labels": {
            "path": labels_path,
            "sha256": labels_sha256,
            "view": label_view,
        },
        "selection_plan": {"path": str(selection_root), "sha256": selection_sha256},
        "vision_cache": {
            "path": (
                argument("--vision-cache")
                if split == "train"
                else validation["vision_cache"]
            ),
            "sha256": (
                cast(dict[str, object], parent["caches"])["vision_manifest_sha256"]
                if split == "train"
                else validation["vision_cache_sha256"]
            ),
        },
        "text_cache": {
            "path": (
                argument("--text-cache")
                if split == "train"
                else validation["text_cache"]
            ),
            "sha256": (
                cast(dict[str, object], parent["caches"])["text_manifest_sha256"]
                if split == "train"
                else validation["text_cache_sha256"]
            ),
        },
        "source_manifest_sha256": source_manifest_sha256,
        "workers": workers,
        "example_ids": list(ids),
    }


def build_training_plan(
    plan: SweepPlan,
    output_dir: Path,
    source_sha256: str,
    *,
    nodes: int | None = None,
    gpus_per_node: int | None = None,
) -> dict[str, object]:
    """Bind successful masks and a new output to the unchanged parent recipe.

    Args:
        plan (SweepPlan): Completed training mask plan.
        output_dir (Path): New M6.5 training directory, separate from M6.3.
        source_sha256 (str): Training implementation snapshot digest.
        nodes (int | None): Optional allocated node count; paired with GPUs.
        gpus_per_node (int | None): Optional GPUs per node, at most eight.

    Returns:
        dict[str, object]: Minimal training payload with independent resume identity.

    Raises:
        RuntimeError: Selection is incomplete or the output overlaps parent inputs.
        ValueError: An explicit training topology is incomplete or invalid.
    """
    completion_sha256: str = file_sha256(plan.root / "completion.json")
    labels: VerifiedLabelView = load_verified_label_view(plan.root, completion_sha256)
    checkpoint_root: Path = Path(
        cast(str, binding(plan.payload, "checkpoint")["path"])
    ).parent.resolve()
    if (
        not output_dir.is_absolute()
        or output_dir.is_symlink()
        or output_dir.resolve().is_relative_to(checkpoint_root)
        or checkpoint_root.is_relative_to(output_dir.resolve())
    ):
        raise RuntimeError("training output must be separate from the parent run")
    if plan.payload.get("split") != "train":
        raise RuntimeError("training cannot use the held-out validation population")
    parent_binding: dict[str, object] = binding(plan.payload, "parent_run_plan")
    parent: dict[str, object] = load_run_plan_payload(
        Path(cast(str, parent_binding["path"])),
        expected_sha256=cast(str, parent_binding["sha256"]),
    )
    parent_geometry: dict[str, int] = cast(dict[str, int], parent["geometry"])
    geometry: dict[str, int] = dict(parent_geometry)
    if nodes is not None or gpus_per_node is not None:
        if (
            nodes is None
            or nodes < 1
            or gpus_per_node is None
            or not 1 <= gpus_per_node <= 8
        ):
            raise ValueError("training topology requires positive nodes and 1–8 GPUs")
        # Same 24-GPU adaptation as M6.3 prepare_no_temp: retain microbatch,
        # accumulation and learning rates rather than invent fractional steps.
        geometry.update(
            nodes=nodes, gpus_per_node=gpus_per_node, world_size=nodes * gpus_per_node
        )
        geometry["effective_batch"] = (
            geometry["world_size"]
            * geometry["microbatch_per_rank"]
            * geometry["gradient_accumulation"]
        )
    payload: dict[str, object] = {
        key: plan.payload[key]
        for key in (
            "parent_run_plan",
            "checkpoint",
            "source_export",
            "parent_labels",
            "vision_cache",
            "text_cache",
        )
    }
    payload.update(
        schema_version="m65-training-plan-v1",
        output_dir=str(output_dir),
        masks={"path": str(plan.root), "sha256": completion_sha256},
        source_manifest_sha256=source_sha256,
        geometry=geometry,
        review={
            "parent_effective_batch": parent_geometry["effective_batch"],
            "effective_batch": geometry["effective_batch"],
            "learning_rates_unchanged": True,
            "reason": "Retain parent accumulation; resource-adapted M6.3 convention.",
        },
        sample_count=len(labels),
        class_masses={
            head: {
                "positive": mass.positive,
                "negative": mass.negative,
                "pos_weight": mass.pos_weight,
            }
            for head, mass in labels.masses.items()
        },
    )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Publish source-bound plans on a compute node; never submit or alter jobs.

    Args:
        argv (Sequence[str] | None): Explicit command arguments.

    Returns:
        int: Zero after create-only publication.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    commands: argparse._SubParsersAction[argparse.ArgumentParser] = (
        parser.add_subparsers(dest="command", required=True)
    )
    masks: argparse.ArgumentParser = commands.add_parser("masks")
    masks.add_argument("--parent-prepared", type=Path, required=True)
    masks.add_argument("--parent-prepared-sha256", required=True)
    masks.add_argument("--selection-root", type=Path, required=True)
    masks.add_argument("--selection-plan-sha256", required=True)
    masks.add_argument("--split", choices=("train", "validation"), required=True)
    masks.add_argument("--workers", type=int, required=True)
    masks.add_argument("--max-samples", type=int)
    masks.add_argument("--output-root", type=Path, required=True)
    training: argparse.ArgumentParser = commands.add_parser("training")
    training.add_argument("--mask-root", type=Path, required=True)
    training.add_argument("--mask-plan-sha256", required=True)
    training.add_argument("--output-dir", type=Path, required=True)
    training.add_argument("--output-plan", type=Path, required=True)
    training.add_argument("--nodes", type=int)
    training.add_argument("--gpus-per-node", type=int)
    for child in (masks, training):
        child.add_argument("--source-manifest", type=Path, required=True)
    args: argparse.Namespace = parser.parse_args(argv)
    report(0.0)
    source_sha256: str = file_sha256(args.source_manifest)
    verify_source_snapshot(
        args.source_manifest.parent,
        expected_manifest_sha256=source_sha256,
        verify_contents=False,
    )
    if args.command == "masks":
        payload: dict[str, object] = build_mask_plan(
            read_bound_json(args.parent_prepared, args.parent_prepared_sha256),
            selection_root=args.selection_root,
            selection_sha256=args.selection_plan_sha256,
            source_manifest_sha256=source_sha256,
            split=args.split,
            workers=args.workers,
            max_samples=args.max_samples,
        )
        for name in ("parent_labels", "vision_cache", "text_cache", "selection_plan"):
            original: Path = Path(cast(str, binding(payload, name)["path"])).resolve()
            if (
                not args.output_root.is_absolute()
                or args.output_root.resolve().is_relative_to(original)
                or original.is_relative_to(args.output_root.resolve())
            ):
                raise RuntimeError("mask outputs must not overlap original inputs")
        publish_create_only_json(
            args.output_root / "plan.json", payload, label="M6.5 masks"
        )
        load_plan(args.output_root, file_sha256(args.output_root / "plan.json"))
    else:
        plan: SweepPlan = load_plan(args.mask_root, args.mask_plan_sha256)
        payload = build_training_plan(
            plan,
            args.output_dir,
            source_sha256,
            nodes=args.nodes,
            gpus_per_node=args.gpus_per_node,
        )
        publish_create_only_json(args.output_plan, payload, label="M6.5 training")
    report(100.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
