#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Name an existing new-label recipe M6.6 and pin its cube/per-frame model source.

This is metadata preparation only. Masks, caches, losses, model code and the
SLURM launcher are reused from M6.5; no allocation or training process changes.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import cast, NamedTuple

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "exprs/M6.5"))
import _bootstrap  # noqa: E402,F401 -- reuse the existing experiment packages.
from m634.publication import publish_create_only_json  # noqa: E402
from m65.artifact import binding, read_bound_json  # noqa: E402
from stove.slurm import SourceSnapshot, verify_source_snapshot  # noqa: E402


class ModelSource(NamedTuple):
    """Identify one already-tested immutable temporal model implementation.

    Attributes:
        snapshot_name (str): Directory beneath STOVE_SOURCE_SNAPSHOTS.
        manifest_sha256 (str): Exact source-manifest digest.
        summary_axis (str): Cube or frame temporal-summary axis.
        cube_reduction (str): Conversion of temporal logits to cube targets.
    """

    snapshot_name: str
    manifest_sha256: str
    summary_axis: str
    cube_reduction: str


# V1/V2 select models, independently of the Muse V1/V2 label dataset.
MODEL_SOURCES: dict[str, ModelSource] = {
    "V1": ModelSource(
        "a6f92aa8c9d4-cd50245cb9991e018c24",
        "b485d41fcd352ae65162bcd90e421b36be3e154f721fd874e6b1eef91ee3637c",
        "cube",
        "identity",
    ),
    "V2": ModelSource(
        "34365776b410-f201080b40798cde6f1e",
        "1a25f39101a0ff1d36e233f2c5200adc142f59f7d1ecb458b9fa8200566177a5",
        "frame",
        "mean_frame_logits",
    ),
}


def relabel_plan(
    recipe: dict[str, object],
    *,
    recipe_path: Path,
    recipe_sha256: str,
    output_dir: Path,
    model_version: str,
    model_source: SourceSnapshot,
    preparation_source_sha256: str,
) -> dict[str, object]:
    """Preserve the new-data recipe and give its selected model a separate run.

    Args:
        recipe (dict[str, object]): Authenticated Muse-V2 M6.5 wire-format plan.
        recipe_path (Path): Original recipe file, retained unchanged.
        recipe_sha256 (str): Exact original recipe digest.
        output_dir (Path): Absolute independent training output directory.
        model_version (str): V1 for cubes or V2 for per-frame summaries.
        model_source (SourceSnapshot): Verified source selected for that model.
        preparation_source_sha256 (str): Source executing this metadata preparer.

    Returns:
        dict[str, object]: Same recipe with explicit M6.6/model/data identities.

    Raises:
        RuntimeError: Recipe, source selection or independent output differs.
    """
    variant: ModelSource = MODEL_SOURCES[model_version]
    if (
        recipe.get("schema_version") != "m65-training-plan-v1"
        or recipe.get("version") != "V2"
        or "data" not in recipe
        or "validation_data" not in recipe
        or model_source.manifest_sha256 != variant.manifest_sha256
    ):
        raise RuntimeError(
            "M6.6 requires a new-label recipe and the selected model source"
        )
    old_output: Path = Path(cast(str, recipe["output_dir"])).resolve()
    parent_output: Path = Path(
        cast(str, binding(recipe, "checkpoint")["path"])
    ).parent.resolve()
    if (
        not output_dir.is_absolute()
        or output_dir.is_symlink()
        or any(
            output_dir.resolve().is_relative_to(root)
            or root.is_relative_to(output_dir.resolve())
            for root in (old_output, parent_output)
        )
    ):
        raise RuntimeError(
            "M6.6 output must be independent of the recipe and parent runs"
        )
    return {
        **recipe,
        # The legacy `version: V2` wire field denotes Muse data, not the model.
        "experiment": "M6.6",
        "data_version": "MuseV2",
        "model_version": model_version,
        "model": {
            "temporal_summary_axis": variant.summary_axis,
            "temporal_cube_reduction": variant.cube_reduction,
        },
        "recipe_training_plan": {"path": str(recipe_path), "sha256": recipe_sha256},
        "preparation_source_manifest_sha256": preparation_source_sha256,
        "source_manifest_sha256": model_source.manifest_sha256,
        "execution_source": {
            "path": str(model_source.path),
            "sha256": model_source.manifest_sha256,
        },
        "output_dir": str(output_dir),
    }


def load_recipe(path: Path, digest: str) -> dict[str, object]:
    """Authenticate the common recipe, both split inventories and Muse-V2 inputs.

    Args:
        path (Path): Original immutable recipe metadata.
        digest (str): Externally pinned recipe-file SHA-256.

    Returns:
        dict[str, object]: Recipe retaining genuine train/validation input bindings.

    Raises:
        RuntimeError: Recipe, inventory split or Muse dataset identity differs.
    """
    recipe: dict[str, object] = read_bound_json(path, digest)
    for role, split in (("data", "train"), ("validation_data", "validation")):
        item: dict[str, object] = binding(recipe, role)
        inventory: dict[str, object] = read_bound_json(
            Path(cast(str, item["path"])), cast(str, item["sha256"])
        )
        if (
            inventory.get("schema_version") != "m65-unified-data-v1"
            or inventory.get("split") != split
        ):
            raise RuntimeError("M6.6 requires the genuine new-label split inventories")
        for wave in cast(list[dict[str, object]], inventory["waves"]):
            # The recipe builder already verifies replay categories/all-cube
            # targets. Spatial-only replay has no Muse temporal snapshot.
            if wave.get("role") == "nonlocalized_replay":
                continue
            temporal: dict[str, object] = binding(wave, "temporal_snapshot")
            if not Path(cast(str, temporal["path"])).name.startswith("export_v2_"):
                raise RuntimeError(
                    "M6.6 cannot mix original Muse labels into the new data"
                )
            read_bound_json(
                Path(cast(str, temporal["path"])) / "manifest.json",
                cast(str, temporal["sha256"]),
            )
    return recipe


def main() -> int:
    """Publish one named plan without submitting jobs or overwriting old artifacts.

    Returns:
        int: Zero after create-only publication.

    Raises:
        RuntimeError: Recipe, label dataset or model source fails authentication.
        SourceSnapshotError: A declared immutable source does not authenticate.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe-plan", type=Path, required=True)
    parser.add_argument("--recipe-plan-sha256", required=True)
    parser.add_argument("--model-version", choices=tuple(MODEL_SOURCES), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    args: argparse.Namespace = parser.parse_args()
    verify_source_snapshot(
        REPO_ROOT, expected_manifest_sha256=args.source_manifest_sha256
    )
    recipe: dict[str, object] = load_recipe(args.recipe_plan, args.recipe_plan_sha256)
    variant: ModelSource = MODEL_SOURCES[args.model_version]
    model_source: SourceSnapshot = verify_source_snapshot(
        Path(os.environ["STOVE_SOURCE_SNAPSHOTS"]) / variant.snapshot_name,
        expected_manifest_sha256=variant.manifest_sha256,
    )
    plan: dict[str, object] = relabel_plan(
        recipe,
        recipe_path=args.recipe_plan,
        recipe_sha256=args.recipe_plan_sha256,
        output_dir=args.output_dir,
        model_version=args.model_version,
        model_source=model_source,
        preparation_source_sha256=args.source_manifest_sha256,
    )
    publish_create_only_json(
        args.output, plan, label=f"M6.6 {args.model_version} training plan"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
