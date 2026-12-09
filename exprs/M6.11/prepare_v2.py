# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Prepare V2 padding, summary-cache and training controls without submitting jobs.

Reuse the V6 roster and the authenticated V3s no-temp E10 teacher binding.
Only finalized Qwen labels and mean caches can produce a runnable Trainer plan.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Mapping, Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import cast, Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from v2_data import SummaryDataset

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exprs/M6.5"))
import m65  # noqa: E402,F401 -- shared experiment packages.
from m634.hash_utils import file_sha256  # noqa: E402
from m634.loss import ClassMass  # noqa: E402
from m634.publication import publish_create_only_json  # noqa: E402
from m65.artifact import binding, read_bound_json  # noqa: E402
from stove.paths import artifacts_root  # noqa: E402
from stove.slurm import SourceSnapshot, verify_source_snapshot  # noqa: E402


def sibling(name: str) -> ModuleType:
    """Import an exact sibling without poisoning generic experiment module names.

    Args:
        name (str): Filename stem of the local module.
    Returns:
        ModuleType: Registered local module.
    """
    spec: ModuleSpec | None = importlib.util.spec_from_file_location(
        f"m611_v2_{name}", Path(__file__).with_name(f"{name}.py")
    )
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def source_binding(source: SourceSnapshot | None) -> dict[str, str]:
    """Keep previews explicitly unbound and GPU controls tied to immutable source.

    Args:
        source (SourceSnapshot | None): Verified snapshot, or prepare-only preview.
    Returns:
        dict[str, str]: Source path and manifest digest.
    """
    return {
        "path": str(source.path if source else ROOT),
        "sha256": source.manifest_sha256 if source else "UNBOUND",
    }


def padding_plan(
    parent_path: Path,
    parent_sha256: str,
    muse_root: Path,
    *,
    split: Literal["train", "validation"],
    output_dir: Path,
    parts: int,
    source: SourceSnapshot | None = None,
) -> dict[str, object]:
    """Pin the inherited roster and original Muse ranges without loading features.

    Args:
        parent_path (Path): Existing M6.6 V6 roster-provider training plan.
        parent_sha256 (str): Pinned parent bytes.
        muse_root (Path): Add-only original Muse export directories.
        split (Literal["train", "validation"]): Unchanged held-out membership.
        output_dir (Path): Independent padding-result root.
        parts (int): Independent video-grouped GPU workers.
        source (SourceSnapshot | None): Verified source, or unbound CPU preview.
    Returns:
        dict[str, object]: Padding worker control; no teacher inference is required.
    Raises:
        RuntimeError: Parent version or inventory split differs.
        ValueError: Output or independent worker count is invalid.
    """
    if parts < 1 or not output_dir.is_absolute():
        raise ValueError(
            "padding preparation requires positive parts and absolute output"
        )
    parent: dict[str, object] = read_bound_json(parent_path, parent_sha256)
    if parent.get("experiment") != "M6.6" or parent.get("model_version") != "V6":
        raise RuntimeError("V2 inherits the M6.6 V6 roster without resampling")
    original: dict[str, object] = binding(
        parent, "data" if split == "train" else "validation_data"
    )
    inventory: dict[str, object] = read_bound_json(
        Path(cast(str, original["path"])), cast(str, original["sha256"])
    )
    if inventory.get("split") != split:
        raise RuntimeError("padding inventory is from another split")
    preparation: ModuleType = sibling("prepare")
    exports: list[dict[str, str]] = [
        {
            "path": str(muse_root / name),
            "sha256": file_sha256(muse_root / name / "manifest.json"),
        }
        for name in preparation.MUSE_EXPORTS
    ]
    result: dict[str, object] = {
        "schema_version": "m611-padding-plan-v1",
        "experiment": "M6.11",
        "model_version": "V2",
        "split": split,
        "inventory": original,
        "parent_roster_plan": {"path": str(parent_path), "sha256": parent_sha256},
        "muse_exports": {"llava": exports[0], "videomarathon": exports[1:]},
        "output_dir": str(output_dir),
        "parts": parts,
        "execution_source": source_binding(source),
    }
    # Authenticate/project original ranges now; no prefix tensors or old masks.
    sibling("padding_labels").load_inputs(result)
    return result


def cache_plan(
    labels_path: Path,
    labels_sha256: str,
    *,
    output_dir: Path,
    parts: int,
    source: SourceSnapshot | None = None,
    model_version: Literal["V1", "V2"] = "V2",
) -> dict[str, object]:
    """Bind frozen S1/E10 means to the same Qwen-verified frame-label population.

    Args:
        labels_path (Path): Completed labels or an authenticated padding control.
        labels_sha256 (str): Exact input digest.
        output_dir (Path): Independent mean-summary cache root.
        parts (int): Number of independent cache producers.
        source (SourceSnapshot | None): Verified implementation, or CPU preview.
        model_version (Literal["V1", "V2"]): S1 or E10 frozen spatial weights.
    Returns:
        dict[str, object]: Cache-generation control; does not execute any model.
    Raises:
        RuntimeError: Input roster or E10 provenance differs.
        ValueError: Output or worker count is invalid.
    """
    if parts < 1 or not output_dir.is_absolute() or model_version not in ("V1", "V2"):
        raise ValueError(
            "cache preparation requires positive parts and absolute output"
        )
    labels: dict[str, object] = read_bound_json(labels_path, labels_sha256)
    schema: object = labels.get("schema_version")
    if schema not in ("m611-selected-frame-labels-v2", "m611-padding-plan-v1"):
        raise RuntimeError("cache requires V2 labels or its authenticated padding plan")
    inventory: dict[str, object] = binding(labels, "inventory")
    original: dict[str, object] = read_bound_json(
        Path(cast(str, inventory["path"])), cast(str, inventory["sha256"])
    )
    teacher: dict[str, object]
    if model_version == "V2":
        spec: ModuleSpec | None = importlib.util.spec_from_file_location(
            "m611_e10_provenance", ROOT / "exprs/M6.6/prepare_v3s_masks.py"
        )
        assert spec is not None and spec.loader is not None
        provenance: ModuleType = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(provenance)
        teacher = provenance.teacher_binding(artifacts_root())
        if binding(original, "source_export") != binding(teacher, "source_export"):
            raise RuntimeError(
                "E10 and existing prefix caches have different spatial sources"
            )
    else:
        export: dict[str, object] = binding(original, "source_export")
        contract: dict[str, object] = read_bound_json(
            Path(cast(str, export["path"])) / "contract.json",
            cast(str, export["contract_sha256"]),
        )
        source_provenance: dict[str, object] = cast(
            dict[str, object], contract["provenance"]
        )
        if source_provenance.get("stage") != 1:
            raise RuntimeError("V1 summary cache requires original M4.9 Text S1")
        teacher = {
            "source_export": export,
            # The shared manifest calls this identity checkpoint. It is not a
            # resumable HF checkpoint and is never passed to build_model().
            "frozen_weights": {
                "path": export["path"],
                "source_export": export,
                "model_sha256": source_provenance["policy_sha256"],
            },
        }
    return {
        "schema_version": "m611-summary-plan-v2",
        "experiment": "M6.11",
        "model_version": model_version,
        **({"data_variant": "qwen_correct"} if model_version == "V1" else {}),
        "split": labels["split"],
        "parts": parts,
        # Features do not depend on the eventual chosen targets. Parallel mode
        # caches the inherited roster now; finalization retains selected rows.
        "labels" if schema == "m611-selected-frame-labels-v2" else "padding_plan": {
            "path": str(labels_path),
            "sha256": labels_sha256,
        },
        "inventory": inventory,
        "output_dir": str(output_dir),
        "execution_source": source_binding(source),
        **teacher,
    }


def frozen_cache_binding(plan: Mapping[str, object]) -> dict[str, object]:
    """Return immutable S1/E10 weights identity, not a training resume instruction.

    Args:
        plan (Mapping[str, object]): Summary generation or training control.
    Returns:
        dict[str, object]: E10 checkpoint or S1 policy/source-export binding.
    """
    return binding(plan, "checkpoint" if "checkpoint" in plan else "frozen_weights")


def training_plan(
    train_cache: Mapping[str, object],
    validation_cache: Mapping[str, object],
    *,
    output_dir: Path,
    source: SourceSnapshot | None = None,
    verify_cache_records: bool = True,
) -> dict[str, object]:
    """Publish verified-label S1/E10 training after both cache populations finish.

    Args:
        train_cache (Mapping[str, object]): Completed training cache control.
        validation_cache (Mapping[str, object]): Completed validation cache control.
        output_dir (Path): Independent Trainer checkpoint root.
        source (SourceSnapshot | None): Authenticated source, or unbound preview.
        verify_cache_records (bool): Check individual receipts now. False checks
            finalized manifests; the training dataset still authenticates receipts.
    Returns:
        dict[str, object]: HF Trainer and independent validation input bindings.
    Raises:
        RuntimeError: Checkpoint, split, coverage or cached data differs.
        ValueError: Output is not an independent absolute directory.
    """
    if not output_dir.is_absolute() or str(output_dir) in (
        train_cache["output_dir"],
        validation_cache["output_dir"],
    ):
        raise ValueError("training requires an independent absolute output")
    if (
        train_cache.get("split") != "train"
        or validation_cache.get("split") != "validation"
    ):
        raise RuntimeError("training and validation cache splits differ")
    # Parallel producers precede Qwen selection. Their thin cache manifest pins
    # the finalized labels, while cache_generation retains original provenance.
    controls: list[dict[str, object]] = []
    for control in (train_cache, validation_cache):
        complete: dict[str, object] = dict(control)
        if "labels" not in complete:
            manifest: dict[str, object] = read_bound_json(
                Path(cast(str, control["output_dir"])) / "manifest.json",
                file_sha256(Path(cast(str, control["output_dir"])) / "manifest.json"),
            )
            complete["labels"] = binding(manifest, "inventory")
        controls.append(complete)
    train_complete, validation_complete = controls
    version: object = train_cache.get("model_version", "V2")
    if (
        version not in ("V1", "V2")
        or validation_cache.get("model_version", "V2") != version
    ):
        raise RuntimeError("cache populations must share the same model version")
    names: tuple[str, ...] = (
        ("checkpoint", "source_export", "parent_run_plan")
        if version == "V2"
        else ("source_export", "frozen_weights")
    )
    for name in names:
        if binding(train_cache, name) != binding(validation_cache, name):
            raise RuntimeError("cache populations must share frozen spatial weights")
    preparation: ModuleType = sibling("prepare")
    result: dict[str, object] = {
        "schema_version": "m611-training-plan-v2",
        "experiment": "M6.11",
        "model_version": version,
        **({"data_variant": "qwen_correct"} if version == "V1" else {}),
        "pooling": "mean",
        "objective": "verified_padded_frame_bce",
        "seed": 0,
        "training": dict(preparation.RECIPE),
        "geometry": dict(preparation.GEOMETRY),
        **{name: binding(train_cache, name) for name in names},
        "data": binding(train_complete, "labels"),
        "validation_data": binding(validation_complete, "labels"),
        "output_dir": str(output_dir),
        "execution_source": source_binding(source),
        # Preserve the cache producer's source and full frozen-input provenance,
        # even when the later Trainer executes from a different source snapshot.
        "cache_generation": {
            "train": dict(train_cache),
            "validation": dict(validation_cache),
        },
    }
    for control, name in (
        (train_cache, "summary_cache"),
        (validation_cache, "validation_summary_cache"),
    ):
        path: Path = Path(cast(str, control["output_dir"])) / "manifest.json"
        result[name] = {"path": str(path), "sha256": file_sha256(path)}
    if verify_cache_records:
        train: SummaryDataset = preparation.load_temporal_dataset(result, "train")
        mass: ClassMass = train.class_mass()
        result["class_masses"] = {
            "temporal": {
                "positive": mass.positive,
                "negative": mass.negative,
                "pos_weight": mass.pos_weight,
            }
        }
        result["sample_count"] = len(train)
        result["validation_sample_count"] = len(
            preparation.load_temporal_dataset(result, "validation")
        )
    else:
        # Finalizers already authenticate every selected receipt. Re-read only
        # their bound manifests here; HF's dataset checks each receipt once more.
        for complete, cache_name, count_name in (
            (train_complete, "summary_cache", "sample_count"),
            (
                validation_complete,
                "validation_summary_cache",
                "validation_sample_count",
            ),
        ):
            label_binding: dict[str, object] = binding(complete, "labels")
            selected: dict[str, object] = read_bound_json(
                Path(cast(str, label_binding["path"])),
                cast(str, label_binding["sha256"]),
            )
            summary_binding: dict[str, object] = binding(result, cache_name)
            summary: dict[str, object] = read_bound_json(
                Path(cast(str, summary_binding["path"])),
                cast(str, summary_binding["sha256"]),
            )
            selected_ids: list[str] = [
                cast(str, row["example_id"])
                for row in cast(list[dict[str, object]], selected["records"])
            ]
            cached_ids: list[str] = [
                cast(str, row["example_id"])
                for row in cast(list[dict[str, object]], summary["records"])
            ]
            if (
                selected.get("schema_version") != "m611-selected-frame-labels-v2"
                or selected.get("split") != complete["split"]
                or summary.get("schema_version") != "m611-summary-cache-v1"
                or binding(summary, "inventory") != label_binding
                or summary.get("checkpoint") != frozen_cache_binding(complete)
                or len(set(selected_ids)) != len(selected_ids)
                or cached_ids != selected_ids
                or selected.get("sample_count") != len(selected_ids)
            ):
                raise RuntimeError(
                    "finalized cache labels/coverage/frozen weights differ"
                )
            result[count_name] = len(selected_ids)
            if count_name == "sample_count":
                result["class_masses"] = selected["class_masses"]
    if source is not None:
        preparation.verify_training_plan(result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Write create-only controls; GPU work and job submission remain separate.

    Args:
        argv (Sequence[str] | None): Explicit arguments, otherwise process argv.
    Returns:
        int: Zero after preparation/finalization.
    Raises:
        RuntimeError: Input, source, coverage or existing output identity differs.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("padding", "finalize-labels", "cache", "training")
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--muse-root", type=Path)
    parser.add_argument("--split", choices=("train", "validation"))
    parser.add_argument("--parts", type=int, default=32)
    parser.add_argument("--model-version", choices=("V1", "V2"), default="V2")
    parser.add_argument("--validation-input", type=Path)
    parser.add_argument("--validation-input-sha256")
    parser.add_argument("--source-manifest-sha256")
    args: argparse.Namespace = parser.parse_args(argv)
    source: SourceSnapshot | None = None
    if args.source_manifest_sha256:
        source = verify_source_snapshot(
            ROOT, expected_manifest_sha256=args.source_manifest_sha256
        )
    result: dict[str, object]
    if args.action == "finalize-labels":
        sibling("v2_data").finalize_labels(args.input, args.input_sha256, args.out)
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required for plan preparation")
    if args.action == "padding":
        if args.muse_root is None or args.split is None:
            parser.error("padding requires --muse-root and --split")
        result = padding_plan(
            args.input,
            args.input_sha256,
            args.muse_root,
            split=args.split,
            output_dir=args.output_dir,
            parts=args.parts,
            source=source,
        )
    elif args.action == "cache":
        result = cache_plan(
            args.input,
            args.input_sha256,
            output_dir=args.output_dir,
            parts=args.parts,
            source=source,
            model_version=args.model_version,
        )
    else:
        if args.validation_input is None or args.validation_input_sha256 is None:
            parser.error("training requires the matching validation cache control")
        result = training_plan(
            read_bound_json(args.input, args.input_sha256),
            read_bound_json(args.validation_input, args.validation_input_sha256),
            output_dir=args.output_dir,
            source=source,
        )
    publish_create_only_json(args.out, result, label="M6.11 V2 control")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
