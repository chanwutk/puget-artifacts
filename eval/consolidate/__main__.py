# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Consolidate sliced evaluation results.

Merges per-slice JSON files produced by `python -m eval` and re-runs
each task's aggregation function to produce a single results.json
in the standard lmms_eval format.

Usage:
    python -m eval.consolidate \
        --results_dir eval/results/videomme/pretrained_llava-hf_llava-onevision-qwen2-7b-ov-hf,dtype_bfloat16/

NOTE: lmms_eval imports are deferred to the consolidate() function.
See eval/__main__.py for explanation.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

# Inject third_party/dycoke so lmms_eval is importable.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DYCOKE_ROOT = _PROJECT_ROOT / "third_party" / "dycoke"
if str(_DYCOKE_ROOT) not in sys.path:
    sys.path.insert(0, str(_DYCOKE_ROOT))

# Pattern: {task_name}_slice_{id}_of_{N}.json
_SLICE_PATTERN = re.compile(r"^(.+)_slice_(\d+)_of_(\d+)\.json$")


def _handle_non_serializable(o: Any) -> Any:
    import numpy as np

    if isinstance(o, (np.int64, np.int32)):
        return int(o)
    if isinstance(o, set):
        return list(o)
    return str(o)


def discover_slices(results_dir: Path) -> dict[str, dict[int, Path]]:
    """
    Scan results_dir for slice files.

    Returns:
        {task_name: {slice_id: path, ...}, ...}
    """
    tasks: dict[str, dict[int, Path]] = {}
    totals: set[int] = set()
    for f in sorted(results_dir.iterdir()):
        m = _SLICE_PATTERN.match(f.name)
        if m:
            task_name = m.group(1)
            slice_id = int(m.group(2))
            num_slices = int(m.group(3))
            if slice_id >= num_slices:
                raise ValueError(f"invalid slice filename: {f.name}")
            totals.add(num_slices)
            if len(totals) != 1:
                raise ValueError("slice files mix different _of_N values")
            if slice_id in tasks.setdefault(task_name, {}):
                raise ValueError(f"duplicate slice {slice_id} for task {task_name}")
            metadata = json.loads(f.read_text(encoding="utf-8"))
            if (
                not isinstance(metadata, dict)
                or metadata.get("task") != task_name
                or metadata.get("slice_id") != slice_id
                or metadata.get("num_slices") != num_slices
            ):
                raise ValueError(f"slice filename does not match metadata: {f.name}")
            tasks.setdefault(task_name, {})[slice_id] = f
    return tasks


def load_and_merge_slices(
    slice_files: dict[int, Path],
    slice_metadata: dict[int, dict[str, Any]] | None = None,
) -> tuple[list[dict], dict, int]:
    """
    Load all slice files for a task and merge their sample logs.

    Returns:
        (merged_logs, metadata_from_first_slice, num_slices)
    """
    all_logs = []
    metadata = None
    num_slices = None

    for slice_id in sorted(slice_files.keys()):
        data = (
            slice_metadata[slice_id]
            if slice_metadata is not None
            else json.loads(slice_files[slice_id].read_text(encoding="utf-8"))
        )
        all_logs.extend(data["logs"])
        if metadata is None:
            metadata = data
        if num_slices is None:
            num_slices = data["num_slices"]

    all_logs.sort(key=lambda x: x["doc_id"])
    return all_logs, metadata, num_slices


def _validate_hard_dev_run(
    task_slices: dict[str, dict[int, Path]],
    slice_metadata: dict[str, dict[int, dict[str, Any]]],
) -> tuple[str, dict[str, set[int]], dict[str, Any]] | None:
    """Validate a hard-dev result directory against its local split artifact."""
    from eval.hard_dev import load_hard_dev_plan, TASK_DATASETS

    flat_metadata = [
        metadata
        for task_metadata in slice_metadata.values()
        for metadata in task_metadata.values()
    ]
    if all(metadata.get("hard_dev") is None for metadata in flat_metadata):
        return None
    if any(metadata.get("hard_dev") is None for metadata in flat_metadata):
        raise ValueError("hard-dev slice files have inconsistent mode metadata")
    if any(metadata.get("development_only") is not True for metadata in flat_metadata):
        raise ValueError("hard-dev slice files must be labeled development-only")

    keys = (
        "hard_dev",
        "hard_dev_dataset",
        "num_slices",
        "hard_dev_plan_sha256",
    )
    signature = tuple(flat_metadata[0].get(key) for key in keys)
    if any(
        tuple(metadata.get(key) for key in keys) != signature
        for metadata in flat_metadata
    ):
        raise ValueError("hard-dev slice files disagree on plan metadata")
    mode, dataset, num_slices, plan_sha256 = signature
    if (
        not isinstance(mode, str)
        or not isinstance(dataset, str)
        or type(num_slices) is not int
        or not isinstance(plan_sha256, str)
    ):
        raise ValueError("hard-dev slice files have invalid plan metadata")
    root_task = {value: key for key, value in TASK_DATASETS.items()}.get(dataset)
    if root_task is None:
        raise ValueError(f"unsupported hard-dev dataset: {dataset!r}")
    plan = load_hard_dev_plan(mode, root_task, num_slices)
    if plan.artifact_sha256 != plan_sha256:
        raise ValueError("hard-dev plan artifact SHA does not match local plan")

    expected = {task: set(ids) for task, ids in plan.task_slice_ids.items()}
    if set(task_slices) != set(expected):
        missing = sorted(set(expected) - set(task_slices))
        extra = sorted(set(task_slices) - set(expected))
        raise ValueError(
            f"hard-dev task coverage does not match local plan; "
            f"missing={missing}, extra={extra}"
        )

    slice_plans = {
        slice_id: load_hard_dev_plan(mode, root_task, num_slices, slice_id)
        for slice_id in range(num_slices)
    }
    for task_name, expected_slices in expected.items():
        present = set(task_slices[task_name])
        if present != expected_slices:
            missing = sorted(expected_slices - present)
            extra = sorted(present - expected_slices)
            raise ValueError(
                f"{task_name}: incomplete hard-dev coverage; "
                f"missing={missing}, extra={extra}"
            )
        for slice_id, metadata in slice_metadata[task_name].items():
            if metadata.get("hard_dev_expected_slice_ids") != sorted(expected_slices):
                raise ValueError(
                    f"{task_name}: expected slice list does not match local plan"
                )
            logs = metadata.get("logs")
            if not isinstance(logs, list) or any(
                not isinstance(log, dict) or type(log.get("doc_id")) is not int
                for log in logs
            ):
                raise ValueError(f"{task_name}: invalid hard-dev sample logs")
            observed_ids = [log["doc_id"] for log in logs]
            if len(observed_ids) != len(set(observed_ids)):
                raise ValueError(f"{task_name}: duplicate hard-dev document IDs")
            expected_ids = set(slice_plans[slice_id].doc_ids_by_task.get(task_name, ()))
            if set(observed_ids) != expected_ids:
                raise ValueError(
                    f"{task_name}: slice {slice_id} document IDs do not match local plan"
                )
    return (
        dataset,
        expected,
        {
            "mode": plan.mode,
            "dataset": plan.dataset,
            "num_slices": plan.num_slices,
            "slice_id": None,
            "rows": plan.row_count,
            "visual_tokens": plan.visual_tokens,
            "plan_sha256": plan.artifact_sha256,
            "development_only": True,
        },
    )


def _group_subtasks(
    task_names: set[str], hard_dev_dataset: str | None
) -> dict[str, list[str]]:
    """Restore the native group shape omitted from per-leaf slice files."""
    leaves = {task: [] for task in sorted(task_names)}
    if hard_dev_dataset == "mvbench":
        return {"mvbench": sorted(task_names), **leaves}
    return leaves


def _load_aggregation_fns_from_metadata(
    agg_meta: dict,
    task_name: str,
) -> dict[str, callable]:
    """Import aggregation functions from saved module/qualname references.

    Slice files produced by `python -m eval` save each aggregation function's
    module and qualname so consolidation can import them directly without
    going through get_task_dict() (which triggers HF dataset downloads).
    """
    import importlib

    fns = {}
    for metric, ref in agg_meta.items():
        module_name = ref["module"]
        try:
            mod = importlib.import_module(module_name)
        except ModuleNotFoundError:
            # Older slices may have relative module names like "utils".
            # Try progressively shorter task name prefixes to find the
            # matching lmms_eval.tasks.{dir}.{module} path.
            # e.g. longvideobench_val_v → longvideobench_val → longvideobench
            mod = None
            parts = task_name.split("_")
            for i in range(len(parts), 0, -1):
                candidate = f"lmms_eval.tasks.{'_'.join(parts[:i])}.{module_name}"
                try:
                    mod = importlib.import_module(candidate)
                    break
                except ModuleNotFoundError:
                    continue
            if mod is None:
                raise ModuleNotFoundError(
                    f"Could not resolve module '{module_name}' for task '{task_name}'"
                )
        fns[metric] = getattr(mod, ref["qualname"])
    return fns


def aggregate_from_logs(
    task_name: str,
    logs: list[dict],
    metadata: dict,
    include_path: str | None = None,
) -> tuple[dict, dict]:
    """
    Re-run lmms_eval's aggregation functions on merged sample logs.

    If the slice metadata contains aggregation_fns (module/qualname
    references), imports them directly — no network access needed.
    Falls back to get_task_dict() for old slices without this metadata.
    """
    agg_meta = metadata.get("aggregation_fns")
    higher_is_better = metadata.get("higher_is_better", {}).get(task_name, {})

    if agg_meta:
        aggregation_fns = _load_aggregation_fns_from_metadata(agg_meta, task_name)
    else:
        # Backward compat: old slices without aggregation_fns metadata.
        # Requires network access to download dataset metadata.
        from lmms_eval.evaluator_utils import get_task_list
        from lmms_eval.tasks import get_task_dict, TaskManager

        task_manager = TaskManager("WARNING", include_path=include_path)
        task_dict = get_task_dict([task_name], task_manager)
        eval_tasks = get_task_list(task_dict)

        if not eval_tasks:
            raise ValueError(f"Could not load task '{task_name}'")

        task = eval_tasks[0].task
        aggregation_fns = task.aggregation()
        higher_is_better = task.higher_is_better()

    agg_results = {}
    filter_key = "none"

    for metric_name, agg_fn in aggregation_fns.items():
        values = []
        for log in logs:
            if metric_name in log:
                values.append(log[metric_name])

        if not values:
            continue

        metric_key = f"{metric_name},{filter_key}"
        agg_results[metric_key] = agg_fn(values)
        agg_results[f"{metric_name}_stderr,{filter_key}"] = "N/A"
        # All metrics currently share the same sample set, so this
        # overwrite is harmless.  If future tasks have per-metric coverage,
        # this should become a per-metric count.
        agg_results["samples"] = len(values)

    return agg_results, higher_is_better


def consolidate(args: argparse.Namespace) -> None:
    results_dir = Path(args.results_dir).expanduser().resolve()
    if not results_dir.is_dir():
        print(f"Error: {results_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    # Auto-detect standalone benchmark slices (slice_N_of_M.json with "predictions" key).
    standalone_slices = sorted(results_dir.glob("slice_*_of_*.json"))
    if standalone_slices:
        first = json.loads(standalone_slices[0].read_text(encoding="utf-8"))
        if "predictions" in first:
            if first.get("benchmark") == "pope":
                from eval.pope import consolidate as pope_consolidate

                pope_consolidate(results_dir)
            else:
                from eval.mvbench import consolidate as mvbench_consolidate

                mvbench_consolidate(results_dir)
            return

    # Discover slice files.
    task_slices = discover_slices(results_dir)
    if not task_slices:
        print(f"No slice files found in {results_dir}", file=sys.stderr)
        sys.exit(1)
    slice_metadata = {
        task_name: {
            slice_id: json.loads(path.read_text(encoding="utf-8"))
            for slice_id, path in slice_files.items()
        }
        for task_name, slice_files in task_slices.items()
    }
    hard_dev = _validate_hard_dev_run(task_slices, slice_metadata)

    all_results = {}
    all_configs = {}
    all_versions = {}
    all_n_shot = {}
    all_higher_is_better = {}
    all_samples = {}
    global_config = None

    for task_name, slice_files in task_slices.items():
        # Check coverage.
        task_metadata = slice_metadata[task_name]
        first_data = next(iter(task_metadata.values()))
        num_slices = first_data["num_slices"]
        present = set(slice_files.keys())
        expected = hard_dev[1][task_name] if hard_dev else set(range(num_slices))
        missing = expected - present

        if missing:
            print(
                f"WARNING: {task_name}: missing slices {sorted(missing)} "
                f"({len(present)}/{len(expected)} expected present, "
                f"{100 * len(present) / len(expected):.0f}% coverage)"
            )
        elif hard_dev:
            print(f"{task_name}: all {len(expected)} expected hard-dev slices present")
        else:
            print(f"{task_name}: all {num_slices} slices present")

        # Merge logs.
        logs, metadata, num_slices = load_and_merge_slices(slice_files, task_metadata)
        print(f"  {len(logs)} total samples")

        # Run aggregation.
        agg_results, higher_is_better = aggregate_from_logs(
            task_name,
            logs,
            metadata,
            include_path=args.include_path,
        )

        agg_results["alias"] = task_name
        all_results[task_name] = agg_results
        all_higher_is_better[task_name] = higher_is_better

        # Carry forward metadata from slices.
        if "configs" in metadata and task_name in metadata["configs"]:
            all_configs[task_name] = metadata["configs"][task_name]
        if "versions" in metadata and task_name in metadata["versions"]:
            all_versions[task_name] = metadata["versions"][task_name]
        if "n-shot" in metadata and task_name in metadata["n-shot"]:
            all_n_shot[task_name] = metadata["n-shot"][task_name]
        if global_config is None and "config" in metadata:
            global_config = metadata["config"]

        all_samples[task_name] = logs

    # Build final output matching lmms_eval format.
    results_dict = {
        "results": all_results,
        "group_subtasks": _group_subtasks(
            set(all_results), hard_dev[0] if hard_dev else None
        ),
        "configs": all_configs,
        "versions": all_versions,
        "n-shot": all_n_shot,
        "higher_is_better": all_higher_is_better,
        "n-samples": {
            t: {
                "original": next(iter(slice_metadata[t].values()))
                .get("n-samples", {})
                .get(t, {})
                .get("original", len(all_samples.get(t, []))),
                "effective": len(all_samples.get(t, [])),
            }
            for t in all_results
        },
    }
    if hard_dev:
        global_config = dict(global_config or {})
        global_config["hard_dev"] = hard_dev[2]
    if global_config:
        results_dict["config"] = global_config

    # Write consolidated results.
    out_file = results_dir / "results.json"
    out_file.write_text(
        json.dumps(results_dict, indent=4, default=_handle_non_serializable),
        encoding="utf-8",
    )
    print(f"\nConsolidated results saved to {out_file}")

    # Write per-task sample logs.
    for task_name, logs in all_samples.items():
        sample_file = results_dir / f"{task_name}.json"
        data = {
            "model_configs": all_configs.get(task_name, {}),
            "logs": logs,
        }
        if hard_dev:
            data["hard_dev"] = hard_dev[2]
        sample_file.write_text(
            json.dumps(
                data, indent=4, default=_handle_non_serializable, ensure_ascii=False
            ),
            encoding="utf-8",
        )

    # Print summary.
    print()
    try:
        from lmms_eval.utils import make_table

        print(make_table(results_dict))
    except Exception:
        for task_name, task_results in results_dict["results"].items():
            print(f"{task_name}: {task_results}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Consolidate sliced eval results",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help="Directory containing slice_*_of_*.json files",
    )
    parser.add_argument(
        "--include_path",
        type=str,
        default=None,
        help="Additional path for custom task definitions",
    )
    return parser.parse_args()


if __name__ == "__main__":
    consolidate(parse_args())
