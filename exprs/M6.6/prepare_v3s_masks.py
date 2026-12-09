# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Regenerate the existing M6.6 roster with the V3s no-temp E10 teacher.

Preparation writes only compact metadata. ``--launch`` publishes the same
plans on the compute node and runs the existing resumable mask worker; neither
old labels nor frozen-prefix caches are overwritten.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "exprs/M6.5.3_verified_masks"))
sys.path.insert(0, str(ROOT / "exprs/M6.5"))
import _bootstrap  # noqa: E402,F401
from m6331.artifact import PlanRow  # noqa: E402
from m6332.artifact import _assign  # noqa: E402
from m634.hash_utils import file_sha256  # noqa: E402
from m634.publication import publish_create_only_json  # noqa: E402
from m65.artifact import read_bound_json  # noqa: E402
from m65.selection import SCORE_WEIGHTED_POLICY  # noqa: E402
from stove.paths import artifacts_root  # noqa: E402
from stove.slurm import verify_source_snapshot  # noqa: E402

# Pin this campaign's unchanged inventories and completed spatial teacher.
INVENTORY_SHAS: dict[str, str] = {
    "train": "442c2809ff3bbd01260ede1067939ee384dc5f22f7b50cccb17534063b9a9b74",
    "validation": "2a5c5e120524056e0bcc673195fc8ec4a092aaaecfabdf2b1f5de45cbf6b6a35",
}
RUN_NAME: str = "v3s_no_temp_m66_roster_ws24_lr1e7_tail1e8_20261026"
TRAINING_SHA: str = "e9c88af5791233c493681463f5538bb5b5354b489c061035de2b1f8099b5971d"
READY_SHA: str = "4a638f2e51d9e6bb2f386619643a8dd8af1d8e15b5a655c03fd88c7a97cf6714"
VALIDATION_SHA: str = "2b2881fcc71a2db0ed0513d89ca70b81b6f127b71f0d66fca87905c767200ad6"
MODEL_SHA: str = "2b30bbd4d9643183fbb02f3ec8fc371a47a6648c89591637d1da3382545041a7"
TEMPORAL_SHA: str = "73480cff2ff56125b86ab6d4499c165a542e8414c4797cdb34a21cadc43f5001"


def build_plan(
    inventory: Mapping[str, object],
    samples: Mapping[str, dict[str, object]],
    *,
    bindings: Mapping[str, object],
    source_sha256: str,
    split: str,
    temporal: bool,
    workers: int = 16,
    mask_policy: str | None = None,
) -> dict[str, object]:
    """Retain original geometry and cache identity, replacing the mask teacher.

    Args:
        inventory (Mapping[str, object]): Authenticated existing M6.6 examples.
        samples (Mapping[str, dict[str, object]]): Accepted video-dependent Muse rows.
        bindings (Mapping[str, object]): New teacher, source and inventory receipts.
        source_sha256 (str): Executing source snapshot digest, or preview UNBOUND.
        split (str): Existing train or validation membership.
        temporal (bool): Localized range sweep rather than spatial-only replay.
        workers (int): Independent GPU assignments; defaults to 16.
        mask_policy (str | None): Opt-in V3 weighted-score sweep; absent keeps V4.
    Returns:
        dict[str, object]: Compact FreshPlan payload without old teacher targets.
    Raises:
        RuntimeError: Joined identity, category, source or temporal ranges differ.
        KeyError: A weighted-policy example lacks its original frame clock.
    """
    if (
        inventory["schema_version"] != "m65-unified-data-v1"
        or inventory["split"] != split
        or inventory["source_export"] != bindings["source_export"]
        or workers < 1
        or mask_policy not in (None, SCORE_WEIGHTED_POLICY)
    ):
        raise RuntimeError("existing M6.6 inventory or source export differs")
    rows: list[PlanRow] = []
    roster: dict[str, dict[str, object]] = {}
    overrides: dict[str, object] = {}
    clocks: dict[str, object] = {}
    for example in cast(list[dict[str, object]], inventory["examples"]):
        if example.get("is_temporal", True) != temporal:
            continue
        # The serialized dataclass has heterogeneous field types.
        record: dict[str, Any] = cast(dict[str, Any], example["row"])
        row: PlanRow = PlanRow(
            **{**record, "frame_indices": tuple(record["frame_indices"])}
        )
        metadata: dict[str, object] = dict(
            cast(dict[str, object], example["roster_row"])
        )
        if (
            example["example_id"] != row.example_id
            or metadata["context_id"] != row.context_id
            or metadata["question"] != row.question
        ):
            raise RuntimeError(f"existing question identity differs: {row.context_id}")
        if temporal:
            sample: dict[str, object] | None = samples.get(row.context_id)
            if sample is None:
                raise RuntimeError(f"accepted Muse ranges missing: {row.context_id}")
            choices: dict[str, str | None] = cast(
                dict[str, str | None], sample["choices"]
            )
            if (
                sample["source_sha256"] != row.media_sha256
                or sample["question"] != row.question
                or sample["answer"] != metadata["gold_label"]
                or {key: value for key, value in choices.items() if value is not None}
                != dict(
                    zip(
                        cast(list[str], metadata["choice_labels"]),
                        cast(list[str], metadata["choice_texts"]),
                        strict=True,
                    )
                )
            ):
                raise RuntimeError(f"Muse question identity differs: {row.context_id}")
            intervals: list[dict[str, float]] = cast(
                list[dict[str, float]], sample["training_ranges"]
            )
            if not intervals:
                raise RuntimeError(f"accepted Muse ranges empty: {row.context_id}")
            for interval in intervals:
                if not (
                    0
                    <= interval["start_seconds"]
                    < interval["end_seconds"]
                    <= cast(float, sample["duration_seconds"])
                ):
                    raise RuntimeError(f"Muse range exceeds video: {row.context_id}")
            overrides[row.example_id] = [
                [interval["start_seconds"], interval["end_seconds"]]
                for interval in intervals
            ]
            metadata["canonical_ranges"] = intervals
            metadata["temporal_duration_seconds"] = sample["duration_seconds"]
            metadata["temporal_target_policy"] = "range_projected"
        elif (
            metadata["muse_category"] not in {"no_temporal", "other_temporal"}
            or metadata["temporal_target_policy"] != "all_cubes"
        ):
            raise RuntimeError(
                f"replay is not genuinely nonlocalized: {row.context_id}"
            )
        rows.append(row)
        roster[row.context_id] = metadata
        if mask_policy == SCORE_WEIGHTED_POLICY:
            # Reuse the cache/training clock instead of re-decoding average FPS.
            clocks[row.example_id] = example["clock_provenance"]
    assigned: tuple[PlanRow, ...] = _assign(tuple(rows), workers)
    if not assigned or len({row.example_id for row in assigned}) != len(assigned):
        raise RuntimeError("M6.6 mask phase is empty or repeats an example")
    return {
        "schema_version": "m65-fresh-mask-plan-v1",
        "experiment": "M6.6",
        "data_version": "MuseV2",
        "mask_teacher": "M6.3 V3s no-temp E10",
        **(
            {"mask_policy": mask_policy, "clock_provenance": clocks}
            if mask_policy is not None
            else {}
        ),
        "split": split,
        "workers": workers,
        "source_manifest_sha256": source_sha256,
        **bindings,
        # Native completion retains this field; it is historical inventory only.
        "parent_labels": bindings["feature_inventory"],
        "historical_parent_labels_only": True,
        "rows": [asdict(row) for row in assigned],
        "example_ids": [row.example_id for row in assigned],
        "roster_rows": roster,
        **(
            {"temporal_override": overrides}
            if temporal
            else {"nonlocalized_replay": True}
        ),
        "clock_policy": "runtime_exact_pts_else_source_index_over_decoder_fps",
    }


def teacher_binding(root: Path) -> dict[str, object]:
    """Bind E10 to the authenticated completed training and validation receipts.

    Args:
        root (Path): Configured artifact root.
    Returns:
        dict[str, object]: Complete teacher and source-export provenance.
    Raises:
        RuntimeError: Ready or validation identity does not describe this E10.
    """
    run: Path = root / "M6.3.4_relevance_training/results" / RUN_NAME
    training_path: Path = run / "control/training.plan.json"
    ready_path: Path = run / "runs/m49_spatial/ready/epoch_010.json"
    validation_path: Path = (
        root / "M6.5.5_validation/results" / RUN_NAME / "epoch_010.json"
    )
    training: dict[str, object] = read_bound_json(training_path, TRAINING_SHA)
    ready: dict[str, object] = read_bound_json(ready_path, READY_SHA)
    validation: dict[str, object] = read_bound_json(validation_path, VALIDATION_SHA)
    metadata: dict[str, object] = cast(dict[str, object], validation["metadata"])
    checkpoint: str = cast(str, ready["checkpoint"])
    if (
        ready["epoch"] != 10
        or ready["run_plan_sha256"] != TRAINING_SHA
        or metadata["checkpoint"] != checkpoint
        or metadata["checkpoint_model_sha256"] != MODEL_SHA
        or metadata["run_plan_sha256"] != TRAINING_SHA
        or training["model_version"] != "V3s_no_temp"
    ):
        raise RuntimeError("V3s teacher checkpoint receipts differ")
    return {
        "checkpoint": {
            "path": checkpoint,
            "epoch": 10,
            "run_plan_sha256": TRAINING_SHA,
            "model_sha256": MODEL_SHA,
            "validation_result": str(validation_path),
            "validation_result_sha256": VALIDATION_SHA,
        },
        "source_export": training["source_export"],
        "parent_run_plan": {"path": str(training_path), "sha256": TRAINING_SHA},
        "epoch_ready": {"path": str(ready_path), "sha256": READY_SHA},
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Prepare home control files, optionally publish and run them on compute.

    Args:
        argv (Sequence[str] | None): Explicit CLI arguments, otherwise process argv.
    Returns:
        int: Zero after metadata preparation or completed native mask generation.
    Raises:
        RuntimeError: Source/input identity or existing immutable plans conflict.
        subprocess.CalledProcessError: A native worker phase fails.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--receipt-sha256")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--nodes", type=int, default=2)
    parser.add_argument("--cpus-per-task", type=int, default=4)
    parser.add_argument("--worker-offset", type=int, default=0)
    parser.add_argument("--mask-policy", choices=(SCORE_WEIGHTED_POLICY,))
    parser.add_argument("--launch", action="store_true")
    args: argparse.Namespace = parser.parse_args(argv)
    if args.worker_offset < 0:
        parser.error("worker offset must be nonnegative")
    if args.source_manifest_sha256 == "UNBOUND":
        if args.launch:
            parser.error("UNBOUND metadata cannot be launched")
    else:
        verify_source_snapshot(
            ROOT,
            expected_manifest_sha256=args.source_manifest_sha256,
            verify_contents=False,
        )
    if args.launch:
        if args.receipt_sha256 is None:
            parser.error("launch requires the prepared control receipt SHA-256")
        receipt: dict[str, object] = read_bound_json(
            args.output / "receipt.json", args.receipt_sha256
        )
        if receipt["source_manifest_sha256"] != args.source_manifest_sha256:
            raise RuntimeError("prepared mask source differs from launch source")
        command: list[str] = [
            sys.executable,
            str(ROOT / "exprs/M6.5.3_verified_masks/run_fresh.py"),
            "launch",
            "--nodes",
            str(args.nodes),
            "--cpus-per-task",
            str(args.cpus_per_task),
            "--worker-offset",
            str(args.worker_offset),
            "--source-manifest-sha256",
            args.source_manifest_sha256,
        ]
        for plan in cast(list[dict[str, str]], receipt["plans"]):
            control: Path = Path(plan["control"])
            destination: Path = Path(plan["root"])
            if (
                control != args.output / plan["phase"] / "plan.json"
                or destination != args.result_root / plan["phase"]
            ):
                raise RuntimeError("prepared mask root differs from launch root")
            payload: dict[str, object] = read_bound_json(control, plan["sha256"])
            if payload["source_manifest_sha256"] != args.source_manifest_sha256:
                raise RuntimeError("prepared mask plan source differs")
            if payload.get("mask_policy") != args.mask_policy:
                raise RuntimeError("prepared mask policy differs from launch policy")
            if args.worker_offset + args.nodes * 8 > cast(int, payload["workers"]):
                raise RuntimeError("allocation workers exceed prepared assignments")
            publish_create_only_json(
                destination / "plan.json", payload, label="M6.6 V3s mask plan"
            )
            command.extend(
                ["--root", str(destination), "--plan-sha256", plan["sha256"]]
            )
        subprocess.run(command, check=True)
        return 0
    # Metadata-only preparation uses DuckDB; the GPU runtime does not need it.
    from prepare_v2 import accepted_rows

    root: Path = artifacts_root()
    teacher: dict[str, object] = teacher_binding(root)
    snapshot: Path = root / "M6.2_temporal_relevance_data/export_v2_20261024_final"
    read_bound_json(snapshot / "manifest.json", TEMPORAL_SHA)
    samples: dict[str, dict[str, object]] = accepted_rows(snapshot)
    plans: list[dict[str, object]] = []
    for split, inventory_sha in INVENTORY_SHAS.items():
        inventory_path: Path = (
            root
            / "M6.6.4_relevance_training/results/muse_v2_final_balanced_20261025"
            / "data"
            / split
            / "inventory.json"
        )
        inventory: dict[str, object] = read_bound_json(inventory_path, inventory_sha)
        for temporal in (True, False):
            phase: str = f"{split}_{'temporal' if temporal else 'replay'}"
            destination: Path = args.result_root / phase
            payload: dict[str, object] = build_plan(
                inventory,
                samples,
                bindings={
                    **teacher,
                    "feature_inventory": {
                        "path": str(inventory_path),
                        "sha256": inventory_sha,
                    },
                    "temporal_snapshot": {
                        "path": str(snapshot),
                        "sha256": TEMPORAL_SHA,
                    },
                },
                source_sha256=args.source_manifest_sha256,
                split=split,
                temporal=temporal,
                workers=args.workers,
                mask_policy=args.mask_policy,
            )
            control: Path = args.output / phase / "plan.json"
            publish_create_only_json(control, payload, label="M6.6 V3s mask plan")
            digest: str = file_sha256(control)
            plans.append(
                {
                    "phase": phase,
                    "control": str(control),
                    "root": str(destination),
                    "sha256": digest,
                    "sample_count": len(cast(list[object], payload["rows"])),
                }
            )
    publish_create_only_json(
        args.output / "receipt.json",
        {
            "source_manifest_sha256": args.source_manifest_sha256,
            "teacher": teacher,
            "plans": plans,
        },
        label="M6.6 V3s mask control receipt",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
