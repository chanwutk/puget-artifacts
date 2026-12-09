# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Cache frozen S1/E10 spatial means/full text and thinly finalize their receipts.

Read existing prefix caches and run only E10 frozen tails and spatial taps.
Never execute temporal reasoning or either prediction MLP while caching.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import logging
import os
import sys
import time
from collections.abc import Mapping, Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import cast

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exprs/M6.5"))
import m65  # noqa: E402,F401 -- existing feature/checkpoint readers.
import torch  # noqa: E402
from m633.clock import FrameClock  # noqa: E402
from m6331 import PlanRow  # noqa: E402
from m634.features import FrozenFeatures  # noqa: E402
from m634.json_utils import canonical_json  # noqa: E402
from m634.runtime import collate_relevance  # noqa: E402
from m65.artifact import binding, read_bound_json  # noqa: E402
from m65.data import UnifiedDataset  # noqa: E402
from stove.logging import setup_logger  # noqa: E402
from stove.progress import report  # noqa: E402
from stove.slurm import verify_source_snapshot  # noqa: E402
from stove.temporal_pruner import TemporalPrunerBatch  # noqa: E402
from stove.temporal_pruner._model import EncodedText, SpatialEncoding  # noqa: E402
from stove.temporal_pruner._temporal_only import TemporalOnlyPruner  # noqa: E402

# Generic prepare_v2 is already owned by the Muse export reader; never shadow it.
SPEC: ModuleSpec | None = importlib.util.spec_from_file_location(
    "m611_cache_preparation", Path(__file__).with_name("prepare_v2.py")
)
assert SPEC is not None and SPEC.loader is not None
preparation: ModuleType = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = preparation
SPEC.loader.exec_module(preparation)


def cache_binding(plan: Mapping[str, object], record: Mapping[str, object]) -> str:
    """Bind question-conditioned means to exact frozen E10 inputs, not targets.

    Args:
        plan (Mapping[str, object]): Authenticated cache-generation control.
        record (Mapping[str, object]): Selected example and original sampled clock.
    Returns:
        str: Frozen representation identity independent of its target mask.
    """
    payload: dict[str, object] = {
        "representation": (
            "m611-e10-mean-bf16-text-fp32-v1"
            if "checkpoint" in plan
            else "m611-s1-mean-bf16-text-fp32-v1"
        ),
        "example": record["example"],
        "timestamps_seconds": record["timestamps_seconds"],
        "checkpoint": preparation.frozen_cache_binding(plan),
        "source_export": binding(plan, "source_export"),
    }
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def cache_records(plan: Mapping[str, object]) -> tuple[dict[str, object], ...]:
    """Read cache inputs independently of Qwen's eventual selected targets.

    Args:
        plan (Mapping[str, object]): Selected-label or parallel padding control.
    Returns:
        tuple[dict[str, object], ...]: Ordered question, geometry and exact clock.
    Raises:
        RuntimeError: A parallel control and its original inventory differ.
    """
    if "labels" in plan:
        labels: dict[str, object] = binding(plan, "labels")
        selected: dict[str, object] = read_bound_json(
            Path(cast(str, labels["path"])), cast(str, labels["sha256"])
        )
        return tuple(cast(list[dict[str, object]], selected["records"]))
    inventory_binding: dict[str, object] = binding(plan, "inventory")
    inventory: dict[str, object] = read_bound_json(
        Path(cast(str, inventory_binding["path"])),
        cast(str, inventory_binding["sha256"]),
    )
    if inventory.get("split") != plan["split"]:
        raise RuntimeError("parallel cache inventory split differs")
    padding: ModuleType = preparation.sibling("padding_labels")
    records: list[dict[str, object]] = []
    for entry in cast(list[dict[str, object]], inventory["examples"]):
        row: PlanRow = PlanRow.from_dict(cast(Mapping[str, object], entry["row"]))
        # Reuse the exact source-index fallback, without reading Muse exports.
        clock: FrameClock = padding._clock(
            row, cast(Mapping[str, object], entry["clock_provenance"])
        )
        records.append(
            {
                "example_id": row.example_id,
                "context_id": row.context_id,
                "is_temporal": entry.get("is_temporal", True),
                "timestamps_seconds": list(clock.timestamps_seconds),
                "example": entry,
            }
        )
    return tuple(records)


def assigned_records(
    plan: Mapping[str, object], part_id: int
) -> tuple[dict[str, object], ...]:
    """Use explicit balanced buckets, retaining legacy round-robin controls.

    Args:
        plan (Mapping[str, object]): Authenticated producer assignment.
        part_id (int): Zero-based producer bucket.
    Returns:
        tuple[dict[str, object], ...]: Only this producer's original inputs.
    Raises:
        ValueError: Worker assignment is outside the plan.
        RuntimeError: An explicit bucket names missing or duplicate examples.
    """
    parts: int = cast(int, plan["parts"])
    if not 0 <= part_id < parts:
        raise ValueError("cache worker assignment is outside the plan")
    records: tuple[dict[str, object], ...] = cache_records(plan)
    if "assignments" not in plan:
        return tuple(
            row for index, row in enumerate(records) if index % parts == part_id
        )
    assignments: list[list[str]] = cast(list[list[str]], plan["assignments"])
    identifiers: list[str] = assignments[part_id]
    rows: dict[str, dict[str, object]] = {
        cast(str, row["example_id"]): row for row in records
    }
    if len(identifiers) != len(set(identifiers)) or any(
        identifier not in rows for identifier in identifiers
    ):
        raise RuntimeError("cache assignment names missing or duplicate examples")
    return tuple(rows[identifier] for identifier in identifiers)


def generate(plan: Mapping[str, object], part_id: int) -> None:
    """Resume one independent producer before loading its frozen GPU weights.

    Args:
        plan (Mapping[str, object]): Exact selected roster, source and E10 bindings.
        part_id (int): Zero-based independent worker assignment.
    Returns:
        None.
    Raises:
        RuntimeError: Cache identity, CUDA/Flash or source inputs differ.
        ValueError: Worker assignment is outside the plan.
    """
    records: tuple[dict[str, object], ...] = assigned_records(plan, part_id)
    root: Path = Path(cast(str, plan["output_dir"]))
    cache: ModuleType = preparation.sibling("summary_cache")
    pending: list[dict[str, object]] = []
    for record in records:
        example_id: str = cast(str, record["example_id"])
        if cache.record_paths(root, example_id)[1].exists():
            cache._read_receipt(root, example_id, cache_binding(plan, record))
        else:
            pending.append(record)
    if not pending:
        report(100.0, progress_total=(len(records), len(records)))
        return
    if not torch.cuda.is_available() or os.environ.get("STOVE_ENFORCE_FA", "1") != "1":
        raise RuntimeError("summary generation requires CUDA and Flash enforcement")
    device: torch.device = torch.device("cuda")
    inventory: dict[str, object] = binding(plan, "inventory")
    export: dict[str, object] = binding(plan, "source_export")
    source: UnifiedDataset = preparation.sibling("data").load_cached_inputs(
        Path(cast(str, inventory["path"])),
        expected_sha256=cast(str, inventory["sha256"]),
        expected_source_contract_sha256=cast(str, export["contract_sha256"]),
        split=plan["split"],
    )
    model: TemporalOnlyPruner = (
        preparation.sibling("train")
        .build_model(
            Path(cast(str, export["path"])),
            expected_contract_sha256=cast(str, export["contract_sha256"]),
            checkpoint=binding(plan, "checkpoint") if "checkpoint" in plan else None,
            pooling="mean",
            seed=0,
        )
        .to(device)
        .eval()
    )
    logger: logging.Logger = setup_logger(
        "m611.cache", root / "logs" / f"part_{part_id:04d}.log", mode="a"
    )
    done: int = len(records) - len(pending)
    report(100 * done / len(records), progress_total=(done, len(records)))
    with torch.no_grad():
        for record in pending:
            started: float = time.perf_counter()
            example_id: str = cast(str, record["example_id"])
            vision: FrozenFeatures = source.vision.get(example_id)
            prefix: FrozenFeatures = source.text.get(example_id)
            times: torch.Tensor = torch.tensor(  # (F,)
                cast(list[float], record["timestamps_seconds"]), dtype=torch.float32
            )
            inputs: dict[str, torch.Tensor] = {  # Unbatched prefix tensors.
                "vision": vision.hidden,
                "patch_mask": vision.mask,
                "text": prefix.hidden,
                "text_mask": prefix.mask,
                "timestamps": times,
            }
            batched: dict[str, torch.Tensor] = {  # Leading B=1.
                name: value.to(device)
                for name, value in collate_relevance(
                    [inputs], assume_no_patch_padding=True
                ).items()
            }
            batch: TemporalPrunerBatch = TemporalPrunerBatch(
                batched["vision"],
                batched["text"],
                batched["patch_mask"],
                batched["timestamps"],
                text_attention_mask=batched["text_mask"],
            )
            summaries: tuple[torch.Tensor, ...]  # Each (1,F,768).
            text: EncodedText
            encoding: SpatialEncoding
            with torch.autocast("cuda", dtype=torch.bfloat16):
                encoding, summaries, text = (
                    model.source._spatial_features_with_summaries(
                        batch, finish_spatial=False
                    )
                )
            # Large patch states/prefixes are not cache outputs. Release before
            # loading the next video, avoiding an unnecessary double-size peak.
            del encoding, batch, batched, inputs
            means: torch.Tensor = torch.stack(summaries, dim=1)[0]  # (8,F,768)
            compact: torch.Tensor = text.hidden[0, text.attention_mask[0]]  # (T,1152)
            cache.write_record(
                root,
                example_id,
                cache_binding(plan, record),
                means,
                compact,
                times,
                vision.mask.any(-1),
                torch.ones(compact.shape[0], dtype=torch.bool, device=device),
            )
            del vision, prefix, summaries, means, compact, text
            done += 1
            report(100 * done / len(records), progress_total=(done, len(records)))
            logger.info(
                "cached %d/%d example=%s frames=%d seconds=%.3f",
                done,
                len(records),
                example_id,
                times.numel(),
                time.perf_counter() - started,
            )


def finalize(
    plan: Mapping[str, object],
    *,
    labels_path: Path | None = None,
    labels_sha256: str | None = None,
) -> Path:
    """Aggregate small receipts, failing if any selected cache is missing.

    Args:
        plan (Mapping[str, object]): Selected roster and frozen E10 control.
        labels_path (Path | None): Completed labels for a parallel cache control.
        labels_sha256 (str | None): Exact selected-label bytes for that control.
    Returns:
        Path: Immutable cache manifest ready for training preparation.
    Raises:
        RuntimeError: Selected receipt coverage or existing output differs.
    """
    if (labels_path is None) != (labels_sha256 is None):
        raise RuntimeError("cache finalization requires both label path and digest")
    labels: dict[str, object] = (
        {"path": str(labels_path), "sha256": labels_sha256}
        if labels_path is not None
        else binding(plan, "labels")
    )
    selected: dict[str, object] = read_bound_json(
        Path(cast(str, labels["path"])), cast(str, labels["sha256"])
    )
    if (
        selected.get("schema_version") != "m611-selected-frame-labels-v2"
        or selected.get("split") != plan["split"]
        or binding(selected, "inventory") != binding(plan, "inventory")
        or (
            "padding_plan" in plan
            and binding(selected, "padding_plan") != binding(plan, "padding_plan")
        )
    ):
        raise RuntimeError("selected labels differ from parallel cache inputs")
    records: tuple[tuple[str, str], ...] = tuple(
        (cast(str, record["example_id"]), cache_binding(plan, record))
        for record in cast(list[dict[str, object]], selected["records"])
    )
    return preparation.sibling("summary_cache").aggregate_manifest(
        Path(cast(str, plan["output_dir"])),
        records,
        inventory=labels,
        checkpoint=preparation.frozen_cache_binding(plan),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run one GPU producer or a thin CPU finalizer; never submit or modify jobs.

    Args:
        argv (Sequence[str] | None): Optional explicit CLI arguments.
    Returns:
        int: Zero after independent completion; previous outputs resume safely.
    Raises:
        RuntimeError: Control/source/schema differs or a producer fails.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--part-id", type=int)
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--labels-sha256")
    args: argparse.Namespace = parser.parse_args(argv)
    plan: dict[str, object] = read_bound_json(args.plan, args.plan_sha256)
    if plan.get("schema_version") != "m611-summary-plan-v2":
        raise RuntimeError("mean cache requires a V2 summary-generation control")
    if args.finalize:
        finalize(plan, labels_path=args.labels, labels_sha256=args.labels_sha256)
        report(100.0)
    else:
        execution: dict[str, object] = binding(plan, "execution_source")
        if Path(cast(str, execution["path"])).resolve() != ROOT:
            raise RuntimeError("cache worker must execute from its bound snapshot")
        verify_source_snapshot(
            ROOT, expected_manifest_sha256=cast(str, execution["sha256"])
        )
        if args.part_id is None:
            parser.error("GPU generation requires --part-id")
        generate(plan, args.part_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
