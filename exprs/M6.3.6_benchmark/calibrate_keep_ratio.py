# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Calibrate exact dataset-wide fine-token thresholds from authenticated cube logits.

Each token has equal weight; samples do not. The always-kept coarse tier stays
outside the denominator, but consumes the existing per-sample context budget.
Only tokens surviving that fixed cap can contribute to the deployed keep count.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray

# Reuse the producer's identities, checksums, and external artifact locations.
ROOT: Path = Path(__file__).resolve().parent
REPO: Path = ROOT.parents[1]
sys.path[:0] = [str(ROOT), str(REPO)]
from eval.models.multires.context_clamp import (
    clamp_keep_to_context,
    context_token_budget,
)
from export_patch_logits import file_sha256, is_complete, sample_identity, sample_path
from stove.keep_mask import pack_keep_mask
from stove.logging import setup_logger
from stove.slurm import atomic_write_text

# Full benchmark populations, including NTU's MVBench questions.
COUNTS: dict[str, int] = {
    "videomme": 2700,
    "longvideobench": 1337,
    "mvbench": 4000,
    "hlvid": 268,
}
# Default producers for the original matched-token campaign.
MODELS: tuple[str, ...] = ("m49_s1", "v3s_e10")
# The requested operating points, not a per-sample top-k selection.
KEEP_RATIOS: dict[str, tuple[float, float, float]] = {
    dataset: (0.1, 0.2, 0.3) if dataset == "hlvid" else (0.2, 0.3, 0.4)
    for dataset in COUNTS
}


class SampleInput(NamedTuple):
    """One authenticated producer request and its deployment budget.

    Attributes:
        work (dict[str, Any]): Heterogeneous original producer work document.
        sample (dict[str, Any]): Exact prompt, media, and geometry request.
        output (Path): Model-specific producer output directory.
    """

    work: dict[str, Any]
    sample: dict[str, Any]
    output: Path


def select_thresholds(
    values: NDArray[np.float32],
    keep_ratios: tuple[float, ...],
    dense_tokens: int | None = None,
) -> list[dict[str, float | int]]:
    """Select the nearest attainable strict FP32 cutoff with exact order statistics.

    Args:
        values (NDArray[np.float32]): Finite eligible raw logits, shaped (N,).
        keep_ratios (tuple[float, ...]): Requested dataset-wide fine-token ratios.
        dense_tokens (int | None): Entire dense grid denominator; defaults to N.
    Returns:
        list[dict[str, float | int]]: Raw cutoff, equivalent sigmoid probability,
            actual counts, and boundary ties for each requested ratio.
    Raises:
        ValueError: Values are invalid or a requested count exceeds eligible tokens.
    """
    denominator: int = values.size if dense_tokens is None else dense_tokens
    if (
        values.ndim != 1
        or values.dtype != np.float32
        or not values.size
        or denominator < values.size
        or not np.isfinite(values).all()
        or not keep_ratios
        or any(not 0 < ratio < 1 for ratio in keep_ratios)
    ):
        raise ValueError("calibration requires finite FP32 logits and valid ratios")
    targets: list[float] = [ratio * denominator for ratio in keep_ratios]
    retained: list[int] = [round(target) for target in targets]
    if any(not 0 < count < values.size for count in retained):
        raise ValueError("requested keep count is outside the eligible token range")
    cuts: list[int] = [values.size - count - 1 for count in retained]
    # np.partition makes one bounded copy; the original sample slices remain intact.
    ranked: NDArray[np.float32] = np.partition(values, cuts)  # (N,)
    rows: list[dict[str, float | int]] = []
    for ratio, target, cut in zip(keep_ratios, targets, cuts, strict=True):
        pivot: np.float32 = ranked[cut]
        below: int = int(np.count_nonzero(values < pivot))
        tied: int = int(np.count_nonzero(values == pivot))
        excluding: int = values.size - below - tied
        including: int = values.size - below
        threshold: np.float32 = pivot
        kept: int = excluding
        # Equality is dropped. One representable step down includes the entire tie.
        # Equal-distance alternatives choose fewer tokens, without inventing top-k.
        if abs(including - target) < abs(excluding - target):
            threshold = np.nextafter(pivot, np.float32(-np.inf))
            kept = including
        if not np.isfinite(threshold):
            raise ValueError("strict threshold is not finite")
        raw: float = float(threshold)
        probability: float = (
            1 / (1 + math.exp(-raw))
            if raw >= 0
            else math.exp(raw) / (1 + math.exp(raw))
        )
        rows.append(
            {
                "target_keep_ratio": ratio,
                "raw_logit_threshold": raw,
                "probability_threshold": probability,
                "kept_tokens": kept,
                "total_tokens": denominator,
                "eligible_tokens": values.size,
                "achieved_keep_ratio": kept / denominator,
                "keep_ratio_error": kept / denominator - ratio,
                "threshold_ties": int(np.count_nonzero(values == threshold)),
                "boundary_ties": tied,
            }
        )
    return rows


def load_inputs(
    inventory_path: Path,
    models: tuple[str, ...] = MODELS,
    datasets: tuple[str, ...] | None = None,
) -> tuple[dict[str, Any], dict[tuple[str, str], list[SampleInput]]]:
    """Authenticate the complete producer roster without scanning arbitrary outputs.

    Args:
        inventory_path (Path): Completed full-export inventory JSON.
        models (tuple[str, ...]): Producer model keys to calibrate.
        datasets (tuple[str, ...] | None): Complete datasets to calibrate;
            defaults to all four benchmark datasets.
    Returns:
        tuple[dict[str, Any], dict[tuple[str, str], list[SampleInput]]]: Inventory
            and exhaustive model/dataset groups.
    Raises:
        ValueError: Source receipts, work hashes, model identity, or coverage differ.
    """
    if not models or len(set(models)) != len(models):
        raise ValueError("calibration models must be unique and non-empty")
    selected: tuple[str, ...] = tuple(COUNTS) if datasets is None else datasets
    if (
        not selected
        or len(set(selected)) != len(selected)
        or set(selected) - COUNTS.keys()
    ):
        raise ValueError("calibration datasets must be unique, known and non-empty")
    inventory: dict[str, Any] = json.loads(inventory_path.read_text())
    provenance: dict[str, Any] = json.loads(
        (inventory_path.parent / "benchmark_jids.txt.source.json").read_text()
    )
    if inventory["smoke"] or any(
        provenance["source_snapshot"][key] != inventory["source"][key]
        for key in ("path", "manifest_sha256")
    ):
        raise ValueError("full export source provenance differs")
    groups: dict[tuple[str, str], list[SampleInput]] = defaultdict(list)
    unique: set[tuple[str, str, str, int]] = set()
    for job in inventory["jobs"]:
        path: Path = Path(job["work"])
        if file_sha256(path) != job["work_sha256"]:
            raise ValueError(f"producer work hash differs: {path}")
        work: dict[str, Any] = json.loads(path.read_text())
        if (
            work["source_manifest_sha256"] != inventory["source"]["manifest_sha256"]
            or hashlib.sha256(work["model_args"].encode()).hexdigest()
            != work["model_args_sha256"]
        ):
            raise ValueError(f"producer work identity differs: {path}")
        model: str = work["model"]
        if model not in models:
            continue
        for sample in work["samples"]:
            dataset: str = sample["dataset"]
            if dataset not in selected:
                continue
            key: tuple[str, str, str, int] = (
                model,
                dataset,
                sample["task"],
                sample["doc_id"],
            )
            if key in unique:
                raise ValueError(f"duplicate producer sample: {key}")
            unique.add(key)
            groups[model, dataset].append(
                SampleInput(work, sample, Path(inventory["output"]) / model)
            )
    expected: dict[tuple[str, str], int] = {
        (model, dataset): COUNTS[dataset] for model in models for dataset in selected
    }
    if {group: len(samples) for group, samples in groups.items()} != expected:
        raise ValueError("full benchmark sample coverage differs")
    for samples in groups.values():
        samples.sort(key=lambda item: (item.sample["task"], item.sample["doc_id"]))
    return inventory, dict(groups)


def calibrate_group(
    model: str,
    dataset: str,
    inputs: list[SampleInput],
    source_manifest: str,
    keep_ratios: tuple[float, ...] | None = None,
    *,
    save_masks: bool = False,
    fine_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load one group once and match the fine tokens Qwen actually receives.

    The top-allowance logit population implements the existing context cap:
    counting its strict survivors equals min(raw survivors, allowance) per sample.
    This is exact even for ties, without threshold search or model inference.

    Args:
        model (str): Frozen producer model key.
        dataset (str): Full benchmark dataset key.
        inputs (list[SampleInput]): Complete, sorted dataset requests.
        source_manifest (str): Authenticated original producer source digest.
        keep_ratios (tuple[float, ...] | None): Requested budgets; defaults to the
            original three operating points for this dataset.
        save_masks (bool): Include native packed post-clamp masks in each count
            record; defaults to False for existing callers.
        fine_only (bool): Reuse M4.9's authenticated raw logits with zero coarse
            tokens. The original producer identities and checks stay unchanged.
    Returns:
        tuple[list[dict[str, Any]], list[dict[str, Any]]]: Requested threshold rows
            and per-sample before/after-clamp counts, with optional packed masks.
    Raises:
        ValueError: A receipt, payload hash, FP32 grid, or coarse budget differs.
    """
    ratios: tuple[float, ...] = (
        KEEP_RATIOS[dataset] if keep_ratios is None else keep_ratios
    )
    sizes: list[int] = [item.sample["expected_cube_elements"] for item in inputs]
    coarse: list[int] = [
        0 if fine_only else item.sample["expected_coarse_tokens"] for item in inputs
    ]
    budget: int = context_token_budget()
    allowances: list[int] = [budget - tokens for tokens in coarse]
    if any(allowance <= 0 for allowance in allowances):
        raise ValueError("coarse tier exhausts the context budget")
    total: int = sum(sizes)
    values: NDArray[np.float32] = np.empty(total, dtype=np.float32)  # (dense_N,)
    offsets: list[int] = [0]
    shapes: list[tuple[int, ...]] = []
    ledger: Any = hashlib.sha256()  # hashlib exposes no public concrete hash type.
    arguments: set[str] = set()
    for item, size in zip(inputs, sizes, strict=True):
        path: Path = sample_path(item.output, item.sample)
        identity: dict[str, Any] = sample_identity(
            item.work, item.sample, source_manifest
        )
        if not is_complete(path, identity):
            raise ValueError(f"missing or damaged completed export: {path}")
        receipt_bytes: bytes = path.read_bytes()
        receipt: dict[str, Any] = json.loads(receipt_bytes)
        # M6.10 pools S/T logits independently; its cube product is authoritative,
        # not the mean of the diagnostic per-frame product logits.
        frame_pool: str = (
            "vista_adjacent_frame_max"
            if "pruner=vista_scout" in item.work["model_args"].split(",")
            else (
                "mean_spatial_temporal_logits_then_probability_product"
                if "m63_architecture=separate_product"
                in item.work["model_args"].split(",")
                else "mean"
            )
        )
        temporal_floor: float = float(
            next(
                (
                    field.removeprefix("m63_temporal_floor=")
                    for field in item.work["model_args"].split(",")
                    if field.startswith("m63_temporal_floor=")
                ),
                "0",
            )
        )
        if (
            receipt["dense_fine_tokens"] != size
            or receipt["coarse_tokens"] != item.sample["expected_coarse_tokens"]
            or receipt["coarse_in_budget"] is not False
            or receipt["frame_pool"] != frame_pool
            or receipt["model_args"] != item.work["model_args"]
            or receipt.get("temporal_floor", 0.0) != temporal_floor
        ):
            raise ValueError(f"completed deployment geometry differs: {path}")
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as payload:
            cubes: NDArray[np.float32] = payload["cube_logits"]  # (T, gh, gw)
            if (
                cubes.dtype != np.float32
                or cubes.size != size
                or list(cubes.shape) != receipt["cube_shape"]
                or not np.isfinite(cubes).all()
            ):
                raise ValueError(f"completed FP32 cube grid differs: {path}")
            values[offsets[-1] : offsets[-1] + size] = cubes.reshape(-1)
            shapes.append(cubes.shape)
        offsets.append(offsets[-1] + size)
        ledger.update(path.name.encode() + b"\0" + receipt_bytes + b"\0")
        if fine_only:
            settings: dict[str, str] = dict(
                field.split("=", 1) for field in item.work["model_args"].split(",")
            )
            if settings.get("pruner") != "m49":
                raise ValueError("fine-only calibration requires M4.9 raw logits")
            settings["coarse_m"] = "0"
            deployment: str = ",".join(
                f"{key}={value}" for key, value in settings.items()
            )
            arguments.add(hashlib.sha256(deployment.encode()).hexdigest())
        else:
            arguments.add(item.work["model_args_sha256"])
    if len(arguments) != 1:
        raise ValueError("dataset group contains differing model arguments")
    eligible: NDArray[np.float32] = values  # (eligible_N,); aliases dense if uncapped.
    eligible_count: int = sum(
        min(size, cap) for size, cap in zip(sizes, allowances, strict=True)
    )
    if eligible_count != total:
        eligible = np.empty(eligible_count, dtype=np.float32)  # (eligible_N,)
        cursor: int = 0
        for start, end, cap in zip(offsets[:-1], offsets[1:], allowances, strict=True):
            sample_values: NDArray[np.float32] = values[start:end]  # (sample_N,)
            take: int = min(sample_values.size, cap)
            eligible[cursor : cursor + take] = (
                np.partition(sample_values, sample_values.size - cap)[-cap:]
                if sample_values.size > cap
                else sample_values
            )
            cursor += take
    raw_rows: list[dict[str, float | int]] = select_thresholds(values, ratios)
    rows: list[dict[str, Any]] = [
        dict(row)
        for row in (
            select_thresholds(eligible, ratios, total)
            if eligible_count != total
            else raw_rows
        )
    ]
    counts: list[dict[str, Any]] = []
    for row, raw_row in zip(rows, raw_rows, strict=True):
        clamped_samples: int = 0
        raw_total: int = 0
        kept_total: int = 0
        raw_quantile_kept: int = 0
        raw_quantile_clamped: int = 0
        for item, start, end, cap, coarse_tokens, shape in zip(
            inputs, offsets[:-1], offsets[1:], allowances, coarse, shapes, strict=True
        ):
            sample_values = values[start:end]  # (sample_N,)
            before: int = int(
                np.count_nonzero(sample_values > row["raw_logit_threshold"])
            )
            after: int = min(before, cap)
            original: int = int(
                np.count_nonzero(sample_values > raw_row["raw_logit_threshold"])
            )
            clamped_samples += int(before > cap)
            raw_total += before
            kept_total += after
            raw_quantile_kept += min(original, cap)
            raw_quantile_clamped += int(original > cap)
            count: dict[str, Any] = {
                "model": model,
                "dataset": dataset,
                "task": item.sample["task"],
                "doc_id": item.sample["doc_id"],
                "target_keep_ratio": row["target_keep_ratio"],
                "raw_kept_tokens": before,
                "kept_tokens": after,
                "total_tokens": end - start,
                "coarse_tokens": coarse_tokens,
                "clamped": before > cap,
            }
            if save_masks:
                logits: torch.Tensor = torch.from_numpy(sample_values).reshape(
                    shape
                )  # (T,gh,gw)
                # Use deployment's stable positional tie-break, not a new mask selector.
                mask: torch.Tensor = clamp_keep_to_context(  # (T,gh,gw)
                    logits,
                    logits > row["raw_logit_threshold"],
                    coarse_tokens,
                    context_limit=budget,
                    fraction=1.0,
                ).mask
                if int(mask.sum()) != after:
                    raise ValueError(
                        "saved calibration mask differs from deployed count"
                    )
                count["group_alive_shape"], count["group_alive_packed_hex"] = (
                    pack_keep_mask(mask.numpy())
                )
            counts.append(count)
        if kept_total != row["kept_tokens"]:
            raise ValueError(
                "eligible order statistic differs from deployed context cap"
            )
        row.update(
            model=model,
            dataset=dataset,
            samples=len(inputs),
            raw_kept_tokens=raw_total,
            raw_keep_ratio=raw_total / total,
            clamped_samples=clamped_samples,
            context_token_budget=budget,
            calibration_basis="post_context_clamp_fine_tokens",
            raw_quantile_threshold=raw_row["raw_logit_threshold"],
            raw_quantile_keep_ratio=raw_row["achieved_keep_ratio"],
            raw_quantile_postclamp_keep_ratio=raw_quantile_kept / total,
            raw_quantile_clamped_samples=raw_quantile_clamped,
            model_args_sha256=next(iter(arguments)),
            group_receipts_sha256=ledger.hexdigest(),
        )
        if "pruner=vista_scout" in inputs[0].work["model_args"].split(","):
            # Native attention sums are unbounded, not probabilities. The shared
            # wire field raw_logit_threshold is a strict RAW SCORE cutoff here.
            row.update(
                raw_score_threshold=row["raw_logit_threshold"],
                score_semantics="native_scout_attention_sum",
            )
    return rows, counts


def main() -> None:
    """Authenticate exports and atomically publish requested threshold rows.

    Returns:
        None.
    Raises:
        ValueError: Producer coverage, payload identity, or calibration differs.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--datasets", nargs="+", choices=COUNTS, default=list(COUNTS))
    parser.add_argument("--keep-ratios", nargs="+", type=float)
    parser.add_argument("--save-masks", action="store_true")
    parser.add_argument("--fine-only", action="store_true")
    args: argparse.Namespace = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log: logging.Logger = setup_logger(
        "keep_calibration", args.output.with_suffix(".log")
    )
    inventory, groups = load_inputs(
        args.inventory, tuple(args.models), tuple(args.datasets)
    )
    rows: list[dict[str, Any]] = []
    sample_counts: list[dict[str, Any]] = []
    keep_ratios: tuple[float, ...] | None = (
        tuple(args.keep_ratios) if args.keep_ratios is not None else None
    )
    for (model, dataset), inputs in sorted(groups.items()):
        log.info("Loading %s/%s: %d samples", model, dataset, len(inputs))
        calibrated, counts = calibrate_group(
            model,
            dataset,
            inputs,
            inventory["source"]["manifest_sha256"],
            keep_ratios,
            save_masks=args.save_masks,
            fine_only=args.fine_only,
        )
        rows.extend(calibrated)
        sample_counts.extend(counts)
        log.info("Calibrated %s/%s: %s", model, dataset, json.dumps(calibrated))
    count_path: Path = args.output.with_suffix(".samples.jsonl")
    atomic_write_text(
        count_path, "".join(json.dumps(row) + "\n" for row in sample_counts)
    )
    document: dict[str, Any] = {
        "schema": "m636-dataset-keep-thresholds-v1",
        "inventory": {
            "path": str(args.inventory.resolve()),
            "sha256": file_sha256(args.inventory),
        },
        "source": inventory["source"],
        "producer_output": inventory["output"],
        "gate_semantics": (
            "FP32 cube_logits > raw_logit_threshold; fine-only, no coarse tokens"
            if args.fine_only
            else "FP32 cube_logits > raw_logit_threshold; coarse_m=2 always retained"
        ),
        "fine_only": args.fine_only,
        "ratio_semantics": "sum(post_context_clamp_fine_tokens) / sum(dense_fine_tokens)",
        "probability_threshold_semantics": "informational sigmoid(raw_logit_threshold); not the deployed gate",
        "sample_counts": {
            "path": str(count_path.resolve()),
            "sha256": file_sha256(count_path),
        },
        "rows": rows,
    }
    if args.save_masks:
        document["mask_format"] = "group_alive_shape/group_alive_packed_hex"
    atomic_write_text(args.output, json.dumps(document))
    log.info(
        "Published %d thresholds and %d sample counts", len(rows), len(sample_counts)
    )


if __name__ == "__main__":
    main()
