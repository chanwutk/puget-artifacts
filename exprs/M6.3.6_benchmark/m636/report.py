# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Discover full benchmark files for the existing DuckDB report decoder."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import cast

import pyarrow as pa

# Reuse the owning full-run completion validator and historical file selector.
REPO_ROOT: Path = Path(__file__).resolve().parents[3]
for module_root in (
    REPO_ROOT / "exprs/M4.9.6_benchmark",
    REPO_ROOT / "exprs/M3.3_benchmarks",
):
    sys.path.insert(0, str(module_root))

from m33v3_load import _newest_results  # noqa: E402
from m496.report import Inventory  # noqa: E402
from stove.paths import results_dir  # noqa: E402

from m636.contract import file_sha256  # noqa: E402

# Full runs and historical runs use the same sixteen modulo slices.
SLICE: re.Pattern[str] = re.compile(r"slice_(\d+)_of_16\.(?:json|jsonl)$")


def full_inventory(
    root: Path, *, contract_sha256: str, mvbench_ledger_sha256: str
) -> Inventory:
    """Authenticate published full cells and the audited MVBench raw projection.

    MVBench has missing NTU videos, so no full success markers exist. Its
    audited byte ledger permits an exact hard-dev projection (which excludes
    NTU), not a claim that the full suite succeeded. No markers are fabricated.

    Args:
        root (Path): Full M6.3 epoch benchmark directory.
        contract_sha256 (str): Pinned run_contract.json byte digest.
        mvbench_ledger_sha256 (str): Audited root-relative raw MVBench ledger.

    Returns:
        Inventory: Exact raw files, real markers and epoch selection.

    Raises:
        ValueError: Contracts, completion files or the raw ledger differ.
    """
    # Import lazily: this is the actual producer's read-only validator.
    from run_allocation import Cell, completed

    from m636.deployment import DATASETS, DatasetSpec

    contract_path: Path = root / "run_contract.json"
    if file_sha256(contract_path) != contract_sha256:
        raise ValueError("full benchmark contract differs")
    contracts: list[dict[str, object]] = json.loads(contract_path.read_text())
    files: list[dict[str, str | int | float]] = []
    cells: list[dict[str, str | int | float]] = []
    mvbench_ledger: list[tuple[str, str]] = []
    for contract in contracts:
        benchmark: str = str(contract["dataset"])
        ratio: float = float(cast(float, contract["keep_ratio"]))
        directory: Path = root / f"k_{str(ratio).replace('.', 'p')}" / benchmark
        spec: DatasetSpec = next(spec for spec in DATASETS if spec.dataset == benchmark)
        cell: Cell = Cell(spec, ratio, "", directory, contract)
        metadata: dict[str, str | int | float] = {
            "design": "m63_v2",
            "stage": 1,
            "benchmark": benchmark,
            "keep_ratio": ratio,
        }
        cells.append(metadata)
        paths: set[Path] = set()
        for rank in range(16):
            marker: Path = directory / "_success" / f"slice_{rank}_of_16.json"
            if completed(cell, rank):
                bound: dict[str, str] = json.loads(marker.read_text())["files"]
                paths.update(directory / name for name in bound)
                files.append(
                    {
                        **metadata,
                        "slice_id": rank,
                        "kind": "marker",
                        "filename": str(marker),
                        "sha256": file_sha256(marker),
                    }
                )
            elif benchmark != "mvbench":
                raise ValueError(f"full benchmark slice is incomplete: {marker}")
        if benchmark == "mvbench":
            paths.update(directory.glob("*/*/*_slice_*_of_16.json"))
            paths.update(directory.glob("timings/slice_*_of_16.jsonl"))
        for path in sorted(paths):
            match: re.Match[str] | None = SLICE.search(path.name)
            if match is None:
                raise ValueError(f"unexpected bound artifact: {path}")
            digest: str = file_sha256(path)
            files.append(
                {
                    **metadata,
                    "slice_id": int(match.group(1)),
                    "kind": "timing" if path.suffix == ".jsonl" else "result",
                    "filename": str(path),
                    "sha256": digest,
                }
            )
            if benchmark == "mvbench":
                mvbench_ledger.append((path.relative_to(root).as_posix(), digest))
    ledger_sha256: str = hashlib.sha256(
        json.dumps(
            sorted(mvbench_ledger),
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
    ).hexdigest()
    if ledger_sha256 != mvbench_ledger_sha256:
        raise ValueError("audited MVBench raw ledger differs")
    return Inventory(
        pa.Table.from_pylist(
            [{"design": "m63_v2", "stage": 1, "epoch": contracts[0]["epoch"]}]
        ),
        pa.Table.from_pylist(cells),
        pa.Table.from_pylist(files),
    )


def historical_inventory() -> Inventory:
    """Resolve the same M3.3 v3 fixed-k models used by M4.9.6, at full coverage.

    The owning selector chooses the newest subtask/slice across historical
    reruns; numerical scoring and aggregation remain in DuckDB.

    Returns:
        Inventory: Pretrained/GRPO files and their current byte digests.
    """
    files: list[dict[str, str | int | float]] = []
    cells: list[dict[str, str | int | float]] = []
    notes: list[str] = []
    for design, prefix in (("m33_pre", "ours_pre"), ("m33_rl", "ours_rl")):
        for ratio in (0.1, 0.2, 0.3, 0.4):
            cell_name: str = f"{prefix}_k{str(ratio).replace('.', 'p')}"
            for benchmark in ("videomme", "longvideobench", "hlvid", "mvbench"):
                task: str = (
                    "longvideobench_val_v"
                    if benchmark == "longvideobench"
                    else benchmark
                )
                directory: Path = (
                    results_dir("M3.3_benchmarks") / "v3" / cell_name / task
                )
                metadata: dict[str, str | int | float] = {
                    "design": design,
                    "stage": 1,
                    "benchmark": benchmark,
                    "keep_ratio": ratio,
                }
                cells.append(metadata)
                for (_, rank), path in sorted(
                    _newest_results(directory, task, cell_name, notes).items()
                ):
                    files.append(
                        {
                            **metadata,
                            "slice_id": rank,
                            "kind": "result",
                            "filename": str(path),
                            "sha256": file_sha256(path),
                        }
                    )
                for rank in range(16):
                    timing: Path = directory / "timings" / f"slice_{rank}_of_16.jsonl"
                    files.append(
                        {
                            **metadata,
                            "slice_id": rank,
                            "kind": "timing",
                            "filename": str(timing),
                            "sha256": file_sha256(timing),
                        }
                    )
    return Inventory(
        pa.table({"design": ["m33_pre", "m33_rl"], "stage": [1, 1]}),
        pa.Table.from_pylist(cells),
        pa.Table.from_pylist(files),
    )
