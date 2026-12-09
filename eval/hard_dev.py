# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Load deterministic, per-dataset hard-dev evaluation plans."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

MODE = "v2-900"
SLICE_COUNTS = (16, 32)
TASK_DATASETS = {
    "videomme": "videomme",
    "longvideobench_val_v": "longvideobench",
    "hlvid": "hlvid",
    "mvbench": "mvbench",
}
EXPECTED_ROWS = {
    "videomme": 256,
    "longvideobench": 256,
    "mvbench": 256,
    "hlvid": 132,
}
EXPECTED_TOKENS = {
    "videomme": 26_528_528,
    "longvideobench": 37_271_280,
    "mvbench": 5_763_336,
    "hlvid": 64_062_000,
}

_REPO = Path(__file__).resolve().parent.parent
_SPLITS = _REPO / "exprs/M5.3_hard_dev_v2/splits"
_SOURCE_MANIFEST = _REPO / "exprs/M5.3_hard_dev_v2/hard_dev_v2.json"
_SOURCE_RELATIVE = _SOURCE_MANIFEST.relative_to(_REPO).as_posix()


@dataclass(frozen=True)
class HardDevPlan:
    """Ordered original document IDs for one source benchmark run."""

    mode: str
    task: str
    dataset: str
    num_slices: int
    slice_id: int | None
    sample_ids: tuple[str, ...]
    doc_ids_by_task: dict[str, tuple[int, ...]]
    task_slice_ids: dict[str, tuple[int, ...]]
    visual_tokens: int
    artifact_sha256: str

    @property
    def row_count(self) -> int:
        return len(self.sample_ids)


@dataclass(frozen=True)
class _Split:
    rows: tuple[tuple[str, ...], ...]
    visual_tokens: tuple[int, ...]
    artifact_sha256: str


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fail(path: Path, reason: str) -> RuntimeError:
    return RuntimeError(f"invalid hard-dev split {path}: {reason}")


@lru_cache(maxsize=1)
def _source_membership() -> tuple[str, str, dict[str, frozenset[str]]]:
    raw = _SOURCE_MANIFEST.read_bytes()
    digest = _sha256(raw)
    checksum = _SOURCE_MANIFEST.with_suffix(".sha256").read_text().split()
    if len(checksum) != 2:
        raise RuntimeError("invalid hard-dev-v2 source checksum file")
    expected_digest, expected_name = checksum
    if expected_name != _SOURCE_MANIFEST.name or expected_digest != digest:
        raise RuntimeError("hard-dev-v2 source manifest checksum does not match")
    payload = json.loads(raw)
    if (
        payload.get("schema_version") != "m5.3-hard-dev-manifest-v2"
        or payload.get("name") != "hard-dev-v2"
        or payload.get("development_only") is not True
        or payload.get("counts", {}).get("selected") != 900
    ):
        raise RuntimeError("unsupported hard-dev-v2 source manifest")

    by_dataset: dict[str, set[str]] = defaultdict(set)
    for row in payload["rows"]:
        dataset = str(row["benchmark"])
        sample_id = f"{dataset}/{row['subtask']}/{int(row['doc_id'])}"
        if sample_id in by_dataset[dataset]:
            raise RuntimeError(f"duplicate hard-dev-v2 source row: {sample_id}")
        by_dataset[dataset].add(sample_id)
    if {key: len(value) for key, value in by_dataset.items()} != EXPECTED_ROWS:
        raise RuntimeError("hard-dev-v2 source membership changed")
    return (
        digest,
        str(payload["membership_sha256"]),
        {key: frozenset(value) for key, value in by_dataset.items()},
    )


def _parse_sample_id(sample_id: object, dataset: str, path: Path) -> tuple[str, int]:
    if not isinstance(sample_id, str):
        raise _fail(path, "sample_ids must be strings")
    parts = sample_id.split("/")
    if len(parts) != 3 or parts[0] != dataset:
        raise _fail(path, f"malformed sample_id {sample_id!r}")
    task, raw_doc_id = parts[1:]
    expected_task = {
        "videomme": "videomme",
        "longvideobench": "longvideobench_val_v",
        "hlvid": "hlvid",
    }.get(dataset)
    if (expected_task is not None and task != expected_task) or (
        dataset == "mvbench" and not task.startswith("mvbench_")
    ):
        raise _fail(path, f"unexpected source task {task!r}")
    try:
        doc_id = int(raw_doc_id)
    except ValueError as error:
        raise _fail(path, f"invalid document ID in {sample_id!r}") from error
    if doc_id < 0 or str(doc_id) != raw_doc_id:
        raise _fail(path, f"non-canonical document ID in {sample_id!r}")
    return task, doc_id


@lru_cache(maxsize=len(TASK_DATASETS) * len(SLICE_COUNTS))
def _load_split(dataset: str, num_slices: int) -> _Split:
    path = _SPLITS / f"{dataset}_{num_slices}.json"
    try:
        raw = path.read_bytes()
        raw_payload: Any = json.loads(raw)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot load hard-dev split {path}") from error
    if not isinstance(raw_payload, dict):
        raise _fail(path, "top level must be an object")
    payload: dict[str, Any] = raw_payload

    source_digest, membership_digest, source_membership = _source_membership()
    source = payload.get("source", {})
    algorithm = payload.get("algorithm")
    if (
        payload.get("schema_version") != "m5.3-hard-dev-dataset-slices-v1"
        or payload.get("dataset") != dataset
        or payload.get("development_only") is not True
        or payload.get("num_slices") != num_slices
        or payload.get("row_count") != EXPECTED_ROWS[dataset]
        or payload.get("dummy_count") != -EXPECTED_ROWS[dataset] % num_slices
        or payload.get("token_field") != "dense_visual_tokens"
        or payload.get("total_visual_tokens") != EXPECTED_TOKENS[dataset]
        or algorithm
        != {
            "name": "round-greedy-lightest-slice-first-v1",
            "sample_order": "-dense_visual_tokens, sample_id",
            "slice_order_each_round": "current_visual_tokens, slice_id",
            "random_seed": None,
        }
        or not isinstance(source, dict)
        or source.get("manifest_path") != _SOURCE_RELATIVE
        or source.get("manifest_sha256") != source_digest
        or source.get("membership_sha256") != membership_digest
        or source.get("timing_files") != 64
        or not isinstance(source.get("timing_ledger_sha256"), str)
        or len(source["timing_ledger_sha256"]) != 64
    ):
        raise _fail(path, "metadata does not match the v2-900 contract")

    raw_slices = payload.get("slices")
    if not isinstance(raw_slices, list) or len(raw_slices) != num_slices:
        raise _fail(path, "slice count does not match")
    slices: list[tuple[str, ...]] = []
    loads: list[int] = []
    parsed: set[str] = set()
    for slice_id, raw_slice in enumerate(raw_slices):
        if not isinstance(raw_slice, dict) or raw_slice.get("slice_id") != slice_id:
            raise _fail(path, "slice IDs must be consecutive")
        sample_ids = raw_slice.get("sample_ids")
        visual_tokens = raw_slice.get("visual_tokens")
        if not isinstance(sample_ids, list) or not sample_ids:
            raise _fail(path, f"slice {slice_id} has no sample IDs")
        if type(visual_tokens) is not int or visual_tokens <= 0:
            raise _fail(path, f"slice {slice_id} has invalid visual tokens")
        canonical = tuple(sample_ids)
        for sample_id in canonical:
            _parse_sample_id(sample_id, dataset, path)
            if sample_id in parsed:
                raise _fail(path, f"duplicate sample_id {sample_id!r}")
            parsed.add(sample_id)
        slices.append(canonical)
        loads.append(visual_tokens)
    if parsed != set(source_membership[dataset]):
        raise _fail(path, "sample membership does not match hard-dev-v2")
    if sum(loads) != EXPECTED_TOKENS[dataset]:
        raise _fail(path, "slice token totals do not add up")
    return _Split(tuple(slices), tuple(loads), _sha256(raw))


def _weave(slices: tuple[tuple[str, ...], ...]) -> tuple[str, ...]:
    """Interleave slice rows without materializing dummy padding rows."""
    return tuple(
        rows[position]
        for position in range(max(map(len, slices)))
        for rows in slices
        if position < len(rows)
    )


def load_hard_dev_plan(
    mode: str,
    task: str,
    num_slices: int = 16,
    slice_id: int | None = None,
) -> HardDevPlan:
    """Load one validated hard-dev plan, optionally narrowed to one slice."""
    if mode != MODE:
        raise ValueError(f"hard-dev mode must be exactly {MODE!r}; got {mode!r}")
    if task not in TASK_DATASETS:
        raise ValueError(f"hard-dev does not support task {task!r}")
    if type(num_slices) is not int or num_slices not in SLICE_COUNTS:
        raise ValueError(f"hard-dev num_slices must be one of {SLICE_COUNTS}")
    if slice_id is not None and (
        type(slice_id) is not int or not 0 <= slice_id < num_slices
    ):
        raise ValueError(f"slice_id must be in [0, {num_slices})")

    dataset = TASK_DATASETS[task]
    split = _load_split(dataset, num_slices)
    sample_ids = split.rows[slice_id] if slice_id is not None else _weave(split.rows)
    doc_ids: dict[str, list[int]] = defaultdict(list)
    task_slices: dict[str, list[int]] = defaultdict(list)
    for index, rows in enumerate(split.rows):
        for sample_id in rows:
            source_task, _ = _parse_sample_id(
                sample_id, dataset, _SPLITS / f"{dataset}_{num_slices}.json"
            )
            if not task_slices[source_task] or task_slices[source_task][-1] != index:
                task_slices[source_task].append(index)
    for sample_id in sample_ids:
        source_task, doc_id = _parse_sample_id(
            sample_id, dataset, _SPLITS / f"{dataset}_{num_slices}.json"
        )
        doc_ids[source_task].append(doc_id)

    visual_tokens = (
        EXPECTED_TOKENS[dataset] if slice_id is None else split.visual_tokens[slice_id]
    )
    return HardDevPlan(
        mode=mode,
        task=task,
        dataset=dataset,
        num_slices=num_slices,
        slice_id=slice_id,
        sample_ids=sample_ids,
        doc_ids_by_task={key: tuple(value) for key, value in doc_ids.items()},
        task_slice_ids={key: tuple(value) for key, value in task_slices.items()},
        visual_tokens=visual_tokens,
        artifact_sha256=split.artifact_sha256,
    )


def evaluation_task_specs(plan: HardDevPlan) -> list[str | dict[str, object]]:
    """Return native task specs, pruning empty MVBench leaves for this run."""
    if plan.task != "mvbench":
        return [plan.task]
    leaves = list(plan.doc_ids_by_task)
    if not leaves:
        raise RuntimeError("hard-dev MVBench plan has no nonempty leaf tasks")
    return [{"group": "mvbench", "task": leaves}]
