# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Parse LLaVA annotations and benchmark exclusions into Arrow tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa

REPO_ROOT: Path = Path(__file__).resolve().parents[4]
M34_EXPERIMENT_DIR: Path = REPO_ROOT / "exprs" / "M3.4_leakage_audit"
if str(M34_EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(M34_EXPERIMENT_DIR))

from m34.normalize import Namespace, normalize_llava, VideoId  # noqa: E402
from stove.datasets.llava_video_178k import (  # noqa: E402
    FirstTurn,
    parse_first_turn,
    question_stem,
)

from m720.source.identity import (  # noqa: E402
    file_identity,
    InputIdentity,
    json_object,
    JsonObject,
    nonempty_text,
)


def load_annotation_table(
    llava_root: Path,
) -> tuple[pa.Table, tuple[InputIdentity, ...]]:
    """Parse all first-turn MCQA annotations into one Arrow table.

    Args:
        llava_root (Path): Dataset extraction root.

    Returns:
        tuple[pa.Table, tuple[InputIdentity, ...]]: Context rows and file IDs.

    Raises:
        FileNotFoundError: If no MCQA annotations exist.
        ValueError: If source records or canonical identities are invalid.
    """
    paths: list[Path] = sorted(llava_root.glob("*/*_mc_*.json"))
    if not paths:
        raise FileNotFoundError(f"no */*_mc_*.json files under {llava_root}")
    rows: list[JsonObject] = []
    identities: list[InputIdentity] = []
    sample_ids: set[str] = set()
    for path in paths:
        relative_path: str = path.relative_to(llava_root).as_posix()
        source_subset: str = path.parent.name
        decoded: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(decoded, list):
            raise ValueError(f"{relative_path}: annotation root must be a list")
        records: list[object] = decoded
        identities.append(file_identity(path, relative_path, len(records)))
        for record_index, record_value in enumerate(records):
            context: str = f"{relative_path}: record {record_index}"
            record: JsonObject = json_object(record_value, context)
            record_id: str = nonempty_text(record.get("id"), f"{context}.id")
            video_path: str = nonempty_text(record.get("video"), f"{context}.video")
            source_category: str = nonempty_text(
                record.get("data_source"), f"{context}.data_source"
            )
            first_turn: FirstTurn = parse_first_turn(record.get("conversations"))
            video_id: VideoId = normalize_llava(video_path)
            if video_id.namespace is Namespace.OPAQUE:
                raise ValueError(f"{context}: opaque physical video identity")
            sample_id: str = f"{source_subset}-{record_id}-{record_index:05d}-00"
            if sample_id in sample_ids:
                raise ValueError(f"duplicate canonical sample_id: {sample_id}")
            sample_ids.add(sample_id)
            video_key: str = (
                video_path if video_path.startswith("media/") else f"media/{video_path}"
            )
            rows.append(
                {
                    "sample_id": sample_id,
                    "record_id": record_id,
                    "source_subset": source_subset,
                    "source_file": relative_path,
                    "source_file_sha256": identities[-1].sha256,
                    "source_record_index": record_index,
                    "video_path": video_path,
                    "video_key": video_key,
                    "physical_video_namespace": video_id.namespace.value,
                    "physical_video_key": video_id.key,
                    "question": first_turn.question,
                    "choice_labels": list(first_turn.choices),
                    "choice_texts": list(first_turn.choices.values()),
                    "gold": first_turn.gold,
                    "source_category": source_category,
                    "route_question": question_stem(first_turn.question),
                }
            )
    table: pa.Table = pa.Table.from_pylist(rows)
    return table, tuple(identities)


def load_exclusion_table(
    path: Path,
) -> tuple[pa.Table, InputIdentity, tuple[str, ...], tuple[str, ...]]:
    """Load M3.4 comparable IDs and its opaque-benchmark declaration.

    Args:
        path (Path): M3.4 ``benchmark_video_ids.json``.

    Returns:
        tuple[pa.Table, InputIdentity, tuple[str, ...], tuple[str, ...]]: IDs,
            provenance, declared comparable namespaces, and opaque benchmark
            names.

    Raises:
        ValueError: If the artifact schema or declared count is inconsistent.
    """
    payload: JsonObject = json_object(
        json.loads(path.read_text(encoding="utf-8")), str(path)
    )
    by_namespace_value: object = payload.get("by_namespace")
    if not isinstance(by_namespace_value, dict):
        raise ValueError("benchmark exclusion by_namespace must be an object")
    rows: list[JsonObject] = []
    namespaces: list[str] = []
    for namespace_value, keys_value in by_namespace_value.items():
        namespace: str = nonempty_text(namespace_value, "benchmark namespace")
        namespaces.append(namespace)
        if not isinstance(keys_value, list):
            raise ValueError(f"benchmark namespace {namespace!r} must contain a list")
        for key_value in keys_value:
            key: str = nonempty_text(key_value, f"benchmark {namespace} key")
            rows.append({"namespace": namespace, "key": key})
    unique_ids: set[tuple[str, str]] = {
        (str(row["namespace"]), str(row["key"])) for row in rows
    }
    if len(unique_ids) != len(rows):
        raise ValueError("benchmark exclusion contains duplicate identities")
    declared_count: object = payload.get("n_identities")
    if type(declared_count) is not int or int(declared_count) != len(rows):
        raise ValueError("benchmark exclusion n_identities does not reconcile")
    opaque_value: object = payload.get("opaque_benchmarks")
    if not isinstance(opaque_value, list) or not all(
        isinstance(item, str) and item for item in opaque_value
    ):
        raise ValueError("benchmark opaque_benchmarks must be a string list")
    opaque: tuple[str, ...] = tuple(sorted(str(item) for item in opaque_value))
    schema: pa.Schema = pa.schema([("namespace", pa.string()), ("key", pa.string())])
    table: pa.Table = pa.Table.from_pylist(rows, schema=schema)
    return (
        table,
        file_identity(path, path.name, len(rows)),
        tuple(sorted(namespaces)),
        opaque,
    )


__all__: list[str] = ["load_annotation_table", "load_exclusion_table"]
