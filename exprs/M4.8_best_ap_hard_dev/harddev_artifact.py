# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticate M4.8 hard-dev slice results and atomic success markers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from eval.hard_dev import load_hard_dev_plan
from stove.slurm import atomic_write_text

# Versioned independently so M4.7 markers cannot authenticate M4.8 outputs.
MARKER_SCHEMA: str = "m4.8-harddev-slice-success-v1"


def canonical_json(value: object) -> str:
    """Serialize a JSON-compatible value canonically.

    Args:
        value (object): JSON-compatible value.

    Returns:
        str: Compact, key-sorted JSON text.
    """
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def file_sha256(path: Path) -> str:
    """Hash one direct regular file.

    Args:
        path (Path): File to authenticate.

    Returns:
        str: Lowercase SHA-256 digest.

    Raises:
        ValueError: The path is a symlink or not a regular file.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected regular result file: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _mapping(value: object, field: str) -> Mapping[str, object]:
    """Narrow a decoded value to a string-keyed JSON object.

    Args:
        value (object): Candidate decoded value.
        field (str): Field name used in diagnostics.

    Returns:
        Mapping[str, object]: Validated mapping.

    Raises:
        ValueError: The value is not a string-keyed object.
    """
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{field} must be a JSON object")
    return cast(Mapping[str, object], value)


def expected_result_files(
    output_dir: Path, *, task: str, slice_id: int, num_slices: int
) -> dict[str, Path]:
    """Derive exact flat leaf-result paths from the frozen hard-dev plan.

    Args:
        output_dir (Path): Flat result directory.
        task (str): Native evaluator task or task group.
        slice_id (int): Zero-based slice index.
        num_slices (int): Frozen split count.

    Returns:
        dict[str, Path]: Concrete leaf-task names to result paths.
    """
    plan = load_hard_dev_plan("v2-900", task, num_slices, slice_id)
    return {
        leaf: output_dir / f"{leaf}_slice_{slice_id}_of_{num_slices}.json"
        for leaf in plan.doc_ids_by_task
    }


def _require_nonblank_response(log: Mapping[str, object], context: str) -> None:
    """Require successful nonblank raw and filtered responses.

    Args:
        log (Mapping[str, object]): One lmms-eval sample log.
        context (str): Sample identity used in diagnostics.

    Returns:
        None.

    Raises:
        ValueError: Responses are malformed, blank, or error-bearing.
    """
    filtered: object = log.get("filtered_resps")
    if (
        not isinstance(filtered, list)
        or len(filtered) != 1
        or not isinstance(filtered[0], str)
        or not filtered[0].strip()
    ):
        raise ValueError(f"{context} has a blank or malformed filtered response")
    raw: object = log.get("resps")
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{context} has no raw response")
    raw_strings: list[str] = []
    for request_index, request in enumerate(raw):
        if (
            not isinstance(request, list)
            or not request
            or any(not isinstance(item, str) for item in request)
        ):
            raise ValueError(f"{context}.resps[{request_index}] is malformed")
        raw_strings.extend(cast(list[str], request))
    if not any(item.strip() for item in raw_strings):
        raise ValueError(f"{context} has a blank raw response")
    for field in ("error", "errors", "exception", "traceback"):
        if log.get(field) not in (None, "", [], {}):
            raise ValueError(f"{context} carries evaluator error field {field}")


def validate_result_file(
    path: Path,
    *,
    task: str,
    leaf: str,
    slice_id: int,
    num_slices: int,
    model_args_sha256: str,
    expected_model: str = "qwen35_multires_m331",
) -> None:
    """Validate result identity, exact membership, and response success.

    Args:
        path (Path): Flat leaf-result path.
        task (str): Native root task or task group.
        leaf (str): Concrete emitted leaf task.
        slice_id (int): Zero-based slice index.
        num_slices (int): Frozen split count.
        model_args_sha256 (str): Expected deployment-argument digest.
        expected_model (str): Exact registered evaluator model name.

    Returns:
        None.

    Raises:
        ValueError: Result bytes cannot be read or their contract differs.
    """
    try:
        payload: Mapping[str, object] = _mapping(
            json.loads(path.read_text(encoding="utf-8")), str(path)
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read hard-dev result: {path}") from error
    plan = load_hard_dev_plan("v2-900", task, num_slices, slice_id)
    logs: object = payload.get("logs")
    if not isinstance(logs, list):
        raise ValueError(f"hard-dev result has no logs list: {path}")
    observed: list[int] = []
    for row_index, row_value in enumerate(logs):
        row: Mapping[str, object] = _mapping(row_value, f"{path}.logs[{row_index}]")
        doc_id: object = row.get("doc_id")
        if isinstance(doc_id, bool) or not isinstance(doc_id, int):
            raise ValueError(f"hard-dev result has invalid doc_id: {path}")
        observed.append(doc_id)
        _require_nonblank_response(row, f"{path}.logs[{row_index}]")
    emitted_args: object = payload.get("model_args")
    identity_matches: bool = (
        payload.get("model") == expected_model
        and isinstance(emitted_args, str)
        and hashlib.sha256(emitted_args.encode("utf-8")).hexdigest()
        == model_args_sha256
        and payload.get("task") == leaf
        and payload.get("slice_id") == slice_id
        and payload.get("num_slices") == num_slices
        and payload.get("hard_dev") == "v2-900"
        and payload.get("hard_dev_plan_sha256") == plan.artifact_sha256
        and payload.get("development_only") is True
    )
    expected: tuple[int, ...] = plan.doc_ids_by_task[leaf]
    if (
        not identity_matches
        or len(observed) != len(set(observed))
        or set(observed) != set(expected)
    ):
        raise ValueError(f"hard-dev result identity or membership differs: {path}")


def _marker_path(output_dir: Path, slice_id: int, num_slices: int) -> Path:
    """Return the canonical marker path for one slice.

    Args:
        output_dir (Path): Flat result directory.
        slice_id (int): Zero-based slice index.
        num_slices (int): Frozen split count.

    Returns:
        Path: Completion-marker path.
    """
    return output_dir / "_success" / f"slice_{slice_id}_of_{num_slices}.json"


def publish_completion(
    output_dir: Path,
    *,
    contract: dict[str, object],
    task: str,
    slice_id: int,
    num_slices: int,
    expected_model: str = "qwen35_multires_m331",
    marker_schema: str = MARKER_SCHEMA,
) -> Path:
    """Validate outputs before atomically publishing a digest-bound marker.

    Args:
        output_dir (Path): Flat result directory.
        contract (dict[str, object]): Slice-independent launch contract.
        task (str): Native root task or task group.
        slice_id (int): Zero-based slice index.
        num_slices (int): Frozen split count.
        expected_model (str): Exact registered evaluator model name.
        marker_schema (str): Exact slice-marker schema.

    Returns:
        Path: Published completion marker.

    Raises:
        ValueError: Contract or outputs differ from the frozen campaign.
    """
    if contract.get("schema_version") != marker_schema:
        raise ValueError("unsupported hard-dev marker contract")
    model_digest: object = contract.get("model_args_sha256")
    if not isinstance(model_digest, str):
        raise ValueError("marker contract lacks model_args_sha256")
    files: dict[str, Path] = expected_result_files(
        output_dir, task=task, slice_id=slice_id, num_slices=num_slices
    )
    for leaf, path in files.items():
        validate_result_file(
            path,
            task=task,
            leaf=leaf,
            slice_id=slice_id,
            num_slices=num_slices,
            model_args_sha256=model_digest,
            expected_model=expected_model,
        )
    plan = load_hard_dev_plan("v2-900", task, num_slices, slice_id)
    payload: dict[str, object] = {
        **contract,
        "slice_id": slice_id,
        "hard_dev_plan_sha256": plan.artifact_sha256,
        "files": {path.name: file_sha256(path) for path in files.values()},
    }
    marker: dict[str, object] = {
        **payload,
        "marker_sha256": hashlib.sha256(
            canonical_json(payload).encode("utf-8")
        ).hexdigest(),
    }
    marker_path: Path = _marker_path(output_dir, slice_id, num_slices)
    if marker_path.exists() or marker_path.is_symlink():
        raise ValueError(f"refusing to overwrite slice completion: {marker_path}")
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(marker_path, canonical_json(marker) + "\n")
    return marker_path


def validate_completion(
    output_dir: Path,
    *,
    contract: dict[str, object],
    task: str,
    slice_id: int,
    num_slices: int,
    expected_model: str = "qwen35_multires_m331",
) -> dict[str, str]:
    """Authenticate a completion marker and every result it binds.

    Args:
        output_dir (Path): Flat result directory.
        contract (dict[str, object]): Exact launch contract.
        task (str): Native root task or task group.
        slice_id (int): Zero-based slice index.
        num_slices (int): Frozen split count.
        expected_model (str): Exact registered evaluator model name.

    Returns:
        dict[str, str]: Result filenames to SHA-256 digests.

    Raises:
        ValueError: Marker identity or any bound result differs.
    """
    marker_path: Path = _marker_path(output_dir, slice_id, num_slices)
    if marker_path.is_symlink() or not marker_path.is_file():
        raise ValueError(f"completion marker must be a regular file: {marker_path}")
    try:
        marker_text: str = marker_path.read_text(encoding="utf-8")
        marker: Mapping[str, object] = _mapping(
            json.loads(marker_text), str(marker_path)
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read completion marker: {marker_path}") from error
    files_value: object = marker.get("files")
    payload: dict[str, object] = {
        key: value for key, value in marker.items() if key != "marker_sha256"
    }
    files: dict[str, Path] = expected_result_files(
        output_dir, task=task, slice_id=slice_id, num_slices=num_slices
    )
    expected_contract: dict[str, object] = {
        **contract,
        "slice_id": slice_id,
        "hard_dev_plan_sha256": load_hard_dev_plan(
            "v2-900", task, num_slices, slice_id
        ).artifact_sha256,
    }
    expected_keys: set[str] = {*expected_contract, "files", "marker_sha256"}
    if (
        marker_text != canonical_json(marker) + "\n"
        or set(marker) != expected_keys
        or any(marker.get(key) != value for key, value in expected_contract.items())
        or not isinstance(files_value, dict)
        or set(files_value) != {path.name for path in files.values()}
        or marker.get("marker_sha256")
        != hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    ):
        raise ValueError(f"completion marker identity differs: {marker_path}")
    recorded_files: dict[object, object] = cast(dict[object, object], files_value)
    model_digest: object = contract.get("model_args_sha256")
    if not isinstance(model_digest, str):
        raise ValueError("marker contract lacks model_args_sha256")
    result: dict[str, str] = {}
    for leaf, result_path in files.items():
        validate_result_file(
            result_path,
            task=task,
            leaf=leaf,
            slice_id=slice_id,
            num_slices=num_slices,
            model_args_sha256=model_digest,
            expected_model=expected_model,
        )
        digest: str = file_sha256(result_path)
        if recorded_files.get(result_path.name) != digest:
            raise ValueError(f"hard-dev result bytes differ: {result_path}")
        result[result_path.name] = digest
    return result
