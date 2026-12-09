# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Small completion contract for the fixed M6.3.6 hard-dev benchmark."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION: str = "m636-benchmark-completion-v2"
HARD_DEV_MODE: str = "v2-900"


@dataclass(frozen=True)
class ResultArtifact:
    """One raw hard-dev result bound by the completion.

    Attributes:
        path (str): Safe path relative to the epoch output directory.
        sha256 (str): Exact result-file digest.
    """

    path: str
    sha256: str


@dataclass(frozen=True)
class BenchmarkCompletion:
    """Identity of one completed newly-best benchmark.

    Attributes:
        epoch (int): Selected one-based epoch.
        run_plan_sha256 (str): M6.3.4 training identity.
        validation_result_sha256 (str): Exact M6.3.5 result bytes.
        checkpoint_model_sha256 (str): Exact selected checkpoint weights.
        benchmark_plan_sha256 (str): Frozen hard-dev benchmark protocol.
        benchmark_source_manifest_sha256 (str): Source that ran hard-dev.
        hard_dev (str): Fixed development-only benchmark population.
        results (tuple[ResultArtifact, ...]): Authenticated raw result files.
    """

    epoch: int
    run_plan_sha256: str
    validation_result_sha256: str
    checkpoint_model_sha256: str
    benchmark_plan_sha256: str
    benchmark_source_manifest_sha256: str
    hard_dev: str
    results: tuple[ResultArtifact, ...]


def file_sha256(path: Path) -> str:
    """Hash one benchmark result file.

    Args:
        path (Path): Result file.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    digest: hashlib._Hash = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def load_completion(path: Path) -> BenchmarkCompletion:
    """Load the identity fields needed for exact-once watching.

    Args:
        path (Path): Benchmark completion JSON.

    Returns:
        BenchmarkCompletion: Parsed identity.

    Raises:
        ValueError: Required identity fields are malformed.
    """
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported M6.3.6 benchmark completion")
    try:
        results_raw: object = raw["results"]
        if not isinstance(results_raw, list) or not results_raw:
            raise ValueError("benchmark completion has no raw results")
        results: tuple[ResultArtifact, ...] = tuple(
            ResultArtifact(path=str(item["path"]), sha256=str(item["sha256"]))
            for item in results_raw
            if isinstance(item, dict)
        )
        if len(results) != len(results_raw):
            raise ValueError("benchmark result inventory is malformed")
        completion: BenchmarkCompletion = BenchmarkCompletion(
            epoch=int(raw["epoch"]),
            run_plan_sha256=str(raw["run_plan_sha256"]),
            validation_result_sha256=str(raw["validation_result_sha256"]),
            checkpoint_model_sha256=str(raw["checkpoint_model_sha256"]),
            benchmark_plan_sha256=str(raw["benchmark_plan_sha256"]),
            benchmark_source_manifest_sha256=str(
                raw["benchmark_source_manifest_sha256"]
            ),
            hard_dev=str(raw["hard_dev"]),
            results=results,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("benchmark completion fields are invalid") from error
    if (
        completion.epoch <= 0
        or completion.hard_dev != HARD_DEV_MODE
        or any(
            len(digest) != 64 or set(digest) - set("0123456789abcdef")
            for digest in (
                completion.run_plan_sha256,
                completion.validation_result_sha256,
                completion.checkpoint_model_sha256,
                completion.benchmark_plan_sha256,
                completion.benchmark_source_manifest_sha256,
            )
        )
    ):
        raise ValueError("benchmark completion identities are invalid")
    root: Path = path.parent.resolve()
    seen: set[str] = set()
    for artifact in completion.results:
        relative: Path = Path(artifact.path)
        result_path: Path = (root / relative).resolve()
        try:
            result_path.relative_to(root)
        except ValueError as error:
            raise ValueError("benchmark result escapes its output directory") from error
        if (
            relative.is_absolute()
            or artifact.path in seen
            or artifact.path == path.name
            or len(artifact.sha256) != 64
            or set(artifact.sha256) - set("0123456789abcdef")
            or not result_path.is_file()
            or file_sha256(result_path) != artifact.sha256
        ):
            raise ValueError("benchmark result identity differs")
        seen.add(artifact.path)
    return completion
