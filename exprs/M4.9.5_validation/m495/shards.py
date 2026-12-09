# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticated one-GPU validation shards and exact CPU reduction."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

from stove.slurm import atomic_write_text

from .contract import file_sha256, publish_result, ValidationResult

# Identify the authenticated per-job validation manifest format.
SHARD_SCHEMA: str = "m495-validation-shard-v1"


@dataclass(frozen=True)
class ValidationShard:
    """One disjoint one-GPU validation fragment.

    Attributes:
        stage (int): Training stage.
        epoch (int): Candidate epoch.
        shard_id (int): Zero-based shard index.
        num_shards (int): Frozen shard count.
        training_plan_sha256 (str): Exact training plan.
        validation_plan_sha256 (str): Exact validation protocol.
        checkpoint (str): Absolute checkpoint directory.
        checkpoint_marker_sha256 (str): Exact marker bytes.
        policy_sha256 (str): Exact policy bytes.
        validation_source_sha256 (str): Immutable worker source.
        records (str): Absolute per-sample Parquet path.
        records_sha256 (str): Exact Parquet bytes.
        sample_count (int): Fragment row count.
        loss_sum (float): Sum of per-sample weighted BCE losses.
    """

    stage: int
    epoch: int
    shard_id: int
    num_shards: int
    training_plan_sha256: str
    validation_plan_sha256: str
    checkpoint: str
    checkpoint_marker_sha256: str
    policy_sha256: str
    validation_source_sha256: str
    records: str
    records_sha256: str
    sample_count: int
    loss_sum: float


def publish_shard(path: Path, value: ValidationShard) -> None:
    """Publish a create-once shard manifest after authenticating its records.

    Args:
        path (Path): Final shard manifest.
        value (ValidationShard): Complete fragment identity.

    Returns:
        None.

    Raises:
        RuntimeError: An existing manifest differs.
        ValueError: The proposed manifest or records are invalid.
    """
    payload: dict[str, object] = {"schema_version": SHARD_SCHEMA, **asdict(value)}
    text: str = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_text(encoding="utf-8") != text:
            raise RuntimeError("validation shard already differs")
        load_shard(path)
        return
    atomic_write_text(path, text)
    load_shard(path)


def load_shard(path: Path) -> ValidationShard:
    """Authenticate one shard manifest and its Parquet payload.

    Args:
        path (Path): Shard manifest JSON.

    Returns:
        ValidationShard: Parsed shard.

    Raises:
        ValueError: Schema, values, or payload bytes differ.
    """
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != SHARD_SCHEMA:
        raise ValueError("unsupported M4.9.5 shard")
    values: dict[str, object] = dict(raw)
    values.pop("schema_version")
    try:
        shard: ValidationShard = ValidationShard(
            **values  # pyright: ignore[reportArgumentType]
        )
    except TypeError as error:
        raise ValueError("validation shard fields differ") from error
    if (
        shard.stage not in {1, 2, 3}
        or shard.epoch < 0
        or shard.num_shards <= 0
        or not 0 <= shard.shard_id < shard.num_shards
        or shard.sample_count <= 0
        or not math.isfinite(shard.loss_sum)
        or shard.loss_sum < 0.0
        or not Path(shard.checkpoint).is_absolute()
        or any(
            re.fullmatch(r"[0-9a-f]{64}", digest) is None
            for digest in (
                shard.training_plan_sha256,
                shard.validation_plan_sha256,
                shard.checkpoint_marker_sha256,
                shard.policy_sha256,
                shard.validation_source_sha256,
                shard.records_sha256,
            )
        )
    ):
        raise ValueError("validation shard values are invalid")
    records: Path = Path(shard.records)
    if not records.is_absolute() or file_sha256(records) != shard.records_sha256:
        raise ValueError("validation shard records differ")
    return shard


def finalize_shards(
    shard_manifests: tuple[Path, ...],
    *,
    expected_sample_ids: frozenset[str],
    output: Path,
) -> ValidationResult:
    """Reduce disjoint fragments into exact sample-mean BCE and macro AP.

    Macro AP is the mean of defined per-sample AP values, matching M4.1; it is
    never averaged from shard-level APs. The full sample-ID set is authenticated
    before the result becomes visible.

    Args:
        shard_manifests (tuple[Path, ...]): Exactly one manifest per shard.
        expected_sample_ids (frozenset[str]): Frozen validation population.
        output (Path): Final epoch result JSON.

    Returns:
        ValidationResult: Published global result.

    Raises:
        ValueError: Coverage, identities, rows, or metrics differ.
    """
    # Deployment needs only the handoff contracts, not offline-analysis deps.
    import duckdb
    import pyarrow as pa

    shards: tuple[ValidationShard, ...] = tuple(
        load_shard(path) for path in shard_manifests
    )
    if not shards:
        raise ValueError("at least one validation shard is required")
    first: ValidationShard = shards[0]
    identity: tuple[object, ...] = (
        first.stage,
        first.epoch,
        first.num_shards,
        first.training_plan_sha256,
        first.validation_plan_sha256,
        first.checkpoint,
        first.checkpoint_marker_sha256,
        first.policy_sha256,
        first.validation_source_sha256,
    )
    if len(shards) != first.num_shards or {item.shard_id for item in shards} != set(
        range(first.num_shards)
    ):
        raise ValueError("validation shard index coverage differs")
    if any(
        (
            item.stage,
            item.epoch,
            item.num_shards,
            item.training_plan_sha256,
            item.validation_plan_sha256,
            item.checkpoint,
            item.checkpoint_marker_sha256,
            item.policy_sha256,
            item.validation_source_sha256,
        )
        != identity
        for item in shards
    ):
        raise ValueError("validation shards mix identities")
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    paths: list[str] = [item.records for item in shards]
    connection.register(
        "expected_ids", pa.table({"sample_id": sorted(expected_sample_ids)})
    )
    connection.from_parquet(paths).create_view("records")
    columns: set[str] = {
        str(row[0]) for row in connection.execute("DESCRIBE records").fetchall()
    }
    if not {"sample_id", "loss", "average_precision", "positive_count"}.issubset(
        columns
    ):
        raise ValueError("validation records lack required columns")
    invalid_row: tuple[int] = cast(
        tuple[int],
        connection.execute(
            """SELECT count(*) FROM records WHERE NOT isfinite(loss) OR loss < 0
        OR positive_count < 0
        OR (positive_count = 0 AND average_precision IS NOT NULL)
        OR (positive_count > 0 AND (average_precision IS NULL
          OR NOT isfinite(average_precision) OR average_precision < 0
          OR average_precision > 1))"""
        ).fetchone(),
    )
    invalid: int = invalid_row[0]
    if invalid:
        raise ValueError("validation records contain invalid loss/AP rows")
    row: tuple[int, int, int, int] = cast(
        tuple[int, int, int, int],
        connection.execute(
            """SELECT (SELECT count(*) FROM records),
        (SELECT count(DISTINCT sample_id) FROM records),
        (SELECT count(*) FROM expected_ids),
        (SELECT count(*) FROM ((SELECT sample_id FROM records EXCEPT SELECT sample_id FROM expected_ids)
        UNION ALL (SELECT sample_id FROM expected_ids EXCEPT SELECT sample_id FROM records)))"""
        ).fetchone(),
    )
    if row[0] != row[1] or row[1] != row[2] or row[3] != 0:
        raise ValueError("validation sample coverage differs")
    for item in shards:
        shard_row: tuple[int, float] = cast(
            tuple[int, float],
            connection.execute(
                "SELECT count(*), sum(loss) FROM read_parquet($path)",
                {"path": item.records},
            ).fetchone(),
        )
        # Workers sum FP32 batches; DuckDB sums persisted scalar losses in FP64.
        if shard_row[0] != item.sample_count or not math.isclose(
            float(shard_row[1]), item.loss_sum, rel_tol=1e-6, abs_tol=1e-10
        ):
            raise ValueError("validation shard row counts/loss sum differ")
    aggregate: tuple[int, float, float | None] = cast(
        tuple[int, float, float | None],
        connection.execute(
            "SELECT count(*), sum(loss), avg(average_precision) FROM records"
        ).fetchone(),
    )
    if aggregate[2] is None:
        raise ValueError("validation macro AP is undefined")
    sample_count: int = int(aggregate[0])
    loss_sum: float = float(aggregate[1])
    macro_ap: float = float(aggregate[2])
    result: ValidationResult = ValidationResult(
        stage=first.stage,
        epoch=first.epoch,
        training_plan_sha256=first.training_plan_sha256,
        validation_plan_sha256=first.validation_plan_sha256,
        checkpoint=first.checkpoint,
        checkpoint_marker_sha256=first.checkpoint_marker_sha256,
        policy_sha256=first.policy_sha256,
        validation_source_sha256=first.validation_source_sha256,
        sample_count=sample_count,
        validation_loss=loss_sum / sample_count,
        macro_ap=macro_ap,
    )
    publish_result(output, result)
    return result
