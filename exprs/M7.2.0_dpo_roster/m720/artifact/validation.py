# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Validate M7.2.0 roster relations and hash their split assignments."""

from __future__ import annotations

import hashlib
import json
from typing import cast, Protocol

import duckdb

from m720.split import MEMBERSHIP_BANDS

JsonObject = dict[str, object]


class _HashDigest(Protocol):
    """Structural type for incremental SHA-256 objects."""

    def update(self, data: bytes, /) -> None:
        """Add bytes to the digest.

        Args:
            data (bytes): Next byte block.

        Returns:
            None.
        """
        ...

    def hexdigest(self) -> str:
        """Return lowercase hexadecimal output.

        Returns:
            str: Final digest.
        """
        ...


def _scalar_int(connection: duckdb.DuckDBPyConnection, sql: str) -> int:
    """Execute a trusted scalar integer query.

    Args:
        connection (duckdb.DuckDBPyConnection): Active connection.
        sql (str): Query returning one integer.

    Returns:
        int: Scalar value.
    """
    row: tuple[object, ...] | None = connection.execute(sql).fetchone()
    if row is None:
        raise RuntimeError("scalar query returned no row")
    return int(cast(int, row[0]))


def _require_zero(
    connection: duckdb.DuckDBPyConnection, sql: str, message: str
) -> None:
    """Require a validation count to be zero.

    Args:
        connection (duckdb.DuckDBPyConnection): Active connection.
        sql (str): Trusted count query.
        message (str): Failure message.

    Returns:
        None.

    Raises:
        ValueError: If violations are present.
    """
    violations: int = _scalar_int(connection, sql)
    if violations:
        raise ValueError(f"{message}: {violations}")


def schema_contract(
    connection: duckdb.DuckDBPyConnection, relation: str
) -> list[JsonObject]:
    """Describe one DuckDB relation in a stable JSON form.

    Args:
        connection (duckdb.DuckDBPyConnection): Active connection.
        relation (str): Trusted internal relation name.

    Returns:
        list[JsonObject]: Ordered name/type contract. Nullability is omitted
        because Parquet does not preserve DuckDB table constraints.
    """
    rows: list[tuple[object, ...]] = connection.execute(
        f"DESCRIBE {relation}"
    ).fetchall()
    return [{"name": str(row[0]), "type": str(row[1])} for row in rows]


def validate_roster_relation(
    connection: duckdb.DuckDBPyConnection, expected_rows: int
) -> None:
    """Enforce source-aware hard invariants on the roster relation.

    Args:
        connection (duckdb.DuckDBPyConnection): Connection with ``roster`` and
            ``benchmark_exclusions``.
        expected_rows (int): Eligible source context count.

    Returns:
        None.

    Raises:
        ValueError: If a hard invariant fails.
    """
    validate_standalone_roster(connection, expected_rows)
    _require_zero(
        connection,
        """
        SELECT count(*) FROM roster roster_rows
        JOIN benchmark_exclusions excluded
          ON roster_rows.physical_video_namespace = excluded.namespace
         AND roster_rows.physical_video_key = excluded.key
        """,
        "benchmark-excluded videos entered the roster",
    )


def validate_standalone_roster(
    connection: duckdb.DuckDBPyConnection, expected_rows: int
) -> None:
    """Validate invariants requiring only the published Parquet table.

    Args:
        connection (duckdb.DuckDBPyConnection): Connection with ``roster``.
        expected_rows (int): Manifest row count.

    Returns:
        None.

    Raises:
        ValueError: If the table is malformed or internally inconsistent.
    """
    row_count: int = _scalar_int(connection, "SELECT count(*) FROM roster")
    if row_count != expected_rows:
        raise ValueError(
            "roster row count differs from expected population: "
            f"{row_count} != {expected_rows}"
        )
    _require_zero(
        connection,
        "SELECT count(*) - count(DISTINCT sample_id) FROM roster",
        "duplicate roster sample IDs",
    )
    bands_sql: str = ", ".join(f"'{band}'" for band in MEMBERSHIP_BANDS)
    _require_zero(
        connection,
        f"""SELECT count(*) FROM roster
            WHERE membership_band IS NULL
               OR membership_band NOT IN ({bands_sql})""",
        "invalid membership bands",
    )
    _require_zero(
        connection,
        """
        SELECT count(*) FROM (
            SELECT physical_video_namespace, physical_video_key
            FROM roster
            GROUP BY ALL HAVING count(DISTINCT membership_band) != 1
        )
        """,
        "physical videos cross membership bands",
    )
    _require_zero(
        connection,
        """
        SELECT count(*) FROM roster
        WHERE sample_id IS NULL OR sample_id = ''
           OR physical_video_namespace IS NULL
           OR physical_video_namespace = ''
           OR physical_video_key IS NULL OR physical_video_key = ''
           OR question IS NULL OR question = ''
           OR list_count(choice_labels) < 2
           OR list_count(choice_labels) != list_count(choice_texts)
           OR NOT list_contains(choice_labels, gold)
           OR duration_seconds IS NULL OR NOT isfinite(duration_seconds)
           OR duration_seconds <= 0
           OR native_width IS NULL OR native_width <= 0
           OR native_height IS NULL OR native_height <= 0
        """,
        "invalid roster row values",
    )


def assignment_sha256(connection: duckdb.DuckDBPyConnection) -> str:
    """Hash the sorted sample-to-band assignment stream.

    Args:
        connection (duckdb.DuckDBPyConnection): Connection with ``roster``.

    Returns:
        str: Stable assignment digest.
    """
    cursor: duckdb.DuckDBPyConnection = connection.execute(
        "SELECT sample_id, membership_band FROM roster ORDER BY sample_id"
    )
    digest: _HashDigest = hashlib.sha256()
    while True:
        rows: list[tuple[object, ...]] = cursor.fetchmany(10_000)
        if not rows:
            break
        for row in rows:
            line: str = json.dumps(
                [str(row[0]), str(row[1])],
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            digest.update((line + "\n").encode("utf-8"))
    return digest.hexdigest()


__all__: list[str] = [
    "assignment_sha256",
    "schema_contract",
    "validate_roster_relation",
    "validate_standalone_roster",
]
