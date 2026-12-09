# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Deterministically split M7.2.0 by whole physical videos.

The implementation intentionally exposes each operation as a named DuckDB
view.  Seed 0 defines one fixed hash order.  That split is published only when
all five marginal distributions stay within the frozen tolerance; there is no
seed search, optimizer, or joint-stratum scheduler.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import duckdb

from m720.split.balance import (
    BALANCE_AXES,
    BalanceDiagnostic,
    BalanceResidual,
    evaluate_balance,
)

# Exclusive storage bands. Public nested views are derived from these bands.
MEMBERSHIP_BANDS: tuple[str, ...] = (
    "val_s",
    "val_rest",
    "train_s",
    "train_m_rest",
    "train_l_rest",
)
JsonObject = dict[str, object]


@dataclass(frozen=True)
class SplitTargets:
    """Approximate context counts for nested views.

    Attributes:
        validation_s (int): Small validation target.
        validation_all (int): Full validation target.
        train_s (int): Small training target.
        train_m (int): Medium training target.
    """

    validation_s: int = 5_000
    validation_all: int = 20_000
    train_s: int = 20_000
    train_m: int = 100_000

    def __post_init__(self) -> None:
        """Validate target nesting.

        Returns:
            None.

        Raises:
            ValueError: If targets are negative or not nested.
        """
        if min(self.validation_s, self.validation_all, self.train_s, self.train_m) < 0:
            raise ValueError("split targets must be nonnegative")
        if self.validation_s > self.validation_all:
            raise ValueError("validation_s must not exceed validation_all")
        if self.train_s > self.train_m:
            raise ValueError("train_s must not exceed train_m")

    def to_dict(self) -> JsonObject:
        """Return a JSON-compatible target mapping.

        Returns:
            JsonObject: Target counts.
        """
        return {
            "validation_s": self.validation_s,
            "validation_all": self.validation_all,
            "train_s": self.train_s,
            "train_m": self.train_m,
        }


@dataclass(frozen=True)
class SplitPolicy:
    """Frozen deterministic split policy.

    Attributes:
        seed (int): Single seed defining the deterministic video order.
        tolerance (float): Maximum absolute marginal share difference.
        targets (SplitTargets): Approximate context-count targets.
    """

    seed: int = 0
    tolerance: float = 0.02
    targets: SplitTargets = SplitTargets()

    def __post_init__(self) -> None:
        """Validate the fixed seed and tolerance.

        Returns:
            None.

        Raises:
            ValueError: If the policy is invalid.
        """
        if type(self.seed) is not int or self.seed != 0:
            raise ValueError("split seed is frozen at 0")
        if not 0.0 <= self.tolerance <= 1.0:
            raise ValueError("split tolerance must be between zero and one")

    def to_dict(self) -> JsonObject:
        """Return the frozen policy for the artifact manifest.

        Returns:
            JsonObject: JSON-compatible split policy.
        """
        return {
            "algorithm": "m720-whole-video-hash-fixed-seed-v3",
            "seed": self.seed,
            "tolerance": self.tolerance,
            "targets": self.targets.to_dict(),
            "hash_framing": "sha256(json_array([seed, cohort, namespace, key]))",
            "prefix_rule": (
                "nearest context-count prefix; ties choose the lower count, then "
                "the shorter prefix"
            ),
            "balance_reference": "full eligible context population",
            "balance_axes": list(BALANCE_AXES),
            "membership_bands": list(MEMBERSHIP_BANDS),
            "public_views": {
                "val_s": ["val_s"],
                "val_all": ["val_s", "val_rest"],
                "train_s": ["train_s"],
                "train_m": ["train_s", "train_m_rest"],
                "train_l": ["train_s", "train_m_rest", "train_l_rest"],
            },
        }


@dataclass(frozen=True)
class SplitResult:
    """Fixed split and its balance diagnostics.

    Attributes:
        diagnostic (BalanceDiagnostic): Aggregate balance gate result.
        residuals (tuple[BalanceResidual, ...]): Detailed balance diagnostics.
    """

    diagnostic: BalanceDiagnostic
    residuals: tuple[BalanceResidual, ...]


def _scalar_int(connection: duckdb.DuckDBPyConnection, sql: str) -> int:
    """Run a trusted scalar integer query.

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


def _prefix_size(
    connection: duckdb.DuckDBPyConnection,
    ranked_view: str,
    target: int,
) -> int:
    """Choose the nearest whole-video prefix in a ranked view.

    Args:
        connection (duckdb.DuckDBPyConnection): Active connection.
        ranked_view (str): Trusted view with ``video_rank`` and cumulative count.
        target (int): Requested context count.

    Returns:
        int: Number of ranked videos to retain, including zero as a candidate.
    """
    row: tuple[object, ...] | None = connection.execute(
        f"""
        WITH prefix_candidates AS (
            SELECT 0::BIGINT AS prefix_size, 0::BIGINT AS context_count
            UNION ALL
            SELECT video_rank AS prefix_size,
                   cumulative_contexts AS context_count
            FROM {ranked_view}
        )
        SELECT prefix_size
        FROM prefix_candidates
        ORDER BY abs(context_count - ?), context_count, prefix_size
        LIMIT 1
        """,
        [target],
    ).fetchone()
    if row is None:
        raise RuntimeError("prefix query returned no candidate")
    return int(cast(int, row[0]))


def _create_video_groups(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the stable hash function and physical-video groups.

    Args:
        connection (duckdb.DuckDBPyConnection): Connection with eligible contexts.

    Returns:
        None.
    """
    connection.execute("""
        CREATE OR REPLACE TEMP MACRO m720_video_hash(
            seed_value, cohort_value, namespace_value, key_value
        ) AS sha256(to_json([
            seed_value::VARCHAR,
            cohort_value::VARCHAR,
            namespace_value::VARCHAR,
            key_value::VARCHAR
        ]));

        CREATE OR REPLACE TEMP VIEW video_groups AS
        SELECT physical_video_namespace, physical_video_key,
               count(*)::BIGINT AS context_count
        FROM eligible_contexts
        GROUP BY physical_video_namespace, physical_video_key;

        """)


def _materialize_assignments(
    connection: duckdb.DuckDBPyConnection,
    seed: int,
    targets: SplitTargets,
) -> None:
    """Materialize the fixed seed's whole-video assignments.

    Args:
        connection (duckdb.DuckDBPyConnection): Connection with common views.
        seed (int): Seed defining the video order.
        targets (SplitTargets): Approximate context targets.

    Returns:
        None.

    Raises:
        ValueError: If validation consumes every video.
    """
    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW validation_ranked AS
        SELECT *, row_number() OVER (
                   ORDER BY rank_hash,
                            physical_video_namespace, physical_video_key
               )::BIGINT AS video_rank,
               sum(context_count) OVER (
                   ORDER BY rank_hash,
                            physical_video_namespace, physical_video_key
                   ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
               )::BIGINT AS cumulative_contexts
        FROM (
            SELECT *, m720_video_hash(
                       {seed}, 'validation_all',
                       physical_video_namespace, physical_video_key
                   ) AS rank_hash
            FROM video_groups
        );
        """)
    validation_cutoff: int = _prefix_size(
        connection, "validation_ranked", targets.validation_all
    )
    video_count: int = _scalar_int(connection, "SELECT count(*) FROM video_groups")
    if validation_cutoff >= video_count:
        raise ValueError("validation target consumes every physical video")
    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW validation_videos AS
        SELECT physical_video_namespace, physical_video_key, context_count
        FROM validation_ranked
        WHERE video_rank <= {validation_cutoff};

        CREATE OR REPLACE TEMP VIEW validation_s_ranked AS
        SELECT *, row_number() OVER (
                   ORDER BY rank_hash,
                            physical_video_namespace, physical_video_key
               )::BIGINT AS video_rank,
               sum(context_count) OVER (
                   ORDER BY rank_hash,
                            physical_video_namespace, physical_video_key
                   ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
               )::BIGINT AS cumulative_contexts
        FROM (
            SELECT *, m720_video_hash(
                       {seed}, 'validation_s',
                       physical_video_namespace, physical_video_key
                   ) AS rank_hash
            FROM validation_videos
        );
        """)
    validation_s_cutoff: int = _prefix_size(
        connection, "validation_s_ranked", targets.validation_s
    )
    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW training_ranked AS
        SELECT *, row_number() OVER (
                   ORDER BY rank_hash,
                            physical_video_namespace, physical_video_key
               )::BIGINT AS video_rank,
               sum(context_count) OVER (
                   ORDER BY rank_hash,
                            physical_video_namespace, physical_video_key
                   ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
               )::BIGINT AS cumulative_contexts
        FROM (
            SELECT groups.*, m720_video_hash(
                       {seed}, 'training',
                       groups.physical_video_namespace,
                       groups.physical_video_key
                   ) AS rank_hash
            FROM video_groups groups
            LEFT JOIN validation_videos validation USING (
                physical_video_namespace, physical_video_key
            )
            WHERE validation.physical_video_key IS NULL
        );
        """)
    train_s_cutoff: int = _prefix_size(connection, "training_ranked", targets.train_s)
    train_m_cutoff: int = _prefix_size(connection, "training_ranked", targets.train_m)
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE video_assignments AS
        SELECT physical_video_namespace, physical_video_key,
               CASE WHEN video_rank <= {validation_s_cutoff}
                    THEN 'val_s' ELSE 'val_rest' END AS membership_band
        FROM validation_s_ranked
        UNION ALL
        SELECT physical_video_namespace, physical_video_key,
               CASE
                   WHEN video_rank <= {train_s_cutoff} THEN 'train_s'
                   WHEN video_rank <= {train_m_cutoff} THEN 'train_m_rest'
                   ELSE 'train_l_rest'
               END
        FROM training_ranked
        """)


def _create_split_rows(connection: duckdb.DuckDBPyConnection) -> None:
    """Join the fixed video assignments back to eligible contexts.

    Args:
        connection (duckdb.DuckDBPyConnection): Populated connection.

    Returns:
        None.
    """
    connection.execute("""
        CREATE OR REPLACE TEMP VIEW split_rows AS
        SELECT contexts.*, assignments.membership_band
        FROM eligible_contexts contexts
        JOIN video_assignments assignments USING (
            physical_video_namespace, physical_video_key
        );
        """)


def assign_split(
    connection: duckdb.DuckDBPyConnection,
    policy: SplitPolicy = SplitPolicy(),
) -> SplitResult:
    """Build the fixed whole-video split, enforce its gate, and create ``roster``.

    Args:
        connection (duckdb.DuckDBPyConnection): Connection with
            ``eligible_contexts``.
        policy (SplitPolicy): Frozen or fixture-specific policy.

    Returns:
        SplitResult: Fixed seed and diagnostics.

    Raises:
        ValueError: If the fixed split fails the marginal-balance gate.
    """
    _create_video_groups(connection)
    _materialize_assignments(connection, policy.seed, policy.targets)
    _create_split_rows(connection)
    diagnostic: BalanceDiagnostic
    residuals: tuple[BalanceResidual, ...]
    diagnostic, residuals = evaluate_balance(connection, policy.tolerance)
    if not diagnostic.passes:
        raise ValueError(
            f"fixed seed {policy.seed} split fails the marginal-balance gate: "
            f"maximum={diagnostic.max_abs_deviation:.6f}, "
            f"tolerance={policy.tolerance:.6f}, "
            f"view_counts={dict(diagnostic.view_counts)}"
        )
    connection.execute("""
        CREATE OR REPLACE TEMP VIEW roster AS
        SELECT * FROM split_rows
        ORDER BY sample_id
        """)
    return SplitResult(diagnostic, residuals)


__all__: list[str] = [
    "BALANCE_AXES",
    "MEMBERSHIP_BANDS",
    "BalanceResidual",
    "BalanceDiagnostic",
    "SplitPolicy",
    "SplitResult",
    "SplitTargets",
    "assign_split",
]
