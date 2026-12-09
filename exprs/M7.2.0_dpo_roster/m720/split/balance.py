# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Audit fixed M7.2.0 split marginals against the eligible population."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import duckdb

# Public nested views whose distributions must pass the balance gate.
PUBLIC_VIEWS: tuple[str, ...] = (
    "val_s",
    "val_all",
    "train_s",
    "train_m",
    "train_l",
)

# Independent question-row marginals audited for every public view.
BALANCE_AXES: tuple[str, ...] = (
    "duration_bucket",
    "resolution_bucket",
    "source_category",
    "muse_category",
    "muse_subtype",
)

JsonObject = dict[str, object]


@dataclass(frozen=True)
class BalanceDiagnostic:
    """Aggregate result of the fixed split's marginal gate.

    Attributes:
        max_abs_deviation (float): Worst marginal share difference.
        passes (bool): Whether every nonempty view meets the tolerance.
        view_counts (tuple[tuple[str, int], ...]): Public-view context counts.
    """

    max_abs_deviation: float
    passes: bool
    view_counts: tuple[tuple[str, int], ...]

    def to_dict(self) -> JsonObject:
        """Return a compact manifest representation.

        Returns:
            JsonObject: Fixed-split diagnostic.
        """
        return {
            "max_abs_deviation": self.max_abs_deviation,
            "passes": self.passes,
            "view_counts": dict(self.view_counts),
        }


@dataclass(frozen=True)
class BalanceResidual:
    """One public-view marginal comparison.

    Attributes:
        public_view (str): Nested public view name.
        axis (str): Balance axis.
        label (str): Label on that axis.
        population_share (float): Share in the eligible population.
        view_share (float): Share in the selected view.
        abs_deviation (float): Absolute difference between shares.
    """

    public_view: str
    axis: str
    label: str
    population_share: float
    view_share: float
    abs_deviation: float

    def to_dict(self) -> JsonObject:
        """Return a JSON-compatible residual.

        Returns:
            JsonObject: Residual fields.
        """
        return {
            "public_view": self.public_view,
            "axis": self.axis,
            "label": self.label,
            "population_share": self.population_share,
            "view_share": self.view_share,
            "abs_deviation": self.abs_deviation,
        }


def _create_balance_views(connection: duckdb.DuckDBPyConnection) -> None:
    """Create readable public-view and marginal-audit relations.

    Args:
        connection (duckdb.DuckDBPyConnection): Connection with
            ``eligible_contexts`` and ``split_rows``.

    Returns:
        None.
    """
    connection.execute("""
        CREATE OR REPLACE TEMP VIEW eligible_marginals AS
        SELECT sample_id, 'duration_bucket' AS axis, duration_bucket AS label
        FROM eligible_contexts
        UNION ALL
        SELECT sample_id, 'resolution_bucket', resolution_bucket
        FROM eligible_contexts
        UNION ALL
        SELECT sample_id, 'source_category', source_category
        FROM eligible_contexts
        UNION ALL
        SELECT sample_id, 'muse_category', muse_category
        FROM eligible_contexts
        UNION ALL
        SELECT sample_id, 'muse_subtype', muse_subtype
        FROM eligible_contexts;

        CREATE OR REPLACE TEMP VIEW public_rows AS
        SELECT sample_id, 'val_s' AS public_view
        FROM split_rows WHERE membership_band = 'val_s'
        UNION ALL
        SELECT sample_id, 'val_all'
        FROM split_rows WHERE membership_band IN ('val_s', 'val_rest')
        UNION ALL
        SELECT sample_id, 'train_s'
        FROM split_rows WHERE membership_band = 'train_s'
        UNION ALL
        SELECT sample_id, 'train_m'
        FROM split_rows
        WHERE membership_band IN ('train_s', 'train_m_rest')
        UNION ALL
        SELECT sample_id, 'train_l'
        FROM split_rows
        WHERE membership_band IN ('train_s', 'train_m_rest', 'train_l_rest');

        CREATE OR REPLACE TEMP VIEW selected_marginals AS
        SELECT selected.public_view, marginals.axis, marginals.label,
               count(*)::BIGINT AS label_count
        FROM public_rows selected
        JOIN eligible_marginals marginals USING (sample_id)
        GROUP BY selected.public_view, marginals.axis, marginals.label;

        CREATE OR REPLACE TEMP VIEW balance_residuals AS
        WITH population AS (
            SELECT axis, label, count(*)::DOUBLE AS label_count
            FROM eligible_marginals
            GROUP BY axis, label
        ), population_size AS (
            SELECT count(*)::DOUBLE AS context_count FROM eligible_contexts
        ), view_sizes AS (
            SELECT public_view, count(*)::DOUBLE AS context_count
            FROM public_rows
            GROUP BY public_view
        )
        SELECT sizes.public_view, population.axis, population.label,
               population.label_count / population_size.context_count
                   AS population_share,
               coalesce(selected.label_count, 0) / sizes.context_count
                   AS view_share,
               abs(
                   coalesce(selected.label_count, 0) / sizes.context_count
                   - population.label_count / population_size.context_count
               ) AS abs_deviation
        FROM view_sizes sizes
        CROSS JOIN population
        CROSS JOIN population_size
        LEFT JOIN selected_marginals selected
          ON selected.public_view = sizes.public_view
         AND selected.axis = population.axis
         AND selected.label = population.label;
        """)


def evaluate_balance(
    connection: duckdb.DuckDBPyConnection,
    tolerance: float,
) -> tuple[BalanceDiagnostic, tuple[BalanceResidual, ...]]:
    """Create the marginal audit and evaluate its frozen gate.

    Args:
        connection (duckdb.DuckDBPyConnection): Connection with split rows.
        tolerance (float): Maximum permitted absolute marginal deviation.

    Returns:
        tuple[BalanceDiagnostic, tuple[BalanceResidual, ...]]: Aggregate gate
        result and stable detailed residuals.

    Raises:
        ValueError: If any required public view is empty.
        RuntimeError: If the aggregate balance query returns no row.
    """
    _create_balance_views(connection)
    maximum_row: tuple[object, ...] | None = connection.execute(
        "SELECT coalesce(max(abs_deviation), 0.0) FROM balance_residuals"
    ).fetchone()
    if maximum_row is None:
        raise RuntimeError("balance query returned no row")
    maximum: float = float(cast(float, maximum_row[0]))

    count_rows: list[tuple[object, ...]] = connection.execute("""
        SELECT public_view, count(*)
        FROM public_rows
        GROUP BY public_view ORDER BY public_view
        """).fetchall()
    counts: dict[str, int] = {str(row[0]): int(cast(int, row[1])) for row in count_rows}
    view_counts: tuple[tuple[str, int], ...] = tuple(
        (view, counts.get(view, 0)) for view in PUBLIC_VIEWS
    )
    empty_views: tuple[str, ...] = tuple(
        view for view, count in view_counts if count == 0
    )
    if empty_views:
        raise ValueError(
            "fixed split has empty public views: " + ", ".join(empty_views)
        )
    diagnostic: BalanceDiagnostic = BalanceDiagnostic(
        max_abs_deviation=maximum,
        passes=maximum <= tolerance + 1e-12,
        view_counts=view_counts,
    )

    rows: list[tuple[object, ...]] = connection.execute("""
        SELECT public_view, axis, label,
               population_share, view_share, abs_deviation
        FROM balance_residuals
        ORDER BY public_view, axis, label
        """).fetchall()
    residuals: tuple[BalanceResidual, ...] = tuple(
        BalanceResidual(
            public_view=str(row[0]),
            axis=str(row[1]),
            label=str(row[2]),
            population_share=float(cast(float, row[3])),
            view_share=float(cast(float, row[4])),
            abs_deviation=float(cast(float, row[5])),
        )
        for row in rows
    )
    return diagnostic, residuals


__all__: list[str] = [
    "BALANCE_AXES",
    "PUBLIC_VIEWS",
    "BalanceDiagnostic",
    "BalanceResidual",
    "evaluate_balance",
]
