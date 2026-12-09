# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Publish and authenticate the exact M4.0 corpus-v5 native two-view roster."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
M41_ROOT: Path = REPO_ROOT / "exprs" / "M4.1_pruner_pretrain"
M491_ROOT: Path = REPO_ROOT / "exprs" / "M4.9.1_model_designs"
if str(M41_ROOT) not in sys.path:
    sys.path.insert(0, str(M41_ROOT))
if str(M491_ROOT) not in sys.path:
    sys.path.insert(0, str(M491_ROOT))

from m41.config import (  # noqa: E402
    BackboneRoute,
    M40_NATIVE_MULTISCALE_SCHEMA_VERSION,
    NativeDataMode,
)
from m41.data import (  # noqa: E402
    ArrowRouteDataset,
    CorpusManifest,
    load_corpus_manifest,
    load_route_table,
)
from m491.artifact import (  # noqa: E402
    file_sha256,
    load_authenticated_json,
    publish_json,
)

ROSTER_SCHEMA_VERSION: str = "m4.9.2-training-roster-v1"
SPLITS: tuple[str, str] = ("train", "val")
VIEW_KINDS: tuple[str, str] = ("naflex_downscale", "naflex_no_downscale")


def _audit_split(
    table: pa.Table, split: str
) -> tuple[dict[str, int], dict[str, object]]:
    """Validate and summarize one roster with set-oriented DuckDB queries.

    Args:
        table (pa.Table): Joined two-view roster split.
        split (str): Train applies repeat counts; validation applies unit weight.

    Returns:
        tuple[dict[str, int], dict[str, object]]: Cardinalities and normalized mass.

    Raises:
        RuntimeError: IDs, view coverage, geometry, or labels violate the contract.
    """
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    connection.register("roster", table)
    invalid: tuple[int, int, int, int, int, int] = cast(
        tuple[int, int, int, int, int, int],
        connection.execute(
            """
            WITH per_base AS (
                SELECT base_example_id, count(*) AS rows,
                       count(DISTINCT view_kind) AS views,
                       count(*) FILTER (WHERE view_kind = ?) AS downscale,
                       count(*) FILTER (WHERE view_kind = ?) AS no_downscale
                FROM roster GROUP BY base_example_id
            )
            SELECT
                (SELECT count(*) - count(DISTINCT sample_id) FROM roster),
                (SELECT count(*) FROM roster
                 WHERE view_kind NOT IN (?, ?)),
                (SELECT count(*) FROM per_base
                 WHERE rows != 2 OR views != 2
                    OR downscale != 1 OR no_downscale != 1),
                (SELECT count(*) FROM roster
                 WHERE grid_height <= 0 OR grid_width <= 0
                    OR positive_cells < 0
                    OR positive_cells > grid_height * grid_width
                    OR list_count(labels) != grid_height * grid_width
                    OR list_sum(list_transform(labels, item -> item::INTEGER))
                       != positive_cells
                    OR repeat_count <= 0),
                (SELECT count(*) FROM (
                    SELECT vision_view_id FROM roster
                    GROUP BY vision_view_id
                    HAVING count(DISTINCT physical_id) != 1
                        OR count(DISTINCT view_kind) != 1
                )),
                (SELECT count(*) FROM roster
                 WHERE sample_id IS NULL OR base_example_id IS NULL
                    OR vision_view_id IS NULL OR physical_id IS NULL
                    OR view_kind IS NULL OR labels IS NULL
                    OR grid_height IS NULL OR grid_width IS NULL
                    OR positive_cells IS NULL OR repeat_count IS NULL)
            """,
            [*VIEW_KINDS, *VIEW_KINDS],
        ).fetchone(),
    )
    if any(invalid):
        connection.close()
        raise RuntimeError(
            f"corpus-v5 {split} roster invariant counts differ: {invalid}"
        )
    repeat_expression: str = "repeat_count" if split == "train" else "1"
    mass_rows: list[tuple[str, int, float, float]] = cast(
        list[tuple[str, int, float, float]],
        connection.execute(f"""
            SELECT view_kind, count(*) AS rows,
                   sum(({repeat_expression})::DOUBLE * positive_cells::DOUBLE
                       / (grid_height::DOUBLE * grid_width::DOUBLE)) AS positive,
                   sum(({repeat_expression})::DOUBLE
                       * ((grid_height::DOUBLE * grid_width::DOUBLE)
                          - positive_cells::DOUBLE)
                       / (grid_height::DOUBLE * grid_width::DOUBLE)) AS negative
            FROM roster GROUP BY view_kind ORDER BY view_kind
            """).fetchall(),
    )
    count_row: tuple[int, int, int, int] = cast(
        tuple[int, int, int, int],
        connection.execute("""SELECT count(DISTINCT base_example_id), count(*),
                      count(DISTINCT physical_id), count(DISTINCT vision_view_id)
               FROM roster""").fetchone(),
    )
    connection.close()
    positive_total: float = sum(row[2] for row in mass_rows)
    negative_total: float = sum(row[3] for row in mass_rows)
    if positive_total <= 0.0 or negative_total <= 0.0:
        raise RuntimeError(
            f"corpus-v5 {split} requires positive class mass on both sides"
        )
    class_mass: dict[str, object] = {
        row[0]: {"rows": row[1], "positive": row[2], "negative": row[3]}
        for row in mass_rows
    }
    class_mass["total"] = {
        "positive": positive_total,
        "negative": negative_total,
        "pos_weight": negative_total / positive_total,
        "normalization": "per_sample_valid_patch_fraction",
        "repeat_policy": "train_repeat_count_val_one",
    }
    counts: dict[str, int] = dict(
        zip(
            ("prompts", "rows", "physical_images", "vision_views"),
            count_row,
            strict=True,
        )
    )
    return counts, class_mass


def _assert_disjoint_physical(train: pa.Table, val: pa.Table) -> None:
    """Reject any source image shared by train and validation.

    Args:
        train (pa.Table): Audited training roster.
        val (pa.Table): Audited validation roster.

    Returns:
        None.

    Raises:
        RuntimeError: At least one physical image occurs in both splits.
    """
    connection: duckdb.DuckDBPyConnection = duckdb.connect()
    connection.register("train_roster", train)
    connection.register("val_roster", val)
    overlap_row: tuple[int] = cast(
        tuple[int],
        connection.execute("""SELECT count(*) FROM (
                   SELECT DISTINCT physical_id FROM train_roster
                   INTERSECT
                   SELECT DISTINCT physical_id FROM val_roster
               )""").fetchone(),
    )
    connection.close()
    if overlap_row[0]:
        raise RuntimeError(
            f"corpus-v5 train/val physical overlap is nonzero: {overlap_row[0]}"
        )


@dataclass(frozen=True, slots=True)
class TrainingRoster:
    """Authenticated M4.9 two-view roster.

    Attributes:
        root (Path): Published artifact root.
        manifest (dict[str, object]): Canonical manifest.
        manifest_file_sha256 (str): Exact manifest-file digest.
        semantic_sha256 (str): Self-digest over manifest semantics.
    """

    root: Path
    manifest: dict[str, object]
    manifest_file_sha256: str
    semantic_sha256: str

    @property
    def pos_weight(self) -> float:
        """Return authenticated train sample-normalized BCE positive weight.

        Returns:
            float: Train negative mass divided by train positive mass.

        Raises:
            RuntimeError: The authenticated manifest lacks a valid weight.
        """
        raw_mass: object = self.manifest.get("class_mass")
        if not isinstance(raw_mass, dict):
            raise RuntimeError("roster class-mass inventory is malformed")
        train: object = raw_mass.get("train")
        if not isinstance(train, dict):
            raise RuntimeError("roster train class mass is malformed")
        total: object = train.get("total")
        if not isinstance(total, dict):
            raise RuntimeError("roster train total class mass is malformed")
        value: object = total.get("pos_weight")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            raise RuntimeError("roster train positive weight is invalid")
        return float(value)

    def table(self, split: str) -> pa.Table:
        """Read one authenticated split table.

        Args:
            split (str): ``train`` or ``val``.

        Returns:
            pa.Table: Stable sample-ID-ordered M4.1-compatible rows.

        Raises:
            ValueError: The split is unsupported.
        """
        if split not in SPLITS:
            raise ValueError("roster split must be train or val")
        return pq.read_table(self.root / f"{split}.parquet")


def build_roster(corpus_root: Path, output_root: Path) -> TrainingRoster:
    """Materialize the exact corpus-v5 ``both`` selection as two immutable files.

    Args:
        corpus_root (Path): Published M4.0 corpus-v5 root.
        output_root (Path): New immutable roster directory.

    Returns:
        TrainingRoster: Authenticated published or exactly reused artifact.

    Raises:
        RuntimeError: Corpus identity, view coverage, or existing output differs.
    """
    corpus: CorpusManifest = load_corpus_manifest(
        corpus_root,
        verify_files=True,
        required_schema=M40_NATIVE_MULTISCALE_SCHEMA_VERSION,
    )
    output_root = output_root.resolve()
    if output_root.exists() or output_root.is_symlink():
        observed: TrainingRoster = load_roster(output_root)
        expected_corpus: dict[str, object] = {
            "root": str(corpus.root.resolve()),
            "manifest_sha256": corpus.digest,
            "schema_version": corpus.schema_version,
        }
        if observed.manifest.get("corpus") != expected_corpus:
            raise RuntimeError("existing M4.9.2 roster binds a different corpus")
        return observed
    parent: Path = output_root.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging: Path = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.", dir=parent))
    try:
        files: dict[str, object] = {}
        counts: dict[str, object] = {}
        class_mass: dict[str, object] = {}
        split_tables: dict[str, pa.Table] = {}
        for split in SPLITS:
            table: pa.Table = load_route_table(
                corpus,
                route=BackboneRoute.NAFLEX,
                split=split,
                native_data_mode=NativeDataMode.BOTH,
            )
            split_tables[split] = table
            split_counts: dict[str, int]
            split_mass: dict[str, object]
            split_counts, split_mass = _audit_split(table, split)
            destination: Path = staging / f"{split}.parquet"
            pq.write_table(
                table, destination, compression="zstd", write_statistics=True
            )
            files[destination.name] = {
                "sha256": file_sha256(destination),
                "bytes": destination.stat().st_size,
                "rows": table.num_rows,
            }
            counts[split] = split_counts
            class_mass[split] = split_mass
        _assert_disjoint_physical(split_tables["train"], split_tables["val"])
        manifest: dict[str, object] = {
            "schema_version": ROSTER_SCHEMA_VERSION,
            "corpus": {
                "root": str(corpus.root.resolve()),
                "manifest_sha256": corpus.digest,
                "schema_version": corpus.schema_version,
            },
            "selection": {
                "route": "naflex",
                "native_data_mode": "both",
                "view_kinds": list(VIEW_KINDS),
                "order": "sample_id_ascending",
            },
            "counts": counts,
            "class_mass": class_mass,
            "files": files,
        }
        published: dict[str, object] = publish_json(staging / "manifest.json", manifest)
        if output_root.exists() or output_root.is_symlink():
            observed: TrainingRoster = load_roster(output_root)
            if observed.semantic_sha256 != published["sha256"]:
                raise RuntimeError("existing M4.9.2 roster differs")
            return observed
        os.replace(staging, output_root)
        return load_roster(output_root)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def load_roster(
    root: Path,
    *,
    expected_manifest_file_sha256: str | None = None,
    expected_semantic_sha256: str | None = None,
) -> TrainingRoster:
    """Authenticate an immutable roster and both split files.

    Args:
        root (Path): Roster root.
        expected_manifest_file_sha256 (str | None): Optional exact file pin.
        expected_semantic_sha256 (str | None): Optional semantic pin.

    Returns:
        TrainingRoster: Validated artifact handle.

    Raises:
        RuntimeError: Schema, self-digest, file digest, or row count differs.
    """
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError("roster root is not a real directory")
    path: Path = root / "manifest.json"
    file_digest: str = file_sha256(path)
    if (
        expected_manifest_file_sha256 is not None
        and file_digest != expected_manifest_file_sha256
    ):
        raise RuntimeError("roster manifest file digest differs")
    try:
        manifest: dict[str, object] = load_authenticated_json(path)
    except ValueError as error:
        raise RuntimeError("roster manifest identity differs") from error
    semantic: object = manifest.get("sha256")
    if (
        manifest.get("schema_version") != ROSTER_SCHEMA_VERSION
        or not isinstance(semantic, str)
        or (
            expected_semantic_sha256 is not None
            and semantic != expected_semantic_sha256
        )
    ):
        raise RuntimeError("roster manifest identity differs")
    raw_files: object = manifest.get("files")
    if not isinstance(raw_files, dict):
        raise RuntimeError("roster file inventory is malformed")
    for split in SPLITS:
        entry: object = raw_files.get(f"{split}.parquet")
        if not isinstance(entry, dict):
            raise RuntimeError(f"roster lacks {split} inventory")
        file_path: Path = root / f"{split}.parquet"
        if file_path.is_symlink() or file_sha256(file_path) != entry.get("sha256"):
            raise RuntimeError(f"roster {split} digest differs")
        metadata: pq.FileMetaData = pq.read_metadata(file_path)
        if metadata.num_rows != entry.get("rows"):
            raise RuntimeError(f"roster {split} row count differs")
    return TrainingRoster(root.resolve(), manifest, file_digest, semantic)


def open_dataset(roster: TrainingRoster, split: str) -> ArrowRouteDataset:
    """Open one roster split through M4.1's established lazy-repeat dataset.

    Args:
        roster (TrainingRoster): Authenticated two-view roster.
        split (str): ``train`` or ``val``.

    Returns:
        ArrowRouteDataset: Training-kernel-compatible dataset.
    """
    return ArrowRouteDataset(roster.table(split), split=split)
