# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Persist sample-atomic M6.2 v3 results in process-local SQLite shards."""

from __future__ import annotations

import os
import sqlite3
import time
import uuid
from pathlib import Path
from typing import cast

from .common import compact_json
from .contracts import PipelineResult, Sample
from .inputs import route_json, sample_sha256

# A dedicated filename keeps this pipeline's sample-level state isolated.
DATABASE_NAME: str = "distillation_v3.sqlite3"
# Only complete sample results are reusable across process restarts.
TERMINAL_STATUS: str = "succeeded"


class WorkerStore:
    """Own one process-local SQLite shard with sample-level checkpoints.

    Attributes:
        path (Path): Worker database path.
    """

    def __init__(self, path: Path) -> None:
        """Open and initialize one worker database.

        Args:
            path (Path): SQLite shard path.

        Returns:
            None.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path: Path = path
        self.connection: sqlite3.Connection = sqlite3.connect(path)
        initialize_database(self.connection)

    def close(self) -> None:
        """Close the worker database.

        Returns:
            None.
        """
        self.connection.close()

    def already_succeeded(self, sample: Sample) -> bool:
        """Return whether an identical sample has a reusable terminal result.

        Args:
            sample (Sample): Current sample and route.

        Returns:
            bool: True only for an identical successful row.

        Raises:
            RuntimeError: If a reused sample identifier changed meaning.
        """
        row: tuple[object, ...] | None = self.connection.execute(
            "SELECT input_sha256,status FROM samples WHERE sample_id=?",
            (sample.sample_id,),
        ).fetchone()
        if row is None:
            return False
        expected: str = sample_sha256(sample)
        if str(row[0]) != expected:
            raise RuntimeError(f"sample identity changed: {sample.sample_id}")
        return str(row[1]) == TERMINAL_STATUS

    def mark_running(self, ordinal: int, sample: Sample, key_fingerprint: str) -> None:
        """Start a sample from stage one and clear any failed partial attempt.

        Args:
            ordinal (int): Priority-sorted input position.
            sample (Sample): Sample being processed.
            key_fingerprint (str): Non-secret credential identity.

        Returns:
            None.
        """
        self.connection.execute(
            """
            INSERT INTO samples (
                sample_id,ordinal,video_key,input_sha256,route_json,status,
                key_fingerprint,updated_at
            ) VALUES (?, ?, ?, ?, ?, 'running', ?, ?)
            ON CONFLICT(sample_id) DO UPDATE SET
                ordinal=excluded.ordinal,video_key=excluded.video_key,
                input_sha256=excluded.input_sha256,route_json=excluded.route_json,
                status='running',outcome=NULL,reason=NULL,result_json=NULL,
                key_fingerprint=excluded.key_fingerprint,error=NULL,
                updated_at=excluded.updated_at
            """,
            (
                sample.sample_id,
                ordinal,
                sample.video_key,
                sample_sha256(sample),
                compact_json(route_json(sample.route)),
                key_fingerprint,
                time.time(),
            ),
        )
        self.connection.commit()

    def mark_succeeded(self, sample_id: str, result: PipelineResult) -> None:
        """Atomically publish one complete sample result.

        Args:
            sample_id (str): Source sample identifier.
            result (PipelineResult): Completed pipeline result.

        Returns:
            None.
        """
        self.connection.execute(
            """
            UPDATE samples SET status='succeeded',outcome=?,reason=?,result_json=?,
                error=NULL,updated_at=? WHERE sample_id=?
            """,
            (
                result.outcome,
                result.reason,
                compact_json(result.record),
                time.time(),
                sample_id,
            ),
        )
        self.connection.commit()

    def mark_failed(self, sample_id: str, error: str) -> None:
        """Record a retryable sample-level failure.

        Args:
            sample_id (str): Source sample identifier.
            error (str): Sanitized failure description.

        Returns:
            None.
        """
        self.connection.execute(
            """
            UPDATE samples SET status='failed',outcome=NULL,reason=NULL,
                result_json=NULL,error=?,updated_at=? WHERE sample_id=?
            """,
            (error[:500], time.time(), sample_id),
        )
        self.connection.commit()

    def uploaded_file(self, provider_scope: str, digest: str) -> str | None:
        """Return a live process-local upload cache entry.

        Args:
            provider_scope (str): Endpoint/model/key identity.
            digest (str): Exact media digest.

        Returns:
            str | None: Provider file identifier when reusable.
        """
        row: tuple[object, ...] | None = self.connection.execute(
            "SELECT provider_file_id,expires_at FROM media "
            "WHERE provider_scope=? AND media_sha256=?",
            (provider_scope, digest),
        ).fetchone()
        if row is None:
            return None
        expires_at: float | None = cast(float | None, row[1])
        if expires_at is not None and expires_at <= time.time() + 300.0:
            return None
        return str(row[0])

    def save_upload(
        self,
        provider_scope: str,
        digest: str,
        path: Path,
        file_id: str,
        expires_at: float | None,
    ) -> None:
        """Persist a successful upload for this process and key.

        Args:
            provider_scope (str): Endpoint/model/key identity.
            digest (str): Exact media digest.
            path (Path): Uploaded local path.
            file_id (str): Provider file identifier.
            expires_at (float | None): Provider expiry timestamp.

        Returns:
            None.
        """
        self.connection.execute(
            """
            INSERT INTO media VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(provider_scope,media_sha256) DO UPDATE SET
                local_path=excluded.local_path,
                provider_file_id=excluded.provider_file_id,
                expires_at=excluded.expires_at,updated_at=excluded.updated_at
            """,
            (provider_scope, digest, str(path), file_id, expires_at, time.time()),
        )
        self.connection.commit()

    def uploaded_file_ids(self, provider_scope: str) -> list[str]:
        """List every cached upload for one key, live or not.

        Args:
            provider_scope (str): Endpoint/model/key identity.

        Returns:
            list[str]: Provider file identifiers.
        """
        rows: list[tuple[object, ...]] = self.connection.execute(
            "SELECT provider_file_id FROM media WHERE provider_scope=?",
            (provider_scope,),
        ).fetchall()
        return [str(row[0]) for row in rows]

    def forget_upload(self, provider_scope: str, file_id: str) -> None:
        """Drop a deleted upload so it is never reused.

        Args:
            provider_scope (str): Endpoint/model/key identity.
            file_id (str): Deleted provider file identifier.

        Returns:
            None.
        """
        self.connection.execute(
            "DELETE FROM media WHERE provider_scope=? AND provider_file_id=?",
            (provider_scope, file_id),
        )
        self.connection.commit()


def initialize_database(connection: sqlite3.Connection) -> None:
    """Create the deliberately small v3 worker schema.

    Args:
        connection (sqlite3.Connection): Worker database connection.

    Returns:
        None.
    """
    connection.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS samples (
            sample_id TEXT PRIMARY KEY,
            ordinal INTEGER NOT NULL,
            video_key TEXT NOT NULL,
            input_sha256 TEXT NOT NULL,
            route_json TEXT NOT NULL,
            status TEXT NOT NULL,
            outcome TEXT,
            reason TEXT,
            result_json TEXT,
            key_fingerprint TEXT NOT NULL,
            error TEXT,
            updated_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS media (
            provider_scope TEXT NOT NULL,
            media_sha256 TEXT NOT NULL,
            local_path TEXT NOT NULL,
            provider_file_id TEXT NOT NULL,
            expires_at REAL,
            updated_at REAL NOT NULL,
            PRIMARY KEY (provider_scope,media_sha256)
        );
        """)
    connection.commit()


def merge_worker_databases(output_dir: Path, process_count: int) -> dict[str, int]:
    """Merge worker shards into the separate v3 database and JSONL export.

    Args:
        output_dir (Path): v3 artifact root.
        process_count (int): Expected shard count.

    Returns:
        dict[str, int]: Sample status counts.
    """
    destination: Path = output_dir / DATABASE_NAME
    temporary: Path = output_dir / f".{DATABASE_NAME}.{uuid.uuid4().hex}.tmp"
    merged: sqlite3.Connection = sqlite3.connect(temporary)
    initialize_database(merged)
    try:
        for worker_id in range(process_count):
            source_path: Path = (
                output_dir / "workers" / f"worker_{worker_id:03d}.sqlite3"
            )
            source: sqlite3.Connection = sqlite3.connect(
                f"file:{source_path}?mode=ro", uri=True
            )
            try:
                sample_rows: list[tuple[object, ...]] = list(
                    source.execute("SELECT * FROM samples")
                )
                media_rows: list[tuple[object, ...]] = list(
                    source.execute("SELECT * FROM media")
                )
                # With a shared work queue (run_v2) a retried sample can sit in
                # two shards: a stale failure in one, a later result in the
                # other. A success wins; otherwise the newest row does.
                merged.executemany(
                    """
                    INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(sample_id) DO UPDATE SET
                        ordinal=excluded.ordinal,video_key=excluded.video_key,
                        input_sha256=excluded.input_sha256,
                        route_json=excluded.route_json,status=excluded.status,
                        outcome=excluded.outcome,reason=excluded.reason,
                        result_json=excluded.result_json,
                        key_fingerprint=excluded.key_fingerprint,
                        error=excluded.error,updated_at=excluded.updated_at
                    WHERE samples.status!='succeeded' AND (
                        excluded.status='succeeded'
                        OR excluded.updated_at>samples.updated_at
                    )
                    """,
                    sample_rows,
                )
                merged.executemany(
                    "INSERT OR REPLACE INTO media VALUES (?,?,?,?,?,?)", media_rows
                )
            finally:
                source.close()
        merged.commit()
        counts: dict[str, int] = {
            str(status): int(count)
            for status, count in merged.execute(
                "SELECT status,count(*) FROM samples GROUP BY status"
            )
        }
        rows: list[tuple[object, ...]] = list(
            merged.execute(
                "SELECT result_json FROM samples WHERE status='succeeded' "
                "ORDER BY ordinal"
            )
        )
    finally:
        merged.close()
    os.replace(temporary, destination)
    output: Path = output_dir / "results_v3.jsonl"
    output_temporary: Path = output_dir / f".{output.name}.{uuid.uuid4().hex}.tmp"
    try:
        with output_temporary.open("w", encoding="utf-8") as sink:
            for row in rows:
                sink.write(str(row[0]) + "\n")
        os.replace(output_temporary, output)
    finally:
        output_temporary.unlink(missing_ok=True)
    return counts
