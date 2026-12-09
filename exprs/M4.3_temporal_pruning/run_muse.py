# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Classify video questions with Muse using process-local API keys."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import multiprocessing
import os
import random
import sqlite3
import time
import uuid
from dataclasses import dataclass
from multiprocessing.context import SpawnContext
from multiprocessing.process import BaseProcess
from pathlib import Path
from string import Template
from typing import Any, cast, Literal

import httpx
from stove.datasets.llava_video_178k import question_stem

JsonObject = dict[str, Any]

# The paper used Muse Spark 1.3. Set these to a model and API you can access.
MODEL: str = "your-model-name"
BASE_URL: str = "https://your-model-api.example.com/v1"
SCHEMA_VERSION: str = "m43-muse-route-v1"
# The provider can throttle (429) and fail (500/503) in bursts that last
# minutes. With the 300 s cap below, 30 attempts wait out about an hour.
MAX_SAFE_ATTEMPTS: int = 30
# Longest sleep between attempts, in seconds (when no Retry-After is given).
MAX_BACKOFF_SECONDS: float = 300.0
# Statuses worth replaying. A classification is stateless (store=False), so a
# replay has no side effect; at worst a 500 that did run is paid twice, which
# is cheaper than failing the question for this controller attempt.
RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})

CATEGORY_SUBTYPES: dict[str, frozenset[str]] = {
    "timestamp": frozenset({"provided_media_timestamp"}),
    "relative_segment": frozenset({"beginning", "middle", "ending"}),
    "event_relationship": frozenset(
        {"order", "event_anchor", "simultaneity", "cooccurrence"}
    ),
    "other_temporal": frozenset(
        {
            "requested_localization",
            "duration",
            "frequency",
            "change",
            "prediction",
            "persistence",
            "pace",
            "recurrence",
        }
    ),
    "no_temporal": frozenset({"none"}),
}
MODE_HINTS: frozenset[str] = frozenset(
    {"file_timeline", "on_screen_display", "ambiguous"}
)
OUTPUT_KEYS: frozenset[str] = frozenset(
    {"category", "subtype", "evidence", "timestamp_anchors"}
)


@dataclass(frozen=True)
class Sample:
    """One question occurrence routed independently.

    Attributes:
        sample_id (str): Stable input identifier.
        video_key (str): Stable video identity used for process partitioning.
        question (str): Question text; choices and answers are intentionally absent.
    """

    sample_id: str
    video_key: str
    question: str


@dataclass(frozen=True)
class TimestampAnchor:
    """One supplied timestamp expression and its question-only mode hint.

    Attributes:
        text (str): Exact timestamp substring from the question.
        mode_hint (str): File, on-screen, or ambiguous interpretation hint.
    """

    text: str
    mode_hint: str


@dataclass(frozen=True)
class Route:
    """Validated Muse routing result.

    Attributes:
        category (str): Exclusive temporal category.
        subtype (str): Category-compatible operation subtype.
        evidence (tuple[str, ...]): Exact question substrings supporting the route.
        timestamp_anchors (tuple[TimestampAnchor, ...]): Supplied clock expressions.
    """

    category: str
    subtype: str
    evidence: tuple[str, ...]
    timestamp_anchors: tuple[TimestampAnchor, ...]


@dataclass(frozen=True)
class MuseReply:
    """Small auditable projection of one Model API response.

    Attributes:
        response_id (str): Provider response identifier.
        text (str): Output text.
        raw_json (str): Compact full response.
        input_tokens (int): Provider-reported input tokens.
        cached_tokens (int): Cached subset of input tokens.
        output_tokens (int): Output tokens including reasoning.
    """

    response_id: str
    text: str
    raw_json: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class WorkerConfig:
    """Immutable configuration passed to one worker process.

    Attributes:
        output_dir (Path): Experiment artifact directory.
        classify_prompt (str): Exact classification instructions.
        repair_prompt (str): Repair template text.
        prompt_sha256 (str): Combined prompt-bundle digest.
        reasoning_effort (str): Model API reasoning effort.
        base_url (str): Model API endpoint prefix.
    """

    output_dir: Path
    classify_prompt: str
    repair_prompt: str
    prompt_sha256: str
    reasoning_effort: Literal["minimal", "max"]
    base_url: str


class ApiError(RuntimeError):
    """Sanitized Model API failure.

    Attributes:
        status_code (int | None): HTTP status when available.
        retryable (bool): Whether replay is known safe.
    """

    def __init__(self, message: str, status_code: int | None, retryable: bool) -> None:
        """Initialize an API failure.

        Args:
            message (str): Non-secret failure text.
            status_code (int | None): HTTP status.
            retryable (bool): Whether the request is safe to retry.

        Returns:
            None.
        """
        super().__init__(message)
        self.status_code: int | None = status_code
        self.retryable: bool = retryable


class MuseClient:
    """One process-local Model API client bound to one credential."""

    def __init__(self, api_key: str, base_url: str) -> None:
        """Create a no-automatic-retry HTTP client.

        Args:
            api_key (str): LLM bearer credential.
            base_url (str): Model API v1 base URL.

        Returns:
            None.
        """
        if not api_key.startswith("LLM|"):
            raise ValueError("Model API key must use the LLM|... format")
        app_id: str = api_key.split("|", 2)[1]
        self.key_fingerprint: str = sha256_text(app_id)[:16]
        self.base_url: str = base_url.rstrip("/")
        self._client: httpx.Client = httpx.Client(
            headers={"Authorization": f"Bearer {api_key}"},
            follow_redirects=True,
            timeout=httpx.Timeout(300.0, connect=30.0),
        )

    def close(self) -> None:
        """Close HTTP connections.

        Returns:
            None.
        """
        self._client.close()

    def classify(
        self,
        question: str,
        instructions: str,
        effort: Literal["minimal", "max"],
        prompt_cache_key: str,
    ) -> MuseReply:
        """Send one physical classification request with explicit safe retries.

        Args:
            question (str): Question text represented as inert JSON data.
            instructions (str): Exact Markdown prompt text.
            effort (Literal["minimal", "max"]): Reasoning effort.
            prompt_cache_key (str): Stable prompt routing key.

        Returns:
            MuseReply: Completed response projection.

        Raises:
            ApiError: If all safe attempts fail or the result is uncertain.
        """
        body: JsonObject = {
            "model": MODEL,
            "instructions": instructions,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "QUESTION_JSON: "
                            + json.dumps(question, ensure_ascii=False),
                        }
                    ],
                }
            ],
            "reasoning": {"effort": effort},
            "prompt_cache_key": prompt_cache_key,
            "stream": False,
            "store": False,
        }
        for attempt in range(MAX_SAFE_ATTEMPTS):
            try:
                response: httpx.Response = self._client.post(
                    f"{self.base_url}/responses", json=body
                )
            except (
                httpx.ConnectError,
                httpx.ConnectTimeout,
                httpx.PoolTimeout,
            ) as error:
                if attempt + 1 < MAX_SAFE_ATTEMPTS:
                    time.sleep(
                        min(MAX_BACKOFF_SECONDS, 2.0**attempt)
                        + random.uniform(0.0, 1.0)
                    )
                    continue
                raise ApiError(type(error).__name__, None, True) from error
            except httpx.RequestError as error:
                raise ApiError(type(error).__name__, None, False) from error
            if (
                response.status_code in RETRYABLE_HTTP_STATUSES
                and attempt + 1 < MAX_SAFE_ATTEMPTS
            ):
                retry_after_raw: str | None = response.headers.get("retry-after")
                try:
                    retry_after: float = float(retry_after_raw or "")
                except ValueError:
                    retry_after = min(MAX_BACKOFF_SECONDS, 2.0**attempt)
                time.sleep(max(1.0, retry_after) + random.uniform(0.0, 1.0))
                continue
            if response.status_code != 200:
                retryable: bool = response.status_code in RETRYABLE_HTTP_STATUSES
                detail: str = response.text[:300].replace("\n", " ")
                raise ApiError(
                    f"HTTP {response.status_code}: {detail}",
                    response.status_code,
                    retryable,
                )
            return parse_reply(cast(JsonObject, response.json()))
        raise AssertionError("request loop must return or raise")


def compact_json(value: object) -> str:
    """Serialize code-only JSON compactly and deterministically.

    Args:
        value (object): JSON-compatible value.

    Returns:
        str: Compact JSON.
    """
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(value: str) -> str:
    """Hash UTF-8 text.

    Args:
        value (str): Text to hash.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Stream a file into SHA-256.

    Args:
        path (Path): File to hash.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    digest: Any = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def parse_reply(payload: JsonObject) -> MuseReply:
    """Parse a completed Responses API object.

    Args:
        payload (JsonObject): Provider response.

    Returns:
        MuseReply: Stable response projection.

    Raises:
        ApiError: If required response fields are absent.
    """
    if payload.get("status") != "completed":
        raise ApiError(f"response status {payload.get('status')!r}", 200, False)
    texts: list[str] = []
    output: object = payload.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            content: object = item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if isinstance(part, dict) and part.get("type") == "output_text":
                    text: object = part.get("text")
                    if isinstance(text, str):
                        texts.append(text)
    combined: str = "\n".join(texts).strip()
    response_id: object = payload.get("id")
    if not combined or not isinstance(response_id, str) or not response_id:
        raise ApiError("completed response omitted text or id", 200, False)
    usage_raw: object = payload.get("usage")
    usage: JsonObject = usage_raw if isinstance(usage_raw, dict) else {}
    detail_raw: object = usage.get("input_tokens_details")
    detail: JsonObject = detail_raw if isinstance(detail_raw, dict) else {}
    return MuseReply(
        response_id=response_id,
        text=combined,
        raw_json=compact_json(payload),
        input_tokens=int(usage.get("input_tokens") or 0),
        cached_tokens=int(detail.get("cached_tokens") or 0),
        output_tokens=int(usage.get("output_tokens") or 0),
    )


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Build a JSON object while rejecting duplicate keys.

    Args:
        pairs (list[tuple[str, object]]): Parsed key/value pairs.

    Returns:
        dict[str, object]: Object with unique keys.

    Raises:
        ValueError: If a key repeats.
    """
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_route(raw: str, question: str) -> Route:
    """Parse and validate one exact-schema Muse route.

    Args:
        raw (str): Muse output text.
        question (str): Original question used for literal evidence checks.

    Returns:
        Route: Validated route.

    Raises:
        ValueError: If JSON, enums, or evidence violate the contract.
    """
    text: str = raw.strip()
    if text.startswith("```"):
        lines: list[str] = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    start: int = text.find("{")
    end: int = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("missing JSON object")
    payload: object = json.loads(
        text[start : end + 1], object_pairs_hook=_unique_object
    )
    if not isinstance(payload, dict) or set(payload) != OUTPUT_KEYS:
        raise ValueError("output keys differ from the routing schema")
    category: object = payload["category"]
    subtype: object = payload["subtype"]
    if not isinstance(category, str) or category not in CATEGORY_SUBTYPES:
        raise ValueError(f"invalid category: {category!r}")
    if not isinstance(subtype, str) or subtype not in CATEGORY_SUBTYPES[category]:
        raise ValueError(f"invalid subtype: {subtype!r}")
    evidence_raw: object = payload["evidence"]
    if not isinstance(evidence_raw, list) or not all(
        isinstance(item, str) for item in evidence_raw
    ):
        raise ValueError("evidence must be a string array")
    evidence: tuple[str, ...] = tuple(cast(list[str], evidence_raw))
    if category == "no_temporal" and evidence:
        raise ValueError("no_temporal evidence must be empty")
    if category != "no_temporal" and not 1 <= len(evidence) <= 3:
        raise ValueError("temporal evidence must contain one to three spans")
    if len(set(evidence)) != len(evidence) or any(
        not item or item not in question or len(item.split()) > 16 for item in evidence
    ):
        raise ValueError("evidence must be unique short exact substrings")
    anchors_raw: object = payload["timestamp_anchors"]
    if not isinstance(anchors_raw, list):
        raise ValueError("timestamp_anchors must be an array")
    anchors: list[TimestampAnchor] = []
    for item in anchors_raw:
        if not isinstance(item, dict) or set(item) != {"text", "mode_hint"}:
            raise ValueError("timestamp anchor keys are invalid")
        anchor_text: object = item["text"]
        mode_hint: object = item["mode_hint"]
        if (
            not isinstance(anchor_text, str)
            or not anchor_text
            or anchor_text not in question
        ):
            raise ValueError("timestamp anchor must be an exact question substring")
        if not isinstance(mode_hint, str) or mode_hint not in MODE_HINTS:
            raise ValueError("timestamp mode_hint is invalid")
        anchors.append(TimestampAnchor(anchor_text, mode_hint))
    if len({anchor.text for anchor in anchors}) != len(anchors):
        raise ValueError("timestamp anchors must be unique")
    if category == "timestamp" and not anchors:
        raise ValueError("timestamp category requires a supplied timestamp anchor")
    if category == "no_temporal" and anchors:
        raise ValueError("no_temporal cannot contain timestamp anchors")
    return Route(category, subtype, evidence, tuple(anchors))


def load_samples(path: Path) -> list[Sample]:
    """Load the minimal question-routing JSONL contract.

    Args:
        path (Path): Input JSONL path.

    Returns:
        list[Sample]: Validated rows in source order.

    Raises:
        ValueError: If identifiers, questions, or video grouping keys are invalid.
    """
    samples: list[Sample] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            raw: object = json.loads(line)
            if not isinstance(raw, dict):
                raise ValueError(f"line {line_number} must be an object")
            sample_id: object = raw.get("sample_id")
            question: object = raw.get("question")
            if not all(
                isinstance(value, str) and value.strip()
                for value in (sample_id, question)
            ):
                raise ValueError(f"line {line_number} has invalid required strings")
            assert isinstance(sample_id, str)
            assert isinstance(question, str)
            video_key: object = raw.get("video_id", raw.get("video_path", sample_id))
            if not isinstance(video_key, str) or not video_key.strip():
                raise ValueError(f"line {line_number} has an invalid video key")
            if sample_id in seen:
                raise ValueError(f"duplicate sample_id: {sample_id}")
            seen.add(sample_id)
            samples.append(Sample(sample_id, video_key, question_stem(question)))
    if not samples:
        raise ValueError("input contains no samples")
    return samples


def partition_for_video(video_key: str, process_count: int) -> int:
    """Assign all questions for one video to one stable process.

    Args:
        video_key (str): Stable source-video identity.
        process_count (int): Number of worker processes.

    Returns:
        int: Worker index.
    """
    if process_count <= 0:
        raise ValueError("process_count must be positive")
    return int(sha256_text(video_key)[:16], 16) % process_count


def key_index_for_worker(worker_id: int, key_count: int) -> int:
    """Assign API keys to worker processes in round-robin order.

    Args:
        worker_id (int): Stable worker index.
        key_count (int): Number of available keys.

    Returns:
        int: Assigned key index.
    """
    if worker_id < 0 or key_count <= 0:
        raise ValueError("worker_id and key_count are invalid")
    return worker_id % key_count


def configure_logger(path: Path, name: str) -> logging.Logger:
    """Create one file logger without stdout-only progress.

    Args:
        path (Path): Log destination.
        name (str): Logger name.

    Returns:
        logging.Logger: Configured logger.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler: logging.FileHandler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger


def initialize_database(connection: sqlite3.Connection) -> None:
    """Create the per-worker sample-level state table.

    Args:
        connection (sqlite3.Connection): Worker database connection.

    Returns:
        None.
    """
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS labels (
            sample_id TEXT PRIMARY KEY,
            video_key TEXT NOT NULL,
            question TEXT NOT NULL,
            question_sha256 TEXT NOT NULL,
            status TEXT NOT NULL,
            category TEXT,
            subtype TEXT,
            evidence_json TEXT,
            timestamp_anchors_json TEXT,
            raw_responses_json TEXT,
            request_ids_json TEXT,
            attempts INTEGER NOT NULL,
            input_tokens INTEGER NOT NULL,
            cached_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            key_fingerprint TEXT NOT NULL,
            error TEXT,
            updated_at REAL NOT NULL
        )
        """)
    connection.commit()


def existing_success(connection: sqlite3.Connection, sample: Sample) -> bool:
    """Return whether an identical sample already completed successfully.

    Args:
        connection (sqlite3.Connection): Worker database.
        sample (Sample): Current input sample.

    Returns:
        bool: True when the row is safely reusable.

    Raises:
        RuntimeError: If a reused sample identifier changed meaning.
    """
    row: tuple[object, ...] | None = connection.execute(
        "SELECT video_key,question_sha256,status FROM labels WHERE sample_id=?",
        (sample.sample_id,),
    ).fetchone()
    if row is None:
        return False
    expected: tuple[str, str] = (sample.video_key, sha256_text(sample.question))
    if (str(row[0]), str(row[1])) != expected:
        raise RuntimeError(f"sample identity changed: {sample.sample_id}")
    return row[2] == "succeeded"


def mark_running(
    connection: sqlite3.Connection,
    sample: Sample,
    key_fingerprint: str,
) -> None:
    """Start or restart an entire sample from its first request.

    Args:
        connection (sqlite3.Connection): Worker database.
        sample (Sample): Sample to classify.
        key_fingerprint (str): Non-secret assigned-key identity.

    Returns:
        None.
    """
    connection.execute(
        """
        INSERT INTO labels (
            sample_id,video_key,question,question_sha256,status,attempts,
            input_tokens,cached_tokens,output_tokens,key_fingerprint,updated_at
        ) VALUES (?, ?, ?, ?, 'running', 0, 0, 0, 0, ?, ?)
        ON CONFLICT(sample_id) DO UPDATE SET
            status='running',category=NULL,subtype=NULL,evidence_json=NULL,
            timestamp_anchors_json=NULL,raw_responses_json=NULL,
            request_ids_json=NULL,attempts=0,input_tokens=0,cached_tokens=0,
            output_tokens=0,key_fingerprint=excluded.key_fingerprint,error=NULL,
            updated_at=excluded.updated_at
        """,
        (
            sample.sample_id,
            sample.video_key,
            sample.question,
            sha256_text(sample.question),
            key_fingerprint,
            time.time(),
        ),
    )
    connection.commit()


def process_sample(
    connection: sqlite3.Connection,
    client: MuseClient,
    sample: Sample,
    config: WorkerConfig,
) -> bool:
    """Classify one sample, with one schema-repair call when needed.

    Resume deliberately operates only at this sample boundary: a nonterminal
    row is cleared and restarted from the initial request.

    Args:
        connection (sqlite3.Connection): Worker database.
        client (MuseClient): Process-local API client.
        sample (Sample): Question to classify.
        config (WorkerConfig): Immutable prompt and API configuration.

    Returns:
        bool: True on a valid route, False on a terminal sample failure.
    """
    if existing_success(connection, sample):
        return True
    mark_running(connection, sample, client.key_fingerprint)
    raw_responses: list[str] = []
    request_ids: list[str] = []
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    validation_error: str | None = None
    route: Route | None = None
    cache_key: str = f"m43-{config.prompt_sha256[:32]}"
    for attempt in range(2):
        instructions: str = config.classify_prompt
        if attempt == 1:
            assert validation_error is not None
            repair: str = Template(config.repair_prompt).substitute(
                validation_error=validation_error
            )
            instructions = config.classify_prompt + "\n\n" + repair
        try:
            reply: MuseReply = client.classify(
                sample.question,
                instructions,
                config.reasoning_effort,
                cache_key,
            )
        except ApiError as error:
            validation_error = f"api:{error.status_code or type(error).__name__}"
            if error.status_code in {401, 403}:
                raise
            break
        raw_responses.append(reply.raw_json)
        request_ids.append(reply.response_id)
        input_tokens += reply.input_tokens
        cached_tokens += reply.cached_tokens
        output_tokens += reply.output_tokens
        try:
            route = parse_route(reply.text, sample.question)
            validation_error = None
            break
        except (ValueError, json.JSONDecodeError) as error:
            validation_error = str(error)[:300]
    if route is None:
        connection.execute(
            """
            UPDATE labels SET status='failed',raw_responses_json=?,
                request_ids_json=?,attempts=?,input_tokens=?,cached_tokens=?,
                output_tokens=?,error=?,updated_at=? WHERE sample_id=?
            """,
            (
                compact_json(raw_responses),
                compact_json(request_ids),
                len(raw_responses),
                input_tokens,
                cached_tokens,
                output_tokens,
                validation_error or "unknown failure",
                time.time(),
                sample.sample_id,
            ),
        )
        connection.commit()
        return False
    connection.execute(
        """
        UPDATE labels SET status='succeeded',category=?,subtype=?,evidence_json=?,
            timestamp_anchors_json=?,raw_responses_json=?,request_ids_json=?,
            attempts=?,input_tokens=?,cached_tokens=?,output_tokens=?,error=NULL,
            updated_at=? WHERE sample_id=?
        """,
        (
            route.category,
            route.subtype,
            compact_json(route.evidence),
            compact_json(
                [
                    {"text": anchor.text, "mode_hint": anchor.mode_hint}
                    for anchor in route.timestamp_anchors
                ]
            ),
            compact_json(raw_responses),
            compact_json(request_ids),
            len(raw_responses),
            input_tokens,
            cached_tokens,
            output_tokens,
            time.time(),
            sample.sample_id,
        ),
    )
    connection.commit()
    return True


def worker_main(
    worker_id: int,
    api_key: str,
    samples: list[Sample],
    config: WorkerConfig,
) -> None:
    """Run one sequential worker with one fixed API key and SQLite shard.

    Args:
        worker_id (int): Stable worker index.
        api_key (str): Process-local bearer credential.
        samples (list[Sample]): Video-grouped worker shard.
        config (WorkerConfig): Immutable execution configuration.

    Returns:
        None.
    """
    log: logging.Logger = configure_logger(
        config.output_dir / "logs" / f"worker_{worker_id:03d}.log",
        f"m43.worker.{worker_id}",
    )
    db_path: Path = config.output_dir / "workers" / f"worker_{worker_id:03d}.sqlite3"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection: sqlite3.Connection = sqlite3.connect(db_path)
    initialize_database(connection)
    client: MuseClient = MuseClient(api_key, config.base_url)
    try:
        completed: int = 0
        for sample in samples:
            success: bool = process_sample(connection, client, sample, config)
            completed += 1
            if completed % 10 == 0 or completed == len(samples):
                log.info(
                    "progress=%d/%d sample=%s success=%s",
                    completed,
                    len(samples),
                    sample.sample_id,
                    success,
                )
    finally:
        client.close()
        connection.close()


def merge_databases(output_dir: Path, worker_count: int) -> dict[str, int]:
    """Atomically merge worker shards into one read-only-consumer database.

    Args:
        output_dir (Path): Experiment artifact directory.
        worker_count (int): Expected worker shard count.

    Returns:
        dict[str, int]: Status counts in the merged database.
    """
    destination: Path = output_dir / "routes.sqlite3"
    temporary: Path = output_dir / f".routes.{uuid.uuid4().hex}.sqlite3"
    merged: sqlite3.Connection = sqlite3.connect(temporary)
    initialize_database(merged)
    try:
        for worker_id in range(worker_count):
            source_path: Path = (
                output_dir / "workers" / f"worker_{worker_id:03d}.sqlite3"
            )
            if not source_path.is_file():
                raise RuntimeError(f"missing worker database: {source_path}")
            source: sqlite3.Connection = sqlite3.connect(
                f"file:{source_path}?mode=ro", uri=True
            )
            try:
                rows: list[tuple[object, ...]] = list(
                    source.execute("SELECT * FROM labels")
                )
                placeholders: str = ",".join("?" for unused in range(18))
                merged.executemany(f"INSERT INTO labels VALUES ({placeholders})", rows)
            finally:
                source.close()
        merged.commit()
        counts: dict[str, int] = {
            str(status): int(count)
            for status, count in merged.execute(
                "SELECT status,count(*) FROM labels GROUP BY status"
            )
        }
    finally:
        merged.close()
    os.replace(temporary, destination)
    export_routes_jsonl(destination, output_dir / "routes.jsonl")
    return counts


def export_routes_jsonl(database: Path, output: Path) -> None:
    """Atomically export merged SQLite rows for DuckDB report analysis.

    Args:
        database (Path): Merged routes database.
        output (Path): JSONL destination.

    Returns:
        None.
    """
    connection: sqlite3.Connection = sqlite3.connect(
        f"file:{database}?mode=ro", uri=True
    )
    connection.row_factory = sqlite3.Row
    temporary: Path = output.parent / f".{output.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("w", encoding="utf-8") as sink:
            for row in connection.execute("SELECT * FROM labels ORDER BY sample_id"):
                sink.write(compact_json(dict(row)) + "\n")
        os.replace(temporary, output)
    finally:
        connection.close()
        temporary.unlink(missing_ok=True)


def load_keys(path: Path, key_count: int) -> list[str]:
    """Load the first ``key_count`` API keys without logging their values.

    The count is explicit so that extra keys in the credential file are never
    used by accident.

    Args:
        path (Path): One-key-per-line credential file.
        key_count (int): Number of keys to use, taken in file order.

    Returns:
        list[str]: The first ``key_count`` credentials in stable file order.

    Raises:
        ValueError: If no valid keys exist or fewer than ``key_count`` do.
    """
    keys: list[str] = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not keys or any(not key.startswith("LLM|") for key in keys):
        raise ValueError("API key file must contain one or more LLM|... keys")
    if key_count > len(keys):
        raise ValueError(f"requested {key_count} keys but only {len(keys)} exist")
    return keys[:key_count]


def preflight_keys(
    keys: list[str],
    base_url: str,
    prompt: str,
    effort: Literal["minimal", "max"],
    prompt_sha256: str,
) -> None:
    """Verify every configured key can route one trivial question.

    Args:
        keys (list[str]): Credentials in worker-assignment order.
        base_url (str): Model API endpoint prefix.
        prompt (str): Classification prompt.
        effort (Literal["minimal", "max"]): Reasoning effort.
        prompt_sha256 (str): Prompt bundle digest.

    Returns:
        None.

    Raises:
        RuntimeError: If any key lacks access or returns an invalid route.
    """
    question: str = "What color is the car?"
    for index, key in enumerate(keys):
        client: MuseClient = MuseClient(key, base_url)
        try:
            reply: MuseReply = client.classify(
                question,
                prompt,
                effort,
                f"m43-preflight-{prompt_sha256[:24]}",
            )
            route: Route = parse_route(reply.text, question)
            if route.category != "no_temporal":
                raise ValueError("preflight route was not no_temporal")
        except (ApiError, ValueError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"API key index {index} failed Muse capability preflight: {error}"
            ) from error
        finally:
            client.close()


def write_json(path: Path, value: object) -> None:
    """Atomically write compact JSON.

    Args:
        path (Path): Destination path.
        value (object): JSON-compatible value.

    Returns:
        None.
    """
    temporary: Path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    temporary.write_text(compact_json(value) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run(args: argparse.Namespace) -> None:
    """Partition inputs, launch workers, and merge their sample states.

    Args:
        args (argparse.Namespace): Parsed CLI arguments.

    Returns:
        None.

    Raises:
        RuntimeError: If the run contract changes or a worker fails.
    """
    input_path: Path = args.input.resolve()
    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    classify_path: Path = args.classify_prompt.resolve()
    repair_path: Path = args.repair_prompt.resolve()
    classify_prompt: str = classify_path.read_text(encoding="utf-8").strip()
    repair_prompt: str = repair_path.read_text(encoding="utf-8").strip()
    prompt_sha256: str = sha256_text(classify_prompt + "\n---\n" + repair_prompt)
    keys: list[str] = load_keys(args.api_key_file.resolve(), args.key_count)
    lease_path: Path = output_dir / "run.lock"
    with lease_path.open("a+", encoding="utf-8") as lease:
        try:
            fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "another M4.3 runner owns this output directory"
            ) from error
        # The lease covers capability checks, contract publication, worker state,
        # and final exports. This prevents two invocations from racing before
        # either has published run.json.
        preflight_keys(
            keys,
            args.base_url,
            classify_prompt,
            args.reasoning_effort,
            prompt_sha256,
        )
        key_fingerprints: list[str] = [
            sha256_text(key.split("|", 2)[1])[:16] for key in keys
        ]
        contract: JsonObject = {
            "schema_version": SCHEMA_VERSION,
            "model": MODEL,
            "base_url": args.base_url,
            "reasoning_effort": args.reasoning_effort,
            "input_sha256": sha256_file(input_path),
            "prompt_sha256": prompt_sha256,
            "processes": args.processes,
            "key_fingerprints": key_fingerprints,
        }
        contract_path: Path = output_dir / "run.json"
        if contract_path.exists():
            existing: object = json.loads(contract_path.read_text(encoding="utf-8"))
            if existing != contract:
                raise RuntimeError(
                    "existing run contract differs; use a new output directory"
                )
        else:
            write_json(contract_path, contract)
        samples: list[Sample] = load_samples(input_path)
        shards: list[list[Sample]] = [[] for unused in range(args.processes)]
        for sample in samples:
            shards[partition_for_video(sample.video_key, args.processes)].append(sample)
        config: WorkerConfig = WorkerConfig(
            output_dir=output_dir,
            classify_prompt=classify_prompt,
            repair_prompt=repair_prompt,
            prompt_sha256=prompt_sha256,
            reasoning_effort=args.reasoning_effort,
            base_url=args.base_url,
        )
        context: SpawnContext = multiprocessing.get_context("spawn")
        processes: list[BaseProcess] = []
        for worker_id, shard in enumerate(shards):
            process: BaseProcess = context.Process(
                target=worker_main,
                args=(
                    worker_id,
                    keys[key_index_for_worker(worker_id, len(keys))],
                    shard,
                    config,
                ),
                name=f"m43-worker-{worker_id:03d}",
            )
            process.start()
            processes.append(process)
        for process in processes:
            process.join()
        failed_processes: list[str] = [
            process.name for process in processes if process.exitcode != 0
        ]
        if failed_processes:
            raise RuntimeError(f"worker processes failed: {failed_processes}")
        counts: dict[str, int] = merge_databases(output_dir, args.processes)
        write_json(output_dir / "summary.json", counts)
        if counts.get("failed", 0):
            raise RuntimeError(
                f"{counts['failed']} samples failed; rerun to retry them"
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv (list[str] | None): Optional explicit arguments.

    Returns:
        argparse.Namespace: Parsed options.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    prompt_dir: Path = Path(__file__).with_name("prompts")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--api-key-file", type=Path, required=True)
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument(
        "--key-count",
        type=int,
        required=True,
        help="Number of keys to use from the key file, in file order.",
    )
    parser.add_argument(
        "--classify-prompt", type=Path, default=prompt_dir / "classify.md"
    )
    parser.add_argument("--repair-prompt", type=Path, default=prompt_dir / "repair.md")
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument(
        "--reasoning-effort", choices=("minimal", "max"), default="minimal"
    )
    args: argparse.Namespace = parser.parse_args(argv)
    if args.processes <= 0:
        parser.error("--processes must be positive")
    if args.key_count <= 0:
        parser.error("--key-count must be positive")
    return args


def main(argv: list[str] | None = None) -> None:
    """Run the M4.3 Muse router.

    Args:
        argv (list[str] | None): Optional explicit arguments.

    Returns:
        None.
    """
    run(parse_args(argv))


if __name__ == "__main__":
    main()
