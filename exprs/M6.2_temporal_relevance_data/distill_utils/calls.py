# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Perform retried Muse calls and answer-validation voting for M6.2 v3."""

from __future__ import annotations

import contextlib
import logging
import random
import time
from collections.abc import Callable
from multiprocessing.synchronize import Semaphore
from pathlib import Path
from typing import Literal, Protocol, TypeVar

from .common import JsonObject, MODEL, sha256_bytes, VOTES
from .contracts import Client, Sample
from .muse_api import MuseError, MuseReply
from .output_parsing import answer_letter
from .storage import WorkerStore

# Attempts for failures known to be safe to replay (HTTP 408, 429 and 503, any
# 500/502/504 on a model call, and pre-send transport errors). Workers that
# share a key can hit 429 bursts that last minutes; with the jittered backoff
# below this budget waits about an hour.
MAX_SAFE_ATTEMPTS: int = 30
# Attempts for failures after the request was sent (other HTTP 5xx, read
# timeout, dropped connection). The provider may have run the request, so a replay can
# pay for one duplicate call (requests use store=False). That is still cheaper
# than failing the sample and rerunning all of its stages.
MAX_AMBIGUOUS_ATTEMPTS: int = 3
# Attempts for HTTP 401/403. The provider rejects these before running the
# request, so a replay cannot pay twice. One-off 401s (for example right after
# a 429 retry) should not kill a worker while the key keeps working. An auth
# error that persists past this budget is raised, and the worker stops: then
# the key really is revoked.
MAX_AUTH_ATTEMPTS: int = 3
# Longest single backoff sleep in seconds. With a 60 s cap the safe budget ran
# out after ~12 minutes of 429s. Longer sleeps also slow the request rate down
# to what the keys allow. Not part of the run contract.
MAX_BACKOFF_SECONDS: float = 300.0

# Cross-process cap on simultaneous uploads. Over a shared outbound link,
# 100+ parallel uploads each crawl until the server gives up with HTTP 408. run_v2's workers set this at start-up; None means no cap.
UPLOAD_LIMIT: Semaphore | None = None
# A file above this size also needs a BIG_UPLOAD_LIMIT slot. Many large
# uploads at once split the link so thinly that each one times out; a few at
# a time finish in minutes. None (run_v3) means no cap.
BIG_UPLOAD_BYTES: int = 100_000_000
BIG_UPLOAD_LIMIT: Semaphore | None = None

# Propagates to the per-process worker logger configured in run_v3.py.
logger: logging.Logger = logging.getLogger("m62.v3.calls")

T = TypeVar("T")


class CallModelFunction(Protocol):
    """Describe the request function injected into voting helpers."""

    def __call__(
        self,
        *,
        client: Client,
        sample_id: str,
        stage: str,
        candidate: int | None,
        vote: int | None,
        effort: Literal["max", "minimal"],
        prompt: str,
        file_id: str | None,
        media_sha256: str | None,
        calls: list[JsonObject],
    ) -> MuseReply:
        """Issue one model request.

        Args:
            client (Client): Process-local API client.
            sample_id (str): Sample identifier.
            stage (str): Logical stage name.
            candidate (int | None): Proposal number.
            vote (int | None): Vote number.
            effort (Literal["max", "minimal"]): Reasoning effort.
            prompt (str): Exact rendered prompt.
            file_id (str | None): Optional uploaded video.
            media_sha256 (str | None): Exact attached media digest.
            calls (list[JsonObject]): Sample-local audit list.

        Returns:
            MuseReply: Successful provider response.
        """
        raise NotImplementedError


class GetOrUploadFunction(Protocol):
    """Describe the media-upload helper injected into validation gates."""

    def __call__(
        self,
        store: WorkerStore,
        client: Client,
        path: Path,
        digest: str,
    ) -> str:
        """Return a reusable provider file identifier.

        Args:
            store (WorkerStore): Process-local state.
            client (Client): Process-local API client.
            path (Path): Silent MP4 path.
            digest (str): Exact media digest.

        Returns:
            str: Provider file identifier.
        """
        raise NotImplementedError


def with_retries(
    request: Callable[[], T], *, operation: str, replay_ambiguous: bool
) -> T:
    """Run one provider request, retrying failures that are worth replaying.

    Safe, ambiguous, and auth failures have separate budgets, so a long 429
    burst does not use up the few replays allowed for a 5xx or a one-off 401. Each sleep is drawn uniformly
    from zero to the exponential cap ("full jitter") so that workers throttled
    at the same moment do not all retry at the same moment.

    Args:
        request (Callable[[], T]): Zero-argument function issuing the request.
        operation (str): Label for the retry log line.
        replay_ambiguous (bool): Whether 5xx/read-timeout failures are replayed.

    Returns:
        T: The request's successful result.

    Raises:
        MuseError: If the failure is not replayable or its budget is used up.
    """
    safe_failures: int = 0
    ambiguous_failures: int = 0
    auth_failures: int = 0
    while True:
        try:
            return request()
        except MuseError as error:
            if error.retryable and safe_failures + 1 < MAX_SAFE_ATTEMPTS:
                safe_failures += 1
                failures: int = safe_failures
            elif (
                replay_ambiguous
                and error.ambiguous
                and ambiguous_failures + 1 < MAX_AMBIGUOUS_ATTEMPTS
            ):
                ambiguous_failures += 1
                failures = ambiguous_failures
            elif (
                error.status_code in {401, 403}
                and auth_failures + 1 < MAX_AUTH_ATTEMPTS
            ):
                auth_failures += 1
                failures = auth_failures
            else:
                raise
            logger.warning(
                "retry operation=%s status=%s failures=%d error=%s",
                operation,
                error.status_code,
                failures,
                str(error)[:200],
            )
            time.sleep(random.uniform(0.0, min(MAX_BACKOFF_SECONDS, 2.0**failures)))


def upload_in_slot(client: Client, path: Path) -> tuple[str, float | None]:
    """Upload one file inside the configured upload slots.

    A file over ``BIG_UPLOAD_BYTES`` takes a ``BIG_UPLOAD_LIMIT`` slot first,
    then (like every file) an ``UPLOAD_LIMIT`` slot; always in that order, so
    two uploads can never wait on each other's slot.

    Args:
        client (Client): Process-local API client.
        path (Path): Silent MP4 path.

    Returns:
        tuple[str, float | None]: Provider file ID and expiration timestamp.
    """
    big: contextlib.AbstractContextManager[object] = (
        BIG_UPLOAD_LIMIT
        if BIG_UPLOAD_LIMIT is not None and path.stat().st_size > BIG_UPLOAD_BYTES
        else contextlib.nullcontext()
    )
    with big:
        if UPLOAD_LIMIT is None:
            return client.upload(path)
        with UPLOAD_LIMIT:
            return client.upload(path)


def get_or_upload(
    store: WorkerStore,
    client: Client,
    path: Path,
    digest: str,
) -> str:
    """Reuse or upload one process-owned media file.

    Args:
        store (WorkerStore): Process-local state.
        client (Client): Process-local API client.
        path (Path): Silent MP4 path.
        digest (str): Exact media SHA-256.

    Returns:
        str: Provider file identifier.

    Raises:
        MuseError: If upload cannot be completed safely.
    """
    cached: str | None = store.uploaded_file(client.provider_scope, digest)
    if cached is not None:
        return cached
    # An ambiguous upload is not replayed: it may have created a provider file,
    # and a replay would leave that file orphaned.
    # The slot is held per attempt, not across the backoff sleeps.
    file_id, expires_at = with_retries(
        lambda: upload_in_slot(client, path),
        operation="upload",
        replay_ambiguous=False,
    )
    store.save_upload(client.provider_scope, digest, path, file_id, expires_at)
    return file_id


def release_uploads(store: WorkerStore, client: Client) -> tuple[int, int]:
    """Delete every cached upload for this key from the provider.

    Uploads may count against provider storage until they expire, so a
    worker releases them as soon as it finishes a video. Only a confirmed
    delete forgets the cache row; a failed one stays listed so the next
    release tries again, and the short upload expiry is the final backstop.

    Args:
        store (WorkerStore): Process-local state listing the uploads.
        client (Client): API client for the key that made the uploads.

    Returns:
        tuple[int, int]: Counts of deleted and failed files.
    """
    deleted: int = 0
    failed: int = 0
    for file_id in store.uploaded_file_ids(client.provider_scope):
        try:
            # Deleting twice is harmless, so ambiguous failures are replayed.
            with_retries(
                lambda: client.delete_file(file_id),
                operation="delete",
                replay_ambiguous=True,
            )
        except MuseError as error:
            failed += 1
            logger.warning("delete failed status=%s", error.status_code)
            continue
        store.forget_upload(client.provider_scope, file_id)
        deleted += 1
    return deleted, failed


def call_model(
    *,
    client: Client,
    sample_id: str,
    stage: str,
    candidate: int | None,
    vote: int | None,
    effort: Literal["max", "minimal"],
    prompt: str,
    file_id: str | None,
    media_sha256: str | None,
    calls: list[JsonObject],
) -> MuseReply:
    """Call Muse and append a complete successful-call audit record.

    Args:
        client (Client): Process-local API client.
        sample_id (str): Sample identifier.
        stage (str): Logical stage name.
        candidate (int | None): Proposal number.
        vote (int | None): Vote number.
        effort (Literal["max", "minimal"]): Reasoning effort.
        prompt (str): Exact rendered prompt.
        file_id (str | None): Optional uploaded file identifier.
        media_sha256 (str | None): Exact attached media digest.
        calls (list[JsonObject]): Sample-local audit list.

    Returns:
        MuseReply: Successful provider response.

    Raises:
        MuseError: If a call fails after its retry budget.
    """
    # Video calls share a key per media file so they reuse its cached prefix.
    # Text-only calls share a key per sample: their prefix is too short to cache
    # across samples, and one run-wide key would route every text call alike.
    cache_material: str = f"{MODEL}:{media_sha256 or 'text:' + sample_id}"
    cache_key: str = "m62-v3-" + sha256_bytes(cache_material.encode("utf-8"))[:24]

    def request() -> tuple[MuseReply, float]:
        """Send the request once and time only this attempt.

        Returns:
            tuple[MuseReply, float]: Provider reply and attempt seconds.
        """
        started: float = time.monotonic()
        reply: MuseReply = client.respond(
            prompt=prompt,
            effort=effort,
            file_id=file_id,
            prompt_cache_key=cache_key,
        )
        return reply, time.monotonic() - started

    reply, elapsed = with_retries(
        request, operation=f"{stage}:{sample_id}", replay_ambiguous=True
    )
    calls.append(
        {
            "sample_id": sample_id,
            "stage": stage,
            "candidate": candidate,
            "vote": vote,
            "reasoning_effort": effort,
            "media_sha256": media_sha256,
            "prompt_sha256": sha256_bytes(prompt.encode("utf-8")),
            "response_id": reply.response_id,
            "response_text": reply.text,
            "raw_response_json": reply.raw_json,
            "input_tokens": reply.input_tokens,
            "cached_tokens": reply.cached_tokens,
            "output_tokens": reply.output_tokens,
            "elapsed_seconds": elapsed,
        }
    )
    return reply


def vote_answers(
    *,
    sample: Sample,
    stage: str,
    candidate: int | None,
    effort: Literal["max", "minimal"],
    prompt: str,
    file_id: str | None,
    media_sha256: str | None,
    client: Client,
    calls: list[JsonObject],
    call_model_function: CallModelFunction = call_model,
) -> list[bool]:
    """Collect and locally score exactly three independent answer calls.

    Args:
        sample (Sample): Answer-bearing sample retained locally.
        stage (str): Logical vote stage.
        candidate (int | None): Proposal number.
        effort (Literal["max", "minimal"]): Reasoning effort.
        prompt (str): Answer prompt without the gold label.
        file_id (str | None): Optional uploaded video.
        media_sha256 (str | None): Attached media digest.
        client (Client): Process-local API client.
        calls (list[JsonObject]): Sample-local audit list.
        call_model_function (CallModelFunction): Request helper. The entrypoint
            passes its public alias so focused tests can replace provider I/O.

    Returns:
        list[bool]: Correctness of all three votes.
    """
    outcomes: list[bool] = []
    for vote in range(1, VOTES + 1):
        reply: MuseReply = call_model_function(
            client=client,
            sample_id=sample.sample_id,
            stage=stage,
            candidate=candidate,
            vote=vote,
            effort=effort,
            prompt=prompt,
            file_id=file_id,
            media_sha256=media_sha256,
            calls=calls,
        )
        prediction: str | None = answer_letter(reply.text, sample.choices)
        outcomes.append(prediction == sample.answer)
    return outcomes


def validation_votes(
    *,
    sample: Sample,
    candidate: int,
    prefix: str,
    answer_prompt: str,
    selected_path: Path,
    selected_digest: str,
    complement_path: Path | None,
    complement_digest: str | None,
    require_complement: bool,
    store: WorkerStore,
    client: Client,
    calls: list[JsonObject],
    get_or_upload_function: GetOrUploadFunction = get_or_upload,
    call_model_function: CallModelFunction = call_model,
) -> tuple[bool, list[str], JsonObject]:
    """Run one selected gate and its optional complement gate.

    Args:
        sample (Sample): Current MCQ sample.
        candidate (int): Proposal number.
        prefix (str): Development or confirmation stage prefix.
        answer_prompt (str): Answering prompt.
        selected_path (Path): Selected-only masked video.
        selected_digest (str): Selected-only digest.
        complement_path (Path | None): Complement video when required.
        complement_digest (str | None): Complement digest when required.
        require_complement (bool): Whether necessity is testable.
        store (WorkerStore): Process-local state and upload cache.
        client (Client): Process-local API client.
        calls (list[JsonObject]): Sample-local audit list.
        get_or_upload_function (GetOrUploadFunction): Upload-cache helper.
        call_model_function (CallModelFunction): Request helper used by votes.

    Returns:
        tuple[bool, list[str], JsonObject]: Pass flag, failures, and vote record.

    Raises:
        ValueError: If complement validation is requested without complement media.
    """
    selected_file: str = get_or_upload_function(
        store, client, selected_path, selected_digest
    )
    selected_votes: list[bool] = vote_answers(
        sample=sample,
        stage=f"{prefix}_selected",
        candidate=candidate,
        effort="minimal",
        prompt=answer_prompt,
        file_id=selected_file,
        media_sha256=selected_digest,
        client=client,
        calls=calls,
        call_model_function=call_model_function,
    )
    failures: list[str] = []
    if sum(selected_votes) < 2:
        failures.append("selected_footage_insufficient")
    complement_votes: list[bool] | None = None
    if require_complement:
        if complement_path is None or complement_digest is None:
            raise ValueError("complement media is required for this validation mode")
        complement_file: str = get_or_upload_function(
            store, client, complement_path, complement_digest
        )
        complement_votes = vote_answers(
            sample=sample,
            stage=f"{prefix}_complement",
            candidate=candidate,
            effort="minimal",
            prompt=answer_prompt,
            file_id=complement_file,
            media_sha256=complement_digest,
            client=client,
            calls=calls,
            call_model_function=call_model_function,
        )
        if sum(not value for value in complement_votes) < 2:
            failures.append("complement_remained_answerable")
    record: JsonObject = {
        "selected_votes": selected_votes,
        "complement_votes": complement_votes,
        "passed": not failures,
        "failures": failures,
    }
    return not failures, failures, record
