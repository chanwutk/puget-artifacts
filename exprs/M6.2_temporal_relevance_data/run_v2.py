# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run the M6.2 V2 distillation: sufficiency only, at most three tries.

V2 replaces run_v3's decision loop (TOFIX items 2, 8, 9 and 12):

1. Question-only control: three text-only answers (max effort). A sample
   answered 3/3 without the video is skipped (outcome ``skipped``): the
   masked-video check cannot tell whether its ranges hold the evidence.
2. Full-video gate: three answers on the silent full video (max effort). Fewer
   than 3/3 correct drops the sample as ``teacher_unreliable``.

   With ``--prior-results`` (from ``v1_gate_votes.py``), a listed sample reuses
   its V1 votes for both gates and makes no calls for them; unlisted samples
   still run both gates.
3. Up to ``MAX_TRIES`` tries. Each try asks Muse for time ranges (the prompt
   asks it to cut only footage the question clearly rules out; no range or
   duration limit), masks everything outside them, and asks for three answers
   on the masked video (minimal effort, as in v3). All 3 correct accepts the
   try at any width (the full-video gate also needs 3/3); otherwise it is
   retried, showing Muse its previous ranges and their results. There is no width check, no necessity check and
   no final confirmation vote: after the last try the sample is rejected.

Work distribution: instead of fixed per-worker shards, the parent puts whole
videos (largest first) on one shared queue and every worker takes the next
video when it is free, so a chunk no longer ends with a few workers finishing
long shards. Each worker still keeps its own SQLite file and API key.

Output files keep run_v3's names (``run_v3.json``, ``run_v3.lock``,
``summary_v3.json``, ``workers/``) so controller_v3.py and rolling_rest.py
drive both runners; the contract's ``schema_version`` tells them apart.
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import json
import logging
import math
import multiprocessing
import sqlite3
import sys
import time
from multiprocessing.context import SpawnContext
from multiprocessing.process import BaseProcess
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Semaphore
from pathlib import Path
from typing import NamedTuple, TextIO

from distill_utils import calls
from distill_utils.calls import (
    call_model,
    get_or_upload,
    MAX_AMBIGUOUS_ATTEMPTS,
    MAX_SAFE_ATTEMPTS,
    release_uploads,
    validation_votes,
    vote_answers,
)
from distill_utils.common import (
    compact_json,
    DEFAULT_BASE_URL,
    JsonObject,
    mask_digest,
    MASK_VERSION,
    MODEL,
    RangeLimits,
    sha256_bytes,
    sha256_file,
    VOTES,
    write_json,
)
from distill_utils.contracts import Localization, PipelineResult, PromptBundle, Sample
from distill_utils.inputs import (
    load_keys,
    load_samples,
    question_identity,
    route_json,
    sample_sha256,
    worker_key_indices,
)
from distill_utils.localization import parse_localization, salvage_range_guesses
from distill_utils.muse_api import MuseClient, MuseError, MuseReply
from distill_utils.output_parsing import range_failure_code
from distill_utils.prompting import load_prompts, localization_prompt, render_prompt
from distill_utils.storage import merge_worker_databases, WorkerStore
from distill_utils.video import canonicalize_video, frame_rate_hz, render_mask
from run_v3 import configure_logger, parse_worker_counts, WORKER_START_STAGGER_SECONDS

# Simultaneous uploads across all workers (calls.UPLOAD_LIMIT), so 100+ of
# them do not split a shared outbound link and time out. With the small 2 fps
# copies an upload mostly waits for the server's reply, so 24 slots keep the
# link busy without starving it.
MAX_CONCURRENT_UPLOADS: int = 24
# Of those, simultaneous uploads over calls.BIG_UPLOAD_BYTES: a few at a time
# each get enough bandwidth to finish in minutes.
MAX_CONCURRENT_BIG_UPLOADS: int = 3
# Binds persisted rows to this exact pipeline contract.
SCHEMA_VERSION: str = "m62-distillation-v2-sufficiency"
# Names the shared-queue work distribution (largest video first).
DISTRIBUTION_POLICY: str = "shared_queue_largest_video_first_v1"
# Total localization tries, the first one included.
MAX_TRIES: int = 3
# V2 states no limits in the prompt, so the parser checks only that ranges are
# well-formed and inside the video.
NO_LIMITS: RangeLimits = RangeLimits(sys.maxsize, 1.0, math.inf)
# Correct masked-video answers (of 3) a try needs; matches the 3/3 full-video
# gate, and a pure guess on 4 options passes 3/3 only ~1.6% of the time.
SUFFICIENT_VOTES: int = 3
# Try result shown to Muse in the retry prompt (see prompts_v2/repair.md).
INSUFFICIENT: str = "selected_footage_insufficient"


class GateVotes(NamedTuple):
    """A sample's earlier gate votes, reused instead of new calls.

    Attributes:
        question_only (list[bool]): Correctness of the three text-only votes.
        full_video (list[bool]): Correctness of the three full-video votes.
    """

    question_only: list[bool]
    full_video: list[bool]


# One queued video: ``(ordinal, sample, V1 gate votes or None)`` per question.
type QueuedVideo = list[tuple[int, Sample, GateVotes | None]]


def selected_fraction(localization: Localization, duration: float) -> float:
    """Return the share of the video the proposed ranges cover.

    Args:
        localization (Localization): Parsed proposal; its ranges are merged.
        duration (float): Canonical video duration in seconds.

    Returns:
        float: Selected seconds divided by the video duration.
    """
    selected: float = sum(
        item.end_seconds - item.start_seconds for item in localization.ranges
    )
    return selected / duration


def gate_outcome(
    base_record: JsonObject, calls: list[JsonObject]
) -> PipelineResult | None:
    """Drop or skip a sample from its gate votes, before any localization.

    Args:
        base_record (JsonObject): Sample record holding ``full_video_votes``
            and ``question_only_answerable``.
        calls (list[JsonObject]): Calls made so far (empty for V1 votes).

    Returns:
        PipelineResult | None: ``dropped`` if the full-video votes are not all
            correct, ``skipped`` if the question is answerable without the
            video (the masked-video check cannot tell whether its ranges hold
            the evidence, TOFIX 9), otherwise None.
    """
    if not all(base_record["full_video_votes"]):
        outcome, reason = "dropped", "teacher_unreliable"
    elif base_record["question_only_answerable"]:
        outcome, reason = "skipped", "question_only_answerable"
    else:
        return None
    record: JsonObject = {
        **base_record,
        "outcome": outcome,
        "reason": reason,
        "candidate": None,
        "final_ranges": None,
        "proposals": [],
        "calls": calls,
    }
    return PipelineResult(outcome, reason, record)


def execute_pipeline(
    *,
    sample: Sample,
    output_dir: Path,
    prompts: PromptBundle,
    prior: GateVotes | None,
    store: WorkerStore,
    client: MuseClient,
) -> PipelineResult:
    """Run one sample through the V2 state machine.

    Args:
        sample (Sample): Routed MCQ sample.
        output_dir (Path): Run output directory.
        prompts (PromptBundle): V2 prompt templates.
        prior (GateVotes | None): V1 gate votes to reuse; ``None`` runs both
            gates.
        store (WorkerStore): Process-local state and upload cache.
        client (MuseClient): Process-local API client.

    Returns:
        PipelineResult: Terminal outcome and full audit record.

    Raises:
        MuseError: If an API request fails.
        RuntimeError: If a mask changes the video duration.
    """
    calls: list[JsonObject] = []
    answer_prompt: str = render_prompt(prompts.answer, question=sample.question)
    base_record: JsonObject = {
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample.sample_id,
        "source_video_path": str(sample.video_path),
        # Filled in once the video is canonicalized; a sample settled by its
        # V1 votes alone never touches the video.
        "canonical_video_filename": None,
        "video_duration_seconds": None,
        "question": sample.question,
        "answer": sample.answer,
        "choices": sample.choices,
        "route": route_json(sample.route),
    }
    if prior is not None:
        # Reuse V1's gate votes: no question-only or full-video calls, and a
        # drop or skip needs no video at all.
        base_record.update(
            question_only_votes=prior.question_only,
            question_only_answerable=all(prior.question_only),
            full_video_votes=prior.full_video,
            gate_votes_source="v1",
        )
        settled: PipelineResult | None = gate_outcome(base_record, calls)
        if settled is not None:
            return settled
    canonical_path, canonical_digest, info = canonicalize_video(
        sample.video_path, output_dir / "media" / "canonical"
    )
    base_record.update(
        canonical_video_filename=canonical_path.name,
        video_duration_seconds=info.duration_seconds,
    )
    canonical_file: str = get_or_upload(store, client, canonical_path, canonical_digest)
    if prior is None:
        question_only_votes: list[bool] = vote_answers(
            sample=sample,
            stage="question_only",
            candidate=None,
            effort="max",
            prompt=answer_prompt,
            file_id=None,
            media_sha256=None,
            client=client,
            calls=calls,
            call_model_function=call_model,
        )
        full_video_votes: list[bool] = vote_answers(
            sample=sample,
            stage="full_video",
            candidate=None,
            effort="max",
            prompt=answer_prompt,
            file_id=canonical_file,
            media_sha256=canonical_digest,
            client=client,
            calls=calls,
            call_model_function=call_model,
        )
        base_record.update(
            question_only_votes=question_only_votes,
            question_only_answerable=all(question_only_votes),
            full_video_votes=full_video_votes,
            gate_votes_source="v2",
        )
        settled = gate_outcome(base_record, calls)
        if settled is not None:
            return settled

    # One entry per earlier try (ranges and result), shown in every retry.
    history: list[JsonObject] = []
    proposals: list[JsonObject] = []
    seen_masks: set[str] = set()
    for candidate in range(1, MAX_TRIES + 1):
        prompt: str = localization_prompt(sample, prompts, info, history)
        reply: MuseReply = call_model(
            client=client,
            sample_id=sample.sample_id,
            stage="localize" if candidate == 1 else "repair",
            candidate=candidate,
            vote=None,
            effort="max",
            prompt=prompt,
            file_id=canonical_file,
            media_sha256=canonical_digest,
            calls=calls,
        )
        proposal: JsonObject = {
            "candidate": candidate,
            "raw_text": reply.text,
            "parsed": None,
            "selected_fraction": None,
            "development": None,
        }
        proposals.append(proposal)
        try:
            localization: Localization = parse_localization(
                sample, reply.text, info.duration_seconds, NO_LIMITS
            )
        except (ValueError, json.JSONDecodeError) as error:
            code: str = (
                range_failure_code(error)
                if isinstance(error, ValueError)
                else "invalid_json"
            )
            failure: str = f"{code}:{str(error)[:240]}"
            guess: JsonObject | None = salvage_range_guesses(reply.text)
            proposal["failures"] = [failure]
            history.append({"candidate": candidate, "guess": guess, "result": failure})
            continue
        proposal["parsed"] = localization.parsed
        if localization.preferred_mode == "uncertain":
            record: JsonObject = {
                **base_record,
                "outcome": "ambiguous",
                "reason": "timestamp_mode_uncertain",
                "candidate": candidate,
                "final_ranges": None,
                "preferred_mode": "uncertain",
                "proposals": proposals,
                "calls": calls,
            }
            return PipelineResult("ambiguous", "timestamp_mode_uncertain", record)
        ranges_json: list[JsonObject] = [
            dataclasses.asdict(item) for item in localization.ranges
        ]
        mask_key: str = compact_json(ranges_json)
        if mask_key in seen_masks:
            proposal["failures"] = ["duplicate_previous_proposal"]
            history.append(
                {
                    "candidate": candidate,
                    "ranges": ranges_json,
                    "result": "duplicate_previous_proposal",
                }
            )
            continue
        seen_masks.add(mask_key)
        candidate_digest: str = mask_digest(canonical_digest, mask_key)
        sample_directory: str = sha256_bytes(sample.sample_id.encode("utf-8"))[:16]
        selected_path: Path = (
            output_dir
            / "media"
            / "masked"
            / sample_directory
            / f"c{candidate}_{candidate_digest}_selected.mp4"
        )
        selected_digest, selected_info = render_mask(
            canonical_path, localization.ranges, selected_path, selected_only=True
        )
        proposal["selected_video_filename"] = selected_path.name
        tolerance: float = 2.0 / max(1.0, frame_rate_hz(info.frame_rate))
        if abs(selected_info.duration_seconds - info.duration_seconds) > tolerance:
            raise RuntimeError("selected mask changed video duration")
        unused, unused_failures, development = validation_votes(
            sample=sample,
            candidate=candidate,
            prefix="development",
            answer_prompt=answer_prompt,
            selected_path=selected_path,
            selected_digest=selected_digest,
            complement_path=None,
            complement_digest=None,
            require_complement=False,
            store=store,
            client=client,
            calls=calls,
            get_or_upload_function=get_or_upload,
            call_model_function=call_model,
        )
        # validation_votes applies v3's 2/3 rule; V2 needs SUFFICIENT_VOTES.
        sufficient: bool = sum(development["selected_votes"]) >= SUFFICIENT_VOTES
        proposal["development"] = development
        proposal["selected_fraction"] = selected_fraction(
            localization, info.duration_seconds
        )
        if sufficient:
            record = {
                **base_record,
                "outcome": "accepted",
                "reason": "sufficient",
                "candidate": candidate,
                "final_ranges": ranges_json,
                "preferred_mode": localization.preferred_mode,
                "proposals": proposals,
                "calls": calls,
            }
            return PipelineResult("accepted", "sufficient", record)
        proposal["failures"] = [INSUFFICIENT]
        history.append(
            {"candidate": candidate, "ranges": ranges_json, "result": INSUFFICIENT}
        )
    record = {
        **base_record,
        "outcome": "rejected",
        "reason": "insufficient",
        "candidate": None,
        "final_ranges": None,
        "preferred_mode": None,
        "proposals": proposals,
        "calls": calls,
    }
    return PipelineResult("rejected", "insufficient", record)


def process_sample(
    *,
    ordinal: int,
    sample: Sample,
    output_dir: Path,
    prompts: PromptBundle,
    prior: GateVotes | None,
    store: WorkerStore,
    client: MuseClient,
    key_fingerprint: str,
    logger: logging.Logger,
) -> bool:
    """Run one whole sample and publish one atomic result.

    Args:
        ordinal (int): Priority-sorted sample position.
        sample (Sample): Routed sample.
        output_dir (Path): Run output directory.
        prompts (PromptBundle): V2 prompt templates.
        prior (GateVotes | None): V1 gate votes to reuse, if any.
        store (WorkerStore): Process-local state.
        client (MuseClient): Process-local API client.
        key_fingerprint (str): Non-secret assigned-key identity.
        logger (logging.Logger): Worker logger.

    Returns:
        bool: True for a completed sample, false for a retryable failure.

    Raises:
        MuseError: On HTTP 401/403, which stops the worker (revoked key).
    """
    store.mark_running(ordinal, sample, key_fingerprint)
    try:
        result: PipelineResult = execute_pipeline(
            sample=sample,
            output_dir=output_dir,
            prompts=prompts,
            prior=prior,
            store=store,
            client=client,
        )
    except MuseError as error:
        message: str = f"{type(error).__name__}:{str(error)[:400]}"
        if error.status_code in {401, 403}:
            logger.error("sample=%s fatal_auth=%s", sample.sample_id, message)
            raise
        store.mark_failed(sample.sample_id, message)
        logger.error("sample=%s failed=%s", sample.sample_id, message)
        return False
    except Exception as error:
        # A per-sample fault (an undecodable video, an unexpected response
        # shape) must not stop the worker; a rerun retries the whole sample.
        message = f"{type(error).__name__}:{str(error)[:400]}"
        store.mark_failed(sample.sample_id, message)
        logger.exception("sample=%s failed=%s", sample.sample_id, message)
        return False
    store.mark_succeeded(sample.sample_id, result)
    return True


def worker_main(
    worker_id: int,
    api_key: str,
    queue: Queue[QueuedVideo | None],
    output_dir: Path,
    prompts: PromptBundle,
    base_url: str,
    upload_limit: Semaphore,
    big_upload_limit: Semaphore,
) -> None:
    """Take whole videos from the shared queue until it signals the end.

    Args:
        worker_id (int): Stable worker number (its SQLite file and key).
        api_key (str): This process's fixed credential.
        queue (Queue[QueuedVideo | None]): Videos as ``(ordinal, sample,
            prior)`` lists; ``None`` means no more work.
        output_dir (Path): Run output directory.
        prompts (PromptBundle): V2 prompt templates.
        base_url (str): Model API endpoint.
        upload_limit (Semaphore): Upload slots shared by all workers.
        big_upload_limit (Semaphore): Slots for uploads over
            ``calls.BIG_UPLOAD_BYTES``, shared by all workers.

    Returns:
        None.

    Raises:
        RuntimeError: If another process already runs this worker number.
    """
    logger: logging.Logger = configure_logger(
        output_dir / "logs" / f"worker_{worker_id:03d}.log"
    )
    calls.UPLOAD_LIMIT = upload_limit
    calls.BIG_UPLOAD_LIMIT = big_upload_limit
    # A per-worker lease makes a relaunch fail loudly instead of running next
    # to a surviving orphan that writes the same SQLite file.
    lease_path: Path = output_dir / "workers" / f"worker_{worker_id:03d}.lock"
    lease_path.parent.mkdir(parents=True, exist_ok=True)
    lease: TextIO = lease_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lease.close()
        raise RuntimeError(f"worker {worker_id} is already running") from error
    # Stagger start-up so workers sharing a key do not all start together.
    time.sleep(WORKER_START_STAGGER_SECONDS * worker_id)
    store: WorkerStore = WorkerStore(
        output_dir / "workers" / f"worker_{worker_id:03d}.sqlite3"
    )
    client: MuseClient = MuseClient(api_key, base_url, connections=4)
    key_fingerprint: str = sha256_bytes(api_key.split("|", 2)[1].encode("utf-8"))[:16]
    completed: int = 0
    try:
        # Uploads left by an interrupted earlier run are no longer needed.
        release_uploads(store, client)
        while (video := queue.get()) is not None:
            for ordinal, sample, prior in video:
                success: bool = process_sample(
                    ordinal=ordinal,
                    sample=sample,
                    output_dir=output_dir,
                    prompts=prompts,
                    prior=prior,
                    store=store,
                    client=client,
                    key_fingerprint=key_fingerprint,
                    logger=logger,
                )
                completed += 1
                logger.info(
                    "completed=%d sample=%s success=%s",
                    completed,
                    sample.sample_id,
                    success,
                )
            # The video's uploads will never be used again.
            release_uploads(store, client)
    finally:
        release_uploads(store, client)
        client.close()
        store.close()
        lease.close()


def finished_sample_ids(output_dir: Path, samples: list[Sample]) -> set[str]:
    """Return samples that already succeeded in any worker database.

    With a shared queue a sample can be retried by a different worker, so the
    parent, not the worker, skips finished samples.

    Args:
        output_dir (Path): Run output directory.
        samples (list[Sample]): This run's samples.

    Returns:
        set[str]: IDs of identical samples with a stored result.

    Raises:
        RuntimeError: If a stored sample ID now has different input.
    """
    expected: dict[str, str] = {
        sample.sample_id: sample_sha256(sample) for sample in samples
    }
    done: set[str] = set()
    for database in sorted(output_dir.glob("workers/worker_*.sqlite3")):
        connection: sqlite3.Connection = sqlite3.connect(
            f"file:{database}?mode=ro", uri=True
        )
        try:
            rows: list[tuple[str, str]] = connection.execute(
                "SELECT sample_id,input_sha256 FROM samples WHERE status='succeeded'"
            ).fetchall()
        finally:
            connection.close()
        for sample_id, digest in rows:
            if sample_id in expected and expected[sample_id] != digest:
                raise RuntimeError(f"sample identity changed: {sample_id}")
            done.add(sample_id)
    return done


def load_priors(path: Path, samples: list[Sample]) -> dict[str, GateVotes]:
    """Load V1 gate votes for this run's samples.

    Args:
        path (Path): ``v1_gate_votes.py`` JSONL.
        samples (list[Sample]): This run's samples.

    Returns:
        dict[str, GateVotes]: Votes for every listed sample of this run.

    Raises:
        RuntimeError: If a listed sample's question, answer, choices or route
            differ from V1's.
    """
    expected: dict[str, str] = {
        sample.sample_id: question_identity(
            sample.sample_id,
            sample.question,
            sample.answer,
            sample.choices,
            route_json(sample.route),
        )
        for sample in samples
    }
    priors: dict[str, GateVotes] = {}
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            row: JsonObject = json.loads(line)
            sample_id: str = row["sample_id"]
            if sample_id not in expected:
                continue
            if row["question_sha256"] != expected[sample_id]:
                raise RuntimeError(f"V1 input differs for {sample_id}")
            priors[sample_id] = GateVotes(
                list(row["question_only_votes"]), list(row["full_video_votes"])
            )
    return priors


def video_queue_order(
    samples: list[Sample], skip: set[str], priors: dict[str, GateVotes]
) -> list[QueuedVideo]:
    """Group unfinished samples by video, largest video first.

    A worker answers all of a video's questions back to back on one key, so
    the upload and prompt prefix stay warm. Largest first keeps a long video
    from starting last and holding up the end of the run.

    Args:
        samples (list[Sample]): Priority-sorted samples.
        skip (set[str]): Sample IDs already finished.
        priors (dict[str, GateVotes]): V1 gate votes by sample ID.

    Returns:
        list[QueuedVideo]: One ``(ordinal, sample, prior)`` list per video, in
            queue order.
    """
    by_video: dict[str, QueuedVideo] = {}
    for ordinal, sample in enumerate(samples):
        if sample.sample_id not in skip:
            by_video.setdefault(sample.video_key, []).append(
                (ordinal, sample, priors.get(sample.sample_id))
            )
    return sorted(by_video.values(), key=lambda items: (-len(items), items[0][0]))


def run(args: argparse.Namespace) -> None:
    """Check the run contract, feed the shared queue, and merge the results.

    Args:
        args (argparse.Namespace): Validated command-line arguments.

    Returns:
        None.

    Raises:
        RuntimeError: If the contract changed, a worker failed, or samples are
            still failed after the run.
        ValueError: If the inputs or key settings are invalid.
    """
    manifest: Path = args.manifest.resolve()
    routes_path: Path = args.routes.resolve()
    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt_dir: Path = args.prompt_dir.resolve()
    prompts: PromptBundle = load_prompts(prompt_dir)
    all_samples: list[Sample] = load_samples(manifest, routes_path)
    if args.count > len(all_samples):
        raise ValueError(
            f"requested {args.count} samples but only {len(all_samples)} are available"
        )
    samples: list[Sample] = all_samples[: args.count]
    priors: dict[str, GateVotes] = (
        load_priors(args.prior_results.resolve(), samples)
        if args.prior_results is not None
        else {}
    )
    all_keys: list[str] = load_keys(args.api_key_file.resolve())
    if args.key_count > len(all_keys):
        raise ValueError(
            f"requested {args.key_count} keys but only {len(all_keys)} are available"
        )
    if args.key_count > args.processes:
        raise ValueError("key count cannot exceed process count")
    keys: list[str] = all_keys[: args.key_count]
    key_fingerprints: list[str] = [
        sha256_bytes(key.split("|", 2)[1].encode("utf-8"))[:16] for key in keys
    ]
    if len(set(key_fingerprints)) != len(key_fingerprints):
        raise ValueError("API keys must belong to distinct accounts")
    worker_keys: list[int] = worker_key_indices(
        args.processes, len(keys), args.workers_per_key
    )
    contract: JsonObject = {
        "schema_version": SCHEMA_VERSION,
        "model": MODEL,
        "base_url": args.base_url,
        "manifest_sha256": sha256_file(manifest),
        "routes_sha256": sha256_file(routes_path),
        "prompt_sha256": prompts.sha256,
        "prior_results_sha256": (
            sha256_file(args.prior_results.resolve())
            if args.prior_results is not None
            else None
        ),
        "mask_version": MASK_VERSION,
        "count": len(samples),
        "processes": args.processes,
        "key_fingerprints": key_fingerprints,
        "worker_key_indices": worker_keys,
        "pipeline_config": {
            "votes_per_gate": VOTES,
            "gate_pass_threshold": SUFFICIENT_VOTES,
            # rolling_rest compares this to its own candidate limit.
            "max_candidates": MAX_TRIES,
            "accept_rule": "first_sufficient_try_any_width",
            "question_only_answerable_policy": "skip",
            "answer_reasoning_effort": "max",
            "localization_reasoning_effort": "max",
            "verification_reasoning_effort": "minimal",
            "timestamp_uncertain_policy": "retain_both_structural_only_no_primary",
            "max_safe_attempts": MAX_SAFE_ATTEMPTS,
            "max_ambiguous_attempts": MAX_AMBIGUOUS_ATTEMPTS,
            "distribution_policy": DISTRIBUTION_POLICY,
        },
    }
    contract_path: Path = output_dir / "run_v3.json"
    if contract_path.exists():
        existing: object = json.loads(contract_path.read_text(encoding="utf-8"))
        if existing != contract:
            raise RuntimeError("run contract changed; choose a new output directory")
    else:
        write_json(contract_path, contract)
    lease_path: Path = output_dir / "run_v3.lock"
    with lease_path.open("a+", encoding="utf-8") as lease:
        try:
            fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another runner owns this output directory") from error
        videos: list[QueuedVideo] = video_queue_order(
            samples, finished_sample_ids(output_dir, samples), priors
        )
        context: SpawnContext = multiprocessing.get_context("spawn")
        queue: Queue[QueuedVideo | None] = context.Queue()
        for video in videos:
            queue.put(video)
        # One end-of-work marker per worker.
        for unused in range(args.processes):
            queue.put(None)
        upload_limit: Semaphore = context.BoundedSemaphore(MAX_CONCURRENT_UPLOADS)
        big_upload_limit: Semaphore = context.BoundedSemaphore(
            MAX_CONCURRENT_BIG_UPLOADS
        )
        processes: list[BaseProcess] = []
        for worker_id in range(args.processes):
            process: BaseProcess = context.Process(
                target=worker_main,
                args=(
                    worker_id,
                    keys[worker_keys[worker_id]],
                    queue,
                    output_dir,
                    prompts,
                    args.base_url,
                    upload_limit,
                    big_upload_limit,
                ),
                name=f"m62-v2-worker-{worker_id:03d}",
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
        counts: dict[str, int] = merge_worker_databases(output_dir, args.processes)
        write_json(output_dir / "summary_v3.json", counts)
        if counts.get("failed", 0):
            raise RuntimeError(
                f"{counts['failed']} samples failed; rerun to retry whole samples"
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the V2 runner command line (the same options as run_v3).

    Args:
        argv (list[str] | None): Optional explicit argument vector.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--api-key-file", type=Path, required=True)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--key-count", type=int, required=True)
    parser.add_argument("--workers-per-key", type=parse_worker_counts, default=None)
    parser.add_argument(
        "--prompt-dir", type=Path, default=Path(__file__).with_name("prompts_v2")
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--prior-results",
        type=Path,
        default=None,
        help="v1_gate_votes.py JSONL; listed samples reuse their V1 gate votes.",
    )
    args: argparse.Namespace = parser.parse_args(argv)
    if args.count <= 0:
        parser.error("--count must be positive")
    if args.processes <= 0:
        parser.error("--processes must be positive")
    if args.key_count <= 0:
        parser.error("--key-count must be positive")
    return args


def main(argv: list[str] | None = None) -> None:
    """Run the V2 distillation.

    Args:
        argv (list[str] | None): Optional explicit argument vector.

    Returns:
        None.
    """
    run(parse_args(argv))


if __name__ == "__main__":
    main()
