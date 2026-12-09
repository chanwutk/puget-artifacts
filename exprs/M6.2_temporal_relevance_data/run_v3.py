# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run the sample-atomic M6.2 v3 Muse distillation pilot.

The entrypoint keeps the experiment's state machine and process orchestration
together for auditability. Reusable parsing, storage, prompting, and provider
helpers live in the adjacent distill_utils package.
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import json
import logging
import multiprocessing
import time
from multiprocessing.context import BaseContext
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import cast, TextIO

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
    JsonValue,
    mask_digest,
    MASK_VERSION,
    MAX_CANDIDATES,
    MAX_RANGES,
    MAX_SELECTED_FRACTION,
    MAX_SELECTED_SECONDS,
    MODEL,
    sha256_bytes,
    sha256_file,
    TimeRange,
    VideoInfo,
    VOTES,
    write_json,
)
from distill_utils.contracts import (
    Client,
    Localization,
    PipelineResult,
    PromptBundle,
    Route,
    Sample,
    TimestampAnchor,
)
from distill_utils.inputs import (
    CATEGORY_PRIORITY,
    key_index_for_worker,
    load_keys,
    load_routes,
    load_samples,
    partition_samples,
    route_json,
    route_priority,
    routing_question_stem,
    sample_sha256,
    worker_key_indices,
)
from distill_utils.localization import (
    parse_json_object,
    parse_localization,
    parse_standard_localization,
    parse_timestamp_localization,
    salvage_range_guesses,
)
from distill_utils.muse_api import MuseClient, MuseError, MuseReply
from distill_utils.output_parsing import (
    answer_letter,
    parse_ranges,
    range_failure_code,
    rejected_range_guess,
)
from distill_utils.prompting import (
    load_prompts,
    localization_prompt,
    PROMPT_NAMES,
    render_prompt,
)
from distill_utils.storage import (
    DATABASE_NAME,
    initialize_database,
    merge_worker_databases,
    TERMINAL_STATUS,
    WorkerStore,
)
from distill_utils.video import canonicalize_video, frame_rate_hz, render_mask

# The schema version binds persisted rows to this exact pipeline contract.
SCHEMA_VERSION: str = "m62-distillation-v3"
# Names the video-to-worker assignment rule in ``partition_samples``.
PARTITION_POLICY: str = "whole_video_balanced_grouped_v1"
# Delay per worker index before a worker's first request (192 workers: ~48 s).
WORKER_START_STAGGER_SECONDS: float = 0.25


def execute_pipeline(
    *,
    sample: Sample,
    output_dir: Path,
    prompts: PromptBundle,
    store: WorkerStore,
    client: Client,
) -> PipelineResult:
    """Execute one sample from question-only through final confirmation.

    Args:
        sample (Sample): Routed MCQ sample.
        output_dir (Path): v3 artifact root.
        prompts (PromptBundle): Markdown prompt bundle.
        store (WorkerStore): Process-local state and upload cache.
        client (Client): Process-local API client.

    Returns:
        PipelineResult: Complete terminal outcome and audit record.

    Raises:
        MuseError: If an API request fails.
        RuntimeError: If media transforms violate duration invariants.
    """
    calls: list[JsonObject] = []
    answer_prompt: str = render_prompt(prompts.answer, question=sample.question)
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
    question_only_answerable: bool = all(question_only_votes)
    require_complement: bool = not question_only_answerable
    canonical_path, canonical_digest, info = canonicalize_video(
        sample.video_path, output_dir / "media" / "canonical"
    )
    canonical_file: str = get_or_upload(store, client, canonical_path, canonical_digest)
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
    base_record: JsonObject = {
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample.sample_id,
        "source_video_path": str(sample.video_path),
        "canonical_video_filename": canonical_path.name,
        "video_duration_seconds": info.duration_seconds,
        "question": sample.question,
        "answer": sample.answer,
        "choices": sample.choices,
        "route": route_json(sample.route),
        "question_only_votes": question_only_votes,
        "question_only_answerable": question_only_answerable,
        "full_video_votes": full_video_votes,
        "validation_mode": (
            "selected_and_complement"
            if require_complement
            else "question_only_answerable"
        ),
        "necessity_required": require_complement,
        "necessity_verified": False,
    }
    if not all(full_video_votes):
        record: JsonObject = {
            **base_record,
            "outcome": "dropped",
            "reason": "teacher_unreliable",
            "proposals": [],
            "calls": calls,
        }
        return PipelineResult("dropped", "teacher_unreliable", record)

    history: list[JsonObject] = []
    proposals: list[JsonObject] = []
    seen_masks: set[str] = set()
    for candidate in range(1, MAX_CANDIDATES + 1):
        prompt: str = localization_prompt(sample, prompts, info, history)
        stage: str = "localize" if candidate == 1 else "repair"
        reply: MuseReply = call_model(
            client=client,
            sample_id=sample.sample_id,
            stage=stage,
            candidate=candidate,
            vote=None,
            effort="max",
            prompt=prompt,
            file_id=canonical_file,
            media_sha256=canonical_digest,
            calls=calls,
        )
        proposal_record: JsonObject = {
            "candidate": candidate,
            "raw_text": reply.text,
            "parsed": None,
            "development": None,
            "confirmation": None,
        }
        try:
            localization: Localization = parse_localization(
                sample, reply.text, info.duration_seconds
            )
        except (ValueError, json.JSONDecodeError) as error:
            failure_code: str = (
                range_failure_code(error)
                if isinstance(error, ValueError)
                else "invalid_json"
            )
            failure: str = f"{failure_code}:{str(error)[:240]}"
            guess: JsonObject | None = salvage_range_guesses(reply.text)
            proposal_record["failures"] = [failure]
            proposal_record["sanitized_guess"] = guess
            proposals.append(proposal_record)
            history.append(
                {"candidate": candidate, "guess": guess, "failures": [failure]}
            )
            continue
        proposal_record["parsed"] = localization.parsed
        if localization.preferred_mode == "uncertain":
            proposal_record["interpretation_validation"] = {
                "file_timeline": "structural_only",
                "on_screen_display": "structural_only",
            }
            proposals.append(proposal_record)
            record: JsonObject = {
                **base_record,
                "outcome": "ambiguous",
                "reason": "timestamp_mode_uncertain",
                "candidate": candidate,
                "final_ranges": None,
                "preferred_mode": "uncertain",
                "validated_mode": None,
                "necessity_verified": False,
                "proposals": proposals,
                "calls": calls,
            }
            return PipelineResult("ambiguous", "timestamp_mode_uncertain", record)
        if localization.preferred_mode is not None:
            alternate_mode: str = (
                "on_screen_display"
                if localization.preferred_mode == "file_timeline"
                else "file_timeline"
            )
            proposal_record["interpretation_validation"] = {
                localization.preferred_mode: "pending",
                alternate_mode: "structural_only",
            }
        ranges_json: list[JsonObject] = [
            dataclasses.asdict(item) for item in localization.ranges
        ]
        mask_key: str = compact_json(ranges_json)
        if mask_key in seen_masks:
            failure = "duplicate_previous_proposal"
            sanitized_guess: JsonObject | None = salvage_range_guesses(
                compact_json(localization.parsed)
            )
            proposal_record["failures"] = [failure]
            proposal_record["sanitized_guess"] = sanitized_guess
            proposals.append(proposal_record)
            history.append(
                {
                    "candidate": candidate,
                    "guess": sanitized_guess,
                    "failures": [failure],
                }
            )
            continue
        seen_masks.add(mask_key)
        candidate_digest: str = mask_digest(canonical_digest, mask_key)
        sample_directory: str = sha256_bytes(sample.sample_id.encode("utf-8"))[:16]
        masked_dir: Path = output_dir / "media" / "masked" / sample_directory
        selected_path: Path = (
            masked_dir / f"c{candidate}_{candidate_digest}_selected.mp4"
        )
        selected_digest, selected_info = render_mask(
            canonical_path, localization.ranges, selected_path, selected_only=True
        )
        complement_path: Path | None = None
        complement_digest: str | None = None
        complement_info: VideoInfo | None = None
        if require_complement:
            complement_path = (
                masked_dir / f"c{candidate}_{candidate_digest}_complement.mp4"
            )
            complement_digest, complement_info = render_mask(
                canonical_path,
                localization.ranges,
                complement_path,
                selected_only=False,
            )
        proposal_record["selected_video_filename"] = selected_path.name
        proposal_record["complement_video_filename"] = (
            complement_path.name if complement_path is not None else None
        )
        tolerance: float = 2.0 / max(1.0, frame_rate_hz(info.frame_rate))
        if abs(selected_info.duration_seconds - info.duration_seconds) > tolerance:
            raise RuntimeError("selected mask changed video duration")
        if complement_info is not None and (
            abs(complement_info.duration_seconds - info.duration_seconds) > tolerance
        ):
            raise RuntimeError("complement mask changed video duration")
        development_passed, failures, development = validation_votes(
            sample=sample,
            candidate=candidate,
            prefix="development",
            answer_prompt=answer_prompt,
            selected_path=selected_path,
            selected_digest=selected_digest,
            complement_path=complement_path,
            complement_digest=complement_digest,
            require_complement=require_complement,
            store=store,
            client=client,
            calls=calls,
            get_or_upload_function=get_or_upload,
            call_model_function=call_model,
        )
        proposal_record["development"] = development
        if not development_passed:
            if localization.preferred_mode is not None:
                cast(dict[str, str], proposal_record["interpretation_validation"])[
                    localization.preferred_mode
                ] = "development_failed"
            proposal_record["failures"] = failures
            sanitized_guess = salvage_range_guesses(compact_json(localization.parsed))
            proposal_record["sanitized_guess"] = sanitized_guess
            proposals.append(proposal_record)
            history.append(
                {
                    "candidate": candidate,
                    "guess": sanitized_guess,
                    "failures": failures,
                }
            )
            continue
        confirmed, confirmation_failures, confirmation = validation_votes(
            sample=sample,
            candidate=candidate,
            prefix="confirmation",
            answer_prompt=answer_prompt,
            selected_path=selected_path,
            selected_digest=selected_digest,
            complement_path=complement_path,
            complement_digest=complement_digest,
            require_complement=require_complement,
            store=store,
            client=client,
            calls=calls,
            get_or_upload_function=get_or_upload,
            call_model_function=call_model,
        )
        proposal_record["confirmation"] = confirmation
        if localization.preferred_mode is not None:
            cast(dict[str, str], proposal_record["interpretation_validation"])[
                localization.preferred_mode
            ] = ("confirmed" if confirmed else "confirmation_failed")
        proposals.append(proposal_record)
        outcome: str = "accepted" if confirmed else "rejected"
        reason: str = "confirmed" if confirmed else "+".join(confirmation_failures)
        record = {
            **base_record,
            "outcome": outcome,
            "reason": reason,
            "candidate": candidate,
            "final_ranges": ranges_json if confirmed else None,
            "preferred_mode": localization.preferred_mode,
            "validated_mode": localization.preferred_mode if confirmed else None,
            "necessity_verified": confirmed and require_complement,
            "proposals": proposals,
            "calls": calls,
        }
        return PipelineResult(outcome, reason, record)
    record = {
        **base_record,
        "outcome": "rejected",
        "reason": "candidate_limit_exhausted",
        "candidate": None,
        "final_ranges": None,
        "preferred_mode": None,
        "proposals": proposals,
        "calls": calls,
    }
    return PipelineResult("rejected", "candidate_limit_exhausted", record)


def process_sample(
    *,
    ordinal: int,
    sample: Sample,
    output_dir: Path,
    prompts: PromptBundle,
    store: WorkerStore,
    client: Client,
    key_fingerprint: str,
    logger: logging.Logger,
) -> bool:
    """Resume or restart one entire sample and publish one atomic result.

    Args:
        ordinal (int): Priority-sorted sample position.
        sample (Sample): Routed sample.
        output_dir (Path): v3 artifact root.
        prompts (PromptBundle): Loaded Markdown templates.
        store (WorkerStore): Process-local state.
        client (Client): Process-local API client.
        key_fingerprint (str): Non-secret assigned-key identity.
        logger (logging.Logger): Worker logger.

    Returns:
        bool: True for a completed sample, false for a retryable failure.
    """
    if store.already_succeeded(sample):
        return True
    store.mark_running(ordinal, sample, key_fingerprint)
    try:
        result: PipelineResult = execute_pipeline(
            sample=sample,
            output_dir=output_dir,
            prompts=prompts,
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
        # A per-sample fault (a video ffmpeg cannot decode, a mask that changed
        # duration, an unexpected response shape, a transient fork/file-limit
        # error under load) must not strand the rest of this worker's shard.
        # Record it; a rerun retries the whole sample. The monitor watches the
        # failure rate and free disk space for run-wide problems.
        message = f"{type(error).__name__}:{str(error)[:400]}"
        store.mark_failed(sample.sample_id, message)
        logger.exception("sample=%s failed=%s", sample.sample_id, message)
        return False
    store.mark_succeeded(sample.sample_id, result)
    return True


def configure_logger(path: Path) -> logging.Logger:
    """Create one process-local file logger.

    Each spawned worker process runs exactly one worker, so a fixed name is
    unique within the process. Child loggers such as ``m62.v3.calls`` (retry
    messages) propagate into the same file.

    Args:
        path (Path): Log file path.

    Returns:
        logging.Logger: Configured logger.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    logger: logging.Logger = logging.getLogger("m62.v3")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler: logging.FileHandler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger


def worker_main(
    worker_id: int,
    api_key: str,
    samples: list[tuple[int, Sample]],
    output_dir: Path,
    prompts: PromptBundle,
    base_url: str,
) -> None:
    """Run one sequential, process-local sample shard.

    Args:
        worker_id (int): Stable worker number.
        api_key (str): This process's fixed credential.
        samples (list[tuple[int, Sample]]): Ordered sample shard.
        output_dir (Path): v3 artifact root.
        prompts (PromptBundle): Loaded templates.
        base_url (str): Model API endpoint.

    Returns:
        None.
    """
    logger: logging.Logger = configure_logger(
        output_dir / "logs" / f"worker_{worker_id:03d}.log"
    )
    # The parent's run lease dies with the parent, but spawned workers do not.
    # A per-worker lease makes a relaunch fail loudly instead of running a
    # second copy of a shard next to a surviving orphan.
    lease_path: Path = output_dir / "workers" / f"worker_{worker_id:03d}.lock"
    lease_path.parent.mkdir(parents=True, exist_ok=True)
    lease: TextIO = lease_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lease.close()
        raise RuntimeError(f"worker {worker_id} is already running") from error
    # Stagger start-up so the workers sharing a key do not all send their
    # first request in the same second.
    time.sleep(WORKER_START_STAGGER_SECONDS * worker_id)
    store: WorkerStore = WorkerStore(
        output_dir / "workers" / f"worker_{worker_id:03d}.sqlite3"
    )
    client: MuseClient = MuseClient(api_key, base_url, connections=4)
    key_fingerprint: str = sha256_bytes(api_key.split("|", 2)[1].encode("utf-8"))[:16]
    try:
        # Uploads left by an interrupted earlier run are no longer needed.
        release_uploads(store, client)
        completed: int = 0
        previous_video: str | None = None
        for ordinal, sample in samples:
            # A shard keeps each video's questions together, so a new video
            # means the previous video's uploads will never be used again.
            if previous_video is not None and sample.video_key != previous_video:
                release_uploads(store, client)
            previous_video = sample.video_key
            success: bool = process_sample(
                ordinal=ordinal,
                sample=sample,
                output_dir=output_dir,
                prompts=prompts,
                store=store,
                client=client,
                key_fingerprint=key_fingerprint,
                logger=logger,
            )
            completed += 1
            if completed % 5 == 0 or completed == len(samples):
                logger.info(
                    "progress=%d/%d sample=%s completed=%s",
                    completed,
                    len(samples),
                    sample.sample_id,
                    success,
                )
    finally:
        release_uploads(store, client)
        client.close()
        store.close()
        lease.close()


def run(args: argparse.Namespace) -> None:
    """Load inputs, launch process-local workers, and merge their outputs.

    Args:
        args (argparse.Namespace): Validated command-line arguments.

    Returns:
        None.

    Raises:
        RuntimeError: If the immutable run contract changes or a worker exits.
    """
    manifest: Path = args.manifest.resolve()
    routes_path: Path = args.routes.resolve()
    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prompts: PromptBundle = load_prompts(args.prompt_dir.resolve())
    all_samples: list[Sample] = load_samples(manifest, routes_path)
    if args.count > len(all_samples):
        raise ValueError(
            f"requested {args.count} samples but only {len(all_samples)} are available"
        )
    samples: list[Sample] = all_samples[: args.count]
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
    # The fingerprint identifies each key's account segment; duplicate
    # accounts would be indistinguishable in the results.
    if len(set(key_fingerprints)) != len(key_fingerprints):
        raise ValueError("API keys must belong to distinct accounts")
    # Worker i always uses keys[worker_keys[i]], so each video stays on one key.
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
        "mask_version": MASK_VERSION,
        "count": len(samples),
        "processes": args.processes,
        "key_fingerprints": key_fingerprints,
        "worker_key_indices": worker_keys,
        "pipeline_config": {
            "votes_per_gate": VOTES,
            "gate_pass_threshold": 2,
            "max_candidates": MAX_CANDIDATES,
            "max_ranges": MAX_RANGES,
            "max_selected_fraction": MAX_SELECTED_FRACTION,
            "max_selected_seconds": MAX_SELECTED_SECONDS,
            "answer_reasoning_effort": "max",
            "localization_reasoning_effort": "max",
            "verification_reasoning_effort": "minimal",
            "question_only_complement_policy": "skip_when_three_of_three_correct",
            "timestamp_uncertain_policy": "retain_both_structural_only_no_primary",
            "max_safe_attempts": MAX_SAFE_ATTEMPTS,
            "max_ambiguous_attempts": MAX_AMBIGUOUS_ATTEMPTS,
            # Worker shards map to fixed SQLite files, so a changed partition
            # rule must not silently reuse an existing output directory.
            "partition_policy": PARTITION_POLICY,
        },
    }
    contract_path: Path = output_dir / "run_v3.json"
    if contract_path.exists():
        existing: object = json.loads(contract_path.read_text(encoding="utf-8"))
        if existing != contract:
            raise RuntimeError("v3 run contract changed; choose a new output directory")
    else:
        write_json(contract_path, contract)
    shards: list[list[tuple[int, Sample]]] = partition_samples(samples, args.processes)
    lease_path: Path = output_dir / "run_v3.lock"
    with lease_path.open("a+", encoding="utf-8") as lease:
        try:
            fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "another v3 runner owns this output directory"
            ) from error
        context: BaseContext = multiprocessing.get_context("spawn")
        processes: list[BaseProcess] = []
        for worker_id, shard in enumerate(shards):
            process: BaseProcess = context.Process(
                target=worker_main,
                args=(
                    worker_id,
                    keys[worker_keys[worker_id]],
                    shard,
                    output_dir,
                    prompts,
                    args.base_url,
                ),
                name=f"m62-v3-worker-{worker_id:03d}",
            )
            process.start()
            processes.append(process)
        for process in processes:
            process.join()
        failed_processes: list[str] = [
            process.name for process in processes if process.exitcode != 0
        ]
        if failed_processes:
            raise RuntimeError(f"v3 worker processes failed: {failed_processes}")
        counts: dict[str, int] = merge_worker_databases(output_dir, args.processes)
        write_json(output_dir / "summary_v3.json", counts)
        if counts.get("failed", 0):
            raise RuntimeError(
                f"{counts['failed']} samples failed; rerun to retry whole samples"
            )


def parse_worker_counts(text: str) -> tuple[int, ...]:
    """Parse the ``--workers-per-key`` value.

    Args:
        text (str): Comma-separated integers, e.g. ``"32,64,32"``.

    Returns:
        tuple[int, ...]: Worker count per key in key-file order.

    Raises:
        ValueError: If any item is not an integer.
    """
    return tuple(int(item) for item in text.split(","))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the v3 pilot command line.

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
    parser.add_argument(
        "--key-count",
        type=int,
        required=True,
        help="Explicit number of keys to use; workers receive them round-robin.",
    )
    parser.add_argument(
        "--workers-per-key",
        type=parse_worker_counts,
        default=None,
        help=(
            "Optional comma-separated worker count per key in key-file order, "
            "e.g. 32,64,32; must add up to --processes. Replaces round-robin "
            "so a key with a higher rate limit gets a larger share of videos."
        ),
    )
    parser.add_argument(
        "--prompt-dir", type=Path, default=Path(__file__).with_name("prompts")
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args: argparse.Namespace = parser.parse_args(argv)
    if args.count <= 0:
        parser.error("--count must be positive")
    if args.processes <= 0:
        parser.error("--processes must be positive")
    if args.key_count <= 0:
        parser.error("--key-count must be positive")
    return args


def main(argv: list[str] | None = None) -> None:
    """Run the v3 distillation pilot.

    Args:
        argv (list[str] | None): Optional explicit argument vector.

    Returns:
        None.
    """
    run(parse_args(argv))


if __name__ == "__main__":
    main()
