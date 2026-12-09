# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Read authenticated old mask evidence without running or mutating a model.

Published payloads and successful transient checkpoints can supply the exact
CPU-FP32 reference grid and Qwen observations for a new candidate lineage.
Source ledgers are read as ordinary files: their locks and crash-gap outcomes
belong to the original worker. Mutable proof files can separately be frozen
under the destination run before imported evidence is published.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import cast

import torch
from m721.artifact.boundary import ImportedEvaluationRecord, SourceFileIdentity
from m721.artifact.rows import (
    ArtifactContract,
    AttemptRow,
    CandidateRow,
    canonical_json,
    CONTEXT_SCHEMA,
    ContextRow,
    EVALUATION_SCHEMA,
    EvaluationRow,
)
from m721.artifact.shard import (
    _read_manifest,
    _read_rows,
    SHARD_MANIFEST_SCHEMA_VERSION,
    validate_shard,
    validate_video_commit,
    ValidatedShard,
    ValidatedVideoCommit,
    VIDEO_MANIFEST_SCHEMA_VERSION,
)
from m721.contract import sha256_file
from m721.inference.masks import reference_logits_sha256
from m721.inference.state import (
    _checkpoint_key,
    _fsync_directory,
    _load_checkpoint,
    _load_json,
    _validate_context_plan_logps,
    CONTEXT_PLAN_SCHEMA_VERSION,
    ContextPlan,
    MASK_RESULT_SCHEMA_VERSION,
    MaskResult,
    MEDIA_FRAME_BINDING_SCHEMA_VERSION,
    PhysicalMaskPlan,
    QWEN_HIDDEN_TENSOR_NAME,
    QwenObservation,
    REFERENCE_SCORES_TENSOR_NAME,
)
from safetensors.torch import load_file


@dataclass(frozen=True)
class ReusedObservation:
    """One old successful Qwen call and its independently verifiable proof.

    Attributes:
        evaluation (EvaluationRow): Original physical evaluation row.
        observation (QwenObservation): Original Qwen output and BF16 vector.
        provenance (ImportedEvaluationRecord): Original successful attempt proof.
    """

    evaluation: EvaluationRow
    observation: QwenObservation
    provenance: ImportedEvaluationRecord


@dataclass(frozen=True, eq=False)
class SourceEvidence:
    """Stored scores and compatible old observations for one exact context.

    Attributes:
        context (ContextRow): Original exact input and action geometry.
        reference_logits_fp32 (torch.Tensor): Owned CPU-FP32 ``(L, gh, gw)`` grid.
        observations (Mapping[str, ReusedObservation]): Successful calls by mask ID.
    """

    context: ContextRow
    reference_logits_fp32: torch.Tensor  # (L, gh, gw)
    observations: Mapping[str, ReusedObservation]


def _check_contract(source: ArtifactContract, expected: ArtifactContract) -> None:
    """Require the same plan, models, and phase while allowing the old profile.

    Args:
        source (ArtifactContract): Contract stored by the old worker.
        expected (ArtifactContract): Destination worker's authenticated contract.

    Returns:
        None.

    Raises:
        ValueError: If a source is outside the supported old lineages.
    """
    if (
        source.candidate_profile not in {"legacy16", "topk_dense9"}
        or replace(source, candidate_profile=expected.candidate_profile) != expected
    ):
        raise ValueError("source plan/model/shard contract differs")


def _read_attempts(path: Path, contract: ArtifactContract) -> tuple[AttemptRow, ...]:
    """Read an atomically published ledger without creating its lock file.

    Args:
        path (Path): Existing source ledger.
        contract (ArtifactContract): Original owner of all attempt rows.

    Returns:
        tuple[AttemptRow, ...]: Canonical contiguous rows, including old failures.

    Raises:
        ValueError: If the ledger, ordering, or contract is malformed.
    """
    sha256_file(path)
    rows: list[AttemptRow] = []
    text: str = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        row: AttemptRow = AttemptRow.from_dict(json.loads(line))
        if line != canonical_json(row.to_dict()):
            raise ValueError("source attempt ledger is noncanonical")
        rows.append(row)
    if text and not text.endswith("\n"):
        raise ValueError("source attempt ledger lacks its final newline")
    if tuple(row.ordinal for row in rows) != tuple(range(len(rows))) or len(
        {row.attempt_id for row in rows}
    ) != len(rows):
        raise ValueError("source attempt ordinals/identities differ")
    ceilings: set[int] = {row.max_attempts for row in rows}
    if len(ceilings) > 1 or (ceilings and len(rows) > next(iter(ceilings))):
        raise ValueError("source attempt ceiling differs")
    if any(
        row.shard_id != contract.shard_id
        or row.evaluation_contract_sha256 != contract.evaluation_contract_sha256
        for row in rows
    ):
        raise ValueError("source attempt binding differs")
    return tuple(rows)


def _identity(path: Path, kind: str) -> SourceFileIdentity:
    """Bind a regular proof file to its exact bytes.

    Args:
        path (Path): Absolute source path.
        kind (str): Semantic proof-file kind.

    Returns:
        SourceFileIdentity: Absolute path, digest, and kind.
    """
    return SourceFileIdentity(str(path), sha256_file(path), kind)


@lru_cache(maxsize=2)
def _cached_shard(path: Path, manifest_sha256: str) -> ValidatedShard:
    """Keep at most the current two source shards' validated tensors in memory.

    Args:
        path (Path): Immutable published source shard.
        manifest_sha256 (str): Cache key authenticating its manifest incarnation.

    Returns:
        ValidatedShard: Deeply validated stored payload and actual attempts.
    """
    if sha256_file(path / "manifest.json") != manifest_sha256:
        raise ValueError("source shard manifest changed during lookup")
    return validate_shard(path)


@lru_cache(maxsize=2)
def _cached_video(path: Path, manifest_sha256: str) -> ValidatedVideoCommit:
    """Keep at most two immutable source video payloads for repeated questions.

    Args:
        path (Path): Published source video commit.
        manifest_sha256 (str): Exact manifest incarnation.

    Returns:
        ValidatedVideoCommit: Deeply validated stored payload.
    """
    if sha256_file(path / "manifest.json") != manifest_sha256:
        raise ValueError("source video manifest changed during lookup")
    return validate_video_commit(path)


def _context_plan(path: Path) -> tuple[ArtifactContract, ContextPlan]:
    """Parse an old single-tensor context checkpoint without a ResumeStore.

    Args:
        path (Path): Existing old context-plan safetensors file.

    Returns:
        tuple[ArtifactContract, ContextPlan]: Exact owner, raw scores, and masks.

    Raises:
        ValueError: If checkpoint identities or score probabilities disagree.
    """
    metadata: dict[str, object]
    scores: torch.Tensor  # (L, gh, gw)
    metadata, scores = _load_checkpoint(path, REFERENCE_SCORES_TENSOR_NAME)
    if metadata.get("schema_version") != CONTEXT_PLAN_SCHEMA_VERSION:
        raise ValueError("source context-plan schema differs")
    contract: ArtifactContract = ArtifactContract.from_dict(metadata["contract"])
    payload: dict[str, object] = cast(dict[str, object], metadata["plan"])
    plan: ContextPlan = ContextPlan(
        ContextRow.from_dict(payload["context"]),
        tuple(
            CandidateRow.from_dict(row)
            for row in cast(Sequence[object], payload["candidates"])
        ),
        tuple(
            PhysicalMaskPlan.from_dict(row)
            for row in cast(Sequence[object], payload["physical_masks"])
        ),
        scores,
        candidate_profile=contract.candidate_profile,
    )
    if payload.get("candidate_profile", "legacy16") != contract.candidate_profile:
        raise ValueError("source context-plan profile differs")
    if payload.get("reference_scores_sha256") != reference_logits_sha256(scores):
        raise ValueError("source context-plan score digest differs")
    _validate_context_plan_logps(plan)
    return contract, plan


def _observation(row: EvaluationRow, hidden: torch.Tensor) -> QwenObservation:
    """Attach the stored BF16 vector to one normalized Qwen output row.

    Args:
        row (EvaluationRow): Original physical evaluation.
        hidden (torch.Tensor): Original CPU-BF16 ``(hidden_size,)`` vector.

    Returns:
        QwenObservation: Original model output, without an invented local call.
    """
    return QwenObservation(
        row.evaluation_id,
        row.option_token_ids,
        row.option_logits,
        row.selected_label,
        row.correct,
        row.gold_full_vocab_probability,
        row.output_token_id,
        row.output_token_text,
        row.answer_position,
        hidden.clone(),
        row.qwen_forward_seconds,
    )


@lru_cache(maxsize=4)
def _proof_rows(
    path: Path, digest: str, kind: str
) -> tuple[ContextRow | CandidateRow | EvaluationRow, ...]:
    """Reuse current source Parquet proofs across imported evaluations.

    Args:
        path (Path): Immutable or frozen proof path.
        digest (str): Authenticated incarnation included in the cache key.
        kind (str): Context or evaluation row kind.

    Returns:
        tuple[ContextRow | CandidateRow | EvaluationRow, ...]: Exact-schema rows.
    """
    del digest
    return _read_rows(
        path,
        CONTEXT_SCHEMA if kind == "context_rows" else EVALUATION_SCHEMA,
        ContextRow if kind == "context_rows" else EvaluationRow,
    )


@lru_cache(maxsize=4)
def _proof_tensors(path: Path, digest: str) -> dict[str, torch.Tensor]:
    """Reuse at most two source shards' score and hidden proof tensors.

    Args:
        path (Path): Immutable or frozen safetensors proof.
        digest (str): Authenticated incarnation included in the cache key.

    Returns:
        dict[str, torch.Tensor]: CPU grids ``(L,gh,gw)`` or hidden vectors ``(D,)``.
    """
    del digest
    return load_file(path, device="cpu")


def _reused(
    context: ContextRow,
    scores: torch.Tensor,
    row: EvaluationRow,
    observation: QwenObservation,
    attempt: AttemptRow,
    contract: ArtifactContract,
    files: tuple[SourceFileIdentity, ...],
) -> ReusedObservation:
    """Validate exact source membership before recording imported provenance.

    Args:
        context (ContextRow): Original normalized input.
        scores (torch.Tensor): CPU-FP32 ``(L, gh, gw)`` grid.
        row (EvaluationRow): Original evaluated packed mask.
        observation (QwenObservation): Corresponding Qwen output and vector.
        attempt (AttemptRow): Actual old succeeded reservation.
        contract (ArtifactContract): Original source owner.
        files (tuple[SourceFileIdentity, ...]): Replayable proof file identities.

    Returns:
        ReusedObservation: Truthful source evaluation and provenance.

    Raises:
        ValueError: If a row lacks its exact successful source attempt.
    """
    if (
        attempt.status != "succeeded"
        or attempt.attempt_id != row.attempt_id
        or attempt.context_id != context.context_id
        or attempt.evaluation_id != row.evaluation_id
        or row.context_id != context.context_id
        or row.option_labels != context.choice_labels
        or row.correct != (row.selected_label == context.gold_label)
        or row.mask_shape != context.fine_grid_shape
        or row.coarse_tokens != math.prod(context.coarse_grid_shape)
    ):
        raise ValueError("source evaluation lacks matching successful evidence")
    return ReusedObservation(
        row,
        observation,
        ImportedEvaluationRecord(
            row, attempt, contract, context, reference_logits_sha256(scores), files
        ),
    )


def _frame_binding(
    state_root: Path,
    context: ContextRow,
    contract: ArtifactContract,
    digest: str | None,
    shape: tuple[int, ...] | None,
    media_id: str | None,
) -> tuple[SourceFileIdentity, ...]:
    """Compare an existing source decoded-frame binding without creating one.

    Args:
        state_root (Path): Original shard-local state directory.
        context (ContextRow): Exact input context.
        contract (ArtifactContract): Original source contract.
        digest (str | None): Current decoded-frame hash when comparison is required.
        shape (tuple[int, ...] | None): Current ``(F,H,W,3)`` frame shape.
        media_id (str | None): Exact planned media identity, if already available.

    Returns:
        tuple[SourceFileIdentity, ...]: Matching binding proof, when present.

    Raises:
        ValueError: If supplied current frames lack a matching old binding.
    """
    root: Path = state_root / "media_frame_bindings"
    paths: tuple[Path, ...] = ()
    if root.exists():
        if root.is_symlink() or not root.is_dir():
            raise ValueError("source frame binding root is not a real directory")
        paths = (
            (root / f"{_checkpoint_key(contract.plan_sha256, media_id)}.json",)
            if media_id is not None
            else tuple(sorted(root.iterdir()))
        )
    for path in paths:
        if not path.exists() and not path.is_symlink():
            continue
        if path.name.startswith("."):
            continue
        payload: dict[str, object] = _load_json(path)
        if context.context_id not in cast(
            Sequence[str], payload.get("context_ids", ())
        ):
            continue
        if (
            payload.get("schema_version") != MEDIA_FRAME_BINDING_SCHEMA_VERSION
            or ArtifactContract.from_dict(payload["contract"]) != contract
            or payload.get("frames_dtype") != "torch.uint8"
            or (media_id is not None and payload.get("media_id") != media_id)
            or (digest is not None and payload.get("frames_sha256") != digest)
            or (
                shape is not None
                and tuple(cast(Sequence[int], payload["frames_shape"])) != shape
            )
        ):
            raise ValueError("source decoded-frame binding differs")
        return (_identity(path, "media_binding"),)
    if digest is not None or shape is not None:
        raise ValueError("source evidence lacks an authenticated decoded-frame binding")
    return ()


def _load_one_source(
    run_root: Path,
    expected: ArtifactContract,
    context: ContextRow,
    digest: str | None,
    shape: tuple[int, ...] | None,
    media_id: str | None,
) -> SourceEvidence | None:
    """Prefer finalized payloads, then a video commit, then transient state.

    Args:
        run_root (Path): One explicitly selected old run.
        expected (ArtifactContract): New worker's plan and model pins.
        context (ContextRow): Exact requested input.
        digest (str | None): Current decoded-frame hash.
        shape (tuple[int, ...] | None): Current decoded-frame shape.
        media_id (str | None): Exact planned media identity.

    Returns:
        SourceEvidence | None: Available old evidence for the requested input.
    """
    state_root: Path = run_root / "state" / expected.shard_id
    final: Path = run_root / "shards" / expected.shard_id
    published: ValidatedShard | ValidatedVideoCommit | None = None
    if final.exists() or final.is_symlink():
        published = _cached_shard(final, sha256_file(final / "manifest.json"))
    else:
        videos: Path = state_root / "videos"
        if videos.exists():
            if videos.is_symlink() or not videos.is_dir():
                raise ValueError("source video-commit root is not a real directory")
            for path in sorted(videos.iterdir()):
                if path.name.startswith("."):
                    continue
                manifest: dict[str, object] = _load_json(path / "manifest.json")
                if context.context_id in cast(
                    Sequence[str], manifest.get("context_ids", ())
                ):
                    published = _cached_video(path, sha256_file(path / "manifest.json"))
                    break
    observations: dict[str, ReusedObservation] = {}
    if published is not None:
        contract: ArtifactContract = published.manifest.contract
        _check_contract(contract, expected)
        matches: tuple[ContextRow, ...] = tuple(
            row
            for row in published.data.contexts
            if row.context_id == context.context_id
        )
        if not matches:
            return None
        if matches != (context,):
            raise ValueError("source context differs from the current exact input")
        scores: torch.Tensor = published.data.reference_scores[
            context.reference_scores_key
        ]  # (L, gh, gw)
        bindings: tuple[SourceFileIdentity, ...] = _frame_binding(
            state_root, context, contract, digest, shape, media_id
        )
        payload_kinds: dict[str, str] = {
            "contexts.parquet": "context_rows",
            "evaluations.parquet": "evaluation_rows",
            "reference_scores.safetensors": "reference_scores",
            "qwen_hidden.safetensors": "qwen_hidden",
        }
        files: tuple[SourceFileIdentity, ...] = tuple(
            _identity(published.path / name, kind)
            for name, kind in payload_kinds.items()
        ) + (
            _identity(
                published.path / "manifest.json",
                (
                    "shard_manifest"
                    if isinstance(published, ValidatedShard)
                    else "video_manifest"
                ),
            ),
        )
        if isinstance(published, ValidatedShard):
            attempts: tuple[AttemptRow, ...] = published.attempts
            files += (_identity(published.path / "attempts.jsonl", "attempt_rows"),)
        else:
            attempts = _read_attempts(state_root / "attempts.jsonl", contract)
            files += (_identity(state_root / "attempts.jsonl", "attempt_ledger"),)
        files += bindings
        by_attempt: dict[str, AttemptRow] = {row.attempt_id: row for row in attempts}
        for row in published.data.evaluations:
            if row.context_id != context.context_id:
                continue
            attempt: AttemptRow | None = by_attempt.get(row.attempt_id)
            if attempt is None or attempt.status != "succeeded":
                continue
            observation: QwenObservation = _observation(
                row, published.data.qwen_hidden[row.qwen_hidden_key]
            )
            observations[row.evaluation_id] = _reused(
                context, scores, row, observation, attempt, contract, files
            )
        return SourceEvidence(context, scores.clone(), observations)

    plan_path: Path = (
        state_root
        / "context_plans"
        / f"{_checkpoint_key(expected.plan_sha256, context.context_id)}.safetensors"
    )
    if not plan_path.exists() and not plan_path.is_symlink():
        return None
    contract, plan = _context_plan(plan_path)
    _check_contract(contract, expected)
    if plan.context != context:
        raise ValueError("source transient context differs from current input")
    bindings = _frame_binding(state_root, context, contract, digest, shape, media_id)
    ledger: Path = state_root / "attempts.jsonl"
    if ledger.exists() or ledger.is_symlink():
        attempts = _read_attempts(ledger, contract)
        files = (
            _identity(plan_path, "context_plan"),
            _identity(ledger, "attempt_ledger"),
        ) + bindings
        by_attempt = {row.attempt_id: row for row in attempts}
        for physical in plan.physical_masks:
            mask_path: Path = (
                state_root
                / "mask_results"
                / f"{_checkpoint_key(contract.evaluation_contract_sha256, context.context_id, physical.evaluation_id)}.safetensors"
            )
            if not mask_path.exists() and not mask_path.is_symlink():
                continue
            metadata: dict[str, object]
            hidden: torch.Tensor  # (hidden_size,)
            metadata, hidden = _load_checkpoint(mask_path, QWEN_HIDDEN_TENSOR_NAME)
            if (
                metadata.get("schema_version") != MASK_RESULT_SCHEMA_VERSION
                or ArtifactContract.from_dict(metadata["contract"]) != contract
                or metadata.get("context_id") != context.context_id
            ):
                raise ValueError("source mask-result identity differs")
            reserved: AttemptRow = AttemptRow.from_dict(metadata["attempt"])
            attempt = by_attempt.get(reserved.attempt_id)
            if attempt is None or attempt.status != "succeeded":
                continue
            if (
                replace(
                    attempt, status="reserved", finished_at_unix=None, error_type=None
                )
                != reserved
            ):
                raise ValueError("source successful attempt differs from reservation")
            observation = QwenObservation.from_metadata(metadata["observation"], hidden)
            row = MaskResult(
                context.context_id, attempt, observation
            ).to_evaluation_row(context, physical)
            observations[row.evaluation_id] = _reused(
                context,
                plan.reference_scores_fp32,
                row,
                observation,
                attempt,
                contract,
                files + (_identity(mask_path, "mask_result"),),
            )
    return SourceEvidence(context, plan.reference_scores_fp32.clone(), observations)


def load_source_context(
    run_roots: Sequence[Path],
    *,
    expected_contract: ArtifactContract,
    context: ContextRow,
    decoded_frames_sha256: str | None = None,
    decoded_frames_shape: tuple[int, ...] | None = None,
    media_id: str | None = None,
) -> SourceEvidence | None:
    """Read and merge compatible old evidence, without source writes or models.

    Root order determines retained provenance for identical Qwen results.
    Historical attempt IDs/timings may differ; actual output and hidden vectors
    must match exactly. Scores and input identities must also match exactly.

    Args:
        run_roots (Sequence[Path]): Ordered absolute old run roots.
        expected_contract (ArtifactContract): Destination plan and model pins.
        context (ContextRow): Exact current input and geometry.
        decoded_frames_sha256 (str | None): Optional current uint8 frame digest.
        decoded_frames_shape (tuple[int, ...] | None): Optional ``(F,H,W,3)`` shape.
        media_id (str | None): Optional planned media ID for direct binding lookup.

    Returns:
        SourceEvidence | None: Owned raw logits and compatible successful outputs.

    Raises:
        ValueError: If paths, identities, stored scores, or old outputs disagree.
    """
    merged: SourceEvidence | None = None
    observations: dict[str, ReusedObservation] = {}
    for root in run_roots:
        if not root.is_absolute() or root.is_symlink():
            raise ValueError("source run roots must be absolute and nonsymlink")
        evidence: SourceEvidence | None = None
        # Video publication precedes transient cleanup. Re-read the hierarchy
        # once if a checkpoint disappears during the read; persistent malformed
        # evidence still fails instead of falling back to a new scorer call.
        for lookup_index in range(2):
            try:
                evidence = _load_one_source(
                    root,
                    expected_contract,
                    context,
                    decoded_frames_sha256,
                    decoded_frames_shape,
                    media_id,
                )
            except (RuntimeError, OSError):
                if lookup_index == 1:
                    raise
                continue
            if evidence is not None:
                break
        if evidence is None:
            continue
        if merged is not None and not torch.equal(
            merged.reference_logits_fp32, evidence.reference_logits_fp32
        ):
            raise ValueError("source reference score grids disagree")
        if merged is None:
            merged = evidence
        for evaluation_id, imported in evidence.observations.items():
            prior: ReusedObservation | None = observations.get(evaluation_id)
            if prior is not None:
                left: EvaluationRow = replace(
                    prior.evaluation,
                    attempt_id=imported.evaluation.attempt_id,
                    qwen_forward_seconds=imported.evaluation.qwen_forward_seconds,
                )
                if left != imported.evaluation or not torch.equal(
                    prior.observation.hidden_bf16, imported.observation.hidden_bf16
                ):
                    raise ValueError("source Qwen output evidence disagrees")
            else:
                observations[evaluation_id] = imported
    return (
        None
        if merged is None
        else SourceEvidence(context, merged.reference_logits_fp32, observations)
    )


def freeze_imported_source(
    record: ImportedEvaluationRecord, *, proof_root: Path, staging_token: str
) -> ImportedEvaluationRecord:
    """Freeze mutable source proof bytes in an authorized destination store.

    Immutable published shard/video payloads retain their original paths.
    Checkpoints and ledgers are copied by content hash because their original
    workers may replace or remove those files after this read.

    Args:
        record (ImportedEvaluationRecord): Authenticated original evidence.
        proof_root (Path): Absolute destination-run proof directory.
        staging_token (str): Destination job/restart token for incomplete files.

    Returns:
        ImportedEvaluationRecord: Same historical facts with durable proof paths.

    Raises:
        ValueError: If a source changed or a destination path is unsafe.
    """
    if (
        not proof_root.is_absolute()
        or proof_root.is_symlink()
        or not staging_token
        or any(
            character
            not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
            for character in staging_token
        )
    ):
        raise ValueError("proof root or staging token is unsafe")
    proof_root.mkdir(parents=True, exist_ok=True)
    frozen: list[SourceFileIdentity] = []
    for identity in record.source_files:
        source: Path = Path(identity.path)
        if identity.kind not in {
            "attempt_ledger",
            "context_plan",
            "mask_result",
            "media_binding",
        }:
            if sha256_file(source) != identity.sha256:
                raise ValueError("source proof changed before freezing")
            frozen.append(identity)
            continue
        destination: Path = proof_root / identity.sha256
        if not destination.exists() and not destination.is_symlink():
            if sha256_file(source) != identity.sha256:
                raise ValueError("source proof changed before freezing")
            temporary: Path = (
                proof_root
                / f".{identity.sha256}.{staging_token}.{uuid.uuid4().hex}.incomplete"
            )
            try:
                with source.open("rb") as original, temporary.open("xb") as output:
                    shutil.copyfileobj(original, output)
                    output.flush()
                    os.fsync(output.fileno())
                if sha256_file(temporary) != identity.sha256:
                    raise ValueError("source proof changed while freezing")
                temporary.chmod(0o444)
                os.replace(temporary, destination)
                _fsync_directory(proof_root)
            finally:
                temporary.unlink(missing_ok=True)
        if sha256_file(destination) != identity.sha256:
            raise ValueError("destination proof bytes differ")
        frozen.append(
            SourceFileIdentity(str(destination), identity.sha256, identity.kind)
        )
    return replace(record, source_files=tuple(frozen))


def _validate_imported_source(
    record: ImportedEvaluationRecord, *, verify_file_hashes: bool = True
) -> tuple[ContextRow, torch.Tensor, EvaluationRow, QwenObservation]:
    """Replay source-file membership for an imported successful Qwen call.

    Args:
        record (ImportedEvaluationRecord): Claimed original rows and proof files.
        verify_file_hashes (bool): False only after the caller hashes all proofs.

    Returns:
        tuple[ContextRow, torch.Tensor, EvaluationRow, QwenObservation]: Proven
            context, CPU-FP32 ``(L,gh,gw)`` logits, evaluation, and Qwen vector.

    Raises:
        ValueError: If hashes, membership, or original successful facts differ.
    """
    files: dict[str, SourceFileIdentity] = {
        item.kind: item for item in record.source_files
    }
    if len(files) != len(record.source_files):
        raise ValueError("source proof kinds are duplicated")
    if verify_file_hashes:
        for item in record.source_files:
            if sha256_file(Path(item.path)) != item.sha256:
                raise ValueError("source proof digest differs")
    contract: ArtifactContract
    context: ContextRow
    scores: torch.Tensor  # (L, gh, gw)
    row: EvaluationRow
    observation: QwenObservation
    if "context_plan" in files:
        contract, plan = _context_plan(Path(files["context_plan"].path))
        context = plan.context
        scores = plan.reference_scores_fp32
        metadata: dict[str, object]
        hidden: torch.Tensor  # (hidden_size,)
        metadata, hidden = _load_checkpoint(
            Path(files["mask_result"].path), QWEN_HIDDEN_TENSOR_NAME
        )
        if (
            metadata.get("schema_version") != MASK_RESULT_SCHEMA_VERSION
            or ArtifactContract.from_dict(metadata["contract"]) != contract
            or metadata.get("context_id") != context.context_id
        ):
            raise ValueError("source mask-result proof owner differs")
        reserved: AttemptRow = AttemptRow.from_dict(metadata["attempt"])
        observation = QwenObservation.from_metadata(metadata["observation"], hidden)
        physical: PhysicalMaskPlan = next(
            mask
            for mask in plan.physical_masks
            if mask.evaluation_id == record.original_evaluation.evaluation_id
        )
        attempts: tuple[AttemptRow, ...] = _read_attempts(
            Path(files["attempt_ledger"].path), contract
        )
        attempt: AttemptRow = next(
            item for item in attempts if item.attempt_id == reserved.attempt_id
        )
        if (
            replace(attempt, status="reserved", finished_at_unix=None, error_type=None)
            != reserved
        ):
            raise ValueError("source reservation proof differs from actual attempt")
        row = MaskResult(context.context_id, attempt, observation).to_evaluation_row(
            context, physical
        )
    else:
        manifest_kind: str = (
            "shard_manifest" if "shard_manifest" in files else "video_manifest"
        )
        schema: str = (
            SHARD_MANIFEST_SCHEMA_VERSION
            if manifest_kind == "shard_manifest"
            else VIDEO_MANIFEST_SCHEMA_VERSION
        )
        manifest: dict[str, object] = _read_manifest(
            Path(files[manifest_kind].path), schema
        )
        contract = ArtifactContract.from_dict(manifest["contract"])
        payload_hashes: Mapping[str, str] = cast(Mapping[str, str], manifest["files"])
        required: dict[str, str] = {
            "context_rows": "contexts.parquet",
            "evaluation_rows": "evaluations.parquet",
            "reference_scores": "reference_scores.safetensors",
            "qwen_hidden": "qwen_hidden.safetensors",
        }
        if manifest_kind == "shard_manifest":
            required["attempt_rows"] = "attempts.jsonl"
        if any(
            payload_hashes.get(name) != files[kind].sha256
            for kind, name in required.items()
        ):
            raise ValueError("source payload membership differs from manifest")
        contexts: tuple[ContextRow, ...] = cast(
            tuple[ContextRow, ...],
            _proof_rows(
                Path(files["context_rows"].path),
                files["context_rows"].sha256,
                "context_rows",
            ),
        )
        evaluations: tuple[EvaluationRow, ...] = cast(
            tuple[EvaluationRow, ...],
            _proof_rows(
                Path(files["evaluation_rows"].path),
                files["evaluation_rows"].sha256,
                "evaluation_rows",
            ),
        )
        context = next(
            item
            for item in contexts
            if item.context_id == record.source_context.context_id
        )
        row = next(
            item
            for item in evaluations
            if item.evaluation_id == record.original_evaluation.evaluation_id
        )
        score_tensors: dict[str, torch.Tensor] = _proof_tensors(
            Path(files["reference_scores"].path), files["reference_scores"].sha256
        )  # values (L, gh, gw)
        hidden_tensors: dict[str, torch.Tensor] = _proof_tensors(
            Path(files["qwen_hidden"].path), files["qwen_hidden"].sha256
        )  # values (hidden_size,)
        scores = score_tensors[context.reference_scores_key]
        observation = _observation(row, hidden_tensors[row.qwen_hidden_key])
        ledger_kind: str = (
            "attempt_rows" if "attempt_rows" in files else "attempt_ledger"
        )
        attempts = _read_attempts(Path(files[ledger_kind].path), contract)
        attempt = next(item for item in attempts if item.attempt_id == row.attempt_id)
    if (
        contract != record.source_contract
        or context != record.source_context
        or row != record.original_evaluation
        or attempt != record.original_attempt
        or reference_logits_sha256(scores) != record.raw_logits_sha256
    ):
        raise ValueError("claimed source facts are absent from proof files")
    _reused(context, scores, row, observation, attempt, contract, record.source_files)
    if "media_binding" in files:
        binding: dict[str, object] = _load_json(Path(files["media_binding"].path))
        if (
            binding.get("schema_version") != MEDIA_FRAME_BINDING_SCHEMA_VERSION
            or ArtifactContract.from_dict(binding["contract"]) != contract
            or context.context_id
            not in cast(Sequence[str], binding.get("context_ids", ()))
        ):
            raise ValueError("source frame-binding proof owner differs")
    return context, scores, row, observation


def validate_imported_source(
    record: ImportedEvaluationRecord, *, verify_file_hashes: bool = True
) -> tuple[ContextRow, torch.Tensor, EvaluationRow, QwenObservation]:
    """Reject malformed imported claims and replay their source membership.

    Args:
        record (ImportedEvaluationRecord): Claimed historical facts and proofs.
        verify_file_hashes (bool): False only after the caller hashes every proof.

    Returns:
        tuple[ContextRow, torch.Tensor, EvaluationRow, QwenObservation]: Proven
            input, CPU-FP32 ``(L,gh,gw)`` scores, original row, and Qwen output.

    Raises:
        ValueError: If a proof is malformed, changed, or does not contain a claim.
    """
    try:
        return _validate_imported_source(record, verify_file_hashes=verify_file_hashes)
    except (KeyError, StopIteration, RuntimeError, TypeError, OSError) as error:
        raise ValueError(f"invalid imported source proof: {error}") from error
