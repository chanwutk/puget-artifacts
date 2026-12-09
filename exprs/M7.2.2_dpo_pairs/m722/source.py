# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Load current normalized M7.2.1 candidates for pair selection.

M7.2.2 accepts only the authenticated primary ``m721-completion-v2/v3``
contract. Historical JSONL formats remain in immutable artifacts and Git
history, not in the production reader.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from m721.artifact.completion import (
    CompletionIndex,
    CompletionRecord,
    parse_completion_index,
)
from m721.artifact.rows import ArtifactContract, EvaluationRow
from m721.artifact.shard import (
    MANIFEST_FILENAME,
    ShardManifest as NormalizedShardManifest,
    validate_shard as validate_normalized_shard,
    ValidatedShard as NormalizedValidatedShard,
)
from m722.selector import CandidateView

# M7.2.2's teacher projection is defined by this exact model family.
QWEN_TEACHER_MODEL_ID: Final[str] = "Qwen/Qwen3.5-9B"
# Keep restricted-choice probabilities positive for teacher KL comparisons.
_MIN_RESTRICTED_LOG_WEIGHT: Final[float] = math.log(
    float.fromhex("0x1.0000000000000p-1022")
)


@dataclass(frozen=True)
class _OptionScore:
    """One restricted option score used to construct a selector view.

    Attributes:
        label (str): Multiple-choice label.
        log_probability (float): Restricted-choice log probability.
        probability (float): Restricted-choice probability.
    """

    label: str
    log_probability: float
    probability: float


def _file_sha256(path: Path) -> str:
    """Hash one regular non-symlink file.

    Args:
        path (Path): Existing file.

    Returns:
        str: Lowercase SHA-256 digest.

    Raises:
        ValueError: If ``path`` is not a regular file.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected regular non-symlink file: {path}")
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_candidate_completion(
    path: Path,
    *,
    expected_plan_sha256: str | None = None,
    expected_shard_ids: Sequence[str] | None = None,
) -> CompletionIndex:
    """Parse the current primary M7.2.1 completion without opening shards.

    Args:
        path (Path): M7.2.1 completion JSON.
        expected_plan_sha256 (str | None): Optional exact plan digest.
        expected_shard_ids (Sequence[str] | None): Optional exact ordered shard
            coverage.

    Returns:
        CompletionIndex: Authenticated parse-only completion in source order.

    Raises:
        RuntimeError: If the completion is invalid or is not the primary phase.
    """
    completion: CompletionIndex = parse_completion_index(
        path,
        expected_plan_sha256=expected_plan_sha256,
        expected_shard_ids=expected_shard_ids,
    )
    if (
        completion.candidate_phase != "primary"
        or completion.primary_completion_sha256 is not None
    ):
        raise RuntimeError("M7.2.2 requires a primary M7.2.1 completion")
    return completion


def _resolve_candidate_shard(
    completion: CompletionIndex, record: CompletionRecord
) -> Path:
    """Resolve one owned record without allowing a path escape.

    Args:
        completion (CompletionIndex): Parsed source completion.
        record (CompletionRecord): Record selected from that completion.

    Returns:
        Path: Lexical shard path below the completion directory.

    Raises:
        RuntimeError: If the record is foreign or its path escapes the source root.
    """
    if (
        record.shard_index < 0
        or record.shard_index >= len(completion.records)
        or completion.records[record.shard_index] != record
    ):
        raise RuntimeError("source shard record is not owned by this completion")
    lexical_root: Path = completion.path.parent
    source_root: Path = lexical_root.resolve()
    shard_path: Path = lexical_root / record.relative_path
    try:
        shard_path.resolve().relative_to(source_root)
    except ValueError as error:
        raise RuntimeError(
            "source shard path escapes the completion directory"
        ) from error
    return shard_path


def _verify_candidate_shard(
    completion: CompletionIndex,
    record: CompletionRecord,
    shard: NormalizedValidatedShard,
) -> None:
    """Match one deeply validated shard to its completion record.

    Args:
        completion (CompletionIndex): Owning M7.2.1 completion.
        record (CompletionRecord): Expected shard summary.
        shard (ValidatedShard): Deep-validated assigned shard.

    Returns:
        None.

    Raises:
        RuntimeError: If identity, contract, digest, or counts differ.
    """
    manifest: NormalizedShardManifest = shard.manifest
    contract: ArtifactContract = manifest.contract
    if (
        contract.shard_id != record.shard_id
        or contract.plan_sha256 != completion.plan_sha256
        or contract.candidate_phase != completion.candidate_phase
        or contract.candidate_profile != completion.candidate_profile
        or contract.primary_completion_sha256 != completion.primary_completion_sha256
    ):
        raise RuntimeError("M7.2.1 shard contract differs from completion")
    if contract.qwen_model_id != QWEN_TEACHER_MODEL_ID:
        raise RuntimeError(
            "M7.2.1 shard Qwen model must be exactly "
            f"{QWEN_TEACHER_MODEL_ID!r}, got {contract.qwen_model_id!r}"
        )
    manifest_digest: str = _file_sha256(shard.path / MANIFEST_FILENAME)
    if (
        manifest_digest != record.manifest_sha256
        or manifest.content_sha256 != record.content_sha256
    ):
        raise RuntimeError("M7.2.1 shard digest differs from completion")
    if manifest.max_attempts != record.max_attempts or dict(manifest.counts) != dict(
        record.counts
    ):
        raise RuntimeError("M7.2.1 shard counts differ from completion")


def _restricted_scores(
    labels: Sequence[str], logits: Sequence[float]
) -> tuple[_OptionScore, ...]:
    """Convert option logits to a stable restricted softmax.

    Args:
        labels (Sequence[str]): Choice labels in source order.
        logits (Sequence[float]): Matching raw logits.

    Returns:
        tuple[_OptionScore, ...]: Restricted probabilities and log probabilities.

    Raises:
        ValueError: If values are unaligned, nonfinite, or degenerate.
    """
    if len(labels) < 2 or len(labels) != len(logits):
        raise ValueError("restricted labels and logits are not aligned")
    values: tuple[float, ...] = tuple(float(value) for value in logits)
    if any(not math.isfinite(value) for value in values):
        raise ValueError("restricted logits must be finite")
    maximum: float = max(values)
    shifted_logs: tuple[float, ...] = tuple(
        max(value - maximum, _MIN_RESTRICTED_LOG_WEIGHT) for value in values
    )
    shifted: tuple[float, ...] = tuple(math.exp(value) for value in shifted_logs)
    denominator: float = math.fsum(shifted)
    log_denominator: float = math.log(denominator)
    log_normalizer: float = maximum + log_denominator
    return tuple(
        _OptionScore(
            label=label,
            log_probability=(
                value - log_normalizer
                if math.isfinite(value - log_normalizer)
                else shifted_log - log_denominator
            ),
            probability=weight / denominator,
        )
        for label, value, shifted_log, weight in zip(
            labels, values, shifted_logs, shifted, strict=True
        )
    )


def _video_id(value: str) -> str:
    """Convert M7.2.1's NUL-separated physical-video identity.

    Args:
        value (str): ``namespace\0key`` physical-video identity.

    Returns:
        str: ``namespace:key`` selector identity.

    Raises:
        ValueError: If the identity does not contain two nonempty parts.
    """
    parts: list[str] = value.split("\0")
    if len(parts) != 2 or any(not part for part in parts):
        raise ValueError("physical_video_id must contain one NUL")
    return f"{parts[0]}:{parts[1]}"


def _candidate_groups(
    shard: NormalizedValidatedShard,
) -> tuple[tuple[CandidateView, ...], ...]:
    """Adapt validated rows to one physical candidate per evaluation.

    New gold-only rows already carry the restricted-choice log score needed by
    v3. Historical rows retain their original softmax conversion for teacher KL.

    Args:
        shard (NormalizedValidatedShard): Deep-validated M7.2.1 shard.

    Returns:
        tuple[tuple[CandidateView, ...], ...]: Groups in context-table order.

    Raises:
        RuntimeError: If gold data or a unique dense endpoint is missing.
        ValueError: If an evaluation cannot form a valid selector view.
    """
    evaluations_by_context: defaultdict[str, list[EvaluationRow]] = defaultdict(list)
    for evaluation in shard.data.evaluations:
        evaluations_by_context[evaluation.context_id].append(evaluation)

    families_by_evaluation: defaultdict[str, list[str]] = defaultdict(list)
    for candidate in shard.data.candidates:
        families_by_evaluation[candidate.evaluation_id].append(candidate.family)

    groups: list[tuple[CandidateView, ...]] = []
    for context_row in shard.data.contexts:
        views: list[CandidateView] = []
        for evaluation_row in evaluations_by_context[context_row.context_id]:
            stored_gold_log_probability: float | None = (
                evaluation_row.gold_restricted_log_probability
            )
            gold_log_probability: float
            choice_probabilities: tuple[float, ...]
            if stored_gold_log_probability is not None:
                if context_row.gold_label not in evaluation_row.option_labels:
                    raise RuntimeError(
                        "M7.2.1 evaluation omits the ground-truth option"
                    )
                gold_log_probability = stored_gold_log_probability
                choice_probabilities = ()
            else:
                scores: tuple[_OptionScore, ...] = _restricted_scores(
                    evaluation_row.option_labels, evaluation_row.option_logits
                )
                scores_by_label: dict[str, _OptionScore] = {
                    score.label: score for score in scores
                }
                gold_score: _OptionScore | None = scores_by_label.get(
                    context_row.gold_label
                )
                if gold_score is None:
                    raise RuntimeError(
                        "M7.2.1 evaluation omits the ground-truth option"
                    )
                gold_log_probability = gold_score.log_probability
                choice_probabilities = tuple(score.probability for score in scores)
            families: list[str] = families_by_evaluation[evaluation_row.evaluation_id]
            views.append(
                CandidateView(
                    candidate_id=evaluation_row.evaluation_id,
                    context_id=context_row.context_id,
                    video_id=_video_id(context_row.physical_video_id),
                    cost=float(evaluation_row.total_tokens),
                    dense_cost=float(
                        evaluation_row.fine_dense_tokens + evaluation_row.coarse_tokens
                    ),
                    mask_shape=evaluation_row.mask_shape,
                    mask_packed_hex=evaluation_row.packed_mask.hex(),
                    correct=evaluation_row.correct,
                    gold_log_probability=gold_log_probability,
                    choice_probabilities=choice_probabilities,
                    is_dense_anchor="dense" in families,
                )
            )
        if not views:
            raise RuntimeError("M7.2.1 context has no physical evaluations")
        if sum(view.is_dense_anchor for view in views) != 1:
            raise RuntimeError("M7.2.1 context must have one dense evaluation endpoint")
        groups.append(tuple(views))
    return tuple(groups)


def load_source_candidates(
    completion: CompletionIndex, record: CompletionRecord
) -> tuple[CandidateView, ...]:
    """Deep-validate one assigned M7.2.1 shard and return physical candidates.

    Args:
        completion (CompletionIndex): Parse-only primary source completion.
        record (CompletionRecord): Exact assigned record from ``completion``.

    Returns:
        tuple[CandidateView, ...]: Candidates grouped contiguously by context.

    Raises:
        RuntimeError: If the completion, path, shard, or endpoints differ.
        ValueError: If an evaluation cannot form a valid selector view.
    """
    if (
        completion.candidate_phase != "primary"
        or completion.primary_completion_sha256 is not None
    ):
        raise RuntimeError("M7.2.2 requires a primary M7.2.1 completion")
    shard_path: Path = _resolve_candidate_shard(completion, record)
    shard: NormalizedValidatedShard = validate_normalized_shard(shard_path)
    if shard.path.resolve() != shard_path.resolve():
        raise RuntimeError("M7.2.1 validator returned another shard path")
    _verify_candidate_shard(completion, record, shard)
    groups: tuple[tuple[CandidateView, ...], ...] = _candidate_groups(shard)
    if len(groups) != record.counts["contexts"]:
        raise RuntimeError("M7.2.1 adapted context count differs from completion")
    candidates: tuple[CandidateView, ...] = tuple(
        candidate for group in groups for candidate in group
    )
    if len(candidates) != record.counts["evaluations"]:
        raise RuntimeError("M7.2.1 adapted evaluation count differs from completion")
    return candidates


__all__: list[str] = ["load_candidate_completion", "load_source_candidates"]
