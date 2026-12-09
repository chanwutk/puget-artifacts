# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Typed provenance for boundary proposals and reused Qwen observations.

These records live only in ``boundary17`` manifest metadata. Keeping them out
of the existing Parquet schemas preserves historical artifact bytes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast, Literal, TYPE_CHECKING, TypeAlias

import numpy as np
import torch
from stove.keep_mask import unpack_keep_mask

if TYPE_CHECKING:
    from m721.artifact.rows import (
        ArtifactContract,
        AttemptRow,
        CandidateRow,
        ContextRow,
        EvaluationRow,
        NormalizedData,
    )

# Manifest metadata is heterogeneous JSON rather than a fixed IPC object.
JsonObject: TypeAlias = dict[str, object]

# Only established, nonrecursive source lineages may supply reused evidence.
_SOURCE_PROFILES: frozenset[str] = frozenset({"legacy16", "topk_dense9"})
# Proof files may be frozen copies rather than files in their original layout.
_SOURCE_FILE_KINDS: frozenset[str] = frozenset(
    {
        "shard_manifest",
        "video_manifest",
        "context_plan",
        "mask_result",
        "attempt_ledger",
        "context_rows",
        "evaluation_rows",
        "reference_scores",
        "qwen_hidden",
        "attempt_rows",
        "media_binding",
    }
)


def _object(value: object, names: set[str]) -> JsonObject:
    """Require the exact fields of one metadata record.

    Args:
        value (object): Decoded JSON record.
        names (set[str]): Expected field names.

    Returns:
        JsonObject: Checked mapping.

    Raises:
        ValueError: If the object or its fields differ.
    """
    if not isinstance(value, dict) or set(value) != names:
        raise ValueError("boundary metadata fields differ from schema")
    return cast(JsonObject, value)


def _digest(value: str) -> None:
    """Require a lowercase SHA-256 digest.

    Args:
        value (str): Candidate digest.

    Returns:
        None.

    Raises:
        ValueError: If the digest is malformed.
    """
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("boundary metadata requires a lowercase SHA-256")


def _rate(value: float) -> None:
    """Require a finite rate in the unit interval.

    Args:
        value (float): Candidate rate.

    Returns:
        None.

    Raises:
        ValueError: If the rate is malformed.
    """
    if (
        type(value) not in {float, int}
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError("boundary rate must be finite and lie in [0, 1]")


@dataclass(frozen=True)
class BoundaryGroupRecord:
    """One terminal expected-Hamming-distance proposal group.

    Attributes:
        group_index (int): Zero for six 10% proposals, one for two 20% proposals.
        target_flip_rate (float): Requested expected fine-token flip fraction.
        candidate_count (int): Required logical proposals when attainable.
        status (Literal["generated", "unattainable"]): Explicit terminal outcome.
        noise_scale (float | None): Positive logistic-noise scale when generated.
        achieved_flip_rate (float | None): Expected flip fraction at that scale.
        tie_floor_rate (float): Irreducible expected flip fraction from exact ties.
    """

    group_index: int
    target_flip_rate: float
    candidate_count: int
    status: Literal["generated", "unattainable"]
    noise_scale: float | None
    achieved_flip_rate: float | None
    tie_floor_rate: float

    def __post_init__(self) -> None:
        """Validate the fixed two-group design and terminal outcome.

        Returns:
            None.

        Raises:
            ValueError: If parameters or the outcome are inconsistent.
        """
        expected: tuple[tuple[float, int], ...] = ((0.1, 6), (0.2, 2))
        if type(self.group_index) is not int or self.group_index not in {0, 1}:
            raise ValueError("boundary group index must be zero or one")
        if (
            type(self.candidate_count) is not int
            or (self.target_flip_rate, self.candidate_count)
            != expected[self.group_index]
        ):
            raise ValueError("boundary groups require six 10% and two 20% proposals")
        _rate(self.tie_floor_rate)
        if self.status == "generated":
            if (
                self.noise_scale is None
                or not math.isfinite(self.noise_scale)
                or self.noise_scale <= 0
            ):
                raise ValueError(
                    "generated boundary group requires positive noise scale"
                )
            if self.achieved_flip_rate is None:
                raise ValueError("generated boundary group requires achieved rate")
            _rate(self.achieved_flip_rate)
        elif (
            self.status != "unattainable"
            or self.noise_scale is not None
            or self.achieved_flip_rate is not None
        ):
            raise ValueError("unattainable boundary group cannot carry a fitted scale")

    def to_dict(self) -> JsonObject:
        """Return JSON-compatible group metadata.

        Returns:
            JsonObject: Exact serialized fields.
        """
        return dict(vars(self))

    @classmethod
    def from_dict(cls, value: object) -> BoundaryGroupRecord:
        """Parse one exact group record.

        Args:
            value (object): Decoded record.

        Returns:
            BoundaryGroupRecord: Validated group.

        Raises:
            ValueError: If fields or values differ.
        """
        payload: JsonObject = _object(value, set(cls.__annotations__))
        return cls(**payload)  # pyright: ignore[reportArgumentType]


@dataclass(frozen=True)
class BoundaryMaskRecord:
    """One materialized logical proposal's reproducibility evidence.

    Attributes:
        logical_id (str): Corresponding normalized logical candidate.
        group_index (int): Owning 10% or 20% group index.
        generator_seed (int): Deterministic proposal seed.
        realized_flip_count (int): Exact XOR count against the selected anchor.
        realized_flip_rate (float): XOR count divided by dense fine-token count.
    """

    logical_id: str
    group_index: int
    generator_seed: int
    realized_flip_count: int
    realized_flip_rate: float

    def __post_init__(self) -> None:
        """Validate identity and nonnegative realized statistics.

        Returns:
            None.

        Raises:
            ValueError: If identity, group, seed, or flips are invalid.
        """
        if not isinstance(self.logical_id, str) or not self.logical_id:
            raise ValueError("boundary mask requires a logical identity")
        if type(self.group_index) is not int or self.group_index not in {0, 1}:
            raise ValueError("boundary mask group must be zero or one")
        if any(
            type(value) is not int or value < 0
            for value in (self.generator_seed, self.realized_flip_count)
        ):
            raise ValueError(
                "boundary mask seed and flip count must be nonnegative integers"
            )
        _rate(self.realized_flip_rate)

    def to_dict(self) -> JsonObject:
        """Return JSON-compatible mask metadata.

        Returns:
            JsonObject: Exact serialized fields.
        """
        return dict(vars(self))

    @classmethod
    def from_dict(cls, value: object) -> BoundaryMaskRecord:
        """Parse one exact proposal record.

        Args:
            value (object): Decoded record.

        Returns:
            BoundaryMaskRecord: Validated proposal evidence.

        Raises:
            ValueError: If fields or values differ.
        """
        payload: JsonObject = _object(value, set(cls.__annotations__))
        return cls(**payload)  # pyright: ignore[reportArgumentType]


@dataclass(frozen=True)
class BoundarySamplingRecord:
    """A complete boundary decision, including explicit no-anchor skips.

    Attributes:
        context_id (str): Owning question context.
        stage (Literal["complete", "no_correct_anchor"]): Terminal decision.
        raw_logits_sha256 (str): Original FP32 reference logit identity.
        anchor_logical_id (str | None): Lowest-retention correct tested top-k slot.
        anchor_evaluation_id (str | None): That slot's deduplicated evaluation.
        anchor_keep_count (int | None): Realized fine tokens in the anchor.
        cutoff (float | None): Finite sigmoid center for the anchor boundary.
        groups (tuple[BoundaryGroupRecord, ...]): Both terminal proposal groups.
        masks (tuple[BoundaryMaskRecord, ...]): Generated logical proposals.
        solver_tolerance (float): Absolute expected-flip-rate solver tolerance.
    """

    context_id: str
    stage: Literal["complete", "no_correct_anchor"]
    raw_logits_sha256: str
    anchor_logical_id: str | None
    anchor_evaluation_id: str | None
    anchor_keep_count: int | None
    cutoff: float | None
    groups: tuple[BoundaryGroupRecord, ...]
    masks: tuple[BoundaryMaskRecord, ...]
    solver_tolerance: float = 1e-6

    def __post_init__(self) -> None:
        """Validate complete decisions and the two canonical groups.

        Returns:
            None.

        Raises:
            ValueError: If the decision is incomplete or inconsistent.
        """
        if not isinstance(self.context_id, str) or not self.context_id:
            raise ValueError("boundary decision requires context identity")
        _digest(self.raw_logits_sha256)
        if tuple(group.group_index for group in self.groups) != (0, 1):
            raise ValueError("boundary decision requires both ordered groups")
        if (
            not math.isfinite(self.solver_tolerance)
            or not 0 < self.solver_tolerance <= 1e-6
        ):
            raise ValueError("boundary solver tolerance must lie in (0, 1e-6]")
        anchor: tuple[object, ...] = (
            self.anchor_logical_id,
            self.anchor_evaluation_id,
            self.anchor_keep_count,
            self.cutoff,
        )
        if self.stage == "no_correct_anchor":
            if (
                any(value is not None for value in anchor)
                or self.masks
                or any(group.status != "unattainable" for group in self.groups)
            ):
                raise ValueError("no-anchor decision must explicitly skip both groups")
        elif self.stage == "complete":
            if (
                any(value is None for value in anchor)
                or not self.anchor_logical_id
                or not self.anchor_evaluation_id
            ):
                raise ValueError("complete boundary decision requires an anchor")
            if type(self.anchor_keep_count) is not int or self.anchor_keep_count <= 0:
                raise ValueError("anchor keep count must be a positive integer")
            if self.cutoff is None or not math.isfinite(self.cutoff):
                raise ValueError("boundary cutoff must be finite")
        else:
            raise ValueError("unsupported boundary decision stage")
        if len({mask.logical_id for mask in self.masks}) != len(self.masks):
            raise ValueError("boundary decision repeats a logical proposal")
        expected: tuple[int, ...] = tuple(
            group.group_index
            for group in self.groups
            if group.status == "generated"
            for _ in range(group.candidate_count)
        )
        if tuple(mask.group_index for mask in self.masks) != expected:
            raise ValueError(
                "boundary proposal count/order differs from group outcomes"
            )
        if any(
            group.status == "generated"
            and abs(cast(float, group.achieved_flip_rate) - group.target_flip_rate)
            > self.solver_tolerance
            for group in self.groups
        ):
            raise ValueError("boundary achieved rate exceeds solver tolerance")

    def to_dict(self) -> JsonObject:
        """Return JSON-compatible decision metadata.

        Returns:
            JsonObject: Fields with nested records serialized.
        """
        payload: JsonObject = dict(vars(self))
        payload["groups"] = [group.to_dict() for group in self.groups]
        payload["masks"] = [mask.to_dict() for mask in self.masks]
        return payload

    @classmethod
    def from_dict(cls, value: object) -> BoundarySamplingRecord:
        """Parse one exact terminal decision.

        Args:
            value (object): Decoded record.

        Returns:
            BoundarySamplingRecord: Validated decision.

        Raises:
            ValueError: If fields or values differ.
        """
        payload: JsonObject = dict(_object(value, set(cls.__annotations__)))
        payload["groups"] = tuple(
            BoundaryGroupRecord.from_dict(item)
            for item in cast(Sequence[object], payload["groups"])
        )
        payload["masks"] = tuple(
            BoundaryMaskRecord.from_dict(item)
            for item in cast(Sequence[object], payload["masks"])
        )
        return cls(**payload)  # pyright: ignore[reportArgumentType]


@dataclass(frozen=True)
class SourceFileIdentity:
    """A durable proof file identity, optionally frozen from live resume state.

    Attributes:
        path (str): Absolute regular-file path visible to artifact validators.
        sha256 (str): Expected complete file digest.
        kind (str): Recognized source evidence role.
    """

    path: str
    sha256: str
    kind: str

    def __post_init__(self) -> None:
        """Validate the lexical path, digest, and evidence role.

        Returns:
            None.

        Raises:
            ValueError: If an identity is malformed.
        """
        if (
            not isinstance(self.path, str)
            or not Path(self.path).is_absolute()
            or ".." in Path(self.path).parts
        ):
            raise ValueError("source proof path must be absolute without traversal")
        _digest(self.sha256)
        if self.kind not in _SOURCE_FILE_KINDS:
            raise ValueError("unsupported imported source evidence kind")

    def to_dict(self) -> JsonObject:
        """Return JSON-compatible file identity.

        Returns:
            JsonObject: Exact serialized fields.
        """
        return dict(vars(self))

    @classmethod
    def from_dict(cls, value: object) -> SourceFileIdentity:
        """Parse one proof file identity.

        Args:
            value (object): Decoded record.

        Returns:
            SourceFileIdentity: Validated identity.

        Raises:
            ValueError: If fields or values differ.
        """
        payload: JsonObject = _object(value, set(cls.__annotations__))
        return cls(**payload)  # pyright: ignore[reportArgumentType]


@dataclass(frozen=True)
class ImportedEvaluationRecord:
    """Truthful prior observation evidence without a new charged attempt.

    Attributes:
        original_evaluation (EvaluationRow): Unmodified original Qwen evidence.
        original_attempt (AttemptRow): Original successful charged forward.
        source_contract (ArtifactContract): Nonrecursive source artifact identity.
        source_context (ContextRow): Exact original question and decoded geometry.
        raw_logits_sha256 (str): Source FP32 reference logit identity.
        source_files (tuple[SourceFileIdentity, ...]): Durable membership proofs.
    """

    original_evaluation: EvaluationRow
    original_attempt: AttemptRow
    source_contract: ArtifactContract
    source_context: ContextRow
    raw_logits_sha256: str
    source_files: tuple[SourceFileIdentity, ...]

    def __post_init__(self) -> None:
        """Validate source lineage and the original successful attempt.

        Returns:
            None.

        Raises:
            ValueError: If original evidence or source lineage differs.
        """
        _digest(self.raw_logits_sha256)
        if (
            self.source_contract.candidate_profile not in _SOURCE_PROFILES
            or self.source_contract.candidate_phase != "primary"
        ):
            raise ValueError("imports require a legacy16 or topk_dense9 primary source")
        if (
            self.original_attempt.status != "succeeded"
            or self.original_attempt.attempt_id != self.original_evaluation.attempt_id
        ):
            raise ValueError("import requires its exact original successful attempt")
        if (
            self.original_attempt.context_id != self.source_context.context_id
            or self.original_evaluation.context_id != self.source_context.context_id
            or self.original_attempt.evaluation_id
            != self.original_evaluation.evaluation_id
        ):
            raise ValueError("imported context/evaluation identities differ")
        if (
            self.original_attempt.shard_id != self.source_contract.shard_id
            or self.original_attempt.evaluation_contract_sha256
            != self.source_contract.evaluation_contract_sha256
        ):
            raise ValueError("imported attempt differs from source contract")
        if not self.source_files or len(
            {item.kind for item in self.source_files}
        ) != len(self.source_files):
            raise ValueError("imported source proof roles must be nonempty and unique")

    def to_dict(self) -> JsonObject:
        """Serialize original rows using hex for the packed mask bytes.

        Returns:
            JsonObject: JSON-compatible truthful source evidence.
        """
        evaluation: JsonObject = self.original_evaluation.to_dict()
        evaluation["packed_mask"] = self.original_evaluation.packed_mask.hex()
        return {
            "original_evaluation": evaluation,
            "original_attempt": self.original_attempt.to_dict(),
            "source_contract": self.source_contract.to_dict(),
            "source_context": self.source_context.to_dict(),
            "raw_logits_sha256": self.raw_logits_sha256,
            "source_files": [item.to_dict() for item in self.source_files],
        }

    @classmethod
    def from_dict(cls, value: object) -> ImportedEvaluationRecord:
        """Parse one original observation and its membership proofs.

        Args:
            value (object): Decoded record.

        Returns:
            ImportedEvaluationRecord: Validated original evidence.

        Raises:
            ValueError: If rows, fields, or lineage differ.
        """
        from m721.artifact.rows import (
            ArtifactContract,
            AttemptRow,
            ContextRow,
            EvaluationRow,
        )

        payload: JsonObject = _object(value, set(cls.__annotations__))
        evaluation: JsonObject = dict(
            cast(Mapping[str, object], payload["original_evaluation"])
        )
        evaluation["packed_mask"] = bytes.fromhex(cast(str, evaluation["packed_mask"]))
        return cls(
            original_evaluation=EvaluationRow.from_dict(evaluation),
            original_attempt=AttemptRow.from_dict(payload["original_attempt"]),
            source_contract=ArtifactContract.from_dict(payload["source_contract"]),
            source_context=ContextRow.from_dict(payload["source_context"]),
            raw_logits_sha256=cast(str, payload["raw_logits_sha256"]),
            source_files=tuple(
                SourceFileIdentity.from_dict(item)
                for item in cast(Sequence[object], payload["source_files"])
            ),
        )


def validate_boundary_data(data: NormalizedData) -> None:
    """Verify terminal proposal metadata against exact rows, masks, and logits.

    Args:
        data (NormalizedData): Fully aligned normalized artifact data.

    Returns:
        None.

    Raises:
        ValueError: If decisions, anchors, calibration, or realized flips differ.
    """
    from m721.contract import candidate_profile_slot_names
    from m721.inference.masks import reference_logits_sha256

    if data.candidate_profile != "boundary17":
        if data.boundary_sampling or data.imported_evaluations:
            raise ValueError("boundary metadata requires the boundary17 lineage")
        return
    if tuple(record.context_id for record in data.boundary_sampling) != tuple(
        context.context_id for context in data.contexts
    ):
        raise ValueError("boundary17 requires an ordered terminal decision per context")
    all_names: tuple[str, ...] = candidate_profile_slot_names("boundary17")
    evaluations: dict[str, EvaluationRow] = {
        row.evaluation_id: row for row in data.evaluations
    }
    for context, record in zip(data.contexts, data.boundary_sampling, strict=True):
        scores: torch.Tensor = data.reference_scores[
            context.reference_scores_key
        ]  # (L, gh, gw) FP32
        if reference_logits_sha256(scores) != record.raw_logits_sha256:
            raise ValueError("boundary decision raw logits differ")
        rows: tuple[CandidateRow, ...] = tuple(
            row for row in data.candidates if row.context_id == context.context_id
        )
        correct: tuple[CandidateRow, ...] = tuple(
            row for row in rows[1:9] if evaluations[row.evaluation_id].correct
        )
        if record.stage == "no_correct_anchor":
            if correct or len(rows) != 9:
                raise ValueError(
                    "no-anchor decision conflicts with tested top-k evidence"
                )
            continue
        if not correct:
            raise ValueError("boundary decision has no correct tested top-k anchor")
        anchor_row: CandidateRow = min(
            correct,
            key=lambda row: (
                cast(float, row.parameter_float),
                evaluations[row.evaluation_id].fine_kept_tokens,
                row.slot_index,
            ),
        )
        anchor: EvaluationRow = evaluations[anchor_row.evaluation_id]
        if (
            record.anchor_logical_id,
            record.anchor_evaluation_id,
            record.anchor_keep_count,
        ) != (anchor_row.logical_id, anchor.evaluation_id, anchor.fine_kept_tokens):
            raise ValueError("boundary anchor is not the lowest tested correct top-k")
        expected_names: tuple[str, ...] = tuple(
            all_names[9 + (0 if group.group_index == 0 else 6) + index]
            for group in record.groups
            if group.status == "generated"
            for index in range(group.candidate_count)
        )
        if (
            tuple(row.logical_id for row in rows[9:])
            != tuple(mask.logical_id for mask in record.masks)
            or tuple(row.slot_name for row in rows[9:]) != expected_names
        ):
            raise ValueError(
                "boundary logical proposals differ from terminal group outcomes"
            )
        dense: int = math.prod(context.fine_grid_shape)
        scores_fp64: torch.Tensor = scores.to(dtype=torch.float64)  # (L, gh, gw)
        anchor_array: np.ndarray = unpack_keep_mask(
            anchor.packed_mask.hex(), anchor.mask_shape
        )  # (L, gh, gw) bool
        anchor_mask: torch.Tensor = torch.from_numpy(anchor_array)  # (L, gh, gw) bool
        cutoff: float = cast(float, record.cutoff)
        if not bool(anchor_mask.any()) or bool(anchor_mask.all()):
            raise ValueError("boundary anchor must keep and drop fine tokens")
        expected_cutoff: float = (
            float(scores_fp64[anchor_mask].min().item())
            + float(scores_fp64[~anchor_mask].max().item())
        ) / 2
        if cutoff != expected_cutoff:
            raise ValueError("boundary cutoff differs from the anchor rank boundary")
        floor: float = 0.5 * float((scores_fp64 == cutoff).sum().item()) / dense
        for group in record.groups:
            if abs(group.tie_floor_rate - floor) > record.solver_tolerance:
                raise ValueError("boundary group tie floor differs from raw scores")
            if group.status == "unattainable":
                if floor < group.target_flip_rate:
                    raise ValueError(
                        "boundary group skipped without an unattainable tie floor"
                    )
                continue
            probabilities: torch.Tensor = torch.sigmoid(
                (scores_fp64 - cutoff) / cast(float, group.noise_scale)
            )  # (L, gh, gw)
            expected_flips: torch.Tensor = torch.where(
                anchor_mask, 1 - probabilities, probabilities
            )  # (L, gh, gw)
            achieved: float = float(expected_flips.mean().item())
            if (
                abs(achieved - cast(float, group.achieved_flip_rate))
                > record.solver_tolerance
                or abs(achieved - group.target_flip_rate) > record.solver_tolerance
            ):
                raise ValueError("boundary group calibration differs from raw scores")
        for row, mask in zip(rows[9:], record.masks, strict=True):
            evaluation: EvaluationRow = evaluations[row.evaluation_id]
            realized: int = sum(
                (left ^ right).bit_count()
                for left, right in zip(
                    anchor.packed_mask, evaluation.packed_mask, strict=True
                )
            )
            if (
                row.generator_seed != mask.generator_seed
                or mask.realized_flip_count != realized
                or abs(mask.realized_flip_rate - realized / dense) > 1e-12
            ):
                raise ValueError("boundary proposal seed or realized flips differ")


def validate_imported_evaluations(
    data: NormalizedData, contract: ArtifactContract
) -> None:
    """Replay durable source membership and compare exact imported payloads.

    Each distinct proof file is hashed once during this validation call. Source
    membership is read without reserving attempts or reconciling old ledgers.

    Args:
        data (NormalizedData): Destination data containing truthful import records.
        contract (ArtifactContract): Destination model and inference identity.

    Returns:
        None.

    Raises:
        ValueError: If a file, source lineage, observation, or tensor differs.
    """
    if not data.imported_evaluations:
        return
    from m721.artifact.shard import sha256_file
    from m721.inference.masks import reference_logits_sha256
    from m721.inference.source import validate_imported_source

    contexts: dict[str, ContextRow] = {row.context_id: row for row in data.contexts}
    evaluations: dict[str, EvaluationRow] = {
        row.evaluation_id: row for row in data.evaluations
    }
    verified: dict[str, str] = {}
    imported_ids: set[str] = set()
    model_fields: tuple[str, ...] = (
        "plan_sha256",
        "shard_id",
        "candidate_phase",
        "primary_completion_sha256",
        "evaluation_contract_sha256",
        "scorer_model_id",
        "scorer_revision",
        "qwen_model_id",
        "qwen_revision",
        "coarse_m",
    )
    for record in data.imported_evaluations:
        evaluation: EvaluationRow = record.original_evaluation
        destination: EvaluationRow | None = evaluations.get(evaluation.evaluation_id)
        projected: EvaluationRow = (
            evaluation.as_gold_only(record.source_context.gold_label)
            if destination is not None and not destination.option_logits
            else evaluation
        )
        if evaluation.evaluation_id in imported_ids:
            raise ValueError("artifact repeats imported evaluation provenance")
        imported_ids.add(evaluation.evaluation_id)
        if (
            contexts.get(evaluation.context_id) != record.source_context
            or destination != projected
        ):
            raise ValueError("imported destination rows differ from original evidence")
        if any(
            getattr(contract, name) != getattr(record.source_contract, name)
            for name in model_fields
        ):
            raise ValueError("imported source model/inference identity differs")
        scores: torch.Tensor = data.reference_scores[
            record.source_context.reference_scores_key
        ]  # (L, gh, gw) FP32
        if reference_logits_sha256(scores) != record.raw_logits_sha256:
            raise ValueError("imported reference logits differ from destination")
        for identity in record.source_files:
            prior: str | None = verified.get(identity.path)
            if prior is not None and prior != identity.sha256:
                raise ValueError("source proof path has conflicting identities")
            if prior is None:
                if sha256_file(Path(identity.path)) != identity.sha256:
                    raise ValueError("imported source proof file changed")
                verified[identity.path] = identity.sha256
        source_context, source_scores, source_evaluation, observation = (
            validate_imported_source(record, verify_file_hashes=False)
        )
        if (
            source_context != record.source_context
            or source_evaluation != evaluation
            or not torch.equal(source_scores, scores)
        ):
            raise ValueError(
                "imported evidence is absent from its authenticated source"
            )
        hidden: torch.Tensor = data.qwen_hidden[
            evaluation.qwen_hidden_key
        ]  # (D,) or (0,) BF16
        if destination is not None and not destination.option_logits:
            if hidden.numel() != 0:
                raise ValueError(
                    "imported gold-only observation retains a hidden vector"
                )
        elif not torch.equal(observation.hidden_bf16, hidden):
            raise ValueError("imported Qwen hidden state differs from source")


__all__: list[str] = [
    "BoundaryGroupRecord",
    "BoundaryMaskRecord",
    "BoundarySamplingRecord",
    "ImportedEvaluationRecord",
    "SourceFileIdentity",
    "validate_boundary_data",
    "validate_imported_evaluations",
]
