# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Typed normalized rows and in-memory payloads for M7.2.1 artifacts."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import cast, ClassVar, Final, Literal, TypeAlias, TypeVar

import pyarrow as pa
import torch
import torch.nn.functional as F
from m721.artifact.boundary import (
    BoundarySamplingRecord,
    ImportedEvaluationRecord,
    validate_boundary_data,
)
from m721.contract import (
    candidate_profile_count,
    candidate_profile_slot_names,
    candidate_profile_spec,
    CandidateProfile,
)

CONTEXT_SCHEMA_VERSION: Final[str] = "m721-context-row-v2"
CANDIDATE_SCHEMA_VERSION: Final[str] = "m721-candidate-row-v2"
EVALUATION_SCHEMA_VERSION: Final[str] = "m721-evaluation-row-v2"
ATTEMPT_SCHEMA_VERSION: Final[str] = "m721-attempt-row-v2"
ARTIFACT_CONTRACT_SCHEMA_VERSION: Final[str] = "m721-artifact-contract-v2"
PRIMARY_MASK_SCHEMA_VERSION: Final[str] = "m721-primary-masks-v2"
# Match M7.2.2's restricted softmax floor without changing the raw gold score.
_MIN_RESTRICTED_LOG_WEIGHT: Final[float] = math.log(
    float.fromhex("0x1.0000000000000p-1022")
)

CandidatePhase: TypeAlias = Literal["primary", "supplemental"]
ParameterKind: TypeAlias = Literal["none", "integer", "float"]
AttemptStatus: TypeAlias = Literal["reserved", "succeeded", "failed"]
JsonObject: TypeAlias = dict[str, object]


def canonical_json(value: object) -> str:
    """Serialize JSON deterministically.

    Args:
        value (object): JSON-compatible value.

    Returns:
        str: Compact canonical JSON.
    """
    import json

    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def sha256_bytes(value: bytes) -> str:
    """Hash bytes.

    Args:
        value (bytes): Bytes to hash.

    Returns:
        str: Lowercase SHA-256.
    """
    return hashlib.sha256(value).hexdigest()


def packed_mask_sha256(shape: tuple[int, int, int], packed_mask: bytes) -> str:
    """Hash a packed primary mask using the generator's identity contract.

    Args:
        shape (tuple[int, int, int]): Fine-grid shape.
        packed_mask (bytes): C-order, big-bit-order packed mask.

    Returns:
        str: Lowercase SHA-256.
    """
    payload: JsonObject = {
        "schema_version": PRIMARY_MASK_SCHEMA_VERSION,
        "shape": list(shape),
        "packed_mask_hex": packed_mask.hex(),
    }
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def reference_log_probability_fp32(scores: torch.Tensor, mask: torch.Tensor) -> float:
    """Compute a thread-invariant FP32 Bernoulli joint log-probability.

    Token terms are evaluated from CPU FP32 logits, accumulated in FP64 to
    avoid thread-dependent parallel reduction order, then rounded once to
    FP32 for storage. This keeps the value reproducible across worker and
    finalizer CPU allocations.

    Args:
        scores (torch.Tensor): Contiguous CPU FP32 logits ``(L, gh, gw)``.
        mask (torch.Tensor): Boolean or binary mask with the same shape.

    Returns:
        float: Python representation of the canonically rounded FP32 sum.

    Raises:
        ValueError: If score or mask geometry violates the artifact contract.
    """
    if (
        scores.device.type != "cpu"
        or scores.dtype != torch.float32
        or not scores.is_contiguous()
        or scores.ndim != 3
        or tuple(mask.shape) != tuple(scores.shape)
    ):
        raise ValueError("scores/mask violate the CPU-FP32 (L, gh, gw) contract")
    mask_fp32: torch.Tensor = mask.to(  # (L, gh, gw)
        device="cpu", dtype=torch.float32
    ).contiguous()
    token_logp: torch.Tensor = -F.binary_cross_entropy_with_logits(
        scores, mask_fp32, reduction="none"
    )  # (L, gh, gw)
    canonical: torch.Tensor = (
        token_logp.flatten().sum(dtype=torch.float64).to(torch.float32)
    )  # ()
    return float(canonical.item())


def restricted_gold_log_probability(
    labels: Sequence[str], logits: Sequence[float], gold_label: str
) -> float:
    """Project option logits to the exact existing M7.2.2 gold log-probability.

    The denominator clamps only shifted exponential weights. The gold log score
    remains unclamped whenever finite, matching the historical selector formula.

    Args:
        labels (Sequence[str]): Ordered restricted-choice labels.
        logits (Sequence[float]): Matching finite raw Qwen option logits.
        gold_label (str): Ground-truth label in the restricted set.

    Returns:
        float: Finite restricted gold log-probability.

    Raises:
        ValueError: If choices, gold identity, or logits are invalid.
    """
    if len(labels) < 2 or len(labels) != len(logits) or gold_label not in labels:
        raise ValueError("restricted gold labels and logits are not aligned")
    values: tuple[float, ...] = tuple(float(value) for value in logits)
    if any(not math.isfinite(value) for value in values):
        raise ValueError("restricted gold logits must be finite")
    maximum: float = max(values)
    shifted_logs: tuple[float, ...] = tuple(
        max(value - maximum, _MIN_RESTRICTED_LOG_WEIGHT) for value in values
    )
    log_denominator: float = math.log(
        math.fsum(math.exp(value) for value in shifted_logs)
    )
    gold_index: int = labels.index(gold_label)
    gold_score: float = values[gold_index] - (maximum + log_denominator)
    return (
        gold_score
        if math.isfinite(gold_score)
        else shifted_logs[gold_index] - log_denominator
    )


def _sha256(value: str, name: str) -> None:
    """Require one lowercase SHA-256.

    Args:
        value (str): Candidate digest.
        name (str): Diagnostic field name.

    Returns:
        None.

    Raises:
        ValueError: If the digest is malformed.
    """
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256")


def _text(value: object, name: str) -> None:
    """Require nonempty text.

    Args:
        value (object): Candidate value.
        name (str): Diagnostic field name.

    Returns:
        None.

    Raises:
        ValueError: If the value is not nonempty text.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be nonempty text")


def _finite(value: float, name: str, *, nonnegative: bool = False) -> None:
    """Require a finite float.

    Args:
        value (float): Candidate value.
        name (str): Diagnostic field name.
        nonnegative (bool): Whether negative values are forbidden.

    Returns:
        None.

    Raises:
        ValueError: If the value is invalid.
    """
    if not math.isfinite(value) or (nonnegative and value < 0.0):
        raise ValueError(
            f"{name} must be finite" + (" and nonnegative" if nonnegative else "")
        )


RowT = TypeVar("RowT", bound="SerializableRow")


class SerializableRow:
    """Small shared serializer for dataclass rows.

    Subclasses validate semantic invariants in ``__post_init__``. The shared
    parser deliberately checks only the exact schema/key boundary and lets the
    dataclass own field semantics.
    """

    schema_version: ClassVar[str]
    tuple_fields: ClassVar[frozenset[str]] = frozenset()

    def to_dict(self) -> JsonObject:
        """Return a schema-tagged JSON/Arrow-compatible mapping.

        Returns:
            JsonObject: Serialized fields.
        """
        payload: JsonObject = dict(vars(self))
        payload["schema_version"] = self.schema_version
        for name in self.tuple_fields:
            payload[name] = list(cast(tuple[object, ...], payload[name]))
        return payload

    @classmethod
    def from_dict(cls: type[RowT], value: object) -> RowT:
        """Construct one row from an exact schema-tagged mapping.

        Args:
            value (object): Untrusted decoded mapping.

        Returns:
            RowT: Validated row.

        Raises:
            ValueError: If schema, keys, or values are invalid.
        """
        if not isinstance(value, dict) or any(
            not isinstance(key, str) for key in value
        ):
            raise ValueError(f"{cls.__name__} must be an object")
        payload: JsonObject = dict(cast(JsonObject, value))
        if payload.pop("schema_version", None) != cls.schema_version:
            raise ValueError(f"unsupported {cls.__name__} schema")
        expected: set[str] = set(cls.__annotations__) - {
            "schema_version",
            "tuple_fields",
        }
        if set(payload) != expected:
            raise ValueError(f"{cls.__name__} fields differ from schema")
        for name in cls.tuple_fields:
            raw: object = payload[name]
            if not isinstance(raw, (list, tuple)):
                raise ValueError(f"{name} must be a sequence")
            payload[name] = tuple(raw)
        try:
            return cls(
                **payload
            )  # pyright: ignore[reportCallIssue, reportArgumentType]
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid {cls.__name__}: {error}") from error


@dataclass(frozen=True)
class ArtifactContract(SerializableRow):
    """Immutable plan and model identity shared by a shard.

    Attributes:
        plan_sha256 (str): Full-plan digest.
        shard_id (str): Planned shard identity.
        candidate_phase (CandidatePhase): Primary or supplemental phase.
        evaluation_contract_sha256 (str): Inference-contract digest.
        scorer_model_id (str): M4.1 model identity.
        scorer_revision (str): M4.1 revision or export identity.
        qwen_model_id (str): Qwen model identity.
        qwen_revision (str): Qwen revision.
        primary_completion_sha256 (str | None): Parent primary completion.
        coarse_m (int): Multires coarse scale, fixed to two.
        candidate_profile (CandidateProfile): Runtime primary candidate roster.
    """

    schema_version: ClassVar[str] = ARTIFACT_CONTRACT_SCHEMA_VERSION
    plan_sha256: str
    shard_id: str
    candidate_phase: CandidatePhase
    evaluation_contract_sha256: str
    scorer_model_id: str
    scorer_revision: str
    qwen_model_id: str
    qwen_revision: str
    primary_completion_sha256: str | None = None
    coarse_m: int = 2
    candidate_profile: CandidateProfile = "legacy16"

    def __post_init__(self) -> None:
        """Validate immutable identities.

        Returns:
            None.

        Raises:
            ValueError: If an identity or phase is invalid.
        """
        _sha256(self.plan_sha256, "plan_sha256")
        _sha256(self.evaluation_contract_sha256, "evaluation_contract_sha256")
        for name, value in (
            ("shard_id", self.shard_id),
            ("scorer_model_id", self.scorer_model_id),
            ("scorer_revision", self.scorer_revision),
            ("qwen_model_id", self.qwen_model_id),
            ("qwen_revision", self.qwen_revision),
        ):
            _text(value, name)
        if "/" in self.shard_id or self.shard_id in {".", ".."}:
            raise ValueError("shard_id must be a safe path component")
        if self.candidate_phase not in {"primary", "supplemental"}:
            raise ValueError("unsupported candidate_phase")
        if (
            self.candidate_phase == "primary"
            and self.primary_completion_sha256 is not None
        ):
            raise ValueError("primary phase cannot name a parent completion")
        if self.candidate_phase == "supplemental":
            if self.primary_completion_sha256 is None:
                raise ValueError("supplemental phase requires a parent completion")
            _sha256(self.primary_completion_sha256, "primary_completion_sha256")
        if self.coarse_m != 2:
            raise ValueError("M7.2.1 requires coarse_m=2")
        candidate_profile_count(self.candidate_profile)
        if self.candidate_phase != "primary" and self.candidate_profile != "legacy16":
            raise ValueError("topk_dense9 is only a primary candidate profile")

    def to_dict(self) -> JsonObject:
        """Serialize the runtime profile without changing historical contracts.

        Returns:
            JsonObject: Legacy fields plus an explicit nonlegacy profile.
        """
        payload: JsonObject = super().to_dict()
        if self.candidate_profile == "legacy16":
            payload.pop("candidate_profile")
        return payload

    @classmethod
    def from_dict(cls, value: object) -> ArtifactContract:
        """Parse a contract, treating an absent profile as the legacy roster.

        Args:
            value (object): Untrusted schema-tagged contract.

        Returns:
            ArtifactContract: Validated immutable profile binding.

        Raises:
            ValueError: A field, schema or profile is invalid.
        """
        if isinstance(value, dict) and "candidate_profile" not in value:
            value = {**value, "candidate_profile": "legacy16"}
        return super().from_dict(value)


@dataclass(frozen=True)
class ContextRow(SerializableRow):
    """One normalized question context and its fixed geometry."""

    schema_version: ClassVar[str] = CONTEXT_SCHEMA_VERSION
    tuple_fields: ClassVar[frozenset[str]] = frozenset(
        {
            "choice_labels",
            "choice_texts",
            "frame_indices",
            "fine_grid_shape",
            "coarse_grid_shape",
        }
    )
    context_id: str
    sample_id: str
    physical_video_id: str
    split: str
    source_dataset: str
    source_row_sha256: str
    prompt: str
    prompt_sha256: str
    rendered_prompt_sha256: str
    choice_labels: tuple[str, ...]
    choice_texts: tuple[str, ...]
    gold_label: str
    source_frame_count: int
    frame_indices: tuple[int, ...]
    frame_height: int
    frame_width: int
    fine_grid_shape: tuple[int, int, int]
    coarse_grid_shape: tuple[int, int, int]
    reference_scores_key: str

    def __post_init__(self) -> None:
        """Validate context identity, choices, frames, and tensor key.

        Returns:
            None.

        Raises:
            ValueError: If a critical context invariant is violated.
        """
        for name, value in (
            ("context_id", self.context_id),
            ("sample_id", self.sample_id),
            ("physical_video_id", self.physical_video_id),
            ("source_dataset", self.source_dataset),
            ("prompt", self.prompt),
            ("reference_scores_key", self.reference_scores_key),
        ):
            _text(value, name)
        _sha256(self.source_row_sha256, "source_row_sha256")
        _sha256(self.prompt_sha256, "prompt_sha256")
        _sha256(self.rendered_prompt_sha256, "rendered_prompt_sha256")
        if sha256_bytes(self.prompt.encode("utf-8")) != self.prompt_sha256:
            raise ValueError("prompt digest differs")
        if self.split not in {"train", "validation"}:
            raise ValueError("split must be train or validation")
        if (
            len(self.choice_labels) < 2
            or len(self.choice_labels) != len(self.choice_texts)
            or len(set(self.choice_labels)) != len(self.choice_labels)
            or self.gold_label not in self.choice_labels
        ):
            raise ValueError("choices and gold label are inconsistent")
        if any(
            not isinstance(item, str) or not item
            for item in (*self.choice_labels, *self.choice_texts)
        ):
            raise ValueError("choices must be nonempty text")
        if self.source_frame_count <= 0 or not self.frame_indices:
            raise ValueError("source and sampled frame counts must be positive")
        if any(
            index < 0 or index >= self.source_frame_count
            for index in self.frame_indices
        ):
            raise ValueError("sampled frame index is out of range")
        if any(
            left >= right
            for left, right in zip(self.frame_indices, self.frame_indices[1:])
        ):
            raise ValueError("sampled frame indices must increase")
        if self.frame_height <= 0 or self.frame_width <= 0:
            raise ValueError("frame dimensions must be positive")
        if any(
            value <= 0 for value in (*self.fine_grid_shape, *self.coarse_grid_shape)
        ):
            raise ValueError("grid dimensions must be positive")


@dataclass(frozen=True)
class CandidateRow(SerializableRow):
    """One logical generator slot mapped to a physical evaluation.

    Attributes:
        context_id (str): Owning context.
        logical_id (str): Stable logical-candidate identity.
        slot_index (int): Zero-based context-local order.
        slot_name (str): Stable human-readable slot name.
        family (str): Generator family.
        parameter_kind (ParameterKind): Optional-parameter encoding.
        parameter_int (int | None): Integral generator parameter.
        parameter_float (float | None): Floating generator parameter.
        generator_seed (int | None): Deterministic stochastic seed.
        evaluation_id (str): Referenced physical evaluation.
        request_sha256 (str | None): Supplemental control-request digest.
        parent_evaluation_id (str | None): Supplemental parent evaluation.
    """

    schema_version: ClassVar[str] = CANDIDATE_SCHEMA_VERSION
    context_id: str
    logical_id: str
    slot_index: int
    slot_name: str
    family: str
    parameter_kind: ParameterKind
    parameter_int: int | None
    parameter_float: float | None
    generator_seed: int | None
    evaluation_id: str
    request_sha256: str | None = None
    parent_evaluation_id: str | None = None

    def __post_init__(self) -> None:
        """Validate identity, slot order, and parameter encoding.

        Returns:
            None.

        Raises:
            ValueError: If the row is inconsistent.
        """
        for name, value in (
            ("context_id", self.context_id),
            ("logical_id", self.logical_id),
            ("slot_name", self.slot_name),
            ("family", self.family),
            ("evaluation_id", self.evaluation_id),
        ):
            _text(value, name)
        if self.slot_index < 0 or (
            self.generator_seed is not None and self.generator_seed < 0
        ):
            raise ValueError("candidate indices and seeds must be nonnegative")
        present: tuple[bool, bool] = (
            self.parameter_int is not None,
            self.parameter_float is not None,
        )
        expected: dict[str, tuple[bool, bool]] = {
            "none": (False, False),
            "integer": (True, False),
            "float": (False, True),
        }
        if (
            self.parameter_kind not in expected
            or present != expected[self.parameter_kind]
        ):
            raise ValueError("parameter fields differ from parameter_kind")
        if self.parameter_float is not None:
            _finite(self.parameter_float, "parameter_float")
        if self.family == "local_swap":
            if self.request_sha256 is None or self.parent_evaluation_id is None:
                raise ValueError("local_swap requires request and parent lineage")
            _sha256(self.request_sha256, "request_sha256")
            _sha256(self.parent_evaluation_id, "parent_evaluation_id")
        elif self.request_sha256 is not None or self.parent_evaluation_id is not None:
            raise ValueError("only local_swap candidates may carry control lineage")


@dataclass(frozen=True)
class EvaluationRow(SerializableRow):
    """One unique physical mask evaluation and Qwen answer evidence.

    Attributes:
        gold_restricted_log_probability (float | None): Optional scalar projection
            for new gold-only boundary evidence; absent in historical rows.
    """

    schema_version: ClassVar[str] = EVALUATION_SCHEMA_VERSION
    tuple_fields: ClassVar[frozenset[str]] = frozenset(
        {"mask_shape", "option_labels", "option_token_ids", "option_logits"}
    )
    evaluation_id: str
    context_id: str
    mask_sha256: str
    packed_mask: bytes
    mask_shape: tuple[int, int, int]
    fine_kept_tokens: int
    fine_dense_tokens: int
    coarse_tokens: int
    total_tokens: int
    reference_log_probability: float
    option_labels: tuple[str, ...]
    option_token_ids: tuple[int, ...]
    option_logits: tuple[float, ...]
    selected_label: str
    correct: bool
    gold_full_vocab_probability: float
    output_token_id: int
    output_token_text: str
    answer_position: int
    qwen_hidden_key: str
    attempt_id: str
    qwen_forward_seconds: float
    gold_restricted_log_probability: float | None = None

    def __post_init__(self) -> None:
        """Validate mask, cost, option, and tensor-key invariants.

        Returns:
            None.

        Raises:
            ValueError: If the evaluation is internally inconsistent.
        """
        for name, value in (
            ("evaluation_id", self.evaluation_id),
            ("context_id", self.context_id),
            ("selected_label", self.selected_label),
            ("output_token_text", self.output_token_text),
            ("qwen_hidden_key", self.qwen_hidden_key),
            ("attempt_id", self.attempt_id),
        ):
            _text(value, name)
        _sha256(self.mask_sha256, "mask_sha256")
        _sha256(self.attempt_id, "attempt_id")
        dense: int = math.prod(self.mask_shape)
        if dense <= 0 or len(self.packed_mask) != (dense + 7) // 8:
            raise ValueError("packed mask length differs from shape")
        if self.mask_sha256 != packed_mask_sha256(self.mask_shape, self.packed_mask):
            raise ValueError("mask digest differs")
        if self.fine_dense_tokens != dense or not 0 <= self.fine_kept_tokens <= dense:
            raise ValueError("fine token counts differ from mask shape")
        if (
            self.coarse_tokens <= 0
            or self.total_tokens != self.fine_kept_tokens + self.coarse_tokens
        ):
            raise ValueError("total token count is inconsistent")
        if not len(self.option_labels) == len(self.option_token_ids) >= 2:
            raise ValueError("option evidence is not aligned")
        if self.option_logits:
            if len(self.option_logits) != len(self.option_labels):
                raise ValueError("option evidence is not aligned")
            if any(not math.isfinite(value) for value in self.option_logits):
                raise ValueError("option logits must be finite")
        elif self.gold_restricted_log_probability is None:
            raise ValueError("empty option logits require restricted gold evidence")
        if self.selected_label not in self.option_labels:
            raise ValueError("selected label is not an option")
        if self.option_logits:
            selected_index: int = max(
                range(len(self.option_logits)), key=self.option_logits.__getitem__
            )
            if self.selected_label != self.option_labels[selected_index]:
                raise ValueError("selected label differs from option-logit argmax")
        if self.gold_restricted_log_probability is not None:
            _finite(
                self.gold_restricted_log_probability, "gold_restricted_log_probability"
            )
            if self.gold_restricted_log_probability > 0:
                raise ValueError("restricted gold log-probability must be nonpositive")
        if not isinstance(self.correct, bool):
            raise ValueError("correct must be Boolean")
        _finite(self.reference_log_probability, "reference_log_probability")
        _finite(
            self.gold_full_vocab_probability,
            "gold_full_vocab_probability",
            nonnegative=True,
        )
        if self.gold_full_vocab_probability > 1.0:
            raise ValueError("gold probability exceeds one")
        _finite(self.qwen_forward_seconds, "qwen_forward_seconds", nonnegative=True)

    def to_dict(self) -> JsonObject:
        """Serialize scalar evidence only when present, preserving old row bytes.

        Returns:
            JsonObject: Historical fields plus an optional gold scalar.
        """
        payload: JsonObject = super().to_dict()
        if self.gold_restricted_log_probability is None:
            payload.pop("gold_restricted_log_probability")
        return payload

    @classmethod
    def from_dict(cls, value: object) -> EvaluationRow:
        """Parse old full evidence or explicit new scalar evidence.

        Args:
            value (object): Untrusted schema-tagged mapping.

        Returns:
            EvaluationRow: Validated physical evaluation.

        Raises:
            ValueError: If fields, scalar evidence, or geometry differ.
        """
        if isinstance(value, dict) and "gold_restricted_log_probability" not in value:
            value = {**value, "gold_restricted_log_probability": None}
        return super().from_dict(value)

    def as_gold_only(self, gold_label: str) -> EvaluationRow:
        """Drop option logits while retaining the exact restricted gold score.

        Args:
            gold_label (str): Ground-truth restricted-choice label.

        Returns:
            EvaluationRow: Scalar-only projection with unchanged historical facts.

        Raises:
            ValueError: If the gold label or original logit evidence is absent.
        """
        if gold_label not in self.option_labels:
            raise ValueError("gold label is absent from evaluation options")
        if not self.option_logits:
            return self
        return replace(
            self,
            option_logits=(),
            gold_restricted_log_probability=restricted_gold_log_probability(
                self.option_labels, self.option_logits, gold_label
            ),
        )


@dataclass(frozen=True)
class AttemptRow(SerializableRow):
    """One irrevocably charged Qwen forward and its durable status."""

    schema_version: ClassVar[str] = ATTEMPT_SCHEMA_VERSION
    attempt_id: str
    ordinal: int
    shard_id: str
    evaluation_contract_sha256: str
    max_attempts: int
    context_id: str
    evaluation_id: str
    status: AttemptStatus
    reserved_at_unix: float
    finished_at_unix: float | None
    error_type: str | None

    def __post_init__(self) -> None:
        """Validate budget binding and status fields.

        Returns:
            None.

        Raises:
            ValueError: If the attempt is inconsistent.
        """
        _sha256(self.attempt_id, "attempt_id")
        _sha256(self.evaluation_contract_sha256, "evaluation_contract_sha256")
        for name, value in (
            ("shard_id", self.shard_id),
            ("context_id", self.context_id),
            ("evaluation_id", self.evaluation_id),
        ):
            _text(value, name)
        if self.ordinal < 0 or self.max_attempts <= self.ordinal:
            raise ValueError("attempt ordinal exceeds the frozen ceiling")
        _finite(self.reserved_at_unix, "reserved_at_unix", nonnegative=True)
        if self.status == "reserved":
            if self.finished_at_unix is not None or self.error_type is not None:
                raise ValueError("reserved attempt has outcome fields")
        else:
            if (
                self.status not in {"succeeded", "failed"}
                or self.finished_at_unix is None
            ):
                raise ValueError("finished attempt has invalid status/timestamp")
            _finite(self.finished_at_unix, "finished_at_unix", nonnegative=True)
            if self.finished_at_unix < self.reserved_at_unix:
                raise ValueError("attempt finished before reservation")
            if (self.status == "succeeded") != (self.error_type is None):
                raise ValueError("attempt status differs from error_type")
            if self.status == "failed":
                _text(self.error_type, "error_type")


def validate_candidate_profile(
    candidates: Sequence[CandidateRow], profile: CandidateProfile
) -> None:
    """Require the exact deterministic roster for the top-k-first profile.

    Legacy primary and supplemental cardinality remains checked at publication.
    The explicit nine-slot profile also pins names, ratios and parameter kinds
    so another roster cannot be mislabeled as the requested top-k sweep.

    Args:
        candidates (Sequence[CandidateRow]): One context's ordered logical slots.
        profile (CandidateProfile): Declared runtime roster.

    Returns:
        None.

    Raises:
        ValueError: The profile or its exact deterministic slots differ.
    """
    count: int = candidate_profile_count(profile)
    if profile == "legacy16":
        return
    if profile == "boundary17":
        if len(candidates) not in {9, 11, 15, 17}:
            raise ValueError(
                "boundary17 requires nine deterministic plus complete proposal groups"
            )
        validate_candidate_profile(candidates[:9], "topk_dense9")
        extra: Sequence[CandidateRow] = candidates[9:]
        if tuple(row.slot_index for row in candidates) != tuple(
            range(len(candidates))
        ) or any(
            row.family != "bernoulli"
            or row.parameter_kind != "integer"
            or row.parameter_int is None
            or not 0 <= row.parameter_int < 8
            or row.parameter_float is not None
            or row.generator_seed is None
            for row in extra
        ):
            raise ValueError(
                "boundary17 proposal parameters differ from the seeded Bernoulli design"
            )
        return
    if (
        len(candidates) != count
        or tuple(row.slot_index for row in candidates) != tuple(range(count))
        or tuple(row.slot_name for row in candidates)
        != candidate_profile_slot_names(profile)
        or tuple(row.family for row in candidates) != ("dense", *("topk",) * 8)
        or tuple(row.parameter_kind for row in candidates) != ("none", *("float",) * 8)
        or tuple(row.parameter_float for row in candidates)
        != (None, *candidate_profile_spec(profile).rank_topk_keep_ratios)
        or any(
            row.parameter_int is not None or row.generator_seed is not None
            for row in candidates
        )
    ):
        raise ValueError("topk_dense9 requires dense + top-k 10..80 percent slots")


@dataclass(frozen=True)
class NormalizedData:
    """Aligned normalized rows and tensors for complete videos.

    Attributes:
        contexts (tuple[ContextRow, ...]): Stable context rows.
        candidates (tuple[CandidateRow, ...]): Logical mask rows.
        evaluations (tuple[EvaluationRow, ...]): Physical mask rows.
        reference_scores (Mapping[str, torch.Tensor]): CPU FP32 score grids.
        qwen_hidden (Mapping[str, torch.Tensor]): CPU BF16 hidden vectors.
        candidate_profile (CandidateProfile): Runtime logical candidate roster.
        boundary_sampling (tuple[BoundarySamplingRecord, ...]): Terminal boundary
            decisions, omitted for historical profiles.
        imported_evaluations (tuple[ImportedEvaluationRecord, ...]): Prior Qwen
            observations authenticated without charging this run's ledger.
    """

    contexts: tuple[ContextRow, ...]
    candidates: tuple[CandidateRow, ...]
    evaluations: tuple[EvaluationRow, ...]
    reference_scores: Mapping[str, torch.Tensor]
    qwen_hidden: Mapping[str, torch.Tensor]
    candidate_profile: CandidateProfile = "legacy16"
    boundary_sampling: tuple[BoundarySamplingRecord, ...] = ()
    imported_evaluations: tuple[ImportedEvaluationRecord, ...] = ()

    def __post_init__(self) -> None:
        """Validate cross-table references and tensor alignment.

        Returns:
            None.

        Raises:
            ValueError: If rows or tensors are incomplete or misaligned.
        """
        candidate_profile_count(self.candidate_profile)
        context_ids: tuple[str, ...] = tuple(row.context_id for row in self.contexts)
        evaluation_ids: tuple[str, ...] = tuple(
            row.evaluation_id for row in self.evaluations
        )
        if not context_ids or len(set(context_ids)) != len(context_ids):
            raise ValueError("contexts must be nonempty and unique")
        if (
            not self.candidates
            or not evaluation_ids
            or len(set(evaluation_ids)) != len(evaluation_ids)
        ):
            raise ValueError("candidate/evaluation rows must be nonempty and unique")
        context_set: set[str] = set(context_ids)
        evaluation_set: set[str] = set(evaluation_ids)
        if any(
            row.context_id not in context_set
            for row in (*self.candidates, *self.evaluations)
        ):
            raise ValueError("row references an unknown context")
        evaluation_context: dict[str, str] = {
            row.evaluation_id: row.context_id for row in self.evaluations
        }
        if any(
            evaluation_context.get(row.evaluation_id) != row.context_id
            for row in self.candidates
        ):
            raise ValueError("candidate references an unknown evaluation")
        if {row.evaluation_id for row in self.candidates} != evaluation_set:
            raise ValueError("every evaluation needs a logical alias")
        for context in self.contexts:
            logical: tuple[CandidateRow, ...] = tuple(
                row for row in self.candidates if row.context_id == context.context_id
            )
            physical: tuple[EvaluationRow, ...] = tuple(
                row for row in self.evaluations if row.context_id == context.context_id
            )
            if tuple(row.slot_index for row in logical) != tuple(range(len(logical))):
                raise ValueError("candidate slots must be contiguous per context")
            validate_candidate_profile(logical, self.candidate_profile)
            if any(row.option_labels != context.choice_labels for row in physical):
                raise ValueError("evaluation choices differ from context")
            option_token_ids: set[tuple[int, ...]] = {
                row.option_token_ids for row in physical
            }
            if len(option_token_ids) != 1:
                raise ValueError("option token IDs differ within one context")
            if any(
                row.correct != (row.selected_label == context.gold_label)
                or row.mask_shape != context.fine_grid_shape
                or row.coarse_tokens != math.prod(context.coarse_grid_shape)
                for row in physical
            ):
                raise ValueError("evaluation answer or geometry differs from context")
        if set(self.reference_scores) != {
            row.reference_scores_key for row in self.contexts
        }:
            raise ValueError("reference score keys differ from contexts")
        if set(self.qwen_hidden) != {row.qwen_hidden_key for row in self.evaluations}:
            raise ValueError("hidden keys differ from evaluations")
        hidden_widths: set[int] = set()
        for context in self.contexts:
            scores: torch.Tensor = self.reference_scores[
                context.reference_scores_key
            ]  # (L, gh, gw)
            if (
                scores.device.type != "cpu"
                or scores.dtype != torch.float32
                or not scores.is_contiguous()
                or tuple(scores.shape) != context.fine_grid_shape
                or not bool(torch.isfinite(scores).all().item())
            ):
                raise ValueError(
                    "reference score tensor violates the FP32 grid contract"
                )
        for evaluation in self.evaluations:
            hidden: torch.Tensor = self.qwen_hidden[
                evaluation.qwen_hidden_key
            ]  # (hidden_size,) for old full rows; (0,) for new gold-only rows.
            if (
                hidden.device.type != "cpu"
                or hidden.dtype != torch.bfloat16
                or hidden.ndim != 1
                or not hidden.is_contiguous()
            ):
                raise ValueError("Qwen hidden tensor violates the BF16 vector contract")
            if (
                evaluation.gold_restricted_log_probability is not None
                and self.candidate_profile != "boundary17"
            ):
                raise ValueError("restricted gold evidence requires boundary17")
            if not evaluation.option_logits:
                if self.candidate_profile != "boundary17" or hidden.numel() != 0:
                    raise ValueError(
                        "gold-only boundary rows require empty hidden vectors"
                    )
            elif hidden.numel() == 0:
                raise ValueError("full Qwen evidence requires a nonempty hidden vector")
            else:
                hidden_widths.add(hidden.numel())
        if len(hidden_widths) > 1:
            raise ValueError("Qwen hidden vectors must share one width")
        validate_boundary_data(self)

    @property
    def video_ids(self) -> tuple[str, ...]:
        """Return distinct videos in context order.

        Returns:
            tuple[str, ...]: Ordered video identities.
        """
        return tuple(dict.fromkeys(row.physical_video_id for row in self.contexts))

    @classmethod
    def combine(cls, parts: Sequence[NormalizedData]) -> NormalizedData:
        """Combine plan-ordered disjoint video payloads.

        Args:
            parts (Sequence[NormalizedData]): Ordered payloads.

        Returns:
            NormalizedData: Combined payload.

        Raises:
            ValueError: If no parts are supplied or tensor keys overlap.
        """
        if not parts:
            raise ValueError("cannot combine no video payloads")
        if any(part.candidate_profile != parts[0].candidate_profile for part in parts):
            raise ValueError("video candidate profiles differ")
        scores: dict[str, torch.Tensor] = {}
        hidden: dict[str, torch.Tensor] = {}
        for part in parts:
            if set(scores).intersection(part.reference_scores) or set(
                hidden
            ).intersection(part.qwen_hidden):
                raise ValueError("video tensor keys overlap")
            scores.update(part.reference_scores)
            hidden.update(part.qwen_hidden)
        return cls(
            tuple(row for part in parts for row in part.contexts),
            tuple(row for part in parts for row in part.candidates),
            tuple(row for part in parts for row in part.evaluations),
            scores,
            hidden,
            candidate_profile=parts[0].candidate_profile,
            boundary_sampling=tuple(
                record for part in parts for record in part.boundary_sampling
            ),
            imported_evaluations=tuple(
                record for part in parts for record in part.imported_evaluations
            ),
        )


# Explicit schemas make Parquet a stable contract while conversion remains generic.
_SHAPE: Final[pa.DataType] = pa.list_(pa.int32(), 3)
CONTEXT_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        ("schema_version", pa.string()),
        ("context_id", pa.string()),
        ("sample_id", pa.string()),
        ("physical_video_id", pa.string()),
        ("split", pa.string()),
        ("source_dataset", pa.string()),
        ("source_row_sha256", pa.string()),
        ("prompt", pa.string()),
        ("prompt_sha256", pa.string()),
        ("rendered_prompt_sha256", pa.string()),
        ("choice_labels", pa.list_(pa.string())),
        ("choice_texts", pa.list_(pa.string())),
        ("gold_label", pa.string()),
        ("source_frame_count", pa.int64()),
        ("frame_indices", pa.list_(pa.int64())),
        ("frame_height", pa.int32()),
        ("frame_width", pa.int32()),
        ("fine_grid_shape", _SHAPE),
        ("coarse_grid_shape", _SHAPE),
        ("reference_scores_key", pa.string()),
    ]
)
CANDIDATE_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        ("schema_version", pa.string()),
        ("context_id", pa.string()),
        ("logical_id", pa.string()),
        ("slot_index", pa.int32()),
        ("slot_name", pa.string()),
        ("family", pa.string()),
        ("parameter_kind", pa.string()),
        ("parameter_int", pa.int64()),
        ("parameter_float", pa.float64()),
        ("generator_seed", pa.int64()),
        ("evaluation_id", pa.string()),
        ("request_sha256", pa.string()),
        ("parent_evaluation_id", pa.string()),
    ]
)
EVALUATION_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        ("schema_version", pa.string()),
        ("evaluation_id", pa.string()),
        ("context_id", pa.string()),
        ("mask_sha256", pa.string()),
        ("packed_mask", pa.binary()),
        ("mask_shape", _SHAPE),
        ("fine_kept_tokens", pa.int64()),
        ("fine_dense_tokens", pa.int64()),
        ("coarse_tokens", pa.int64()),
        ("total_tokens", pa.int64()),
        ("reference_log_probability", pa.float64()),
        ("option_labels", pa.list_(pa.string())),
        ("option_token_ids", pa.list_(pa.int64())),
        ("option_logits", pa.list_(pa.float64())),
        ("selected_label", pa.string()),
        ("correct", pa.bool_()),
        ("gold_full_vocab_probability", pa.float64()),
        ("output_token_id", pa.int64()),
        ("output_token_text", pa.string()),
        ("answer_position", pa.int64()),
        ("qwen_hidden_key", pa.string()),
        ("attempt_id", pa.string()),
        ("qwen_forward_seconds", pa.float64()),
    ]
)
# Scalar evidence adds a column only to new boundary artifacts, never old tables.
EVALUATION_GOLD_SCHEMA: Final[pa.Schema] = EVALUATION_SCHEMA.append(
    pa.field("gold_restricted_log_probability", pa.float64())
)


__all__: list[str] = [
    "ARTIFACT_CONTRACT_SCHEMA_VERSION",
    "ATTEMPT_SCHEMA_VERSION",
    "ArtifactContract",
    "AttemptRow",
    "AttemptStatus",
    "CANDIDATE_SCHEMA",
    "CANDIDATE_SCHEMA_VERSION",
    "CONTEXT_SCHEMA",
    "CONTEXT_SCHEMA_VERSION",
    "CandidatePhase",
    "CandidateRow",
    "ContextRow",
    "EVALUATION_SCHEMA",
    "EVALUATION_GOLD_SCHEMA",
    "EVALUATION_SCHEMA_VERSION",
    "EvaluationRow",
    "JsonObject",
    "NormalizedData",
    "ParameterKind",
    "SerializableRow",
    "canonical_json",
    "packed_mask_sha256",
    "reference_log_probability_fp32",
    "restricted_gold_log_probability",
    "validate_candidate_profile",
    "sha256_bytes",
]
