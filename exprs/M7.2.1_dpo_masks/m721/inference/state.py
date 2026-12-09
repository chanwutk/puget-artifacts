# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Durable per-context, per-mask, and per-video resume state for M7.2.1."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast, Final

import torch
from m721.artifact.boundary import BoundarySamplingRecord, ImportedEvaluationRecord
from m721.artifact.rows import (
    ArtifactContract,
    AttemptRow,
    AttemptStatus,
    CandidateRow,
    canonical_json,
    ContextRow,
    EvaluationRow,
    JsonObject,
    NormalizedData,
    restricted_gold_log_probability,
    sha256_bytes,
    validate_candidate_profile,
)
from m721.artifact.shard import (
    ATTEMPTS_FILENAME,
    publish_video_commit,
    validate_video_commit,
    ValidatedVideoCommit,
)
from m721.contract import candidate_profile_count, CandidateProfile, sha256_json
from m721.inference.masks import (
    packed_mask_sha256,
    reference_log_probability,
    reference_logits_sha256,
)
from safetensors import safe_open
from safetensors.torch import save_file
from stove.keep_mask import unpack_keep_mask

CONTEXT_PLAN_SCHEMA_VERSION: Final[str] = "m721-context-plan-state-v2"
MASK_RESULT_SCHEMA_VERSION: Final[str] = "m721-mask-result-state-v2"
ATTEMPT_LEDGER_SCHEMA_VERSION: Final[str] = "m721-attempt-ledger-v2"
MEDIA_FRAME_BINDING_SCHEMA_VERSION: Final[str] = "m721-media-frame-binding-v1"
REFERENCE_SCORES_TENSOR_NAME: Final[str] = "reference_scores_fp32"
QWEN_HIDDEN_TENSOR_NAME: Final[str] = "hidden_bf16"
METADATA_KEY: Final[str] = "m721_state"


class AttemptBudgetExhausted(RuntimeError):
    """Raised before a Qwen forward that would exceed the frozen ceiling."""


def _safe_token(value: str, name: str) -> None:
    """Require a nonempty path-safe token.

    Args:
        value (str): Candidate token.
        name (str): Diagnostic field name.

    Returns:
        None.

    Raises:
        ValueError: If the token is unsafe.
    """
    allowed: str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
    if not value or any(character not in allowed for character in value):
        raise ValueError(f"{name} must be a safe token")


def _checkpoint_key(*parts: str) -> str:
    """Hash length-prefixed checkpoint identity parts.

    Args:
        *parts (str): Identity parts.

    Returns:
        str: Lowercase SHA-256.
    """
    payload: bytes = b"".join(
        len(part.encode("utf-8")).to_bytes(8, "big") + part.encode("utf-8")
        for part in parts
    )
    return sha256_bytes(payload)


def _tensor_sha256(value: torch.Tensor) -> str:
    """Hash one tensor's dtype, shape, and exact contiguous CPU bytes.

    Args:
        value (torch.Tensor): Tensor to authenticate.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    tensor: torch.Tensor = value.detach().to(device="cpu").contiguous()
    header: bytes = (
        str(tensor.dtype).encode("ascii")
        + b"\0"
        + str(tuple(tensor.shape)).encode("ascii")
        + b"\0"
    )
    digest: hashlib._Hash = hashlib.sha256()
    digest.update(header)
    # Hash the contiguous tensor buffer directly.  Materializing ``bytes`` here
    # would transiently duplicate up to an entire 512-frame decoded video.
    buffer: memoryview = tensor.view(torch.uint8).numpy().data.cast("B")
    digest.update(buffer)
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    """Fsync one directory after an atomic replacement.

    Args:
        path (Path): Existing directory.

    Returns:
        None.
    """
    descriptor: int = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_safetensors(
    path: Path,
    tensors: Mapping[str, torch.Tensor],
    metadata: JsonObject,
    token: str,
) -> None:
    """Atomically publish one fsynced safetensors checkpoint.

    Args:
        path (Path): Final checkpoint path.
        tensors (Mapping[str, torch.Tensor]): CPU tensors.
        metadata (JsonObject): Canonical state metadata.
        token (str): Job/restart-scoped staging token.

    Returns:
        None.

    Raises:
        FileExistsError: If final or staging state exists.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.with_name(f".{path.name}.{token}.incomplete")
    if (
        path.exists()
        or path.is_symlink()
        or temporary.exists()
        or temporary.is_symlink()
    ):
        raise FileExistsError(f"checkpoint already exists: {path}")
    try:
        save_file(
            dict(tensors), temporary, metadata={METADATA_KEY: canonical_json(metadata)}
        )
        descriptor: int = os.open(temporary, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(
    path: Path,
    payload: JsonObject,
    token: str,
) -> None:
    """Atomically publish one compact, fsynced JSON state file.

    Args:
        path (Path): Final state path.
        payload (JsonObject): Canonical JSON-compatible state.
        token (str): Job/restart-scoped staging token.

    Returns:
        None.

    Raises:
        FileExistsError: If final or staging state exists.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path = path.with_name(f".{path.name}.{token}.incomplete")
    if (
        path.exists()
        or path.is_symlink()
        or temporary.exists()
        or temporary.is_symlink()
    ):
        raise FileExistsError(f"state already exists: {path}")
    encoded: bytes = (canonical_json(payload) + "\n").encode("utf-8")
    try:
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _load_json(path: Path) -> JsonObject:
    """Load one canonical compact JSON state file.

    Args:
        path (Path): Existing state path.

    Returns:
        JsonObject: Parsed canonical object.

    Raises:
        RuntimeError: If the path or payload is malformed.
    """
    try:
        if path.is_symlink() or not path.is_file():
            raise ValueError("state is not a regular file")
        encoded: bytes = path.read_bytes()
        raw: object = json.loads(encoded)
        if not isinstance(raw, dict):
            raise ValueError("state payload must be an object")
        payload: JsonObject = cast(JsonObject, raw)
        if encoded != (canonical_json(payload) + "\n").encode("utf-8"):
            raise ValueError("state payload is noncanonical")
        return payload
    except (OSError, TypeError, ValueError) as error:
        raise RuntimeError(f"invalid JSON state {path}: {error}") from error


def _load_checkpoint(path: Path, tensor_name: str) -> tuple[JsonObject, torch.Tensor]:
    """Load one exact single-tensor checkpoint.

    Args:
        path (Path): Existing checkpoint.
        tensor_name (str): Required tensor key.

    Returns:
        tuple[JsonObject, torch.Tensor]: Metadata and CPU tensor.

    Raises:
        RuntimeError: If metadata or tensor keys are malformed.
    """
    try:
        if path.is_symlink() or not path.is_file():
            raise ValueError("checkpoint is not a regular file")
        with safe_open(path, framework="pt", device="cpu") as handle:
            metadata: Mapping[str, str] = handle.metadata() or {}
            if set(handle.keys()) != {tensor_name} or set(metadata) != {METADATA_KEY}:
                raise ValueError("checkpoint keys differ from schema")
            raw: object = json.loads(metadata[METADATA_KEY])
            tensor: torch.Tensor = handle.get_tensor(
                tensor_name
            )  # shape is state-specific
        if not isinstance(raw, dict):
            raise ValueError("checkpoint metadata must be an object")
        payload: JsonObject = cast(JsonObject, raw)
        if metadata[METADATA_KEY] != canonical_json(payload):
            raise ValueError("checkpoint metadata is noncanonical")
        return payload, tensor
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise RuntimeError(f"invalid checkpoint {path}: {error}") from error


@dataclass(frozen=True)
class PhysicalMaskPlan:
    """One deduplicated physical fine mask persisted before Qwen.

    Attributes:
        evaluation_id (str): Physical evaluation identity.
        packed_mask (bytes): C-order, big-bit-order packed Boolean mask.
        shape (tuple[int, int, int]): Fine-grid shape.
        fine_kept_tokens (int): Retained fine tokens.
        fine_dense_tokens (int): Dense fine tokens.
        coarse_tokens (int): Always-kept ``m=2`` coarse tokens.
        reference_log_probability (float): FP32 raw-sum policy log-probability.
    """

    evaluation_id: str
    packed_mask: bytes
    shape: tuple[int, int, int]
    fine_kept_tokens: int
    fine_dense_tokens: int
    coarse_tokens: int
    reference_log_probability: float

    def __post_init__(self) -> None:
        """Validate mask shape, packed size, and costs.

        Returns:
            None.

        Raises:
            ValueError: If a mask or cost invariant differs.
        """
        dense: int = math.prod(self.shape)
        if (
            not self.evaluation_id
            or dense <= 0
            or len(self.packed_mask) != (dense + 7) // 8
        ):
            raise ValueError("physical mask identity, shape, or bytes are invalid")
        if self.fine_dense_tokens != dense or not 0 <= self.fine_kept_tokens <= dense:
            raise ValueError("fine token counts differ from mask shape")
        padding: int = (-dense) % 8
        if sum(byte.bit_count() for byte in self.packed_mask) != self.fine_kept_tokens:
            raise ValueError("fine kept-token count differs from packed mask")
        if padding and self.packed_mask[-1] & ((1 << padding) - 1):
            raise ValueError("packed mask has nonzero padding bits")
        if self.coarse_tokens <= 0 or not math.isfinite(self.reference_log_probability):
            raise ValueError("coarse cost or reference log-probability is invalid")

    @property
    def mask_sha256(self) -> str:
        """Return the generator-owned exact mask digest.

        Returns:
            str: Lowercase SHA-256.
        """
        return packed_mask_sha256(self.shape, self.packed_mask)

    def to_dict(self) -> JsonObject:
        """Serialize plan metadata.

        Returns:
            JsonObject: JSON-compatible mask fields.
        """
        return {
            "evaluation_id": self.evaluation_id,
            "packed_mask_hex": self.packed_mask.hex(),
            "shape": list(self.shape),
            "fine_kept_tokens": self.fine_kept_tokens,
            "fine_dense_tokens": self.fine_dense_tokens,
            "coarse_tokens": self.coarse_tokens,
            "reference_log_probability": self.reference_log_probability,
        }

    @classmethod
    def from_dict(cls, value: object) -> PhysicalMaskPlan:
        """Parse persisted mask metadata.

        Args:
            value (object): Decoded mapping.

        Returns:
            PhysicalMaskPlan: Validated mask plan.

        Raises:
            ValueError: If fields or values are malformed.
        """
        if not isinstance(value, dict):
            raise ValueError("physical mask plan must be an object")
        payload: JsonObject = cast(JsonObject, value)
        expected: set[str] = {
            "evaluation_id",
            "packed_mask_hex",
            "shape",
            "fine_kept_tokens",
            "fine_dense_tokens",
            "coarse_tokens",
            "reference_log_probability",
        }
        if set(payload) != expected:
            raise ValueError("physical mask plan fields differ")
        try:
            shape: tuple[int, int, int] = cast(
                tuple[int, int, int], tuple(cast(Sequence[int], payload["shape"]))
            )
            return cls(
                evaluation_id=cast(str, payload["evaluation_id"]),
                packed_mask=bytes.fromhex(cast(str, payload["packed_mask_hex"])),
                shape=shape,
                fine_kept_tokens=cast(int, payload["fine_kept_tokens"]),
                fine_dense_tokens=cast(int, payload["fine_dense_tokens"]),
                coarse_tokens=cast(int, payload["coarse_tokens"]),
                reference_log_probability=float(
                    cast(float, payload["reference_log_probability"])
                ),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid physical mask plan: {error}") from error


@dataclass(frozen=True)
class ContextPlan:
    """A complete pre-Qwen score and logical/physical mask plan.

    Attributes:
        context (ContextRow): Fixed context identity and geometry.
        candidates (tuple[CandidateRow, ...]): Ordered logical candidates.
        physical_masks (tuple[PhysicalMaskPlan, ...]): Deduplicated masks.
        reference_scores_fp32 (torch.Tensor): CPU FP32 ``(L, gh, gw)`` scores.
        candidate_profile (CandidateProfile): Declared runtime logical roster.
        boundary_sampling (BoundarySamplingRecord | None): Terminal adaptive decisions.
    """

    context: ContextRow
    candidates: tuple[CandidateRow, ...]
    physical_masks: tuple[PhysicalMaskPlan, ...]
    reference_scores_fp32: torch.Tensor  # (L, gh, gw)
    candidate_profile: CandidateProfile = "legacy16"
    boundary_sampling: BoundarySamplingRecord | None = None

    def __post_init__(self) -> None:
        """Validate score, candidate, and mask alignment.

        Returns:
            None.

        Raises:
            ValueError: If the plan is incomplete or misaligned.
        """
        scores: torch.Tensor = self.reference_scores_fp32  # (L, gh, gw)
        if (
            scores.device.type != "cpu"
            or scores.dtype != torch.float32
            or not scores.is_contiguous()
            or tuple(scores.shape) != self.context.fine_grid_shape
            or not bool(torch.isfinite(scores).all().item())
        ):
            raise ValueError("reference scores violate the CPU-FP32 grid contract")
        if tuple(row.slot_index for row in self.candidates) != tuple(
            range(len(self.candidates))
        ):
            raise ValueError("logical slots must be contiguous")
        if any(row.context_id != self.context.context_id for row in self.candidates):
            raise ValueError("candidate context differs from plan")
        validate_candidate_profile(self.candidates, self.candidate_profile)
        evaluation_ids: tuple[str, ...] = tuple(
            mask.evaluation_id for mask in self.physical_masks
        )
        if not evaluation_ids or len(set(evaluation_ids)) != len(evaluation_ids):
            raise ValueError("physical evaluations must be nonempty and unique")
        if {row.evaluation_id for row in self.candidates} != set(evaluation_ids):
            raise ValueError("logical candidates and physical masks differ")
        if any(
            mask.shape != self.context.fine_grid_shape for mask in self.physical_masks
        ):
            raise ValueError("mask shape differs from context geometry")
        if self.boundary_sampling is not None and (
            self.candidate_profile != "boundary17"
            or self.boundary_sampling.context_id != self.context.context_id
            or self.boundary_sampling.raw_logits_sha256
            != reference_logits_sha256(scores)
        ):
            raise ValueError("adaptive sampling metadata differs from the context plan")

    def metadata_dict(self) -> JsonObject:
        """Return checkpoint metadata excluding the score tensor.

        Returns:
            JsonObject: Canonical plan metadata.
        """
        payload: JsonObject = {
            "context": self.context.to_dict(),
            "candidates": [row.to_dict() for row in self.candidates],
            "physical_masks": [mask.to_dict() for mask in self.physical_masks],
            "reference_scores_sha256": reference_logits_sha256(
                self.reference_scores_fp32
            ),
        }
        if self.candidate_profile != "legacy16":
            payload["candidate_profile"] = self.candidate_profile
        if self.boundary_sampling is not None:
            payload["boundary_sampling"] = self.boundary_sampling.to_dict()
        return payload

    @classmethod
    def from_metadata(cls, value: object, scores: torch.Tensor) -> ContextPlan:
        """Parse a base or extended plan using the same exact row boundary.

        Args:
            value (object): Untrusted plan metadata.
            scores (torch.Tensor): Stored CPU-FP32 fine logits ``(L, gh, gw)``.

        Returns:
            ContextPlan: Aligned rows and authenticated score digest.

        Raises:
            ValueError: Metadata fields or the score digest differ.
        """
        if not isinstance(value, dict):
            raise ValueError("context plan metadata must be an object")
        payload: JsonObject = cast(JsonObject, value)
        required: set[str] = {
            "context",
            "candidates",
            "physical_masks",
            "reference_scores_sha256",
        }
        if not required <= set(payload) or set(payload) - required - {
            "candidate_profile",
            "boundary_sampling",
        }:
            raise ValueError("context plan fields differ")
        if payload["reference_scores_sha256"] != reference_logits_sha256(scores):
            raise ValueError("context-plan score digest differs")
        return cls(
            context=ContextRow.from_dict(payload["context"]),
            candidates=tuple(
                CandidateRow.from_dict(item)
                for item in cast(Sequence[object], payload["candidates"])
            ),
            physical_masks=tuple(
                PhysicalMaskPlan.from_dict(item)
                for item in cast(Sequence[object], payload["physical_masks"])
            ),
            reference_scores_fp32=scores,
            candidate_profile=cast(
                CandidateProfile, payload.get("candidate_profile", "legacy16")
            ),
            boundary_sampling=(
                BoundarySamplingRecord.from_dict(payload["boundary_sampling"])
                if "boundary_sampling" in payload
                else None
            ),
        )


def _validate_context_plan_logps(plan: ContextPlan) -> None:
    """Check all stored mask log-probabilities before any Qwen reservation.

    Args:
        plan (ContextPlan): Newly generated in-memory context plan.

    Returns:
        None.

    Raises:
        ValueError: If a stored score differs by more than one FP32 ULP.
    """
    for physical in plan.physical_masks:
        mask: torch.Tensor = torch.from_numpy(  # (L, gh, gw)
            unpack_keep_mask(physical.packed_mask.hex(), physical.shape)
        )
        computed: torch.Tensor = torch.tensor(
            reference_log_probability(plan.reference_scores_fp32, mask),
            dtype=torch.float32,
        )  # ()
        stored: torch.Tensor = torch.tensor(
            physical.reference_log_probability, dtype=torch.float32
        )  # ()
        lower: torch.Tensor = torch.nextafter(computed, torch.tensor(-math.inf))  # ()
        upper: torch.Tensor = torch.nextafter(computed, torch.tensor(math.inf))  # ()
        if not bool((stored == computed) | (stored == lower) | (stored == upper)):
            raise ValueError(
                "reference log-probability differs before Qwen: "
                f"{physical.evaluation_id}"
            )


@dataclass(frozen=True)
class QwenObservation:
    """Answer evidence and pre-LM hidden state from one Qwen forward.

    Attributes:
        evaluation_id (str): Physical evaluation identity.
        option_token_ids (tuple[int, ...]): Ordered option token IDs.
        option_logits (tuple[float, ...]): Ordered option logits.
        selected_label (str): Selected option label.
        correct (bool): Whether the selected label is gold.
        gold_full_vocab_probability (float): Gold token softmax probability.
        output_token_id (int): Selected output token ID.
        output_token_text (str): Decoded selected output token.
        answer_position (int): Position whose logits and hidden state were used.
        hidden_bf16 (torch.Tensor): CPU BF16 ``(hidden_size,)`` pre-LM vector.
        qwen_forward_seconds (float): Forward time.
        gold_restricted_log_probability (float | None): Direct gold score for
            gold-only results; absent in historical observations.
    """

    evaluation_id: str
    option_token_ids: tuple[int, ...]
    option_logits: tuple[float, ...]
    selected_label: str
    correct: bool
    gold_full_vocab_probability: float
    output_token_id: int
    output_token_text: str
    answer_position: int
    hidden_bf16: torch.Tensor
    qwen_forward_seconds: float
    gold_restricted_log_probability: float | None = None

    def __post_init__(self) -> None:
        """Validate aligned finite answer evidence and hidden state.

        Returns:
            None.

        Raises:
            ValueError: If the observation is malformed.
        """
        hidden: torch.Tensor = self.hidden_bf16  # (hidden_size,)
        if (
            not self.evaluation_id
            or not self.selected_label
            or not self.output_token_text
        ):
            raise ValueError("observation identities and output text must be nonempty")
        gold_only: bool = self.gold_restricted_log_probability is not None
        if (
            len(self.option_token_ids) < 2
            or (not gold_only and len(self.option_token_ids) != len(self.option_logits))
            or (gold_only and self.option_logits)
        ):
            raise ValueError("option evidence is not aligned")
        if gold_only and (
            not math.isfinite(cast(float, self.gold_restricted_log_probability))
            or cast(float, self.gold_restricted_log_probability) > 0.0
        ):
            raise ValueError("restricted gold log probability is invalid")
        if any(not math.isfinite(value) for value in self.option_logits):
            raise ValueError("option logits must be finite")
        if (
            not isinstance(self.correct, bool)
            or not 0.0 <= self.gold_full_vocab_probability <= 1.0
        ):
            raise ValueError("correctness or gold probability is invalid")
        if (
            hidden.device.type != "cpu"
            or hidden.dtype != torch.bfloat16
            or hidden.ndim != 1
            or (hidden.numel() != 0 if gold_only else hidden.numel() == 0)
        ):
            raise ValueError("hidden state differs from the observation format")
        if (
            not math.isfinite(self.qwen_forward_seconds)
            or self.qwen_forward_seconds < 0
        ):
            raise ValueError("Qwen forward time is invalid")

    def metadata_dict(self) -> JsonObject:
        """Return checkpoint metadata excluding the hidden tensor.

        Returns:
            JsonObject: JSON-compatible observation fields.
        """
        payload: JsonObject = {
            "evaluation_id": self.evaluation_id,
            "option_token_ids": list(self.option_token_ids),
            "option_logits": list(self.option_logits),
            "selected_label": self.selected_label,
            "correct": self.correct,
            "gold_full_vocab_probability": self.gold_full_vocab_probability,
            "output_token_id": self.output_token_id,
            "output_token_text": self.output_token_text,
            "answer_position": self.answer_position,
            "qwen_forward_seconds": self.qwen_forward_seconds,
            "hidden_sha256": _tensor_sha256(self.hidden_bf16),
        }
        if self.gold_restricted_log_probability is not None:
            payload["gold_restricted_log_probability"] = (
                self.gold_restricted_log_probability
            )
        return payload

    def as_gold_only(
        self, option_labels: tuple[str, ...], gold_label: str
    ) -> QwenObservation:
        """Discard answer vectors while preserving the selector's gold score.

        Args:
            option_labels (tuple[str, ...]): Labels aligned with option logits.
            gold_label (str): Annotated correct option.

        Returns:
            QwenObservation: Scalar answer evidence with empty vector payloads.
        """
        if self.gold_restricted_log_probability is not None:
            return self
        return replace(
            self,
            gold_restricted_log_probability=restricted_gold_log_probability(
                option_labels, self.option_logits, gold_label
            ),
            option_logits=(),
            hidden_bf16=torch.empty(0, dtype=torch.bfloat16),  # (0,)
        )

    @classmethod
    def from_metadata(cls, value: object, hidden_bf16: torch.Tensor) -> QwenObservation:
        """Parse observation metadata and attach its hidden tensor.

        Args:
            value (object): Decoded metadata.
            hidden_bf16 (torch.Tensor): CPU hidden vector.

        Returns:
            QwenObservation: Validated observation.

        Raises:
            ValueError: If metadata is malformed.
        """
        if not isinstance(value, dict):
            raise ValueError("Qwen observation must be an object")
        payload: JsonObject = cast(JsonObject, value)
        try:
            observation: QwenObservation = cls(
                evaluation_id=cast(str, payload["evaluation_id"]),
                option_token_ids=tuple(
                    cast(Sequence[int], payload["option_token_ids"])
                ),
                option_logits=tuple(
                    float(item)
                    for item in cast(Sequence[float], payload["option_logits"])
                ),
                selected_label=cast(str, payload["selected_label"]),
                correct=cast(bool, payload["correct"]),
                gold_full_vocab_probability=float(
                    cast(float, payload["gold_full_vocab_probability"])
                ),
                output_token_id=cast(int, payload["output_token_id"]),
                output_token_text=cast(str, payload["output_token_text"]),
                answer_position=cast(int, payload["answer_position"]),
                hidden_bf16=hidden_bf16,
                qwen_forward_seconds=float(
                    cast(float, payload["qwen_forward_seconds"])
                ),
                gold_restricted_log_probability=(
                    float(cast(float, payload["gold_restricted_log_probability"]))
                    if "gold_restricted_log_probability" in payload
                    else None
                ),
            )
            if payload.get("hidden_sha256") != _tensor_sha256(hidden_bf16):
                raise ValueError("Qwen hidden-state digest differs")
            return observation
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid Qwen observation: {error}") from error


@dataclass(frozen=True)
class MaskResult:
    """One successful physical-mask checkpoint.

    Attributes:
        context_id (str): Owning context.
        attempt (AttemptRow): Successful charged attempt.
        observation (QwenObservation): Answer evidence and hidden state.
        source_evidence (ImportedEvaluationRecord | None): Authenticated uncharged import.
    """

    context_id: str
    attempt: AttemptRow
    observation: QwenObservation
    source_evidence: ImportedEvaluationRecord | None = None

    def __post_init__(self) -> None:
        """Validate result identity and successful status.

        Returns:
            None.

        Raises:
            ValueError: If identities or status differ.
        """
        if (
            self.attempt.status != "succeeded"
            or self.attempt.context_id != self.context_id
            or self.attempt.evaluation_id != self.observation.evaluation_id
        ):
            raise ValueError("mask result identity/status is inconsistent")
        if self.source_evidence is not None and (
            self.source_evidence.original_attempt != self.attempt
            or self.source_evidence.original_evaluation.evaluation_id
            != self.observation.evaluation_id
        ):
            raise ValueError("imported mask result differs from its original evidence")

    @property
    def qwen_hidden_key(self) -> str:
        """Return the stable tensor key for this evaluation.

        Returns:
            str: Safetensors key.
        """
        return f"evaluation_{self.observation.evaluation_id}"

    def to_evaluation_row(
        self, context: ContextRow, physical_mask: PhysicalMaskPlan
    ) -> EvaluationRow:
        """Build the normalized physical-evaluation row.

        Args:
            context (ContextRow): Owning context and options.
            physical_mask (PhysicalMaskPlan): Exact evaluated mask and costs.

        Returns:
            EvaluationRow: Normalized row.

        Raises:
            ValueError: If context, mask, or correctness differs.
        """
        if (
            context.context_id != self.context_id
            or physical_mask.evaluation_id != self.observation.evaluation_id
        ):
            raise ValueError("result, context, and mask identities differ")
        if self.observation.selected_label not in context.choice_labels:
            raise ValueError("selected label is not a context choice")
        if self.observation.correct != (
            self.observation.selected_label == context.gold_label
        ):
            raise ValueError("stored correctness differs from gold label")
        return EvaluationRow(
            evaluation_id=physical_mask.evaluation_id,
            context_id=context.context_id,
            mask_sha256=physical_mask.mask_sha256,
            packed_mask=physical_mask.packed_mask,
            mask_shape=physical_mask.shape,
            fine_kept_tokens=physical_mask.fine_kept_tokens,
            fine_dense_tokens=physical_mask.fine_dense_tokens,
            coarse_tokens=physical_mask.coarse_tokens,
            total_tokens=physical_mask.fine_kept_tokens + physical_mask.coarse_tokens,
            reference_log_probability=physical_mask.reference_log_probability,
            option_labels=context.choice_labels,
            option_token_ids=self.observation.option_token_ids,
            option_logits=self.observation.option_logits,
            selected_label=self.observation.selected_label,
            correct=self.observation.correct,
            gold_full_vocab_probability=self.observation.gold_full_vocab_probability,
            output_token_id=self.observation.output_token_id,
            output_token_text=self.observation.output_token_text,
            answer_position=self.observation.answer_position,
            qwen_hidden_key=self.qwen_hidden_key,
            attempt_id=self.attempt.attempt_id,
            qwen_forward_seconds=self.observation.qwen_forward_seconds,
            gold_restricted_log_probability=self.observation.gold_restricted_log_probability,
        )


@dataclass(frozen=True)
class AttemptLedgerSnapshot:
    """Validated point-in-time attempt ledger.

    Attributes:
        max_attempts (int): Frozen ceiling.
        attempts (tuple[AttemptRow, ...]): Ordered charged attempts.
    """

    max_attempts: int
    attempts: tuple[AttemptRow, ...]

    @property
    def reserved_count(self) -> int:
        """Return the number of charged reservations.

        Returns:
            int: Charged attempt count.
        """
        return len(self.attempts)

    @property
    def succeeded_count(self) -> int:
        """Return successful attempts.

        Returns:
            int: Successful count.
        """
        return sum(row.status == "succeeded" for row in self.attempts)

    @property
    def failed_count(self) -> int:
        """Return explicit failures.

        Returns:
            int: Failed count.
        """
        return sum(row.status == "failed" for row in self.attempts)

    @property
    def interrupted_count(self) -> int:
        """Return reservations without outcomes.

        Returns:
            int: Interrupted count.
        """
        return sum(row.status == "reserved" for row in self.attempts)


class AttemptLedger:
    """Lock-protected reserve-before-forward JSONL ledger.

    Attributes:
        path (Path): Durable ledger path.
        lock_path (Path): Stable advisory lock path.
        contract (ArtifactContract): Exact shard binding.
        max_attempts (int): Frozen ceiling.
    """

    def __init__(
        self, path: Path, *, contract: ArtifactContract, max_attempts: int
    ) -> None:
        """Bind one ledger without mutating it.

        Args:
            path (Path): Durable ``attempts.jsonl`` path.
            contract (ArtifactContract): Exact shard binding.
            max_attempts (int): Positive frozen ceiling.

        Returns:
            None.

        Raises:
            ValueError: If path or ceiling is invalid.
        """
        if path.name != ATTEMPTS_FILENAME or max_attempts <= 0:
            raise ValueError("attempt ledger filename or ceiling is invalid")
        self.path: Path = path
        self.lock_path: Path = path.with_name(f".{path.name}.lock")
        self.contract: ArtifactContract = contract
        self.max_attempts: int = max_attempts

    def _read(self) -> AttemptLedgerSnapshot:
        """Read and validate the ledger while its lock is held.

        Returns:
            AttemptLedgerSnapshot: Current state.

        Raises:
            ValueError: If canonical bytes, ordering, or binding differs.
        """
        if not self.path.exists():
            return AttemptLedgerSnapshot(self.max_attempts, ())
        if self.path.is_symlink() or not self.path.is_file():
            raise ValueError("attempt ledger is not a regular file")
        attempts: list[AttemptRow] = []
        for number, line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines(), 1
        ):
            row: AttemptRow = AttemptRow.from_dict(json.loads(line))
            if line != canonical_json(row.to_dict()):
                raise ValueError(f"attempt line {number} is noncanonical")
            attempts.append(row)
        rows: tuple[AttemptRow, ...] = tuple(attempts)
        if len(rows) > self.max_attempts or tuple(row.ordinal for row in rows) != tuple(
            range(len(rows))
        ):
            raise ValueError("attempt count or ordinals differ from ceiling")
        if len({row.attempt_id for row in rows}) != len(rows):
            raise ValueError("attempt IDs are not unique")
        if any(
            row.shard_id != self.contract.shard_id
            or row.evaluation_contract_sha256
            != self.contract.evaluation_contract_sha256
            or row.max_attempts != self.max_attempts
            for row in rows
        ):
            raise ValueError("attempt binding differs")
        return AttemptLedgerSnapshot(self.max_attempts, rows)

    def _write(self, snapshot: AttemptLedgerSnapshot) -> None:
        """Atomically replace the ledger while its lock is held.

        Args:
            snapshot (AttemptLedgerSnapshot): Complete new state.

        Returns:
            None.
        """
        temporary: Path = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        payload: bytes = "".join(
            canonical_json(row.to_dict()) + "\n" for row in snapshot.attempts
        ).encode("utf-8")
        try:
            with temporary.open("wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            _fsync_directory(self.path.parent)
        finally:
            temporary.unlink(missing_ok=True)

    def snapshot(self) -> AttemptLedgerSnapshot:
        """Return one locked validated snapshot.

        Returns:
            AttemptLedgerSnapshot: Current state.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                return self._read()
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def reserve(self, context_id: str, evaluation_id: str) -> AttemptRow:
        """Durably charge one attempt before Qwen work.

        Args:
            context_id (str): Owning context.
            evaluation_id (str): Requested physical evaluation.

        Returns:
            AttemptRow: Durable reservation.

        Raises:
            AttemptBudgetExhausted: If the frozen ceiling is exhausted.
        """
        if not context_id or not evaluation_id:
            raise ValueError("attempt identities must be nonempty")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                snapshot: AttemptLedgerSnapshot = self._read()
                ordinal: int = len(snapshot.attempts)
                if ordinal >= self.max_attempts:
                    raise AttemptBudgetExhausted(
                        f"Qwen attempt cap {self.max_attempts} is exhausted"
                    )
                identity: JsonObject = {
                    "schema_version": ATTEMPT_LEDGER_SCHEMA_VERSION,
                    "shard_id": self.contract.shard_id,
                    "evaluation_contract_sha256": self.contract.evaluation_contract_sha256,
                    "ordinal": ordinal,
                    "context_id": context_id,
                    "evaluation_id": evaluation_id,
                }
                reservation: AttemptRow = AttemptRow(
                    attempt_id=sha256_bytes(canonical_json(identity).encode("utf-8")),
                    ordinal=ordinal,
                    shard_id=self.contract.shard_id,
                    evaluation_contract_sha256=self.contract.evaluation_contract_sha256,
                    max_attempts=self.max_attempts,
                    context_id=context_id,
                    evaluation_id=evaluation_id,
                    status="reserved",
                    reserved_at_unix=time.time(),
                    finished_at_unix=None,
                    error_type=None,
                )
                self._write(
                    AttemptLedgerSnapshot(
                        self.max_attempts, (*snapshot.attempts, reservation)
                    )
                )
                return reservation
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def finish(
        self, attempt_id: str, *, succeeded: bool, error_type: str | None = None
    ) -> AttemptRow:
        """Commit one attempt outcome idempotently.

        Args:
            attempt_id (str): Reservation identity.
            succeeded (bool): Whether Qwen returned and checkpointed.
            error_type (str | None): Required failure exception type.

        Returns:
            AttemptRow: Durable finished attempt.

        Raises:
            ValueError: If the reservation or outcome conflicts.
        """
        if succeeded == (error_type is not None):
            raise ValueError("attempt success and error_type disagree")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                snapshot: AttemptLedgerSnapshot = self._read()
                matches: list[int] = [
                    index
                    for index, row in enumerate(snapshot.attempts)
                    if row.attempt_id == attempt_id
                ]
                if len(matches) != 1:
                    raise ValueError("attempt_id does not identify one reservation")
                index: int = matches[0]
                prior: AttemptRow = snapshot.attempts[index]
                status: AttemptStatus = "succeeded" if succeeded else "failed"
                if prior.status != "reserved":
                    if prior.status == status and prior.error_type == error_type:
                        return prior
                    raise ValueError("attempt already has a conflicting outcome")
                finished: AttemptRow = replace(
                    prior,
                    status=status,
                    finished_at_unix=max(time.time(), prior.reserved_at_unix),
                    error_type=error_type,
                )
                rows: list[AttemptRow] = list(snapshot.attempts)
                rows[index] = finished
                self._write(AttemptLedgerSnapshot(self.max_attempts, tuple(rows)))
                return finished
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class ResumeStore:
    """Shard-scoped context, mask, video, and attempt state.

    Attributes:
        root (Path): External durable state root.
        contract (ArtifactContract): Exact plan/model identity.
        max_attempts (int): Frozen per-shard ceiling.
        staging_token (str): Job/restart-scoped writer token.
        ledger (AttemptLedger): Reserve-before-forward ledger.
    """

    def __init__(
        self,
        root: Path,
        *,
        contract: ArtifactContract,
        max_attempts: int,
        staging_token: str,
    ) -> None:
        """Bind one shard's resumable state.

        Args:
            root (Path): Durable state root.
            contract (ArtifactContract): Exact plan/model identity.
            max_attempts (int): Positive frozen ceiling.
            staging_token (str): Job/restart-scoped writer token.

        Returns:
            None.
        """
        if max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        _safe_token(staging_token, "staging_token")
        self.root: Path = root
        self.contract: ArtifactContract = contract
        self.max_attempts: int = max_attempts
        self.staging_token: str = staging_token
        self.ledger: AttemptLedger = AttemptLedger(
            root / ATTEMPTS_FILENAME, contract=contract, max_attempts=max_attempts
        )

    def context_plan_path(self, context_id: str) -> Path:
        """Return one content-derived context-plan path.

        Args:
            context_id (str): Context identity.

        Returns:
            Path: Safetensors checkpoint path.
        """
        key: str = _checkpoint_key(self.contract.plan_sha256, context_id)
        return self.root / "context_plans" / f"{key}.safetensors"

    def boundary_extension_path(self, context_id: str) -> Path:
        """Return the immutable post-label extension checkpoint path.

        Args:
            context_id (str): Owning context identity.

        Returns:
            Path: Separate final-plan checkpoint, preserving the pre-Qwen base.
        """
        return self.context_plan_path(context_id).with_suffix(".boundary.safetensors")

    def mask_result_path(self, context_id: str, evaluation_id: str) -> Path:
        """Return one content-derived mask-result path.

        Args:
            context_id (str): Context identity.
            evaluation_id (str): Physical evaluation identity.

        Returns:
            Path: Safetensors checkpoint path.
        """
        key: str = _checkpoint_key(
            self.contract.evaluation_contract_sha256, context_id, evaluation_id
        )
        return self.root / "mask_results" / f"{key}.safetensors"

    def media_frame_binding_path(self, media_id: str) -> Path:
        """Return one content-derived decoded-frame binding path.

        Args:
            media_id (str): Exact media-asset identity.

        Returns:
            Path: Compact JSON state path.
        """
        if not media_id:
            raise ValueError("media_id must be nonempty")
        key: str = _checkpoint_key(self.contract.plan_sha256, media_id)
        return self.root / "media_frame_bindings" / f"{key}.json"

    def bind_decoded_frames(
        self,
        media_id: str,
        frames_uint8: torch.Tensor,
        context_ids: Sequence[str],
    ) -> str:
        """Bind resumable context state to exact resized decoded-frame bytes.

        A new binding may be established only before any context plan for this
        exact media exists. This makes upgrading an unbound partial run fail
        closed instead of blessing newly decoded bytes after the fact.

        Args:
            media_id (str): Exact media-asset identity.
            frames_uint8 (torch.Tensor): Contiguous CPU ``(F,H,W,3)`` RGB bytes.
            context_ids (Sequence[str]): Planned contexts backed by this media.

        Returns:
            str: SHA-256 over dtype, shape, and contiguous frame bytes.

        Raises:
            ValueError: If frame or context structure is invalid.
            RuntimeError: If durable state is malformed, unbound legacy state
                exists, or a prior binding differs.
        """
        contexts: tuple[str, ...] = tuple(context_ids)
        if (
            not contexts
            or any(not context_id for context_id in contexts)
            or len(set(contexts)) != len(contexts)
        ):
            raise ValueError("media context IDs must be nonempty and unique")
        if (
            frames_uint8.device.type != "cpu"
            or frames_uint8.dtype != torch.uint8
            or frames_uint8.ndim != 4
            or frames_uint8.shape[-1] != 3
            or frames_uint8.numel() == 0
            or not frames_uint8.is_contiguous()
        ):
            raise ValueError(
                "decoded frames must be nonempty contiguous CPU uint8 RGB bytes"
            )
        digest: str = _tensor_sha256(frames_uint8)
        payload: JsonObject = {
            "schema_version": MEDIA_FRAME_BINDING_SCHEMA_VERSION,
            "contract": self.contract.to_dict(),
            "media_id": media_id,
            "context_ids": list(contexts),
            "frames_dtype": str(frames_uint8.dtype),
            "frames_shape": list(frames_uint8.shape),
            "frames_sha256": digest,
        }
        path: Path = self.media_frame_binding_path(media_id)
        if path.exists() or path.is_symlink():
            existing: JsonObject = _load_json(path)
            if existing != payload:
                raise RuntimeError(
                    "decoded media frames differ from the durable resume binding"
                )
            return digest

        legacy_contexts: list[str] = [
            context_id
            for context_id in contexts
            if (
                self.context_plan_path(context_id).exists()
                or self.context_plan_path(context_id).is_symlink()
            )
        ]
        if legacy_contexts:
            raise RuntimeError(
                "cannot establish a decoded-frame binding after resumable "
                f"context state exists: {legacy_contexts[0]}"
            )
        _atomic_json(path, payload, self.staging_token)
        if _load_json(path) != payload:
            raise RuntimeError("published decoded-frame binding differs")
        return digest

    def video_commit_path(self, video_index: int, video_id: str) -> Path:
        """Return one deterministic video-commit directory.

        Args:
            video_index (int): Zero-based plan position.
            video_id (str): Physical video identity.

        Returns:
            Path: Atomic commit directory.
        """
        if video_index < 0:
            raise ValueError("video_index must be nonnegative")
        suffix: str = _checkpoint_key(self.contract.plan_sha256, video_id)[:16]
        return self.root / "videos" / f"v{video_index:05d}-{suffix}"

    def publish_context_plan(self, plan: ContextPlan) -> ContextPlan:
        """Persist scores and exact masks before the first Qwen reservation.

        Args:
            plan (ContextPlan): Complete pre-Qwen plan.

        Returns:
            ContextPlan: Existing identical or new plan.

        Raises:
            RuntimeError: If an existing plan differs.
        """
        if plan.candidate_profile != self.contract.candidate_profile:
            raise RuntimeError("context-plan candidate profile differs from contract")
        if self.contract.candidate_profile == "boundary17" and (
            len(plan.candidates) != 9 or plan.boundary_sampling is not None
        ):
            raise RuntimeError(
                "boundary base publication requires nine unextended slots"
            )
        if (
            self.contract.candidate_phase == "primary"
            and self.contract.candidate_profile != "boundary17"
            and len(plan.candidates)
            != candidate_profile_count(self.contract.candidate_profile)
        ):
            raise RuntimeError(
                "primary context plans require the declared logical candidate count"
            )
        _validate_context_plan_logps(plan)
        existing: ContextPlan | None = self.load_context_plan(plan.context.context_id)
        if existing is not None:
            if existing.metadata_dict() != plan.metadata_dict() or not torch.equal(
                existing.reference_scores_fp32, plan.reference_scores_fp32
            ):
                raise RuntimeError("existing context plan differs")
            return existing
        metadata: JsonObject = {
            "schema_version": CONTEXT_PLAN_SCHEMA_VERSION,
            "contract": self.contract.to_dict(),
            "plan": plan.metadata_dict(),
        }
        _atomic_safetensors(
            self.context_plan_path(plan.context.context_id),
            {REFERENCE_SCORES_TENSOR_NAME: plan.reference_scores_fp32},
            metadata,
            self.staging_token,
        )
        loaded: ContextPlan | None = self.load_context_plan(plan.context.context_id)
        if loaded is None:
            raise RuntimeError("published context plan disappeared")
        return loaded

    def load_context_plan(self, context_id: str) -> ContextPlan | None:
        """Load and authenticate one persisted context plan.

        Args:
            context_id (str): Expected context identity.

        Returns:
            ContextPlan | None: Valid plan or ``None`` when absent.

        Raises:
            RuntimeError: If an existing checkpoint is invalid.
        """
        path: Path = self.context_plan_path(context_id)
        if not path.exists() and not path.is_symlink():
            return None
        try:
            metadata, scores = _load_checkpoint(path, REFERENCE_SCORES_TENSOR_NAME)
            if metadata.get("schema_version") != CONTEXT_PLAN_SCHEMA_VERSION:
                raise ValueError("context-plan schema differs")
            if ArtifactContract.from_dict(metadata["contract"]) != self.contract:
                raise ValueError("context-plan contract differs")
            plan: ContextPlan = ContextPlan.from_metadata(metadata["plan"], scores)
            if plan.context.context_id != context_id:
                raise ValueError("context-plan identity differs")
            if plan.candidate_profile != self.contract.candidate_profile:
                raise ValueError("context-plan candidate profile differs from contract")
            if (
                self.contract.candidate_phase == "primary"
                and self.contract.candidate_profile != "boundary17"
                and len(plan.candidates)
                != candidate_profile_count(self.contract.candidate_profile)
            ):
                raise ValueError("context-plan candidate count differs from profile")
            return self._load_boundary_extension(plan)
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError(f"invalid context plan {path}: {error}") from error

    def _base_evidence_sha256(self, base: ContextPlan) -> str:
        """Bind the finished deterministic observations used to select the anchor.

        Args:
            base (ContextPlan): Persisted nine-slot deterministic plan.

        Returns:
            str: Canonical digest of its successful evaluation rows.

        Raises:
            RuntimeError: A deterministic mask has no successful checkpoint.
        """
        evidence: list[JsonObject] = []
        for mask in base.physical_masks:
            result: MaskResult | None = self.load_mask_result(
                base.context.context_id, mask.evaluation_id
            )
            if result is None:
                raise RuntimeError("boundary extension requires completed base labels")
            encoded: JsonObject = result.to_evaluation_row(base.context, mask).to_dict()
            # Arrow stores mask bytes directly; canonical JSON binds their hex.
            encoded["packed_mask"] = mask.packed_mask.hex()
            evidence.append(encoded)
        return sha256_json(evidence)

    def _load_boundary_extension(self, base: ContextPlan) -> ContextPlan:
        """Authenticate a final plan while preserving the pre-Qwen checkpoint.

        Args:
            base (ContextPlan): Original pre-Qwen plan.

        Returns:
            ContextPlan: Base plan or validated terminal adaptive extension.

        Raises:
            ValueError: The extension changes the base or its label evidence.
        """
        path: Path = self.boundary_extension_path(base.context.context_id)
        if not path.exists() and not path.is_symlink():
            return base
        if (
            base.candidate_profile != "boundary17"
            or len(base.candidates) != 9
            or base.boundary_sampling is not None
        ):
            raise ValueError("only an unextended nine-slot base may have an extension")
        metadata, scores = _load_checkpoint(path, REFERENCE_SCORES_TENSOR_NAME)
        if (
            metadata.get("schema_version") != "m721-boundary-extension-state-v1"
            or ArtifactContract.from_dict(metadata["contract"]) != self.contract
            or metadata.get("base_plan_sha256") != sha256_json(base.metadata_dict())
            or metadata.get("base_evidence_sha256") != self._base_evidence_sha256(base)
        ):
            raise ValueError("boundary extension base/evidence binding differs")
        final: ContextPlan = ContextPlan.from_metadata(metadata["plan"], scores)
        if (
            final.candidate_profile != "boundary17"
            or final.boundary_sampling is None
            or final.context != base.context
            or final.candidates[:9] != base.candidates
            or not torch.equal(final.reference_scores_fp32, base.reference_scores_fp32)
        ):
            raise ValueError("boundary extension changed deterministic inputs")
        return final

    def publish_boundary_extension(self, final: ContextPlan) -> ContextPlan:
        """Atomically add one adaptive plan after deterministic labels finish.

        Args:
            final (ContextPlan): Terminal candidates and calibration metadata.

        Returns:
            ContextPlan: Newly published or identical existing extension.

        Raises:
            RuntimeError: The base is absent, labels are incomplete, or plans differ.
        """
        existing: ContextPlan | None = self.load_context_plan(final.context.context_id)
        if existing is None or final.boundary_sampling is None:
            raise RuntimeError(
                "boundary extension requires a base and terminal decisions"
            )
        if existing.boundary_sampling is not None:
            if existing.metadata_dict() != final.metadata_dict():
                raise RuntimeError("existing boundary extension differs")
            return existing
        if (
            existing.candidate_profile != "boundary17"
            or final.context != existing.context
            or final.candidates[:9] != existing.candidates
            or not torch.equal(
                final.reference_scores_fp32, existing.reference_scores_fp32
            )
        ):
            raise RuntimeError("boundary extension differs from its deterministic base")
        _validate_context_plan_logps(final)
        metadata: JsonObject = {
            "schema_version": "m721-boundary-extension-state-v1",
            "contract": self.contract.to_dict(),
            "base_plan_sha256": sha256_json(existing.metadata_dict()),
            "base_evidence_sha256": self._base_evidence_sha256(existing),
            "plan": final.metadata_dict(),
        }
        _atomic_safetensors(
            self.boundary_extension_path(final.context.context_id),
            {REFERENCE_SCORES_TENSOR_NAME: final.reference_scores_fp32},
            metadata,
            self.staging_token,
        )
        loaded: ContextPlan | None = self.load_context_plan(final.context.context_id)
        if loaded is None:
            raise RuntimeError("published boundary extension disappeared")
        return loaded

    def reserve_attempt(self, context_id: str, evaluation_id: str) -> AttemptRow:
        """Verify the persisted plan and reserve before a Qwen forward.

        Args:
            context_id (str): Owning context.
            evaluation_id (str): Planned physical evaluation.

        Returns:
            AttemptRow: Durable reservation.

        Raises:
            RuntimeError: If the plan is absent or the evaluation is unplanned.
        """
        plan: ContextPlan | None = self.load_context_plan(context_id)
        if plan is None or evaluation_id not in {
            mask.evaluation_id for mask in plan.physical_masks
        }:
            raise RuntimeError("Qwen reservation requires a persisted planned mask")
        result_path: Path = self.mask_result_path(context_id, evaluation_id)
        if result_path.exists() or result_path.is_symlink():
            raise RuntimeError("Qwen reservation requested for a completed mask")
        return self.ledger.reserve(context_id, evaluation_id)

    def fail_attempt(self, attempt: AttemptRow, error_type: str) -> AttemptRow:
        """Persist an explicit failed outcome.

        Args:
            attempt (AttemptRow): Prior reservation.
            error_type (str): Nonempty exception type.

        Returns:
            AttemptRow: Durable failed attempt.
        """
        return self.ledger.finish(
            attempt.attempt_id, succeeded=False, error_type=error_type
        )

    def reserve_auxiliary_attempt(
        self, context_id: str, evaluation_id: str
    ) -> AttemptRow:
        """Reserve a planned smoke/parity call without requiring a new mask result.

        Args:
            context_id (str): Owning persisted context.
            evaluation_id (str): Planned physical evaluation being checked.

        Returns:
            AttemptRow: Durable pre-forward reservation.

        Raises:
            RuntimeError: If the context plan or evaluation is absent.
        """
        plan: ContextPlan | None = self.load_context_plan(context_id)
        if plan is None or evaluation_id not in {
            mask.evaluation_id for mask in plan.physical_masks
        }:
            raise RuntimeError("auxiliary attempt requires a persisted planned mask")
        return self.ledger.reserve(context_id, evaluation_id)

    def finish_auxiliary_attempt(
        self,
        attempt: AttemptRow,
        *,
        succeeded: bool,
        error_type: str | None = None,
    ) -> AttemptRow:
        """Finish a smoke/parity call that produces no normalized evaluation.

        Args:
            attempt (AttemptRow): Prior auxiliary reservation.
            succeeded (bool): Whether the auxiliary call completed normally.
            error_type (str | None): Required failure exception type.

        Returns:
            AttemptRow: Durable outcome.
        """
        return self.ledger.finish(
            attempt.attempt_id, succeeded=succeeded, error_type=error_type
        )

    def import_mask_result(
        self,
        context: ContextRow,
        physical_mask: PhysicalMaskPlan,
        observation: QwenObservation,
        source_evidence: ImportedEvaluationRecord,
    ) -> MaskResult:
        """Checkpoint authenticated old Qwen evidence without charging a forward.

        Args:
            context (ContextRow): Exact destination input identity.
            physical_mask (PhysicalMaskPlan): Exact planned physical mask.
            observation (QwenObservation): Original answer and hidden vector.
            source_evidence (ImportedEvaluationRecord): Successful source proof.

        Returns:
            MaskResult: Durable imported result retaining its original attempt.

        Raises:
            RuntimeError: The source differs from the destination planned endpoint.
        """
        from m721.inference.source import (
            freeze_imported_source,
            validate_imported_source,
        )

        if self.contract.candidate_profile != "boundary17":
            raise RuntimeError("only boundary repairs may import Qwen evidence")
        plan: ContextPlan | None = self.load_context_plan(context.context_id)
        if (
            plan is None
            or plan.context != context
            or physical_mask not in plan.physical_masks
        ):
            raise RuntimeError(
                "imported Qwen evidence requires its exact persisted plan"
            )
        proof: ImportedEvaluationRecord = freeze_imported_source(
            source_evidence,
            proof_root=self.root / "source_proofs",
            staging_token=self.staging_token,
        )
        _, _, _, proven_observation = validate_imported_source(proof)
        if (
            proven_observation.metadata_dict() != observation.metadata_dict()
            or not torch.equal(proven_observation.hidden_bf16, observation.hidden_bf16)
        ):
            raise RuntimeError("imported observation differs from proven source output")
        result: MaskResult = MaskResult(
            context.context_id, proof.original_attempt, observation, proof
        )
        if (
            proof.source_context != context
            or proof.raw_logits_sha256
            != reference_logits_sha256(plan.reference_scores_fp32)
            or result.to_evaluation_row(context, physical_mask)
            != proof.original_evaluation
        ):
            raise RuntimeError(
                "imported evaluation differs from saved logits or planned mask"
            )
        observation = observation.as_gold_only(
            context.choice_labels, context.gold_label
        )
        projected_evaluation: EvaluationRow = proof.original_evaluation.as_gold_only(
            context.gold_label
        )
        existing: MaskResult | None = self.load_mask_result(
            context.context_id, physical_mask.evaluation_id
        )
        if existing is not None:
            if (
                existing.to_evaluation_row(context, physical_mask)
                != projected_evaluation
            ):
                raise RuntimeError(
                    "existing mask result differs from imported evidence"
                )
            return existing
        metadata: JsonObject = {
            "schema_version": MASK_RESULT_SCHEMA_VERSION,
            "contract": self.contract.to_dict(),
            "context_id": context.context_id,
            "attempt": proof.original_attempt.to_dict(),
            "observation": observation.metadata_dict(),
            "imported_evaluation": proof.to_dict(),
        }
        _atomic_safetensors(
            self.mask_result_path(context.context_id, physical_mask.evaluation_id),
            {QWEN_HIDDEN_TENSOR_NAME: observation.hidden_bf16},
            metadata,
            self.staging_token,
        )
        loaded: MaskResult | None = self.load_mask_result(
            context.context_id, physical_mask.evaluation_id
        )
        if loaded is None:
            raise RuntimeError("published imported mask disappeared")
        return loaded

    def publish_mask_result(
        self,
        context: ContextRow,
        physical_mask: PhysicalMaskPlan,
        attempt: AttemptRow,
        observation: QwenObservation,
    ) -> MaskResult:
        """Atomically checkpoint a successful mask, then finish its ledger row.

        Args:
            context (ContextRow): Owning context.
            physical_mask (PhysicalMaskPlan): Exact evaluated mask.
            attempt (AttemptRow): Pre-forward reservation.
            observation (QwenObservation): Successful Qwen output.

        Returns:
            MaskResult: Durable successful result.

        Raises:
            RuntimeError: If persisted plan or existing result differs.
        """
        plan: ContextPlan | None = self.load_context_plan(context.context_id)
        planned: PhysicalMaskPlan | None = (
            next(
                (
                    item
                    for item in plan.physical_masks
                    if item.evaluation_id == physical_mask.evaluation_id
                ),
                None,
            )
            if plan is not None
            else None
        )
        if plan is None or plan.context != context or planned != physical_mask:
            raise RuntimeError("mask result differs from persisted context plan")
        if self.contract.candidate_profile == "boundary17":
            observation = observation.as_gold_only(
                context.choice_labels, context.gold_label
            )
        if (
            attempt.status != "reserved"
            or attempt.context_id != context.context_id
            or attempt.evaluation_id != physical_mask.evaluation_id
            or observation.evaluation_id != physical_mask.evaluation_id
        ):
            raise RuntimeError("mask result identity differs from reservation")
        path: Path = self.mask_result_path(
            context.context_id, physical_mask.evaluation_id
        )
        existing: MaskResult | None = self.load_mask_result(
            context.context_id, physical_mask.evaluation_id
        )
        if existing is not None:
            same_observation: (
                bool
            ) = existing.observation.metadata_dict() == observation.metadata_dict() and torch.equal(
                existing.observation.hidden_bf16, observation.hidden_bf16
            )
            if (
                existing.attempt.attempt_id != attempt.attempt_id
                or not same_observation
            ):
                raise RuntimeError("existing mask result differs")
            return existing
        ledger_attempt: AttemptRow | None = next(
            (
                row
                for row in self.ledger.snapshot().attempts
                if row.attempt_id == attempt.attempt_id
            ),
            None,
        )
        if ledger_attempt != attempt:
            raise RuntimeError("mask result requires the exact durable reservation")
        metadata: JsonObject = {
            "schema_version": MASK_RESULT_SCHEMA_VERSION,
            "contract": self.contract.to_dict(),
            "context_id": context.context_id,
            "attempt": attempt.to_dict(),
            "observation": observation.metadata_dict(),
        }
        _atomic_safetensors(
            path,
            {QWEN_HIDDEN_TENSOR_NAME: observation.hidden_bf16},
            metadata,
            self.staging_token,
        )
        self.ledger.finish(attempt.attempt_id, succeeded=True)
        result: MaskResult | None = self.load_mask_result(
            context.context_id, physical_mask.evaluation_id
        )
        if result is None:
            raise RuntimeError("published mask result disappeared")
        return result

    def load_mask_result(
        self, context_id: str, evaluation_id: str
    ) -> MaskResult | None:
        """Load a mask checkpoint and reconcile a crash-gap reservation.

        Args:
            context_id (str): Expected context identity.
            evaluation_id (str): Expected evaluation identity.

        Returns:
            MaskResult | None: Successful result or ``None`` when absent.

        Raises:
            RuntimeError: If checkpoint or ledger evidence conflicts.
        """
        path: Path = self.mask_result_path(context_id, evaluation_id)
        if not path.exists() and not path.is_symlink():
            return None
        try:
            metadata, hidden = _load_checkpoint(path, QWEN_HIDDEN_TENSOR_NAME)
            if metadata.get("schema_version") != MASK_RESULT_SCHEMA_VERSION:
                raise ValueError("mask-result schema differs")
            if ArtifactContract.from_dict(metadata["contract"]) != self.contract:
                raise ValueError("mask-result contract differs")
            if metadata.get("context_id") != context_id:
                raise ValueError("mask-result context differs")
            reservation: AttemptRow = AttemptRow.from_dict(metadata["attempt"])
            observation: QwenObservation = QwenObservation.from_metadata(
                metadata["observation"], hidden
            )
            if (
                observation.gold_restricted_log_probability is not None
                and self.contract.candidate_profile != "boundary17"
            ):
                raise ValueError("gold-only observation requires boundary17")
            if (
                reservation.context_id != context_id
                or reservation.evaluation_id != evaluation_id
            ):
                raise ValueError("mask-result reservation differs")
            if "imported_evaluation" in metadata:
                if self.contract.candidate_profile != "boundary17":
                    raise ValueError(
                        "unexpected imported evidence in historical profile"
                    )
                proof: ImportedEvaluationRecord = ImportedEvaluationRecord.from_dict(
                    metadata["imported_evaluation"]
                )
                if (
                    proof.original_attempt != reservation
                    or proof.source_context.context_id != context_id
                    or proof.original_evaluation.evaluation_id != evaluation_id
                ):
                    raise ValueError("imported result differs from original identity")
                return MaskResult(context_id, reservation, observation, proof)
            ledger_rows: dict[str, AttemptRow] = {
                row.attempt_id: row for row in self.ledger.snapshot().attempts
            }
            actual: AttemptRow | None = ledger_rows.get(reservation.attempt_id)
            if actual is None:
                raise ValueError("mask-result attempt is absent from ledger")
            comparable: tuple[object, ...] = (
                actual.ordinal,
                actual.shard_id,
                actual.evaluation_contract_sha256,
                actual.max_attempts,
                actual.context_id,
                actual.evaluation_id,
                actual.reserved_at_unix,
            )
            expected: tuple[object, ...] = (
                reservation.ordinal,
                reservation.shard_id,
                reservation.evaluation_contract_sha256,
                reservation.max_attempts,
                reservation.context_id,
                reservation.evaluation_id,
                reservation.reserved_at_unix,
            )
            if comparable != expected or actual.status == "failed":
                raise ValueError("mask-result attempt conflicts with ledger")
            if actual.status == "reserved":
                actual = self.ledger.finish(actual.attempt_id, succeeded=True)
            return MaskResult(context_id, actual, observation)
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError(f"invalid mask result {path}: {error}") from error

    def completed_evaluation_ids(self, plan: ContextPlan) -> frozenset[str]:
        """Return successfully checkpointed physical evaluations.

        Args:
            plan (ContextPlan): Persisted context plan.

        Returns:
            frozenset[str]: Completed evaluation IDs.
        """
        return frozenset(
            mask.evaluation_id
            for mask in plan.physical_masks
            if self.load_mask_result(plan.context.context_id, mask.evaluation_id)
            is not None
        )

    def commit_video(
        self,
        *,
        video_index: int,
        video_id: str,
        data: NormalizedData,
        elapsed_seconds: float,
    ) -> ValidatedVideoCommit:
        """Verify transient evidence and atomically commit one video.

        Args:
            video_index (int): Zero-based plan position.
            video_id (str): Physical video identity.
            data (NormalizedData): Complete normalized payload.
            elapsed_seconds (float): Post-load processing time.

        Returns:
            ValidatedVideoCommit: Existing identical or new commit.

        Raises:
            RuntimeError: If transient evidence differs or is incomplete.
        """
        destination: Path = self.video_commit_path(video_index, video_id)
        if not destination.exists() and not destination.is_symlink():
            evaluations: dict[str, EvaluationRow] = {
                row.evaluation_id: row for row in data.evaluations
            }
            for context in data.contexts:
                plan: ContextPlan | None = self.load_context_plan(context.context_id)
                candidates: tuple[CandidateRow, ...] = tuple(
                    row
                    for row in data.candidates
                    if row.context_id == context.context_id
                )
                if (
                    plan is None
                    or plan.context != context
                    or plan.candidates != candidates
                ):
                    raise RuntimeError("video rows differ from persisted context plan")
                for mask in plan.physical_masks:
                    result: MaskResult | None = self.load_mask_result(
                        context.context_id, mask.evaluation_id
                    )
                    if result is None or evaluations.get(
                        mask.evaluation_id
                    ) != result.to_evaluation_row(context, mask):
                        raise RuntimeError(
                            "video evaluation differs from mask checkpoint"
                        )
                    hidden: torch.Tensor = data.qwen_hidden[
                        result.qwen_hidden_key
                    ]  # (hidden_size,)
                    if not torch.equal(hidden, result.observation.hidden_bf16):
                        raise RuntimeError("video hidden differs from mask checkpoint")
                scores: torch.Tensor = data.reference_scores[
                    context.reference_scores_key
                ]  # (L, gh, gw)
                if not torch.equal(scores, plan.reference_scores_fp32):
                    raise RuntimeError("video scores differ from context plan")
        committed: ValidatedVideoCommit = publish_video_commit(
            destination,
            contract=self.contract,
            video_index=video_index,
            video_id=video_id,
            data=data,
            elapsed_seconds=elapsed_seconds,
            staging_token=self.staging_token,
        )
        self._cleanup_video_transients(committed.data)
        return committed

    def _cleanup_video_transients(self, data: NormalizedData) -> None:
        """Remove checkpoints superseded by a validated video commit.

        Args:
            data (NormalizedData): Committed video data.

        Returns:
            None.

        Raises:
            RuntimeError: If a cleanup target is a symlink or non-file.
        """
        paths: tuple[Path, ...] = (
            *(
                self.mask_result_path(row.context_id, row.evaluation_id)
                for row in data.evaluations
            ),
            *(self.context_plan_path(row.context_id) for row in data.contexts),
            *(self.boundary_extension_path(row.context_id) for row in data.contexts),
        )
        for path in paths:
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise RuntimeError("transient cleanup target is not a regular file")
            path.unlink(missing_ok=True)

    def completed_video_prefix(
        self, planned_video_ids: Sequence[str]
    ) -> tuple[ValidatedVideoCommit, ...]:
        """Discover the longest validated plan-ordered video prefix.

        Hidden ``.incomplete`` staging directories never advance progress. A
        later commit after a gap is rejected instead of silently skipped.

        Args:
            planned_video_ids (Sequence[str]): Exact shard video order.

        Returns:
            tuple[ValidatedVideoCommit, ...]: Contiguous completed prefix.

        Raises:
            ValueError: If the plan is empty or duplicated.
            RuntimeError: If commits contain a gap or unexpected directory.
        """
        videos: tuple[str, ...] = tuple(planned_video_ids)
        return self.completed_video_prefix_indexed(tuple(enumerate(videos)))

    def completed_video_prefix_indexed(
        self, planned_videos: Sequence[tuple[int, str]]
    ) -> tuple[ValidatedVideoCommit, ...]:
        """Discover a prefix while preserving original base-plan indices.

        This variant is used by exclusion-overlay repairs.  A removed video
        leaves a deliberate index gap; retaining the surviving videos' original
        indices allows commits produced before the exclusion to remain valid.

        Args:
            planned_videos (Sequence[tuple[int, str]]): Included original
                ``(video_index, video_id)`` pairs in base-plan order.

        Returns:
            tuple[ValidatedVideoCommit, ...]: Contiguous included-video prefix.

        Raises:
            ValueError: If indices or identities are empty, duplicated, or
                non-increasing.
            RuntimeError: If commits contain a gap or unexpected directory.
        """
        videos: tuple[tuple[int, str], ...] = tuple(planned_videos)
        indices: tuple[int, ...] = tuple(index for index, _video_id in videos)
        video_ids: tuple[str, ...] = tuple(video_id for _index, video_id in videos)
        if (
            not videos
            or any(type(index) is not int or index < 0 for index in indices)
            or any(not video_id for video_id in video_ids)
            or len(set(indices)) != len(indices)
            or len(set(video_ids)) != len(video_ids)
            or any(left >= right for left, right in zip(indices, indices[1:]))
        ):
            raise ValueError(
                "planned indexed videos must be nonempty, unique, and increasing"
            )
        paths: tuple[Path, ...] = tuple(
            self.video_commit_path(index, video_id) for index, video_id in videos
        )
        prefix: list[ValidatedVideoCommit] = []
        gap: bool = False
        for (index, video_id), path in zip(videos, paths, strict=True):
            if not path.exists() and not path.is_symlink():
                gap = True
            elif gap:
                raise RuntimeError("video commits contain a gap in plan order")
            else:
                prefix.append(
                    validate_video_commit(
                        path,
                        expected_contract=self.contract,
                        expected_video_index=index,
                        expected_video_id=video_id,
                    )
                )
        videos_root: Path = self.root / "videos"
        if videos_root.exists():
            if videos_root.is_symlink() or not videos_root.is_dir():
                raise RuntimeError("video commit root is not a real directory")
            expected_names: set[str] = {path.name for path in paths}
            unexpected: list[str] = [
                path.name
                for path in videos_root.iterdir()
                if not path.name.startswith(".") and path.name not in expected_names
            ]
            if unexpected:
                raise RuntimeError(f"unexpected video commits: {sorted(unexpected)}")
        return tuple(prefix)

    def attempts(self) -> tuple[AttemptRow, ...]:
        """Return complete current attempt evidence.

        Returns:
            tuple[AttemptRow, ...]: Ordered durable attempts.
        """
        return self.ledger.snapshot().attempts


__all__: list[str] = [
    "AttemptBudgetExhausted",
    "AttemptLedger",
    "AttemptLedgerSnapshot",
    "ContextPlan",
    "MaskResult",
    "PhysicalMaskPlan",
    "QwenObservation",
    "ResumeStore",
]
