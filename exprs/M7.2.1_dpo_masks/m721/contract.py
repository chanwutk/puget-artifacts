# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Frozen identities and policies for the replacement M7.2.1 pipeline."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Literal, NamedTuple

CONTRACT_SCHEMA_VERSION: Final[str] = "m721-static-contract-v4"
PLAN_SCHEMA_VERSION: Final[str] = "m721-run-plan-v2"
SHARD_INPUT_SCHEMA_VERSION: Final[str] = "m721-shard-input-v2"
TIMING_RATE_SCHEMA_VERSION: Final[str] = "m721-timing-rate-v1"

TierName = Literal[
    "train_s", "train_m", "train_l", "validation_core", "validation_extended"
]
RunKind = Literal["smoke", "scout", "production"]
PhaseName = Literal["primary", "supplemental"]
# Runtime candidate selection leaves the frozen scorer/cache contract unchanged.
CandidateProfile = Literal["legacy16", "topk_dense9", "boundary17"]
CANDIDATE_PROFILES: Final[tuple[CandidateProfile, ...]] = (
    "legacy16",
    "topk_dense9",
    "boundary17",
)
TIER_NAMES: Final[tuple[TierName, ...]] = (
    "train_s",
    "train_m",
    "train_l",
    "validation_core",
    "validation_extended",
)
RUN_KINDS: Final[tuple[RunKind, ...]] = ("smoke", "scout", "production")
SMOKE_SAMPLE_IDS: Final[tuple[str, str]] = (
    "0_30_s_academic_v0_1-0001-4333253921-02736-00",
    "0_30_s_academic_v0_1-0001-4333253921-02737-00",
)
SHARD_ARTIFACT_FILENAMES: Final[tuple[str, ...]] = (
    "contexts.parquet",
    "candidates.parquet",
    "evaluations.parquet",
    "reference_scores.safetensors",
    "qwen_hidden.safetensors",
    "attempts.jsonl",
    "manifest.json",
)


def canonical_json(value: object) -> str:
    """Serialize a JSON-compatible value deterministically.

    Args:
        value (object): JSON-compatible value.

    Returns:
        str: Compact, key-sorted JSON.
    """
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def sha256_json(value: object) -> str:
    """Hash a canonical JSON value.

    Args:
        value (object): JSON-compatible value.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def sha256_file(path: Path) -> str:
    """Hash a regular non-symlink file.

    Args:
        path (Path): File to authenticate.

    Returns:
        str: Lowercase SHA-256 digest.

    Raises:
        ValueError: If ``path`` is not a regular non-symlink file.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular non-symlink file: {path}")
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def ordered_strings_sha256(values: Sequence[str]) -> str:
    """Hash an ordered string sequence without delimiter ambiguity.

    Args:
        values (Sequence[str]): Ordered values.

    Returns:
        str: Canonical SHA-256 digest.
    """
    return sha256_json(list(values))


@dataclass(frozen=True)
class ProtocolContract:
    """Static protocol shared by planning and inference.

    Attributes:
        schema_version (str): Contract schema.
        qwen_model_id (str): Qwen repository.
        qwen_revision (str): Immutable Qwen revision.
        scorer_model_id (str): Selected reference-policy family.
        m49_checkpoint_relative_path (str): Checkpoint below ``STOVE_CHECKPOINTS``.
        m49_selection_sha256 (str): Finalized best-AP selection identity.
        m49_checkpoint_marker_sha256 (str): Exact checkpoint marker digest.
        m49_policy_sha256 (str): Selected head-weight digest.
        m49_training_plan_sha256 (str): Producing pretraining plan identity.
        m49_design (str): Mixed-tower architecture name.
        m49_stage (int): Selected pretraining stage.
        m49_epoch (int): Selected best-AP epoch.
        siglip2_model_id (str): Image encoder repository.
        siglip2_revision (str): Immutable encoder revision.
        text_model_id (str): Matched SO400M text/tokenizer repository.
        text_revision (str): Immutable text/tokenizer revision.
        pruner_attention_policy (str): Unpadded visual Flash SDPA execution policy.
        coarse_m (int): Always-kept coarse tier.
        frame_sampling_fps (float): Nominal sample rate.
        min_frames (int): Minimum even frame count.
        max_frames (int): Maximum even frame count.
        max_height (int): Maximum frame height.
        max_width (int): Maximum frame width.
        spatial_multiple (int): Merged-token pixel edge.
        max_visual_tokens (int): Dense fine-plus-coarse ceiling.
        rank_topk_keep_ratios (tuple[float, ...]): Top-k sweep ratios.
        bernoulli_count (int): Bernoulli candidate count.
        bernoulli_temperature (float): Sampling temperature.
        bernoulli_base_seed (int): Sampling seed namespace.
        execution_mode (str): Qwen execution mode.
        attention_implementation (str): Qwen attention backend.
        prefix_cache_enabled (bool): Whether prefix caching is enabled.
        m41_frame_batch_size (int): Pruner frame microbatch size.
        reference_logp_accumulator (str): Canonical offline sum policy.
        reference_logp_max_ulps (int): Accepted FP32 recomputation drift.
    """

    schema_version: str = CONTRACT_SCHEMA_VERSION
    qwen_model_id: str = "Qwen/Qwen3.5-9B"
    qwen_revision: str = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    scorer_model_id: str = "M4.9-text-so400m-stage1-best-ap"
    m49_checkpoint_relative_path: str = (
        "m49/pretraining/overnight_20261010T1145Z/text_so400m/stage1/epoch_013"
    )
    m49_selection_sha256: str = (
        "622d804d8eb941e4a303b0b43462263ac80ff07ec1009250fa42c767a5c8605b"
    )
    m49_checkpoint_marker_sha256: str = (
        "08c17f333abab50fb3511a448f55e981702b2c52fdbc94d26944eb9c0c6ba2dd"
    )
    m49_policy_sha256: str = (
        "e66a3edfecfeaa8a38b07245bbee9fea7faf5b0d318d92917140581744c32623"
    )
    m49_training_plan_sha256: str = (
        "3fed6dc451ec662c1d477b5ca003f4163358c7e403f10a308c26f80aa7c1d873"
    )
    m49_design: str = "text_so400m"
    m49_stage: int = 1
    m49_epoch: int = 13
    siglip2_model_id: str = "google/siglip2-base-patch16-naflex"
    siglip2_revision: str = "b53b807d3a2d5e2b3911292f2d69e5341cdc064c"
    text_model_id: str = "google/siglip2-so400m-patch16-naflex"
    text_revision: str = "cc24074f717b612951c2dead130904ab9b65a81e"
    pruner_attention_policy: str = "unmasked-vision-psa-flash-sdpa-v1"
    coarse_m: int = 2
    frame_sampling_fps: float = 1.0
    min_frames: int = 64
    max_frames: int = 512
    max_height: int = 1_440
    max_width: int = 2_560
    spatial_multiple: int = 32
    max_visual_tokens: int = 249_036
    rank_topk_keep_ratios: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
    bernoulli_count: int = 8
    bernoulli_temperature: float = 1.0
    bernoulli_base_seed: int = 7_202_101
    execution_mode: str = "eager"
    attention_implementation: str = "flash_attention_2"
    prefix_cache_enabled: bool = False
    m41_frame_batch_size: int = 8
    reference_logp_accumulator: str = "fp32_terms_fp64_sum_fp32_store"
    reference_logp_max_ulps: int = 1

    def __post_init__(self) -> None:
        """Reject internal contradictions in the frozen policy.

        Raises:
            ValueError: If a frozen identity or count is malformed.
        """
        digests: tuple[tuple[str, int], ...] = (
            (self.qwen_revision, 40),
            (self.siglip2_revision, 40),
            (self.text_revision, 40),
            (self.m49_selection_sha256, 64),
            (self.m49_checkpoint_marker_sha256, 64),
            (self.m49_policy_sha256, 64),
            (self.m49_training_plan_sha256, 64),
        )
        if any(
            len(value) != length
            or value.lower() != value
            or any(character not in "0123456789abcdef" for character in value)
            for value, length in digests
        ):
            raise ValueError(
                "model revisions and digests must be lowercase hexadecimal"
            )
        checkpoint: Path = Path(self.m49_checkpoint_relative_path)
        if checkpoint.is_absolute() or ".." in checkpoint.parts:
            raise ValueError(
                "reference checkpoint must be relative to STOVE_CHECKPOINTS"
            )
        if (
            self.m49_design != "text_so400m"
            or type(self.m49_stage) is not int
            or self.m49_stage != 1
            or type(self.m49_epoch) is not int
            or self.m49_epoch < 0
        ):
            raise ValueError("M7.2 requires the M4.9 Text Stage-1 AP selection")
        if self.pruner_attention_policy != "unmasked-vision-psa-flash-sdpa-v1":
            raise ValueError("M7.2 requires unpadded visual Flash SDPA")
        if self.logical_candidates_per_context != 16 or self.coarse_m != 2:
            raise ValueError("M7.2.1 requires 16 candidates and coarse_m=2")
        if (
            self.min_frames <= 0
            or self.max_frames < self.min_frames
            or self.min_frames % 2
            or self.max_frames % 2
        ):
            raise ValueError("frame bounds must be positive, ordered, and even")
        if (
            not math.isfinite(self.bernoulli_temperature)
            or self.bernoulli_temperature <= 0
        ):
            raise ValueError("Bernoulli temperature must be finite and positive")
        if (
            self.reference_logp_accumulator != "fp32_terms_fp64_sum_fp32_store"
            or self.reference_logp_max_ulps != 1
        ):
            raise ValueError("reference log-probability policy differs")

    @property
    def logical_candidates_per_context(self) -> int:
        """Return the dense, top-k, and Bernoulli slot count.

        Returns:
            int: Exactly sixteen logical candidates.
        """
        return 1 + len(self.rank_topk_keep_ratios) + self.bernoulli_count

    def to_dict(self) -> dict[str, object]:
        """Return the complete JSON-compatible contract.

        Returns:
            dict[str, object]: Contract fields plus output filenames.
        """
        payload: dict[str, object] = asdict(self)
        payload["shard_artifact_filenames"] = list(SHARD_ARTIFACT_FILENAMES)
        return payload

    def sha256(self) -> str:
        """Hash the complete static contract.

        Returns:
            str: Canonical digest.
        """
        return sha256_json(self.to_dict())

    def candidate_attempt_ceiling(self, context_count: int) -> int:
        """Return the primary Qwen-attempt ceiling.

        Args:
            context_count (int): Positive context count.

        Returns:
            int: Sixteen attempts per context.
        """
        if type(context_count) is not int or context_count <= 0:
            raise ValueError("context_count must be a positive integer")
        return context_count * self.logical_candidates_per_context


CONTRACT: Final[ProtocolContract] = ProtocolContract()


class CandidateProfileSpec(NamedTuple):
    """Generator choices for a runtime profile outside the static contract.

    Attributes:
        rank_topk_keep_ratios (tuple[float, ...]): Ordered global top-k ratios.
        bernoulli_count (int): Number of seeded Bernoulli candidates.
    """

    rank_topk_keep_ratios: tuple[float, ...]
    bernoulli_count: int


def candidate_profile_spec(profile: CandidateProfile) -> CandidateProfileSpec:
    """Return candidate generators without changing the reference identity.

    Args:
        profile (CandidateProfile): Explicit runtime candidate profile.

    Returns:
        CandidateProfileSpec: Top-k ratios and Bernoulli count after dense.

    Raises:
        ValueError: If the profile is unknown.
    """
    if profile == "legacy16":
        return CandidateProfileSpec(
            CONTRACT.rank_topk_keep_ratios, CONTRACT.bernoulli_count
        )
    if profile == "topk_dense9":
        return CandidateProfileSpec(CONTRACT.rank_topk_keep_ratios + (0.8,), 0)
    if profile == "boundary17":
        return CandidateProfileSpec(CONTRACT.rank_topk_keep_ratios + (0.8,), 8)
    raise ValueError(f"unknown candidate profile: {profile}")


def candidate_profile_count(profile: CandidateProfile) -> int:
    """Return the logical candidate count for a runtime profile.

    Args:
        profile (CandidateProfile): Explicit runtime candidate profile.

    Returns:
        int: Dense plus top-k and Bernoulli slot count.

    Raises:
        ValueError: If the profile is unknown.
    """
    spec: CandidateProfileSpec = candidate_profile_spec(profile)
    return 1 + len(spec.rank_topk_keep_ratios) + spec.bernoulli_count


def candidate_profile_slot_names(profile: CandidateProfile) -> tuple[str, ...]:
    """Return the exact ordered logical slot labels for a runtime profile.

    Args:
        profile (CandidateProfile): Explicit runtime candidate profile.

    Returns:
        tuple[str, ...]: Dense, ordered top-k, then optional Bernoulli labels.

    Raises:
        ValueError: If the profile is unknown.
    """
    spec: CandidateProfileSpec = candidate_profile_spec(profile)
    bernoulli_names: tuple[str, ...] = (
        tuple(f"bernoulli_low_{index:02d}" for index in range(6))
        + tuple(f"bernoulli_high_{index:02d}" for index in range(2))
        if profile == "boundary17"
        else tuple(f"bernoulli_{index:02d}" for index in range(spec.bernoulli_count))
    )
    return (
        ("dense",)
        + tuple(
            f"topk_{int(100 * ratio):02d}pct" for ratio in spec.rank_topk_keep_ratios
        )
        + bernoulli_names
    )


def candidate_profile_attempt_ceiling(
    profile: CandidateProfile, context_count: int, base_max_attempts: int
) -> int:
    """Add explicit profile slots without spending the base retry reserve.

    The immutable base plan budgets sixteen masks per context. The boundary
    profile budgets seventeen even when some contexts skip stochastic groups.
    Its profile is authenticated separately from the unchanged scorer contract.

    Args:
        profile (CandidateProfile): Declared runtime candidate policy.
        context_count (int): Positive full base-shard context count.
        base_max_attempts (int): Immutable base candidate/parity/retry ceiling.

    Returns:
        int: Base ceiling plus any extra candidate slots.

    Raises:
        ValueError: If counts are invalid or the base ceiling is too small.
    """
    if (
        type(context_count) is not int
        or context_count <= 0
        or type(base_max_attempts) is not int
        or base_max_attempts < CONTRACT.candidate_attempt_ceiling(context_count)
    ):
        raise ValueError("profile budget requires the complete positive base ceiling")
    extra: int = max(
        0, candidate_profile_count(profile) - CONTRACT.logical_candidates_per_context
    )
    return base_max_attempts + extra * context_count


__all__: list[str] = [
    "CANDIDATE_PROFILES",
    "CandidateProfile",
    "CandidateProfileSpec",
    "CONTRACT",
    "CONTRACT_SCHEMA_VERSION",
    "PLAN_SCHEMA_VERSION",
    "PhaseName",
    "ProtocolContract",
    "RUN_KINDS",
    "RunKind",
    "SHARD_ARTIFACT_FILENAMES",
    "SHARD_INPUT_SCHEMA_VERSION",
    "SMOKE_SAMPLE_IDS",
    "TIER_NAMES",
    "TIMING_RATE_SCHEMA_VERSION",
    "TierName",
    "canonical_json",
    "candidate_profile_count",
    "candidate_profile_attempt_ceiling",
    "candidate_profile_slot_names",
    "candidate_profile_spec",
    "ordered_strings_sha256",
    "sha256_file",
    "sha256_json",
]
