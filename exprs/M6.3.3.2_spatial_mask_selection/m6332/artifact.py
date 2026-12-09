# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticated sweep plans, atomic sample resume, and thin completion indexes."""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np
import torch
from m632.artifact import load_roster
from m6331.artifact import (
    _json_file,
    _require_sha256,
    _write_json,
    canonical_json,
    file_sha256,
    JsonValue,
    load_completion,
    PlanRow,
    SpatialCompletion,
    SpatialScoreRecord,
    tensor_sha256,
)
from m721.contract import CONTRACT
from m721.inference.state import QwenObservation
from m722.source import _OptionScore, _restricted_scores
from stove.topk import budget_from_ratio, stable_frame_global_topk
from stove.video_utils.frame_indices import DecodedFrameIndexVideo

from .selection import KEEP_FRACTIONS, SweepResult

# Wire versions freeze the global budget, restricted-choice test, and mask codec.
PLAN_SCHEMA: str = "m6332-selection-plan-v1"
RESULT_SCHEMA: str = "m6332-selection-result-v1"
COMPLETION_SCHEMA: str = "m6332-selection-completion-v1"
# Additive evidence: historical correctness-only masks remain readable.
ANSWER_EVIDENCE_SCHEMA: str = "m6332-qwen-answer-evidence-v1"
# Freeze the reused verifier independently of the spatial-teacher checkpoint.
QWEN_PROTOCOL: dict[str, JsonValue] = {
    "model_id": CONTRACT.qwen_model_id,
    "revision": CONTRACT.qwen_revision,
    "execution_mode": CONTRACT.execution_mode,
    "attention_implementation": CONTRACT.attention_implementation,
    "dtype": "bfloat16",
    "eval_mode": True,
    "use_cache": False,
    "coarse_m": CONTRACT.coarse_m,
    "coarse_always_kept": True,
    "max_visual_tokens": CONTRACT.max_visual_tokens,
    "max_frames": CONTRACT.max_frames,
    "temporal_mask_applied": False,
    "correctness": "restricted_choice_argmax",
}


@dataclass(frozen=True)
class SelectionPlan:
    """Immutable Qwen work plan bound to cached half-resolution teacher scores.

    Attributes:
        root (Path): Published selection artifact directory.
        manifest_sha256 (str): Exact plan file digest.
        scores (SpatialCompletion): Source scores, with both view metadata.
        rows (tuple[PlanRow, ...]): Selected half-view rows, reassigned to workers.
        worker_count (int): Fixed array width, including empty workers.
        roster_rows (dict[str, dict[str, object]]): Selected questions and answers.
        score_metadata (dict[str, dict[str, object]]): Source tensor identities.
    """

    root: Path
    manifest_sha256: str
    scores: SpatialCompletion
    rows: tuple[PlanRow, ...]
    worker_count: int
    roster_rows: dict[str, dict[str, object]]
    score_metadata: dict[str, dict[str, object]]

    def worker_rows(self, part_id: int) -> tuple[PlanRow, ...]:
        """Return one worker's rows grouped by archive and physical video.

        Args:
            part_id (int): Zero-based array worker index.

        Returns:
            tuple[PlanRow, ...]: Assigned rows; empty assignments are valid.
        """
        return tuple(row for row in self.rows if row.part_id == part_id)


@dataclass(frozen=True)
class SelectionCompletion:
    """Authenticated completed sample inventory for the label compiler.

    Attributes:
        path (Path): Completion file.
        file_sha256 (str): Exact completion-file digest.
        completion_sha256 (str): Semantic completion digest.
        plan (SelectionPlan): Bound plan and source geometry metadata.
        results (dict[str, dict[str, object]]): Success and failure rows by context.
    """

    path: Path
    file_sha256: str
    completion_sha256: str
    plan: SelectionPlan
    results: dict[str, dict[str, object]]


def _digest(value: dict[str, JsonValue]) -> str:
    """Hash canonical metadata.

    Args:
        value (dict[str, JsonValue]): JSON mapping.

    Returns:
        str: Canonical SHA-256.
    """
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _assign(rows: tuple[PlanRow, ...], workers: int) -> tuple[PlanRow, ...]:
    """Balance archive-local chunks of whole videos and penalize archive fanout.

    Args:
        rows (tuple[PlanRow, ...]): Half-resolution source rows.
        workers (int): Fixed positive worker count.

    Returns:
        tuple[PlanRow, ...]: Reassigned rows in worker/video order.
    """
    groups: dict[str, dict[str, list[PlanRow]]] = {}
    for row in rows:
        groups.setdefault(row.source_group, {}).setdefault(row.media_sha256, []).append(
            row
        )
    chunk_size: int = max(1, (len(rows) + workers - 1) // workers)
    chunks: list[tuple[str, list[PlanRow]]] = []
    for archive, videos in sorted(groups.items()):
        members: list[PlanRow] = []
        for _video, questions in sorted(videos.items()):
            if members and len(members) + len(questions) > chunk_size:
                chunks.append((archive, members))
                members = []
            members.extend(questions)
        if members:
            chunks.append((archive, members))
    ordered: list[tuple[int, str, int, list[PlanRow]]] = sorted(
        (
            (
                sum((r.cube_count * r.grid_height * r.grid_width) ** 2 for r in rs),
                archive,
                index,
                rs,
            )
            for index, (archive, rs) in enumerate(chunks)
        ),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    loads: list[int] = [0] * workers
    archives: list[set[str]] = [set() for _worker in range(workers)]
    archive_penalty: int = max(
        1, sum(cost for cost, _archive, _index, _members in ordered) // workers
    )
    assigned: list[PlanRow] = []
    for cost, archive, _index, members in ordered:
        # Simplification: one average-worker-cost per archive; tune only if measured
        # Qwen imbalance dominates the avoided archive staging I/O.
        worker: int = min(
            range(workers),
            key=lambda item: (
                loads[item]
                + archive_penalty
                * (len(archives[item]) + (archive not in archives[item])),
                loads[item],
                item,
            ),
        )
        loads[worker] += cost
        archives[worker].add(archive)
        assigned.extend(replace(row, part_id=worker) for row in members)
    return tuple(
        sorted(
            assigned,
            key=lambda r: (r.part_id, r.source_group, r.media_sha256, r.context_id),
        )
    )


def publish_plan(
    root: Path,
    *,
    spatial_completion_path: Path,
    spatial_completion_file_sha256: str | None = None,
    spatial_completion_sha256: str | None = None,
    workers: int,
    source_snapshot_manifest_sha256: str,
    max_contexts: int | None = None,
    spatial_plan_manifest_sha256: str | None = None,
) -> SelectionPlan:
    """Publish an immutable sweep plan, or exactly reuse it on resume.

    Args:
        root (Path): New absolute artifact directory.
        spatial_completion_path (Path): Completed M6.3.3.1 cache.
        spatial_completion_file_sha256 (str | None): Exact source completion digest.
        spatial_completion_sha256 (str | None): Semantic source completion digest.
        workers (int): Fixed array width.
        source_snapshot_manifest_sha256 (str): Executed source snapshot digest.
        max_contexts (int | None): Optional deterministic smoke/pilot subset.
        spatial_plan_manifest_sha256 (str | None): Pin the producing score plan
            instead when queuing before completion; run after its finalizer.

    Returns:
        SelectionPlan: Authenticated plan.

    Raises:
        ValueError: Output path, worker count, or subset size is invalid.
        RuntimeError: Source authentication or existing plan differs.
    """
    if (
        not root.is_absolute()
        or workers < 1
        or (max_contexts is not None and max_contexts < 1)
    ):
        raise ValueError("selection needs an absolute root and positive workers/subset")
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise RuntimeError("selection root must be a real directory")
    if spatial_plan_manifest_sha256 is not None:
        if (
            spatial_completion_file_sha256 is not None
            or spatial_completion_sha256 is not None
        ):
            raise ValueError("pin either the score plan or its completion, not both")
        payload: dict[str, JsonValue] = _json_file(
            spatial_completion_path, label="spatial completion"
        )
        if payload.get("plan_manifest_sha256") != spatial_plan_manifest_sha256:
            raise RuntimeError("spatial completion belongs to a different score plan")
        spatial_completion_file_sha256 = file_sha256(spatial_completion_path)
        spatial_completion_sha256 = _require_sha256(
            payload.get("completion_sha256"), "spatial completion digest"
        )
    if spatial_completion_file_sha256 is None or spatial_completion_sha256 is None:
        raise ValueError("pin a score plan or both completion digests")
    scores: SpatialCompletion = load_completion(
        spatial_completion_path,
        spatial_completion_file_sha256,
        spatial_completion_sha256,
        validate_payloads=False,
    )
    candidates: tuple[PlanRow, ...] = tuple(
        sorted(
            (
                row
                for row in scores.plan.rows
                if row.spatial_view == "qwen_nearest32_half"
            ),
            key=lambda row: row.context_id,
        )
    )
    rows: tuple[PlanRow, ...] = _assign(candidates[:max_contexts], workers)
    manifest: dict[str, JsonValue] = {
        "schema_version": PLAN_SCHEMA,
        "source_snapshot_manifest_sha256": _require_sha256(
            source_snapshot_manifest_sha256, "source snapshot digest"
        ),
        "spatial_completion": {
            "path": str(scores.path),
            "file_sha256": scores.file_sha256,
            "completion_sha256": scores.completion_sha256,
        },
        "worker_count": workers,
        "keep_fractions": list(KEEP_FRACTIONS),
        "correctness": "restricted_choice_argmax",
        "coarse_m": 2,
        "qwen": QWEN_PROTOCOL,
        "rows": [row.to_dict() for row in rows],
    }
    root.mkdir(parents=True, exist_ok=True)
    path: Path = root / "plan.json"
    if path.exists():
        if _json_file(path, label="selection plan") != manifest:
            raise RuntimeError("existing selection plan differs")
    else:
        # SIGKILL can leave atomic-write staging files; the committed JSON is authoritative.
        if any(
            member
            for member in root.iterdir()
            if not member.name.startswith(".plan.json.")
        ):
            raise RuntimeError("new selection root is not empty")
        _write_json(path, manifest)
    return load_plan(root)


def load_plan(root: Path) -> SelectionPlan:
    """Authenticate plan, source manifests, and selected roster rows.

    Args:
        root (Path): Published artifact directory.

    Returns:
        SelectionPlan: Bound metadata without reading score payloads.

    Raises:
        RuntimeError: Plan, source, row assignments, or roster differ.
    """
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError("selection root must be a real directory")
    manifest: dict[str, JsonValue] = _json_file(
        root / "plan.json", label="selection plan"
    )
    _require_sha256(
        manifest.get("source_snapshot_manifest_sha256"), "source snapshot digest"
    )
    if (
        manifest.get("schema_version") != PLAN_SCHEMA
        or manifest.get("keep_fractions") != list(KEEP_FRACTIONS)
        or manifest.get("correctness") != "restricted_choice_argmax"
        or manifest.get("coarse_m") != 2
        or manifest.get("qwen") != QWEN_PROTOCOL
    ):
        raise RuntimeError("selection plan contract differs")
    source: dict[str, JsonValue] = cast(
        dict[str, JsonValue], manifest["spatial_completion"]
    )
    scores: SpatialCompletion = load_completion(
        Path(cast(str, source["path"])),
        cast(str, source["file_sha256"]),
        cast(str, source["completion_sha256"]),
        validate_payloads=False,
    )
    rows: tuple[PlanRow, ...] = tuple(
        PlanRow.from_dict(cast(Mapping[str, object], row))
        for row in cast(list[JsonValue], manifest["rows"])
    )
    workers: int = cast(int, manifest["worker_count"])
    source_rows: dict[str, PlanRow] = {row.example_id: row for row in scores.plan.rows}
    if (
        not rows
        or type(workers) is not int
        or workers < 1
        or len({row.context_id for row in rows}) != len(rows)
    ):
        raise RuntimeError("selection plan coverage differs")
    for row in rows:
        original: PlanRow | None = source_rows.get(row.example_id)
        if (
            original is None
            or row.spatial_view != "qwen_nearest32_half"
            or not 0 <= row.part_id < workers
            or replace(row, part_id=original.part_id) != original
        ):
            raise RuntimeError("selection row differs from its cached score")
    binding: dict[str, JsonValue] = cast(
        dict[str, JsonValue],
        cast(dict[str, JsonValue], scores.plan.manifest["inputs"])["roster"],
    )
    _roster_manifest, table = load_roster(
        Path(cast(str, binding["path"])).parent,
        expected_manifest_sha256=cast(str, binding["manifest_sha256"]),
    )
    wanted: set[str] = {row.context_id for row in rows}
    roster: dict[str, dict[str, object]] = {
        value["context_id"]: value
        for value in table.to_pylist()
        if value["context_id"] in wanted
    }
    if set(roster) != wanted or any(
        roster[row.context_id]["question"] != row.question
        or roster[row.context_id]["media_sha256"] != row.media_sha256
        for row in rows
    ):
        raise RuntimeError("selection roster differs from cached questions/media")
    metadata: dict[str, dict[str, object]] = {
        cast(str, value["example_id"]): value
        for part in scores.parts
        for value in part.rows
    }
    return SelectionPlan(
        root.resolve(),
        file_sha256(root / "plan.json"),
        scores,
        rows,
        workers,
        roster,
        metadata,
    )


def decode_mask(record: Mapping[str, object]) -> torch.Tensor:
    """Decode a portable row-major mask packed with little-endian bits.

    Args:
        record (Mapping[str, object]): Successful sample record.

    Returns:
        torch.Tensor: Boolean CPU mask ``(L,gh,gw)``.

    Raises:
        RuntimeError: Codec, shape, or mask byte length is malformed.
    """
    shape: tuple[int, ...] = tuple(cast(list[int], record["mask_shape"]))
    if len(shape) != 3 or any(type(size) is not int or size < 1 for size in shape):
        raise RuntimeError("selection mask shape is malformed")
    encoded: bytes = base64.b64decode(
        cast(str, record["mask_bits_base64"]), validate=True
    )
    count: int = int(np.prod(shape))
    bits: np.ndarray = np.unpackbits(
        np.frombuffer(encoded, dtype=np.uint8), bitorder="little"
    )  # (8*N,)
    if len(encoded) != (count + 7) // 8 or bool(bits[count:].any()):
        raise RuntimeError("selection mask bits differ from shape")
    return torch.from_numpy(bits[:count].reshape(shape).astype(np.bool_))  # (L,gh,gw)


def load_result(
    plan: SelectionPlan, row: PlanRow, *, require_answer_evidence: bool = False
) -> dict[str, object] | None:
    """Read a completed sample and enforce the same plan/score/first-success contract.

    Args:
        plan (SelectionPlan): Current immutable plan.
        row (PlanRow): Assigned half-resolution row.
        require_answer_evidence (bool): Require statistics when resuming the
            current worker; historical label consumers leave this False.

    Returns:
        dict[str, object] | None: Authenticated result, or None before publication.

    Raises:
        RuntimeError: Saved input identity, attempts, or selected mask differs.
    """
    path: Path = plan.root / "samples" / f"{row.example_id}.json"
    if not path.exists():
        return None
    file_sha256(path)  # Reject indirect/nonregular sample artifacts on resume.
    value: dict[str, object] = cast(
        dict[str, object], _json_file(path, label="selection result")
    )
    _validate_result(plan, row, value)
    if (
        require_answer_evidence
        and value.get("answer_evidence_schema") != ANSWER_EVIDENCE_SCHEMA
    ):
        raise RuntimeError("saved selection lacks required Qwen answer evidence")
    return value


def _validate_result(
    plan: SelectionPlan, row: PlanRow, value: Mapping[str, object]
) -> None:
    """Check artifact identities and first-success semantics before publishing.

    Args:
        plan (SelectionPlan): Authenticated source plan.
        row (PlanRow): Bound example row.
        value (Mapping[str, object]): Candidate sample metadata.

    Returns:
        None.

    Raises:
        RuntimeError: Candidate identities, attempts, or mask differ.
    """
    expected: dict[str, object] = {
        "schema_version": RESULT_SCHEMA,
        "plan_manifest_sha256": plan.manifest_sha256,
        "example_id": row.example_id,
        "context_id": row.context_id,
        "geometry_sha256": row.geometry_sha256,
        "score_sha256": plan.score_metadata[row.example_id]["score_sha256"],
    }
    if any(value.get(key) != item for key, item in expected.items()):
        raise RuntimeError("saved selection input identity differs")
    _require_sha256(value.get("prompt_sha256"), "selection prompt digest")
    if (
        type(value.get("coarse_tokens")) is not int
        or cast(int, value["coarse_tokens"]) < 1
    ):
        raise RuntimeError("selection coarse token count is malformed")
    attempts: list[dict[str, object]] = cast(list[dict[str, object]], value["attempts"])
    total: int = row.cube_count * row.grid_height * row.grid_width
    gold: str = cast(str, plan.roster_rows[row.context_id]["gold_label"])
    labels: tuple[str, ...] = tuple(
        cast(Sequence[str], plan.roster_rows[row.context_id]["choice_labels"])
    )
    evidence_schema: object = value.get("answer_evidence_schema")
    if evidence_schema is not None and evidence_schema != ANSWER_EVIDENCE_SCHEMA:
        raise RuntimeError("saved selection answer evidence schema differs")
    if not attempts or len(attempts) > len(KEEP_FRACTIONS):
        raise RuntimeError("saved selection attempt count differs")
    for index, attempt in enumerate(attempts):
        if (
            type(attempt.get("correct")) is not bool
            or attempt.get("answer")
            not in cast(list[str], plan.roster_rows[row.context_id]["choice_labels"])
            or attempt.get("keep_fraction") != KEEP_FRACTIONS[index]
            or attempt.get("fine_kept_tokens")
            != budget_from_ratio(total, KEEP_FRACTIONS[index])
            or attempt.get("correct") != (attempt.get("answer") == gold)
            or (index + 1 < len(attempts) and attempt["correct"])
        ):
            raise RuntimeError("saved selection violates ascending first-success sweep")
        if evidence_schema is not None:
            _validate_answer_evidence(
                attempt,
                labels,
                gold,
                row.context_id,
                total,
                cast(int, value["coarse_tokens"]),
            )
    success: bool = bool(attempts[-1]["correct"])
    if value.get("outcome") != ("success" if success else "no_success"):
        raise RuntimeError("saved selection outcome differs")
    if success:
        mask: torch.Tensor = decode_mask(value)  # (L,gh,gw)
        if (
            tuple(mask.shape) != (row.cube_count, row.grid_height, row.grid_width)
            or int(mask.sum()) != attempts[-1]["fine_kept_tokens"]
            or value.get("selected_fraction") != attempts[-1]["keep_fraction"]
            or value.get("mask_sha256") != tensor_sha256(mask)
        ):
            raise RuntimeError("saved selection mask differs")
    elif (
        len(attempts) != len(KEEP_FRACTIONS)
        or value.get("selected_fraction") is not None
        or value.get("mask_bits_base64") is not None
        or value.get("mask_sha256") is not None
    ):
        raise RuntimeError("no-success result must exhaust every budget without a mask")


def _validate_answer_evidence(
    attempt: Mapping[str, object],
    labels: tuple[str, ...],
    gold: str,
    context_id: str,
    fine_total: int,
    coarse_tokens: int,
) -> None:
    """Authenticate additive answer statistics at the artifact/resume boundary.

    Args:
        attempt (Mapping[str, object]): Serialized attempt including evidence.
        labels (tuple[str, ...]): Roster's ordered choices.
        gold (str): Roster's gold label.
        context_id (str): Owning question identity.
        fine_total (int): Available fine cells.
        coarse_tokens (int): Always-kept coarse count.

    Returns:
        None.

    Raises:
        RuntimeError: Choice statistics or token accounting differs.
    """
    scores: tuple[_OptionScore, ...] = _restricted_scores(
        labels, cast(Sequence[float], attempt["option_logits"])
    )
    gold_index: int = labels.index(gold)
    token_ids: Sequence[int] = cast(Sequence[int], attempt["option_token_ids"])
    expected: dict[str, object] = {
        "context_id": context_id,
        "option_labels": list(labels),
        "restricted_choice_probabilities": [score.probability for score in scores],
        "restricted_gold_probability": scores[gold_index].probability,
        "restricted_gold_log_probability": scores[gold_index].log_probability,
        "selected_label": attempt["answer"],
        "fine_dense_tokens": fine_total,
        "coarse_tokens": coarse_tokens,
        "total_tokens": cast(int, attempt["fine_kept_tokens"]) + coarse_tokens,
        "kl_dense_to_mask": None,
    }
    if (
        any(attempt.get(key) != item for key, item in expected.items())
        or len(token_ids) != len(labels)
        or attempt["selected_label"]
        != max(scores, key=lambda score: score.probability).label
        or attempt["unrestricted_correct"]
        != (attempt["output_token_id"] == token_ids[gold_index])
        or not 0.0 <= cast(float, attempt["gold_full_vocab_probability"]) <= 1.0
        or not math.isfinite(cast(float, attempt["qwen_forward_seconds"]))
        or cast(float, attempt["qwen_forward_seconds"]) < 0.0
        or type(attempt["answer_position"]) is not int
        or cast(int, attempt["answer_position"]) < 0
        or not isinstance(attempt["output_token_text"], str)
    ):
        raise RuntimeError("saved selection Qwen answer statistics differ")


def publish_result(
    plan: SelectionPlan,
    row: PlanRow,
    score_record: SpatialScoreRecord,
    result: SweepResult,
    coarse_tokens: int,
    prompt_sha256: str,
    *,
    observations: Sequence[QwenObservation] | None = None,
    decoder_clock: DecodedFrameIndexVideo | None = None,
) -> Path:
    """Atomically publish one sample after successful execution or complete exhaustion.

    Args:
        plan (SelectionPlan): Current immutable plan.
        row (PlanRow): Assigned half-view example.
        score_record (SpatialScoreRecord): Authenticated source logits.
        result (SweepResult): First-correct sweep result.
        coarse_tokens (int): Fully retained m=2 coarse token count.
        prompt_sha256 (str): Exact verification prompt digest.
        observations (Sequence[QwenObservation] | None): Existing Qwen outputs,
            one per attempted k; None retains historical correctness-only output.
        decoder_clock (DecodedFrameIndexVideo | None): Actual Qwen pixel decode
            clock; when supplied, record its decoder and installed library.

    Returns:
        Path: Published sample JSON.

    Raises:
        RuntimeError: Source score, mask ranking, or existing result differs.
    """
    if (
        score_record.example_id != row.example_id
        or score_record.score_sha256
        != plan.score_metadata[row.example_id]["score_sha256"]
    ):
        raise RuntimeError("selection source score differs")
    mask: torch.Tensor | None = result.mask  # (L,gh,gw) or None.
    if mask is not None:
        if not torch.equal(
            mask,
            stable_frame_global_topk(score_record.logits, result.selected_fraction),
        ):
            raise RuntimeError("selected mask differs from stable score ranking")
    bits: str | None = None
    if mask is not None:
        packed: np.ndarray = np.packbits(
            mask.cpu().numpy().reshape(-1), bitorder="little"
        )  # (ceil(L*gh*gw/8),)
        bits = base64.b64encode(packed.tobytes()).decode("ascii")
    value: dict[str, JsonValue] = {
        "schema_version": RESULT_SCHEMA,
        "plan_manifest_sha256": plan.manifest_sha256,
        "example_id": row.example_id,
        "context_id": row.context_id,
        "geometry_sha256": row.geometry_sha256,
        "score_sha256": score_record.score_sha256,
        "outcome": "success" if mask is not None else "no_success",
        "selected_fraction": result.selected_fraction,
        "mask_shape": [row.cube_count, row.grid_height, row.grid_width],
        "mask_bits_base64": bits,
        "mask_sha256": tensor_sha256(mask) if mask is not None else None,
        "attempts": [cast(JsonValue, asdict(attempt)) for attempt in result.attempts],
        "coarse_tokens": coarse_tokens,
        "prompt_sha256": prompt_sha256,
    }
    if decoder_clock is not None:
        # Score metadata identifies the scorer's decode, not this Qwen pass.
        package: str = (
            "decord" if decoder_clock.timestamps_seconds is not None else "av"
        )
        value["qwen_decode"] = {
            "decoder_identity": decoder_clock.decoder_identity,
            "library_identity": f"{package}-{importlib.metadata.version(package)}",
        }
    if observations is not None:
        labels: tuple[str, ...] = tuple(
            cast(Sequence[str], plan.roster_rows[row.context_id]["choice_labels"])
        )
        gold: str = cast(str, plan.roster_rows[row.context_id]["gold_label"])
        value["answer_evidence_schema"] = ANSWER_EVIDENCE_SCHEMA
        value["attempts"] = [
            {
                **asdict(attempt),
                **_answer_evidence(observation, labels, gold),
                "context_id": row.context_id,
                "fine_dense_tokens": row.cube_count * row.grid_height * row.grid_width,
                "coarse_tokens": coarse_tokens,
                "total_tokens": attempt.fine_kept_tokens + coarse_tokens,
                # No extra dense forward: M6.4 can compute this later from
                # an authenticated identical k=1.0 choice distribution.
                "kl_dense_to_mask": None,
            }
            for attempt, observation in zip(result.attempts, observations, strict=True)
        ]
    _validate_result(plan, row, value)
    path: Path = plan.root / "samples" / f"{row.example_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if load_result(plan, row) != value:
            raise RuntimeError("existing selection sample differs")
    else:
        _write_json(path, value)
    return path


def _answer_evidence(
    observation: QwenObservation, labels: tuple[str, ...], gold_label: str
) -> dict[str, JsonValue]:
    """Serialize existing first-answer evidence without hidden/logit arrays.

    Args:
        observation (QwenObservation): Output of the already executed Qwen pass.
        labels (tuple[str, ...]): Ordered restricted-choice labels.
        gold_label (str): Correct option label.

    Returns:
        dict[str, JsonValue]: M6.4-compatible answer statistics. Full-vocabulary
            gold probability is deliberately distinct from restricted gold.
    """
    scores: tuple[_OptionScore, ...] = _restricted_scores(
        labels, observation.option_logits
    )
    gold_index: int = labels.index(gold_label)
    return {
        "option_labels": list(labels),
        "option_token_ids": list(observation.option_token_ids),
        "option_logits": list(observation.option_logits),
        "restricted_choice_probabilities": [score.probability for score in scores],
        "restricted_gold_probability": scores[gold_index].probability,
        "restricted_gold_log_probability": scores[gold_index].log_probability,
        "selected_label": observation.selected_label,
        "correct": observation.correct,
        "gold_full_vocab_probability": observation.gold_full_vocab_probability,
        "output_token_id": observation.output_token_id,
        "output_token_text": observation.output_token_text,
        "unrestricted_correct": observation.output_token_id
        == observation.option_token_ids[gold_index],
        "answer_position": observation.answer_position,
        "qwen_forward_seconds": observation.qwen_forward_seconds,
    }


def finalize(plan: SelectionPlan) -> tuple[Path, str, str]:
    """Verify exact sample coverage and publish the thin completion index.

    Args:
        plan (SelectionPlan): Immutable completed plan.

    Returns:
        tuple[Path, str, str]: Completion path, exact and semantic digests.

    Raises:
        RuntimeError: A sample is missing, foreign, or invalid.
    """
    expected: set[str] = {f"{row.example_id}.json" for row in plan.rows}
    # Atomic staging names end in a random suffix, not .json; keep them harmless.
    if {path.name for path in (plan.root / "samples").glob("*.json")} != expected:
        raise RuntimeError("selection sample coverage differs")
    records: list[JsonValue] = []
    successes: list[str] = []
    for row in plan.rows:
        value: dict[str, object] | None = load_result(plan, row)
        if value is None:
            raise RuntimeError("selection sample is missing")
        records.append(
            {
                "context_id": row.context_id,
                "example_id": row.example_id,
                "file_sha256": file_sha256(
                    plan.root / "samples" / f"{row.example_id}.json"
                ),
            }
        )
        if value["outcome"] == "success":
            successes.append(row.context_id)
    core: dict[str, JsonValue] = {
        "schema_version": COMPLETION_SCHEMA,
        "plan_manifest_sha256": plan.manifest_sha256,
        "records": records,
        "success_context_ids": successes,
    }
    semantic: str = _digest(core)
    payload: dict[str, JsonValue] = {**core, "completion_sha256": semantic}
    path: Path = plan.root / "completion.json"
    if path.exists() and _json_file(path, label="selection completion") != payload:
        raise RuntimeError("existing selection completion differs")
    _write_json(path, payload)
    return path.resolve(), file_sha256(path), semantic


def load_selection(path: Path, expected_file_sha256: str) -> SelectionCompletion:
    """Authenticate a completed sweep for downstream label compilation.

    Args:
        path (Path): Completion JSON file.
        expected_file_sha256 (str): Externally trusted exact file digest.

    Returns:
        SelectionCompletion: Plan plus authenticated success/failure records.

    Raises:
        RuntimeError: Completion, plan, coverage, or sample identity differs.
    """
    if file_sha256(path) != _require_sha256(
        expected_file_sha256, "selection completion digest"
    ):
        raise RuntimeError("selection completion file digest differs")
    value: dict[str, JsonValue] = _json_file(path, label="selection completion")
    core: dict[str, JsonValue] = {
        key: item for key, item in value.items() if key != "completion_sha256"
    }
    if value.get("schema_version") != COMPLETION_SCHEMA or value.get(
        "completion_sha256"
    ) != _digest(core):
        raise RuntimeError("selection semantic completion differs")
    plan: SelectionPlan = load_plan(path.parent)
    if value.get("plan_manifest_sha256") != plan.manifest_sha256:
        raise RuntimeError("selection completion plan differs")
    raw: list[dict[str, JsonValue]] = cast(list[dict[str, JsonValue]], value["records"])
    if [(r["context_id"], r["example_id"]) for r in raw] != [
        (r.context_id, r.example_id) for r in plan.rows
    ]:
        raise RuntimeError("selection completion coverage differs")
    results: dict[str, dict[str, object]] = {}
    for row, record in zip(plan.rows, raw, strict=True):
        if (
            file_sha256(plan.root / "samples" / f"{row.example_id}.json")
            != record["file_sha256"]
        ):
            raise RuntimeError("selected sample file digest differs")
        result: dict[str, object] | None = load_result(plan, row)
        if result is None:
            raise RuntimeError("selected sample is missing")
        results[row.context_id] = result
    if value.get("success_context_ids") != [
        row.context_id
        for row in plan.rows
        if results[row.context_id]["outcome"] == "success"
    ]:
        raise RuntimeError("selection success inventory differs")
    return SelectionCompletion(
        path.resolve(),
        expected_file_sha256,
        cast(str, value["completion_sha256"]),
        plan,
        results,
    )
