# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Concrete authenticated M7.2.0 roster and M7.2.1 dense readers."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import cast, NamedTuple

import pyarrow as pa
import pyarrow.parquet as pq

from ..schema import ContextIdentity, M720Context, M721DenseEvaluation

REPO_ROOT: Path = Path(__file__).resolve().parents[4]
M721_ROOT: Path = REPO_ROOT / "exprs" / "M7.2.1_dpo_masks"
M242_ROOT: Path = REPO_ROOT / "exprs" / "M2.4_rl_budget_accuracy"
for import_root in (REPO_ROOT, M242_ROOT, M721_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m721.artifact.completion import (  # noqa: E402
    CompletionIndex,
    CompletionRecord,
    validate_completion,
)
from m721.artifact.rows import (  # noqa: E402
    CONTEXT_SCHEMA,
    ContextRow as ArtifactContextRow,
    EVALUATION_SCHEMA,
    EvaluationRow,
)
from m721.artifact.shard import (  # noqa: E402
    CONTEXTS_FILENAME,
    EVALUATIONS_FILENAME,
    inspect_shard_manifest,
    sha256_file,
    ShardInspection,
    ShardManifest,
)
from m721.contract import sha256_json, TierName  # noqa: E402
from m721.plan.roster import (  # noqa: E402
    load_roster_selection,
    ROSTER_BUNDLE_SCHEMA_VERSION,
    ROSTER_FILENAME,
    ROSTER_MANIFEST_FILENAME,
)
from m721.plan.types import ContextRow as PlannedContext  # noqa: E402
from m721.recovery import ExclusionOverlay, load_exclusion_overlay  # noqa: E402


class _MuseSourceIdentity(NamedTuple):
    """Route-source identity retained by M7.2.0 but omitted from its plan row."""

    source: str
    sample_id: str
    question_sha256: str


def _load_muse_source_identities(bundle: Path) -> dict[str, _MuseSourceIdentity]:
    """Read the authenticated roster's canonical-to-Muse identity mapping.

    ``load_roster_selection`` authenticates the same Parquet file immediately
    before this projection. Keeping this small mapping local avoids changing
    the published M7.2.1 plan schema.

    Args:
        bundle (Path): Authenticated M7.2.0 roster bundle.

    Returns:
        dict[str, _MuseSourceIdentity]: Mapping by canonical context ID.

    Raises:
        ValueError: Route identities are malformed or repeated.
    """
    table: pa.Table = pq.read_table(
        bundle / ROSTER_FILENAME,
        columns=[
            "sample_id",
            "muse_source",
            "muse_source_sample_id",
            "muse_question_sha256",
        ],
    )
    result: dict[str, _MuseSourceIdentity] = {}
    for payload in table.to_pylist():
        context_id: object = payload.get("sample_id")
        source: object = payload.get("muse_source")
        source_sample_id: object = payload.get("muse_source_sample_id")
        question_sha256: object = payload.get("muse_question_sha256")
        if (
            not isinstance(context_id, str)
            or source not in {"first_turn", "legacy"}
            or not isinstance(source_sample_id, str)
            or not source_sample_id
            or not isinstance(question_sha256, str)
            or len(question_sha256) != 64
            or context_id in result
        ):
            raise ValueError("M7.2.0 Muse source identity is malformed")
        result[context_id] = _MuseSourceIdentity(
            cast(str, source), source_sample_id, question_sha256
        )
    return result


def _identity(row: PlannedContext) -> ContextIdentity:
    """Project one planned context to the exact join identity.

    Args:
        row (PlannedContext): Authenticated planned context.

    Returns:
        ContextIdentity: Shared identity.

    """
    media_path: str = cast(
        str,
        row.media.file_path if row.media.kind == "file" else row.media.archive_path,
    )
    media_sha256: str = cast(
        str,
        row.media.file_sha256 if row.media.kind == "file" else row.media.member_sha256,
    )
    return ContextIdentity(
        context_id=row.sample_id,
        question=row.question,
        choice_labels=row.choice_labels,
        choice_texts=row.choice_texts,
        gold_label=row.gold,
        physical_video_namespace=row.physical_video_namespace,
        physical_video_key=row.physical_video_key,
        media_path=media_path,
        media_sha256=media_sha256,
        media_locator_json=json.dumps(
            asdict(row.media), sort_keys=True, separators=(",", ":")
        ),
    )


def _load_m720_contexts(
    bundle: Path,
    *,
    expected_manifest_sha256: str,
    tier: TierName = "train_l",
    sample_ids: tuple[str, ...] = (),
) -> tuple[M720Context, ...]:
    """Load one authenticated M7.2.0 tier or its exact projection.

    Args:
        bundle (Path): Published roster bundle.
        expected_manifest_sha256 (str): Exact manifest digest.
        tier (TierName): Public M7.2.0 roster tier.
        sample_ids (tuple[str, ...]): Optional exact source projection.

    Returns:
        tuple[M720Context, ...]: Typed training contexts.
    """
    selection = load_roster_selection(
        bundle,
        tier=tier,
        expected_manifest_sha256=expected_manifest_sha256,
        sample_ids=sample_ids,
    )
    muse_identities: dict[str, _MuseSourceIdentity] = _load_muse_source_identities(
        bundle
    )
    result: list[M720Context] = []
    for row in selection.contexts:
        muse: _MuseSourceIdentity | None = muse_identities.get(row.sample_id)
        if muse is None:
            raise ValueError(f"M7.2.0 lacks Muse identity for {row.sample_id}")
        result.append(
            M720Context(
                identity=_identity(row),
                membership_band=row.membership_band,
                source_dataset=row.source_subset,
                source_row_sha256=sha256_json(row.to_dict()),
                muse_source=muse.source,
                muse_source_sample_id=muse.sample_id,
                muse_question_sha256=muse.question_sha256,
                duration_seconds=row.duration_seconds,
                frame_width=row.native_width,
                frame_height=row.native_height,
            )
        )
    return tuple(result)


def load_m720_contexts(
    bundle: Path, *, expected_manifest_sha256: str
) -> tuple[M720Context, ...]:
    """Load the authenticated M7.2.0 training-L population.

    Args:
        bundle (Path): Published roster bundle.
        expected_manifest_sha256 (str): Exact manifest digest.

    Returns:
        tuple[M720Context, ...]: Typed training contexts.
    """
    return _load_m720_contexts(
        bundle,
        expected_manifest_sha256=expected_manifest_sha256,
    )


def load_m720_validation_contexts(
    bundle: Path,
    *,
    expected_manifest_sha256: str,
    extended: bool = False,
) -> tuple[M720Context, ...]:
    """Load validation-core or complete validation contexts.

    Args:
        bundle (Path): Published roster bundle.
        expected_manifest_sha256 (str): Exact manifest digest.
        extended (bool): Load ``val_s + val_rest`` instead of only ``val_s``.

    Returns:
        tuple[M720Context, ...]: Typed held-out contexts.
    """
    return _load_m720_contexts(
        bundle,
        expected_manifest_sha256=expected_manifest_sha256,
        tier="validation_extended" if extended else "validation_core",
    )


def load_m720_heldout_media_sha256(
    bundle: Path, *, expected_manifest_sha256: str
) -> frozenset[str]:
    """Return every validation media digest for heldout precedence.

    Args:
        bundle (Path): Published M7.2.0 roster bundle.
        expected_manifest_sha256 (str): Exact manifest digest.

    Returns:
        frozenset[str]: Media byte identities assigned to either validation band.
    """
    selection = load_roster_selection(
        bundle,
        tier="validation_extended",
        expected_manifest_sha256=expected_manifest_sha256,
    )
    return frozenset(_identity(row).media_sha256 for row in selection.contexts)


def load_m720_selected_contexts(
    bundle: Path,
    *,
    expected_manifest_sha256: str,
    sample_ids: tuple[str, ...],
) -> tuple[M720Context, ...]:
    """Load only exact M6.2 candidate IDs from the authenticated train view.

    Args:
        bundle (Path): Published roster bundle.
        expected_manifest_sha256 (str): Exact manifest digest.
        sample_ids (tuple[str, ...]): Unique train-L candidate IDs.

    Returns:
        tuple[M720Context, ...]: Typed projected training contexts.
    """
    return _load_m720_contexts(
        bundle,
        expected_manifest_sha256=expected_manifest_sha256,
        sample_ids=sample_ids,
    )


def load_m720_membership_bands(
    bundle: Path, *, expected_manifest_sha256: str
) -> dict[str, str]:
    """Authenticate and load only sample-to-band membership from M7.2.0.

    Avoiding geometry construction for 214k rows makes this the cheap first
    join used to project the later M7.2.0/M7.2.1 reads.

    Args:
        bundle (Path): Published roster bundle.
        expected_manifest_sha256 (str): Exact manifest digest.

    Returns:
        dict[str, str]: Every roster sample ID mapped to its membership band.

    Raises:
        RuntimeError: Manifest or roster bytes differ.
        ValueError: Schema, counts, identities, or bands are malformed.
    """
    root: Path = bundle.resolve(strict=True)
    manifest_path: Path = root / ROSTER_MANIFEST_FILENAME
    if sha256_file(manifest_path) != expected_manifest_sha256:
        raise RuntimeError("M7.2.0 roster manifest digest differs")
    try:
        value: object = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("M7.2.0 roster manifest is malformed") from error
    if not isinstance(value, dict):
        raise ValueError("M7.2.0 roster manifest must be an object")
    manifest: dict[str, object] = cast(dict[str, object], value)
    if manifest.get("schema_version") != ROSTER_BUNDLE_SCHEMA_VERSION:
        raise ValueError("M7.2.0 roster bundle schema differs")
    output_raw: object = manifest.get("output")
    if not isinstance(output_raw, dict):
        raise ValueError("M7.2.0 roster output binding is malformed")
    output: dict[str, object] = cast(dict[str, object], output_raw)
    roster_path: Path = root / ROSTER_FILENAME
    if (
        output.get("filename") != ROSTER_FILENAME
        or output.get("sha256") != sha256_file(roster_path)
        or type(output.get("row_count")) is not int
    ):
        raise RuntimeError("M7.2.0 roster bytes differ from their manifest")
    table: pa.Table = pq.read_table(
        roster_path, columns=["sample_id", "membership_band"]
    )
    expected_rows: int = cast(int, output["row_count"])
    if table.num_rows != expected_rows:
        raise ValueError("M7.2.0 membership row count differs")
    result: dict[str, str] = {}
    for payload in table.to_pylist():
        context_id: object = payload.get("sample_id")
        band: object = payload.get("membership_band")
        if (
            not isinstance(context_id, str)
            or not context_id
            or band
            not in {
                "train_s",
                "train_m_rest",
                "train_l_rest",
                "val_s",
                "val_rest",
            }
            or context_id in result
        ):
            raise ValueError("M7.2.0 membership rows are malformed")
        result[context_id] = cast(str, band)
    return result


def _validate_m721_context(
    context: ArtifactContextRow,
    expected: M720Context,
    *,
    expected_split: str = "train",
) -> None:
    """Require the M7.2.1 context to equal its M7.2.0 planned source row.

    The source-row digest is the strongest comparison: M7.2.1 computes it from
    the complete planned context, including the exact ``MediaLocator`` and
    physical-video fields. Explicit comparisons keep ordinary identity drift
    diagnosable instead of reducing every failure to a hash mismatch.

    Args:
        context (ArtifactContextRow): Authenticated M7.2.1 context row.
        expected (M720Context): Matching authenticated M7.2.0 context.
        expected_split (str): M7.2.1 split label, ``train`` or ``validation``.

    Returns:
        None.

    Raises:
        RuntimeError: Any available cross-artifact identity differs.
    """
    identity: ContextIdentity = expected.identity
    observed: tuple[object, ...] = (
        context.context_id,
        context.sample_id,
        context.split,
        context.source_dataset,
        context.prompt,
        context.choice_labels,
        context.choice_texts,
        context.gold_label,
        context.physical_video_id,
        context.source_row_sha256,
    )
    wanted: tuple[object, ...] = (
        identity.context_id,
        identity.context_id,
        expected_split,
        expected.source_dataset,
        identity.question,
        identity.choice_labels,
        identity.choice_texts,
        identity.gold_label,
        identity.physical_video_id,
        expected.source_row_sha256,
    )
    if observed != wanted:
        raise RuntimeError(
            f"M7.2.1 context identity differs from M7.2.0 for {identity.context_id}"
        )


def _validate_completion_context_inventory(
    inspections: Sequence[ShardInspection], expected: set[str]
) -> None:
    """Require the completion to cover exactly the M7.2.0 context inventory.

    Args:
        inspections (Sequence[ShardInspection]): Authenticated shard rosters.
        expected (set[str]): Exact M7.2.0 context IDs.

    Returns:
        None.

    Raises:
        RuntimeError: Contexts are repeated, missing, or foreign.
    """
    observed: set[str] = set()
    for inspection in inspections:
        shard_ids: set[str] = set(inspection.context_ids)
        repeated: set[str] = observed & shard_ids
        if repeated:
            raise RuntimeError(
                "M7.2.1 completion repeats contexts across shards: "
                f"{sorted(repeated)[:5]}"
            )
        observed.update(shard_ids)
    if observed != expected:
        missing: list[str] = sorted(expected - observed)
        foreign: list[str] = sorted(observed - expected)
        raise RuntimeError(
            "M7.2.1 completion context inventory differs from M7.2.0: "
            f"missing={missing[:5]} foreign={foreign[:5]}"
        )


def _project_shard_context_ids(
    inspection: ShardInspection, selected_context_ids: set[str]
) -> tuple[str, ...]:
    """Preserve shard order while selecting only M6.2 candidate contexts.

    Args:
        inspection (ShardInspection): Authenticated shard context inventory.
        selected_context_ids (set[str]): Active projected context IDs.

    Returns:
        tuple[str, ...]: Selected IDs in original shard order.
    """
    return tuple(
        context_id
        for context_id in inspection.context_ids
        if context_id in selected_context_ids
    )


def _validate_completion_record(
    completion: CompletionIndex,
    record: CompletionRecord,
    inspection: ShardInspection,
) -> None:
    """Bind a freshly inspected shard back to its completion record.

    ``validate_completion`` authenticates the initial manifest pass. The
    projected reader intentionally opens each shard again, so it must repeat
    this narrow binding before consuming payload bytes; otherwise a manifest
    replacement between the two reads would be accepted.

    Args:
        completion (CompletionIndex): Authenticated completion index.
        record (CompletionRecord): Completion-bound shard summary.
        inspection (ShardInspection): Freshly authenticated shard manifest.

    Returns:
        None.

    Raises:
        RuntimeError: The fresh shard identity differs from the completion.
    """
    manifest: ShardManifest = inspection.manifest
    if (
        inspection.manifest_sha256 != record.manifest_sha256
        or manifest.contract.shard_id != record.shard_id
        or manifest.contract.plan_sha256 != completion.plan_sha256
        or manifest.contract.candidate_phase != completion.candidate_phase
        or manifest.contract.primary_completion_sha256
        != completion.primary_completion_sha256
        or manifest.content_sha256 != record.content_sha256
        or manifest.max_attempts != record.max_attempts
        or dict(manifest.counts) != dict(record.counts)
    ):
        raise RuntimeError("M7.2.1 shard differs from its completion record")


def _excluded_context_ids(
    completion_path: Path,
    completion: CompletionIndex,
    *,
    expected_context_ids: set[str],
) -> frozenset[str]:
    """Load the completion-bound recovery overlay as exact context IDs.

    Args:
        completion_path (Path): Authenticated completion index path.
        completion (CompletionIndex): Parsed completion identity.
        expected_context_ids (set[str]): Full M7.2.0 training inventory.

    Returns:
        frozenset[str]: Authenticated contexts intentionally absent from shards.

    Raises:
        RuntimeError: Overlay paths, digests, plans, or context IDs differ.
    """
    relative: str | None = completion.exclusion_overlay_relative_path
    if relative is None:
        return frozenset()
    overlay_path: Path = (completion_path.parent / relative).resolve()
    if not overlay_path.is_relative_to(completion_path.parent.resolve()):
        raise RuntimeError("M7.2.1 exclusion overlay escapes the completion root")
    try:
        overlay: ExclusionOverlay = load_exclusion_overlay(
            overlay_path,
            expected_overlay_sha256=completion.exclusion_overlay_sha256,
            expected_file_sha256=completion.exclusion_overlay_file_sha256,
        )
    except (OSError, ValueError) as error:
        raise RuntimeError("M7.2.1 exclusion overlay is not authentic") from error
    if overlay.base_plan_sha256 != completion.plan_sha256:
        raise RuntimeError("M7.2.1 exclusion overlay belongs to another plan")
    excluded: frozenset[str] = frozenset(
        sample_id for video in overlay.exclusions for sample_id in video.sample_ids
    )
    if not excluded <= expected_context_ids:
        raise RuntimeError("M7.2.1 exclusion overlay contains foreign contexts")
    return excluded


def validate_evaluation_mask_count(row: EvaluationRow) -> None:
    """Cross-check packed-mask bits against the declared fine-token count.

    Args:
        row (EvaluationRow): Authenticated evaluation row.

    Returns:
        None.

    Raises:
        RuntimeError: Padding bits are set or the popcount differs.
    """
    padding: int = len(row.packed_mask) * 8 - row.fine_dense_tokens
    if padding and row.packed_mask[-1] & ((1 << padding) - 1):
        raise RuntimeError(
            f"M7.2.1 packed mask has nonzero padding: {row.evaluation_id}"
        )
    kept: int = sum(byte.bit_count() for byte in row.packed_mask)
    if kept != row.fine_kept_tokens:
        raise RuntimeError(f"M7.2.1 mask kept-token count differs: {row.evaluation_id}")


def load_m721_dense_evaluations(
    completion_path: Path,
    *,
    expected_file_sha256: str,
    expected_completion_sha256: str,
    contexts: tuple[M720Context, ...],
    full_context_ids: frozenset[str],
    expected_split: str = "train",
) -> tuple[M721DenseEvaluation, ...]:
    """Load unique dense evaluations without loading score/hidden tensors.

    Args:
        completion_path (Path): Published completion index.
        expected_file_sha256 (str): Exact file digest.
        expected_completion_sha256 (str): Semantic completion digest.
        contexts (tuple[M720Context, ...]): Selected roster population.
        full_context_ids (frozenset[str]): Complete M7.2.0 train-L inventory,
            used to authenticate completion coverage without materializing all
            planned geometries or evaluation masks.
        expected_split (str): M7.2.1 context split label.

    Returns:
        tuple[M721DenseEvaluation, ...]: One dense row per context.

    Raises:
        RuntimeError: Authentication, schema, or coverage differs.
    """
    if sha256_file(completion_path) != expected_file_sha256:
        raise RuntimeError("M7.2.1 completion file digest differs")
    if expected_split not in {"train", "validation"}:
        raise ValueError("M7.2.1 expected split is unsupported")
    completion: CompletionIndex = validate_completion(
        completion_path, _manifest_only=True
    )
    if completion.completion_sha256 != expected_completion_sha256:
        raise RuntimeError("M7.2.1 semantic completion digest differs")
    identities: dict[str, ContextIdentity] = {
        row.identity.context_id: row.identity for row in contexts
    }
    context_sources: dict[str, M720Context] = {
        row.identity.context_id: row for row in contexts
    }
    excluded_context_ids: frozenset[str] = _excluded_context_ids(
        completion_path,
        completion,
        expected_context_ids=set(full_context_ids),
    )
    full_active_context_ids: set[str] = set(full_context_ids) - excluded_context_ids
    if not set(identities) <= set(full_context_ids):
        raise RuntimeError("selected M7.2.0 contexts are outside train-L")
    active_context_ids: set[str] = set(identities) - excluded_context_ids
    result: dict[str, M721DenseEvaluation] = {}
    root: Path = completion_path.parent.resolve()
    inspected: list[tuple[Path, ShardInspection]] = []
    for record in completion.records:
        shard: Path = (root / record.relative_path).resolve()
        inspection: ShardInspection = inspect_shard_manifest(shard)
        _validate_completion_record(completion, record, inspection)
        inspected.append((shard, inspection))
    _validate_completion_context_inventory(
        tuple(inspection for _shard, inspection in inspected), full_active_context_ids
    )
    for shard, inspection in inspected:
        selected: tuple[str, ...] = _project_shard_context_ids(
            inspection, active_context_ids
        )
        if not selected:
            continue
        evaluations_path: Path = shard / EVALUATIONS_FILENAME
        if (
            sha256_file(evaluations_path)
            != inspection.manifest.files[EVALUATIONS_FILENAME]
        ):
            raise RuntimeError("M7.2.1 evaluations differ from their manifest")
        context_table: pa.Table = pq.read_table(
            shard / CONTEXTS_FILENAME, filters=[("context_id", "in", selected)]
        )
        if not context_table.schema.equals(CONTEXT_SCHEMA):
            raise RuntimeError("M7.2.1 context schema differs")
        context_rows: dict[str, ArtifactContextRow] = {}
        for payload in context_table.to_pylist():
            context: ArtifactContextRow = ArtifactContextRow.from_dict(payload)
            if context.context_id in context_rows:
                raise RuntimeError("M7.2.1 repeats a selected context row")
            expected: M720Context | None = context_sources.get(context.context_id)
            if expected is None:
                raise RuntimeError("M7.2.1 contains a foreign selected context")
            _validate_m721_context(
                context,
                expected,
                expected_split=expected_split,
            )
            context_rows[context.context_id] = context
        if set(context_rows) != set(selected):
            raise RuntimeError("M7.2.1 selected context-row coverage differs")
        evaluation_columns: tuple[str, ...] = (
            "schema_version",
            "evaluation_id",
            "context_id",
            "mask_sha256",
            "fine_kept_tokens",
            "fine_dense_tokens",
            "option_labels",
            "option_logits",
        )
        table: pa.Table = pq.read_table(
            evaluations_path,
            columns=list(evaluation_columns),
            filters=[("context_id", "in", selected)],
        )
        expected_schema: pa.Schema = pa.schema(
            [EVALUATION_SCHEMA.field(name) for name in evaluation_columns]
        )
        if not table.schema.equals(expected_schema):
            raise RuntimeError("M7.2.1 projected evaluation schema differs")
        for payload in table.to_pylist():
            context_id_raw: object = payload.get("context_id")
            kept_raw: object = payload.get("fine_kept_tokens")
            dense_raw: object = payload.get("fine_dense_tokens")
            if (
                not isinstance(context_id_raw, str)
                or type(kept_raw) is not int
                or type(dense_raw) is not int
            ):
                raise RuntimeError("M7.2.1 projected evaluation row is malformed")
            if kept_raw != dense_raw:
                continue
            if context_id_raw in result:
                raise RuntimeError("M7.2.1 repeats a dense evaluation")
            identity: ContextIdentity = identities[context_id_raw]
            evaluation_id: object = payload.get("evaluation_id")
            mask_sha256: object = payload.get("mask_sha256")
            option_labels: object = payload.get("option_labels")
            option_logits: object = payload.get("option_logits")
            if (
                not isinstance(evaluation_id, str)
                or not isinstance(mask_sha256, str)
                or not isinstance(option_labels, list)
                or any(not isinstance(item, str) for item in option_labels)
                or not isinstance(option_logits, list)
                or any(
                    isinstance(item, bool) or not isinstance(item, (int, float))
                    for item in option_logits
                )
            ):
                raise RuntimeError("M7.2.1 dense evaluation fields are malformed")
            result[context_id_raw] = M721DenseEvaluation(
                identity=identity,
                evaluation_id=evaluation_id,
                mask_sha256=mask_sha256,
                option_labels=tuple(cast(list[str], option_labels)),
                option_logits=tuple(float(item) for item in option_logits),
            )
    if set(result) != active_context_ids:
        raise RuntimeError("M7.2.1 dense coverage differs from M7.2.0")
    return tuple(result[key] for key in sorted(result))


__all__: list[str] = [
    "load_m720_contexts",
    "load_m720_heldout_media_sha256",
    "load_m720_membership_bands",
    "load_m720_selected_contexts",
    "load_m720_validation_contexts",
    "load_m721_dense_evaluations",
    "validate_evaluation_mask_count",
]
