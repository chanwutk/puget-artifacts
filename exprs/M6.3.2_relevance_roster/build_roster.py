#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build the balanced M6.3.2 roster from four authenticated inputs."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast, Literal

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
SCRIPT_DIR: Path = Path(__file__).resolve().parent
for import_root in (REPO_ROOT, SCRIPT_DIR):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m632.artifact import InputBinding, load_roster, publish_roster  # noqa: E402
from m632.eligibility import (  # noqa: E402
    apply_reviewed_decoder_exclusions,
    build_eligible_rows,
    ReviewedDecoderExclusion,
)
from m632.schema import (  # noqa: E402
    ContextIdentity,
    M720_ADAPTER_SCHEMA_VERSION,
    M720Context,
    M721_ADAPTER_SCHEMA_VERSION,
    M721DenseEvaluation,
    MuseRoute,
    NONLOCALIZED_CATEGORIES,
    POLICY_VERSION,
    RosterRow,
    TRAINING_BANDS,
    VALIDATION_CORE_BANDS,
    VALIDATION_POLICY_VERSION,
)
from m632.source import (  # noqa: E402
    M62Snapshot,
    M62TrainingExportAdapter,
    TRAINING_EXPORT_SCHEMA_VERSION,
)
from m632.source.m72 import (  # noqa: E402
    load_m720_contexts,
    load_m720_heldout_media_sha256,
    load_m720_validation_contexts,
    load_m721_dense_evaluations,
)
from m632.source.muse_categories import (  # noqa: E402
    load_muse_categories,
    MUSE_CATEGORY_SCHEMA_VERSION,
    MuseCategorySnapshot,
    MuseRoute as SourceMuseRoute,
    MuseRouteKey,
)
from m632.views import assign_validation_views, assign_views  # noqa: E402
from stove.progress import report  # noqa: E402


def _existing_roster_for_inputs(
    output: Path,
    *,
    m62_bundle: Path,
    m62_manifest_sha256: str,
    muse_categories: Path,
    muse_sha256s_sha256: str,
    m720_bundle: Path,
    m720_manifest_sha256: str,
    m721_completion: Path,
    m721_file_sha256: str,
    m721_completion_sha256: str,
    population: Literal["training", "validation_core"] = "training",
    previous_roster: Path | None = None,
    previous_roster_manifest_sha256: str | None = None,
) -> Path | None:
    """Authenticate and reuse an already published matching roster.

    This is the stateless-job requeue guard: a node failure after the atomic
    directory rename must turn the next incarnation into a cheap success, while
    an output from different inputs must remain a hard error.

    Args:
        output (Path): Candidate published bundle.
        m62_bundle (Path): Frozen M6.2 snapshot directory.
        m62_manifest_sha256 (str): Exact M6.2 manifest digest.
        muse_categories (Path): Transferred Muse slim-route directory.
        muse_sha256s_sha256 (str): Exact SHA256SUMS digest.
        m720_bundle (Path): M7.2.0 roster bundle.
        m720_manifest_sha256 (str): Exact M7.2.0 manifest digest.
        m721_completion (Path): M7.2.1 completion file.
        m721_file_sha256 (str): Exact M7.2.1 completion-file digest.
        m721_completion_sha256 (str): Exact semantic completion digest.
        population (Literal["training", "validation_core"]): Split policy.
        previous_roster (Path | None): Optional prior training roster bundle.
        previous_roster_manifest_sha256 (str | None): Exact prior manifest pin.

    Returns:
        Path | None: Authenticated matching output, or ``None`` when absent.

    Raises:
        RuntimeError: Existing output is invalid or belongs to other inputs.
    """
    if not output.exists() and not output.is_symlink():
        return None
    try:
        manifest, _table = load_roster(output)
    except (FileNotFoundError, OSError, ValueError) as error:
        raise RuntimeError("existing roster output is not authentic") from error
    raw_inputs: object = manifest.get("inputs")
    if not isinstance(raw_inputs, list):
        raise RuntimeError("existing roster input bindings are malformed")
    observed: dict[str, tuple[object, object, object, object]] = {
        str(item.get("logical_name")): (
            item.get("schema_version"),
            item.get("path"),
            item.get("sha256"),
            item.get("semantic_sha256"),
        )
        for item in raw_inputs
        if isinstance(item, dict)
    }
    expected: dict[str, tuple[str, str, str, str | None]] = {
        "m62": (
            TRAINING_EXPORT_SCHEMA_VERSION,
            str((m62_bundle / "manifest.json").resolve()),
            m62_manifest_sha256,
            None,
        ),
        "muse_routes": (
            MUSE_CATEGORY_SCHEMA_VERSION,
            str((muse_categories / "SHA256SUMS").resolve()),
            muse_sha256s_sha256,
            None,
        ),
        "m720": (
            M720_ADAPTER_SCHEMA_VERSION,
            str((m720_bundle / "manifest.json").resolve()),
            m720_manifest_sha256,
            None,
        ),
        "m721": (
            M721_ADAPTER_SCHEMA_VERSION,
            str(m721_completion.resolve()),
            m721_file_sha256,
            m721_completion_sha256,
        ),
    }
    if observed != expected:
        raise RuntimeError("existing roster output belongs to different inputs")
    expected_policy: str = (
        VALIDATION_POLICY_VERSION if population == "validation_core" else POLICY_VERSION
    )
    if manifest.get("policy_version") != expected_policy:
        raise RuntimeError("existing roster output belongs to a different population")
    replay_value: object = manifest.get("incremental_replay")
    if previous_roster is None:
        if replay_value is not None:
            raise RuntimeError("existing roster belongs to different replay inputs")
    elif not isinstance(replay_value, dict) or (
        replay_value.get("path"),
        replay_value.get("sha256"),
    ) != (
        str((previous_roster / "manifest.json").resolve()),
        previous_roster_manifest_sha256,
    ):
        raise RuntimeError("existing roster belongs to different replay inputs")
    return output.resolve()


def build_roster(
    *,
    m62_bundle: Path,
    m62_manifest_sha256: str,
    muse_categories: Path,
    muse_sha256s_sha256: str,
    m720_bundle: Path,
    m720_manifest_sha256: str,
    m721_completion: Path,
    m721_file_sha256: str,
    m721_completion_sha256: str,
    output: Path,
    staging_token: str,
    population: Literal["training", "validation_core"] = "training",
    previous_roster: Path | None = None,
    previous_roster_manifest_sha256: str | None = None,
) -> Path:
    """Run the typed join, eligibility, views, and atomic publication.

    Args:
        m62_bundle (Path): Full M6.2 snapshot.
        m62_manifest_sha256 (str): Exact M6.2 manifest digest.
        muse_categories (Path): Transferred Muse slim-route directory.
        muse_sha256s_sha256 (str): Exact SHA256SUMS digest.
        m720_bundle (Path): M7.2.0 roster bundle.
        m720_manifest_sha256 (str): Exact M7.2.0 manifest digest.
        m721_completion (Path): M7.2.1 completion index.
        m721_file_sha256 (str): Exact completion-file digest.
        m721_completion_sha256 (str): Semantic completion digest.
        output (Path): New M6.3.2 bundle path.
        staging_token (str): Restart-scoped staging token.
        population (Literal["training", "validation_core"]): Split policy.
        previous_roster (Path | None): Optional prior training roster bundle.
        previous_roster_manifest_sha256 (str | None): Exact prior manifest pin.

    Returns:
        Path: Published roster bundle.
    """
    if population not in {"training", "validation_core"}:
        raise ValueError("roster population is unsupported")
    if (previous_roster is None) != (previous_roster_manifest_sha256 is None):
        raise ValueError(
            "previous roster and its manifest pin must be provided together"
        )
    if previous_roster is not None and population != "training":
        raise ValueError("incremental replay is only supported for training")
    existing: Path | None = _existing_roster_for_inputs(
        output,
        m62_bundle=m62_bundle,
        m62_manifest_sha256=m62_manifest_sha256,
        muse_categories=muse_categories,
        muse_sha256s_sha256=muse_sha256s_sha256,
        m720_bundle=m720_bundle,
        m720_manifest_sha256=m720_manifest_sha256,
        m721_completion=m721_completion,
        m721_file_sha256=m721_file_sha256,
        m721_completion_sha256=m721_completion_sha256,
        population=population,
        previous_roster=previous_roster,
        previous_roster_manifest_sha256=previous_roster_manifest_sha256,
    )
    if existing is not None:
        report(100.0)
        return existing
    previous_replay: dict[str, dict[str, object]] = {}
    if previous_roster is not None:
        previous_manifest, previous_table = load_roster(
            previous_roster,
            expected_manifest_sha256=previous_roster_manifest_sha256,
        )
        if previous_manifest.get("policy_version") == VALIDATION_POLICY_VERSION:
            raise ValueError("previous replay must come from a training roster")
        previous_replay = {
            str(payload["context_id"]): payload
            for payload in previous_table.to_pylist()
            if payload["muse_category"] in NONLOCALIZED_CATEGORIES
        }
    category_snapshot: MuseCategorySnapshot = load_muse_categories(
        muse_categories, expected_sha256s_sha256=muse_sha256s_sha256
    )
    full_m720: tuple[M720Context, ...]
    expected_split: str
    if population == "training":
        m720: tuple[M720Context, ...] = load_m720_contexts(
            m720_bundle, expected_manifest_sha256=m720_manifest_sha256
        )
        full_m720 = m720
        heldout_media_sha256: frozenset[str] = load_m720_heldout_media_sha256(
            m720_bundle,
            expected_manifest_sha256=m720_manifest_sha256,
        )
        expected_split = "train"
    else:
        m720 = load_m720_validation_contexts(
            m720_bundle,
            expected_manifest_sha256=m720_manifest_sha256,
        )
        full_m720 = load_m720_validation_contexts(
            m720_bundle,
            expected_manifest_sha256=m720_manifest_sha256,
            extended=True,
        )
        heldout_media_sha256 = frozenset()
        expected_split = "validation"
    report(20.0)
    m721: tuple[M721DenseEvaluation, ...] = load_m721_dense_evaluations(
        m721_completion,
        expected_file_sha256=m721_file_sha256,
        expected_completion_sha256=m721_completion_sha256,
        contexts=m720,
        full_context_ids=frozenset(row.identity.context_id for row in full_m720),
        expected_split=expected_split,
    )
    active_context_ids: set[str] = {row.identity.context_id for row in m721}
    active_m720: tuple[M720Context, ...] = tuple(
        row for row in m720 if row.identity.context_id in active_context_ids
    )
    joined_routes: list[MuseRoute] = []
    joined_m720: list[M720Context] = []
    failed_route_contexts: int = 0
    for context in active_m720:
        key: MuseRouteKey = cast(
            MuseRouteKey, (context.muse_source, context.muse_source_sample_id)
        )
        source_route: SourceMuseRoute | None = category_snapshot.routes.get(key)
        if source_route is None:
            raise ValueError(f"Muse route is absent for {context.identity.context_id}")
        if source_route.question_sha256 != context.muse_question_sha256:
            raise ValueError(
                f"Muse question digest differs for {context.identity.context_id}"
            )
        if source_route.status == "failed":
            failed_route_contexts += 1
            continue
        if source_route.category is None or source_route.subtype is None:
            raise ValueError("successful Muse route lacks category fields")
        joined_routes.append(
            MuseRoute(
                source=source_route.muse_source,
                source_sample_id=source_route.muse_source_sample_id,
                question_sha256=source_route.question_sha256,
                category=source_route.category,
                subtype=source_route.subtype,
            )
        )
        joined_m720.append(context)
    joined_context_ids: set[str] = {row.identity.context_id for row in joined_m720}
    joined_m721: tuple[M721DenseEvaluation, ...] = tuple(
        row for row in m721 if row.identity.context_id in joined_context_ids
    )
    joined_m720_by_id: dict[str, M720Context] = {
        row.identity.context_id: row for row in joined_m720
    }
    dense_incorrect: int = sum(not row.correct for row in joined_m721)
    heldout_media_conflict: int = sum(
        row.correct
        and joined_m720_by_id[row.identity.context_id].identity.media_sha256
        in heldout_media_sha256
        for row in joined_m721
    )
    adapter: M62TrainingExportAdapter = M62TrainingExportAdapter()
    snapshot: M62Snapshot = adapter.load(
        m62_bundle,
        expected_manifest_sha256=m62_manifest_sha256,
        contexts=joined_m720,
        membership_bands=(
            VALIDATION_CORE_BANDS if population == "validation_core" else TRAINING_BANDS
        ),
    )
    if snapshot.manifest_sha256 != m62_manifest_sha256:
        raise ValueError("M6.2 adapter returned a different export identity")
    snapshot_exclusions: dict[str, int] = dict(snapshot.exclusion_counts)
    overlay_excluded: int = len(m720) - len(active_m720)
    report(60.0)
    eligible: tuple[RosterRow, ...] = build_eligible_rows(
        joined_m720,
        joined_m721,
        joined_routes,
        snapshot.evidence,
        heldout_media_sha256=heldout_media_sha256,
    )
    filtered_eligible: tuple[RosterRow, ...]
    reviewed_exclusions: tuple[ReviewedDecoderExclusion, ...]
    if population == "training":
        filtered_eligible, reviewed_exclusions = apply_reviewed_decoder_exclusions(
            eligible
        )
    else:
        filtered_eligible, reviewed_exclusions = eligible, ()
    assigned: tuple[RosterRow, ...]
    diagnostics: dict[str, dict[str, int]]
    assigned, diagnostics = (
        assign_validation_views(filtered_eligible)
        if population == "validation_core"
        else assign_views(
            filtered_eligible, previous_replay_ids=frozenset(previous_replay)
        )
    )
    retained_replay_ids: frozenset[str] = frozenset(
        row.m720.identity.context_id
        for row in assigned
        if row.route.category in NONLOCALIZED_CATEGORIES
    )
    for row in assigned:
        identity: ContextIdentity = row.m720.identity
        previous: dict[str, object] | None = previous_replay.get(identity.context_id)
        if previous is not None and (
            previous["question"],
            tuple(cast(list[str], previous["choice_labels"])),
            tuple(cast(list[str], previous["choice_texts"])),
            previous["gold_label"],
            previous["media_sha256"],
        ) != (
            identity.question,
            identity.choice_labels,
            identity.choice_texts,
            identity.gold_label,
            identity.media_sha256,
        ):
            raise ValueError(
                f"previous replay identity differs for {identity.context_id}"
            )
    incremental_replay: dict[str, object] | None = None
    if previous_roster is not None:
        excluded_replay_ids: list[str] = sorted(
            previous_replay.keys() - retained_replay_ids
        )
        incremental_replay = {
            "path": str((previous_roster / "manifest.json").resolve()),
            "sha256": previous_roster_manifest_sha256,
            "previous_contexts": len(previous_replay),
            "retained_contexts": len(previous_replay.keys() & retained_replay_ids),
            "added_contexts": len(retained_replay_ids - previous_replay.keys()),
            "excluded_contexts": len(excluded_replay_ids),
            "excluded_context_ids": excluded_replay_ids,
            "excluded_reason": "not_in_current_eligible_nonlocalized_population",
        }
    report(80.0)
    inputs: tuple[InputBinding, ...] = (
        InputBinding(
            "m62",
            TRAINING_EXPORT_SCHEMA_VERSION,
            str((m62_bundle / "manifest.json").resolve()),
            snapshot.manifest_sha256,
            snapshot.row_count,
        ),
        InputBinding(
            "muse_routes",
            MUSE_CATEGORY_SCHEMA_VERSION,
            str(category_snapshot.sha256s_path),
            category_snapshot.sha256s_sha256,
            category_snapshot.row_count,
        ),
        InputBinding(
            "m720",
            M720_ADAPTER_SCHEMA_VERSION,
            str((m720_bundle / "manifest.json").resolve()),
            m720_manifest_sha256,
            len(m720),
        ),
        InputBinding(
            "m721",
            M721_ADAPTER_SCHEMA_VERSION,
            str(m721_completion.resolve()),
            m721_file_sha256,
            len(m721),
            m721_completion_sha256,
        ),
    )
    published: Path = publish_roster(
        output,
        assigned,
        policy_version=(
            VALIDATION_POLICY_VERSION
            if population == "validation_core"
            else POLICY_VERSION
        ),
        inputs=inputs,
        view_diagnostics=diagnostics,
        exclusion_counts={
            **snapshot_exclusions,
            "m721_overlay_excluded": overlay_excluded,
            "muse_route_failed": failed_route_contexts,
            "m721_dense_incorrect": dense_incorrect,
            "heldout_media_sha256_conflict": heldout_media_conflict,
            "eligible_not_selected": len(filtered_eligible) - len(assigned),
            "m720_not_retained": len(joined_m720) - len(assigned),
            "reviewed_decoder_incompatible": len(reviewed_exclusions),
        },
        reviewed_decoder_exclusions=tuple(
            item.payload() for item in reviewed_exclusions
        ),
        staging_token=staging_token,
        incremental_replay=incremental_replay,
    )
    report(100.0)
    return published


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse explicit source identities.

    Args:
        argv (Sequence[str] | None): Optional argument vector.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m62-bundle", type=Path, required=True)
    parser.add_argument("--m62-manifest-sha256", required=True)
    parser.add_argument("--muse-categories", type=Path, required=True)
    parser.add_argument("--muse-sha256s-sha256", required=True)
    parser.add_argument("--m720-bundle", type=Path, required=True)
    parser.add_argument("--m720-manifest-sha256", required=True)
    parser.add_argument("--m721-completion", type=Path, required=True)
    parser.add_argument("--m721-file-sha256", required=True)
    parser.add_argument("--m721-completion-sha256", required=True)
    parser.add_argument("--previous-roster", type=Path)
    parser.add_argument("--previous-roster-manifest-sha256")
    parser.add_argument(
        "--population",
        choices=("training", "validation_core"),
        default="training",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Authenticate all sources and publish the balanced roster.

    Args:
        argv (Sequence[str] | None): Optional argument vector.

    Returns:
        int: Zero after publication.
    """
    args: argparse.Namespace = _parse_args(argv)
    report(0.0)
    token: str = os.environ.get("SLURM_RESTART_COUNT", "local-0")
    build_roster(
        m62_bundle=args.m62_bundle,
        m62_manifest_sha256=args.m62_manifest_sha256,
        muse_categories=args.muse_categories,
        muse_sha256s_sha256=args.muse_sha256s_sha256,
        m720_bundle=args.m720_bundle,
        m720_manifest_sha256=args.m720_manifest_sha256,
        m721_completion=args.m721_completion,
        m721_file_sha256=args.m721_file_sha256,
        m721_completion_sha256=args.m721_completion_sha256,
        output=args.output,
        staging_token=token,
        population=args.population,
        previous_roster=args.previous_roster,
        previous_roster_manifest_sha256=args.previous_roster_manifest_sha256,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
