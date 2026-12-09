# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Read the one authenticated compact M6.2 training export used by M6.3.2."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ..schema import CanonicalRange, M62Evidence, M720Context, TRAINING_BANDS

JsonObject = dict[str, object]

TRAINING_EXPORT_SCHEMA_VERSION: str = "m62-training-export-v1"
_EXPECTED_MEMBERS: frozenset[str] = frozenset(
    {"manifest.json", "samples.jsonl", "README.md"}
)


@dataclass(frozen=True)
class M62Snapshot:
    """Adapted temporal evidence plus source identity and diagnostics.

    Attributes:
        evidence (tuple[M62Evidence, ...]): Selected active evidence.
        manifest_sha256 (str): Exact compact-export manifest digest.
        row_count (int): Complete authenticated export row count.
        source_context_ids (tuple[str, ...]): Active source contexts.
        exclusion_counts (tuple[tuple[str, int], ...]): Filter diagnostics.
    """

    evidence: tuple[M62Evidence, ...]
    manifest_sha256: str
    row_count: int
    source_context_ids: tuple[str, ...] = ()
    exclusion_counts: tuple[tuple[str, int], ...] = ()


def _sha256_file(path: Path) -> str:
    """Hash one file.

    Args:
        path (Path): Existing regular file.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    digest: hashlib._Hash = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_export(
    path: Path, *, expected_manifest_sha256: str
) -> tuple[JsonObject, str, tuple[JsonObject, ...]]:
    """Authenticate the compact export and parse its JSONL rows.

    The external manifest pin plus the manifest's file hashes authenticate all
    producer fields. Downstream code therefore validates only identities and
    counts that affect this roster, not the producer's entire wire schema.

    Args:
        path (Path): Compact export directory.
        expected_manifest_sha256 (str): Externally pinned manifest digest.

    Returns:
        tuple[JsonObject, str, tuple[JsonObject, ...]]: Manifest, digest, rows.

    Raises:
        RuntimeError: Directory membership or an authenticated digest differs.
        ValueError: The schema, row count, or sample identities differ.
    """
    if path.is_symlink():
        raise RuntimeError("M6.2 training export must not be a symlink")
    root: Path = path.resolve(strict=True)
    if {entry.name for entry in root.iterdir()} != _EXPECTED_MEMBERS:
        raise RuntimeError("M6.2 training-export membership differs")
    if any((root / name).is_symlink() for name in _EXPECTED_MEMBERS):
        raise RuntimeError("M6.2 training-export members must be direct files")
    manifest_path: Path = root / "manifest.json"
    observed_sha256: str = _sha256_file(manifest_path)
    if observed_sha256 != expected_manifest_sha256:
        raise RuntimeError("M6.2 training-export manifest digest differs")
    manifest_value: object = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest_value, dict):
        raise ValueError("M6.2 training-export manifest must be an object")
    manifest: JsonObject = cast(JsonObject, manifest_value)
    files_value: object = manifest.get("files")
    if (
        manifest.get("schema") != TRAINING_EXPORT_SCHEMA_VERSION
        or not isinstance(files_value, dict)
        or set(files_value) != {"samples.jsonl", "README.md"}
    ):
        raise ValueError("unsupported M6.2 training-export manifest")
    files: JsonObject = cast(JsonObject, files_value)
    for name in ("samples.jsonl", "README.md"):
        if files.get(name) != _sha256_file(root / name):
            raise RuntimeError(f"M6.2 training-export file digest differs: {name}")
    rows: list[JsonObject] = []
    with (root / "samples.jsonl").open("r", encoding="utf-8") as stream:
        for line in stream:
            value: object = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("M6.2 sample must be an object")
            rows.append(cast(JsonObject, value))
    context_ids: list[object] = [row.get("sample_id") for row in rows]
    if (
        manifest.get("samples") != len(rows)
        or len(context_ids) != len(set(context_ids))
        or any(not isinstance(context_id, str) for context_id in context_ids)
    ):
        raise ValueError("M6.2 training-export row identity/count differs")
    training_count: int = sum(row.get("training_label") is not None for row in rows)
    if manifest.get("in_training") != training_count:
        raise ValueError("M6.2 training-export training count differs")
    return manifest, observed_sha256, tuple(rows)


def _selected_ranges(record: JsonObject) -> tuple[int, list[JsonObject]]:
    """Choose the accepted candidate or the shortest sufficient candidate.

    Accepted candidates retain M6.2's selection because that exact proposal
    passed necessity confirmation. Rejected-but-sufficient rows need only
    sufficiency supervision, so the least selected footage is the strongest
    available target. Candidate number breaks equal-duration ties.

    Args:
        record (JsonObject): Authenticated compact-export row.

    Returns:
        tuple[int, list[JsonObject]]: Candidate number and masked ranges.

    Raises:
        ValueError: A sufficient row contains no sufficient proposal.
    """
    if record.get("training_label") != "sufficient":
        return (
            cast(int, record["training_candidate"]),
            cast(list[JsonObject], record["training_ranges"]),
        )
    proposals: list[JsonObject] = cast(list[JsonObject], record["proposals"])
    sufficient: list[JsonObject] = [
        proposal for proposal in proposals if proposal.get("sufficient") is True
    ]
    if not sufficient:
        raise ValueError("sufficient M6.2 row has no sufficient proposal")

    def rank(proposal: JsonObject) -> tuple[float, int]:
        """Return total selected seconds and the deterministic candidate tie-break.

        Args:
            proposal (JsonObject): One sufficient proposal.

        Returns:
            tuple[float, int]: Duration then candidate number.
        """
        ranges: list[JsonObject] = cast(list[JsonObject], proposal["masked_ranges"])
        duration: float = sum(
            cast(float, value["end_seconds"]) - cast(float, value["start_seconds"])
            for value in ranges
        )
        return duration, cast(int, proposal["candidate"])

    selected: JsonObject = min(sufficient, key=rank)
    return (
        cast(int, selected["candidate"]),
        cast(list[JsonObject], selected["masked_ranges"]),
    )


def _adapt(record: JsonObject, context: M720Context) -> M62Evidence:
    """Project one eligible producer row and require its exact M7.2 identity.

    Args:
        record (JsonObject): Authenticated compact-export row.
        context (M720Context): Matching M7.2 context.

    Returns:
        M62Evidence: Fields consumed by roster/training stages.

    Raises:
        ValueError: Cross-source identity differs.
    """
    identity = context.identity
    choices: JsonObject = cast(JsonObject, record["choices"])
    observed: tuple[object, ...] = (
        record.get("question"),
        tuple(choices),
        tuple(choices.values()),
        record.get("answer"),
        record.get("source_sha256"),
        record.get("subset"),
    )
    expected: tuple[object, ...] = (
        identity.question,
        identity.choice_labels,
        identity.choice_texts,
        identity.gold_label,
        identity.media_sha256,
        context.source_dataset,
    )
    if observed != expected:
        raise ValueError(f"M6.2/M7.2 identity differs for {identity.context_id}")
    candidate: int
    range_values: list[JsonObject]
    candidate, range_values = _selected_ranges(record)
    ranges: tuple[CanonicalRange, ...] = tuple(
        CanonicalRange(
            cast(float, value["start_seconds"]),
            cast(float, value["end_seconds"]),
            f"candidate-{candidate:02d}-range-{index:02d}",
        )
        for index, value in enumerate(range_values, start=1)
    )
    training_label: str = cast(str, record["training_label"])
    rejected: bool = training_label == "sufficient"
    return M62Evidence(
        identity=identity,
        label_tier="authoritative_rejected" if rejected else "necessity_verified",
        proposal_id=f"candidate-{candidate:02d}",
        canonical_ranges=ranges,
        question_only_answerable=False if rejected else None,
        selected_footage_sufficient=True if rejected else None,
        complement_passed_necessity=False if rejected else None,
        duration_seconds=cast(float, record["duration_seconds"]),
    )


class M62TrainingExportAdapter:
    """Reader for the fixed cumulative ``m62-training-export-v1`` input."""

    def load(
        self,
        path: Path,
        *,
        expected_manifest_sha256: str,
        contexts: Sequence[M720Context],
        membership_bands: frozenset[str] = TRAINING_BANDS,
    ) -> M62Snapshot:
        """Adapt active rows and count fixed-policy exclusions.

        Args:
            path (Path): Compact export directory.
            expected_manifest_sha256 (str): Pinned manifest digest.
            contexts (Sequence[M720Context]): Active M7.2/M7.2.1 rows.
            membership_bands (frozenset[str]): Exact accepted split bands.
        Returns:
            M62Snapshot: Incomplete temporal ``as_is`` evidence.
        """
        _manifest: JsonObject
        manifest_sha256: str
        rows: tuple[JsonObject, ...]
        _manifest, manifest_sha256, rows = _load_export(
            path, expected_manifest_sha256=expected_manifest_sha256
        )
        by_source_id: dict[str, M720Context] = {
            row.muse_source_sample_id: row for row in contexts
        }
        if len(by_source_id) != len(contexts) or any(
            row.membership_band not in membership_bands for row in contexts
        ):
            raise ValueError(
                "active M7.2 source IDs are duplicated or outside the view"
            )
        exclusions: Counter[str] = Counter()
        evidence: list[M62Evidence] = []
        for record in rows:
            source_sample_id: str = cast(str, record["sample_id"])
            label: object = record.get("training_label")
            if label is None:
                exclusions["m62_training_label_null"] += 1
            elif label not in {"accepted", "sufficient"}:
                raise ValueError("M6.2 training label is unsupported")
            elif record.get("validation_mode") != "selected_and_complement":
                exclusions["m62_accepted_question_only"] += 1
            elif source_sample_id not in by_source_id:
                exclusions["m62_not_in_active_m720"] += 1
            else:
                evidence.append(_adapt(record, by_source_id[source_sample_id]))
        source_ids: tuple[str, ...] = tuple(
            sorted(item.identity.context_id for item in evidence)
        )
        return M62Snapshot(
            evidence=tuple(sorted(evidence, key=lambda item: item.identity.context_id)),
            manifest_sha256=manifest_sha256,
            row_count=len(rows),
            source_context_ids=source_ids,
            exclusion_counts=tuple(sorted(exclusions.items())),
        )


__all__: list[str] = [
    "M62Snapshot",
    "M62TrainingExportAdapter",
    "TRAINING_EXPORT_SCHEMA_VERSION",
]
