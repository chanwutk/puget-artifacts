# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Atomic metadata and hard-validation summaries for M2.4.2."""

from __future__ import annotations

import json
import re
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass, is_dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

# Complete epoch checkpoints use the trainer's stable one-based naming scheme
# (mirrors save_epoch_checkpoint + gen_resume_slurm._EPOCH_PATTERN). A staging
# dir (``.epoch_NNN.<incarnation>.incomplete``) starts with a dot, so a
# ``fullmatch`` here never mistakes an in-flight write for a complete epoch.
_EPOCH_DIR_PATTERN: re.Pattern[str] = re.compile(r"epoch_(\d{3})")
_SMOKE_DIR_PATTERN: re.Pattern[str] = re.compile(r"smoke_step_(\d{6})")
_SHA256_PATTERN: re.Pattern[str] = re.compile(r"[0-9a-f]{64}")


def _file_sha256(path: Path) -> str:
    """Hash one checkpoint payload without loading it into memory.

    Args:
        path (Path): Regular file to authenticate.

    Returns:
        str: Lowercase SHA-256 digest.
    """
    digest: Any = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def directory_sha256(path: Path) -> str:
    """Hash every regular file in a checkpoint directory deterministically.

    Relative path, size, and bytes are framed into one digest. Symlinks and
    non-file entries are rejected so a resume cannot redirect one Accelerate
    shard after publication.

    Args:
        path (Path): Existing directory to authenticate.

    Returns:
        str: Lowercase SHA-256 digest of the complete directory tree.

    Raises:
        OSError: The directory cannot be traversed or read.
        ValueError: The tree is empty or contains a symlink/non-regular entry.
    """
    requested: Path = path.expanduser()
    if requested.is_symlink():
        raise ValueError(f"checkpoint state must not be a symlink: {path}")
    root: Path = requested.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"checkpoint state must be a real directory: {path}")
    entries: list[Path] = list(root.rglob("*"))
    invalid: list[Path] = [
        entry
        for entry in entries
        if entry.is_symlink() or not (entry.is_file() or entry.is_dir())
    ]
    if invalid:
        raise ValueError(f"checkpoint state contains an unsafe entry: {invalid[0]}")
    files: list[Path] = sorted(
        (entry for entry in entries if entry.is_file()),
        key=lambda entry: entry.relative_to(root).as_posix(),
    )
    if not files:
        raise ValueError(f"checkpoint state directory is empty: {path}")
    digest: Any = sha256()
    for entry in files:
        relative: bytes = entry.relative_to(root).as_posix().encode("utf-8")
        size: int = entry.stat().st_size
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(size.to_bytes(8, "big"))
        with entry.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def _schema_two_metadata_matches(
    metadata: dict[str, Any], policy_path: Path, state_dir: Path
) -> bool:
    """Authenticate the M4.1 additions to resumable epoch metadata.

    Args:
        metadata (dict[str, Any]): Parsed ``checkpoint.json`` object.
        policy_path (Path): Head-overlay payload named by the metadata.
        state_dir (Path): Complete Accelerate model/optimizer/scheduler/RNG state.

    Returns:
        bool: Whether the overlay, Accelerate-state, and run-contract digests match.
    """
    policy_digest: object = metadata.get("policy_sha256")
    run_digest: object = metadata.get("run_contract_sha256")
    state_digest: object = metadata.get("accelerator_state_sha256")
    contract: object = metadata.get("contract")
    if (
        not isinstance(policy_digest, str)
        or _SHA256_PATTERN.fullmatch(policy_digest) is None
        or not isinstance(run_digest, str)
        or _SHA256_PATTERN.fullmatch(run_digest) is None
        or not isinstance(state_digest, str)
        or _SHA256_PATTERN.fullmatch(state_digest) is None
        or not isinstance(contract, dict)
    ):
        return False
    try:
        encoded_contract: bytes = json.dumps(
            contract,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
        return (
            _file_sha256(policy_path) == policy_digest
            and sha256(encoded_contract).hexdigest() == run_digest
            and directory_sha256(state_dir) == state_digest
        )
    except (OSError, TypeError, ValueError):
        return False


@dataclass(frozen=True)
class ValidationRecord:
    """One deterministic hard-removal validation result.

    Attributes:
        row_id (str): Stable QA identity used for distributed deduplication.
        gold_probability (float): Full-vocabulary probability of the gold token.
        keep_ratio (float): Fraction of ALL budgeted groups physically retained,
            ``(f + C) / N`` -- the v6 always-kept coarse tokens count as kept, so
            this is the exact complement of the budget reward. Identical to the
            fine-only fraction whenever there is no coarse tier.
        correct (float): First-token correctness as zero or one.
        action_count (int): Number of merge-group decisions -- ``F``, the FINE
            grid only (the coarse tier is never scored, so it is not a decision).
        task_family (str): Stable task-family value.
        answer_score (float): Task-neutral answer reward component.
        token_nll (float): OE mean reference-token NLL, otherwise NaN.
        mean_keep_prob (float): Mean deployment keep-probability ``sigmoid(logit)``.
        decisive_keep_frac (float): Fraction of patches with ``p > 0.5``.
        hedge_frac (float): Fraction of patches with ``|p - 0.5| < 0.1``.
        coarse_tokens (int): ``C`` -- always-kept v6 coarse whole-frame tokens
            for this row; ``0`` when the cell is finest-only.
        budget_tokens (int): ``N = F + C`` -- the budget denominator; equal to
            ``action_count`` exactly when there is no coarse tier.
        tokens_vs_dense_finest (float): ``(f + C) / F`` -- the matched-token
            axis, normalised against the DENSE FINEST grid (not ``N``) so it is
            comparable to the finest-only fixed-k frontier the Pareto selection
            gate interpolates. Recorded beside ``keep_ratio`` so the two
            normalisations cannot be conflated.
        context_clamped (bool): Whether the context clamp reduced this row's
            keep mask to fit the window. **When True, every keep figure on this
            record is what the clamp allowed, NOT what the policy chose** --
            without this flag a clamped row is indistinguishable from a
            genuinely cheaper one, which would quietly bias the arm's
            cost/accuracy curve at exactly its high-cost end.
        kept_before_clamp (int): Fine groups the policy chose, before clamping.
            Equals the post-clamp kept count when ``context_clamped`` is False.
    """

    row_id: str
    gold_probability: float
    keep_ratio: float
    correct: float
    action_count: int
    task_family: str = "mcqa"
    answer_score: float = float("nan")
    token_nll: float = float("nan")
    mean_keep_prob: float = float("nan")
    decisive_keep_frac: float = float("nan")
    hedge_frac: float = float("nan")
    # v6 coarse tier. Trailing defaults are the finest-only truth, so a partial
    # written before v6 (``ValidationRecord(**record)`` in
    # ``consolidate_validation_partials``) still reconstructs correctly.
    coarse_tokens: int = 0
    budget_tokens: int = 0
    tokens_vs_dense_finest: float = float("nan")
    # Context clamp (adaptive gate only). Defaults are the un-clamped truth, so
    # a partial written before the clamp existed still reconstructs.
    context_clamped: bool = False
    kept_before_clamp: int = 0


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write compact code-readable JSON.

    Args:
        path (Path): Destination file.
        payload (Any): JSON-compatible value or dataclass instance.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable: Any = (
        asdict(cast(Any, payload))
        if is_dataclass(payload) and not isinstance(payload, type)
        else payload
    )
    temporary: Path = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(serializable, sort_keys=True) + "\n")
    temporary.replace(path)


def _is_resumable_epoch_dir(path: Path) -> bool:
    """Return whether an epoch directory holds a complete resumable checkpoint.

    A light structural check only -- it deliberately does NOT validate the
    training contract (the trainer's ``load_resume_state`` does the full
    contract check when it actually loads the returned directory). The directory
    must contain a supported ``checkpoint.json`` with ``resumable is True``, an
    ``accelerator_state/`` directory, and a non-empty ``policy.pt``. Legacy M18
    schema 1 keeps its historical structural check. M4.1 schema 2 additionally
    authenticates the head-overlay bytes, complete Accelerate state, and its
    embedded run-contract digest so auto-resume can fall back past a corrupt
    newest publication.

    Args:
        path (Path): Candidate ``epoch_NNN`` directory.

    Returns:
        bool: True if the directory is a complete, resumable checkpoint.
    """
    metadata_path: Path = path / "checkpoint.json"
    state_dir: Path = path / "accelerator_state"
    policy_path: Path = path / "policy.pt"
    if not metadata_path.is_file() or not state_dir.is_dir():
        return False
    if not policy_path.is_file() or policy_path.stat().st_size <= 0:
        return False
    try:
        metadata: Any = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(metadata, dict) or metadata.get("resumable") is not True:
        return False
    schema_version: object = metadata.get("schema_version")
    if schema_version == 1:
        return True
    return schema_version == 2 and _schema_two_metadata_matches(
        metadata, policy_path, state_dir
    )


def load_authenticated_m41_epoch_contract(policy_path: Path) -> dict[str, Any]:
    """Return the exact contract from one fully authenticated M4.1 epoch.

    The epoch directory, rather than the mutable cell-level ``run_config.json``,
    is authoritative. This binds an ``epoch_NNN`` label to its policy bytes and
    complete Accelerate state, so copying another valid overlay into that path
    cannot be accepted as epoch NNN.

    Args:
        policy_path (Path): Absolute ``epoch_NNN/policy.pt`` path.

    Returns:
        dict[str, Any]: Defensive copy of the schema-2 embedded run contract.

    Raises:
        RuntimeError: The path, metadata, policy, state, or contract is invalid.
    """
    requested: Path = policy_path.expanduser()
    if not requested.is_absolute() or requested.is_symlink():
        raise RuntimeError(
            f"M4.1 epoch policy must be an absolute regular file: {policy_path}"
        )
    try:
        resolved: Path = requested.resolve(strict=True)
    except OSError as error:
        raise RuntimeError(f"M4.1 epoch policy is unreadable: {policy_path}") from error
    checkpoint_dir: Path = resolved.parent
    if resolved.name != "policy.pt" or not resolved.is_file():
        raise RuntimeError(f"M4.1 epoch policy path is invalid: {resolved}")
    epoch_match: re.Match[str] | None = _EPOCH_DIR_PATTERN.fullmatch(
        checkpoint_dir.name
    )
    if epoch_match is None:
        raise RuntimeError(
            f"M4.1 checkpoint directory is not epoch_NNN: {checkpoint_dir}"
        )
    metadata_path: Path = checkpoint_dir / "checkpoint.json"
    state_dir: Path = checkpoint_dir / "accelerator_state"
    try:
        raw: object = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"M4.1 epoch checkpoint metadata is unreadable: {metadata_path}"
        ) from error
    if (
        not isinstance(raw, dict)
        or raw.get("schema_version") != 2
        or raw.get("resumable") is not True
        or not _schema_two_metadata_matches(raw, resolved, state_dir)
    ):
        raise RuntimeError(
            f"M4.1 epoch checkpoint authentication failed: {checkpoint_dir}"
        )
    completed_epoch: object = raw.get("completed_epoch")
    global_step: object = raw.get("global_step")
    if (
        isinstance(completed_epoch, bool)
        or not isinstance(completed_epoch, int)
        or completed_epoch < 0
        or completed_epoch + 1 != int(epoch_match.group(1))
        or isinstance(global_step, bool)
        or not isinstance(global_step, int)
        or global_step < 0
    ):
        raise RuntimeError(
            f"M4.1 epoch checkpoint label/metadata mismatch: {checkpoint_dir}"
        )
    contract: object = raw.get("contract")
    if not isinstance(contract, dict) or contract.get("pruner_backend") != "m41_naflex":
        raise RuntimeError(
            f"M4.1 epoch checkpoint contract is invalid: {checkpoint_dir}"
        )
    return dict(cast(dict[str, Any], contract))


def load_authenticated_m41_smoke_contract(policy_path: Path) -> dict[str, Any]:
    """Return the contract from one completed, non-resumable M4.1 smoke.

    A bounded validation smoke needs the exact overlay produced by the bounded
    training smoke, but it must not make that mid-epoch state resumable or
    discoverable as a production epoch.  This loader therefore accepts only
    ``smoke_step_NNNNNN`` publications, authenticates their policy and embedded
    contract, and requires the cell-level completion marker to name the same
    step and bytes.  Callers must separately enforce a bounded ``limit_rows``.

    Args:
        policy_path (Path): Absolute ``smoke_step_NNNNNN/policy.pt`` path.

    Returns:
        dict[str, Any]: Defensive copy of the embedded schema-11 contract.

    Raises:
        RuntimeError: The publication or completion marker is malformed,
            unauthenticated, or internally inconsistent.
    """
    requested: Path = policy_path.expanduser()
    if not requested.is_absolute() or requested.is_symlink():
        raise RuntimeError(
            f"M4.1 smoke policy must be an absolute regular file: {policy_path}"
        )
    try:
        resolved: Path = requested.resolve(strict=True)
    except OSError as error:
        raise RuntimeError(f"M4.1 smoke policy is unreadable: {policy_path}") from error
    smoke_dir: Path = resolved.parent
    if resolved.name != "policy.pt" or not resolved.is_file():
        raise RuntimeError(f"M4.1 smoke policy path is invalid: {resolved}")
    smoke_match: re.Match[str] | None = _SMOKE_DIR_PATTERN.fullmatch(smoke_dir.name)
    if smoke_match is None:
        raise RuntimeError(
            f"M4.1 smoke checkpoint directory is not smoke_step_NNNNNN: {smoke_dir}"
        )
    metadata_path: Path = smoke_dir / "checkpoint.json"
    marker_path: Path = smoke_dir.parent / "smoke_complete.json"
    try:
        raw: object = json.loads(metadata_path.read_text(encoding="utf-8"))
        marker_raw: object = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"M4.1 smoke metadata/marker is unreadable: {smoke_dir}"
        ) from error
    if not isinstance(raw, dict) or not isinstance(marker_raw, dict):
        raise RuntimeError(f"M4.1 smoke metadata/marker is invalid: {smoke_dir}")
    contract: object = raw.get("contract")
    policy_digest: object = raw.get("policy_sha256")
    contract_digest: object = raw.get("run_contract_sha256")
    epoch: object = raw.get("epoch")
    global_step: object = raw.get("global_step")
    smoke_step: int = int(smoke_match.group(1))
    if (
        raw.get("schema_version") != 1
        or raw.get("resumable") is not False
        or not isinstance(contract, dict)
        or contract.get("pruner_backend") != "m41_naflex"
        or not isinstance(policy_digest, str)
        or _SHA256_PATTERN.fullmatch(policy_digest) is None
        or not isinstance(contract_digest, str)
        or _SHA256_PATTERN.fullmatch(contract_digest) is None
        or isinstance(epoch, bool)
        or not isinstance(epoch, int)
        or epoch < 0
        or isinstance(global_step, bool)
        or not isinstance(global_step, int)
        or global_step <= 0
        or global_step != smoke_step
    ):
        raise RuntimeError(f"M4.1 smoke checkpoint metadata is invalid: {smoke_dir}")
    try:
        encoded_contract: bytes = json.dumps(
            contract,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
        marker_checkpoint: object = marker_raw.get("policy_checkpoint")
        marker_checkpoint_path: Path | None = (
            Path(marker_checkpoint).expanduser().resolve(strict=True)
            if isinstance(marker_checkpoint, str)
            else None
        )
        authenticated: bool = (
            _file_sha256(resolved) == policy_digest
            and sha256(encoded_contract).hexdigest() == contract_digest
            and marker_raw.get("schema_version") == 2
            and marker_raw.get("resumable") is False
            and marker_raw.get("epoch") == epoch
            and marker_raw.get("global_step") == global_step
            and marker_raw.get("contract") == contract
            and marker_raw.get("policy_sha256") == policy_digest
            and marker_raw.get("run_contract_sha256") == contract_digest
            and marker_checkpoint_path == smoke_dir
        )
    except (OSError, TypeError, ValueError):
        authenticated = False
    if not authenticated:
        raise RuntimeError(f"M4.1 smoke checkpoint authentication failed: {smoke_dir}")
    return dict(cast(dict[str, Any], contract))


def select_latest_checkpoint_dir(
    output_dir: Path,
    *,
    directory_pattern: re.Pattern[str] | None = None,
    structural_validator: Callable[[Path], bool] | None = None,
    payload_validator: Callable[[Path], bool] | None = None,
) -> Path | None:
    """Return the newest complete resumable checkpoint directory, or None.

    Powers ``train.py --resume-from auto``: a requeued (or manually restarted)
    job self-detects where it left off instead of restarting at epoch 0 (the
    failure that forced ``--no-requeue``). Directories are scanned newest-first
    and the first *complete* one wins, so a rare malformed newest epoch rolls
    back to the last good epoch
    (redoing at most one epoch) rather than silently falling back to a fresh
    start. In-flight ``.epoch_NNN.<incarnation>.incomplete`` staging dirs are
    ignored (they never ``fullmatch`` the epoch pattern). The atomic-publish +
    ``SLURM_RESTART_COUNT``-scoped staging in ``save_epoch_checkpoint`` keeps the
    on-disk side requeue-safe, so this scan never races a partial write.

    Args:
        output_dir (Path): Run output directory holding ``epoch_NNN`` checkpoints.
        directory_pattern (re.Pattern[str] | None): Optional full-match pattern
            whose first capture group is the numeric checkpoint order. ``None``
            preserves the M2.4 ``epoch_NNN`` convention.
        structural_validator (Callable[[Path], bool] | None): Optional complete-
            checkpoint predicate replacing the M2.4 epoch structure check.
            ``None`` preserves the M2.4 validator.
        payload_validator (Callable[[Path], bool] | None): Optional experiment-
            specific deep validation applied after the shared structural check.

    Returns:
        Path | None: Newest complete resumable epoch directory, or None when the
        directory is absent or holds no complete checkpoint (a genuine
        fresh-start signal).
    """
    if not output_dir.is_dir():
        return None
    selected_pattern: re.Pattern[str] = (
        _EPOCH_DIR_PATTERN if directory_pattern is None else directory_pattern
    )
    selected_structural_validator: Callable[[Path], bool] = (
        _is_resumable_epoch_dir
        if structural_validator is None
        else structural_validator
    )
    candidates: list[tuple[int, Path]] = []
    for path in output_dir.iterdir():
        match: re.Match[str] | None = selected_pattern.fullmatch(path.name)
        if path.is_dir() and match is not None:
            candidates.append((int(match.group(1)), path))
    candidates.sort(reverse=True)
    for _epoch_number, path in candidates:
        if selected_structural_validator(path) and (
            payload_validator is None or payload_validator(path)
        ):
            return path
    return None


def validation_summary_matches(
    output_path: Path,
    checkpoint: Path | None,
    *,
    frames: int,
    limit_rows: int | None,
    policy_identity: dict[str, object] | None = None,
    validation_protocol: dict[str, object] | None = None,
    gate_mode: str = "threshold",
    keep_ratio: float | None = None,
) -> bool:
    """Return whether a complete summary for this exact run config already exists.

    The preemption-resilience skip-guard:
    validation is idempotent, so a requeued eval no-ops when a matching summary
    is already on disk. Matching requires the summary to be a well-formed object
    (has ``n``) recorded for **every run-defining axis** -- the resolved
    ``checkpoint`` (``None`` for a baseline), the frame count, and the
    ``limit_rows`` smoke cap -- so neither a *different* checkpoint nor a smaller
    smoke / different-geometry summary of the *same* checkpoint written to a
    reused output dir can mask a real full evaluation. Absent keys read as
    ``None``, so a pre-``limit_rows`` full summary still matches a full
    (``limit_rows is None``) re-run.

    Args:
        output_path (Path): Candidate ``run_summary.json`` path.
        checkpoint (Path | None): This run's resolved policy checkpoint, or
            ``None`` for the dense/baseline arm.
        frames (int): This run's validation frame count.
        limit_rows (int | None): This run's smoke row cap, or ``None`` for a full
            evaluation.
        policy_identity (dict[str, object] | None): Non-legacy scorer/base/run
            identity. ``None`` preserves historical M18 matching.
        validation_protocol (dict[str, object] | None): M4.1 split, geometry,
            gate and coarse-arm identity. ``None`` preserves historical M18
            matching.
        gate_mode (str): Deployed gate, defaulting to the historical threshold.
        keep_ratio (float | None): Nominal fixed-k ratio for a top-k run.

    Returns:
        bool: True if a complete summary for this exact run config already exists.
    """
    if not output_path.is_file():
        return False
    try:
        summary: Any = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(summary, dict) or "n" not in summary:
        return False
    if (
        isinstance(policy_identity, dict)
        and policy_identity.get("pruner_backend") == "m41_naflex"
        and validation_protocol is None
    ):
        return False
    expected_checkpoint: str | None = (
        str(checkpoint) if checkpoint is not None else None
    )
    return (
        summary.get("checkpoint") == expected_checkpoint
        and summary.get("frames") == frames
        and summary.get("limit_rows") == limit_rows
        and summary.get("policy_identity") == policy_identity
        and summary.get("validation_protocol") == validation_protocol
        and summary.get("gate_mode", "threshold") == gate_mode
        and summary.get("keep_ratio") == keep_ratio
    )


def summarize_validation(
    records: list[ValidationRecord],
    *,
    expected_rows: int,
    checkpoint: Path | None,
    frames: int,
    gate_mode: str = "threshold",
    keep_ratio: float | None = None,
) -> dict[str, Any]:
    """Validate distributed coverage and aggregate hard-removal metrics.

    Args:
        records (list[ValidationRecord]): Gathered rows from all ranks.
        expected_rows (int): Required number of unique validation QAs.
        checkpoint (Path | None): Evaluated policy checkpoint or ``None`` baseline.
        frames (int): Validation frame count.
        gate_mode (str): ``threshold`` or stable frame-global ``topk``.
        keep_ratio (float | None): Nominal fixed-k ratio for ``topk``.

    Returns:
        dict[str, Any]: Compact aggregate summary.

    Raises:
        RuntimeError: If rows are missing or duplicated.
        ValueError: If the gate-mode and keep-ratio combination is invalid.
    """
    if gate_mode not in ("threshold", "topk"):
        raise ValueError("gate_mode must be 'threshold' or 'topk'")
    if gate_mode == "topk":
        if keep_ratio is None or not 0.0 < keep_ratio <= 1.0:
            raise ValueError("topk validation requires keep_ratio in (0, 1]")
        hard_gate_rule: str = (
            "stable frame-global top-k (descending logit, row-major ties)"
        )
    else:
        if keep_ratio is not None:
            raise ValueError("threshold validation cannot set keep_ratio")
        hard_gate_rule = "raw_logit > 0 (strict)"
    row_ids: list[str] = [record.row_id for record in records]
    unique_ids: set[str] = set(row_ids)
    if len(records) != expected_rows or len(unique_ids) != expected_rows:
        raise RuntimeError(
            "distributed validation coverage mismatch: "
            f"records={len(records)} unique={len(unique_ids)} expected={expected_rows}"
        )
    summary: dict[str, Any] = {
        "schema_version": 2,
        "n": expected_rows,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "frames": frames,
        "hard_gate_rule": hard_gate_rule,
        "gate_mode": gate_mode,
        "keep_ratio": keep_ratio,
        "sparse_removal": True,
        "mean_keep_ratio": sum(record.keep_ratio for record in records) / expected_rows,
        "mean_action_count": sum(record.action_count for record in records)
        / expected_rows,
        # v6 coarse tier (PLAN_v6.md 3.4). Three keys, not one, because
        # ``mean_keep_ratio`` above divides by N = F + C while the matched-token
        # axis divides by F: a reader that sees only one of them cannot tell
        # which normalisation it has. All three are additive keys -- a
        # finest-only cell reports coarse 0 and
        # ``mean_tokens_vs_dense_finest == mean_keep_ratio``.
        "mean_coarse_tokens": sum(record.coarse_tokens for record in records)
        / expected_rows,
        "mean_budget_tokens": sum(record.budget_tokens for record in records)
        / expected_rows,
        # Context clamp, surfaced at the AGGREGATE level on purpose. The
        # per-row flag alone is not enough: this summary is what the report and
        # the Pareto selection gate read, so a clamped cell would otherwise look
        # like a genuinely cheaper one right where the arm's cost/accuracy curve
        # is already censored by overflow. Non-zero means some rows report a
        # keep the policy did not choose -- ``mean_keep_ratio`` above is then a
        # lower bound on what it asked for.
        "context_clamped_rows": sum(1 for record in records if record.context_clamped),
        "mean_kept_before_clamp": sum(record.kept_before_clamp for record in records)
        / expected_rows,
    }
    finite_gold: list[float] = [
        record.gold_probability
        for record in records
        if record.gold_probability == record.gold_probability
    ]
    finite_correct: list[float] = [
        record.correct for record in records if record.correct == record.correct
    ]
    summary["mean_gold_probability"] = (
        sum(finite_gold) / len(finite_gold) if finite_gold else float("nan")
    )
    summary["mean_correct"] = (
        sum(finite_correct) / len(finite_correct) if finite_correct else float("nan")
    )
    finite_answer_scores: list[float] = [
        record.answer_score
        for record in records
        if record.answer_score == record.answer_score
    ]
    summary["mean_answer_score"] = (
        sum(finite_answer_scores) / len(finite_answer_scores)
        if finite_answer_scores
        else float("nan")
    )
    # The token axis the Pareto selection gate should compare against the
    # finest-only fixed-k frontier: (f + C) / F. NaN-filtered like the other
    # optional fields so a pre-v6 partial (which has no such column) degrades to
    # NaN rather than poisoning the mean.
    finite_token_costs: list[float] = [
        record.tokens_vs_dense_finest
        for record in records
        if record.tokens_vs_dense_finest == record.tokens_vs_dense_finest
    ]
    summary["mean_tokens_vs_dense_finest"] = (
        sum(finite_token_costs) / len(finite_token_costs)
        if finite_token_costs
        else float("nan")
    )
    # Cheap deployment diagnostics (all derived from the hard-removal pass already
    # run): keep-ratio spread, keep-ratio conditioned on correctness, and the
    # deterministic-gate keep-probability distribution.
    keep_ratios: list[float] = [record.keep_ratio for record in records]
    summary["keep_ratio_std"] = (
        statistics.pstdev(keep_ratios) if len(keep_ratios) > 1 else 0.0
    )
    summary["keep_ratio_min"] = min(keep_ratios)
    summary["keep_ratio_max"] = max(keep_ratios)
    correct_keep: list[float] = [
        record.keep_ratio for record in records if record.correct == 1.0
    ]
    incorrect_keep: list[float] = [
        record.keep_ratio for record in records if record.correct == 0.0
    ]
    summary["mean_keep_ratio_correct"] = (
        sum(correct_keep) / len(correct_keep) if correct_keep else float("nan")
    )
    summary["mean_keep_ratio_incorrect"] = (
        sum(incorrect_keep) / len(incorrect_keep) if incorrect_keep else float("nan")
    )
    for field_name in ("mean_keep_prob", "decisive_keep_frac", "hedge_frac"):
        finite_probs: list[float] = [
            getattr(record, field_name)
            for record in records
            if getattr(record, field_name) == getattr(record, field_name)
        ]
        summary[field_name] = (
            sum(finite_probs) / len(finite_probs) if finite_probs else float("nan")
        )
    task_summaries: dict[str, dict[str, float | int]] = {}
    for task_family in sorted({record.task_family for record in records}):
        task_records: list[ValidationRecord] = [
            record for record in records if record.task_family == task_family
        ]
        task_answer_scores: list[float] = [
            record.answer_score
            for record in task_records
            if record.answer_score == record.answer_score
        ]
        task_nlls: list[float] = [
            record.token_nll
            for record in task_records
            if record.token_nll == record.token_nll
        ]
        task_gold: list[float] = [
            record.gold_probability
            for record in task_records
            if record.gold_probability == record.gold_probability
        ]
        task_correct: list[float] = [
            record.correct
            for record in task_records
            if record.correct == record.correct
        ]
        task_summary: dict[str, float | int] = {
            "n": len(task_records),
            "mean_reward_answer_score": (
                sum(task_answer_scores) / len(task_answer_scores)
                if task_answer_scores
                else float("nan")
            ),
            "mean_keep_ratio": sum(record.keep_ratio for record in task_records)
            / len(task_records),
        }
        if task_nlls:
            task_summary["mean_token_nll"] = sum(task_nlls) / len(task_nlls)
        if task_gold:
            task_summary["mean_gold_probability"] = sum(task_gold) / len(task_gold)
        if task_correct:
            task_summary["mean_correct"] = sum(task_correct) / len(task_correct)
        task_summaries[task_family] = task_summary
    summary["by_task"] = task_summaries
    return summary


# Schema version for the per-slice validation partials written by a sliced
# validation array (m242.validator) and merged by consolidate_validation_partials.
VALIDATION_SLICE_SCHEMA_VERSION: int = 1


def slice_partial_name(output_name: str, slice_id: int, num_slices: int) -> str:
    """Return the per-slice partial filename for a sliced validation run.

    A sliced validation run splits the val split into ``num_slices`` gpu:1 array
    tasks; each writes its own partial beside the eventual consolidated summary.

    Args:
        output_name (str): Consolidated summary filename (e.g. ``run_summary.json``).
        slice_id (int): Zero-based slice index.
        num_slices (int): Total slice count.

    Returns:
        str: ``<stem>.slice_<slice_id>_of_<num_slices><suffix>``.
    """
    stem: str = Path(output_name).stem
    suffix: str = Path(output_name).suffix
    return f"{stem}.slice_{slice_id}_of_{num_slices}{suffix}"


def slice_partial_matches(
    partial_path: Path,
    checkpoint: Path | None,
    *,
    frames: int,
    limit_rows: int | None,
    slice_id: int,
    num_slices: int,
    policy_identity: dict[str, object] | None = None,
    validation_protocol: dict[str, object] | None = None,
    gate_mode: str = "threshold",
    keep_ratio: float | None = None,
) -> bool:
    """Return whether a matching slice partial already exists (per-slice skip-guard).

    The slice-level analogue of :func:`validation_summary_matches`: a requeued
    slice no-ops when its own partial for this exact run config (checkpoint,
    frames, ``limit_rows``, and slice geometry) is already on disk, so a requeue
    redoes only the missing slices rather than the whole checkpoint.

    Args:
        partial_path (Path): Candidate slice-partial path.
        checkpoint (Path | None): This run's resolved policy checkpoint, or
            ``None`` for the baseline.
        frames (int): This run's validation frame count.
        limit_rows (int | None): This run's smoke row cap, or ``None`` for full.
        slice_id (int): This slice's index.
        num_slices (int): This run's total slice count.
        policy_identity (dict[str, object] | None): Non-legacy scorer/base/run
            identity. ``None`` preserves historical M18 matching.
        validation_protocol (dict[str, object] | None): M4.1 split, geometry,
            gate and coarse-arm identity.
        gate_mode (str): Deployed gate.
        keep_ratio (float | None): Nominal fixed-k ratio.

    Returns:
        bool: True if a complete, matching partial for this slice already exists.
    """
    if not partial_path.is_file():
        return False
    try:
        partial: Any = json.loads(partial_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(partial, dict) or "records" not in partial:
        return False
    if (
        isinstance(policy_identity, dict)
        and policy_identity.get("pruner_backend") == "m41_naflex"
        and validation_protocol is None
    ):
        return False
    expected_checkpoint: str | None = (
        str(checkpoint) if checkpoint is not None else None
    )
    return (
        partial.get("checkpoint") == expected_checkpoint
        and partial.get("frames") == frames
        and partial.get("limit_rows") == limit_rows
        and partial.get("slice_id") == slice_id
        and partial.get("num_slices") == num_slices
        and partial.get("policy_identity") == policy_identity
        and partial.get("validation_protocol") == validation_protocol
        and partial.get("gate_mode", "threshold") == gate_mode
        and partial.get("keep_ratio") == keep_ratio
    )


def consolidate_validation_partials(
    output_dir: Path,
    *,
    output_name: str = "run_summary.json",
    num_slices: int,
) -> bool:
    """Merge ``num_slices`` validation slice partials into one ``run_summary.json``.

    Reads every ``<stem>.slice_k_of_N<suffix>`` partial, reconstructs the
    ``ValidationRecord``s, and re-runs :func:`summarize_validation` over their
    union so the consolidated summary is byte-identical to a whole-split
    evaluation (same coverage check, same aggregation). Idempotent: no-ops when a
    matching consolidated summary already exists, so a requeued consolidation
    costs nothing.

    Args:
        output_dir (Path): Directory holding the slice partials and the summary.
        output_name (str): Consolidated summary filename.
        num_slices (int): Number of slices to merge.

    Returns:
        bool: True once the consolidated summary is present (written or matching).

    Raises:
        ValueError: If ``num_slices`` is not positive.
        FileNotFoundError: If any expected slice partial is missing.
        RuntimeError: If the partials disagree on the run config, or coverage
            (via ``summarize_validation``) is incomplete.
    """
    if num_slices < 1:
        raise ValueError("num_slices must be positive")
    partials: list[dict[str, Any]] = []
    for slice_id in range(num_slices):
        partial_path: Path = output_dir / slice_partial_name(
            output_name, slice_id, num_slices
        )
        if not partial_path.is_file():
            raise FileNotFoundError(f"missing validation slice partial: {partial_path}")
        loaded: Any = json.loads(partial_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise RuntimeError(f"malformed validation slice partial: {partial_path}")
        partials.append(loaded)
    checkpoint_str: str | None = partials[0].get("checkpoint")
    frames: int = int(partials[0]["frames"])
    limit_rows: int | None = partials[0].get("limit_rows")
    expected_rows: int = int(partials[0]["expected_rows"])
    policy_identity_raw: object = partials[0].get("policy_identity")
    if policy_identity_raw is not None and not isinstance(policy_identity_raw, dict):
        raise RuntimeError("validation policy identity must be an object")
    policy_identity: dict[str, object] | None = policy_identity_raw
    validation_protocol_raw: object = partials[0].get("validation_protocol")
    if validation_protocol_raw is not None and not isinstance(
        validation_protocol_raw, dict
    ):
        raise RuntimeError("validation protocol must be an object")
    validation_protocol: dict[str, object] | None = validation_protocol_raw
    gate_mode: str = str(partials[0].get("gate_mode", "threshold"))
    keep_ratio_raw: object = partials[0].get("keep_ratio")
    if keep_ratio_raw is not None and (
        not isinstance(keep_ratio_raw, (int, float)) or isinstance(keep_ratio_raw, bool)
    ):
        raise RuntimeError("validation keep_ratio must be numeric or null")
    keep_ratio: float | None = (
        float(keep_ratio_raw) if keep_ratio_raw is not None else None
    )
    if (
        isinstance(policy_identity, dict)
        and policy_identity.get("pruner_backend") == "m41_naflex"
        and validation_protocol is None
    ):
        raise RuntimeError("M4.1 validation partials require validation_protocol")
    # Every slice must agree on the run-defining axes and its own index, so a
    # stale/mismatched partial can never be silently merged into the summary.
    for slice_id, partial in enumerate(partials):
        if (
            partial.get("checkpoint") != checkpoint_str
            or int(partial.get("frames", -1)) != frames
            or partial.get("limit_rows") != limit_rows
            or int(partial.get("expected_rows", -1)) != expected_rows
            or int(partial.get("num_slices", -1)) != num_slices
            or int(partial.get("slice_id", -1)) != slice_id
            or partial.get("policy_identity") != policy_identity
            or partial.get("validation_protocol") != validation_protocol
            or str(partial.get("gate_mode", "threshold")) != gate_mode
            or partial.get("keep_ratio") != keep_ratio
        ):
            raise RuntimeError(
                f"validation slice partial {slice_id} disagrees on run config"
            )
    checkpoint: Path | None = (
        Path(checkpoint_str) if checkpoint_str is not None else None
    )
    output_path: Path = output_dir / output_name
    if output_path.is_file() and validation_summary_matches(
        output_path,
        checkpoint,
        frames=frames,
        limit_rows=limit_rows,
        policy_identity=policy_identity,
        validation_protocol=validation_protocol,
        gate_mode=gate_mode,
        keep_ratio=keep_ratio,
    ):
        return True
    records: list[ValidationRecord] = [
        ValidationRecord(**record)
        for partial in partials
        for record in partial["records"]
    ]
    summary: dict[str, Any] = summarize_validation(
        records,
        expected_rows=expected_rows,
        checkpoint=checkpoint,
        frames=frames,
        gate_mode=gate_mode,
        keep_ratio=keep_ratio,
    )
    summary["frame_height"] = int(partials[0]["frame_height"])
    summary["frame_width"] = int(partials[0]["frame_width"])
    summary["geometry_mode"] = str(partials[0]["geometry_mode"])
    summary["limit_rows"] = limit_rows
    if policy_identity is not None:
        summary["policy_identity"] = policy_identity
    if validation_protocol is not None:
        summary["validation_protocol"] = validation_protocol
    atomic_write_json(output_path, summary)
    return True
