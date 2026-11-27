"""
Eval harness entry point.

Wraps lmms_eval to add cross-job dataset slicing via SLURM array jobs.
Each invocation evaluates a strided subset of the dataset; results are
consolidated later with `python -m eval.consolidate`.

For MVBench, uses a standalone evaluation path that matches the official
MVBench prompts, frame sampling, and answer checking — not lmms_eval's
MVBench task. Invoked with --tasks mvbench_standalone.

Usage:
    # Single slice (e.g. inside a SLURM array job)
    python -m eval \
        --model llava_onevision \
        --model_args pretrained=llava-hf/llava-onevision-qwen2-7b-ov-hf,dtype=bfloat16 \
        --tasks videomme \
        --slice_id $SLURM_ARRAY_TASK_ID \
        --num_slices 4 \
        --output_path eval/results

    # MVBench standalone (official eval)
    python -m eval \
        --tasks mvbench_standalone \
        --method baseline \
        --slice_id $SLURM_ARRAY_TASK_ID \
        --num_slices 16 \
        --output_path eval/results

    # Full dataset (no slicing, same as vanilla lmms_eval)
    python -m eval \
        --model llava_onevision \
        --model_args pretrained=llava-hf/llava-onevision-qwen2-7b-ov-hf \
        --tasks videomme \
        --output_path eval/results

NOTE: lmms_eval imports are deferred to run() because the project root
contains a datasets/ directory that shadows the HuggingFace `datasets`
package.  Imports work fine on compute nodes (where cwd is typically not
the project root) and inside SLURM jobs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, nullcontext
from itertools import islice
from pathlib import Path
from typing import Any

from eval.hard_dev import (
    evaluation_task_specs,
    HardDevPlan,
    load_hard_dev_plan,
    MODE as HARD_DEV_MODE,
)
from eval.task_allowlist import (
    active_task_doc_ids,
    load_task_allowlists,
    track_active_lmms_task,
)

warnings.simplefilter("ignore", category=DeprecationWarning)

# Inject third_party/dycoke into sys.path so `import lmms_eval` resolves
# to the vendored copy.  Done at module level so submodules (eval.models)
# can also import lmms_eval.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DYCOKE_ROOT = _PROJECT_ROOT / "third_party" / "dycoke"
if str(_DYCOKE_ROOT) not in sys.path:
    sys.path.insert(0, str(_DYCOKE_ROOT))


def _handle_non_serializable(o: Any) -> Any:
    import numpy as np

    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, set):
        return list(o)
    return str(o)


def _sanitize_for_path(s: str) -> str:
    """Make a string safe for use as a directory name."""
    return s.replace("/", "_").replace(" ", "_")


def _resolve_limit(limit: float | None) -> int | None:
    """Convert --limit to an int sample count.

    lmms_eval convention: values < 1 mean a fraction of the dataset (e.g.
    0.5 = 50%).  Standalone benchmarks load their own data, so we can't
    resolve the fraction here — warn and treat as "no limit" rather than
    silently evaluating 0 samples (int(0.5) == 0).
    """
    if limit is None:
        return None
    if limit < 1:
        import logging

        logging.getLogger(__name__).warning(
            "Fractional --limit (%.2f) is not supported for standalone benchmarks; "
            "ignoring. Use an integer sample count instead.",
            limit,
        )
        return None
    return int(limit)


# A filesystem path COMPONENT caps at 255 bytes; a long checkpoint_path in
# model_args (e.g. an absolute epoch policy.pt) can exceed it. Cap the
# sanitized-args dir component below that.
_MAX_PATH_COMPONENT: int = 200


def _cap_path_component(component: str) -> str:
    """Bound one path component while preserving a stable identity suffix.

    Args:
        component (str): Candidate filesystem path component.

    Returns:
        str: Original component when short enough, otherwise a UTF-8-safe
        prefix followed by a stable content hash.
    """
    encoded: bytes = component.encode("utf-8")
    if len(encoded) <= _MAX_PATH_COMPONENT:
        return component

    import hashlib

    digest: str = hashlib.sha1(encoded).hexdigest()[:12]
    prefix_bytes: bytes = encoded[: _MAX_PATH_COMPONENT - len(digest) - 1]
    prefix: str = prefix_bytes.decode("utf-8", errors="ignore")
    return f"{prefix}_{digest}"


def _build_output_dir(
    output_path: str,
    task_names: list[str] | str,
    model: str,
    model_args: str,
) -> Path:
    """Build the output directory path.

    Layout:
        {output_path}/{task}/{sanitized_model_args}/

    Args:
        output_path (str): Root directory for evaluator outputs.
        task_names (list[str] | str): Concrete task names in this run.
        model (str): Model name used when model arguments are empty.
        model_args (str): Model configuration encoded for the output path.

    Returns:
        Path: Deterministic output directory with bounded components.
    """
    task_str: str = (
        ",".join(sorted(task_names))
        if isinstance(task_names, list)
        else str(task_names)
    )
    sanitized_args: str = _sanitize_for_path(model_args) if model_args else model
    return (
        Path(output_path).expanduser().resolve()
        / _cap_path_component(task_str)
        / _cap_path_component(sanitized_args)
    )


def _slice_filename(slice_id: int, num_slices: int) -> str:
    return f"slice_{slice_id}_of_{num_slices}.json"


def _make_sliced_create_iterator(
    slice_id: int | None,
    num_slices: int | None,
    total_samples: int | None = None,
    sample_seed: int = 0,
    allow_ids: Iterable[int] | None = None,
    task_allowlists: Mapping[str, tuple[int, ...]] | None = None,
    task_doc_order: Mapping[str, tuple[int, ...]] | None = None,
) -> Callable[..., Iterator[Any]]:
    """
    Return a create_iterator replacement that pre-filters by slice.

    lmms_eval's create_iterator uses islice(raw_iterator, rank, limit,
    world_size) for multi-GPU sharding.  We add an outer stride so that
    only docs where doc_index % num_slices == slice_id are kept.

    When *total_samples* is set, the full dataset is shuffled
    deterministically (using *sample_seed*) and the first *total_samples*
    items are kept.  Their ORIGINAL doc indices are preserved (NOT
    re-indexed 0..N-1): re-indexing was tried and reverted because it made
    ``task_dict[doc_id]`` load the wrong video per question (~random
    accuracy).  Legacy/global slicing therefore uses the original index.
    Task-qualified allowlists instead stride by ordinal after filtering so a
    sparse leaf allowlist is balanced across slices, while each selected item
    still carries its original document ID.

    When *allow_ids* is given (opt-in via ``STOVE_DOC_ID_ALLOWLIST``), only
    docs whose index is in the set are kept.  With *task_allowlists* (opt-in
    via ``STOVE_TASK_DOC_ALLOWLIST``), the exact active leaf task selects its
    own local IDs.  Callers must pass concrete task names present in that
    mapping; this filter intentionally does not rewrite task-group expansion.
    ``task_doc_order`` selects and reorders exact task-local IDs from a
    precomputed plan. It is already narrowed to one physical slice, so it
    cannot be combined with this function's modulo slicing.
    Either allowlist is applied first, so it composes with slicing.
    *slice_id*/*num_slices* may be None for an allowlist-only run.

    Args:
        slice_id (int | None): Zero-based cross-job slice, if enabled.
        num_slices (int | None): Number of cross-job slices, if enabled.
        total_samples (int | None): Optional deterministic sample cap.
        sample_seed (int): Seed used for deterministic sampling.
        allow_ids (Iterable[int] | None): Legacy global document IDs.
        task_allowlists (Mapping[str, tuple[int, ...]] | None): Exact leaf-task
            document IDs.
        task_doc_order (Mapping[str, tuple[int, ...]] | None): Exact ordered
            leaf-task document IDs from a precomputed plan.

    Returns:
        Callable[..., Iterator[Any]]: Drop-in lmms-eval iterator factory.

    Raises:
        ValueError: More than one selection mode is supplied.
    """
    import numpy as np

    selection_modes = sum(
        value is not None for value in (allow_ids, task_allowlists, task_doc_order)
    )
    if selection_modes > 1:
        raise ValueError("document selection modes are mutually exclusive")
    if task_doc_order is not None and slice_id is not None:
        raise ValueError("precomputed task order is already slice-specific")
    legacy_allow: set[int] | None = (
        None if allow_ids is None else {int(doc_id) for doc_id in allow_ids}
    )

    # lmms-eval passes plain integer IDs during request construction and
    # heterogeneous ``(doc_id, document)`` tuples during result processing.
    def sliced_create_iterator(
        raw_iterator: Iterable[Any],
        rank: int,
        world_size: int,
        limit: int | None = None,
    ) -> Iterator[Any]:
        items: list[Any] = list(raw_iterator)

        if not items and task_doc_order is None:
            return iter(items)

        # Items are (index, doc) tuples (doc_iterator) or plain ints
        # (build_all_requests).
        is_tuple: bool = bool(items) and isinstance(items[0], tuple)
        if task_doc_order is not None:
            ordered_ids = active_task_doc_ids(task_doc_order)
            by_id = {int(item[0] if is_tuple else item): item for item in items}
            missing = [doc_id for doc_id in ordered_ids if doc_id not in by_id]
            if missing:
                raise ValueError(
                    f"precomputed hard-dev document IDs are absent: {missing[:8]}"
                )
            items = [by_id[doc_id] for doc_id in ordered_ids]

        allow: set[int] | None = legacy_allow
        if task_allowlists is not None:
            allow = set(active_task_doc_ids(task_allowlists))

        if allow is not None:
            if is_tuple:
                items = [(idx, doc) for idx, doc in items if idx in allow]
            else:
                items = [x for x in items if x in allow]

        if total_samples is not None and len(items) > total_samples:
            rng: np.random.RandomState = np.random.RandomState(sample_seed)
            perm: np.ndarray = rng.permutation(len(items))[:total_samples]
            selected: set[int] = set(perm.tolist())
            # Keep the ORIGINAL (index, doc) tuples -- do NOT re-index
            # 0..N-1.  Re-indexing breaks task_dict[doc_id] video lookup
            # downstream (~random accuracy); see the docstring.
            items = [items[i] for i in sorted(selected)]

        if slice_id is not None and num_slices is not None:
            if task_allowlists is not None:
                items = [
                    item
                    for ordinal, item in enumerate(items)
                    if ordinal % num_slices == slice_id
                ]
            elif is_tuple:
                items = [
                    (idx, doc) for idx, doc in items if idx % num_slices == slice_id
                ]
            else:
                items = [x for x in items if x % num_slices == slice_id]

        # Apply the original rank/world_size/limit logic.
        return islice(iter(items), rank, limit, world_size)

    return sliced_create_iterator


# ---------------------------------------------------------------------------
# CLI argument parsing.  No lmms_eval imports needed here.
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Eval harness with cross-job dataset slicing",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # -- Slicing args (new) --
    parser.add_argument(
        "--slice_id",
        type=int,
        default=None,
        help="This job's slice index (0-based). Maps to $SLURM_ARRAY_TASK_ID.",
    )
    parser.add_argument(
        "--num_slices",
        type=int,
        default=None,
        help="Total number of slices the dataset is split into.",
    )
    parser.add_argument(
        "--total_samples",
        type=int,
        default=None,
        help="Evaluate a deterministic random subset of this many samples\n"
        "(seeded by --seed), selected before --num_slices striding.\n"
        "Composes with --limit, which further caps each slice.",
    )
    parser.add_argument(
        "--hard_dev",
        choices=[HARD_DEV_MODE],
        default=None,
        help=(
            "Run a versioned hard-development subset in its precomputed order. "
            f"Currently supported: {HARD_DEV_MODE}."
        ),
    )

    # -- Standard lmms_eval args --
    parser.add_argument("--model", type=str, default="hf")
    parser.add_argument("--model_args", type=str, default="")
    parser.add_argument("--tasks", type=str, default=None)
    parser.add_argument("--num_fewshot", type=int, default=None)
    parser.add_argument("--batch_size", type=str, default="1")
    parser.add_argument("--max_batch_size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--limit", type=float, default=None)
    parser.add_argument("--gen_kwargs", type=str, default="")
    parser.add_argument("--verbosity", type=str, default="INFO")
    parser.add_argument("--seed", type=str, default="0,1234,1234,1234")
    parser.add_argument("--log_samples", action="store_true", default=False)
    parser.add_argument("--predict_only", action="store_true", default=False)
    parser.add_argument("--include_path", type=str, default=None)
    parser.add_argument("--trust_remote_code", action="store_true")

    # -- MVBench standalone args --
    parser.add_argument(
        "--method",
        type=str,
        default=None,
        help="Method for standalone benchmarks (baseline, dycoke, trim, qwen3.5_*)",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=16,
        help="Max frames per video for mvbench_standalone",
    )

    # -- POPE standalone args --
    parser.add_argument(
        "--pope_image_folder",
        type=str,
        default="/datasets/COCO/060817/val2014",
        help="Path to COCO val2014 images for pope_standalone",
    )

    args = parser.parse_args()

    # Validate slice args: both or neither.
    if (args.slice_id is None) != (args.num_slices is None):
        parser.error("--slice_id and --num_slices must be provided together.")
    if args.slice_id is not None:
        if not (0 <= args.slice_id < args.num_slices):
            parser.error(
                f"--slice_id must be in [0, {args.num_slices}), got {args.slice_id}"
            )

    # Parse seed string into list of ints/Nones.
    def _parse_seed(s):
        v = s.strip().lower()
        return None if v == "none" else int(v)

    args.seed = [_parse_seed(x) for x in args.seed.split(",")]
    while len(args.seed) < 4:
        args.seed.append(1234)

    return args


def _run_mvbench(args: argparse.Namespace) -> None:
    """Run MVBench evaluation using the standalone path (official prompts/scoring)."""
    import logging

    from eval.mvbench import evaluate

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    log = logging.getLogger(__name__)

    if args.method is None:
        log.error("--method is required for mvbench_standalone")
        sys.exit(1)
    if args.output_path is None:
        log.error("--output_path is required")
        sys.exit(1)

    is_sliced = args.slice_id is not None

    results = evaluate(
        method=args.method,
        max_frames=args.max_frames,
        limit=_resolve_limit(args.limit),
        slice_id=args.slice_id,
        num_slices=args.num_slices,
    )

    out_dir = Path(args.output_path).expanduser().resolve() / "mvbench"
    out_dir.mkdir(parents=True, exist_ok=True)

    if is_sliced:
        results["slice_id"] = args.slice_id
        results["num_slices"] = args.num_slices
        out_path = out_dir / f"slice_{args.slice_id}_of_{args.num_slices}.json"
    else:
        out_path = out_dir / "results.json"

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log.info("Results saved to %s", out_path)

    # Print summary.
    subtasks = results["subtasks"]
    total_c = sum(r["correct"] for r in subtasks.values())
    total_n = sum(r["total"] for r in subtasks.values())
    avg = 100 * total_c / total_n if total_n > 0 else 0
    log.info("Average accuracy: %.1f%% (%d/%d)", avg, total_c, total_n)
    if is_sliced:
        log.info("Slice: %d/%d", args.slice_id, args.num_slices)


def _run_pope(args: argparse.Namespace) -> None:
    """Run POPE evaluation using the standalone path (TRIM's native scoring)."""
    import logging

    try:
        from eval.pope import evaluate
    except ModuleNotFoundError:
        logging.getLogger(__name__).error(
            "eval.pope is not yet implemented. "
            "pope_standalone is reserved for future use."
        )
        sys.exit(1)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    log = logging.getLogger(__name__)

    if args.method is None:
        log.error("--method is required for pope_standalone")
        sys.exit(1)
    if args.output_path is None:
        log.error("--output_path is required")
        sys.exit(1)

    is_sliced = args.slice_id is not None

    results = evaluate(
        method=args.method,
        image_folder=args.pope_image_folder,
        limit=_resolve_limit(args.limit),
        slice_id=args.slice_id,
        num_slices=args.num_slices,
    )

    out_dir = Path(args.output_path).expanduser().resolve() / "pope"
    out_dir.mkdir(parents=True, exist_ok=True)

    if is_sliced:
        results["slice_id"] = args.slice_id
        results["num_slices"] = args.num_slices
        out_path = out_dir / f"slice_{args.slice_id}_of_{args.num_slices}.json"
    else:
        out_path = out_dir / "results.json"

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    log.info("Results saved to %s", out_path)

    scores = results.get("scores", {})
    overall = scores.get("overall", {})
    log.info("POPE Avg F1: %.2f", overall.get("avg_f1", 0))
    for cat in ["random", "popular", "adversarial"]:
        cat_scores = scores.get(cat, {})
        if cat_scores:
            log.info(
                "  %s: F1=%.3f Acc=%.3f",
                cat,
                cat_scores["f1"],
                cat_scores["accuracy"],
            )
    if is_sliced:
        log.info("Slice: %d/%d", args.slice_id, args.num_slices)


def _load_doc_allowlists_from_env() -> (
    tuple[list[int] | None, dict[str, tuple[int, ...]] | None]
):
    """Load the mutually exclusive document-allowlist environment modes.

    ``STOVE_DOC_ID_ALLOWLIST`` is the legacy global list for one task.
    ``STOVE_TASK_DOC_ALLOWLIST`` is an exact leaf-task mapping and is the only
    safe form for groups whose subtasks reuse local document IDs.

    Returns:
        tuple[list[int] | None, dict[str, tuple[int, ...]] | None]: Legacy
        global IDs and task-qualified IDs, exactly one of which may be set.

    Raises:
        ValueError: Both modes are configured or the legacy file is not a list.
    """
    legacy_value: str | None = os.environ.get("STOVE_DOC_ID_ALLOWLIST")
    task_value: str | None = os.environ.get("STOVE_TASK_DOC_ALLOWLIST")
    if legacy_value and task_value:
        raise ValueError(
            "STOVE_DOC_ID_ALLOWLIST and STOVE_TASK_DOC_ALLOWLIST are mutually "
            "exclusive"
        )

    legacy_ids: list[int] | None = None
    task_allowlists: dict[str, tuple[int, ...]] | None = None
    if legacy_value:
        legacy_path: Path = Path(legacy_value)
        if legacy_path.is_file():
            raw_ids: object = json.loads(legacy_path.read_text(encoding="utf-8"))
            if not isinstance(raw_ids, list):
                raise ValueError("STOVE_DOC_ID_ALLOWLIST JSON must be a list")
            legacy_ids = [int(doc_id) for doc_id in raw_ids]
        else:
            legacy_ids = [
                int(doc_id) for doc_id in legacy_value.split(",") if doc_id.strip()
            ]
    elif task_value:
        task_allowlists = load_task_allowlists(task_value)

    return legacy_ids, task_allowlists


def _validate_task_allowlist_coverage(
    task_names: Iterable[str],
    task_allowlists: Mapping[str, tuple[int, ...]],
) -> None:
    """Require every requested task to have an exact allowlist entry.

    This rejects group aliases before lmms-eval loads a model; callers must
    pass the concrete leaf names recorded by the manifest.

    Args:
        task_names (Iterable[str]): Tasks resolved from the command line.
        task_allowlists (Mapping[str, tuple[int, ...]]): Exact leaf mapping.

    Returns:
        None.

    Raises:
        ValueError: A resolved task has no exact allowlist entry.
    """
    missing: list[str] = sorted(set(task_names) - set(task_allowlists))
    if missing:
        raise ValueError(
            "Task-qualified allowlist requires concrete leaf task names; "
            f"missing exact entries for: {', '.join(missing)}"
        )


def _hard_dev_metadata(plan: HardDevPlan) -> dict[str, Any]:
    """Return the portable development-only provenance saved with results."""
    return {
        "mode": plan.mode,
        "dataset": plan.dataset,
        "num_slices": plan.num_slices,
        "slice_id": plan.slice_id,
        "rows": plan.row_count,
        "visual_tokens": plan.visual_tokens,
        "plan_sha256": plan.artifact_sha256,
        "development_only": True,
    }


def _validate_hard_dev_samples(
    plan: HardDevPlan, samples: Mapping[str, list[dict[str, Any]]]
) -> None:
    """Fail unless inference produced exactly the rows in the frozen plan."""
    expected_tasks = set(plan.doc_ids_by_task)
    if set(samples) != expected_tasks:
        raise RuntimeError(
            "hard-dev result tasks do not match the plan: "
            f"expected {sorted(expected_tasks)}, got {sorted(samples)}"
        )
    for task_name, expected_ids in plan.doc_ids_by_task.items():
        try:
            observed_ids = [int(sample["doc_id"]) for sample in samples[task_name]]
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError(
                f"hard-dev result for {task_name} has an invalid document ID"
            ) from error
        if len(observed_ids) != len(set(observed_ids)):
            raise RuntimeError(f"hard-dev result for {task_name} has duplicate rows")
        if set(observed_ids) != set(expected_ids):
            missing = sorted(set(expected_ids) - set(observed_ids))[:8]
            extra = sorted(set(observed_ids) - set(expected_ids))[:8]
            raise RuntimeError(
                f"hard-dev result for {task_name} does not match the plan; "
                f"missing={missing}, extra={extra}"
            )


def run(args: argparse.Namespace) -> None:
    hard_dev_mode: str | None = getattr(args, "hard_dev", None)
    if hard_dev_mode is not None and args.tasks in {
        "mvbench_standalone",
        "pope_standalone",
    }:
        raise ValueError("--hard_dev is supported only by native lmms-eval tasks")

    # -- Standalone benchmark paths --
    if args.tasks == "mvbench_standalone":
        _run_mvbench(args)
        return
    if args.tasks == "pope_standalone":
        _run_pope(args)
        return

    # Deferred imports: lmms_eval pulls in HuggingFace `datasets` which
    # gets shadowed by the project's datasets/ directory when running
    # from the project root.  On compute nodes / SLURM jobs this is not
    # an issue.
    from lmms_eval import evaluator, utils
    from lmms_eval.evaluator import request_caching_arg_to_dict
    from lmms_eval.tasks import TaskManager
    from lmms_eval.utils import make_table
    from loguru import logger as eval_logger

    # Register custom models into lmms_eval's AVAILABLE_MODELS.
    from eval.models import register_custom_models

    register_custom_models()

    eval_logger.remove()
    eval_logger.add(sys.stderr, colorize=True, level=args.verbosity)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if args.tasks is None:
        eval_logger.error("--tasks is required.")
        sys.exit(1)

    if args.output_path is None:
        eval_logger.error("--output_path is required.")
        sys.exit(1)

    # -- Install slice / allowlist filter --
    # The task-qualified form uses exact concrete leaf names. It deliberately
    # does not reinterpret group aliases; callers pass the manifest's leaves.
    is_sliced: bool = args.slice_id is not None
    original_utils_create_iterator: Callable[..., Iterator[Any]] = utils.create_iterator
    original_evaluator_create_iterator: Callable[..., Iterator[Any]] = (
        evaluator.create_iterator
    )
    allow_ids: list[int] | None
    task_allowlists: dict[str, tuple[int, ...]] | None
    allow_ids, task_allowlists = _load_doc_allowlists_from_env()
    hard_dev_plan: HardDevPlan | None = None
    if hard_dev_mode is not None:
        if allow_ids is not None or task_allowlists is not None:
            raise ValueError("--hard_dev cannot be combined with a document allowlist")
        if args.total_samples is not None or args.limit is not None:
            raise ValueError("--hard_dev cannot be combined with sampling or --limit")
        hard_dev_plan = load_hard_dev_plan(
            hard_dev_mode,
            args.tasks,
            num_slices=args.num_slices or 16,
            slice_id=args.slice_id,
        )
    if allow_ids is not None:
        eval_logger.info(f"Global doc-id allowlist active: {len(allow_ids)} ids")
    if task_allowlists is not None:
        qualified_count: int = sum(len(ids) for ids in task_allowlists.values())
        eval_logger.info(
            f"Task-qualified allowlist active: {qualified_count} ids across "
            f"{len(task_allowlists)} leaf tasks"
        )
    if hard_dev_plan is not None:
        eval_logger.info(
            f"Hard-dev {hard_dev_plan.mode}: {hard_dev_plan.dataset}, "
            f"plan={hard_dev_plan.num_slices}, rows={hard_dev_plan.row_count}, "
            f"visual_tokens={hard_dev_plan.visual_tokens}"
        )
    iterator_is_patched: bool = (
        is_sliced
        or allow_ids is not None
        or task_allowlists is not None
        or hard_dev_plan is not None
    )
    if iterator_is_patched:
        if is_sliced:
            eval_logger.info(f"Slicing: slice {args.slice_id} of {args.num_slices}")
        if args.total_samples is not None:
            eval_logger.info(
                f"Total samples: {args.total_samples} (seed={args.seed[0]})"
            )
        patched = _make_sliced_create_iterator(
            None if hard_dev_plan is not None else args.slice_id,
            None if hard_dev_plan is not None else args.num_slices,
            total_samples=args.total_samples,
            sample_seed=args.seed[0] if args.seed[0] is not None else 0,
            allow_ids=allow_ids,
            task_allowlists=task_allowlists,
            task_doc_order=(
                hard_dev_plan.doc_ids_by_task if hard_dev_plan is not None else None
            ),
        )
        utils.create_iterator = patched
        # evaluator.py imports create_iterator by name — patch that too
        evaluator.create_iterator = patched

    try:
        # -- Resolve tasks --
        task_manager = TaskManager(
            args.verbosity, include_path=args.include_path, model_name=args.model
        )
        if hard_dev_plan is not None:
            task_names = [hard_dev_plan.task]
            task_specs = evaluation_task_specs(hard_dev_plan)
            if task_manager.match_tasks(task_names) != task_names:
                raise ValueError(f"hard-dev task is unavailable: {hard_dev_plan.task}")
        else:
            task_list = args.tasks.split(",")
            task_names = task_manager.match_tasks(task_list)
            missing = [t for t in task_list if t not in task_names]
            if missing:
                eval_logger.error(f"Tasks not found: {', '.join(missing)}")
                sys.exit(1)
            task_specs = task_names
        if task_allowlists is not None:
            _validate_task_allowlist_coverage(task_names, task_allowlists)
        eval_logger.info(f"Tasks: {task_names}")

        # -- Build output directory --
        out_dir = _build_output_dir(
            args.output_path, task_names, args.model, args.model_args
        )
        if hard_dev_plan is not None:
            out_dir /= f"hard_dev_{hard_dev_plan.mode}_s{hard_dev_plan.num_slices}"
        out_dir.mkdir(parents=True, exist_ok=True)

        # -- Parse cache args --
        request_caching_args = request_caching_arg_to_dict(cache_requests="")

        # -- Run evaluation --
        # Always log samples so we have per-doc results for consolidation.
        task_context: AbstractContextManager[None] = (
            track_active_lmms_task()
            if task_allowlists is not None or hard_dev_plan is not None
            else nullcontext()
        )
        with task_context:
            results = evaluator.simple_evaluate(
                model=args.model,
                model_args=args.model_args,
                tasks=task_specs,
                num_fewshot=args.num_fewshot,
                batch_size=args.batch_size,
                max_batch_size=args.max_batch_size,
                device=args.device,
                limit=args.limit,
                log_samples=True,
                # simple_evaluate takes gen_kwargs as a raw string and parses it
                # internally via simple_parse_args_string (lmms_eval convention),
                # so pass the CLI string straight through.
                gen_kwargs=args.gen_kwargs if args.gen_kwargs else None,
                task_manager=task_manager,
                verbosity=args.verbosity,
                predict_only=args.predict_only,
                random_seed=args.seed[0],
                numpy_random_seed=args.seed[1],
                torch_random_seed=args.seed[2],
                fewshot_random_seed=args.seed[3],
                cli_args=args,
                **request_caching_args,
            )
    finally:
        # Restore original create_iterator.
        if iterator_is_patched:
            utils.create_iterator = original_utils_create_iterator
            evaluator.create_iterator = original_evaluator_create_iterator

    if results is None:
        eval_logger.info("Non-main rank; exiting.")
        return

    # -- Save results --
    samples = results.pop("samples", {})
    if hard_dev_plan is not None:
        _validate_hard_dev_samples(hard_dev_plan, samples)
        hard_dev_metadata = _hard_dev_metadata(hard_dev_plan)
        config = results.setdefault("config", {})
        if not isinstance(config, dict):
            raise RuntimeError("lmms-eval returned a non-object result config")
        config["hard_dev"] = hard_dev_metadata
        sample_counts = results.setdefault("n-samples", {})
        if not isinstance(sample_counts, dict):
            raise RuntimeError("lmms-eval returned invalid n-samples metadata")
        for task_name, doc_ids in hard_dev_plan.doc_ids_by_task.items():
            task_counts = sample_counts.setdefault(task_name, {})
            if not isinstance(task_counts, dict):
                raise RuntimeError(f"invalid n-samples metadata for {task_name}")
            task_counts["effective"] = len(doc_ids)

    if is_sliced:
        # Extract aggregation function references so consolidation can
        # import them directly without re-instantiating tasks (which
        # triggers HF dataset downloads).
        from lmms_eval.evaluator_utils import get_task_list
        from lmms_eval.tasks import get_task_dict

        agg_meta = {}
        for tn in samples.keys():
            try:
                td = get_task_dict([tn], task_manager)
                et = get_task_list(td)
                if et:
                    task = et[0].task
                    if task is None:
                        continue
                    agg_meta[tn] = {}
                    for metric, fn in task.aggregation().items():
                        module = fn.__module__
                        # lmms-eval loads task utils via relative imports,
                        # so fn.__module__ may be just "utils". Resolve to
                        # a full module path from the function's file location.
                        if module == "utils" or "." not in module:
                            import inspect

                            fn_file = inspect.getfile(fn)
                            # Convert .../lmms_eval/tasks/videomme/utils.py
                            # → lmms_eval.tasks.videomme.utils
                            if "lmms_eval" in fn_file:
                                rel = fn_file[fn_file.index("lmms_eval") :]
                                module = rel.replace("/", ".").removesuffix(".py")
                        agg_meta[tn][metric] = {
                            "module": module,
                            "qualname": fn.__qualname__,
                        }
            except Exception as e:
                eval_logger.warning(
                    f"Could not extract aggregation metadata for {tn}: {e}"
                )

        # Save slice-level output: per-sample logs only (metrics are
        # re-aggregated during consolidation).
        for task_name, task_samples in samples.items():
            slice_data = {
                "slice_id": args.slice_id,
                "num_slices": args.num_slices,
                "model": args.model,
                "model_args": args.model_args,
                "task": task_name,
                "config": results.get("config", {}),
                "configs": results.get("configs", {}),
                "versions": results.get("versions", {}),
                "n-shot": results.get("n-shot", {}),
                "higher_is_better": results.get("higher_is_better", {}),
                "aggregation_fns": agg_meta.get(task_name, {}),
                "n-samples": results.get("n-samples", {}),
                "logs": sorted(task_samples, key=lambda x: x["doc_id"]),
            }
            if hard_dev_plan is not None:
                expected_slices = hard_dev_plan.task_slice_ids.get(task_name)
                if expected_slices is None:
                    raise RuntimeError(
                        f"hard-dev plan has no coverage metadata for {task_name}"
                    )
                slice_data.update(
                    {
                        "hard_dev": hard_dev_plan.mode,
                        "hard_dev_dataset": hard_dev_plan.dataset,
                        "hard_dev_plan_sha256": hard_dev_plan.artifact_sha256,
                        "hard_dev_expected_slice_ids": list(expected_slices),
                        "development_only": True,
                        "hard_dev_metadata": hard_dev_metadata,
                    }
                )
            filename = (
                out_dir
                / f"{task_name}_{_slice_filename(args.slice_id, args.num_slices)}"
            )
            filename.write_text(
                json.dumps(
                    slice_data,
                    indent=4,
                    default=_handle_non_serializable,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            # Normalize the logged path: on some compute nodes the
            # cluster bind-mounts shared Lustre under both /datasets/...
            # and /lustre-storage/datasets/... .  Path.resolve() can pick
            # the latter (node-local-looking) alias, which is confusing
            # in logs since the actual file IS on shared Lustre.  Strip
            # the alias prefix so logs always show the canonical path.
            display_path = str(filename)
            if display_path.startswith("/lustre-storage/datasets/"):
                display_path = display_path.replace(
                    "/lustre-storage/datasets/",
                    "/datasets/",
                    1,
                )
            eval_logger.info(f"Saved slice results to {display_path}")
    else:
        # No slicing — save in standard lmms_eval format.
        result_file = out_dir / "results.json"
        result_file.write_text(
            json.dumps(results, indent=4, default=_handle_non_serializable),
            encoding="utf-8",
        )
        for task_name, task_samples in samples.items():
            sample_file = out_dir / f"{task_name}.json"
            data = {
                "args": {k: v for k, v in vars(args).items() if k != "seed"},
                "model_configs": results.get("configs", {}).get(task_name, {}),
                "logs": sorted(task_samples, key=lambda x: x["doc_id"]),
            }
            if hard_dev_plan is not None:
                data["hard_dev"] = hard_dev_metadata
            sample_file.write_text(
                json.dumps(
                    data, indent=4, default=_handle_non_serializable, ensure_ascii=False
                ),
                encoding="utf-8",
            )
        eval_logger.info(f"Saved results to {out_dir}")

    # Print summary table.
    print(f"\n{args.model} ({args.model_args})")
    print(
        f"limit: {args.limit}, num_fewshot: {args.num_fewshot}, batch_size:"
        f" {args.batch_size}"
    )
    if is_sliced:
        print(f"slice: {args.slice_id}/{args.num_slices}")
    print(make_table(results))


if __name__ == "__main__":
    run(parse_args())
