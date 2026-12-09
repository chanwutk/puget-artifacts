# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Load the M3.3 **v3** sweep into flat rows for the report notebooks.

A sibling of :mod:`m33v2_load`, not a revision of it -- v2 stays frozen so
``REPORTv2`` and the v2 charts keep rendering.

What v3 changes, and why this file is much shorter than v2's
------------------------------------------------------------
**MVBench is native.** v2 had to reach into a *different experiment*
(``M3.3.1_vista_llm``) for its MVBench panel, at a different frame contract
(64) and a different slice count (8), under entirely different cell names. That
cost v2 roughly a third of its length: ``classify_m331``, ``M331_SUFFIX_MEANING``,
``M331_VARIANT``, ``NVILA_MVBENCH_RUNGS``, ``MVBENCH_VANILLA_SRC``,
``MVBENCH_VISTA_DENSE_CELL``, a second fingerprint, a second results walker and
a whole parallel ``MVBenchCell`` summarisation path. In v3 MVBench is the fourth
task of the same sweep with the same 32 cells and the same 16 slices, so **all
of that is deleted** rather than ported.

The generic machinery (cache, fingerprinting, timing parsing, scoring, and the
four per-arm axis formulas) is **imported from** :mod:`m33v2_load` rather than
copied. Those parts are unchanged in v3 -- verified against the v3 smoke
timings -- and duplicating ~1,500 lines would guarantee the two drift.

Traps this file exists to not re-step in
----------------------------------------
* **NVILA emits no timings JSONL**; its per-document numbers come from
  ``Timing [doc_id=...]`` log lines. In v3 those logs come in TWO shapes,
  because most cells were repacked mid-sweep:

  - unpacked: ``<label>_<jid>_<arr>.out`` (stdout and stderr both land there)
  - packed:   ``<label>_s<slice>_<jid>.out`` **and** ``.err``

  and lmms-eval binds loguru to **stderr**, so for a packed cell the Timing
  lines are in the ``.err``. Globbing only ``.out`` with v2's pattern finds
  nothing for a packed NVILA cell and silently drops that arm's entire axis --
  a zero-row result that looks like "no data" rather than an error. See
  :func:`_nvila_kv_by_doc_v3`.
* **MVBench ``doc_id`` is only unique within a subtask.** The group writes 20
  result files per slice and the ids restart in each, so a row keyed on
  ``(task, doc_id)`` collides 20 ways. :class:`Row` therefore carries
  ``subtask``.
* **Two blank populations are expected and must not be read as failures** --
  see :data:`STRUCTURAL_BLANKS`.
* **Vista cannot run HLVid at this geometry** (~80% blank, host-ViT CUDA OOM) and is
  excluded by :data:`BROKEN_CELLS` rather than silently averaged in.

Usage::

    from m33v3_load import load_rows, STRUCTURAL_BLANKS
    rows, notes = load_rows()
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, NamedTuple, Optional

_HERE: Path = Path(__file__).resolve().parent
import sys  # noqa: E402

sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parents[1]))

# Generic machinery, unchanged in v3. Imported, not copied: v2 is frozen, and a
# second copy of the axis formulas is exactly how an axis and its bands drift.
from m33v2_load import (  # noqa: E402
    _cache_load,
    _cache_note,
    _cache_store,
    _decode_str_column,
    _encode_str_column,
    _Scan,
    _timings_by_doc,
    _timings_by_task_doc,
    BAND_COLORS,
    BAND_ORDER,
    band_values,
    CellBands,
    dense_axis,
    EXPR,
    Fingerprint,
    multires_axis,
    nvila_axis,
    parse_nvila_log,
    score_record,
    vista_axis,
)

# ---------------------------------------------------------------------------
# The v3 sweep
# ---------------------------------------------------------------------------

OUT_TAG: str = "v3"
# Additional results tags folded in beside the published v3 tree. Arms added
# after v3 drained live in their own tag so they cannot corrupt the published
# sweep's skip-guard, but they still belong on the same tradeoff axes -- so the
# loader reads them here rather than anything being copied into ``v3``. A tag
# that does not exist is skipped, so this list is safe to carry ahead of a run.
EXTRA_TAGS: tuple[str, ...] = ("v3prethr",)

# All four benchmarks in ONE sweep, at one contract, with one slice count.
TASKS: tuple[str, ...] = (
    "videomme",
    "longvideobench_val_v",
    "hlvid",
    "mvbench",
)

NUM_SLICES: int = 16

# Job ids below this belong to the v2 sweep, whose NVILA logs share the same
# filename prefix in the flat log directory but ran a different ladder at 256
# frames. v3's earliest array is 1714366 (the wave-1 fire).
V3_MIN_JOBID: int = 1714000

# MVBench is a GROUP of 20 subtasks; each writes its own result file per slice.
MVBENCH_SUBTASKS: int = 20


class StructuralBlank(NamedTuple):
    """A blank population that is a data/policy limit, not a model failure.

    Scoped by SYSTEM and by DOC IDS, not by subtask alone. An earlier version
    keyed on the subtask only, and that silently reclassified **86 genuine
    sporadic failures across 73 distinct doc_ids** in the pruned Qwen arms as
    "expected" -- hiding them from the unexpected-blank column that exists to
    surface exactly that. The structural population in
    ``mvbench_action_antonym`` is AutoGaze-only and is four specific documents;
    every other blank in that subtask is a real failure.

    Attributes:
        reason (str): Why these documents cannot be answered.
        systems (Optional[frozenset[str]]): Families affected; ``None`` means
            every system.
        doc_ids (Optional[frozenset[int]]): Specific documents; ``None`` means
            the whole subtask.
    """

    reason: str
    systems: Optional[frozenset[str]]
    doc_ids: Optional[frozenset[int]]


# Excluded from accuracy and reported separately, because counting them as
# wrong penalises whichever arm happens to be measured on them.
#
# * ``mvbench_fine_grained_pose`` -- EVERY system, WHOLE subtask. Its NTU RGB+D
#   videos are not on disk (licence-gated, obtained by separate application),
#   so all 200 docs/cell blank for everyone. Verified: 100% blank in all 32
#   cells. Consequence the report must state: v3's MVBench is a 19-subtask
#   score and is NOT comparable to published 20-subtask numbers, including the
#   ``Reported AutoGaze`` 69.7 reference line.
# * ``mvbench_action_antonym`` -- AutoGaze ONLY, and only doc_ids
#   {36, 81, 105, 148}. Those clips hold too few frames to fill NVILA's
#   mandatory 16-frame temporal block, so no legal frame count exists for them
#   under that policy; deterministic and identical across every TLR rung.
#   (It is four documents.)
STRUCTURAL_BLANKS: dict[str, StructuralBlank] = {
    "mvbench_fine_grained_pose": StructuralBlank(
        reason="NTU RGB+D videos absent (licence-gated)",
        systems=None,
        doc_ids=None,
    ),
    "mvbench_action_antonym": StructuralBlank(
        reason="clips too short to fill NVILA's 16-frame block",
        systems=frozenset({"nvila"}),
        doc_ids=frozenset({36, 81, 105, 148}),
    ),
}


def is_structural_blank(subtask: str, system: str, doc_id: int) -> bool:
    """Whether a blank at this (subtask, system, doc) is a known data limit.

    Args:
        subtask (str): The subtask that produced the document.
        system (str): Family from :func:`classify`.
        doc_id (int): Document id within the subtask.

    Returns:
        bool: True when the blank is structural and must be excluded from
        accuracy rather than counted as a wrong answer.
    """
    spec = STRUCTURAL_BLANKS.get(subtask)
    if spec is None:
        return False
    if spec.systems is not None and system not in spec.systems:
        return False
    if spec.doc_ids is not None and doc_id not in spec.doc_ids:
        return False
    return True


# Cells whose results are not usable. Vista's pruning happens AFTER the vision
# tower, so on HLVid (~300 frames x 3,600 merged tokens) the host Qwen ViT OOMs
# before any pruning can help -- ~80% blank at every retention ratio, and the
# wave-2 twins were cancelled once the failure was understood. Kept as a named
# constant rather than a filter buried in a query, because "Vista cannot run
# HLVid at this geometry" is a FINDING and the report has to state it.
BROKEN_CELLS: frozenset[tuple[str, str]] = frozenset(
    {
        ("vista_k0p1", "hlvid"),
        ("vista_k0p15", "hlvid"),
        ("vista_k0p2", "hlvid"),
    }
)

# AutoGaze host-to-device cost, per frame-tile, in ms.
#
# Fitted by least squares through the origin over 21 measurements spanning
# 64 to 8,064 frame-tiles -- a 126x range -- from all four corpora
# (``probe_h2d_v3.py``). Mean |residual| 1.17%, worst 4.25% (at the smallest
# point, where 4.25% is 0.7 ms). Implied bandwidth 9.37 GB/s, and the bytes
# moved are ``frames x tiles x 2.41 MB`` to three digits.
#
# PER DOCUMENT rather than a per-benchmark constant, because the within-corpus
# spread is larger than the between-corpus one: LongVideoBench runs 99.9 ->
# 790.6 ms (short clips hit the 64-frame floor, long ones the 512 cap) and
# MVBench 16.8 -> 249.7 ms (1 to 15 tiles). A constant is wrong for half of
# each corpus, and wrong in a way that CORRELATES WITH CLIP LENGTH -- which is
# what the accuracy axis varies over, so the error would not average out.
#
# An earlier note called this term "1.8-1.9x worse than linear". That anchored
# on a DERIVED 53.4 ms at 64 frames implying about half the bytes actually
# observed; against measurements the relationship is linear.
H2D_MS_PER_FRAME_TILE: float = 0.257333

# Which doc field names the video, per task. Checked against real result JSONs:
# VideoMME carries a bare id, the others a filename.
DOC_VIDEO_KEY: dict[str, str] = {
    "videomme": "videoID",
    "longvideobench_val_v": "video_path",
    "hlvid": "video_path",
    "mvbench": "video",
}

# Built by ``build_h2d_geometry.py`` (metadata only, no GPU).
H2D_GEOMETRY_NAME: str = "_h2d_geometry_v3.json"


def load_h2d_geometry() -> dict[str, dict[str, list[int]]]:
    """Per-video ``[frames, tiles]``, keyed by task then by the doc's video id.

    Returns:
        dict[str, dict[str, list[int]]]: Empty when the table has not been
        built, which makes the AutoGaze axis absent rather than guessed.
    """
    from stove.paths import results_dir

    path: Path = results_dir(EXPR) / H2D_GEOMETRY_NAME
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def h2d_for_doc(
    task: str, rec: dict[str, Any], geom: dict[str, dict[str, list[int]]]
) -> Optional[float]:
    """AutoGaze H2D for one document, from that document's own geometry.

    Args:
        task (str): lmms-eval task name.
        rec (dict[str, Any]): One entry from the result JSON's ``logs``.
        geom (dict[str, dict[str, list[int]]]): :func:`load_h2d_geometry`.

    Returns:
        float | None: Milliseconds, or None when the video is not in the table
        -- the caller then omits this row's axis rather than substituting a
        corpus average, which would be wrong by up to an order of magnitude.
    """
    field: Optional[str] = DOC_VIDEO_KEY.get(task)
    if field is None:
        return None
    key = (rec.get("doc") or {}).get(field)
    if key is None:
        return None
    entry = geom.get(task, {}).get(str(key))
    if not entry or len(entry) != 2:
        return None
    frames, tiles = entry
    return float(frames) * float(tiles) * H2D_MS_PER_FRAME_TILE


class Row(NamedTuple):
    """One document's contribution to the frontier.

    Attributes:
        cell (str): Results-directory cell label, e.g. ``ours_rl_k0p3``.
        system (str): Coarse family -- see :func:`classify`.
        task (str): lmms-eval task name.
        subtask (str): For MVBench, the subtask that produced this document
            (``mvbench_action_count``); equal to ``task`` elsewhere. Load-bearing:
            MVBench ``doc_id`` restarts in each of the 20 subtask files, so
            ``(task, doc_id)`` alone collides 20 ways.
        doc_id (int): Document id within ``subtask``.
        slice_id (int): Which of :data:`NUM_SLICES` produced it.
        correct (int | None): 1/0, or ``None`` when the answer was blank -- an
            error, not a wrong answer, so it is excluded from accuracy.
        blank (int): 1 when the response was empty or whitespace.
        expected_blank (int): 1 when this blank is structural
            (:data:`STRUCTURAL_BLANKS`) rather than a fault.
        axis_ms (float | None): Post-upload TTFT, or ``None`` on an errored row.
    """

    cell: str
    system: str
    task: str
    subtask: str
    doc_id: int
    slice_id: int
    correct: Optional[int]
    blank: int
    expected_blank: int
    axis_ms: Optional[float]


def classify(cell: str) -> str:
    """Map a v3 cell label to its system family.

    v3's ``ours`` side has three distinct arms where v2 had two, because the
    fixed-k ladder now runs TWICE on one architecture -- once on the pre-RL v13
    scorer and once on ``asmthsw_pv13_e019`` -- which is the headline A/B. They
    must not collapse into one ``ours_fixedk`` family.

    Args:
        cell (str): Results-directory cell label.

    Returns:
        str: ``ours_dense`` / ``ours_pre`` / ``ours_rl`` / ``ours_prethr`` /
        ``ours_trained`` / ``vista`` / ``nvila`` / ``unknown``.
    """
    if cell == "ours_dense":
        return "ours_dense"
    if cell.startswith("ours_pre_k"):
        return "ours_pre"
    if cell.startswith("ours_rl_k"):
        return "ours_rl"
    if cell.startswith("ours_prethr_"):
        return "ours_prethr"
    if cell.startswith("v6_"):
        return "ours_trained"
    if cell.startswith("vista_"):
        return "vista"
    if cell.startswith("nvila_"):
        return "nvila"
    return "unknown"


def results_root() -> Path:
    """Root of the v3 results tree.

    Returns:
        Path: ``$STOVE_ARTIFACTS/M3.3_benchmarks/results/v3``.
    """
    from stove.paths import results_dir

    return results_dir(EXPR) / OUT_TAG


def results_roots() -> list[Path]:
    """Every results tree the rows are built from, published tree first.

    Returns:
        list[Path]: ``v3`` plus each existing tag in :data:`EXTRA_TAGS`.
    """
    from stove.paths import results_dir

    roots: list[Path] = [results_root()]
    roots += [p for tag in EXTRA_TAGS if (p := results_dir(EXPR) / tag).is_dir()]
    return roots


def _nvila_kv_by_doc_v3(cell: str, task: str) -> dict[int, dict[str, float]]:
    """Parse AutoGaze's per-document timing keys from v3's logs.

    Handles BOTH log shapes, which is the whole reason this cannot reuse v2's
    version. Most v3 cells were repacked mid-sweep, so a single cell may have
    logs from either shape:

    * unpacked ``<label>_<jid>_<arr>.out`` -- sbatch pointed ``--output`` and
      ``--error`` at the same file, so Timing lines are in the ``.out``.
    * packed ``<label>_s<slice>_<jid>.out`` / ``.err`` -- the pack redirects
      each slice separately, and lmms-eval binds loguru to **stderr**, so the
      Timing lines land in the ``.err``.

    Both extensions are therefore scanned. Globbing only ``.out`` returns an
    empty dict for a packed cell, which the caller cannot distinguish from
    "this cell has no timings" -- the whole AutoGaze arm would lose its axis
    with no error raised.

    A requeued attempt appends to its own file, so the highest job id per
    (shape, index) wins.

    Args:
        cell (str): AutoGaze cell label, e.g. ``nvila_g1_tlr0p6``.
        task (str): lmms-eval task name.

    Returns:
        dict[int, dict[str, float]]: ``doc_id -> parsed Timing keys``.
    """
    from stove.paths import logs_dir

    ldir: Path = logs_dir(EXPR)
    if not ldir.exists():
        return {}
    stem: str = f"{cell}__{task}"
    # key -> (jid, path). The key includes the EXTENSION as well as the slice.
    #
    # Without the extension a packed slice's ``.out`` and ``.err`` collide on
    # one key at the SAME job id, so the `jid > prev` tie-break keeps whichever
    # was globbed first -- the empty ``.out`` -- and silently discards the
    # ``.err`` that actually holds the Timing lines. That yields {} for the
    # whole cell, which reads downstream as "no data" rather than as an error.
    # Both files are parsed and merged instead; a document appears in only one
    # of them, and the jid tie-break still supersedes a requeued attempt within
    # each (slice, extension).
    best: dict[str, tuple[int, Path]] = {}
    for ext in (".out", ".err"):
        for p in ldir.glob(f"{stem}_*{ext}"):
            name: str = p.name[: -len(ext)]
            rest: str = name[len(stem) + 1 :] if name.startswith(stem + "_") else ""
            m_packed = re.fullmatch(r"s(\d+)_(\d+)", rest)
            m_plain = re.fullmatch(r"(\d+)_(\d+)", rest)
            if m_packed:
                key, jid = f"s{m_packed.group(1)}{ext}", int(m_packed.group(2))
            elif m_plain:
                key, jid = f"a{m_plain.group(2)}{ext}", int(m_plain.group(1))
            else:
                continue
            if jid < V3_MIN_JOBID:
                continue  # v2 sweep, same prefix, different ladder
            prev = best.get(key)
            if prev is None or jid > prev[0]:
                best[key] = (jid, p)
    out: dict[int, dict[str, float]] = {}
    for _jid, path in best.values():
        rows, _errs = parse_nvila_log(
            path.read_text(encoding="utf-8", errors="replace")
        )
        for doc_id, kv in rows:
            out[doc_id] = kv
    return out


def _newest_results(
    tdir: Path, task: str, cell: str, notes: list[str]
) -> dict[tuple[str, int], Path]:
    """Newest result file per (subtask, slice), across every config directory.

    lmms-eval names the config directory from the model args, so any change
    forks a new one beside the old and a re-run leaves superseded results in
    place. Reading whichever ``iterdir()`` yields first has produced wrong
    answers here before -- a superseded Vista HLVid directory of OOMed blanks
    once inflated a blank count by 3x. So collect across ALL config dirs and
    keep the newest file per key.

    The key includes the SUBTASK because MVBench writes 20 files per slice.

    Args:
        tdir (Path): The ``<cell>/<task>`` directory.
        task (str): lmms-eval task name, which prefixes the result filenames.
        cell (str): Cell label, for the note.
        notes (list[str]): Appended to when more than one config dir is present.

    Returns:
        dict[tuple[str, int], Path]: ``(subtask, slice_id) -> result file``.
    """
    cfg_dirs: list[Path] = [
        p for p in tdir.iterdir() if p.is_dir() and p.name != "timings"
    ]
    if not cfg_dirs:
        return {}
    newest: dict[tuple[str, int], Path] = {}
    pat = re.compile(rf"^({re.escape(task)}.*)_slice_(\d+)_of_{NUM_SLICES}\.json$")
    for cfg in cfg_dirs:
        for res in cfg.glob(f"{task}*_slice_*_of_{NUM_SLICES}.json"):
            m = pat.match(res.name)
            if not m:
                continue
            key = (m.group(1), int(m.group(2)))
            prev = newest.get(key)
            if prev is None or res.stat().st_mtime > prev.stat().st_mtime:
                newest[key] = res
    if len(cfg_dirs) > 1:
        notes.append(
            f"{cell} x {task}: {len(cfg_dirs)} config directories present (a "
            f"re-run under changed args); used the newest file for each of "
            f"{len(newest)} (subtask, slice) keys and ignored the superseded ones"
        )
    return newest


def fingerprint_v3() -> Fingerprint:
    """Fingerprint every input the v3 rows depend on.

    Covers the results tree, the AutoGaze logs (which are the ONLY record of
    its per-document timings), and this module's own stat -- so an edit to an
    axis formula or an exclusion list self-invalidates the cache rather than
    serving numbers computed under the old arithmetic.

    Returns:
        Fingerprint: Digest over all inputs.
    """
    from stove.paths import logs_dir

    scan = _Scan()
    for _root in results_roots():
        scan.walk(_root)
    # BOTH extensions. v2 fingerprinted only ``.out`` because its NVILA cells
    # were all unpacked, where sbatch pointed --output and --error at one file.
    # v3's packed cells split stderr out, and the Timing lines land in the
    # ``.err`` -- so omitting it would leave the AutoGaze arm's actual data
    # outside the fingerprint, and a log change would serve a stale cache.
    scan.walk_flat(logs_dir(EXPR), "nvila_", ".out")
    scan.walk_flat(logs_dir(EXPR), "nvila_", ".err")
    # The H2D geometry table sits at results/_h2d_geometry_v3.json -- one level
    # ABOVE results/v3, so `scan.walk(results_root())` does NOT cover it. It is
    # a real input: every AutoGaze axis is computed from it, and without this
    # line the table landing would not invalidate the cache, so a re-render
    # after the geometry job finished would keep serving axis-less AutoGaze
    # rows and look like the job had not run.
    from stove.paths import results_dir

    scan.add_file(results_dir(EXPR) / H2D_GEOMETRY_NAME)
    scan.add_file(Path(__file__).resolve())
    scan.add_file((_HERE / "m33v2_load.py").resolve())  # imported machinery
    return scan.finish()


def _timings_for_slice(
    tdir: Path, task: str, slice_id: int
) -> dict[Any, dict[str, Any]]:
    """One slice's timings, keyed so a document maps to its OWN timing.

    MVBench is a group of 20 subtasks and lmms-eval numbers documents from 0
    within EACH of them, so one slice's JSONL holds 260 rows over only 13
    distinct ``doc_id`` values. Keying on ``doc_id`` alone therefore keeps the
    LAST subtask's timing for every document and discards 95% of the file --
    and because the surviving 13 values are then replicated across all 260
    rows, the cell's runtime variance collapses and every MVBench cost looks
    artificially uniform. That is not a crash; it is a plausible wrong answer,
    and it is what made v3's MVBench axis appear degenerate.

    Every row carries its own ``task`` (the subtask), which makes the pair
    unique. Non-group tasks have one subtask and are keyed on ``doc_id`` as
    before.

    Args:
        tdir (Path): The ``<cell>/<task>`` directory.
        task (str): lmms-eval task name.
        slice_id (int): Which slice's JSONL to read.

    Returns:
        dict[Any, dict[str, Any]]: ``doc_id -> row``, or ``(subtask, doc_id)
        -> row`` for a group task.
    """
    if task == "mvbench":
        return dict(_timings_by_task_doc(tdir / "timings", slice_id, NUM_SLICES))
    return dict(_timings_by_doc(tdir / "timings", slice_id))


def _load_rows_uncached() -> tuple[list[Row], list[str]]:
    """Walk ``results/v3`` and flatten every document into a :class:`Row`.

    Returns:
        tuple[list[Row], list[str]]: ``(rows, notes)``.
    """
    roots: list[Path] = results_roots()
    geom: dict[str, dict[str, list[int]]] = load_h2d_geometry()
    rows: list[Row] = []
    notes: list[str] = []
    if not roots[0].exists():
        return rows, [f"no results at {roots[0]}"]
    if not geom:
        notes.append(
            "no H2D geometry table found; every AutoGaze axis is omitted. "
            "Run build_h2d_geometry.py."
        )

    for cell_dir in sorted(
        (p for r in roots for p in r.iterdir() if p.is_dir()), key=lambda p: p.name
    ):
        cell: str = cell_dir.name
        system: str = classify(cell)
        if system == "unknown":
            notes.append(f"{cell}: unrecognised cell label; skipped")
            continue
        for task in TASKS:
            tdir: Path = cell_dir / task
            if not tdir.is_dir():
                continue
            if (cell, task) in BROKEN_CELLS:
                notes.append(
                    f"{cell} x {task}: EXCLUDED -- host-ViT CUDA OOM, ~80% blank. "
                    "Vista prunes post-ViT, so retention_ratio cannot help; this "
                    "is a finding, not missing data."
                )
                continue
            newest = _newest_results(tdir, task, cell, notes)
            if not newest:
                continue

            nvila_kv: dict[int, dict[str, float]] = {}
            if system == "nvila":
                if not geom.get(task):
                    notes.append(
                        f"{cell} x {task}: no H2D geometry table for this task, so "
                        "the AutoGaze axis is omitted rather than guessed. Run "
                        "build_h2d_geometry.py."
                    )
                else:
                    nvila_kv = _nvila_kv_by_doc_v3(cell, task)
                    if not nvila_kv:
                        notes.append(
                            f"{cell} x {task}: no AutoGaze Timing lines found in "
                            "either log shape; its axis is omitted"
                        )

            for (subtask, slice_id), res in sorted(newest.items()):
                try:
                    payload: dict[str, Any] = json.loads(
                        res.read_text(encoding="utf-8")
                    )
                except json.JSONDecodeError:
                    notes.append(
                        f"{cell} x {subtask} slice {slice_id}: unreadable JSON"
                    )
                    continue
                timings = (
                    {}
                    if system == "nvila"
                    else _timings_for_slice(tdir, task, slice_id)
                )
                for rec in payload.get("logs") or []:
                    doc_id = int(rec.get("doc_id", -1))
                    correct, blank = score_record(task, rec)
                    exp_blank = int(
                        bool(blank) and is_structural_blank(subtask, system, doc_id)
                    )
                    if system == "nvila":
                        kv = nvila_kv.get(doc_id)
                        # PER DOCUMENT: this clip's own frames x tiles, not a
                        # corpus average. Within a corpus the term spans up to
                        # 15x, correlated with clip length.
                        h2d = h2d_for_doc(task, rec, geom)
                        axis = (
                            None if kv is None or h2d is None else nvila_axis(kv, h2d)
                        )
                    else:
                        tkey = (subtask, doc_id) if task == "mvbench" else doc_id
                        t = timings.get(tkey)
                        if t is None or "error" in t:
                            axis = None
                        elif system == "ours_dense":
                            axis = dense_axis(t)
                        elif system == "vista":
                            axis = vista_axis(t)
                        else:
                            axis = multires_axis(t)
                    rows.append(
                        Row(
                            cell=cell,
                            system=system,
                            task=task,
                            subtask=subtask,
                            doc_id=doc_id,
                            slice_id=slice_id,
                            correct=correct,
                            blank=blank,
                            expected_blank=exp_blank,
                            axis_ms=axis,
                        )
                    )
    return rows, notes


_INT_FIELDS: tuple[str, ...] = ("doc_id", "slice_id", "blank", "expected_blank")


def _rows_to_payload(rows: list[Row], notes: list[str]) -> dict[str, Any]:
    """Columnarise rows for the cache.

    Args:
        rows (list[Row]): Rows to store.
        notes (list[str]): Disclosures, cached alongside so a cache hit reports
            the same caveats a cold load would.

    Returns:
        dict[str, Any]: The cache payload.
    """
    return {
        "n": len(rows),
        "notes": notes,
        "cell": _encode_str_column([r.cell for r in rows]),
        "system": _encode_str_column([r.system for r in rows]),
        "task": _encode_str_column([r.task for r in rows]),
        "subtask": _encode_str_column([r.subtask for r in rows]),
        "doc_id": [r.doc_id for r in rows],
        "slice_id": [r.slice_id for r in rows],
        "correct": [(-1 if r.correct is None else r.correct) for r in rows],
        "blank": [r.blank for r in rows],
        "expected_blank": [r.expected_blank for r in rows],
        "axis_ms": [r.axis_ms for r in rows],
    }


def _rows_from_payload(p: dict[str, Any]) -> Optional[tuple[list[Row], list[str]]]:
    """Rebuild rows from a cache payload.

    Args:
        p (dict[str, Any]): A payload written by :func:`_rows_to_payload`.

    Returns:
        tuple[list[Row], list[str]] | None: ``(rows, notes)``, or ``None`` if
        the payload is malformed -- the caller then falls back to a cold load
        rather than serving partial data.
    """
    n = int(p.get("n", -1))
    if n < 0:
        return None
    # Bound to real locals rather than indexed out of a dict-of-Optional, so
    # the None checks actually narrow for the type checker and a malformed
    # payload cannot reach the Row constructor as a silent None.
    cell = _decode_str_column(p.get("cell"), n)
    system = _decode_str_column(p.get("system"), n)
    task = _decode_str_column(p.get("task"), n)
    subtask = _decode_str_column(p.get("subtask"), n)
    if cell is None or system is None or task is None or subtask is None:
        return None

    ints: dict[str, list[int]] = {}
    for k in (*_INT_FIELDS, "correct"):
        v = p.get(k)
        if v is None or len(v) != n:
            return None
        ints[k] = v
    axis = p.get("axis_ms")
    if axis is None or len(axis) != n:
        return None

    rows = [
        Row(
            cell=cell[i],
            system=system[i],
            task=task[i],
            subtask=subtask[i],
            doc_id=ints["doc_id"][i],
            slice_id=ints["slice_id"][i],
            correct=(None if ints["correct"][i] < 0 else ints["correct"][i]),
            blank=ints["blank"][i],
            expected_blank=ints["expected_blank"][i],
            axis_ms=axis[i],
        )
        for i in range(n)
    ]
    return rows, list(p.get("notes") or [])


def load_rows(*, rebuild: bool = False) -> tuple[list[Row], list[str]]:
    """Load every v3 document as a flat :class:`Row`, via a fingerprinted cache.

    Args:
        rebuild (bool): Force a cold load and overwrite the cache entry.

    Returns:
        tuple[list[Row], list[str]]: ``(rows, notes)``. ``notes`` carries the
        loader's disclosures and should be surfaced in the report, not dropped.
    """
    fp: Fingerprint = fingerprint_v3()
    if not rebuild:
        hit = _cache_load("v3_rows", fp)
        if hit is not None:
            restored = _rows_from_payload(hit)
            if restored is not None:
                rows, notes = restored
                return rows, [*notes, _cache_note("v3_rows", hit, fp)]
    rows, notes = _load_rows_uncached()
    _cache_store("v3_rows", fp, _rows_to_payload(rows, notes))
    return rows, [*notes, _cache_note("v3_rows", None, fp)]


# ---------------------------------------------------------------------------
# Per-stage bands, for the runtime-breakdown workbench
# ---------------------------------------------------------------------------
#
# The band DEFINITIONS are imported from v2 rather than restated: `band_values`
# dispatches on the same `system` vocabulary, and its `else` branch is the
# multires arm, which is what v3's ours_pre / ours_rl / ours_trained all are.
# Restating them would let a band drift from the axis it is supposed to tile --
# the exact failure the "one parser" rule in `_nvila_kv_by_doc_v3` exists for.


class _BandAccum:
    """Running mean of one cell's bands, folded document by document.

    Aggregated during the walk rather than after it: v3 is ~265,000 documents
    and the chart needs one bar per cell, so holding per-document bands only to
    average them at the end costs memory for nothing.

    Attributes:
        docs (int): Documents contributing a full band set.
        axis_sum (float): Running sum of the axis.
        band_sum (dict[str, float]): Running sum per band name.
        resid_sum (float): Running sum of ``axis - sum(bands)``.
        max_abs_resid (float): Worst single-document ``|axis - sum(bands)|``.
        negative_docs (int): Documents where some band came out negative.
    """

    def __init__(self) -> None:
        """Start an empty accumulator.

        Returns:
            None.
        """
        self.docs: int = 0
        self.axis_sum: float = 0.0
        self.band_sum: dict[str, float] = {k: 0.0 for k in BAND_ORDER}
        self.resid_sum: float = 0.0
        self.max_abs_resid: float = 0.0
        self.negative_docs: int = 0

    def add(self, axis: float, bands: dict[str, float]) -> None:
        """Fold one document in.

        Args:
            axis (float): That document's post-upload TTFT.
            bands (dict[str, float]): Its per-stage split.

        Returns:
            None.
        """
        self.docs += 1
        self.axis_sum += axis
        for k, v in bands.items():
            self.band_sum[k] = self.band_sum.get(k, 0.0) + v
        resid = axis - sum(bands.values())
        self.resid_sum += resid
        self.max_abs_resid = max(self.max_abs_resid, abs(resid))
        if any(v < 0 for v in bands.values()):
            self.negative_docs += 1


def _load_band_cells_uncached() -> tuple[list[CellBands], list[str]]:
    """Walk ``results/v3`` and decompose every cell's axis into mean bands.

    Returns:
        tuple[list[CellBands], list[str]]: ``(cells, notes)``.
    """
    roots: list[Path] = results_roots()
    geom: dict[str, dict[str, list[int]]] = load_h2d_geometry()
    out: list[CellBands] = []
    notes: list[str] = []
    if not roots[0].exists():
        return out, [f"no results at {roots[0]}"]

    for cell_dir in sorted(
        (p for r in roots for p in r.iterdir() if p.is_dir()), key=lambda p: p.name
    ):
        cell: str = cell_dir.name
        system: str = classify(cell)
        if system == "unknown":
            continue
        for task in TASKS:
            tdir: Path = cell_dir / task
            if not tdir.is_dir() or (cell, task) in BROKEN_CELLS:
                continue
            newest = _newest_results(tdir, task, cell, [])
            if not newest:
                continue
            nvila_kv: dict[int, dict[str, float]] = (
                _nvila_kv_by_doc_v3(cell, task) if system == "nvila" else {}
            )
            acc = _BandAccum()
            for (_subtask, slice_id), res in sorted(newest.items()):
                try:
                    payload: dict[str, Any] = json.loads(
                        res.read_text(encoding="utf-8")
                    )
                except json.JSONDecodeError:
                    continue
                timings = (
                    {}
                    if system == "nvila"
                    else _timings_for_slice(tdir, task, slice_id)
                )
                for rec in payload.get("logs") or []:
                    doc_id = int(rec.get("doc_id", -1))
                    if system == "nvila":
                        t = nvila_kv.get(doc_id)
                        h2d = h2d_for_doc(task, rec, geom)
                        if t is None or h2d is None:
                            continue
                        got = band_values(system, t, h2d)
                    else:
                        tkey = (_subtask, doc_id) if task == "mvbench" else doc_id
                        t = timings.get(tkey)
                        if t is None or "error" in t:
                            continue
                        got = band_values(system, t)
                    if got is None:
                        continue
                    acc.add(got[0], got[1])
            if acc.docs == 0:
                continue
            n = float(acc.docs)
            out.append(
                CellBands(
                    cell=cell,
                    system=system,
                    task=task,
                    docs=acc.docs,
                    axis_ms=acc.axis_sum / n,
                    bands={k: v / n for k, v in acc.band_sum.items()},
                    residual_ms=acc.resid_sum / n,
                    max_abs_residual_ms=acc.max_abs_resid,
                    negative_band_docs=acc.negative_docs,
                )
            )
            if acc.negative_docs:
                notes.append(
                    f"{cell} x {task}: {acc.negative_docs}/{acc.docs} documents "
                    "produced a NEGATIVE band. On AutoGaze that is the H2D "
                    "subtraction over-charging a clip; anywhere else it is a bug."
                )
    return out, notes


def _bandcells_to_payload(cells: list[CellBands], notes: list[str]) -> dict[str, Any]:
    """Serialise band cells for the cache.

    Args:
        cells (list[CellBands]): Cells to store.
        notes (list[str]): Disclosures, cached alongside.

    Returns:
        dict[str, Any]: The cache payload.
    """
    return {
        "n": len(cells),
        "notes": notes,
        "cells": [
            {
                "cell": c.cell,
                "system": c.system,
                "task": c.task,
                "docs": c.docs,
                "axis_ms": c.axis_ms,
                "bands": c.bands,
                "residual_ms": c.residual_ms,
                "max_abs_residual_ms": c.max_abs_residual_ms,
                "negative_band_docs": c.negative_band_docs,
            }
            for c in cells
        ],
    }


def _bandcells_from_payload(
    p: dict[str, Any],
) -> Optional[tuple[list[CellBands], list[str]]]:
    """Rebuild band cells from a cache payload.

    Args:
        p (dict[str, Any]): A payload from :func:`_bandcells_to_payload`.

    Returns:
        tuple[list[CellBands], list[str]] | None: ``None`` on a malformed
        payload, so the caller falls back to a cold load rather than serving
        partial bars.
    """
    raw = p.get("cells")
    if raw is None or len(raw) != int(p.get("n", -1)):
        return None
    cells = [
        CellBands(
            cell=d["cell"],
            system=d["system"],
            task=d["task"],
            docs=int(d["docs"]),
            axis_ms=float(d["axis_ms"]),
            bands={k: float(v) for k, v in d["bands"].items()},
            residual_ms=float(d["residual_ms"]),
            max_abs_residual_ms=float(d["max_abs_residual_ms"]),
            negative_band_docs=int(d["negative_band_docs"]),
        )
        for d in raw
    ]
    return cells, list(p.get("notes") or [])


def load_band_cells(*, rebuild: bool = False) -> tuple[list[CellBands], list[str]]:
    """Mean per-stage bands for every v3 cell, via the same fingerprint cache.

    Args:
        rebuild (bool): Force a cold load and overwrite the cache entry.

    Returns:
        tuple[list[CellBands], list[str]]: ``(cells, notes)``.
    """
    fp: Fingerprint = fingerprint_v3()
    if not rebuild:
        hit = _cache_load("v3_bands", fp)
        if hit is not None:
            restored = _bandcells_from_payload(hit)
            if restored is not None:
                cells, notes = restored
                return cells, [*notes, _cache_note("v3_bands", hit, fp)]
    cells, notes = _load_band_cells_uncached()
    _cache_store("v3_bands", fp, _bandcells_to_payload(cells, notes))
    return cells, [*notes, _cache_note("v3_bands", None, fp)]
