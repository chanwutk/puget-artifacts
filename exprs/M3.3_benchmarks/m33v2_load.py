# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Load the M3.3 **v2** sweep -- and M3.3.1's MVBench sweep -- into flat rows.

Two entry points, one :class:`Row` shape:

* :func:`load_rows` -- M3.3 v2's three benchmarks at 256 frames, for ``REPORTv2``.
* :func:`load_m331_mvbench_rows` -- M3.3.1's MVBench sweep at 64 frames, so
  ``CHART_COMBINED`` can draw a fourth panel from the RESULTS rather than from
  M3.3.1's now-deleted, unfingerprinted chart snapshot. It reuses every axis
  function and the scoring rule below; only file location, cell selection and
  the timings join key differ. Its own docstring carries the MVBench-specific
  caveats.

Why this is a module and not notebook cells
-------------------------------------------
Three of the four systems need a *different* arithmetic to land on the same
runtime axis, one of them is not covered by the axis document at all, and one
emits no timings file so its numbers come out of log text. That is too much
load-bearing logic to leave inline in a notebook where it cannot be tested.

The axis (``exprs/M3.3.1_vista_llm/REPORT.md``, "How runtime is measured")
----------------------------------------------------------------------------
**Post-upload time to first token, wall clock.** Starts once the last input
pixel is GPU-resident, stops at the first generated token, counts host and
device work alike. Exactly three exclusions: decode, preprocessing, pixel
movement. Everything a method must *do* to answer is counted wherever it runs.

Per system, verified against the keys actually present in v2's output:

===================  =========================================================
arm                  x =
===================  =========================================================
ours multires        ``pack_total_ms - stage_ms - siglip2_tile_upload_ms
                     + generate_ttft_ms``
ours dense           ``generate_total_ms - answer_ms``   (see caveats)
Vista native         ``generate_ttft_ms``
NVILA-HD             ``prune_ms + compute_token_padding_ms + generate_total_ms
                     - answer_ms - encode_vision_residual_ms - h2d - 24.0``
===================  =========================================================

Comparability caveats the report must state
-------------------------------------------
* **The dense arm has no TTFT probe.** ``qwen35_4b`` never calls
  ``generate`` twice, so there is no ``generate_ttft_ms``.
  ``generate_total_ms - answer_ms`` is the closest equivalent and starts at the
  right place (``to_gpu_ms`` is a wrapper band *outside* ``generate``), but it
  keeps ``generate_residual_ms`` -- the per-iteration loop overhead summed over
  *all* iterations -- inside x. Measured at ~0.8 % of x on VideoMME: an upward
  bias unique to this arm.
* **NVILA's AutoGaze H2D is a per-config constant**, measured on each corpus's
  *heaviest* clip at 256 frames and then subtracted flat from every document.
  Short clips therefore have too much subtracted, so NVILA's number is an
  under-estimate concentrated in the low tail.
* **NVILA's log prints integer milliseconds**, so its x inherits up to ~2.5 ms
  of rounding across the five terms.
* ``prefill_ms`` means different things on different arms -- on multires it is
  *overwritten* with ``generate_ttft_ms`` -- so it is never used here.

Blank answers are not zeros
---------------------------
lmms-eval catches a per-sample exception and writes an empty response, and the
task scorers then record it as a **wrong answer** (HLVid stores
``pred='X', correct=0``). Averaging over that silently reports an OOM rate as an
accuracy. Every blank is therefore excluded from accuracy *and* counted, and
:func:`coverage_warnings` refuses any cell whose survivors are a small fraction
of its documents.

Per-stage bands
---------------
:func:`load_band_cells` (and its MVBench twin) split each cell's axis into the
disjoint stages of :data:`BAND_ORDER`. The bands are keyed by DISPLAY label and
built from each wrapper's OWN timer names -- which differ per arm, and are
nested differently per arm -- so the mapping is spelled out once in
:data:`BAND_SOURCES` and the arithmetic lives in :func:`band_values`. Every row
carries ``band residual = axis - sum(bands)`` so a wrapper that re-homes a timer
shows up as a visible gap instead of silently redistributing a bar.

Caching, and why this one cannot go stale
-----------------------------------------
Parsing is slow (~10 s for v2's 3,000 files, ~30 s for MVBench's 11,000) and
every notebook render paid it. The results are cached under ``$STOVE_ARTIFACTS``
-- **not** in the repo, because generated caches are durable artifacts rather
than source and must not enter immutable source snapshots.

The hazard is not the cost, it is the correctness. M3.3.1 once had an
unfingerprinted ``m331_charts.load_rows`` snapshot. When an NVILA arm and 54 RL
cells landed after the snapshot, downstream analysis silently kept reading the
older, smaller sweep and changed a conclusion. That cache and loader have since
been deleted; this loader still reads results directly so the omission cannot
recur. **A cache that can be stale will be stale.**

So this one is keyed on a :class:`Fingerprint` of its own inputs and rebuilds
itself the moment they move. The fingerprint is a blake2b digest over the sorted
``path|size|mtime_ns`` triple of every file the loader reads, plus this module's
own file. That is sufficient because it covers every way the inputs can change:

* a new cell / slice / log lands, or a superseded one is deleted -> the PATH SET
  changes;
* a result or timings file is rewritten (a re-run under changed args, a requeued
  array task appending to its ``.out``) -> its ``mtime_ns`` moves, and almost
  always its size too;
* the arithmetic here changes -> this module's own size/mtime move. That is in
  the digest on purpose: a hand-maintained :data:`CACHE_SCHEMA` alone relies on
  someone remembering to bump it, and forgetting is exactly the M3.3.1 failure.

It costs one ``stat`` per file and reads no file contents. Measured on the
cluster, against a full parse forced with ``STOVE_M33_CACHE=off``:

=============================  =========  ==========  ==========
loader                         parse (s)  cached (s)  fingerprint
=============================  =========  ==========  ==========
load_rows                           8.97        0.79   0.33-0.41 s
load_band_cells                     8.54        0.41   (3,146 files)
load_m331_mvbench_rows             19.61        1.04   0.54 s
summarize_m331_mvbench             19.47        0.41   (11,559 files)
load_m331_mvbench_band_cells       16.28        0.48
=============================  =========  ==========  ==========

The cached figures INCLUDE the fingerprint, which is most of what is left. The
cached and parsed outputs were compared element-by-element over all 137,760 v2
rows, 268,000 MVBench rows and every banded cell: identical.

The one change the fingerprint cannot see is a file rewritten in place to the
same byte count with
its mtime restored (``touch -t``) -- deliberate tampering, not something a sweep
landing does; nanosecond mtime granularity rules out the same-second collision.

Anything unexpected on the read side -- missing file, truncated JSON, a schema
or fingerprint mismatch, a payload whose columns disagree in length -- **rebuilds
rather than raises**, so a corrupt cache costs time and never correctness. Force
a rebuild with ``rebuild=True`` or ``STOVE_M33_CACHE=rebuild``; bypass the cache
entirely with ``STOVE_M33_CACHE=off``. Every loader appends a note saying which
path it took, so a reader sees ``cache HIT`` / ``cache MISS`` rather than having
to trust it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, NamedTuple, Optional

_HERE: Path = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))

EXPR: str = "M3.3_benchmarks"

# The three v2 benchmarks. Keys are lmms-eval task names.
TASKS: tuple[str, ...] = ("videomme", "longvideobench_val_v", "hlvid")

# Per task: where the score dict lives, and which fields hold prediction/gold.
# Names differ per task and one is misspelled upstream ("percetion") -- these
# were read off the real files, not guessed.
#
# MVBench (M3.3.1) is here too, and its pred/gold pair is a TRAP that
# :func:`score_record` sidesteps: ``pred_answer`` is the model's RAW response
# ("B. Put down the pillow.") while ``gt_answer`` is the bare letter ("B"), so
# comparing the two disagrees with the harness on 21 of every 125 documents --
# always in the direction of scoring a CORRECT answer wrong. Its dict carries
# the harness's own verdict under ``score``, which score_record prefers, so the
# two field names below are never actually reached for this task. They are kept
# so the spec has one shape for every task rather than a special case.
SCORE_SPEC: dict[str, tuple[str, str, str]] = {
    "videomme": ("videomme_percetion_score", "pred_answer", "answer"),
    "longvideobench_val_v": ("lvb_acc", "parsed_pred", "answer"),
    "hlvid": ("hlvid_accuracy", "pred", "gt"),
    "mvbench": ("mvbench_accuracy", "pred_answer", "gt_answer"),
}

# The per-document verdict fields a task scorer may ship, in preference order.
# Checked before falling back to comparing prediction against gold text, so the
# harness's own scoring is used wherever it exists rather than re-derived.
# HLVid uses ``correct``; MVBench uses ``score``; VideoMME and LongVideoBench
# ship neither (verified over their v2 result files), so adding ``score`` here
# cannot change any v2 number.
VERDICT_FIELDS: tuple[str, ...] = ("correct", "score")

# NVILA's AutoGaze H2D calibration is keyed by CORPUS, and the corpus name is
# not the task name for LongVideoBench.
TASK_TO_CORPUS: dict[str, str] = {
    "videomme": "videomme",
    "longvideobench_val_v": "longvideobench",
    "hlvid": "hlvid",
}

# NVILA's host `torch.cat` on a one-element list -- copies the whole buffer and
# computes nothing. An order-of-magnitude ESTIMATE carried over from
# M3.3.1 REPORT.md's runtime section; the only non-measured term left in any arm.
NVILA_HOST_CAT_MS: float = 24.0

# v2 jobs only. The logs directory is flat and shared with the v1 pilot, whose
# NVILA logs have the SAME filename prefix but ran 512 frames on a different
# ladder. Everything at or above this job id is v2.
V2_MIN_JOBID: int = 1695000

# ---------------------------------------------------------------------------
# MVBench, from M3.3.1
# ---------------------------------------------------------------------------
# M3.3.1 owns the fourth benchmark. Its results live in its OWN artifacts tree
# under a different sweep shape, so everything about locating a file differs
# from v2 -- but the axis arithmetic and the scoring rule are the same, and are
# reused rather than reimplemented (see :func:`load_m331_mvbench_rows`).

M331_EXPR: str = "M3.3.1_vista_llm"

# MVBench is a GROUP of 20 lmms-eval subtasks that the harness accepts as one
# task name. Every row this module emits carries ``task = "mvbench"`` so a
# consumer gets ONE panel; the subtask survives only as the join key onto the
# timings (see :func:`_timings_by_task_doc`).
#
# CONSEQUENCE, and it must not be worked around by deduplicating: lmms-eval
# numbers documents from 0 WITHIN each subtask, so ``doc_id`` repeats 20 times
# per cell. ``(cell, task, doc_id, slice_id)`` is therefore NOT unique on these
# rows, unlike v2's. Counting and averaging are unaffected; joining on doc_id
# alone would silently collapse 4,000 documents to 200.
MVBENCH_TASK: str = "mvbench"
# 8, not v2's 16. Same benchmark-sized slices, half as many of them.
MVBENCH_SLICES: int = 8
# M3.3.1's input contract, against v2's 256. Roughly 4x fewer visual tokens, so
# an absolute x is NOT comparable across the two -- only the shape of a panel is.
MVBENCH_FRAMES: int = 64

# Every variant suffix present in M3.3.1's results tree, and what it means.
# Documentation, not a filter -- :data:`M331_VARIANT` is the filter, and this
# exists so the choice it makes can be checked against the alternatives rather
# than taken on trust. Sources: `gen_stage3_slurm.py` (`--results-suffix`,
# `measure_ttft`, `scout_attn`, `scout_use_fast`, `serialize_scout`),
# `gen_ours_rl_slurm.py`, and the provenance comments in M3.3.1's `REPORT.md`
# (`TTFT_PAIRS`) and `CHARTS.md` (`_IM_ARMS`, `_DROP_VARIANT`).
M331_SUFFIX_MEANING: dict[str, str] = {
    "": "the original run: no `measure_ttft`, so no `generate_ttft_ms` at all",
    "_ttft": "`measure_ttft=true`. On our arm it PREDATES `siglip2_tile_upload_ms`, "
    "which the axis must subtract, so it cannot carry this axis",
    "_ttft2": "our arm's canonical probe cell: `measure_ttft=true` refired "
    "alongside the channels_last/compile corners so all four share one node "
    "draw, and carrying `siglip2_tile_upload_ms`",
    "_ttft_cl": "+ `channels_last` (a real ~14 ms win, but not on by default)",
    "_ttft_co": "+ `torch.compile` (dominated: same accuracy, uniformly slower)",
    "_ttft_cl_co": "+ both",
    "_ttftfa2": "+ `scout_attn=fa2` (older spelling, no underscore)",
    "_ttft_fa2": "+ `scout_attn=fa2`",
    "_ttft_uf": "+ `scout_use_fast=true` stated explicitly",
    "_ttft_im": "the 2026-08-16 re-run that added the `index_math_ms` band; "
    "argument-identical to its `_ev` twin",
    "_ttft_ev": "the 2026-08-16 re-run on a `cuda.Event` scout timer; "
    "argument-identical to its `_im` twin, and the generation M3.3.1's own "
    "charts read for the native arm",
    # The two composites this module actually selects, spelled out in full so
    # the note it prints is readable without recombining the parts above.
    "_ttft_ev_fa2": "`measure_ttft=true` + `scout_attn=fa2` + "
    "`scout_use_fast=true`, threaded scout, on the device-clocked scout timer "
    "-- exactly v2's Vista configuration",
    "_ttft_s_ev": "as `_ttft_ev` but with the scout SERIALIZED",
    "_ttft_s_ev_fa2": "as `_ttft_ev_fa2` but with the scout SERIALIZED",
    "_ttft_im_fa2": "as `_ttft_ev_fa2`, argument-identical, on the older host "
    "clock plus the `index_math_ms` band",
    "_s": "`serialize_scout=true` -- an ATTRIBUTION INSTRUMENT that runs Vista's "
    "scout inline so vision and scorer separate. NOT their shipped scheduling",
    "_t1": "an early stage-2 re-fire",
    "_t2": "a later stage-2 re-fire, serialized; the parity baseline for `_ev`",
    "_agg": "`use_aggregation=true`",
    "_agg2": "`use_aggregation=true`, re-fired",
    "_fix2": "a stage-2 correctness re-fire",
    "_fix3": "a stage-2 correctness re-fire",
    "_th25": "NVILA thumbnail-gaze ablation at 25% (off-card: the model card "
    "leaves thumbnails un-gazed entirely)",
    "_th50": "NVILA thumbnail-gaze ablation at 50% (off-card)",
}

# THE FILTER. Family prefix -> the ONE variant suffix kept, so each logical
# configuration contributes exactly one series.
#
# Chosen to match what v2 runs, which `gen_bench_v2.py` pins:
#   * ours   -- `qwen35_multires_m331`, no channels_last, no torch.compile.
#   * Vista  -- `vista_qwen35_native` (the in-`forward` NATIVE arm), with
#               `scout_attn=fa2` and `scout_use_fast=true`.
#
# Why each pick, and what it beats:
#
# `ours_mr2_9b_` / `ours_rl2_9b_` / `ours_rlk_9b_` -> `_ttft2`. Forced, not
#   preferred: :func:`multires_axis` needs BOTH `generate_ttft_ms` (absent from
#   the un-suffixed cells, which never ran `measure_ttft`) and
#   `siglip2_tile_upload_ms` (absent from `_ttft`, which predates it). `_ttft2`
#   is the only suffix on this arm carrying both, and it reproduces `_ttft`'s
#   accuracy exactly at all five rungs. The RL families were only ever fired as
#   `_ttft2`.
#
# `vista_q35_9b_nat_` -> `_ttft_ev_fa2`. Three separate cuts:
#   * NATIVE, not `vista_q35_9b_` (the out-of-model arm). v2 runs
#     `vista_qwen35_native`, and more sharply, :func:`vista_axis` is only
#     correct for an in-`forward` arm -- applied to the out-of-model cells it
#     would drop `encode_video_ms + prune_ms + post_project_ms`, all of which
#     run BEFORE `generate` there.
#   * `_fa2`, because v2 passes `scout_attn=fa2`.
#   * NOT `_s`, because `serialize_scout` is an attribution instrument; v2 runs
#     their threaded scout.
#   `_ttft_ev_fa2` and `_ttft_im_fa2` are argument-identical re-runs and differ
#   only in the scout timer, which does not touch `generate_ttft_ms` (measured:
#   +4.0 ms, i.e. noise). `_ev` is taken because M3.3.1's own charts read that
#   generation for this arm.
M331_VARIANT: dict[str, str] = {
    "ours_mr2_9b_": "_ttft2",
    "ours_rl2_9b_": "_ttft2",
    "ours_rlk_9b_": "_ttft2",
    "vista_q35_9b_nat_": "_ttft_ev_fa2",
}

# NVILA's ladder, which is selected by CELL NAME rather than by suffix because
# its rungs are the knob. Kept: the four rungs that vary only
# `task_loss_requirement_tile` on as-published NVILA.
NVILA_MVBENCH_RUNGS: dict[str, str] = {
    "nvila_hd_x": "X",
    "nvila_hd_xhalf": "X/2",
    "nvila_hd_xquarter": "X/4",
    "nvila_hd_xeighth": "X/8",
}
# Dropped, with the reason. Same convention M3.3.1's own `_DROP_RUNG` uses.
NVILA_MVBENCH_DROPPED: dict[str, str] = {
    "nvila_hd_xcap": "degenerate ceiling: the realized rate is flat at 35.55 "
    "tile-tok/frame for every threshold at or below 0.05, because the model "
    "card's gazing schedule binds there rather than the knob",
    "nvila_hd_xsixteenth": "degenerate floor: the rate saturates at 2.01 "
    "tile-tok/frame and is bit-identical from threshold 5 to 20, so it is not "
    "an X/16 rung at all (realized X/15.6)",
    "nvila_hd_x_th25": "thumbnail ablation, not a tile rung: it switches on a "
    "gaze pass the model card leaves off entirely",
    "nvila_hd_x_th50": "thumbnail ablation, not a tile rung",
    "nvila_hd_xquarter_th25": "thumbnail ablation, not a tile rung",
    "nvila_hd_xquarter_th50": "thumbnail ablation, not a tile rung",
}

# NVILA-HD's per-document axis needs a MEASURED AutoGaze host-to-device cost
# for the exact corpus and frame count, and no such measurement exists for
# MVBench at 64 frames. What does exist:
#
#   * M3.3.1's historical figure, 53.4 ms, is explicitly DERIVED -- 472.8 MB at
#     8.85 GB/s, that
#     rate borrowed from Vista's logged pageable H2D -- and its own comment
#     calls it "the least verified number on the chart".
#   * The one time that derivation was checked against a measurement it was
#     badly wrong: `calibrate_nvila_v2.py` records 490.1 ms measured at 320
#     frames against 267 ms from scaling 53.4 linearly -- 1.8x worse than
#     linear, "because per-copy overhead compounds".
#   * v2's `_calibration_v2.json` holds MEASURED values, but only for its three
#     corpora at 256 frames (394.1 / 394.1 / 1875.0 ms). They are not
#     transferable: the term scales with frames AND with the corpus's tile grid,
#     which is exactly why that file is keyed by corpus.
#
# So NVILA's rows come back with ``axis_ms=None``. A second, independent
# blocker is recorded in :func:`_nvila_mvbench_coverage`.
NVILA_MVBENCH_H2D_MS: Optional[float] = None

# The cell the MVBench dense BAR is decomposed from: Vista at retention 1.0,
# SERIALIZED, FA2. At retention 1.0 their pruner keeps every token, so its
# machinery runs and then changes nothing; strip that machinery and what is left
# is the bare host. Serialized is required -- threaded, the vision tower and the
# Semantic Scout share one CUDA stream and `encode_video_ms` absorbs part of the
# scout (610.2 ms threaded against 419.1 ms serialized). FA2 to match the Vista
# variant `M331_VARIANT` selects for this panel.
#
# NOT one of the selected cells, so `fingerprint_m331` walks it explicitly.
MVBENCH_VANILLA_SRC: str = "vista_q35_9b_nat_dense_ttft_s_ev_fa2"

# Its EAGER twin: the same retention-1.0 configuration as shipped, and the cell
# whose accuracy the frontier's dense point is quoted from. Held out of the
# FIGURES as a Vista rung, in both notebooks, for two reasons: retention 1.0 is
# not a pruning operating point, so it does not belong on a ladder of them; and
# its dense behaviour is already drawn, as the anchor derived from its
# serialized twin. Shared here rather than spelled in each notebook so the two
# cannot come to disagree about which cell that is -- it is `M331_VARIANT`'s
# choice of Vista suffix that fixes the name, and that lives in this module.
MVBENCH_VISTA_DENSE_CELL: str = "vista_q35_9b_nat_dense_ttft_ev_fa2"

# loguru colourises the log, and the escapes corrupt a naive regex.
_ANSI: re.Pattern[str] = re.compile(r"\x1b\[[0-9;]*m")
_TIMING_LINE: re.Pattern[str] = re.compile(r"Timing \[doc_id=(\d+)\]\s*(.*)")
_KV: re.Pattern[str] = re.compile(r"([a-z_]+)=(-?[0-9.]+)")


class Row(NamedTuple):
    """One document's contribution to the frontier.

    Attributes:
        cell (str): Results-directory cell label, e.g. ``ours_k0p3``.
        system (str): Coarse family for grouping: ``ours_fixedk``,
            ``ours_dense``, ``ours_trained``, ``vista``, ``nvila``.
        task (str): lmms-eval task name. ``"mvbench"`` for every MVBench row,
            which is a GROUP of 20 subtasks -- so on those rows ``doc_id`` is
            unique only within a subtask and repeats 20 times per cell.
        doc_id (int): Document id within the task (see ``task``).
        slice_id (int): Which slice produced it -- of 16 on v2, of 8 on MVBench.
        correct (Optional[int]): 1/0, or ``None`` when the answer was blank
            (an error, not a wrong answer -- excluded from accuracy).
        blank (int): 1 when the response was empty/whitespace.
        axis_ms (Optional[float]): Post-upload TTFT for this document, or
            ``None`` when the row carries an error and has no timing.
    """

    cell: str
    system: str
    task: str
    doc_id: int
    slice_id: int
    correct: Optional[int]
    blank: int
    axis_ms: Optional[float]


def classify(cell: str) -> str:
    """Map a cell label to its system family.

    Args:
        cell (str): Results-directory cell label.

    Returns:
        str: One of ``ours_fixedk`` / ``ours_dense`` / ``ours_trained`` /
        ``vista`` / ``nvila`` / ``unknown``.
    """
    if cell == "ours_dense":
        return "ours_dense"
    if cell.startswith("ours_k"):
        return "ours_fixedk"
    if cell.startswith("v6_"):
        return "ours_trained"
    if cell.startswith("vista_"):
        return "vista"
    if cell.startswith("nvila_"):
        return "nvila"
    return "unknown"


def classify_m331(cell: str) -> str:
    """Map an M3.3.1 cell label to the same system vocabulary as :func:`classify`.

    A separate function rather than a branch inside :func:`classify`, because
    M3.3.1's cell names share no prefix with v2's -- ``ours_mr2_9b_k20_ttft2``
    would fall through v2's tests to ``unknown``, and folding both naming
    schemes into one function would make each one's rules harder to check.

    Args:
        cell (str): Results-directory cell label, e.g. ``ours_mr2_9b_k20_ttft2``.

    Returns:
        str: One of ``ours_fixedk`` / ``ours_trained`` / ``vista`` / ``nvila`` /
        ``unknown``. Never ``ours_dense``: MVBench has no un-pruned anchor cell
        (see :func:`load_m331_mvbench_rows`).
    """
    if cell.startswith("nvila_"):
        return "nvila"
    if cell.startswith("vista_"):
        return "vista"
    if cell.startswith("ours_mr2_"):
        return "ours_fixedk"
    # Both RL families: `ours_rl2_*` walks a learned gate's threshold, and
    # `ours_rlk_*` runs RL-trained pruner weights under a fixed top-k budget.
    # Both are trained policies, and the cell label carries which is which.
    if cell.startswith(("ours_rl2_", "ours_rlk_")):
        return "ours_trained"
    return "unknown"


def results_root() -> Path:
    """Root of the v2 results tree.

    Returns:
        Path: ``$STOVE_ARTIFACTS/M3.3_benchmarks/results/v2``.
    """
    from stove.paths import results_dir

    return results_dir(EXPR) / "v2"


def m331_results_root() -> Path:
    """Root of M3.3.1's results tree, which holds every MVBench cell.

    Returns:
        Path: ``$STOVE_ARTIFACTS/M3.3.1_vista_llm/results``. No ``v2`` level --
        that sweep was never versioned this way.
    """
    from stove.paths import results_dir

    return results_dir(M331_EXPR)


def multires_axis(t: dict[str, Any]) -> Optional[float]:
    """Post-upload TTFT for the ``qwen35_multires_m331`` arm.

    ``stage_ms`` (PIL->numpy staging plus the clip H2D) and
    ``siglip2_tile_upload_ms`` (the tile upload) are both pixel movement nested
    inside ``pack_total_ms``, so they come out; ``generate_ttft_ms`` goes in.

    Args:
        t (dict[str, Any]): One timing row.

    Returns:
        float | None: The axis value, or ``None`` if any term is absent.
    """
    need = ("pack_total_ms", "stage_ms", "siglip2_tile_upload_ms", "generate_ttft_ms")
    if any(k not in t for k in need):
        return None
    return (
        float(t["pack_total_ms"])
        - float(t["stage_ms"])
        - float(t["siglip2_tile_upload_ms"])
        + float(t["generate_ttft_ms"])
    )


def dense_axis(t: dict[str, Any]) -> Optional[float]:
    """Post-upload TTFT for the dense ``qwen35_4b`` arm.

    No TTFT probe exists on this wrapper, so the whole generate call minus the
    decode loop is the closest equivalent. It starts in the right place --
    ``to_gpu_ms`` is a wrapper band outside ``generate`` -- but retains
    ``generate_residual_ms``, an upward bias unique to this arm (~0.8 % of x).

    Args:
        t (dict[str, Any]): One timing row.

    Returns:
        float | None: The axis value, or ``None`` if any term is absent.
    """
    if "generate_total_ms" not in t or "answer_ms" not in t:
        return None
    return float(t["generate_total_ms"]) - float(t["answer_ms"])


def vista_axis(t: dict[str, Any]) -> Optional[float]:
    """Post-upload TTFT for the in-``forward`` Vista arm.

    One band, because their patched ``forward`` runs the vision tower, the
    scout, the prune and the prefill all inside ``generate``. Do NOT use the
    out-of-model formula from the axis doc: ``post_project_ms`` does not exist
    on this arm and adding ``encode_video_ms`` would double-count the tower.

    Args:
        t (dict[str, Any]): One timing row.

    Returns:
        float | None: The axis value, or ``None`` on an errored row.
    """
    v = t.get("generate_ttft_ms")
    return None if v is None else float(v)


def nvila_axis(t: dict[str, Any], h2d_ms: float) -> Optional[float]:
    """Post-upload TTFT for NVILA-HD, from its parsed log line.

    ``compute_token_padding_ms`` is KEPT: it is host token accounting, but it is
    work -- NVILA's analogue of the others' pack/splice. ``post_vit_python_ms``
    is deliberately NOT subtracted; it is a strict sub-slice of
    ``encode_vision_residual_ms``, which is already a term.

    Args:
        t (dict[str, Any]): Parsed key/value pairs from one ``Timing`` line.
        h2d_ms (float): MEASURED AutoGaze host-to-device cost for this
            benchmark and rung. Never the axis doc's derived 53.4 ms, which was
            taken at 64 frames and is wrong by ~7x here (~35x on HLVid).

    Returns:
        float | None: The axis value, or ``None`` if any term is absent.
    """
    need = (
        "prune_ms",
        "compute_token_padding_ms",
        "generate_total_ms",
        "answer_ms",
        "encode_vision_residual_ms",
    )
    if any(k not in t for k in need):
        return None
    return (
        float(t["prune_ms"])
        + float(t["compute_token_padding_ms"])
        + float(t["generate_total_ms"])
        - float(t["answer_ms"])
        - float(t["encode_vision_residual_ms"])
        - h2d_ms
        - NVILA_HOST_CAT_MS
    )


def score_record(task: str, rec: dict[str, Any]) -> tuple[Optional[int], int]:
    """Score one document, treating a blank answer as an error not a miss.

    Prefers the task scorer's OWN verdict field (:data:`VERDICT_FIELDS`) over
    re-deriving one. That is not merely tidier -- on MVBench the stored
    ``pred_answer`` is the raw response text while ``gt_answer`` is a bare
    letter, so a text comparison scores ~17% of correct answers wrong.

    Args:
        task (str): lmms-eval task name.
        rec (dict[str, Any]): One entry from the result JSON's ``logs``.

    Returns:
        tuple[int | None, int]: ``(correct, blank)``. ``correct`` is ``None``
        when the response was blank, so it can be excluded from accuracy rather
        than counted wrong.
    """
    resp: list[Any] = rec.get("filtered_resps") or []
    if not resp or not str(resp[0]).strip():
        return None, 1
    key, pred_f, gold_f = SCORE_SPEC[task]
    d: Any = rec.get(key)
    if not isinstance(d, dict):
        return None, 0
    # HLVid ships its own `correct` and MVBench its own `score`; VideoMME and
    # LongVideoBench ship neither and must be compared.
    for verdict in VERDICT_FIELDS:
        if verdict in d:
            return int(d[verdict]), 0
    pred, gold = d.get(pred_f), d.get(gold_f)
    if pred is None or gold is None:
        return None, 0
    return int(str(pred).strip().upper() == str(gold).strip().upper()), 0


def load_calibration_h2d() -> dict[tuple[str, str], float]:
    """Measured AutoGaze H2D per (corpus, rung), from the v2 calibration.

    Returns:
        dict[tuple[str, str], float]: ``(corpus, rung) -> total_ms``. Empty if
        the calibration has not been produced.
    """
    from stove.paths import results_dir

    path: Path = results_dir(EXPR) / "_calibration_v2.json"
    if not path.exists():
        return {}
    cal: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], float] = {}
    for corpus, rec in cal.items():
        for rung, row in (rec.get("h2d") or {}).items():
            if row and "total_ms" in row:
                out[(corpus, rung)] = float(row["total_ms"])
    return out


def parse_nvila_log(text: str) -> tuple[list[tuple[int, dict[str, float]]], int]:
    """Extract per-document timings from one NVILA ``.out`` log.

    NVILA never overrode ``_on_timing_recorded``, so it writes no timings JSONL
    and these lines are the only record. A document that ERRORED emits
    ``Error processing doc_id=`` and no ``Timing`` line at all, so failures are
    invisible unless counted separately -- hence the second return value.

    Args:
        text (str): Full log contents.

    Returns:
        tuple[list[tuple[int, dict[str, float]]], int]: ``(rows, n_errors)``
        where each row is ``(doc_id, {key: value})``.
    """
    clean: str = _ANSI.sub("", text)
    rows: list[tuple[int, dict[str, float]]] = []
    for m in _TIMING_LINE.finditer(clean):
        doc_id = int(m.group(1))
        kv = {k: float(v) for k, v in _KV.findall(m.group(2))}
        rows.append((doc_id, kv))
    return rows, clean.count("Error processing doc_id=")


def coverage_warnings(rows: Iterable[Row], min_survivor_frac: float = 0.5) -> list[str]:
    """Flag any cell whose usable documents are a small fraction of its total.

    A cell that OOMs on most documents still produces a result file and a
    plausible-looking accuracy from the handful that survived -- and those
    survivors are the *easiest* videos, so the number is biased, not merely
    noisy. Such a cell must be refused, not averaged.

    Args:
        rows (Iterable[Row]): Loaded rows.
        min_survivor_frac (float): Minimum non-blank fraction to accept.

    Returns:
        list[str]: Human-readable warnings, one per offending cell x task.
    """
    agg: dict[tuple[str, str], list[int]] = {}
    for r in rows:
        k = (r.cell, r.task)
        tot, blank = agg.setdefault(k, [0, 0])
        agg[k] = [tot + 1, blank + r.blank]
    out: list[str] = []
    for (cell, task), (tot, blank) in sorted(agg.items()):
        if not tot:
            continue
        frac = (tot - blank) / tot
        if frac < min_survivor_frac:
            out.append(
                f"{cell} x {task}: only {tot - blank}/{tot} documents produced an "
                f"answer ({frac:.1%}). The survivors are the cheapest videos, so "
                "both its accuracy and its latency are biased -- REFUSED."
            )
    return out


# ---------------------------------------------------------------------------
# Input fingerprint + on-disk cache
# ---------------------------------------------------------------------------
# See the module docstring for WHY this is fingerprinted rather than snapshotted.

# Bump whenever the cached payload's SHAPE changes (a new column, a renamed
# band). Not the only guard -- this module's own size/mtime are in every
# fingerprint, so an arithmetic change invalidates the cache even if this
# constant is forgotten -- but it makes the intent explicit and it survives a
# checkout that restores an old mtime.
CACHE_SCHEMA: int = 1

# Set to ``rebuild`` to force a rebuild, ``off`` to bypass the cache entirely.
CACHE_ENV: str = "STOVE_M33_CACHE"


class Fingerprint(NamedTuple):
    """A cheap, stat-only summary of everything a loader reads.

    Attributes:
        n_files (int): Files seen by the walk.
        total_bytes (int): Sum of their sizes.
        max_mtime_ns (int): Newest modification time, in nanoseconds.
        digest (str): blake2b over the sorted ``path|size|mtime_ns`` triples.
            This is the field equality is decided on; the other three exist to
            make a cache note readable by a human.
    """

    n_files: int
    total_bytes: int
    max_mtime_ns: int
    digest: str

    def describe(self) -> str:
        """One-line human summary, for the cache note.

        Returns:
            str: e.g. ``3,144 files / 0.53 GiB / newest 2026-08-14 09:31 UTC``.
        """
        newest: str = (
            datetime.fromtimestamp(self.max_mtime_ns / 1e9, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            )
            if self.max_mtime_ns
            else "n/a"
        )
        return (
            f"{self.n_files:,} files / {self.total_bytes / 2**30:.2f} GiB / "
            f"newest {newest} / {self.digest[:12]}"
        )


class _Scan:
    """Mutable accumulator for a fingerprint walk.

    A class rather than a running hash because the digest must not depend on
    directory-iteration order, which ``os.scandir`` does not promise: the lines
    are collected, sorted, and only then hashed.

    Attributes:
        lines (list[str]): One ``path|size|mtime_ns`` record per file.
        total_bytes (int): Running size total.
        max_mtime_ns (int): Running newest mtime.
    """

    def __init__(self) -> None:
        """Start an empty scan.

        Returns:
            None.
        """
        self.lines: list[str] = []
        self.total_bytes: int = 0
        self.max_mtime_ns: int = 0

    def add(self, key: str, st: os.stat_result) -> None:
        """Record one file.

        Args:
            key (str): Stable identifier, normally the absolute path.
            st (os.stat_result): Its stat, already taken by the caller.

        Returns:
            None.
        """
        self.lines.append(f"{key}|{st.st_size}|{st.st_mtime_ns}")
        self.total_bytes += st.st_size
        self.max_mtime_ns = max(self.max_mtime_ns, st.st_mtime_ns)

    def add_marker(self, key: str) -> None:
        """Record a non-file fact, e.g. that a directory exists.

        Used for the top-level cell listing of a results tree: a cell dir that
        appears or disappears must change the digest even before any file
        inside it is walked.

        Args:
            key (str): The marker text.

        Returns:
            None.
        """
        self.lines.append(f"{key}|marker")

    def walk(self, root: Path) -> None:
        """Add every file under ``root``, recursively.

        ``os.scandir`` rather than ``Path.glob``: measured 0.27 s against 1.46 s
        on v2's 2,952-file tree, because glob costs an extra ``stat`` per entry
        for its ``is_file`` test. A missing or unreadable directory is skipped
        -- an absent tree is a legitimate state (nothing has drained yet), and
        it simply fingerprints as empty.

        Args:
            root (Path): Directory to walk.

        Returns:
            None.
        """
        stack: list[str] = [str(root)]
        while stack:
            current: str = stack.pop()
            try:
                entries = os.scandir(current)
            except OSError:
                continue
            with entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                            continue
                        self.add(entry.path, entry.stat(follow_symlinks=False))
                    except OSError:
                        continue

    def walk_flat(self, root: Path, prefix: str, suffix: str) -> None:
        """Add the files DIRECTLY in ``root`` whose name matches.

        For the shared, flat SLURM log directory, where walking everything would
        stat tens of thousands of unrelated jobs' logs.

        Args:
            root (Path): Directory to list (not recursed).
            prefix (str): Required filename prefix.
            suffix (str): Required filename suffix.

        Returns:
            None.
        """
        try:
            entries = os.scandir(root)
        except OSError:
            return
        with entries:
            for entry in entries:
                name: str = entry.name
                if not (name.startswith(prefix) and name.endswith(suffix)):
                    continue
                try:
                    self.add(entry.path, entry.stat(follow_symlinks=False))
                except OSError:
                    continue

    def add_file(self, path: Path) -> None:
        """Add a single named file if it exists.

        Args:
            path (Path): The file.

        Returns:
            None.
        """
        try:
            self.add(str(path), path.stat())
        except OSError:
            self.add_marker(f"{path}|absent")

    def finish(self) -> Fingerprint:
        """Hash what was collected.

        Returns:
            Fingerprint: The digest and its human-readable companions.
        """
        digest = hashlib.blake2b(digest_size=16)
        for line in sorted(self.lines):
            digest.update(line.encode("utf-8"))
        return Fingerprint(
            n_files=len(self.lines),
            total_bytes=self.total_bytes,
            max_mtime_ns=self.max_mtime_ns,
            digest=digest.hexdigest(),
        )


def _self_stat(scan: _Scan) -> None:
    """Fold THIS module's own file into a fingerprint.

    So that changing an axis formula, a band expression or a filter invalidates
    every cache without anyone having to bump :data:`CACHE_SCHEMA`. Stable
    source and artifact mtimes keep repeated loads from thrashing the cache.

    Args:
        scan (_Scan): Accumulator to add to.

    Returns:
        None.
    """
    scan.add_file(Path(__file__).resolve())


def fingerprint_v2() -> Fingerprint:
    """Fingerprint every input :func:`load_rows` and :func:`load_band_cells` read.

    Returns:
        Fingerprint: Over ``results/v2/**``, the v2 NVILA calibration, the flat
        log directory's ``nvila_*.out`` files, and this module.
    """
    from stove.paths import logs_dir, results_dir

    scan: _Scan = _Scan()
    scan.walk(results_root())
    scan.add_file(results_dir(EXPR) / "_calibration_v2.json")
    scan.walk_flat(logs_dir(EXPR), "nvila_", ".out")
    _self_stat(scan)
    return scan.finish()


def fingerprint_m331() -> Fingerprint:
    """Fingerprint every input the MVBench loaders read.

    Restricted to the SELECTED cells. M3.3.1's results tree holds 249 cell
    directories and 41,474 files -- walking all of it costs ~42 s, which is
    slower than the parse the cache exists to avoid. The 67 selected cells are
    11,224 files and ~1.0 s. The top-level directory listing is folded in as
    markers so a cell appearing or disappearing still moves the digest even
    when the selection rule would not pick it up.

    Returns:
        Fingerprint: Over the selected cells, the MVBench NVILA logs,
        :data:`MVBENCH_VANILLA_SRC`, and this module.
    """
    from stove.paths import logs_dir

    root: Path = m331_results_root()
    scan: _Scan = _Scan()
    try:
        for entry in sorted(p.name for p in root.iterdir() if p.is_dir()):
            scan.add_marker(f"{root}/{entry}")
    except OSError:
        pass
    cells, _notes = m331_selected_cells(root)
    for cell in sorted(cells):
        scan.walk(root / cell)
    scan.walk_flat(logs_dir(M331_EXPR), "nvila_hd_", ".out")
    # The dense bar's source is NOT a selected cell, so the loop above misses
    # it. Without this the cache would keep serving a dense bar built from a
    # superseded run -- the stale-cache failure this fingerprint exists for.
    scan.walk(root / MVBENCH_VANILLA_SRC)
    _self_stat(scan)
    return scan.finish()


def cache_dir() -> Path:
    """Where the cached payloads live.

    Deliberately under this experiment's artifacts root and NOT inside either
    results tree: a cache file written inside a fingerprinted directory would
    change that directory's fingerprint and make every load a miss. It is also
    deliberately not in the repo -- generated caches belong in the durable
    artifact tree, not beside source.

    Returns:
        Path: ``$STOVE_ARTIFACTS/M3.3_benchmarks/cache``. Resolved lazily so the
        module stays importable on a host with no ``$STOVE_ARTIFACTS``.
    """
    from stove.paths import artifacts_root

    return artifacts_root() / EXPR / "cache"


def _cache_mode(rebuild: bool) -> str:
    """Decide how this call should treat the cache.

    Args:
        rebuild (bool): Caller's explicit force-rebuild request.

    Returns:
        str: ``"off"`` (no read, no write), ``"rebuild"`` (no read, write), or
        ``"use"`` (read, and write on a miss).
    """
    env: str = os.environ.get(CACHE_ENV, "").strip().lower()
    if env == "off":
        return "off"
    if rebuild or env == "rebuild":
        return "rebuild"
    return "use"


def _cache_load(name: str, fingerprint: Fingerprint) -> Optional[dict[str, Any]]:
    """Read a cached payload, or ``None`` if it cannot be trusted.

    Never raises. Absent, truncated, wrong-schema and stale-fingerprint all
    return ``None``, which the caller turns into a rebuild -- a cache miss must
    cost time, never correctness.

    Args:
        name (str): Cache entry name.
        fingerprint (Fingerprint): What the inputs look like right now.

    Returns:
        dict[str, Any] | None: ``{"payload": ..., "built_at": ...}`` on a hit.
    """
    try:
        blob: Any = json.loads(
            (cache_dir() / f"{name}.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError, RuntimeError):
        return None
    if not isinstance(blob, dict):
        return None
    if blob.get("schema") != CACHE_SCHEMA:
        return None
    if blob.get("digest") != fingerprint.digest:
        return None
    if not isinstance(blob.get("payload"), dict):
        return None
    return blob


def _cache_store(name: str, fingerprint: Fingerprint, payload: dict[str, Any]) -> None:
    """Write a cached payload atomically.

    Staged to a pid-scoped temp file then ``os.replace``d, so a reader (another
    notebook, or the same one re-run) can never see a half-written blob. Compact
    JSON: code-only, never read by a human. A failure to write is
    swallowed -- an unwritable cache must not break a load.

    Args:
        name (str): Cache entry name.
        fingerprint (Fingerprint): Stamped in so a later read can check it.
        payload (dict[str, Any]): Columnar data to store.

    Returns:
        None.
    """
    try:
        directory: Path = cache_dir()
        directory.mkdir(parents=True, exist_ok=True)
        tmp: Path = directory / f"{name}.json.tmp.{os.getpid()}"
        tmp.write_text(
            json.dumps(
                {
                    "schema": CACHE_SCHEMA,
                    "digest": fingerprint.digest,
                    "n_files": fingerprint.n_files,
                    "total_bytes": fingerprint.total_bytes,
                    "max_mtime_ns": fingerprint.max_mtime_ns,
                    "built_at": datetime.now(timezone.utc).strftime(
                        "%Y-%m-%d %H:%M UTC"
                    ),
                    "payload": payload,
                }
            ),
            encoding="utf-8",
        )
        os.replace(tmp, directory / f"{name}.json")
    except OSError:
        pass


def _cache_note(name: str, hit: Optional[dict[str, Any]], fp: Fingerprint) -> str:
    """The disclosure line every cached loader appends to its notes.

    Args:
        name (str): Cache entry name.
        hit (dict[str, Any] | None): The blob served, or ``None`` on a rebuild.
        fp (Fingerprint): The fingerprint this call computed.

    Returns:
        str: A note naming the path taken and the inputs it was keyed on.
    """
    where: str = f"`{name}` @ {cache_dir()}"
    if hit is None:
        return (
            f"cache MISS -> rebuilt and stored {where}; keyed on {fp.describe()}. "
            f"Force with rebuild=True or {CACHE_ENV}=rebuild; bypass with "
            f"{CACHE_ENV}=off."
        )
    return (
        f"cache HIT {where}, built {hit.get('built_at', 'unknown')}; the "
        f"fingerprint of the inputs still matches ({fp.describe()}), so this is "
        "the same data a full parse would produce."
    )


def _encode_str_column(values: list[str]) -> dict[str, Any]:
    """Dictionary-encode a repetitive string column.

    Cell / system / task repeat once per document -- 268,000 times on MVBench --
    so storing the codes plus a vocabulary is several times smaller than
    storing the strings, at no loss.

    Args:
        values (list[str]): Column values.

    Returns:
        dict[str, Any]: ``{"vocab": [...], "codes": [...]}``.
    """
    vocab: dict[str, int] = {}
    codes: list[int] = []
    for value in values:
        code: Optional[int] = vocab.get(value)
        if code is None:
            code = len(vocab)
            vocab[value] = code
        codes.append(code)
    return {"vocab": list(vocab), "codes": codes}


def _decode_str_column(blob: Any, n: int) -> Optional[list[str]]:
    """Invert :func:`_encode_str_column`, validating as it goes.

    Args:
        blob (Any): The stored ``{"vocab", "codes"}`` dict, unvalidated.
        n (int): Expected row count.

    Returns:
        list[str] | None: The column, or ``None`` if the blob is malformed --
        which the caller treats as a cache miss.
    """
    if not isinstance(blob, dict):
        return None
    vocab: Any = blob.get("vocab")
    codes: Any = blob.get("codes")
    if not isinstance(vocab, list) or not isinstance(codes, list) or len(codes) != n:
        return None
    try:
        return [str(vocab[int(c)]) for c in codes]
    except (IndexError, TypeError, ValueError):
        return None


def _read_timings_jsonl(path: Path) -> list[dict[str, Any]]:
    """Parse one timings JSONL into rows, tolerating a truncated tail.

    Args:
        path (Path): The ``slice_N_of_M.jsonl`` file.

    Returns:
        list[dict[str, Any]]: One dict per parseable line, in file order. Empty
        when the file is absent -- NVILA writes none at all.
    """
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a slice killed mid-write can leave a partial last line
    return out


def _timings_by_doc(tdir: Path, slice_id: int) -> dict[int, dict[str, Any]]:
    """Read one v2 slice's timings JSONL, keyed by ``doc_id``.

    Args:
        tdir (Path): The cell x task ``timings/`` directory.
        slice_id (int): Slice index.

    Returns:
        dict[int, dict[str, Any]]: ``doc_id -> timing row``. Empty when the
        file is absent (NVILA writes none at all).
    """
    out: dict[int, dict[str, Any]] = {}
    for row in _read_timings_jsonl(tdir / f"slice_{slice_id}_of_16.jsonl"):
        if "doc_id" in row:
            out[int(row["doc_id"])] = row
    return out


def _timings_by_task_doc(
    tdir: Path, slice_id: int, n_slices: int
) -> dict[tuple[str, int], dict[str, Any]]:
    """Read one MVBench slice's timings JSONL, keyed by ``(subtask, doc_id)``.

    A separate keying from :func:`_timings_by_doc` because MVBench is a group of
    20 subtasks and lmms-eval numbers documents from 0 within EACH of them: one
    slice's JSONL holds 500 rows over only 25 distinct ``doc_id`` values, so
    keying on ``doc_id`` alone keeps the last subtask's timing for every
    document and throws 95% of the file away. Each row carries its own ``task``,
    which makes the pair unique (verified: 500 of 500).

    Args:
        tdir (Path): The cell-level ``timings/`` directory. On M3.3.1 this sits
            beside ``mvbench/``, not inside it.
        slice_id (int): Slice index.
        n_slices (int): Slices in the run, which is part of the filename.

    Returns:
        dict[tuple[str, int], dict[str, Any]]: ``(subtask, doc_id) -> timing
        row``. Empty when the file is absent.
    """
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for row in _read_timings_jsonl(tdir / f"slice_{slice_id}_of_{n_slices}.jsonl"):
        if "doc_id" in row and row.get("task"):
            out[(str(row["task"]), int(row["doc_id"]))] = row
    return out


def _m331_cell_timings(
    tdir: Path, n_slices: int = MVBENCH_SLICES
) -> dict[tuple[str, int], dict[str, Any]]:
    """Every slice's timings for one MVBench cell, in one dict.

    Read per CELL rather than per result file. A cell has 20 subtasks x
    ``n_slices`` result files but only ``n_slices`` timings files, so reading
    the JSONL inside the result loop would re-parse each one 20 times. The keys
    stay unique across slices because a document belongs to exactly one slice
    (lmms-eval strides: slice 0 takes doc 0, 8, 16, ... of each subtask).

    Args:
        tdir (Path): The cell-level ``timings/`` directory.
        n_slices (int): Slices in the run.

    Returns:
        dict[tuple[str, int], dict[str, Any]]: ``(subtask, doc_id) -> timing
        row``, over every slice. Empty when the directory holds nothing.
    """
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for slice_id in range(n_slices):
        out.update(_timings_by_task_doc(tdir, slice_id, n_slices))
    return out


def _nvila_kv_by_doc(cell: str, task: str) -> dict[int, dict[str, float]]:
    """Parse NVILA's per-document timing keys out of its v2 logs.

    NVILA emits no timings JSONL, so the ``Timing [doc_id=...]`` log lines are
    the only record. Two hazards handled here:

    * **The log directory is flat and shared with the v1 pilot**, whose NVILA
      logs carry the *same* filename prefix but ran 512 frames on a different
      ladder. Only job ids at or above :data:`V2_MIN_JOBID` are v2.
    * **A requeued attempt appends to the same file**, so the highest job id
      per array index wins.

    Returns the raw key/value pairs rather than a finished axis so the row
    loader and the band loader read the logs through ONE parser -- an axis and
    a set of bands derived from two different reads of the same file is exactly
    how they drift apart.

    Args:
        cell (str): NVILA cell label, e.g. ``nvila_X4``.
        task (str): lmms-eval task name.

    Returns:
        dict[int, dict[str, float]]: ``doc_id -> parsed Timing keys``.
    """
    from stove.paths import logs_dir

    ldir: Path = logs_dir(EXPR)
    if not ldir.exists():
        return {}
    # newest jobid per array index wins (a requeue appends to the same file)
    best: dict[int, tuple[int, Path]] = {}
    for p in ldir.glob(f"{cell}__{task}_*.out"):
        m = re.search(r"_(\d+)_(\d+)\.out$", p.name)
        if not m:
            continue
        jid, arr = int(m.group(1)), int(m.group(2))
        if jid < V2_MIN_JOBID:
            continue  # v1 pilot, same prefix, different configuration
        prev = best.get(arr)
        if prev is None or jid > prev[0]:
            best[arr] = (jid, p)
    out: dict[int, dict[str, float]] = {}
    for _jid, path in best.values():
        rows, _errs = parse_nvila_log(
            path.read_text(encoding="utf-8", errors="replace")
        )
        for doc_id, kv in rows:
            out[doc_id] = kv
    return out


def _v2_newest_results(
    tdir: Path, task: str, cell: str, notes: list[str]
) -> dict[int, Path]:
    """Newest v2 result file per slice, across every config directory.

    The config dir is a sibling of ``timings/`` -- but there can be MORE THAN
    ONE. lmms-eval names it from the model args, so any config change forks a
    new directory beside the old, and a re-run leaves the superseded results in
    place.

    This is not hypothetical: fixing Vista's ``source_cap`` left
    ``vista_k0p*/hlvid`` with an 8-slice directory of OOMed blanks next to the
    16-slice directory of the real run. Taking ``cfg_dirs[0]`` would have
    silently reported whichever ``iterdir()`` happened to yield first. So
    collect across ALL config dirs and keep the NEWEST file per slice.

    Args:
        tdir (Path): The ``<cell>/<task>`` directory.
        task (str): lmms-eval task name, which prefixes the result filenames.
        cell (str): Cell label, for the note.
        notes (list[str]): Appended to when more than one config dir is present.

    Returns:
        dict[int, Path]: ``slice_id -> result file``.
    """
    cfg_dirs: list[Path] = [
        p for p in tdir.iterdir() if p.is_dir() and p.name != "timings"
    ]
    if not cfg_dirs:
        return {}
    newest: dict[int, Path] = {}
    for cfg in cfg_dirs:
        for res in cfg.glob(f"{task}*_slice_*_of_16.json"):
            m = re.search(r"_slice_(\d+)_of_16\.json$", res.name)
            if not m:
                continue
            sid = int(m.group(1))
            prev = newest.get(sid)
            if prev is None or res.stat().st_mtime > prev.stat().st_mtime:
                newest[sid] = res
    if len(cfg_dirs) > 1:
        notes.append(
            f"{cell} x {task}: {len(cfg_dirs)} config directories present "
            f"(a re-run under changed args); used the newest file for each "
            f"of {len(newest)} slices and ignored the superseded ones"
        )
    return newest


def _load_rows_uncached() -> tuple[list[Row], list[str]]:
    """Walk ``results/v2`` and flatten every document into a :class:`Row`.

    The slow path behind :func:`load_rows`; see it for the contract.

    Returns:
        tuple[list[Row], list[str]]: ``(rows, notes)``.
    """
    root: Path = results_root()
    h2d_map: dict[tuple[str, str], float] = load_calibration_h2d()
    rows: list[Row] = []
    notes: list[str] = []
    if not root.exists():
        return rows, [f"no results at {root}"]

    for cell_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        cell: str = cell_dir.name
        system: str = classify(cell)
        for task in TASKS:
            tdir: Path = cell_dir / task
            if not tdir.is_dir():
                continue
            newest: dict[int, Path] = _v2_newest_results(tdir, task, cell, notes)
            if not newest:
                continue

            nvila_kv: dict[int, dict[str, float]] = {}
            h2d: float = 0.0
            if system == "nvila":
                rung: str = cell.split("_", 1)[1]  # nvila_X4 -> X4
                key = (TASK_TO_CORPUS[task], rung)
                if key not in h2d_map:
                    notes.append(
                        f"{cell} x {task}: no measured AutoGaze H2D for {key}; "
                        "its axis is omitted rather than computed with a guess"
                    )
                    continue
                h2d = h2d_map[key]
                nvila_kv = _nvila_kv_by_doc(cell, task)

            for slice_id, res in sorted(newest.items()):
                try:
                    payload: dict[str, Any] = json.loads(
                        res.read_text(encoding="utf-8")
                    )
                except json.JSONDecodeError:
                    notes.append(f"{cell} x {task} slice {slice_id}: unreadable JSON")
                    continue
                timings = (
                    {}
                    if system == "nvila"
                    else _timings_by_doc(tdir / "timings", slice_id)
                )
                for rec in payload.get("logs") or []:
                    doc_id = int(rec.get("doc_id", -1))
                    correct, blank = score_record(task, rec)
                    if system == "nvila":
                        kv = nvila_kv.get(doc_id)
                        axis = None if kv is None else nvila_axis(kv, h2d)
                    else:
                        t = timings.get(doc_id)
                        if t is None or "error" in t:
                            axis = None
                        elif system == "ours_dense":
                            axis = dense_axis(t)
                        elif system == "vista":
                            axis = vista_axis(t)
                        else:
                            axis = multires_axis(t)
                    rows.append(
                        Row(cell, system, task, doc_id, slice_id, correct, blank, axis)
                    )
    return rows, notes


def _rows_to_payload(rows: list[Row], notes: list[str]) -> dict[str, Any]:
    """Columnarise rows for the cache.

    Args:
        rows (list[Row]): Rows to store.
        notes (list[str]): The loader's disclosures, cached alongside -- serving
            rows without them would silently drop exactly the warnings the
            report is required to print.

    Returns:
        dict[str, Any]: The cache payload.
    """
    return {
        "n": len(rows),
        "cell": _encode_str_column([r.cell for r in rows]),
        "system": _encode_str_column([r.system for r in rows]),
        "task": _encode_str_column([r.task for r in rows]),
        "doc_id": [r.doc_id for r in rows],
        "slice_id": [r.slice_id for r in rows],
        "correct": [r.correct for r in rows],
        "blank": [r.blank for r in rows],
        "axis_ms": [r.axis_ms for r in rows],
        "notes": notes,
    }


def _rows_from_payload(
    payload: dict[str, Any],
) -> Optional[tuple[list[Row], list[str]]]:
    """Rebuild rows from a cache payload, or ``None`` if it is malformed.

    Validates rather than trusts: every column must be a list of the stored
    length. A payload that fails any check is treated as a miss, so a truncated
    or half-migrated cache costs a re-parse instead of producing short rows.

    Args:
        payload (dict[str, Any]): The stored payload.

    Returns:
        tuple[list[Row], list[str]] | None: ``(rows, notes)`` or ``None``.
    """
    n: Any = payload.get("n")
    notes: Any = payload.get("notes")
    if not isinstance(n, int) or not isinstance(notes, list):
        return None
    cells = _decode_str_column(payload.get("cell"), n)
    systems = _decode_str_column(payload.get("system"), n)
    tasks = _decode_str_column(payload.get("task"), n)
    if cells is None or systems is None or tasks is None:
        return None
    plain: dict[str, Any] = {}
    for key in ("doc_id", "slice_id", "correct", "blank", "axis_ms"):
        column: Any = payload.get(key)
        if not isinstance(column, list) or len(column) != n:
            return None
        plain[key] = column
    rows: list[Row] = [
        Row(
            cells[i],
            systems[i],
            tasks[i],
            int(plain["doc_id"][i]),
            int(plain["slice_id"][i]),
            None if plain["correct"][i] is None else int(plain["correct"][i]),
            int(plain["blank"][i]),
            None if plain["axis_ms"][i] is None else float(plain["axis_ms"][i]),
        )
        for i in range(n)
    ]
    return rows, [str(x) for x in notes]


def load_rows(*, rebuild: bool = False) -> tuple[list[Row], list[str]]:
    """Walk ``results/v2`` and flatten every document into a :class:`Row`.

    Runs **on the cluster** (the notebook executes there), so it reads
    ``$STOVE_ARTIFACTS`` directly. Cached against a fingerprint of the
    result files, the timings, the NVILA logs, the calibration and this module
    -- see the module docstring for why that cannot go stale silently.

    Args:
        rebuild (bool): Ignore any cached payload and re-parse. Equivalent to
            exporting ``STOVE_M33_CACHE=rebuild``.

    Returns:
        tuple[list[Row], list[str]]: ``(rows, notes)`` where notes record
        anything the report must disclose -- missing calibration entries, cells
        with no timing source, NVILA documents that errored, and which cache
        path this call took.
    """
    mode: str = _cache_mode(rebuild)
    if mode == "off":
        rows, notes = _load_rows_uncached()
        return rows, notes + [f"cache BYPASSED ({CACHE_ENV}=off); parsed from disk"]
    fingerprint: Fingerprint = fingerprint_v2()
    if mode == "use":
        hit: Optional[dict[str, Any]] = _cache_load("v2_rows", fingerprint)
        if hit is not None:
            decoded = _rows_from_payload(hit["payload"])
            if decoded is not None:
                return decoded[0], decoded[1] + [
                    _cache_note("v2_rows", hit, fingerprint)
                ]
    rows, notes = _load_rows_uncached()
    _cache_store("v2_rows", fingerprint, _rows_to_payload(rows, notes))
    return rows, notes + [_cache_note("v2_rows", None, fingerprint)]


# ---------------------------------------------------------------------------
# MVBench loader
# ---------------------------------------------------------------------------

# `<subtask>_slice_<n>_of_<m>.json`, e.g. `mvbench_action_antonym_slice_3_of_8`.
_MVB_RESULT: re.Pattern[str] = re.compile(r"^(mvbench_.+)_slice_(\d+)_of_(\d+)\.json$")
# NVILA's SLURM logs are `<cell>_<jobid>_<arrayidx>.out`. ANCHORED and with both
# trailing fields required numeric, because a bare `nvila_hd_x_*.out` glob also
# matches `nvila_hd_x_th25_...` -- and since the ablation was fired later its
# higher job id WINS a per-array dedupe, silently substituting the ablation's
# records for the base rung's.
_NVILA_LOG: str = r"^{cell}_(\d+)_(\d+)$"


def m331_selected_cells(root: Path) -> tuple[dict[str, str], list[str]]:
    """Pick one cell per logical configuration out of M3.3.1's results tree.

    The selection rule is :data:`M331_VARIANT` (family prefix -> the single
    variant suffix kept) plus :data:`NVILA_MVBENCH_RUNGS` for NVILA, whose
    ladder is chosen by cell name rather than by suffix. Everything else in the
    tree -- other hosts, other splice sites, runtime knobs, measurement
    instruments, ablations, smoke directories -- is dropped.

    Args:
        root (Path): :func:`m331_results_root`.

    Returns:
        tuple[dict[str, str], list[str]]: ``(cell -> system, notes)``.
    """
    cells: dict[str, str] = {}
    notes: list[str] = []
    if not root.exists():
        return cells, [f"no M3.3.1 results at {root}"]
    for cell_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        cell: str = cell_dir.name
        if cell in NVILA_MVBENCH_RUNGS:
            cells[cell] = "nvila"
            continue
        for prefix, suffix in M331_VARIANT.items():
            if cell.startswith(prefix) and cell.endswith(suffix):
                cells[cell] = classify_m331(cell)
                break
    # One note per SUFFIX, not per family, so the rationale is stated once even
    # though three of our families share `_ttft2`.
    by_suffix: dict[str, list[str]] = {}
    for family, suffix in M331_VARIANT.items():
        n: int = sum(1 for c in cells if c.startswith(family))
        by_suffix.setdefault(suffix, []).append(f"{family}* x{n}")
    for suffix, fams in by_suffix.items():
        notes.append(
            f"MVBench variant `{suffix}` kept for {', '.join(fams)} -- "
            f"{M331_SUFFIX_MEANING.get(suffix, 'see M331_SUFFIX_MEANING')}. "
            "Every other suffix on those families is dropped; M331_SUFFIX_MEANING "
            "says what each one is."
        )
    notes.append(
        "MVBench NVILA ladder: kept "
        + ", ".join(NVILA_MVBENCH_RUNGS.values())
        + ". Dropped "
        + "; ".join(f"{c} -- {why}" for c, why in sorted(NVILA_MVBENCH_DROPPED.items()))
        + "."
    )
    return cells, notes


def _nvila_mvbench_coverage(cell: str) -> tuple[int, int, int]:
    """Count what NVILA's MVBench logs actually hold, for disclosure.

    NVILA writes no timings JSONL, so its ``Timing [doc_id=...]`` log lines are
    the only per-document record -- and they are parsed here ONLY to report
    coverage, never to build an axis. Two independent reasons the axis cannot be
    built from them for MVBench:

    1. **No measured AutoGaze H2D** for this corpus at 64 frames; see
       :data:`NVILA_MVBENCH_H2D_MS`.
    2. **The lines cannot be attributed to a document.** ``_log_timing`` prints
       only ``doc_id``, and ``doc_id`` repeats once per MVBench subtask, so a
       log line identifies one of 20 candidate documents. Every other arm
       escapes this because its JSONL row also carries ``task``; the log line
       does not (``_log_timing`` emits only ``*_ms`` and ``*_count`` keys, and
       ``task`` is a string). A per-CELL mean is recoverable -- which is what
       M3.3.1's own charts use -- but a :class:`Row` needs a per-document value.

    Args:
        cell (str): NVILA cell label, e.g. ``nvila_hd_x``.

    Returns:
        tuple[int, int, int]: ``(n_logs, n_timing_records, n_errors)``.
    """
    from stove.paths import logs_dir

    ldir: Path = logs_dir(M331_EXPR)
    if not ldir.exists():
        return 0, 0, 0
    stem_re: re.Pattern[str] = re.compile(_NVILA_LOG.format(cell=re.escape(cell)))
    # Highest job id per array index: --requeue with --open-mode=append leaves a
    # preempted attempt's partial output in the same file.
    best: dict[int, tuple[int, Path]] = {}
    for p in ldir.glob(f"{cell}_*.out"):
        m = stem_re.match(p.stem)
        if m is None:
            continue
        jid, arr = int(m.group(1)), int(m.group(2))
        prev = best.get(arr)
        if prev is None or jid > prev[0]:
            best[arr] = (jid, p)
    n_recs: int = 0
    n_errs: int = 0
    for _jid, path in best.values():
        recs, errs = parse_nvila_log(path.read_text(encoding="utf-8", errors="replace"))
        n_recs += len(recs)
        n_errs += errs
    return len(best), n_recs, n_errs


def _m331_newest_results(
    cell_dir: Path, notes: list[str], cell: str
) -> dict[tuple[str, int], Path]:
    """Newest result file per ``(subtask, slice)`` across every config dir.

    lmms-eval names the config directory from the model args, so a changed arg
    forks a new directory beside the old one and a re-run leaves the superseded
    results in place. Taking ``iterdir()[0]`` would report whichever happened to
    come first, so all config dirs are collected and the newest file wins.

    Args:
        cell_dir (Path): ``<results>/<cell>``.
        notes (list[str]): Appended to when more than one config dir is present.
        cell (str): Cell label, for the note.

    Returns:
        dict[tuple[str, int], Path]: ``(subtask, slice_id) -> result file``.
    """
    tdir: Path = cell_dir / MVBENCH_TASK
    if not tdir.is_dir():
        return {}
    cfg_dirs: list[Path] = [
        p for p in tdir.iterdir() if p.is_dir() and p.name != "timings"
    ]
    newest: dict[tuple[str, int], Path] = {}
    other_widths: set[int] = set()
    for cfg in cfg_dirs:
        for res in cfg.glob(f"{MVBENCH_TASK}_*_slice_*_of_*.json"):
            m = _MVB_RESULT.match(res.name)
            if m is None:
                continue
            # Refuse a file from a run sliced a DIFFERENT number of ways rather
            # than mixing it in. v2 was bitten by exactly this -- an 8-slice
            # directory of OOMed blanks sitting beside the 16-slice real run --
            # and there the two at least lived in separate config dirs.
            if int(m.group(3)) != MVBENCH_SLICES:
                other_widths.add(int(m.group(3)))
                continue
            key: tuple[str, int] = (m.group(1), int(m.group(2)))
            prev = newest.get(key)
            if prev is None or res.stat().st_mtime > prev.stat().st_mtime:
                newest[key] = res
    if other_widths:
        notes.append(
            f"{cell} x mvbench: ignored result files sliced "
            f"{sorted(other_widths)} ways; this loader reads only the "
            f"{MVBENCH_SLICES}-slice generation, since two slicings of the same "
            "cell are two different runs"
        )
    if len(cfg_dirs) > 1:
        notes.append(
            f"{cell} x mvbench: {len(cfg_dirs)} config directories present (a "
            f"re-run under changed args); used the newest file for each of "
            f"{len(newest)} subtask x slice pairs and ignored the superseded ones"
        )
    return newest


class MVBenchCell(NamedTuple):
    """One MVBench cell, already aggregated.

    Attributes:
        cell (str): Results-directory cell label.
        system (str): Family, as :func:`classify` assigns it.
        docs (int): Documents seen.
        blank (int): Blank (errored) responses, excluded from accuracy.
        scored (int): Documents that produced a usable verdict.
        acc (float): Percentage correct over ``scored``.
        mean_ms (float | None): MEAN post-upload TTFT, or ``None`` when the arm
            has no usable axis (NVILA -- see :func:`load_m331_mvbench_rows`).
            The mean, not the median, because the claim this feeds is about
            COMPUTE and total compute is ``sum / N``. Measured, the two differ
            by a near-constant factor within a benchmark (median/mean 1.04-1.07
            on HLVid, 1.19-1.28 on LongVideoBench), so the choice barely moves a
            relative comparison -- but it should still be the one that matches
            the claim.
    """

    cell: str
    system: str
    docs: int
    blank: int
    scored: int
    acc: float
    mean_ms: Optional[float]


def _summarize_m331_mvbench_uncached() -> tuple[list[MVBenchCell], list[str]]:
    """Fold the MVBench rows down to one record per cell.

    The slow path behind :func:`summarize_m331_mvbench`.

    Returns:
        tuple[list[MVBenchCell], list[str]]: ``(cells, notes)``.
    """
    import statistics

    rows, notes = _load_m331_mvbench_rows_uncached()
    grouped: dict[tuple[str, str], list[Row]] = {}
    for r in rows:
        grouped.setdefault((r.cell, r.system), []).append(r)
    out: list[MVBenchCell] = []
    for (cell, system), rs in sorted(grouped.items()):
        scored = [r.correct for r in rs if r.correct is not None]
        ms = [r.axis_ms for r in rs if r.axis_ms is not None]
        out.append(
            MVBenchCell(
                cell=cell,
                system=system,
                docs=len(rs),
                blank=sum(r.blank for r in rs),
                scored=len(scored),
                acc=100.0 * sum(scored) / len(scored) if scored else 0.0,
                mean_ms=statistics.fmean(ms) if ms else None,
            )
        )
    return out, notes


def _mvcells_to_payload(cells: list[MVBenchCell], notes: list[str]) -> dict[str, Any]:
    """Columnarise per-cell MVBench aggregates for the cache.

    Args:
        cells (list[MVBenchCell]): Aggregates to store.
        notes (list[str]): The loader's disclosures.

    Returns:
        dict[str, Any]: The cache payload.
    """
    return {
        "n": len(cells),
        "cell": [c.cell for c in cells],
        "system": [c.system for c in cells],
        "docs": [c.docs for c in cells],
        "blank": [c.blank for c in cells],
        "scored": [c.scored for c in cells],
        "acc": [c.acc for c in cells],
        "mean_ms": [c.mean_ms for c in cells],
        "notes": notes,
    }


def _mvcells_from_payload(
    payload: dict[str, Any],
) -> Optional[tuple[list[MVBenchCell], list[str]]]:
    """Rebuild per-cell MVBench aggregates from a cache payload.

    Args:
        payload (dict[str, Any]): The stored payload.

    Returns:
        tuple[list[MVBenchCell], list[str]] | None: ``None`` when the payload is
        malformed, which the caller turns into a rebuild.
    """
    n: Any = payload.get("n")
    notes: Any = payload.get("notes")
    if not isinstance(n, int) or not isinstance(notes, list):
        return None
    columns: dict[str, Any] = {}
    for key in ("cell", "system", "docs", "blank", "scored", "acc", "mean_ms"):
        column: Any = payload.get(key)
        if not isinstance(column, list) or len(column) != n:
            return None
        columns[key] = column
    cells: list[MVBenchCell] = [
        MVBenchCell(
            str(columns["cell"][i]),
            str(columns["system"][i]),
            int(columns["docs"][i]),
            int(columns["blank"][i]),
            int(columns["scored"][i]),
            float(columns["acc"][i]),
            None if columns["mean_ms"][i] is None else float(columns["mean_ms"][i]),
        )
        for i in range(n)
    ]
    return cells, [str(x) for x in notes]


def summarize_m331_mvbench(
    *, rebuild: bool = False
) -> tuple[list[MVBenchCell], list[str]]:
    """Per-cell MVBench aggregates, without materialising every document.

    :func:`load_m331_mvbench_rows` returns one :class:`Row` per document, which
    is ~268,000 objects across the 67 cells. A chart needs only the per-cell
    accuracy and median latency, and holding the full list alongside its Arrow
    copy is enough to kill a notebook kernel on the login node -- observed.

    This runs the identical selection and arithmetic and folds each cell down as
    it goes, so peak memory is one cell rather than the whole sweep. It caches
    the FOLDED result under its own key, so a cache hit never materialises the
    268,000 rows at all.

    Args:
        rebuild (bool): Ignore any cached payload and re-parse.

    Returns:
        tuple[list[MVBenchCell], list[str]]: ``(cells, notes)``, the notes being
        the same disclosures :func:`load_m331_mvbench_rows` produces plus the
        cache path this call took.
    """
    mode: str = _cache_mode(rebuild)
    if mode == "off":
        cells, notes = _summarize_m331_mvbench_uncached()
        return cells, notes + [f"cache BYPASSED ({CACHE_ENV}=off); parsed from disk"]
    fingerprint: Fingerprint = fingerprint_m331()
    if mode == "use":
        hit: Optional[dict[str, Any]] = _cache_load("m331_mvbench_cells", fingerprint)
        if hit is not None:
            decoded = _mvcells_from_payload(hit["payload"])
            if decoded is not None:
                return decoded[0], decoded[1] + [
                    _cache_note("m331_mvbench_cells", hit, fingerprint)
                ]
    cells, notes = _summarize_m331_mvbench_uncached()
    _cache_store("m331_mvbench_cells", fingerprint, _mvcells_to_payload(cells, notes))
    return cells, notes + [_cache_note("m331_mvbench_cells", None, fingerprint)]


def load_m331_mvbench_rows(*, rebuild: bool = False) -> tuple[list[Row], list[str]]:
    """Flatten M3.3.1's MVBench sweep into the same :class:`Row` shape as v2.

    Cached against :func:`fingerprint_m331`. Most callers want
    :func:`summarize_m331_mvbench` instead, which caches the FOLDED result and
    so never materialises these ~268,000 rows.

    Args:
        rebuild (bool): Ignore any cached payload and re-parse.

    Returns:
        tuple[list[Row], list[str]]: ``(rows, notes)``; see
        :func:`_load_m331_mvbench_rows_uncached` for what the notes carry.
    """
    mode: str = _cache_mode(rebuild)
    if mode == "off":
        rows, notes = _load_m331_mvbench_rows_uncached()
        return rows, notes + [f"cache BYPASSED ({CACHE_ENV}=off); parsed from disk"]
    fingerprint: Fingerprint = fingerprint_m331()
    if mode == "use":
        hit: Optional[dict[str, Any]] = _cache_load("m331_mvbench_rows", fingerprint)
        if hit is not None:
            decoded = _rows_from_payload(hit["payload"])
            if decoded is not None:
                return decoded[0], decoded[1] + [
                    _cache_note("m331_mvbench_rows", hit, fingerprint)
                ]
    rows, notes = _load_m331_mvbench_rows_uncached()
    _cache_store("m331_mvbench_rows", fingerprint, _rows_to_payload(rows, notes))
    return rows, notes + [_cache_note("m331_mvbench_rows", None, fingerprint)]


def _load_m331_mvbench_rows_uncached() -> tuple[list[Row], list[str]]:
    """Flatten M3.3.1's MVBench sweep into the same :class:`Row` shape as v2.

    Read the RESULTS directly. M3.3.1's former chart cache was a report-written
    snapshot that omitted 10 NVILA-HD cells and 54 ``ours_rl*`` cells that
    landed later. That cache API has since been deleted; direct loading remains
    the invariant here.

    What this returns, and what it deliberately does not:

    * **One cell per logical configuration**, chosen by :data:`M331_VARIANT` and
      :data:`NVILA_MVBENCH_RUNGS` so the MVBench panel carries the same arms as
      v2's three rather than M3.3.1's wider instrument sweep.
    * **``task`` is always** :data:`MVBENCH_TASK`, so a consumer grouping by
      task gets one panel. The 20 subtasks survive only as the timings join key,
      which means ``doc_id`` REPEATS 20 times per cell -- fine for counting and
      averaging, fatal for any join or dedupe keyed on it.
    * **NVILA rows carry ``axis_ms=None``.** Not an omission and not a bug: see
      :data:`NVILA_MVBENCH_H2D_MS` and :func:`_nvila_mvbench_coverage` for the
      two independent reasons. Their accuracy is real and is returned, so the
      chart can show or omit the arm knowingly instead of misplacing it.
    * **There is no ``ours_dense`` arm IN THE ROWS.** MVBench has no un-pruned
      Qwen3.5-9B cell. The anchor is DERIVED, by subtracting the scorer band out
      of Vista's serialized dense cell; as a frontier POINT that mixes two rows
      (accuracy from the eager cell, x from the serialized one) and so cannot be
      reproduced per document, which is why it is not manufactured here.
      :func:`_mvbench_vanilla_band_cell` does build it for the BREAKDOWN, where
      no accuracy is needed and it comes wholly from the serialized cell. Vista's own retention-1.0 cell IS returned, as a Vista
      row: at retention 1.0 their scout still runs and then changes nothing.

    Runs **on the cluster** (the notebook executes there), so it reads
    ``$STOVE_ARTIFACTS`` directly.

    Returns:
        tuple[list[Row], list[str]]: ``(rows, notes)`` where notes record
        everything the chart must disclose -- the variant selection, the frame
        contract, NVILA's missing axis and its log coverage, cells with no
        timing source, and any cell forked across config directories.
    """
    root: Path = m331_results_root()
    rows: list[Row] = []
    cells, notes = m331_selected_cells(root)
    if not cells:
        return rows, notes
    notes.append(
        f"MVBench ran at {MVBENCH_FRAMES} frames against v2's 256, so an "
        "absolute x is NOT comparable across panels -- roughly 4x fewer visual "
        "tokens puts this whole panel at a fraction of the others' latency for "
        "reasons that have nothing to do with the methods. Panel SHAPE is "
        "comparable; the axis is the same post-upload TTFT definition."
    )
    notes.append(
        "MVBench doc_ids are NOT unique within a cell: lmms-eval numbers "
        "documents from 0 within each of the 20 subtasks, so each doc_id "
        "appears 20 times. Aggregate freely; never join or dedupe on it."
    )

    for cell, system in sorted(cells.items()):
        cell_dir: Path = root / cell
        newest: dict[tuple[str, int], Path] = _m331_newest_results(
            cell_dir, notes, cell
        )
        if not newest:
            notes.append(f"{cell}: no MVBench result files -- skipped")
            continue
        if system == "nvila":
            # A guard, not dead code. Setting NVILA_MVBENCH_H2D_MS is the
            # obvious "fix" once someone measures the H2D, and it would be
            # WRONG on its own: the second blocker in
            # _nvila_mvbench_coverage -- that a log line's doc_id names one of
            # 20 candidate documents -- has to be solved too. Fail loudly
            # rather than let a half-fix look like it worked.
            if NVILA_MVBENCH_H2D_MS is not None:
                raise NotImplementedError(
                    "NVILA_MVBENCH_H2D_MS is set, but a measured H2D is only "
                    "half of what a per-document NVILA axis needs. Its log "
                    "lines carry doc_id alone, which MVBench's 20 subtasks "
                    "make ambiguous -- attribute a Timing line to a subtask "
                    "first (see _nvila_mvbench_coverage), then wire "
                    "nvila_axis in here."
                )
            n_logs, n_recs, n_errs = _nvila_mvbench_coverage(cell)
            notes.append(
                f"{cell}: axis_ms is None for every row. No MEASURED AutoGaze "
                f"H2D exists for MVBench at {MVBENCH_FRAMES} frames (M3.3.1's "
                "53.4 ms is derived, and v2's measured values are 256-frame and "
                "per-corpus), and NVILA's log lines carry only doc_id, which "
                "MVBench's 20 subtasks make ambiguous. Its logs do hold "
                f"{n_recs} timing records and {n_errs} errored documents over "
                f"{n_logs} array tasks, i.e. the shortfall is attributable, not "
                "missing."
            )

        # Cell-level, not task-level: M3.3.1's generators point
        # STOVE_TIMINGS_LOG at `<cell>/timings/`, a sibling of `mvbench/`,
        # except NVILA which points inside `mvbench/` and then writes nothing.
        tdir: Path = cell_dir / "timings"
        timings: dict[tuple[str, int], dict[str, Any]] = (
            {} if system == "nvila" else _m331_cell_timings(tdir)
        )
        n_timed: int = 0
        for (subtask, slice_id), res in sorted(newest.items()):
            try:
                payload: dict[str, Any] = json.loads(res.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                notes.append(f"{cell} x {subtask} slice {slice_id}: unreadable JSON")
                continue
            for rec in payload.get("logs") or []:
                doc_id: int = int(rec.get("doc_id", -1))
                correct, blank = score_record(MVBENCH_TASK, rec)
                axis: Optional[float] = None
                if system != "nvila":
                    t: Optional[dict[str, Any]] = timings.get((subtask, doc_id))
                    if t is not None and "error" not in t:
                        # Same per-system assignment as v2: the in-`forward`
                        # Vista arm is one band, ours is the multires formula.
                        axis = vista_axis(t) if system == "vista" else multires_axis(t)
                if axis is not None:
                    n_timed += 1
                rows.append(
                    Row(
                        cell,
                        system,
                        MVBENCH_TASK,
                        doc_id,
                        slice_id,
                        correct,
                        blank,
                        axis,
                    )
                )
        if system != "nvila" and n_timed == 0:
            notes.append(
                f"{cell}: no usable timings under {tdir} -- every row's axis is "
                "None, so this cell cannot be placed on the latency axis"
            )
    return rows, notes


# ---------------------------------------------------------------------------
# Per-stage bands
# ---------------------------------------------------------------------------
# A stacked bar is only honest if its segments are disjoint AND sum to the thing
# they claim to decompose. Both are arm-specific here, because each wrapper
# names and NESTS its timers differently -- so every expression below was
# checked against the identities documented in M3.3.1 ``REPORT.md``'s runtime
# breakdown rather than inferred from the key names.
#
# The two nesting traps this file is written around:
#
#   * ``siglip2_tile_upload_ms`` is inside ``siglip2_tile_prep_ms``, inside
#     ``prune_total_ms``, inside ``prune_ms``, inside ``pack_total_ms``. The
#     axis excludes it, so it is subtracted ONCE, from the Pruner band. Taking
#     it off the axis *and* off a band would remove it twice.
#   * ``prefill_ms`` is not the same measurement on every arm. On multires the
#     wrapper OVERWRITES it with ``generate_ttft_ms``, so it is an inclusive
#     one-token ``generate`` (setup, embed, forward, logits, argmax) and not an
#     LLM forward at all; on dense, Vista and NVILA it is the genuine iter-0
#     forward. It is therefore never used on the multires arm, and the "LLM to
#     first token" band means something slightly different per arm --
#     :data:`BAND_SOURCES` says exactly what, and the notebook prints it next to
#     the chart.

# The axis each arm's bands must sum to, in that wrapper's own timer names.
# The same four formulas as the module docstring's table, as data, so a notebook
# renders them instead of restating them and drifting.
AXIS_SOURCES: dict[str, str] = {
    "ours_fixedk": "pack_total_ms - stage_ms - siglip2_tile_upload_ms "
    "+ generate_ttft_ms",
    "ours_trained": "pack_total_ms - stage_ms - siglip2_tile_upload_ms "
    "+ generate_ttft_ms",
    "ours_dense": "generate_total_ms - answer_ms  (no TTFT probe on this "
    "wrapper; keeps generate_residual_ms, ~1% upward bias)",
    "vista": "generate_ttft_ms  (their patched forward runs tower, scout, "
    "prune and prefill inside generate)",
    "nvila": "prune_ms + compute_token_padding_ms + generate_total_ms "
    "- answer_ms - encode_vision_residual_ms - measured H2D - 24.0",
}

# ---------------------------------------------------------------------------
# Presentation filters
# ---------------------------------------------------------------------------
# Post-RL cells held out of the FIGURES. The runs are intact on disk; this
# controls presentation only, and it lives here rather than in one notebook so
# the report, the combined frontier and the breakdown cannot disagree about
# which cells are drawn.
#
# NOTE (repetition, flagged rather than silently tolerated): `CHART_COMBINED.md`
# still carries its own literal copy of these two tuples. `tests/exprs/
# test_m33v2_load_cache.py` gates the two against each other, so a drift fails a
# test instead of producing two figures that quietly disagree -- but the notebook
# should be pointed at these constants next time it is edited.

# Scoped to TRAINED cells wherever these are applied. Our fixed-k arm uses the
# v8 scorer internally (siglip2-8-pa-v8) but is not a post-RL point, so it must
# not be caught. v2 spells a trained cell ..._pv8_... and M3.3.1 spells it
# ..._v8_..., so both spellings are matched.
EXCLUDE_PRUNERS: tuple[str, ...] = ("v8",)

# `e010` exists only in M3.3.1's MVBench sweep -- v2's three benchmarks never
# ran it, because v2 selects top-1 per cell by validation reward and that picked
# e006 for this policy. Dropping it makes every panel carry the same two
# checkpoints, so a cross-panel reading is like-for-like rather than partly a
# selection difference.
EXCLUDE_CHECKPOINTS: tuple[str, ...] = ("e010",)


def exclude_pruner_regex() -> str:
    """DuckDB pattern matching a trained cell on an excluded pruner head.

    Returns:
        str: e.g. ``(_pv8_|_v8_)`` -- both the v2 and the M3.3.1 spelling.
    """
    return "|".join(f"(_p{head}_|_{head}_)" for head in EXCLUDE_PRUNERS)


def exclude_checkpoint_regex() -> str:
    """DuckDB pattern matching a trained cell at an excluded checkpoint.

    Returns:
        str: e.g. ``(e010_)``.
    """
    return "|".join(f"({ckpt}_)" for ckpt in EXCLUDE_CHECKPOINTS)


# Display bands, floor-first so the pruner sits at the bottom of every bar and
# its collapse reads against a fixed baseline. ``band residual`` is last so it
# is the visible cap on any bar whose parts do not tile its axis.
BAND_ORDER: tuple[str, ...] = (
    "Pruner",
    "Vis. enc. + pruner + compact (overlapped)",
    "Vision encoder",
    "Select / DPC",
    "Compact / pack",
    "LLM to first token",
    "generate residual (all iterations)",
    "band residual",
)

# Resolved BY NAME rather than left to a scheme, so a band keeps one colour on
# every panel even where a panel omits it -- an Altair `range` list pairs with
# the domain PRESENT IN THE DATA, so a positional list silently re-assigns as
# soon as one arm has no Pruner band. Values are observable10, with
# its neutral grey deliberately reserved for the residual so a real band can
# never be mistaken for one.
BAND_COLORS: dict[str, str] = {
    "Pruner": "#4269d0",
    "Vis. enc. + pruner + compact (overlapped)": "#a463f2",
    "Vision encoder": "#efb118",
    "Select / DPC": "#6cc5b0",
    "Compact / pack": "#3ca951",
    "LLM to first token": "#ff725c",
    "generate residual (all iterations)": "#ff8ab7",
    "band residual": "#9498a0",
}

# DISPLAY band -> system -> the wrapper's own timer expression. Documentation
# that the notebook RENDERS, so the provenance table beside the chart cannot
# drift from the arithmetic in :func:`band_values` the way a hand-written table
# would. ``--`` means the arm has no such band; where that is because the band
# is fused into another one rather than absent, it says which.
BAND_SOURCES: dict[str, dict[str, str]] = {
    "Pruner": {
        "ours_fixedk": "prune_ms - siglip2_tile_upload_ms",
        "ours_trained": "prune_ms - siglip2_tile_upload_ms",
        "ours_dense": "-- (no pruner)",
        "vista": "-- (threaded: inside the overlapped bracket)",
        "nvila": "prune_ms - measured AutoGaze H2D - 24.0 host cat",
    },
    "Vis. enc. + pruner + compact (overlapped)": {
        "ours_fixedk": "--",
        "ours_trained": "--",
        "ours_dense": "--",
        "vista": "vision_scout_ms (bracketed; NOT separable)",
        "nvila": "--",
    },
    "Vision encoder": {
        "ours_fixedk": "encode_video_ms (Qwen ViT + merge)",
        "ours_trained": "encode_video_ms (Qwen ViT + merge)",
        "ours_dense": "vit_preprocess_ms + vit_ms + project_ms",
        "vista": "-- (inside the overlapped bracket)",
        "nvila": "vit_preprocess_ms + vit_ms + project_ms",
    },
    "Select / DPC": {
        "ours_fixedk": "-- (top-k runs inside the scorer band)",
        "ours_trained": "-- (gate runs inside the scorer band)",
        "ours_dense": "--",
        "vista": "budget_ms + compensate_ms",
        "nvila": "-- (inside prune_ms)",
    },
    "Compact / pack": {
        "ours_fixedk": "pack_total_ms - prune_ms - stage_ms - encode_video_ms",
        "ours_trained": "pack_total_ms - prune_ms - stage_ms - encode_video_ms",
        "ours_dense": "-- (nothing is packed)",
        "vista": "splice_ms (index_math_ms is nested inside it)",
        "nvila": "compute_token_padding_ms",
    },
    "LLM to first token": {
        "ours_fixedk": "generate_ttft_ms -- INCLUSIVE one-token generate",
        "ours_trained": "generate_ttft_ms -- INCLUSIVE one-token generate",
        "ours_dense": "prefill_ms -- iter-0 forward",
        "vista": "axis - the bands above (remainder; holds generate setup, "
        "embed/scatter/rope and logits as well as the forward)",
        "nvila": "prefill_ms -- iter-0 forward",
    },
    "generate residual (all iterations)": {
        "ours_fixedk": "-- (inside the inclusive probe)",
        "ours_trained": "-- (inside the inclusive probe)",
        "ours_dense": "generate_residual_ms -- ALL decode iterations, the "
        "documented upward bias of this arm's axis",
        "vista": "-- (this arm's axis is the probe, not generate_total)",
        "nvila": "generate_residual_ms - encode_vision_residual_ms (the "
        "excluded SigLIP H2D leg is nested inside it)",
    },
    "band residual": {
        "ours_fixedk": "axis - the bands above",
        "ours_trained": "axis - the bands above",
        "ours_dense": "axis - the bands above",
        "vista": "axis - the bands above",
        "nvila": "axis - the bands above",
    },
}

# Which arms close BY CONSTRUCTION -- i.e. one band is defined as the leftover,
# so their `band residual` is 0.0 and proves nothing on its own. Stated as data
# so the notebook can say it rather than the reader having to work it out.
BAND_CLOSES_BY_CONSTRUCTION: dict[str, str] = {
    "ours_fixedk": "Compact / pack is the leftover of pack_total_ms",
    "ours_trained": "Compact / pack is the leftover of pack_total_ms",
    "ours_dense": "generate_residual_ms is itself derived as the leftover of "
    "generate_total_ms",
    "vista": "LLM to first token is the leftover of generate_ttft_ms",
    "nvila": "nothing -- every NVILA band is measured, so its residual is a "
    "real check (and reads the log's integer-millisecond rounding)",
}


class CellBands(NamedTuple):
    """One cell x task, decomposed into mean per-stage bands.

    Aggregated in the loader rather than returned per document: v2 alone is
    137,760 documents, and the chart needs one bar per cell. The per-document
    values are still visited -- ``max_abs_residual_ms`` and
    ``negative_band_docs`` are folded from them -- so the closure is verified at
    document granularity and only the summary is kept.

    Attributes:
        cell (str): Results-directory cell label.
        system (str): Family, as :func:`classify` assigns it.
        task (str): lmms-eval task name (``"mvbench"`` for the MVBench rows).
        docs (int): Documents that produced both an axis and a full band set.
        axis_ms (float): Mean post-upload TTFT over those documents.
        bands (dict[str, float]): Mean ms per :data:`BAND_ORDER` entry. A plain
            dict rather than a field per band because each arm fills a different
            subset and the chart melts it to long form anyway; every key in
            :data:`BAND_ORDER` is always present, and 0.0 means "this arm has no
            such band" (see :data:`BAND_SOURCES`), not "this stage was free".
        residual_ms (float): Mean of ``axis - sum(bands)`` over the documents.
        max_abs_residual_ms (float): Worst single-document ``|axis - sum|``.
        negative_band_docs (int): Documents where some band came out negative --
            which on NVILA is the flat per-corpus H2D subtraction over-charging
            a short clip, and anywhere else is a bug.
    """

    cell: str
    system: str
    task: str
    docs: int
    axis_ms: float
    bands: dict[str, float]
    residual_ms: float
    max_abs_residual_ms: float
    negative_band_docs: int


def band_values(
    system: str, t: dict[str, Any], h2d_ms: float = 0.0
) -> Optional[tuple[float, dict[str, float]]]:
    """Split one document's axis into the disjoint bands of :data:`BAND_ORDER`.

    Every expression is the wrapper's own timer names; :data:`BAND_SOURCES` is
    the same mapping in prose. The final ``band residual`` entry is
    ``axis - sum(the rest)``, kept as a band so a decomposition that stops
    tiling its axis shows as a visible cap rather than silently rescaling the
    bar.

    Args:
        system (str): Family from :func:`classify` / :func:`classify_m331`.
        t (dict[str, Any]): One timing row (or one parsed NVILA ``Timing`` line).
        h2d_ms (float): Measured AutoGaze host-to-device cost, NVILA only.

    Returns:
        tuple[float, dict[str, float]] | None: ``(axis_ms, bands)``, or ``None``
        when the axis or any band's inputs are missing -- a partially banded
        document is dropped rather than charted with a hole in it.
    """
    bands: dict[str, float] = {name: 0.0 for name in BAND_ORDER}
    axis: Optional[float]
    if system == "ours_dense":
        axis = dense_axis(t)
        need: tuple[str, ...] = (
            "vit_preprocess_ms",
            "vit_ms",
            "project_ms",
            "prefill_ms",
            "generate_residual_ms",
        )
        if axis is None or any(k not in t for k in need):
            return None
        bands["Vision encoder"] = (
            float(t["vit_preprocess_ms"]) + float(t["vit_ms"]) + float(t["project_ms"])
        )
        bands["LLM to first token"] = float(t["prefill_ms"])
        bands["generate residual (all iterations)"] = float(t["generate_residual_ms"])
    elif system == "vista":
        axis = vista_axis(t)
        need = ("vision_scout_ms", "budget_ms", "compensate_ms", "splice_ms")
        if axis is None or any(k not in t for k in need):
            return None
        bracket: float = float(t["vision_scout_ms"])
        dpc: float = float(t["budget_ms"]) + float(t["compensate_ms"])
        splice: float = float(t["splice_ms"])
        bands["Vis. enc. + pruner + compact (overlapped)"] = bracket
        bands["Select / DPC"] = dpc
        bands["Compact / pack"] = splice
        # The LEFTOVER on this arm. Vista's patched `forward` runs the tower,
        # the scout, the prune and the prefill inside `generate`, and
        # `mark_vision_end` returns before the video masked_scatter and
        # get_rope_index -- so what is left over is the LLM forward plus that
        # input assembly plus generate's own setup/logits/argmax, and there is
        # no logged key that splits them. `prefill_ms` exists but is measured on
        # the ANSWERING call rather than the probe, so using it would mix two
        # `generate` invocations and (measured on HLVid) drives the remainder
        # negative. One honest band, labelled as a remainder.
        bands["LLM to first token"] = axis - bracket - dpc - splice
    elif system == "nvila":
        axis = nvila_axis(t, h2d_ms)
        need = (
            "prune_ms",
            "vit_preprocess_ms",
            "vit_ms",
            "project_ms",
            "compute_token_padding_ms",
            "prefill_ms",
            "generate_residual_ms",
            "encode_vision_residual_ms",
        )
        if axis is None or any(k not in t for k in need):
            return None
        bands["Pruner"] = float(t["prune_ms"]) - h2d_ms - NVILA_HOST_CAT_MS
        bands["Vision encoder"] = (
            float(t["vit_preprocess_ms"]) + float(t["vit_ms"]) + float(t["project_ms"])
        )
        bands["Compact / pack"] = float(t["compute_token_padding_ms"])
        bands["LLM to first token"] = float(t["prefill_ms"])
        bands["generate residual (all iterations)"] = float(
            t["generate_residual_ms"]
        ) - float(t["encode_vision_residual_ms"])
    else:  # ours_fixedk / ours_trained -- the multires arm
        axis = multires_axis(t)
        need = (
            "prune_ms",
            "siglip2_tile_upload_ms",
            "encode_video_ms",
            "pack_total_ms",
            "stage_ms",
            "generate_ttft_ms",
        )
        if axis is None or any(k not in t for k in need):
            return None
        bands["Pruner"] = float(t["prune_ms"]) - float(t["siglip2_tile_upload_ms"])
        bands["Vision encoder"] = float(t["encode_video_ms"])
        # The LEFTOVER on this arm: plan_and_gather, the scale embedding,
        # embed_tokens and the masked_scatter, none of which is separately
        # timed. `stage_ms` (the clip H2D) comes out because the axis excludes
        # it; `prune_ms` and `encode_video_ms` come out because they are nested
        # inside `pack_total_ms` and are already their own bands.
        bands["Compact / pack"] = (
            float(t["pack_total_ms"])
            - float(t["prune_ms"])
            - float(t["stage_ms"])
            - float(t["encode_video_ms"])
        )
        bands["LLM to first token"] = float(t["generate_ttft_ms"])
    bands["band residual"] = axis - sum(bands.values())
    return axis, bands


class _BandAccum:
    """Fold one cell's per-document bands without holding the documents.

    Attributes:
        n (int): Documents folded.
        axis_sum (float): Running sum of the axis.
        band_sums (dict[str, float]): Running sum per band.
        residual_sum (float): Running sum of the residual.
        max_abs_residual (float): Worst single-document absolute residual.
        negative (int): Documents with at least one negative band.
    """

    def __init__(self) -> None:
        """Start an empty fold.

        Returns:
            None.
        """
        self.n: int = 0
        self.axis_sum: float = 0.0
        self.band_sums: dict[str, float] = {name: 0.0 for name in BAND_ORDER}
        self.residual_sum: float = 0.0
        self.max_abs_residual: float = 0.0
        self.negative: int = 0

    def add(self, axis: float, bands: dict[str, float]) -> None:
        """Fold one document in.

        Args:
            axis (float): Its axis value.
            bands (dict[str, float]): Its bands, including ``band residual``.

        Returns:
            None.
        """
        self.n += 1
        self.axis_sum += axis
        for name, value in bands.items():
            self.band_sums[name] += value
        residual: float = bands["band residual"]
        self.residual_sum += residual
        self.max_abs_residual = max(self.max_abs_residual, abs(residual))
        if any(v < 0.0 for k, v in bands.items() if k != "band residual"):
            self.negative += 1

    def finish(self, cell: str, system: str, task: str) -> CellBands:
        """Emit the aggregate.

        Args:
            cell (str): Cell label.
            system (str): Family.
            task (str): lmms-eval task name.

        Returns:
            CellBands: Mean bands and the closure statistics.
        """
        n: int = max(self.n, 1)
        return CellBands(
            cell=cell,
            system=system,
            task=task,
            docs=self.n,
            axis_ms=self.axis_sum / n,
            bands={name: total / n for name, total in self.band_sums.items()},
            residual_ms=self.residual_sum / n,
            max_abs_residual_ms=self.max_abs_residual,
            negative_band_docs=self.negative,
        )


def _untimed_note(scope: str, skips: list[tuple[str, int, int]]) -> list[str]:
    """One aggregate disclosure for cells with untimed documents.

    Emitted as a single line rather than one per cell: on MVBench the shortfall
    is the ~200 missing-video documents *every* cell carries, so a per-cell note
    is 78 identical lines that bury the notes that are actually specific to one
    cell -- and a disclosure nobody reads is not a disclosure.

    Args:
        scope (str): What the cells belong to, for the message.
        skips (list[tuple[str, int, int]]): ``(cell, skipped, total)`` per cell.

    Returns:
        list[str]: Zero or one note.
    """
    if not skips:
        return []
    skipped: int = sum(s for _c, s, _t in skips)
    total: int = sum(t for _c, _s, t in skips)
    per_cell: list[int] = sorted(s for _c, s, _t in skips)
    span: str = (
        f"{per_cell[0]}"
        if per_cell[0] == per_cell[-1]
        else f"{per_cell[0]}-{per_cell[-1]}"
    )
    return [
        f"{scope}: {len(skips)} cells carry documents with no usable timing row "
        f"({skipped:,} of {total:,} overall, {span} per cell) -- they are absent "
        "from the bands and from the document counts. The bands are a mean over "
        "what remains, so this scales every band of a cell equally and cannot "
        "distort its shape; it does mean a bar's height is the mean of its TIMED "
        "documents."
    ]


def _load_band_cells_uncached() -> tuple[list[CellBands], list[str]]:
    """Decompose every v2 cell x task into mean bands.

    Walks the same result files as :func:`_load_rows_uncached` and joins the
    same timings, deliberately: the mean axis printed here must equal the mean
    axis the frontier notebooks plot, and reading the timings JSONL directly
    would quietly include records the result files do not (measured: 277 timing
    records against 268 documents on ``vista_k0p2 x hlvid``, left over from a
    superseded run).

    Returns:
        tuple[list[CellBands], list[str]]: ``(cells, notes)``.
    """
    root: Path = results_root()
    h2d_map: dict[tuple[str, str], float] = load_calibration_h2d()
    out: list[CellBands] = []
    notes: list[str] = []
    skips: list[tuple[str, int, int]] = []
    if not root.exists():
        return out, [f"no results at {root}"]

    for cell_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        cell: str = cell_dir.name
        system: str = classify(cell)
        for task in TASKS:
            tdir: Path = cell_dir / task
            if not tdir.is_dir():
                continue
            newest: dict[int, Path] = _v2_newest_results(tdir, task, cell, notes)
            if not newest:
                continue
            nvila_kv: dict[int, dict[str, float]] = {}
            h2d: float = 0.0
            if system == "nvila":
                key = (TASK_TO_CORPUS[task], cell.split("_", 1)[1])
                if key not in h2d_map:
                    continue  # already disclosed by the row loader
                h2d = h2d_map[key]
                nvila_kv = _nvila_kv_by_doc(cell, task)
            acc: _BandAccum = _BandAccum()
            skipped: int = 0
            for slice_id, res in sorted(newest.items()):
                try:
                    payload: dict[str, Any] = json.loads(
                        res.read_text(encoding="utf-8")
                    )
                except json.JSONDecodeError:
                    continue  # already disclosed by the row loader
                timings = (
                    {}
                    if system == "nvila"
                    else _timings_by_doc(tdir / "timings", slice_id)
                )
                for rec in payload.get("logs") or []:
                    doc_id = int(rec.get("doc_id", -1))
                    t: Optional[dict[str, Any]] = (
                        nvila_kv.get(doc_id)
                        if system == "nvila"
                        else timings.get(doc_id)
                    )
                    if t is None or "error" in t:
                        skipped += 1
                        continue
                    banded = band_values(system, t, h2d)
                    if banded is None:
                        skipped += 1
                        continue
                    acc.add(banded[0], banded[1])
            if acc.n == 0:
                notes.append(f"{cell} x {task}: no document could be banded -- omitted")
                continue
            if skipped:
                skips.append((f"{cell} x {task}", skipped, skipped + acc.n))
            out.append(acc.finish(cell, system, task))
    return out, notes + _untimed_note("v2 bands", skips)


def _mvbench_nvila_band_cell(cell: str) -> Optional[CellBands]:
    """Band one MVBench AutoGaze cell from its logs.

    AutoGaze writes no timings JSONL, so its ``Timing [doc_id=...]`` log lines
    are the only per-document record. Those lines cannot be attributed to a
    DOCUMENT on MVBench -- ``doc_id`` restarts within each of the 20 subtasks,
    so one line names 20 candidates -- but a BAR is a mean, and a mean needs no
    attribution. That is the whole reason this arm can be banded here while
    :func:`load_m331_mvbench_rows` still returns ``axis_ms=None`` for it.

    The axis is an UPPER BOUND: :data:`NVILA_MVBENCH_H2D_MS` is unmeasured at
    64 frames, so nothing is subtracted for the host-to-device copy, and the
    whole bar -- concentrated in its ``Pruner`` band, which is where the term
    comes off -- is high by that amount. Scaling v2's MEASURED 256-frame value
    (393 ms on VideoMME) by frame count puts it near 98 ms. Not subtracted,
    because that crosses two extrapolations and inventing this constant is the
    failure already on record.

    Args:
        cell (str): AutoGaze cell label, e.g. ``nvila_hd_x``.

    Returns:
        CellBands | None: The banded cell, or ``None`` when no log line parsed.
    """
    from stove.paths import logs_dir

    ldir: Path = logs_dir(M331_EXPR)
    if not ldir.exists():
        return None
    stem_re: re.Pattern[str] = re.compile(_NVILA_LOG.format(cell=re.escape(cell)))
    # --requeue with --open-mode=append leaves a preempted attempt's partial
    # output in the same file, so keep the highest job id per array index.
    best: dict[int, tuple[int, Path]] = {}
    for path in ldir.glob(f"{cell}_*.out"):
        m = stem_re.match(path.stem)
        if m is None:
            continue
        jid, arr = int(m.group(1)), int(m.group(2))
        prev = best.get(arr)
        if prev is None or jid > prev[0]:
            best[arr] = (jid, path)
    acc: _BandAccum = _BandAccum()
    for _jid, path in sorted(best.values()):
        rows, _errs = parse_nvila_log(
            path.read_text(encoding="utf-8", errors="replace")
        )
        for _doc_id, timing in rows:
            banded = band_values("nvila", timing, NVILA_MVBENCH_H2D_MS or 0.0)
            if banded is not None:
                acc.add(banded[0], banded[1])
    if acc.n == 0:
        return None
    return acc.finish(cell, "nvila", MVBENCH_TASK)


def _mvbench_vanilla_band_cell(root: Path) -> Optional[CellBands]:
    """Band the MVBench dense anchor out of :data:`MVBENCH_VANILLA_SRC`.

    Per DOCUMENT, unlike the frontier's dense point. That point mixes two rows
    -- accuracy from the eager cell, x from the serialized one -- and so is a
    cell-mean construction; a bar needs no accuracy, so it comes wholly from the
    serialized cell and every document is decomposed individually.

    The arithmetic reproduces M3.3.1's ``_strip_scout``: remove the two bands a
    bare host would not run, ``scorer`` and ``select / DPC``. What remains is
    the vision tower, the LLM to first token, and the small host-side splice and
    fusion a vanilla host does an equivalent of anyway. Closes by construction,
    since the LLM band is written as the leftover.

    Args:
        root (Path): M3.3.1 results root.

    Returns:
        CellBands | None: The banded anchor, or ``None`` when the cell has no
        usable timings.
    """
    timings: dict[tuple[str, int], dict[str, Any]] = _m331_cell_timings(
        root / MVBENCH_VANILLA_SRC / "timings"
    )
    if not timings:
        return None
    need: tuple[str, ...] = (
        "generate_ttft_ms",
        "vision_scout_ms",
        "encode_video_ms",
        "scout_ms",
        "budget_ms",
        "compensate_ms",
        "splice_ms",
    )
    acc: _BandAccum = _BandAccum()
    for t in timings.values():
        if "error" in t or any(k not in t for k in need):
            continue
        vision: float = float(t["encode_video_ms"])
        scout: float = float(t["scout_ms"])
        dpc: float = float(t["budget_ms"]) + float(t["compensate_ms"])
        splice: float = float(t["splice_ms"])
        # `vision_scout_ms` brackets tower + scout + host assembly; serialized,
        # the first two are separately clocked, so the remainder is the fusion.
        fusion: float = float(t["vision_scout_ms"]) - vision - scout
        axis: float = float(t["generate_ttft_ms"]) - scout - dpc
        bands: dict[str, float] = {name: 0.0 for name in BAND_ORDER}
        bands["Vision encoder"] = vision
        bands["Compact / pack"] = fusion + splice
        bands["LLM to first token"] = axis - vision - fusion - splice
        bands["band residual"] = axis - sum(bands.values())
        acc.add(axis, bands)
    if acc.n == 0:
        return None
    return acc.finish(MVBENCH_VANILLA_SRC, "ours_dense", MVBENCH_TASK)


def _load_m331_mvbench_band_cells_uncached() -> tuple[list[CellBands], list[str]]:
    """Decompose every selected MVBench cell into mean bands.

    Includes two arms that :func:`load_m331_mvbench_rows` cannot return, because
    a BAR needs only a mean where a :class:`Row` needs a per-document value:

    * **AutoGaze**, banded from its logs by :func:`_mvbench_nvila_band_cell`.
      Its ``doc_id`` is ambiguous across MVBench's 20 subtasks, which defeats a
      per-document row but not a mean. Its axis is an upper bound -- see that
      function -- and the note below says so.
    * **the dense anchor**, derived by :func:`_mvbench_vanilla_band_cell` from
      Vista's serialized retention-1.0 cell.

    Returns:
        tuple[list[CellBands], list[str]]: ``(cells, notes)``.
    """
    root: Path = m331_results_root()
    cells, notes = m331_selected_cells(root)
    out: list[CellBands] = []
    skips: list[tuple[str, int, int]] = []
    if not cells:
        return out, notes
    notes.append(
        "MVBench AutoGaze bars are an UPPER BOUND: no measured AutoGaze H2D "
        f"exists at {MVBENCH_FRAMES} frames, so nothing is subtracted for the "
        "host-to-device copy and the bar is high by roughly 100 ms, "
        "concentrated in its Pruner band. Frontier ROWS still carry no axis "
        "for this arm; a bar is a mean and needs no per-document attribution."
    )
    notes.append(
        f"MVBench dense bar derived from `{MVBENCH_VANILLA_SRC}` by removing "
        "the scorer and select/DPC bands from Vista's serialized retention-1.0 "
        "cell -- at retention 1.0 the pruner keeps every token, so what is "
        "removed provably changed nothing."
    )
    _vanilla: Optional[CellBands] = _mvbench_vanilla_band_cell(root)
    if _vanilla is None:
        notes.append(
            f"MVBench dense bar OMITTED: `{MVBENCH_VANILLA_SRC}` has no usable "
            "timings."
        )
    else:
        out.append(_vanilla)
    for cell, system in sorted(cells.items()):
        if system == "nvila":
            banded_cell: Optional[CellBands] = _mvbench_nvila_band_cell(cell)
            if banded_cell is None:
                notes.append(f"{cell}: no AutoGaze log line parsed -- omitted")
            else:
                out.append(banded_cell)
            continue
        cell_dir: Path = root / cell
        newest: dict[tuple[str, int], Path] = _m331_newest_results(
            cell_dir, notes, cell
        )
        if not newest:
            continue
        timings: dict[tuple[str, int], dict[str, Any]] = _m331_cell_timings(
            cell_dir / "timings"
        )
        acc: _BandAccum = _BandAccum()
        skipped: int = 0
        for (subtask, _slice_id), res in sorted(newest.items()):
            try:
                payload: dict[str, Any] = json.loads(res.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            for rec in payload.get("logs") or []:
                t: Optional[dict[str, Any]] = timings.get(
                    (subtask, int(rec.get("doc_id", -1)))
                )
                if t is None or "error" in t:
                    skipped += 1
                    continue
                banded = band_values(system, t)
                if banded is None:
                    skipped += 1
                    continue
                acc.add(banded[0], banded[1])
        if acc.n == 0:
            notes.append(f"{cell}: no MVBench document could be banded -- omitted")
            continue
        if skipped:
            skips.append((cell, skipped, skipped + acc.n))
        out.append(acc.finish(cell, system, MVBENCH_TASK))
    return out, notes + _untimed_note("MVBench bands", skips)


def _bandcells_to_payload(cells: list[CellBands], notes: list[str]) -> dict[str, Any]:
    """Columnarise banded cells for the cache.

    Args:
        cells (list[CellBands]): Aggregates to store.
        notes (list[str]): The loader's disclosures.

    Returns:
        dict[str, Any]: The cache payload. Bands are stored as one column per
        :data:`BAND_ORDER` entry under ``"bands"``, so a renamed band shows up
        as a missing column and is rejected rather than silently read as 0.0.
    """
    return {
        "n": len(cells),
        "cell": [c.cell for c in cells],
        "system": [c.system for c in cells],
        "task": [c.task for c in cells],
        "docs": [c.docs for c in cells],
        "axis_ms": [c.axis_ms for c in cells],
        "residual_ms": [c.residual_ms for c in cells],
        "max_abs_residual_ms": [c.max_abs_residual_ms for c in cells],
        "negative_band_docs": [c.negative_band_docs for c in cells],
        "bands": {name: [c.bands[name] for c in cells] for name in BAND_ORDER},
        "notes": notes,
    }


def _bandcells_from_payload(
    payload: dict[str, Any],
) -> Optional[tuple[list[CellBands], list[str]]]:
    """Rebuild banded cells from a cache payload.

    Args:
        payload (dict[str, Any]): The stored payload.

    Returns:
        tuple[list[CellBands], list[str]] | None: ``None`` when the payload is
        malformed or its band set does not match :data:`BAND_ORDER`, which the
        caller turns into a rebuild.
    """
    n: Any = payload.get("n")
    notes: Any = payload.get("notes")
    stored_bands: Any = payload.get("bands")
    if not isinstance(n, int) or not isinstance(notes, list):
        return None
    if not isinstance(stored_bands, dict) or set(stored_bands) != set(BAND_ORDER):
        return None
    columns: dict[str, Any] = {}
    for key in (
        "cell",
        "system",
        "task",
        "docs",
        "axis_ms",
        "residual_ms",
        "max_abs_residual_ms",
        "negative_band_docs",
    ):
        column: Any = payload.get(key)
        if not isinstance(column, list) or len(column) != n:
            return None
        columns[key] = column
    for name in BAND_ORDER:
        band_column: Any = stored_bands[name]
        if not isinstance(band_column, list) or len(band_column) != n:
            return None
    cells: list[CellBands] = [
        CellBands(
            cell=str(columns["cell"][i]),
            system=str(columns["system"][i]),
            task=str(columns["task"][i]),
            docs=int(columns["docs"][i]),
            axis_ms=float(columns["axis_ms"][i]),
            bands={name: float(stored_bands[name][i]) for name in BAND_ORDER},
            residual_ms=float(columns["residual_ms"][i]),
            max_abs_residual_ms=float(columns["max_abs_residual_ms"][i]),
            negative_band_docs=int(columns["negative_band_docs"][i]),
        )
        for i in range(n)
    ]
    return cells, [str(x) for x in notes]


def load_band_cells(*, rebuild: bool = False) -> tuple[list[CellBands], list[str]]:
    """Mean per-stage bands for every v2 cell x task.

    Args:
        rebuild (bool): Ignore any cached payload and re-parse.

    Returns:
        tuple[list[CellBands], list[str]]: ``(cells, notes)``. The notes carry
        the same disclosures the row loader produces plus the cache path taken.
    """
    mode: str = _cache_mode(rebuild)
    if mode == "off":
        cells, notes = _load_band_cells_uncached()
        return cells, notes + [f"cache BYPASSED ({CACHE_ENV}=off); parsed from disk"]
    fingerprint: Fingerprint = fingerprint_v2()
    if mode == "use":
        hit: Optional[dict[str, Any]] = _cache_load("v2_bands", fingerprint)
        if hit is not None:
            decoded = _bandcells_from_payload(hit["payload"])
            if decoded is not None:
                return decoded[0], decoded[1] + [
                    _cache_note("v2_bands", hit, fingerprint)
                ]
    cells, notes = _load_band_cells_uncached()
    _cache_store("v2_bands", fingerprint, _bandcells_to_payload(cells, notes))
    return cells, notes + [_cache_note("v2_bands", None, fingerprint)]


def load_m331_mvbench_band_cells(
    *, rebuild: bool = False
) -> tuple[list[CellBands], list[str]]:
    """Mean per-stage bands for every selected MVBench cell.

    Args:
        rebuild (bool): Ignore any cached payload and re-parse.

    Returns:
        tuple[list[CellBands], list[str]]: ``(cells, notes)``.
    """
    mode: str = _cache_mode(rebuild)
    if mode == "off":
        cells, notes = _load_m331_mvbench_band_cells_uncached()
        return cells, notes + [f"cache BYPASSED ({CACHE_ENV}=off); parsed from disk"]
    fingerprint: Fingerprint = fingerprint_m331()
    if mode == "use":
        hit: Optional[dict[str, Any]] = _cache_load("m331_mvbench_bands", fingerprint)
        if hit is not None:
            decoded = _bandcells_from_payload(hit["payload"])
            if decoded is not None:
                return decoded[0], decoded[1] + [
                    _cache_note("m331_mvbench_bands", hit, fingerprint)
                ]
    cells, notes = _load_m331_mvbench_band_cells_uncached()
    _cache_store("m331_mvbench_bands", fingerprint, _bandcells_to_payload(cells, notes))
    return cells, notes + [_cache_note("m331_mvbench_bands", None, fingerprint)]
