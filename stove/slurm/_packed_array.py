# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Render a SLURM array that optionally *packs* P slices onto one allocation.

Motivation
----------
The house eval shape is an ``0-(N-1)`` array of 1-GPU tasks, one slice each.
That scatters a sweep across ~38 partially-occupied nodes and blocks anyone who
needs a whole node. The *packed* shape instead requests P GPUs per task and
runs P slices concurrently inside it, as background subshells pinned with
``CUDA_VISIBLE_DEVICES``. The per-slice command is UNCHANGED -- it is simply
invoked P times, each with its own GPU, slice index and output file.

This module renders **both** shapes from one code path (:func:`render_packed_array`)
so they cannot drift, and takes the per-slice shell as a callback
(:class:`SliceContext` -> ``str``) so different experiments can pack different
work. M2.4's benchmark sweep and M1.4.6 are the current callers.

Load-bearing details (do not "simplify" these)
----------------------------------------------
* **Device pinning, not ``srun`` steps.** Allocating per-step with
  ``srun --exclusive --gpus-per-task=1`` inside an ``sbatch`` is the usual way
  this pattern breaks: SLURM silently serialises the steps, so packing looks
  P times *slower* instead of free.
* **Per-PID ``wait``.** A bare ``wait`` returns only the LAST child's status, so
  a failed slice would exit 0 and the job would look successful. The rendered
  body collects PIDs and waits on each, OR-ing failures into ``RC``.
* **Historical ``_s<slice>_`` log names.** Under packing ``%a`` is the *pack*
  index, so the sbatch-level logs are named ``_p%a_``; each slice still
  redirects its own stdout/stderr to ``_s<slice>_``, because every monitor,
  failure classifier and verification glob keys on that pattern.
* **Per-slice progress + an aggregator.** All P slices of a pack share
  ``SLURM_ARRAY_TASK_ID``, so they would overwrite one another's
  ``$STOVE_ARTIFACTS/_progress/<jobref>.progress``. Each writes
  ``<jobref>.s<slice>.progress`` instead (via ``STOVE_PROGRESS_SUFFIX``), and a
  background loop republishes their mean at the historical path every 30 s so
  pre-packing monitors keep working.

Like the rest of :mod:`stove.slurm`, this is a pure text builder: no
filesystem, no ``subprocess``, no ``stove.paths``. Callers resolve their own
absolute log/result paths and pass the baked strings in.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import NamedTuple

from stove.slurm._sbatch import DEFAULT_PARTITION, render_run_step, render_sbatch_header
from stove.slurm._source_snapshot import SourceSnapshot

# Shell variable holding the *global* slice index inside a packed body. The
# unpacked shape has no such variable -- its slice index IS the array task id.
PACK_SLICE_VAR: str = "SLICE"
# Indent applied to every line of a packed slice body (it lives inside a
# ``( ... ) &`` subshell nested in a ``for`` loop).
PACK_INDENT: str = "    "
# Extra indent for the per-slice ``> log`` / ``2> log`` redirect continuation
# lines, on top of the body's own indent. Six spaces matches the house
# ``python -m eval \`` continuation layout, so the redirect lines line up with
# the flags above them.
_REDIRECT_INDENT: str = "      "
# Seconds between progress-aggregation passes in the packed body.
_AGGREGATE_PERIOD_S: int = 30
# Accepted Slurm array form: comma-separated indices/ranges, optional positive
# range steps, and one optional positive concurrency limit at the very end.
# A character whitelist is intentional: this value is emitted into an SBATCH
# directive, so whitespace and shell-significant text must never pass through.
_ARRAY_OVERRIDE_PATTERN: re.Pattern[str] = re.compile(
    r"[0-9]+(?:-[0-9]+(?::[0-9]+)?)?"
    r"(?:,[0-9]+(?:-[0-9]+(?::[0-9]+)?)?)*"
    r"(?:%[0-9]+)?"
)


class SliceContext(NamedTuple):
    """Everything a slice body needs in order to render for either shape.

    These are exactly the four things that differ between the unpacked and
    packed shapes; the body callback is otherwise shape-agnostic, which is what
    lets one body serve both.

    Attributes:
        slice_expr (str): Shell *variable name* (no ``$``) holding this slice's
            index -- ``"SLURM_ARRAY_TASK_ID"`` unpacked, ``"SLICE"`` packed.
            The body interpolates it (``f"${{{ctx.slice_expr}}}"`` /
            ``f"${ctx.slice_expr}"``); it is resolved at runtime, not here.
        device (str | None): Value for ``CUDA_VISIBLE_DEVICES`` (``"$K"`` in a
            pack). ``None`` in the unpacked shape, where the task owns its only
            GPU and the variable must be left alone. Bodies also use
            ``device is not None`` as the "am I packed?" test for pack-only
            extras such as ``STOVE_PROGRESS_SUFFIX``.
        redirect (str): Shell redirection suffix to append to the slice's main
            command, sending its stdout/stderr to the historical ``_s<slice>_``
            log names. Begins with a `` \\`` line continuation, so the body must
            append it to a continuable command line (and emit the newline
            itself). Empty in the unpacked shape, where sbatch's own
            ``--output``/``--error`` already carry that name.
        indent (str): Leading whitespace for every line the body emits
            (:data:`PACK_INDENT` packed, ``""`` unpacked).
    """

    slice_expr: str
    device: str | None
    redirect: str
    indent: str


def _validate_array_override(array_override: str) -> None:
    """Reject values that are not a safe, valid Slurm array expression.

    This deliberately validates only Slurm syntax and local range semantics.
    It does not compare task indices with ``num_slices`` because callers use
    overrides to select scheduler-known subsets in pack units.

    Args:
        array_override (str): Candidate ``--array`` value.

    Returns:
        None.

    Raises:
        ValueError: If the value is malformed, contains unsafe characters, has
            a descending range, or uses a zero step/concurrency limit.
    """
    expected: str = (
        "comma-separated non-negative indices/ranges, optional positive range "
        "steps, and an optional positive trailing % concurrency limit"
    )
    if _ARRAY_OVERRIDE_PATTERN.fullmatch(array_override) is None:
        raise ValueError(
            f"invalid array_override={array_override!r}; expected {expected}"
        )

    array_spec, has_concurrency, concurrency_text = array_override.partition("%")
    if has_concurrency and int(concurrency_text) < 1:
        raise ValueError(
            f"invalid array_override={array_override!r}; concurrency must be >=1"
        )

    for element in array_spec.split(","):
        start_text, has_range, range_tail = element.partition("-")
        if not has_range:
            continue
        end_text, has_step, step_text = range_tail.partition(":")
        if int(start_text) > int(end_text):
            raise ValueError(
                f"invalid array_override={array_override!r}; ranges must ascend"
            )
        if has_step and int(step_text) < 1:
            raise ValueError(
                f"invalid array_override={array_override!r}; range step must be >=1"
            )


def _pack_wrapper(
    *,
    slices_per_job: int,
    inner: str,
) -> str:
    """Wrap an indented slice body in the P-way fan-out / progress / wait shell.

    Args:
        slices_per_job (int): Slices per allocation (``P``), always ``> 1`` here.
        inner (str): The rendered slice body, already indented by
            :data:`PACK_INDENT` and newline-terminated.

    Returns:
        str: The packed body (progress seeding, aggregator, fan-out, per-PID
        wait, ``exit $RC``).
    """
    last: int = slices_per_job - 1
    # Global slice index for pack member K. Repeated verbatim in the progress
    # seeding loop and the fan-out loop so the two cannot disagree.
    slice_arith: str = f"SLURM_ARRAY_TASK_ID * {slices_per_job} + K"
    # Enumerate this pack's files instead of scanning the shared historical
    # progress directory on Lustre, where glob expansion can take minutes.
    aggregate_inputs: str = " ".join(
        f'"$PROG/$PREF.s$(( SLURM_ARRAY_TASK_ID * {slices_per_job} + {offset} )).progress"'
        for offset in range(slices_per_job)
    )
    return (
        f"# Pack {slices_per_job} slices onto one allocation, one GPU each.\n"
        # A monitor written before packing reads the historical
        # <jobref>.progress. Packed slices write <jobref>.sN.progress
        # instead, so such a monitor sees NOTHING for a packed job. Keep the
        # old path alive as the mean of the per-slice files. A slice the
        # skip-guard skips is 100% done by definition and seeds its file
        # with 100, so all P files always exist and the mean is honest --
        # otherwise a job with 6 of 8 skipped would read ~20% instead of
        # ~80%.
        + 'PROG="${STOVE_ARTIFACTS:-}/_progress"\n'
        + 'PREF="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"\n'
        + 'mkdir -p "$PROG" 2>/dev/null || true\n'
        + f"for K in $(seq 0 {last}); do\n"
        + f"  printf '0.00' > \"$PROG/$PREF.s$(( {slice_arith} )).progress\" 2>/dev/null || true\n"
        + "done\n"
        # Atomic republish (.tmp + mv -f) so a poller never reads a half-written
        # mean. `|| true` throughout: progress reporting must never fail a job.
        + "_aggregate() {\n"
        + '  awk \'{s+=$1; n++} END {if (n) printf "%.2f", s/n; else print "0.00"}\' '
        + aggregate_inputs
        + ' 2>/dev/null > "$PROG/$PREF.progress.tmp" \\\n'
        + '    && mv -f "$PROG/$PREF.progress.tmp" "$PROG/$PREF.progress" 2>/dev/null || true\n'
        + "}\n"
        + f"( while :; do sleep {_AGGREGATE_PERIOD_S}; _aggregate; done ) &\n"
        + "AGG_PID=$!\n"
        + "declare -a PIDS=()\n"
        + f"for K in $(seq 0 {last}); do\n"
        + f"  {PACK_SLICE_VAR}=$(( {slice_arith} ))\n"
        + "  (\n"
        + inner
        + "  ) &\n"
        + "  PIDS+=($!)\n"
        + "done\n\n"
        + "# Bare `wait` returns only the LAST child's status, so a failed\n"
        + "# slice would exit 0 and look successful -- the exit-0-is-not-success\n"
        + "# trap. Wait on each pid and propagate any failure.\n"
        + "RC=0\n"
        + 'for P in "${PIDS[@]}"; do wait "$P" || RC=1; done\n'
        + 'kill "$AGG_PID" 2>/dev/null || true\n'
        + "_aggregate\n"
        + "exit $RC\n"
    )


def render_packed_array(
    *,
    job_name: str,
    num_slices: int,
    slices_per_job: int,
    mem_per_slice: str,
    walltime: str,
    log_prefix: str,
    slice_body: Callable[[SliceContext], str],
    conda_env: str,
    project_root: str,
    source_snapshot: SourceSnapshot | None = None,
    qos: str | None = None,
    partition: str | None = DEFAULT_PARTITION,
    cpus_per_task: int | str = 16,
    preamble: str = "",
    trailing_lines: Sequence[str] = (),
    array_override: str | None = None,
) -> str:
    """Render a complete slice-sharded SLURM array script, packed or not.

    Two shapes, selected by ``slices_per_job``:

    *Unpacked* (``1``) -- an ``0-(num_slices-1)`` array of 1-GPU tasks, one
    slice body each, run directly at the top level of the script.

    *Packed* (``P > 1``) -- an ``0-(num_slices/P - 1)`` array of P-GPU tasks,
    each running P slice bodies concurrently as background subshells pinned to
    one GPU apiece. See the module docstring for the subtleties this preserves
    (device pinning over ``srun`` steps, per-PID ``wait``, ``_s<slice>_`` log
    names, per-slice progress + aggregator).

    The two shapes differ only in: the sbatch log-name infix (``_s%a_`` vs
    ``_p%a_``), whether ``mem_per_slice`` is scaled, the injected
    ``--nodes``/``--ntasks`` directives, the pack wrapper around the body, and
    the :class:`SliceContext` handed to ``slice_body``. Everything else --
    including ``--array``, which is ``0-(num_slices/P - 1)`` in both (``P=1``
    makes that ``0-(num_slices-1)``) -- is shared, which is the point: one code
    path so the shapes cannot drift.

    Args:
        job_name (str): ``--job-name`` value.
        num_slices (int): Total slices the work is sharded across.
        slices_per_job (int): Slices per allocation (``P``); must be ``>= 1``
            and divide ``num_slices`` exactly.
        mem_per_slice (str): ``--mem`` PER SLICE (e.g. ``"128G"``). Passed
            through verbatim when unpacked; when packed it must be ``<int>G``
            and is scaled by ``P`` (a node is ~2 TB / 8 GPUs, so P x 128 G stays
            proportional to P x 1 GPU).
        walltime (str): ``--time`` value (``HH:MM:SS``).
        log_prefix (str): Absolute log path *stem*, e.g.
            ``f"{logs_root}/bench_{label}"``. The renderer appends
            ``_s%a_%j.{out,err}`` (unpacked) / ``_p%a_%j.{out,err}`` (packed)
            for sbatch, and ``_s${SLICE}_${SLURM_JOB_ID}.{out,err}`` for each
            packed slice's own redirect.
        slice_body (Callable[[SliceContext], str]): Renders one slice's shell.
            Called once per shape (once total unpacked, once for the shared
            packed body -- the pack loop reuses it for all P members), and must
            return newline-terminated text with every line prefixed by
            ``ctx.indent``.
        conda_env (str): Conda env for the ``render_run_step`` preamble.
        project_root (str): Directory the job ``cd``s into.
        source_snapshot (SourceSnapshot | None): Authenticated immutable source
            bound to ``project_root``. ``None`` emits a fail-closed script.
        qos (str | None): ``--qos`` value; ``None`` omits the directive.
        partition (str | None): ``--partition`` value; ``None`` omits it.
        cpus_per_task (int | str): ``--cpus-per-task`` value. Deliberately NOT
            scaled by ``P``: it is already the whole-node-ish house default.
        preamble (str): Shell emitted before the slice work (exports, symlinks,
            ...). Prepended verbatim to the body, so it should end in a newline.
        trailing_lines (Sequence[str]): Extra raw ``#SBATCH`` lines, appended
            AFTER the ``--nodes``/``--ntasks`` the packer injects (e.g.
            ``--requeue`` / ``--open-mode=append`` for a preemptible job).
        array_override (str | None): Replace the computed ``--array`` range with
            this literal (in **PACK** units when packed, slice units when not).
            ``None`` keeps the default full sweep ``0-(num_slices/P - 1)``.
            Accepted syntax is a comma-separated list of non-negative indices
            and ascending ranges, with optional positive range steps and one
            optional positive trailing concurrency limit (for example,
            ``"0,2-8:2%3"``). Whitespace and shell-significant characters are
            rejected.

            For re-firing part of a sweep. The default covers every slice from
            0, which is wrong when some slices are already done or still
            running: M3.3 v3 fires slices 0-7 and 8-15 as separate waves, so
            re-packing only the untouched half needs ``"2-3"`` at ``P=4``, and
            emitting ``"0-3"`` there would re-queue live work. The slice
            arithmetic (``SLURM_ARRAY_TASK_ID * P + K``) is unchanged and still
            keyed on the pack index, so an overridden range maps to exactly the
            slices that range denotes -- no offset bookkeeping for the caller.

            NOT validated against ``num_slices``: a caller re-firing a subset
            legitimately knows more than this function does about which packs
            are wanted. Get it wrong and you re-run finished slices (the
            per-slice skip-guard makes that cheap) or miss some (it does not).

    Returns:
        str: Complete ``.gen.slurm`` contents (header + run step + body).

    Raises:
        ValueError: If ``slices_per_job`` is ``< 1`` or does not divide
            ``num_slices`` (which would silently drop or duplicate slices), or
            if ``num_slices < 1`` (which renders an empty/invalid ``--array``),
            or if ``array_override`` is not a safe, valid Slurm array value.
    """
    if slices_per_job < 1 or num_slices % slices_per_job:
        raise ValueError(
            f"slices_per_job={slices_per_job} must be >=1 and divide "
            f"num_slices={num_slices}; otherwise slices are dropped or run twice"
        )
    if num_slices < 1:
        raise ValueError(f"num_slices={num_slices} must be >=1")
    if array_override is not None:
        _validate_array_override(array_override)

    packs: int = num_slices // slices_per_job
    packed: bool = slices_per_job > 1
    # Under packing %a is the PACK index, so the sbatch-level logs say _p%a_ and
    # each slice redirects its own to the historical _s<slice>_ name below.
    infix: str = "_p%a_%j" if packed else "_s%a_%j"

    extra: list[str] = list(trailing_lines)
    if packed:
        # Per-slice memory scaled to the pack. int() (not float) is deliberate:
        # a non-"<int>G" value is a config mistake and should fail loudly here
        # rather than silently under-request on the node.
        mem: str = f"{int(str(mem_per_slice).rstrip('Gg')) * slices_per_job}G"
        # One node, P tasks -- the pack must not be split across nodes, since
        # the subshells share a filesystem-local GPU set.
        extra = ["#SBATCH --nodes=1", f"#SBATCH --ntasks={slices_per_job}"] + extra
    else:
        mem = mem_per_slice

    header: str = render_sbatch_header(
        job_name=job_name,
        partition=partition,
        qos=qos,
        gres=f"gpu:{slices_per_job}",
        cpus_per_task=cpus_per_task,
        mem=mem,
        time=walltime,
        array=array_override if array_override is not None else f"0-{packs - 1}",
        output=f"{log_prefix}{infix}.out",
        error=f"{log_prefix}{infix}.err",
        trailing_lines=extra,
    )

    if packed:
        # Each slice writes its OWN _s<slice>_ log: %a is now the PACK index, and
        # every monitor's failure classifier and verification glob keys on the
        # _s<slice>_ pattern.
        cont: str = PACK_INDENT + _REDIRECT_INDENT
        stem: str = f"{log_prefix}_s${{{PACK_SLICE_VAR}}}_${{SLURM_JOB_ID}}"
        redirect: str = f" \\\n{cont}> {stem}.out \\\n{cont}2> {stem}.err"
        body: str = preamble + _pack_wrapper(
            slices_per_job=slices_per_job,
            inner=slice_body(
                SliceContext(
                    slice_expr=PACK_SLICE_VAR,
                    device="$K",  # index WITHIN the allocation, not a global GPU id
                    redirect=redirect,
                    indent=PACK_INDENT,
                )
            ),
        )
    else:
        body = preamble + slice_body(
            SliceContext(
                slice_expr="SLURM_ARRAY_TASK_ID",
                device=None,
                redirect="",
                indent="",
            )
        )

    # render_sbatch_header / render_run_step return text with NO trailing
    # newline, so the "\n\n" joins are what separate the three blocks.
    return (
        header
        + "\n\n"
        + render_run_step(
            conda_env,
            project_root,
            source_snapshot=source_snapshot,
        )
        + "\n\n"
        + body
    )
