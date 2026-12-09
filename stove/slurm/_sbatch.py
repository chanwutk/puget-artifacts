# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pure string builders for the SLURM script boilerplate shared across the
``exprs/<X>/gen_slurm*.py`` emitters.

These helpers are *pure* text constructors: they take explicit values and
return a string. They do **not** touch the filesystem, ``subprocess``, or
``stove.paths`` (callers resolve ``logs_dir(...)`` themselves and pass the
already-baked ``output`` / ``error`` path strings in), so this module imports
cleanly on the GPU-free HPC login node with no compute allocation.

Two-phase templating note
-------------------------
The emitters build a template string with ``{placeholder}`` tokens and later
call ``str.format(...)`` on it. These builders preserve any ``{...}`` that
appears in the *values* passed in (they only ever interpolate the value
verbatim), so a call like::

    render_sbatch_header(job_name="m15m5_{cell}", output="{logs}/x_%j.out", ...)

returns a header block that still contains the literal ``{cell}`` / ``{logs}``
tokens, ready for the emitter's later ``.format(cell=..., logs=...)`` pass.

The returned block has **no trailing newline** and begins with the
``#!/bin/bash`` shebang, so an emitter composes a full script as::

    TEMPLATE = render_sbatch_header(...) + "\\n\\n" + render_run_step(...) + "\\n\\n" + BODY
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from pathlib import Path
from string import Formatter

from stove.slurm._source_snapshot import SourceSnapshot, SourceSnapshotError

# Fixed partition for every job in this project (our cluster only exposes
# the ``h200`` partition for GPU work). Kept as the default so callers rarely
# pass it; set ``partition=None`` for the few legacy scripts that omit the
# directive entirely.
DEFAULT_PARTITION = "h200"

# These variables can make an interpreter load code before the canonical source
# guard runs.  They are rejected in ``#SBATCH --export`` directives and command
# line scheduler options; the submit primitive also removes inherited copies.
UNSAFE_PREEXEC_ENVIRONMENT_VARIABLES: frozenset[str] = frozenset(
    {
        "BASH_ENV",
        "ENV",
        "LD_AUDIT",
        "LD_PRELOAD",
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONSTARTUP",
    }
)
# Value-free options may precede the private script without an explicit ``--``.
# All other options must use ``--name=value`` or be followed by a value and a
# terminal delimiter, so ``sbatch`` cannot consume the authenticated script as
# an option value and execute a later script argument instead.
SBATCH_VALUE_FREE_OPTIONS: frozenset[str] = frozenset(
    {
        "--contiguous",
        "--exclusive",
        "--hold",
        "--ignore-pbs",
        "--kill-on-invalid-dep",
        "--no-kill",
        "--no-requeue",
        "--overcommit",
        "--oversubscribe",
        "--parsable",
        "--quiet",
        "--requeue",
        "--spread-job",
        "--test-only",
        "--use-min-nodes",
        "--verbose",
        "--wait",
    }
)

# Only these inert setup commands may precede the authenticated source guard.
_ALLOWED_PRE_GUARD_SETUP: re.Pattern[str] = re.compile(
    r"(?:source ~?/\.bash_profile|set -(?:euo pipefail|e|u|o pipefail)|"
    r"umask [0-7]+)"
)

# Punctuation is emitted as standalone tokens by the suffix lexer. Newlines
# are marked as semicolons before lexing so comments cannot swallow the command
# boundary that follows them.
_SHELL_PUNCTUATION: str = ";&|()<>"
# Kept inside quoted words through ``shlex`` so reserved punctuation/keywords
# can be distinguished from quoted command names, whose value still executes.
_SHELL_QUOTE_MARKER: str = "\ue000"
# Marks shell words whose value depends on parameter, arithmetic, command,
# backtick, pathname, or brace expansion. A dynamic value is safe as an
# ordinary argument, but not as a command word: it could expand to ``cd`` or
# another context-changing command that the static scanner would otherwise
# miss.
_SHELL_EXPANSION_MARKER: str = "\ue001"
# Keep recursive parsing comfortably below Python's recursion limit. Generated
# SLURM scripts have shallow shell structure, so reaching this bound is itself
# evidence that the validator should fail closed.
_MAX_SHELL_SUBSTITUTION_DEPTH: int = 64
_SHELL_COMMAND_BOUNDARIES: frozenset[str] = frozenset(
    {";", ";;", ";&", ";;&", "&", "&&", "|", "|&", "||", "(", ")"}
)

_SHELL_COMMAND_PREFIXES: frozenset[str] = frozenset(
    {"!", "{", "}", "do", "elif", "else", "if", "then", "time", "until", "while"}
)
_SHELL_COMMAND_WRAPPERS: frozenset[str] = frozenset({"builtin", "command"})
_SHELL_ASSIGNMENT_BUILTINS: frozenset[str] = frozenset(
    {"declare", "export", "local", "readonly", "typeset"}
)
# These assignment builtins can create a reference to STOVE_SOURCE_ROOT, after
# which a harmless-looking assignment to the alias would rebind the guard.
_SHELL_NAMEREF_BUILTINS: frozenset[str] = frozenset({"declare", "local", "typeset"})
# These builtins write a caller-selected variable in the current shell. Their
# option/operand grammars are deliberately rejected wholesale instead of being
# partially interpreted by the source-root validator.
_SHELL_VARIABLE_SETTING_COMMANDS: frozenset[str] = frozenset(
    {"getopts", "mapfile", "read", "readarray"}
)
# These commands can leave the authenticated cwd or execute an unvalidated
# shell or wrapper that selects a different execution context. The latter are
# deliberately rejected as commands rather than partially interpreting their
# command-string/options grammar; fail-closed validation must not mistake an
# opaque nested shell payload for inert data.
_POST_GUARD_CONTEXT_COMMANDS: frozenset[str] = frozenset(
    {
        ".",
        "alias",
        "bash",
        "cd",
        "chroot",
        "coproc",
        "dash",
        "enable",
        "env",
        "eval",
        "exec",
        "fish",
        "flock",
        "ionice",
        "ksh",
        "nice",
        "nsenter",
        "numactl",
        "nohup",
        "popd",
        "prlimit",
        "pushd",
        "runuser",
        "setpriv",
        "setsid",
        "sh",
        "shopt",
        "source",
        "srun",
        "stdbuf",
        "su",
        "sudo",
        "systemd-run",
        "taskset",
        "tcsh",
        "timeout",
        "trap",
        "unalias",
        "unshare",
        "watch",
        "xargs",
        "zsh",
    }
)
_SHELL_REDIRECTIONS: frozenset[str] = frozenset(
    {"<", ">", "<<", ">>", "<<<", "<&", ">&", "<>", ">|", "&>", "&>>"}
)
_SHELL_ASSIGNMENT: re.Pattern[str] = re.compile(
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?:\[[^]]+\])?(?:\+)?=.*", re.DOTALL
)
# Two-phase generators fill these whole-word fields only after this helper has
# assembled their templates. The final submission validator still requires the
# substituted value to be one canonical shell literal.
_SHELL_TEMPLATE_FIELD: re.Pattern[str] = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*\}")
_SOURCE_ROOT_ASSIGNMENT: re.Pattern[str] = re.compile(
    r"STOVE_SOURCE_ROOT(?:\[[^]]+\])?\+?=.*", re.DOTALL
)
_SHELL_PUNCTUATION_TOKEN: re.Pattern[str] = re.compile(
    r";;&|&>>|<<<|&&|\|\||;;|;&|\|&|<<|>>|<&|>&|<>|>\||&>|\(\(|\)\)|\(\)|[;&|()<>]"
)


class _ReservedShellQuoteMarkerError(ValueError):
    """Raised when source text collides with the internal quote sentinel."""


class _UnsupportedShellDollarQuoteError(ValueError):
    """Raised when shell text uses a dollar-quoted word we cannot emulate."""


def render_sbatch_header(
    *,
    job_name: str,
    cpus_per_task: int | str,
    mem: str,
    time: str,
    output: str,
    error: str,
    partition: str | None = DEFAULT_PARTITION,
    qos: str | None = None,
    gres: str | None = None,
    nodes: int | None = None,
    ntasks: int | None = None,
    array: str | None = None,
    gres_before_nodes: bool = False,
    trailing_lines: Sequence[str] = (),
) -> str:
    """Render the ``#!/bin/bash`` shebang + ``#SBATCH`` directive block.

    Emits directives in the canonical order used across the project's
    emitters::

        #!/bin/bash
        #SBATCH --job-name=<job_name>
        #SBATCH --partition=<partition>       # omitted if partition is None
        #SBATCH --qos=<qos>                   # omitted if qos is None
        #SBATCH --nodes=<nodes>               # omitted if nodes is None
        #SBATCH --ntasks=<ntasks>             # omitted if ntasks is None
        #SBATCH --gres=<gres>                 # omitted if gres is None
        #SBATCH --cpus-per-task=<cpus_per_task>
        #SBATCH --mem=<mem>
        #SBATCH --time=<time>
        #SBATCH --array=<array>               # omitted if array is None
        #SBATCH --output=<output>
        #SBATCH --error=<error>
        <trailing_lines...>                   # extra raw lines, verbatim

    Args:
        job_name: value for ``--job-name`` (may contain ``{...}`` tokens).
        cpus_per_task: value for ``--cpus-per-task``. Usually an ``int``, but a
            ``str`` is accepted so a template can pass a ``{cpus}`` placeholder
            for the emitter's later ``.format()`` pass (M1.4.2 / M1.8 train
            templates size CPUs per GPU count).
        mem: value for ``--mem`` (e.g. ``"128G"`` or a ``{placeholder}``).
        time: value for ``--time`` (e.g. ``"01:30:00"``).
        output: full value for ``--output`` (the caller bakes in the absolute
            logs dir + filename pattern, e.g. ``"{logs}/m5_{cell}_s%a_%j.out"``).
        error: full value for ``--error``.
        partition: ``--partition`` value; ``None`` omits the directive (a
            couple of legacy scripts leave it out).
        qos: ``--qos`` value; ``None`` omits it (one legacy script leaves it out).
        gres: ``--gres`` value (e.g. ``"gpu:1"``); ``None`` omits it (CPU jobs).
        nodes: ``--nodes`` value; ``None`` omits it.
        ntasks: ``--ntasks`` value; ``None`` omits it.
        array: ``--array`` value (e.g. ``"0-31"``); ``None`` omits it.
        gres_before_nodes: if True, emit ``--gres`` *before* ``--nodes/--ntasks``
            (M1.8's train templates use this order); default emits
            ``--nodes/--ntasks`` first (M1.4.2's train order + everything else).
        trailing_lines: extra raw lines appended verbatim after ``--error``
            (e.g. a ``# HF_MODEL_ID=...`` comment line).

    Returns:
        The header block joined by ``\\n``, with no trailing newline.
    """
    lines: list[str] = ["#!/bin/bash", f"#SBATCH --job-name={job_name}"]
    if partition is not None:
        lines.append(f"#SBATCH --partition={partition}")
    if qos is not None:
        lines.append(f"#SBATCH --qos={qos}")

    gpu_directives: list[str] = []
    if gres is not None:
        gpu_directives.append(f"#SBATCH --gres={gres}")
    node_directives: list[str] = []
    if nodes is not None:
        node_directives.append(f"#SBATCH --nodes={nodes}")
    if ntasks is not None:
        node_directives.append(f"#SBATCH --ntasks={ntasks}")
    if gres_before_nodes:
        lines.extend(gpu_directives)
        lines.extend(node_directives)
    else:
        lines.extend(node_directives)
        lines.extend(gpu_directives)

    lines.append(f"#SBATCH --cpus-per-task={cpus_per_task}")
    lines.append(f"#SBATCH --mem={mem}")
    lines.append(f"#SBATCH --time={time}")
    if array is not None:
        lines.append(f"#SBATCH --array={array}")
    lines.append(f"#SBATCH --output={output}")
    lines.append(f"#SBATCH --error={error}")
    lines.extend(trailing_lines)
    return "\n".join(lines)


def _render_source_guard(
    project_root: str,
    source_snapshot: SourceSnapshot | None,
) -> list[str]:
    """Render a fail-closed source authentication and ``cd`` block.

    Args:
        project_root (str): Requested execution root, or a replacement-field
            token used by two-phase callers. The authenticated snapshot still
            supplies the concrete root baked into the returned guard.
        source_snapshot (SourceSnapshot | None): Authenticated snapshot when
            this script is safe to execute. ``None`` renders an unconditional
            failure instead of silently entering a mutable checkout.

    Returns:
        list[str]: Shell lines appended after environment setup.

    Raises:
        SourceSnapshotError: ``project_root`` is not a valid template and does
            not identify ``source_snapshot``.
    """
    if source_snapshot is None:
        return [
            "# STOVE_SOURCE_SNAPSHOT=UNBOUND",
            "echo 'ERROR: SLURM script has no authenticated source snapshot; "
            "regenerate it from a clean committed checkout' >&2",
            "exit 78",
        ]
    try:
        parsed_fields: list[tuple[str, str | None, str | None, str | None]] = list(
            Formatter().parse(project_root)
        )
        is_project_root_field: bool = project_root in {
            "{project}",
            "{project_root}",
        }
    except ValueError as error:
        raise SourceSnapshotError(
            f"project_root has an invalid format template: {project_root!r}"
        ) from error
    if not is_project_root_field:
        if any(field_name is not None for _, field_name, _, _ in parsed_fields) or any(
            character in project_root for character in "{}"
        ):
            raise SourceSnapshotError(
                "project_root template must be exactly {project} or "
                f"{{project_root}}, without formatting: {project_root!r}"
            )
        try:
            requested: Path = Path(project_root).expanduser().resolve()
        except (OSError, RuntimeError) as error:
            raise SourceSnapshotError(
                f"project_root cannot be resolved: {project_root!r}"
            ) from error
        if requested != source_snapshot.path:
            raise SourceSnapshotError(
                "project_root must equal the authenticated source snapshot path: "
                f"{requested} != {source_snapshot.path}"
            )
    root: str = shlex.quote(str(source_snapshot.path))
    manifest: str = shlex.quote(str(source_snapshot.manifest_path))
    expected: str = shlex.quote(source_snapshot.manifest_sha256)
    return [
        f"# STOVE_SOURCE_SNAPSHOT_PATH={source_snapshot.path}",
        f"# STOVE_SOURCE_MANIFEST_SHA256={source_snapshot.manifest_sha256}",
        f"export STOVE_SOURCE_ROOT={root}",
        f"export STOVE_SOURCE_MANIFEST={manifest}",
        f"export STOVE_SOURCE_MANIFEST_SHA256={expected}",
        'if [ ! -d "$STOVE_SOURCE_ROOT" ] || [ -L "$STOVE_SOURCE_ROOT" ]; then',
        '  echo "ERROR: immutable source snapshot is missing: $STOVE_SOURCE_ROOT" >&2',
        "  exit 78",
        "fi",
        'if [ ! -f "$STOVE_SOURCE_MANIFEST" ] || '
        '[ -L "$STOVE_SOURCE_MANIFEST" ]; then',
        '  echo "ERROR: source snapshot manifest is missing or linked: '
        '$STOVE_SOURCE_MANIFEST" >&2',
        "  exit 78",
        "fi",
        "if ! printf '%s  %s\\n' \"$STOVE_SOURCE_MANIFEST_SHA256\" "
        '"$STOVE_SOURCE_MANIFEST" | sha256sum --check --status; then',
        '  echo "ERROR: source snapshot manifest authentication failed: '
        '$STOVE_SOURCE_MANIFEST" >&2',
        "  exit 78",
        "fi",
        'if [ -w "$STOVE_SOURCE_ROOT" ]; then',
        '  echo "ERROR: source snapshot root is writable: ' '$STOVE_SOURCE_ROOT" >&2',
        "  exit 78",
        "fi",
        'if ! cd -- "$STOVE_SOURCE_ROOT"; then',
        '  echo "ERROR: cannot enter source snapshot: $STOVE_SOURCE_ROOT" >&2',
        "  exit 78",
        "fi",
        f"printf 'STOVE source commit=%s manifest_sha256=%s root=%s\\n' "
        f"{shlex.quote(source_snapshot.source_commit)} "
        '"$STOVE_SOURCE_MANIFEST_SHA256" "$STOVE_SOURCE_ROOT"',
        "unset STOVE_SOURCE_MANIFEST STOVE_SOURCE_MANIFEST_SHA256",
    ]


def validate_sbatch_options(
    options: Sequence[str],
    *,
    repository_root: Path,
    script: str,
) -> None:
    """Reject scheduler options that can bypass immutable source selection.

    ``sbatch`` options can alter the program that runs (``--wrap``), import an
    arbitrary environment file, or export interpreter hooks that execute before
    the generated script reaches its source guard.  This validation is shared
    by script-header inspection and the exact-byte submission primitive.

    Args:
        options (Sequence[str]): Scheduler arguments or one parsed directive.
        repository_root (Path): Mutable checkout forbidden by the submission.
        script (str): Human-readable script label for diagnostics.

    Returns:
        None.

    Raises:
        SourceSnapshotError: An option can replace/preload code or names the
            mutable checkout.
    """
    normalized: tuple[str, ...] = tuple(options)
    option_tokens: tuple[str, ...]
    has_delimiter: bool
    option_tokens, has_delimiter = _split_sbatch_option_boundary(
        normalized,
        script=script,
    )
    _validate_sbatch_option_value_boundaries(
        option_tokens,
        has_delimiter=has_delimiter,
        script=script,
    )
    mutable_root: str = str(repository_root.expanduser().resolve())
    for index, option in enumerate(normalized):
        _validate_sbatch_option_safety(
            normalized,
            index=index,
            option=option,
            mutable_root=mutable_root,
            script=script,
        )


def _split_sbatch_option_boundary(
    options: tuple[str, ...],
    *,
    script: str,
) -> tuple[tuple[str, ...], bool]:
    """Separate scheduler options from their terminal argument delimiter.

    Args:
        options (tuple[str, ...]): Normalized scheduler arguments.
        script (str): Human-readable script label for diagnostics.

    Returns:
        tuple[tuple[str, ...], bool]: Options before the delimiter and whether
        a valid terminal delimiter was present.

    Raises:
        SourceSnapshotError: ``--`` is duplicated or is not the final token.
    """
    delimiters: list[int] = [
        index for index, option in enumerate(options) if option == "--"
    ]
    if delimiters and delimiters != [len(options) - 1]:
        raise SourceSnapshotError(
            f"SLURM option delimiter must occur once at the option boundary: {script}"
        )
    return (options[:-1], True) if delimiters else (options, False)


def _validate_sbatch_option_value_boundaries(
    options: tuple[str, ...],
    *,
    has_delimiter: bool,
    script: str,
) -> None:
    """Require an unambiguous boundary between options and the script path.

    Args:
        options (tuple[str, ...]): Scheduler options without a terminal ``--``.
        has_delimiter (bool): Whether the caller supplied a valid terminal
            delimiter.
        script (str): Human-readable script label for diagnostics.

    Returns:
        None.

    Raises:
        SourceSnapshotError: An option's value could be mistaken for the
            authenticated script pathname.
    """
    if not has_delimiter:
        ambiguous: list[str] = [
            option
            for option in options
            if option not in SBATCH_VALUE_FREE_OPTIONS
            and not (option.startswith("--") and "=" in option)
        ]
        if ambiguous:
            raise SourceSnapshotError(
                "SLURM options with separate values require a terminal '--' "
                f"before the authenticated script: {script}: {ambiguous[0]!r}"
            )
        return

    index: int = 0
    while index < len(options):
        option: str = options[index]
        if option in SBATCH_VALUE_FREE_OPTIONS or (
            option.startswith("--") and "=" in option
        ):
            index += 1
            continue
        if not option.startswith("-") or index + 1 >= len(options):
            raise SourceSnapshotError(
                f"SLURM options have an ambiguous value boundary: {script}: "
                f"{option!r}"
            )
        value: str = options[index + 1]
        if value.startswith("-"):
            raise SourceSnapshotError(
                f"SLURM separated option values must not resemble options: "
                f"{script}: {option!r} {value!r}"
            )
        index += 2


def _validate_sbatch_option_safety(
    options: tuple[str, ...],
    *,
    index: int,
    option: str,
    mutable_root: str,
    script: str,
) -> None:
    """Reject one scheduler option that can select or preload other code.

    Args:
        options (tuple[str, ...]): Complete normalized scheduler arguments.
        index (int): Index of ``option`` in ``options``.
        option (str): Scheduler token being checked.
        mutable_root (str): Resolved mutable repository path.
        script (str): Human-readable script label for diagnostics.

    Returns:
        None.

    Raises:
        SourceSnapshotError: The option references mutable source or enables a
            pre-guard code-loading mechanism.
    """
    if mutable_root in option:
        raise SourceSnapshotError(
            f"SLURM scheduler options reference the mutable checkout: {script}: "
            f"{option!r}"
        )
    _reject_unsafe_sbatch_option(option, script=script)
    export_value: str | None = _sbatch_export_value(
        options,
        index=index,
        option=option,
    )
    if export_value is not None:
        _validate_sbatch_export_value(export_value, script=script)


def _reject_unsafe_sbatch_option(option: str, *, script: str) -> None:
    """Reject scheduler features that bypass the authenticated script.

    Args:
        option (str): Scheduler token being checked.
        script (str): Human-readable script label for diagnostics.

    Returns:
        None.

    Raises:
        SourceSnapshotError: The token selects a forbidden scheduler feature.
    """
    forbidden: tuple[tuple[str, str], ...] = (
        ("--wrap", "SLURM --wrap bypasses the authenticated script"),
        ("--get-user-env", "SLURM --get-user-env can restore pre-guard code hooks"),
        ("--export-file", "SLURM --export-file can inject pre-guard code"),
    )
    for name, message in forbidden:
        if option == name or option.startswith(f"{name}="):
            raise SourceSnapshotError(f"{message}: {script}")


def _sbatch_export_value(
    options: tuple[str, ...],
    *,
    index: int,
    option: str,
) -> str | None:
    """Return the inline or following value of one ``--export`` option.

    Args:
        options (tuple[str, ...]): Complete normalized scheduler arguments.
        index (int): Index of ``option`` in ``options``.
        option (str): Scheduler token being checked.

    Returns:
        str | None: Export expression, or ``None`` for another option.
    """
    if option == "--export" and index + 1 < len(options):
        return options[index + 1]
    if option.startswith("--export="):
        return option.partition("=")[2]
    return None


def _validate_sbatch_export_value(export_value: str, *, script: str) -> None:
    """Reject environment exports that execute code before the source guard.

    Args:
        export_value (str): Comma-separated ``sbatch --export`` expression.
        script (str): Human-readable script label for diagnostics.

    Returns:
        None.

    Raises:
        SourceSnapshotError: The expression exports an unsafe hook variable.
    """
    exported_names: set[str] = {
        item.partition("=")[0].strip()
        for item in export_value.split(",")
        if item.strip()
    }
    unsafe_names: list[str] = sorted(
        exported_names.intersection(UNSAFE_PREEXEC_ENVIRONMENT_VARIABLES)
    )
    if unsafe_names:
        raise SourceSnapshotError(
            "SLURM environment export can load code before the source guard: "
            f"{script}: {', '.join(unsafe_names)}"
        )


def _canonical_source_guard_span(
    lines: list[str],
    *,
    source_snapshot: SourceSnapshot,
    script: str,
) -> tuple[int, int]:
    """Locate the script's unique canonical source guard.

    Args:
        lines (list[str]): Generated script split into lines.
        source_snapshot (SourceSnapshot): Expected snapshot identity.
        script (str): Human-readable script label for diagnostics.

    Returns:
        tuple[int, int]: Guard start index and line count.

    Raises:
        SourceSnapshotError: The interpreter or guard is not canonical.
    """
    if not lines or lines[0] != "#!/bin/bash":
        raise SourceSnapshotError(
            f"SLURM script must use the canonical #!/bin/bash interpreter: {script}"
        )
    guard_lines: list[str] = _render_source_guard(
        str(source_snapshot.path),
        source_snapshot,
    )
    guard_length: int = len(guard_lines)
    starts: list[int] = [
        index
        for index in range(len(lines) - guard_length + 1)
        if lines[index : index + guard_length] == guard_lines
    ]
    if len(starts) != 1:
        raise SourceSnapshotError(
            f"SLURM script must contain exactly one canonical source guard: {script}"
        )
    return starts[0], guard_length


def _is_allowed_pre_guard_setup(line: str) -> bool:
    """Return whether one stripped line is inert pre-guard setup.

    Args:
        line (str): Stripped script line before the source guard.

    Returns:
        bool: True for blank/comment lines and approved shell setup commands.
    """
    return (
        not line
        or line.startswith("#")
        or _ALLOWED_PRE_GUARD_SETUP.fullmatch(line) is not None
        or _is_allowed_conda_activation(line)
    )


def _is_allowed_conda_activation(line: str) -> bool:
    """Return whether ``line`` activates one literal Conda environment.

    Environment prefixes may contain slashes or spaces, so a character-class
    check is too narrow. Requiring the argument's canonical ``shlex.quote``
    spelling admits those values while rejecting command substitutions,
    expansions, extra words, and shell operators before the source guard.

    Args:
        line (str): Stripped pre-guard shell line.

    Returns:
        bool: True only for ``conda activate`` plus one literal argument.
    """
    prefix: str = "conda activate "
    if not line.startswith(prefix):
        return False
    argument_source: str = line.removeprefix(prefix)
    try:
        arguments: list[str] = shlex.split(argument_source)
    except ValueError:
        return False
    return (
        len(arguments) == 1
        and bool(arguments[0])
        and argument_source == shlex.quote(arguments[0])
    )


def _is_post_guard_context_command(command: str) -> bool:
    """Return whether a command can escape the authenticated context.

    Args:
        command (str): Shell command word after quote markers are removed.

    Returns:
        bool: True for a guarded command name, including a qualified path.
    """
    command_name: str = command.rsplit("/", maxsplit=1)[-1]
    return command_name in _POST_GUARD_CONTEXT_COMMANDS


def _is_shell_variable_setting_command(command: str) -> bool:
    """Return whether a command can write a named current-shell variable.

    Args:
        command (str): Shell command word after quote markers are removed.

    Returns:
        bool: True for a guarded variable-setting builtin name, including a
        qualified spelling that is conservatively treated the same way.
    """
    command_name: str = command.rsplit("/", maxsplit=1)[-1]
    return command_name in _SHELL_VARIABLE_SETTING_COMMANDS


def _validate_pre_guard_directive(
    line: str,
    *,
    repository_root: Path,
    script: str,
) -> bool:
    """Validate a scheduler directive when ``line`` contains one.

    Args:
        line (str): Stripped pre-guard script line.
        repository_root (Path): Mutable checkout forbidden by the submission.
        script (str): Human-readable script label for diagnostics.

    Returns:
        bool: True when ``line`` was a validated ``#SBATCH`` directive.

    Raises:
        SourceSnapshotError: The directive is malformed or unsafe.
    """
    if not line.startswith("#SBATCH"):
        return False
    try:
        directive_options: list[str] = shlex.split(line.removeprefix("#SBATCH").strip())
    except ValueError as error:
        raise SourceSnapshotError(
            f"SLURM script has a malformed scheduler directive: {script}: {line!r}"
        ) from error
    # A directive line is already structurally separated from the script path,
    # so ordinary ``--option value`` / ``-o value`` pairs are unambiguous here.
    # Reuse only the safety checks; the terminal ``--`` rule applies to the
    # external sbatch argv where an option could consume the script pathname.
    normalized: tuple[str, ...] = tuple(directive_options)
    mutable_root: str = str(repository_root.expanduser().resolve())
    for index, option in enumerate(normalized):
        _validate_sbatch_option_safety(
            normalized,
            index=index,
            option=option,
            mutable_root=mutable_root,
            script=script,
        )
    return True


def _validate_source_guard_prefix(
    lines: list[str],
    *,
    repository_root: Path,
    mutable_root: str,
    script: str,
) -> None:
    """Require all lines before the source guard to be safe setup.

    Args:
        lines (list[str]): Script lines preceding the canonical guard.
        repository_root (Path): Mutable checkout forbidden by the submission.
        mutable_root (str): Resolved mutable checkout path.
        script (str): Human-readable script label for diagnostics.

    Returns:
        None.

    Raises:
        SourceSnapshotError: A line can execute code or reference mutable source.
    """
    for prefix_line in lines:
        stripped: str = prefix_line.strip()
        if mutable_root in prefix_line:
            raise SourceSnapshotError(
                f"SLURM script references the mutable checkout before its source "
                f"guard: {script}: {stripped!r}"
            )
        if _validate_pre_guard_directive(
            stripped,
            repository_root=repository_root,
            script=script,
        ):
            continue
        if _is_allowed_pre_guard_setup(stripped):
            continue
        raise SourceSnapshotError(
            f"SLURM script executes code before its source guard: {script}: "
            f"{stripped!r}"
        )


def _validate_shell_nesting_depth(nesting_depth: int) -> None:
    """Reject shell input deeper than the validator's recursion bound.

    Args:
        nesting_depth (int): Current command-substitution nesting depth.

    Returns:
        None.

    Raises:
        ValueError: ``nesting_depth`` exceeds the supported parser limit.
    """
    if nesting_depth > _MAX_SHELL_SUBSTITUTION_DEPTH:
        raise ValueError(
            "shell command substitutions exceed the maximum nesting depth "
            f"of {_MAX_SHELL_SUBSTITUTION_DEPTH}"
        )


def _shell_dollar_suffix_index(source: str, index: int) -> int:
    """Return the first index after ``$`` and any line continuations.

    Bash removes backslash-newline pairs before recognizing dollar-prefixed
    syntax. Centralizing that lookahead keeps command, arithmetic, parameter,
    and dollar-quote dispatch consistent.

    Args:
        source (str): Shell source being prepared or balanced.
        index (int): Candidate dollar-sign position.

    Returns:
        int: Index of the first character after continuations.
    """
    cursor: int = index + 1
    while source.startswith("\\\n", cursor):
        cursor += 2
    return cursor


def _shell_dollar_substitution(source: str, index: int) -> tuple[int, bool] | None:
    """Describe a command/arithmetic substitution starting at ``index``.

    Args:
        source (str): Shell source being prepared or balanced.
        index (int): Candidate dollar-sign position.

    Returns:
        tuple[int, bool] | None: Opening-parenthesis index and whether this is
        arithmetic syntax, or ``None`` for other dollar syntax.
    """
    if index >= len(source) or source[index] != "$":
        return None
    parenthesis_index: int = _shell_dollar_suffix_index(source, index)
    if not source.startswith("(", parenthesis_index):
        return None
    return parenthesis_index, source.startswith("((", parenthesis_index)


def _starts_shell_parameter_expansion(source: str, index: int) -> bool:
    """Return whether ``source[index:]`` starts a shell parameter expansion.

    Command and arithmetic substitutions are handled before this helper. It
    recognizes the remaining POSIX/Bash parameter forms without attempting to
    evaluate them, which is sufficient to mark a dynamic command word.

    Args:
        source (str): Shell source being prepared for tokenization.
        index (int): Candidate dollar-sign position.

    Returns:
        bool: True when a parameter expansion begins at ``index``.
    """
    if index >= len(source) or source[index] != "$" or index + 1 >= len(source):
        return False
    following_index: int = _shell_dollar_suffix_index(source, index)
    if following_index >= len(source):
        return False
    following: str = source[following_index]
    return (
        following == "{"
        or following == "_"
        or following.isalpha()
        or following.isdigit()
        or following in {"@", "*", "#", "?", "-", "$", "!"}
    )


def _starts_shell_bracket_pattern(source: str, index: int) -> bool:
    """Return whether an unquoted ``[`` starts a pathname bracket pattern.

    A lone ``[`` remains available as the shell's test command. Quoted and
    escaped closing brackets do not activate pathname expansion.

    Args:
        source (str): Shell source being prepared for tokenization.
        index (int): Candidate opening-bracket position.

    Returns:
        bool: True when the same shell word contains an active closing bracket.
    """
    cursor: int = index + 1
    quote: str | None = None
    first_pattern_character: bool = True
    while cursor < len(source):
        character: str = source[cursor]
        if character == "\\" and quote != "'" and cursor + 1 < len(source):
            cursor += 2
            continue
        if quote is not None:
            if character == quote:
                quote = None
            cursor += 1
            continue
        if character in {"'", '"'}:
            quote = character
            first_pattern_character = False
            cursor += 1
            continue
        if character in " \t\r\n;&|()<>":
            return False
        if first_pattern_character and character in {"!", "^"}:
            cursor += 1
            continue
        if character == "]":
            if first_pattern_character:
                first_pattern_character = False
                cursor += 1
                continue
            return True
        first_pattern_character = False
        cursor += 1
    return False


def _starts_shell_brace_expansion(source: str, index: int) -> bool:
    """Return whether an unquoted ``{`` starts a Bash brace expansion.

    Args:
        source (str): Shell source being prepared for tokenization.
        index (int): Candidate opening-brace position.

    Returns:
        bool: True for a same-word brace expression with an unquoted comma or
        sequence operator.
    """
    cursor: int = index + 1
    depth: int = 1
    quote: str | None = None
    expands: bool = False
    while cursor < len(source):
        character: str = source[cursor]
        if character == "\\" and quote != "'" and cursor + 1 < len(source):
            cursor += 2
            continue
        if quote is not None:
            if character == quote:
                quote = None
            cursor += 1
            continue
        if character in {"'", '"'}:
            quote = character
            cursor += 1
            continue
        if character in " \t\r\n;&|()<>":
            return False
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return expands
        elif depth == 1 and (character == "," or source.startswith("..", cursor)):
            expands = True
        cursor += 1
    return False


def _prepare_shell_source(
    source: str,
    *,
    honor_quotes: bool = True,
    nesting_depth: int = 0,
) -> tuple[str, list[str]]:
    """Prepare shell text for ``shlex`` and extract command substitutions.

    Args:
        source (str): Shell source to prepare for ``shlex``.
        honor_quotes (bool): Whether shell quotes/comments have their usual
            meaning; here-document data passes ``False``.
        nesting_depth (int): Current command-substitution nesting depth.

    Returns:
        tuple[str, list[str]]: Equivalent lexer input and substitution bodies.

    Raises:
        ValueError: A command substitution is unterminated or nesting exceeds
            the bounded parser limit.
    """
    _validate_shell_nesting_depth(nesting_depth)
    if _SHELL_QUOTE_MARKER in source:
        raise _ReservedShellQuoteMarkerError(
            "shell source contains the reserved U+E000 quote marker"
        )
    if _SHELL_EXPANSION_MARKER in source:
        raise ValueError("shell source contains the reserved U+E001 expansion marker")
    prepared: list[str] = []
    substitutions: list[str] = []
    index: int = 0
    quote: str | None = None
    word_started: bool = False
    while index < len(source):
        character: str = source[index]
        dollar_substitution: tuple[int, bool] | None = _shell_dollar_substitution(
            source,
            index,
        )
        if quote is not None:
            if character == "\\" and quote == '"' and index + 1 < len(source):
                # Bash removes a backslash-newline pair before tokenization,
                # including inside double quotes.  Dropping it here keeps a
                # continued keyword/command (``ca\\\nse``, ``c\\\nd``) whole.
                if source[index + 1] != "\n":
                    prepared.extend(source[index : index + 2])
                index += 2
                continue
            if quote == '"' and dollar_substitution is not None:
                parenthesis_index: int
                arithmetic: bool
                parenthesis_index, arithmetic = dollar_substitution
                end = _dollar_substitution_end(
                    source,
                    index,
                    nesting_depth=nesting_depth + 1,
                )
                if arithmetic:
                    _, nested_substitutions = _prepare_shell_source(
                        source[parenthesis_index + 2 : end - 2],
                        nesting_depth=nesting_depth + 1,
                    )
                    substitutions.extend(nested_substitutions)
                    prepared.append(f"{_SHELL_EXPANSION_MARKER}$(())")
                else:
                    substitutions.append(source[parenthesis_index + 1 : end - 1])
                    prepared.append(f"{_SHELL_EXPANSION_MARKER}$()")
                index = end
                continue
            if quote == '"' and character == "`":
                end = _backtick_end(source, index)
                substitutions.append(source[index + 1 : end - 1])
                prepared.append(f"{_SHELL_EXPANSION_MARKER}``")
                index = end
                continue
            if quote == '"' and _starts_shell_parameter_expansion(source, index):
                prepared.append(_SHELL_EXPANSION_MARKER)
            prepared.append(character)
            if character == quote:
                quote = None
            index += 1
            continue
        if character == "\\" and index + 1 < len(source):
            if source[index + 1] != "\n":
                prepared.extend(source[index : index + 2])
                word_started = True
            index += 2
            continue
        dollar_quote_index: int = _shell_dollar_suffix_index(source, index)
        if (
            honor_quotes
            and character == "$"
            and dollar_quote_index < len(source)
            and source[dollar_quote_index] in {"'", '"'}
        ):
            # ANSI-C quotes can synthesize a command name from escapes, while
            # locale quotes can translate one.  ``shlex`` models neither form,
            # so accepting them would let (for example) ``$'\\x63\\x64'``
            # execute ``cd`` without the post-guard scanner seeing it. Bash
            # removes line continuations before recognizing the quote form.
            raise _UnsupportedShellDollarQuoteError(
                "shell source contains an unsupported dollar-quoted word"
            )
        if honor_quotes and character in {"'", '"'}:
            prepared.extend((character, _SHELL_QUOTE_MARKER))
            quote = character
            word_started = True
            index += 1
            continue
        if dollar_substitution is not None:
            parenthesis_index, arithmetic = dollar_substitution
            end = _dollar_substitution_end(
                source,
                index,
                nesting_depth=nesting_depth + 1,
            )
            if arithmetic:
                _, nested_substitutions = _prepare_shell_source(
                    source[parenthesis_index + 2 : end - 2],
                    honor_quotes=honor_quotes,
                    nesting_depth=nesting_depth + 1,
                )
                substitutions.extend(nested_substitutions)
                prepared.append(f"'{_SHELL_EXPANSION_MARKER}$(( ))'")
            else:
                substitutions.append(source[parenthesis_index + 1 : end - 1])
                prepared.append(f"'{_SHELL_EXPANSION_MARKER}$()'")
            word_started = True
            index = end
            continue
        if character == "`":
            end = _backtick_end(source, index)
            substitutions.append(source[index + 1 : end - 1])
            prepared.append(f"'{_SHELL_EXPANSION_MARKER}``'")
            word_started = True
            index = end
            continue
        if _starts_shell_parameter_expansion(source, index):
            prepared.append(_SHELL_EXPANSION_MARKER)
        if character in {"*", "?"} or (
            character == "[" and _starts_shell_bracket_pattern(source, index)
        ):
            prepared.append(_SHELL_EXPANSION_MARKER)
        if character == "{" and _starts_shell_brace_expansion(source, index):
            prepared.append(_SHELL_EXPANSION_MARKER)
        if honor_quotes and character == "#":
            if word_started:
                prepared.append("\\#")
                index += 1
                continue
            newline_index: int = source.find("\n", index)
            if newline_index < 0:
                prepared.append(source[index:])
                break
            prepared.append(source[index : newline_index + 1])
            prepared.append(";")
            word_started = False
            index = newline_index + 1
            continue
        prepared.append(character)
        if character == "\n":
            prepared.append(";")
            word_started = False
        elif character in " \t\r" or character in _SHELL_PUNCTUATION:
            word_started = False
        else:
            word_started = True
        index += 1
    return "".join(prepared), substitutions


def _shell_tokens(source: str) -> list[str]:
    """Split shell source into quote-aware words and punctuation tokens.

    Args:
        source (str): Shell source without here-document bodies.

    Returns:
        list[str]: Quote-removed words and unquoted punctuation groups.

    Raises:
        ValueError: Shell quoting or escaping is malformed.
    """
    lexer: shlex.shlex = shlex.shlex(
        source,
        posix=True,
        punctuation_chars=_SHELL_PUNCTUATION,
    )
    lexer.commenters = "#"
    lexer.whitespace_split = True
    tokens: list[str] = []
    for token in lexer:
        if token and set(token) <= set(_SHELL_PUNCTUATION):
            tokens.extend(_SHELL_PUNCTUATION_TOKEN.findall(token))
        else:
            tokens.append(token)
    return tokens


def _backtick_end(source: str, opening_index: int) -> int:
    """Return the index after an unescaped closing backtick.

    Args:
        source (str): Shell source containing the substitution.
        opening_index (int): Index of the opening backtick.

    Returns:
        int: Index immediately after the closing backtick.

    Raises:
        ValueError: The substitution is unterminated or contains an escaped
            backtick whose nested legacy semantics cannot be validated.
    """
    index: int = opening_index + 1
    while index < len(source):
        if source[index] == "\\" and index + 1 < len(source):
            if source[index + 1] == "`":
                # Escaped backticks inside legacy substitutions can delimit a
                # nested substitution after Bash's special backtick unescape.
                # Reject the ambiguous form rather than skipping executable
                # nested text as if it were an inert escaped character.
                raise ValueError(
                    "nested or escaped backticks are unsupported in shell source"
                )
            index += 2
        elif source[index] == "`":
            return index + 1
        else:
            index += 1
    raise ValueError("unterminated backtick substitution")


def _advance_case_context(
    token: str,
    *,
    phases: list[str],
    at_command_start: bool,
    keyword_safe: bool = True,
) -> bool:
    """Advance the incremental shell ``case`` parser by one token.

    Args:
        token (str): One shell word or punctuation token.
        phases (list[str]): Mutable nested-case phase stack.
        at_command_start (bool): Whether a command name may occur here.
        keyword_safe (bool): Whether the word was wholly unquoted/unescaped.

    Returns:
        bool: Updated command-start state.
    """
    keyword: str = token if keyword_safe else ""
    if phases and phases[-1] == "subject":
        if keyword == "in":
            phases[-1] = "pattern"
        return at_command_start
    if phases and phases[-1] == "pattern":
        if keyword == "esac":
            phases.pop()
            return False
        if token == ")":
            phases[-1] = "body"
            return True
        return at_command_start
    if phases and phases[-1] == "body":
        if token in {";;", ";&", ";;&"}:
            phases[-1] = "pattern"
            return True
        if at_command_start and keyword == "esac":
            phases.pop()
            return False
    if token in _SHELL_COMMAND_BOUNDARIES:
        return True
    if at_command_start and keyword in _SHELL_COMMAND_PREFIXES:
        return at_command_start
    if at_command_start and keyword == "case":
        phases.append("subject")
        return at_command_start
    return False


def _consume_case_word(
    word: list[str],
    *,
    phases: list[str],
    at_command_start: bool,
    keyword_safe: bool,
) -> bool:
    """Feed one accumulated word to the incremental ``case`` parser.

    Args:
        word (list[str]): Mutable characters accumulated for the current word.
        phases (list[str]): Mutable nested-case phase stack.
        at_command_start (bool): Current command-start state.
        keyword_safe (bool): Whether the word was wholly unquoted/unescaped.

    Returns:
        bool: Updated command-start state, or the input state for no word.
    """
    if not word:
        return at_command_start
    token: str = "".join(word)
    word.clear()
    return _advance_case_context(
        token,
        phases=phases,
        at_command_start=at_command_start,
        keyword_safe=keyword_safe,
    )


def _dollar_substitution_end(
    source: str,
    opening_index: int,
    *,
    nesting_depth: int,
) -> int:
    """Return the end of a balanced ``$(...)`` substitution.

    Args:
        source (str): Shell source containing the substitution.
        opening_index (int): Index of the opening dollar sign.
        nesting_depth (int): Depth including the substitution being parsed.

    Returns:
        int: Index immediately after the closing parenthesis.

    Raises:
        ValueError: The substitution is unterminated or nesting exceeds the
            bounded parser limit.
    """
    _validate_shell_nesting_depth(nesting_depth)
    opening: tuple[int, bool] | None = _shell_dollar_substitution(
        source,
        opening_index,
    )
    if opening is None:
        raise ValueError("invalid $(...) substitution opener")
    opening_parenthesis, _ = opening
    index: int = opening_parenthesis + 1
    depth: int = 1
    quote: str | None = None
    word_started: bool = False
    word: list[str] = []
    keyword_safe: bool = True
    case_phases: list[str] = []
    at_command_start: bool = True
    while index < len(source):
        character: str = source[index]
        nested_substitution: tuple[int, bool] | None = _shell_dollar_substitution(
            source,
            index,
        )
        if character == "\\" and quote != "'" and index + 1 < len(source):
            if source[index + 1] != "\n":
                keyword_safe = False
                word.append(_SHELL_QUOTE_MARKER)
                word_started = True
            index += 2
            continue
        if quote == "'":
            quote = None if character == "'" else quote
        elif quote == '"':
            if character == '"':
                quote = None
            elif nested_substitution is not None:
                index = _dollar_substitution_end(
                    source,
                    index,
                    nesting_depth=nesting_depth + 1,
                )
                keyword_safe = False
                word.append(_SHELL_QUOTE_MARKER)
                word_started = True
                continue
            elif character == "`":
                index = _backtick_end(source, index)
                keyword_safe = False
                word.append(_SHELL_QUOTE_MARKER)
                word_started = True
                continue
        elif character in {"'", '"'}:
            quote = character
            keyword_safe = False
            word.append(_SHELL_QUOTE_MARKER)
            word_started = True
        elif character == "#" and not word_started:
            newline_index: int = source.find("\n", index)
            if newline_index < 0:
                break
            index = newline_index + 1
            at_command_start = _advance_case_context(
                ";",
                phases=case_phases,
                at_command_start=at_command_start,
            )
            word_started = False
            continue
        elif nested_substitution is not None:
            index = _dollar_substitution_end(
                source,
                index,
                nesting_depth=nesting_depth + 1,
            )
            keyword_safe = False
            word.append(_SHELL_QUOTE_MARKER)
            word_started = True
            continue
        elif character == "`":
            index = _backtick_end(source, index)
            keyword_safe = False
            word.append(_SHELL_QUOTE_MARKER)
            word_started = True
            continue
        elif character == "(":
            at_command_start = _consume_case_word(
                word,
                phases=case_phases,
                at_command_start=at_command_start,
                keyword_safe=keyword_safe,
            )
            keyword_safe = True
            at_command_start = _advance_case_context(
                "(",
                phases=case_phases,
                at_command_start=at_command_start,
            )
            depth += 1
            word_started = False
        elif character == ")":
            at_command_start = _consume_case_word(
                word,
                phases=case_phases,
                at_command_start=at_command_start,
                keyword_safe=keyword_safe,
            )
            keyword_safe = True
            # A case-pattern ``)`` terminates its pattern, not ``$(...)``.
            closes_case_pattern: bool = bool(
                case_phases and case_phases[-1] == "pattern"
            )
            at_command_start = _advance_case_context(
                ")",
                phases=case_phases,
                at_command_start=at_command_start,
            )
            if closes_case_pattern:
                index += 1
                word_started = False
                continue
            depth -= 1
            if depth == 0:
                return index + 1
            word_started = False
        elif character in ";&|":
            at_command_start = _consume_case_word(
                word,
                phases=case_phases,
                at_command_start=at_command_start,
                keyword_safe=keyword_safe,
            )
            keyword_safe = True
            operator: str = character
            for candidate in (";;&", ";;", ";&", "&&", "||", "|&"):
                if source.startswith(candidate, index):
                    operator = candidate
                    break
            at_command_start = _advance_case_context(
                operator,
                phases=case_phases,
                at_command_start=at_command_start,
            )
            index += len(operator)
            word_started = False
            continue
        elif character in " \t\r\n<>":
            at_command_start = _consume_case_word(
                word,
                phases=case_phases,
                at_command_start=at_command_start,
                keyword_safe=keyword_safe,
            )
            keyword_safe = True
            if character == "\n":
                at_command_start = _advance_case_context(
                    ";",
                    phases=case_phases,
                    at_command_start=at_command_start,
                )
            word_started = False
        else:
            word.append(character)
            word_started = True
        index += 1
    raise ValueError("unterminated $(...) substitution")


def _mask_heredoc_bodies(
    source: str,
    *,
    nesting_depth: int,
) -> tuple[str, list[str]]:
    """Replace here-document data with blank lines before shell lexing.

    Generated scripts use simple, line-delimited here-documents for embedded
    Python. Their bodies are data supplied to the preceding command, not shell
    commands, so scanning them as shell would produce false positives.

    Args:
        source (str): Post-guard shell source.
        nesting_depth (int): Current command-substitution nesting depth.

    Returns:
        tuple[str, list[str]]: Masked source and executable substitutions from
        unquoted here-document bodies.

    Raises:
        ValueError: A here-document operator lacks a delimiter, its body is
            unterminated, or substitution nesting exceeds the parser limit.
    """
    _validate_shell_nesting_depth(nesting_depth)
    masked_lines: list[str] = []
    substitutions: list[str] = []
    pending: list[tuple[str, bool, bool, list[str]]] = []
    physical_lines: list[str] = source.splitlines(keepends=True)
    for physical_line in physical_lines:
        content: str = physical_line.rstrip("\r\n")
        line_ending: str = physical_line[len(content) :]
        if pending:
            delimiter: str
            strip_tabs: bool
            expands: bool
            body_lines: list[str]
            delimiter, strip_tabs, expands, body_lines = pending[0]
            candidate: str = content.lstrip("\t") if strip_tabs else content
            if candidate == delimiter:
                if expands:
                    body_substitutions: list[str]
                    _, body_substitutions = _prepare_shell_source(
                        "".join(body_lines),
                        honor_quotes=False,
                        nesting_depth=nesting_depth,
                    )
                    substitutions.extend(body_substitutions)
                pending.pop(0)
            else:
                body_lines.append(physical_line)
            masked_lines.append(line_ending)
            continue

        masked_lines.append(physical_line)
        if "<<" not in content:
            continue
        prepared_content: str
        prepared_content, _ = _prepare_shell_source(
            content,
            nesting_depth=nesting_depth,
        )
        lexer: shlex.shlex = shlex.shlex(
            prepared_content,
            posix=False,
            punctuation_chars=_SHELL_PUNCTUATION,
        )
        lexer.commenters = "#"
        lexer.whitespace_split = True
        tokens: list[str] = list(lexer)
        arithmetic_depth: int = 0
        for index, token in enumerate(tokens):
            if token == "((":
                arithmetic_depth += 1
            elif token == "))" and arithmetic_depth:
                arithmetic_depth -= 1
            if token != "<<":
                continue
            if arithmetic_depth:
                continue
            if index + 1 >= len(tokens):
                raise ValueError("here-document operator has no delimiter")
            raw_delimiter: str = tokens[index + 1]
            strip_tabs = raw_delimiter.startswith("-")
            if raw_delimiter == "-":
                if index + 2 >= len(tokens):
                    raise ValueError("here-document operator has no delimiter")
                raw_delimiter = tokens[index + 2]
            else:
                raw_delimiter = raw_delimiter.removeprefix("-")
            if not raw_delimiter or raw_delimiter in _SHELL_COMMAND_BOUNDARIES:
                raise ValueError("here-document operator has no delimiter")
            expands = not any(marker in raw_delimiter for marker in "'\"\\")
            delimiter_parts: list[str] = shlex.split(raw_delimiter)
            if len(delimiter_parts) != 1:
                raise ValueError("invalid here-document delimiter")
            delimiter = delimiter_parts[0].replace(_SHELL_QUOTE_MARKER, "")
            pending.append((delimiter, strip_tabs, expands, []))

    if pending:
        raise ValueError("unterminated here-document")
    return "".join(masked_lines), substitutions


def _scan_post_guard_shell(
    source: str,
    *,
    nesting_depth: int = 0,
) -> tuple[bool, bool]:
    """Find source-context escape commands and source-root assignments.

    Args:
        source (str): Post-guard shell source to inspect.
        nesting_depth (int): Current command-substitution nesting depth.

    Returns:
        tuple[bool, bool]: Whether a cwd-changing/external-source command and a
        source-root rebinding were found, respectively.

    Raises:
        ValueError: Shell quoting, escaping, or a here-document is malformed,
            or substitution nesting exceeds the parser limit.
    """
    _validate_shell_nesting_depth(nesting_depth)
    masked_source: str
    heredoc_substitutions: list[str]
    masked_source, heredoc_substitutions = _mask_heredoc_bodies(
        source,
        nesting_depth=nesting_depth,
    )
    executable_source: str
    substitutions: list[str]
    executable_source, substitutions = _prepare_shell_source(
        masked_source,
        nesting_depth=nesting_depth,
    )
    substitutions.extend(heredoc_substitutions)
    tokens: list[str] = _shell_tokens(executable_source)
    at_command_start: bool = True
    assignment_builtin: str | None = None
    command_wrapper: bool = False
    printf_command: bool = False
    printf_options_closed: bool = False
    printf_format_seen: bool = False
    redirection_operand: bool = False
    array_assignment_pending: bool = False
    array_depth: int = 0
    function_name_expected: bool = False
    function_body_expected: bool = False
    function_candidate: bool = False
    case_phases: list[str] = []
    changes_source_context: bool = False
    rebinds_source_root: bool = False

    for index, token in enumerate(tokens):
        value: str = token.replace(_SHELL_QUOTE_MARKER, "").replace(
            _SHELL_EXPANSION_MARKER,
            "",
        )
        has_dynamic_expansion: bool = _SHELL_EXPANSION_MARKER in token
        if case_phases and case_phases[-1] == "subject":
            if token == "in":
                case_phases[-1] = "pattern"
            continue
        if case_phases and case_phases[-1] == "pattern":
            if token == "esac":
                case_phases.pop()
                at_command_start = False
            elif token == ")":
                case_phases[-1] = "body"
                at_command_start = True
            continue
        if case_phases and case_phases[-1] == "body":
            if token in {";;", ";&", ";;&"}:
                case_phases[-1] = "pattern"
                at_command_start = True
                continue
            if at_command_start and token == "esac":
                case_phases.pop()
                at_command_start = False
                continue
        if array_depth:
            if token and set(token) <= {"(", ")"}:
                array_depth += token.count("(") - token.count(")")
            continue
        if array_assignment_pending:
            array_assignment_pending = False
            if token == "(":
                array_depth = 1
                continue
        if redirection_operand:
            redirection_operand = False
            if token == "(":
                at_command_start = True
                assignment_builtin = None
                command_wrapper = False
                printf_command = False
                printf_options_closed = False
                printf_format_seen = False
            else:
                continue
        if token in _SHELL_REDIRECTIONS:
            redirection_operand = True
            continue
        next_token: str | None = tokens[index + 1] if index + 1 < len(tokens) else None
        if at_command_start and token.isdecimal() and next_token in _SHELL_REDIRECTIONS:
            continue
        if function_name_expected:
            function_name_expected = False
            function_body_expected = True
            continue
        if function_body_expected:
            if token == "()":
                continue
            if token == "{":
                function_body_expected = False
                continue
            if token != ";":
                function_body_expected = False
        if token in _SHELL_COMMAND_BOUNDARIES:
            at_command_start = True
            assignment_builtin = None
            command_wrapper = False
            printf_command = False
            printf_options_closed = False
            printf_format_seen = False
            function_candidate = False
            continue
        # ``shlex`` preserves an escaped line break as a literal newline token;
        # it continues the current command rather than starting a new one.
        if token == "\n":
            continue
        if not at_command_start:
            if function_candidate and token == "()":
                at_command_start = True
                function_body_expected = True
                function_candidate = False
                continue
            function_candidate = False
            if printf_command and not printf_format_seen:
                if not printf_options_closed and value == "--":
                    printf_options_closed = True
                elif not printf_options_closed and (
                    value.startswith("-v") or has_dynamic_expansion
                ):
                    # Bash printf's ``-v name`` writes to the current shell.
                    # Reject that mode, including a dynamic first operand that
                    # could expand to it. Once the format operand is consumed,
                    # later expansions are ordinary data and remain safe.
                    rebinds_source_root = True
                else:
                    printf_format_seen = True
            elif (
                assignment_builtin in _SHELL_NAMEREF_BUILTINS
                and value.startswith("-")
                and "n" in value[1:]
            ):
                # A nameref can alias STOVE_SOURCE_ROOT and let a later write
                # through an unrelated identifier rebind the trusted value.
                rebinds_source_root = True
            elif assignment_builtin and has_dynamic_expansion:
                # ``export "$NAME=value"`` / ``unset "$NAME"`` can select
                # STOVE_SOURCE_ROOT only after expansion. An expansion in the
                # right-hand side of a statically named assignment is safe;
                # it cannot alter which variable the builtin writes.
                dynamic_assignment: re.Match[str] | None = _SHELL_ASSIGNMENT.fullmatch(
                    value
                )
                if dynamic_assignment is None or (
                    dynamic_assignment.group("name") == "STOVE_SOURCE_ROOT"
                ):
                    rebinds_source_root = True
            elif assignment_builtin == "unset" and value == "STOVE_SOURCE_ROOT":
                rebinds_source_root = True
            elif assignment_builtin and _SOURCE_ROOT_ASSIGNMENT.fullmatch(value):
                rebinds_source_root = True
            continue
        if token == "function":
            function_name_expected = True
            continue
        if token == "case":
            case_phases.append("subject")
            continue
        # ``time`` may be a shell keyword or an external utility.  Its options
        # can consume operands, so partially interpreting it could mistake an
        # option value for the wrapped command.  Reject it fail-closed instead.
        if value.rsplit("/", maxsplit=1)[-1] == "time":
            changes_source_context = True
            at_command_start = False
            continue
        if token in _SHELL_COMMAND_PREFIXES:
            continue
        if command_wrapper and has_dynamic_expansion:
            # An expanded option can also inject the wrapped command, e.g.
            # ``command -$VALUE`` with VALUE="p cd". Reject it before the
            # ordinary option skip below.
            changes_source_context = True
            at_command_start = False
            continue
        if command_wrapper and value.startswith("-"):
            continue
        assignment_token: str = token.replace(_SHELL_EXPANSION_MARKER, "")
        assignment: re.Match[str] | None = _SHELL_ASSIGNMENT.fullmatch(assignment_token)
        if not command_wrapper and assignment is not None:
            if assignment.group("name") == "STOVE_SOURCE_ROOT":
                rebinds_source_root = True
            array_assignment_pending = assignment_token.endswith("=")
            continue
        if has_dynamic_expansion:
            # Parameter/command expansion in the command word can resolve to
            # ``cd``, ``source``, or an arbitrary wrapper. Static validation
            # cannot know the runtime value, so reject it fail closed.
            changes_source_context = True
            at_command_start = False
            continue
        if value in _SHELL_COMMAND_WRAPPERS:
            command_wrapper = True
            continue
        if _is_post_guard_context_command(value):
            changes_source_context = True
        if _is_shell_variable_setting_command(value):
            rebinds_source_root = True
        if value in _SHELL_ASSIGNMENT_BUILTINS:
            assignment_builtin = value
        elif value == "unset":
            assignment_builtin = value
        printf_command = value.rsplit("/", maxsplit=1)[-1] == "printf"
        printf_options_closed = False
        printf_format_seen = False
        function_candidate = True
        at_command_start = False

    for substitution in substitutions:
        nested_context_change: bool
        nested_source_rebinding: bool
        nested_context_change, nested_source_rebinding = _scan_post_guard_shell(
            substitution,
            nesting_depth=nesting_depth + 1,
        )
        changes_source_context = changes_source_context or nested_context_change
        rebinds_source_root = rebinds_source_root or nested_source_rebinding

    return changes_source_context, rebinds_source_root


def _validate_source_guard_suffix(
    lines: list[str],
    *,
    source_snapshot: SourceSnapshot,
    mutable_root: str,
    script: str,
) -> None:
    """Reject commands after the guard that escape or rebind trusted source.

    Args:
        lines (list[str]): Script lines following the canonical guard.
        source_snapshot (SourceSnapshot): Authenticated snapshot identity.
        mutable_root (str): Resolved mutable checkout path.
        script (str): Human-readable script label for diagnostics.

    Returns:
        None.

    Raises:
        SourceSnapshotError: A suffix changes directory, rebinds the source
            variable, or names the mutable checkout.
    """
    try:
        changes_source_context: bool
        rebinds_source_root: bool
        changes_source_context, rebinds_source_root = _scan_post_guard_shell(
            "\n".join(lines)
        )
    except _ReservedShellQuoteMarkerError as error:
        raise SourceSnapshotError(
            f"SLURM script contains reserved U+E000 shell-parser input after "
            f"its source guard: {script}"
        ) from error
    except _UnsupportedShellDollarQuoteError as error:
        raise SourceSnapshotError(
            f"SLURM script contains an unsupported dollar-quoted shell word "
            f"after its source guard: {script}"
        ) from error
    except ValueError as error:
        raise SourceSnapshotError(
            f"SLURM script has malformed shell syntax after its source guard: "
            f"{script}"
        ) from error
    if changes_source_context:
        raise SourceSnapshotError(
            f"SLURM script changes directory or sources commands after its "
            f"source guard: {script}"
        )
    if rebinds_source_root:
        raise SourceSnapshotError(
            f"SLURM script rebinds its authenticated source root: {script}"
        )
    if source_snapshot.path != Path(mutable_root) and any(
        mutable_root in suffix_line for suffix_line in lines
    ):
        raise SourceSnapshotError(
            f"SLURM script references the mutable checkout after its source guard: "
            f"{script}"
        )


def validate_source_bound_script(
    script_text: str,
    *,
    source_snapshot: SourceSnapshot,
    repository_root: Path,
    script: str,
) -> None:
    """Require the canonical guard before work and reject live-tree fallback.

    Snapshot markers alone are declarations and can be copied into an unsafe
    script. This validator requires the complete guard emitted above as one
    contiguous line sequence, permits only the standard shell/environment
    setup before it, and rejects later ``cd`` commands or references to the
    mutable repository root.

    Args:
        script_text (str): Decoded generated SLURM script.
        source_snapshot (SourceSnapshot): Snapshot named by its markers.
        repository_root (Path): Mutable checkout that must not be referenced
            after the guard.
        script (str): Human-readable original script path for diagnostics.

    Returns:
        None.

    Raises:
        SourceSnapshotError: The canonical guard is absent/duplicated, code
            precedes it, or later commands can return to mutable source.
    """
    lines: list[str] = script_text.splitlines()
    guard_start: int
    guard_length: int
    guard_start, guard_length = _canonical_source_guard_span(
        lines,
        source_snapshot=source_snapshot,
        script=script,
    )
    mutable_root: str = str(repository_root.expanduser().resolve())
    _validate_source_guard_prefix(
        lines[:guard_start],
        repository_root=repository_root,
        mutable_root=mutable_root,
        script=script,
    )
    suffix_lines: list[str] = lines[guard_start + guard_length :]
    _validate_source_guard_suffix(
        suffix_lines,
        source_snapshot=source_snapshot,
        mutable_root=mutable_root,
        script=script,
    )


def _quote_conda_environment(conda_env: str) -> str:
    """Render a raw Conda environment as one shell argument.

    Whole-word format fields are preserved for two-phase generators. Those
    generators must substitute ``shlex.quote(raw_value)`` (a simple environment
    name is already canonical); the final script validator rejects an unquoted
    spaced replacement. Control characters are rejected because a multiline
    activation cannot satisfy the canonical pre-guard contract, and NUL is not
    executable shell source.

    Args:
        conda_env (str): Raw environment name/prefix or a whole-word two-phase
            format field.

    Returns:
        str: A canonical shell literal, or the deferred format field.

    Raises:
        ValueError: The raw value contains a newline, carriage return, or NUL.
    """
    if _SHELL_TEMPLATE_FIELD.fullmatch(conda_env) is not None:
        return conda_env
    if any(character in conda_env for character in "\r\n\0"):
        raise ValueError("conda_env must not contain CR, LF, or NUL characters")
    return shlex.quote(conda_env)


def render_run_step(
    conda_env: str | None,
    project_root: str,
    *,
    source_snapshot: SourceSnapshot | None = None,
) -> str:
    """Render environment activation plus authenticated source selection.

    An authenticated invocation activates the optional Conda environment,
    verifies the exact manifest digest baked into the script, and enters the
    read-only snapshot. ``source_snapshot=None`` deliberately renders an
    unconditional exit. This keeps legacy generators importable while making
    their old mutable-tree scripts fail closed. New submission paths must call
    :func:`stove.slurm.prepare_source_snapshot` and pass the returned object.

    Args:
        conda_env (str | None): Raw Conda environment name/prefix, a whole-word
            format field whose later replacement must be pre-quoted, or
            ``None`` for an environment-bootstrap job.
        project_root (str): Snapshot path, or a two-phase replacement-field
            token. With an authenticated snapshot, its concrete path is baked
            into the script regardless of the later template substitution.
        source_snapshot (SourceSnapshot | None): Snapshot identity binding the
            path and manifest digest. ``None`` produces a fail-closed script.

    Returns:
        str: Shell lines joined by ``\\n``, with no trailing newline.

    Raises:
        ValueError: ``conda_env`` contains a control character that cannot form
            a canonical activation line.
    """
    lines: list[str] = ["source ~/.bash_profile"]
    if conda_env is not None:
        lines.append(f"conda activate {_quote_conda_environment(conda_env)}")
    lines.extend(_render_source_guard(project_root, source_snapshot))
    return "\n".join(lines)
