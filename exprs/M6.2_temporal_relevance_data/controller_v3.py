# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run one M6.2 distillation from a frozen source copy until it completes.

The controller copies both runners (``run_v3.py``, ``run_v2.py``),
``distill_utils/``, ``prompts/`` and ``prompts_v2/`` into
``<output-dir>/source`` once and makes the copy read-only, so later edits to the
checkout cannot change a running or resumed run. It then reruns the frozen
``--runner`` (``run_v3.py`` by default), which resumes at sample level, until
``summary_v3.json`` shows every sample succeeded or the attempt budget is used
up. Every other argument is passed to the runner unchanged.

Example (inside tmux, from this directory)::

    python controller_v3.py --output-dir OUT --count 500 -- \\
        --manifest M --routes R --api-key-file K --key-count 3 --processes 192
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

# The frozen copy contains exactly what the runners import or read
# (run_v2.py imports helpers from run_v3.py).
SOURCE_ITEMS: tuple[str, ...] = (
    "run_v3.py",
    "run_v2.py",
    "distill_utils",
    "prompts",
    "prompts_v2",
)
# The runners the controller may start.
RUNNERS: tuple[str, ...] = ("run_v3.py", "run_v2.py")
# Pause between attempts so a transient provider outage can clear.
RETRY_SLEEP_SECONDS: float = 30.0


def freeze_source(output_dir: Path) -> Path:
    """Copy the runner into the output directory once and make it read-only.

    An existing copy is reused as is, so a restarted controller resumes with
    the code that produced the earlier results.

    Args:
        output_dir (Path): v3 artifact root.

    Returns:
        Path: The frozen source directory.
    """
    source: Path = output_dir / "source"
    if source.exists():
        return source
    here: Path = Path(__file__).resolve().parent
    staging: Path = output_dir / f".source.{os.getpid()}.tmp"
    staging.mkdir(parents=True)
    for name in SOURCE_ITEMS:
        if (here / name).is_dir():
            shutil.copytree(
                here / name,
                staging / name,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        else:
            shutil.copy2(here / name, staging / name)
    # Remove write permission from every file and directory in the copy.
    for path in sorted(staging.rglob("*"), reverse=True) + [staging]:
        mode: int = path.stat().st_mode
        path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    os.replace(staging, source)
    return source


def completed(output_dir: Path, count: int) -> bool:
    """Return whether the last merge recorded every sample as succeeded.

    Args:
        output_dir (Path): v3 artifact root.
        count (int): Expected number of samples.

    Returns:
        bool: True when ``summary_v3.json`` shows ``count`` successes.
    """
    summary_path: Path = output_dir / "summary_v3.json"
    if not summary_path.exists():
        return False
    summary: dict[str, int] = json.loads(summary_path.read_text(encoding="utf-8"))
    return summary.get("succeeded", 0) == count


def main(argv: list[str] | None = None) -> None:
    """Freeze the source, then run it until complete or out of attempts.

    Args:
        argv (list[str] | None): Optional explicit arguments.

    Returns:
        None.

    Raises:
        SystemExit: With status 1 if the run is still incomplete.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--attempts", type=int, default=10)
    parser.add_argument("--runner", choices=RUNNERS, default="run_v3.py")
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    args: argparse.Namespace = parser.parse_args(argv)
    runner_args: list[str] = [item for item in args.runner_args if item != "--"]
    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path: Path = output_dir / "controller.log"
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s controller %(message)s",
    )
    source: Path = freeze_source(output_dir)
    command: list[str] = [
        sys.executable,
        str(source / args.runner),
        "--output-dir",
        str(output_dir),
        "--count",
        str(args.count),
        *runner_args,
    ]
    for attempt in range(1, args.attempts + 1):
        if completed(output_dir, args.count):
            break
        logging.info("attempt=%d/%d start", attempt, args.attempts)
        # The runner's own traceback, if any, lands in the same log file.
        with log_path.open("a", encoding="utf-8") as log_file:
            result: subprocess.CompletedProcess[bytes] = subprocess.run(
                command, cwd=source, stdout=log_file, stderr=subprocess.STDOUT
            )
        logging.info("attempt=%d/%d exit=%d", attempt, args.attempts, result.returncode)
        if completed(output_dir, args.count):
            break
        time.sleep(RETRY_SLEEP_SECONDS)
    if completed(output_dir, args.count):
        logging.info("complete count=%d", args.count)
        return
    logging.info("incomplete after %d attempts", args.attempts)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
