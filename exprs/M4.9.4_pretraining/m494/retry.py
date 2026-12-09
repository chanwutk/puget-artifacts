# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Retry evidenced transient failures inside one allocation, preserving its JID."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from types import FrameType
from typing import Callable, TypedDict

# Direct script invocation needs the authenticated snapshot root on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from stove.logging import setup_logger  # noqa: E402
from stove.paths import logs_dir  # noqa: E402

# Narrow allow-list: generic RuntimeError and NCCL errors are not transient evidence.
TRANSIENT: re.Pattern[str] = re.compile(
    r"connection (?:reset|refused|aborted)|temporary failure in name resolution|"
    r"network is unreachable|stale file handle|input/output error|"
    r"ncclremoterror|ncclremoteerror|ncclsystemerror|sockettimeout|"
    r"socket (?:recv|send).*timed out|connection timed out",
    re.IGNORECASE,
)
# Authentication, memory exhaustion, and deterministic errors must fail closed.
FATAL: re.Pattern[str] = re.compile(
    r"outofmemoryerror|out of memory|oom_kill|memoryerror|"
    r"valueerror|typeerror|assertionerror|syntaxerror|keyerror|"
    r"authentication|unauthorized|forbidden|permission denied|"
    r"digest.*(?:differ|mismatch)|integrity|ambiguous.*submission|"
    r"unknown.*intent|intent.*(?:exist|pending|uncertain)",
    re.IGNORECASE,
)


class RetryState(TypedDict):
    """Durable command identity and bounded retry decision.

    Attributes:
        command_sha256 (str): Binding to command and immutable working directory.
        retries (int): Already authorized retries across requeues.
        exit_code (int | None): Terminal result, or None while resumable.
        restart_count (int): Native SLURM incarnation that wrote the result.
    """

    command_sha256: str
    retries: int
    exit_code: int | None
    restart_count: int


def retryable(output: Path, exit_code: int) -> bool:
    """Check bounded-memory log chunks for transient evidence and fatal vetoes.

    Args:
        output (Path): Combined child stdout/stderr file.
        exit_code (int): Child process return code.

    Returns:
        bool: Whether a non-signal failure is demonstrably transient.
    """
    if exit_code <= 0 or exit_code in {130, 137, 139, 143}:
        return False
    matched: bool = False
    overlap: str = ""
    chunk: str
    with output.open(errors="replace") as stream:
        while chunk := stream.read(65536):
            text: str = overlap + chunk
            if FATAL.search(text):
                return False
            matched = matched or TRANSIENT.search(text) is not None
            overlap = text[-1024:]
    return matched


def publish_state(path: Path, state: RetryState) -> None:
    """Atomically persist compact retry state under its single-writer lock.

    Args:
        path (Path): State destination.
        state (RetryState): Validated bounded retry state.

    Returns:
        None.
    """
    temporary: Path = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state) + "\n")
    os.replace(temporary, path)


def run(command: list[str], state_path: Path, *, backoff_seconds: float = 30) -> int:
    """Run at most three attempts without submitting or mutating SLURM jobs.

    Args:
        command (list[str]): Exact executable argv, never interpreted by a shell.
        state_path (Path): Persistent per-JID state file outside the snapshot.
        backoff_seconds (float): Delay between evidenced transient retries.

    Returns:
        int: Terminal child exit code, suitable for the SLURM batch exit code.

    Raises:
        RuntimeError: State identity is invalid or another runner owns the lock.
        ValueError: Command or retry delay is invalid.
    """
    if not command or any("\0" in item for item in command) or backoff_seconds < 0:
        raise ValueError("invalid retry command or backoff")
    restart_text: str = os.environ.get("SLURM_RESTART_COUNT", "0")
    if not restart_text.isdecimal():
        raise RuntimeError("invalid SLURM restart count")
    restart_count: int = int(restart_text)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    identity: str = hashlib.sha256(
        json.dumps([str(Path.cwd().resolve()), command]).encode()
    ).hexdigest()
    log: logging.Logger = logging.getLogger("m49.retry")
    with state_path.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another retry runner owns this job") from error
        state: RetryState = {
            "command_sha256": identity,
            "retries": 0,
            "exit_code": None,
            "restart_count": restart_count,
        }
        if state_path.exists():
            raw: object = json.loads(state_path.read_text())
            if not isinstance(raw, dict) or raw.get("command_sha256") != identity:
                raise RuntimeError("retry command identity differs")
            retries: object = raw.get("retries")
            code: object = raw.get("exit_code")
            saved_restart: object = raw.get("restart_count", 0)
            if type(retries) is not int or not 0 <= retries <= 2:
                raise RuntimeError("invalid durable retry budget")
            if code is not None and type(code) is not int:
                raise RuntimeError("invalid durable retry exit code")
            if (
                type(saved_restart) is not int
                or not 0 <= saved_restart <= restart_count
            ):
                raise RuntimeError("invalid or regressing durable restart count")
            # Preemption can make torchrun exit 1, not just 143. Only a native
            # new allocation resets that terminal result; the retry cap survives.
            state = {
                "command_sha256": identity,
                "retries": retries,
                "exit_code": None if restart_count > saved_restart else code,
                "restart_count": restart_count,
            }
        if state["exit_code"] not in (None, 0):
            return state["exit_code"]
        # Successful reentry still runs the child's authenticated output skip-guard.
        state["exit_code"] = None
        child: subprocess.Popen[bytes] | None = None

        def terminate(signum: int, frame: FrameType | None) -> None:
            """Stop the entire child group without retrying intentional signals.

            Args:
                signum (int): Delivered termination signal.
                frame (FrameType | None): Interrupted Python frame, unused.

            Returns:
                None.
            """
            # Do not call poll/wait here: interrupted Popen.wait may hold its
            # non-reentrant waitpid lock. Reap only after its stack unwinds.
            if child is not None:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGTERM)
            raise SystemExit(128 + signum)

        previous: dict[
            signal.Signals, Callable[[int, FrameType | None], object] | int | None
        ] = {
            signum: signal.signal(signum, terminate)
            for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
        }
        try:
            while True:
                publish_state(state_path, state)
                attempt: int = state["retries"] + 1
                output: Path = state_path.with_suffix(f".attempt{attempt}.log")
                log.info("attempt %d/3; child output: %s", attempt, output)
                # Append survives requeue without erasing the interrupted incarnation.
                start: int = output.stat().st_size if output.exists() else 0
                environment: dict[str, str] = dict(os.environ)
                environment["STOVE_RETRY_ATTEMPT"] = str(attempt)
                with output.open("ab") as stream:
                    child = subprocess.Popen(
                        command,
                        stdout=stream,
                        stderr=stream,
                        start_new_session=True,
                        env=environment,
                    )
                    return_code: int = child.wait()
                if return_code == 0:
                    state["exit_code"] = 0
                else:
                    # Classification is only this incarnation, not stale preemption logs.
                    incarnation: Path = state_path.with_suffix(".last.log")
                    with output.open("rb") as source, incarnation.open("wb") as target:
                        source.seek(start)
                        block: bytes
                        while block := source.read(65536):
                            target.write(block)
                    if state["retries"] < 2 and retryable(incarnation, return_code):
                        state["retries"] += 1
                        publish_state(state_path, state)
                        log.warning(
                            "transient failure %d; retrying after %.1fs",
                            return_code,
                            backoff_seconds,
                        )
                        time.sleep(backoff_seconds)
                        continue
                    state["exit_code"] = (
                        return_code if return_code >= 0 else 128 - return_code
                    )
                publish_state(state_path, state)
                return state["exit_code"]
        finally:
            if child is not None and child.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            for signum, handler in previous.items():
                signal.signal(signum, handler)


def main(argv: list[str] | None = None) -> int:
    """Resolve durable SLURM identity and execute the bounded retry wrapper.

    Args:
        argv (list[str] | None): CLI arguments; defaults to sys.argv.

    Returns:
        int: Child result after bounded retry.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args: argparse.Namespace = parser.parse_args(argv)
    command: list[str] = args.command
    if command and command[0] == "--":
        command = command[1:]
    jobref: str = os.environ.get("SLURM_JOB_ID", "")
    task: str = os.environ.get("SLURM_ARRAY_TASK_ID", "")
    if not jobref.isdecimal() or (task and not task.isdecimal()):
        raise RuntimeError("retry runner requires a numeric SLURM job identity")
    root: Path = logs_dir("M4.9.4_pretraining") / "retry"
    root.mkdir(parents=True, exist_ok=True)
    state_path: Path = root / f"{jobref}{'_' + task if task else ''}.json"
    logger: logging.Logger = setup_logger(
        "m49.retry", state_path.with_suffix(".runner.log"), mode="a"
    )
    logger.addHandler(logging.StreamHandler())
    return run(command, state_path)


if __name__ == "__main__":
    raise SystemExit(main())
