# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Load and apply task-qualified lmms-eval document allowlists.

Document IDs are local to an lmms-eval leaf task.  The active-task context
keeps equal IDs from different subtasks distinct while the shared
``create_iterator`` hook filters requests.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from functools import wraps
from pathlib import Path
from typing import cast

# The leaf task whose iterator is currently being built.
_ACTIVE_TASK: ContextVar[object | None] = ContextVar(
    "stove_active_lmms_task", default=None
)
_SUPPORTED_MANIFEST_SCHEMAS = {
    "m5.3-hard-dev-manifest-v1",
    "m5.3-hard-dev-manifest-v2",
}


def load_task_allowlists(path: str | Path) -> dict[str, tuple[int, ...]]:
    """Load strict task-to-document-ID allowlists from JSON.

    The JSON may be a direct ``task -> list[int]`` mapping or a full M5.3
    manifest containing that mapping under its top-level ``allowlists`` key.
    Task names are retained verbatim for exact lookup.

    Args:
        path (str | Path): JSON mapping or M5.3 manifest path.

    Returns:
        dict[str, tuple[int, ...]]: Validated allowlists ordered by task name.

    Raises:
        ValueError: The JSON shape, task name, or document IDs are invalid.
    """
    allowlist_path: Path = Path(path)
    payload: object = json.loads(allowlist_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Task allowlist must be a JSON object: {allowlist_path}")

    root: dict[object, object] = cast(dict[object, object], payload)
    is_manifest: bool = "allowlists" in root
    if is_manifest and (
        root.get("schema_version") not in _SUPPORTED_MANIFEST_SCHEMAS
        or root.get("development_only") is not True
    ):
        raise ValueError(
            f"Task allowlist manifest has an unsupported contract: {allowlist_path}"
        )
    raw_allowlists: object = root.get("allowlists", root)
    if not isinstance(raw_allowlists, dict):
        raise ValueError(
            f"Top-level 'allowlists' must be a task mapping: {allowlist_path}"
        )

    task_mapping: dict[object, object] = cast(dict[object, object], raw_allowlists)
    parsed: dict[str, tuple[int, ...]] = {}
    for raw_task_name, raw_doc_ids in task_mapping.items():
        if (
            not isinstance(raw_task_name, str)
            or not raw_task_name
            or raw_task_name != raw_task_name.strip()
        ):
            raise ValueError(
                f"Task names must be non-empty exact strings: {raw_task_name!r}"
            )
        if not isinstance(raw_doc_ids, list):
            raise ValueError(
                f"Allowlist for task {raw_task_name!r} must be a JSON list"
            )

        doc_ids: list[int] = []
        for raw_doc_id in raw_doc_ids:
            if type(raw_doc_id) is not int or raw_doc_id < 0:
                raise ValueError(
                    f"Allowlist for task {raw_task_name!r} contains invalid "
                    f"document ID {raw_doc_id!r}; IDs must be nonnegative integers"
                )
            doc_ids.append(raw_doc_id)
        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError(
                f"Allowlist for task {raw_task_name!r} contains duplicate IDs"
            )
        if doc_ids != sorted(doc_ids):
            raise ValueError(f"Allowlist for task {raw_task_name!r} must be sorted")
        parsed[raw_task_name] = tuple(doc_ids)

    normalized: dict[str, tuple[int, ...]] = {
        task_name: parsed[task_name] for task_name in sorted(parsed)
    }
    if is_manifest:
        canonical: bytes = (
            json.dumps(
                {task: list(doc_ids) for task, doc_ids in normalized.items()},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        actual_digest: str = hashlib.sha256(canonical).hexdigest()
        if root.get("allowlists_sha256") != actual_digest:
            raise ValueError(
                f"Task allowlist manifest digest mismatch: {allowlist_path}"
            )
    return normalized


def active_task_name() -> str:
    """Return the exact name of the active lmms-eval leaf task.

    Returns:
        str: The leaf task's configured registry name.

    Raises:
        RuntimeError: No patched task method is active or its name is invalid.
    """
    task: object | None = _ACTIVE_TASK.get()
    if task is None:
        raise RuntimeError("No lmms-eval leaf task is currently active")

    config: object | None = getattr(task, "config", None)
    task_name: object | None = getattr(config, "task", None)
    if task_name is None and isinstance(config, Mapping):
        task_name = config.get("task")
    if not isinstance(task_name, str) or not task_name:
        raise RuntimeError("Active lmms-eval task has no exact configured task name")
    return task_name


def active_task_doc_ids(
    allowlists: Mapping[str, tuple[int, ...]],
) -> tuple[int, ...]:
    """Look up document IDs for the active task without alias fallback.

    Args:
        allowlists (Mapping[str, tuple[int, ...]]): Task-qualified allowlists.

    Returns:
        tuple[int, ...]: IDs belonging only to the active leaf task.

    Raises:
        RuntimeError: No lmms-eval leaf task is currently active.
        ValueError: The active task has no exact allowlist entry.
    """
    task_name: str = active_task_name()
    try:
        return allowlists[task_name]
    except KeyError as error:
        raise ValueError(
            f"Task-qualified allowlist has no exact entry for active task {task_name!r}"
        ) from error


def _call_with_active_task(
    method: Callable[..., object],
    task: object,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> object:
    """Call one Task method while exposing its concrete instance.

    Args:
        method (Callable[..., object]): Original unbound Task method.
        task (object): Concrete leaf task instance.
        args (tuple[object, ...]): Positional method arguments.
        kwargs (dict[str, object]): Keyword method arguments.

    Returns:
        object: The original method result.
    """
    token: Token[object | None] = _ACTIVE_TASK.set(task)
    try:
        return method(task, *args, **kwargs)
    finally:
        _ACTIVE_TASK.reset(token)


@contextmanager
def track_active_lmms_task(
    task_class: type[object] | None = None,
) -> Iterator[None]:
    """Expose the leaf task during lmms-eval iterator construction.

    By default this temporarily patches ``lmms_eval.api.task.Task``.  The
    optional class argument supports lightweight testing.  Both methods and
    the context variable are restored even when request construction fails.

    Args:
        task_class (type[object] | None): Task base class to patch, defaulting
            to lmms-eval's ``Task``.

    Yields:
        None.

    Raises:
        AttributeError: The selected class lacks either patched method.
    """
    resolved_task_class: type[object]
    if task_class is None:
        # Deferred import preserves eval's existing lmms-eval path bootstrap.
        from lmms_eval.api.task import Task

        resolved_task_class = Task
    else:
        resolved_task_class = task_class

    original_build: Callable[..., object] = getattr(
        resolved_task_class, "build_all_requests"
    )
    original_doc_iterator: Callable[..., object] = getattr(
        resolved_task_class, "doc_iterator"
    )

    @wraps(original_build)
    def tracked_build(task: object, *args: object, **kwargs: object) -> object:
        """Run request construction with its concrete task active."""
        return _call_with_active_task(original_build, task, args, kwargs)

    @wraps(original_doc_iterator)
    def tracked_doc_iterator(task: object, *args: object, **kwargs: object) -> object:
        """Create a document iterator with its concrete task active."""
        return _call_with_active_task(original_doc_iterator, task, args, kwargs)

    setattr(resolved_task_class, "build_all_requests", tracked_build)
    setattr(resolved_task_class, "doc_iterator", tracked_doc_iterator)
    try:
        yield
    finally:
        setattr(resolved_task_class, "build_all_requests", original_build)
        setattr(resolved_task_class, "doc_iterator", original_doc_iterator)
