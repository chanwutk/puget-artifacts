# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Stable sample identities for cached temporal-pruning artifacts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping


def sample_identity(
    task: str,
    doc_id: int,
    doc: Mapping[str, object],
    prompt: str,
) -> dict[str, object]:
    """Build the canonical, answer-free identity for one benchmark document.

    Args:
        task (str): Fully qualified lmms-eval task name.
        doc_id (int): Original row index within the task split.
        doc (Mapping[str, object]): Raw benchmark document.
        prompt (str): Exact formatted text passed to the model and pruner.

    Returns:
        dict[str, object]: JSON-compatible identity in a fixed field order.

    Raises:
        ValueError: If ``task``, ``video``, ``question``, or ``prompt`` is
            absent, or if ``doc_id`` is negative.
    """
    normalized_task: str = task.strip()
    if not normalized_task:
        raise ValueError("sample identity requires a non-empty task")
    if doc_id < 0:
        raise ValueError(f"sample identity requires doc_id >= 0; got {doc_id}")
    if not prompt.strip():
        raise ValueError("sample identity requires a non-empty formatted prompt")
    video_value: object = doc.get("video")
    question_value: object = doc.get("question")
    if not isinstance(video_value, str) or not video_value.strip():
        raise ValueError("sample identity requires a non-empty doc video")
    if not isinstance(question_value, str) or not question_value.strip():
        raise ValueError("sample identity requires a non-empty doc question")

    return {
        "subtask": normalized_task,
        "doc_id": doc_id,
        "question": question_value,
        "video": video_value,
        "prompt": prompt,
    }


def sample_identity_sha256(
    task: str,
    doc_id: int,
    doc: Mapping[str, object],
    prompt: str,
) -> str:
    """Hash one canonical benchmark identity.

    Args:
        task (str): Fully qualified lmms-eval task name.
        doc_id (int): Original row index within the task split.
        doc (Mapping[str, object]): Raw benchmark document.
        prompt (str): Exact formatted text passed to the model and pruner.

    Returns:
        str: Lowercase SHA-256 digest of the canonical JSON identity.
    """
    identity: dict[str, object] = sample_identity(task, doc_id, doc, prompt)
    encoded: bytes = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sample_key(
    task: str,
    doc_id: int,
    doc: Mapping[str, object],
    prompt: str,
) -> str:
    """Create a readable, filesystem-safe key for one benchmark sample.

    Args:
        task (str): Fully qualified lmms-eval task name.
        doc_id (int): Original row index within the task split.
        doc (Mapping[str, object]): Raw benchmark document.
        prompt (str): Exact formatted text passed to the model and pruner.

    Returns:
        str: Task/document prefix plus a 16-hex canonical identity tag.
    """
    digest: str = sample_identity_sha256(task, doc_id, doc, prompt)
    return f"{task.strip()}__d{doc_id:03d}__{digest[:16]}"
