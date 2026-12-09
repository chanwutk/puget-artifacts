# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Resume native benchmark generation from paired answer/timing checkpoints.

Only completed, error-free samples are cached. Replaying their original timing
rows preserves TTFT and pruning statistics instead of measuring cache-hit time.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast, TYPE_CHECKING
from unittest.mock import patch

from stove.slurm import atomic_write_text

if TYPE_CHECKING:
    from lmms_eval.api.instance import Instance


def _request_key(
    prompt: str,
    kwargs: dict[str, object],
    task: str,
    split: str,
    doc_id: int,
) -> str:
    """Fingerprint a native request without its nonserializable visual callable.

    Args:
        prompt (str): Exact rendered question.
        kwargs (dict[str, object]): Normalized generation arguments.
        task (str): Native benchmark task.
        split (str): Dataset split.
        doc_id (int): Split-local sample identity.

    Returns:
        str: SHA-256 of the deterministic request fields.
    """
    payload: str = json.dumps(
        [prompt, kwargs, task, split, doc_id], sort_keys=True, allow_nan=False
    )
    return hashlib.sha256(payload.encode()).hexdigest()


@contextmanager
def resume_samples(
    model: Any, cache_root: Path, contract: dict[str, object]
) -> Iterator[None]:
    """Checkpoint each native response together with its finalized timing row.

    The fixed benchmark uses one greedy response per unique task/document. Its
    contract pins the checkpoint, gate, source, population and modulo slice.
    Native evaluation still scores the full request list in its original order.
    Call after configure_model clears timings and resets the timing sink, so
    restored rows replace a stale partial JSONL rather than duplicating it.
    No tensors or inference implementations are changed here.

    Args:
        model (Any): Native evaluator model with timing and cache hooks; the
            installed lmms wrappers have a heterogeneous, untyped interface.
        cache_root (Path): Persistent directory private to this cell/slice.
        contract (dict[str, object]): Exact source/model/benchmark identity.

    Yields:
        None: Temporary per-sample resume enabled for native generation.

    Raises:
        ValueError: Cache identity, request uniqueness or timing identity differs.
        OSError: A paired sample checkpoint cannot be published durably.
    """
    identity: dict[str, object] = {"schema": "m636-sample-resume-v1", **contract}
    manifest: Path = cache_root / "identity.json"
    if cache_root.is_symlink() or manifest.is_symlink():
        raise ValueError("sample resume identity must not be indirect")
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("sample resume contract differs")
    else:
        atomic_write_text(manifest, json.dumps(identity, sort_keys=True))
    original_generate: Any = model.generate_until

    def generate(requests: Sequence[Instance]) -> list[str]:
        """Reuse successful samples, then run native generation once on the rest.

        Args:
            requests (Sequence[Instance]): Full native evaluator request list.

        Returns:
            list[str]: Responses in the original request order.

        Raises:
            ValueError: Sample identity or native response coverage differs.
        """
        from eval.models import _base

        keys: list[str] = []
        by_id: dict[tuple[str, int], tuple[str, str]] = {}
        answers: dict[str, str] = {}
        pending: list[Instance] = []
        for request in requests:
            # lmms types args as a variable-length tuple; video-generation
            # requests always carry these six fields. This cast moves no data.
            request_args: tuple[str, Any, Any, int, str, str] = cast(
                tuple[str, Any, Any, int, str, str], request.args
            )
            prompt, kwargs, _, doc_id, task, split = request_args
            if callable(kwargs):
                kwargs = kwargs(model.task_dict[task][split][doc_id])
            kwargs = model._normalize_gen_kwargs(dict(cast(dict[str, object], kwargs)))
            key: str = _request_key(prompt, kwargs, task, split, doc_id)
            if (task, doc_id) in by_id:
                raise ValueError("sample resume requires unique task/document requests")
            by_id[(task, doc_id)] = (split, key)
            keys.append(key)
            path: Path = cache_root / f"{key}.json"
            if path.is_symlink():
                raise ValueError("sample resume record must not be indirect")
            if not path.exists():
                pending.append(request)
                continue
            record: dict[str, Any] = json.loads(path.read_text())
            timing: dict[str, Any] = record["timing"]
            response: str = record["response"]
            if (
                record["request_sha256"] != key
                or timing["task"] != task
                or timing["doc_id"] != doc_id
                or not isinstance(response, str)
                or "error" in timing
                or "timing_error" in timing
            ):
                raise ValueError("sample resume record differs or is incomplete")
            answers[key] = response
            model.timings.append(timing)
            model._on_timing_recorded(doc_id, timing)

        cached: int = len(answers)
        total: int = len(requests)
        original_report: Any = _base._safe_job_report
        original_partial: Any = model.cache_hook.add_partial

        def progress(pct: float, *, progress_total: tuple[int, int]) -> None:
            """Include reused samples in native generation's progress count.

            Args:
                pct (float): Native pending-only percentage, superseded by count.
                progress_total (tuple[int, int]): Finished and total pending rows.

            Returns:
                None.
            """
            done: int = cached + progress_total[0]
            original_report(
                100.0 * done / total if total else 100.0,
                progress_total=(done, total),
            )

        def save(method: str, args: tuple[Any, ...], response: str) -> None:
            """Publish successful pairs after native timing finalization.

            Args:
                method (str): Native generation hook name.
                args (tuple[Any, ...]): Rendered prompt and normalized kwargs.
                response (str): Generated answer, possibly blank after failure.

            Returns:
                None.

            Raises:
                ValueError: Hook request and finalized timing identities differ.
            """
            timing: dict[str, Any] = model.timings[-1]
            if "error" not in timing and "timing_error" not in timing:
                task: str = timing["task"]
                doc_id: int = timing["doc_id"]
                split, key = by_id[(task, doc_id)]
                if (
                    method != "generate_until"
                    or _request_key(args[0], args[1], task, split, doc_id) != key
                ):
                    raise ValueError("sample resume hook/timing identity differs")
                record: dict[str, object] = {
                    "request_sha256": key,
                    "response": response,
                    "timing": timing,
                }
                atomic_write_text(cache_root / f"{key}.json", json.dumps(record))
            original_partial(method, args, response)

        progress(0.0, progress_total=(0, len(pending)))
        if pending:
            # The native cache hook runs after every answer + timing pair, so a
            # preemption loses at most the one sample currently being computed.
            with patch.object(model.cache_hook, "add_partial", side_effect=save):
                with patch.object(_base, "_safe_job_report", side_effect=progress):
                    generated: list[str] = original_generate(pending)
            if len(generated) != len(pending):
                raise ValueError("sample resume native response coverage differs")
            answers.update(zip((key for key in keys if key not in answers), generated))
        return [answers[key] for key in keys]

    with patch.object(model, "generate_until", side_effect=generate):
        yield
