# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Replay authenticated M4.4 keep policies through the shared Qwen path.

Score collection and temporal composition are intentionally separate from
generation. Each prompt-conditioned sample owns one compressed NumPy artifact
containing every preregistered method/budget mask. This backend authenticates
the global manifest and the selected sample file, verifies the exact dense-grid
budget, and emits the mask as a finest-only :class:`ScaleSpec`.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
from PIL import Image
from stove.topk import budget_from_ratio

from eval.models.multires.backends.common.base import MultiResBackend
from eval.models.multires.context_clamp import context_token_budget
from eval.models.multires.geom import ScaleSpec
from eval.temporal_pruning.evidence import decoded_rgb_sha256
from eval.temporal_pruning.identity import sample_key

POLICY_SCHEMA_VERSION: str = "m4.4-policy-v1"
_SHA256_RE: re.Pattern[str] = re.compile(r"[0-9a-f]{64}")
_METHOD_RE: re.Pattern[str] = re.compile(r"[a-z0-9_]+")


def keep_ratio_tag(keep_ratio: float) -> str:
    """Format a keep ratio as a stable policy-array suffix.

    Args:
        keep_ratio (float): Fraction in ``(0, 1]``.

    Returns:
        str: Tag such as ``"k0p1"``.

    Raises:
        ValueError: If the ratio is outside ``(0, 1]``.
    """
    if not 0.0 < keep_ratio <= 1.0:
        raise ValueError(f"keep_ratio must be in (0, 1]; got {keep_ratio}")
    rendered: str = format(keep_ratio, "g")
    return f"k{rendered.replace('.', 'p')}"


def _read_manifest(path: Path, expected_sha256: str) -> dict[str, object]:
    """Authenticate and parse one policy manifest.

    Args:
        path (Path): Absolute manifest path.
        expected_sha256 (str): Exact lowercase digest.

    Returns:
        dict[str, object]: Parsed manifest mapping.

    Raises:
        RuntimeError: If the path, digest, JSON, or schema is invalid.
    """
    if _SHA256_RE.fullmatch(expected_sha256) is None:
        raise RuntimeError("M4.4 policy manifest digest must be 64 lowercase hex")
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise RuntimeError(
            f"M4.4 policy manifest must be an absolute regular file: {path}"
        )
    try:
        manifest_bytes: bytes = path.read_bytes()
    except OSError as error:
        raise RuntimeError(f"cannot read M4.4 policy manifest: {path}") from error
    actual_sha256: str = hashlib.sha256(manifest_bytes).hexdigest()
    if not hmac.compare_digest(actual_sha256, expected_sha256):
        raise RuntimeError(
            f"M4.4 policy manifest digest mismatch: {actual_sha256} != "
            f"{expected_sha256}"
        )
    try:
        raw: object = json.loads(manifest_bytes)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot parse M4.4 policy manifest: {path}") from error
    if not isinstance(raw, dict):
        raise RuntimeError("M4.4 policy manifest root must be an object")
    manifest: dict[str, object] = cast(dict[str, object], raw)
    if manifest.get("schema_version") != POLICY_SCHEMA_VERSION:
        raise RuntimeError(
            "unsupported M4.4 policy schema: " f"{manifest.get('schema_version')!r}"
        )
    return manifest


class M44ReplayBackend(MultiResBackend):
    """Replay one precomputed temporal/spatial policy at an exact token budget.

    Attributes:
        _root (Path): Authenticated policy artifact root.
        _method (str): Selected policy method.
        _keep_ratio (float): Dense-grid keep fraction.
        _array_key (str): NumPy array name for the method/budget pair.
        _records (Mapping[str, object]): Sample records from the manifest.
        _last_context_clamp (None): Compatibility with wrapper timing metadata.
    """

    def __init__(
        self,
        host: Any,
        *,
        keep_ratio: float,
        m44_policy_root: str | Path,
        m44_policy_manifest_sha256: str,
        m44_method: str,
    ) -> None:
        """Load one authenticated policy manifest.

        Args:
            host (Any): Owning Qwen multi-resolution wrapper.
            keep_ratio (float): Dense-grid fraction selected by every sample.
            m44_policy_root (str | Path): Absolute directory containing
                ``manifest.json`` and sample files.
            m44_policy_manifest_sha256 (str): Expected manifest digest.
            m44_method (str): Method array prefix in every sample archive.

        Returns:
            None.

        Raises:
            ValueError: If the method or keep ratio is invalid/unregistered.
            RuntimeError: If the policy root or manifest is unauthenticated.
        """
        super().__init__(host)
        root: Path = Path(m44_policy_root).expanduser()
        if not root.is_absolute() or root.is_symlink() or not root.is_dir():
            raise RuntimeError(
                f"M4.4 policy root must be an absolute regular directory: {root}"
            )
        method: str = str(m44_method)
        if _METHOD_RE.fullmatch(method) is None:
            raise ValueError(f"invalid M4.4 method identifier: {method!r}")
        ratio: float = float(keep_ratio)
        ratio_tag: str = keep_ratio_tag(ratio)
        manifest: dict[str, object] = _read_manifest(
            root / "manifest.json", str(m44_policy_manifest_sha256)
        )
        methods_raw: object = manifest.get("methods")
        ratios_raw: object = manifest.get("keep_ratios")
        records_raw: object = manifest.get("records")
        if not isinstance(methods_raw, list) or method not in methods_raw:
            raise ValueError(f"M4.4 method {method!r} is absent from the manifest")
        if not isinstance(ratios_raw, list) or not any(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and abs(float(value) - ratio) <= 1e-12
            for value in ratios_raw
        ):
            raise ValueError(f"keep ratio {ratio:g} is absent from the manifest")
        if not isinstance(records_raw, Mapping) or not records_raw:
            raise RuntimeError("M4.4 policy manifest has no sample records")

        self._root: Path = root.resolve()
        self._method: str = method
        self._keep_ratio: float = ratio
        self._array_key: str = f"{method}__{ratio_tag}"
        self._records: Mapping[str, object] = cast(Mapping[str, object], records_raw)
        self._last_context_clamp: None = None

    def num_scales(self) -> int:
        """Return the single finest replay scale.

        Returns:
            int: Always one.
        """
        return 1

    def _sample_mask(self, key: str) -> tuple[np.ndarray, str]:
        """Load one authenticated mask and its decoded-evidence digest.

        Args:
            key (str): Canonical sample digest.

        Returns:
            tuple[np.ndarray, str]: Boolean mask and expected ordered RGB
            evidence digest.

        Raises:
            KeyError: If the sample or requested array is absent.
            RuntimeError: If the manifest record, path, digest, or archive is
                malformed.
        """
        record_raw: object = self._records.get(key)
        if not isinstance(record_raw, Mapping):
            raise KeyError(f"M4.4 policy has no record for sample {key}")
        record: Mapping[str, object] = cast(Mapping[str, object], record_raw)
        relative_raw: object = record.get("file")
        digest_raw: object = record.get("sha256")
        evidence_digest_raw: object = record.get("decoded_rgb_sha256")
        if not isinstance(relative_raw, str) or not isinstance(digest_raw, str):
            raise RuntimeError(f"M4.4 policy record {key} lacks file/digest strings")
        if _SHA256_RE.fullmatch(digest_raw) is None:
            raise RuntimeError(f"M4.4 policy record {key} has an invalid digest")
        if (
            not isinstance(evidence_digest_raw, str)
            or _SHA256_RE.fullmatch(evidence_digest_raw) is None
        ):
            raise RuntimeError(
                f"M4.4 policy record {key} has an invalid evidence digest"
            )
        requested: Path = self._root / relative_raw
        if requested.is_symlink() or not requested.is_file():
            raise RuntimeError(f"M4.4 sample policy is missing or linked: {requested}")
        resolved: Path = requested.resolve()
        try:
            resolved.relative_to(self._root)
        except ValueError as error:
            raise RuntimeError(
                f"M4.4 sample path escapes policy root: {requested}"
            ) from error
        try:
            policy_bytes: bytes = resolved.read_bytes()
        except OSError as error:
            raise RuntimeError(f"cannot read M4.4 sample policy: {resolved}") from error
        actual: str = hashlib.sha256(policy_bytes).hexdigest()
        if not hmac.compare_digest(actual, digest_raw):
            raise RuntimeError(
                f"M4.4 sample policy digest mismatch for {key}: "
                f"{actual} != {digest_raw}"
            )
        try:
            # Authenticate and parse the same immutable byte string, avoiding
            # a hash/open race on shared artifact storage.
            with np.load(io.BytesIO(policy_bytes), allow_pickle=False) as archive:
                if self._array_key not in archive.files:
                    raise KeyError(
                        f"M4.4 sample {key} lacks policy array {self._array_key!r}"
                    )
                mask: np.ndarray = np.asarray(archive[self._array_key])
        except (OSError, ValueError) as error:
            raise RuntimeError(f"cannot load M4.4 sample policy: {resolved}") from error
        if mask.dtype != np.bool_:
            raise RuntimeError(
                f"M4.4 sample mask must be bool, got {mask.dtype} for {key}"
            )
        return mask, evidence_digest_raw

    def plan_scales(
        self,
        frames: list[Image.Image],
        prompt: str,
        base_inputs: Any,
        *,
        question: str | None = None,
    ) -> list[ScaleSpec]:
        """Load the current document's exact keep grid.

        Args:
            frames (list[Image.Image]): Exact decoded frames; used for count
                validation only.
            prompt (str): Exact formatted model prompt included in the cache
                identity to reject task-template drift.
            base_inputs (Any): Qwen processor outputs defining the native grid.
            question (str | None): Bare question, unused after identity lookup.

        Returns:
            list[ScaleSpec]: One finest-only policy decision.

        Raises:
            RuntimeError: If host document state or policy shape/count drifts.
        """
        del question
        task_raw: object = getattr(self.host, "_current_task", None)
        doc_id_raw: object = getattr(self.host, "_current_doc_id", None)
        doc_raw: object = getattr(self.host, "_current_doc", None)
        if (
            not isinstance(task_raw, str)
            or not isinstance(doc_id_raw, int)
            or isinstance(doc_id_raw, bool)
            or not isinstance(doc_raw, Mapping)
        ):
            raise RuntimeError(
                "M4.4 replay requires current task/doc-id/document metadata"
            )
        key: str = sample_key(
            task_raw,
            doc_id_raw,
            cast(Mapping[str, object], doc_raw),
            prompt,
        )
        mask: np.ndarray
        expected_evidence_sha256: str
        mask, expected_evidence_sha256 = self._sample_mask(key)  # (L,gh,gw) bool
        grid_t: int
        gh: int
        gw: int
        _proc_h: int
        _proc_w: int
        grid_t, gh, gw, _proc_h, _proc_w = self._base_geom(base_inputs)
        expected_shape: tuple[int, int, int] = (grid_t, gh, gw)
        if tuple(mask.shape) != expected_shape:
            raise RuntimeError(
                f"M4.4 policy shape {tuple(mask.shape)} != runtime {expected_shape} "
                f"for sample {key}"
            )
        if len(frames) != 2 * grid_t:
            raise RuntimeError(
                f"M4.4 runtime has {len(frames)} frames for {grid_t} cubes"
            )
        with self.host.timer("m44_evidence_hash_ms"):
            actual_evidence_sha256: str = decoded_rgb_sha256(frames)
        if not hmac.compare_digest(actual_evidence_sha256, expected_evidence_sha256):
            raise RuntimeError(
                f"M4.4 decoded evidence digest mismatch for {key}: "
                f"{actual_evidence_sha256} != {expected_evidence_sha256}"
            )
        expected_count: int = budget_from_ratio(int(mask.size), self._keep_ratio)
        maximum_visual_groups: int = context_token_budget()
        if expected_count > maximum_visual_groups:
            raise RuntimeError(
                f"M4.4 replay budget {expected_count} exceeds the live M4.1 "
                f"context clamp {maximum_visual_groups}; parity is undefined"
            )
        actual_count: int = int(mask.sum())
        if actual_count != expected_count:
            raise RuntimeError(
                f"M4.4 policy {self._array_key} keeps {actual_count}, expected "
                f"{expected_count} for sample {key}"
            )
        record_metric: object = getattr(self.host, "_record_metric", None)
        if callable(record_metric):
            record_metric("m44_policy_cache_hit", 1.0)
            record_metric("m44_policy_budget", float(expected_count))
        return [
            ScaleSpec(
                resize_ops=None,
                keep=mask,
                all_kept=False,
                scale_grid=(gh, gw),
                finest=(gh, gw),
                scores=None,
            )
        ]
