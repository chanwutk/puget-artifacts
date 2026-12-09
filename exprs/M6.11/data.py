# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Attach original Muse frame labels to existing authenticated prefix caches."""

from __future__ import annotations

import importlib.util
import math
import sys
from collections.abc import Mapping, Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import cast, Literal

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "exprs/M6.5"))
import m65  # noqa: E402,F401 -- existing experiment dependency bootstrap.
import torch  # noqa: E402
from m633.clock import (  # noqa: E402
    FrameClock,
    outward_frame_mask,
    TemporalRange,
    timestamps_fit_duration,
)
from m634.features import FrozenFeatures  # noqa: E402
from m634.loss import ClassMass, recompute_class_mass_rows  # noqa: E402
from m65.artifact import binding, read_bound_json  # noqa: E402
from m65.data import (  # noqa: E402
    build_unified_dataset,
    DATA_SCHEMA,
    UnifiedDataset,
    UnifiedLabelView,
)
from torch.utils.data import Dataset  # noqa: E402


def load_muse_ranges(
    llava_export: tuple[Path, str],
    videomarathon_exports: Sequence[tuple[Path, str]] = (),
) -> dict[str, tuple[TemporalRange, ...]]:
    """Reuse existing accepted-row readers on explicitly pinned original exports.

    Args:
        llava_export (tuple[Path, str]): Muse V2 directory and manifest SHA-256.
        videomarathon_exports (Sequence[tuple[Path, str]]): Independent V2 export
            directories and manifest SHA-256 digests; empty for LLaVA-only data.
    Returns:
        dict[str, tuple[TemporalRange, ...]]: Current original ranges by sample ID.
    Raises:
        RuntimeError: An export differs from its digest or repeats a sample ID.
    """
    # These standalone experiment modules already own export authentication,
    # accepted/video-dependent filtering and original range validation.
    sys.path.insert(0, str(REPO_ROOT / "exprs/M6.5.3_verified_masks"))
    sys.path.insert(0, str(REPO_ROOT / "exprs/M6.6"))
    from videomarathon import load_exports

    spec: ModuleSpec | None = importlib.util.spec_from_file_location(
        "m611_muse_export_reader",
        REPO_ROOT / "exprs/M6.5.3_verified_masks/prepare_v2.py",
    )
    assert spec is not None and spec.loader is not None
    export_reader: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = export_reader
    spec.loader.exec_module(export_reader)

    directory: Path
    digest: str
    directory, digest = llava_export
    read_bound_json(directory / "manifest.json", digest)
    samples: dict[str, dict[str, object]] = export_reader.accepted_rows(directory)
    for sample in load_exports(videomarathon_exports):
        sample_id: str = cast(str, sample["sample_id"])
        if sample_id in samples:
            raise RuntimeError(f"Muse exports repeat sample ID: {sample_id}")
        samples[sample_id] = sample
    return {
        sample_id: tuple(
            TemporalRange(
                interval["start_seconds"], interval["end_seconds"], str(index)
            )
            for index, interval in enumerate(
                cast(list[dict[str, float]], sample["training_ranges"])
            )
        )
        for sample_id, sample in samples.items()
    }


class TemporalDataset(Dataset[dict[str, torch.Tensor]]):
    """Read cached S1 prefixes and raw frame supervision, never selected patch labels.

    Attributes:
        source (UnifiedDataset): Existing authenticated feature stores and inventory.
        targets (tuple[torch.Tensor, ...]): Original Muse labels (F,) per example.
        timestamps (tuple[torch.Tensor, ...]): Exact-clock timestamps cast to FP32.
    """

    def __init__(
        self,
        source: UnifiedDataset,
        ranges_by_context: Mapping[str, tuple[TemporalRange, ...]],
    ) -> None:
        """Project authenticated current Muse ranges before any timestamp rounding.

        Args:
            source (UnifiedDataset): Half-resolution S1-compatible prefix caches.
            ranges_by_context (Mapping[str, tuple[TemporalRange, ...]]): Original
                accepted Muse ranges joined by context/sample ID, not old roster
                ranges or selected mask targets. The caller authenticates the
                export and binds its digest into the training run identity.
        Returns:
            None.
        Raises:
            ValueError: A localized example lacks valid original Muse ranges.
        """
        super().__init__()
        self.source: UnifiedDataset = source
        targets: list[torch.Tensor] = []  # Each tensor (F,).
        timestamps: list[torch.Tensor] = []  # Each tensor (F,).
        for example, localized in zip(
            source.labels.examples, source.labels.is_temporal, strict=True
        ):
            row: dict[str, object] = cast(dict[str, object], example["row"])
            context_id: str = cast(str, row["context_id"])
            provenance: dict[str, object] = cast(
                dict[str, object], example["clock_provenance"]
            )
            times: tuple[float, ...] = tuple(
                cast(list[float], provenance["timestamps_seconds"])
            )
            if localized:
                ranges: tuple[TemporalRange, ...] | None = ranges_by_context.get(
                    context_id
                )
                duration: float = float(cast(float, row["duration_seconds"]))
                source_fps: float = float(cast(float, provenance["source_fps"]))
                if (
                    not ranges
                    or any(
                        not math.isfinite(interval.start_seconds)
                        or not math.isfinite(interval.end_seconds)
                        or not 0 <= interval.start_seconds < interval.end_seconds
                        for interval in ranges
                    )
                    or not timestamps_fit_duration(
                        tuple(interval.end_seconds for interval in ranges),
                        duration,
                        source_fps,
                    )
                ):
                    raise ValueError(f"missing or invalid Muse ranges: {context_id}")
                # Muse/container durations can differ by a fraction of a source
                # frame. Reuse M6.3's clock tolerance; outward projection already
                # clamps ranges to the sampled extent without changing the ranges.
                clock: FrameClock = FrameClock(
                    cast(str, provenance.get("media_sha256", "")),
                    cast(str, provenance.get("decoder_identity", "")),
                    cast(str, provenance.get("library_identity", "")),
                    cast(int, provenance["source_frame_count"]),
                    source_fps,
                    tuple(cast(list[int], provenance["sampled_source_frame_indices"])),
                    times,
                )
                frames: tuple[bool, ...] = outward_frame_mask(clock, ranges)
            else:
                frames = (True,) * len(times)
            targets.append(torch.tensor(frames, dtype=torch.bool))  # (F,)
            timestamps.append(torch.tensor(times, dtype=torch.float32))  # (F,)
        self.targets: tuple[torch.Tensor, ...] = tuple(targets)  # Each (F,).
        self.timestamps: tuple[torch.Tensor, ...] = tuple(timestamps)  # Each (F,).

    def __len__(self) -> int:
        """Return the selected, unchanged half-resolution population.

        Returns:
            int: Number of examples.
        """
        return len(self.targets)

    @property
    def example_ids(self) -> tuple[str, ...]:
        """Return identities in the unchanged source-inventory order.

        Returns:
            tuple[str, ...]: Stable per-example identities for validation resume.
        """
        return self.source.labels.example_ids

    @property
    def is_temporal(self) -> tuple[bool, ...]:
        """Return localization flags without consulting selected mask winners.

        Returns:
            tuple[bool, ...]: Original localized-versus-replay category flags.
        """
        return self.source.labels.is_temporal

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Load only frozen features and original frame labels for one video.

        Args:
            index (int): Example position shared with the source inventory.
        Returns:
            dict[str, torch.Tensor]: Unbatched cache inputs and target_frame_muse.
        Requirements:
            Existing cache authentication establishes matching timestamps and
            complete, unpadded frame/patch geometry. HF's microbatch-one collator
            keeps these tensors as unsqueeze views rather than padded copies.
        """
        example_id: str = self.source.labels.example_ids[index]
        vision: FrozenFeatures = self.source.vision.get(example_id)
        text: FrozenFeatures = self.source.text.get(example_id)
        return {
            "vision": vision.hidden,
            "patch_mask": vision.mask,
            "text": text.hidden,
            "text_mask": text.mask,
            "timestamps": self.timestamps[index],
            "target_frame_muse": self.targets[index],
        }

    def class_mass(self) -> ClassMass:
        """Compute temporal BCE mass from raw frames, never selected cube labels.

        Returns:
            ClassMass: Per-sample-normalized positive/negative training mass.
        Raises:
            ValueError: The selected training data lacks either target class.
        """
        return recompute_class_mass_rows(
            (target, torch.ones_like(target)) for target in self.targets
        )


def load_cached_inputs(
    inventory_path: Path,
    *,
    expected_sha256: str,
    expected_source_contract_sha256: str,
    split: Literal["train", "validation"],
) -> UnifiedDataset:
    """Authenticate roster/cache metadata without loading 75k unused patch results.

    Args:
        inventory_path (Path): Existing M6.6 V6 half-resolution inventory.
        expected_sha256 (str): Pinned inventory digest.
        expected_source_contract_sha256 (str): Original M4.9 Text S1 contract.
        split (Literal["train", "validation"]): Expected video-disjoint split.
    Returns:
        UnifiedDataset: Existing authenticated prefix-cache routes; its selected
            patch-label interface is intentionally unused by TemporalDataset.
    Raises:
        RuntimeError: The inventory split, source or example identities differ.
    """
    payload: dict[str, object] = read_bound_json(inventory_path, expected_sha256)
    examples: tuple[dict[str, object], ...] = tuple(
        cast(list[dict[str, object]], payload["examples"])
    )
    example_ids: tuple[str, ...] = tuple(
        cast(dict[str, str], example["row"])["example_id"] for example in examples
    )
    if (
        payload.get("schema_version") != DATA_SCHEMA
        or payload.get("split") != split
        or binding(payload, "source_export")["contract_sha256"]
        != expected_source_contract_sha256
        or not examples
        or len(set(example_ids)) != len(example_ids)
    ):
        raise RuntimeError("M6.11 cache inventory split, source or examples differ")
    # Reuse the existing feature route implementation. Empty result/mass fields
    # prevent eager reads of Qwen evidence and spatial/joint masks we do not train.
    labels: UnifiedLabelView = UnifiedLabelView(
        payload, expected_sha256, examples, (), {}, ()
    )
    return build_unified_dataset(labels)
