# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Frozen names and typed records for M6.3.4 training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Architecture = Literal["one_time_addback", "every_layer_addback", "m49_spatial"]
SourceKind = Literal["m41", "m49_text_so400m"]
CategoryMode = Literal["temporal", "all"]
DatasetSize = Literal["s", "l", "as_is"]
ViewName = Literal[
    "temporal_s",
    "temporal_l",
    "temporal_as_is",
    "all_s",
    "all_l",
    "all_as_is",
]
HeadName = Literal["spatial", "temporal", "joint"]
SpatialView = Literal["qwen_nearest32_half", "naflex_native_capped"]

ARCHITECTURES: tuple[Architecture, ...] = (
    "one_time_addback",
    "every_layer_addback",
)
CATEGORY_MODES: tuple[CategoryMode, ...] = ("temporal", "all")
DATASET_SIZES: tuple[DatasetSize, ...] = ("s", "l", "as_is")
HEAD_NAMES: tuple[HeadName, ...] = ("spatial", "temporal", "joint")
SPATIAL_VIEWS: tuple[SpatialView, ...] = (
    "qwen_nearest32_half",
    "naflex_native_capped",
)


def make_view(mode: CategoryMode, size: DatasetSize) -> ViewName:
    """Construct one explicit M6.3.2/M6.3.3 view name.

    Args:
        mode (CategoryMode): Category mode.
        size (DatasetSize): Size or provisional snapshot selector.

    Returns:
        ViewName: Exact roster/label view name.
    """
    views: dict[tuple[CategoryMode, DatasetSize], ViewName] = {
        ("temporal", "s"): "temporal_s",
        ("temporal", "l"): "temporal_l",
        ("temporal", "as_is"): "temporal_as_is",
        ("all", "s"): "all_s",
        ("all", "l"): "all_l",
        ("all", "as_is"): "all_as_is",
    }
    return views[(mode, size)]


@dataclass(frozen=True)
class InputDigests:
    """Authenticated input identities required by every run.

    Attributes:
        candidate_directory_sha256 (str): M6.3.1 candidate directory digest.
        labels_manifest_sha256 (str): M6.3.3 label-bundle manifest digest.
        view_rows_sha256 (str): Exact selected row-order digest.
        calibration_protocol_sha256 (str | None): Generated six-arm protocol;
            absent for explicitly fixed production runs.
        smoke_artifact_sha256 (str | None): Post-smoke geometry decision.
        calibration_decision_sha256 (str | None): Post-calibration LR decision.
    """

    candidate_directory_sha256: str
    labels_manifest_sha256: str
    view_rows_sha256: str
    calibration_protocol_sha256: str | None = None
    smoke_artifact_sha256: str | None = None
    calibration_decision_sha256: str | None = None

    def __post_init__(self) -> None:
        """Validate the required identities and optional diagnostic artifacts.

        Returns:
            None.

        Raises:
            ValueError: Any digest is malformed.
        """
        for name, digest in (
            ("candidate_directory", self.candidate_directory_sha256),
            ("labels", self.labels_manifest_sha256),
            ("view_rows", self.view_rows_sha256),
        ):
            if len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise ValueError(f"{name} digest must be lowercase SHA-256")
        for name, digest in (
            ("calibration_protocol", self.calibration_protocol_sha256),
            ("smoke_artifact", self.smoke_artifact_sha256),
            ("calibration_decision", self.calibration_decision_sha256),
        ):
            if digest is not None and (
                len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise ValueError(f"{name} digest must be lowercase SHA-256")


@dataclass(frozen=True)
class ReproducibilityDigests:
    """Execution identities not owned by the upstream data/model bundles.

    Vision and all but the final four text blocks are frozen outside the
    training model. Their cache manifests reject trainable state. The shared
    final four text blocks remain live, and optimizer groups are built directly
    from every trainable parameter.

    Attributes:
        source_snapshot_manifest_sha256 (str): Authenticated source snapshot.
        software_environment_sha256 (str): Frozen environment/lock identity.
        cache_data_environment_sha256 (str): Authenticated cache-producer data
            environment recorded by the selected manifests.
    """

    source_snapshot_manifest_sha256: str
    software_environment_sha256: str
    cache_data_environment_sha256: str

    def __post_init__(self) -> None:
        """Require lowercase SHA-256 identities.

        Returns:
            None.

        Raises:
            ValueError: Any digest is malformed.
        """
        for name, digest in (
            ("source_snapshot", self.source_snapshot_manifest_sha256),
            ("software_environment", self.software_environment_sha256),
            ("cache_data_environment", self.cache_data_environment_sha256),
        ):
            if len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise ValueError(f"{name} digest must be lowercase SHA-256")
