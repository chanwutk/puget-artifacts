# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Normalized artifact rows, atomic shard publication, and completion indices."""

from __future__ import annotations

from m721.artifact.boundary import (
    BoundaryGroupRecord,
    BoundaryMaskRecord,
    BoundarySamplingRecord,
    ImportedEvaluationRecord,
    SourceFileIdentity,
)
from m721.artifact.completion import parse_completion_index
from m721.artifact.rows import (
    ArtifactContract,
    AttemptRow,
    CandidateRow,
    ContextRow,
    EvaluationRow,
    NormalizedData,
)
from m721.artifact.shard import (
    publish_shard_from_video_commits,
    publish_video_commit,
    ShardManifest,
    validate_shard,
    validate_video_commit,
    ValidatedShard,
    ValidatedVideoCommit,
    VideoCommitManifest,
)

__all__: list[str] = [
    "ArtifactContract",
    "AttemptRow",
    "BoundaryGroupRecord",
    "BoundaryMaskRecord",
    "BoundarySamplingRecord",
    "CandidateRow",
    "ContextRow",
    "EvaluationRow",
    "ImportedEvaluationRecord",
    "NormalizedData",
    "ShardManifest",
    "SourceFileIdentity",
    "ValidatedShard",
    "ValidatedVideoCommit",
    "VideoCommitManifest",
    "publish_shard_from_video_commits",
    "publish_video_commit",
    "parse_completion_index",
    "validate_shard",
    "validate_video_commit",
]
