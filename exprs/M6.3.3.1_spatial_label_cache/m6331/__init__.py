# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Public API for the M6.3.3.1 spatial-score cache."""

from .artifact import (
    file_sha256,
    GEOMETRY_SCHEMA_VERSION,
    iter_scores,
    load_completion,
    load_plan,
    PlanRow,
    ProducedScore,
    publish_completion,
    publish_part,
    publish_plan,
    spatial_example_id,
    SPATIAL_VIEWS,
    SpatialCompletion,
    SpatialPlan,
    SpatialScoreRecord,
    SpatialView,
    tensor_sha256,
    validate_part,
)

__all__: list[str] = [
    "PlanRow",
    "ProducedScore",
    "SpatialCompletion",
    "SpatialPlan",
    "SpatialScoreRecord",
    "SpatialView",
    "SPATIAL_VIEWS",
    "file_sha256",
    "GEOMETRY_SCHEMA_VERSION",
    "iter_scores",
    "load_completion",
    "load_plan",
    "publish_completion",
    "publish_part",
    "publish_plan",
    "spatial_example_id",
    "tensor_sha256",
    "validate_part",
]
