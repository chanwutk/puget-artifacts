# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Public fixed-k benchmark contracts for the selected M4.9 model."""

from .completion import BenchmarkCompletion, load_completion
from .deployment import (
    DATASETS,
    FIXED_K_POINTS,
    load_selected_model,
    model_args,
    MODEL_NAME,
    NUM_SLICES,
    operating_points,
    OperatingPoint,
    SelectedModel,
    slice_contract,
)
from .graph import GraphScripts, render_finalizer, render_graph, submit_graph
from .plan import BenchmarkPlan, DESIGNS, load_plan, publish_plan, SelectionBinding

__all__: list[str] = [
    "DATASETS",
    "DESIGNS",
    "FIXED_K_POINTS",
    "MODEL_NAME",
    "NUM_SLICES",
    "OperatingPoint",
    "SelectedModel",
    "SelectionBinding",
    "BenchmarkCompletion",
    "BenchmarkPlan",
    "GraphScripts",
    "load_completion",
    "load_plan",
    "load_selected_model",
    "model_args",
    "operating_points",
    "publish_plan",
    "render_finalizer",
    "render_graph",
    "slice_contract",
    "submit_graph",
]
