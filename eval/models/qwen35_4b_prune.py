# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.5-4B + per-patch pruning framework.

NOTE: Please do not use this model. Please use eval/models/qwen35_multires.py.

Method selected via ``--model_args method=NAME``.  Available methods
are registered in ``eval/models/qwen35_prune/methods/__init__.py``.

  - ``fastsam_meanpad`` (default): FastSAM open-vocab segmentation,
    per-patch keep mask, mean-pad partial-2x2 spatial merger.

Per-method knobs (e.g. ``coverage_thresh=0.3`` for the FastSAM
method) flow straight through ``model_args`` into the method's
``__init__``.
"""

from eval.models.qwen35_prune._wrapper_base import _Qwen35PruneBase


class Qwen35_4B_Prune(_Qwen35PruneBase):
    pass
