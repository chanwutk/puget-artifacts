# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Registry of available PrunerMerger methods.

Add a new method by creating ``methods/<name>.py`` with a class that
satisfies the ``PrunerMerger`` protocol and registering it here.  CLI
selects via ``--model_args method=<name>``.
"""

from eval.models.qwen35_prune.methods._base import PrunerMerger
from eval.models.qwen35_prune.methods.chess_drop import ChessDrop
from eval.models.qwen35_prune.methods.fastsam_meanpad import FastSamMeanPad
from eval.models.qwen35_prune.methods.qformer import QFormerPruner
from eval.models.qwen35_prune.methods.random_drop import (
    RandomDrop02,
    RandomDrop04,
    RandomDrop08,
)
from eval.models.qwen35_prune.methods.siglip2_tile import Siglip2TilePruner

METHODS: dict = {
    FastSamMeanPad.name: FastSamMeanPad,
    RandomDrop02.name: RandomDrop02,
    RandomDrop04.name: RandomDrop04,
    RandomDrop08.name: RandomDrop08,
    ChessDrop.name: ChessDrop,
    QFormerPruner.name: QFormerPruner,
    Siglip2TilePruner.name: Siglip2TilePruner,
}

__all__ = [
    "METHODS",
    "PrunerMerger",
    "FastSamMeanPad",
    "RandomDrop02",
    "RandomDrop04",
    "RandomDrop08",
    "ChessDrop",
    "QFormerPruner",
    "Siglip2TilePruner",
]
