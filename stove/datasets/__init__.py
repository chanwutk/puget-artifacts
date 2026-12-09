# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Dataset-specific parsing helpers shared by experiments."""

from __future__ import annotations

from stove.datasets.llava_video_178k import (
    clean_question,
    FirstTurn,
    parse_first_turn,
    question_stem,
)

__all__ = ["clean_question", "FirstTurn", "parse_first_turn", "question_stem"]
