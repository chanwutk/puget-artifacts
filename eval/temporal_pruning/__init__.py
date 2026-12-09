# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reusable temporal-pruning operators for video-model evaluation."""

from eval.temporal_pruning.evidence import decoded_rgb_sha256

__all__: list[str] = ["decoded_rgb_sha256"]
