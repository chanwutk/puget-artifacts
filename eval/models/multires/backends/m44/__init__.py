# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""M4.4 authenticated precomputed-policy backend."""

from eval.models.multires.backends.m44.backend import M44ReplayBackend

__all__: list[str] = ["M44ReplayBackend"]
