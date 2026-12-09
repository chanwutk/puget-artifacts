# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""M6.3 temporal-pruner deployment backend."""

from .backend import M63TemporalPrunerBackend

__all__: list[str] = ["M63TemporalPrunerBackend"]
