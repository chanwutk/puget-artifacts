# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""M4.9 supervised-pruner deployment backend."""

from .backend import M49PrunerBackend

__all__: list[str] = ["M49PrunerBackend"]
