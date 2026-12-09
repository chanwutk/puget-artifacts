# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Small, explicit building blocks for the M6.2 distillation runners.

The package intentionally has no convenience re-exports.  Each runner imports
the module that owns a behavior so an auditor can follow dependencies without
an implicit framework or a second public API surface.
"""
