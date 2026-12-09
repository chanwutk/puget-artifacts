# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""M3.4 leakage-audit library.

Phase 1 (identifier + QA-text join) lives here and needs no GPU allocation: it
downloads annotations only, so it runs without a GPU. ``REPORT.md``
documents the audit phases and the decisions behind the design.
"""

from __future__ import annotations
