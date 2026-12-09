# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Canonical compact JSON shared by M6.3.4 artifacts."""

from __future__ import annotations

import json


def canonical_json(value: object) -> str:
    """Serialize code-only JSON deterministically on one line.

    Args:
        value (object): JSON-compatible value.

    Returns:
        str: Compact canonical JSON.
    """
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
