# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Public roster-bundle API for M7.2.0."""

from __future__ import annotations

from m720.artifact.bundle import load_roster_bundle, publish_roster, RosterBundle
from m720.artifact.manifest import (
    BUNDLE_SCHEMA_VERSION,
    canonical_json,
    MANIFEST_FILENAME,
    ROSTER_FILENAME,
    ROSTER_SCHEMA_VERSION,
    sha256_json,
)
from m720.source.identity import sha256_file

__all__: list[str] = [
    "BUNDLE_SCHEMA_VERSION",
    "MANIFEST_FILENAME",
    "ROSTER_FILENAME",
    "ROSTER_SCHEMA_VERSION",
    "RosterBundle",
    "canonical_json",
    "load_roster_bundle",
    "publish_roster",
    "sha256_file",
    "sha256_json",
]
