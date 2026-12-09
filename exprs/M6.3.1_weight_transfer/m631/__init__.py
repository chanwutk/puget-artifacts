# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Minimal public API for M4.1-to-M6.3 initialized candidates."""

from __future__ import annotations

from .artifact import (
    authenticate_published_candidate,
    AuthenticatedCandidate,
    directory_identity,
    load_published_candidate,
)
from .source import (
    authenticate_m49_source,
    authenticate_source,
    load_source_export,
    LoadedM49Source,
    M41_CONTRACT_SHA256,
    M41_WEIGHTS_SHA256,
    SourceIdentity,
)

__all__: list[str] = [
    "AuthenticatedCandidate",
    "M41_CONTRACT_SHA256",
    "M41_WEIGHTS_SHA256",
    "SourceIdentity",
    "authenticate_published_candidate",
    "authenticate_source",
    "authenticate_m49_source",
    "load_source_export",
    "LoadedM49Source",
    "directory_identity",
    "load_published_candidate",
]
