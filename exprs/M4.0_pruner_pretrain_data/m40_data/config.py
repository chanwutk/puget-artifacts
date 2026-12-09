# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Versioned configuration for the M4.0 corpus builder."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256

# Corpus v4 replaces the sampled Patch32 views with two complete, aligned tile
# canvases. Earlier immutable artifacts remain readable solely so completed
# experiments and diagnostics can still be reproduced.
CORPUS_SCHEMA_VERSION: str = "m4.0-corpus-v4"
# Corpus v5 is an opt-in native-NaFlex addendum.  V4 remains the default so
# completed tiled-corpus jobs and every existing caller retain byte-identical
# behavior unless they explicitly request the new schema.
M40_NATIVE_MULTISCALE_SCHEMA_VERSION: str = "m4.0-corpus-v5"
# Cross-experiment consumers use this immutable artifact namespace.
M40_NATIVE_MULTISCALE_CORPUS_DIRNAME: str = "corpus_v5_native_multiscale"
# Corpus-v5 is authenticated by M4.1 as one exact 3,600-patch data contract.
# Historical schemas retain configurable caps for their recovery workflows.
M40_NATIVE_MULTISCALE_PATCH_CAP: int = 3_600
# Descriptive internal alias retained beside the shorter cross-experiment API.
NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION: str = M40_NATIVE_MULTISCALE_SCHEMA_VERSION
PREVIOUS_CORPUS_SCHEMA_VERSION: str = "m4.0-corpus-v3"
CORPUS_V2_SCHEMA_VERSION: str = "m4.0-corpus-v2"
LEGACY_CORPUS_SCHEMA_VERSION: str = "m4.0-corpus-v1"
SUPPORTED_CORPUS_SCHEMA_VERSIONS: frozenset[str] = frozenset(
    {
        LEGACY_CORPUS_SCHEMA_VERSION,
        CORPUS_V2_SCHEMA_VERSION,
        PREVIOUS_CORPUS_SCHEMA_VERSION,
        CORPUS_SCHEMA_VERSION,
        NATIVE_MULTISCALE_CORPUS_SCHEMA_VERSION,
    }
)


@dataclass(frozen=True, slots=True)
class BuildConfig:
    """Immutable knobs that affect corpus identity.

    Attributes:
        seed (int): Global deterministic tie-breaking seed.
        train_prompts (int): Requested distinct training base prompts.
        val_prompts (int): Requested distinct validation base prompts.
        positive_fraction (float): Fraction of prompts with present targets.
        two_target_fraction (float): Fraction of positives with two targets.
        hard_negative_fraction (float): Fraction of negatives requested as hard.
        count_fraction (float): Count-family share among eligible prompts.
        naflex_patch_cap (int): Maximum NaFlex patch-token count for v1-v4.
            Corpus-v5 requires exactly 3,600 for its no-downscale view; its
            downscale view is uncapped by design.
        label_threshold (float): Inclusive foreground fraction for positive cells.
        patch32_crop_limit (int): Maximum deployment crops per base prompt in
            historical v1-v3 geometry. Corpus v4 retains every aligned tile.
        parquet_target_bytes (int): Approximate uncompressed shard-size target.
        schema_version (str): Published Parquet schema contract.
    """

    seed: int = 42
    train_prompts: int = 500_000
    val_prompts: int = 50_000
    positive_fraction: float = 0.70
    two_target_fraction: float = 0.40
    hard_negative_fraction: float = 0.30
    count_fraction: float = 0.50
    naflex_patch_cap: int = M40_NATIVE_MULTISCALE_PATCH_CAP
    label_threshold: float = 0.25
    patch32_crop_limit: int = 4
    parquet_target_bytes: int = 96 * 1024 * 1024
    schema_version: str = CORPUS_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Validate values before they enter an artifact digest.

        Raises:
            ValueError: A count, fraction, cap, or shard target is invalid.
        """
        counts: tuple[int, ...] = (
            self.train_prompts,
            self.val_prompts,
            self.naflex_patch_cap,
            self.patch32_crop_limit,
            self.parquet_target_bytes,
        )
        if any(value <= 0 for value in counts):
            raise ValueError(
                "all count/cap/shard configuration values must be positive"
            )
        fractions: tuple[float, ...] = (
            self.positive_fraction,
            self.two_target_fraction,
            self.hard_negative_fraction,
            self.count_fraction,
            self.label_threshold,
        )
        if any(value < 0.0 or value > 1.0 for value in fractions):
            raise ValueError("all configured fractions must be in [0, 1]")
        if (
            self.schema_version == M40_NATIVE_MULTISCALE_SCHEMA_VERSION
            and self.naflex_patch_cap != M40_NATIVE_MULTISCALE_PATCH_CAP
        ):
            raise ValueError(
                f"corpus v5 requires naflex_patch_cap={M40_NATIVE_MULTISCALE_PATCH_CAP}"
            )

    def digest(self) -> str:
        """Return the stable SHA-256 identity of this configuration.

        Returns:
            str: Lower-case hexadecimal digest.
        """
        payload: bytes = json.dumps(
            asdict(self), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return sha256(payload).hexdigest()
