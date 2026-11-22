"""Configuration for the spatial training corpus."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256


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
        naflex_patch_cap (int): Patch limit for the no-downscale NaFlex view.
        label_threshold (float): Inclusive foreground fraction for positive cells.
        parquet_target_bytes (int): Approximate uncompressed shard-size target.
    """

    seed: int = 42
    train_prompts: int = 500_000
    val_prompts: int = 50_000
    positive_fraction: float = 0.70
    two_target_fraction: float = 0.40
    hard_negative_fraction: float = 0.30
    count_fraction: float = 0.50
    naflex_patch_cap: int = 3_600
    label_threshold: float = 0.25
    parquet_target_bytes: int = 96 * 1024 * 1024

    def __post_init__(self) -> None:
        """Validate values before they enter an artifact digest.

        Raises:
            ValueError: A count, fraction, cap, or shard target is invalid.
        """
        counts: tuple[int, ...] = (
            self.train_prompts,
            self.val_prompts,
            self.naflex_patch_cap,
            self.parquet_target_bytes,
        )
        if any(type(value) is not int or value <= 0 for value in counts):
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
        if any(type(value) not in (int, float) or not 0.0 <= value <= 1.0 for value in fractions):
            raise ValueError("all configured fractions must be in [0, 1]")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")

    def digest(self) -> str:
        """Return the stable SHA-256 identity of this configuration.

        Returns:
            str: Lower-case hexadecimal digest.
        """
        payload: bytes = json.dumps(
            asdict(self), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return sha256(payload).hexdigest()
