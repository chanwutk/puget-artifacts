# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Common and legacy M1.8 trainable-mask policy interfaces for M2.4.2.

Each actor owns only its trainable scorer surface. Frozen Qwen is deliberately
absent from this module tree so ``DistributedDataParallel.train()`` cannot
change verifier mode and DDP synchronizes only policy gradients. The public
forward accepts the dataset's canonical uint8 tensor so alternate policy
backends can consume the same input without an unconditional CPU/PIL round
trip. :class:`MaskPolicy` retains the historical M1.8 implementation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, TYPE_CHECKING

import torch
from torch import nn
from training.data.distill_dataset import pruner_frames_to_pil
from training.forward.sparse_forward import NullTimer

if TYPE_CHECKING:
    from eval.models.qwen35_prune.methods.siglip2_tile import Siglip2TilePruner


class TrainableMaskPolicy(nn.Module, ABC):
    """Common DDP-visible interface for M2.4 mask-policy backends."""

    @abstractmethod
    def forward(
        self,
        frames_uint8_thwc: torch.Tensor | list[Any],
        prompt: str,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Return raw Bernoulli logits shaped ``(L,gh,gw)``.

        Args:
            frames_uint8_thwc (torch.Tensor | list[Any]): Canonical video frames.
            prompt (str): Unmodified scorer prompt.
            grid_thw (torch.Tensor): Qwen patch grid shaped ``(1,3)``.

        Returns:
            torch.Tensor: Raw policy logits shaped ``(L,gh,gw)``.
        """

    @abstractmethod
    def save_trainable(self, path: str | Path, *, full: bool = True) -> None:
        """Save the portable trainable policy state.

        Args:
            path (str | Path): Destination checkpoint path.
            full (bool): Legacy M18 full-checkpoint compatibility switch.

        Returns:
            None.
        """

    @abstractmethod
    def load_trainable(
        self,
        path: str | Path,
        *,
        expected_run_contract_sha256: str | None = None,
        expected_file_sha256: str | None = None,
    ) -> object | None:
        """Load portable trainable state after backend construction.

        Args:
            path (str | Path): Existing portable checkpoint.
            expected_run_contract_sha256 (str | None): Optional run identity.
            expected_file_sha256 (str | None): Optional exact serialized-file
                identity for deployment/validation loads.

        Returns:
            object | None: Backend-specific authenticated metadata, if any.
        """


class MaskPolicy(TrainableMaskPolicy):
    """Score every Qwen merge group as an independent Bernoulli action.

    Attributes:
        scorer (nn.Module): Trainable M1.8 scorer registered with DDP.
        score_chunk_size (int | None): Maximum scorer tiles per Q-Former call.
    """

    def __init__(
        self,
        pruner: Siglip2TilePruner,
        *,
        score_chunk_size: int | None = None,
    ) -> None:
        """Bind the scorer-backed pruner.

        Args:
            pruner (Siglip2TilePruner): M1.8-warm-started direct policy.
            score_chunk_size (int | None): Optional high-resolution scorer chunk.
        """
        super().__init__()
        # Siglip2TilePruner is a plain Python object. Register its scorer explicitly
        # so DDP sees exactly the trainable policy parameters.
        self.pruner: Siglip2TilePruner = pruner
        self.scorer: nn.Module = pruner._scorer
        self.score_chunk_size: int | None = score_chunk_size

    def forward(
        self,
        frames_uint8_thwc: torch.Tensor | list[Any],
        prompt: str,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Return live Bernoulli logits for one video-question context.

        Args:
            frames_uint8_thwc (torch.Tensor | list[Any]): Canonical uint8 RGB
                frames shaped ``(F,H,W,3)``. A PIL list remains accepted for
                direct legacy callers; the ordinary rollout passes the tensor.
            prompt (str): Question text used for scorer conditioning.
            grid_thw (torch.Tensor): Qwen patch grid with shape ``(1, 3)``.

        Returns:
            torch.Tensor: Live policy logits with shape ``(L, gh, gw)``.
        """
        pil_frames: list[Any] = (
            frames_uint8_thwc
            if isinstance(frames_uint8_thwc, list)
            else pruner_frames_to_pil(frames_uint8_thwc)
        )
        logits: torch.Tensor = self.pruner._score_leaders(  # (L, gh, gw)
            pil_frames=pil_frames,
            prompt=prompt,
            grid_thw=grid_thw,
            timer=NullTimer(),
            score_every_frame=self.pruner._score_every_frame,
            use_text_cache=False,
            score_chunk_size=self.score_chunk_size,
        )
        return logits

    def save_trainable(self, path: str | Path, *, full: bool = True) -> None:
        """Persist the scorer checkpoint used by standalone validation.

        Args:
            path (str | Path): Destination checkpoint path.
            full (bool): Include frozen towers for a self-contained checkpoint.

        Returns:
            None.
        """
        self.scorer.save_trainable(path, full=full)  # type: ignore[attr-defined]

    def load_trainable(
        self,
        path: str | Path,
        *,
        expected_run_contract_sha256: str | None = None,
        expected_file_sha256: str | None = None,
    ) -> None:
        """Load a standalone M1.8 policy checkpoint for validation.

        Args:
            path (str | Path): Existing M1.8 ``policy.pt`` checkpoint.
            expected_run_contract_sha256 (str | None): M4.1-only identity
                argument. It must remain unset for the legacy M1.8 backend.
            expected_file_sha256 (str | None): M4.1-only file identity; it must
                remain unset for M1.8.

        Returns:
            None.

        Raises:
            ValueError: If an M4.1-only contract digest is supplied.
        """
        if expected_run_contract_sha256 is not None or expected_file_sha256 is not None:
            raise ValueError(
                "M4.1 overlay identities are unsupported for an M1.8 policy"
            )
        self.scorer.load_trainable(path)  # type: ignore[attr-defined]
