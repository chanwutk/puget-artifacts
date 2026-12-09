# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.5 multires wrapper for the trained M6.3 temporal pruner."""

from __future__ import annotations

from typing import Any

from PIL import Image

from eval.models.multires.backends.m63 import M63TemporalPrunerBackend
from eval.models.qwen35_multires_m331 import Qwen35MultiResM331


class Qwen35MultiResM63(Qwen35MultiResM331):
    """Preserve exact decoder metadata while using the M6.3 joint policy.

    Attributes:
        _m63_video_metadata (object): Current exact decoder clock metadata.
    """

    def _init_model(
        self,
        *,
        pruner: str = "m63",
        m63_checkpoint: str,
        m63_checkpoint_sha256: str,
        m63_architecture: str,
        m41_export: str,
        m41_contract_sha256: str,
        m41_score_batch_size: int,
        m41_geometry_contract: str,
        m41_batching_contract: str,
        m63_source_kind: str = "m41",
        m63_temporal_floor: float = 0.0,
        m63_temporal_logit_threshold: float | None = None,
        gate_mode: str = "threshold",
        gate_threshold: float = 0.0,
        keep_ratio: float = 0.2,
        coarse_m: int = 2,
        coarse_in_budget: bool = False,
        scorer_compile: bool = False,
        **kwargs: Any,
    ) -> None:
        """Load Qwen once, then replace its identity backend with M6.3.

        Args:
            pruner (str): Public backend identity; exactly ``m63``.
            m63_checkpoint (str): Selected M6.3.4 HF checkpoint.
            m63_checkpoint_sha256 (str): Exact checkpoint model digest.
            m63_architecture (str): Add-back cadence.
            m41_export (str): Final best-AP M4.1 export.
            m41_contract_sha256 (str): Exact M4.1 contract digest.
            m41_score_batch_size (int): Surveyed M4.1 batch cap.
            m41_geometry_contract (str): GPU preprocessing contract.
            m41_batching_contract (str): Fixed batching contract.
            m63_source_kind (str): M4.1 or M4.9 text-SO400M source architecture.
            m63_temporal_floor (float): Separate-product multiplier floor; zero is V1.
            m63_temporal_logit_threshold (float | None): Optional inclusive
                frame-logit cutoff; OR original frame pairs after spatial selection.
            gate_mode (str): Strict ``threshold`` default or whole-video ``topk``.
            gate_threshold (float): Finite raw-logit cutoff; top-k requires zero.
            keep_ratio (float): Fine-grid fraction for top-k budget sweeps.
            coarse_m (int): Always-kept coarse tier; exactly two.
            coarse_in_budget (bool): Must be false.
            scorer_compile (bool): Must be false; evaluation is eager.
            **kwargs (Any): Ordinary Qwen multires model arguments.

        Returns:
            None.

        Raises:
            ValueError: Public deployment options differ from the frozen plan.
        """
        if pruner != "m63" or scorer_compile:
            raise ValueError("M6.3 deployment requires pruner=m63 and eager execution")
        if gate_mode not in {"threshold", "topk"}:
            raise ValueError("M6.3 gate_mode must be threshold or topk")
        super()._init_model(
            pruner="none",
            gate_mode=gate_mode,
            gate_threshold=float(gate_threshold),
            keep_ratio=float(keep_ratio),
            coarse_m=coarse_m,
            coarse_in_budget=coarse_in_budget,
            scorer_compile=False,
            **kwargs,
        )
        self._backend = M63TemporalPrunerBackend(
            self,
            m41_export=m41_export,
            m41_contract_sha256=m41_contract_sha256,
            m63_checkpoint=m63_checkpoint,
            m63_checkpoint_sha256=m63_checkpoint_sha256,
            m63_architecture=m63_architecture,
            m63_source_kind=m63_source_kind,
            m63_temporal_floor=float(m63_temporal_floor),
            m63_temporal_logit_threshold=m63_temporal_logit_threshold,
            m41_score_batch_size=int(m41_score_batch_size),
            m41_geometry_contract=m41_geometry_contract,
            m41_batching_contract=m41_batching_contract,
            gate_mode=gate_mode,
            gate_threshold=float(gate_threshold),
            keep_ratio=float(keep_ratio),
            coarse_m=int(coarse_m),
            coarse_in_budget=bool(coarse_in_budget),
        )
        self.pruner_kind = "m63"

    def _decode(self, video_path: str) -> tuple[list[Image.Image], Any]:
        """Decode once and retain the exact sampled-frame clock for pruning.

        Args:
            video_path (str): Video path consumed by the shared decoder.

        Returns:
            tuple[list[Image.Image], Any]: Shared frames and metadata.

        Raises:
            RuntimeError: Hard-dev input provides no decoder clock metadata.
        """
        frames: list[Image.Image]
        metadata: Any
        frames, metadata = super()._decode(video_path)
        if metadata is None:
            raise RuntimeError("M6.3 hard-dev requires file-backed video metadata")
        self._m63_video_metadata: object = metadata
        return frames, metadata
