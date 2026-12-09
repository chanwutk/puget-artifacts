# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.5 multires wrapper for selected M4.9 supervised pruners."""

from __future__ import annotations

from typing import Any

from eval.models.multires.backends.m49 import M49PrunerBackend
from eval.models.qwen35_multires_m331 import Qwen35MultiResM331


class Qwen35MultiResM49(Qwen35MultiResM331):
    """Reuse Qwen execution while injecting the isolated M4.9 backend.

    Attributes:
        _backend (M49PrunerBackend): Authenticated M4.9 pruning backend.
        pruner_kind (str): Public backend identity, always ``m49``.
    """

    def _init_model(
        self,
        *,
        pruner: str = "m49",
        m49_checkpoint: str,
        m49_checkpoint_marker_sha256: str,
        m49_policy_sha256: str,
        m49_training_plan_sha256: str,
        m49_stage: int,
        m49_epoch: int,
        m49_design_name: str,
        m49_base_revision: str,
        m49_so400m_revision: str,
        m49_score_batch_size: int,
        m49_geometry_contract: str,
        m49_batching_contract: str,
        m49_selection_sha256: str | None = None,
        m49_policy_overlay: str | None = None,
        m49_policy_overlay_sha256: str | None = None,
        m49_run_contract_sha256: str | None = None,
        gate_mode: str = "topk",
        keep_ratio: float = 0.2,
        gate_threshold: float = 0.0,
        coarse_m: int = 2,
        coarse_in_budget: bool = False,
        scorer_compile: bool = False,
        **kwargs: Any,
    ) -> None:
        """Load Qwen once, then replace its identity backend with M4.9.

        Args:
            pruner (str): Public backend identity, exactly ``m49``.
            m49_checkpoint (str): Selected checkpoint directory.
            m49_checkpoint_marker_sha256 (str): Exact marker bytes.
            m49_policy_sha256 (str): Exact policy bytes.
            m49_training_plan_sha256 (str): Producing plan identity.
            m49_stage (int): Selected stage.
            m49_epoch (int): Selected epoch.
            m49_design_name (str): Architecture cell.
            m49_base_revision (str): Immutable base revision.
            m49_so400m_revision (str): Immutable SO400M revision.
            m49_score_batch_size (int): Fixed scorer batch cap.
            m49_geometry_contract (str): Geometry identity.
            m49_batching_contract (str): Batching identity.
            m49_selection_sha256 (str | None): Base best-AP selection identity.
            m49_policy_overlay (str | None): Optional DPO head-only or complete
                head-and-encoder-tail overlay.
            m49_policy_overlay_sha256 (str | None): Exact overlay bytes.
            m49_run_contract_sha256 (str | None): Producing DPO plan identity.
            gate_mode (str): Top-k or threshold.
            keep_ratio (float): Fine-token ratio.
            gate_threshold (float): Raw-logit threshold.
            coarse_m (int): Always-kept coarse tier.
            coarse_in_budget (bool): Must remain false.
            scorer_compile (bool): Must remain false.
            **kwargs (Any): Ordinary Qwen multires arguments.

        Returns:
            None.

        Raises:
            ValueError: Public deployment settings differ.
        """
        if pruner != "m49" or scorer_compile:
            raise ValueError("M4.9 deployment requires pruner=m49 and eager execution")
        super()._init_model(
            pruner="none",
            gate_mode=gate_mode,
            keep_ratio=float(keep_ratio),
            coarse_m=coarse_m,
            coarse_in_budget=coarse_in_budget,
            scorer_compile=False,
            **kwargs,
        )
        self._backend: M49PrunerBackend = M49PrunerBackend(
            self,
            m49_checkpoint=m49_checkpoint,
            m49_checkpoint_marker_sha256=m49_checkpoint_marker_sha256,
            m49_policy_sha256=m49_policy_sha256,
            m49_training_plan_sha256=m49_training_plan_sha256,
            m49_stage=int(m49_stage),
            m49_epoch=int(m49_epoch),
            m49_design_name=m49_design_name,
            m49_base_revision=m49_base_revision,
            m49_so400m_revision=m49_so400m_revision,
            m49_score_batch_size=int(m49_score_batch_size),
            m49_geometry_contract=m49_geometry_contract,
            m49_batching_contract=m49_batching_contract,
            m49_selection_sha256=m49_selection_sha256,
            m49_policy_overlay=m49_policy_overlay,
            m49_policy_overlay_sha256=m49_policy_overlay_sha256,
            m49_run_contract_sha256=m49_run_contract_sha256,
            gate_mode=gate_mode,
            keep_ratio=float(keep_ratio),
            gate_threshold=float(gate_threshold),
            coarse_m=int(coarse_m),
            coarse_in_budget=bool(coarse_in_budget),
        )
        self.pruner_kind: str = "m49"
