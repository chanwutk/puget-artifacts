# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Deploy an authenticated M4.9 checkpoint and optional DPO policy on Qwen grids."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from stove.pruner import (
    M41_BATCHING_CONTRACT,
    M41_OVERLAY_GEOMETRY_CONTRACT,
    PrunerInputRoute,
    require_sha256,
)
from stove.pruner._blocks import PatchBlock
from stove.pruner._m49_overlay import load_authenticated_m49_policy_overlay

from eval.models.multires.backends.m41.backend import M41BackendHost, M41PrunerBackend
from eval.models.multires.context_clamp import ClampResult

# Source roots supply the existing model, checkpoint, and selection codecs.
REPO_ROOT: Path = Path(__file__).resolve().parents[5]
# Architecture constructors and design-matched pretrained towers.
M491_ROOT: Path = REPO_ROOT / "exprs/M4.9.1_model_designs"
# Authenticated supervised checkpoint loader.
M494_ROOT: Path = REPO_ROOT / "exprs/M4.9.4_pretraining"
# Best-AP selection parser used to bind DPO overlays to their base.
M495_ROOT: Path = REPO_ROOT / "exprs/M4.9.5_validation"
# Shared stage composition reused by M4.9.
M41_ROOT: Path = REPO_ROOT / "exprs/M4.1_pruner_pretrain"
for module_root in (REPO_ROOT, M491_ROOT, M494_ROOT, M495_ROOT, M41_ROOT):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from m41.config import Stage  # noqa: E402
from m41.stages import compose_stage, StageModule  # noqa: E402
from m491 import load_model, load_tokenizer, M49Pruner  # noqa: E402
from m491.artifact import file_sha256  # noqa: E402
from m494 import (  # noqa: E402
    load_checkpoint_policy,
    verify_checkpoint_payload_integrity,
)
from m495 import load_selection, StageSelection  # noqa: E402


def _load_policy(model: M49Pruner, policy_path: Path, stage: int) -> None:
    """Strictly restore the trained composition into the full inference model.

    Earlier stages omit inactive towers from their checkpoint. Restoring through
    the matching composition leaves those towers at their pinned pretrained weights.

    Args:
        model (M49Pruner): Fresh architecture-matched model.
        policy_path (Path): Authenticated ``policy.pt``.
        stage (int): One-based checkpoint stage.

    Returns:
        None.

    Raises:
        RuntimeError: The payload is not a complete tensor state dictionary.
    """
    state: dict[str, torch.Tensor] = load_checkpoint_policy(
        policy_path.parent
    )  # Parameter-name-dependent tensor shapes.
    if not state:
        raise RuntimeError("M4.9 policy.pt must be a nonempty tensor state dict")
    module: StageModule = compose_stage(model, Stage(stage))
    module.load_state_dict(state, strict=True)


class M49PrunerBackend(M41PrunerBackend):
    """Reuse audited native-NaFlex geometry with an M4.9 full-tower model.

    Attributes:
        host (M41BackendHost): Qwen wrapper supplying device and timers.
        keep_ratio (float): Fine-token fraction retained by top-k gating.
        _keep_window (int): Optional fixed retained-token count, disabled here.
        _gate_mode (str): Global top-k or strict raw-logit threshold mode.
        _gate_threshold (float): Raw-logit cutoff for threshold mode.
        _coarse_m (int): Zero for fine-only, or two for the always-kept coarse tier.
        _score_batch_size (int): Fixed H200 scorer batch cap.
        _geometry_contract (str): Pinned native-NaFlex geometry identity.
        _batching_contract (str): Pinned batching identity.
        _route (PrunerInputRoute): Native-NaFlex preprocessing route.
        _device (torch.device): CUDA inference device.
        _pruner (M49Pruner): Frozen full-tower scorer with optional DPO overlay.
        _tokenizer (object): Design-matched Hugging Face tokenizer.
        _last_context_clamp (ClampResult | None): Latest context-budget outcome.
    """

    def __init__(
        self,
        host: M41BackendHost,
        *,
        m49_checkpoint: str | Path,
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
        m49_policy_overlay: str | Path | None = None,
        m49_policy_overlay_sha256: str | None = None,
        m49_run_contract_sha256: str | None = None,
        gate_mode: str = "topk",
        keep_ratio: float = 0.2,
        gate_threshold: float = 0.0,
        coarse_m: int = 2,
        coarse_in_budget: bool = False,
    ) -> None:
        """Authenticate, reconstruct, and strictly load a selected checkpoint.

        Args:
            host (M41BackendHost): Qwen wrapper supplying device and timers.
            m49_checkpoint (str | Path): Immutable selected checkpoint directory.
            m49_checkpoint_marker_sha256 (str): Exact checkpoint marker bytes.
            m49_policy_sha256 (str): Exact policy bytes.
            m49_training_plan_sha256 (str): Producing all-stage plan identity.
            m49_stage (int): Selected stage, one through three.
            m49_epoch (int): Selected zero-based epoch.
            m49_design_name (str): One fixed M4.9 architecture.
            m49_base_revision (str): Immutable base tower revision.
            m49_so400m_revision (str): Immutable SO400M tower revision.
            m49_score_batch_size (int): Fixed H200 scoring batch cap.
            m49_geometry_contract (str): Native-NaFlex geometry identity.
            m49_batching_contract (str): Fixed batching identity.
            m49_selection_sha256 (str | None): Base best-AP selection identity;
                required when a DPO overlay is supplied.
            m49_policy_overlay (str | Path | None): Optional DPO head-only or
                complete head-and-encoder-tail overlay.
            m49_policy_overlay_sha256 (str | None): Exact DPO overlay bytes.
            m49_run_contract_sha256 (str | None): Producing DPO plan identity.
            gate_mode (str): Stable global top-k or strict raw-logit threshold.
            keep_ratio (float): Fine-token fraction for top-k.
            gate_threshold (float): Raw-logit threshold.
            coarse_m (int): Zero for fine-only, or two for an always-kept coarse tier.
            coarse_in_budget (bool): Must remain false.

        Returns:
            None.

        Raises:
            ValueError: Deployment settings differ from the frozen protocol.
            RuntimeError: Checkpoint integrity or tensor coverage differs.
        """
        # Bypass M41PrunerBackend.__init__: M4.9 reconstructs the full model
        # instead of an M4.1 export. Optional overlays authenticate every live
        # optimized subtree while preserving the selected pretrained prefixes.
        super(M41PrunerBackend, self).__init__(host)
        if gate_mode not in {"topk", "threshold"}:
            raise ValueError("M4.9 gate_mode must be topk or threshold")
        if not 0.0 < float(keep_ratio) <= 1.0:
            raise ValueError("M4.9 keep_ratio must be in (0, 1]")
        if not math.isfinite(float(gate_threshold)):
            raise ValueError("M4.9 gate threshold must be finite")
        if gate_mode == "topk" and float(gate_threshold) != 0.0:
            raise ValueError("M4.9 top-k requires gate_threshold=0")
        if isinstance(coarse_m, bool) or coarse_m not in {0, 2} or coarse_in_budget:
            raise ValueError("M4.9 benchmark requires coarse_m=0 or free coarse_m=2")
        if isinstance(m49_stage, bool) or m49_stage not in {1, 2, 3} or m49_epoch < 0:
            raise ValueError("M4.9 benchmark requires a Stage-1/2/3 checkpoint")
        if m49_geometry_contract != M41_OVERLAY_GEOMETRY_CONTRACT:
            raise ValueError("M4.9 geometry contract differs")
        if m49_batching_contract != M41_BATCHING_CONTRACT:
            raise ValueError("M4.9 batching contract differs")
        if isinstance(m49_score_batch_size, bool) or m49_score_batch_size <= 0:
            raise ValueError("M4.9 score batch size must be positive")
        overlay_fields: tuple[object, ...] = (
            m49_policy_overlay,
            m49_policy_overlay_sha256,
            m49_run_contract_sha256,
        )
        if any(item is not None for item in overlay_fields) and not all(
            item is not None for item in overlay_fields
        ):
            raise ValueError(
                "M4.9 DPO overlay requires path, file digest, and run identity"
            )
        if m49_policy_overlay is not None and m49_selection_sha256 is None:
            raise ValueError("M4.9 DPO overlay requires its base selection identity")
        if m49_selection_sha256 is not None:
            require_sha256(m49_selection_sha256, field="m49_selection_sha256")
        self.host: M41BackendHost = host
        self.keep_ratio: float = float(keep_ratio)
        self._keep_window: int = 0
        self._gate_mode: str = gate_mode
        self._gate_threshold: float = float(gate_threshold)
        self._coarse_m: int = coarse_m
        self._score_batch_size: int = m49_score_batch_size
        self._geometry_contract: str = M41_OVERLAY_GEOMETRY_CONTRACT
        self._batching_contract: str = M41_BATCHING_CONTRACT
        self._route: PrunerInputRoute = "naflex"
        self._device: torch.device = torch.device(host._device)
        if self._device.type != "cuda":
            raise RuntimeError("M4.9 hard-dev deployment requires CUDA")

        checkpoint: Path = Path(m49_checkpoint).expanduser()
        metadata: dict[str, object] = verify_checkpoint_payload_integrity(
            checkpoint,
            expected_plan_sha256=m49_training_plan_sha256,
            expected_stage=m49_stage,
            expected_epoch=m49_epoch,
        )
        del metadata
        if file_sha256(checkpoint / "checkpoint.json") != m49_checkpoint_marker_sha256:
            raise RuntimeError("M4.9 checkpoint marker SHA-256 differs")
        if file_sha256(checkpoint / "policy.pt") != m49_policy_sha256:
            raise RuntimeError("M4.9 policy SHA-256 differs")
        if m49_policy_overlay is not None:
            selected: StageSelection = load_selection(
                checkpoint.parent / "selection.json",
                expected_training_plan_sha256=m49_training_plan_sha256,
                expected_stage=m49_stage,
            )
            if (
                selected.sha256 != m49_selection_sha256
                or not Path(selected.checkpoint).is_dir()
                or not Path(selected.checkpoint).samefile(checkpoint)
                or selected.best_epoch != m49_epoch
                or selected.checkpoint_marker_sha256 != m49_checkpoint_marker_sha256
                or selected.policy_sha256 != m49_policy_sha256
            ):
                raise RuntimeError("M4.9 DPO overlay base selection differs")
        model: M49Pruner = load_model(
            m49_design_name,
            base_revision=m49_base_revision,
            so400m_revision=m49_so400m_revision,
        )
        _load_policy(model, checkpoint / "policy.pt", m49_stage)
        if m49_policy_overlay is not None:
            assert m49_selection_sha256 is not None
            assert m49_policy_overlay_sha256 is not None
            assert m49_run_contract_sha256 is not None
            # The historical base_export field binds the full M4.9 selection,
            # including its frozen towers and selected Stage-1 head.
            load_authenticated_m49_policy_overlay(
                model,
                m49_policy_overlay,
                expected_file_sha256=m49_policy_overlay_sha256,
                expected_base_selection_sha256=m49_selection_sha256,
                expected_run_contract_sha256=m49_run_contract_sha256,
            )
        self._pruner: M49Pruner = model.to(self._device)
        # Native fitted grids contain only real patches. Reuse that geometry
        # guarantee instead of synchronizing mask.all().item() on every layer.
        for block in self._pruner.head.modules():
            if isinstance(block, PatchBlock):
                block.assume_no_patch_padding = True
        self._pruner.requires_grad_(False)
        self._pruner.eval()

        self._tokenizer: object = load_tokenizer(
            m49_design_name,
            base_revision=m49_base_revision,
            so400m_revision=m49_so400m_revision,
        )
        self._last_context_clamp: ClampResult | None = None
