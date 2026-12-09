# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticate and reconstruct M7.2's AP-selected M4.9 reference policy."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import NamedTuple, TYPE_CHECKING

from stove.paths import checkpoints_root

# Reuse the producing experiment's architecture and checkpoint codecs.
REPO_ROOT: Path = Path(__file__).resolve().parents[3]
for import_root in (
    REPO_ROOT / "exprs/M4.9.1_model_designs",
    REPO_ROOT / "exprs/M4.9.4_pretraining",
    REPO_ROOT / "exprs/M4.9.5_validation",
    REPO_ROOT / "exprs/M4.1_pruner_pretrain",
):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from m41.config import Stage  # noqa: E402
from m41.stages import compose_stage, StageModule  # noqa: E402
from m491 import load_model, load_tokenizer, M49Pruner  # noqa: E402
from m494.checkpoint import (  # noqa: E402
    load_checkpoint_policy,
    verify_checkpoint_payload_integrity,
)
from m495.contract import (  # noqa: E402
    authenticate_selection_payload,
    load_selection,
    StageSelection,
)
from m721.contract import CONTRACT, ProtocolContract  # noqa: E402

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedTokenizerBase


class LoadedReferenceModel(NamedTuple):
    """Reconstructed reference and its exact trained-weight identity.

    Attributes:
        model (M49Pruner): Architecture-matched model with selected head weights.
        tokenizer (PreTrainedTokenizerBase): Pinned SO400M text tokenizer.
        model_sha256 (str): SHA-256 of the authenticated Stage-1 policy payload.
    """

    model: M49Pruner
    tokenizer: PreTrainedTokenizerBase
    model_sha256: str


def authenticate_reference_checkpoint(
    *,
    checkpoint_root: Path | None = None,
    contract: ProtocolContract = CONTRACT,
) -> Path:
    """Verify the selected AP winner and all checkpoint payloads before loading.

    The selection and checkpoint bind the producing plan digest; the pinned
    design and tower revisions determine reconstruction without training caches.

    Args:
        checkpoint_root (Path | None): Optional configured checkpoint-root override.
        contract (ProtocolContract): Required model, selection, and plan identities.

    Returns:
        Path: Authenticated selected checkpoint directory.

    Raises:
        ValueError: Selection, selected result, or pinned identity differs.
        RuntimeError: Checkpoint marker or payload integrity differs.
        OSError: A required artifact is unavailable.
    """
    root: Path = checkpoints_root() if checkpoint_root is None else checkpoint_root
    checkpoint: Path = root / contract.m49_checkpoint_relative_path
    selection_path: Path = checkpoint.parent / "selection.json"
    if checkpoint.is_symlink() or not checkpoint.is_dir():
        raise ValueError("M4.9 reference checkpoint must be a regular directory")
    if selection_path.is_symlink() or not selection_path.is_file():
        raise ValueError("M4.9 reference selection must be a regular file")
    selection: StageSelection = load_selection(
        selection_path,
        expected_training_plan_sha256=contract.m49_training_plan_sha256,
        expected_stage=contract.m49_stage,
    )
    if (
        selection.sha256 != contract.m49_selection_sha256
        or selection.best_epoch != contract.m49_epoch
        # Lustre bind mounts may expose one checkpoint under different paths.
        or not Path(selection.checkpoint).is_dir()
        or not Path(selection.checkpoint).samefile(checkpoint)
        or selection.checkpoint_marker_sha256 != contract.m49_checkpoint_marker_sha256
        or selection.policy_sha256 != contract.m49_policy_sha256
    ):
        raise ValueError("M4.9 reference selection differs from the pinned AP winner")
    authenticate_selection_payload(selection)
    verify_checkpoint_payload_integrity(
        checkpoint,
        expected_plan_sha256=contract.m49_training_plan_sha256,
        expected_stage=contract.m49_stage,
        expected_epoch=contract.m49_epoch,
    )
    return checkpoint


def load_reference_model(
    *,
    checkpoint_root: Path | None = None,
    contract: ProtocolContract = CONTRACT,
) -> LoadedReferenceModel:
    """Strictly restore the AP-selected Text Stage-1 head on its pinned towers.

    Args:
        checkpoint_root (Path | None): Optional checkpoint-root override.
        contract (ProtocolContract): Required reference identities.

    Returns:
        LoadedReferenceModel: Reconstructed model, tokenizer, and policy digest.

    Raises:
        ValueError: Reference provenance or tower architecture differs.
        RuntimeError: Checkpoint authentication or strict head restoration fails.
        OSError: A required local artifact is unavailable.
    """
    checkpoint: Path = authenticate_reference_checkpoint(
        checkpoint_root=checkpoint_root,
        contract=contract,
    )
    model: M49Pruner = load_model(
        contract.m49_design,
        base_revision=contract.siglip2_revision,
        so400m_revision=contract.text_revision,
    )
    stage: StageModule = compose_stage(model, Stage(contract.m49_stage))
    state: dict[str, torch.Tensor] = load_checkpoint_policy(checkpoint)
    stage.load_state_dict(state, strict=True)
    tokenizer: PreTrainedTokenizerBase = load_tokenizer(
        contract.m49_design,
        base_revision=contract.siglip2_revision,
        so400m_revision=contract.text_revision,
    )
    return LoadedReferenceModel(model, tokenizer, contract.m49_policy_sha256)


__all__: list[str] = [
    "LoadedReferenceModel",
    "authenticate_reference_checkpoint",
    "load_reference_model",
]
