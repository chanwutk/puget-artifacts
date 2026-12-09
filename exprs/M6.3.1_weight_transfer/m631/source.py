# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Authenticate the inherited M4.1 export or M4.9 best-AP source for M6.3.1."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import cast, NamedTuple, TYPE_CHECKING

from safetensors import safe_open
from stove.pruner import Pruner

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

# Frozen downstream identities recorded by the M6.3.1 design decision.
M41_CONTRACT_SHA256: str = (
    "6ec45f0546f095b9f3aa7a67314de845d051e64a9e46635f743d5aac786ba732"
)
M41_WEIGHTS_SHA256: str = (
    "8b20b06d2fbf51cfd4d3ca5fa7ac81b5a633cf8fefa48f0582fe9b89a6d5eebc"
)


@dataclass(frozen=True)
class SourceIdentity:
    """Describe one byte-authenticated source checkpoint.

    Attributes:
        export_dir (Path): Absolute source-export directory.
        contract_sha256 (str): Exact contract-file digest.
        weights_sha256 (str): Exact safetensors or M4.9 policy-file digest.
        tensor_count (int): Number of full source-model tensors.
        source_kind (str): M4.1 export or M4.9 text-SO400M selection.
        text_layer_count (int): Full text tower depth.
        text_hidden_size (int): Text tower width before inherited head adapters.
        source_provenance (dict[str, object] | None): Explicit M4.9 selection/towers.
    """

    export_dir: Path
    contract_sha256: str
    weights_sha256: str
    tensor_count: int
    source_kind: str = "m41"
    text_layer_count: int = 12
    text_hidden_size: int = 768
    source_provenance: dict[str, object] | None = None


class LoadedM49Source(NamedTuple):
    """Hold the authenticated teacher on CPU so caches move only needed modules.

    Attributes:
        model (Pruner): Architecture-matched full teacher on CPU.
        tokenizer (object): Matched SO400M question tokenizer.
        identity (SourceIdentity): Selection and checkpoint provenance.
        contract (dict[str, object]): Loaded source contract, retained without I/O.
    """

    model: Pruner
    tokenizer: object
    identity: SourceIdentity
    contract: dict[str, object]

    @property
    def contract_sha256(self) -> str:
        """Return the authenticated source contract digest.

        Returns:
            str: Source contract SHA-256.
        """
        return self.identity.contract_sha256

    @property
    def tokenizer_dir(self) -> Path:
        """Return the source-local matched tokenizer directory.

        Returns:
            Path: Authenticated tokenizer asset directory.
        """
        return self.identity.export_dir / "tokenizer"

    @property
    def processor_dir(self) -> None:
        """Report that native NaFlex uses tensor preprocessing, not a processor.

        Returns:
            None.
        """
        return None


def load_m49_source(
    selection_path: Path,
    *,
    expected_training_plan_sha256: str,
    expected_stage: int = 1,
) -> LoadedM49Source:
    """Reuse M4.9 deployment authentication and strict stage-weight restoration.

    This loader never moves the whole teacher to CUDA. Training initialization
    and cache workers decide which extracted components belong on their GPU.

    Args:
        selection_path (Path): Published text-SO400M best-AP stage selection.
        expected_training_plan_sha256 (str): Producing all-stage training plan.
        expected_stage (int): Explicit selected stage; v2 uses Stage1.

    Returns:
        LoadedM49Source: Frozen full teacher, tokenizer and authenticated identity.
    """
    provenance: dict[str, object] = _m49_provenance(
        selection_path, expected_training_plan_sha256, expected_stage
    )
    from eval.models.multires.backends.m49.backend import _load_policy
    from m491 import load_model, load_tokenizer, M49Pruner

    model: M49Pruner = load_model(
        "text_so400m",
        base_revision=cast(str, provenance["base_revision"]),
        so400m_revision=cast(str, provenance["so400m_revision"]),
    )
    checkpoint: Path = Path(cast(str, provenance["checkpoint"]))
    _load_policy(model, checkpoint / "policy.pt", expected_stage)
    model.requires_grad_(False)
    model.eval()
    tokenizer: object = load_tokenizer(
        "text_so400m",
        base_revision=cast(str, provenance["base_revision"]),
        so400m_revision=cast(str, provenance["so400m_revision"]),
    )
    identity: SourceIdentity = SourceIdentity(
        export_dir=checkpoint,
        contract_sha256=cast(str, provenance["selection_sha256"]),
        weights_sha256=cast(str, provenance["policy_sha256"]),
        tensor_count=len(model.state_dict()),
        source_kind="m49_text_so400m",
        text_layer_count=27,
        text_hidden_size=1152,
        source_provenance=provenance,
    )
    return LoadedM49Source(model, tokenizer, identity, {})


def _m49_provenance(
    selection_path: Path, training_plan_sha256: str, stage: int
) -> dict[str, object]:
    """Authenticate an M4.9 selection without constructing its model.

    Args:
        selection_path (Path): Published best-AP selection.
        training_plan_sha256 (str): Required training-plan digest.
        stage (int): Required one-based stage.

    Returns:
        dict[str, object]: Full checkpoint and tower binding.
    """
    repo_root: Path = Path(__file__).resolve().parents[3]
    for name in ("M4.9.1_model_designs", "M4.9.6_benchmark"):
        path: str = str(repo_root / "exprs" / name)
        if path not in sys.path:
            sys.path.insert(0, path)
    from m491.design import BASE_REVISION, SO400M_REVISION
    from m496.deployment import load_selected_model, SelectedModel

    selected: SelectedModel = load_selected_model(
        selection_path,
        expected_training_plan_sha256=training_plan_sha256,
        expected_stage=stage,
        design_name="text_so400m",
        base_revision=BASE_REVISION,
        so400m_revision=SO400M_REVISION,
    )
    return {
        "selection_path": str(selection_path.resolve()),
        "selection_file_sha256": sha256_file(selection_path),
        "selection_sha256": selected.selection_sha256,
        "checkpoint": str(Path(selected.selection.checkpoint)),
        "checkpoint_marker_sha256": selected.selection.checkpoint_marker_sha256,
        "policy_sha256": selected.selection.policy_sha256,
        "training_plan_sha256": selected.selection.training_plan_sha256,
        "stage": selected.selection.stage,
        "epoch": selected.selection.best_epoch,
        "design_name": selected.design_name,
        "base_revision": selected.base_revision,
        "so400m_revision": selected.so400m_revision,
    }


def publish_m49_source_export(loaded: LoadedM49Source, destination: Path) -> str:
    """Publish a small authenticated M4.9 source contract and matched tokenizer.

    Checkpoint weights remain in their immutable M4.9 directory. This wrapper
    makes the existing cache/training source-directory interface usable without
    pretending the wider text tower is an M4.1 safetensors export.

    Args:
        loaded (LoadedM49Source): Authenticated CPU teacher and tokenizer.
        destination (Path): New source-directory namespace.

    Returns:
        str: Exact published contract SHA-256.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage: Path = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent)
    )
    try:
        from transformers import PreTrainedTokenizerBase

        tokenizer: PreTrainedTokenizerBase = cast(
            PreTrainedTokenizerBase, loaded.tokenizer
        )
        tokenizer.save_pretrained(stage / "tokenizer")
        contract: dict[str, object] = {
            "schema": "m6.3.1-m49-source-export-v1",
            "source_kind": loaded.identity.source_kind,
            "text_layer_count": loaded.identity.text_layer_count,
            "text_hidden_size": loaded.identity.text_hidden_size,
            "text_prefix_depth": loaded.identity.text_layer_count - 4,
            "text_tail_depth": 4,
            "source_tensor_count": loaded.identity.tensor_count,
            "provenance": loaded.identity.source_provenance,
            "tokenizer_artifacts": {
                str(path.relative_to(stage)): sha256_file(path)
                for path in sorted((stage / "tokenizer").iterdir())
                if path.is_file()
            },
        }
        payload: str = (
            json.dumps(contract, sort_keys=True, separators=(",", ":")) + "\n"
        )
        (stage / "contract.json").write_text(payload, encoding="utf-8")
        if destination.exists():
            if (destination / "contract.json").read_text() != payload:
                raise ValueError("existing M4.9 source contract differs")
            return sha256_file(destination / "contract.json")
        os.replace(stage, destination)
        return sha256_file(destination / "contract.json")
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def authenticate_m49_source(
    export_dir: Path, *, expected_contract_sha256: str
) -> SourceIdentity:
    """Authenticate a source wrapper without loading the full teacher.

    Args:
        export_dir (Path): Published M4.9 source contract and tokenizer.
        expected_contract_sha256 (str): Externally pinned contract bytes.

    Returns:
        SourceIdentity: Checkpoint, towers and full state-inventory binding.

    Raises:
        ValueError: Contract, tokenizer or source checkpoint identity differs.
    """
    contract_path: Path = export_dir / "contract.json"
    if sha256_file(contract_path) != expected_contract_sha256:
        raise ValueError("source contract SHA-256 mismatch")
    contract: dict[str, object] = json.loads(contract_path.read_text())
    if (
        contract.get("schema") != "m6.3.1-m49-source-export-v1"
        or contract.get("source_kind") != "m49_text_so400m"
        or contract.get("text_layer_count") != 27
        or contract.get("text_hidden_size") != 1152
        or contract.get("text_prefix_depth") != 23
        or contract.get("text_tail_depth") != 4
        or cast(int, contract["source_tensor_count"]) <= 0
    ):
        raise ValueError("M4.9 source architecture differs")
    for relative, digest in cast(
        dict[str, str], contract["tokenizer_artifacts"]
    ).items():
        path: Path = (export_dir / relative).resolve()
        if not path.is_relative_to((export_dir / "tokenizer").resolve()):
            raise ValueError("M4.9 tokenizer artifact escapes its directory")
        if sha256_file(path) != digest:
            raise ValueError("M4.9 matched tokenizer SHA-256 mismatch")
    provenance: dict[str, object] = cast(dict[str, object], contract["provenance"])
    actual: dict[str, object] = _m49_provenance(
        Path(cast(str, provenance["selection_path"])),
        cast(str, provenance["training_plan_sha256"]),
        cast(int, provenance["stage"]),
    )
    if actual != provenance:
        raise ValueError("M4.9 source provenance differs")
    return SourceIdentity(
        export_dir.resolve(),
        expected_contract_sha256,
        cast(str, provenance["policy_sha256"]),
        cast(int, contract["source_tensor_count"]),
        "m49_text_so400m",
        27,
        1152,
        provenance,
    )


def load_source_export(
    export_dir: Path, *, expected_contract_sha256: str
) -> LoadedM49Source:
    """Load an M4.1 export or explicit M4.9 source wrapper on CPU.

    Args:
        export_dir (Path): Authenticated source contract and tokenizer directory.
        expected_contract_sha256 (str): Externally pinned contract bytes.

    Returns:
        LoadedM49Source: CPU model, matched tokenizer and source identity.

    Raises:
        ValueError: Contract, tokenizer, selection or checkpoint identity differs.
    """
    contract_path: Path = export_dir / "contract.json"
    if sha256_file(contract_path) != expected_contract_sha256:
        raise ValueError("source contract SHA-256 mismatch")
    contract: dict[str, object] = json.loads(contract_path.read_text())
    if contract.get("source_kind") != "m49_text_so400m":
        from stove.pruner import load_pruner_export, LoadedPrunerExport
        from transformers import AutoTokenizer

        source: SourceIdentity = authenticate_source(
            export_dir, expected_contract_sha256=expected_contract_sha256
        )
        original: LoadedPrunerExport = load_pruner_export(
            export_dir, expected_contract_sha256=expected_contract_sha256
        )
        return LoadedM49Source(
            original.model,
            AutoTokenizer.from_pretrained(
                original.tokenizer_dir, local_files_only=True
            ),
            source,
            cast(dict[str, object], original.contract),
        )
    identity: SourceIdentity = authenticate_m49_source(
        export_dir, expected_contract_sha256=expected_contract_sha256
    )
    provenance: dict[str, object] = cast(dict[str, object], identity.source_provenance)
    loaded: LoadedM49Source = load_m49_source(
        Path(cast(str, provenance["selection_path"])),
        expected_training_plan_sha256=cast(str, provenance["training_plan_sha256"]),
        expected_stage=cast(int, provenance["stage"]),
    )
    if (
        loaded.identity.source_provenance != provenance
        or loaded.identity.tensor_count != identity.tensor_count
    ):
        raise ValueError("M4.9 source provenance differs")
    return loaded._replace(contract=contract, identity=identity)


def sha256_file(path: Path) -> str:
    """Hash one regular file.

    Args:
        path (Path): File to hash.

    Returns:
        str: Lowercase SHA-256 digest.

    Raises:
        FileNotFoundError: If ``path`` is not a regular file.
    """
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def authenticate_source(
    export_dir: Path,
    *,
    expected_contract_sha256: str = M41_CONTRACT_SHA256,
    expected_weights_sha256: str = M41_WEIGHTS_SHA256,
) -> SourceIdentity:
    """Authenticate the pinned contract and its declared model identity.

    The shared ``load_pruner_export`` call subsequently authenticates every
    colocated M4.1 asset and strictly constructs the model. This function adds
    the downstream byte pins and compact identity consumed by M6.3 artifacts.

    Args:
        export_dir (Path): Candidate M4.1 export directory.
        expected_contract_sha256 (str): Required contract digest.
        expected_weights_sha256 (str): Required model digest.

    Returns:
        SourceIdentity: Authenticated source identity.

    Raises:
        FileNotFoundError: If a required file is absent.
        ValueError: If contract bytes, semantics, or model identity differ.
    """
    contract_path: Path = export_dir / "contract.json"
    weights_path: Path = export_dir / "model.safetensors"
    contract_sha256: str = sha256_file(contract_path)
    if contract_sha256 != expected_contract_sha256:
        raise ValueError("M4.1 contract SHA-256 mismatch")
    payload: object = json.loads(contract_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("artifacts"), list):
        raise ValueError("M4.1 contract artifact inventory is absent")
    model_digests: list[object] = [
        item.get("sha256")
        for item in payload["artifacts"]
        if isinstance(item, dict) and item.get("path") == "model.safetensors"
    ]
    if model_digests != [expected_weights_sha256]:
        raise ValueError("M4.1 weights SHA-256 mismatch")
    # Reading the safetensors header is cheap and records the inventory. The
    # immediately following shared ``load_pruner_export`` call verifies the
    # contract-bound digest over the full two-gigabyte payload exactly once.
    with safe_open(weights_path, framework="pt", device="cpu") as reader:
        tensor_count: int = len(reader.keys())
    if tensor_count <= 0:
        raise ValueError("M4.1 source state is empty")
    return SourceIdentity(
        export_dir=export_dir.resolve(),
        contract_sha256=contract_sha256,
        weights_sha256=expected_weights_sha256,
        tensor_count=tensor_count,
    )
