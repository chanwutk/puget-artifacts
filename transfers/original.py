"""Download and decode the original paper checkpoints for transfer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from puget.model.common._design import BASE_REVISION, SO400M_REVISION

REPOS = {
    "spatial": "puget/spatial",
    "temporal": "puget/temporal",
    "temporal-pft": "puget/temporal-pft",
}
REVISIONS = {
    "spatial": "a15858c169669101fcdb5fdb6161a39b833e8a90",
    "temporal": "a75e655fa9a95f951b530bb8f0bd0632ad05f34b",
    "temporal-pft": "485f8e35fd95e5921433ee467617cfb114962291",
}
DEPLOYMENT_SHA256 = {
    "temporal": "dc23007a7f96c53d4ce7dcc0846b115874181e984b8bb6cc37a19edb20ca4029",
    "temporal-pft": "924858d72f484f6057cb5234edf4e5de51f428b70bc1cbd7831029d6102b7812",
}
DISCARDED_TENSORS = frozenset({
    "temporal_norm.weight", "temporal_norm.bias", "temporal_projection.weight",
})


def verified_file(path: Path, digest: str) -> Path:
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"Checkpoint SHA-256 differs for {path.name}: {actual} != {digest}")
    return path


def original_checkpoint_directory(name: str, *, revision: str | None = None) -> Path:
    return Path(snapshot_download(
        REPOS[name],
        revision=revision or REVISIONS[name],
        allow_patterns=["config.json", "policy.pt", "model.safetensors", "cleaned/*"],
    ))


def read_original_state(name: str, directory: Path, source_sha256: str | None = None):
    """Verify the source file and return its tensors in the transfer namespace."""
    if name == "spatial":
        config = json.loads((directory / "config.json").read_text())
        if (config.get("stage"), config.get("epoch")) != (1, 13):
            raise ValueError("Expected the published spatial Stage 1 epoch 13 checkpoint")
        if (config["vision_revision"], config["text_revision"]) != (BASE_REVISION, SO400M_REVISION):
            raise ValueError("The spatial tower revisions differ from the paper")
        policy = verified_file(directory / "policy.pt", config["policy_sha256"])
        return torch.load(policy, map_location="cpu", weights_only=True), policy

    path = verified_file(directory / "model.safetensors", source_sha256 or DEPLOYMENT_SHA256[name])
    prefix = "model.source." if source_sha256 else "model."
    raw = load_file(path, device="cpu")
    if not raw or any(not key.startswith(prefix) for key in raw):
        raise ValueError(f"Expected all original checkpoint keys to start with {prefix}")
    return {key.removeprefix(prefix): tensor for key, tensor in raw.items()}, path


def retained_tensors(state):
    return {key: tensor for key, tensor in state.items() if key not in DISCARDED_TENSORS}
