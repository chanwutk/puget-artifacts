"""Load a development model from the private Puget checkpoint repositories."""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from puget._pretrained import load_model, load_tokenizer
from puget.model._branches import PugetBranches, build_source
from puget.runtime import FlashAttentionPruner

from .original import REPOS, original_checkpoint_directory, read_original_state, retained_tensors, verified_file

TRANSFER_REVISIONS = {
    "spatial": "b2fcbf8c2185b750638a1587863904fb5c82b99f",
    "temporal": "09795cf42c6e4e3ef1945d5f714192325846c952",
    "temporal-pft": "cd4c59610e3bc83c213462654ce1a3ec49b3d817",
}


def checkpoint_directory(name: str, *, revision: str | None = None,
                         local_dir: Path | None = None) -> Path:
    """Resolve an approved local export or download a pinned Hub snapshot."""
    if name not in REPOS:
        raise ValueError(f"Unknown checkpoint: {name}")
    if local_dir is not None:
        return Path(local_dir)
    if revision in (*TRANSFER_REVISIONS.values(), "artifacts-v1"):
        return Path(snapshot_download(REPOS[name], revision=revision, allow_patterns=["cleaned/*"]))

    return original_checkpoint_directory(name, revision=revision)


def _restore_spatial_head(model, state):
    if not state or any(not key.startswith("head.") for key in state):
        raise ValueError("Expected the original spatial head.* namespace")
    model.head.load_state_dict(
        {key.removeprefix("head."): tensor for key, tensor in state.items()}, strict=True
    )


def load_spatial(directory: Path):
    """Restore the spatial-pretraining head onto the pinned public towers."""
    clean = directory / "cleaned"
    if (clean / "config.json").is_file():
        state = read_transferred("spatial", clean)
    else:
        state, _ = read_original_state("spatial", directory)
    model = load_model()
    _restore_spatial_head(model, state)
    return model


TRANSFER_FORMAT = "puget-pruner-v1"
FROZEN_VISION = "adapter.vision_encoder."
FROZEN_TEXT = "adapter.text_encoder."


def read_transferred(name: str, directory: Path):
    config = json.loads((directory / "config.json").read_text())
    if config.get("format") != TRANSFER_FORMAT or config.get("checkpoint") != name:
        raise ValueError("Transfer metadata does not match the requested Puget checkpoint")
    return load_file(verified_file(directory / "model.safetensors", config["sha256"]), device="cpu")


def load_temporal_overlay(model, state):
    keys = set(model.state_dict())
    inherited = {key for key in keys if key.startswith((FROZEN_VISION, FROZEN_TEXT))}
    vision_tail = {key for key in inherited
                   if key.startswith((FROZEN_VISION + "layers.6.", FROZEN_VISION + "layers.7."))}
    present = inherited.intersection(state)
    if present not in (set(), vision_tail):
        raise ValueError("Unexpected tensor coverage in the frozen tower prefixes")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) != inherited - present or unexpected:
        raise ValueError(f"Checkpoint tensor coverage differs. Missing {sorted(set(missing) - inherited)}, "
                         f"unexpected {unexpected}")


def load_temporal_source(name: str, directory: Path) -> PugetBranches:
    """Overlay the trained tensors on the authenticated public frozen towers."""
    clean = directory / "cleaned"
    if (clean / "config.json").is_file():
        state = read_transferred(name, clean)
    else:
        original, _ = read_original_state(name, directory)
        state = retained_tensors(original)
    model = build_source(load_model())
    load_temporal_overlay(model, state)
    return model


def load_pruner(name: str, *, revision: str | None = None, local_dir: Path | None = None,
                device: str = "cpu"):
    """Load a development scorer and tokenizer from an original snapshot by default."""
    directory = checkpoint_directory(name, revision=revision, local_dir=local_dir)
    if name == "spatial":
        source = build_source(load_spatial(directory), use_temporal=False)
    else:
        source = load_temporal_source(name, directory)
    model = FlashAttentionPruner(source).to(device).requires_grad_(False).eval()
    return model, load_tokenizer()
