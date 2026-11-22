"""Load the existing Puget Hub artifacts without rewriting their tensor keys."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from ._pretrained import load_model, load_tokenizer
from .model.common._video import SpatialEncoding, TemporalPrunerBatch
from .model.spatial._adapter import (
    SpatialScoreHead, NaFlexSpatialAdapter, _split_text_encoder,
)
from .model._branches import PugetBranches
from .model.temporal._prompt import IndependentTemporalPromptEncoder
from .runtime import FlashAttentionPruner

REPOS = {
    "spatial": "puget/spatial",
    "temporal": "puget/temporal",
    "temporal-pft": "puget/temporal-pft",
}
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

    from transfers.original import original_checkpoint_directory

    return original_checkpoint_directory(name, revision=revision)


def verified_file(path: Path, digest: str) -> Path:
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"Checkpoint SHA-256 differs for {path.name}: {actual} != {digest}")
    return path


class _RawVisionAdapter(NaFlexSpatialAdapter):
    """Preserve the deployment path’s BF16 boundary after the vision tower."""

    def encode_vision(self, batch: TemporalPrunerBatch) -> SpatialEncoding:
        encoded = super().encode_vision(batch)
        if self.assume_no_patch_padding:
            hidden = encoded.original_patches.to(torch.bfloat16)
            return SpatialEncoding(hidden, hidden)
        return encoded


def build_source(spatial, *, use_temporal: bool = True):
    """Build the released architecture, with an optional temporal branch."""
    if use_temporal:
        prefix, tail = _split_text_encoder(spatial)
    else:
        prefix, tail = spatial.text_encoder, torch.nn.Identity()
    adapter = _RawVisionAdapter(spatial, prefix)
    adapter.assume_no_patch_padding = use_temporal
    return PugetBranches(
        adapter=adapter,
        temporal_prompt=IndependentTemporalPromptEncoder(adapter.head) if use_temporal else None,
        spatial_head=SpatialScoreHead(spatial.head.score_head), text_tail=tail,
    )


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
        from transfers.original import read_original_state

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
        from transfers.original import retained_tensors, read_original_state

        original, _ = read_original_state(name, directory)
        state = retained_tensors(original)
    model = build_source(load_model())
    load_temporal_overlay(model, state)
    return model


def load_pruner(name: str, *, revision: str | None = None, local_dir: Path | None = None,
                device: str = "cpu"):
    """Return an inference scorer and its pinned SO400M tokenizer."""
    directory = checkpoint_directory(name, revision=revision or TRANSFER_REVISIONS.get(name),
                                     local_dir=local_dir)
    if name == "spatial":
        source = build_source(load_spatial(directory), use_temporal=False)
    else:
        source = load_temporal_source(name, directory)
    model = FlashAttentionPruner(source).to(device).requires_grad_(False).eval()
    return model, load_tokenizer()
