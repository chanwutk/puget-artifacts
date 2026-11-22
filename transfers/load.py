"""Load a development model from the private Puget checkpoint repositories."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download

from puget.checkpoints import (
    WEIGHT_REVISIONS as TRANSFER_REVISIONS,
    load_spatial_weights, load_temporal_weights, read_weights,
)
from puget._pretrained import load_tokenizer
from puget.model._branches import PugetBranches, build_source
from puget.runtime import FlashAttentionPruner

from .original import REPOS, original_checkpoint_directory, read_original_state, retained_tensors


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


def load_spatial(directory: Path):
    """Restore the spatial-pretraining head onto the pinned public towers."""
    clean = directory / "cleaned"
    if (clean / "config.json").is_file():
        state = read_weights("spatial", clean)
    else:
        state, _ = read_original_state("spatial", directory)
    return load_spatial_weights(state)


def load_temporal_source(name: str, directory: Path) -> PugetBranches:
    """Overlay the trained tensors on the authenticated public frozen towers."""
    clean = directory / "cleaned"
    if (clean / "config.json").is_file():
        state = read_weights(name, clean)
    else:
        original, _ = read_original_state(name, directory)
        state = retained_tensors(original)
    return load_temporal_weights(state)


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
