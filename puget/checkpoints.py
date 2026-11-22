"""Load Puget weights and the matching frozen towers."""

from pathlib import Path
import hashlib
import json

from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from ._pretrained import load_model, load_tokenizer
from .model._branches import build_source
from .runtime import FlashAttentionPruner

WEIGHT_REVISIONS = {
    "spatial": "b2fcbf8c2185b750638a1587863904fb5c82b99f",
    "temporal": "09795cf42c6e4e3ef1945d5f714192325846c952",
    "temporal-pft": "cd4c59610e3bc83c213462654ce1a3ec49b3d817",
}


def checkpoint_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_weights(path, expected):
    if checkpoint_sha256(path) != expected:
        raise ValueError(f"Checkpoint SHA-256 differs for {path}")
    return path


def weights_directory(name, local_dir=None):
    revision = WEIGHT_REVISIONS[name]
    if local_dir is None:
        local_dir = Path(snapshot_download(f"puget/{name}", revision=revision,
                                           allow_patterns=["cleaned/config.json", "cleaned/model.safetensors"]))
    nested = local_dir / "cleaned"
    return nested if nested.is_dir() else local_dir


def restore_spatial_head(model, state):
    if not state or any(not key.startswith("head.") for key in state):
        raise ValueError("Expected the spatial head.* namespace")
    model.head.load_state_dict(
        {key.removeprefix("head."): tensor for key, tensor in state.items()}, strict=True
    )


TRANSFER_FORMAT = "puget-pruner-v1"
FROZEN_VISION = "adapter.vision_encoder."
FROZEN_TEXT = "adapter.text_encoder."


def read_weights(name: str, directory: Path):
    config = json.loads((directory / "config.json").read_text())
    if config.get("format") != TRANSFER_FORMAT or config.get("checkpoint") != name:
        raise ValueError("Weight metadata does not match the requested Puget checkpoint")
    return load_file(verified_weights(directory / "model.safetensors", config["sha256"]), device="cpu")


def video_weights(state):
    prefix = "model.source."
    if not state or any(not name.startswith(prefix) for name in state):
        raise ValueError("Expected video Trainer weights under model.source")
    return {
        key: tensor for name, tensor in state.items()
        if not (key := name.removeprefix(prefix)).startswith((FROZEN_VISION, FROZEN_TEXT))
        or key.startswith((FROZEN_VISION + "layers.6.", FROZEN_VISION + "layers.7."))
    }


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


def load_spatial_weights(state):
    model = load_model()
    restore_spatial_head(model, state)
    return model


def load_temporal_weights(state):
    source = build_source(load_model())
    load_temporal_overlay(source, state)
    return source


def load_pruner(name, *, local_dir=None, device="cpu"):
    """Load a Puget checkpoint and the matching tokenizer."""
    state = read_weights(name, weights_directory(name, local_dir))
    if name == "spatial":
        source = build_source(load_spatial_weights(state), use_temporal=False)
    else:
        source = load_temporal_weights(state)
    return FlashAttentionPruner(source).to(device).requires_grad_(False).eval(), load_tokenizer()
