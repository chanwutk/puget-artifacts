"""Resolve stage handoffs from Trainer checkpoints or Puget weights."""

from pathlib import Path

from safetensors.torch import load_file

from puget.checkpoints import (
    load_spatial_weights, load_temporal_weights, read_weights, video_weights, weights_directory,
)


def _trainer_state(path: Path | None):
    if path is not None and (path / "trainer_state.json").is_file():
        return load_file(path / "model.safetensors", device="cpu")
    return None


def spatial_start(path: Path | None):
    state = _trainer_state(path)
    if state is not None:
        prefix = "model.head."
        if not state or any(not name.startswith(prefix) for name in state):
            raise ValueError("Expected a spatial pretraining checkpoint")
        return load_spatial_weights({name.removeprefix("model."): tensor for name, tensor in state.items()})
    return load_spatial_weights(read_weights("spatial", weights_directory("spatial", path)))


def temporal_start(path: Path | None):
    state = _trainer_state(path)
    if state is None:
        return load_temporal_weights(read_weights("temporal", weights_directory("temporal", path)))

    return load_temporal_weights(video_weights(state))
