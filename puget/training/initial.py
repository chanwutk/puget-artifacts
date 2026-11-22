"""Resolve stage handoffs from Trainer checkpoints or the pinned development exports."""

from pathlib import Path

from safetensors.torch import load_file

from puget._pretrained import load_model
from puget.model._branches import build_source


def _trainer_state(path: Path | None):
    if path is not None and (path / "trainer_state.json").is_file():
        return load_file(path / "model.safetensors", device="cpu")
    return None


def spatial_start(path: Path | None):
    state = _trainer_state(path)
    if state is not None:
        prefix = "model.head."
        if not state or any(not name.startswith(prefix) for name in state):
            raise ValueError("Expected a stage 1 Trainer checkpoint")
        model = load_model()
        model.head.load_state_dict(
            {name.removeprefix(prefix): tensor for name, tensor in state.items()}, strict=True
        )
        return model

    from transfers.load import checkpoint_directory, load_spatial

    return load_spatial(checkpoint_directory("spatial", local_dir=path))


def temporal_start(path: Path | None):
    from transfers.load import FROZEN_TEXT, FROZEN_VISION, checkpoint_directory
    from transfers.load import load_temporal_overlay, load_temporal_source

    state = _trainer_state(path)
    if state is None:
        return load_temporal_source("temporal", checkpoint_directory("temporal", local_dir=path))

    prefix = "model.source."
    if not state or any(not name.startswith(prefix) for name in state):
        raise ValueError("Expected a stage 2 Trainer checkpoint")
    overlay = {}
    for name, tensor in state.items():
        name = name.removeprefix(prefix)
        # These prefixes were frozen from the pinned public towers in every input mode.
        if name.startswith(FROZEN_TEXT):
            continue
        if name.startswith(FROZEN_VISION) and not name.startswith(
            (FROZEN_VISION + "layers.6.", FROZEN_VISION + "layers.7.")
        ):
            continue
        overlay[name] = tensor
    source = build_source(load_model())
    load_temporal_overlay(source, overlay)
    return source
