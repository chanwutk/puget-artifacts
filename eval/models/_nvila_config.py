# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Load AutoGaze per-dataset settings and resolve a forced video tile grid.

The supplied resolution fixes the long edge, including for portrait videos.
The short edge follows the source aspect ratio before nearest-tile rounding.
These helpers have no model or GPU dependencies.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import yaml
from stove.video_geometry import NvilaGrid

# Spatial tile edge used by the AutoGaze dataset configuration.
NVILA_AUTHOR_TILE_PX: int = 224
# Each supplied dataset entry must contain exactly these four settings.
_CONFIG_FIELDS: frozenset[str] = frozenset(
    {"gazing_ratio", "resolution", "num_frames", "loss"}
)


class NvilaAuthorConfig(NamedTuple):
    """Validated settings for one dataset in ``autogaze_config.yml``.

    Attributes:
        gazing_ratio (str): Sixteen semicolon-separated frame-gazing ratios.
        resolution (int): Forced long edge, in whole 224-pixel tiles.
        num_frames (int): Frame cap, in whole 16-frame temporal blocks.
        loss (float): Positive AutoGaze task-loss stopping requirement.
    """

    gazing_ratio: str
    resolution: int
    num_frames: int
    loss: float


class _UniqueKeyLoader(yaml.SafeLoader):
    """Reject ambiguous YAML keys while retaining safe scalar construction.

    Attributes:
        yaml_constructors (dict[str | None, object]): Inherited safe constructors.
    """

    def construct_mapping(
        self, node: yaml.MappingNode, deep: bool = False
    ) -> dict[str, object]:
        """Construct a mapping without silently replacing duplicate keys.

        Args:
            node (yaml.MappingNode): Mapping to construct.
            deep (bool): Whether to recursively construct nested values.

        Returns:
            dict[str, object]: Mapping with unique string keys.

        Raises:
            ValueError: If a mapping key is non-string or duplicated.
        """
        mapping: dict[str, object] = {}
        for key_node, value_node in node.value:
            key: object = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ValueError("AutoGaze configuration mapping keys must be strings")
            if key in mapping:
                raise ValueError(f"duplicate AutoGaze configuration key: {key}")
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def _positive_grid_integer(value: object, factor: int, name: str) -> int:
    """Validate a positive integral configuration value on a given grid.

    Args:
        value (object): Parsed configuration value.
        factor (int): Required positive divisibility quantum.
        name (str): Setting name for validation errors.

    Returns:
        int: Validated positive integer.

    Raises:
        ValueError: If the value is boolean, non-integral, or off-grid.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
        or value % factor
    ):
        raise ValueError(f"{name} must be a positive integer divisible by {factor}")
    return value


def load_autogaze_config(path: Path, dataset: str) -> NvilaAuthorConfig:
    """Load and validate one dataset's supplied list of singleton field maps.

    Semicolons keep the gaze schedule intact inside lmms-eval's comma-separated
    model arguments. ``num_frames`` is a cap for the existing FPS sampler.

    Args:
        path (Path): AutoGaze YAML configuration path.
        dataset (str): Dataset key to resolve.

    Returns:
        NvilaAuthorConfig: Validated dataset controls.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If YAML, entry structure, or setting values are invalid.
    """
    try:
        document: object = yaml.load(path.read_text(), Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid AutoGaze YAML configuration: {path}") from exc
    if not isinstance(document, dict) or dataset not in document:
        raise ValueError(f"AutoGaze configuration has no dataset entry: {dataset}")
    entry: object = document[dataset]
    if not isinstance(entry, list):
        raise ValueError(f"{dataset} must contain a list of singleton field maps")
    fields: dict[str, object] = {}
    for item in entry:
        if not isinstance(item, dict) or len(item) != 1:
            raise ValueError(f"{dataset} must contain singleton field maps")
        name, value = next(iter(item.items()))
        if name not in _CONFIG_FIELDS:
            raise ValueError(f"unknown AutoGaze configuration field: {name}")
        if name in fields:
            raise ValueError(f"duplicate AutoGaze configuration field: {name}")
        fields[name] = value
    missing: frozenset[str] = _CONFIG_FIELDS - fields.keys()
    if missing:
        raise ValueError(f"missing AutoGaze configuration fields: {sorted(missing)}")

    ratio_text: object = fields["gazing_ratio"]
    if not isinstance(ratio_text, str):
        raise ValueError("gazing_ratio must be a comma-separated sixteen-value string")
    try:
        ratios: list[float] = [float(value) for value in ratio_text.split(",")]
    except ValueError as exc:
        raise ValueError(
            "gazing_ratio must contain sixteen finite ratios in (0, 1]"
        ) from exc
    if len(ratios) != 16 or any(
        not math.isfinite(ratio) or not 0 < ratio <= 1 for ratio in ratios
    ):
        raise ValueError("gazing_ratio must contain sixteen finite ratios in (0, 1]")
    resolution: int = _positive_grid_integer(
        fields["resolution"], NVILA_AUTHOR_TILE_PX, "resolution"
    )
    num_frames: int = _positive_grid_integer(fields["num_frames"], 16, "num_frames")
    raw_loss: object = fields["loss"]
    if isinstance(raw_loss, bool) or not isinstance(raw_loss, (int, float)):
        raise ValueError("loss must be finite and positive")
    loss: float = float(raw_loss)
    if not math.isfinite(loss) or loss <= 0:
        raise ValueError("loss must be finite and positive")
    schedule: str = ";".join(str(ratio).removesuffix(".0") for ratio in ratios)
    return NvilaAuthorConfig(schedule, resolution, num_frames, loss)


def long_edge_grid_target(
    native_h: int,
    native_w: int,
    long_edge: int,
    *,
    tile_size: int = NVILA_AUTHOR_TILE_PX,
) -> NvilaGrid:
    """Force the long edge and snap the aspect-scaled short edge to whole tiles.

    Half-to-even rounding matches the repository's nearest-grid policy. Tiny
    short edges retain at least one tile, and small sources intentionally
    upscale to the forced resolution. Returned height and width preserve the
    source's portrait or landscape orientation.

    Args:
        native_h (int): Positive source height.
        native_w (int): Positive source width.
        long_edge (int): Positive forced long edge, divisible by tile_size.
        tile_size (int): Positive tile edge; keyword-only, default 224.

    Returns:
        NvilaGrid: Spatial tile counts and their exact decoded frame dimensions.

    Raises:
        ValueError: If source dimensions, tile size, or forced edge are invalid.
    """
    _positive_grid_integer(native_h, 1, "native_h")
    _positive_grid_integer(native_w, 1, "native_w")
    _positive_grid_integer(tile_size, 1, "tile_size")
    _positive_grid_integer(long_edge, tile_size, "long_edge")
    short_edge: int = max(
        tile_size,
        round(
            min(native_h, native_w)
            * long_edge
            / (max(native_h, native_w) * tile_size)
        )
        * tile_size,
    )
    target_h: int = long_edge if native_h >= native_w else short_edge
    target_w: int = long_edge if native_w >= native_h else short_edge
    rows: int = target_h // tile_size
    cols: int = target_w // tile_size
    return NvilaGrid(cols, rows, target_h, target_w, cols * rows)
