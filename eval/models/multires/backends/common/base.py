# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared contract for multi-resolution pruning backends."""

from __future__ import annotations

from typing import Any

import torch
from PIL import Image

from eval.models.multires.geom import QWEN_GROUP_PX, ScaleSpec


class MultiResBackend:
    """Common host and geometry contract for multires pruning backends.

    Attributes:
        host (Any): Owning Qwen multires wrapper.
    """

    def __init__(self, host: Any) -> None:
        """Store the shared multires host.

        Args:
            host (Any): Owning Qwen multires wrapper.

        Returns:
            None.
        """
        self.host: Any = host

    def num_scales(self) -> int:  # pragma: no cover - trivial
        """Return the number of scales emitted by this backend.

        Returns:
            int: Number of scale specifications.
        """
        raise NotImplementedError

    def plan_scales(
        self,
        frames: list[Image.Image],
        prompt: str,
        base_inputs: Any,
        *,
        question: str | None = None,
    ) -> list[ScaleSpec]:  # pragma: no cover - subclass
        """Run the pruner (gaze/score) and emit one ScaleSpec per scale.

        Does NO encoding -- the wrapper owns resize/build/encode/merge. The
        list is coarse->fine (the order the shared packer expects).

        Args:
            frames (list[Image.Image]): Decoded frames in temporal order.
            prompt (str): Host-model formatted prompt.
            base_inputs (Any): Qwen processor outputs for the host path.
            question (str | None): Optional raw dataset question for backends
                whose published text contract excludes choices/instructions.

        Returns:
            list[ScaleSpec]: Backend pruning decisions in coarse-to-fine order.
        """
        raise NotImplementedError

    def _base_geom(self, base_inputs: Any) -> tuple[int, int, int, int, int]:
        """Derive merged-grid and pixel geometry from Qwen processor inputs.

        Args:
            base_inputs (Any): Qwen processor output containing
                ``video_grid_thw``.

        Returns:
            tuple[int, int, int, int, int]: Temporal cubes, merged rows,
                merged columns, processed height, and processed width.
        """
        video_grid_thw: torch.Tensor = base_inputs["video_grid_thw"]  # (1, 3)
        grid_t: int = int(video_grid_thw[0, 0])
        grid_h: int = int(video_grid_thw[0, 1])
        grid_w: int = int(video_grid_thw[0, 2])
        gh: int = grid_h // 2
        gw: int = grid_w // 2
        proc_h: int = gh * QWEN_GROUP_PX
        proc_w: int = gw * QWEN_GROUP_PX
        return grid_t, gh, gw, proc_h, proc_w
