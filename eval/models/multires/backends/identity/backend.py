# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Identity backend that preserves every native-resolution token."""

from __future__ import annotations

from typing import Any

from PIL import Image

from eval.models.multires.backends.common.base import MultiResBackend
from eval.models.multires.geom import ScaleSpec


class NoneBackend(MultiResBackend):
    """Dummy pruner: NO pruning, a single native-resolution scale. Routes the
    un-pruned model through the SAME adapter (decode -> resident stage -> encode
    -> pack -> generate) as qformer / autogaze, so the un-pruned ceiling shares
    all the non-pruning overhead -- the fair runtime baseline ``vanilla_mr``.

    Emits ONE all-kept ScaleSpec over the full native ``(gh, gw)`` merged grid:
    reuse base pixels (``resize_ops=None``), ``encode_all_patches`` the whole
    grid, coverage-center is the identity (``scale == finest``). No coarse
    scale, no keep mask, no STE gate -- so the packed stream is the full
    un-pruned video, just assembled through the adapter.

    Attributes:
        host (Any): Owning Qwen multires wrapper.
    """

    def num_scales(self) -> int:
        """Return the single native scale.

        Returns:
            int: Always one.
        """
        return 1

    def plan_scales(
        self,
        frames: list[Image.Image],
        prompt: str,
        base_inputs: Any,
        *,
        question: str | None = None,
    ) -> list[ScaleSpec]:
        """Emit one dense native-resolution scale.

        Args:
            frames (list[Image.Image]): Decoded frames, unused by identity.
            prompt (str): Host prompt, unused by identity.
            base_inputs (Any): Qwen processor outputs defining the native grid.
            question (str | None): Raw question, unused by identity.

        Returns:
            list[ScaleSpec]: One all-kept finest-scale specification.
        """
        del frames, prompt, question
        _grid_t, gh, gw, _proc_h, _proc_w = self._base_geom(base_inputs)
        return [
            ScaleSpec(
                resize_ops=None,  # reuse base pixels (native resolution)
                keep=None,
                all_kept=True,  # dense: encode the full grid, no pruning
                scale_grid=(gh, gw),
                finest=(gh, gw),  # coverage-center = identity
                scores=None,
            )
        ]
