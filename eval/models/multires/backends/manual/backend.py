# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Manual-mask backend used by the object-permanence probe."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from eval.models.multires.backends.common.base import MultiResBackend
from eval.models.multires.backends.manual.mask import (
    build_manual_keep_grid,
    MaskRegion,
    MaskRegionDict,
    regions_from_spec,
)
from eval.models.multires.geom import ScaleSpec


class ManualKeepBackend(MultiResBackend):
    """Hand-authored keep grid (M1.8.2 object-permanence probe).

    NO scorer, NO coarse scale: emits a single finest ``(gh, gw)`` fine
    ScaleSpec whose keep grid comes from a human-drawn object mask
    (:mod:`eval.models.multires.manual_mask`) instead of the trained scorer's
    top-K. Everything downstream (``encode_kept_patches`` -> ``merge_alive_groups``
    -> coverage-center pack) is the shared wrapper path, so this exercises the
    EXACT token-drop the real pruner does -- only the *decision* is set by hand.
    Finest-only by construction (``include_coarse`` has no analogue here): the
    always-kept coarse 4x4 would re-leak a downsampled copy of the very object
    being removed, defeating the probe.

    The mask is set PER SAMPLE via :meth:`set_mask` before the wrapper's
    ``_timed_inference`` runs -- ``plan_scales`` has no per-sample argument for
    it. Stateful and NOT thread-safe; the M1.8.2 runner is single-threaded and
    sets the mask immediately before each generate call.

    Attributes:
        _regions (list[MaskRegion]): the current sample's masks. Empty = the
            unmasked control (an all-kept grid), which flows through the SAME
            sparse encode path as the masked arm so only the grid differs.
    """

    def __init__(self, host: Any) -> None:
        """Initialize an empty per-sample mask.

        Args:
            host (Any): Owning Qwen multires wrapper.

        Returns:
            None.
        """
        super().__init__(host)
        self._regions: list[MaskRegion] = []

    def set_mask(self, regions: list[MaskRegionDict] | list[MaskRegion] | None) -> None:
        """Set the next sample's hand-authored regions.

        Args:
            regions (list[MaskRegionDict] | list[MaskRegion] | None): Manifest
                mappings, typed regions, or ``None`` for an unmasked control.

        Returns:
            None.
        """
        self._regions = regions_from_spec(regions)

    def num_scales(self) -> int:
        """Return the single masked finest scale.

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
        """Build the current sample's finest-grid keep mask.

        Args:
            frames (list[Image.Image]): Decoded frames, unused by this backend.
            prompt (str): Host prompt, unused by this backend.
            base_inputs (Any): Qwen processor outputs defining the native grid.
            question (str | None): Raw question, unused by this backend.

        Returns:
            list[ScaleSpec]: One sparse finest-scale specification.
        """
        del prompt, frames, question  # query-agnostic; grid comes from base_inputs
        grid_t, gh, gw, _proc_h, _proc_w = self._base_geom(base_inputs)
        keep: np.ndarray = build_manual_keep_grid(  # (grid_t, gh, gw) bool, True=keep
            grid_t, gh, gw, self._regions
        )
        return [
            ScaleSpec(
                resize_ops=None,  # reuse base pixels (native decode resolution)
                keep=keep,  # only the masked object's cells are False
                all_kept=False,  # sparse path -- identical for masked + unmasked
                scale_grid=(gh, gw),
                finest=(gh, gw),  # single scale -> coverage-center is the identity
                scores=None,
            )
        ]
